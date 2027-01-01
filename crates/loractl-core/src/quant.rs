//! Int8 frozen-base quantization core (#96 — the #24 follow-up).
//!
//! Weight-only, symmetric, per-block int8 for the frozen base's `Linear`
//! sites: values live as burn-native `QFloat` tensors (packed u32 storage +
//! real quantize/dequantize kernels on cubecl backends; plain `Q8S` on
//! ndarray for the offline/CI path), the LoRA adapters stay f32, and the
//! forward dequantizes transiently per matmul — the QLoRA pattern on burn's own
//! quantization substrate.
//!
//! ## The autodiff boundary (why the custom op exists)
//!
//! Dequantizing per forward and feeding a stock `matmul` is a memory trap:
//! burn-autodiff eagerly checkpoints a tracked matmul's rhs
//! (`burn-autodiff-0.22.1/src/ops/tensor.rs:667`,
//! `rhs_state = lhs_tracked.then(|| prep.checkpoint(&rhs))`), and a dequantized
//! weight is a graph *leaf* that cannot be recomputed — so every quantized
//! site's f32 weight would be **retained until backward** (~224 sites ≈ 49 GB
//! on the real 12.8B model). [`QuantMatmulT`] instead bakes the
//! (already-resident, Arc-backed) quantized primitive into its backward state
//! and dequantizes transiently in BOTH passes: forward `x · dequant(wq)ᵀ`,
//! backward `grad_x = grad_out · dequant(wq)`; peak extra memory is one layer's
//! f32 weight, in either pass. Gradients flow to `x` (and through it to the LoRA
//! adapters) — never to the weight.
//!
//! The gradients are the same either way, so no gradient test sees the
//! difference; `tests/quant_retention.rs` measures it.
//!
//! ## Why not burn's native QLoRA
//!
//! burn 0.22 has a `QLora` module (tracel-ai/burn#5139). Its docs state that
//! autodiff keeps the dense weight for the backward and computes a full
//! weight-shaped gradient (`burn-core-0.22.1/src/module/lora.rs`, "Memory
//! limitations"). It also folds `a·b` into the weight, has no dropout on the
//! adapter's input, and draws `A` from a normal distribution, so it would change
//! what a run trains.

// burn deprecates ndarray, still this crate's CPU backend (#226), and
// `backend_extension` names it in the code it generates.
#![allow(deprecated)]

use crate::config::Quant;
use burn::backend::autodiff::checkpoint::base::Checkpointer;
use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind, unary};
use burn::backend::tensor::{FloatTensor, QuantizedTensor};
use burn::backend::{Autodiff, Backend, Dispatch, TensorMetadata, backend_extension};
use burn::tensor::quantization::{QuantMode, QuantScheme, QuantValue, ScaleDtype};
use burn::tensor::{Device, Tensor};

/// Contiguous elements per quantization block, along the **input** dimension
/// of a weight held in file layout `[d_out, d_in]` — the GGML-Q8_0 /
/// bitsandbytes-style grouping. 32 keeps the f32 scale overhead at 1/8 of
/// the int8 payload (~1.6 GB on the 12.8B base); per-output-channel is not
/// expressible (burn's `BlockSize` dims are u8-bounded, d_in reaches 16384).
pub const QUANT_BLOCK: usize = 32;

/// The scheme every frozen-base weight is quantized with: per-block symmetric
/// (zero-point-free), one f32 scale per `[1, QUANT_BLOCK]` block, parametrized
/// by the [`QuantValue`] the caller picks (`Q8S` for int8, `Q4S` for int4 —
/// both symmetric; `QUANT_BLOCK = 32` tiles either since `32 % num_quants` is
/// 0 for both). Built on the backend's own `default_scheme` so the *storage*
/// layout stays backend-appropriate (packed u32 on cubecl/cuda — the generic
/// `PackedU32` packs 8 int4 or 4 int8 per word — native i8 on ndarray).
pub fn quant_scheme(value: QuantValue, device: &Device) -> QuantScheme {
    device
        .settings()
        .quantization
        .scheme
        .with_value(value)
        .per_block([1, QUANT_BLOCK as u8], ScaleDtype::F32)
        .with_mode(QuantMode::Symmetric)
}

/// Quantizes one `[d_out, d_in]` linear weight with [`quant_scheme`] at the
/// given [`QuantValue`] (min-max calibration — exact for symmetric int8/int4).
/// Panics when `d_in` does not divide into blocks: that is a
/// module-construction programmer error, and mis-aligned blocks would silently
/// mis-scale every row.
pub fn quantize_linear_weight(weight: Tensor<2>, value: QuantValue) -> Tensor<2> {
    let [d_out, d_in] = weight.dims();
    assert_block_aligned(d_out, d_in);
    let scheme = quant_scheme(value, &weight.device());
    weight.quantize_dynamic(&scheme)
}

fn assert_block_aligned(d_out: usize, d_in: usize) {
    assert!(
        d_in.is_multiple_of(QUANT_BLOCK),
        "linear weight [{d_out}, {d_in}]: the input dim must be a multiple of the quant block \
         ({QUANT_BLOCK})"
    );
}

/// The `u32` payload words and the f32 scales of one row under [`quant_scheme`]
/// on a packed-u32 backend.
fn packed_row(d_in: usize, value: QuantValue) -> [usize; 2] {
    let words = (d_in * value.size_bits()).div_ceil(u32::BITS as usize);
    [words, d_in / QUANT_BLOCK]
}

/// Bytes of data in a `[d_out, d_in]` weight quantized with [`quant_scheme`] on
/// a packed-u32 backend (cubecl): the payload words plus one f32 scale per
/// `[1, QUANT_BLOCK]` block. That is 0.625 bytes per parameter at int4 and 1.125
/// at int8.
///
/// Not included: the row padding CUDA adds ([`cuda_resident_bytes`] has it),
/// unused space in the allocator's pages, the CUDA context, the site's bias, and
/// anything a forward allocates. The CPU backend stores one byte per value for
/// both schemes, so there only the int8 figure applies.
///
/// A weight stored as [`dequant_chunk_rows`] chunks costs the same as one stored
/// whole: chunks are whole rows, and every row costs the same.
///
/// Panics when `d_in` does not divide into blocks, as [`quantize_linear_weight`]
/// does.
pub fn packed_resident_bytes(d_out: usize, d_in: usize, value: QuantValue) -> u64 {
    assert_block_aligned(d_out, d_in);
    let [words, scales] = packed_row(d_in, value);
    d_out as u64 * 4 * (words + scales) as u64
}

/// [`packed_resident_bytes`] plus the padding cubecl's CUDA server puts after
/// each row, which depends on shape only.
///
/// burn allocates a quantized tensor's payload and scales with the "optimized"
/// layout (`burn-cubecl-0.22.1/src/kernel/quantization/quantize.rs`), and the
/// CUDA server pads each of their rows to a multiple of up to 512 bytes
/// (`cubecl-server-0.11.4/src/allocator.rs`, `optimal_align`,
/// `cubecl-cuda-0.11.4/src/runtime.rs`). The scale rows are short, so the cost
/// is not small: 22% at int4 for `d_in = 5376`, 7% for 6144.
///
/// Read from that source, not measured. It excludes the rest of what
/// [`packed_resident_bytes`] excludes.
pub fn cuda_resident_bytes(d_out: usize, d_in: usize, value: QuantValue) -> u64 {
    assert_block_aligned(d_out, d_in);
    let row: usize = packed_row(d_in, value).map(cuda_row_bytes).iter().sum();
    d_out as u64 * row as u64
}

/// The bytes between two rows of `elements` 4-byte values in cubecl's pitched
/// CUDA layout.
fn cuda_row_bytes(elements: usize) -> usize {
    let bytes = elements * 4;
    if elements == 1 {
        return bytes;
    }
    bytes.next_multiple_of(bytes.next_power_of_two().clamp(16, 512))
}

/// Row-chunk layout for a `[d_out, d_in]` weight under a dequant-transient
/// byte threshold (#128): the number of `d_out` rows in each chunk, in order.
/// Chunks concatenate along `d_out`; the counts always sum to `d_out`.
///
/// A **pure function of `(shape, threshold)`** — both quantize paths
/// ([`Mmdit::into_quantized`](crate::mmdit::Mmdit::into_quantized)'s skeleton
/// and the streaming loader
/// [`load_quant_module`](crate::diffusion_trainer::load_quant_module)) call
/// this, so they produce the same chunk layout by construction.
///
/// Semantics: `chunk_bytes == 0` disables chunking (one chunk); a weight
/// whose full f32 size (`d_out · d_in · 4`) is at or below the threshold
/// stays one chunk (byte-identical behavior to the unchunked code); larger
/// weights split into balanced row chunks, each of whose f32 size
/// (`rows · d_in · 4`) stays at or below the threshold — except that a chunk
/// is never smaller than one row (a single row wider than the threshold
/// cannot be split further; blocks live *within* rows, so a row is the
/// smallest bit-identical unit).
pub fn dequant_chunk_rows(d_out: usize, d_in: usize, chunk_bytes: u64) -> Vec<usize> {
    let full_bytes = (d_out as u64) * (d_in as u64) * 4;
    if chunk_bytes == 0 || full_bytes <= chunk_bytes || d_out <= 1 {
        return vec![d_out];
    }
    let row_bytes = (d_in as u64) * 4;
    let max_rows = (chunk_bytes / row_bytes).max(1) as usize;
    // Balanced ceil-split: n_chunks is the minimum count that keeps every
    // chunk at or under max_rows; the first `rem` chunks take one extra row.
    let n_chunks = d_out.div_ceil(max_rows);
    let base = d_out / n_chunks;
    let rem = d_out % n_chunks;
    (0..n_chunks)
        .map(|i| if i < rem { base + 1 } else { base })
        .collect()
}

/// The chunk-aware sibling of [`quantize_linear_weight`] (#128): quantizes a
/// `[d_out, d_in]` weight as the row chunks [`dequant_chunk_rows`] prescribes,
/// returning one `QFloat` tensor per chunk (in `d_out` order).
///
/// The quant scheme's blocks are `[1, QUANT_BLOCK]` — strictly **within** a
/// row along `d_in` — so quantizing a row chunk `[rows, d_in]` separately is
/// **bit-identical** to quantizing the whole `[d_out, d_in]` tensor and
/// taking those rows (per-block scales see exactly the same 32 values either
/// way; pinned in `tests/quant.rs`). A single-chunk layout takes the exact
/// [`quantize_linear_weight`] path (no `narrow`), so the default threshold is
/// byte-identical to the unchunked code.
pub fn quantize_linear_weight_chunked(
    weight: Tensor<2>,
    value: QuantValue,
    chunk_bytes: u64,
) -> Vec<Tensor<2>> {
    let [d_out, d_in] = weight.dims();
    let rows = dequant_chunk_rows(d_out, d_in, chunk_bytes);
    if rows.len() == 1 {
        return vec![quantize_linear_weight(weight, value)];
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut start = 0usize;
    for r in rows {
        out.push(quantize_linear_weight(
            weight.clone().narrow(0, start, r),
            value,
        ));
        start += r;
    }
    out
}

/// The [`Quant`] config knob → the burn [`QuantValue`] the frozen base is
/// quantized with. `None` → no quantization; `Int8` → `Q8S`; `Int4` → `Q4S`.
/// Lives here (not in `config.rs`) so the config module stays free of burn
/// imports — the same core-owns-the-vocabulary split as [`Quant`]'s `FromStr`.
pub fn quant_value(q: Quant) -> Option<QuantValue> {
    match q {
        Quant::None => None,
        Quant::Int8 => Some(QuantValue::Q8S),
        Quant::Int4 => Some(QuantValue::Q4S),
    }
}

/// The one quantized compute primitive the trainer needs: `x · dequant(wq)ᵀ`
/// with the weight treated as a constant.
///
/// The default body serves every real backend. `Autodiff` overrides it with
/// the custom-op route documented in the module docs — do NOT "simplify" that
/// override back to this body.
#[backend_extension(
    NdArray,
    Flex: cfg(feature = "flex"),
    Cube: cfg(any(feature = "cuda", feature = "wgpu")),
    Autodiff
)]
pub trait QuantBackend: Backend {
    /// `out[n, d_out] = x[n, d_in] · dequant(wq[d_out, d_in])ᵀ`.
    fn quant_matmul_t(x: FloatTensor<Self>, wq: QuantizedTensor<Self>) -> FloatTensor<Self> {
        let w = Self::dequantize(wq, x.dtype().into());
        Self::float_matmul(x, Self::float_transpose(w))
    }
}

impl QuantBackend for burn::backend::NdArray {}
#[cfg(feature = "flex")]
impl QuantBackend for burn::backend::Flex {}
#[cfg(any(feature = "cuda", feature = "wgpu"))]
impl QuantBackend for burn::backend::Cube {}

/// See the module docs: dequant-in-both-passes, weight-as-constant.
#[derive(Debug)]
struct QuantMatmulT;

impl<B: Backend> Backward<B, 1> for QuantMatmulT {
    /// The quantized weight primitive — Arc-backed handle onto the
    /// already-resident int8 buffer, so retaining it costs nothing.
    type State = QuantizedTensor<B>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let wq = ops.state;
        unary::<B, _>(ops.parents, ops.node, grads, |grad| {
            // grad_x[n, d_in] = grad_out[n, d_out] · dequant(wq)[d_out, d_in]
            let w = B::dequantize(wq, grad.dtype().into());
            B::float_matmul(grad, w)
        });
    }
}

impl<B: QuantBackend, C: CheckpointStrategy> QuantBackend for Autodiff<B, C> {
    fn quant_matmul_t(x: FloatTensor<Self>, wq: QuantizedTensor<Self>) -> FloatTensor<Self> {
        let (x, node) = x.into_parts();
        let out = B::quant_matmul_t(x, wq.clone());
        match QuantMatmulT.prepare::<C>([node]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(wq, out),
            OpsKind::UnTracked(prep) => prep.finish(out),
        }
    }
}

/// `x · dequant(wq)ᵀ` on whichever backend `x` lives on; `wq` is a frozen
/// constant — no gradient ever flows to it.
pub fn quant_matmul_t(x: Tensor<2>, wq: &Tensor<2>) -> Tensor<2> {
    assert!(
        !wq.dtype().is_float(),
        "quant_matmul_t requires a quantized weight — see quantize_linear_weight"
    );
    Tensor::from_dispatch(<Dispatch as QuantBackend>::quant_matmul_t(
        x.into_dispatch(),
        wq.clone().into_dispatch(),
    ))
}

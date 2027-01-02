//! The Krea 2 MMDiT denoiser (`SingleStreamDiT`) — the model the LoRA adapts
//! (M11, #22).
//!
//! Ported from `krea-ai/krea-2`'s `mmdit.py` (the authoritative source; there
//! is no pip package — the reference generator downloads it at a pinned
//! commit). It is a **single-stream** rectified-flow DiT: the text context and
//! the patchified image latents are concatenated into one token sequence and
//! run through `layers` identical blocks — not FLUX's double-stream layout.
//!
//! ## The modern-arch footguns, pinned against source
//!
//! - **Zero-centered RMSNorm** ([`ZRmsNorm`]): the parameter (`scale`) is
//!   zero-initialized and the effective weight is `scale + 1`, eps `1e-5`
//!   (not the encoder's `1e-6`), always computed in f32.
//! - **Gated-sigmoid attention** ([`MmditAttention`]): a fifth projection
//!   (`gate`) of the block input multiplies the *merged* attention output
//!   elementwise through a sigmoid, before the output projection:
//!   `wo(attn(q,k,v) * σ(gate(x)))`.
//! - **QK-Norm**: [`ZRmsNorm`] over `head_dim`, applied after the head split
//!   and before RoPE. **GQA**: 48 query heads over 12 KV heads (HF
//!   `repeat_kv` grouping order).
//! - **Rotation-matrix RoPE** ([`rope_tables`]/[`apply_rope`]): FLUX-style
//!   *consecutive-pair* rotation (`x₀' = cos·x₀ − sin·x₁`,
//!   `x₁' = sin·x₀ + cos·x₁`) at `theta = 1e3` — neither the half-split HF
//!   convention (M10) nor burn's built-in layout. The head dim splits across
//!   **3 position axes** `[hd − 12·(hd/16), 6·(hd/16), 6·(hd/16)]`
//!   (= `[32, 48, 48]` at `hd = 128`); text tokens sit at position
//!   `(0, 0, 0)`, image tokens at `(0, row, col)` on the patch grid.
//! - **Shared 6-way modulation** ([`DoubleSharedModulation`]): one `tvec =
//!   tproj(tmlp(temb(t)))` for the whole trunk; each block adds its own
//!   learned bias (`mod.lin`, a bare parameter) and chunks into
//!   pre/post scale-shift-gate. The timestep embedding ([`temb`]) is
//!   cos-first with the timestep scaled ×1000, period 1e4, and its
//!   `[b, 1, dim]` shape is what makes every modulation broadcast per-sample.
//! - **Text fusion** ([`TextFusionTransformer`]): 2 blocks attend across the
//!   M10 conditioner's **12-layer axis** per token, a `Linear(12 → 1)`
//!   projector collapses it, then 2 blocks refine along the sequence. No
//!   RoPE, no modulation, no GQA (20/20 heads) in fusion.
//! - **Masking is symmetric** (query ⊗ key outer product), bidirectional —
//!   no causal mask. The combined sequence is **zero-padded to a multiple of
//!   256** (mask false, positions zero) and the output sliced back to the
//!   image tokens. Masked positions carry attention garbage that never leaks
//!   into valid outputs (they are blocked as keys); the parity harness zeroes
//!   them on both sides before comparing.
//!
//! ## Weight loading
//!
//! The module tree mirrors `raw.safetensors` (430 tensors, single file).
//! Trunk/fusion projections are `nn.Linear`s → `PyTorchToBurnAdapter`
//! transpose (the bare modulation parameters live in custom containers the
//! adapter leaves untouched). Two naming gaps are remapped
//! ([`Mmdit::key_remap`]): the reference's `nn.Sequential` indices
//! (`tmlp.0/2`, `tproj.1`, `txtmlp.0/1/3`) and its `mod` field (a Rust
//! keyword, held here as `modulation`).
//!
//! ## LoRA attach (the point of the milestone)
//!
//! [`Mmdit::injectable_sites`] advertises every per-block projection
//! (`attn.{wq,wk,wv,wo}` + `mlp.{gate,up,down}`) to the M6
//! [`build_adapters`](crate::adapters::build_adapters) machinery, and
//! [`Mmdit::forward_with_adapters`] threads the name-keyed delta set through
//! the forward exactly like GPT-2's attach — zero-initialized deltas are a
//! bit-identical no-op.
//!
//! Like the rest of `loractl-core`, this module emits no output and imports
//! no CLI. Parity: `tests/mmdit_parity.rs` vs `reference/mmdit_reference.py`.

use crate::adapters::{LoraAdapters, LoraSite};
use crate::compute::cat;
use crate::config::{DEFAULT_DEQUANT_CHUNK_MIB, ModelVariant};
use crate::quant::{QUANT_BLOCK, quantize_linear_weight_chunked};
use burn::module::{Module, Param};
use burn::nn::{Gelu, Linear, LinearConfig};
use burn::tensor::Device;
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Tensor, TensorData};
use burn_store::ModuleSnapshot;
use burn_store::burn_pack::Tensor as PackTensor;

/// Additive-mask sentinel — finite **in f16 too** (f16 max ≈ 65504, so a
/// larger magnitude saturates to `-inf`, and a fully-masked row's
/// max-subtracted softmax computes `-inf − (-inf) = NaN`, which then spreads
/// to valid positions through `0 × NaN` in the value matmul). At −3e4 the
/// intended semantics hold in every float dtype: masked contributions
/// underflow to exactly 0 after the max shift, and fully-masked rows softmax
/// to uniform garbage that valid positions never read.
pub(crate) const MASK_NEG: f32 = -3.0e4;

/// The trunk zero-pads the combined text+image sequence up to a multiple of
/// this before the attention stack ([`Mmdit::forward`] step 4), exactly like
/// the reference. Named because it is also an input to the *config-level*
/// token derivation in [`token_geometry`], and a second copy of the literal
/// is how the two would silently disagree.
pub const SEQUENCE_PAD: usize = 256;

/// Static architecture of a `SingleStreamDiT` variant. Field names mirror
/// `SingleMMDiTConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct MmditConfig {
    /// Trunk width.
    pub features: usize,
    /// Timestep-embedding width (before `tmlp`).
    pub tdim: usize,
    /// Text-conditioning width (the M10 encoder's hidden size).
    pub txtdim: usize,
    /// Trunk query heads.
    pub heads: usize,
    /// Trunk KV heads (GQA).
    pub kvheads: usize,
    /// SwiGLU width multiplier.
    pub multiplier: usize,
    /// Trunk depth.
    pub layers: usize,
    /// Patch size (latent pixels per token side).
    pub patch: usize,
    /// Latent channels (the M9 VAE's `z_dim`).
    pub channels: usize,
    /// Text-fusion heads.
    pub txtheads: usize,
    /// Text-fusion KV heads.
    pub txtkvheads: usize,
    /// Number of conditioner hidden-state layers fed in (the projector's
    /// input width) — NOT the fusion depth, which is fixed at 2 + 2.
    pub txtlayers: usize,
    /// RoPE base.
    pub theta: f64,
}

impl MmditConfig {
    /// The tiny fixture config. Must match `reference/mmdit_reference.py`'s
    /// `TINY` exactly. Deliberately non-degenerate: `features/2`, `kv_out`,
    /// `txtdim`, `head_dim`, `layers` and `txtlayers` are pairwise distinct,
    /// so deriving one width from the wrong config field (or conflating trunk
    /// depth with the fusion projector's layer axis) fails the always-run
    /// parity test rather than only the opt-in real one.
    pub fn tiny() -> Self {
        Self {
            features: 96,
            tdim: 16,
            txtdim: 40,
            heads: 6,
            kvheads: 2,
            multiplier: 4,
            layers: 2,
            patch: 2,
            channels: 4,
            txtheads: 2,
            txtkvheads: 2,
            txtlayers: 3,
            theta: 1e3,
        }
    }

    /// The composed tiny-Krea-2 bundle's denoiser (M14): dimension-matched
    /// to the tiny VAE (`channels = 4` = its `z_dim`) and the tiny Qwen3-VL
    /// (`txtdim = 32` = its hidden size, `txtlayers = 2` = its select-layer
    /// count), so the whole stack composes offline. Must match
    /// `reference/krea2_reference.py`'s `MMDIT` exactly.
    pub fn tiny_krea2() -> Self {
        Self {
            features: 64,
            tdim: 16,
            txtdim: 32,
            heads: 4,
            kvheads: 2,
            multiplier: 4,
            layers: 2,
            patch: 2,
            channels: 4,
            txtheads: 2,
            txtkvheads: 2,
            txtlayers: 2,
            theta: 1e3,
        }
    }

    /// The real Krea 2 denoiser (`single_mmdit_large_wide` in the reference's
    /// `inference.py`), ~12B parameters at full depth.
    pub fn krea2() -> Self {
        Self {
            features: 6144,
            tdim: 256,
            txtdim: 2560,
            heads: 48,
            kvheads: 12,
            multiplier: 4,
            layers: 28,
            patch: 2,
            channels: 16,
            txtheads: 20,
            txtkvheads: 20,
            txtlayers: 12,
            theta: 1e3,
        }
    }

    /// [`krea2`](Self::krea2) truncated to `layers` blocks — the real-weights
    /// staged-parity configuration (the full 28-block model in f32 exceeds a
    /// 48 GiB host; full-depth runs arrive with M13's quantization).
    pub fn krea2_truncated(layers: usize) -> Self {
        Self {
            layers,
            ..Self::krea2()
        }
    }

    /// Trunk head width.
    pub fn head_dim(&self) -> usize {
        self.features / self.heads
    }

    /// The 3-axis RoPE split of a head dim (`mmdit.py`'s `axes`).
    pub fn rope_axes(head_dim: usize) -> [usize; 3] {
        let unit = head_dim / 16;
        [head_dim - 12 * unit, 6 * unit, 6 * unit]
    }

    /// SwiGLU inner width: `int(2·features/3) · multiplier`, rounded up to a
    /// multiple of 128 (the reference's `multiple`).
    pub fn swiglu_dim(features: usize, multiplier: usize) -> usize {
        let raw = (2 * features / 3) * multiplier;
        raw.div_ceil(128) * 128
    }

    /// The MMDiT architecture for a config-level [`ModelVariant`] — the one
    /// home of the variant → architecture mapping (the diffusion trainer's
    /// `variant_configs` delegates here). Turbo is architecturally identical
    /// to Krea2 (same 430 tensor keys); the variants differ only in the
    /// default denoiser filename.
    ///
    /// Lives here rather than in `config.rs` deliberately: `ModelVariant` is
    /// plain-serde config vocabulary and `config.rs` stays free of burn-adjacent
    /// model code, while this file owns the architectures (same split as
    /// `quant::quant_value` for [`crate::config::Quant`]).
    pub fn for_variant(variant: ModelVariant) -> Self {
        match variant {
            ModelVariant::Krea2 | ModelVariant::Krea2Turbo => Self::krea2(),
            ModelVariant::TinyKrea2 => Self::tiny_krea2(),
        }
    }

    /// Every injectable LoRA site of this architecture: the trunk blocks'
    /// attention and MLP projections, advertised to
    /// [`build_adapters`](crate::adapters::build_adapters). Paths mirror the
    /// checkpoint (`blocks.{i}.attn.wq`, …), so a config `targets` pattern
    /// written against the reference naming matches.
    ///
    /// Config-derived only (no model instantiation), so target-set tooling
    /// (e.g. `examples/step_probe.rs`) can enumerate the ~12.8B model's sites
    /// without building it. [`Mmdit::injectable_sites`] delegates here; path
    /// strings and order are pinned by `tests/quant_mmdit.rs`.
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        let f = self.features;
        let hd = self.head_dim();
        let kv_out = hd * self.kvheads;
        let inner = Self::swiglu_dim(f, self.multiplier);
        let mut sites = Vec::with_capacity(self.layers * 7);
        for i in 0..self.layers {
            let p = format!("blocks.{i}");
            for (name, d_in, d_out) in [
                ("attn.wq", f, f),
                ("attn.wk", f, kv_out),
                ("attn.wv", f, kv_out),
                ("attn.wo", f, f),
                ("mlp.gate", f, inner),
                ("mlp.up", f, inner),
                ("mlp.down", inner, f),
            ] {
                sites.push(LoraSite {
                    path: format!("{p}.{name}"),
                    d_in,
                    d_out,
                });
            }
        }
        sites
    }
}

/// Zero-centered RMSNorm: `x / sqrt(mean(x²) + 1e-5) · (scale + 1)`, with a
/// zero-initialized `scale` parameter (matching the checkpoint's `…scale`
/// keys).
#[derive(Module, Debug)]
pub struct ZRmsNorm {
    /// Zero-centered per-channel gain over the last dimension.
    pub scale: Param<Tensor<1>>,
}

impl ZRmsNorm {
    fn init(dim: usize, device: &Device) -> Self {
        Self {
            scale: Param::from_tensor(Tensor::zeros([dim], device)),
        }
    }

    /// Normalize the last dimension of a rank-`D` tensor.
    ///
    /// On an f16 backend this uses **range-safe pre-scaled algebra** rather
    /// than the literal formula: `x²` overflows f16 for any |x| > ~256 and
    /// Qwen-family hidden states carry outlier channels in the hundreds
    /// (observed ~600 post-projection on real Krea-2-Raw), so the input is
    /// scaled down by a constant first — `x/√(mean(x²)+ε) ≡
    /// (x/c)/√(mean((x/c)²)+ε/c²)` — keeping every intermediate
    /// representable. Deliberately NOT computed via f32 casts: on burn 0.21 the
    /// wgpu **f32** kernels were the numerically broken ones on Metal
    /// (NaN/corruption; see `examples/grad_compare.rs`), while the f16 kernels
    /// verified against CPU ground truth. The f32/f64 path is the
    /// literal formula, byte-identical to the parity goldens.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let gain = (self.scale.val() + 1.0).unsqueeze::<D>();
        if x.dtype() == DType::F16 {
            // Constant-inner-scale variance — exact algebra
            // `mean(x²) = mean((x/16)²)·256`: the literal x² overflows f16
            // for |x| > ~256 and Qwen-family activations carry outlier
            // channels to ~600 (observed on real Krea-2-Raw), while
            // (600/16)² ≈ 1400 is comfortably representable. A CONSTANT
            // scale keeps the backward free of data-dependent amplifiers
            // (a row-max prescale was tried and its max/clamp backward
            // NaN'd under loss scaling). ε is raised to the smallest
            // f16 NORMAL value: the true 1e-5 is subnormal, and GPU
            // flush-to-zero would turn an all-zero row's `0/√(0+ε)` into
            // 0/0 = NaN. Not an f32-cast island, for the reason in the doc
            // comment above.
            const C: f32 = 16.0;
            let variance = (x.clone() / C).powi_scalar(2).mean_dim(D - 1) * (C * C);
            x / (variance + 6.1e-5).sqrt() * gain
        } else {
            let variance = x.clone().powi_scalar(2).mean_dim(D - 1);
            x / (variance + 1e-5).sqrt() * gain
        }
    }
}

/// The q/k pre-RoPE norms (`QKNorm`), each over `head_dim`.
#[derive(Module, Debug)]
pub struct QkNorm {
    /// Query norm.
    pub qnorm: ZRmsNorm,
    /// Key norm.
    pub knorm: ZRmsNorm,
}

/// Per-token RoPE tables: `(cos, sin)`, each `[b, l, head_dim / 2]`, built
/// from 3-axis integer positions with per-axis frequency bands (computed in
/// f64, like the reference).
#[derive(Debug, Clone)]
pub struct RopeTables {
    /// Cosine table.
    pub cos: Tensor<3>,
    /// Sine table.
    pub sin: Tensor<3>,
}

/// The 3-axis token positions `[b, l, 3]` of a combined text+image sequence.
///
/// They stay in host memory: [`rope_tables`] is their only consumer and
/// computes on the host, so a device tensor would have to be read back in every
/// forward, where a failed allocation could only panic (#311).
#[derive(Debug, Clone, PartialEq)]
pub struct Positions {
    values: Vec<f32>,
    batch: usize,
    len: usize,
}

impl Positions {
    /// Wrap row-major `[batch, len, 3]` values.
    ///
    /// # Panics
    ///
    /// If `values` does not hold `batch * len * 3` elements.
    pub fn new(values: Vec<f32>, [batch, len]: [usize; 2]) -> Self {
        assert_eq!(
            values.len(),
            batch * len * 3,
            "positions for [{batch}, {len}, 3]"
        );
        Self { values, batch, len }
    }

    /// `[batch, len, 3]`.
    pub fn dims(&self) -> [usize; 3] {
        [self.batch, self.len, 3]
    }

    /// The row-major values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Append `extra` tokens at the origin to every row.
    fn pad(self, extra: usize) -> Self {
        let len = self.len + extra;
        let mut values = Vec::with_capacity(self.batch * len * 3);
        for row in 0..self.batch {
            let start = row * self.len * 3;
            values.extend_from_slice(&self.values[start..start + self.len * 3]);
            values.resize((row + 1) * len * 3, 0.0);
        }
        Self::new(values, [self.batch, len])
    }
}

/// Build [`RopeTables`] from `pos` for a head dim split across
/// [`MmditConfig::rope_axes`].
pub fn rope_tables(pos: &Positions, head_dim: usize, theta: f64, device: &Device) -> RopeTables {
    let [b, l, _] = pos.dims();
    let axes = MmditConfig::rope_axes(head_dim);
    let pos = pos.values();

    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(b * l * half);
    let mut sin = Vec::with_capacity(b * l * half);
    for token in 0..b * l {
        for (axis, &dim) in axes.iter().enumerate() {
            let p = pos[token * 3 + axis] as f64;
            for j in 0..dim / 2 {
                let omega = theta.powf(-2.0 * j as f64 / dim as f64);
                let angle = p * omega;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    RopeTables {
        cos: Tensor::from_data(TensorData::new(cos, [b, l, half]), device),
        sin: Tensor::from_data(TensorData::new(sin, [b, l, half]), device),
    }
}

/// Apply consecutive-pair rotation RoPE to `[b, heads, l, head_dim]`:
/// for each pair `(x₀, x₁)`, `x₀' = cos·x₀ − sin·x₁`, `x₁' = sin·x₀ + cos·x₁`.
fn apply_rope(x: Tensor<4>, tables: &RopeTables) -> Tensor<4> {
    let [b, h, l, hd] = x.dims();
    let half = hd / 2;
    let pairs = x.reshape([b, h, l, half, 2]);
    let x0 = pairs.clone().narrow(4, 0, 1);
    let x1 = pairs.narrow(4, 1, 1);
    // [b, l, half] -> [b, 1, l, half, 1], broadcast over heads and the pair.
    let cos = tables.cos.clone().reshape([b, 1, l, half, 1]);
    let sin = tables.sin.clone().reshape([b, 1, l, half, 1]);
    let y0 = cos.clone() * x0.clone() - sin.clone() * x1.clone();
    let y1 = sin * x0 + cos * x1;
    cat(vec![y0, y1], 4).reshape([b, h, l, hd])
}

/// A frozen quantized replacement for a base [`Linear`] at a trunk site (int8
/// `Q8S` or int4 `Q4S`, per [`Mmdit::into_quantized`]'s chosen scheme).
///
/// The weight is a sequence of burn-native `QFloat` row-chunk tensors in
/// **file layout `[d_out, d_in]`** that **concatenate along `d_out` in
/// order** (single-chunk for any weight at/below the #128 dequant-chunk
/// threshold; never transposed) — the layout
/// [`quant_matmul_t`](crate::quant::QuantBackend::quant_matmul_t) consumes.
/// burn's `Linear` stores its weight `[d_in, d_out]` and computes `x·W`;
/// [`Mmdit::into_quantized`] transposes to `[d_out, d_in]` before quantizing,
/// and [`BaseLinear::forward`] restores `x·W` as `x · dequant(wq)ᵀ`, so a
/// quantized site equals its plain twin up to the scheme's quant error.
#[derive(Module, Debug)]
pub struct QuantLinear {
    /// Frozen quantized weight in FILE layout `[d_out, d_in]` (`QFloat`
    /// primitives; never transposed, never receives a gradient — the quant op
    /// treats it as a constant), stored as **row chunks along `d_out`** that
    /// concatenate in order (#128): chunk `i` holds rows
    /// `[sum(rows[..i]) .. sum(rows[..=i]))` of the full weight, per
    /// [`dequant_chunk_rows`](crate::quant::dequant_chunk_rows). A weight at
    /// or below the chunk threshold is a single chunk (byte-identical to the
    /// pre-#128 unchunked layout). Chunking caps the per-matmul f32 dequant
    /// transient — forward and backward — at one chunk instead of one full
    /// weight (the ADR-0005 backward working-set fix).
    pub weight: Vec<Param<Tensor<2>>>,
    /// Optional bias `[d_out]`, kept in full precision (never quantized).
    pub bias: Option<Param<Tensor<1>>>,
}

impl QuantLinear {
    /// Dequantize every row chunk and concatenate back into the full
    /// `[d_out, d_in]` f32 weight. **Diagnostics only** (e.g. the dequant-error
    /// sampling in `examples/quant_probe.rs`) — it materializes exactly the
    /// full-weight f32 transient the chunked forward exists to avoid.
    pub fn dequantized_weight(&self) -> Tensor<2> {
        let mut chunks: Vec<Tensor<2>> = self.weight.iter().map(|w| w.val().dequantize()).collect();
        if chunks.len() == 1 {
            chunks.pop().expect("QuantLinear holds at least one chunk")
        } else {
            cat(chunks, 0)
        }
    }
}

/// The frozen base linear at an injectable site: either the plain loaded
/// [`Linear`] (the default — byte-identical to pre-quant behavior) or its
/// quantized [`QuantLinear`] twin. The M6 LoRA adapter attaches on top of
/// *this* output at [`site`], unaffected by which arm is active — quantizing
/// the base does not disturb the attach seam.
#[derive(Module, Debug)]
pub enum BaseLinear {
    /// The plain, full-precision loaded linear.
    Plain(Linear),
    /// A quantized frozen linear (the memory knob for the ~12B base — int8 or
    /// int4).
    Quant(QuantLinear),
}

impl BaseLinear {
    /// The inner plain [`Linear`], for tests/diagnostics that read the base
    /// weight directly. Panics on the `Quant` arm — a low-traffic accessor,
    /// not a hot path.
    pub fn as_plain(&self) -> &Linear {
        match self {
            BaseLinear::Plain(lin) => lin,
            BaseLinear::Quant(_) => {
                panic!("BaseLinear::as_plain called on a quantized (Quant) site")
            }
        }
    }
}

impl BaseLinear {
    /// Forward through whichever arm is active — a numerical drop-in for
    /// [`Linear::forward`] up to the scheme's quant error. `Plain` delegates
    /// directly;
    /// `Quant` flattens the leading dims to a `[n, d_in]` matrix (mirroring
    /// burn `Linear`'s own batch-flatten), runs the weight-as-constant
    /// [`quant_matmul_t`](crate::quant::QuantBackend::quant_matmul_t)
    /// (`x · dequant(wq)ᵀ`), adds the broadcast bias, and reshapes back with
    /// `d_out` as the last dimension.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self {
            BaseLinear::Plain(lin) => lin.forward(x),
            BaseLinear::Quant(q) => {
                let mut out_dims = x.dims();
                let d_in = out_dims[D - 1];
                let n: usize = out_dims[..D - 1].iter().product();
                let x2 = x.reshape([n, d_in]);
                // Single chunk (the default for every weight at/below the
                // chunk threshold): exactly the pre-#128 op sequence — one
                // matmul, no cat. Multi-chunk: one weight-as-constant matmul
                // per row chunk (each dequantizing only its own chunk-sized
                // f32 transient, forward AND backward), concatenated along
                // the output dim — chunks concatenate along d_out in order.
                let mut y = if let [only] = q.weight.as_slice() {
                    let wq = only.val(); // file layout [d_out, d_in]
                    crate::quant::quant_matmul_t(x2, &wq) // [n, d_out]
                } else {
                    let ys: Vec<Tensor<2>> = q
                        .weight
                        .iter()
                        .map(|w| {
                            let wq = w.val(); // [rows_i, d_in]
                            crate::quant::quant_matmul_t(x2.clone(), &wq) // [n, rows_i]
                        })
                        .collect();
                    cat(ys, 1) // [n, d_out]
                };
                let d_out = y.dims()[1];
                if let Some(bias) = &q.bias {
                    y = y + bias.val().reshape([1, d_out]);
                }
                out_dims[D - 1] = d_out;
                y.reshape(out_dims)
            }
        }
    }
}

/// A denoiser whose frozen base
/// [`load_quant_module`](crate::diffusion_trainer::load_quant_module) can
/// quantize from a checkpoint, one tensor at a time.
pub trait QuantizableBase: ModuleSnapshot {
    /// Every base linear the model's `into_quantized` visits, with its module
    /// path. A checkpoint weight is looked up as `{path}.weight`.
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)>;

    /// Bring a checkpoint's tensors to this model's layout before their keys
    /// are remapped. They are lazy, and have to stay lazy: the file is larger
    /// than the memory the loader may use.
    fn adapt_checkpoint(tensors: Vec<PackTensor>) -> anyhow::Result<Vec<PackTensor>> {
        Ok(tensors)
    }
}

impl QuantizableBase for Mmdit {
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        Mmdit::all_base_linears_mut(self)
    }
}

/// Run a base linear at an injectable site, adding any adapter registered for
/// `path` (the M6 attach seam; `None` is the plain loaded forward). `base`
/// carries whichever precision the frozen weight has — the seam is identical
/// for [`BaseLinear::Plain`] and [`BaseLinear::Quant`].
pub(crate) fn site<const D: usize>(
    adapters: Option<&LoraAdapters>,
    path: &str,
    base: &BaseLinear,
    x: Tensor<D>,
) -> Tensor<D> {
    match adapters {
        Some(a) => a.apply(path, x.clone(), base.forward(x)),
        None => base.forward(x),
    }
}

/// The gated-sigmoid GQA attention (`mmdit.py`'s `Attention`).
#[derive(Module, Debug)]
pub struct MmditAttention {
    /// Query projection.
    pub wq: BaseLinear,
    /// Key projection (KV heads wide).
    pub wk: BaseLinear,
    /// Value projection (KV heads wide).
    pub wv: BaseLinear,
    /// The sigmoid gate projection (`dim → dim`), from the block input.
    pub gate: BaseLinear,
    /// Output projection.
    pub wo: BaseLinear,
    /// Pre-RoPE q/k norms.
    pub qknorm: QkNorm,
    /// Query-head count.
    #[module(skip)]
    pub heads: usize,
    /// KV-head count.
    #[module(skip)]
    pub kvheads: usize,
}

impl MmditAttention {
    fn init(dim: usize, heads: usize, kvheads: usize, device: &Device) -> Self {
        let head_dim = dim / heads;
        let lin = |d_in: usize, d_out: usize| {
            BaseLinear::Plain(LinearConfig::new(d_in, d_out).with_bias(false).init(device))
        };
        Self {
            wq: lin(dim, head_dim * heads),
            wk: lin(dim, head_dim * kvheads),
            wv: lin(dim, head_dim * kvheads),
            gate: lin(dim, dim),
            wo: lin(dim, dim),
            qknorm: QkNorm {
                qnorm: ZRmsNorm::init(head_dim, device),
                knorm: ZRmsNorm::init(head_dim, device),
            },
            heads,
            kvheads,
        }
    }
}

impl MmditAttention {
    /// `x` is `[b, l, dim]`; `rope` is `None` in the text-fusion blocks;
    /// `mask` the additive `[b, 1, l, l]` attention mask. `adapters`/`prefix`
    /// route the projections through injected LoRA deltas.
    fn forward(
        &self,
        x: Tensor<3>,
        rope: Option<&RopeTables>,
        mask: Option<Tensor<4>>,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let [b, l, dim] = x.dims();
        let (heads, kv) = (self.heads, self.kvheads);
        let hd = dim / heads;

        let split = |t: Tensor<3>, n: usize| t.reshape([b, l, n, hd]).swap_dims(1, 2);
        let q = split(
            site(adapters, &format!("{prefix}.wq"), &self.wq, x.clone()),
            heads,
        );
        let k = split(
            site(adapters, &format!("{prefix}.wk"), &self.wk, x.clone()),
            kv,
        );
        let v = split(
            site(adapters, &format!("{prefix}.wv"), &self.wv, x.clone()),
            kv,
        );
        let gate = site(adapters, &format!("{prefix}.gate"), &self.gate, x);

        let q = self.qknorm.qnorm.forward(q);
        let k = self.qknorm.knorm.forward(k);
        let (q, k) = match rope {
            Some(tables) => (apply_rope(q, tables), apply_rope(k, tables)),
            None => (q, k),
        };

        // GQA: repeat KV heads over their query groups (HF repeat_kv order).
        let groups = heads / kv;
        let expand_kv = |t: Tensor<4>| {
            t.reshape([b, kv, 1, l, hd])
                .expand([b, kv, groups, l, hd])
                .reshape([b, heads, l, hd])
        };
        let k = expand_kv(k);
        let v = expand_kv(v);

        // Attention scores. On an f16 backend the raw q·k products overflow
        // (post-norm q/k carry ~600-magnitude Qwen outlier channels →
        // products ~3.6e5 > f16 max), so both operands are pre-scaled down
        // and the score rescaled after the reduction — the TRUE scores
        // (observed ≤ ~800 on the real model) fit f16 comfortably; only the
        // intermediates don't. Deliberately NOT an f32-cast island: on burn
        // 0.21 the wgpu f32 kernels were the broken ones on Metal (see
        // `examples/grad_compare.rs`), while all-f16 gradients verified
        // against CPU ground truth. The softmaxed weights are ≤ 1 and the
        // value mix is convex (bounded by max |v|), so the ctx matmul needs
        // no treatment. f32/f64 backends take the literal formula,
        // byte-identical to the parity goldens.
        let scale = (hd as f64).sqrt();
        let mut scores = if q.dtype() == DType::F16 {
            const QC: f64 = 32.0;
            (q / QC)
                .matmul(k.swap_dims(2, 3) / QC)
                .mul_scalar(QC * QC / scale)
        } else {
            q.matmul(k.swap_dims(2, 3)).div_scalar(scale)
        };
        if let Some(m) = mask {
            scores = scores + m;
        }
        let ctx = softmax(scores, 3).matmul(v); // [b, heads, l, hd]
        let merged = ctx.swap_dims(1, 2).reshape([b, l, heads * hd]);

        // The gated-sigmoid: gate the merged attention output, then project.
        site(
            adapters,
            &format!("{prefix}.wo"),
            &self.wo,
            merged * sigmoid(gate),
        )
    }
}

/// The SwiGLU feed-forward (`down(silu(gate(x)) · up(x))`), inner width per
/// [`MmditConfig::swiglu_dim`].
#[derive(Module, Debug)]
pub struct SwiGlu {
    /// Gate projection.
    pub gate: BaseLinear,
    /// Up projection.
    pub up: BaseLinear,
    /// Down projection.
    pub down: BaseLinear,
}

impl SwiGlu {
    fn init(features: usize, multiplier: usize, device: &Device) -> Self {
        let inner = MmditConfig::swiglu_dim(features, multiplier);
        let lin = |d_in: usize, d_out: usize| {
            BaseLinear::Plain(LinearConfig::new(d_in, d_out).with_bias(false).init(device))
        };
        Self {
            gate: lin(features, inner),
            up: lin(features, inner),
            down: lin(inner, features),
        }
    }
}

impl SwiGlu {
    fn forward(&self, x: Tensor<3>, adapters: Option<&LoraAdapters>, prefix: &str) -> Tensor<3> {
        let gated = silu(site(
            adapters,
            &format!("{prefix}.gate"),
            &self.gate,
            x.clone(),
        )) * site(adapters, &format!("{prefix}.up"), &self.up, x);
        site(adapters, &format!("{prefix}.down"), &self.down, gated)
    }
}

/// The per-block learned modulation bias: `tvec + lin`, chunked into
/// pre/post scale, shift, gate (each `[b, 1, features]`).
#[derive(Module, Debug)]
pub struct DoubleSharedModulation {
    /// The learned bias, `[6 · features]`, zero-initialized (the checkpoint's
    /// `blocks.N.mod.lin` — `mod` is a Rust keyword, remapped at load).
    pub lin: Param<Tensor<1>>,
}

impl DoubleSharedModulation {
    /// `tvec` is `[b, 1, 6 · features]` → six `[b, 1, features]` chunks.
    fn forward(&self, tvec: Tensor<3>) -> [Tensor<3>; 6] {
        let f = self.lin.dims()[0] / 6;
        let out = tvec + self.lin.val().unsqueeze::<3>();
        core::array::from_fn(|i| out.clone().narrow(2, i * f, f))
    }
}

/// The output layer's 2-way modulation (`SimpleModulation`).
#[derive(Module, Debug)]
pub struct SimpleModulation {
    /// The learned bias, `[2, features]`, zero-initialized.
    pub lin: Param<Tensor<2>>,
}

impl SimpleModulation {
    /// `t` is `[b, 1, features]` → `(scale, shift)`, each `[b, 1, features]`.
    fn forward(&self, t: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let out = t + self.lin.val().unsqueeze::<3>(); // [b, 2, features]
        (out.clone().narrow(1, 0, 1), out.narrow(1, 1, 1))
    }
}

/// One text-fusion block: plain pre-norm attention + SwiGLU residuals (no
/// RoPE, no modulation).
#[derive(Module, Debug)]
pub struct TextFusionBlock {
    /// Pre-attention norm.
    pub prenorm: ZRmsNorm,
    /// Pre-MLP norm.
    pub postnorm: ZRmsNorm,
    /// The attention (no GQA in the real config: 20/20 heads).
    pub attn: MmditAttention,
    /// The feed-forward.
    pub mlp: SwiGlu,
}

impl TextFusionBlock {
    fn init(dim: usize, heads: usize, kvheads: usize, multiplier: usize, device: &Device) -> Self {
        Self {
            prenorm: ZRmsNorm::init(dim, device),
            postnorm: ZRmsNorm::init(dim, device),
            attn: MmditAttention::init(dim, heads, kvheads, device),
            mlp: SwiGlu::init(dim, multiplier, device),
        }
    }
}

impl TextFusionBlock {
    fn forward(
        &self,
        x: Tensor<3>,
        mask: Option<Tensor<4>>,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let x = x.clone()
            + self.attn.forward(
                self.prenorm.forward(x),
                None,
                mask,
                adapters,
                &format!("{prefix}.attn"),
            );
        x.clone()
            + self
                .mlp
                .forward(self.postnorm.forward(x), adapters, &format!("{prefix}.mlp"))
    }
}

/// The text-fusion transformer: 2 blocks across the conditioner's layer axis
/// (per token), a `Linear(txtlayers → 1)` projector, then 2 blocks along the
/// sequence.
#[derive(Module, Debug)]
pub struct TextFusionTransformer {
    /// The per-token, across-layers blocks.
    pub layerwise_blocks: Vec<TextFusionBlock>,
    /// Collapses the layer axis (`txtlayers → 1`, no bias).
    pub projector: Linear,
    /// The along-sequence refiner blocks.
    pub refiner_blocks: Vec<TextFusionBlock>,
}

impl TextFusionTransformer {
    /// `x` is the conditioner stack `[b, l, txtlayers, txtdim]`; `mask` the
    /// additive text mask `[b, 1, l, l]` (layerwise blocks run unmasked, like
    /// the reference).
    fn forward(&self, x: Tensor<4>, mask: Tensor<4>, adapters: Option<&LoraAdapters>) -> Tensor<3> {
        let [b, l, n, d] = x.dims();
        let mut y = x.reshape([b * l, n, d]);
        for (i, block) in self.layerwise_blocks.iter().enumerate() {
            let prefix = format!("txtfusion.layerwise_blocks.{i}");
            y = block.forward(y, None, adapters, &prefix);
        }
        // [b·l, n, d] -> [b, l, d, n] -> project the layer axis away.
        let y = y.reshape([b, l, n, d]).swap_dims(2, 3);
        let mut y: Tensor<3> = self.projector.forward(y).squeeze_dim(3);
        for (i, block) in self.refiner_blocks.iter().enumerate() {
            let prefix = format!("txtfusion.refiner_blocks.{i}");
            y = block.forward(y, Some(mask.clone()), adapters, &prefix);
        }
        y
    }
}

/// One trunk block: modulated pre-norm attention + SwiGLU residuals.
#[derive(Module, Debug)]
pub struct SingleStreamBlock {
    /// The per-block modulation bias (`mod` in the checkpoint).
    pub modulation: DoubleSharedModulation,
    /// Pre-attention norm.
    pub prenorm: ZRmsNorm,
    /// Pre-MLP norm.
    pub postnorm: ZRmsNorm,
    /// The gated GQA attention.
    pub attn: MmditAttention,
    /// The feed-forward.
    pub mlp: SwiGlu,
}

impl SingleStreamBlock {
    fn init(config: &MmditConfig, device: &Device) -> Self {
        Self {
            modulation: DoubleSharedModulation {
                lin: Param::from_tensor(Tensor::zeros([6 * config.features], device)),
            },
            prenorm: ZRmsNorm::init(config.features, device),
            postnorm: ZRmsNorm::init(config.features, device),
            attn: MmditAttention::init(config.features, config.heads, config.kvheads, device),
            mlp: SwiGlu::init(config.features, config.multiplier, device),
        }
    }
}

impl SingleStreamBlock {
    pub(crate) fn forward(
        &self,
        x: Tensor<3>,
        tvec: Tensor<3>,
        rope: &RopeTables,
        mask: Tensor<4>,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let [prescale, preshift, pregate, postscale, postshift, postgate] =
            self.modulation.forward(tvec);
        let attn_in = (prescale + 1.0) * self.prenorm.forward(x.clone()) + preshift;
        let x = x + pregate
            * self.attn.forward(
                attn_in,
                Some(rope),
                Some(mask),
                adapters,
                &format!("{prefix}.attn"),
            );
        let mlp_in = (postscale + 1.0) * self.postnorm.forward(x.clone()) + postshift;
        x + postgate * self.mlp.forward(mlp_in, adapters, &format!("{prefix}.mlp"))
    }
}

/// The output head: modulated norm + linear back to patch pixels.
#[derive(Module, Debug)]
pub struct LastLayer {
    /// Pre-head norm.
    pub norm: ZRmsNorm,
    /// `features → patch² · channels` (with bias).
    pub linear: Linear,
    /// The 2-way modulation.
    pub modulation: SimpleModulation,
}

impl LastLayer {
    pub(crate) fn forward(&self, x: Tensor<3>, t: Tensor<3>) -> Tensor<3> {
        let (scale, shift) = self.modulation.forward(t);
        let x = (scale + 1.0) * self.norm.forward(x) + shift;
        self.linear.forward(x)
    }
}

/// The timestep MLP (`tmlp`, a `Sequential` in the reference — indices
/// remapped to fields at load).
#[derive(Module, Debug)]
pub struct TimestepMlp {
    /// `tdim → features` (the reference's `tmlp.0`).
    pub fc1: BaseLinear,
    /// `features → features` (`tmlp.2`).
    pub fc2: BaseLinear,
}

/// The modulation projector (`tproj`): GELU then `features → 6·features`.
#[derive(Module, Debug)]
pub struct TimestepProj {
    /// The projection (`tproj.1`).
    pub fc: BaseLinear,
}

/// The fused-text projector (`txtmlp`): norm, up, GELU, out.
#[derive(Module, Debug)]
pub struct TextMlp {
    /// `txtmlp.0` — the zero-centered norm.
    pub norm: ZRmsNorm,
    /// `txtmlp.1` — `txtdim → features`.
    pub fc1: BaseLinear,
    /// `txtmlp.3` — `features → features`.
    pub fc2: BaseLinear,
}

/// The pre-trunk state `prepare_trunk` hands the trunk loop and head — one
/// computation shared byte-identically by `forward_inner` and
/// [`Mmdit::forward_capture`].
struct PreTrunk {
    /// Text + image tokens, concatenated and padded to a multiple of 256.
    combined: Tensor<3>,
    /// The 6-way modulation vector, `[b, 1, 6·features]`.
    tvec: Tensor<3>,
    /// The timestep embedding after `tmlp`, `[b, 1, features]` — the head's
    /// modulation input.
    t_embed: Tensor<3>,
    /// RoPE cos/sin tables over the padded sequence.
    rope: RopeTables,
    /// The additive attention mask, `[b, 1, l, l]`.
    mask4: Tensor<4>,
    txt_len: usize,
    img_len: usize,
    // Trace intermediates (forward_inner's MmditTrace).
    after_first: Tensor<3>,
    after_txtfusion: Tensor<3>,
    after_txtmlp: Tensor<3>,
}

/// Everything [`Mmdit::forward_capture`] records for the #134
/// block-checkpointed backward: each trunk block's input plus the shared
/// per-step constants a block replay needs. All tensors live on the plain
/// inner backend — the memory cost is `blocks.len()` residual-stream tensors
/// (`[b, l, features]`), nothing block-internal.
pub struct TrunkCapture {
    /// The input to trunk block `i` (`block_inputs[i]`), in forward order.
    pub block_inputs: Vec<Tensor<3>>,
    /// The trunk output — the head's input.
    pub x_final: Tensor<3>,
    /// The 6-way modulation vector, shared by every block.
    pub tvec: Tensor<3>,
    /// The timestep embedding after `tmlp` — the head's modulation input.
    pub t_embed: Tensor<3>,
    /// RoPE tables over the padded sequence, shared by every block.
    pub rope: RopeTables,
    /// The additive attention mask, shared by every block.
    pub mask4: Tensor<4>,
    /// Text-token count (the head slices image tokens back out with these).
    pub txt_len: usize,
    /// Image-token count.
    pub img_len: usize,
}

/// Intermediate activations captured by [`Mmdit::forward_trace`], for parity
/// localization. Stages at masked/padded positions are attention garbage by
/// contract — zero them (via the masks) before comparing to a golden.
pub struct MmditTrace {
    /// After the patchified-input projection (`first`).
    pub after_first: Tensor<3>,
    /// The 6-way modulation vector (`tproj` output), `[b, 1, 6·features]`.
    pub tvec: Tensor<3>,
    /// The fused text after [`TextFusionTransformer`], `[b, txtlen, txtdim]`.
    pub after_txtfusion: Tensor<3>,
    /// The fused text projected to trunk width, `[b, txtlen, features]`.
    pub after_txtmlp: Tensor<3>,
    /// The combined (padded-to-256) sequence after trunk block 0.
    pub after_block0: Tensor<3>,
    /// The final velocity prediction over the image tokens,
    /// `[b, img_tokens, patch² · channels]`.
    pub output: Tensor<3>,
}

/// The Krea 2 single-stream MMDiT denoiser.
///
/// Build with [`Mmdit::init`], populate with `burn_store` using
/// [`key_remap`](Self::key_remap) + the `PyTorchToBurnAdapter`, then run
/// [`forward`](Self::forward) (or [`forward_with_adapters`](Self::forward_with_adapters)
/// with an M6 LoRA set injected).
#[derive(Module, Debug)]
pub struct Mmdit {
    /// Patchified-latent input projection (`channels·patch² → features`).
    pub first: Linear,
    /// Timestep MLP.
    pub tmlp: TimestepMlp,
    /// Modulation projector.
    pub tproj: TimestepProj,
    /// The text-fusion transformer.
    pub txtfusion: TextFusionTransformer,
    /// The fused-text projector to trunk width.
    pub txtmlp: TextMlp,
    /// The trunk.
    pub blocks: Vec<SingleStreamBlock>,
    /// The output head.
    pub last: LastLayer,
    /// The architecture — drives the forward, not a loadable parameter.
    #[module(skip)]
    pub config: MmditConfig,
}

impl Mmdit {
    /// Build an MMDiT with placeholder weights of the right shapes, ready to
    /// be overwritten by `load_from`.
    pub fn init(config: MmditConfig, device: &Device) -> Self {
        let f = config.features;
        let lin = |d_in: usize, d_out: usize| LinearConfig::new(d_in, d_out).init(device);
        let lin_nb = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out).with_bias(false).init(device)
        };
        // Quantizable base sites start `Plain` (with bias, like `lin`);
        // `into_quantized` swaps in the quantized (int8/int4) twin.
        let base = |d_in: usize, d_out: usize| BaseLinear::Plain(lin(d_in, d_out));
        let fusion_block = || {
            TextFusionBlock::init(
                config.txtdim,
                config.txtheads,
                config.txtkvheads,
                config.multiplier,
                device,
            )
        };
        Self {
            first: lin(config.channels * config.patch * config.patch, f),
            tmlp: TimestepMlp {
                fc1: base(config.tdim, f),
                fc2: base(f, f),
            },
            tproj: TimestepProj { fc: base(f, 6 * f) },
            txtfusion: TextFusionTransformer {
                layerwise_blocks: vec![fusion_block(), fusion_block()],
                projector: lin_nb(config.txtlayers, 1),
                refiner_blocks: vec![fusion_block(), fusion_block()],
            },
            txtmlp: TextMlp {
                norm: ZRmsNorm::init(config.txtdim, device),
                fc1: base(config.txtdim, f),
                fc2: base(f, f),
            },
            blocks: (0..config.layers)
                .map(|_| SingleStreamBlock::init(&config, device))
                .collect(),
            last: LastLayer {
                norm: ZRmsNorm::init(f, device),
                linear: lin(f, config.patch * config.patch * config.channels),
                modulation: SimpleModulation {
                    lin: Param::from_tensor(Tensor::zeros([2, f], device)),
                },
            },
            config,
        }
    }

    /// The regex → replacement rename pairs mapping checkpoint keys to burn
    /// module paths: the reference's `nn.Sequential` indices and its `mod`
    /// field (a Rust keyword). Everything else loads by name (with the
    /// `PyTorchToBurnAdapter` Linear transpose).
    pub fn key_remap() -> [(&'static str, &'static str); 7] {
        [
            (r"^tmlp\.0\.(weight|bias)$", r"tmlp.fc1.${1}"),
            (r"^tmlp\.2\.(weight|bias)$", r"tmlp.fc2.${1}"),
            (r"^tproj\.1\.(weight|bias)$", r"tproj.fc.${1}"),
            (r"^txtmlp\.0\.scale$", r"txtmlp.norm.scale"),
            (r"^txtmlp\.1\.(weight|bias)$", r"txtmlp.fc1.${1}"),
            (r"^txtmlp\.3\.(weight|bias)$", r"txtmlp.fc2.${1}"),
            (r"\.mod\.lin$", r".modulation.lin"),
        ]
    }

    /// Every injectable LoRA site: the trunk blocks' attention and MLP
    /// projections, advertised to
    /// [`build_adapters`](crate::adapters::build_adapters). Paths mirror the
    /// checkpoint (`blocks.{i}.attn.wq`, …), so a config `targets` pattern
    /// written against the reference naming matches. Pure delegation to
    /// [`MmditConfig::injectable_sites`] — the enumeration is config-derived,
    /// so tooling can list sites without instantiating the model.
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        self.config.injectable_sites()
    }

    /// Replace every frozen-base [`BaseLinear::Plain`] site with its quantized
    /// [`BaseLinear::Quant`] twin (weight-only, per-block symmetric at the given
    /// [`QuantValue`] via
    /// [`quantize_linear_weight_chunked`]) — the memory knob for the
    /// ~12B base (#24 → #96): `Q8S` (int8, ~1/4 of f32) or `Q4S` (int4, ~1/8).
    /// burn's `Linear` stores its weight `[d_in, d_out]` and computes `x·W`; the
    /// quant path wants file layout `[d_out, d_in]` and computes
    /// `x · dequant(wq)ᵀ`, so each weight is **transposed** before quantizing
    /// and the two are numerically equal up to the scheme's quant error (proven
    /// in `tests/quant_mmdit.rs`). The M6 LoRA seam is untouched — adapters
    /// attach on the quantized site's output exactly as on the plain one.
    ///
    /// Delegates to [`into_quantized_chunked`](Self::into_quantized_chunked)
    /// at the default row-chunk threshold
    /// ([`DEFAULT_DEQUANT_CHUNK_MIB`], #128) — byte-identical to the
    /// pre-chunking behavior for any weight at or below the threshold (every
    /// test fixture is).
    ///
    /// A site whose `d_in` is not a multiple of [`QUANT_BLOCK`] is left
    /// `Plain` (the block scheme can't tile it). On the real Krea 2 config
    /// every quantizable site is block-aligned; only tiny fixtures (e.g.
    /// `tmlp.fc1` at `tdim = 16`) keep a stray `Plain` site.
    ///
    /// The trainer calls this on the plain device, where the whole frozen base
    /// lives. The `device` argument is reserved for a future scheme that needs
    /// it (`quantize_dynamic` quantizes on each tensor's own device today).
    pub fn into_quantized(self, value: QuantValue, device: &Device) -> Self {
        self.into_quantized_chunked(value, u64::from(DEFAULT_DEQUANT_CHUNK_MIB) << 20, device)
    }

    /// [`into_quantized`](Self::into_quantized) with an explicit row-chunk
    /// threshold in **bytes** (#128; `0` disables chunking): each quantized
    /// weight whose f32 size exceeds `chunk_bytes` is stored as the row
    /// chunks [`dequant_chunk_rows`](crate::quant::dequant_chunk_rows)
    /// prescribes — a pure function of `(shape, threshold)`, so the streaming
    /// loader (`load_quant_module`) reproduces the same layout when it
    /// overwrites these placeholder weights from a checkpoint. The trainer
    /// threads `compute.dequant_chunk_mib` here.
    pub fn into_quantized_chunked(
        mut self,
        value: QuantValue,
        chunk_bytes: u64,
        _device: &Device,
    ) -> Self {
        for block in &mut self.blocks {
            quantize_attention(&mut block.attn, value, chunk_bytes);
            quantize_swiglu(&mut block.mlp, value, chunk_bytes);
        }
        for block in &mut self.txtfusion.layerwise_blocks {
            quantize_attention(&mut block.attn, value, chunk_bytes);
            quantize_swiglu(&mut block.mlp, value, chunk_bytes);
        }
        for block in &mut self.txtfusion.refiner_blocks {
            quantize_attention(&mut block.attn, value, chunk_bytes);
            quantize_swiglu(&mut block.mlp, value, chunk_bytes);
        }
        quantize_field(&mut self.tmlp.fc1, value, chunk_bytes);
        quantize_field(&mut self.tmlp.fc2, value, chunk_bytes);
        quantize_field(&mut self.tproj.fc, value, chunk_bytes);
        quantize_field(&mut self.txtmlp.fc1, value, chunk_bytes);
        quantize_field(&mut self.txtmlp.fc2, value, chunk_bytes);
        self
    }

    /// Every injectable trunk site paired with its checkpoint-key base path
    /// (`blocks.{i}.attn.wq`, …) as a mutable handle — the same paths and
    /// order [`injectable_sites`](Self::injectable_sites) advertises (pinned
    /// by `tests/quant_mmdit.rs`). PR-B3's streaming loader fills each site
    /// from a checkpoint through this handle.
    pub fn base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        let mut out: Vec<(String, &mut BaseLinear)> = Vec::with_capacity(self.blocks.len() * 7);
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            let SingleStreamBlock { attn, mlp, .. } = block;
            out.push((format!("{p}.attn.wq"), &mut attn.wq));
            out.push((format!("{p}.attn.wk"), &mut attn.wk));
            out.push((format!("{p}.attn.wv"), &mut attn.wv));
            out.push((format!("{p}.attn.wo"), &mut attn.wo));
            out.push((format!("{p}.mlp.gate"), &mut mlp.gate));
            out.push((format!("{p}.mlp.up"), &mut mlp.up));
            out.push((format!("{p}.mlp.down"), &mut mlp.down));
        }
        out
    }

    /// **Every** quantizable frozen-base [`BaseLinear`] site paired with its
    /// remapped-checkpoint-key path — the superset of
    /// [`base_linears_mut`](Self::base_linears_mut) that PR-B3's streaming
    /// quantized loader must overwrite.
    ///
    /// [`base_linears_mut`](Self::base_linears_mut) advertises only the
    /// LoRA-*injectable* trunk subset
    /// ([`injectable_sites`](Self::injectable_sites): 7 sites per trunk block,
    /// **no** `attn.gate`), because that is the surface adapters attach to. But
    /// [`into_quantized`](Self::into_quantized) quantizes every base linear —
    /// the trunk blocks' `attn.gate` too, plus the four text-fusion blocks and
    /// the `tmlp`/`tproj`/`txtmlp` projections — so a loader that fills the
    /// int8 weights from a checkpoint must enumerate **all** of them, or those
    /// `Quant` sites keep their placeholder random weights (a silent,
    /// catastrophic load bug on the real model, where every base linear is
    /// block-aligned and therefore quantized). This is that enumeration; its
    /// order mirrors `into_quantized`'s traversal and its coverage is pinned
    /// against `into_quantized` in `tests/quant_mmdit.rs`.
    ///
    /// Keys are **remapped module paths** (post-[`key_remap`](Self::key_remap)):
    /// `blocks.{i}.attn.gate`, `txtfusion.layerwise_blocks.{i}.mlp.up`,
    /// `tmlp.fc1`, `tproj.fc`, `txtmlp.fc2`, … — the keys a checkpoint snapshot
    /// carries once [`key_remap`](Self::key_remap) has been applied, so the
    /// loader looks up `{path}.weight` directly.
    pub fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        // Push an attention block's five projections (wq, wk, wv, gate, wo) —
        // the order `quantize_attention` uses. Disjoint field reborrows of the
        // `&mut attn`, exactly as `base_linears_mut` does inline.
        fn push_attn<'a>(
            out: &mut Vec<(String, &'a mut BaseLinear)>,
            prefix: &str,
            attn: &'a mut MmditAttention,
        ) {
            out.push((format!("{prefix}.attn.wq"), &mut attn.wq));
            out.push((format!("{prefix}.attn.wk"), &mut attn.wk));
            out.push((format!("{prefix}.attn.wv"), &mut attn.wv));
            out.push((format!("{prefix}.attn.gate"), &mut attn.gate));
            out.push((format!("{prefix}.attn.wo"), &mut attn.wo));
        }
        // Push a SwiGLU's three projections (gate, up, down) —
        // `quantize_swiglu`'s order.
        fn push_swiglu<'a>(
            out: &mut Vec<(String, &'a mut BaseLinear)>,
            prefix: &str,
            mlp: &'a mut SwiGlu,
        ) {
            out.push((format!("{prefix}.mlp.gate"), &mut mlp.gate));
            out.push((format!("{prefix}.mlp.up"), &mut mlp.up));
            out.push((format!("{prefix}.mlp.down"), &mut mlp.down));
        }

        let mut out: Vec<(String, &mut BaseLinear)> = Vec::new();
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            let SingleStreamBlock { attn, mlp, .. } = block;
            push_attn(&mut out, &p, attn);
            push_swiglu(&mut out, &p, mlp);
        }
        for (i, block) in self.txtfusion.layerwise_blocks.iter_mut().enumerate() {
            let p = format!("txtfusion.layerwise_blocks.{i}");
            let TextFusionBlock { attn, mlp, .. } = block;
            push_attn(&mut out, &p, attn);
            push_swiglu(&mut out, &p, mlp);
        }
        for (i, block) in self.txtfusion.refiner_blocks.iter_mut().enumerate() {
            let p = format!("txtfusion.refiner_blocks.{i}");
            let TextFusionBlock { attn, mlp, .. } = block;
            push_attn(&mut out, &p, attn);
            push_swiglu(&mut out, &p, mlp);
        }
        out.push(("tmlp.fc1".to_string(), &mut self.tmlp.fc1));
        out.push(("tmlp.fc2".to_string(), &mut self.tmlp.fc2));
        out.push(("tproj.fc".to_string(), &mut self.tproj.fc));
        out.push(("txtmlp.fc1".to_string(), &mut self.txtmlp.fc1));
        out.push(("txtmlp.fc2".to_string(), &mut self.txtmlp.fc2));
        out
    }
}

/// Quantize one base site in place: a block-aligned [`BaseLinear::Plain`]
/// becomes its [`BaseLinear::Quant`] twin at the given [`QuantValue`] (the
/// `[d_in, d_out]` Linear weight transposed to file layout `[d_out, d_in]`,
/// then [`quantize_linear_weight_chunked`] under the row-chunk threshold);
/// a `Quant` arm, or a `Plain` whose `d_in` is not a multiple of
/// [`QUANT_BLOCK`], is left untouched.
pub(crate) fn quantize_field(base: &mut BaseLinear, value: QuantValue, chunk_bytes: u64) {
    let BaseLinear::Plain(lin) = base else {
        return;
    };
    let [d_in, _d_out] = lin.weight.dims();
    if !d_in.is_multiple_of(QUANT_BLOCK) {
        return;
    }
    let chunks = quantize_linear_weight_chunked(lin.weight.val().transpose(), value, chunk_bytes);
    let bias = lin.bias.clone();
    *base = BaseLinear::Quant(QuantLinear {
        weight: chunks.into_iter().map(Param::from_tensor).collect(),
        bias,
    });
}

/// Quantize an attention block's five projections in place.
fn quantize_attention(attn: &mut MmditAttention, value: QuantValue, chunk_bytes: u64) {
    quantize_field(&mut attn.wq, value, chunk_bytes);
    quantize_field(&mut attn.wk, value, chunk_bytes);
    quantize_field(&mut attn.wv, value, chunk_bytes);
    quantize_field(&mut attn.gate, value, chunk_bytes);
    quantize_field(&mut attn.wo, value, chunk_bytes);
}

/// Quantize a SwiGLU's three projections in place.
fn quantize_swiglu(mlp: &mut SwiGlu, value: QuantValue, chunk_bytes: u64) {
    quantize_field(&mut mlp.gate, value, chunk_bytes);
    quantize_field(&mut mlp.up, value, chunk_bytes);
    quantize_field(&mut mlp.down, value, chunk_bytes);
}

impl Mmdit {
    /// Denoise: `img` is the pre-patchified latent tokens
    /// `[b, img_tokens, channels·patch²]`, `context` the M10 conditioner
    /// stack `[b, txtlen, txtlayers, txtdim]`, `t` the per-sample timesteps
    /// `[b]`, `pos` the 3-axis positions `[b, txtlen + img_tokens, 3]`
    /// (text at the origin, image on the patch grid), and `mask` the 0/1
    /// key mask over the combined sequence. Returns the velocity prediction
    /// `[b, img_tokens, channels·patch²]`.
    pub fn forward(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
    ) -> Tensor<3> {
        self.forward_inner(img, context, t, pos, mask, None).output
    }

    /// [`forward`](Self::forward) with the name-keyed M6 LoRA set injected at
    /// every matching trunk site. Zero-initialized deltas make this
    /// bit-identical to the plain forward — the free attach-integrity check.
    pub fn forward_with_adapters(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
        adapters: &LoraAdapters,
    ) -> Tensor<3> {
        self.forward_inner(img, context, t, pos, mask, Some(adapters))
            .output
    }

    /// [`forward`](Self::forward) capturing localizing intermediates.
    pub fn forward_trace(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
    ) -> MmditTrace {
        self.forward_inner(img, context, t, pos, mask, None)
    }

    /// Everything the trunk and head consume, computed once before the block
    /// loop (a pure extraction of `forward_inner`'s pre-trunk stages so the
    /// #134 capture path can share them byte-identically).
    fn prepare_trunk(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
        adapters: Option<&LoraAdapters>,
    ) -> PreTrunk {
        let device = img.device();
        let [b, imglen, _] = img.dims();
        let txtlen = context.dims()[1];
        let gelu = Gelu::new_approximate();

        // 1. Patch tokens into the trunk width.
        let img = self.first.forward(img);
        let after_first = img.clone();

        // 2. Timestep embedding -> per-sample [b, 1, features] -> 6-way vec.
        let t = temb(t, self.config.tdim, &device);
        let t = gelu.forward(site(adapters, "tmlp.fc1", &self.tmlp.fc1, t));
        let t = site(adapters, "tmlp.fc2", &self.tmlp.fc2, t);
        let tvec = gelu.forward(t.clone());
        let tvec = site(adapters, "tproj.fc", &self.tproj.fc, tvec);

        // 3. Fuse the 12-layer conditioner stack, then project to trunk width.
        let txtmask = mask.clone().narrow(1, 0, txtlen);
        let after_txtfusion =
            self.txtfusion
                .forward(context, additive_mask(txtmask, &device), adapters);
        let txt = self.txtmlp.norm.forward(after_txtfusion.clone());
        let txt = gelu.forward(site(adapters, "txtmlp.fc1", &self.txtmlp.fc1, txt));
        let after_txtmlp = site(adapters, "txtmlp.fc2", &self.txtmlp.fc2, txt);

        // 4. Concatenate text + image and zero-pad to a multiple of 256
        // (mask false, positions zero), exactly like the reference.
        let mut combined = cat(vec![after_txtmlp.clone(), img], 1);
        let mut mask = mask;
        let mut pos = pos;
        let fulllen = combined.dims()[1];
        assert_eq!(pos.dims(), [b, fulllen, 3], "one position per token");
        let padlen = fulllen.div_ceil(SEQUENCE_PAD) * SEQUENCE_PAD - fulllen;
        if padlen > 0 {
            let f = self.config.features;
            combined = cat(vec![combined, Tensor::zeros([b, padlen, f], &device)], 1);
            mask = cat(vec![mask, Tensor::zeros([b, padlen], &device)], 1);
            pos = pos.pad(padlen);
        }

        let mask4 = additive_mask(mask, &device);
        let rope = rope_tables(&pos, self.config.head_dim(), self.config.theta, &device);

        PreTrunk {
            combined,
            tvec,
            t_embed: t,
            rope,
            mask4,
            txt_len: txtlen,
            img_len: imglen,
            after_first,
            after_txtfusion,
            after_txtmlp,
        }
    }

    fn forward_inner(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
        adapters: Option<&LoraAdapters>,
    ) -> MmditTrace {
        let pre = self.prepare_trunk(img, context, t, pos, mask, adapters);
        let mut combined = pre.combined;

        // 5. The trunk.
        let mut after_block0 = combined.clone();
        for (i, block) in self.blocks.iter().enumerate() {
            combined = block.forward(
                combined,
                pre.tvec.clone(),
                &pre.rope,
                pre.mask4.clone(),
                adapters,
                &format!("blocks.{i}"),
            );
            if i == 0 {
                after_block0 = combined.clone();
            }
        }

        // 6. Head, then slice the image tokens back out.
        let final_ = self.last.forward(combined, pre.t_embed);
        let output = final_.narrow(1, pre.txt_len, pre.img_len);

        MmditTrace {
            after_first: pre.after_first,
            tvec: pre.tvec,
            after_txtfusion: pre.after_txtfusion,
            after_txtmlp: pre.after_txtmlp,
            after_block0,
            output,
        }
    }

    /// The #134 capture forward: run the pre-trunk stages and the trunk
    /// exactly as [`forward_with_adapters`] would, but **record each block's
    /// input** and stop before the head. The block-checkpointed trainer path
    /// (`block_ckpt::checkpointed_step`) runs this on the plain inner backend
    /// — no autodiff graph exists during the trunk, so nothing is pinned —
    /// then replays single blocks on small standalone graphs in backward.
    pub fn forward_capture(
        &self,
        img: Tensor<3>,
        context: Tensor<4>,
        t: Tensor<1>,
        pos: Positions,
        mask: Tensor<2>,
        adapters: Option<&LoraAdapters>,
    ) -> TrunkCapture {
        let pre = self.prepare_trunk(img, context, t, pos, mask, adapters);
        let mut x = pre.combined;
        let mut block_inputs = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            block_inputs.push(x.clone());
            x = block.forward(
                x,
                pre.tvec.clone(),
                &pre.rope,
                pre.mask4.clone(),
                adapters,
                &format!("blocks.{i}"),
            );
        }
        TrunkCapture {
            block_inputs,
            x_final: x,
            tvec: pre.tvec,
            t_embed: pre.t_embed,
            rope: pre.rope,
            mask4: pre.mask4,
            txt_len: pre.txt_len,
            img_len: pre.img_len,
        }
    }
}

/// The symmetric additive attention mask: `MASK_NEG` wherever the query⊗key
/// outer product of the 0/1 key mask is 0 (the reference's `_mask` with bool
/// semantics folded into an additive form).
fn additive_mask(mask: Tensor<2>, _device: &Device) -> Tensor<4> {
    let [b, l] = mask.dims();
    let outer = mask.clone().reshape([b, 1, l, 1]) * mask.reshape([b, 1, 1, l]);
    (-outer + 1.0) * MASK_NEG
}

/// The sinusoidal timestep embedding (`temb`): cos-first, period 1e4, the
/// timestep scaled ×1000, shaped `[b, 1, dim]` so downstream modulation
/// broadcasts per sample.
fn temb(t: Tensor<1>, dim: usize, device: &Device) -> Tensor<3> {
    let b = t.dims()[0];
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|j| (-(1e4f64.ln()) * j as f64 / half as f64).exp() as f32)
        .collect();
    let freqs =
        Tensor::<1>::from_data(TensorData::new(freqs, [half]), device).reshape([1, 1, half]);
    let args = t.mul_scalar(1e3).reshape([b, 1, 1]) * freqs;
    cat(vec![args.clone().cos(), args.sin()], 2)
}

/// The token geometry a square `resolution` implies, derived from the config
/// alone — no image, no latent, no model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenGeometry {
    /// Latent side in pixels: `resolution / vae_compression`.
    pub latent: usize,
    /// Image tokens the patch grid yields: `(latent / patch)²`.
    pub image_tokens: usize,
    /// What the trunk actually attends over: image tokens plus the fixed
    /// caption block, padded up to [`SEQUENCE_PAD`].
    pub sequence_len: usize,
}

/// Derive [`TokenGeometry`] for a square bucket at `resolution`.
///
/// This is the one home of the derivation. It is exact rather than an upper
/// bound because the caption side is *fixed*, not merely capped:
/// `Qwen3VlConditioner::tokenize` truncates **and** right-pads every caption
/// to the same budget, so `caption_tokens` is what every batch contributes
/// regardless of what the captions say (ADR-0008, "Sequence length is not
/// proportional to pixel area").
///
/// Deliberately **not** variant-aware: `vae_compression`, `patch` and
/// `caption_tokens` are parameters so the one caller that models image tokens
/// only ([`StepWork::for_config`](crate::bench::StepWork::for_config), which
/// reports `seq_len_source=derived_image_only`) can keep its contract by
/// passing `caption_tokens: 0`, and so a variant whose VAE is not f8 cannot
/// be silently given Krea 2's downsample.
///
/// No `max(1)` anywhere: a resolution too small to make a single token
/// derives zero, and `for_config` relies on seeing that zero to refuse a
/// degenerate denominator rather than print a fabricated one.
pub fn token_geometry(
    resolution: u32,
    vae_compression: usize,
    patch: usize,
    caption_tokens: usize,
) -> TokenGeometry {
    let latent = (resolution as usize) / vae_compression;
    let image_tokens = (latent / patch).pow(2);
    let combined = image_tokens + caption_tokens;
    TokenGeometry {
        latent,
        image_tokens,
        sequence_len: combined.div_ceil(SEQUENCE_PAD) * SEQUENCE_PAD,
    }
}

/// Patchify a latent `[b, c, h, w]` into MMDiT image tokens
/// `[b, (h/p)·(w/p), c·p²]` — `sampling.py`'s
/// `rearrange("b c (h ph) (w pw) -> b (h w) (c ph pw)")`, channel-major
/// within each patch. `h`/`w` must divide by `patch`.
pub fn patchify(latent: Tensor<4>, patch: usize) -> Tensor<3> {
    let [b, c, h, w] = latent.dims();
    assert!(
        h.is_multiple_of(patch) && w.is_multiple_of(patch),
        "latent {h}x{w} not divisible by patch {patch}"
    );
    let (gh, gw) = (h / patch, w / patch);
    latent
        .reshape([b, c, gh, patch, gw, patch])
        .permute([0, 2, 4, 1, 3, 5]) // [b, gh, gw, c, p, p]
        .reshape([b, gh * gw, c * patch * patch])
}

/// The inverse of [`patchify`]: image tokens `[b, gh·gw, c·p²]` back to the
/// latent `[b, c, gh·p, gw·p]`.
pub fn unpatchify(tokens: Tensor<3>, [gh, gw]: [usize; 2], patch: usize) -> Tensor<4> {
    let [b, len, width] = tokens.dims();
    assert_eq!(len, gh * gw, "{len} tokens do not fill a {gh}x{gw} grid");
    let c = width / (patch * patch);
    tokens
        .reshape([b, gh, gw, c, patch, patch])
        .permute([0, 3, 1, 4, 2, 5]) // [b, c, gh, p, gw, p]
        .reshape([b, c, gh * patch, gw * patch])
}

/// The Krea 2 position grid for a combined text+image sequence
/// (`sampling.py`'s `prepare()`): text tokens all at the origin `(0, 0, 0)`,
/// image tokens at `(0, row, col)` on the `gh × gw` patch grid. Returns
/// `[batch, txt_len + gh·gw, 3]`.
pub fn krea2_positions(txt_len: usize, gh: usize, gw: usize, batch: usize) -> Positions {
    let len = txt_len + gh * gw;
    let mut pos = vec![0.0f32; len * 3];
    for row in 0..gh {
        for col in 0..gw {
            let token = txt_len + row * gw + col;
            pos[token * 3 + 1] = row as f32;
            pos[token * 3 + 2] = col as f32;
        }
    }
    Positions::new(pos.repeat(batch), [batch, len])
}

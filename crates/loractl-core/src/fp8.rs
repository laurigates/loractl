//! Scaled-fp8 (e4m3fn) safetensors loading — the custom snapshot source for
//! ComfyUI-style fp8 repacks of the Krea 2 denoiser (milestone 15, #82).
//!
//! burn-store's safetensors dtype map has no `F8_E4M3` arm: an fp8 tensor
//! errors while the store reads the file (`safetensor_dtype_to_burn`) *before*
//! any `ModuleAdapter` runs, and burn's `DType` has no fp8 variant to map to. So
//! this module bypasses only that step: it mmaps the file with the
//! `safetensors` crate (which parses `Dtype::F8_E4M3`), pairs each fp8 weight
//! with its `<name>_scale` sidecar, and yields lazily-dequantizing **f32**
//! tensors ([`PackTensor`], burn-store's transport type). Everything downstream
//! — `KeyRemapper::remap`, the `PyTorchToBurnAdapter` linear transpose, the
//! float cast, `module.apply` — is the exact machinery
//! `SafetensorsStore::apply_to` uses, reused by the trainer's fp8 load path.
//!
//! Memory: one `Arc<Mmap>` shared by every closure; each closure holds the byte
//! range of its tensor and materializes exactly one f32 tensor when the applier
//! asks. Peak stays ≈ the resident module + one tensor (plus its lazy transpose
//! copy inside `PyTorchToBurnAdapter`). The dequant splits one tensor across the
//! rayon pool, all writing into that tensor's single buffer, so more threads do
//! not mean more f32 copies.
//!
//! The same loader reads ComfyUI's int8 ConvRot layers (`I8` weights that
//! burn-store would load as raw integers); their format and dequantization are
//! in [`crate::convrot`].

use crate::convrot::Layers;
use anyhow::{Context, Result, bail};
use burn::tensor::{BoolStore, DType, TensorData};
use burn_store::bridge;
use burn_store::burn_pack::{Error as PackError, Tensor as PackTensor};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// The exact 256-entry fp8-e4m3fn → f32 decode table, indexed by the raw
/// byte. e4m3fn: 1 sign / 4 exponent (bias 7) / 3 mantissa bits; **no
/// infinities**; NaN only at 0x7f/0xff; max finite 448.0 (byte 0x7e).
/// Pinned bit-for-bit against torch's `float8_e4m3fn` by
/// `tests/fixtures/fp8_lut_golden.json`.
pub fn e4m3fn_lut() -> [f32; 256] {
    core::array::from_fn(|byte| decode_e4m3fn(byte as u8))
}

/// Decode one e4m3fn byte. Subnormals (exp==0): sign·(man/8)·2⁻⁶;
/// normals: sign·(1+man/8)·2^(exp−7); exp==15 && man==7 → NaN.
fn decode_e4m3fn(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (byte >> 3) & 0x0f;
    let man = (byte & 0x07) as f32;
    if exp == 0x0f && (byte & 0x07) == 0x07 {
        f32::NAN
    } else if exp == 0 {
        sign * (man / 8.0) * (-6f32).exp2()
    } else {
        sign * (1.0 + man / 8.0) * (f32::from(exp) - 7.0).exp2()
    }
}

/// How a weight's `weight_scale` sidecar broadcasts.
#[derive(Clone, Copy)]
enum ScaleKind {
    /// Shape `[]` or `[1]` — one f32 multiplies every element (the verified
    /// local repack stores the 0-d `[]` form exclusively).
    Scalar,
    /// Shape `[out_features]` (== weight dim 0, the torch `[out, in]`
    /// layout's axis 0) — row `i` multiplies by `scale[i]`. Community
    /// per-output-channel requants. Any other shape is a hard error.
    PerChannel,
}

/// Header-only probe: does any tensor in `path`'s safetensors header carry
/// `Dtype::F8_E4M3`? Drives the auto-detect dispatch in the trainer;
/// bf16/f32 checkpoints return `false` and keep the existing burn-store
/// path.
pub fn is_fp8_checkpoint(path: &Path) -> Result<bool> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: same contract as burn-store's own mmap-backed loader — the
    // mapping is undefined only if the file is truncated/mutated while
    // mapped, which checkpoint files are not during a load.
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    Ok(st.iter().any(|(_, v)| v.dtype() == Dtype::F8_E4M3))
}

/// Does `path` store weights only [`load_fp8_snapshots`] can read: scaled fp8,
/// or int8 ConvRot layers ([`crate::convrot`])? Read from the header and the
/// `comfy_quant` markers. The trainer picks its loader by this; a bf16/f16/f32
/// file returns `false` and keeps the burn-store path. A ConvRot layer that
/// cannot be dequantized is an error naming its weight.
pub fn needs_snapshot_loader(path: &Path) -> Result<bool> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: see [`is_fp8_checkpoint`].
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    Ok(st.iter().any(|(_, v)| v.dtype() == Dtype::F8_E4M3)
        || !crate::convrot::layers(&st, path)?.is_empty())
}

/// Which file of a run a checkpoint is, for error messages.
#[derive(Clone, Copy)]
pub(crate) enum WeightFile {
    Denoiser,
    H3Denoiser,
    TextEncoder,
    Vae,
    TrainingAdapter,
}

impl WeightFile {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Denoiser => "MMDiT",
            Self::H3Denoiser => "H3 denoiser",
            Self::TextEncoder => "text encoder",
            Self::Vae => "VAE",
            Self::TrainingAdapter => "training adapter",
        }
    }

    /// The files this one's loader reads. Only the Krea 2 denoiser is
    /// quantized from `compute.quant`, the H3 denoiser reads no scaled fp8,
    /// and the VAE reads float files only.
    fn accepted(self) -> &'static str {
        match self {
            Self::Denoiser => {
                "Use a bf16, f16 or f32 file, or a ComfyUI scaled-fp8 (F8_E4M3) or int8 ConvRot \
                 repack; to train on a quantized base, set compute.quant: int8|int4 and loractl \
                 quantizes it on the device"
            }
            Self::H3Denoiser => {
                "The MiniMax H3 loader reads only bf16, f16 and f32 files and int8 ConvRot \
                 repacks, all in the original layout"
            }
            Self::TextEncoder => {
                "Use a bf16, f16 or f32 file, or a scaled-fp8 (F8_E4M3) or int8 ConvRot one"
            }
            Self::TrainingAdapter => "Use a bf16, f16 or f32 file, or a scaled-fp8 (F8_E4M3) one",
            Self::Vae => "Use a bf16, f16 or f32 file",
        }
    }

    /// The ConvRot layers of this file that its loader reads: all of them in
    /// a denoiser or text encoder, none elsewhere.
    fn convrot_layers(self, st: &SafeTensors, path: &Path) -> Result<Layers> {
        match self {
            Self::Denoiser | Self::H3Denoiser | Self::TextEncoder => {
                crate::convrot::layers(st, path)
            }
            Self::Vae | Self::TrainingAdapter => Ok(Layers::new()),
        }
    }
}

/// Refuse a safetensors file that stores weights as integers its loader does
/// not dequantize (an int8 or packed-4-bit repack), from its header and
/// markers alone. Every load path calls this: the raw integers would otherwise
/// reach a float parameter. The ConvRot layers of a denoiser or text encoder
/// pass, because [`load_fp8_snapshots`] dequantizes them.
pub(crate) fn refuse_integer_weights(path: &Path, kind: WeightFile) -> Result<()> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: see [`is_fp8_checkpoint`].
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    check_integer_weights(&st, path, kind, &kind.convrot_layers(&st, path)?)
}

/// [`refuse_integer_weights`] over a parsed file, passing the weights in
/// `dequantized`. Only `*.weight` keys count: quantization markers
/// (`comfy_quant`) and `alpha` scalars may be integers. A vision tower
/// (`visual.*`) is skipped, because no loader reads one.
fn check_integer_weights(
    st: &SafeTensors,
    path: &Path,
    kind: WeightFile,
    dequantized: &Layers,
) -> Result<()> {
    let is_integer = |d: Dtype| {
        matches!(
            d,
            Dtype::BOOL
                | Dtype::I8
                | Dtype::U8
                | Dtype::I16
                | Dtype::U16
                | Dtype::I32
                | Dtype::U32
                | Dtype::I64
                | Dtype::U64
        )
    };
    let Some((name, dtype)) = st
        .iter()
        .filter(|(name, view)| {
            is_integer(view.dtype())
                && name.ends_with(".weight")
                && !name.split('.').any(|segment| segment == "visual")
                && !dequantized.contains_key(*name)
        })
        .map(|(name, view)| (name.to_string(), view.dtype()))
        .min_by(|a, b| a.0.cmp(&b.0))
    else {
        return Ok(());
    };

    // ComfyUI describes each quantized layer in a JSON `comfy_quant` tensor.
    let marker = name
        .strip_suffix(".weight")
        .and_then(|site| st.tensor(&format!("{site}.comfy_quant")).ok())
        .and_then(|t| serde_json::from_slice::<serde_json::Value>(t.data()).ok())
        .unwrap_or_default();
    let format = match marker["format"].as_str() {
        Some(format) => format!(" (format {format})"),
        None => String::new(),
    };
    bail!(
        "{} stores integer-quantized weights, which loractl cannot read: '{name}' is \
         {dtype:?}{format}. {}",
        path.display(),
        kind.accepted()
    );
}

/// Build lazy snapshots for every model tensor in a scaled-fp8 or int8
/// ConvRot denoiser checkpoint.
///
/// Classification (hard errors in the order they are checked):
/// 0. An `I8` weight marked as a ConvRot layer ([`crate::convrot`]) emits a
///    lazy dequant snapshot and consumes its `<name>_scale` sidecar; a layer
///    that cannot be dequantized → error. Any other integer `*.weight`
///    tensor → error ([`refuse_integer_weights`]).
/// 1. A `scaled_fp8` marker key or any `*.scale_weight` key → error naming
///    the legacy ComfyUI "scaled fp8" convention (not supported).
/// 2. Every `F8_E4M3` tensor requires an F32 `<name>_scale` sidecar
///    (`blocks.0.attn.wq.weight` ↔ `blocks.0.attn.wq.weight_scale`);
///    missing sidecar, non-F32 sidecar, or a sidecar shape that is neither
///    scalar (`[]`/`[1]`) nor per-output-channel (`[weight.shape[0]]`) →
///    error. Valid sidecars are consumed (not emitted as snapshots) and the
///    weight emits a lazy dequant snapshot: `f32 = LUT[byte] * scale`.
/// 3. A `*.weight_scale` key with no fp8 base weight → error (orphan).
/// 4. `*.comfy_quant` / `*.input_scale` → dropped silently (inference-only
///    metadata; the local repack keeps its quant map in `__metadata__`).
/// 5. Any other dtype passes through as a lazy byte-copy snapshot with the
///    same 12-dtype map burn-store supports; an unmapped dtype (`F8_E5M2`,
///    …) → error naming tensor + dtype.
///
/// The returned tensors keep their file-side names, and every dequantized one
/// is [`DType::F32`] — the trainer's load adapter then casts to the device's
/// float dtype exactly as for a stock checkpoint.
pub fn load_fp8_snapshots(path: &Path) -> Result<Vec<PackTensor>> {
    load_fp8_snapshots_of(path, WeightFile::Denoiser)
}

/// [`load_fp8_snapshots`] for any file of a run.
pub(crate) fn load_fp8_snapshots_of(path: &Path, kind: WeightFile) -> Result<Vec<PackTensor>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: see [`is_fp8_checkpoint`].
    let mmap: Arc<Mmap> = Arc::new(
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?,
    );
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    let convrot = kind.convrot_layers(&st, path)?;
    check_integer_weights(&st, path, kind, &convrot)?;
    let lut: Arc<[f32; 256]> = Arc::new(e4m3fn_lut());

    // ---- pass 1: classify every key from the header metadata alone. ----
    let header: HashMap<String, (Dtype, Vec<usize>)> = st
        .iter()
        .map(|(name, view)| (name.to_string(), (view.dtype(), view.shape().to_vec())))
        .collect();

    for name in header.keys() {
        if name == "scaled_fp8" || name.ends_with(".scale_weight") {
            bail!(
                "scaled-fp8 checkpoint {} uses the legacy ComfyUI 'scaled fp8' quant \
                 format ('scaled_fp8' marker / '.scale_weight' keys, found '{name}'): \
                 not supported — re-export with per-tensor '<name>.weight_scale' sidecars",
                path.display()
            );
        }
    }

    // fp8 weight name → its validated broadcast kind; `skip` collects the
    // consumed sidecars plus the dropped metadata keys so pass 2 emits
    // snapshots for model tensors only.
    let mut scale_kinds: HashMap<String, ScaleKind> = HashMap::new();
    let mut skip: HashSet<String> = convrot.keys().map(|name| format!("{name}_scale")).collect();
    for (name, (dtype, wshape)) in &header {
        if *dtype != Dtype::F8_E4M3 {
            continue;
        }
        let scale_name = format!("{name}_scale");
        let Some((sdtype, sshape)) = header.get(&scale_name) else {
            bail!(
                "fp8 tensor '{name}' has no '{scale_name}' sidecar in {}",
                path.display()
            );
        };
        if *sdtype != Dtype::F32 {
            bail!(
                "'{scale_name}' dtype {sdtype:?} — expected F32 (in {})",
                path.display()
            );
        }
        let kind = if sshape.is_empty() || sshape[..] == [1] {
            ScaleKind::Scalar
        } else if sshape.len() == 1 && Some(&sshape[0]) == wshape.first() {
            // A `[0]` scale (degenerate zero-row weight) would divide by zero
            // in the dequant closure — reject here, where the key context is.
            if sshape[0] == 0 {
                bail!(
                    "'{scale_name}' is empty ([0]) for weight '{name}' {wshape:?} in {}",
                    path.display()
                );
            }
            ScaleKind::PerChannel
        } else {
            let out = wshape.first().copied().unwrap_or(0);
            bail!(
                "'{scale_name}' shape {sshape:?} is neither scalar ([]/[1]) nor \
                 per-output-channel ([{out}]) for weight '{name}' {wshape:?} in {}",
                path.display()
            );
        };
        scale_kinds.insert(name.clone(), kind);
        skip.insert(scale_name);
    }

    for (name, (dtype, _)) in &header {
        if skip.contains(name) || *dtype == Dtype::F8_E4M3 {
            continue;
        }
        if name.ends_with(".weight_scale") {
            let base = name.strip_suffix("_scale").expect("suffix just matched");
            bail!(
                "'{name}' has no fp8 base weight '{base}' in {}",
                path.display()
            );
        }
        if name.ends_with(".comfy_quant") || name.ends_with(".input_scale") {
            // Inference-only quant metadata some ComfyUI repacks carry
            // per-tensor (the local repack keeps its quant map in
            // `__metadata__` instead) — dropped, never a model param.
            skip.insert(name.clone());
            continue;
        }
        if map_dtype(*dtype).is_none() {
            bail!(
                "'{name}' has unsupported dtype {dtype:?} in {}",
                path.display()
            );
        }
    }

    // ---- pass 2: snapshot construction over the surviving model tensors. ----
    let mut snapshots = Vec::new();
    for (name, view) in st.iter() {
        if skip.contains(name) {
            continue;
        }
        if let Some(&group) = convrot.get(name) {
            let scale_name = format!("{name}_scale");
            let scale = st
                .tensor(&scale_name)
                .with_context(|| format!("reading '{scale_name}' from {}", path.display()))?;
            snapshots.push(crate::convrot::snapshot(
                Arc::clone(&mmap),
                byte_range(&mmap, view.data()),
                name.to_string(),
                f32_values(scale.data()),
                view.shape().to_vec(),
                group,
            ));
        } else if view.dtype() == Dtype::F8_E4M3 {
            let scale_name = format!("{name}_scale");
            let scale = st
                .tensor(&scale_name)
                .with_context(|| format!("reading '{scale_name}' from {}", path.display()))?;
            snapshots.push(dequant_snapshot(
                Arc::clone(&mmap),
                byte_range(&mmap, view.data()),
                Arc::clone(&lut),
                name.to_string(),
                f32_values(scale.data()),
                scale_kinds[name],
                view.shape().to_vec(),
            ));
        } else {
            let dtype = map_dtype(view.dtype()).expect("unmapped dtypes errored in pass 1");
            snapshots.push(plain_snapshot(
                Arc::clone(&mmap),
                byte_range(&mmap, view.data()),
                name.to_string(),
                dtype,
                view.shape().to_vec(),
            ));
        }
    }
    Ok(snapshots)
}

/// Build lazy passthrough snapshots for every tensor in a **plain** (non-fp8)
/// safetensors checkpoint — the fp8-free twin of [`load_fp8_snapshots`], the
/// streaming source PR-B3's quantized loader ([`crate::diffusion_trainer`])
/// uses on the bf16/f32 path.
///
/// Each tensor becomes a lazy [`plain_snapshot`] over one shared `Arc<Mmap>`,
/// materializing its bytes only when the applier — or the quant pass — forces
/// it, so the loader never holds the whole f32 model at once. Unlike
/// `SafetensorsStore::from_file(..).load_from(..)` (which drives the whole
/// apply itself), this hands back the snapshot vector so the caller can
/// partition it (base-linear weight keys → the per-tensor quant pass,
/// everything else → the store applier). Integer weights and unmapped dtypes
/// are hard errors naming the tensor, exactly as in [`load_fp8_snapshots`].
pub(crate) fn load_plain_snapshots(path: &Path, kind: WeightFile) -> Result<Vec<PackTensor>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: see [`is_fp8_checkpoint`].
    let mmap: Arc<Mmap> = Arc::new(
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?,
    );
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    check_integer_weights(&st, path, kind, &Layers::new())?;

    let mut snapshots = Vec::new();
    for (name, view) in st.iter() {
        let Some(dtype) = map_dtype(view.dtype()) else {
            bail!(
                "'{name}' has unsupported dtype {:?} in {}",
                view.dtype(),
                path.display()
            );
        };
        snapshots.push(plain_snapshot(
            Arc::clone(&mmap),
            byte_range(&mmap, view.data()),
            name.to_string(),
            dtype,
            view.shape().to_vec(),
        ));
    }
    Ok(snapshots)
}

/// Where `data`, a slice of `mmap`, sits in it. A lazy closure keeps this range
/// instead of parsing the header again.
fn byte_range(mmap: &Mmap, data: &[u8]) -> Range<usize> {
    let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
    start..start + data.len()
}

/// Decode little-endian f32 bytes.
fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Elements one rayon task dequantizes at a minimum.
const DEQUANT_TASK_LEN: usize = 1 << 16;

/// `LUT[byte] * scale` over a whole weight, split across the rayon pool.
///
/// Every element is one multiplication of the same two operands whatever the
/// split, so the result does not depend on the thread count.
fn dequantize(bytes: &[u8], scale: &[f32], kind: ScaleKind, lut: &[f32; 256]) -> Vec<f32> {
    let mut out = vec![0f32; bytes.len()];
    let fill = |out: &mut [f32], bytes: &[u8], scale: f32| {
        for (o, &b) in out.iter_mut().zip(bytes) {
            *o = lut[b as usize] * scale;
        }
    };
    match kind {
        ScaleKind::Scalar => out
            .par_chunks_mut(DEQUANT_TASK_LEN)
            .zip(bytes.par_chunks(DEQUANT_TASK_LEN))
            .for_each(|(out, bytes)| fill(out, bytes, scale[0])),
        ScaleKind::PerChannel => {
            // Row-major [out, in, …]: `scale.len()` == out_features rows of
            // `row` contiguous elements each. `max(1)`: a weight with a zero
            // inner dim has no elements, and a chunk size of 0 panics.
            let row = (bytes.len() / scale.len()).max(1);
            out.par_chunks_mut(row)
                .zip(bytes.par_chunks(row))
                .zip(scale)
                .with_min_len(DEQUANT_TASK_LEN.div_ceil(row))
                .for_each(|((out, bytes), &scale)| fill(out, bytes, scale));
        }
    }
    out
}

/// One lazily-dequantizing snapshot: materializes `LUT[byte] * scale` as f32
/// only when the applier calls `to_data()`.
fn dequant_snapshot(
    mmap: Arc<Mmap>,
    range: Range<usize>,
    lut: Arc<[f32; 256]>,
    name: String,
    scale: Vec<f32>,
    kind: ScaleKind,
    shape: Vec<usize>,
) -> PackTensor {
    let data_shape = shape.clone();
    let data_fn = move || -> Result<TensorData, PackError> {
        let out = dequantize(&mmap[range.clone()], &scale, kind, &lut);
        Ok(TensorData::new(out, data_shape.clone()))
    };
    bridge::deferred(name, DType::F32, shape.into(), None, data_fn)
}

/// The non-fp8 passthrough: a lazy byte-copy snapshot, byte-for-byte the
/// shape of burn-store's own lazy-file closure.
fn plain_snapshot(
    mmap: Arc<Mmap>,
    range: Range<usize>,
    name: String,
    dtype: DType,
    shape: Vec<usize>,
) -> PackTensor {
    let data_shape = shape.clone();
    let data_fn = move || -> Result<TensorData, PackError> {
        Ok(TensorData::from_bytes_vec(
            mmap[range.clone()].to_vec(),
            data_shape.clone(),
            dtype,
        ))
    };
    bridge::deferred(name, dtype, shape.into(), None, data_fn)
}

/// The same 12-dtype safetensors→burn map burn-store's loader supports
/// (store.rs:1044-1064). `None` (F8_E5M2, F4, …) is a hard error at
/// classification time so a bad repack fails naming the tensor, not deep
/// inside the applier.
fn map_dtype(dtype: Dtype) -> Option<DType> {
    match dtype {
        Dtype::F64 => Some(DType::F64),
        Dtype::F32 => Some(DType::F32),
        Dtype::F16 => Some(DType::F16),
        Dtype::BF16 => Some(DType::BF16),
        Dtype::I64 => Some(DType::I64),
        Dtype::I32 => Some(DType::I32),
        Dtype::I16 => Some(DType::I16),
        Dtype::I8 => Some(DType::I8),
        Dtype::U64 => Some(DType::U64),
        Dtype::U32 => Some(DType::U32),
        Dtype::U8 => Some(DType::U8),
        Dtype::BOOL => Some(DType::Bool(BoolStore::Native)),
        _ => None,
    }
}

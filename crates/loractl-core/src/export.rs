//! Interop export of a [`LoraAdapters`] set to a portable `.safetensors` — the
//! second half of milestone 6 (#17).
//!
//! The burn-native snapshot ([`crate::adapter`]) stays the *internal* checkpoint
//! format: it writes burn module paths verbatim, with no transpose and no scalar
//! tensors, which is exactly what a later `load_from` needs but is **not** what
//! the ecosystem's LoRA loaders (ComfyUI, Krea, kohya-ss) expect. This module is
//! the outward-facing bridge: it re-keys, transposes, and appends the `.alpha`
//! scalar so the exported file drops into those tools directly.
//!
//! ## Why a direct `safetensors` writer
//!
//! kohya-ss keys are arbitrary (`lora_<dots→underscores>.lora_down.weight`),
//! the tensors are stored **transposed** relative to burn's `Linear` layout, and
//! each adapter carries an `.alpha` **scalar** (`[1]`) tensor. burn-store's
//! snapshot-save can express none of those three, so this module reaches for the
//! `safetensors` crate's serializer directly and builds the on-disk tensors by
//! hand. `safetensors` already rides in transitively via burn-store, so this
//! adds no new external surface.
//!
//! ## The format seam
//!
//! [`AdapterNameMapper`] is a trait so a second convention (diffusers/PEFT
//! `lora_A`/`lora_B`) can be added later without touching the export machinery —
//! only [`KohyaMapper`] is implemented now, and [`ExportFormat`] has a single
//! `KohyaSs` arm with `PeftDiffusers` reserved. Locking the format contract now,
//! before the diffusion DiT it will ultimately serve exists, is a deliberate
//! early interop lock (see the milestone plan / ADR-0004).

use crate::adapters::LoraAdapters;
use crate::atomic_file::write_atomically;
use crate::metadata::LoraMetadata;
use anyhow::{Context, Result, bail};
use burn::module::Param;
use burn::tensor::{Device, Tensor, TensorData};
use safetensors::tensor::{Dtype, View};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::Path;

/// Maps a burn module path (e.g. `transformer.h.0.attn.c_attn`) to an export
/// format's down/up/alpha tensor keys.
///
/// A trait so the transposing/writing machinery in [`export_adapters`] is
/// format-agnostic: adding diffusers/PEFT naming later is a new `impl`, not a
/// rewrite. Only [`KohyaMapper`] exists today.
pub trait AdapterNameMapper {
    /// Key for the down-projection tensor (`A`, transposed to `[rank, d_in]`).
    fn down_key(&self, path: &str) -> String;
    /// Key for the up-projection tensor (`B`, transposed to `[d_out, rank]`).
    fn up_key(&self, path: &str) -> String;
    /// Key for the `.alpha` scalar tensor (`[1]`).
    fn alpha_key(&self, path: &str) -> String;
}

/// kohya-ss naming: `lora_<path with dots→underscores>` prefix, then
/// `.lora_down.weight` / `.lora_up.weight` / `.alpha` — the convention
/// ComfyUI/Krea LoRA loaders key on.
pub struct KohyaMapper;

impl KohyaMapper {
    /// The shared `lora_<dots→underscores>` prefix for a module path.
    fn prefix(path: &str) -> String {
        format!("lora_{}", path.replace('.', "_"))
    }
}

impl AdapterNameMapper for KohyaMapper {
    fn down_key(&self, path: &str) -> String {
        format!("{}.lora_down.weight", Self::prefix(path))
    }
    fn up_key(&self, path: &str) -> String {
        format!("{}.lora_up.weight", Self::prefix(path))
    }
    fn alpha_key(&self, path: &str) -> String {
        format!("{}.alpha", Self::prefix(path))
    }
}

/// Krea 2 diffusers-style naming — the convention **ComfyUI's Krea 2 LoRA
/// loader actually accepts** (verified against `comfy/lora.py` +
/// `comfy/utils.py::krea2_to_diffusers`): base names are the diffusers-style
/// module paths (`transformer_blocks.{i}.attn.to_q`, `ff.up`, …), suffixed
/// kohya-style (`.lora_down.weight` / `.lora_up.weight` / `.alpha`), which
/// ComfyUI's weight adapters parse on top of its bare-key map. Native →
/// diffusers renames mirror `krea2_to_diffusers` exactly:
///
/// | native (site path)        | diffusers key                       |
/// |---------------------------|-------------------------------------|
/// | `blocks.{i}`              | `transformer_blocks.{i}`            |
/// | `txtfusion.*_blocks.{i}`  | `text_fusion.*_blocks.{i}`          |
/// | `attn.wq` / `wk` / `wv`   | `attn.to_q` / `to_k` / `to_v`       |
/// | `attn.gate` / `attn.wo`   | `attn.to_gate` / `attn.to_out.0`    |
/// | `mlp.gate` / `up` / `down`| `ff.gate` / `ff.up` / `ff.down`     |
pub struct Krea2DiffusersMapper;

impl Krea2DiffusersMapper {
    /// Translate a native injectable-site path into its diffusers-style name.
    fn diffusers_path(path: &str) -> String {
        let mut out = path.to_string();
        if let Some(rest) = out.strip_prefix("blocks.") {
            out = format!("transformer_blocks.{rest}");
        } else if let Some(rest) = out.strip_prefix("txtfusion.") {
            out = format!("text_fusion.{rest}");
        }
        for (native, diffusers) in [
            ("attn.wq", "attn.to_q"),
            ("attn.wk", "attn.to_k"),
            ("attn.wv", "attn.to_v"),
            ("attn.gate", "attn.to_gate"),
            ("attn.wo", "attn.to_out.0"),
            ("mlp.gate", "ff.gate"),
            ("mlp.up", "ff.up"),
            ("mlp.down", "ff.down"),
        ] {
            if out.ends_with(native) {
                out = format!("{}{}", &out[..out.len() - native.len()], diffusers);
                break;
            }
        }
        out
    }
}

impl AdapterNameMapper for Krea2DiffusersMapper {
    fn down_key(&self, path: &str) -> String {
        format!("{}.lora_down.weight", Self::diffusers_path(path))
    }
    fn up_key(&self, path: &str) -> String {
        format!("{}.lora_up.weight", Self::diffusers_path(path))
    }
    fn alpha_key(&self, path: &str) -> String {
        format!("{}.alpha", Self::diffusers_path(path))
    }
}

/// MOSS-Image naming: `diffusion_model.` and the module path, with kohya
/// suffixes (`diffusion_model.layers.0.proj.q.lora_down.weight`).
///
/// ComfyUI maps this name on every base: the native model with separate q/k/v,
/// the native model with a fused `proj.qkv` (each of q, k and v patches its
/// third of the rows), and the official custom node. The path without the
/// prefix, which community files use, is unknown to the custom node. Pinned by
/// `tests/moss_lora_keys.rs`.
pub struct MossImageMapper;

impl AdapterNameMapper for MossImageMapper {
    fn down_key(&self, path: &str) -> String {
        format!("diffusion_model.{path}.lora_down.weight")
    }
    fn up_key(&self, path: &str) -> String {
        format!("diffusion_model.{path}.lora_up.weight")
    }
    fn alpha_key(&self, path: &str) -> String {
        format!("diffusion_model.{path}.alpha")
    }
}

/// The interop export format for [`export_adapters`].
///
/// `KohyaSs` is the only variant implemented now; `PeftDiffusers` is reserved so
/// the diffusers/PEFT convention can be added behind the same
/// [`AdapterNameMapper`] seam without an API break.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// kohya-ss `.lora_down`/`.lora_up`/`.alpha` naming (see [`KohyaMapper`]).
    KohyaSs,
    /// Krea 2 diffusers-style naming — what ComfyUI's Krea 2 LoRA loader
    /// accepts (see [`Krea2DiffusersMapper`]).
    Krea2Diffusers,
    /// MOSS-Image naming, which ComfyUI accepts on fused and separate q/k/v
    /// bases (see [`MossImageMapper`]).
    MossImage,
}

impl ExportFormat {
    /// The name mapper for this format.
    fn mapper(self) -> Box<dyn AdapterNameMapper> {
        match self {
            ExportFormat::KohyaSs => Box::new(KohyaMapper),
            ExportFormat::Krea2Diffusers => Box::new(Krea2DiffusersMapper),
            ExportFormat::MossImage => Box::new(MossImageMapper),
        }
    }
}

/// An owned f32 tensor in raw little-endian bytes, the unit
/// [`safetensors::serialize_to_file`] writes.
///
/// The exporter materializes each transposed burn tensor (and each `.alpha`
/// scalar) into one of these so the serializer borrows stable, owned bytes.
/// `pub(crate)`: the M12 dataset cache ([`crate::dataset`]) writes its latent
/// and conditioning tensors through the same unit.
pub(crate) struct OwnedF32Tensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}

impl OwnedF32Tensor {
    /// The first NaN or infinite element, if there is one.
    pub(crate) fn first_non_finite(&self) -> Option<f32> {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .find(|v| !v.is_finite())
    }
}

impl View for &OwnedF32Tensor {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.bytes)
    }
    fn data_len(&self) -> usize {
        self.bytes.len()
    }
}

/// Materialize a burn tensor into an [`OwnedF32Tensor`] (row-major f32 bytes of
/// its logical — i.e. post-transpose — layout).
///
/// An error the device recorded for this tensor comes back from the read, so a
/// tensor that was never computed is not written to a file.
pub(crate) fn to_owned_f32<const D: usize>(t: Tensor<D>) -> Result<OwnedF32Tensor> {
    OwnedF32Tensor::from_data(
        t.try_into_data()
            .context("reading a tensor from the device")?,
    )
}

impl OwnedF32Tensor {
    /// Row-major f32 bytes of `data`, converting from its float dtype.
    pub(crate) fn from_data(data: TensorData) -> Result<Self> {
        let shape = data.shape().to_vec();
        let values: Vec<f32> = data.try_cast_as::<f32>()?.try_into_vec()?;
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Self { shape, bytes })
    }
}

/// A single f32 `[1]` scalar tensor (the kohya `.alpha`).
fn scalar_f32(value: f32) -> OwnedF32Tensor {
    OwnedF32Tensor {
        shape: vec![1],
        bytes: value.to_le_bytes().to_vec(),
    }
}

/// The two file hashes sd-webui-additional-networks indexes LoRAs by, computed
/// over a serialized safetensors buffer (`sshs_model_hash`,
/// `sshs_legacy_hash`).
///
/// Both algorithms are sd-webui-additional-networks', which kohya-ss/sd-scripts
/// calls at save time (`precalculate_safetensors_hashes`):
///
/// - **model hash** — SHA-256 over the **tensor-data region** (everything past
///   the JSON header). Header-offset-independent, so a consumer recomputing it
///   from the finished file gets the same value even though the file it hashes
///   carries more metadata than the buffer it was computed from.
/// - **legacy hash** — SHA-256 of the 64 KiB at the fixed file offset
///   `0x100000`, truncated to 8 hex chars. That offset makes it
///   header-size-**dependent**, and therefore not recomputable from the
///   finished file (adding the hashes themselves grows the header — the
///   computation cannot include its own output). sd-scripts has the same
///   property; it is a legacy index key, not an integrity check. Files smaller
///   than 1 MiB hash an empty read, exactly as the Python does.
fn sd_webui_hashes(bytes: &[u8]) -> (String, String) {
    // The 8-byte little-endian header length prefixes the JSON header.
    let n = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("serialized buffer has a header"),
    );
    let data_start = (n as usize) + 8;

    let mut model = Sha256::new();
    model.update(&bytes[data_start.min(bytes.len())..]);

    const LEGACY_OFFSET: usize = 0x100000;
    const LEGACY_LEN: usize = 0x10000;
    let mut legacy = Sha256::new();
    if bytes.len() > LEGACY_OFFSET {
        let end = (LEGACY_OFFSET + LEGACY_LEN).min(bytes.len());
        legacy.update(&bytes[LEGACY_OFFSET..end]);
    }

    let hex = |d: Sha256| {
        d.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let legacy = hex(legacy);
    (hex(model), legacy[..8].to_string())
}

/// Export a [`LoraAdapters`] set to `path` as a portable `.safetensors` in
/// `fmt`'s naming/layout convention, with `metadata` in the file's
/// `__metadata__` header.
///
/// For each delta, three tensors are written under the format's keys:
/// - **down** = `lora_a.weight` transposed to `[rank, d_in]`
/// - **up** = `lora_b.weight` transposed to `[d_out, rank]`
/// - **alpha** = the `[1]` scalar `scaling * rank` (recovering the original
///   `alpha`, since `scaling = alpha / rank`).
///
/// burn's `Linear.weight` is `[d_in, d_out]` and the LoRA loaders expect the
/// transposed `[out, in]`-style layout, so each factor is transposed on the way
/// out (mirroring how the GPT-2 loader keeps HF `Conv1D` weights un-transposed
/// on the way *in*). The burn-native snapshot ([`crate::adapter`]) remains the
/// internal checkpoint format — this is strictly the outward-facing copy.
///
/// ## Metadata and the two hashes
///
/// `metadata` (from [`build_metadata`](crate::metadata::build_metadata)) is
/// written verbatim, plus the `sshs_model_hash` / `sshs_legacy_hash` pair this
/// function computes — it can only be computed once the tensors are laid out,
/// which is why the hashes are added here rather than by the builder. Following
/// sd-scripts, the hashed buffer carries only the **`ss_*`** subset of the
/// metadata: user-editable `modelspec.*` fields must not change a file's
/// identity. `None` (or an empty map) writes no header at all — the
/// `metadata.embed: false` path, and what keeps the export goldens
/// byte-stable.
///
/// Hashing therefore serializes the file **twice** — once in memory to hash,
/// once to disk — since the hashes describe the tensors and so cannot be
/// inputs to themselves. sd-scripts pays the same cost for the same reason.
/// It is accepted deliberately: this now runs at every checkpoint, but a LoRA
/// export is adapter-only (tens of MB at production rank/target counts, not
/// the multi-GB base), and the alternative — reimplementing the serializer's
/// tensor ordering to hash the data region without materializing it — would
/// be a silent-drift hazard for a bounded allocation saving. Revisit if
/// `import_adapters`-scale files ever grow by an order of magnitude.
///
/// # Errors
///
/// A non-finite weight is refused before the file is opened, so a diverged run
/// leaves whatever was at `path` in place.
pub fn export_adapters(
    set: &LoraAdapters,
    fmt: ExportFormat,
    metadata: Option<&LoraMetadata>,
    path: &Path,
) -> Result<()> {
    export_adapters_checked(set, fmt, metadata, path, || Ok(()))
}

/// [`export_adapters`] with a last check: `before_write` runs after the weights
/// are read back from the device and before `path` is touched, and its error
/// ends the export.
pub(crate) fn export_adapters_checked(
    set: &LoraAdapters,
    fmt: ExportFormat,
    metadata: Option<&LoraMetadata>,
    path: &Path,
    before_write: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mapper = fmt.mapper();

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating export dir {}", parent.display()))?;
    }

    // (key, tensor) pairs; owned so the serializer borrows stable bytes.
    let mut tensors: Vec<(String, OwnedF32Tensor)> = Vec::with_capacity(set.deltas.len() * 3);
    for (delta, target) in set.deltas.iter().zip(&set.targets) {
        // `A` is [d_in, rank] in burn → transpose to kohya `[rank, d_in]`.
        let down = delta.lora_a.weight.val().transpose();
        // `B` is [rank, d_out] in burn → transpose to kohya `[d_out, rank]`.
        let up = delta.lora_b.weight.val().transpose();
        // scaling = alpha / rank ⇒ alpha = scaling * rank; rank is A's cols.
        let rank = delta.lora_a.weight.dims()[1];
        let alpha = (delta.scaling * rank as f64) as f32;

        for (key, factor) in [(mapper.down_key(target), down), (mapper.up_key(target), up)] {
            let factor = to_owned_f32(factor).with_context(|| format!("exporting {key}"))?;
            tensors.push((key, factor));
        }
        tensors.push((mapper.alpha_key(target), scalar_f32(alpha)));
    }
    before_write()?;

    // Checked before the file is opened: the loss of a step is checked before
    // its update, so an update that diverged right before this write has not
    // been seen by anything yet.
    for (key, tensor) in &tensors {
        if let Some(bad) = tensor.first_non_finite() {
            bail!(
                "refusing to export an adapter to {}: tensor {key} contains {bad}, \
                 most likely because training diverged in the last update",
                path.display()
            );
        }
    }

    // Borrow the owned tensors as `View`s for the serializer.
    let views: Vec<(&str, &OwnedF32Tensor)> =
        tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();

    let header = match metadata.filter(|m| !m.is_empty()) {
        None => None,
        Some(meta) => {
            // Pass 1: serialize with the ss_* subset only, to hash. sd-scripts
            // does the same double pass for the same reason — the hashes
            // describe the tensors, so they cannot be inputs to themselves.
            let hashed = safetensors::serialize(
                views.clone(),
                Some(meta.with_prefix("ss_").into_map().into_iter().collect()),
            )
            .context("serializing the adapter export for hashing")?;
            let (model_hash, legacy_hash) = sd_webui_hashes(&hashed);
            drop(hashed);

            let mut full = meta.clone();
            full.set("sshs_model_hash", model_hash);
            full.set("sshs_legacy_hash", legacy_hash);
            Some(full.into_map().into_iter().collect())
        }
    };

    // Via a temporary: on a resume `path` is usually the file the run resumed
    // from, and an interrupted in-place write would destroy it.
    write_atomically(path, |tmp| {
        Ok(safetensors::serialize_to_file(views, header, tmp)?)
    })
    .with_context(|| format!("writing adapter export to {}", path.display()))
}

/// Compare the LoRA sites in an export (`names` are its tensor keys) with the
/// sites `targets` builds. Returns the down-factor keys the file lacks and the
/// ones it has beyond `targets`, both sorted.
pub(crate) fn site_mismatch<'a>(
    names: impl IntoIterator<Item = &'a str>,
    fmt: ExportFormat,
    targets: &[String],
) -> (Vec<String>, Vec<String>) {
    let mapper = fmt.mapper();
    let in_file: BTreeSet<String> = names
        .into_iter()
        .filter(|name| name.ends_with(".lora_down.weight"))
        .map(str::to_string)
        .collect();
    let built: BTreeSet<String> = targets.iter().map(|t| mapper.down_key(t)).collect();
    (
        built.difference(&in_file).cloned().collect(),
        in_file.difference(&built).cloned().collect(),
    )
}

/// Load a previously [`export_adapters`]-written file back into a freshly
/// built [`LoraAdapters`] set — the resume path: A/B round-trip through the
/// export's transposed layout, and each site's `.alpha` is checked against
/// the set's configured scaling (a drifted config must fail loudly, not
/// silently train at the wrong scale), and every factor is checked finite (a
/// corrupt source must not become a run that trains on NaN).
///
/// Optimizer state is deliberately **not** part of the export — it has no
/// interop consumer, so it round-trips through the separate sidecar
/// [`crate::resume`] writes beside this file (#180).
///
/// Every target in `set` must be present in the file with matching shapes, and
/// the file must hold no LoRA site beyond them: the next export writes only
/// `set`, so an extra site would be dropped from the adapter. Tensors that are
/// not LoRA factors are ignored.
pub fn import_adapters(set: &mut LoraAdapters, fmt: ExportFormat, path: &Path) -> Result<usize> {
    let mapper = fmt.mapper();
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading adapter export {}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parsing adapter export {}", path.display()))?;
    let (_, extra) = site_mismatch(st.names(), fmt, &set.targets);
    if let Some(first) = extra.first() {
        bail!(
            "{} holds {} LoRA sites this config does not build (first: {first}), \
             and resuming would drop them from the adapter — did lora.targets \
             change?",
            path.display(),
            extra.len()
        );
    }

    let read_matrix = |key: &str, device: &Device| -> Result<Tensor<2>> {
        let view = st
            .tensor(key)
            .with_context(|| format!("adapter export is missing tensor {key}"))?;
        if view.dtype() != Dtype::F32 {
            bail!("tensor {key} is {:?}, expected F32", view.dtype());
        }
        let shape: Vec<usize> = view.shape().to_vec();
        let vals: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Checked on the raw f32 bytes, before the tensor exists: a resume
        // source written by a run that died mid-write, or one whose loss went
        // NaN before `check_step_loss` could kill it, poisons every subsequent
        // step silently — the forward still runs and the loss is simply NaN
        // forever. `adapter.rs` guards its own snapshot round-trip the same
        // way (`all_finite`); this is that guard at the interop boundary,
        // which is where a resume actually reads from (ADR-0010).
        if let Some(bad) = vals.iter().position(|v| !v.is_finite()) {
            bail!(
                "tensor {key} is not finite (element {bad} is {}) — refusing to \
                 resume from a corrupt adapter",
                vals[bad]
            );
        }
        // `from_data` converts to the backend's working float dtype.
        Ok(Tensor::from_data(
            TensorData::new(vals, [shape[0], shape[1]]),
            device,
        ))
    };

    for (delta, target) in set.deltas.iter_mut().zip(&set.targets) {
        // File layout is the export's: down `[rank, d_in]`, up `[d_out, rank]`
        // — transpose back to burn's `A: [d_in, rank]`, `B: [rank, d_out]`.
        let device = delta.lora_a.weight.lazy_device();
        let a = read_matrix(&mapper.down_key(target), &device)?.transpose();
        let b = read_matrix(&mapper.up_key(target), &device)?.transpose();
        if a.dims() != delta.lora_a.weight.dims() || b.dims() != delta.lora_b.weight.dims() {
            bail!(
                "resume shape mismatch at {target}: file A {:?} / B {:?} vs \
                 configured A {:?} / B {:?} — did lora.rank change?",
                a.dims(),
                b.dims(),
                delta.lora_a.weight.dims(),
                delta.lora_b.weight.dims()
            );
        }
        let alpha_key = mapper.alpha_key(target);
        let alpha_view = st
            .tensor(&alpha_key)
            .with_context(|| format!("adapter export is missing tensor {alpha_key}"))?;
        let alpha = f32::from_le_bytes(alpha_view.data()[..4].try_into().unwrap());
        let rank = delta.lora_a.weight.dims()[1];
        let expected = (delta.scaling * rank as f64) as f32;
        if (alpha - expected).abs() > 1e-3 {
            bail!(
                "resume alpha mismatch at {target}: file {alpha} vs configured \
                 {expected} — did lora.alpha change?"
            );
        }
        delta.lora_a.weight = Param::from_tensor(a);
        delta.lora_b.weight = Param::from_tensor(b);
    }
    Ok(set.deltas.len())
}

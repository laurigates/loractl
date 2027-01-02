//! The end-to-end Krea 2 LoRA trainer (M14, #25) — the payoff the M6–M13
//! chain exists to reach.
//!
//! [`DiffusionTrainer`] is a second [`Trainer`] implementation composing the
//! whole stack: the M12 dataset pipeline caches M9 VAE latents and M10
//! conditioner stacks once; the training loop then drives the M11 MMDiT with
//! the M8 rectified-flow objective (`x_t = (1−t)·x₀ + t·ε`, target
//! `v = ε − x₀`, logit-normal + shifted timesteps), stepping **only** the M6
//! LoRA adapters injected across the trunk. Checkpoints and the final
//! artifact are the M6 **kohya-ss export** — ComfyUI-loadable at every save
//! point. The M13 memory knobs (`compute.precision: f16`,
//! `compute.grad_checkpointing`) apply through the same dispatch as
//! [`BurnTrainer`](crate::BurnTrainer).
//!
//! ## Checkpoint directory layout ([`ModelConfig::base`])
//!
//! The `krea/Krea-2-Raw` HF snapshot layout, consumed as-is:
//!
//! ```text
//! <base>/raw.safetensors                          the MMDiT (variant default; see below)
//! <base>/text_encoder/model.safetensors           Qwen3-VL (vision tower dropped at load)
//! <base>/tokenizer/tokenizer.json                 the Qwen tokenizer
//! <base>/vae/diffusion_pytorch_model.safetensors  the Qwen-Image VAE
//! ```
//!
//! The denoiser filename is the variant default — `raw.safetensors` for
//! `krea2`/`tiny-krea2`, `turbo.safetensors` for `krea2-turbo` — unless
//! `model.checkpoint` names another file within `base` (M15, #82); see
//! [`denoiser_filename`]. Scaled-fp8 and int8 ConvRot repacks are auto-detected
//! from the file header and load through [`load_fp8_module`].
//!
//! Each component can also live **outside** `base` via the
//! `model.{denoiser,text_encoder,vae,tokenizer}` path overrides — so a
//! ComfyUI install's scattered `models/{diffusion_models,text_encoders,vae}/…`
//! layout works with no restructuring, duplicate files, or symlinks (an
//! absolute override is used verbatim, a relative one joins onto `base`; see
//! [`resolve_component`]).
//!
//! [`ModelVariant`] names the architecture explicitly (`krea2` |
//! `krea2-turbo` | `tiny-krea2`) — a config mistake is a clear error, never
//! a creative shape inference.
//!
//! ## Memory sequencing & encode precision
//!
//! The VAE and text encoder run only during dataset preparation (everything
//! they produce is cached by M12), so they are loaded, used, and **dropped
//! before the MMDiT loads** — peak memory holds either the encoders or the
//! denoiser, never both. Preview images ([`crate::image_sample`]) are the one
//! exception: they keep the small VAE in host memory for the whole run.
//!
//! The encode phase **always runs on the CPU ndarray backend in f32,
//! regardless of `compute.backend`/`compute.precision`** — the exact path
//! the M9/M10 parity tests pin against diffusers/transformers. Two observed
//! failure modes force this:
//!
//! - **f16 overflow**: the frozen Qwen-family encoders exceed f16's numeric
//!   range on the real weights (activation overflow turned every cached
//!   latent and conditioning tensor Inf/NaN);
//! - **wgpu f32 corruption**: burn 0.21's wgpu kernels progressively
//!   corrupted *sequential* encoder outputs (the first caption encoded
//!   clean, later identical calls degraded to ~1e32 magnitudes and then
//!   NaN — a buffer-reuse/kernel bug beneath this crate, not model math).
//!
//! The encoders never benefit from the GPU knobs anyway — they run once,
//! alone, are cached, and are dropped; the f16 knob exists to fit the
//! *MMDiT*. The cache fingerprint carries an `enc32` marker so caches
//! written by the earlier reduced-precision encode path are invalidated
//! rather than silently reused.
//!
//! Like every trainer, this emits [`TrainEvent`]s through the sink and never
//! renders; the front-ends changed only at their constructor seam (a
//! two-armed factory on `model.base`).

use crate::adamw::lora_adamw;
use crate::adapters::{LoraAdapters, build_adapters, validate_targets};
use crate::compute::cpu_device;
use crate::config::{
    BackendKind, ComputeConfig, ModelConfig, ModelVariant, Precision, Quant, TaskKind, TrainConfig,
};
use crate::dataset::{
    SampleConditioning, TagDropoutCost, plan_dataset, plan_for_step, prepare_dataset,
    reachable_tag_variants, tag_dropout_cost,
};
use crate::device_watch::{DeviceFailure, DeviceWatch, explain};
use crate::event::{PhaseCounters, PhaseName, TrainEvent};
use crate::export::{ExportFormat, export_adapters_checked, import_adapters};
use crate::flow::{interpolate, resolve_shift, velocity_target};
use crate::fp8::WeightFile;
use crate::image_sample::{SampleSettings, Sampler};
use crate::loss_scale::LossScale;
use crate::metadata::LoraMetadata;
use crate::mmdit::{BaseLinear, Mmdit, MmditConfig, krea2_positions, patchify};
use crate::quant::{quant_value, quantize_linear_weight_chunked};
use crate::qwen_vae::{QwenVae, QwenVaeConfig};
use crate::qwen3vl::{Qwen3VlConditioner, Qwen3VlConfig, Qwen3VlEncoder};
use crate::stop::{RunOutcome, StopRequested, StopSignal};
use crate::tag_dropout::CaptionPolicy;
use crate::train::{Trainer, stopped};
use crate::training_adapter::{AdapterMerge, merge_training_adapter};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::module::{Module, Param};
use burn::optim::GradientsParams;
use burn::tensor::Device;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Int, Tensor, TensorReadError};
use burn_store::burn_pack::{Error as PackError, Tensor as PackTensor};
use burn_store::{
    FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleContext, ModuleSnapshot,
    PyTorchToBurnAdapter, SafetensorsStore, bridge,
};
use regex::Regex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::{Path, PathBuf};

/// The per-variant architecture bundle: (MMDiT, encoder, VAE, caption budget).
///
/// The MMDiT arm delegates to [`MmditConfig::for_variant`] — the one home of
/// the variant → denoiser-architecture mapping (Turbo is architecturally
/// identical to Krea2; the variants differ only in the default denoiser
/// filename).
pub(crate) fn variant_configs(
    variant: ModelVariant,
) -> (MmditConfig, Qwen3VlConfig, QwenVaeConfig, usize) {
    let mmdit = MmditConfig::for_variant(variant);
    match variant {
        ModelVariant::Krea2 | ModelVariant::Krea2Turbo => (
            mmdit,
            Qwen3VlConfig::krea2_4b(),
            QwenVaeConfig::qwen_image(),
            512,
        ),
        ModelVariant::TinyKrea2 => (mmdit, Qwen3VlConfig::tiny(), QwenVaeConfig::tiny(), 16),
    }
}

/// The denoiser filename inside [`ModelConfig::base`]: an explicit
/// `model.checkpoint` always wins; otherwise the variant default
/// (`raw.safetensors` for Krea2/TinyKrea2, `turbo.safetensors` for
/// Krea2Turbo).
pub fn denoiser_filename(model: &ModelConfig) -> &str {
    match &model.checkpoint {
        Some(name) => name.as_str(),
        None => match model.variant {
            ModelVariant::Krea2 | ModelVariant::TinyKrea2 => "raw.safetensors",
            ModelVariant::Krea2Turbo => "turbo.safetensors",
        },
    }
}

/// Resolve a component path from an optional override against the base dir.
///
/// The seam that makes a scattered ComfyUI layout work with no restructuring:
/// an **absolute** override is used verbatim (point straight at
/// `…/ComfyUI/models/vae/…`), a **relative** override joins onto `base` (so a
/// `base` of the ComfyUI `models/` root plus `vae/qwen/…` reads cleanly), and
/// **no** override falls back to the historical `base/<default_rel>` layout —
/// so every pre-existing snapshot-dir config resolves byte-identically.
fn resolve_component(override_path: Option<&Path>, base: &Path, default_rel: &str) -> PathBuf {
    match override_path {
        Some(p) if p.is_absolute() => p.to_path_buf(),
        Some(p) => base.join(p),
        None => base.join(default_rel),
    }
}

/// The denoiser path: the full-path [`denoiser`](ModelConfig::denoiser)
/// override wins (absolute verbatim, relative onto `base`); otherwise
/// `base/<denoiser_filename>` (which still honors `checkpoint`).
fn denoiser_path(model: &ModelConfig, base: &Path) -> PathBuf {
    match &model.denoiser {
        Some(p) if p.is_absolute() => p.clone(),
        Some(p) => base.join(p),
        None => base.join(denoiser_filename(model)),
    }
}

/// The training-adapter path (#83), if configured: absolute verbatim, relative
/// joins onto `base`. `None` when no `model.training_adapter` is set.
fn training_adapter_path(model: &ModelConfig, base: &Path) -> Option<PathBuf> {
    model.training_adapter.as_deref().map(|p| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            base.join(p)
        }
    })
}

/// The text-encoder path — override or `base/text_encoder/model.safetensors`.
fn text_encoder_path(model: &ModelConfig, base: &Path) -> PathBuf {
    resolve_component(
        model.text_encoder.as_deref(),
        base,
        "text_encoder/model.safetensors",
    )
}

/// The VAE path — override or `base/vae/diffusion_pytorch_model.safetensors`.
fn vae_path(model: &ModelConfig, base: &Path) -> PathBuf {
    resolve_component(
        model.vae.as_deref(),
        base,
        "vae/diffusion_pytorch_model.safetensors",
    )
}

/// Header-only probe: is `path` a **ComfyUI-native (Qwen/WAN) keyed** VAE
/// rather than a diffusers `AutoencoderKLQwenImage` one? The two name the same
/// weights under different schemes (see [`QwenVae::native_key_remap`]); this
/// picks the remap without a config flag, mirroring the fp8-vs-bf16 header
/// auto-detect ([`crate::fp8::is_fp8_checkpoint`]).
///
/// The discriminators are tokens the diffusers scheme *never* emits: a mid
/// block keyed `.middle.` (diffusers uses `.mid_block.`) or a bare top-level
/// `conv1.weight` (diffusers uses `quant_conv.weight`). Only the header key
/// names are read — no tensor data is materialized.
fn vae_is_native_keyed(path: &Path) -> Result<bool> {
    use memmap2::Mmap;
    use safetensors::SafeTensors;
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: same contract as burn-store's own mmap-backed loader and
    // `fp8::is_fp8_checkpoint` — the mapping is undefined only if the file is
    // truncated/mutated while mapped, which checkpoint files are not.
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    Ok(st
        .names()
        .into_iter()
        .any(|name| name.contains(".middle.") || name == "conv1.weight"))
}

/// The tokenizer's nominal path — override or `base/tokenizer/tokenizer.json`
/// — resolved by the same rules as the other components (absolute verbatim,
/// relative onto `base`), WITHOUT checking existence. [`resolve_tokenizer`]
/// adds the existence/fetch policy on top.
fn tokenizer_path(model: &ModelConfig, base: &Path) -> PathBuf {
    resolve_component(model.tokenizer.as_deref(), base, "tokenizer/tokenizer.json")
}

/// Resolve the tokenizer to a concrete on-disk `tokenizer.json`, fetching the
/// model-invariant Qwen3-VL tokenizer when a ComfyUI layout ships none.
///
/// - An explicit `model.tokenizer` override **must exist** — a user who named
///   a path gets a clear error if it's wrong, never a surprise download.
/// - The `base/tokenizer/tokenizer.json` snapshot-dir file is used when
///   present (back-compat, no network).
/// - Otherwise (the ComfyUI case: no override, no base-dir file) the pinned
///   Qwen3-VL tokenizer is fetched once and cached (see [`crate::hf`]). That
///   repo is **gated** (#200): the fetch needs `HF_TOKEN` (or a saved HF
///   login) from an account that accepted its terms, so a cold-cache run on a
///   fresh box can fail here — which is why `encode_phase` calls this on the
///   first cache miss, *before* it loads any checkpoint.
fn resolve_tokenizer(model: &ModelConfig, base: &Path) -> Result<PathBuf> {
    let path = tokenizer_path(model, base);
    if path.exists() {
        return Ok(path);
    }
    if model.tokenizer.is_some() {
        bail!(
            "model.tokenizer points at {} but no file is there",
            path.display()
        );
    }
    crate::hf::fetch_qwen3vl_tokenizer().context(
        "no tokenizer found (no model.tokenizer override, no tokenizer/tokenizer.json under \
         base) and fetching the Qwen3-VL tokenizer failed",
    )
}

/// The cache fingerprint for a variant's encoder outputs. The `enc32`
/// marker records that the encode phase ran in f32 — caches produced by the
/// earlier (numerically broken) reduced-precision encode path carry the old
/// unmarked fingerprint and are invalidated by this rename. Turbo maps onto
/// the `krea2` fingerprint: it shares Krea2's encoders (the same files in
/// the same `base`), so their caches are interchangeable — a variant-derived
/// arch string would force a pointless re-encode when switching raw ↔ turbo.
///
/// The `-t2` marker records the second template derivation: #163 turned the
/// caption template's prefix/suffix token offsets from hardcoded constants
/// into values read from the loaded tokenizer, which **changes the tensor**
/// under an unchanged `ml{max_length}` — on the offline `tinykrea2` stub the
/// emitted stack went from 18 positions (two of them template text) to 16.
/// The cache reader validates rank, not length, so without this bump a
/// pre-#163 `.loractl-cache/` is accepted and trained on: the exact silent
/// misalignment #163 exists to remove, mitigated by nothing but a doc comment
/// telling a human to delete a directory.
///
/// It is bumped for the real variants too, whose caches are the expensive
/// ones. `tests/qwen3vl_real.rs` pins that the real tokenizer still yields the
/// historical 34/5, which would make this a no-op there — but that test cannot
/// run until its golden is regenerated on a network box, so "no-op" is
/// currently an expectation, not a measurement, and an unverified expectation
/// is not a reason to keep a cache that may be misaligned. The cost is one
/// re-encode; a half-warm cache mixing two alignments inside one run has no
/// cost the operator can see at all.
///
/// Encoding only live tokens
/// ([`Qwen3VlConditioner::encode_caption_packed`]) did not bump it: entries
/// written before and after differ at padded positions, which the MMDiT masks
/// out, and at live positions by float rounding (`tests/qwen3vl_packed.rs`).
pub fn encoder_fingerprint(variant: ModelVariant, max_length: usize) -> String {
    let arch = match variant {
        ModelVariant::Krea2 | ModelVariant::Krea2Turbo => "krea2",
        ModelVariant::TinyKrea2 => "tinykrea2",
    };
    format!("{arch}-ml{max_length}-enc32-t2")
}

/// The Krea 2 LoRA trainer — see the [module docs](self).
pub struct DiffusionTrainer;

impl Trainer for DiffusionTrainer {
    fn validate(&self, config: &TrainConfig) -> Result<()> {
        config.validate()?;
        if config.task != TaskKind::FlowMatching {
            bail!(
                "the diffusion trainer trains the rectified-flow objective only; \
                 set task: flow-matching (got {:?})",
                config.task
            );
        }
        if config.output.sample_every > 0 && config.sample.prompts.is_empty() {
            bail!(
                "output.sample_every is {} but sample.prompts is empty; add a prompt to preview, \
                 or set output.sample_every to 0",
                config.output.sample_every
            );
        }
        if config.lora.targets.is_empty() {
            bail!(
                "lora.targets is empty — nothing would train. Add at least one \
                 pattern, e.g. `targets: [{{ pattern: \"blocks\\\\.\" }}]` to adapt \
                 every MMDiT trunk projection"
            );
        }
        validate_targets(
            &MmditConfig::for_variant(config.model.variant).injectable_sites(),
            &config.lora,
        )?;
        // #134: block checkpointing replays block interiors in backward, and
        // its capture forward runs on a non-autodiff backend where Dropout is
        // identity — a replay would draw dropout masks the stored forward
        // never saw, silently corrupting the adapter gradients.
        if config.compute.grad_checkpointing && config.lora.dropout > 0.0 {
            bail!(
                "compute.grad_checkpointing recomputes block interiors during \
                 backward and cannot reproduce LoRA dropout masks — set \
                 lora.dropout: 0.0 or disable compute.grad_checkpointing"
            );
        }

        // Frozen-base quantization (int8/int4, #96) is validated only on the two
        // numerically-clean f32 paths — ndarray (the offline/CI path) and cuda
        // (the real 24 GB run) — because burn's quant q-ops need those backends
        // and its non-f32 autodiff is broken on GPU (burn#5162). Gate it here,
        // BEFORE the backend/precision match below, so the quant-specific
        // message wins over the more generic ones (e.g. wgpu+quant says "use
        // f16", not "wgpu not built"). Every illegal combo fails loudly — never
        // a silent full-precision or wrong-backend load. Compiled always (a
        // pure config check), like the rest of this validation. int4 gets the
        // identical restriction as int8 (same dequant-to-f32 compute path).
        if config.compute.quant != Quant::None {
            let quant_label = match config.compute.quant {
                Quant::Int8 => "int8",
                Quant::Int4 => "int4",
                Quant::None => unreachable!("guarded by the != None above"),
            };
            match config.compute.backend {
                BackendKind::Ndarray | BackendKind::Cuda => {}
                BackendKind::Wgpu => bail!(
                    "{quant_label} base quantization is validated on cuda and ndarray; wgpu is \
                     untested — use compute.precision: f16 for wgpu memory savings"
                ),
                BackendKind::Metal => bail!(
                    "{quant_label} base quantization is validated on cuda and ndarray; metal is \
                     untested — use compute.precision: bf16 for metal memory savings"
                ),
                BackendKind::Candle | BackendKind::Tch => bail!(
                    "compute.quant = {quant_label} is not supported on the {:?} backend (no \
                     quantized matmul q-ops); use ndarray (offline/CI) or cuda (the 24 GB real run)",
                    config.compute.backend
                ),
            }
            if config.compute.precision != Precision::F32 {
                bail!(
                    "quantization dequantizes to f32; set compute.precision to f32 \
                     (got compute.precision = {:?} with compute.quant = {quant_label})",
                    config.compute.precision
                );
            }
        }

        // Backend validity first, so a misconfigured run fails before the
        // (potentially long) encode phase rather than after it.
        if config.compute.backend == BackendKind::Tch {
            bail!(
                "the diffusion trainer currently wires ndarray, wgpu, metal, and cuda; \
                 tch lands once it can be verified on real hardware"
            );
        }
        crate::compute::validate(&config.compute)?;
        Ok(())
    }

    fn run(
        &mut self,
        config: &TrainConfig,
        stop: &StopSignal,
        sink: &mut dyn FnMut(TrainEvent),
    ) -> Result<RunOutcome> {
        let watch = DeviceWatch::start();
        let mut last_checkpoint = None;
        // A device panic inside a blocking read also panics this thread, so the
        // unwind is caught here to report it like any other device failure.
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.run_job(config, stop, &watch, &mut |event| {
                if let TrainEvent::Checkpoint { path, .. } = &event {
                    last_checkpoint = Some(path.clone());
                }
                sink(event);
            })
        }));
        // Since cubecl 0.11 a failed allocation is returned by the next read of its
        // buffer instead of raising a panic.
        let failure = watch.failure().or_else(|| match &outcome {
            Ok(Err(err)) => DeviceFailure::from_read(err),
            _ => None,
        });
        match (outcome, failure) {
            // Every file was written after a device check, so a failure seen
            // after the last check reached none of them.
            (Ok(Ok(outcome)), _) => Ok(outcome),
            (Ok(Err(err)), Some(failure)) => {
                Err(err.context(explain(&failure, config, last_checkpoint.as_deref())))
            }
            (Err(_), Some(failure)) => Err(anyhow!("{failure}").context(explain(
                &failure,
                config,
                last_checkpoint.as_deref(),
            ))),
            (Ok(Err(err)), None) => Err(err),
            (Err(panic), None) => resume_unwind(panic),
        }
    }
}

impl DiffusionTrainer {
    fn run_job(
        &mut self,
        config: &TrainConfig,
        stop: &StopSignal,
        watch: &DeviceWatch,
        sink: &mut dyn FnMut(TrainEvent),
    ) -> Result<RunOutcome> {
        // Validate before any backend work, identically on every backend.
        self.validate(config)?;

        // Resolve the resume plan HERE purely to fail fast (#180). The real
        // one is built in `run_training`, after the adapters exist; this call
        // is discarded. Without it a typo'd `resume.from`, or an unfinished
        // artifact at the auto path, would not surface until after the dataset
        // encode and a multi-gigabyte MMDiT load — minutes on the real model,
        // for an error that is a config read and one small file.
        let plan = crate::resume::plan_resume(&config.resume, &config.output)?;
        let resume_note = match &plan {
            Some(plan) => {
                let denoiser = denoiser_path(&config.model, Path::new(&config.model.base));
                let file = denoiser.file_name().map(|n| n.to_string_lossy());
                crate::resume::check_same_run(plan, config, file.as_deref())?
            }
            None => None,
        };
        let newer_note = crate::resume::refuse_newer_checkpoint(config, plan.as_ref())?;

        // The same check runs again where each file is loaded, which is after
        // the dataset encode. A missing file is left to that load to report.
        let base = PathBuf::from(&config.model.base);
        let denoiser = (denoiser_path(&config.model, &base), WeightFile::Denoiser);
        let adapter = training_adapter_path(&config.model, &base)
            .map(|path| (path, WeightFile::TrainingAdapter));
        for (path, kind) in std::iter::once(denoiser)
            .chain(adapter)
            .filter(|(path, _)| path.is_file())
        {
            crate::fp8::refuse_integer_weights(&path, kind)?;
        }

        // Refuse a precision this process can no longer use before the encode.
        crate::compute::resolve_device(&config.compute)?;

        // Started frames the whole run, encode phase included, so SSE/bar
        // consumers see the run begin before the (potentially long) one-time
        // dataset encode rather than after it.
        sink(TrainEvent::Started {
            total_steps: config.steps.max(1),
        });
        for message in [resume_note, newer_note].into_iter().flatten() {
            sink(TrainEvent::Warning { message });
        }
        std::fs::create_dir_all(&config.output.dir)
            .with_context(|| format!("creating output dir {}", config.output.dir.display()))?;

        // Tag dropout uses one variant per epoch, so do not encode the ones
        // this run cannot reach (#220).
        let limited;
        let config = if config.dataset.caption_tag_dropout_rate > 0.0 {
            let mut c = config.clone();
            c.dataset.caption_tag_dropout_variants =
                reachable_tag_variants(&config.dataset, config.steps.max(1))?;
            limited = c;
            &limited
        } else {
            config
        };

        // The one-time dataset encode ALWAYS runs on the CPU ndarray backend
        // in f32 — the parity-proven encoder path. See the module docs: f16
        // overflows the Qwen encoders' range, and burn 0.21's wgpu f32
        // kernels corrupted sequential encoder outputs progressively (clean
        // → ~1e32 magnitudes → NaN across identical calls). The cache makes
        // this a one-time cost per dataset.
        let encoded = encode_phase(config, crate::compute::cpu_device(), stop, sink)
            .and_then(|()| stop.check());
        if let Err(err) = encoded {
            if err.is::<StopRequested>() {
                let step = plan.as_ref().map_or(0, |plan| plan.start_step() - 1);
                return Ok(stopped(step, None, sink));
            }
            return Err(err);
        }

        // Again, because another run in this process may have used the device
        // at another precision during the encode.
        let device = crate::compute::resolve_device(&config.compute)?;
        dispatch_checkpointing(config, stop, watch, device.autodiff(), sink)
    }
}

/// The one-time dataset encode: load the frozen encoders on an **f32**
/// backend, run the M12 cache pass, and drop everything — the cache on disk
/// is the only output. The training phase re-reads it on its own backend
/// and never touches the encoders (its cache-miss closures bail).
///
/// Encoder loading is **lazy** — the closures load a model on their first
/// cache miss. A fully warm cache therefore never loads the encoders at
/// all (on the real model that skips a ~16 GB f32 text-encoder load per
/// warm rerun), pinned by the e2e's encoders-deleted warm-rerun test.
fn encode_phase(
    config: &TrainConfig,
    device: Device,
    stop: &StopSignal,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<()> {
    let base = PathBuf::from(&config.model.base);
    let (_, enc_cfg, vae_cfg, max_length) = variant_configs(config.model.variant);
    let fingerprint = encoder_fingerprint(config.model.variant, max_length);

    // Three of the four closures below want the sink, and `prepare_dataset`
    // holds them all at once — so they share it through a `RefCell` rather
    // than four mutable borrows. `prepare_dataset` calls them strictly
    // sequentially (progress, then the encoders), never re-entrantly, so no
    // borrow overlaps.
    let sink = RefCell::new(sink);
    let emit = |name: PhaseName, detail: String, counters: Option<PhaseCounters>| {
        (sink.borrow_mut())(TrainEvent::Phase {
            name,
            detail,
            counters,
        });
    };
    // #179: the fit advisory goes out BEFORE the first Encode event, and so
    // before everything expensive behind it — the ~16 GB f32 text encoder, the
    // VAE, every image decode, the MMDiT load, step 1.
    if let Some(message) = crate::envelope::preflight_advisory(config) {
        (sink.borrow_mut())(TrainEvent::Warning { message });
    }
    if let Some(message) = crate::dataset::skipped_images_warning(&config.dataset.path)? {
        (sink.borrow_mut())(TrainEvent::Warning { message });
    }

    emit(
        PhaseName::Encode,
        format!("scanning {}", config.dataset.path.display()),
        None,
    );
    if let Some(cost) = tag_dropout_cost(&config.dataset, &fingerprint)? {
        let entry_bytes = max_length * enc_cfg.select_layers.len() * enc_cfg.hidden_size * 4;
        let (warn, detail) = tag_dropout_report(&config.dataset, &cost, entry_bytes);
        if warn {
            (sink.borrow_mut())(TrainEvent::Warning { message: detail });
        } else {
            emit(PhaseName::Encode, detail, None);
        }
    }

    let mut seen = 0u64;
    let mut encoded = 0u64;
    let mut encoded_variants = 0u64;
    let mut vae: Option<QwenVae> = None;
    let mut conditioner: Option<Qwen3VlConditioner> = None;
    // #200: the tokenizer is needed only by the caption closure, but resolved
    // by whichever closure runs FIRST on a cache miss — before any multi-GB
    // checkpoint is read. A ComfyUI layout ships none, so resolving means a
    // fetch from a gated repo; discovering a missing credential after the
    // 4.9 GiB text encoder had loaded cost ~9 minutes per attempt. Lazy on
    // purpose: a fully warm cache never reaches either closure, so it still
    // needs no tokenizer and no network.
    let tokenizer: std::cell::OnceCell<PathBuf> = std::cell::OnceCell::new();
    let ensure_tokenizer = || -> Result<&Path> {
        if tokenizer.get().is_none() {
            let path = resolve_tokenizer(&config.model, &base)?;
            // `set` cannot fail: we just observed the cell empty and nothing
            // else writes to it.
            let _ = tokenizer.set(path);
        }
        Ok(tokenizer.get().expect("just resolved").as_path())
    };
    let mut encode_caption = |caption: &str| {
        stop.check()?;
        if conditioner.is_none() {
            // Before the encoder load below — see `ensure_tokenizer`.
            let tokenizer_path = ensure_tokenizer()?;
            // A ComfyUI fp8 or int8 ConvRot text encoder is auto-detected
            // from the file header and goes through the fp8 snapshot
            // loader; a bf16/f32 file takes the burn-store path.
            // Both rename the keys and drop the vision tower.
            let enc_path = text_encoder_path(&config.model, &base);
            emit(
                PhaseName::Load,
                describe_checkpoint("text encoder", &enc_path),
                None,
            );
            let encoder = if crate::fp8::needs_snapshot_loader(&enc_path)? {
                load_fp8_encoder(
                    Qwen3VlEncoder::init(enc_cfg.clone(), &device),
                    &enc_path,
                    "text encoder",
                    &device,
                )?
            } else {
                load_module(
                    Qwen3VlEncoder::init(enc_cfg.clone(), &device),
                    &enc_path,
                    &Qwen3VlEncoder::key_remap(),
                    true,
                    Some(Qwen3VlEncoder::load_filter()),
                    false,
                    WeightFile::TextEncoder,
                    &device,
                )?
            }
            .no_grad();
            conditioner = Some(Qwen3VlConditioner::new(
                encoder,
                tokenizer_path,
                max_length,
            )?);
        }
        conditioner
            .as_ref()
            .expect("just initialized")
            .encode_caption_packed(caption, &device)
    };
    let prepared = prepare_dataset(
        &config.dataset,
        &fingerprint,
        &device,
        |image| {
            stop.check()?;
            if vae.is_none() {
                // Before the VAE load below — see `ensure_tokenizer`.
                ensure_tokenizer()?;
                let path = vae_path(&config.model, &base);
                emit(PhaseName::Load, describe_checkpoint("VAE", &path), None);
                vae = Some(load_vae(&path, vae_cfg.clone(), &device)?);
            }
            Ok(vae.as_ref().expect("just initialized").encode(image))
        },
        &mut encode_caption,
        |p| {
            seen = p.total as u64;
            // A miss is the expensive case (minutes on the real encoders), so
            // it always reports; hits are throttled — a warm 5000-image pass
            // must not emit 5000 events.
            match p.variant {
                Some(_) => encoded_variants += 1,
                None if !p.cached => encoded += 1,
                None => {}
            }
            if !p.cached || emit_every(p.done, p.total) {
                emit(
                    PhaseName::Encode,
                    format!(
                        "{} {}{}",
                        if p.cached { "cached" } else { "encoding" },
                        p.name,
                        match p.variant {
                            Some(k) => format!(
                                " (tag variant {} of {})",
                                k + 1,
                                config.dataset.caption_tag_dropout_variants
                            ),
                            None => String::new(),
                        }
                    ),
                    Some(PhaseCounters::new(p.done as u64, p.total as u64)),
                );
            }
        },
    )?;
    if config.output.sample_every > 0 {
        // With every latent cached nothing has opened the VAE yet, so look for it
        // before the prompt encode and the denoiser load.
        let vae = vae_path(&config.model, &base);
        ensure!(
            vae.is_file(),
            "sample images need the VAE, and there is no file at {}",
            vae.display()
        );
        prepare_sample_prompts(config, &fingerprint, |prompt| {
            emit(
                PhaseName::Encode,
                format!("encoding sample prompt {prompt:?}"),
                None,
            );
            encode_caption(prompt)
        })?;
    } else if !config.sample.prompts.is_empty() {
        (sink.borrow_mut())(TrainEvent::Warning {
            message: "sample.prompts is set but output.sample_every is 0, so this run writes \
                      no sample images"
                .to_string(),
        });
    }
    // Rank is all the cache reader checks, so a stack written under a
    // different conditioning build reads back clean and misaligned
    // (`crate::cache_guard`). Checked here as well as in the training phase:
    // this is the pass that would otherwise *write* the mixed cache.
    // Read from the cached header (#175 made items a plan, not tensors).
    crate::cache_guard::check_conditioning_lengths(
        prepared.items.iter().map(|i| i.cond_shape[1]),
        max_length,
        &config.dataset.path,
        &fingerprint,
    )?;
    // Bucket occupancy and batch count are surfaced here because the
    // #147/#148 knobs degrade *quietly*: finer bucketing means smaller
    // per-bucket groups, batches never mix buckets, and so a config reading
    // `batch_size: 4` can silently train at an effective batch of ~1. That is
    // not an error and nothing else in the run reports it — but it does change
    // the exported `ss_num_batches_per_epoch`/`ss_num_epochs`, so one line of
    // output beats a surprise in the header. Recomputed from the prepared
    // dataset rather than from the config, so it describes what this run will
    // actually do — but counted arithmetically rather than by calling
    // `batches()`, so this phase does not depend on the batching rule at all
    // and cannot drift into a second, subtly different implementation of it.
    let batch_size = config.dataset.batch_size.max(1) as usize;
    let mut occupancy = vec![0usize; prepared.buckets.len()];
    for item in &prepared.items {
        occupancy[item.bucket] += 1;
    }
    let populated = occupancy.iter().filter(|&&n| n > 0).count();
    let batches: usize = occupancy.iter().map(|n| n.div_ceil(batch_size)).sum();
    emit(
        PhaseName::Encode,
        format!(
            "cache ready — {seen} examples ({encoded} encoded this pass{}) in {populated} \
             bucket(s) → {batches} batch(es) at batch_size {batch_size}",
            if encoded_variants > 0 {
                format!(", plus {encoded_variants} tag variants")
            } else {
                String::new()
            }
        ),
        Some(PhaseCounters::new(seen, seen)),
    );
    Ok(())
}

/// Load the VAE at `path`.
///
/// A ComfyUI-native (Qwen/WAN) keyed VAE names the same weights under a
/// different *scheme* than the diffusers file this port mirrors, auto-detected
/// from the header (like the fp8-vs-bf16 dispatch) so no config flag is needed.
/// Native keys take `native_key_remap`, which reproduces diffusers'
/// `convert_wan_vae_to_diffusers` then flattens `resample.1`; diffusers keys
/// take `key_remap`.
fn load_vae(path: &Path, config: QwenVaeConfig, device: &Device) -> Result<QwenVae> {
    let remap: Vec<(&str, &str)> = if vae_is_native_keyed(path)? {
        QwenVae::native_key_remap()
    } else {
        QwenVae::key_remap().to_vec()
    };
    Ok(load_module(
        QwenVae::init(config, device),
        path,
        &remap,
        false,
        None,
        false,
        WeightFile::Vae,
        device,
    )?
    .no_grad())
}

/// Look up or `encode` every preview prompt of `config`: the prompts, and the
/// negative one when guidance uses it.
fn prepare_sample_prompts(
    config: &TrainConfig,
    fingerprint: &str,
    mut encode: impl FnMut(&str) -> Result<(Tensor<4>, Tensor<2, Int>)>,
) -> Result<(Vec<SampleConditioning>, Option<SampleConditioning>)> {
    let mut prepare = |prompt: &str| {
        SampleConditioning::prepare(&config.dataset.path, fingerprint, prompt, &mut encode)
    };
    let prompts = config
        .sample
        .prompts
        .iter()
        .map(|prompt| prepare(prompt))
        .collect::<Result<_>>()?;
    let negative = (SampleSettings::resolve(config).guidance > 0.0)
        .then(|| prepare(&config.sample.negative_prompt))
        .transpose()?;
    Ok((prompts, negative))
}

/// Everything a run needs to write previews, or `None` when it writes none.
fn load_sampler(
    config: &TrainConfig,
    fingerprint: &str,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<Option<Sampler>> {
    if config.output.sample_every == 0 {
        return Ok(None);
    }
    let base = Path::new(&config.model.base);
    let (prompts, negative) = prepare_sample_prompts(config, fingerprint, |prompt| {
        bail!("{prompt:?} has gone missing from the dataset cache since the encode phase")
    })?;
    let vae = vae_path(&config.model, base);
    emit_phase(sink, PhaseName::Load, describe_checkpoint("VAE", &vae));
    let (_, _, vae_cfg, _) = variant_configs(config.model.variant);
    Ok(Some(Sampler {
        settings: SampleSettings::resolve(config),
        prompts,
        negative,
        vae: load_vae(&vae, vae_cfg, &cpu_device())?,
        training_adapter: training_adapter_path(&config.model, base),
        output_dir: config.output.dir.clone(),
    }))
}

/// Should item `done` of `total` report? Caps a countable phase at ~100
/// updates regardless of size (plus the last item), so a 261-site quantize or
/// a 5000-image warm pass stays a handful of events instead of a flood.
fn emit_every(done: usize, total: usize) -> bool {
    // Ceiling division, not truncating: at total = 261 a stride of 2 would
    // still emit 131 reports.
    let stride = total.div_ceil(100).max(1);
    done.is_multiple_of(stride) || done + 1 >= total
}

/// A byte count in the largest unit that still carries a significant digit —
/// `13.1 GiB`, `247.3 MiB`, `882 KiB`, `413 B`.
///
/// A fixed `{:.1} GiB` renders every fixture bundle, the ComfyUI VAE, and any
/// tokenizer-scale file as `0.0 GiB`, which reads as an *empty* file — the very
/// misreport [`describe_checkpoint`]'s `bytes > 0` guard exists to prevent.
fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB * KIB {
        format!("{:.1} GiB", b / (KIB * KIB * KIB))
    } else if b >= KIB * KIB {
        format!("{:.1} MiB", b / (KIB * KIB))
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// `"MMDiT (13.1 GiB) from raw.safetensors"` — the detail string for a
/// checkpoint load. The size comes from one `stat`; an unreadable size is
/// omitted rather than guessed (the file's absence is the loader's error to
/// report, not this label's).
fn describe_checkpoint(what: &str, path: &Path) -> String {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    match std::fs::metadata(path).map(|m| m.len()) {
        Ok(bytes) if bytes > 0 => format!("{what} ({}) from {name}", human_bytes(bytes)),
        _ => format!("{what} from {name}"),
    }
}

/// Emit a [`TrainEvent::Phase`] with no counters — the common shape.
fn emit_phase(sink: &mut dyn FnMut(TrainEvent), name: PhaseName, detail: String) {
    sink(TrainEvent::Phase {
        name,
        detail,
        counters: None,
    });
}

/// Emit a countable [`TrainEvent::Phase`].
fn emit_counted(
    sink: &mut dyn FnMut(TrainEvent),
    name: PhaseName,
    detail: String,
    done: u64,
    total: u64,
) {
    sink(TrainEvent::Phase {
        name,
        detail,
        counters: Some(PhaseCounters::new(done, total)),
    });
}

/// The checkpointing split. Since #134 the diffusion path's
/// `grad_checkpointing` means **block-level** checkpointing
/// (`block_ckpt::checkpointed_step` — block inputs stored, block interiors
/// recomputed in backward), not burn's `BalancedCheckpointing`: the #132
/// attribution measured Balanced pinning the whole trunk interior anyway
/// (67.9 GiB logical demand — ADR-0005 Addendum 2), so both arms now run
/// plain `Autodiff` and the knob selects the step implementation inside
/// `run_diffusion`. (`BurnTrainer` keeps its Balanced split — synthetic
/// models fit either way.)
fn dispatch_checkpointing(
    config: &TrainConfig,
    stop: &StopSignal,
    watch: &DeviceWatch,
    device: Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<RunOutcome> {
    if config.compute.grad_checkpointing {
        sink(TrainEvent::Warning {
            message: "block-level gradient checkpointing enabled: block inputs stored, \
                      block interiors recomputed in backward — lower memory, slower steps"
                .into(),
        });
    }
    run_diffusion(config, stop, watch, device, sink)
}

/// The adapter that gives every loaded param the device's working float dtype.
///
/// burn-store keeps the file's dtype on the param it creates, so without this a
/// stock Krea-2-Raw checkpoint (174 F32 + 256 BF16 tensors) puts BF16 params on
/// a backend that has no such kernels, or mixes dtypes inside one: observed on
/// wgpu f16 as `first.forward` saturating to f16's maximum and NaN'ing the whole
/// forward. The cast itself is burn-store's [`FloatCastAdapter`].
///
/// A non-float tensor aimed at a parameter becomes a load error naming the
/// dtype. Passed through, it would panic inside burn's module traversal
/// (`Expected float dtype`), which aborted the process while unwinding. Only
/// for modules whose parameters are all float, as every model here is.
#[derive(Clone)]
struct FloatParams {
    target: DType,
}

impl FloatParams {
    fn on(device: &Device) -> Self {
        Self {
            target: device.settings().float_dtype.into(),
        }
    }
}

impl ModuleAdapter for FloatParams {
    fn adapt(&self, tensor: PackTensor, ctx: ModuleContext<'_>) -> PackTensor {
        if tensor.dtype.is_float() {
            return FloatCastAdapter::to(self.target).adapt(tensor, ctx);
        }
        let dtype = tensor.dtype;
        bridge::deferred(
            tensor.name,
            self.target,
            tensor.shape,
            tensor.param_id,
            move || {
                Err(PackError::ValidationError(format!(
                    "the file stores {dtype:?} where the model expects a float tensor"
                )))
            },
        )
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Load a component checkpoint into a freshly-initialized module.
///
/// `reject_unused` makes a file tensor that no parameter consumed an error, as
/// [`load_fp8_module`] and [`load_quant_module`] do.
#[allow(clippy::too_many_arguments)]
fn load_module<M: ModuleSnapshot>(
    mut module: M,
    path: &Path,
    remap: &[(&str, &str)],
    transpose_linears: bool,
    filter: Option<&str>,
    reject_unused: bool,
    kind: WeightFile,
    device: &Device,
) -> Result<M> {
    let what = kind.label();
    crate::fp8::refuse_integer_weights(path, kind)
        .with_context(|| format!("loading {what} from {}", path.display()))?;
    let remapper = KeyRemapper::from_patterns(remap.to_vec())
        .unwrap_or_else(|e| panic!("invalid {what} remap patterns: {e}"));
    // Skip enum-variant path segments: `Mmdit`'s `BaseLinear` sites are an
    // enum in the module tree, and burn-store would otherwise inject the
    // active variant name (`Plain`/`Quant`) into every key path
    // (`blocks.0.attn.wq.Plain.weight`), so the checkpoint's
    // `blocks.0.attn.wq.weight` would not match. Inert for enum-free modules
    // (the VAE/text encoder) — they contain no `Enum:` container.
    let mut store = SafetensorsStore::from_file(path)
        .remap(remapper)
        .skip_enum_variants(true);
    if let Some(pattern) = filter {
        store = store.with_regex(pattern).allow_partial(true);
    }
    // Every float tensor is cast to the backend's working float dtype — see
    // [`FloatParams`]: a stock checkpoint's F32/BF16 tensors must not
    // survive as-is into an f16 module's params.
    let cast = FloatParams::on(device);
    store = if transpose_linears {
        store.with_from_adapter(PyTorchToBurnAdapter.chain(cast))
    } else {
        store.with_from_adapter(cast)
    };
    let result = module
        .load_from(&mut store)
        .with_context(|| format!("loading {what} from {}", path.display()))?;
    if !result.errors.is_empty() {
        bail!(
            "{what} load errors from {}: {:?}",
            path.display(),
            result.errors
        );
    }
    if !result.missing.is_empty() {
        bail!(
            "{what} at {} is missing parameters: {:?}",
            path.display(),
            result.missing
        );
    }
    if reject_unused && !result.unused.is_empty() {
        bail!(
            "{what} at {} contains tensors the model does not consume: {:?}",
            path.display(),
            result.unused
        );
    }
    Ok(module)
}

/// Load a scaled-fp8 checkpoint into a freshly-initialized module — the fp8
/// twin of [`load_module`] (M15, #82). [`crate::fp8::load_fp8_snapshots`]
/// supplies the lazily-dequantizing f32 snapshots; the remap, the
/// `PyTorchToBurnAdapter` linear transpose, [`FloatParams`], and
/// `module.apply` are the exact machinery `SafetensorsStore::apply_to`
/// drives on the bf16/f32 path, so both loads land byte-equivalent params.
///
/// Unlike [`load_module`], `unused` is a hard error: after fp8 weights and
/// their consumed `*_scale` sidecars are accounted for, leftover tensors
/// (e.g. an fp8mixed repack's baked-in LoRA) mean the file is not a clean
/// repack of the model this config names. The guard is sound only while
/// [`Mmdit`] contains no burn normalization modules: the Applier's
/// alternative-param-name lookup (serving burn LayerNorm/RmsNorm's
/// `weight`→`gamma` rename) deliberately does not mark the file-side key
/// visited, so adopting those modules would land their keys in `unused` and
/// false-positive this error. Mmdit's norms are custom `ZRmsNorm` with
/// param `scale`, which loads by name.
pub fn load_fp8_module<M: ModuleSnapshot>(
    mut module: M,
    path: &Path,
    remap: &[(&str, &str)],
    what: &str,
    device: &Device,
) -> Result<M> {
    let snapshots = crate::fp8::load_fp8_snapshots(path).with_context(|| {
        format!(
            "loading {what} (scaled fp8 or int8 ConvRot) from {}",
            path.display()
        )
    })?;
    let remapper = KeyRemapper::from_patterns(remap.to_vec())
        .unwrap_or_else(|e| panic!("invalid {what} remap patterns: {e}"));
    let (snapshots, _) = remapper.remap(snapshots);
    // Same adapter chain as [`load_module`]'s transpose_linears=true arm.
    let cast = FloatParams::on(device);
    let adapter: Box<dyn ModuleAdapter> = Box::new(PyTorchToBurnAdapter.chain(cast));
    // `skip_enum_variants = true`: `Mmdit`'s `BaseLinear` enum sites must not
    // inject a variant name into key paths — see [`load_module`].
    let result = module.apply(snapshots, None, Some(adapter), true);
    if !result.errors.is_empty() {
        bail!(
            "{what} load errors from {}: {:?}",
            path.display(),
            result.errors
        );
    }
    if !result.missing.is_empty() {
        bail!(
            "{what} at {} is missing parameters: {:?}",
            path.display(),
            result.missing
        );
    }
    if !result.unused.is_empty() {
        bail!(
            "{what} at {} contains tensors the model does not consume \
             (not a clean scaled-fp8 or int8 ConvRot repack of this architecture): {:?}",
            path.display(),
            result.unused
        );
    }
    Ok(module)
}

/// Load a **ComfyUI-fp8-packed** Qwen3-VL text encoder — the fp8 twin of
/// [`load_module`]'s filtered encoder arm (the ComfyUI-scattered-file arc,
/// Phase 3). A scattered ComfyUI
/// `models/text_encoders/qwen/qwen3vl_*_fp8_scaled.safetensors` poses three
/// blockers a stock HF `text_encoder/model.safetensors` does not, each dodged
/// here:
///
/// 1. **Key prefix.** ComfyUI ships HF-Qwen naming (`model.layers.N.…`,
///    `model.embed_tokens.weight`, `model.norm.weight`) where loractl's tree
///    is keyed `language_model.*`; [`Qwen3VlEncoder::key_remap`] rewrites the
///    prefix, on the non-fp8 path too.
/// 2. **fp8 dtype.** The text projections are `F8_E4M3` + `weight_scale`
///    sidecars, which burn-store cannot load (it errors on the dtype
///    before any adapter runs). So the snapshots come from
///    [`crate::fp8::load_fp8_snapshots`] — the same LUT-dequant source the
///    denoiser uses — which pairs the scalar `weight_scale`s and drops the
///    `.comfy_quant`/`.input_scale` inference markers. `fp8.rs` needs no
///    change.
/// 3. **Vision tower.** The file bundles ~315 `visual.*` keys plus the dead
///    post-`max(select_layers)` decoder layers and final `norm`, none of
///    which the text-only encoder consumes. After the remap the snapshots are
///    pre-filtered to [`Qwen3VlEncoder::load_filter`] (`^language_model\.`),
///    dropping every `visual.*` key BEFORE the applier — so the vision tower
///    never reaches `unused`. The dead `language_model.*` tensors that survive
///    the filter DO land in `unused`, which — exactly like [`load_module`]'s
///    filtered arm, and unlike [`load_fp8_module`] — is tolerated. Genuine
///    `missing`/`errors` still bail.
///
/// The adapter chain (PyTorch `[out, in]` linear transpose → cast to the
/// backend float dtype) is [`load_module`]'s `transpose_linears = true` path
/// verbatim, so an fp8 repack and a stock bf16 checkpoint land byte-equivalent
/// params.
pub fn load_fp8_encoder(
    mut encoder: Qwen3VlEncoder,
    path: &Path,
    what: &str,
    device: &Device,
) -> Result<Qwen3VlEncoder> {
    let snapshots =
        crate::fp8::load_fp8_snapshots_of(path, WeightFile::TextEncoder).with_context(|| {
            format!(
                "loading {what} (scaled fp8 or int8 ConvRot) from {}",
                path.display()
            )
        })?;
    let remapper = KeyRemapper::from_patterns(Qwen3VlEncoder::key_remap().to_vec())
        .unwrap_or_else(|e| panic!("invalid {what} remap patterns: {e}"));
    let (snapshots, _) = remapper.remap(snapshots);
    // Pre-filter to the text trunk BEFORE the applier: drop every `visual.*`
    // key so the vision tower never reaches `unused`. The dead post-select
    // layers + final `norm` survive as `language_model.*` and are tolerated
    // below (as in load_module's filtered arm).
    let filter = Regex::new(Qwen3VlEncoder::load_filter())
        .expect("the encoder load filter is a valid regex");
    let snapshots: Vec<PackTensor> = snapshots
        .into_iter()
        .filter(|s| filter.is_match(&s.name))
        .collect();
    // Same adapter chain as load_module's transpose_linears=true / the fp8
    // denoiser path: the encoder's projections are genuine PyTorch nn.Linear.
    let cast = FloatParams::on(device);
    let adapter: Box<dyn ModuleAdapter> = Box::new(PyTorchToBurnAdapter.chain(cast));
    // `skip_enum_variants = true` is inert (the encoder tree has no enum sites)
    // but matches every other load path in this module.
    let result = encoder.apply(snapshots, None, Some(adapter), true);
    if !result.errors.is_empty() {
        bail!(
            "{what} load errors from {}: {:?}",
            path.display(),
            result.errors
        );
    }
    if !result.missing.is_empty() {
        bail!(
            "{what} at {} is missing parameters: {:?}",
            path.display(),
            result.missing
        );
    }
    // `unused` is deliberately NOT checked: the vision tower is dropped by the
    // filter above, and the dead `language_model.norm`/post-select-layer
    // tensors are the encoder's expected leftovers.
    Ok(encoder)
}

/// Load a checkpoint into an **already-[`into_quantized`](Mmdit::into_quantized)**
/// MMDiT, quantizing each frozen base weight from the file **one tensor at a
/// time** — the quantized twin of [`load_module`] / [`load_fp8_module`]
/// (PR-B3, #96). `value` is the scheme the placeholders were built with
/// ([`quant_value`](crate::quant::quant_value): `Q8S` for int8, `Q4S` for int4).
///
/// ## Memory discipline (the whole point)
///
/// The full f32 MMDiT is ~49 GB; this loader must **never** materialize it. It
/// receives a module whose `Quant` sites already hold quantized placeholders
/// (the ~14 GB int8 / ~8 GB int4 skeleton) and overwrites every tensor through
/// two lazy, streaming seams — peak ≈ the quantized skeleton + ONE transient
/// f32 layer weight:
///
/// - **Base-linear WEIGHT keys** go through the per-tensor quant pass: force
///   the file snapshot to a single transient f32 `[d_out, d_in]` tensor,
///   quantize it to the chosen scheme (as the row chunks
///   [`dequant_chunk_rows`](crate::quant::dequant_chunk_rows) prescribes for
///   `chunk_bytes` — a pure function of `(shape, threshold)`, so the layout
///   matches the `into_quantized_chunked` skeleton by construction, #128),
///   replace the placeholder, drop the f32. The full-model f32 tensors are
///   never collected together.
/// - **Everything else** (norms, modulations, first/last/projector, the base
///   linears' biases, and any site `into_quantized` left `Plain` on an
///   unaligned `d_in`) flows through the store applier over the SAME lazy
///   snapshots — one tensor materialized at a time, exactly as
///   [`load_fp8_module`].
///
/// Snapshots are auto-detected scaled-fp8 or int8 ConvRot (dequantized to f32
/// lazily) or plain safetensors, then remapped with [`Mmdit::key_remap`].
///
/// ## Training adapter
///
/// `adapter` is folded into each weight it targets while that weight is f32, so
/// the base is quantized once, from the merged values. The sites left `Plain`
/// take their delta after the applier has loaded them.
///
/// This adds to the peak above: at an adapted site the full-size f32 delta is
/// alive next to the f32 weight (`chunk_bytes` does not split it), and the
/// factors of the sites still to come are on the device.
///
/// ## Weight orientation
///
/// A PyTorch `Linear` checkpoint weight is `[d_out, d_in]` (file layout) —
/// exactly what [`quantize_linear_weight`] consumes and what
/// [`Mmdit::into_quantized`] produces (it transposes burn's stored
/// `[d_in, d_out]` back to `[d_out, d_in]` before quantizing). So a raw base
/// weight is quantized **without a transpose** here; only the applier's `Plain`
/// path applies `PyTorchToBurnAdapter`'s transpose (to reach burn's storage).
///
/// ## Completeness (no silent partial load)
///
/// Every `Quant` site MUST find its weight in the checkpoint (else bail), the
/// applier must have no `unused` file tensors and no *genuine* `missing` param.
/// The applier legitimately reports each `Quant` weight as `missing` — it
/// visits the QFloat `Param<Tensor>`s via `map_float` (per row chunk, as
/// `{path}.weight.{i}` since the weight is a `Vec`) but their snapshot was
/// partitioned into the quant pass — so "missing" is filtered against the set
/// of weights the quant pass actually overwrote (matching both the bare
/// `.weight` key and its `.weight.{i}` chunk keys); anything left is a real
/// gap.
// `pub` so the on-box memory/quality probe (`examples/quant_probe.rs`) loads the
// real base through the EXACT path the trainer uses — the VRAM and dequant-error
// numbers it reports then describe production behavior, not a replica that could
// drift. Not part of the crate's stable surface; it moves with the trainer.
// The signature is a two-caller internal seam (trainer + on-box probe), and a
// one-off params struct would only move the same names one level down.
#[allow(clippy::too_many_arguments)]
pub fn load_quant_module(
    module: Mmdit,
    path: &Path,
    remap: &[(&str, &str)],
    what: &str,
    value: QuantValue,
    chunk_bytes: u64,
    adapter: Option<AdapterMerge>,
    device: &Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<Mmdit> {
    // 1. Lazy per-tensor snapshots (scaled fp8 and int8 ConvRot auto-detected
    //    from the header), remapped to module paths. Each materializes its
    //    tensor only when forced.
    let snapshots = if crate::fp8::needs_snapshot_loader(path)? {
        crate::fp8::load_fp8_snapshots(path).with_context(|| {
            format!(
                "loading {what} (scaled fp8 or int8 ConvRot) from {}",
                path.display()
            )
        })?
    } else {
        crate::fp8::load_plain_snapshots(path, WeightFile::Denoiser)
            .with_context(|| format!("loading {what} from {}", path.display()))?
    };
    let remapper = KeyRemapper::from_patterns(remap.to_vec())
        .unwrap_or_else(|e| panic!("invalid {what} remap patterns: {e}"));
    let (snapshots, _) = remapper.remap(snapshots);
    let stream = QuantStream {
        what,
        value,
        chunk_bytes,
        // The trainer reclaims once, after the load.
        reclaim_every: 0,
        layout: Box::new(PyTorchToBurnAdapter.chain(FloatParams::on(device))),
    };
    stream_quantized(module, snapshots, path, stream, adapter, device, sink)
}

/// A denoiser whose frozen base linears [`stream_quantized`] fills.
pub(crate) trait QuantBase: ModuleSnapshot {
    /// Every [`BaseLinear`] with its checkpoint key stem, the list the
    /// module's `into_quantized` quantizes.
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)>;
}

impl QuantBase for Mmdit {
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        Mmdit::all_base_linears_mut(self)
    }
}

/// How [`stream_quantized`] quantizes and loads one checkpoint.
pub(crate) struct QuantStream<'a> {
    /// The model's name in events and errors.
    pub what: &'a str,
    /// The scheme of the quantized sites.
    pub value: QuantValue,
    /// The row-chunk threshold in bytes (`0` disables chunking).
    pub chunk_bytes: u64,
    /// Return the device's freed buffers to the driver after every this many
    /// sites. `0` never does inside the loop.
    pub reclaim_every: usize,
    /// The adapter of the tensors that stay float: the Linear transpose, then
    /// the cast to the module's precision.
    pub layout: Box<dyn ModuleAdapter>,
}

/// Wait for the device's queued work, then return its freed buffers to the
/// driver. A failed operation is an error here.
fn reclaim(device: &Device) -> Result<()> {
    let sync = || {
        device
            .sync()
            .map_err(|e| anyhow!("the device reported: {e:?}"))
    };
    sync()?;
    device.memory_cleanup();
    sync()
}

/// Fill a module whose [`BaseLinear::Quant`] sites are placeholders from lazy
/// snapshots named by module path: the shared body of [`load_quant_module`]
/// and [`H3Dit::load_quantized`](crate::h3_dit::H3Dit::load_quantized). See
/// the former for the memory discipline and the accounting.
pub(crate) fn stream_quantized<M: QuantBase>(
    mut module: M,
    snapshots: Vec<PackTensor>,
    path: &Path,
    stream: QuantStream<'_>,
    mut adapter: Option<AdapterMerge>,
    device: &Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<M> {
    let QuantStream {
        what,
        value,
        chunk_bytes,
        reclaim_every,
        layout,
    } = stream;
    let mut by_key: HashMap<String, PackTensor> =
        snapshots.into_iter().map(|s| (s.name.clone(), s)).collect();

    // 2. Quant pass, ONE tensor at a time: overwrite each Quant site's
    //    quantized weight from the checkpoint. A site left Plain by
    //    into_quantized keeps its weight key in `by_key` for the applier
    //    (step 4).
    let mut quantized = 0usize;
    let mut left_plain = 0usize;
    let mut chunked_sites = 0usize;
    let mut total_chunks = 0usize;
    let mut covered: HashSet<String> = HashSet::new();
    let bases = module.all_base_linears_mut();
    let site_count = bases.len();
    if let Some(merge) = &adapter {
        merge.check_sites(bases.iter().map(|(site, _)| site.as_str()))?;
    }
    for (site, (path_key, base)) in bases.into_iter().enumerate() {
        // Throttled to ~100 updates: on the real model this loop dequantizes,
        // quantizes and stores 261 multi-hundred-MiB tensors.
        if emit_every(site, site_count) {
            emit_counted(
                sink,
                PhaseName::Quantize,
                format!("{what} {path_key}"),
                site as u64,
                site_count as u64,
            );
        }
        let weight_key = format!("{path_key}.weight");
        match base {
            BaseLinear::Quant(q) => {
                let snapshot = by_key.remove(&weight_key).ok_or_else(|| {
                    anyhow!(
                        "{what}: quantized base site {path_key} has no {weight_key} in the \
                         checkpoint {}",
                        path.display()
                    )
                })?;
                // Force ONE transient f32 [d_out, d_in] (plus its delta, when
                // the adapter targets this site); quantize (as row
                // chunks under the #128 threshold); drop it.
                let data = bridge::into_data(snapshot)
                    .map_err(|e| anyhow!("forcing {weight_key} from {}: {e:?}", path.display()))?
                    .convert_dtype(DType::F32);
                let mut w = Tensor::<2>::from_data(data, device);
                if let Some(merge) = &mut adapter {
                    let [d_out, d_in] = w.dims();
                    if let Some(delta) = merge.take_delta(&path_key, [d_in, d_out])? {
                        w = w + delta.transpose();
                    }
                }
                let chunks = quantize_linear_weight_chunked(w, value, chunk_bytes);
                if chunks.len() > 1 {
                    chunked_sites += 1;
                    // Count only SPLIT sites' chunks, so the warning's
                    // "split N sites into K chunks" arithmetic reads true.
                    total_chunks += chunks.len();
                }
                q.weight = chunks.into_iter().map(Param::from_tensor).collect();
                quantized += 1;
                covered.insert(weight_key);
            }
            // Unaligned d_in (tiny fixtures only): load the f32 weight via the
            // applier — leave its key in `by_key`.
            BaseLinear::Plain(_) => left_plain += 1,
        }
        // The f32 weight just quantized is freed, but its buffer stays in the
        // device's pool until it is reclaimed.
        if reclaim_every > 0 && (site + 1).is_multiple_of(reclaim_every) {
            reclaim(device).with_context(|| format!("{what}: quantizing {path_key}"))?;
        }
    }
    // The loop reports `site` BEFORE quantizing it, so its last in-loop report
    // is `site_count - 1` — a countable phase that ends at 99% and then simply
    // stops. Close it explicitly at `done == total`, the terminal snapshot a
    // consumer needs to retire the phase (and the CLI's decile throttle keys
    // its final line on `done == total`).
    if site_count > 0 {
        emit_counted(
            sink,
            PhaseName::Quantize,
            format!("{what} {site_count} base linear sites"),
            site_count as u64,
            site_count as u64,
        );
    }

    // 3. Loud accounting (review): a surprise misalignment on the real model —
    //    where every base linear is block-aligned and should quantize — must be
    //    visible here, not a silent OOM later.
    // Scheme label from the value's bit width: Q8S → "int8", Q4S → "int4".
    let scheme_label = format!("int{}", value.size_bits());
    sink(TrainEvent::Warning {
        message: format!(
            "{what}: {scheme_label}-quantized {quantized} frozen-base linear sites, {left_plain} \
             left full-precision (unaligned d_in)"
        ),
    });
    // Chunk accounting (#128): only when the threshold actually split a site,
    // so default runs over tiny fixtures keep their exact event stream.
    if chunked_sites > 0 {
        sink(TrainEvent::Warning {
            message: format!(
                "{what}: dequant chunking split {chunked_sites} of {quantized} quantized sites \
                 into {total_chunks} row chunks (threshold {chunk_bytes} bytes)"
            ),
        });
    }

    // 4. Applier over the REST — norms, modulations, first/last/projector, base
    //    biases, and any Plain base weight. Same adapter chain as load_module's
    //    transpose_linears=true / load_fp8_module path; `skip_enum_variants` so
    //    the BaseLinear enum sites don't inject `Plain`/`Quant` into key paths.
    let rest: Vec<PackTensor> = by_key.into_values().collect();
    let result = module.apply(rest, None, Some(layout), true);

    if !result.errors.is_empty() {
        bail!(
            "{what} load errors from {}: {:?}",
            path.display(),
            result.errors
        );
    }
    if !result.unused.is_empty() {
        bail!(
            "{what} at {} contains tensors the model does not consume: {:?}",
            path.display(),
            result.unused
        );
    }
    // Every quantized Quant weight is expected in `missing` (its QFloat params
    // are visited but their snapshot went to the quant pass). Since the weight
    // is a Vec of row chunks, the applier reports PER-CHUNK paths
    // (`{site}.weight.{i}`), so a missing entry is covered when it matches a
    // quant-pass key exactly OR is an index segment under one. A GENUINE
    // missing param is anything else — no silent gap.
    let covered_by = |p: &str| {
        covered.contains(p)
            || matches!(
                p.rsplit_once('.'),
                Some((prefix, idx))
                    if !idx.is_empty()
                        && idx.bytes().all(|b| b.is_ascii_digit())
                        && covered.contains(prefix)
            )
    };
    let real_missing: Vec<&(String, String)> = result
        .missing
        .iter()
        .filter(|(p, _)| !covered_by(p))
        .collect();
    if !real_missing.is_empty() {
        bail!(
            "{what} at {} is missing parameters: {:?}",
            path.display(),
            real_missing
        );
    }

    // 5. The sites step 2 skipped now hold their checkpoint weight.
    if let Some(mut merge) = adapter {
        for (site, base) in module.all_base_linears_mut() {
            if let BaseLinear::Plain(linear) = base {
                merge.fold_into(&site, linear)?;
            }
        }
        merge.finish(sink)?;
    }
    Ok(module)
}

/// Name the reading and the step in an error the device reported.
///
/// A read returns every error the backend recorded since the last one, so this
/// is where a failed launch ends the run.
fn checked_read<T>(read: Result<T, TensorReadError>, what: &str, step: u64) -> Result<T> {
    read.map_err(|err| {
        let message = format!(
            "{what} could not be read at step {step}: the device reported an error, so \
             this step did not compute. If an allocation failed, check what else holds \
             GPU memory (`nvidia-smi`) and the config's fit (`just step-probe`): {err}"
        );
        anyhow::Error::new(err).context(message)
    })
}

/// Drain the device queue and fail if any of its work did.
///
/// Called before every write, because the last update is queued after the step's
/// final readback and nothing else would notice that it failed. [`save_artifacts`]
/// calls it again after the write's own readbacks.
fn check_device(watch: &DeviceWatch, device: &Device, during: &str) -> Result<()> {
    let synced = device.sync();
    watch.check().with_context(|| during.to_string())?;
    synced.map_err(|err| anyhow!("{during}: the device reported an error: {err}"))
}

/// Write the adapter to `path` and the optimizer state beside it.
///
/// Both are read back from the device, and a task can fail during those reads,
/// so neither file is written unless the device is still clean after the last
/// one.
fn save_artifacts(
    set: &LoraAdapters,
    optim: &crate::resume::LoraOptimizer,
    metadata: &LoraMetadata,
    progress: crate::resume::OptimProgress,
    path: &Path,
    watch: &DeviceWatch,
    device: &Device,
) -> Result<()> {
    let sidecar = crate::resume::optim_sidecar_path(path);
    let state = crate::resume::read_optimizer_state(optim, set, progress)
        .with_context(|| format!("reading the optimizer state for {}", path.display()))?;
    export_adapters_checked(
        set,
        ExportFormat::Krea2Diffusers,
        Some(metadata),
        path,
        || {
            #[cfg(test)]
            watch.inject_readback_failure(path);
            check_device(watch, device, &format!("step {}", progress.steps_done))
        },
    )
    .with_context(|| format!("writing the adapter to {}", path.display()))?;
    if let Some(state) = state {
        state
            .write(&sidecar)
            .with_context(|| format!("writing the optimizer state for {}", path.display()))?;
    }
    Ok(())
}

/// Read a one-element tensor back to the host. This drains the device queue.
pub(crate) fn read_scalar(tensor: Tensor<1>, what: &str, step: u64) -> Result<f32> {
    checked_read(tensor.try_into_scalar::<f32>(), what, step)
}

/// What to check first when a loss or gradient is non-finite, for the precision
/// and backend this run uses.
fn non_finite_advice(compute: &ComputeConfig) -> &'static str {
    match (compute.precision, compute.backend) {
        (Precision::F16, _) => {
            "compute.precision is f16, so a value most likely exceeded f16's range; try f32"
        }
        (_, BackendKind::Ndarray) => {
            "Check optim.lr and the other hyperparameters (optim.weight_decay, lora.alpha, \
             lora.dropout), then the model files and the dataset cache for bad values"
        }
        _ => {
            "First check the log for `panicked on device runner thread`, and whether another \
             process holds GPU memory (`nvidia-smi`): work that was lost on the device \
             turns the numbers into garbage. Otherwise check optim.lr and the other \
             hyperparameters (optim.weight_decay, lora.alpha, lora.dropout)"
        }
    }
}

/// The warning for an update skipped over non-finite gradients. On f16 this is
/// the loss scale working as designed; on any other precision it is a symptom,
/// so the advice goes with it.
fn skipped_update_message(step: u64, loss_scale: f32, compute: &ComputeConfig) -> String {
    let skipped = format!("update skipped, loss scale now {loss_scale}");
    match compute.precision {
        Precision::F16 => format!("step {step}: non-finite f16 gradients — {skipped}"),
        _ => format!(
            "step {step}: non-finite gradients — {skipped}. {}",
            non_finite_advice(compute)
        ),
    }
}

/// Refuse to write an artifact once AdamW's state holds a NaN or an infinity.
///
/// A finite gradient whose square overflows leaves an infinite second moment.
/// Every later update of that weight is then zero, while the loss and the
/// gradients stay finite and no update is skipped.
///
/// f16 is exempt. There a gradient overflows when squared from 256 on, far
/// below what the loss scale admits, so single frozen weights are expected and
/// the rest still trains.
fn check_optimizer_state(
    optim: &crate::resume::LoraOptimizer,
    set: &LoraAdapters,
    step: u64,
    compute: &ComputeConfig,
) -> Result<()> {
    if compute.precision == Precision::F16 {
        return Ok(());
    }
    if let Some((key, bad)) = crate::resume::non_finite_moment(optim, set)? {
        bail!(
            "the optimizer state {key} contains {bad} at step {step}, so that weight can \
             no longer be trained, and the adapter was not written. {}",
            non_finite_advice(compute)
        );
    }
    Ok(())
}

/// The per-step loss invariants, shared by both step arms (block-checkpointed
/// and monolithic) since both report the same MSE, `mean(diff²)`. A healthy
/// value is finite **and** non-negative; each violation is a different bug and
/// both are worth ending the run for.
///
/// - **Non-finite** — numeric divergence. It poisons the adapters within one
///   optimizer step, and silently "training" NaNs for the remaining steps
///   wastes hours and exports garbage (observed with f16 on the real 12B
///   before the f32 encode split).
/// - **Negative** — impossible for a mean of squares, so the forward did not
///   compute what it reported. Observed on burn 0.21 (cubecl 0.10), where a
///   failed allocation panicked on the device thread, cubecl only logged it, and
///   the run went on over a corrupt buffer (ADR-0005). Bail instead of training
///   on it, and instead of exporting an adapter from it.
///
/// This is the backstop. Since cubecl 0.11 a buffer whose allocation or launch
/// failed carries that error, and so do results computed from it, so such a run
/// ends earlier, at the loss or gradient readback ([`checked_read`]). A partial
/// write clears the mark, which is why the model joins tensors with
/// [`cat`](crate::compute::cat). A panic outside a launch is still only logged and
/// [`Device::sync`] does not report it; [`DeviceWatch`] does, before this check
/// runs (ADR-0005, Addenda 5 and 6).
///
/// [ADR-0005]: ../../../docs/adrs/0005-int4-training-vram-bound.md
fn check_step_loss(loss_value: f32, step: u64, compute: &ComputeConfig) -> Result<()> {
    if !loss_value.is_finite() {
        bail!(
            "non-finite loss ({loss_value}) at step {step}. {}",
            non_finite_advice(compute)
        );
    }
    if loss_value < 0.0 {
        bail!(
            "negative loss ({loss_value}) at step {step} — impossible for a mean of squares, \
             so the forward did not compute what it reported. Check the run's log for \
             `panicked on device runner thread`: cubecl only logs those, so the run was \
             producing corrupt numbers rather than training. Re-measure the config's fit \
             with `just step-probe` — the gate is a zero-panic run"
        );
    }
    Ok(())
}

/// What to say about tag dropout before the encode phase, and whether it is a
/// warning: it is when the run is about to encode variants, which can take far
/// longer than the captions did, or when no caption lost a tag.
fn tag_dropout_report(
    config: &crate::config::DatasetConfig,
    cost: &TagDropoutCost,
    entry_bytes: usize,
) -> (bool, String) {
    let head = format!(
        "tag dropout {}: {} variants per caption, {} of {} captions have droppable tags",
        config.caption_tag_dropout_rate,
        config.caption_tag_dropout_variants,
        cost.droppable,
        cost.images
    );
    if cost.subsets == 0 {
        let tail = "no variant dropped a tag, so training runs as if it were off; raise \
                    dataset.caption_tag_dropout_rate or dataset.caption_tag_dropout_variants";
        (true, format!("{head}; {tail}"))
    } else if cost.encodes > 0 {
        let size = human_bytes((cost.encodes * entry_bytes) as u64);
        let n = cost.encodes;
        (
            true,
            format!("{head}; {n} extra captions to encode first ({size} of cache)"),
        )
    } else {
        (false, format!("{head}; all {} cached", cost.subsets))
    }
}

/// The tag-dropout half of the dataset phase line; empty at rate `0`.
fn tag_dropout_note(config: &crate::config::DatasetConfig) -> String {
    if config.caption_tag_dropout_rate > 0.0 {
        format!(
            ", tag dropout {} over {} variants",
            config.caption_tag_dropout_rate, config.caption_tag_dropout_variants
        )
    } else {
        String::new()
    }
}

/// One training job on `device`, which has autodiff: re-read the cache
/// [`encode_phase`] populated, load the MMDiT, and train the injected LoRA.
fn run_diffusion(
    config: &TrainConfig,
    stop: &StopSignal,
    watch: &DeviceWatch,
    device: Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<RunOutcome> {
    let total = config.steps.max(1);
    let base = PathBuf::from(&config.model.base);
    let variant = config.model.variant;
    let (mmdit_cfg, _, _, max_length) = variant_configs(variant);
    let fingerprint = encoder_fingerprint(variant, max_length);
    let sampler = load_sampler(config, &fingerprint, sink)?;

    // Seeds the adapter init and LoRA dropout. Timesteps and noise come from
    // `crate::draws`, which is keyed by the step. It follows the sampler's
    // load, so that sampling cannot move these draws.
    device.seed(config.seed);

    let patch = mmdit_cfg.patch;

    // ---- Phase 1: PLAN over the cache the f32 encode phase just wrote —
    // file paths and shapes, no tensors (#175). `plan_dataset` takes no
    // encoder closures at all, so the training phase structurally cannot
    // re-encode at the training precision (f16 encoders are exactly the bug
    // this split exists to prevent); a missing cache file after
    // `encode_phase` means the dataset changed mid-run and is its error to
    // report.
    let prepared = plan_dataset(&config.dataset, &fingerprint, |p| {
        // Pure header reads here (the encode phase already ran), so this is
        // throttled unconditionally — it exists to prove the run is moving
        // through a large dataset, not to narrate every file.
        if emit_every(p.done, p.total) {
            sink(TrainEvent::Phase {
                name: PhaseName::Dataset,
                detail: format!("reading cached {}", p.name),
                counters: Some(PhaseCounters::new(p.done as u64, p.total as u64)),
            });
        }
    })?;
    // The encode phase checked this too, but a run can reach here without one
    // (a warm `.loractl-cache/` from an older build, the very case the rank
    // check misses — `crate::cache_guard`).
    crate::cache_guard::check_conditioning_lengths(
        prepared.items.iter().map(|i| i.cond_shape[1]),
        max_length,
        &config.dataset.path,
        &fingerprint,
    )?;
    // Plans, not tensors: the step loop materializes exactly one batch at a
    // time. `plans.len()` still means what `batches().len()` always did,
    // including as the exported `ss_num_batches_per_epoch`.
    let plans = prepared.batches(config.dataset.batch_size.max(1) as usize);
    if plans.is_empty() {
        bail!("the dataset produced no batches");
    }
    // #219/#220: `None` at the default rates, in which case the step loop takes the
    // original `load_batch` path and nothing is drawn at all. A host-side,
    // stateless generator keyed by `(seed, global step, row)` — never
    // `Device::seed`, so the burn RNG stream (and every lazily-initialized `Param`
    // against it) is untouched, and a resumed run reproduces the pattern.
    let caption_policy = CaptionPolicy::from_config(&config.dataset, config.seed, plans.len())?;
    let caption_dropout = caption_policy
        .as_ref()
        .and_then(CaptionPolicy::whole_caption);
    emit_phase(
        sink,
        PhaseName::Dataset,
        format!(
            "{} examples, {} buckets, {} batches per epoch{}",
            prepared.entries.len(),
            prepared.buckets.len(),
            plans.len(),
            match &caption_dropout {
                Some(d) => format!(", caption dropout {}", d.rate()),
                None => String::new(),
            } + &tag_dropout_note(&config.dataset)
        ),
    );

    // ---- Phase 2: the denoiser + adapters. ----
    let denoiser = denoiser_path(&config.model, &base);
    emit_phase(
        sink,
        PhaseName::Load,
        describe_checkpoint("MMDiT", &denoiser),
    );
    // The frozen base stays off the autodiff device: its params join the graph
    // as constants.
    let base_device = device.clone().without_autodiff();
    // Optional assistant LoRA (#83), merged into the frozen base before LoRA
    // injection.
    let training_adapter = training_adapter_path(&config.model, &base);
    let merging = |path: &Path| format!("merging training adapter {}", path.display());
    let mmdit = if let Some(value) = quant_value(config.compute.quant) {
        // The loader merges while it quantizes, so the adapter is read first.
        let merge = match &training_adapter {
            Some(path) => {
                emit_phase(
                    sink,
                    PhaseName::Merge,
                    describe_checkpoint("training adapter", path),
                );
                let merge = AdapterMerge::open(path, &base_device, sink);
                Some(merge.with_context(|| merging(path))?)
            }
            None => None,
        };
        // Quantized frozen base (int8/int4, #96). `load_quant_module` streams
        // the checkpoint into the quantized skeleton one tensor at a time
        // (never the ~49 GB f32 model). `value` (`Q8S`/`Q4S`) is the scheme both
        // the skeleton and the streaming loader quantize with, and `chunk_bytes`
        // (from `compute.dequant_chunk_mib`, #128) the row-chunk threshold both
        // produce the same layout under (a pure function of shape + threshold).
        let chunk_bytes = u64::from(config.compute.dequant_chunk_mib) << 20;
        emit_phase(
            sink,
            PhaseName::Quantize,
            format!("building the int{} frozen-base skeleton", value.size_bits()),
        );
        let skeleton = Mmdit::init(mmdit_cfg, &base_device).into_quantized_chunked(
            value,
            chunk_bytes,
            &base_device,
        );
        let loaded = load_quant_module(
            skeleton,
            &denoiser,
            &Mmdit::key_remap(),
            "MMDiT",
            value,
            chunk_bytes,
            merge,
            &base_device,
            sink,
        )?;
        // The allocator keeps the buffers of the f32 tensors quantized above.
        // On a 24 GB card they leave too little room for the first step, whose
        // allocations then fail and are retried.
        check_device(watch, &base_device, "loading the quantized MMDiT")?;
        base_device.memory_cleanup();
        check_device(watch, &base_device, "loading the quantized MMDiT")?;
        loaded.no_grad()
    } else {
        let init = Mmdit::init(mmdit_cfg, &base_device);
        // Scaled-fp8 and int8 ConvRot repacks are auto-detected from the file
        // header, never from the variant or the filename — a bf16 official
        // checkpoint and a local repack both route to the right loader under
        // any name.
        let mut plain = if crate::fp8::needs_snapshot_loader(&denoiser)? {
            load_fp8_module(init, &denoiser, &Mmdit::key_remap(), "MMDiT", &base_device)?
        } else {
            load_module(
                init,
                &denoiser,
                &Mmdit::key_remap(),
                true,
                None,
                true,
                WeightFile::Denoiser,
                &base_device,
            )?
        }
        .no_grad();
        if let Some(path) = &training_adapter {
            emit_phase(
                sink,
                PhaseName::Merge,
                describe_checkpoint("training adapter", path),
            );
            merge_training_adapter(&mut plain, path, &base_device, sink)
                .with_context(|| merging(path))?;
        }
        plain
    };

    let sites = mmdit.injectable_sites();
    let mut set = build_adapters(&sites, &config.lora, &device)?;
    emit_phase(
        sink,
        PhaseName::Inject,
        format!(
            "{} LoRA adapters across {} injectable sites (rank {})",
            set.deltas.len(),
            sites.len(),
            config.lora.rank
        ),
    );

    let adapter_path = config
        .output
        .dir
        .join(format!("{}.safetensors", config.output.name));

    // Resume (#180). `config.resume` decides *what* is resumed and whether an
    // unfinished artifact is acceptable; this site only carries it out. The
    // historical trigger — "the final artifact exists" — survives as
    // `resume.auto: true`, the documented default, because removing it would
    // silently break every workflow that re-runs a config to extend an
    // adapter. `plan_resume` refuses a typo'd `resume.from` and an unfinished
    // auto-target rather than starting over in silence; see
    // [`crate::resume`] for why the two paths have different policies.
    //
    // The announcement is deferred until after the optimizer exists, so a
    // single Warning can name what WAS and was NOT restored. Nothing between
    // here and there can fail without the whole run failing.
    let plan = crate::resume::plan_resume(&config.resume, &config.output)?;
    let mut resume_deltas = 0usize;
    if let Some(plan) = &plan {
        resume_deltas = import_adapters(&mut set, ExportFormat::Krea2Diffusers, &plan.source)
            .with_context(|| format!("resuming from {}", plan.source.display()))?;
    }
    // `steps` is a TOTAL, not a remainder (`ResumeConfig`'s docs): an artifact
    // at step 200 resumed with `steps: 500` runs 201..=500. The batch cursor
    // below is derived from `step`, so continuing the counter also restores
    // the position in the epoch for free.
    let start_step = plan.as_ref().map(|p| p.start_step()).unwrap_or(1);

    // #251: how many rows this run's steps will actually train unconditioned.
    // The policy is pure in `(seed, step, row)`, so counting it here, before
    // the first step, is the exact figure the loop below substitutes — and
    // keeps it a setup `Phase` (phases never interleave with steps) rather
    // than a new wire event. A resume counts only the steps it runs.
    if let Some(dropout) = caption_dropout {
        let tally = dropout.tally(&plans, start_step..=total);
        emit_phase(
            sink,
            PhaseName::Dataset,
            format!(
                "caption dropout: {} of {} rows over steps {start_step}..={total} ({:.1}%)",
                tally.dropped,
                tally.rows,
                100.0 * tally.fraction()
            ),
        );
    }

    // The interop metadata (#154) every export below carries: trigger words,
    // the training record, and the dataset's bucket/tag frequencies. Built
    // once from the scan `prepare_dataset` already did — `steps_done` and the
    // finish timestamp are the only per-write fields, so each checkpoint
    // records its own progress. `started_at` is captured here, after the
    // (slow) model load, so it times the training loop rather than the setup.
    let started_at = crate::metadata::unix_now();
    let dataset_facts = crate::metadata::DatasetFacts {
        name: crate::metadata::dataset_name(&config.dataset.path),
        entries: &prepared.entries,
        buckets: &prepared.buckets,
        batches_per_epoch: plans.len(),
    };
    let base_model_file = denoiser
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());
    // `finished` is false for mid-run checkpoints: a step-5 file of a
    // 300-step run must not claim a training-finished time, or a consumer
    // computing duration from the pair gets a wrong answer for every
    // checkpoint. `modelspec.date` still lands (the builder falls back to
    // `started_at`), so a checkpoint is dated without claiming completion.
    // This run's entry in the run history (#296). `history_at` fills in the
    // last step per write, and leaves the entry out while no step has run.
    let inherited = plan.as_ref().map_or(&[][..], |p| &p.history);
    let this_run = crate::history::RunRecord {
        first_step: Some(start_step),
        last_step: None,
        unrecorded: false,
        started_at,
        dataset_hash: Some(prepared.content_hash.clone()),
        images: Some(prepared.entries.len()),
        learning_rate: Some(config.optim.lr),
        resumed_from: plan
            .as_ref()
            .and_then(|p| p.source.file_name())
            .map(|n| n.to_string_lossy().into_owned()),
    };
    let metadata_for = |steps_done: u64, finished: bool| {
        crate::metadata::build_metadata(&crate::metadata::RunFacts {
            config,
            steps_done,
            dataset: Some(dataset_facts.clone()),
            base_model_file: base_model_file.clone(),
            started_at,
            finished_at: finished.then(crate::metadata::unix_now).flatten(),
            history: &crate::history::history_at(inherited, &this_run, steps_done),
        })
    };

    let mut optim = lora_adamw(config.optim.weight_decay as f32);
    let mut loss_scale = LossScale::new();
    let mut updates_applied = 0u64;
    let checkpoint_every = config.output.checkpoint_every;

    // Optimizer state must be loaded AFTER `import_adapters`, which replaces
    // every factor and so mints fresh `ParamId`s — the ids the optimizer will
    // route by are the post-import ones (`crate::resume`).
    if let Some(plan) = &plan {
        let restored = match &plan.optim_state {
            Some(sidecar) => {
                let (next, restored) = crate::resume::load_optimizer_state(optim, &set, sidecar)
                    .with_context(|| {
                        format!("restoring optimizer state from {}", sidecar.display())
                    })?;
                optim = next;
                loss_scale = LossScale::resumed(restored.loss_scale, restored.clean_streak);
                Some(restored)
            }
            None => None,
        };
        let mut message = crate::resume::resume_message(
            plan,
            resume_deltas,
            restored.as_ref(),
            config.lora.dropout,
            total,
        );
        if start_step <= total
            && let Some(note) = crate::history::dataset_change_note(inherited, &this_run)
        {
            message.push(' ');
            message.push_str(&note);
        }
        sink(TrainEvent::Warning { message });
        if let Some(message) =
            crate::resume::schedule_horizon_warning(plan, &config.optim.schedule, total)
        {
            sink(TrainEvent::Warning { message });
        }
    }

    // #134: the block-checkpointed step runs the frozen denoiser on the
    // plain inner backend, and so does a preview. `valid()` is an Arc rewrap (no
    // copy) and the base never changes, so hoist it once. `None` when neither
    // needs it.
    let mmdit_inner =
        (config.compute.grad_checkpointing || sampler.is_some()).then(|| mmdit.valid());

    check_device(watch, &device, "loading the model")?;

    let sample =
        |step: u64, adapters: LoraAdapters, sink: &mut dyn FnMut(TrainEvent)| -> Result<()> {
            let (Some(sampler), Some(mmdit)) = (&sampler, &mmdit_inner) else {
                return Ok(());
            };
            let outcome = sampler.sample(
                step,
                mmdit,
                adapters,
                &base_device,
                |during| {
                    check_device(watch, &base_device, during)?;
                    stop.check()
                },
                |path| sink(TrainEvent::Sample { step, path }),
            );
            match outcome {
                // A preview can take minutes, so a stop abandons it. The caller
                // ends the run.
                Err(err) if err.is::<StopRequested>() => Ok(()),
                outcome => outcome,
            }
        };
    // The untouched model, to compare every later preview with. It also finds
    // out before any training whether a preview fits in GPU memory.
    //
    // A new adapter adds exactly zero, so it is left out. Running it would also
    // draw its lazily initialized factors here instead of in step 1, between
    // that step's dropout masks, and change what the run trains.
    if plan.is_none() {
        let none = LoraAdapters {
            deltas: Vec::new(),
            targets: Vec::new(),
        };
        sample(0, none, sink)?;
    }
    if start_step <= total && stop.is_requested() {
        return Ok(stopped(start_step - 1, None, sink));
    }

    for step in start_step..=total {
        // #212: the scheduled rate for this GLOBAL step. Pure in `(step, total)`,
        // so a resumed run (which starts at `plan.start_step()`) is already on
        // the curve — no warmup restart, no scheduler state to restore.
        let lr = config.optim.lr_at(step, total);
        // Round-robin over the plans, then materialize THIS batch only: read
        // its cached tensors, upload, use, drop at the end of the iteration
        // (#175). Batch order is unchanged, and the loader draws no RNG, so
        // the seed stream — and every pinned loss trajectory — is untouched.
        // Deliberately before the `FORWARD_START` probe boundary so the
        // retention ledger keeps measuring the forward, not the load.
        let plan = plan_for_step(&plans, step);
        let batch = match &caption_policy {
            // The substitution is chosen per row from the GLOBAL step, so a
            // resumed run (which starts its counter at `start_step`) draws
            // exactly the pattern the uninterrupted run would have.
            Some(policy) => prepared.load_batch_with(plan, step, policy, &device),
            None => prepared.load_batch(plan, &device),
        }
        .with_context(|| format!("loading the batch for step {step}"))?;
        let [b, z, h, w] = batch.latents.dims();
        let flat = z * h * w;
        let (gh, gw) = (h / patch, w / patch);

        // The M8 objective over the cached latents. Under `flow.shift_mode:
        // resolution` the sampler's shift follows this batch's bucket —
        // `exp(μ(gh·gw))`, ai-toolkit's Krea 2 dynamic shifting (#84).
        // Both draws are keyed by the GLOBAL step, so a resumed run gets the
        // ones the uninterrupted run would have used.
        let (t, eps) = crate::draws::step_draws(
            config.seed,
            step,
            [b, z, h, w],
            resolve_shift(config.flow, gh * gw),
            &device,
        );
        let x0 = batch.latents.clone();
        let xt = interpolate(
            x0.clone().reshape([b, flat]),
            eps.clone().reshape([b, flat]),
            t.clone(),
        )
        .reshape([b, z, h, w]);
        let target = patchify(
            velocity_target(x0.reshape([b, flat]), eps.reshape([b, flat])).reshape([b, z, h, w]),
            patch,
        );

        // Token layout: text first, image tokens on the patch grid.
        let img_tokens = patchify(xt, patch);
        let txt_len = batch.conditioning.dims()[1];
        let pos = krea2_positions(txt_len, gh, gw, b);
        let mask = crate::compute::cat(
            vec![
                batch.mask.clone().float(),
                Tensor::ones([b, gh * gw], &device),
            ],
            1,
        );

        let grads = if let Some(mmdit_inner) = mmdit_inner
            .as_ref()
            .filter(|_| config.compute.grad_checkpointing)
        {
            // #134 block-checkpointed step: capture the trunk on the plain
            // inner backend (no autodiff graph — nothing pinned), then head
            // loss + a reverse per-block sweep on standalone graphs. The
            // loss scale folds into the head seed (same S·loss semantics as
            // the monolithic arm below); the returned GradientsParams
            // carries every adapter grad by ParamId, exactly what
            // from_grads produces.
            crate::probe::phase("FORWARD_START", step);
            let stepped = crate::block_ckpt::checkpointed_step(
                mmdit_inner,
                &set,
                img_tokens.inner(),
                batch.conditioning.clone().inner(),
                t.inner(),
                pos,
                mask.inner(),
                target.inner(),
                loss_scale.scale(),
            );
            watch.check().with_context(|| format!("step {step}"))?;
            let (loss_value, grads) = checked_read(stepped, "the loss", step)?;
            crate::probe::phase("BACKWARD_END", step);
            check_step_loss(loss_value, step, &config.compute)?;
            sink(TrainEvent::Step {
                step,
                loss: loss_value,
                lr,
            });
            grads
        } else {
            crate::probe::phase("FORWARD_START", step);
            let pred = mmdit.forward_with_adapters(
                img_tokens,
                batch.conditioning.clone(),
                t,
                pos,
                mask,
                &set,
            );

            let diff = pred - target;
            let loss = diff.clone().mul(diff).mean();
            let loss_value = read_scalar(loss.clone(), "the loss", step);
            watch.check().with_context(|| format!("step {step}"))?;
            let loss_value = loss_value?;
            // The readback above synced the device, so the forward is truly
            // complete here — a meaningful ledger boundary.
            crate::probe::phase("FORWARD_END", step);
            // Checked BEFORE backward on this arm: a poisoned loss is not worth
            // spending a backward pass on.
            check_step_loss(loss_value, step, &config.compute)?;
            sink(TrainEvent::Step {
                step,
                loss: loss_value,
                lr,
            });

            // Loss scaling: backprop S·loss instead of loss. In f16 the
            // per-element loss gradient starts at 2·diff/N (~1e-4 at 256²) and
            // shrinks through 28 blocks, underflowing f16's normal range (6e-5)
            // to EXACTLY zero — observed on the real model as `lora_up` never
            // moving off its zero init while the loss stayed healthy. AdamW's
            // update is scale-invariant (m̂ and √v̂ both carry S, which cancels),
            // so scaling needs no un-scaling step and is a numeric no-op on f32
            // backends — it purely keeps f16 gradients representable.
            let scaled = loss * loss_scale.scale();
            crate::probe::phase("BACKWARD_START", step);
            let raw_grads = scaled.backward();
            crate::probe::phase("BACKWARD_END", step);
            GradientsParams::from_grads(raw_grads, &set)
        };

        // Dynamic-scale guard: one reduced scalar over every adapter
        // gradient (Inf/NaN propagate through the abs-sum). Non-finite ⇒
        // the scaled backward overflowed f16 — skip this update, halve the
        // scale, and continue; the loss itself was finite, so the run is
        // healthy. Identity-cost on f32 backends (always finite). The read
        // also reports a device error from the backward; the env var that
        // skips this check skips that too.
        let grads_finite = if std::env::var_os("LORACTL_SKIP_GRAD_CHECK").is_some() {
            true
        } else {
            let mut acc: Option<Tensor<1>> = None;
            for delta in &set.deltas {
                for id in [delta.lora_a.weight.id, delta.lora_b.weight.id] {
                    if let Some(g) = grads.get::<2>(id) {
                        let s = g.abs().sum();
                        acc = Some(match acc {
                            Some(a) => a + s,
                            None => s,
                        });
                    }
                }
            }
            match acc {
                Some(sum) => read_scalar(sum, "the gradient sum", step)?.is_finite(),
                None => true,
            }
        };

        watch.check().with_context(|| format!("step {step}"))?;

        if grads_finite {
            set = optim.step(lr, set, grads);
            updates_applied += 1;
            loss_scale.applied();
        } else {
            loss_scale.skipped();
            sink(TrainEvent::Warning {
                message: skipped_update_message(step, loss_scale.scale(), &config.compute),
            });
            if let Some(skips) = loss_scale.exhausted() {
                bail!(
                    "step {step}: the last {skips} updates were skipped for \
                     non-finite gradients with the loss scale already at its minimum \
                     ({}), so the run cannot recover. {}",
                    crate::loss_scale::MIN,
                    non_finite_advice(&config.compute)
                );
            }
        }

        #[cfg(test)]
        watch.inject_update_failure(step);
        crate::probe::phase("STEP_END", step);

        // The final step is written after the loop, stop or no stop. A run that
        // skipped every update has no progress to keep.
        let stopping = step < total && stop.is_requested();
        let scheduled = checkpoint_every > 0 && step % checkpoint_every == 0 && step != total;
        let mut written = None;
        if scheduled || (stopping && updates_applied > 0) {
            check_device(watch, &device, &format!("step {step}"))?;
            check_optimizer_state(&optim, &set, step, &config.compute)?;
            let path = config
                .output
                .dir
                .join(format!("checkpoint-{step}.safetensors"));
            save_artifacts(
                &set,
                &optim,
                &metadata_for(step, false),
                crate::resume::OptimProgress {
                    steps_done: step,
                    loss_scale: loss_scale.scale(),
                    clean_streak: loss_scale.clean_streak(),
                    started_at,
                },
                &path,
                watch,
                &device,
            )
            .with_context(|| format!("writing checkpoint at step {step}"))?;
            sink(TrainEvent::Checkpoint {
                step,
                path: path.clone(),
            });
            written = Some(path);
        }
        if stopping {
            let checkpoint = written.filter(|_| updates_applied > 0);
            return Ok(stopped(step, checkpoint, sink));
        }
        // After the checkpoint, so that a failed preview does not cost it.
        if config.output.sample_every > 0 && step % config.output.sample_every == 0 && step != total
        {
            sample(step, set.valid(), sink)?;
        }
    }

    // A zero-step resume runs no step and is not a failure. A warmup step at
    // rate 0 counts as applied.
    if start_step <= total && updates_applied == 0 {
        bail!(
            "every step of this run ({start_step}..={total}) had its update skipped for \
             non-finite gradients, so nothing was trained and no adapter was exported. {}",
            non_finite_advice(&config.compute)
        );
    }

    // The final artifact IS the interop artifact: a kohya-ss export, carrying
    // the `__metadata__` header a ComfyUI/Civitai-style consumer reads its
    // trigger words and training record from.
    // `steps_done` for the final artifact is the run's high-water mark, not
    // `total`: re-running an already-complete config (`start_step > total`,
    // zero steps executed) must not rewrite the header to claim FEWER steps
    // than the file it resumed from.
    let steps_done = total.max(start_step - 1);
    let final_metadata = metadata_for(steps_done, true);
    let save_final = |path: &Path| -> Result<()> {
        save_artifacts(
            &set,
            &optim,
            &final_metadata,
            crate::resume::OptimProgress {
                steps_done,
                loss_scale: loss_scale.scale(),
                clean_streak: loss_scale.clean_streak(),
                started_at,
            },
            path,
            watch,
            &device,
        )
    };
    check_device(watch, &device, &format!("step {steps_done}"))?;
    // A resumed run overwrites `adapter_path`, so the final step is also kept
    // under its step number. It is written first: a kill between the two then
    // leaves a finished file to resume from. A rerun that trained no steps has
    // nothing new to keep.
    if start_step <= total {
        check_optimizer_state(&optim, &set, steps_done, &config.compute)?;
        let path = config
            .output
            .dir
            .join(format!("checkpoint-{total}.safetensors"));
        save_final(&path)?;
        sink(TrainEvent::Checkpoint { step: total, path });
    }
    // A run that trained nothing has nothing to add to the file it resumed
    // from, so that file keeps the header of the run that did train it. A
    // `resume.from` into another path still writes its output.
    let unchanged = start_step > total && plan.is_some_and(|p| p.source_is(&adapter_path));
    if !unchanged {
        save_final(&adapter_path)?;
    }
    if start_step <= total {
        sample(total, set.valid(), sink)?;
    }
    sink(TrainEvent::Finished {
        adapter_path: adapter_path.clone(),
    });
    Ok(RunOutcome::Finished(adapter_path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelConfig, ModelVariant};
    use crate::cpu_device;

    fn model(
        base: &str,
        denoiser: Option<&str>,
        text_encoder: Option<&str>,
        vae: Option<&str>,
        tokenizer: Option<&str>,
    ) -> ModelConfig {
        ModelConfig {
            base: base.into(),
            variant: ModelVariant::Krea2,
            checkpoint: None,
            denoiser: denoiser.map(PathBuf::from),
            text_encoder: text_encoder.map(PathBuf::from),
            vae: vae.map(PathBuf::from),
            tokenizer: tokenizer.map(PathBuf::from),
            training_adapter: None,
        }
    }

    /// No override → the historical `base/<default>` layout, byte-identical to
    /// before this feature (the back-compat guarantee).
    #[test]
    fn no_override_uses_the_base_dir_layout() {
        let base = Path::new("/models/krea2-raw");
        let m = model("/models/krea2-raw", None, None, None, None);
        assert_eq!(
            vae_path(&m, base),
            base.join("vae/diffusion_pytorch_model.safetensors")
        );
        assert_eq!(
            text_encoder_path(&m, base),
            base.join("text_encoder/model.safetensors")
        );
        assert_eq!(
            tokenizer_path(&m, base),
            base.join("tokenizer/tokenizer.json")
        );
        assert_eq!(denoiser_path(&m, base), base.join("raw.safetensors"));
    }

    /// An **absolute** override is used verbatim — the scattered-ComfyUI case
    /// (each component in its own `models/<kind>/…` tree).
    #[test]
    fn absolute_overrides_are_verbatim() {
        let base = Path::new("/anything");
        let m = model(
            "/anything",
            Some("/comfy/models/diffusion_models/krea2/raw_fp8.safetensors"),
            Some("/comfy/models/text_encoders/qwen/enc_fp8.safetensors"),
            Some("/comfy/models/vae/qwen/vae.safetensors"),
            Some("/comfy/models/tokenizers/qwen/tokenizer.json"),
        );
        assert_eq!(
            denoiser_path(&m, base),
            Path::new("/comfy/models/diffusion_models/krea2/raw_fp8.safetensors")
        );
        assert_eq!(
            vae_path(&m, base),
            Path::new("/comfy/models/vae/qwen/vae.safetensors")
        );
        assert_eq!(
            text_encoder_path(&m, base),
            Path::new("/comfy/models/text_encoders/qwen/enc_fp8.safetensors")
        );
        assert_eq!(
            tokenizer_path(&m, base),
            Path::new("/comfy/models/tokenizers/qwen/tokenizer.json")
        );
    }

    /// A **relative** override joins onto `base` — so a `base` of the ComfyUI
    /// `models/` root plus relative subpaths reads cleanly.
    #[test]
    fn relative_overrides_join_onto_base() {
        let base = Path::new("/comfy/models");
        let m = model(
            "/comfy/models",
            Some("diffusion_models/krea2/raw_fp8.safetensors"),
            Some("text_encoders/qwen/enc_fp8.safetensors"),
            Some("vae/qwen/vae.safetensors"),
            None,
        );
        assert_eq!(
            denoiser_path(&m, base),
            base.join("diffusion_models/krea2/raw_fp8.safetensors")
        );
        assert_eq!(vae_path(&m, base), base.join("vae/qwen/vae.safetensors"));
        assert_eq!(
            text_encoder_path(&m, base),
            base.join("text_encoders/qwen/enc_fp8.safetensors")
        );
        // The un-overridden tokenizer still falls back to the base-dir layout.
        assert_eq!(
            tokenizer_path(&m, base),
            base.join("tokenizer/tokenizer.json")
        );
    }

    /// `denoiser` (full path) and `checkpoint` (filename-in-base) coexist:
    /// `denoiser` wins when set, else `checkpoint` still steers the filename.
    #[test]
    fn denoiser_override_supersedes_checkpoint() {
        let base = Path::new("/models");
        let mut m = model("/models", None, None, None, None);
        m.checkpoint = Some("turbo_fp8_scaled.safetensors".into());
        assert_eq!(
            denoiser_path(&m, base),
            base.join("turbo_fp8_scaled.safetensors")
        );
        m.denoiser = Some(PathBuf::from("/elsewhere/my.safetensors"));
        assert_eq!(
            denoiser_path(&m, base),
            Path::new("/elsewhere/my.safetensors")
        );
    }

    /// `training_adapter` (#83) resolves like the other component overrides:
    /// `None` → no path, absolute verbatim, relative onto `base`.
    #[test]
    fn training_adapter_path_resolution() {
        let base = Path::new("/comfy/models");
        let mut m = model("/comfy/models", None, None, None, None);
        assert_eq!(training_adapter_path(&m, base), None, "unset → None");

        m.training_adapter = Some(PathBuf::from("/abs/assistant.safetensors"));
        assert_eq!(
            training_adapter_path(&m, base),
            Some(PathBuf::from("/abs/assistant.safetensors")),
            "absolute is verbatim"
        );

        m.training_adapter = Some(PathBuf::from("loras/assistant.safetensors"));
        assert_eq!(
            training_adapter_path(&m, base),
            Some(base.join("loras/assistant.safetensors")),
            "relative joins onto base"
        );
    }

    /// The VAE key-scheme auto-detect: the diffusers-keyed tiny fixture reads as
    /// diffusers, the re-keyed ComfyUI-native fixture reads as native — so
    /// `encode_phase` picks `native_key_remap` vs `key_remap` without a flag.
    #[test]
    fn vae_native_scheme_is_autodetected_from_the_header() {
        assert!(
            !vae_is_native_keyed(Path::new(
                "tests/fixtures/tiny-qwen-vae/diffusion_pytorch_model.safetensors"
            ))
            .expect("probe diffusers fixture"),
            "the diffusers-keyed fixture must NOT be detected as native"
        );
        assert!(
            vae_is_native_keyed(Path::new(
                "tests/fixtures/tiny-qwen-vae-native/qwen_image_vae.safetensors"
            ))
            .expect("probe native fixture"),
            "the ComfyUI-native-keyed fixture must be detected as native"
        );
    }

    /// The cache reader checks rank, not length, so a conditioning stack
    /// written by a different template build reads back clean and misaligned
    /// (`crate::cache_guard`, and #163's 18-vs-16 as the worked example). The
    /// fingerprint bump is the primary defence; this pins that the mechanical
    /// one is actually wired into the phase that reads the cache.
    ///
    /// The first pass writes a real cache with the tiny fixture's own
    /// encoders; only its *contents* are then rewritten, so the file name,
    /// fingerprint hashing and rank all stay exactly what the pipeline
    /// produces — a hand-built cache path would pin this test to a private
    /// naming scheme instead.
    #[test]
    fn a_conditioning_cache_of_the_wrong_length_is_refused_by_the_encode_phase() {
        use crate::config::DatasetConfig;
        use crate::export::OwnedF32Tensor;

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "loractl-stale-cache-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 9]))
            .save(dir.join("a.png"))
            .unwrap();
        std::fs::write(dir.join("a.txt"), "a tiny gradient").unwrap();

        let config = TrainConfig {
            model: ModelConfig {
                base: "tests/fixtures/tiny-krea2".into(),
                variant: ModelVariant::TinyKrea2,
                ..Default::default()
            },
            dataset: DatasetConfig {
                path: dir.clone(),
                resolution: 32,
                batch_size: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        encode_phase(&config, cpu_device(), &StopSignal::new(), &mut |_| {})
            .expect("the tiny fixture encodes offline");

        // The pre-#163 shape: the template's two leading positions still in
        // the stack. Rank 4, right dtype, wrong length.
        let cond = std::fs::read_dir(dir.join(".loractl-cache"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.to_string_lossy().ends_with(".cond.safetensors"))
            .expect("the encode pass wrote a conditioning cache");
        let stale = OwnedF32Tensor {
            shape: vec![1, 18, 2, 32],
            bytes: vec![0u8; 18 * 2 * 32 * 4],
        };
        let mask = OwnedF32Tensor {
            shape: vec![1, 18],
            bytes: vec![0u8; 18 * 4],
        };
        safetensors::serialize_to_file(
            vec![("conditioning", &stale), ("mask", &mask)],
            None,
            &cond,
        )
        .unwrap();

        let err = encode_phase(&config, cpu_device(), &StopSignal::new(), &mut |_| {})
            .expect_err("a 18-position stack cannot serve a 16-position run");
        let msg = format!("{err:#}");
        assert!(msg.contains("18 positions"), "{msg}");
        assert!(msg.contains("emits 16"), "{msg}");
        assert!(msg.contains(".loractl-cache"), "{msg}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Drives the real `encode_phase` for the real `Krea2` variant at
    /// `resolution`, int4 on a GPU backend, over a folder of `images` PNGs plus
    /// `extra` empty files. There is no model under `model.base`, so the call
    /// fails when it loads the VAE; returns the events emitted before that.
    fn encode_events_without_a_model(
        resolution: u32,
        images: usize,
        extra: &[&str],
    ) -> Vec<TrainEvent> {
        use crate::config::{BackendKind, ComputeConfig, DatasetConfig, Quant};
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "loractl-advisory-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..images {
            image::RgbImage::from_fn(8, 8, |x, y| image::Rgb([(x * 8) as u8, (y * 8) as u8, 7]))
                .save(dir.join(format!("{i}.png")))
                .unwrap();
        }
        for name in extra {
            std::fs::write(dir.join(name), "").unwrap();
        }
        // #200: the tokenizer is resolved BEFORE the VAE, and with none under
        // the (absent) base the resolver would fetch from the network. An
        // existing override file resolves offline (only its existence is
        // checked here).
        let tokenizer = dir.join("stub-tokenizer.json");
        std::fs::write(&tokenizer, "{}").unwrap();

        let config = TrainConfig {
            model: ModelConfig {
                // Deliberately absent: the run must not get far enough to care.
                base: dir.join("no-such-bundle").to_string_lossy().into_owned(),
                variant: ModelVariant::Krea2,
                tokenizer: Some(tokenizer),
                ..Default::default()
            },
            dataset: DatasetConfig {
                path: dir.clone(),
                resolution,
                batch_size: 1,
                ..Default::default()
            },
            compute: ComputeConfig {
                backend: BackendKind::Cuda,
                quant: Quant::Int4,
                grad_checkpointing: true,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut events: Vec<TrainEvent> = Vec::new();
        let err = encode_phase(&config, cpu_device(), &StopSignal::new(), &mut |e| {
            events.push(e)
        })
        .expect_err("there is no model to encode with");
        // Named so a future refactor that makes this Ok(()) — and quietly stops
        // exercising the callers' assertions — fails here instead.
        assert!(
            format!("{err:#}").contains("no-such-bundle/vae/"),
            "expected the missing VAE checkpoint to be what fails: {err:#}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
        events
    }

    fn warnings(events: &[TrainEvent]) -> Vec<(usize, &str)> {
        events
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match e {
                TrainEvent::Warning { message } => Some((i, message.as_str())),
                _ => None,
            })
            .collect()
    }

    /// The index of the first `Encode` phase event.
    fn first_encode(events: &[TrainEvent]) -> usize {
        events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    TrainEvent::Phase {
                        name: PhaseName::Encode,
                        ..
                    }
                )
            })
            .expect("the encode phase announces itself")
    }

    /// #179's *delivery*, not just its decision: the advisory has to reach the
    /// sink, and it has to get there before the first `Encode` event — which is
    /// what makes it precede the ~16 GB text-encoder load, the VAE, and every
    /// image decode behind that phase.
    ///
    /// Driven through the real `encode_phase`, because the wiring is the part
    /// no other test could see: `preflight_advisory` returns `None` for
    /// `TinyKrea2` by design, and every test that drives this trainer uses
    /// `TinyKrea2`, so the emit site was dead in the whole workspace — deleting
    /// it failed nothing.
    #[test]
    fn the_fit_advisory_reaches_the_sink_before_the_encode_phase() {
        let events = encode_events_without_a_model(1024, 1, &[]);
        let [(at, message)] = warnings(&events)[..] else {
            panic!("the 1024px int4 config must be warned about once: {events:#?}");
        };
        assert!(
            at < first_encode(&events),
            "the advisory must precede the encode phase: {events:#?}"
        );
        assert!(message.contains("4608"), "{message}");
    }

    /// The step loop loads one batch at a time (#175), so the number of images
    /// says nothing about the fit and a large dataset is not warned about.
    #[test]
    fn a_large_dataset_at_the_measured_resolution_is_not_warned_about() {
        let events = encode_events_without_a_model(512, 49, &[]);
        assert!(warnings(&events).is_empty(), "{events:#?}");
    }

    /// Images the scan skips because of their format get one warning, before
    /// the encode phase. Files that are not images do not count.
    #[test]
    fn skipped_image_formats_are_warned_about_once() {
        let events = encode_events_without_a_model(
            512,
            1,
            &["d.webp", "b.HEIC", "a.webp", "c.tiff", "0.txt", "notes.md"],
        );
        let [(at, message)] = warnings(&events)[..] else {
            panic!("expected one warning: {events:#?}");
        };
        assert!(at < first_encode(&events), "{events:#?}");
        assert!(message.contains("4 image(s)"), "{message}");
        assert!(message.contains("(a.webp, b.HEIC, c.tiff, …)"), "{message}");
        assert!(message.contains("loractl captions check"), "{message}");

        let events = encode_events_without_a_model(512, 1, &["0.txt", "notes.md"]);
        assert!(warnings(&events).is_empty(), "{events:#?}");
    }
}

#[cfg(test)]
mod tag_dropout_report_tests {
    use super::*;

    #[test]
    fn a_rate_that_dropped_nothing_is_a_warning_and_a_warm_cache_is_not() {
        let config = crate::config::DatasetConfig {
            caption_tag_dropout_rate: 0.02,
            ..Default::default()
        };
        let report = |subsets, encodes| {
            let cost = TagDropoutCost {
                images: 4,
                droppable: 4,
                subsets,
                encodes,
            };
            tag_dropout_report(&config, &cost, 1 << 20)
        };
        let (warn, text) = report(0, 0);
        assert!(warn && text.contains("as if it were off"), "{text}");
        let (warn, text) = report(5, 3);
        assert!(warn && text.contains("3 extra captions"), "{text}");
        assert!(text.contains("3.0 MiB"), "{text}");
        let (warn, text) = report(5, 0);
        assert!(!warn && text.contains("all 5 cached"), "{text}");
    }
}

#[cfg(test)]
mod phase_cadence_tests {
    use super::{emit_every, human_bytes};

    /// The size in a load phase's detail is the informative half of the line,
    /// so it must stay honest at every scale the trainer meets: the ~900 KB
    /// tiny-krea2 fixtures, the ~250 MB ComfyUI VAE, the 13 GB real denoiser.
    #[test]
    fn human_bytes_keeps_a_significant_digit_at_every_scale() {
        assert_eq!(human_bytes(902_660), "882 KiB"); // the tiny-krea2 VAE
        assert_eq!(human_bytes(262_144_000), "250.0 MiB"); // the ComfyUI VAE
        assert_eq!(human_bytes(14_066_212_045), "13.1 GiB"); // the real denoiser
        assert_eq!(human_bytes(413), "413 B");
        // The kill-test: nothing non-empty may render as a bare zero — a fixed
        // `{:.1} GiB` printed `0.0 GiB` for every one of these.
        for n in [1u64, 1024, 1_048_576, 50_000_000] {
            assert!(
                !human_bytes(n).starts_with("0.0"),
                "{n} bytes rendered as zero: {}",
                human_bytes(n)
            );
        }
    }

    /// The cadence claim the real-model phases rest on: a countable phase is
    /// capped at ~100 reports however large it gets. Asserted at the sizes the
    /// trainer actually hits — 53 tiny base linears (nothing dropped), 261 real
    /// ones, and a 5000-image warm dataset pass.
    #[test]
    fn countable_phases_are_capped_at_about_a_hundred_reports() {
        for total in [1usize, 53, 100, 261, 5_000, 100_000] {
            let reports = (0..total).filter(|&i| emit_every(i, total)).count();
            assert!(
                reports <= 101,
                "{total} items produced {reports} reports — the cadence must stay bounded"
            );
            // Small phases lose nothing: under the cap every item reports.
            if total <= 100 {
                assert_eq!(reports, total, "nothing may be dropped below the cap");
            }
            // The last item ALWAYS reports, so a phase never appears to stall
            // short of its total.
            assert!(
                emit_every(total - 1, total),
                "the final item of a {total}-item phase must report"
            );
        }
    }
}

#[cfg(test)]
mod update_failure_tests {
    use super::*;
    use crate::config::{DatasetConfig, LoraConfig, OutputConfig, TargetSpec};
    use crate::device_watch::{FAIL_READBACK_OF, FAIL_UPDATE_AT};

    /// A one-image dataset and the tiny Krea 2 bundle under a fresh directory.
    fn tiny_run(tag: &str, steps: u64, checkpoint_every: u64) -> (PathBuf, TrainConfig) {
        let root = std::env::temp_dir().join(format!("loractl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dataset = root.join("dataset");
        std::fs::create_dir_all(&dataset).unwrap();
        image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([x as u8, y as u8, 0]))
            .save(dataset.join("a.png"))
            .unwrap();
        std::fs::write(dataset.join("a.txt"), "a tiny gradient").unwrap();
        let config = TrainConfig {
            steps,
            task: TaskKind::FlowMatching,
            model: ModelConfig {
                base: "tests/fixtures/tiny-krea2".into(),
                variant: ModelVariant::TinyKrea2,
                ..Default::default()
            },
            lora: LoraConfig {
                dropout: 0.0,
                targets: vec![TargetSpec {
                    pattern: r"blocks\.".into(),
                    rank: None,
                    alpha: None,
                }],
                ..Default::default()
            },
            dataset: DatasetConfig {
                path: dataset,
                resolution: 32,
                batch_size: 1,
                ..Default::default()
            },
            output: OutputConfig {
                dir: root.join("out"),
                name: "lora".into(),
                checkpoint_every,
                sample_every: 0,
            },
            ..Default::default()
        };
        (root, config)
    }

    /// The update runs after the step's last readback, so only the check before
    /// the write can see it fail: once for a checkpoint, once for the end.
    #[test]
    fn a_failed_update_is_caught_before_the_write() {
        for checkpoint_every in [1, 0] {
            // Failing at step 1 of 2 hits the checkpoint, at 1 of 1 the end.
            let steps = if checkpoint_every == 1 { 2 } else { 1 };
            let tag = format!("update-failure-{checkpoint_every}");
            let (root, config) = tiny_run(&tag, steps, checkpoint_every);
            FAIL_UPDATE_AT.set(Some(1));
            let result = DiffusionTrainer.train(&config, &mut |_| {});
            FAIL_UPDATE_AT.set(None);
            let message = format!("{:#}", result.expect_err("the update failed"));
            let written = std::fs::read_dir(&config.output.dir).unwrap().count();
            let _ = std::fs::remove_dir_all(&root);
            assert!(
                message.contains("step 1: 1 GPU task(s) failed"),
                "{message}"
            );
            assert_eq!(written, 0, "checkpoint_every {checkpoint_every}: {message}");
        }
    }

    /// A write reads the weights back from the device, so a task can fail after
    /// the check that precedes it. The file must not reach its place then.
    #[test]
    fn a_failed_readback_leaves_no_file_behind() {
        // (failing adapter, steps, checkpoint_every, files left in output.dir)
        let cases: [(&str, u64, u64, &[&str]); 3] = [
            ("checkpoint-1.safetensors", 2, 1, &[]),
            ("checkpoint-1.safetensors", 1, 0, &[]),
            (
                "lora.safetensors",
                1,
                0,
                &["checkpoint-1.optim.safetensors", "checkpoint-1.safetensors"],
            ),
        ];
        for (case, (failing, steps, checkpoint_every, left)) in cases.into_iter().enumerate() {
            let tag = format!("readback-failure-{case}");
            let (root, config) = tiny_run(&tag, steps, checkpoint_every);
            FAIL_READBACK_OF.set(Some(failing));
            let mut finished = false;
            let result = DiffusionTrainer.train(&config, &mut |event| {
                finished |= matches!(event, TrainEvent::Finished { .. });
            });
            FAIL_READBACK_OF.set(None);
            let mut written: Vec<String> = std::fs::read_dir(&config.output.dir)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            written.sort();
            let _ = std::fs::remove_dir_all(&root);
            let message = format!("{:#}", result.expect_err("the readback failed"));
            assert!(message.contains("GPU task(s) failed"), "{message}");
            assert_eq!(written, left, "case {case}: {message}");
            assert!(!finished, "case {case}");
        }
    }
}

#[cfg(test)]
mod step_loss_tests {
    use super::skipped_update_message;
    use crate::config::{BackendKind, ComputeConfig, Precision};
    use crate::cpu_device;

    fn check_step_loss(loss: f32, step: u64) -> anyhow::Result<()> {
        super::check_step_loss(loss, step, &ComputeConfig::default())
    }

    /// The device's own reason must survive into the run's error, next to what
    /// was being read and when. `ndarray` never returns a read error, so the
    /// failure is built by hand.
    #[test]
    fn a_device_error_at_a_readback_names_the_reading_the_step_and_the_reason() {
        let failed: Result<f32, _> = Err(burn::backend::ExecutionError::WithContext {
            reason: "out of memory".into(),
        }
        .into());
        let msg = super::checked_read(failed, "the loss", 12)
            .expect_err("a failed read is not a value")
            .to_string();
        for expected in ["the loss", "step 12", "out of memory", "nvidia-smi"] {
            assert!(msg.contains(expected), "{expected:?} missing from: {msg}");
        }

        let healthy = burn::tensor::Tensor::<1>::from_floats([0.25], &cpu_device());
        assert_eq!(super::read_scalar(healthy, "the loss", 1).unwrap(), 0.25);
    }

    /// One overflowed second moment is fatal where it means divergence, and
    /// ordinary at f16, whose range a squared gradient leaves from 256 on.
    #[test]
    fn a_non_finite_optimizer_state_is_refused_except_at_f16() {
        use burn::optim::GradientsParams;
        let device = cpu_device().autodiff();
        let lora = crate::config::LoraConfig {
            targets: vec![crate::config::TargetSpec {
                pattern: r"blocks\.0\.attn\.wq$".into(),
                rank: None,
                alpha: None,
            }],
            ..Default::default()
        };
        let sites = crate::mmdit::MmditConfig::tiny_krea2().injectable_sites();
        let state = |grad: f32| {
            let set =
                crate::adapters::build_adapters(&sites, &lora, &device).expect("targets match");
            let up = &set.deltas[0].lora_b.weight;
            let mut grads = GradientsParams::new();
            grads.register(
                up.id,
                burn::tensor::Tensor::<2>::full(up.dims(), grad, &cpu_device()),
            );
            let mut optim = crate::adamw::lora_adamw(1e-4);
            let set = optim.step(1e-3, set, grads);
            (optim, set)
        };
        let check = |(optim, set): &(_, _), precision| {
            let compute = ComputeConfig {
                precision,
                ..ComputeConfig::default()
            };
            super::check_optimizer_state(optim, set, 9, &compute).map_err(|e| e.to_string())
        };

        let overflowed = state(1e25);
        for precision in [Precision::F32, Precision::Bf16] {
            let msg = check(&overflowed, precision).expect_err("1e25 squared is not an f32");
            assert!(
                msg.contains("blocks.0.attn.wq.lora_up.exp_avg_sq contains inf at step 9"),
                "{msg}"
            );
        }
        assert_eq!(check(&overflowed, Precision::F16), Ok(()));
        assert_eq!(check(&state(1.0), Precision::F32), Ok(()));
    }

    /// Every numeric-failure message names a cause that is possible on the
    /// configured precision and backend. Switching to f32 is no help to a run
    /// that is on it.
    #[test]
    fn the_advice_follows_the_configured_precision_and_backend() {
        let messages = |backend, precision| {
            let compute = ComputeConfig {
                backend,
                precision,
                ..ComputeConfig::default()
            };
            [
                super::check_step_loss(f32::NAN, 7, &compute)
                    .expect_err("non-finite")
                    .to_string(),
                skipped_update_message(7, 512.0, &compute),
            ]
        };

        for msg in messages(BackendKind::Wgpu, Precision::F16) {
            assert!(msg.contains("f16"), "{msg}");
            assert!(!msg.contains("optim.lr"), "{msg}");
        }
        for (backend, precision) in [
            (BackendKind::Cuda, Precision::F32),
            (BackendKind::Metal, Precision::Bf16),
        ] {
            for msg in messages(backend, precision) {
                assert!(!msg.contains("f16"), "{msg}");
                let contention = msg.find("nvidia-smi").expect("names contention");
                let lr = msg.find("optim.lr").expect("names the learning rate");
                assert!(contention < lr, "contention comes first: {msg}");
                assert!(msg.contains("device runner thread"), "{msg}");
            }
        }
        for msg in messages(BackendKind::Ndarray, Precision::F32) {
            assert!(!msg.contains("f16"), "{msg}");
            assert!(!msg.contains("nvidia-smi"), "no GPU to contend for: {msg}");
            assert!(msg.contains("optim.lr"), "{msg}");
        }
    }

    #[test]
    fn a_healthy_mse_passes() {
        for loss in [0.0f32, 1e-9, 0.42, 1234.5] {
            assert!(check_step_loss(loss, 3).is_ok(), "{loss} is a valid MSE");
        }
    }

    #[test]
    fn non_finite_losses_end_the_run() {
        for loss in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = check_step_loss(loss, 7).expect_err("must not train on a non-finite loss");
            assert!(
                err.to_string().contains("step 7"),
                "the message must name the step: {err}"
            );
        }
    }

    #[test]
    fn a_negative_mse_ends_the_run_and_names_the_oom_signature() {
        // The corruption a panic on the device thread leaves behind: cubecl
        // only logs it, so the run keeps going and a mean of squares comes back
        // negative. The message has to point at the real cause, or the next
        // reader debugs the loss instead of the fit.
        let err = check_step_loss(-0.0031, 12).expect_err("a mean of squares cannot be negative");
        let msg = err.to_string();
        for expected in [
            "step 12",
            "device runner thread",
            "step-probe",
            "zero-panic",
        ] {
            assert!(msg.contains(expected), "{expected:?} missing from: {msg}");
        }
    }

    #[test]
    fn negative_zero_is_not_a_failure() {
        // -0.0 is a legitimate zero loss (an exact-match forward), and
        // `-0.0 < 0.0` is false — pinned so a future rewrite to
        // `is_sign_negative()` cannot smuggle in a false positive.
        assert!(check_step_loss(-0.0, 1).is_ok());
    }
}

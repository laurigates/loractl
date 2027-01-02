//! Declarative training configuration.
//!
//! A run is fully described by a [`TrainConfig`], normally deserialized from a
//! YAML file (see `config/examples/`). Front-ends may override individual
//! fields (e.g. a `--lr` flag), but the config — not code paths — is the
//! source of truth for what a run does.

use crate::dataset::BUCKET_ALIGN;
use crate::family::FamilyInfo;
pub use crate::schedule::{ScheduleConfig, ScheduleKind};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::str::FromStr;

/// Everything needed to run one training job.
///
/// A `flow` field that the source leaves out gets the value the model variant
/// is trained with, in [`TrainConfig::deserialize`]. From then on `flow` is what
/// the run uses, as it is in a config built in Rust.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "WrittenConfig")]
pub struct TrainConfig {
    /// Number of optimization steps to run.
    ///
    /// A **total**, not an increment — this matters on a resume (#180). A run
    /// that continues a 200-step artifact with `steps: 500` runs steps
    /// 201..=500, and re-running an already-complete config trains *zero*
    /// steps rather than another full pass. See [`ResumeConfig`].
    pub steps: u64,

    /// RNG seed, for reproducible runs.
    pub seed: u64,

    /// Which training objective this run drives (M8, #19). Defaults to
    /// `classification` (the M2 demo), so every pre-M8 config runs unchanged.
    pub task: TaskKind,

    /// The base model to adapt.
    pub model: ModelConfig,

    /// LoRA adapter hyperparameters.
    pub lora: LoraConfig,

    /// Where the training data lives.
    pub dataset: DatasetConfig,

    /// Optimizer settings (has sensible defaults).
    pub optim: OptimConfig,

    /// Output/checkpointing settings (has sensible defaults).
    pub output: OutputConfig,

    /// Where a run picks training back up from (#180). Defaults to the
    /// historical behaviour — auto-resume from `output.dir/output.name` when
    /// that file already exists — so a config with no `resume:` block runs
    /// exactly as before.
    pub resume: ResumeConfig,

    /// Compute backend + device (defaults to the ndarray CPU backend, so an
    /// existing config with no `compute:` block runs exactly as before).
    pub compute: ComputeConfig,

    /// Rectified-flow sampler settings — only consulted when
    /// `task: flow-matching`. A field left out of a config file takes the
    /// default of `model.variant` ([`FamilyInfo::flow`](crate::family::FamilyInfo::flow)):
    /// the SD3/kohya production values for Krea 2.
    pub flow: FlowConfig,

    /// What the preview images of a Krea 2 run show and how they are sampled
    /// (#221). [`OutputConfig::sample_every`] switches them on.
    pub sample: SampleConfig,

    /// Author-supplied provenance embedded in the exported LoRA's
    /// safetensors `__metadata__` header (trigger words, title, license, …).
    /// Everything a *run* already knows — rank, alpha, lr, steps, buckets,
    /// tag frequency — is derived, not configured. See
    /// [`crate::metadata`].
    pub metadata: MetadataConfig,
}

/// [`TrainConfig`] as a source writes it: the same keys, with the `flow` fields
/// it does not mention still unset.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WrittenConfig {
    #[serde(default = "defaults::steps")]
    steps: u64,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    task: TaskKind,
    model: ModelConfig,
    lora: LoraConfig,
    dataset: DatasetConfig,
    #[serde(default)]
    optim: OptimConfig,
    #[serde(default)]
    output: OutputConfig,
    #[serde(default)]
    resume: ResumeConfig,
    #[serde(default)]
    compute: ComputeConfig,
    #[serde(default)]
    flow: WrittenFlow,
    #[serde(default)]
    sample: SampleConfig,
    #[serde(default)]
    metadata: MetadataConfig,
}

impl From<WrittenConfig> for TrainConfig {
    fn from(written: WrittenConfig) -> Self {
        let model_flow = FamilyInfo::of(written.model.variant).flow;
        Self {
            steps: written.steps,
            seed: written.seed,
            task: written.task,
            model: written.model,
            lora: written.lora,
            dataset: written.dataset,
            optim: written.optim,
            output: written.output,
            resume: written.resume,
            compute: written.compute,
            flow: written.flow.or(model_flow),
            sample: written.sample,
            metadata: written.metadata,
        }
    }
}

impl TrainConfig {
    /// The top-level keys of the schema. Every struct in it is
    /// `deny_unknown_fields` (#246), so an env layer that forwarded *every*
    /// `LORACTL_*` variable would reject unrelated operational knobs
    /// (`LORACTL_API_TOKEN`, `LORACTL_TURBO_FP`, …). Front-ends route only
    /// variables whose first segment is one of these; inside a section a typo
    /// is still an error. Pinned to the struct by a test.
    pub const TOP_LEVEL_KEYS: &[&str] = &[
        "steps", "seed", "task", "model", "lora", "dataset", "optim", "output", "resume",
        "compute", "flow", "sample", "metadata",
    ];

    /// Whether a `LORACTL_`-stripped env key (`optim__lr` before figment's
    /// split, `optim.lr` after it) addresses this schema: its first segment,
    /// cut at `.` or `__` only, names a top-level key (case-insensitive, like
    /// figment's own matching). A single `_` is not a boundary, so
    /// `output_base` (the API's `LORACTL_OUTPUT_BASE`) is *not* `output`.
    pub fn is_env_key(key: &str) -> bool {
        let first = key.split('.').next().unwrap_or(key);
        let first = first.split("__").next().unwrap_or(first);
        Self::TOP_LEVEL_KEYS
            .iter()
            .any(|k| k.eq_ignore_ascii_case(first))
    }

    /// Reject numeric values that would otherwise be clamped, train in the
    /// wrong direction, or fail after the model has loaded, and a backend that
    /// no longer exists. Every message names the config key. Called by every trainer before any backend work.
    ///
    /// `steps: 0` is not an error: the trainers run it as one step.
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.compute.backend == BackendKind::Candle {
            anyhow::bail!(CANDLE_REMOVED);
        }
        self.optim.validate(self.steps)?;
        self.dataset.validate()?;
        self.lora.validate()?;
        self.sample.validate()?;
        if self.task == TaskKind::FlowMatching {
            self.flow.validate()?;
        }
        Ok(())
    }
}

/// Reject `value` unless it is finite and greater than 0 as an `f32`, the type
/// the tensor ops receive it in (`1e39` is finite as `f64` and infinite there).
fn require_positive(key: &str, value: f64) -> anyhow::Result<()> {
    let v = value as f32;
    if !(v.is_finite() && v > 0.0) {
        anyhow::bail!("{key} = {value} must be a finite f32 greater than 0");
    }
    Ok(())
}

/// Reject `value` unless it is finite as an `f32`.
fn require_finite(key: &str, value: f64) -> anyhow::Result<()> {
    if !(value as f32).is_finite() {
        anyhow::bail!("{key} = {value} must be a finite f32");
    }
    Ok(())
}

impl Default for TrainConfig {
    /// A runnable synthetic-demo run: the M2 classification task on the CPU
    /// backend, at the same values a YAML that omits those keys would get.
    ///
    /// Hand-written rather than derived because a derived impl would give
    /// `steps: 0` while the serde default is `defaults::steps` (1000) — the
    /// two would silently disagree. Every field here either delegates to the
    /// matching `defaults::` function or to the sub-struct's own `Default`.
    ///
    /// Intended use is `TrainConfig { steps: 3, ..Default::default() }`: state
    /// the handful of fields a test or front-end actually cares about, and let
    /// the rest track the documented defaults instead of being restated at
    /// every construction site.
    fn default() -> Self {
        Self {
            steps: defaults::steps(),
            seed: 0,
            task: TaskKind::default(),
            model: ModelConfig::default(),
            lora: LoraConfig::default(),
            dataset: DatasetConfig::default(),
            optim: OptimConfig::default(),
            output: OutputConfig::default(),
            resume: ResumeConfig::default(),
            compute: ComputeConfig::default(),
            flow: FlowConfig::default(),
            sample: SampleConfig::default(),
            metadata: MetadataConfig::default(),
        }
    }
}

/// Author-supplied metadata for the exported adapter's `__metadata__` header.
///
/// The `.safetensors` format carries a JSON header ahead of the tensor data,
/// so a trainer can embed provenance directly in the artifact — which is how
/// ComfyUI/Forge/A1111/Civitai learn a LoRA's trigger words, base model, and
/// training hyperparameters. Only the fields a run *cannot* know go here; the
/// rest ([`crate::metadata::build_metadata`]) is derived from the
/// [`TrainConfig`] and the dataset.
///
/// `#[serde(default)]` on the struct plus the hand-written [`Default`] means
/// every existing YAML — which carries no `metadata:` block — deserializes
/// unchanged and still gets the derived (`ss_*`/`modelspec.*`) fields.
///
/// **Scope:** this block applies to the **diffusion** trainer's interop
/// exports (`model.base` pointing at a Krea 2-layout checkpoint). The
/// synthetic/MNIST `BurnTrainer` demo writes a burn-native adapter plus a
/// JSON sidecar instead, and ignores this block — its adapter is attached to
/// no public base model, so it is not an ecosystem artifact. Setting
/// `metadata:` in `config/examples/lora.yaml` is a no-op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetadataConfig {
    /// Write the `__metadata__` header at all. `true` by default — an
    /// adapter with no metadata is the worst-behaved artifact in the
    /// ecosystem (a UI can show no trigger word and no base model). Set
    /// `false` for a byte-reproducible export (the derived fields embed a
    /// timestamp) or to keep run details out of a published file.
    pub embed: bool,
    /// The caption tokens that activate this LoRA, e.g. `["sks dog"]`.
    /// Emitted as `ss_trained_words` (a JSON array) and, for the first entry,
    /// `modelspec.trigger_phrase`.
    pub trigger_words: Vec<String>,
    /// Human-readable name (`modelspec.title`). Defaults to
    /// [`OutputConfig::name`] when unset.
    pub title: Option<String>,
    /// One-line summary (`modelspec.description`).
    pub description: Option<String>,
    /// Who trained it (`modelspec.author`).
    pub author: Option<String>,
    /// SPDX id or free text (`modelspec.license`).
    pub license: Option<String>,
    /// Free-form tags for gallery/search UIs (`modelspec.tags`, comma-joined
    /// as the spec requires).
    pub tags: Vec<String>,
    /// Free-form note carried through as kohya's `ss_training_comment`.
    pub comment: Option<String>,
}

impl Default for MetadataConfig {
    fn default() -> Self {
        Self {
            embed: true,
            trigger_words: Vec::new(),
            title: None,
            description: None,
            author: None,
            license: None,
            tags: Vec::new(),
            comment: None,
        }
    }
}

/// The base model being adapted.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// `"synthetic"` (the M2 demo trainer), `"mnist"` (the demo trainer's
    /// opt-in real-MNIST path, `--features mnist`), or a local path to a
    /// Krea-2-Raw-layout checkpoint directory (`raw.safetensors`,
    /// `text_encoder/model.safetensors`, `tokenizer/tokenizer.json`,
    /// `vae/diffusion_pytorch_model.safetensors`) or a MOSS-Image one
    /// (`transformer/`, `text_encoder/`, and the same tokenizer and VAE names) —
    /// which routes the run to the M14 [`DiffusionTrainer`](crate::DiffusionTrainer). The routing
    /// itself is [`select_trainer`](crate::select_trainer).
    ///
    /// The four `*_path` overrides below let each component live **outside**
    /// this directory — so a ComfyUI install's scattered layout
    /// (`models/diffusion_models/…`, `models/text_encoders/…`,
    /// `models/vae/…`) works with no restructuring, duplicate files, or
    /// symlinks. When every component is overridden, `base` is used only as
    /// the root that relative overrides join onto and (until each is
    /// overridden) for the default component locations.
    pub base: String,
    /// Which architecture the checkpoint directory holds (M14). Explicit
    /// rather than inferred from tensor shapes — a config mistake should be
    /// a clear error, not a creative misinterpretation of a checkpoint.
    #[serde(default)]
    pub variant: ModelVariant,
    /// Optional denoiser filename **within `base`** overriding the variant
    /// default (`raw.safetensors` / `turbo.safetensors`) — e.g. a local
    /// scaled-fp8 repack like `krea2_turbo_fp8_scaled.safetensors` (M15,
    /// #82). fp8-vs-bf16 handling is auto-detected from the file header,
    /// not from this name. Env override: `LORACTL_MODEL__CHECKPOINT`
    /// (figment's `__` nesting — no CLI flag needed). Superseded by
    /// [`denoiser`](Self::denoiser) when that full-path override is set.
    #[serde(default)]
    pub checkpoint: Option<String>,
    /// Full path to the **denoiser** file, pointing directly at a scattered
    /// ComfyUI file (e.g. `models/diffusion_models/krea2/…fp8_scaled.safetensors`)
    /// instead of `base/<variant default | checkpoint>`. Absolute paths are
    /// used verbatim; relative paths join onto `base`. fp8-vs-bf16 (including
    /// ComfyUI's scaled-fp8 with `comfy_quant` markers) is auto-detected from
    /// the header. A folder of shards with its index, as MOSS-Image's
    /// `transformer/`, works too. A repack with integer weights (ComfyUI's int8 files) is
    /// refused before the encode phase; use bf16/f16/f32 or scaled-fp8 and set
    /// `compute.quant` instead. Env: `LORACTL_MODEL__DENOISER`.
    #[serde(default)]
    pub denoiser: Option<PathBuf>,
    /// Full path to the **text encoder**, overriding the one under `base`:
    /// Qwen3-VL's file `text_encoder/model.safetensors` for Krea 2, Qwen3.5-9B's
    /// folder `text_encoder` or a single file for MOSS-Image. Absolute verbatim; relative
    /// joins onto `base`. Env: `LORACTL_MODEL__TEXT_ENCODER`.
    #[serde(default)]
    pub text_encoder: Option<PathBuf>,
    /// Full path to the **VAE** file (Qwen-Image, or FLUX.2 for MOSS-Image),
    /// overriding
    /// `base/vae/diffusion_pytorch_model.safetensors`. Absolute verbatim;
    /// relative joins onto `base`. Env: `LORACTL_MODEL__VAE`.
    #[serde(default)]
    pub vae: Option<PathBuf>,
    /// Full path to the **tokenizer** `tokenizer.json`, overriding
    /// `base/tokenizer/tokenizer.json`. Absolute verbatim; relative joins
    /// onto `base`. Env: `LORACTL_MODEL__TOKENIZER`. A ComfyUI install ships
    /// no tokenizer file — when neither this override nor the base-dir file
    /// exists, the model-invariant Qwen3-VL tokenizer is fetched once and
    /// cached (see `hf::fetch_qwen3vl_tokenizer`). That source repo
    /// (`krea/Krea-2-Raw`) is **gated**: the fetch needs `HF_TOKEN` (or a saved
    /// `huggingface-cli login`) from an account that has accepted its terms at
    /// <https://huggingface.co/krea/Krea-2-Raw>. A warm cache needs nothing;
    /// otherwise set this field to a local `tokenizer.json` (any copy whose
    /// SHA-256 matches the pin) to skip the download entirely. An override that
    /// names a **missing** file is an error, never a silent fetch. Either
    /// failure surfaces at startup, before any checkpoint loads. MOSS-Image has
    /// its own pinned tokenizer, in an open repo, and accepts no other
    /// (`hf::fetch_moss_tokenizer`).
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    /// Optional path to a LoRA **training adapter** (`.safetensors`) merged into
    /// the frozen base at load, before LoRA injection — the Krea-2-Turbo
    /// assistant-LoRA seam (#83). For each targeted site the base weight is
    /// updated `W += (alpha/rank)·B·A`, nudging the distilled turbo weights back
    /// toward a raw-like state for training (ai-toolkit's distillation-aware
    /// turbo recipe). Absolute paths are used verbatim; relative paths join onto
    /// `base`. Env: `LORACTL_MODEL__TRAINING_ADAPTER`. With `compute.quant` each
    /// weight is merged just before it is quantized. The trained
    /// adapter still deploys on **plain** turbo — same interop contract as
    /// ai-toolkit, which inverts this merge before export. See
    /// [`crate::training_adapter`].
    #[serde(default)]
    pub training_adapter: Option<PathBuf>,
}

impl Default for ModelConfig {
    /// The M2 synthetic demo, every component override unset.
    ///
    /// Note this is **not** the same contract as deserialization: `base` has no
    /// `#[serde(default)]`, so a YAML omitting `model.base` is still an error.
    /// This impl exists for programmatic construction (tests, front-ends
    /// building a config field by field), where a runnable synthetic default is
    /// the useful starting point.
    fn default() -> Self {
        Self {
            base: "synthetic".into(),
            variant: ModelVariant::default(),
            checkpoint: None,
            denoiser: None,
            text_encoder: None,
            vae: None,
            tokenizer: None,
            training_adapter: None,
        }
    }
}

/// The model architectures loractl trains.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelVariant {
    /// The real ~12B `krea/Krea-2-Raw` stack.
    #[default]
    Krea2,
    /// Krea-2-Turbo (M15, #82) — architecturally identical to
    /// [`Krea2`](Self::Krea2) (same 430 tensor keys, same configs); differs
    /// only in the default denoiser filename (`turbo.safetensors`) and the
    /// typical checkpoint dtype (bf16 official, scaled-fp8 community
    /// repacks — auto-detected from the file header at load).
    Krea2Turbo,
    /// The dimension-matched tiny test bundle
    /// (`reference/krea2_reference.py`).
    TinyKrea2,
    /// MOSS-Image (#236), Base or SFT: both have this architecture.
    MossImage,
    /// The tiny MOSS-Image test bundle
    /// (`reference/moss_image_train_reference.py`).
    TinyMossImage,
}

// FromStr + Deserialize-through-FromStr: the same layer-parity pattern as
// `BackendKind`/`Precision`.
impl FromStr for ModelVariant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "krea2" | "krea-2" => Ok(Self::Krea2),
            "krea2-turbo" | "krea2turbo" | "turbo" => Ok(Self::Krea2Turbo),
            "tiny-krea2" | "tinykrea2" => Ok(Self::TinyKrea2),
            "moss-image" | "moss_image" | "mossimage" => Ok(Self::MossImage),
            "tiny-moss-image" | "tiny_moss_image" | "tinymossimage" => Ok(Self::TinyMossImage),
            other => Err(format!(
                "unknown model variant {other:?} \
                 (krea2|krea2-turbo|tiny-krea2|moss-image|tiny-moss-image)"
            )),
        }
    }
}

impl<'de> Deserialize<'de> for ModelVariant {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// LoRA adapter shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraConfig {
    /// Rank of the low-rank decomposition (the `r` in A·B).
    #[serde(default = "defaults::rank")]
    pub rank: u32,

    /// Scaling factor; the effective update is `(alpha / rank) · B·A`.
    #[serde(default = "defaults::alpha")]
    pub alpha: f32,

    /// Dropout applied to the adapter input during training.
    #[serde(default)]
    pub dropout: f32,

    /// Which base-model layers to inject adapters into, as path patterns.
    ///
    /// Each [`TargetSpec`] regex is matched against a base model's injectable
    /// site paths (e.g. `transformer\.h\.\d+\.attn\.c_attn`); a site matching any
    /// pattern gets a delta, sized by that pattern's `rank`/`alpha` override or
    /// the top-level `rank`/`alpha`. Empty by default, so an existing YAML with
    /// no `targets:` deserializes unchanged (the single-target M2–M4 paths do not
    /// consult it).
    #[serde(default)]
    pub targets: Vec<TargetSpec>,
}

impl Default for LoraConfig {
    /// Delegates to the same `defaults::` functions the `#[serde(default = …)]`
    /// attributes use, so the Rust and YAML defaults cannot drift apart.
    fn default() -> Self {
        Self {
            rank: defaults::rank(),
            alpha: defaults::alpha(),
            dropout: 0.0,
            targets: Vec::new(),
        }
    }
}

impl LoraConfig {
    /// Reject a zero rank, a non-positive or non-finite alpha (both including
    /// the per-target overrides), and a dropout outside `[0, 1)`.
    pub fn validate(&self) -> anyhow::Result<()> {
        let check = |prefix: &str, rank: Option<u32>, alpha: Option<f32>| {
            if rank == Some(0) {
                anyhow::bail!("{prefix}.rank = 0 must be at least 1");
            }
            match alpha {
                Some(alpha) => require_positive(&format!("{prefix}.alpha"), alpha as f64),
                None => Ok(()),
            }
        };
        check("lora", Some(self.rank), Some(self.alpha))?;
        for (i, target) in self.targets.iter().enumerate() {
            check(&format!("lora.targets[{i}]"), target.rank, target.alpha)?;
        }
        if !(0.0..1.0).contains(&self.dropout) {
            anyhow::bail!(
                "lora.dropout = {} must be in [0, 1) (0 disables dropout)",
                self.dropout
            );
        }
        Ok(())
    }
}

/// A LoRA injection target: a module-path pattern plus optional per-target
/// `rank`/`alpha` overrides.
///
/// `pattern` is a regex matched against a base model's injectable site paths.
/// `rank`/`alpha`, when `Some`, override the top-level [`LoraConfig`] values for
/// the sites this pattern matches; when `None` the global values apply.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TargetSpec {
    /// Regex matched against injectable site paths.
    pub pattern: String,
    /// Per-target rank override (falls back to [`LoraConfig::rank`]).
    #[serde(default)]
    pub rank: Option<u32>,
    /// Per-target alpha override (falls back to [`LoraConfig::alpha`]).
    #[serde(default)]
    pub alpha: Option<f32>,
}

/// How the aspect-ratio bucket set is generated (#148).
///
/// Like [`BackendKind`]/[`ShiftMode`], the enum and its `Deserialize` are
/// always compiled and route through `FromStr`, so the YAML and env layers
/// accept the same spellings (case-insensitive) and report the same clear
/// error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BucketMode {
    /// The fixed seven-ratio set (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16) —
    /// [`crate::dataset::generate_buckets`], and the backward-compatible
    /// default. Nails the ratios ordinary photography actually uses (a 4:3
    /// source discards ~0.9% of its pixels) and is *bad* at everything else:
    /// a 4:1 banner discards **55%**, because 16:9 is the widest box on
    /// offer.
    #[default]
    Aspects,
    /// A kohya-style symmetric 2-D grid: every
    /// [`BUCKET_ALIGN`](crate::dataset::BUCKET_ALIGN)-aligned box whose area
    /// fits inside `resolution²` and whose shorter side is at least
    /// [`DatasetConfig::min_bucket_resolution`], plus each box's
    /// transpose — [`crate::dataset::generate_grid_buckets`]. Caps the
    /// worst-case discarded fraction at ~4% across the whole 0.25–4.0 aspect
    /// range (that 4:1 banner becomes lossless), at the cost of being
    /// slightly *worse* than `aspects` for the seven ratios that list was
    /// hand-picked for (4:3 discards ~2.7% here). Opt in when the dataset is
    /// aspect-diverse, not by default.
    ///
    /// **It buys crop coverage with batch density.** Batches never mix
    /// buckets, so 65 buckets over a 20-image folder leaves most batches at
    /// size 1: `batch_size` quietly stops being honored, and the exported
    /// `ss_num_batches_per_epoch`/`ss_num_epochs` change with it.
    Grid,
}

// No `clap::ValueEnum` derive here on purpose (same reasoning as
// [`BackendKind`]): the vocabulary lives once in core. There is no CLI flag
// for this knob — the YAML and `LORACTL_DATASET__BUCKETING` env layers are
// the surface (the `model.checkpoint` / `flow.shift_mode` precedent: this is
// a per-dataset choice, not a per-invocation one).
impl FromStr for BucketMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "aspects" => Ok(Self::Aspects),
            "grid" => Ok(Self::Grid),
            other => Err(format!("unknown bucketing mode {other:?} (aspects|grid)")),
        }
    }
}

// Deserialize through `FromStr` (not the derive) so the YAML and env layers
// accept exactly the same spellings — see [`BackendKind`]'s `Deserialize` for
// the full rationale. `Serialize` stays derived (writes kebab-case), so a
// round-trip is stable.
impl<'de> Deserialize<'de> for BucketMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Upper bound of [`DatasetConfig::caption_tag_dropout_variants`]. Far above any
/// affordable cache; it keeps a typo from exhausting memory.
const MAX_TAG_DROPOUT_VARIANTS: u32 = 1024;

/// Where and how to read training data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetConfig {
    /// Folder of images alongside same-named `.txt` caption files.
    pub path: PathBuf,

    /// Target resolution for bucketing/resizing.
    #[serde(default = "defaults::resolution")]
    pub resolution: u32,

    /// Examples per training batch (per bucket — batches never mix buckets).
    /// M14; the synthetic tasks ignore it.
    #[serde(default = "defaults::batch_size")]
    pub batch_size: u32,

    /// Never Lanczos-**up**scale an image to fill its bucket (#147; kohya's
    /// `bucket_no_upscale`). A source smaller than its bucket instead gets a
    /// smaller [`BUCKET_ALIGN`](crate::dataset::BUCKET_ALIGN)-aligned box of
    /// the same aspect that fits inside it —
    /// [`fit_bucket`](crate::dataset::fit_bucket) — so the pixel pipeline is
    /// unchanged and no detail is invented. Boxes floor at `BUCKET_ALIGN`,
    /// with no `min_bucket_resolution` coupling: a 40×40 thumbnail in a 512px
    /// dataset trains as a 32×32 box rather than being stretched to fill one.
    ///
    /// Flipping this re-encodes only the *affected* latents — the latent
    /// cache key already carries the bucket box — and never the (far more
    /// expensive) conditioning cache.
    ///
    /// Env override: `LORACTL_DATASET__NO_UPSCALE` (no CLI flag).
    #[serde(default)]
    pub no_upscale: bool,

    /// How the bucket set is generated (#148). Default:
    /// [`BucketMode::Aspects`], the fixed seven-ratio set — read that enum's
    /// docs before switching, including the batch-density cost.
    ///
    /// Env override: `LORACTL_DATASET__BUCKETING` (no CLI flag).
    #[serde(default)]
    pub bucketing: BucketMode,

    /// Shortest bucket side in [`BucketMode::Grid`], in pixels; must be a
    /// multiple of [`BUCKET_ALIGN`](crate::dataset::BUCKET_ALIGN). `None` →
    /// `resolution / 2` (aligned down), which yields aspects from 1:4 to 4:1.
    /// Lower it for wider
    /// coverage at the cost of more buckets; the *longest* side is not a
    /// separate knob because the area budget already derives it
    /// (`h ≥ min ⟹ w ≤ resolution²/min`).
    ///
    /// Rejected with an error when [`Self::bucketing`] is
    /// [`BucketMode::Aspects`]. `deny_unknown_fields` (#246) only catches a
    /// key the schema does not know; this one is known but would be
    /// *ignored* in that mode, which is the same silent failure one level
    /// up — so refuse it out loud instead.
    ///
    /// Env override: `LORACTL_DATASET__MIN_BUCKET_RESOLUTION` (no CLI flag).
    #[serde(default)]
    pub min_bucket_resolution: Option<u32>,

    /// Per-example probability, in `[0, 1]`, that an example's caption is
    /// replaced by the **empty string** for one step (#219; kohya's
    /// `--caption_dropout_rate`). Default `0.0` = off, and off is exactly the
    /// pre-#219 behaviour: no empty-caption encode, no RNG, bit-identical
    /// trajectories.
    ///
    /// This is *task* perturbation, not [`LoraConfig::dropout`]'s *model*
    /// perturbation: on a dropped step the objective becomes "predict this
    /// image given nothing", so the adapter also learns the unconditional
    /// branch classifier-free guidance is built from. Without it an adapter
    /// only ever moves `ε_cond`, and a consumer's guidance scale `w`
    /// multiplies the adapter's whole contribution; with it, only the
    /// *difference* between the branches is amplified. It is a style /
    /// regularization tool more than a subject tool (a subject adapter often
    /// wants the concept confined to the conditional branch) — hence off.
    ///
    /// Applied at **batch assembly**, never baked into the per-stem
    /// conditioning cache (that would freeze each example's decision for the
    /// whole run). The drop pattern is a pure function of
    /// `(seed, global step, row)` from a dedicated host-side generator, so a
    /// resumed run reproduces it and the burn backend's RNG stream is
    /// untouched. Costs one extra cached conditioning tensor per run.
    ///
    /// Rejected unless finite and in `[0, 1]`
    /// ([`validate`](Self::validate)); rejected by the synthetic/MNIST
    /// trainers, which have no captions to drop. Whole-caption dropout does
    /// **not** decorrelate co-occurring tags; see
    /// [`caption_tag_dropout_rate`](Self::caption_tag_dropout_rate).
    ///
    /// Env override: `LORACTL_DATASET__CAPTION_DROPOUT_RATE` (no CLI flag).
    #[serde(default)]
    pub caption_dropout_rate: f32,

    /// Per-tag probability, in `[0, 1]`, that a comma-separated tag is missing
    /// from a caption for one step (#220; kohya's
    /// `--caption_tag_dropout_rate`). Default `0.0` = off: nothing extra is
    /// encoded and trajectories are unchanged.
    ///
    /// Tags that appear on every caption cannot be told apart, so what they
    /// describe attaches to the group. Dropping them independently lets each
    /// one work in a prompt that has only some of them. It does **not** detach
    /// a property that every image has from its token; that needs images
    /// without the property.
    ///
    /// Each distinct subset is a separate cached conditioning tensor (60 MiB on
    /// Krea 2), so a caption gets
    /// [`caption_tag_dropout_variants`](Self::caption_tag_dropout_variants)
    /// fixed subsets and training cycles through them, one per epoch. A prose
    /// caption is split at its commas too, so this is for tag captions.
    ///
    /// Rejected by the synthetic/MNIST trainers, and when no caption has a
    /// droppable tag.
    ///
    /// Env override: `LORACTL_DATASET__CAPTION_TAG_DROPOUT_RATE` (no CLI flag).
    #[serde(default)]
    pub caption_tag_dropout_rate: f32,

    /// Tag subsets cached per caption when
    /// [`caption_tag_dropout_rate`](Self::caption_tag_dropout_rate) is above
    /// `0`; at least 2. Default `4`. More variants approximate independent
    /// dropout better and cost encode time and disk in proportion. A run shorter
    /// than this many epochs encodes only the ones it reaches.
    ///
    /// Env override: `LORACTL_DATASET__CAPTION_TAG_DROPOUT_VARIANTS` (no CLI
    /// flag).
    #[serde(default = "defaults::caption_tag_dropout_variants")]
    pub caption_tag_dropout_variants: u32,

    /// How many leading tags are never dropped (kohya's `keep_tokens`). Default
    /// `1`, which protects a trigger word written first. Set `0` to let the
    /// first tag drop as well.
    ///
    /// Env override: `LORACTL_DATASET__CAPTION_KEEP_TAGS` (no CLI flag).
    #[serde(default = "defaults::caption_keep_tags")]
    pub caption_keep_tags: u32,
}

impl DatasetConfig {
    /// Reject a zero `batch_size`, an out-of-range tag-dropout variant count when
    /// tag dropout is on, and either caption dropout rate outside `[0, 1]`
    /// (NaN included — `!(0.0..=1.0).contains(&NaN)` is true, so a NaN cannot
    /// slip through a plain `<`/`>` pair). Called by every trainer before any
    /// backend work and again by the dataset entry points, which are `pub`.
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.batch_size == 0 {
            anyhow::bail!("dataset.batch_size = 0 must be at least 1");
        }
        if !(0.0..=1.0).contains(&self.caption_dropout_rate) {
            anyhow::bail!(
                "dataset.caption_dropout_rate = {} must be a probability in [0, 1] \
                 (0 disables caption dropout)",
                self.caption_dropout_rate
            );
        }
        if !(0.0..=1.0).contains(&self.caption_tag_dropout_rate) {
            anyhow::bail!(
                "dataset.caption_tag_dropout_rate = {} must be a probability in [0, 1] \
                 (0 disables tag dropout)",
                self.caption_tag_dropout_rate
            );
        }
        if self.caption_tag_dropout_rate > 0.0
            && !(2..=MAX_TAG_DROPOUT_VARIANTS).contains(&self.caption_tag_dropout_variants)
        {
            anyhow::bail!(
                "dataset.caption_tag_dropout_variants = {} must be between 2 (a single variant \
                 would drop the same tags for the whole run) and {MAX_TAG_DROPOUT_VARIANTS}",
                self.caption_tag_dropout_variants
            );
        }
        Ok(())
    }
}

impl Default for DatasetConfig {
    /// Empty path (the synthetic/MNIST tasks never read it), otherwise the same
    /// `defaults::` functions the serde attributes use. As with
    /// [`ModelConfig`], `path` has no `#[serde(default)]`, so a YAML omitting
    /// `dataset.path` still fails to deserialize.
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            resolution: defaults::resolution(),
            batch_size: defaults::batch_size(),
            no_upscale: false,
            bucketing: BucketMode::default(),
            min_bucket_resolution: None,
            caption_dropout_rate: 0.0,
            caption_tag_dropout_rate: 0.0,
            caption_tag_dropout_variants: defaults::caption_tag_dropout_variants(),
            caption_keep_tags: defaults::caption_keep_tags(),
        }
    }
}

/// Optimizer configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimConfig {
    /// Learning rate. With a non-default [`schedule`](Self::schedule) this is
    /// the **peak** rate the schedule is relative to (and what `--lr` sets).
    pub lr: f64,
    /// Decoupled weight decay (AdamW-style).
    pub weight_decay: f64,
    /// How the learning rate moves over the run (#212): warmup and/or decay
    /// relative to [`lr`](Self::lr). Defaults to constant, which applies `lr`
    /// unchanged. Env overrides: `LORACTL_OPTIM__SCHEDULE__KIND` etc.
    pub schedule: ScheduleConfig,
}

impl Default for OptimConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            weight_decay: 0.0,
            schedule: ScheduleConfig::default(),
        }
    }
}

impl OptimConfig {
    /// The learning rate applied during the 1-based global `step` of a
    /// `total`-step run — a pure function of `(step, total)`, so a resumed run
    /// continues on the curve ([`crate::schedule`]). Under the default
    /// schedule this is exactly `self.lr`.
    pub fn lr_at(&self, step: u64, total: u64) -> f64 {
        self.schedule.lr_at(self.lr, step, total)
    }

    /// Reject an `lr` that is not finite and positive, a `weight_decay` that is
    /// negative or not finite, and a schedule that does not fit this `lr` and
    /// the run's `steps`. Called by every trainer before any backend work.
    pub fn validate(&self, total_steps: u64) -> anyhow::Result<()> {
        require_positive("optim.lr", self.lr)?;
        require_finite("optim.weight_decay", self.weight_decay)?;
        if self.weight_decay < 0.0 {
            anyhow::bail!(
                "optim.weight_decay = {} must not be negative",
                self.weight_decay
            );
        }
        self.schedule.validate(self.lr, total_steps)
    }
}

/// Output directory, adapter name, and checkpoint cadence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Directory to write checkpoints, samples, and the final adapter into.
    pub dir: PathBuf,
    /// Base name of the final adapter file (no extension).
    pub name: String,
    /// Write a checkpoint every N steps (0 = none during the run). The diffusion
    /// trainer also writes one for the final step, whatever N is, so extending
    /// the run does not lose it.
    pub checkpoint_every: u64,
    /// Write a validation sample every N steps (0 = disabled): preview images
    /// of [`TrainConfig::sample`]'s prompts from a Krea 2 run, a JSON file from
    /// the synthetic one. A Krea 2 run also samples before its first step and
    /// after its last.
    pub sample_every: u64,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("output"),
            name: String::from("lora"),
            checkpoint_every: 250,
            sample_every: 0,
        }
    }
}

/// The preview images a Krea 2 run writes while it trains (#221).
///
/// Every preview uses the same prompts, seed and settings, so two images of one
/// prompt differ only by what the adapter learned between them. Settings left
/// out follow [`ModelConfig::variant`] the way Krea's own `inference.py` does.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SampleConfig {
    /// One image per prompt. Required when `output.sample_every` is above 0.
    pub prompts: Vec<String>,
    /// What guidance steers away from. Unused at `guidance: 0`.
    pub negative_prompt: String,
    /// Image width in pixels, a multiple of [`BUCKET_ALIGN`]. Defaults to
    /// `dataset.resolution`, rounded down to one.
    pub width: Option<u32>,
    /// Image height in pixels. Same rule and default as `width`.
    pub height: Option<u32>,
    /// Denoising steps. Defaults to 28, or 8 for `krea2-turbo`.
    pub steps: Option<u32>,
    /// Guidance strength as Krea defines it: `v = cond + guidance · (cond −
    /// uncond)`, so 0 is off and ComfyUI's CFG is this plus 1. Any other value
    /// runs the denoiser twice per step. Defaults to 4.5, or 0 for
    /// `krea2-turbo`.
    pub guidance: Option<f64>,
    /// Seed of the starting noise; prompt `i`, counted from 0, uses `seed + i`.
    /// Defaults to the run's `seed`.
    pub seed: Option<u64>,
}

impl SampleConfig {
    /// Reject a size, step count or guidance that cannot be sampled, and a
    /// blank prompt.
    pub fn validate(&self) -> anyhow::Result<()> {
        for (key, side) in [("width", self.width), ("height", self.height)] {
            if let Some(side) = side
                && (side == 0 || !side.is_multiple_of(BUCKET_ALIGN))
            {
                anyhow::bail!("sample.{key} = {side} must be a multiple of {BUCKET_ALIGN} above 0");
            }
        }
        if self.steps == Some(0) {
            anyhow::bail!("sample.steps = 0 must be at least 1");
        }
        if let Some(guidance) = self.guidance {
            require_finite("sample.guidance", guidance)?;
            if guidance < 0.0 {
                anyhow::bail!("sample.guidance = {guidance} must not be negative (0 disables it)");
            }
        }
        if let Some(i) = self.prompts.iter().position(|p| p.trim().is_empty()) {
            anyhow::bail!("sample.prompts[{i}] is empty");
        }
        Ok(())
    }
}

/// Where a run resumes from, and under what provenance (#180).
///
/// Resume is an **input** to a run, so it lives at the top level rather than
/// hanging off [`OutputConfig`] (which describes the artifacts a run *writes*).
///
/// `steps` is a **total, not a remainder**: a run resuming an artifact whose
/// `ss_steps` is 200 with `steps: 500` executes steps 201..=500. That matches
/// what the exported `ss_max_train_steps` has always meant
/// ([`crate::metadata`]) and what `Started.total_steps` already reports — the
/// `Started` event is emitted before the resume source is even opened, so it
/// could not report a remainder without changing what an SSE consumer sees
/// mid-stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResumeConfig {
    /// An explicit artifact to resume from — a previous final export or any
    /// `checkpoint-N.safetensors`. When set, `auto` is not consulted.
    ///
    /// Naming a file is a statement of intent, so an explicit target is
    /// accepted even when its metadata says the run that wrote it did not
    /// finish (every mid-run checkpoint is unfinished by construction).
    ///
    /// The optimizer sidecar is looked for **beside the source**, not beside
    /// the destination — resuming into a clean `output.dir` still restores
    /// AdamW's moments.
    pub from: Option<PathBuf>,

    /// Resume from `output.dir/output.name.safetensors` when it already
    /// exists. `true` by default: this is the behaviour the diffusion path
    /// has always had, and silently changing it would strand every workflow
    /// that relies on re-running a config to extend an adapter. Set `false`
    /// (or pass `--no-resume`) to force a fresh start into a directory that
    /// already holds an adapter.
    ///
    /// The file is found by name only, so its metadata must agree with this
    /// config: a different base model version, dataset folder name or set of
    /// trained sites is refused rather than continued and overwritten. A
    /// `checkpoint-N` file further along than it, left by a later interrupted
    /// run, is refused as well, because starting behind it would overwrite it.
    pub auto: bool,

    /// Let the `auto` path accept an artifact whose `__metadata__` says the
    /// run that wrote it did not finish (no `ss_training_finished_at`).
    ///
    /// Off by default and a hard error rather than a warning: the final
    /// export is *only* ever written with a finish timestamp, so an unfinished
    /// file at that path means someone copied a checkpoint over it — and a
    /// warning scrolls past inside a multi-hour run whose whole cost is what
    /// the mistake wastes. An operator who knows the
    /// file is good sets this (or passes `--resume-unfinished`). It does not
    /// apply to `from`, which is explicit already.
    pub allow_unfinished: bool,
}

impl Default for ResumeConfig {
    fn default() -> Self {
        Self {
            from: None,
            auto: true,
            allow_unfinished: false,
        }
    }
}

/// Which compute backend a run executes on (M7, #18).
///
/// The enum and its `Deserialize` are **always compiled** — never behind a
/// `#[cfg]` — so a config naming a backend that this binary was not built with
/// still parses; the trainer then fails loudly at run time rather than silently
/// falling back to CPU. Only [`compute`](crate::compute), which turns this into
/// a device, is feature-gated.
///
/// `ndarray` is the always-available CPU backend and the default, which is what
/// keeps `cargo test` / CI offline and GPU-free.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    /// Portable CPU backend — always available; the offline/CI/default backend.
    #[default]
    Ndarray,
    /// wgpu (Metal on macOS, Vulkan/DX12 elsewhere). Requires `--features wgpu`.
    Wgpu,
    /// Metal through native MSL shaders, the only backend with **bf16**.
    /// macOS only. Requires `--features metal`.
    Metal,
    /// Removed with burn 0.22. Still parsed, so that an old config gets an error
    /// naming `metal` from [`TrainConfig::validate`].
    Candle,
    /// CUDA (NVIDIA). Requires `--features cuda`; not runnable on macOS.
    Cuda,
    /// libtorch. Requires `--features tch`; needs a linked libtorch binary.
    Tch,
}

// No `clap::ValueEnum` derive here on purpose: it would pull `clap` into
// `loractl-core`, breaking the "core never imports clap" invariant. The CLI
// parses the flag through this `FromStr` via clap's `value_parser` instead.
impl FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "ndarray" => Ok(Self::Ndarray),
            "wgpu" => Ok(Self::Wgpu),
            "metal" => Ok(Self::Metal),
            "candle" => Ok(Self::Candle),
            "cuda" => Ok(Self::Cuda),
            "tch" | "libtorch" => Ok(Self::Tch),
            other => Err(format!(
                "unknown backend {other:?} (ndarray|wgpu|metal|cuda|tch)"
            )),
        }
    }
}

// Deserialize through `FromStr` (not the derive) so the YAML and env layers
// accept exactly what the `--backend` flag does — case-insensitive, plus the
// `libtorch` alias — and report the same clear error. This keeps all three
// config layers (YAML → env → flag) an interchangeable surface for the one
// value, rather than the derive's case-sensitive, alias-less, opaque-"unknown
// variant"-error matching. `Serialize` stays derived (writes lowercase), so a
// round-trip is stable.
impl<'de> Deserialize<'de> for BackendKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Numeric precision of the backend's float element type (M13, #24).
///
/// `F16` halves the resident weight memory — the knob that fits the ~12B
/// Krea 2 base (~49 GB in f32, ~24.6 GB in f16) on a 48 GiB host. Only the
/// wgpu backend supports it (Metal/Vulkan f16 kernels), and only the metal
/// backend supports `Bf16`; any other combination fails loudly, never a silent
/// fallback — the M7 rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// Full precision (every backend).
    #[default]
    F32,
    /// Half precision (wgpu only).
    F16,
    /// bfloat16 — f32's exponent range in 16 bits, the dtype most modern
    /// checkpoints ship in (metal backend only).
    Bf16,
}

// No `clap::ValueEnum` here for the same reason as `BackendKind`: core never
// imports clap; the CLI routes its `--precision` flag through this `FromStr`.
impl FromStr for Precision {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "full" => Ok(Self::F32),
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            other => Err(format!("unknown precision {other:?} (f32|f16|bf16)")),
        }
    }
}

// Deserialize through `FromStr` for the same layer-parity reasons as
// `BackendKind` (case-insensitive + aliases, identical errors in YAML, env,
// and flag form).
impl<'de> Deserialize<'de> for Precision {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Frozen-base quantization of the diffusion trainer's MMDiT (#96 — the #24
/// follow-up).
///
/// Both variants load the ~12.8B Krea 2 base as weight-only, per-block
/// symmetric quantization ([`quant::quant_scheme`](crate::quant::quant_scheme))
/// while the LoRA adapters train in f32 — the QLoRA pattern — so the resident
/// base fits a 24 GB GPU:
///
/// - `Int8` (`Q8S`) cuts the base to ~1/4 of f32 (~14 GB on the real model);
///   a training step's forward+backward working set then peaks near 24 GB.
/// - `Int4` (`Q4S`) cuts the base to ~1/8 of f32 (~8 GB): 4-bit weights + the
///   same f32 per-block scales. It does NOT shrink the transient f32 dequant
///   working set (dequant is identical), but halving the *resident* base frees
///   ~6 GB of headroom — enough to keep a step's peak well under 24 GB.
///
/// Like [`Precision`], the enum and its `Deserialize` are **always compiled**
/// and route through `FromStr`; the diffusion trainer's guard matrix restricts
/// both quant modes to the numerically-validated `(ndarray, f32)` /
/// `(cuda, f32)` combos and fails loudly everywhere else (wgpu and metal are
/// untested, tch has no quant q-ops) — never a silent fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Quant {
    /// No quantization — the frozen base loads in the backend's float dtype
    /// (the default; every existing config keeps its current behavior).
    #[default]
    None,
    /// Weight-only per-block symmetric int8 for the frozen base (`quant.rs`).
    Int8,
    /// Weight-only per-block symmetric int4 (`Q4S`) for the frozen base
    /// (`quant.rs`) — ~1/8 of f32, halving int8's resident base.
    Int4,
}

// No `clap::ValueEnum` here for the same reason as `BackendKind`/`Precision`:
// core never imports clap; the CLI routes its `--quant` flag through this
// `FromStr`.
impl FromStr for Quant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" | "f32" => Ok(Self::None),
            "int8" | "i8" => Ok(Self::Int8),
            "int4" | "i4" => Ok(Self::Int4),
            other => Err(format!("unknown quant {other:?} (none|int8|int4)")),
        }
    }
}

// Deserialize through `FromStr` for the same layer-parity reasons as
// `BackendKind`/`Precision` (case-insensitive + aliases, identical errors in
// YAML, env, and flag form).
impl<'de> Deserialize<'de> for Quant {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Default for [`ComputeConfig::dequant_chunk_mib`]: 512 MiB splits only the
/// largest weight dequant — `tproj.fc` `[36864, 6144]` ≈ 864 MiB f32 on the
/// real krea2 config — while leaving the ~36 MiB trunk tiles (and every tiny
/// fixture) single-chunk. Note: the recurring 1,576,693,760-byte failing
/// allocation ADR-0005's sweep recorded matches no single weight's dequant
/// size because it is a cubecl pool page-ladder size, not a tensor at all
/// (ADR-0005 Addendum 2 §Corrections item 2). The threshold was measured on
/// box at 512/64/16 MiB and #128/#130's chunking landed peak-neutral — the
/// pins are activations, not weight dequants. This knob bounds the transient
/// dequant buffer; it is not a peak lever.
pub const DEFAULT_DEQUANT_CHUNK_MIB: u32 = 512;

/// The error for a config that still selects candle.
pub(crate) const CANDLE_REMOVED: &str = "compute.backend: candle was removed, because burn 0.22 has no candle backend. Use \
     `compute.backend: metal` instead (built with `--features metal` on macOS), which \
     takes the same `compute.precision: bf16`";

/// Compute backend + device selection.
///
/// `#[serde(default)]` plus the hand-written `Default` (`{ backend: Ndarray,
/// device: 0, .. }`) means every existing YAML/JSON — which carries no
/// `compute:` block — deserializes exactly as before onto the ndarray CPU
/// backend, so `just test` and CI stay offline (acceptance #2 of #18). The
/// M13 memory knobs (`precision`, `grad_checkpointing`) default off the same
/// way. (`Default` is hand-written, not derived, because `dequant_chunk_mib`
/// defaults to [`DEFAULT_DEQUANT_CHUNK_MIB`], not `0` — and the struct-level
/// `#[serde(default)]` constructs a missing `compute:` block from
/// `Self::default()`, so a derived all-zeros default would silently disable
/// chunking.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComputeConfig {
    /// The compute backend to run on.
    pub backend: BackendKind,
    /// Device ordinal (GPU index). Ignored by ndarray; on wgpu `0` selects the
    /// default/best GPU (the only verified path on a single-GPU Apple-Silicon
    /// Mac).
    pub device: usize,
    /// Float precision (M13). `f16` halves weight memory; wgpu only.
    pub precision: Precision,
    /// Recompute activations during the backward pass instead of storing
    /// them. Slower per step, substantially less activation memory;
    /// numerically identical (recomputation replays the same ops). On the
    /// diffusion trainer this is **block-level** checkpointing (#134): the
    /// trunk forward runs graph-free storing only block inputs, and each
    /// block replays on its own small graph in backward — the measured route
    /// to fitting the int4 real-model step in 24 GB (ADR-0005 Addendum 2).
    /// Incompatible with `lora.dropout > 0` (a replay would redraw masks).
    /// On the synthetic `BurnTrainer` it remains burn's
    /// `BalancedCheckpointing` (M13).
    pub grad_checkpointing: bool,
    /// Frozen-base quantization (#96). `int8` loads the diffusion trainer's
    /// MMDiT base as per-block symmetric int8 (~1/4 the f32 weight memory);
    /// `int4` uses symmetric int4 (~1/8 the f32 weight memory, halving int8's
    /// resident base to fit a 24 GB step); `none` (default) keeps the
    /// full-precision base. Restricted to `(ndarray|cuda, f32)` by the trainer
    /// guard — every other combination fails loudly.
    #[serde(default)]
    pub quant: Quant,
    /// Chunked-dequant threshold in MiB (#128) — applies to the quant path
    /// only (`quant: int8|int4`; ignored otherwise). A quantized frozen-base
    /// weight whose f32 size exceeds this threshold is stored (and
    /// dequantized, forward and backward) as row chunks each at or below the
    /// threshold, so no full-weight f32 transient ever materializes. `0`
    /// disables chunking. The default ([`DEFAULT_DEQUANT_CHUNK_MIB`], 512)
    /// splits only the largest (`tproj`-class) weights; smaller values
    /// (e.g. `16`) split the ~36 MiB trunk tiles too. The chunked
    /// QUANTIZATION is bit-identical to whole-tensor quantization (the quant
    /// blocks live within rows — see `quant::dequant_chunk_rows`), and the
    /// forward is bit-identical on ndarray (pinned by tests); on GPU
    /// backends the per-chunk matmul may tile differently, so expect
    /// f32-rounding-level equivalence there. Backward-gradient accumulation
    /// order also differs across chunk ops.
    pub dequant_chunk_mib: u32,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::default(),
            device: 0,
            precision: Precision::default(),
            grad_checkpointing: false,
            quant: Quant::default(),
            dequant_chunk_mib: DEFAULT_DEQUANT_CHUNK_MIB,
        }
    }
}

/// Which training objective a run drives (M8, #19).
///
/// Like [`BackendKind`], the enum and its `Deserialize` are **always
/// compiled** and route through `FromStr`, so the YAML, env, and `--task` flag
/// layers accept the same spellings (case-insensitive; `flow-matching`,
/// `flow_matching`, `flowmatching`, or the short `flow` alias) and report the
/// same clear error. The derived `Serialize` is kebab-case so `FlowMatching`
/// round-trips as `"flow-matching"` — a plain lowercase rename would emit
/// `"flowmatching"`, which stays accepted by the `FromStr` only as a
/// belt-and-braces spelling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TaskKind {
    /// The M2 synthetic/MNIST LoRA-MLP classifier demo — the default.
    #[default]
    Classification,
    /// The M8 rectified-flow (flow-matching) v-prediction objective on a
    /// synthetic latent toy. See [`crate::flow`] for the pinned math.
    FlowMatching,
}

// No `clap::ValueEnum` derive here on purpose (same reasoning as
// [`BackendKind`]): the CLI parses `--task` through this `FromStr` via clap's
// `value_parser`, keeping the vocabulary defined once in core.
impl FromStr for TaskKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "classification" => Ok(Self::Classification),
            "flow-matching" | "flow_matching" | "flowmatching" | "flow" => Ok(Self::FlowMatching),
            other => Err(format!(
                "unknown task {other:?} (classification|flow-matching)"
            )),
        }
    }
}

// Deserialize through `FromStr` (not the derive) so the YAML and env layers
// accept exactly what the `--task` flag does — see [`BackendKind`]'s
// `Deserialize` for the full rationale. `Serialize` stays derived (writes
// kebab-case), so a round-trip is stable.
impl<'de> Deserialize<'de> for TaskKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// How the flow-matching timestep shift is chosen (#84).
///
/// Like [`BackendKind`]/[`TaskKind`], the enum and its `Deserialize` are
/// always compiled and route through `FromStr`, so the YAML and env layers
/// accept the same spellings (case-insensitive) and report the same clear
/// error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShiftMode {
    /// The constant [`FlowConfig::shift`] for every batch — the kohya/SD3
    /// `discrete_flow_shift` behavior, and the backward-compatible default.
    #[default]
    Constant,
    /// Resolution-dependent shift: per batch, `shift = exp(μ)` with `μ`
    /// linear in the image-token count through the
    /// ([`FlowConfig::base_image_seq_len`], [`FlowConfig::base_shift`]) and
    /// ([`FlowConfig::max_image_seq_len`], [`FlowConfig::max_shift`]) anchor
    /// points — the FLUX-family dynamic shifting ai-toolkit trains Krea 2
    /// with ([`FlowConfig::shift`] is then unused). Requires image latents,
    /// so only the diffusion trainer accepts it; the synthetic flow toy
    /// bails loudly.
    Resolution,
}

// No `clap::ValueEnum` derive here on purpose (same reasoning as
// [`BackendKind`]): the vocabulary lives once in core. There is no CLI flag
// for this knob yet — the YAML and `LORACTL_FLOW__SHIFT_MODE` env layers are
// the surface.
impl FromStr for ShiftMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "constant" => Ok(Self::Constant),
            "resolution" => Ok(Self::Resolution),
            other => Err(format!(
                "unknown shift mode {other:?} (constant|resolution)"
            )),
        }
    }
}

// Deserialize through `FromStr` (not the derive) so the YAML and env layers
// accept exactly the same spellings — see [`BackendKind`]'s `Deserialize` for
// the full rationale. `Serialize` stays derived (writes kebab-case), so a
// round-trip is stable.
impl<'de> Deserialize<'de> for ShiftMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Rectified-flow / flow-matching hyperparameters (M8, #19).
///
/// Controls the logit-normal timestep sampler and the shift transform (see
/// [`crate::flow`]). Only consulted when [`TrainConfig::task`] is
/// [`TaskKind::FlowMatching`]. The `Default` is the SD3 Eq. 19 sampler with the
/// kohya/SD3-scheduler production shift, which Krea 2 uses. Another model
/// family may have its own defaults: see [`TrainConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FlowConfig {
    /// Mean of the logit-normal timestep distribution (`u ~ N(mean, std)`,
    /// `t = sigmoid(u)`). SD3 Eq. 19 default: `0.0`.
    pub logit_mean: f64,
    /// Standard deviation of the logit-normal timestep distribution. SD3
    /// Eq. 19 default: `1.0`.
    pub logit_std: f64,
    /// Constant timestep shift `t' = shift·t / (1 + (shift − 1)·t)`;
    /// `shift > 1` pushes `t` toward 1 (noise). kohya/SD3-scheduler
    /// production default: `3.0`. This is a **LINEAR** shift (`exp(μ)`), and
    /// it is consulted only under [`ShiftMode::Constant`].
    pub shift: f64,
    /// Whether the shift is the constant [`Self::shift`] or the per-batch
    /// resolution-dependent `exp(μ)` (#84). Default: constant.
    pub shift_mode: ShiftMode,
    /// μ-line anchor: the image-token count at which `μ = base_shift`.
    /// Krea 2 / ai-toolkit `scheduler_config.base_image_seq_len`: `256`.
    pub base_image_seq_len: usize,
    /// μ-line anchor: the image-token count at which `μ = max_shift`.
    /// Krea 2 / ai-toolkit `scheduler_config.max_image_seq_len`: `6400`
    /// (FLUX uses `4096`). The line is extrapolated, never clamped, outside
    /// the anchors — matching diffusers' `calculate_shift`.
    pub max_image_seq_len: usize,
    /// μ at `base_image_seq_len`. **A LOG shift** (the linear shift is
    /// `exp(μ)`), unlike [`Self::shift`] — the field names follow
    /// diffusers/ai-toolkit (`base_shift`/`max_shift` there are μ values
    /// too). Krea 2: `0.5`.
    pub base_shift: f64,
    /// μ at `max_image_seq_len`. A LOG shift, like [`Self::base_shift`].
    /// Krea 2: `1.15`.
    pub max_shift: f64,
}

/// The [`FlowConfig`] fields a source writes. One that is written counts even
/// where it equals the default.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct WrittenFlow {
    #[serde(deserialize_with = "written")]
    logit_mean: Option<f64>,
    #[serde(deserialize_with = "written")]
    logit_std: Option<f64>,
    #[serde(deserialize_with = "written")]
    shift: Option<f64>,
    #[serde(deserialize_with = "written")]
    shift_mode: Option<ShiftMode>,
    #[serde(deserialize_with = "written")]
    base_image_seq_len: Option<usize>,
    #[serde(deserialize_with = "written")]
    max_image_seq_len: Option<usize>,
    #[serde(deserialize_with = "written")]
    base_shift: Option<f64>,
    #[serde(deserialize_with = "written")]
    max_shift: Option<f64>,
}

/// A value that is there. Without this an explicit `null` would read as an
/// absent field.
fn written<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

impl WrittenFlow {
    /// The written fields, and `default`'s for the others.
    fn or(self, default: FlowConfig) -> FlowConfig {
        FlowConfig {
            logit_mean: self.logit_mean.unwrap_or(default.logit_mean),
            logit_std: self.logit_std.unwrap_or(default.logit_std),
            shift: self.shift.unwrap_or(default.shift),
            shift_mode: self.shift_mode.unwrap_or(default.shift_mode),
            base_image_seq_len: self
                .base_image_seq_len
                .unwrap_or(default.base_image_seq_len),
            max_image_seq_len: self.max_image_seq_len.unwrap_or(default.max_image_seq_len),
            base_shift: self.base_shift.unwrap_or(default.base_shift),
            max_shift: self.max_shift.unwrap_or(default.max_shift),
        }
    }
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            logit_mean: 0.0,
            logit_std: 1.0,
            shift: 3.0,
            shift_mode: ShiftMode::Constant,
            // Krea 2's dynamic-shift anchors, per ai-toolkit's krea2.py
            // scheduler_config (see crate::flow's module docs).
            base_image_seq_len: 256,
            max_image_seq_len: 6400,
            base_shift: 0.5,
            max_shift: 1.15,
        }
    }
}

impl FlowConfig {
    /// Reject sampler values that collapse or poison the timesteps. Only the
    /// fields the selected [`ShiftMode`] reads are checked.
    pub fn validate(&self) -> anyhow::Result<()> {
        require_finite("flow.logit_mean", self.logit_mean)?;
        require_positive("flow.logit_std", self.logit_std)?;
        match self.shift_mode {
            ShiftMode::Constant => require_positive("flow.shift", self.shift),
            ShiftMode::Resolution => {
                require_finite("flow.base_shift", self.base_shift)?;
                require_finite("flow.max_shift", self.max_shift)?;
                if self.base_image_seq_len == self.max_image_seq_len {
                    anyhow::bail!(
                        "flow.base_image_seq_len and flow.max_image_seq_len are both {}; \
                         shift_mode: resolution needs two different anchor points",
                        self.base_image_seq_len
                    );
                }
                Ok(())
            }
        }
    }
}

/// Field defaults that can't be expressed with `Default::default()` alone.
mod defaults {
    pub fn steps() -> u64 {
        1000
    }
    pub fn batch_size() -> u32 {
        1
    }
    pub fn rank() -> u32 {
        16
    }
    pub fn alpha() -> f32 {
        16.0
    }
    pub fn resolution() -> u32 {
        512
    }
    pub fn caption_tag_dropout_variants() -> u32 {
        4
    }
    pub fn caption_keep_tags() -> u32 {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the three fields that carry no `#[serde(default)]`. Everything
    /// else is omitted on purpose — that is what the test is about.
    const MINIMAL: &str = r#"{
        "model": {"base": "synthetic"},
        "lora": {},
        "dataset": {"path": ""}
    }"#;

    /// The JSON body of the HTTP API.
    fn from_json(variant: &str, flow: &str) -> serde_json::Result<TrainConfig> {
        serde_json::from_str(&format!(
            r#"{{"model": {{"base": "b", "variant": "{variant}"}}, "lora": {{}},
                "dataset": {{"path": ""}}{flow}}}"#
        ))
    }

    #[test]
    fn krea_2_resolves_to_the_general_flow_defaults() {
        for variant in ["krea2", "krea2-turbo", "tiny-krea2"] {
            for flow in ["", r#", "flow": {}"#] {
                let config = from_json(variant, flow).unwrap();
                assert_eq!(config.flow, FlowConfig::default());
            }
            let config = from_json(variant, r#", "flow": {"shift": 5}"#).unwrap();
            let want = FlowConfig {
                shift: 5.0,
                ..FlowConfig::default()
            };
            assert_eq!(config.flow, want);
        }
    }

    #[test]
    fn moss_image_fills_in_only_the_flow_fields_nobody_wrote() {
        let own = FlowConfig {
            logit_mean: 1.09,
            logit_std: 0.95,
            shift: 1.0,
            ..FlowConfig::default()
        };
        for variant in ["moss-image", "tiny-moss-image"] {
            assert_eq!(from_json(variant, "").unwrap().flow, own);
            let config = from_json(variant, r#", "flow": {"logit_mean": 0.0}"#).unwrap();
            let want = FlowConfig {
                logit_mean: 0.0,
                ..own
            };
            assert_eq!(config.flow, want);
        }

        // All of the general defaults, written out.
        let general = serde_json::to_string(&FlowConfig::default()).unwrap();
        let config = from_json("moss-image", &format!(r#", "flow": {general}"#)).unwrap();
        assert_eq!(config.flow, FlowConfig::default());

        // So a config that was resolved once stays what it is.
        let again = serde_json::to_string(&config).unwrap();
        let again: TrainConfig = serde_json::from_str(&again).unwrap();
        assert_eq!(again.flow, config.flow);
    }

    #[test]
    fn a_flow_value_that_is_no_value_is_an_error() {
        for flow in [
            r#", "flow": {"shift": null}"#,
            r#", "flow": {"shfit": 1.0}"#,
            r#", "flow": {"shift": "x"}"#,
        ] {
            let err = from_json("moss-image", flow).unwrap_err().to_string();
            assert!(
                err.contains("invalid type") || err.contains("shfit"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_variant_reads_back_as_it_is_written() {
        for variant in [
            ModelVariant::Krea2,
            ModelVariant::Krea2Turbo,
            ModelVariant::TinyKrea2,
            ModelVariant::MossImage,
            ModelVariant::TinyMossImage,
        ] {
            let name = serde_json::to_string(&variant).unwrap();
            let read: ModelVariant = serde_json::from_str(&name).unwrap();
            assert_eq!(read, variant, "{name}");
            let err = "no-such-model".parse::<ModelVariant>().unwrap_err();
            assert!(err.contains(name.trim_matches('"')), "{err}");
        }
    }

    /// The hand-written [`Default`] impls and the `#[serde(default …)]`
    /// attributes are two descriptions of the same defaults, and nothing in
    /// the type system ties them together. If they drift, a test written as
    /// `TrainConfig { steps: 3, ..Default::default() }` silently describes a
    /// *different run* than the YAML it is supposed to stand in for — the kind
    /// of divergence that makes a golden disagree for reasons unrelated to the
    /// code under test.
    ///
    /// Comparing serialized values rather than the structs themselves keeps
    /// this working without a `PartialEq` bound on every config type, and
    /// makes a new field participate automatically.
    ///
    /// **What this actually catches.** The split is by how each `Default` arm
    /// is *written*, not by which serde attribute it faces:
    ///
    /// - **Tautological — same call on both sides.** `steps`, `lora.rank`,
    ///   `lora.alpha`, `dataset.resolution`, `dataset.batch_size` delegate to
    ///   the same `defaults::` function serde names; `task`, `model.variant`,
    ///   and the `optim`/`output`/`compute`/`flow`/`metadata` blocks resolve to
    ///   `X::default()` on both sides. Nothing here can drift, by design — and
    ///   that design is the reason to keep *delegating* rather than inlining a
    ///   value into an impl.
    /// - **Genuinely checked — a literal against the type's own `Default`.**
    ///   `seed` (`0` vs `u64::default()`), `lora.dropout` (`0.0`),
    ///   `lora.targets` (`Vec::new()` vs `Vec::default()`), `ModelConfig`'s
    ///   six `Option` overrides (`None` vs `Option::default()`), and the three
    ///   #147/#148 dataset knobs — `dataset.no_upscale` (`false` vs
    ///   `bool::default()`), `dataset.bucketing` (`BucketMode::default()` on
    ///   both sides, so tautological in practice) and
    ///   `dataset.min_bucket_resolution` (`None` vs `Option::default()`).
    ///   Twelve arms. Editing `seed: 0` to `seed: 42` in the impl fails this
    ///   test today — verified, not assumed.
    /// - **Not checked at all.** `model.base` and `dataset.path` have no serde
    ///   default, so their "serde side" is the [`MINIMAL`] literal below —
    ///   hand-written to match, and editable in lockstep.
    ///
    /// `lora` has no serde default either, but it does *not* belong in that
    /// third bucket: [`MINIMAL`] supplies it as `{}`, which mirrors no value,
    /// and every field inside resolves through its own attribute — which is why
    /// `lora.rank`/`lora.alpha` land in the first bucket and
    /// `lora.dropout`/`lora.targets` in the second. What is required of `lora`
    /// is the block's *presence*, not any value in it. That — along with
    /// `model` and `dataset` being present at all — is
    /// [`required_fields_are_still_required_when_deserializing`]'s job.
    ///
    /// One mechanism note, since it is easy to credit the wrong attribute: the
    /// blocks resolve through the **field-level** `#[serde(default)]` on
    /// `TrainConfig` itself, not the struct-level one on `OptimConfig` and
    /// friends. The latter governs a block that is present but partial;
    /// [`MINIMAL`] omits those blocks entirely, so it never fires.
    #[test]
    fn rust_defaults_match_the_serde_defaults() {
        let from_serde: TrainConfig =
            serde_json::from_str(MINIMAL).expect("the minimal config should deserialize");
        let from_rust = TrainConfig::default();

        assert_eq!(
            serde_json::to_value(&from_serde).unwrap(),
            serde_json::to_value(&from_rust).unwrap(),
            "Default::default() and the serde defaults disagree — a new field \
             was probably added to one but not the other"
        );
    }

    /// Adding `Default` must NOT make the required fields optional in a
    /// config file. Deriving `Default` is a Rust-side convenience; it does not
    /// (and must not) imply `#[serde(default)]` on the struct, or a YAML
    /// typo'd to omit `model:` would silently train the synthetic demo
    /// instead of failing.
    #[test]
    fn required_fields_are_still_required_when_deserializing() {
        for (missing, doc) in [
            ("model", r#"{"lora": {}, "dataset": {"path": ""}}"#),
            (
                "lora",
                r#"{"model": {"base": "synthetic"}, "dataset": {"path": ""}}"#,
            ),
            ("dataset", r#"{"model": {"base": "synthetic"}, "lora": {}}"#),
            (
                "model.base",
                r#"{"model": {}, "lora": {}, "dataset": {"path": ""}}"#,
            ),
            (
                "dataset.path",
                r#"{"model": {"base": "synthetic"}, "lora": {}, "dataset": {}}"#,
            ),
        ] {
            assert!(
                serde_json::from_str::<TrainConfig>(doc).is_err(),
                "omitting `{missing}` should be a deserialization error, not a default"
            );
        }
    }

    /// #246: a typo at any level of the schema is an error that names the
    /// key, never a silent default. One probe per struct, each carrying the
    /// same misspelling so the assertion can't pass on some other error.
    #[test]
    fn an_unknown_key_at_any_level_is_rejected_by_name() {
        const BASE: &str = r#""model": {"base": "synthetic"}, "lora": {}, "dataset": {"path": ""}"#;
        let probes = [
            ("top level", format!(r#"{{{BASE}, "zz_typo": 1}}"#)),
            ("model", r#"{"model": {"base": "synthetic", "zz_typo": 1}, "lora": {}, "dataset": {"path": ""}}"#.to_string()),
            ("lora", r#"{"model": {"base": "synthetic"}, "lora": {"zz_typo": 1}, "dataset": {"path": ""}}"#.to_string()),
            ("lora.targets[]", r#"{"model": {"base": "synthetic"}, "lora": {"targets": [{"pattern": "x", "zz_typo": 1}]}, "dataset": {"path": ""}}"#.to_string()),
            ("dataset", r#"{"model": {"base": "synthetic"}, "lora": {}, "dataset": {"path": "", "zz_typo": 1}}"#.to_string()),
            ("optim", format!(r#"{{{BASE}, "optim": {{"zz_typo": 1}}}}"#)),
            ("optim.schedule", format!(r#"{{{BASE}, "optim": {{"schedule": {{"zz_typo": 1}}}}}}"#)),
            ("output", format!(r#"{{{BASE}, "output": {{"zz_typo": 1}}}}"#)),
            ("resume", format!(r#"{{{BASE}, "resume": {{"zz_typo": 1}}}}"#)),
            ("compute", format!(r#"{{{BASE}, "compute": {{"zz_typo": 1}}}}"#)),
            ("flow", format!(r#"{{{BASE}, "flow": {{"zz_typo": 1}}}}"#)),
            ("metadata", format!(r#"{{{BASE}, "metadata": {{"zz_typo": 1}}}}"#)),
        ];
        // Teeth: the base document itself must parse, or every probe below
        // would "pass" on the missing-required-key error instead.
        serde_json::from_str::<TrainConfig>(&format!("{{{BASE}}}")).expect("base parses");
        for (level, doc) in probes {
            let err = serde_json::from_str::<TrainConfig>(&doc)
                .err()
                .unwrap_or_else(|| panic!("an unknown key under {level} was silently accepted"));
            assert!(
                err.to_string().contains("unknown field `zz_typo`"),
                "{level}: {err}"
            );
        }
    }

    /// The env filter in the CLI routes only these sections into the config;
    /// pin the list to the struct so a new top-level field can't be
    /// unreachable from `LORACTL_*`.
    #[test]
    fn top_level_keys_match_the_struct() {
        let value = serde_json::to_value(TrainConfig::default()).unwrap();
        let mut fields: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        fields.sort_unstable();
        let mut listed = TrainConfig::TOP_LEVEL_KEYS.to_vec();
        listed.sort_unstable();
        assert_eq!(listed, fields);
    }

    /// Each malformed value is refused with a message naming its key.
    #[test]
    fn malformed_numeric_values_are_rejected_by_key() {
        fn flow(edit: fn(&mut FlowConfig)) -> TrainConfig {
            let mut cfg = TrainConfig {
                task: TaskKind::FlowMatching,
                ..TrainConfig::default()
            };
            edit(&mut cfg.flow);
            cfg
        }
        fn with(edit: impl Fn(&mut TrainConfig)) -> TrainConfig {
            let mut cfg = TrainConfig::default();
            edit(&mut cfg);
            cfg
        }
        fn target(rank: Option<u32>, alpha: Option<f32>) -> TrainConfig {
            with(|c| {
                c.lora.targets = vec![
                    TargetSpec {
                        pattern: "a".into(),
                        rank: None,
                        alpha: None,
                    },
                    TargetSpec {
                        pattern: "b".into(),
                        rank,
                        alpha,
                    },
                ]
            })
        }
        let mut cases = vec![
            ("lora.rank", with(|c| c.lora.rank = 0)),
            ("lora.targets[1].rank", target(Some(0), None)),
            ("lora.targets[1].alpha", target(None, Some(-1.0))),
            ("dataset.batch_size", with(|c| c.dataset.batch_size = 0)),
            (
                "flow.base_image_seq_len",
                flow(|f| {
                    f.shift_mode = ShiftMode::Resolution;
                    f.base_image_seq_len = f.max_image_seq_len;
                }),
            ),
            (
                "flow.max_shift",
                flow(|f| {
                    f.shift_mode = ShiftMode::Resolution;
                    f.max_shift = f64::NAN;
                }),
            ),
            ("flow.logit_mean", flow(|f| f.logit_mean = f64::INFINITY)),
            ("flow.logit_std", flow(|f| f.logit_std = 0.0)),
            ("flow.shift", flow(|f| f.shift = 0.0)),
            ("flow.shift", flow(|f| f.shift = -2.0)),
        ];
        // 1e39 and 1e-50 are ordinary f64 values that become inf and 0 as f32.
        for lr in [0.0, -0.01, f64::NAN, f64::INFINITY, 1e39, 1e-50] {
            cases.push(("optim.lr", with(|c| c.optim.lr = lr)));
        }
        for wd in [-0.01, f64::NAN, f64::INFINITY, 1e39] {
            cases.push(("optim.weight_decay", with(|c| c.optim.weight_decay = wd)));
        }
        for alpha in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            cases.push(("lora.alpha", with(|c| c.lora.alpha = alpha)));
        }
        for dropout in [-0.1, 1.0, 1.5, f32::NAN] {
            cases.push(("lora.dropout", with(|c| c.lora.dropout = dropout)));
        }
        for (key, cfg) in cases {
            let err = cfg
                .validate()
                .expect_err(&format!("{key} must be rejected"))
                .to_string();
            assert!(err.starts_with(key), "expected {key} first, got: {err}");
        }
    }

    /// The defaults, the boundary values and the fields a mode ignores pass.
    #[test]
    fn valid_and_unread_numeric_values_pass() {
        TrainConfig::default().validate().unwrap();

        let mut cfg = TrainConfig {
            // The trainers clamp this to one step.
            steps: 0,
            ..TrainConfig::default()
        };
        cfg.lora.rank = 1;
        cfg.lora.alpha = 0.5;
        cfg.lora.dropout = 0.99;
        cfg.validate().unwrap();

        // `shift` is read under `constant`, the anchors under `resolution`.
        let mut flow = FlowConfig {
            base_image_seq_len: 256,
            max_image_seq_len: 256,
            ..FlowConfig::default()
        };
        flow.validate().unwrap();
        flow = FlowConfig {
            shift: 0.0,
            shift_mode: ShiftMode::Resolution,
            ..FlowConfig::default()
        };
        flow.validate().unwrap();
        // The classification demo never reads `flow`.
        TrainConfig {
            flow: FlowConfig {
                shift: 0.0,
                ..FlowConfig::default()
            },
            ..TrainConfig::default()
        }
        .validate()
        .unwrap();
    }
}

//! Explicit, lossless resume for the diffusion path (#180).
//!
//! Before this module a resumed run was *implicit and lossy*: the only trigger
//! was "`output.dir/output.name.safetensors` happens to exist", the step
//! counter restarted at 1, and AdamW re-warmed its moments from zero. Three
//! things follow from that, and this module fixes each:
//!
//! 1. **The trigger is now named.** [`crate::config::ResumeConfig`] carries
//!    `from` (an explicit artifact), `auto` (the historical
//!    resume-if-it-exists, kept as the documented default), and
//!    `allow_unfinished`.
//! 2. **Provenance is read, not assumed.** The `__metadata__` header this repo
//!    already writes ([`crate::metadata`]) says how many steps a file
//!    represents and whether the run that wrote it finished; [`plan_resume`]
//!    keys on that rather than on the file's mere existence.
//! 3. **The optimizer state round-trips** through a sidecar
//!    ([`optim_sidecar_path`]) that interop consumers ignore.
//!
//! ## Why a sidecar, and why not `export.rs`
//!
//! [`crate::export`] is the *interop* boundary: everything it writes is shaped
//! by what ComfyUI/kohya-ss read, and its key set is pinned against ComfyUI's
//! own `krea2_to_diffusers` map (`tests/krea2_lora_keys.rs`). AdamW moments
//! have no consumer out there, so putting them in that file would grow the
//! interop artifact by ~2× for tensors no reader wants — and any reader that
//! *did* pattern-match the new keys would be matching something we invented.
//! They live in a separate file, in burn's own (un-transposed) layout, under
//! keys that deliberately cannot collide with `.lora_down.weight` /
//! `.lora_up.weight` / `.alpha`.
//!
//! ## What a resumed run reproduces
//!
//! Timesteps, noise and caption dropout are pure functions of the seed and the
//! global step (`draws.rs`, [`crate::dataset::CaptionDropout`]), so they
//! continue with the step counter. With the sidecar restored and
//! `lora.dropout: 0`, a resumed run on the CPU backend follows the
//! uninterrupted one exactly (`tests/resume.rs`).
//!
//! LoRA dropout masks are the exception: burn's `Dropout` draws them from the
//! backend's RNG, which burn cannot save or restore. [`resume_message`]
//! says so when `lora.dropout` is set.
//!
//! Per the crate invariant this module renders nothing: it returns `Result`s
//! and builds `String`s for the caller to put on the [`TrainEvent`
//! sink](crate::event::TrainEvent).

use crate::adapters::LoraAdapters;
use crate::atomic_file::write_atomically;
use crate::config::{OutputConfig, ResumeConfig, ScheduleConfig, ScheduleKind, TrainConfig};
use crate::export::{ExportFormat, OwnedF32Tensor, site_mismatch};
use crate::history::{RunRecord, inherited_history};
use crate::metadata::{LoraMetadata, base_model_version, dataset_name, read_metadata};
use crate::mmdit::MmditConfig;
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::module::ParamId;
use burn::optim::{ModuleOptimizer, OptimizerRecord};
use burn::tensor::TensorData;
use burn_store::bridge;
use burn_store::burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer};
use regex::Regex;
use safetensors::tensor::Dtype;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The optimizer the diffusion trainer runs: AdamW over one parameter group
/// (`src/adamw.rs`).
pub type LoraOptimizer = ModuleOptimizer;

/// `__metadata__` key naming the sidecar for what it is. Written so
/// `loractl inspect` (and a human with `strings`) can tell a 40 MB file of
/// optimizer moments from a LoRA at a glance — the sidecar sits next to the
/// adapter and will be copied around with it.
const ARTIFACT_KIND_KEY: &str = "loractl_artifact_kind";
/// Value of [`ARTIFACT_KIND_KEY`]; also the load-time sanity check, so
/// pointing the loader at an adapter export fails by name.
const ARTIFACT_KIND: &str = "optimizer-state";
/// AdamW's bias-correction step count (`AdaptiveMomentumState::time`). Not
/// derivable from the moments, and dropping it silently changes the very next
/// update's magnitude — which is exactly the "wrote a file, restored nothing"
/// failure this module exists to avoid.
const TIME_KEY: &str = "loractl_adamw_time";
/// The dynamic f16 loss scale at write time.
const LOSS_SCALE_KEY: &str = "loractl_loss_scale";
/// Consecutive non-overflowing steps at write time (the scale-growth counter).
const CLEAN_STREAK_KEY: &str = "loractl_clean_streak";
/// Steps completed at write time. Cross-checked against the adapter's
/// `ss_steps` by [`stale_sidecar`], so a sidecar left over from a *different*
/// run is caught — the file is written and read, and the check that makes it
/// mean something lives there, not here.
const STEPS_DONE_KEY: &str = "loractl_steps_done";
/// When the run that wrote the sidecar started: the adapter's
/// `ss_training_started_at`. [`stale_sidecar`] compares the two, because two
/// runs in one directory can stop at the same step.
const STARTED_AT_KEY: &str = "loractl_training_started_at";

/// The two kohya factor names a site path is suffixed with, plus which of the
/// pair is the `A` (down) factor. The torch AdamW state names (`exp_avg`,
/// `exp_avg_sq`) are appended *after* these at the `format!` sites in
/// [`save_optimizer_state`] and [`load_optimizer_state`] — that second suffix
/// is what keeps a moment key from ending in `.weight`/`.alpha`, so no LoRA
/// loader's key map can match this file if it is ever dropped into a
/// `models/loras/` directory (the #137 failure shape: an unmatched key loads
/// without error and does nothing). [`moment_key`] is the one place that
/// composition happens.
const FACTOR_KEYS: [(&str, bool); 2] = [("lora_down", true), ("lora_up", false)];

/// The sidecar key for one moment tensor: site path, kohya factor name, torch
/// state name. One function rather than four `format!`s so the unit test that
/// pins the shape of these keys sees the *production* composition rather than
/// literals it chose itself.
fn moment_key(target: &str, suffix: &str, kind: &str) -> String {
    format!("{target}.{suffix}.{kind}")
}

/// Where the optimizer sidecar for `adapter` lives: beside it, same stem,
/// `.optim.safetensors`.
///
/// Beside the *source* rather than the destination, deliberately: resuming an
/// artifact from another directory into a clean `output.dir` is a real
/// recovery workflow, and the moments belong to the file being resumed.
pub fn optim_sidecar_path(adapter: &Path) -> PathBuf {
    let mut name = adapter
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "adapter".to_string());
    name.push_str(".optim.safetensors");
    adapter.with_file_name(name)
}

/// What the resume source's `__metadata__` says about the run that wrote it.
///
/// Three states, not two. "No header" is *not* "unfinished": a
/// `metadata.embed: false` run writes no `__metadata__` at all
/// (`export.rs` drops an empty map), and so does any third-party tool, so
/// folding it into the unfinished branch would refuse every `--no-metadata`
/// user's resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumeProvenance {
    /// `ss_training_finished_at` is present — the run that wrote this file ran
    /// to completion, having done `steps_done` steps.
    Finished {
        /// The file's `ss_steps`.
        steps_done: u64,
    },
    /// `ss_steps` is present but `ss_training_finished_at` is not. Every
    /// mid-run `checkpoint-N.safetensors` is this by construction
    /// (`metadata_for(step, false)`), which is why it is not fatal on its own.
    Unfinished {
        /// The file's `ss_steps`.
        steps_done: u64,
        /// The file's `ss_max_train_steps` — the total the interrupted run was
        /// aiming at, when it recorded one.
        planned: Option<u64>,
    },
    /// No `ss_steps` in the header (or no header at all). The step counter
    /// cannot be honoured, so the resumed run restarts its numbering at 1.
    Unrecorded,
}

impl ResumeProvenance {
    /// Steps this file represents, or 0 when the header did not record it.
    pub fn steps_done(&self) -> u64 {
        match self {
            Self::Finished { steps_done } | Self::Unfinished { steps_done, .. } => *steps_done,
            Self::Unrecorded => 0,
        }
    }
}

/// A resolved resume: which file, why, what it claims, and whether an
/// optimizer sidecar sits beside it.
#[derive(Debug, Clone)]
pub struct ResumePlan {
    /// The adapter artifact to load.
    pub source: PathBuf,
    /// `true` when `resume.from` named it; `false` for the `auto` path.
    pub explicit: bool,
    /// What the source's `__metadata__` says (see [`ResumeProvenance`]).
    pub provenance: ResumeProvenance,
    /// The source's `ss_max_train_steps`: the `steps` total the run that wrote
    /// it was configured with, finished or not. Read for
    /// [`schedule_horizon_warning`] (#247).
    pub recorded_total: Option<u64>,
    /// The runs that trained `source` ([`crate::history`]). Never empty for a
    /// source that has steps: ones it did not record get an unrecorded entry.
    pub history: Vec<RunRecord>,
    /// The sidecar beside `source`, when one exists **and belongs to it**
    /// (see [`stale_sidecar`]).
    pub optim_state: Option<PathBuf>,
    /// Set instead of [`Self::optim_state`] when a sidecar sits beside the
    /// source but was written by a different run. Carried rather than
    /// dropped so [`resume_message`] can say *why* the moments are missing.
    pub stale_optim: Option<StaleSidecar>,
}

/// A sidecar that exists beside the resume source but was left there by a
/// different run — see [`stale_sidecar`] for how that happens and why it is
/// skipped rather than restored or refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleSidecar {
    /// The file that was skipped.
    pub path: PathBuf,
    /// Its own [`STEPS_DONE_KEY`].
    pub steps_done: u64,
    /// The `ss_steps` the resume source records.
    pub source_steps_done: u64,
}

impl ResumePlan {
    /// The step number the resumed run's loop starts at.
    pub fn start_step(&self) -> u64 {
        self.provenance.steps_done() + 1
    }

    /// Whether the run's final artifact would replace the file it resumes from.
    pub(crate) fn source_is(&self, destination: &Path) -> bool {
        match (self.source.canonicalize(), destination.canonicalize()) {
            (Ok(source), Ok(destination)) => source == destination,
            _ => false,
        }
    }
}

/// Resolve `resume` + `output` into a plan, or `None` for a fresh run.
///
/// Policy, and why it differs between the two paths:
///
/// - **`from` set** — the file must exist (a typo must not silently retrain
///   from scratch), and its provenance is reported but never refused. Naming a
///   `checkpoint-N.safetensors` *is* the statement of intent, and every mid-run
///   one is unfinished by construction.
/// - **`auto`** — an unfinished artifact at the final-export path is anomalous
///   (that path is only ever written with a finish timestamp), so it is a hard
///   error naming `allow_unfinished`. See the field docs for why an error and
///   not a warning.
pub fn plan_resume(resume: &ResumeConfig, output: &OutputConfig) -> Result<Option<ResumePlan>> {
    let (source, explicit) = match &resume.from {
        Some(from) => {
            if !from.exists() {
                bail!(
                    "resume.from names {} but no such file exists — refusing to \
                     silently start a fresh run under a resume config",
                    from.display()
                );
            }
            (from.clone(), true)
        }
        None => {
            if !resume.auto {
                return Ok(None);
            }
            let auto = output.dir.join(format!("{}.safetensors", output.name));
            if !auto.exists() {
                return Ok(None);
            }
            (auto, false)
        }
    };

    let meta = read_metadata(&source).with_context(|| {
        format!(
            "reading the resume source's metadata from {}",
            source.display()
        )
    })?;
    let provenance = provenance_of(&meta);
    let recorded_total = meta
        .get("ss_max_train_steps")
        .and_then(|s| s.parse::<u64>().ok());

    if !explicit
        && !resume.allow_unfinished
        && let ResumeProvenance::Unfinished {
            steps_done,
            planned,
        } = &provenance
    {
        let planned = planned
            .map(|p| format!("{p}"))
            .unwrap_or_else(|| "unrecorded".to_string());
        let newer = match later_checkpoint(output, &meta, *steps_done) {
            Some(c) => format!(
                " A later run left {}; pass `--resume {}` to continue from that one.",
                c.path.display(),
                shell_path(&c.path)
            ),
            None => String::new(),
        };
        bail!(
            "{} records {steps_done} of {planned} steps and carries no \
             training-finished timestamp — the final export is only ever written \
             on a completed run, so this file is a checkpoint copied into place. \
             Set `resume.allow_unfinished: true` (or \
             pass --resume-unfinished) to use it anyway, name it explicitly with \
             `resume.from` / --resume, or pass --no-resume to start fresh.{newer}",
            source.display()
        );
    }

    let sidecar = optim_sidecar_path(&source);
    let (optim_state, stale_optim) = match sidecar.exists() {
        false => (None, None),
        true => match stale_sidecar(&sidecar, &provenance, &meta) {
            Some(stale) => (None, Some(stale)),
            None => (Some(sidecar), None),
        },
    };

    Ok(Some(ResumePlan {
        source,
        explicit,
        provenance,
        recorded_total,
        history: inherited_history(&meta),
        optim_state,
        stale_optim,
    }))
}

/// Refuse to start behind a checkpoint an interrupted run left in `output.dir`.
///
/// The final artifact is written only when a run completes. After a crash the
/// directory holds just `checkpoint-N` files, and after a crash while extending
/// a finished run they are ahead of the final artifact. Starting from step 1 or
/// from the final artifact would then repeat the lost steps and overwrite those
/// checkpoints on the way. An error rather than a warning for the reason
/// `allow_unfinished` gives: a warning scrolls past while the files are lost.
///
/// A run that started after the final artifact was finished counts whatever its
/// step, because a restart or a rewind begins below it. A checkpoint whose run
/// started before that is a leftover of an older run (`--no-resume` does not
/// delete them) and does not count. The times come from the headers, because
/// copying a directory changes the file times. Without both of them the step
/// numbers alone decide.
///
/// Only the `auto` path is checked. Three cases are let through:
/// - a run with no steps left to train, since it writes nothing. It returns a
///   warning when a later run left checkpoints;
/// - a final artifact that recorded no step count;
/// - an unfinished one. It is a checkpoint someone copied there, and
///   `plan_resume` accepts it only with `allow_unfinished`, so going back to it
///   is deliberate. It returns a warning too.
///
/// `plan` is what [`plan_resume`] resolved. The error names the last checkpoint
/// of the run that started last, which is not always the highest-numbered one.
/// When that run differs from this config (see [`check_same_run`]) it does not
/// offer `--resume`, which would relabel the other run's weights.
pub(crate) fn refuse_newer_checkpoint(
    config: &TrainConfig,
    plan: Option<&ResumePlan>,
) -> Result<Option<String>> {
    if config.resume.from.is_some() || !config.resume.auto {
        return Ok(None);
    }
    let done = plan.map_or(0, |p| p.provenance.steps_done());
    let mut finished_at = None;
    if let Some(p) = plan {
        let meta = read_metadata(&p.source)?;
        match p.provenance {
            ResumeProvenance::Finished { .. } => {
                finished_at = unix_time(&meta, "ss_training_finished_at");
            }
            ResumeProvenance::Unfinished { .. } => {
                return Ok(later_checkpoint(&config.output, &meta, done).map(|c| {
                    format!(
                        "going back to step {done} although a later run left {}, which \
                         this run will overwrite when it gets there. To continue from \
                         that one instead, stop and pass `--resume {}`.",
                        c.path.display(),
                        shell_path(&c.path)
                    )
                }));
            }
            ResumeProvenance::Unrecorded => return Ok(None),
        }
    }
    let mut checkpoints = own_checkpoints(&config.output, plan.is_none());
    checkpoints.retain(|c| match (c.started_at, finished_at) {
        // Header times are whole seconds, so at or below the final step an
        // equal time is the finished run itself.
        (Some(started), Some(finished)) => {
            started > finished || (started == finished && c.step > done)
        }
        _ => c.step > done,
    });
    let highest = checkpoints.iter().map(|c| c.step).max().unwrap_or(0);
    let Some(newest) = checkpoints.iter().max_by_key(|c| (c.started_at, c.step)) else {
        return Ok(None);
    };
    if done >= config.steps.max(1) {
        let later = newest
            .started_at
            .zip(finished_at)
            .is_some_and(|(s, f)| s > f);
        return Ok(later.then(|| {
            format!(
                "nothing is left to train, but a later run was interrupted and left {}. \
                 The final artifact is from the run before it. To finish the later run, \
                 pass `--resume {}`.",
                newest.path.display(),
                shell_path(&newest.path)
            )
        }));
    }

    let (step, checkpoint) = (newest.step, newest.path.display());
    let (state, from_artifact) = match plan {
        None => (
            format!("{}.safetensors does not exist", config.output.name),
            String::new(),
        ),
        Some(p) => {
            let artifact = p.source.display();
            (
                format!("{artifact} is at step {done}"),
                format!(
                    ", `--resume {}` to continue from step {done}",
                    shell_path(&p.source)
                ),
            )
        }
    };
    let found = if highest > done {
        format!(
            "{checkpoint} is not part of the final artifact ({state}). Another \
             run left it there, and this run would overwrite checkpoints in that \
             directory from step {}.",
            done + 1
        )
    } else {
        format!(
            "{checkpoint} is not part of the final artifact ({state}). It is from a \
             later run that was interrupted, and this run would ignore it."
        )
    };
    let differences = differences_from(&newest.path, config)?;
    if !differences.is_empty() {
        bail!(
            "{found} It also belongs to a different run: {}. Change output.dir to \
             keep those checkpoints, or pass --no-resume (`resume.auto: false`) to \
             start fresh over them.",
            differences.join("; ")
        );
    }
    if !newest.counted {
        bail!(
            "{found} It has no metadata, so its step count is unknown: resuming it \
             restarts the numbering at 1. Pass `--resume {}` together with a new \
             output.dir to keep these checkpoints, or --no-resume (`resume.auto: \
             false`) to start fresh over them.",
            shell_path(&newest.path)
        );
    }
    let leftovers = if highest > step {
        format!(
            " The checkpoints above step {step} are from an older run; move or \
             delete them."
        )
    } else {
        String::new()
    };
    bail!(
        "{found} Pass `--resume {}` (`resume.from`) to continue from step \
         {step}{from_artifact}, or --no-resume (`resume.auto: false`) to start \
         fresh.{leftovers}",
        shell_path(&newest.path)
    )
}

/// `path` as one shell word, for the commands the errors print.
pub(crate) fn shell_path(path: &Path) -> String {
    let path = path.display().to_string();
    let plain = |c: char| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c);
    if path.chars().all(plain) {
        path
    } else {
        format!("'{}'", path.replace('\'', r"'\''"))
    }
}

/// A `checkpoint-N.safetensors` in `output.dir`.
struct Checkpoint {
    /// The N of its file name.
    step: u64,
    path: PathBuf,
    /// When the run that wrote it started (`ss_training_started_at`).
    started_at: Option<u64>,
    /// Whether its header records a step count. Without one a resume numbers
    /// its steps from 1.
    counted: bool,
}

/// The last checkpoint, beyond `done`, of a run that started after the one that
/// wrote `source`.
fn later_checkpoint(output: &OutputConfig, source: &LoraMetadata, done: u64) -> Option<Checkpoint> {
    let started = unix_time(source, "ss_training_started_at")?;
    own_checkpoints(output, false)
        .into_iter()
        .filter(|c| c.step > done && c.started_at.is_some_and(|s| s > started))
        .max_by_key(|c| (c.started_at, c.step))
}

/// The checkpoints in `output.dir` that belong to `output.name`. Unreadable
/// files are skipped.
///
/// The file name does not carry `output.name`, so ownership comes from
/// `ss_output_name`. A checkpoint without it (`metadata.embed: false`) counts
/// only when `include_unnamed`.
fn own_checkpoints(output: &OutputConfig, include_unnamed: bool) -> Vec<Checkpoint> {
    let Ok(entries) = std::fs::read_dir(&output.dir) else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let step = path
                .file_name()?
                .to_str()?
                .strip_prefix("checkpoint-")?
                .strip_suffix(".safetensors")?
                .parse::<u64>()
                .ok()?;
            let meta = read_metadata(&path).ok()?;
            let ours = match meta.get("ss_output_name") {
                Some(name) => name == output.name,
                None => include_unnamed,
            };
            ours.then(|| Checkpoint {
                step,
                started_at: unix_time(&meta, "ss_training_started_at"),
                counted: meta.get("ss_steps").is_some(),
                path,
            })
        })
        .collect()
}

/// A Unix-seconds header field, when the header recorded it.
fn unix_time(meta: &LoraMetadata, key: &str) -> Option<u64> {
    meta.get(key)?.parse().ok()
}

/// Refuse an automatic resume whose source was trained by a different run.
///
/// `resume.auto` picks its source by file name alone, and `output.dir` and
/// `output.name` both have defaults, so two unrelated configs can name the same
/// file. The final export would then overwrite the first run's adapter with
/// this one's header. The base model version, the dataset folder name and the
/// set of trained sites must therefore match what the source records. The image
/// count is not compared, so a dataset that grew still resumes.
///
/// Each part is compared only when the header recorded it, so a source with no
/// header (`metadata.embed: false`) is not checked. One named by `resume.from`
/// is only checked for its sites: [`crate::export::import_adapters`] would
/// refuse a different set, but only after the encode phase and the model load.
///
/// Returns a warning when the denoiser *file* differs. That is not refused,
/// because two precisions of one model have different file names.
pub(crate) fn check_same_run(
    plan: &ResumePlan,
    config: &TrainConfig,
    denoiser_file: Option<&str>,
) -> Result<Option<String>> {
    let source = plan.source.display();
    if plan.explicit {
        if let Some(difference) = site_difference(&plan.source, config)? {
            bail!(
                "cannot resume from {source}: {difference}. Use the lora.targets it \
                 was trained with, or pass --no-resume to start fresh."
            );
        }
        return Ok(None);
    }
    let differences = differences_from(&plan.source, config)?;
    if !differences.is_empty() {
        bail!(
            "{source} belongs to a different run: {}. resume.auto picked it only \
             because of its name, and the final export would overwrite it. \
             Change output.dir to keep both, pass --no-resume \
             (`resume.auto: false`) to start fresh and replace it, or pass \
             `--resume {}` (`resume.from`) to continue it with the same \
             lora.targets.",
            differences.join("; "),
            shell_path(&plan.source)
        );
    }
    let meta = read_metadata(&plan.source)?;
    Ok(match (meta.get("ss_sd_model_name"), denoiser_file) {
        (Some(recorded), Some(current)) if recorded != current => Some(format!(
            "{source} was trained against {recorded} and this run continues it \
             against {current}. That is fine for two precisions of one model; \
             pass --no-resume to start fresh if they are different models."
        )),
        _ => None,
    })
}

/// How the run that wrote `source` differs from `config`, one phrase per
/// difference. Empty for a file without a header, which cannot be compared.
fn differences_from(source: &Path, config: &TrainConfig) -> Result<Vec<String>> {
    let meta = read_metadata(source)?;
    if meta.is_empty() {
        return Ok(Vec::new());
    }

    let mut differences = Vec::new();
    let version = base_model_version(config.model.variant);
    if let Some(recorded) = meta.get("ss_base_model_version")
        && recorded != version
    {
        differences.push(format!(
            "it was trained on {recorded} and this run uses {version}"
        ));
    }
    let dataset = dataset_name(&config.dataset.path);
    if let Some(serde_json::Value::Object(dirs)) = meta
        .get("ss_dataset_dirs")
        .and_then(|s| serde_json::from_str(s).ok())
        && dirs.keys().ne([&dataset])
    {
        let recorded: Vec<&str> = dirs.keys().map(String::as_str).collect();
        differences.push(format!(
            "its dataset is {} and this run's is {dataset}",
            recorded.join(", ")
        ));
    }
    differences.extend(site_difference(source, config)?);
    Ok(differences)
}

/// How the LoRA sites in `source` differ from the ones `config` builds.
fn site_difference(source: &Path, config: &TrainConfig) -> Result<Option<String>> {
    let bytes = std::fs::read(source)
        .with_context(|| format!("reading adapter export {}", source.display()))?;
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parsing adapter export {}", source.display()))?;
    let (missing, extra) = site_mismatch(
        file.names(),
        ExportFormat::Krea2Diffusers,
        &configured_sites(config)?,
    );
    Ok((!missing.is_empty() || !extra.is_empty()).then(|| {
        format!(
            "it trains {} sites that lora.targets here does not match, and lacks \
             {} that it does",
            extra.len(),
            missing.len()
        )
    }))
}

/// The site paths `lora.targets` selects on the configured architecture, with
/// the same any-pattern match [`crate::adapters::build_adapters`] applies.
fn configured_sites(config: &TrainConfig) -> Result<Vec<String>> {
    let patterns = config
        .lora
        .targets
        .iter()
        .map(|t| {
            Regex::new(&t.pattern)
                .with_context(|| format!("invalid LoRA target pattern {:?}", t.pattern))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MmditConfig::for_variant(config.model.variant)
        .injectable_sites()
        .into_iter()
        .map(|site| site.path)
        .filter(|path| patterns.iter().any(|re| re.is_match(path)))
        .collect())
}

/// Does the sidecar beside a resume source actually belong to it?
///
/// [`save_optimizer_state`] records the writing run's step count in the
/// sidecar header ([`STEPS_DONE_KEY`]); the adapter records its own in
/// `ss_steps`. The documented recovery workflow — copy
/// `checkpoint-N.safetensors` over the final export and resume — moves the
/// *weights* and leaves the finished run's sidecar in place, so the pair
/// disagrees while nothing about the tensors can tell: the shapes match, and
/// the shape guard in [`load_optimizer_state`] passes. Restoring it anyway
/// pairs step-N weights with step-M moments, bias correction and loss scale,
/// and the run looks fine — a file written, read, and quietly meaning the
/// wrong thing (`.claude/rules/burn-optimizer-and-dropout.md` §3).
///
/// Skipped rather than fatal, deliberately: the workflow that produces the
/// mismatch is a *recovery*, and erroring would stop it dead over a file the
/// operator has no reason to suspect. Re-warming AdamW from zero is a
/// documented, survivable state; [`resume_message`] names it and names the
/// file.
///
/// Only decidable when both sides recorded a number. `Unrecorded` provenance
/// (`metadata.embed: false`, or a third-party export) has no `ss_steps` to
/// compare against, and a sidecar with no [`STEPS_DONE_KEY`] was not written
/// by this code path — neither is evidence of a mismatch, so neither skips.
///
/// Equal step counts are not enough either. The adapter is written before its
/// sidecar, so a run restarted in a used directory and killed between the two
/// leaves its own `checkpoint-N` beside the older run's sidecar for the same N.
/// The start times ([`STARTED_AT_KEY`]) tell those apart, when both files
/// recorded one.
fn stale_sidecar(
    path: &Path,
    provenance: &ResumeProvenance,
    source: &LoraMetadata,
) -> Option<StaleSidecar> {
    let source_steps_done = match provenance {
        ResumeProvenance::Finished { steps_done }
        | ResumeProvenance::Unfinished { steps_done, .. } => *steps_done,
        ResumeProvenance::Unrecorded => return None,
    };
    let meta = read_metadata(path).ok()?;
    let steps_done = meta.get(STEPS_DONE_KEY)?.parse::<u64>().ok()?;
    let other_run = unix_time(&meta, STARTED_AT_KEY)
        .zip(unix_time(source, "ss_training_started_at"))
        .is_some_and(|(sidecar, source)| sidecar != source);
    (steps_done != source_steps_done || other_run).then(|| StaleSidecar {
        path: path.to_path_buf(),
        steps_done,
        source_steps_done,
    })
}

/// Classify a header. Split out so it is unit-testable without a file.
fn provenance_of(meta: &LoraMetadata) -> ResumeProvenance {
    let Some(steps_done) = meta.get("ss_steps").and_then(|s| s.parse::<u64>().ok()) else {
        return ResumeProvenance::Unrecorded;
    };
    if meta.get("ss_training_finished_at").is_some() {
        ResumeProvenance::Finished { steps_done }
    } else {
        ResumeProvenance::Unfinished {
            steps_done,
            planned: meta
                .get("ss_max_train_steps")
                .and_then(|s| s.parse::<u64>().ok()),
        }
    }
}

/// The scalars that ride alongside the moments — everything a step's behaviour
/// depends on that is *not* a parameter tensor.
#[derive(Debug, Clone, Copy)]
pub struct OptimProgress {
    /// Steps completed at write time.
    pub steps_done: u64,
    /// The dynamic f16 loss scale.
    pub loss_scale: f32,
    /// Consecutive clean (non-overflowing) steps.
    pub clean_streak: u32,
    /// When this run started: the value the adapter beside the sidecar records
    /// as `ss_training_started_at`.
    pub started_at: Option<u64>,
}

/// What [`load_optimizer_state`] actually put back.
#[derive(Debug, Clone, Copy)]
pub struct OptimRestored {
    /// Number of parameter tensors whose moments were restored (2 per delta).
    pub params: usize,
    /// AdamW's bias-correction step count.
    pub time: usize,
    /// The restored loss scale.
    pub loss_scale: f32,
    /// The restored clean streak.
    pub clean_streak: u32,
}

/// AdamW's state for one factor of one site.
struct Moments {
    /// The site path and [`FACTOR_KEYS`] name, which [`moment_key`] composes.
    target: String,
    suffix: &'static str,
    exp_avg: OwnedF32Tensor,
    exp_avg_sq: OwnedF32Tensor,
    /// The bias-correction step count.
    time: usize,
}

/// An optimizer sidecar read back to the host and not yet written.
pub(crate) struct OptimSnapshot {
    tensors: Vec<(String, OwnedF32Tensor)>,
    header: HashMap<String, String>,
}

/// Read AdamW's state for every factor in `set` that has stepped.
///
/// `OptimizerRecord`'s fields are private. Its burnpack bytes are the public way
/// in; they name each entry `{param_id}.momentum.{field}`.
fn read_moments(optim: &LoraOptimizer, set: &LoraAdapters) -> Result<Vec<Moments>> {
    let record = Reader::from_bytes(optim.into_bytes().map_err(|e| anyhow!("{e}"))?)
        .context("reading the optimizer record")?;
    let scalars = record.scalars().clone();
    let mut tensors: HashMap<String, PackTensor> = record
        .into_tensors()
        .context("reading the optimizer record's tensors")?
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();

    let mut moments = Vec::with_capacity(set.deltas.len() * FACTOR_KEYS.len());
    for (delta, target) in set.deltas.iter().zip(&set.targets) {
        for (suffix, is_down) in FACTOR_KEYS {
            let id = if is_down {
                delta.lora_a.weight.id
            } else {
                delta.lora_b.weight.id
            };
            let field = |name: &str| format!("{}.momentum.{name}", id.val());
            // Absent before the first update lands (and for any parameter the
            // gradient map skipped).
            let Some(moment_1) = tensors.remove(&field("moment_1")) else {
                continue;
            };
            let moment_2 = tensors
                .remove(&field("moment_2"))
                .with_context(|| format!("optimizer state at {target}.{suffix} has no moment_2"))?;
            let time = scalars
                .get(&field("time"))
                .and_then(|s| usize::try_from(*s).ok())
                .with_context(|| format!("optimizer state at {target}.{suffix} has no time"))?;
            // amsgrad is off (`AdamWConfig::new()` defaults it false). Checked
            // rather than assumed: turning it on later must fail here loudly
            // instead of silently dropping part of the state.
            ensure!(
                !tensors.contains_key(&field("max_moment_2")),
                "optimizer state at {target}.{suffix} carries an AMSGrad \
                 max_moment_2, which this sidecar does not serialize — \
                 enabling amsgrad needs the format extended first"
            );
            let host = |tensor| -> Result<OwnedF32Tensor> {
                OwnedF32Tensor::from_data(bridge::into_data(tensor).map_err(|e| anyhow!("{e}"))?)
            };
            moments.push(Moments {
                target: target.clone(),
                suffix,
                exp_avg: host(moment_1)?,
                exp_avg_sq: host(moment_2)?,
                time,
            });
        }
    }
    Ok(moments)
}

/// Write AdamW's per-parameter moments plus `progress` to `path`.
///
/// Keyed by **site path**, never by `ParamId`. `ParamId::new()` draws a random
/// 8-byte id (`burn-std`'s `IdGenerator`), so the ids a fresh `build_adapters`
/// mints in the next process share nothing with this one's — a `ParamId`-keyed
/// dump (which is what [`ModuleOptimizer::save`] writes) would restore *nothing*
/// on the next run, silently. `set.targets[i]` is aligned with `set.deltas[i]`
/// by construction, and is the same key the export already uses.
///
/// Tensors are written in burn's own orientation (`A: [d_in, rank]`,
/// `B: [rank, d_out]`) with no transpose: this file is ours alone, so the
/// export's kohya-facing transpose would be pure ceremony here.
pub fn save_optimizer_state(
    optim: &LoraOptimizer,
    set: &LoraAdapters,
    progress: OptimProgress,
    path: &Path,
) -> Result<()> {
    match read_optimizer_state(optim, set, progress)? {
        Some(state) => state.write(path),
        None => Ok(()),
    }
}

/// The device half of [`save_optimizer_state`]: `None` when the optimizer has
/// no state to record.
pub(crate) fn read_optimizer_state(
    optim: &LoraOptimizer,
    set: &LoraAdapters,
    progress: OptimProgress,
) -> Result<Option<OptimSnapshot>> {
    let moments = read_moments(optim, set)?;

    // One scalar `time` for the whole file: the trainer steps every parameter
    // together or skips them all (the dynamic-scale guard is a single reduced
    // scalar over every adapter gradient), so a divergence here means that
    // invariant broke and a single scalar would quietly record a wrong bias
    // correction for most tensors.
    let time = moments.first().map_or(0, |m| m.time);
    if let Some(other) = moments.iter().find(|m| m.time != time) {
        bail!(
            "optimizer state is inconsistent: {}.{} is at step {} while another \
             parameter is at step {time} — AdamW's bias correction cannot be \
             recorded as one scalar",
            other.target,
            other.suffix,
            other.time
        );
    }
    let tensors: Vec<(String, OwnedF32Tensor)> = moments
        .into_iter()
        .flat_map(|m| {
            [
                (moment_key(&m.target, m.suffix, "exp_avg"), m.exp_avg),
                (moment_key(&m.target, m.suffix, "exp_avg_sq"), m.exp_avg_sq),
            ]
        })
        .collect();

    // Nothing to record — the optimizer never stepped (a run that resumed an
    // already-complete config, or one whose every update was skipped by the
    // dynamic-scale guard). Writing an EMPTY sidecar here would be actively
    // destructive: it would clobber the moments of the file being resumed with
    // a file that `load_optimizer_state` then refuses as missing tensors.
    // Leaving the existing sidecar alone is also the correct content, since no
    // update was applied to the weights it belongs to.
    if tensors.is_empty() {
        return Ok(None);
    }

    let mut header = HashMap::new();
    header.insert(ARTIFACT_KIND_KEY.to_string(), ARTIFACT_KIND.to_string());
    header.insert(TIME_KEY.to_string(), time.to_string());
    header.insert(LOSS_SCALE_KEY.to_string(), progress.loss_scale.to_string());
    header.insert(
        CLEAN_STREAK_KEY.to_string(),
        progress.clean_streak.to_string(),
    );
    header.insert(STEPS_DONE_KEY.to_string(), progress.steps_done.to_string());
    if let Some(at) = progress.started_at {
        header.insert(STARTED_AT_KEY.to_string(), at.to_string());
    }

    Ok(Some(OptimSnapshot { tensors, header }))
}

impl OptimSnapshot {
    /// Write the sidecar to `path`. Host work only.
    pub(crate) fn write(self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating optimizer-state dir {}", parent.display()))?;
        }
        let views: Vec<(&str, &OwnedF32Tensor)> =
            self.tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();
        // No sd-webui hashes here (unlike `export_adapters`): nothing indexes
        // this file, and computing them costs a second full serialization of the
        // largest artifact the run writes.
        write_atomically(path, |tmp| {
            Ok(safetensors::serialize_to_file(
                views,
                Some(self.header),
                tmp,
            )?)
        })
        .with_context(|| format!("writing optimizer state to {}", path.display()))
    }
}

/// The first NaN or infinite value in AdamW's state for `set`, with its sidecar
/// key. [`load_optimizer_state`] refuses a sidecar that holds one.
pub(crate) fn non_finite_moment(
    optim: &LoraOptimizer,
    set: &LoraAdapters,
) -> Result<Option<(String, f32)>> {
    Ok(read_moments(optim, set)?.into_iter().find_map(|m| {
        [("exp_avg", m.exp_avg), ("exp_avg_sq", m.exp_avg_sq)]
            .into_iter()
            .find_map(|(kind, moment)| {
                let bad = moment.first_non_finite()?;
                Some((moment_key(&m.target, m.suffix, kind), bad))
            })
    }))
}

/// Read a sidecar back into `optim`, rebuilding the `ParamId` map against the
/// **current** `set`.
///
/// Takes the optimizer by value because burn's `Optimizer::load_record`
/// consumes `self`. Call it *after* `import_adapters` — that replaces the
/// params (and so their ids) with fresh ones, and the ids the optimizer will
/// route by are the post-import ones.
///
/// The moments stay on the host until the next step moves them to each
/// parameter's device (`src/adamw.rs`).
///
/// Every target in `set` must be present with matching shapes; a missing site
/// or a changed rank is an error naming the site, not a partial restore.
pub fn load_optimizer_state(
    optim: LoraOptimizer,
    set: &LoraAdapters,
    path: &Path,
) -> Result<(LoraOptimizer, OptimRestored)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading optimizer state {}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parsing optimizer state {}", path.display()))?;

    let meta = read_metadata(path)
        .with_context(|| format!("reading the optimizer state header of {}", path.display()))?;
    // Guards against being pointed at an adapter export, which would otherwise
    // fail as "missing tensor <site>.lora_down.exp_avg" — true but unhelpful.
    match meta.get(ARTIFACT_KIND_KEY) {
        Some(ARTIFACT_KIND) => {}
        other => bail!(
            "{} is not a loractl optimizer-state sidecar ({ARTIFACT_KIND_KEY} = {:?})",
            path.display(),
            other
        ),
    }
    let time: usize = meta
        .get(TIME_KEY)
        .and_then(|s| s.parse().ok())
        .with_context(|| format!("{} has no readable {TIME_KEY}", path.display()))?;
    let loss_scale: f32 = meta
        .get(LOSS_SCALE_KEY)
        .and_then(|s| s.parse().ok())
        .with_context(|| format!("{} has no readable {LOSS_SCALE_KEY}", path.display()))?;
    let clean_streak: u32 = meta
        .get(CLEAN_STREAK_KEY)
        .and_then(|s| s.parse().ok())
        .with_context(|| format!("{} has no readable {CLEAN_STREAK_KEY}", path.display()))?;

    let read_matrix = |key: &str, expected: [usize; 2]| -> Result<TensorData> {
        let view = st
            .tensor(key)
            .with_context(|| format!("optimizer state {} is missing {key}", path.display()))?;
        if view.dtype() != Dtype::F32 {
            bail!("optimizer tensor {key} is {:?}, expected F32", view.dtype());
        }
        let shape: Vec<usize> = view.shape().to_vec();
        if shape != expected {
            bail!(
                "optimizer state shape mismatch at {key}: file {shape:?} vs \
                 configured {expected:?} — did lora.rank or lora.targets change?"
            );
        }
        let vals: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // The same finiteness guard `import_adapters` applies to the weights
        // (`export.rs`), at the moment side of the resume. Without it a NaN
        // moment restores cleanly, poisons the first update, and the run dies
        // one step later inside `check_step_loss`, which can only suggest the
        // hyperparameters or the device and not this file. A truncated file never reaches here: it fails to parse above.
        if let Some(bad) = vals.iter().position(|v| !v.is_finite()) {
            bail!(
                "optimizer state {key} is not finite (element {bad} is {}) — \
                 refusing to resume from a corrupt sidecar",
                vals[bad]
            );
        }
        Ok(TensorData::new(vals, expected))
    };

    let mut tensors = Vec::with_capacity(set.deltas.len() * 4);
    let mut scalars: Vec<(String, Scalar)> = Vec::new();
    let mut restored = 0usize;
    for (delta, target) in set.deltas.iter().zip(&set.targets) {
        for (suffix, is_down) in FACTOR_KEYS {
            let (id, dims): (ParamId, [usize; 2]) = if is_down {
                (delta.lora_a.weight.id, delta.lora_a.weight.dims())
            } else {
                (delta.lora_b.weight.id, delta.lora_b.weight.dims())
            };
            let m1 = read_matrix(&moment_key(target, suffix, "exp_avg"), dims)?;
            let m2 = read_matrix(&moment_key(target, suffix, "exp_avg_sq"), dims)?;
            let id = id.val();
            for (field, data) in [("moment_1", m1), ("moment_2", m2)] {
                let name = format!("{id}.momentum.{field}");
                tensors.push(bridge::from_data(data, name, Some(id)));
            }
            scalars.push((format!("{id}.momentum.time"), Scalar::from(time)));
            scalars.push((format!("{id}.__rank"), Scalar::from(2usize)));
            restored += 1;
        }
    }

    let writer = scalars
        .into_iter()
        .fold(Writer::new(tensors), |w, (key, value)| {
            w.with_scalar(&key, value)
        });
    let record = OptimizerRecord::from_bytes(writer.into_bytes()?).map_err(|e| anyhow!("{e}"))?;
    Ok((
        optim.load_record(record),
        OptimRestored {
            params: restored,
            time,
            loss_scale,
            clean_streak,
        },
    ))
}

/// A warning when a resume changes the horizon a `linear`/`cosine` decay is
/// computed over (#247), or `None`.
///
/// [`ScheduleConfig::lr_at`] is a pure function of `(step, steps)`, which is
/// what makes resume exact *at the same total*. With a different `steps` the
/// same global step lands elsewhere on the curve: extending a finished cosine
/// run from 6 to 8 steps lifts the rate back up from near `min_lr`, and
/// shortening one steepens the remaining decay. That is sometimes the intent
/// (a deliberate extension), so it warns rather than refuses.
///
/// Only `linear` and `cosine` read the total; `constant` (with or without
/// warmup), `exponential` and `step` depend on the step alone, so a changed
/// total changes nothing for them and they stay quiet. Nothing to compare when
/// the source recorded no `ss_max_train_steps`.
pub fn schedule_horizon_warning(
    plan: &ResumePlan,
    schedule: &ScheduleConfig,
    total: u64,
) -> Option<String> {
    let recorded = plan.recorded_total?;
    let reads_total = matches!(schedule.kind, ScheduleKind::Linear | ScheduleKind::Cosine);
    (reads_total && recorded != total).then(|| {
        format!(
            "decay horizon changed on resume: {} was written by a run configured \
             with steps: {recorded}, and this run has steps: {total}. The {} \
             schedule is a function of (step, steps), so from step {} on it \
             follows the {total}-step curve, not the original {recorded}-step one. \
             Keep steps: {recorded} to continue the original curve.",
            plan.source.display(),
            schedule.kind.as_str(),
            plan.start_step(),
        )
    })
}

/// The one operator-visible sentence a resumed run emits, naming what **was**
/// and what was **not** restored.
///
/// One message rather than several: a resume advisory that arrives in three
/// pieces is three things to scroll past. The "not restored" half is not
/// optional: it is what separates an exact continuation from an approximate
/// one (see the module docs).
pub fn resume_message(
    plan: &ResumePlan,
    deltas: usize,
    optim: Option<&OptimRestored>,
    lora_dropout: f32,
    total: u64,
) -> String {
    let trigger = if plan.explicit {
        "resume.from"
    } else {
        "an existing final artifact (resume.auto)"
    };
    let mut msg = format!(
        "resuming from {} via {trigger}: {deltas} deltas loaded",
        plan.source.display()
    );

    match &plan.provenance {
        ResumeProvenance::Finished { steps_done } => {
            msg.push_str(&format!(
                ", {steps_done} steps already done (a completed run)"
            ));
        }
        ResumeProvenance::Unfinished {
            steps_done,
            planned,
        } => {
            let planned = planned
                .map(|p| p.to_string())
                .unwrap_or_else(|| "an unrecorded total".to_string());
            msg.push_str(&format!(
                ", {steps_done} of {planned} steps already done (the run that \
                 wrote it did not finish)"
            ));
        }
        ResumeProvenance::Unrecorded => {
            msg.push_str(
                ", but its __metadata__ records no ss_steps (metadata.embed was \
                 off, or another tool wrote it), so the step count was NOT \
                 restored and this run numbers its steps from 1",
            );
        }
    }

    // The step counter follows the provenance. On the `Unrecorded` path the
    // arm above has just said the step count was NOT restored, so claiming it
    // here contradicts that sentence — and tells a `metadata.embed: false`
    // operator the batch cursor is somewhere it is not.
    let counter = match plan.provenance {
        ResumeProvenance::Unrecorded => "",
        _ => " and the step counter — so the batch cursor follows it",
    };
    match optim {
        Some(o) => msg.push_str(&format!(
            ". Restored: adapter weights, AdamW moments for {} parameters at \
             step {}, the loss scale ({}) and clean streak ({}){counter}.",
            o.params, o.time, o.loss_scale, o.clean_streak
        )),
        None => match &plan.stale_optim {
            Some(stale) => {
                let evidence = if stale.steps_done == stale.source_steps_done {
                    format!(
                        "records the same {} steps but another start time",
                        stale.steps_done
                    )
                } else {
                    format!(
                        "records {} steps while the source records {}",
                        stale.steps_done, stale.source_steps_done
                    )
                };
                msg.push_str(&format!(
                    ". Restored: adapter weights{counter}. NOT restored: AdamW's \
                     moments — the sidecar beside the source ({}) {evidence}, so it \
                     belongs to a different run and was skipped rather than paired \
                     with these weights; the optimizer re-warms from zero and the \
                     loss scale restarts at its initial value.",
                    stale.path.display(),
                ));
            }
            None => msg.push_str(&format!(
                ". Restored: adapter weights{counter}. NOT restored: AdamW's \
                 moments — no optimizer-state sidecar sits beside the source, \
                 so the optimizer re-warms from zero and the loss scale \
                 restarts at its initial value.",
            )),
        },
    }

    msg.push_str(match plan.provenance {
        ResumeProvenance::Unrecorded => {
            " Timestep and noise draws follow the step number, so they start \
             over with it."
        }
        _ => {
            " Timestep and noise draws follow the step number, so they continue \
             from it."
        }
    });
    if lora_dropout > 0.0 {
        msg.push_str(
            " NOT restored: the LoRA dropout masks, which come from the \
             backend's RNG stream.",
        );
    }
    msg.push_str(" `steps` is a total, not a remainder: ");
    if plan.start_step() > total {
        msg.push_str(&format!(
            "the source already reaches steps: {total}, so this run trains nothing."
        ));
        if !plan.explicit {
            msg.push_str(
                " The file is left as it is, metadata included; to write a copy with \
                 new metadata, pass --resume with another output.name.",
            );
        }
    } else {
        msg.push_str(&format!(
            "this run executes steps {}..={total}.",
            plan.start_step()
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(pairs: &[(&str, &str)]) -> LoraMetadata {
        let mut m = LoraMetadata::new();
        for (k, v) in pairs {
            m.set(*k, *v);
        }
        m
    }

    #[test]
    fn a_printed_path_is_one_shell_word() {
        assert_eq!(
            shell_path(Path::new("out/a-1.safetensors")),
            "out/a-1.safetensors"
        );
        assert_eq!(shell_path(Path::new("my out/a")), "'my out/a'");
        assert_eq!(shell_path(Path::new("it's/a")), r"'it'\''s/a'");
    }

    #[test]
    fn provenance_reads_the_three_states_the_header_can_express() {
        assert_eq!(
            provenance_of(&meta(&[
                ("ss_steps", "12"),
                ("ss_max_train_steps", "12"),
                ("ss_training_finished_at", "1700000000"),
            ])),
            ResumeProvenance::Finished { steps_done: 12 }
        );
        // A mid-run checkpoint: steps recorded, no finish timestamp.
        assert_eq!(
            provenance_of(&meta(&[("ss_steps", "4"), ("ss_max_train_steps", "12")])),
            ResumeProvenance::Unfinished {
                steps_done: 4,
                planned: Some(12),
            }
        );
        // `metadata.embed: false`, or a third-party file: NOT "unfinished".
        assert_eq!(provenance_of(&meta(&[])), ResumeProvenance::Unrecorded);
        assert_eq!(provenance_of(&meta(&[])).steps_done(), 0);
    }

    #[test]
    fn the_sidecar_sits_beside_its_adapter() {
        assert_eq!(
            optim_sidecar_path(Path::new("/out/lora.safetensors")),
            PathBuf::from("/out/lora.optim.safetensors")
        );
        assert_eq!(
            optim_sidecar_path(Path::new("/out/checkpoint-25.safetensors")),
            PathBuf::from("/out/checkpoint-25.optim.safetensors")
        );
    }

    /// The sidecar must never carry a key an ecosystem LoRA loader would match
    /// (#137's failure shape: an unmatched key loads without error and does
    /// nothing — so a *matched* wrong key is worse still).
    ///
    /// Built through [`moment_key`], the same function both the writer and the
    /// reader call: composing the key from literals here would compare the
    /// test against itself, and rewriting the production suffix to `.weight`
    /// would leave it green (it did — the only teeth were in the 130 s e2e
    /// suites' on-disk key enumeration).
    #[test]
    fn moment_keys_cannot_collide_with_an_adapter_export() {
        for (suffix, _) in FACTOR_KEYS {
            for kind in ["exp_avg", "exp_avg_sq"] {
                let key = moment_key("transformer_blocks.0.attn.to_q", suffix, kind);
                assert!(!key.ends_with(".weight"), "{key} looks like a LoRA factor");
                assert!(!key.ends_with(".alpha"), "{key} looks like a LoRA alpha");
            }
        }
    }

    #[test]
    fn a_named_but_missing_resume_source_is_an_error() {
        let cfg = ResumeConfig {
            from: Some(PathBuf::from("/nonexistent/does-not-exist.safetensors")),
            ..Default::default()
        };
        let err = plan_resume(&cfg, &OutputConfig::default())
            .expect_err("a typo'd resume.from must not silently start fresh");
        let msg = format!("{err}");
        assert!(msg.contains("does-not-exist.safetensors"), "{msg}");
    }

    #[test]
    fn auto_off_or_no_artifact_means_no_plan() {
        // The workspace has no `tempfile` dev-dependency (see
        // `tests/qwen3vl_template_length.rs`); a pid+nanos dir is what the rest
        // of the suite uses.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loractl-plan-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let output = OutputConfig {
            dir: dir.clone(),
            ..Default::default()
        };
        // Nothing on disk.
        assert!(
            plan_resume(&ResumeConfig::default(), &output)
                .unwrap()
                .is_none()
        );
        // Artifact present but auto disabled: the file is never even opened.
        std::fs::write(dir.join("lora.safetensors"), b"").unwrap();
        let off = ResumeConfig {
            auto: false,
            ..Default::default()
        };
        assert!(plan_resume(&off, &output).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A header-only safetensors file — enough for `read_metadata`, which
    /// reads the 8-byte length + JSON and never touches the data region.
    fn header_only_file(path: &Path, pairs: &[(&str, &str)]) {
        let map: std::collections::BTreeMap<&str, &str> = pairs.iter().copied().collect();
        let header = serde_json::json!({ "__metadata__": map }).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    /// The auto path refuses an unfinished artifact, `allow_unfinished` gets
    /// through, and a FINISHED artifact needs no flag — all three, because the
    /// refusal is worthless if it fires on everything and the escape hatch is
    /// worthless if it is never consulted. (It was not, once: the flag was
    /// declared and the branch did not read it.)
    #[test]
    fn the_auto_paths_finished_check_reads_the_escape_hatch_and_the_header() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loractl-prov-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let output = OutputConfig {
            dir: dir.clone(),
            ..Default::default()
        };
        let artifact = dir.join("lora.safetensors");

        header_only_file(&artifact, &[("ss_steps", "2"), ("ss_max_train_steps", "4")]);
        let err = plan_resume(&ResumeConfig::default(), &output).expect_err("unfinished");
        let msg = format!("{err}");
        assert!(msg.contains("records 2 of 4 steps"), "{msg}");
        assert!(msg.contains("resume.allow_unfinished"), "{msg}");

        let allowed = ResumeConfig {
            allow_unfinished: true,
            ..Default::default()
        };
        let plan = plan_resume(&allowed, &output).unwrap().expect("a plan");
        assert_eq!(plan.start_step(), 3);

        // Finished: no flag needed, so the refusal above is keyed on the
        // header and not merely on "auto resume happened".
        header_only_file(
            &artifact,
            &[
                ("ss_steps", "4"),
                ("ss_max_train_steps", "4"),
                ("ss_training_finished_at", "1700000000"),
            ],
        );
        let plan = plan_resume(&ResumeConfig::default(), &output)
            .unwrap()
            .expect("a plan");
        assert_eq!(
            plan.provenance,
            ResumeProvenance::Finished { steps_done: 4 }
        );
        assert_eq!(plan.start_step(), 5);
        assert!(!plan.explicit);

        // An explicit target is never subjected to the finished check.
        header_only_file(&artifact, &[("ss_steps", "2"), ("ss_max_train_steps", "4")]);
        let explicit = ResumeConfig {
            from: Some(artifact.clone()),
            ..Default::default()
        };
        let plan = plan_resume(&explicit, &output).unwrap().expect("a plan");
        assert!(plan.explicit);
        assert_eq!(plan.start_step(), 3);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What the trainer does before the encode phase on the resume side.
    fn resolve(config: &TrainConfig) -> Result<Option<ResumePlan>> {
        let plan = plan_resume(&config.resume, &config.output)?;
        refuse_newer_checkpoint(config, plan.as_ref())?;
        Ok(plan)
    }

    /// The warning the trainer emits instead of a refusal.
    fn note(config: &TrainConfig) -> Option<String> {
        let plan = plan_resume(&config.resume, &config.output).unwrap();
        refuse_newer_checkpoint(config, plan.as_ref()).expect("not refused")
    }

    /// A 1000-step config over a fresh output directory. No LoRA targets, so the
    /// header-only files below match its site set.
    fn checkpoint_case(tag: &str) -> TrainConfig {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("loractl-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        TrainConfig {
            steps: 1000,
            output: OutputConfig {
                dir,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The final artifact of a run that did `steps` and finished at `finished`.
    fn final_artifact(output: &OutputConfig, steps: &str, finished: &str) -> PathBuf {
        let path = output.dir.join("lora.safetensors");
        header_only_file(
            &path,
            &[
                ("ss_steps", steps),
                ("ss_max_train_steps", steps),
                ("ss_training_finished_at", finished),
            ],
        );
        path
    }

    /// A checkpoint of this output, written by a run that started at `started`.
    fn dated_checkpoint(output: &OutputConfig, step: u64, started: &str) -> PathBuf {
        let path = output.dir.join(format!("checkpoint-{step}.safetensors"));
        header_only_file(
            &path,
            &[
                ("ss_steps", &step.to_string()),
                ("ss_output_name", "lora"),
                ("ss_training_started_at", started),
            ],
        );
        path
    }

    /// An interrupted run leaves checkpoints the final artifact is behind, or
    /// no final artifact at all. Both are refused with the newest one named,
    /// and everything that is not such a checkpoint is let through.
    #[test]
    fn a_checkpoint_ahead_of_the_final_artifact_is_refused_and_named() {
        let config = checkpoint_case("ahead");
        let dir = &config.output.dir;
        let refused = |config: &TrainConfig| format!("{}", resolve(config).expect_err("refused"));
        let checkpoint = |step: u64, name: &str| {
            header_only_file(
                &dir.join(format!("checkpoint-{step}.safetensors")),
                &[("ss_steps", &step.to_string()), ("ss_output_name", name)],
            );
        };

        // Another adapter's checkpoint in a shared directory is not ours.
        checkpoint(900, "other");
        assert!(resolve(&config).unwrap().is_none());

        // 365 is newest by number, not by name (`checkpoint-90` sorts last),
        // and a sidecar is not a checkpoint.
        checkpoint(90, "lora");
        checkpoint(365, "lora");
        header_only_file(&dir.join("checkpoint-370.optim.safetensors"), &[]);
        let newest = dir.join("checkpoint-365.safetensors");
        let msg = refused(&config);
        assert!(
            msg.contains(&format!("--resume {}", newest.display())),
            "{msg}"
        );
        assert!(msg.contains("--no-resume"), "{msg}");
        assert!(msg.contains("does not exist"), "{msg}");

        // Behind: a finished run was extended and then interrupted.
        let artifact = final_artifact(&config.output, "300", "1700000000");
        let msg = refused(&config);
        assert!(msg.contains("is at step 300"), "{msg}");
        assert!(
            msg.contains(&format!("--resume {}", newest.display())),
            "{msg}"
        );
        assert!(
            msg.contains(&format!("--resume {}", artifact.display())),
            "{msg}"
        );

        // With nothing left to train the run overwrites nothing.
        let mut done = config.clone();
        done.steps = 300;
        assert_eq!(resolve(&done).unwrap().unwrap().start_step(), 301);

        // Both flags the message names work, and a completed run is not
        // blocked by its own checkpoints.
        let mut from = config.clone();
        from.resume.from = Some(newest.clone());
        assert_eq!(resolve(&from).unwrap().unwrap().start_step(), 366);
        let mut off = config.clone();
        off.resume.auto = false;
        assert!(resolve(&off).unwrap().is_none());
        final_artifact(&config.output, "365", "1700000000");
        assert_eq!(resolve(&config).unwrap().unwrap().start_step(), 366);

        // `metadata.embed: false` checkpoints name no owner: refused only when
        // there is no final artifact to resume instead.
        header_only_file(&dir.join("checkpoint-500.safetensors"), &[]);
        assert!(resolve(&config).unwrap().is_some());
        std::fs::remove_file(&artifact).unwrap();
        let msg = refused(&config);
        assert!(msg.contains("checkpoint-500.safetensors"), "{msg}");
        // Its step count is not recorded, so the message must not promise one.
        assert!(!msg.contains("continue from step"), "{msg}");
        assert!(msg.contains("new output.dir"), "{msg}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A restart (`--no-resume`) or a rewind begins below the final artifact's
    /// step, so its checkpoints count by when they were written.
    #[test]
    fn a_later_run_interrupted_below_the_final_step_is_not_ignored() {
        let mut config = checkpoint_case("restart");
        final_artifact(&config.output, "8", "2000");
        // The finished run's own checkpoints, one from its last second.
        dated_checkpoint(&config.output, 4, "1000");
        dated_checkpoint(&config.output, 8, "2000");
        assert_eq!(resolve(&config).unwrap().unwrap().start_step(), 9);

        let restarted = dated_checkpoint(&config.output, 4, "2001");
        let hint = format!("--resume {}", restarted.display());
        let msg = format!("{}", resolve(&config).expect_err("refused"));
        assert!(msg.contains(&hint) && msg.contains("later run"), "{msg}");
        assert!(!msg.contains("overwrite"), "{msg}");

        // Nothing to train overwrites nothing, so it is only pointed out.
        config.steps = 8;
        let warning = note(&config).expect("warned");
        assert!(warning.contains(&hint), "{warning}");

        std::fs::remove_dir_all(&config.output.dir).unwrap();
    }

    /// Sites the source lacks are a different run too, on both paths.
    #[test]
    fn a_source_without_the_configured_sites_is_refused() {
        let mut config = checkpoint_case("wider");
        let artifact = final_artifact(&config.output, "8", "2000");
        let check = |config: &TrainConfig| {
            let plan = plan_resume(&config.resume, &config.output)
                .unwrap()
                .unwrap();
            check_same_run(&plan, config, None)
        };
        check(&config).expect("no targets, no sites: the same set");

        config.lora.targets = vec![crate::config::TargetSpec {
            pattern: r"blocks\.0\.attn\.wq$".into(),
            rank: None,
            alpha: None,
        }];
        for from in [None, Some(artifact)] {
            config.resume.from = from;
            let msg = format!("{}", check(&config).expect_err("refused"));
            assert!(
                msg.contains("trains 0 sites") && !msg.contains("lacks 0"),
                "{msg}"
            );
        }

        std::fs::remove_dir_all(&config.output.dir).unwrap();
    }

    /// Repeating `--resume-unfinished` after a crash goes back to the copied
    /// checkpoint again, behind what the first attempt wrote.
    #[test]
    fn going_back_behind_a_later_run_names_its_checkpoint() {
        let mut config = checkpoint_case("rewind");
        let copied = |started: &str| {
            header_only_file(
                &config.output.dir.join("lora.safetensors"),
                &[("ss_steps", "4"), ("ss_training_started_at", started)],
            );
        };
        copied("1000");
        dated_checkpoint(&config.output, 6, "1000");
        let refused = format!("{}", resolve(&config).expect_err("unfinished"));
        assert!(!refused.contains("later run"), "{refused}");

        let later = dated_checkpoint(&config.output, 6, "2000");
        let hint = format!("--resume {}", later.display());
        let refused = format!("{}", resolve(&config).expect_err("unfinished"));
        assert!(refused.contains(&hint), "{refused}");
        config.resume.allow_unfinished = true;
        assert!(note(&config).expect("warned").contains(&hint));

        std::fs::remove_dir_all(&config.output.dir).unwrap();
    }

    /// `--no-resume` with fewer steps leaves the older run's higher-numbered
    /// checkpoints behind. They must neither block the finished run nor be the
    /// file an interrupted run is told to resume.
    #[test]
    fn an_older_runs_leftover_checkpoints_neither_block_nor_get_named() {
        let config = checkpoint_case("leftover");
        let output = &config.output;
        for step in [2, 3, 4] {
            dated_checkpoint(output, step, "1000");
        }
        final_artifact(output, "1", "2000");
        assert_eq!(resolve(&config).unwrap().unwrap().start_step(), 2);

        // Control: an extension that started once the artifact was finished.
        let extended = dated_checkpoint(output, 3, "2000");
        let msg = format!("{}", resolve(&config).expect_err("refused"));
        assert!(
            msg.contains(&format!("--resume {}", extended.display())),
            "{msg}"
        );
        assert!(!msg.contains("older run"), "{msg}");

        // Without a final artifact the last run's checkpoint is named, and the
        // higher-numbered ones are called leftovers.
        std::fs::remove_file(output.dir.join("lora.safetensors")).unwrap();
        let last = dated_checkpoint(output, 1, "3000");
        let msg = format!("{}", resolve(&config).expect_err("refused"));
        assert!(
            msg.contains(&format!("--resume {}", last.display())),
            "{msg}"
        );
        assert!(
            msg.contains("checkpoints above step 1 are from an older run"),
            "{msg}"
        );

        std::fs::remove_dir_all(&output.dir).unwrap();
    }

    /// Following a `--resume` hint for a checkpoint trained on other data would
    /// relabel its weights, so the hint is not given.
    #[test]
    fn a_checkpoint_of_a_different_run_is_refused_without_a_resume_hint() {
        let mut config = checkpoint_case("foreign");
        config.dataset.path = PathBuf::from("/data/cat");
        let checkpoint = config.output.dir.join("checkpoint-2.safetensors");
        let trained_on = |dataset: &str| {
            header_only_file(
                &checkpoint,
                &[
                    ("ss_steps", "2"),
                    ("ss_output_name", "lora"),
                    ("ss_dataset_dirs", &format!(r#"{{"{dataset}":{{}}}}"#)),
                ],
            );
            format!("{}", resolve(&config).expect_err("refused"))
        };

        let msg = trained_on("dog");
        assert!(
            msg.contains("its dataset is dog and this run's is cat"),
            "{msg}"
        );
        assert!(!msg.contains("--resume "), "{msg}");
        assert!(msg.contains("Change output.dir"), "{msg}");
        assert!(msg.contains("--no-resume"), "{msg}");
        // Control: the same file on this run's data.
        assert!(trained_on("cat").contains("--resume "));

        std::fs::remove_dir_all(&config.output.dir).unwrap();
    }

    /// A sidecar left behind by a *different* run must not be paired with
    /// these weights.
    ///
    /// The recovery workflow the issue documents produces exactly this: copy
    /// `checkpoint-2.safetensors` over the final export and resume, and the
    /// finished run's `krea2-lora.optim.safetensors` (step 4) is still sitting
    /// beside it. Shapes match, so `load_optimizer_state`'s guard cannot see
    /// it — only the two recorded step counts can.
    #[test]
    fn a_sidecar_from_a_different_run_is_skipped_and_named() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("loractl-stale-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let output = OutputConfig {
            dir: dir.clone(),
            ..Default::default()
        };
        let artifact = dir.join("lora.safetensors");
        let sidecar = dir.join("lora.optim.safetensors");

        // Weights at step 2, moments at step 4: skipped, and the plan keeps
        // enough to say why. (Finished, so the auto path's unfinished refusal
        // is not what this test is measuring.)
        header_only_file(
            &artifact,
            &[
                ("ss_steps", "2"),
                ("ss_max_train_steps", "4"),
                ("ss_training_finished_at", "1700000000"),
            ],
        );
        header_only_file(&sidecar, &[(STEPS_DONE_KEY, "4")]);
        let plan = plan_resume(&ResumeConfig::default(), &output)
            .unwrap()
            .expect("a plan");
        assert!(plan.optim_state.is_none(), "{:?}", plan.optim_state);
        assert_eq!(
            plan.stale_optim,
            Some(StaleSidecar {
                path: sidecar.clone(),
                steps_done: 4,
                source_steps_done: 2,
            })
        );
        let msg = resume_message(&plan, 42, None, 0.0, 6);
        assert!(msg.contains("NOT restored: AdamW's moments"), "{msg}");
        assert!(msg.contains("lora.optim.safetensors"), "{msg}");
        assert!(msg.contains("records 4 steps"), "{msg}");
        assert!(msg.contains("the source records 2"), "{msg}");

        // The matching pair is adopted — otherwise the check above would be
        // passing by refusing every sidecar.
        header_only_file(&sidecar, &[(STEPS_DONE_KEY, "2")]);
        let plan = plan_resume(&ResumeConfig::default(), &output)
            .unwrap()
            .expect("a plan");
        assert_eq!(plan.optim_state, Some(sidecar.clone()));
        assert!(plan.stale_optim.is_none());

        // Same step count, another run: what a restart killed between its
        // checkpoint and that checkpoint's sidecar leaves (#297). A sidecar
        // from before the start time was recorded is still adopted.
        for (sidecar_start, adopted) in [(Some("100"), false), (Some("200"), true), (None, true)] {
            header_only_file(
                &artifact,
                &[
                    ("ss_steps", "2"),
                    ("ss_training_started_at", "200"),
                    ("ss_training_finished_at", "300"),
                ],
            );
            let mut header = vec![(STEPS_DONE_KEY, "2")];
            header.extend(sidecar_start.map(|at| (STARTED_AT_KEY, at)));
            header_only_file(&sidecar, &header);
            let plan = plan_resume(&ResumeConfig::default(), &output)
                .unwrap()
                .expect("a plan");
            assert_eq!(plan.optim_state.is_some(), adopted, "{sidecar_start:?}");
            assert_eq!(plan.stale_optim.is_some(), !adopted, "{sidecar_start:?}");
            if !adopted {
                let msg = resume_message(&plan, 42, None, 0.0, 6);
                assert!(
                    msg.contains("records the same 2 steps but another start time"),
                    "{msg}"
                );
            }
        }

        // Nothing to compare against: a `metadata.embed: false` source has no
        // ss_steps, so its own sidecar must still be adopted.
        header_only_file(&artifact, &[]);
        header_only_file(&sidecar, &[(STEPS_DONE_KEY, "4")]);
        let plan = plan_resume(&ResumeConfig::default(), &output)
            .unwrap()
            .expect("a plan");
        assert_eq!(plan.provenance, ResumeProvenance::Unrecorded);
        assert_eq!(plan.optim_state, Some(sidecar));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_resume_message_names_what_was_and_was_not_restored() {
        let plan = ResumePlan {
            source: PathBuf::from("/out/lora.safetensors"),
            explicit: false,
            provenance: ResumeProvenance::Finished { steps_done: 6 },
            recorded_total: Some(6),
            history: Vec::new(),
            optim_state: None,
            stale_optim: None,
        };
        let without = resume_message(&plan, 42, None, 0.0, 12);
        assert!(
            without.contains("NOT restored: AdamW's moments"),
            "{without}"
        );
        assert!(without.contains("they continue from it"), "{without}");
        assert!(!without.contains("dropout masks"), "{without}");
        assert!(without.contains("steps 7..=12"), "{without}");

        let with = resume_message(
            &plan,
            42,
            Some(&OptimRestored {
                params: 84,
                time: 6,
                loss_scale: 1024.0,
                clean_streak: 3,
            }),
            0.1,
            12,
        );
        assert!(with.contains("AdamW moments for 84 parameters"), "{with}");
        assert!(
            with.contains("NOT restored: the LoRA dropout masks"),
            "{with}"
        );

        // `Unrecorded` says the step count was NOT restored — so the same
        // sentence must not then claim the step counter was. (It did: the
        // clause was appended unconditionally.) The draws follow the step
        // number, so they start over too.
        let unrecorded = ResumePlan {
            provenance: ResumeProvenance::Unrecorded,
            ..plan.clone()
        };
        let note = resume_message(&unrecorded, 42, None, 0.0, 12);
        assert!(note.contains("they start over with it"), "{note}");
        assert!(note.contains("was NOT restored"), "{note}");
        assert!(!note.contains("the step counter"), "{note}");
        assert!(note.contains("steps 1..=12"), "{note}");
    }

    #[test]
    fn the_horizon_warning_fires_only_for_a_total_dependent_curve_that_changed() {
        use crate::config::{ScheduleConfig, ScheduleKind};
        let plan = ResumePlan {
            source: PathBuf::from("/out/checkpoint-2.safetensors"),
            explicit: true,
            provenance: ResumeProvenance::Unfinished {
                steps_done: 2,
                planned: Some(6),
            },
            recorded_total: Some(6),
            history: Vec::new(),
            optim_state: None,
            stale_optim: None,
        };
        let of = |kind| ScheduleConfig {
            kind,
            ..ScheduleConfig::default()
        };
        for kind in [ScheduleKind::Linear, ScheduleKind::Cosine] {
            let msg = schedule_horizon_warning(&plan, &of(kind), 8).expect("warns");
            assert!(
                msg.contains("steps: 6") && msg.contains("steps: 8"),
                "{msg}"
            );
            assert!(schedule_horizon_warning(&plan, &of(kind), 6).is_none());
        }
        // These curves never read `steps`, so a changed total changes nothing.
        let gamma = ScheduleConfig {
            gamma: Some(0.9),
            step_size: Some(2),
            ..of(ScheduleKind::Step)
        };
        assert!(schedule_horizon_warning(&plan, &gamma, 8).is_none());
        let expo = ScheduleConfig {
            gamma: Some(0.9),
            ..of(ScheduleKind::Exponential)
        };
        assert!(schedule_horizon_warning(&plan, &expo, 8).is_none());
        assert!(schedule_horizon_warning(&plan, &of(ScheduleKind::Constant), 8).is_none());
        // Nothing recorded, nothing to compare.
        let unrecorded = ResumePlan {
            recorded_total: None,
            ..plan
        };
        assert!(schedule_horizon_warning(&unrecorded, &of(ScheduleKind::Cosine), 8).is_none());
    }
}

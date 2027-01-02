//! The `loractl` command-line surface.
//!
//! This module is a *renderer* over `loractl-core`: it parses arguments,
//! layers config sources, drives a [`Trainer`], and turns the
//! [`TrainEvent`]s it emits into terminal output. It contains no training
//! logic — swapping `MockTrainer` for a burn-backed trainer later touches
//! only the one line that constructs it.

use anyhow::{Context, Result};
use clap::{ArgAction, Args, CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::Shell;
use figment::{
    Figment,
    providers::{Env, Format, Serialized, Yaml},
};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use loractl_core::history::RUN_HISTORY_KEY;
use loractl_core::metadata::{rfc3339_utc, unix_now};
use loractl_core::{
    BackendKind, Precision, Quant, RunOutcome, RunRecord, StopSignal, TaskKind, TrainConfig,
    TrainEvent, Trainer, is_builtin_demo_base, read_history, select_trainer,
};
use sentry::integrations::tracing::{BreadcrumbLayer, ErrorLayer, SpanLayer};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;
use tracing::Level;
use tracing_subscriber::Layer;
use tracing_subscriber::prelude::*;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{
    EnvFilter,
    filter::{FilterExt, LevelFilter, filter_fn},
    fmt,
};

#[derive(Parser)]
#[command(
    name = "loractl",
    version,
    about = "Terminal-native LoRA trainer — config-driven, completion-friendly, GUI-optional."
)]
pub struct Cli {
    /// Increase verbosity of loractl's own logs: `-v` info, `-vv` debug,
    /// `-vvv` trace. Without it only warnings and errors are printed.
    /// Third-party crates stay at warn — use `RUST_LOG` for those (e.g.
    /// `RUST_LOG=wgpu_core=debug,warn`); a non-empty `RUST_LOG` overrides
    /// this flag entirely.
    #[arg(short, long, action = ArgAction::Count, global = true, conflicts_with = "quiet")]
    verbose: u8,

    /// Print errors only — suppress the warnings shown by default. Mutually
    /// exclusive with `-v`; `RUST_LOG` still overrides it.
    #[arg(short, long, global = true)]
    quiet: bool,

    #[command(subcommand)]
    command: Command,
}

impl Cli {
    /// The log filter this invocation asks for, resolving `RUST_LOG` over the
    /// `-v`/`-q` flags. Reading the environment is confined here so the
    /// precedence itself stays a pure, tested function ([`resolve_verbosity`]).
    pub fn verbosity(&self) -> Verbosity {
        resolve_verbosity(
            self.verbose,
            self.quiet,
            std::env::var("RUST_LOG").ok().as_deref(),
        )
    }
}

/// The resolved log filter for a run.
///
/// Two cases rather than one level, because `RUST_LOG` carries per-target
/// directives (`loractl_core=debug,warn`) that cannot be flattened into a
/// single [`LevelFilter`] without losing information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verbosity {
    /// `RUST_LOG` was set and non-empty; its directives are used verbatim.
    Env(String),
    /// Derived from `-v`/`-q`, or the WARN default when neither was passed.
    Level(LevelFilter),
}

/// Map the verbosity flags to a level, ignoring the environment.
///
/// The default is **WARN**, not "nothing": a run with no flags must still
/// surface the honest warnings a trainer emits as `TrainEvent::Warning`.
fn level_for(verbose: u8, quiet: bool) -> LevelFilter {
    if quiet {
        return LevelFilter::ERROR;
    }
    match verbose {
        0 => LevelFilter::WARN,
        1 => LevelFilter::INFO,
        2 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    }
}

/// The env-filter directives a flag-derived `level` expands to.
///
/// **Scoped to loractl's own target on purpose.** A bare level is a *global*
/// default directive, and `tracing-subscriber`'s default `tracing-log` feature
/// bridges every `log::debug!`/`log::trace!` from wgpu, naga, cubecl, hyper and
/// friends into it — measured on a `--features wgpu` build, `-vv` over a
/// two-step run is tens of thousands of lines of naga type tables with the
/// handful of loractl phase lines lost inside. Third-party crates keep a `warn`
/// floor so a genuine upstream warning still reaches the operator; `-q` drops
/// that floor too.
///
/// The target is `loractl` (the `[[bin]] name`, which is what `module_path!`
/// roots at) — `loractl_cli` would match nothing, and `loractl-core` has no
/// `tracing` dependency at all, by the render invariant.
fn flag_directives(level: LevelFilter) -> String {
    let level = level.to_string().to_lowercase();
    let baseline = if level == "error" || level == "off" {
        level.as_str()
    } else {
        "warn"
    };
    format!("{baseline},loractl={level}")
}

/// Resolve the effective filter: an explicit, non-empty `RUST_LOG` wins over
/// the flags; otherwise the flags (or the WARN default) decide.
fn resolve_verbosity(verbose: u8, quiet: bool, rust_log: Option<&str>) -> Verbosity {
    match rust_log.map(str::trim).filter(|s| !s.is_empty()) {
        Some(directives) => Verbosity::Env(directives.to_string()),
        None => Verbosity::Level(level_for(verbose, quiet)),
    }
}

#[derive(Subcommand)]
enum Command {
    /// Train a LoRA adapter from a YAML config.
    Train(TrainCmd),

    /// Inspect a dataset's caption files.
    #[command(subcommand)]
    Captions(CaptionsCommand),

    /// Run one deterministic sample forward pass from a trained adapter.
    Sample(SampleCmd),

    /// Print a `.safetensors` file's embedded metadata — trigger words, base
    /// model, and the training record. Reads only the header, so it is
    /// instant even on a multi-gigabyte checkpoint.
    Inspect(InspectCmd),

    /// Scaffold a starter training config from a template (to stdout, or a file
    /// with `-o`). Presets: `synthetic` (default), `wgpu`, `flow`, `krea2`,
    /// `krea2-comfyui` (scattered ComfyUI file paths).
    Init(InitCmd),

    /// Manage a dataset's `.loractl-cache/` of encoded images and captions.
    #[command(subcommand)]
    Cache(CacheCommand),

    /// Print shell completions to stdout (e.g. `loractl completions zsh`).
    Completions {
        /// Shell to generate completions for.
        shell: Shell,
    },
}

#[derive(Subcommand)]
enum CacheCommand {
    /// Delete cache entries that no current image or caption uses: leftovers
    /// from edited or removed files, and from loractl versions that did not
    /// key the cache by content. Do not run it while a training run is using
    /// the dataset.
    Prune {
        /// The dataset folder (`dataset.path`), not the cache folder itself.
        dataset: PathBuf,

        /// List what would be deleted without deleting it.
        #[arg(long)]
        dry_run: bool,
    },
}

/// A starter config template selectable by `loractl init --preset`. Each maps
/// to one of the canonical `config/examples/*.yaml` files, embedded verbatim at
/// build time via `include_str!` — so `init` *serves* the same files the docs
/// and tests reference rather than carrying a second, driftable copy of them.
///
/// This is a CLI-side packaging concern (which example to emit), not a config
/// *value*, so — unlike `BackendKind`/`TaskKind`/`Precision` — it lives here and
/// does not belong in core.
#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    /// Offline synthetic LoRA-MLP demo (CPU/ndarray). No dataset or GPU needed.
    Synthetic,
    /// The synthetic demo on the wgpu GPU backend (Metal on macOS). Build with
    /// `--features wgpu`.
    Wgpu,
    /// Rectified-flow (flow-matching) synthetic latent toy (M8).
    Flow,
    /// A real Krea 2 image-diffusion LoRA run through the DiffusionTrainer
    /// (M14). Edit the placeholder `model.base`/`dataset.path` before running.
    Krea2,
    /// A real Krea 2 run pointing at a ComfyUI install's scattered files
    /// (`model.{denoiser,text_encoder,vae}` overrides) — no restructuring,
    /// no duplicate files, no symlinks. Edit the placeholder paths first.
    Krea2Comfyui,
}

impl Preset {
    /// The embedded template body for this preset.
    fn template(self) -> &'static str {
        match self {
            Preset::Synthetic => include_str!("../../../config/examples/lora.yaml"),
            Preset::Wgpu => include_str!("../../../config/examples/lora-wgpu.yaml"),
            Preset::Flow => include_str!("../../../config/examples/flow.yaml"),
            Preset::Krea2 => include_str!("../../../config/examples/krea2-lora.yaml"),
            Preset::Krea2Comfyui => {
                include_str!("../../../config/examples/krea2-comfyui.yaml")
            }
        }
    }

    /// The name clap parses/prints for this preset (e.g. `krea2`), for status
    /// messages. Kept in step with the `ValueEnum` derive's default kebab-casing.
    fn name(self) -> &'static str {
        match self {
            Preset::Synthetic => "synthetic",
            Preset::Wgpu => "wgpu",
            Preset::Flow => "flow",
            Preset::Krea2 => "krea2",
            Preset::Krea2Comfyui => "krea2-comfyui",
        }
    }
}

#[derive(Args)]
struct InitCmd {
    /// Which starter template to emit.
    #[arg(long, value_enum, default_value_t = Preset::Synthetic)]
    preset: Preset,

    /// Write the config to this file instead of stdout. Refuses to overwrite an
    /// existing file unless `--force`.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Overwrite the `--output` file if it already exists.
    #[arg(long)]
    force: bool,
}

/// Parse a `--backend` value through core's [`BackendKind`] `FromStr`, keeping
/// the backend vocabulary defined once in `loractl-core` (a `clap::ValueEnum`
/// derive would have to live in core and pull `clap` in, breaking the
/// core-never-imports-clap invariant).
fn parse_backend(s: &str) -> Result<BackendKind, String> {
    s.parse()
}

/// Parse a `--task` value through core's [`TaskKind`] `FromStr` — the same
/// core-owns-the-vocabulary pattern as [`parse_backend`].
fn parse_task(s: &str) -> Result<TaskKind, String> {
    s.parse()
}

/// Parse a `--precision` value through core's [`Precision`] `FromStr` — the
/// same core-owns-the-vocabulary pattern as [`parse_backend`].
fn parse_precision(s: &str) -> Result<Precision, String> {
    s.parse()
}

/// Parse a `--quant` value through core's [`Quant`] `FromStr` — the same
/// core-owns-the-vocabulary pattern as [`parse_backend`].
fn parse_quant(s: &str) -> Result<Quant, String> {
    s.parse()
}

#[derive(Args)]
struct TrainCmd {
    /// The training config (YAML), or a folder that holds exactly one `.yaml`
    /// or `.yml` file. A config without `dataset.path` trains on the images in
    /// its own folder.
    config: PathBuf,

    /// Before training, write a caption for every image in `dataset.path` that
    /// has no caption file, as `captions draft --with PROGRAM` does. The first
    /// of `metadata.trigger_words` is put in front of any draft lacking it. If
    /// the program fails on an image, training does not start; running again
    /// retries only the images without a caption.
    #[arg(long, value_name = "PROGRAM")]
    caption_with: Option<PathBuf>,

    /// Arguments for the captioning program, after `--`.
    #[arg(last = true, value_name = "ARGS", requires = "caption_with")]
    caption_args: Vec<std::ffi::OsString>,

    /// Override the learning rate from the config.
    #[arg(long)]
    lr: Option<f64>,

    /// Override the number of steps from the config. A TOTAL, not an
    /// increment: resuming a 200-step artifact with `--steps 500` runs steps
    /// 201..=500, and re-running an already-complete config trains no steps
    /// at all. Use `--no-resume` to start over instead.
    #[arg(long)]
    steps: Option<u64>,

    /// Override the compute backend from the config: `ndarray` (default, CPU),
    /// `wgpu` (GPU — Metal on macOS), `metal` (macOS, with bf16), `cuda`, or
    /// `tch`. GPU backends require the matching build feature (e.g.
    /// `--features wgpu`), else the run bails.
    #[arg(long, value_parser = parse_backend)]
    backend: Option<BackendKind>,

    /// Override the compute device index (GPU ordinal; ignored by ndarray).
    #[arg(long)]
    device: Option<usize>,

    /// Override the training task from the config: `classification` (default,
    /// the synthetic/MNIST demo) or `flow-matching` (the M8 rectified-flow
    /// synthetic toy).
    #[arg(long, value_parser = parse_task)]
    task: Option<TaskKind>,

    /// Override the float precision from the config: `f32` (default), or `f16`
    /// (wgpu only) or `bf16` (metal only) to halve resident weight memory (M13).
    #[arg(long, value_parser = parse_precision)]
    precision: Option<Precision>,

    /// Override frozen-base quantization from the config: `none` (default),
    /// `int8` (the diffusion trainer's MMDiT base as per-block int8, ~1/4 f32),
    /// or `int4` (per-block int4, ~1/8 f32 — halves int8's resident base to fit
    /// a 24 GB step); ndarray or cuda + f32 only — #96.
    #[arg(long, value_parser = parse_quant)]
    quant: Option<Quant>,

    /// Override activation checkpointing from the config (M13): recompute
    /// activations during backward instead of storing them — numerically
    /// identical, less memory, slower per step. Bare `--grad-checkpointing`
    /// means true; an explicit `false` overrides a config-file `true`.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    grad_checkpointing: Option<bool>,

    /// Override `model.denoiser`: path to the denoiser file (ComfyUI
    /// scattered layout, #101). Absolute paths are used verbatim; relative
    /// paths join onto `model.base`. fp8-vs-bf16 is auto-detected from the
    /// file header.
    #[arg(long)]
    denoiser: Option<PathBuf>,

    /// Override `model.text_encoder`: path to the Qwen3-VL text-encoder
    /// file (#101). Absolute verbatim; relative joins onto `model.base`.
    #[arg(long)]
    text_encoder: Option<PathBuf>,

    /// Override `model.vae`: path to the Qwen-Image VAE file (#101).
    /// Absolute verbatim; relative joins onto `model.base`.
    #[arg(long)]
    vae: Option<PathBuf>,

    /// Override `model.tokenizer`: path to a `tokenizer.json` (#101).
    /// Absolute verbatim; relative joins onto `model.base`. Without this (and
    /// with no `base/tokenizer/tokenizer.json`), the model-invariant Qwen3-VL
    /// tokenizer is fetched once and cached; naming a missing file here is an
    /// error, never a silent fetch.
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Override `metadata.trigger_words`: the caption token(s) that activate
    /// the trained LoRA, embedded in the exported file's `__metadata__`
    /// header (`ss_trained_words` / `modelspec.trigger_phrase`). Repeatable;
    /// passing any replaces the config's whole list.
    #[arg(long = "trigger-word", value_name = "WORD")]
    trigger_words: Vec<String>,

    /// Override `metadata.embed`: write no `__metadata__` header at all.
    /// The export then carries only tensors (byte-reproducible; no
    /// timestamps, no run details).
    #[arg(long)]
    no_metadata: bool,

    /// Override `resume.from`: resume from this adapter (a previous final
    /// export or any `checkpoint-N.safetensors`) instead of whatever sits in
    /// `output.dir`. Naming a file is a statement of intent, so an explicit
    /// target is accepted even when it comes from a run that did not finish.
    /// `steps` stays a TOTAL: resuming a 200-step artifact with `--steps 500`
    /// runs steps 201..=500.
    #[arg(long, value_name = "FILE")]
    resume: Option<PathBuf>,

    /// Override `resume.auto: false`: start fresh even though `output.dir`
    /// already holds an adapter or the checkpoints of an interrupted run,
    /// instead of continuing the adapter or refusing to overwrite them.
    #[arg(long, conflicts_with = "resume")]
    no_resume: bool,

    /// Override `resume.allow_unfinished`: let the automatic path resume an
    /// artifact whose `__metadata__` says the run that wrote it did not
    /// finish. Only needed after a checkpoint has been copied over the final
    /// artifact — `--resume` does not need it.
    #[arg(long)]
    resume_unfinished: bool,
}

#[derive(Subcommand)]
enum CaptionsCommand {
    /// Report missing or empty captions, refusals and other chat replies saved
    /// as captions, captions without the trigger, files training skips, and
    /// phrases that nearly every caption shares. Changes nothing. Findings do
    /// not change the exit code; a folder with no images is an error.
    Check {
        /// The dataset folder (`dataset.path`).
        dataset: PathBuf,

        /// A trigger word or phrase each caption should contain. Repeatable;
        /// a caption passes if it contains any of them.
        #[arg(long = "trigger-word", value_name = "WORD")]
        trigger_words: Vec<String>,
    },

    /// Write a caption for every image that has no caption file, using a
    /// captioning program you supply. Existing caption files are never changed.
    ///
    /// The program runs once per image, as `PROGRAM [ARGS]... IMAGE`, and
    /// prints the caption to stdout. An image it fails on, or answers with a
    /// refusal or other chat reply, is skipped; failures are listed at the end,
    /// make the exit code non-zero, and are appended with the program's stderr
    /// to `captions-draft.log` in the dataset folder. Running again retries
    /// them.
    Draft {
        /// The dataset folder (`dataset.path`).
        dataset: PathBuf,

        /// The captioning program to run. It is run directly, not by a shell.
        #[arg(long = "with", value_name = "PROGRAM")]
        program: PathBuf,

        /// Put this trigger word or phrase in front of any caption lacking it.
        #[arg(long, value_name = "WORD")]
        trigger_word: Option<String>,

        /// Arguments for the program, after `--`.
        #[arg(last = true, value_name = "ARGS")]
        args: Vec<std::ffi::OsString>,
    },
}

#[derive(Args)]
struct InspectCmd {
    /// Path to the `.safetensors` file to read metadata from.
    file: PathBuf,

    /// Print the raw metadata map as JSON instead of the grouped, key-sorted
    /// listing (nested values such as `ss_tag_frequency` stay JSON strings).
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct SampleCmd {
    /// Path to the trained adapter (`.safetensors`).
    adapter: PathBuf,

    /// Optional text that deterministically seeds the sample's synthetic
    /// input (the same prompt always reproduces the same output). `LoraMlp`
    /// has no tokenizer, so this is not text generation — see
    /// `docs/usage.md` for the honest framing.
    #[arg(short, long)]
    prompt: Option<String>,
}

/// Target for asking whether the *console* shows a level. `tracing::enabled!`
/// is true when any layer wants the event, and the Sentry layer wants every INFO
/// one, so [`init_telemetry`] excludes this target there. The console filter's
/// `loractl` directives match it by prefix.
const CONSOLE_PROBE: &str = "loractl::console_probe";

/// Initialize GlitchTip telemetry (via the Sentry-compatible SDK) and tracing.
///
/// Returns a guard that must be held for the lifetime of the process —
/// dropping it flushes any buffered events on exit. Telemetry is a no-op when
/// `SENTRY_DSN` is unset, so this is always safe to call.
///
/// These tracing layers are installed:
/// - a `fmt` layer renders human-readable logs, gated by the [`Verbosity`] the
///   caller resolved from `-v`/`-q`/`RUST_LOG` (default: warnings and above);
/// - [`sentry_layers`] forward to GlitchTip, independent of the console filter
///   so telemetry doesn't hinge on log verbosity.
///
/// Called *after* `Cli::parse()` (the flags are an input), which is why it is
/// a separate step from [`run`] rather than something `main` can do first.
pub fn init_telemetry(verbosity: Verbosity) -> sentry::ClientInitGuard {
    // GlitchTip speaks the Sentry ingest protocol; the DSN is read from the
    // `SENTRY_DSN` environment variable. `release` tags events with the crate
    // version so issues group by build.
    // `ClientOptions` is `#[non_exhaustive]` since sentry 0.49, so a struct
    // literal (even with `..Default::default()`) no longer compiles outside the
    // crate; assign the field on a default instead.
    let mut options = sentry::ClientOptions::default();
    options.release = sentry::release_name!();
    let guard = sentry::init(options);

    let filter = match verbosity {
        Verbosity::Env(directives) => EnvFilter::new(directives),
        Verbosity::Level(level) => EnvFilter::new(flag_directives(level)),
    };

    tracing_subscriber::registry()
        .with(fmt::layer().with_target(false).with_filter(filter))
        .with(sentry_layers())
        .init();

    if guard.is_enabled() {
        tracing::debug!("GlitchTip telemetry enabled");
    } else {
        tracing::debug!("GlitchTip telemetry disabled (SENTRY_DSN unset)");
    }

    guard
}

/// What reaches GlitchTip: `ERROR` events become issues, `WARN`/`INFO` events
/// attach to the next issue as breadcrumbs, and spans give it a trace. Every
/// layer ignores [`CONSOLE_PROBE`].
fn sentry_layers<S>() -> impl Layer<S>
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
{
    let not_probe = || filter_fn(|meta| meta.target() != CONSOLE_PROBE);
    let breadcrumb = filter_fn(|meta| matches!(*meta.level(), Level::WARN | Level::INFO));
    SpanLayer::new()
        .with_filter(LevelFilter::INFO.and(not_probe()))
        .and_then(BreadcrumbLayer::new().with_filter(breadcrumb.and(not_probe())))
        .and_then(ErrorLayer::new().with_filter(LevelFilter::ERROR.and(not_probe())))
}

/// Parse arguments. Split from [`run`] so `main` can bring telemetry up with
/// the parsed verbosity flags *before* dispatching, while keeping the sentry
/// guard alive across the whole run.
pub fn parse() -> Cli {
    Cli::parse()
}

/// Dispatch a parsed command line. Called by `main`.
pub fn run(cli: Cli) -> Result<ExitCode> {
    match cli.command {
        Command::Train(cmd) => return train(cmd),
        Command::Captions(CaptionsCommand::Check {
            dataset,
            trigger_words,
        }) => captions_check(&mut std::io::stdout(), &dataset, &trigger_words),
        Command::Captions(CaptionsCommand::Draft {
            dataset,
            program,
            trigger_word,
            args,
        }) => captions_draft(
            &mut std::io::stdout(),
            &dataset,
            &program,
            &args,
            trigger_word.as_deref(),
        ),
        Command::Sample(cmd) => sample(cmd),
        Command::Inspect(cmd) => inspect(cmd),
        Command::Init(cmd) => init(cmd),
        Command::Cache(CacheCommand::Prune { dataset, dry_run }) => cache_prune(&dataset, dry_run),
        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            let name = cmd.get_name().to_string();
            clap_complete::generate(shell, &mut cmd, name, &mut std::io::stdout());
            Ok(())
        }
    }
    .map(|()| ExitCode::SUCCESS)
}

/// The file in the dataset folder that `captions draft` appends failures to.
const DRAFT_LOG: &str = "captions-draft.log";

/// Draft the missing captions in `dataset`, reporting to `out`.
fn captions_draft(
    out: &mut dyn std::io::Write,
    dataset: &Path,
    program: &Path,
    args: &[std::ffi::OsString],
    trigger_word: Option<&str>,
) -> Result<()> {
    let missing = loractl_core::captions::check_captions(dataset, &[])?.missing;
    let log_path = dataset.join(DRAFT_LOG);
    let mut attempted = 0;
    let mut failures = Vec::new();
    for image in &missing {
        let caption_path = image.with_extension("txt");
        // Two images sharing a stem share the caption the first one got.
        if caption_path.exists() {
            continue;
        }
        attempted += 1;
        let output = run_captioner(program, args, image)?;
        let caption = match caption_from(&output) {
            Ok(caption) => caption,
            Err(reason) => {
                eprintln!("no caption for {}: {reason}", image.display());
                log_draft_failure(&log_path, image, &reason, &output.stderr)?;
                failures.push(format!("\n  {}: {reason}", image.display()));
                continue;
            }
        };
        let caption = loractl_core::captions::with_trigger(&caption, trigger_word);
        // `create_new`: a caption written by hand meanwhile is not replaced.
        let mut file = std::fs::File::create_new(&caption_path)
            .with_context(|| format!("creating {}", caption_path.display()))?;
        if let Err(e) = file.write_all(format!("{caption}\n").as_bytes()) {
            // A leftover empty file would read as a finished caption.
            let _ = std::fs::remove_file(&caption_path);
            return Err(e).with_context(|| format!("writing {}", caption_path.display()));
        }
        writeln!(out, "{}: {caption}", caption_path.display())?;
    }
    if missing.is_empty() {
        writeln!(out, "every image already has a caption file")?;
    }
    writeln!(out)?;
    captions_check(
        out,
        dataset,
        &Vec::from_iter(trigger_word.map(str::to_string)),
    )?;
    if !failures.is_empty() {
        writeln!(out)?;
        anyhow::bail!(
            "the captioner failed on {} of {attempted} images; run again to retry them \
             (full output in {}):{}",
            failures.len(),
            log_path.display(),
            failures.concat()
        );
    }
    Ok(())
}

/// Run the user's captioner on one image. Its stderr is shown as it arrives
/// and also returned. An error means the program could not be run at all.
fn run_captioner(
    program: &Path,
    args: &[std::ffi::OsString],
    image: &Path,
) -> Result<std::process::Output> {
    // Absolute, so an image name can never be read as an option.
    let image = std::path::absolute(image)?;
    let context = || format!("running captioner {}", program.display());
    let mut child = std::process::Command::new(program)
        .args(args)
        .arg(&image)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(context)?;
    let mut stderr = child.stderr.take().context("captioner stderr is piped")?;
    // A thread, so neither pipe can fill up while the other is read.
    let tee = std::thread::spawn(move || {
        let mut seen = Vec::new();
        let mut chunk = [0; 4096];
        while let Ok(n @ 1..) = stderr.read(&mut chunk) {
            let _ = std::io::stderr().write_all(&chunk[..n]);
            seen.extend_from_slice(&chunk[..n]);
        }
        seen
    });
    let mut output = child.wait_with_output().with_context(context)?;
    output.stderr = tee.join().expect("the stderr reader does not panic");
    Ok(output)
}

/// The caption a captioner printed, or a one-line reason there is none.
fn caption_from(output: &std::process::Output) -> Result<String, String> {
    let problem = if !output.status.success() {
        output.status.to_string()
    } else {
        match std::str::from_utf8(&output.stdout) {
            Ok(caption) if caption.trim().is_empty() => "captioner printed nothing".to_string(),
            Ok(caption) if loractl_core::captions::is_chat_reply(caption) => {
                let reply = loractl_core::captions::with_trigger(caption, None);
                return Err(format!("captioner sent a reply, not a caption: {reply}"));
            }
            Ok(caption) => return Ok(caption.to_string()),
            Err(_) => "captioner output is not UTF-8".to_string(),
        }
    };
    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(
        match stderr.lines().rev().find(|line| !line.trim().is_empty()) {
            Some(line) => format!("{problem}: {}", line.trim()),
            None => problem,
        },
    )
}

/// Append one failure to the log, with everything the captioner wrote to
/// stderr.
fn log_draft_failure(log: &Path, image: &Path, reason: &str, stderr: &[u8]) -> Result<()> {
    let entry = format!(
        "{} {}: {reason}\n{}\n",
        unix_now().map_or("unknown time".to_string(), rfc3339_utc),
        image.display(),
        String::from_utf8_lossy(stderr)
    );
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .and_then(|mut file| file.write_all(entry.as_bytes()))
        .with_context(|| format!("writing {}", log.display()))
}

fn captions_check(
    out: &mut dyn std::io::Write,
    dataset: &Path,
    trigger_words: &[String],
) -> Result<()> {
    let report = loractl_core::captions::check_captions(dataset, trigger_words)?;
    writeln!(
        out,
        "{} images, {} captioned",
        report.images, report.captioned
    )?;
    let sections = [
        ("no caption file (trains unconditioned)", &report.missing),
        ("empty caption (trains unconditioned)", &report.empty),
        ("reply from the captioner, not a caption", &report.replies),
        ("caption without a trigger word", &report.without_trigger),
        ("image format training skips", &report.skipped),
        ("caption file with no image", &report.orphaned),
    ];
    for (title, paths) in sections {
        if !paths.is_empty() {
            writeln!(out, "\n{title}: {}", paths.len())?;
            for path in paths {
                writeln!(out, "  {}", path.display())?;
            }
        }
    }
    if !report.shared.is_empty() {
        writeln!(
            out,
            "\nin nearly every caption, so hard to separate from the subject:"
        )?;
        for (phrase, count) in &report.shared {
            writeln!(out, "  {count}/{}  {phrase}", report.captioned)?;
        }
    }
    Ok(())
}

/// Load a [`TrainConfig`], layering sources lowest-to-highest precedence:
/// the YAML file, then `LORACTL_`-prefixed environment variables. CLI flag
/// overrides are applied by the caller after extraction (they're the last
/// word).
///
/// `path` may also be a folder (see [`config_in_folder`]). Below every source
/// sits one default: `dataset.path` is the folder the config is in. It is
/// canonical because a resume compares dataset folders by name, and `.` and
/// `..` have none. A folder name that is not UTF-8 cannot be a config value, so
/// it gives no default.
///
/// Every schema struct rejects unknown keys (#246), so the env layer only
/// forwards variables addressing a [`TrainConfig::TOP_LEVEL_KEYS`] section:
/// `LORACTL_API_TOKEN` and friends share the prefix without being config.
fn load_config(path: &Path) -> Result<TrainConfig> {
    let is_folder = std::fs::metadata(path)
        .with_context(|| format!("reading config {}", path.display()))?
        .is_dir();
    let path = if is_folder {
        config_in_folder(path)?
    } else {
        path.to_path_buf()
    };
    let folder = std::path::absolute(&path)?
        .parent()
        .context("a config file is always in a folder")?
        .canonicalize()
        .with_context(|| format!("resolving the folder of {}", path.display()))?;
    let defaults = match folder.to_str() {
        Some(folder) => Figment::from(Serialized::default("dataset.path", folder)),
        None => Figment::new(),
    };
    defaults
        // Exact: `Yaml::file` would also look in every parent directory.
        .merge(Yaml::file_exact(&path))
        .merge(
            Env::prefixed("LORACTL_")
                .filter(|k| TrainConfig::is_env_key(k.as_str()))
                .split("__"),
        )
        .extract()
        .with_context(|| format!("loading config from {}", path.display()))
}

/// The one YAML file directly in `folder`. Hidden files are ignored: macOS
/// leaves a `._name.yaml` next to each file it copies to a foreign disk.
fn config_in_folder(folder: &Path) -> Result<PathBuf> {
    let mut configs = Vec::new();
    for entry in std::fs::read_dir(folder)
        .with_context(|| format!("reading config folder {}", folder.display()))?
    {
        let path = entry?.path();
        let is_yaml = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"));
        let is_hidden = path
            .file_name()
            .is_some_and(|n| n.as_encoded_bytes().starts_with(b"."));
        if is_yaml && !is_hidden && path.is_file() {
            configs.push(path);
        }
    }
    configs.sort();
    match &configs[..] {
        [config] => Ok(config.clone()),
        [] => anyhow::bail!("no .yaml or .yml config in {}", folder.display()),
        several => anyhow::bail!(
            "{} configs in {}; name the one to train:{}",
            several.len(),
            folder.display(),
            several
                .iter()
                .map(|path| format!("\n  {}", path.display()))
                .collect::<String>()
        ),
    }
}

/// Resolve the effective [`TrainConfig`] for a train command, layering every
/// source lowest-to-highest precedence: the YAML file, then `LORACTL_`
/// environment variables (both via [`load_config`]), then the CLI flag
/// overrides — which are applied here, *after* extraction, so they are the
/// last word. Extracted from [`train`] so the precedence contract is testable
/// without running a real training loop.
fn resolve_config(cmd: &TrainCmd) -> Result<TrainConfig> {
    let mut config = load_config(&cmd.config)?;
    if let Some(lr) = cmd.lr {
        config.optim.lr = lr;
    }
    if let Some(steps) = cmd.steps {
        config.steps = steps;
    }
    if let Some(backend) = cmd.backend {
        config.compute.backend = backend;
    }
    if let Some(device) = cmd.device {
        config.compute.device = device;
    }
    if let Some(task) = cmd.task {
        config.task = task;
    }
    if let Some(precision) = cmd.precision {
        config.compute.precision = precision;
    }
    if let Some(quant) = cmd.quant {
        config.compute.quant = quant;
    }
    if let Some(grad_checkpointing) = cmd.grad_checkpointing {
        config.compute.grad_checkpointing = grad_checkpointing;
    }
    // The #101 per-component path overrides: the flags mirror the
    // `model.denoiser`/`text_encoder`/`vae`/`tokenizer` keys (relative paths
    // join onto `model.base` at load, same as the YAML/env layers).
    if let Some(denoiser) = &cmd.denoiser {
        config.model.denoiser = Some(denoiser.clone());
    }
    if let Some(text_encoder) = &cmd.text_encoder {
        config.model.text_encoder = Some(text_encoder.clone());
    }
    if let Some(vae) = &cmd.vae {
        config.model.vae = Some(vae.clone());
    }
    if let Some(tokenizer) = &cmd.tokenizer {
        config.model.tokenizer = Some(tokenizer.clone());
    }
    // Metadata overrides (#154). An empty `--trigger-word` list means "not
    // passed", so the config's list stands — the same partial-override
    // semantics as every flag above.
    if !cmd.trigger_words.is_empty() {
        config.metadata.trigger_words = cmd.trigger_words.clone();
    }
    if cmd.no_metadata {
        config.metadata.embed = false;
    }
    // Resume overrides (#180). `--resume` names a source and, being explicit,
    // does not consult `resume.auto`; `--no-resume` is the way to force a
    // fresh run into a directory that already holds an adapter.
    if let Some(from) = &cmd.resume {
        config.resume.from = Some(from.clone());
    }
    if cmd.no_resume {
        config.resume.auto = false;
        config.resume.from = None;
    }
    if cmd.resume_unfinished {
        config.resume.allow_unfinished = true;
    }
    Ok(config)
}

/// The metadata vocabularies `inspect` groups by, in reading order: what the
/// file is, how it was trained, then its identity hashes.
///
/// The prefixes are mutually exclusive (`sshs_model_hash` does not start with
/// `ss_` — the third byte is `h`, not `_`), so a key lands in at most one
/// group. The "other" bucket is `!any(starts_with)` over this same list, so a
/// fourth vocabulary is one edit here rather than two.
const GROUPS: [(&str, &str); 3] = [
    ("modelspec", "modelspec."),
    ("training (kohya ss_*)", "ss_"),
    ("hashes", "sshs_"),
];

/// Render a `.safetensors` file's `__metadata__` header.
///
/// Core reads it ([`loractl_core::read_metadata`] — header bytes only, no
/// tensors); this function only decides how it looks, which is the
/// core-emits/CLI-renders split the workspace is built around.
fn cache_prune(dataset: &Path, dry_run: bool) -> Result<()> {
    let stale = loractl_core::dataset::stale_cache_files(dataset)?;
    let mut bytes = 0u64;
    for path in &stale {
        bytes += std::fs::metadata(path)
            .with_context(|| format!("reading {}", path.display()))?
            .len();
        if !dry_run {
            std::fs::remove_file(path).with_context(|| format!("deleting {}", path.display()))?;
        }
        println!("{}", path.display());
    }
    println!(
        "{} {} stale cache file(s), {:.1} MiB",
        if dry_run { "would delete" } else { "deleted" },
        stale.len(),
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn inspect(cmd: InspectCmd) -> Result<()> {
    let meta = loractl_core::read_metadata(&cmd.file)
        .with_context(|| format!("reading metadata from {}", cmd.file.display()))?;

    if cmd.json {
        println!(
            "{}",
            serde_json::to_string_pretty(meta.as_map()).context("rendering metadata as JSON")?
        );
        return Ok(());
    }

    if meta.is_empty() {
        println!(
            "{}: no __metadata__ header (diffusers scripts and minimal trainers write none)",
            cmd.file.display()
        );
        return Ok(());
    }

    println!("{}  ({} keys)", cmd.file.display(), meta.len());
    let history = read_history(&meta);
    // Grouped by vocabulary, in the order a reader cares about: what it is,
    // then how it was trained, then the file's identity hashes. Anything with
    // an unknown prefix still prints, under "other" — never silently dropped.
    for (label, prefix) in GROUPS {
        let group = meta.with_prefix(prefix);
        if group.is_empty() {
            continue;
        }
        println!("\n{label}:");
        for (key, value) in group.iter() {
            // Shown as its own section below.
            if key == RUN_HISTORY_KEY && history.is_some() {
                continue;
            }
            println!("  {key} = {}", pretty_value(value));
        }
    }
    if let Some(history) = &history {
        println!("\nrun history:");
        for run in history {
            println!("  {}", describe_run(run));
        }
    }
    let others: Vec<(&str, &str)> = meta
        .iter()
        .filter(|(k, _)| !GROUPS.iter().any(|(_, prefix)| k.starts_with(prefix)))
        .collect();
    if !others.is_empty() {
        println!("\nother:");
        for (key, value) in others {
            println!("  {key} = {}", pretty_value(value));
        }
    }
    Ok(())
}

/// One line of `inspect`'s run history. A field the header lacks is left out.
fn describe_run(run: &RunRecord) -> String {
    let steps = match (run.first_step, run.last_step) {
        (Some(first), Some(last)) if first == last => format!("step {first}"),
        (Some(first), Some(last)) => format!("steps {first}-{last}"),
        _ => "an unknown number of steps".to_string(),
    };
    if run.unrecorded {
        return format!("{steps}: not recorded");
    }
    let facts: Vec<String> = [
        run.started_at
            .map(|at| format!("started {}", rfc3339_utc(at))),
        run.images.map(|n| format!("{n} image(s)")),
        run.dataset_hash.as_ref().map(|h| format!("dataset {h}")),
        run.learning_rate.map(|lr| format!("lr {lr}")),
        run.resumed_from
            .as_ref()
            .map(|file| format!("resumed from {file}")),
    ]
    .into_iter()
    .flatten()
    .collect();
    format!("{steps}: {}", facts.join(", "))
}

/// Values such as `ss_tag_frequency` are JSON *inside* a string; re-render
/// those compactly-parsed rather than as an escape-laden blob, and leave
/// everything else verbatim.
fn pretty_value(value: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(value) {
        Ok(v) if v.is_object() || v.is_array() => {
            serde_json::to_string(&v).unwrap_or_else(|_| value.to_string())
        }
        _ => value.to_string(),
    }
}

/// Render a phase's optional counters as a trailing ` 12/40 (30%)`, or the
/// empty string when the phase is uncountable.
fn phase_progress(done: Option<u64>, total: Option<u64>) -> String {
    match (done, total) {
        (Some(done), Some(total)) if total > 0 => {
            format!(" {done}/{total} ({}%)", done.saturating_mul(100) / total)
        }
        (Some(done), Some(total)) => format!(" {done}/{total}"),
        (Some(done), None) => format!(" {done}"),
        _ => String::new(),
    }
}

/// Decides which `Phase` updates earn a durable scrollback line at `-v`.
///
/// Core throttles a countable phase to ~100 reports, which is right for a
/// live bar but far too many log lines — quantizing 261 sites would bury the
/// terminal. So: a new phase always logs, a countable phase logs once per
/// completed decile (≤ 11 lines), and an uncountable phase logs whenever its
/// detail changes. At `-vv` (DEBUG) the throttle is bypassed by the caller's
/// `tracing::enabled!` check, so nothing is lost when it is actually wanted.
#[derive(Default)]
struct PhaseLog {
    /// Whether any phase has been logged yet (distinguishes "no phase" from
    /// a phase whose name happens to be empty).
    started: bool,
    /// Name of the last *logged* phase.
    name: String,
    /// Detail of the last *logged* update.
    detail: String,
    /// Decile (0..=10) of the last *logged* update, when countable.
    decile: Option<u64>,
}

impl PhaseLog {
    /// Returns `true` when this update deserves a log line, recording it as
    /// the new baseline. Skipped updates leave the baseline untouched, so the
    /// decile gate measures distance from the last line actually written.
    fn should_log(
        &mut self,
        name: &str,
        detail: &str,
        done: Option<u64>,
        total: Option<u64>,
    ) -> bool {
        // Everything is worth a line at DEBUG and above; the throttle exists
        // only to keep the default `-v` (INFO) ladder readable.
        let verbose = tracing::enabled!(target: CONSOLE_PROBE, tracing::Level::DEBUG);
        let decile = match (done, total) {
            (Some(done), Some(total)) if total > 0 => {
                Some((done.saturating_mul(10) / total).min(10))
            }
            _ => None,
        };
        let log = if verbose || !self.started || self.name != name {
            true
        } else if let Some(decile) = decile {
            Some(decile) != self.decile || done == total
        } else {
            self.detail != detail
        };
        if log {
            self.started = true;
            self.name = name.to_string();
            self.detail = detail.to_string();
            self.decile = decile;
        }
        log
    }
}

/// Where a throttled `Phase` line goes.
#[derive(Debug, PartialEq, Eq)]
enum PhaseSink {
    /// Through `tracing` at INFO, suspending the bar around the write.
    Log,
    /// Printed directly (the same stream the `fmt` layer renders to): there is
    /// no bar drawing this progress and the log level would otherwise swallow
    /// it.
    Print,
    /// The operator asked for silence (`-q`).
    Drop,
}

/// Route a phase line.
///
/// indicatif draws **nothing** when its draw target — **stderr**, where the
/// tracing fmt layer also writes — is not a terminal, which is exactly the
/// documented long-run route (a dispatched `gpu.yml`, `nohup … > train.log
/// 2>&1`). Note this keys on *stderr*: redirecting only stdout
/// (`… > train.log`) leaves stderr a TTY, so the bar still draws and carries
/// the progress itself. There the bar's animated spinner and
/// message carry no information at all, so a log that stays empty for tens of
/// minutes is the same "looks hung" failure the steady tick fixed for TTYs.
/// With no bar to carry it, the line is written regardless of `-v` — but `-q`
/// asked for silence and still gets it.
fn phase_sink(bar_hidden: bool, info_enabled: bool, warn_enabled: bool) -> PhaseSink {
    if info_enabled {
        PhaseSink::Log
    } else if bar_hidden && warn_enabled {
        PhaseSink::Print
    } else {
        PhaseSink::Drop
    }
}

/// The run's progress bar, drawn to `target`.
///
/// Split out of [`train`] so the two lines that carry the "it isn't hung"
/// signal — the steady tick and the initial message — are reachable from a
/// test against a capturing draw target. `train()` itself runs only in tests
/// that spawn the binary, where the bar is hidden because stderr is not a
/// terminal.
fn build_progress_bar(steps: u64, target: ProgressDrawTarget) -> ProgressBar {
    let bar = ProgressBar::with_draw_target(Some(steps.max(1)), target);
    bar.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} {msg}",
        )
        .expect("valid progress template")
        .progress_chars("=>-"),
    );
    // Redraw on a timer, not only when an event arrives. Setup (a one-time
    // dataset encode, a 13 GB checkpoint load) can run for tens of minutes
    // before the first `Step`; without a steady tick the spinner and
    // `{elapsed_precise}` sit frozen at `00:00:00` and the run looks hung.
    // `suspend` pauses the ticker while a log line is written, so this does
    // not fight the `bar.suspend(...)` calls below.
    bar.set_message("starting…");
    bar.enable_steady_tick(Duration::from_millis(100));
    bar
}

/// Render one `TrainEvent` onto the bar. The whole of the CLI's half of the
/// event contract lives here so it can be driven directly by a test.
fn render_event(bar: &ProgressBar, phase_log: &mut PhaseLog, event: TrainEvent) {
    match event {
        TrainEvent::Started { total_steps } => bar.set_length(total_steps),
        TrainEvent::Phase {
            name,
            detail,
            counters,
        } => {
            let (done, total) = match counters {
                Some(c) => (Some(c.done), Some(c.total)),
                None => (None, None),
            };
            // Setup progress goes in the *message*, never the bar's
            // position/length — those belong to the step count (`Started`
            // sized the bar to `config.steps`) and re-purposing them would
            // corrupt step accounting for the rest of the run. The animated
            // spinner and elapsed timer carry liveness; the message carries
            // where we are.
            let message = format!("{name}: {detail}{}", phase_progress(done, total));
            bar.set_message(message.clone());
            if phase_log.should_log(name.as_str(), &detail, done, total) {
                match phase_sink(
                    bar.is_hidden(),
                    tracing::enabled!(target: CONSOLE_PROBE, tracing::Level::INFO),
                    tracing::enabled!(target: CONSOLE_PROBE, tracing::Level::WARN),
                ) {
                    PhaseSink::Log => bar.suspend(|| tracing::info!("{message}")),
                    // stderr, NOT stdout: the bar and the tracing fmt layer both
                    // write to stderr, so a `println!` here would make progress
                    // swap streams depending on `-v` — and would pollute the
                    // stdout that `adapter: <path>` reserves for the one
                    // machine-readable line this command emits.
                    PhaseSink::Print => eprintln!("{message}"),
                    PhaseSink::Drop => {}
                }
            }
        }
        TrainEvent::Step { step, loss, lr } => {
            bar.set_position(step);
            bar.set_message(format!("loss {loss:.4}  lr {lr:.2e}"));
        }
        TrainEvent::Checkpoint { step, path } => {
            bar.suspend(|| tracing::info!(step, path = %path.display(), "checkpoint"));
        }
        TrainEvent::Sample { step, path } => {
            bar.suspend(|| tracing::info!(step, path = %path.display(), "sample"));
        }
        TrainEvent::Warning { message } => {
            bar.suspend(|| tracing::warn!("{message}"));
        }
        TrainEvent::Stopped { step, .. } => {
            bar.abandon_with_message(format!("stopped after step {step}"));
        }
        TrainEvent::Finished { adapter_path } => {
            bar.finish_with_message(format!("done → {}", adapter_path.display()));
        }
    }
}

/// The conventional exit code of a process ended by SIGINT (128 + 2).
const INTERRUPTED: u8 = 130;

fn train(cmd: TrainCmd) -> Result<ExitCode> {
    let config = resolve_config(&cmd)?;
    // The trainer factory — the constructor seam the load-bearing invariant
    // protects. Routing on `model.base` lives in core (`select_trainer`) so
    // the CLI and the API cannot drift apart.
    let mut trainer = select_trainer(&config);

    if let Some(program) = &cmd.caption_with {
        // Captioning can take long or cost money, so refuse invalid config
        // values first. A missing model or a resume conflict still shows later.
        trainer.validate(&config)?;
        // stderr: stdout is reserved for `adapter: <path>`.
        captions_draft(
            &mut std::io::stderr(),
            &config.dataset.path,
            program,
            &cmd.caption_args,
            config.metadata.trigger_words.first().map(String::as_str),
        )
        .context("captioning failed, so training was not started")?;
    }

    std::fs::create_dir_all(&config.output.dir)
        .with_context(|| format!("creating output dir {}", config.output.dir.display()))?;

    let bar = build_progress_bar(config.steps, ProgressDrawTarget::stderr());
    let stop = StopSignal::new();
    stop_on_ctrl_c(stop.clone(), bar.clone())?;

    match run_with(trainer.as_mut(), &config, &stop, &bar)? {
        RunOutcome::Finished(adapter) => {
            println!("adapter: {}", adapter.display());
            Ok(ExitCode::SUCCESS)
        }
        RunOutcome::Stopped { step, checkpoint } => {
            // stderr: stdout is reserved for `adapter: <path>`.
            eprintln!(
                "{}",
                stopped_message(
                    step,
                    checkpoint.as_deref(),
                    !is_builtin_demo_base(&config.model.base)
                )
            );
            Ok(ExitCode::from(INTERRUPTED))
        }
    }
}

/// The first Ctrl-C asks the run to stop after its current step; the second
/// ends the process at once.
fn stop_on_ctrl_c(stop: StopSignal, bar: ProgressBar) -> Result<()> {
    ctrlc::set_handler(move || {
        if !stop.request() {
            std::process::exit(INTERRUPTED.into());
        }
        bar.suspend(|| {
            eprintln!("stopping after the current step; press Ctrl-C again to quit without saving")
        });
    })
    .context("installing the Ctrl-C handler")
}

/// What a stopped run leaves behind and, when its trainer can resume, how to
/// continue it.
fn stopped_message(step: u64, checkpoint: Option<&Path>, resumable: bool) -> String {
    let Some(path) = checkpoint else {
        return "stopped before the weights changed; nothing was saved".into();
    };
    let path = path.display();
    let saved = format!("stopped after step {step}; saved {path}");
    if resumable {
        format!("{saved}\nTo continue, run the same command with `--resume {path}`.")
    } else {
        saved
    }
}

/// Run `trainer` and render its events. Split from [`train`] so a test can
/// drive the renderers with a trainer `select_trainer` never returns.
fn run_with(
    trainer: &mut dyn Trainer,
    config: &TrainConfig,
    stop: &StopSignal,
    bar: &ProgressBar,
) -> Result<RunOutcome> {
    // Scrollback throttle for `Phase`, kept across the whole run — see
    // `PhaseLog`. Only the transient bar message is updated per event.
    let mut phase_log = PhaseLog::default();

    // Opt-in (`--features plot`, #215): a second renderer over the same event
    // stream that accumulates (step, loss, lr) and, once the run has finished,
    // writes `<adapter stem>.curve.png` beside the adapter. Its failures are
    // logged and swallowed — the adapter already exists by then.
    #[cfg(feature = "plot")]
    let mut curve = crate::plot::CurveRecorder::new(config);

    let result = trainer.run(config, stop, &mut |event| {
        // Observe before `render_event` consumes the event.
        #[cfg(feature = "plot")]
        curve.observe(&event);
        render_event(bar, &mut phase_log, event);
    });

    // After the trainer returns, not from the callback: the progress bar has
    // finished, so the recorder's `tracing` lines cannot tear a live bar. Also
    // on a failed or stopped run, which has no curve but may have step-log problems.
    #[cfg(feature = "plot")]
    curve.finish();

    result
}

fn sample(cmd: SampleCmd) -> Result<()> {
    // Inference-only and small, so always the CPU device, without autodiff.
    let device = loractl_core::cpu_device();

    let seed = loractl_core::sample::seed_from_prompt(cmd.prompt.as_deref());
    // One core-side call loads AND samples — `sample_adapter` reads the
    // sidecar's task and refuses flow-matching adapters (a velocity net has
    // no classes), so this renderer inherits the fail-fast check instead of
    // having to remember it.
    let output = loractl_core::sample::sample_adapter(&cmd.adapter, seed, &device)
        .with_context(|| format!("sampling from adapter {}", cmd.adapter.display()))?;

    println!(
        "note: LoraMlp is a synthetic classifier with no tokenizer — `--prompt` \
         deterministically seeds this sample's synthetic input rather than generating \
         text; real language-model sampling is future work beyond M4/M5 \
         (see docs/adrs/0002-adapter-format-and-sample-semantics.md)."
    );
    println!("predicted class: {}", output.predicted_class);

    // `total_cmp` (never `partial_cmp(...).unwrap()`) so this can't panic even
    // if a future change to `run_sample`'s validation is loosened — see
    // `loractl_core::sample::run_sample` for the primary NaN/Inf guard.
    let mut ranked: Vec<(usize, f32)> = output.logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("top logits:");
    for (class, logit) in ranked.iter().take(2) {
        println!("  class {class}: {logit:.4}");
    }

    Ok(())
}

/// Emit a starter config from the selected [`Preset`] — to stdout by default,
/// or to `--output` (creating parent dirs, refusing to clobber without
/// `--force`). Non-destructive by default and pipeable
/// (`loractl init --preset krea2 > config/my.yaml`); the template is the
/// canonical example file, embedded at build time, so `init` cannot drift from
/// the documented examples.
fn init(cmd: InitCmd) -> Result<()> {
    let template = cmd.preset.template();
    match &cmd.output {
        None => {
            print!("{template}");
            Ok(())
        }
        Some(path) => {
            if path.exists() && !cmd.force {
                anyhow::bail!(
                    "{} already exists; pass --force to overwrite, or -o a different path",
                    path.display()
                );
            }
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating parent dir {}", parent.display()))?;
            }
            std::fs::write(path, template)
                .with_context(|| format!("writing config to {}", path.display()))?;
            // Status to stderr so a piped stdout stays clean even with -o.
            eprintln!("wrote {} config to {}", cmd.preset.name(), path.display());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    //! Config-layering precedence (issue #47): YAML file < `LORACTL_` env <
    //! CLI flags. Nothing tested this before, so a swapped merge order in
    //! `load_config` or applying flags before extraction would silently break
    //! user overrides. `figment::Jail` isolates env vars and cwd per test.

    // `figment::Jail::expect_with`'s closure returns `Result<(), figment::Error>`;
    // `figment::Error` is large, so `?` here trips `clippy::result_large_err`.
    // It's a fixed part of the Jail test API, not our code to shrink.
    #![allow(clippy::result_large_err)]

    use super::*;
    use figment::Jail;
    use loractl_core::{BucketMode, PhaseCounters, PhaseName};

    /// A minimal-but-complete config YAML: `model`, `lora`, and `dataset` are
    /// the required keys (no serde default on `TrainConfig`), so all three must
    /// be present for extraction to succeed; `lora: {}` takes LoraConfig's own
    /// defaults, mirroring the API tests' `"lora": {}`.
    const YAML: &str = "steps: 10\n\
         model:\n  base: synthetic\n\
         dataset:\n  path: unused\n\
         lora: {}\n\
         optim:\n  lr: 0.0001\n";

    fn cmd_for(config: &str) -> TrainCmd {
        TrainCmd {
            config: config.into(),
            caption_with: None,
            caption_args: Vec::new(),
            lr: None,
            steps: None,
            backend: None,
            device: None,
            task: None,
            precision: None,
            quant: None,
            grad_checkpointing: None,
            denoiser: None,
            text_encoder: None,
            vae: None,
            tokenizer: None,
            trigger_words: Vec::new(),
            no_metadata: false,
            resume: None,
            no_resume: false,
            resume_unfinished: false,
        }
    }

    /// A layer that stops forwarding fails silently: the run still works and
    /// the error tracker just stays empty.
    #[test]
    fn errors_reach_the_tracker_with_earlier_warnings_attached() {
        let events = sentry::test::with_captured_events(|| {
            let subscriber = tracing_subscriber::registry().with(sentry_layers());
            tracing::subscriber::with_default(subscriber, || {
                tracing::debug!("too quiet");
                tracing::info!("loading");
                tracing::warn!("nearly full");
                tracing::error!("out of memory");
                tracing::info!("afterwards");
            });
        });

        let [event] = &events[..] else {
            panic!("one issue, from the error alone: {events:?}");
        };
        assert_eq!(event.level, sentry::Level::Error);
        assert_eq!(event.message.as_deref(), Some("out of memory"));
        let trail: Vec<_> = event
            .breadcrumbs
            .iter()
            .map(|b| (b.level, b.message.as_deref()))
            .collect();
        assert_eq!(
            trail,
            [
                (sentry::Level::Info, Some("loading")),
                (sentry::Level::Warning, Some("nearly full")),
            ]
        );
    }

    #[test]
    fn file_value_is_used_when_no_env_or_flag() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.optim.lr, 0.0001);
            assert_eq!(config.steps, 10);
            Ok(())
        });
    }

    /// [`YAML`] without its `dataset` section.
    const YAML_IN_DATASET: &str = "model:\n  base: synthetic\nlora: {}\n";

    #[test]
    fn a_folder_resolves_to_its_one_yaml_and_is_the_dataset() {
        Jail::expect_with(|jail| {
            let images = jail.create_dir("images")?.canonicalize().unwrap();
            jail.create_dir("images/sub")?;
            jail.create_dir("images/folder.yaml")?;
            jail.create_file("images/run.YML", &format!("steps: 7\n{YAML_IN_DATASET}"))?;
            jail.create_file("images/._run.yml", "not a config")?;
            jail.create_file("images/a.txt", "a caption")?;

            for given in ["images", "images/", "images/run.YML"] {
                let config = resolve_config(&cmd_for(given)).expect(given);
                assert_eq!(config.steps, 7, "{given}");
                assert_eq!(config.dataset.path, images, "{given}");
            }

            // The default must not stay `.` or `..`, which have no name.
            for (cwd, given) in [("images", "."), ("images", "run.YML"), ("images/sub", "..")] {
                jail.change_dir(images.join("..").join(cwd))?;
                let config = resolve_config(&cmd_for(given)).expect(given);
                assert_eq!(config.dataset.path, images, "{given}");
            }
            // Still in `images/sub`: a config in a parent directory is not picked up.
            assert!(resolve_config(&cmd_for("run.YML")).is_err());
            Ok(())
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_folder_name_that_is_not_utf8_only_loses_the_default() {
        use std::os::unix::ffi::OsStrExt;
        Jail::expect_with(|jail| {
            let folder = jail
                .directory()
                .join(std::ffi::OsStr::from_bytes(b"caf\xe9"));
            std::fs::create_dir(&folder).unwrap();
            let mut cmd = cmd_for("");
            cmd.config = folder.join("run.yaml");
            std::fs::write(&cmd.config, YAML).unwrap();
            assert_eq!(resolve_config(&cmd).expect("resolve").steps, 10);
            std::fs::write(&cmd.config, YAML_IN_DATASET).unwrap();
            assert!(resolve_config(&cmd).is_err());
            Ok(())
        });
    }

    #[test]
    fn the_config_folder_is_the_lowest_layer_for_dataset_path() {
        Jail::expect_with(|jail| {
            jail.create_dir("images")?;
            jail.create_file(
                "images/run.yaml",
                &format!("{YAML_IN_DATASET}dataset:\n  resolution: 256\n"),
            )?;
            let images = jail.directory().join("images").canonicalize().unwrap();
            let config = resolve_config(&cmd_for("images")).expect("resolve");
            assert_eq!(config.dataset.path, images);
            assert_eq!(config.dataset.resolution, 256, "the section still merges");

            jail.create_file("images/run.yaml", YAML)?;
            let config = resolve_config(&cmd_for("images")).expect("resolve");
            assert_eq!(config.dataset.path, Path::new("unused"), "the file wins");

            jail.set_env("LORACTL_DATASET__PATH", "from-env");
            let config = resolve_config(&cmd_for("images")).expect("resolve");
            assert_eq!(config.dataset.path, Path::new("from-env"), "env wins");
            Ok(())
        });
    }

    #[test]
    fn a_folder_with_no_or_several_configs_is_an_error_naming_them() {
        Jail::expect_with(|jail| {
            jail.create_dir("images")?;
            let error = |path| format!("{:#}", resolve_config(&cmd_for(path)).unwrap_err());
            assert!(error("images").contains("no .yaml or .yml config in images"));
            assert!(error("absent").contains("reading config absent"));

            jail.create_file("images/a.yaml", YAML)?;
            jail.create_file("images/b.yml", YAML)?;
            let several = error("images");
            for part in ["2 configs in images", "a.yaml", "b.yml"] {
                assert!(several.contains(part), "{several}");
            }
            Ok(())
        });
    }

    #[test]
    fn captioner_arguments_need_a_captioner() {
        let parse =
            |args: &[&str]| Cli::try_parse_from([&["loractl", "train", "."], args].concat());
        assert!(parse(&["--caption-with", "x", "--", "--style", "y"]).is_ok());
        assert!(parse(&["--", "--style", "y"]).is_err());
    }

    #[test]
    fn env_beats_file_and_nested_keys_split_on_double_underscore() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env("LORACTL_OPTIM__LR", "0.0002");
            jail.set_env("LORACTL_OUTPUT__DIR", "/tmp/from-env");

            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.optim.lr, 0.0002, "env must beat the file value");
            assert_eq!(config.steps, 10, "unset keys keep the file value");
            assert_eq!(
                config.output.dir,
                std::path::PathBuf::from("/tmp/from-env"),
                "`__` must split into the nested output.dir key"
            );
            Ok(())
        });
    }

    #[test]
    fn optim_schedule_defaults_to_constant_when_the_block_is_absent() {
        // #212: existing configs (no `schedule:`) must keep the bare `optim.lr`.
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(
                config.optim.schedule,
                loractl_core::ScheduleConfig::default()
            );
            assert_eq!(config.optim.lr_at(7, 10), 0.0001);
            Ok(())
        });
    }

    #[test]
    fn optim_schedule_layers_file_then_env_and_the_lr_flag_stays_the_peak() {
        // #212: `LORACTL_OPTIM__SCHEDULE__*` splits on `__` like every nested
        // key; env beats the file per field (untouched fields survive); and
        // `--lr` replaces the PEAK, leaving the schedule shape alone.
        use loractl_core::ScheduleKind;
        Jail::expect_with(|jail| {
            jail.create_file(
                "config.yaml",
                &format!(
                    "{YAML}  schedule:\n    kind: cosine\n    warmup_steps: 3\n    min_lr: 0.00001\n"
                ),
            )?;
            let from_file = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            let s = &from_file.optim.schedule;
            assert_eq!(s.kind, ScheduleKind::Cosine);
            assert_eq!((s.warmup_steps, s.min_lr), (3, 0.00001));

            jail.set_env("LORACTL_OPTIM__SCHEDULE__KIND", "linear");
            jail.set_env("LORACTL_OPTIM__SCHEDULE__WARMUP_STEPS", "5");
            jail.set_env("LORACTL_OPTIM__SCHEDULE__GAMMA", "0.5");
            let from_env = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            let s = &from_env.optim.schedule;
            assert_eq!(s.kind, ScheduleKind::Linear, "env beats the file");
            assert_eq!(s.warmup_steps, 5, "an env integer reaches a u64 field");
            assert_eq!(s.min_lr, 0.00001, "untouched fields keep the file value");
            assert_eq!(s.gamma, Some(0.5), "env can set an absent Option field");

            let mut cmd = cmd_for("config.yaml");
            cmd.lr = Some(0.001);
            let flagged = resolve_config(&cmd).expect("resolve");
            assert_eq!(flagged.optim.lr, 0.001);
            assert_eq!(flagged.optim.schedule, from_env.optim.schedule);
            assert_eq!(
                flagged.optim.lr_at(6, 10),
                0.001,
                "--lr is the peak: step W + 1 runs exactly at it"
            );
            Ok(())
        });
    }

    #[test]
    fn an_unknown_schedule_kind_is_a_config_error() {
        Jail::expect_with(|jail| {
            jail.create_file(
                "config.yaml",
                &format!("{YAML}  schedule:\n    kind: poly\n"),
            )?;
            let err = resolve_config(&cmd_for("config.yaml")).unwrap_err();
            assert!(
                format!("{err:#}").contains("unknown lr schedule"),
                "{err:#}"
            );
            Ok(())
        });
    }

    #[test]
    fn a_misspelled_schedule_key_is_a_config_error_not_silently_ignored() {
        // #212 review: `warmup:` (for `warmup_steps:`) must not quietly mean
        // "no warmup" for a whole training run.
        Jail::expect_with(|jail| {
            jail.create_file(
                "config.yaml",
                &format!("{YAML}  schedule:\n    kind: cosine\n    warmup: 50\n"),
            )?;
            let err = resolve_config(&cmd_for("config.yaml")).unwrap_err();
            assert!(format!("{err:#}").contains("warmup"), "{err:#}");
            Ok(())
        });
    }

    #[test]
    fn an_unknown_key_in_the_file_names_its_path() {
        // #246: `optim.lrr` must not train at the default lr.
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", &format!("{YAML}  lrr: 0.5\n"))?;
            let err = format!("{:#}", resolve_config(&cmd_for("config.yaml")).unwrap_err());
            assert!(err.contains("unknown field: found `lrr`"), "{err}");
            assert!(err.contains("optim"), "error must name the section: {err}");
            Ok(())
        });
    }

    #[test]
    fn an_unknown_env_key_inside_a_section_is_an_error() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env("LORACTL_DATASET__CAPTION_DROPOUT", "0.1");
            let err = format!("{:#}", resolve_config(&cmd_for("config.yaml")).unwrap_err());
            assert!(
                err.contains("unknown field: found `caption_dropout`"),
                "{err}"
            );
            Ok(())
        });
    }

    #[test]
    fn operational_loractl_env_vars_do_not_reach_the_schema() {
        // Knobs read elsewhere share the prefix but are not config keys; with
        // `deny_unknown_fields` they must be filtered, not rejected. Includes
        // `LORACTL_OUTPUT_BASE`, whose first `_`-segment *is* a section.
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            for var in [
                "LORACTL_API_TOKEN",
                "LORACTL_TURBO_FP",
                "LORACTL_SKIP_GRAD_CHECK",
                "LORACTL_OUTPUT_BASE",
                "LORACTL_INPUT_BASE",
            ] {
                jail.set_env(var, "1");
            }
            jail.set_env("LORACTL_OPTIM__LR", "0.25");
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.optim.lr, 0.25, "section keys still route");
            Ok(())
        });
    }

    #[test]
    fn model_training_adapter_env_layer() {
        // #83: the optional `model.training_adapter` path is env-overridable via
        // figment's `__` nesting (no CLI flag), like `model.checkpoint`.
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env(
                "LORACTL_MODEL__TRAINING_ADAPTER",
                "/loras/assistant.safetensors",
            );
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(
                config.model.training_adapter,
                Some(std::path::PathBuf::from("/loras/assistant.safetensors")),
                "LORACTL_MODEL__TRAINING_ADAPTER must populate model.training_adapter"
            );
            Ok(())
        });
    }

    #[test]
    fn cli_flags_beat_env_and_file() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env("LORACTL_OPTIM__LR", "0.0002");
            jail.set_env("LORACTL_STEPS", "20");

            let mut cmd = cmd_for("config.yaml");
            cmd.lr = Some(0.0003); // beats env 0.0002, file 0.0001
            cmd.steps = Some(30); // beats env 20, file 10
            cmd.backend = Some(BackendKind::Wgpu); // flag-only override
            cmd.task = Some(TaskKind::FlowMatching); // flag-only override
            cmd.precision = Some(Precision::F16); // M13 flag-only override
            cmd.quant = Some(Quant::Int8); // #96 flag-only override
            cmd.grad_checkpointing = Some(true); // M13 flag-only override
            // The #101 path overrides: --denoiser beats the env layer below;
            // the other three are flag-only.
            cmd.denoiser = Some("flag/denoiser.safetensors".into());
            cmd.text_encoder = Some("flag/te.safetensors".into());
            cmd.vae = Some("flag/vae.safetensors".into());
            cmd.tokenizer = Some("flag/tokenizer.json".into());
            jail.set_env("LORACTL_MODEL__DENOISER", "env/denoiser.safetensors");

            let config = resolve_config(&cmd).expect("resolve");
            assert_eq!(config.optim.lr, 0.0003, "flag must win over env and file");
            assert_eq!(config.steps, 30, "flag must win over env and file");
            assert_eq!(config.compute.backend, BackendKind::Wgpu);
            assert_eq!(config.task, TaskKind::FlowMatching);
            // The M13 knobs reach the config (the trainer-side dispatch is
            // covered in core: the f16 guard errors from inside the match,
            // and checkpointing is bit-identical by design).
            assert_eq!(config.compute.precision, Precision::F16);
            assert!(config.compute.grad_checkpointing);
            // The #96 quant knob reaches the config the same way (the trainer
            // guard restricts the legal backend/precision combos in core).
            assert_eq!(config.compute.quant, Quant::Int8);
            // The #101 path flags reach the config, and --denoiser beats the
            // env layer (the component loaders resolve relative-vs-absolute
            // in core; here only the layering is under test).
            assert_eq!(
                config.model.denoiser.as_deref(),
                Some(std::path::Path::new("flag/denoiser.safetensors")),
                "flag must win over the env layer"
            );
            assert_eq!(
                config.model.text_encoder.as_deref(),
                Some(std::path::Path::new("flag/te.safetensors"))
            );
            assert_eq!(
                config.model.vae.as_deref(),
                Some(std::path::Path::new("flag/vae.safetensors"))
            );
            assert_eq!(
                config.model.tokenizer.as_deref(),
                Some(std::path::Path::new("flag/tokenizer.json"))
            );
            Ok(())
        });
    }

    /// The #180 resume flags, pinned for the same reason as everything above:
    /// they are applied by mutating the struct *after* figment extraction, so
    /// moving that block above `load_config` — or renaming a `ResumeConfig`
    /// field — would silently drop the override with nothing else to catch it.
    ///
    /// The three knobs need three different shapes of proof. `--resume` is a
    /// value, so it can be layered against both a file and an env var and must
    /// win. `--no-resume` and `--resume-unfinished` are booleans that push in
    /// one direction only, so each is set against a *file and env layer that
    /// already says the opposite* — otherwise the assertion would pass on a
    /// flag that does nothing.
    #[test]
    fn resume_flags_beat_env_and_file() {
        Jail::expect_with(|jail| {
            jail.create_file(
                "config.yaml",
                "steps: 10\n\
                 model:\n  base: synthetic\n\
                 dataset:\n  path: unused\n\
                 lora: {}\n\
                 optim:\n  lr: 0.0001\n\
                 resume:\n  from: file.safetensors\n  auto: true\n  allow_unfinished: false\n",
            )?;
            jail.set_env("LORACTL_RESUME__FROM", "env.safetensors");
            jail.set_env("LORACTL_RESUME__AUTO", "true");
            jail.set_env("LORACTL_RESUME__ALLOW_UNFINISHED", "false");

            // First: with no flags, the env layer must beat the file — this is
            // what makes the flag assertions below meaningful rather than a
            // comparison against a value nothing else was setting.
            let env_only = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(
                env_only.resume.from.as_deref(),
                Some(std::path::Path::new("env.safetensors")),
                "env must win over the file"
            );

            let mut cmd = cmd_for("config.yaml");
            cmd.resume = Some("flag.safetensors".into());
            cmd.resume_unfinished = true; // against allow_unfinished: false in both

            let config = resolve_config(&cmd).expect("resolve");
            assert_eq!(
                config.resume.from.as_deref(),
                Some(std::path::Path::new("flag.safetensors")),
                "flag must win over env and file"
            );
            assert!(
                config.resume.allow_unfinished,
                "--resume-unfinished must beat `allow_unfinished: false` from both"
            );

            // Apart, because clap refuses it together with `--resume`.
            let mut cmd = cmd_for("config.yaml");
            cmd.no_resume = true;
            let config = resolve_config(&cmd).expect("resolve");
            assert!(
                !config.resume.auto,
                "--no-resume must beat `auto: true` from the file and the env layer"
            );
            assert_eq!(
                config.resume.from, None,
                "--no-resume starts over even when a lower layer names a source"
            );
            Ok(())
        });
    }

    /// The #154 metadata flags. Both encode a deliberate asymmetry that is
    /// easy to "fix" into something else, so both are pinned:
    ///
    /// - `--trigger-word` **replaces** the config's list rather than
    ///   appending — a repeatable flag whose values merged with the file's
    ///   would make the file's entries unremovable from the command line.
    /// - `--no-metadata` is a bare `bool`, so it can only force `embed` OFF.
    ///   There is no `--metadata` to turn it back on, because `true` is
    ///   already the default; an `Option<bool>` here would be API surface
    ///   with no reachable second state.
    #[test]
    fn metadata_flags_override_the_file() {
        Jail::expect_with(|jail| {
            jail.create_file(
                "config.yaml",
                &format!("{YAML}metadata:\n  trigger_words: [from-file]\n  embed: true\n"),
            )?;

            // No flags: the file's list and `embed` stand.
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.metadata.trigger_words, vec!["from-file".to_string()]);
            assert!(config.metadata.embed);

            // Flags win, and the repeated values REPLACE rather than append.
            let mut cmd = cmd_for("config.yaml");
            cmd.trigger_words = vec!["sks dog".into(), "in the style of sks".into()];
            cmd.no_metadata = true;
            let config = resolve_config(&cmd).expect("resolve");
            assert_eq!(
                config.metadata.trigger_words,
                vec!["sks dog".to_string(), "in the style of sks".to_string()],
                "--trigger-word replaces the file's list"
            );
            assert!(!config.metadata.embed, "--no-metadata forces embed off");
            Ok(())
        });
    }

    /// `inspect`'s one piece of formatting logic: kohya's structured values
    /// are JSON *inside* a string, and must render as JSON rather than as an
    /// escape-laden blob — while a plain scalar is passed through untouched
    /// (a bare `16` parses as JSON but must not be "re-rendered").
    #[test]
    fn inspect_renders_nested_json_but_leaves_scalars_alone() {
        assert_eq!(
            pretty_value(r#"{"data": {"sks dog": 3}}"#),
            r#"{"data":{"sks dog":3}}"#
        );
        assert_eq!(pretty_value(r#"["sks dog"]"#), r#"["sks dog"]"#);
        assert_eq!(pretty_value("16"), "16", "a scalar is not JSON-normalized");
        assert_eq!(pretty_value("networks.lora"), "networks.lora");
        assert_eq!(pretty_value("(512, 512)"), "(512, 512)");
    }

    #[test]
    fn inspect_describes_each_run_on_one_line() {
        let run = RunRecord {
            first_step: Some(501),
            last_step: Some(1000),
            started_at: Some(1_785_069_356),
            dataset_hash: Some("0123456789abcdef".into()),
            images: Some(12),
            learning_rate: Some(1e-4),
            resumed_from: Some("checkpoint-500.safetensors".into()),
            ..Default::default()
        };
        assert_eq!(
            describe_run(&run),
            "steps 501-1000: started 2026-07-26T12:35:56Z, 12 image(s), \
             dataset 0123456789abcdef, lr 0.0001, resumed from checkpoint-500.safetensors"
        );
        let earlier = RunRecord {
            first_step: Some(1),
            last_step: Some(500),
            unrecorded: true,
            ..Default::default()
        };
        assert_eq!(describe_run(&earlier), "steps 1-500: not recorded");
        let foreign = RunRecord {
            unrecorded: true,
            ..Default::default()
        };
        assert_eq!(
            describe_run(&foreign),
            "an unknown number of steps: not recorded"
        );
    }

    /// Every metadata key `inspect` can encounter must land in exactly one
    /// group, or in the explicit "other" bucket — never be dropped. The
    /// prefixes are mutually exclusive, which is what lets the "other" filter
    /// be the negation of the same list.
    #[test]
    fn inspect_groups_are_mutually_exclusive() {
        for key in [
            "modelspec.title",
            "ss_network_dim",
            "sshs_model_hash",
            "civitai_model_id",
        ] {
            let hits = GROUPS
                .iter()
                .filter(|(_, prefix)| key.starts_with(prefix))
                .count();
            assert!(hits <= 1, "{key} matched {hits} groups");
        }
        assert!(
            !"sshs_model_hash".starts_with("ss_"),
            "the hash prefix must not fall into the ss_ group"
        );
        assert!(
            !GROUPS
                .iter()
                .any(|(_, p)| "civitai_model_id".starts_with(p)),
            "an unknown vocabulary must reach the `other` bucket"
        );
    }

    /// Every `loractl init` preset's embedded template must parse into a
    /// `TrainConfig`. Only `lora.yaml` was parse-pinned before (by
    /// `tests/example_config.rs`); this covers `wgpu`/`flow`/`krea2` too, so a
    /// schema change that breaks one of those example files fails here instead
    /// of silently handing users an un-parseable starter config.
    #[test]
    fn every_init_preset_template_parses() {
        for preset in Preset::value_variants() {
            let name = preset.name();
            let config: TrainConfig = Figment::new()
                .merge(Yaml::string(preset.template()))
                .extract()
                .unwrap_or_else(|e| panic!("preset `{name}` template must parse: {e}"));
            // A sanity check that the embedded body is the real example, not
            // empty: every example ships a non-zero step count.
            assert!(config.steps > 0, "preset `{name}` should set steps");
        }
    }

    /// The verbosity ladder (#…: "the run looks hung and says nothing").
    ///
    /// The kill-test is the first assertion: the default MUST be WARN. It used
    /// to be `EnvFilter::from_default_env()`, which with `RUST_LOG` unset
    /// enables *nothing* — every honest `TrainEvent::Warning` was silently
    /// dropped. A regression to "off" would make this test fail rather than
    /// making the tool quietly lie.
    #[test]
    fn verbosity_flags_map_to_levels() {
        assert_eq!(
            level_for(0, false),
            LevelFilter::WARN,
            "no flags must still surface warnings"
        );
        assert_eq!(level_for(1, false), LevelFilter::INFO);
        assert_eq!(level_for(2, false), LevelFilter::DEBUG);
        assert_eq!(level_for(3, false), LevelFilter::TRACE);
        assert_eq!(
            level_for(9, false),
            LevelFilter::TRACE,
            "saturates at trace"
        );
        assert_eq!(level_for(0, true), LevelFilter::ERROR, "-q is errors only");
    }

    /// `RUST_LOG` is an explicit env override and wins over the flags — but
    /// only when it actually says something; an empty or whitespace value is
    /// treated as unset, so `RUST_LOG= loractl -v` still gets INFO instead of
    /// an empty (silent) filter.
    #[test]
    fn rust_log_overrides_the_flags_when_non_empty() {
        assert_eq!(
            resolve_verbosity(3, false, Some("loractl_core=debug,warn")),
            Verbosity::Env("loractl_core=debug,warn".to_string())
        );
        assert_eq!(
            resolve_verbosity(0, true, Some("info")),
            Verbosity::Env("info".to_string()),
            "RUST_LOG beats -q too"
        );
        assert_eq!(
            resolve_verbosity(1, false, Some("   ")),
            Verbosity::Level(LevelFilter::INFO),
            "a blank RUST_LOG is not an override"
        );
        assert_eq!(
            resolve_verbosity(0, false, None),
            Verbosity::Level(LevelFilter::WARN)
        );
    }

    /// `-v` and `-q` are contradictory, so clap must reject them together
    /// rather than letting one silently win. They are `global`, so this holds
    /// both before and after the subcommand.
    #[test]
    fn verbose_and_quiet_conflict() {
        Cli::command()
            .try_get_matches_from(["loractl", "-v", "train", "c.yaml"])
            .expect("-v alone is fine");
        Cli::command()
            .try_get_matches_from(["loractl", "-q", "train", "c.yaml"])
            .expect("-q alone is fine");
        Cli::command()
            .try_get_matches_from(["loractl", "-q", "-v", "train", "c.yaml"])
            .expect_err("-q and -v must conflict");
        Cli::command()
            .try_get_matches_from(["loractl", "train", "-v", "-q", "c.yaml"])
            .expect_err("the conflict must hold after the subcommand too");
    }

    /// Countable phases are throttled to one line per decile, so the 261-site
    /// quantize pass cannot bury the terminal at `-v`; a new phase name always
    /// gets its line, and an uncountable phase logs on each new detail.
    #[test]
    fn phase_logging_is_throttled_per_decile() {
        let mut log = PhaseLog::default();
        let lines = (0..=261)
            .filter(|site| log.should_log("quantize", "streaming sites", Some(*site), Some(261)))
            .count();
        assert!(
            (2..=12).contains(&lines),
            "261 site updates logged {lines} lines; expected ~11"
        );

        // A different phase always earns its line, even mid-count.
        assert!(log.should_log("inject", "14 LoRA adapters", None, None));
        assert!(
            !log.should_log("inject", "14 LoRA adapters", None, None),
            "an unchanged uncountable update must not repeat"
        );
        assert!(
            log.should_log("inject", "196 sites matched", None, None),
            "a new detail on an uncountable phase must log"
        );
    }

    /// The flag ladder must never become a *global* directive: with
    /// `tracing-log` bridging `log` records, a bare `debug` turns `-vv` on a
    /// GPU build into a wall of wgpu/naga output. The kill-test is the last
    /// assertion — a bare level must not satisfy this.
    #[test]
    fn flag_levels_are_scoped_to_loractls_own_target() {
        assert_eq!(flag_directives(LevelFilter::WARN), "warn,loractl=warn");
        assert_eq!(flag_directives(LevelFilter::INFO), "warn,loractl=info");
        assert_eq!(flag_directives(LevelFilter::DEBUG), "warn,loractl=debug");
        assert_eq!(flag_directives(LevelFilter::TRACE), "warn,loractl=trace");
        assert_eq!(
            flag_directives(LevelFilter::ERROR),
            "error,loractl=error",
            "-q silences third-party warnings too"
        );
        for level in [LevelFilter::INFO, LevelFilter::DEBUG, LevelFilter::TRACE] {
            let directives = flag_directives(level);
            assert!(
                directives.contains("loractl="),
                "{directives} is a global directive — third-party log records would flood it"
            );
            // …and it must parse, or every run would silently lose its filter.
            EnvFilter::try_new(&directives).expect("directives parse");
        }
    }

    /// Without a bar, the phase line is the *only* progress an operator sees —
    /// and every documented long run (ssh, `gpu.yml`, `nohup … > train.log`) is
    /// non-TTY, so gating it on `-v` there reproduces the "looks hung" symptom
    /// in a log file. `-q` still wins.
    #[test]
    fn phase_lines_survive_a_hidden_bar_at_the_default_level() {
        // Bar drawn (a TTY): the bar carries progress, so the default level
        // keeps the scrollback quiet.
        assert_eq!(phase_sink(false, false, true), PhaseSink::Drop);
        assert_eq!(phase_sink(false, true, true), PhaseSink::Log);
        // No bar: the line must get out even though INFO is off.
        assert_eq!(
            phase_sink(true, false, true),
            PhaseSink::Print,
            "a redirected run must still report setup progress"
        );
        assert_eq!(phase_sink(true, true, true), PhaseSink::Log);
        // `-q` asked for silence, bar or not.
        assert_eq!(phase_sink(true, false, false), PhaseSink::Drop);
        assert_eq!(phase_sink(false, false, false), PhaseSink::Drop);
    }

    /// A capturing [`indicatif::TermLike`] so the bar's actual draws are
    /// observable — the only way to test the two lines that carry "this run is
    /// not hung", since a spawned binary's bar is hidden.
    #[derive(Clone, Debug, Default)]
    struct CaptureTerm(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl CaptureTerm {
        fn writes(&self) -> usize {
            self.0.lock().unwrap().len()
        }
        fn text(&self) -> String {
            self.0.lock().unwrap().join("\n")
        }
        fn push(&self, s: &str) {
            self.0.lock().unwrap().push(s.to_string());
        }
    }

    impl indicatif::TermLike for CaptureTerm {
        fn width(&self) -> u16 {
            120
        }
        fn height(&self) -> u16 {
            40
        }
        fn move_cursor_up(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_down(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_right(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_left(&self, _: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn write_line(&self, s: &str) -> std::io::Result<()> {
            self.push(s);
            Ok(())
        }
        fn write_str(&self, s: &str) -> std::io::Result<()> {
            self.push(s);
            Ok(())
        }
        fn clear_line(&self) -> std::io::Result<()> {
            Ok(())
        }
        fn flush(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn capturing_bar(steps: u64) -> (ProgressBar, CaptureTerm) {
        let term = CaptureTerm::default();
        let bar = build_progress_bar(steps, ProgressDrawTarget::term_like(Box::new(term.clone())));
        (bar, term)
    }

    /// The frozen-bar fix. Setup can run for tens of minutes before the first
    /// `Step`; without `enable_steady_tick` the spinner and `{elapsed_precise}`
    /// never redraw and the run looks hung — the original symptom.
    #[test]
    fn the_bar_redraws_on_a_timer_with_no_events() {
        let (bar, term) = capturing_bar(10);
        // Baseline *after* construction, so the setup draws don't count: the
        // question is whether anything is drawn while nothing happens.
        let before = term.writes();
        std::thread::sleep(Duration::from_millis(400));
        let ticks = term.writes() - before;
        bar.finish_and_clear();
        assert!(
            ticks >= 2,
            "the bar must redraw on a timer with no events (got {ticks} draws in 400ms)"
        );
    }

    /// A `Phase` lands in the bar's *message*, never its position/length.
    #[test]
    fn phase_events_render_into_the_bar_message() {
        let (bar, term) = capturing_bar(10);
        let mut log = PhaseLog::default();
        render_event(
            &bar,
            &mut log,
            TrainEvent::Phase {
                name: PhaseName::Encode,
                detail: "encoding a.png".into(),
                counters: Some(PhaseCounters::new(3, 40)),
            },
        );
        assert_eq!(bar.position(), 0, "a phase must not move the step count");
        assert_eq!(bar.length(), Some(10), "a phase must not resize the bar");
        bar.finish_and_clear();
        assert!(
            term.text().contains("encode: encoding a.png 3/40 (7%)"),
            "phase message missing from the bar: {}",
            term.text()
        );
    }

    #[test]
    fn phase_progress_renders_counters_only_when_present() {
        assert_eq!(phase_progress(Some(3), Some(40)), " 3/40 (7%)");
        assert_eq!(phase_progress(Some(40), Some(40)), " 40/40 (100%)");
        assert_eq!(phase_progress(Some(7), None), " 7");
        assert_eq!(phase_progress(None, Some(40)), "");
        assert_eq!(phase_progress(None, None), "");
        assert_eq!(
            phase_progress(Some(0), Some(0)),
            " 0/0",
            "no divide by zero"
        );
    }

    #[test]
    fn m13_env_layer_reaches_compute_knobs() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env("LORACTL_COMPUTE__PRECISION", "f16");
            jail.set_env("LORACTL_COMPUTE__GRAD_CHECKPOINTING", "true");

            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.compute.precision, Precision::F16);
            assert!(config.compute.grad_checkpointing);
            Ok(())
        });
    }

    /// The #147/#148 bucketing knobs deliberately ship with **no CLI flag**
    /// (the `model.checkpoint` / `flow.shift_mode` precedent: a per-dataset
    /// choice, not a per-invocation one), so the env layer is half their
    /// entire override surface and nothing else would catch it silently
    /// breaking. Also pins the case-insensitive `FromStr` route the
    /// hand-written `Deserialize` goes through — a `#[derive(Deserialize)]`
    /// would reject `GRID` and only this asserts otherwise.
    #[test]
    fn env_layer_reaches_dataset_bucketing_knobs() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            jail.set_env("LORACTL_DATASET__NO_UPSCALE", "true");
            jail.set_env("LORACTL_DATASET__BUCKETING", "grid");
            jail.set_env("LORACTL_DATASET__MIN_BUCKET_RESOLUTION", "256");

            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert!(config.dataset.no_upscale);
            assert_eq!(config.dataset.bucketing, BucketMode::Grid);
            assert_eq!(config.dataset.min_bucket_resolution, Some(256));

            // The spelling is case-insensitive, exactly like `--backend`.
            jail.set_env("LORACTL_DATASET__BUCKETING", "GRID");
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.dataset.bucketing, BucketMode::Grid);

            // …and an unknown spelling is a clear error, not a silent default.
            jail.set_env("LORACTL_DATASET__BUCKETING", "gird");
            let err = resolve_config(&cmd_for("config.yaml")).expect_err("typo must fail");
            assert!(
                format!("{err:#}").contains("aspects|grid"),
                "error should name the vocabulary: {err:#}"
            );
            Ok(())
        });
    }

    /// The YAML file layer, for the same three knobs — and the default when
    /// the block omits them (every pre-#147 config on disk).
    #[test]
    fn dataset_bucketing_knobs_default_when_the_file_omits_them() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert!(!config.dataset.no_upscale);
            assert_eq!(config.dataset.bucketing, BucketMode::Aspects);
            assert_eq!(config.dataset.min_bucket_resolution, None);

            jail.create_file(
                "grid.yaml",
                "steps: 10\n\
                 model:\n  base: synthetic\n\
                 dataset:\n  path: unused\n  no_upscale: true\n  bucketing: grid\n\
                 \x20 min_bucket_resolution: 256\n\
                 lora: {}\n",
            )?;
            let config = resolve_config(&cmd_for("grid.yaml")).expect("resolve");
            assert!(config.dataset.no_upscale);
            assert_eq!(config.dataset.bucketing, BucketMode::Grid);
            assert_eq!(config.dataset.min_bucket_resolution, Some(256));
            Ok(())
        });
    }

    /// #219: `dataset.caption_dropout_rate` ships with no CLI flag, so the
    /// file and env layers are its whole override surface. Pins the default
    /// (every pre-#219 config on disk), file < env precedence for the same
    /// key, and that an out-of-range value is a clear error at validation.
    #[test]
    fn env_layer_reaches_caption_dropout_rate() {
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.dataset.caption_dropout_rate, 0.0);

            jail.create_file(
                "dropout.yaml",
                "steps: 10\n\
                 model:\n  base: synthetic\n\
                 dataset:\n  path: unused\n  caption_dropout_rate: 0.1\n\
                 lora: {}\n",
            )?;
            let config = resolve_config(&cmd_for("dropout.yaml")).expect("resolve");
            assert_eq!(config.dataset.caption_dropout_rate, 0.1);

            jail.set_env("LORACTL_DATASET__CAPTION_DROPOUT_RATE", "0.4");
            let config = resolve_config(&cmd_for("dropout.yaml")).expect("resolve");
            assert_eq!(
                config.dataset.caption_dropout_rate, 0.4,
                "env beats the file for the same key"
            );

            jail.set_env("LORACTL_DATASET__CAPTION_DROPOUT_RATE", "1.5");
            let config = resolve_config(&cmd_for("dropout.yaml")).expect("resolve");
            let err = config.dataset.validate().expect_err("out of range");
            assert!(
                format!("{err:#}").contains("caption_dropout_rate"),
                "{err:#}"
            );
            Ok(())
        });
    }

    /// #204: `dataset.clips` has no CLI flag, so the file and env layers are
    /// its whole surface. Pins the default of every config without the key,
    /// the YAML spellings (`off` must reach core as a string, not as YAML's
    /// boolean), env over file, and the vocabulary in a typo's error.
    #[test]
    fn env_layer_reaches_dataset_clips() {
        use loractl_core::config::ClipMode;
        Jail::expect_with(|jail| {
            jail.create_file("config.yaml", YAML)?;
            let config = resolve_config(&cmd_for("config.yaml")).expect("resolve");
            assert_eq!(config.dataset.clips, ClipMode::None);

            for (text, mode) in [
                ("snap", ClipMode::Snap),
                ("exact", ClipMode::Exact),
                ("none", ClipMode::None),
                ("off", ClipMode::None),
            ] {
                jail.create_file(
                    "clips.yaml",
                    &format!(
                        "steps: 10\n\
                         model:\n  base: synthetic\n\
                         dataset:\n  path: unused\n  clips: {text}\n\
                         lora: {{}}\n"
                    ),
                )?;
                let config = resolve_config(&cmd_for("clips.yaml")).expect("resolve");
                assert_eq!(config.dataset.clips, mode, "clips: {text}");
            }

            jail.set_env("LORACTL_DATASET__CLIPS", "EXACT");
            let config = resolve_config(&cmd_for("clips.yaml")).expect("resolve");
            assert_eq!(
                config.dataset.clips,
                ClipMode::Exact,
                "env beats the file for the same key"
            );

            jail.set_env("LORACTL_DATASET__CLIPS", "trim");
            let err = resolve_config(&cmd_for("clips.yaml")).expect_err("typo must fail");
            assert!(
                format!("{err:#}").contains("none|snap|exact"),
                "error should name the vocabulary: {err:#}"
            );
            Ok(())
        });
    }

    /// #220: the tag-dropout keys have no CLI flags either.
    #[test]
    fn env_layer_reaches_the_tag_dropout_keys() {
        Jail::expect_with(|jail| {
            jail.create_file(
                "tags.yaml",
                "steps: 10\n\
                 model:\n  base: synthetic\n\
                 dataset:\n  path: unused\n  caption_tag_dropout_rate: 0.1\n\
                 lora: {}\n",
            )?;
            let keys = || {
                let d = resolve_config(&cmd_for("tags.yaml"))
                    .expect("resolve")
                    .dataset;
                (
                    d.caption_tag_dropout_rate,
                    d.caption_tag_dropout_variants,
                    d.caption_keep_tags,
                )
            };
            assert_eq!(keys(), (0.1, 4, 1));
            jail.set_env("LORACTL_DATASET__CAPTION_TAG_DROPOUT_RATE", "0.4");
            jail.set_env("LORACTL_DATASET__CAPTION_TAG_DROPOUT_VARIANTS", "8");
            jail.set_env("LORACTL_DATASET__CAPTION_KEEP_TAGS", "0");
            assert_eq!(keys(), (0.4, 8, 0));
            Ok(())
        });
    }

    #[test]
    fn a_stopped_run_says_how_to_continue_only_when_it_can() {
        let path = Path::new("out/checkpoint-7.safetensors");
        let resumable = stopped_message(7, Some(path), true);
        assert!(resumable.contains("after step 7"), "{resumable}");
        assert!(
            resumable.contains("`--resume out/checkpoint-7.safetensors`"),
            "{resumable}"
        );
        assert!(!stopped_message(7, Some(path), false).contains("--resume"));
        assert!(stopped_message(0, None, true).contains("nothing was saved"));
    }

    /// `run_with` driven by trainers `select_trainer` never returns, so the
    /// `plot` renderer's wiring is tested without the real training loop. The
    /// binary-level half is `tests/plot_wiring.rs`.
    #[cfg(feature = "plot")]
    mod plot_wiring {
        use super::*;
        use loractl_core::MockTrainer;

        /// A temp `output.dir`, removed on drop.
        struct OutDir(PathBuf);

        impl OutDir {
            fn new(tag: &str) -> Self {
                let dir = std::env::temp_dir()
                    .join(format!("loractl-run-with-{tag}-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                Self(dir)
            }

            fn config(&self) -> TrainConfig {
                let mut config: TrainConfig = Figment::from(Yaml::string(YAML)).extract().unwrap();
                config.output.dir = self.0.clone();
                config.output.name = "run".into();
                config
            }

            fn logged_steps(&self) -> Vec<u64> {
                let text = std::fs::read_to_string(self.0.join("run.steps.jsonl")).unwrap();
                text.lines()
                    .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
                    .map(|v| v["step"].as_u64().unwrap())
                    .collect()
            }
        }

        impl Drop for OutDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        /// Emits the given steps, then finishes or fails.
        struct Scripted {
            steps: std::ops::RangeInclusive<u64>,
            fail: bool,
        }

        impl Trainer for Scripted {
            fn run(
                &mut self,
                config: &TrainConfig,
                _: &StopSignal,
                sink: &mut dyn FnMut(TrainEvent),
            ) -> Result<RunOutcome> {
                for step in self.steps.clone() {
                    sink(TrainEvent::Step {
                        step,
                        loss: 1.0 / step as f32,
                        lr: 1e-4,
                    });
                }
                anyhow::ensure!(!self.fail, "scripted failure");
                let adapter_path = config.output.dir.join("run.safetensors");
                sink(TrainEvent::Finished {
                    adapter_path: adapter_path.clone(),
                });
                Ok(RunOutcome::Finished(adapter_path))
            }
        }

        #[test]
        fn a_finished_run_writes_the_curve_beside_the_returned_adapter() {
            let out = OutDir::new("finished");
            let adapter = run_with(
                &mut MockTrainer,
                &out.config(),
                &StopSignal::new(),
                &ProgressBar::hidden(),
            )
            .expect("mock run");
            assert_eq!(adapter, RunOutcome::Finished(out.0.join("run.safetensors")));
            assert!(out.0.join("run.curve.png").is_file());
        }

        #[test]
        fn a_failed_run_returns_its_error_and_writes_no_curve() {
            let out = OutDir::new("failed");
            let mut trainer = Scripted {
                steps: 1..=2,
                fail: true,
            };
            let err = run_with(
                &mut trainer,
                &out.config(),
                &StopSignal::new(),
                &ProgressBar::hidden(),
            )
            .expect_err("the trainer's error must propagate");
            assert!(err.to_string().contains("scripted failure"), "{err:#}");
            assert!(!out.0.join("run.curve.png").exists());
            assert_eq!(out.logged_steps(), [1, 2]);
        }

        #[test]
        fn a_stopped_run_writes_no_curve() {
            let out = OutDir::new("stopped");
            let stop = StopSignal::new();
            stop.request();
            let outcome = run_with(
                &mut MockTrainer,
                &out.config(),
                &stop,
                &ProgressBar::hidden(),
            )
            .expect("mock run");
            assert!(matches!(outcome, RunOutcome::Stopped { .. }));
            assert!(!out.0.join("run.curve.png").exists());
        }

        #[test]
        fn a_resumed_run_extends_the_step_log() {
            let out = OutDir::new("resumed");
            for steps in [1..=4, 5..=6] {
                let mut trainer = Scripted { steps, fail: false };
                run_with(
                    &mut trainer,
                    &out.config(),
                    &StopSignal::new(),
                    &ProgressBar::hidden(),
                )
                .expect("run");
            }
            assert_eq!(out.logged_steps(), [1, 2, 3, 4, 5, 6]);
        }
    }
}

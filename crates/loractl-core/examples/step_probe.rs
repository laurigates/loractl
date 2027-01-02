//! On-box step-VRAM probe (ADR-0005) — measure what a few REAL
//! [`DiffusionTrainer`](loractl_core::DiffusionTrainer) training steps cost in
//! peak resident VRAM. ADR-0005 established that the int4 real-model step
//! OOMs on genuine VRAM exhaustion. Its original attribution —
//! resolution-independent dequant/gradient buffers scaling with trained-site
//! count — was withdrawn by Addendum 1 item 1 (site count is not a memory
//! lever; one site peaks like 196) and Addendum 2 §Corrections item 1 (the
//! pinned bytes are activations, retained by graph topology; demand does
//! scale with sequence length, though even 384px demand exceeded 2× the card
//! in that monolithic regime). This probe is the zero-panic VRAM gate for any
//! memory change — the 19.4 GB / 196-site / 512px int4 fit of Addendum 3. It
//! reports:
//!
//! 1. **Site accounting** — how many of the architecture's injectable sites
//!    the (final) target list matches, of the total, computed from
//!    [`injectable_sites`] alone (no 12.8B model is built for the
//!    count). Matching semantics are identical to `build_adapters`:
//!    unanchored `Regex::is_match` on each site path.
//! 2. **Live VRAM telemetry** — a watcher thread polls `nvidia-smi` every
//!    ~200 ms into a running max and prints a `vram peak so far:` line every
//!    time the peak ratchets ≥ 256 MiB, so a run that dies without a summary
//!    still leaves its last measurement. Every warning cubecl or burn logs is
//!    printed and counted: since cubecl 0.11 a failed allocation is logged, not
//!    a panic, so a fit needs **zero device warnings**, not only zero panics.
//! 3. **The run itself** — real `select_trainer` → `Trainer::train` events:
//!    per-step loss with the resident VRAM at that step, warnings indented.
//! 4. **A greppable summary** — one `STEP_PROBE_SUMMARY` line (targets,
//!    matched/total sites, completed/requested steps, baseline and peak MiB)
//!    plus a fit verdict; printed on failure too, with the steps completed so
//!    far.
//!
//! The config is read from the YAML file ONLY (no `LORACTL_` env layering —
//! a probe run should be fully described by the file plus the flags below).
//! `--target` (repeatable) REPLACES `lora.targets` wholesale; `--steps N`
//! overrides `steps`. `--model-base PATH` and `--dataset PATH` override
//! `model.base` and `dataset.path`, which the shipped example configs leave as
//! placeholders. Encode-cache note: the dataset cache key ignores
//! `lora.targets` and `steps` (see `dataset.rs`), so a target sweep re-uses a
//! warm cache and never re-encodes; only a cold cache pays the (slow, CPU)
//! encode phase first.
//!
//! Usage (on the Linux + NVIDIA host; `--features cuda` for the real runs —
//! the backend comes from the config's `compute.backend`, so the same binary
//! drives the offline ndarray fixture too):
//!   cargo run --release -p loractl-core --features cuda --example step_probe -- \
//!     config/examples/krea2-comfyui.yaml [--target <regex>]... [--steps N] \
//!     [--model-base <path>] [--dataset <path>]
//!
//! Any model family works: the config's `model.variant` decides.
//!
//! Not a numerics-golden target and never run in CI — the real measurement
//! needs multi-GB weights and a 24 GB GPU. It produced the ADR-0005 sweep
//! that FALSIFIED the target-set lever behind the #96/#25 decision.

use anyhow::{Context, Result};
use figment::Figment;
use figment::providers::{Format, Yaml};
use loractl_core::bench::resident_vram_mib;
use loractl_core::config::TargetSpec;
use loractl_core::family::injectable_sites;
use loractl_core::{TrainConfig, TrainEvent, select_trainer};
use regex::Regex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Prints and counts what the GPU stack logs at WARN and above.
struct DeviceLog;

static DEVICE_WARNINGS: AtomicU64 = AtomicU64::new(0);

impl log::Log for DeviceLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
            && ["cubecl", "cubek", "burn"]
                .iter()
                .any(|stack| metadata.target().starts_with(stack))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            DEVICE_WARNINGS.fetch_add(1, Ordering::Relaxed);
            eprintln!("  device {}: {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn main() -> Result<()> {
    log::set_logger(&DeviceLog).expect("no other logger in this binary");
    log::set_max_level(log::LevelFilter::Warn);

    // Args: the config path (first positional), repeatable `--target <regex>`
    // (collected in order; if any are given they REPLACE config.lora.targets
    // wholesale), `--steps N`, `--model-base PATH` and `--dataset PATH` (override
    // config.steps, config.model.base and config.dataset.path).
    let mut config_path: Option<PathBuf> = None;
    let mut targets: Vec<String> = Vec::new();
    let mut steps_override: Option<u64> = None;
    let mut model_base: Option<String> = None;
    let mut dataset: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" => {
                targets.push(args.next().context("--target needs a regex value")?);
            }
            "--steps" => {
                let val = args.next().context("--steps needs a value")?;
                steps_override =
                    Some(val.parse().with_context(|| {
                        format!("--steps expects a positive integer, got {val:?}")
                    })?);
            }
            "--model-base" => {
                model_base = Some(args.next().context("--model-base needs a path")?);
            }
            "--dataset" => {
                let path = args.next().context("--dataset needs a path")?;
                dataset = Some(PathBuf::from(path));
            }
            other if other.starts_with("--") => {
                anyhow::bail!(
                    "unknown flag {other} (expected --target <regex>, --steps <n>, \
                     --model-base <path>, --dataset <path>)"
                );
            }
            _ => {
                if config_path.is_some() {
                    anyhow::bail!(
                        "unexpected second positional argument {arg:?} — only one config path \
                         is accepted (targets go through --target)"
                    );
                }
                config_path = Some(PathBuf::from(arg));
            }
        }
    }
    let config_path = config_path.context("arg 1: path to a TrainConfig YAML")?;

    // File-only config load (deliberately no Env provider — see the header).
    let mut config: TrainConfig = Figment::new()
        .merge(Yaml::file(&config_path))
        .extract()
        .with_context(|| format!("loading config {}", config_path.display()))?;
    if !targets.is_empty() {
        config.lora.targets = targets
            .iter()
            .map(|pattern| TargetSpec {
                pattern: pattern.clone(),
                rank: None,
                alpha: None,
            })
            .collect();
    }
    if let Some(steps) = steps_override {
        config.steps = steps;
    }
    if let Some(base) = model_base {
        config.model.base = base;
    }
    if let Some(path) = dataset {
        config.dataset.path = path;
    }

    // Site accounting from the config alone — never builds the model. Same
    // matching semantics as adapters::build_adapters: a site trains iff any
    // pattern is_match-es its path (unanchored).
    let sites = injectable_sites(config.model.variant);
    let compiled: Vec<Regex> = config
        .lora
        .targets
        .iter()
        .map(|spec| {
            Regex::new(&spec.pattern)
                .with_context(|| format!("invalid LoRA target pattern {:?}", spec.pattern))
        })
        .collect::<Result<_>>()?;
    let matched = sites
        .iter()
        .filter(|site| compiled.iter().any(|re| re.is_match(&site.path)))
        .count();
    let joined_targets = config
        .lora
        .targets
        .iter()
        .map(|spec| spec.pattern.as_str())
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "targets [{joined_targets}] match {matched}/{} injectable sites ({:?})",
        sites.len(),
        config.model.variant
    );

    // Baseline, then the ratcheting peak watcher (see the header for why the
    // watcher prints).
    let baseline = resident_vram_mib();
    match baseline {
        Some(mib) => println!("baseline resident VRAM: {mib} MiB"),
        None => println!("baseline resident VRAM: nvidia-smi unavailable (poller idles)"),
    }
    let peak = Arc::new(AtomicU64::new(baseline.unwrap_or(0)));
    let stop = Arc::new(AtomicBool::new(false));
    let poller = {
        let peak = Arc::clone(&peak);
        let stop = Arc::clone(&stop);
        let enabled = baseline.is_some();
        std::thread::spawn(move || {
            let mut last_printed = peak.load(Ordering::Relaxed);
            while !stop.load(Ordering::Relaxed) {
                if enabled && let Some(now) = resident_vram_mib() {
                    let prev = peak.fetch_max(now, Ordering::Relaxed).max(now);
                    if prev >= last_printed + 256 {
                        println!("vram peak so far: {prev} MiB");
                        last_printed = prev;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        })
    };

    // Drive the real path: the same factory + Trainer contract the CLI uses.
    let requested_steps = config.steps;
    let mut completed_steps: u64 = 0;
    let result = {
        let mut sink = |event: TrainEvent| match event {
            TrainEvent::Started { total_steps } => {
                println!("started: {total_steps} steps planned");
            }
            TrainEvent::Step { step, loss, .. } => {
                completed_steps = step;
                match resident_vram_mib() {
                    Some(mib) => println!("step {step} loss {loss:.6} resident-now {mib} MiB"),
                    None => println!("step {step} loss {loss:.6}"),
                }
            }
            TrainEvent::Phase {
                name,
                detail,
                counters,
            } => match counters {
                Some(c) => println!("  {name}: {detail} {}/{}", c.done, c.total),
                None => println!("  {name}: {detail}"),
            },
            TrainEvent::Warning { message } => println!("  warning: {message}"),
            TrainEvent::Checkpoint { step, path } => {
                println!("checkpoint at step {step}: {}", path.display());
            }
            TrainEvent::Sample { step, path } => {
                println!("sample at step {step}: {}", path.display());
            }
            TrainEvent::Stopped { step, .. } => println!("stopped after step {step}"),
            TrainEvent::Finished { adapter_path } => {
                println!("finished: adapter {}", adapter_path.display());
            }
        };
        select_trainer(&config).train(&config, &mut sink)
    };

    stop.store(true, Ordering::Relaxed);
    let _ = poller.join();

    // The summary prints on success AND on an error.
    let device_warnings = DEVICE_WARNINGS.load(Ordering::Relaxed);
    let peak = peak.load(Ordering::Relaxed);
    let (baseline_label, peak_label) = match baseline {
        Some(mib) => (mib.to_string(), peak.to_string()),
        None => ("unavailable".into(), "unavailable".into()),
    };
    match (baseline, &result) {
        (_, Ok(_)) if device_warnings > 0 => println!(
            "fit verdict: NOT a fit — the run finished, but the device logged \
             {device_warnings} warning(s), so work may have failed on the way"
        ),
        (Some(base), Ok(_)) => println!(
            "fit verdict: completed {completed_steps}/{requested_steps} steps with a peak of \
             {peak} MiB ({} MiB above baseline) — this target set fits this card",
            peak.saturating_sub(base)
        ),
        (Some(_), Err(_)) => println!(
            "fit verdict: the run FAILED after {completed_steps}/{requested_steps} steps — \
             see the error below and the last `vram peak so far` ratchet"
        ),
        (None, _) => println!(
            "fit verdict: VRAM telemetry unavailable (no nvidia-smi) — step/loss telemetry only"
        ),
    }
    println!(
        "STEP_PROBE_SUMMARY targets={joined_targets} sites={matched}/{} \
         steps={completed_steps}/{requested_steps} baseline_mib={baseline_label} \
         peak_mib={peak_label} device_warnings={device_warnings}",
        sites.len()
    );

    result.map(|_| ())
}

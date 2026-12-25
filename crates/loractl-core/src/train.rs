//! The training contract and a dependency-free stand-in.
//!
//! [`Trainer`] is the interface every backend implements. [`MockTrainer`]
//! satisfies it with zero ML so the whole event → render pipeline can be
//! exercised today. Milestone 2 adds a burn-backed trainer behind this same
//! trait — the CLI won't change, it'll just get a different `impl Trainer`.

use crate::burn_trainer::BurnTrainer;
use crate::config::TrainConfig;
use crate::diffusion_trainer::DiffusionTrainer;
use crate::event::TrainEvent;
use crate::stop::{RunOutcome, StopSignal};
use anyhow::{Result, bail};
use std::path::PathBuf;

/// A training backend.
///
/// Implementors run the job described by `config` and report progress by
/// calling `sink` with [`TrainEvent`]s. They must not render progress or
/// write to stdout/stderr themselves — that's the caller's job.
pub trait Trainer {
    /// Reject a `config` this trainer would refuse, from the config alone:
    /// no file is opened and no event is emitted. [`run`](Self::run) makes
    /// the same check first; a front-end calls it to answer a bad config
    /// before it starts a run. The default checks the numeric values
    /// ([`TrainConfig::validate`]).
    fn validate(&self, config: &TrainConfig) -> Result<()> {
        config.validate()
    }

    /// Runs the job described by `config`, reporting progress by calling
    /// `sink` with [`TrainEvent`]s. Implementors must not render or write to
    /// stdout/stderr — surfacing events is the caller's responsibility.
    ///
    /// Once `stop` is raised, the run ends after the step in progress: it
    /// writes a checkpoint, emits [`TrainEvent::Stopped`] and returns
    /// [`RunOutcome::Stopped`]. A request that arrives during the last step
    /// changes nothing, and the run finishes.
    fn run(
        &mut self,
        config: &TrainConfig,
        stop: &StopSignal,
        sink: &mut dyn FnMut(TrainEvent),
    ) -> Result<RunOutcome>;

    /// [`run`](Self::run) for a caller that never stops the run. Returns the
    /// path of the final adapter.
    fn train(&mut self, config: &TrainConfig, sink: &mut dyn FnMut(TrainEvent)) -> Result<PathBuf> {
        match self.run(config, &StopSignal::new(), sink)? {
            RunOutcome::Finished(adapter_path) => Ok(adapter_path),
            RunOutcome::Stopped { step, .. } => {
                bail!("the trainer stopped after step {step} without being asked to")
            }
        }
    }
}

/// Picks the concrete trainer for a run from `model.base` — the single
/// routing seam both front-ends (the `loractl` CLI and `loractl-api`) call,
/// so the mapping cannot drift between them.
///
/// - `"synthetic"` and `"mnist"` are [`BurnTrainer`]'s documented bases: the
///   offline LoRA-MLP demo (M2) and its opt-in real-MNIST path
///   (`--features mnist`; without the feature the trainer warns and falls
///   back to the demo).
/// - Anything else is treated as a path to a Krea-2-Raw-layout checkpoint
///   directory and routes to the M14 [`DiffusionTrainer`].
///
/// Routing is pinned by `tests/trainer_routing.rs`, which discriminates the
/// arms by their observable behavior (the demo's event stream, the mnist
/// fallback warning, the diffusion trainer's flow-matching bail).
pub fn select_trainer(config: &TrainConfig) -> Box<dyn Trainer + Send> {
    if is_builtin_demo_base(&config.model.base) {
        Box::new(BurnTrainer)
    } else {
        Box::new(DiffusionTrainer)
    }
}

/// Whether `model.base` names one of [`BurnTrainer`]'s built-in demo datasets
/// (rather than a checkpoint directory for [`DiffusionTrainer`]).
///
/// Exported so that tooling which must know *which* trainer a config will get —
/// without constructing it — reads the same predicate [`select_trainer`] routes
/// on, instead of re-spelling the match arm. `examples/bench_step.rs` needs
/// exactly this: its MMDiT work model is meaningless for the LoRA-MLP demo, and
/// a second copy of the rule would go stale silently, surfacing only as a wrong
/// `tok_s=`. Routing itself stays pinned by `tests/trainer_routing.rs`.
pub fn is_builtin_demo_base(base: &str) -> bool {
    matches!(base, "synthetic" | "mnist")
}

/// Report an early stop: the event and the matching outcome.
pub(crate) fn stopped(
    step: u64,
    checkpoint: Option<PathBuf>,
    sink: &mut dyn FnMut(TrainEvent),
) -> RunOutcome {
    sink(TrainEvent::Stopped {
        step,
        checkpoint: checkpoint.clone(),
    });
    RunOutcome::Stopped { step, checkpoint }
}

/// A stand-in trainer that exercises the event pipeline without any ML.
///
/// It runs the configured number of steps, emits a smoothly decaying
/// synthetic loss, checkpoints on the configured cadence, and returns the
/// final adapter path. Everything it "writes" is only reported via events —
/// it performs no disk I/O — so it's safe to run anywhere.
pub struct MockTrainer;

impl Trainer for MockTrainer {
    fn run(
        &mut self,
        config: &TrainConfig,
        stop: &StopSignal,
        sink: &mut dyn FnMut(TrainEvent),
    ) -> Result<RunOutcome> {
        self.validate(config)?;
        let total = config.steps.max(1);
        sink(TrainEvent::Started { total_steps: total });

        let checkpoint_every = config.output.checkpoint_every;
        for step in 1..=total {
            // Synthetic loss: exponential decay toward a noise floor, with a
            // small deterministic wobble so the rendered number looks alive.
            let progress = step as f32 / total as f32;
            let loss = 2.0 * (-3.0 * progress).exp() + 0.02 * (step as f32 * 0.3).sin().abs();
            sink(TrainEvent::Step {
                step,
                loss,
                lr: config.optim.lr_at(step, total),
            });

            let stopping = step < total && stop.is_requested();
            if stopping || (checkpoint_every > 0 && step % checkpoint_every == 0) {
                let path = config
                    .output
                    .dir
                    .join(format!("checkpoint-{step}.safetensors"));
                sink(TrainEvent::Checkpoint {
                    step,
                    path: path.clone(),
                });
                if stopping {
                    return Ok(stopped(step, Some(path), sink));
                }
            }
        }

        let adapter_path = config
            .output
            .dir
            .join(format!("{}.safetensors", config.output.name));
        sink(TrainEvent::Finished {
            adapter_path: adapter_path.clone(),
        });
        Ok(RunOutcome::Finished(adapter_path))
    }
}

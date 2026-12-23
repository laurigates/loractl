//! The real, burn-backed trainer.
//!
//! [`BurnTrainer`] is the milestone-2 (#1) replacement for
//! [`MockTrainer`](crate::MockTrainer): it trains the LoRA factors of a
//! [`LoraMlp`] classifier with real autodiff, a real optimizer, and a real
//! cross-entropy loss, then writes an honest burn-native record to disk. It
//! satisfies the same [`Trainer`] contract, so the CLI swaps it in by changing a
//! single constructor line — the whole point of the event abstraction.
//!
//! **Compute backend (M7, #18).** The training loop is generic over
//! `B: AutodiffBackend`; [`BurnTrainer::train`](Trainer::train) is a thin
//! runtime dispatcher that reads [`config.compute.backend`](crate::ComputeConfig)
//! and calls the monomorphized [`run_training`] for the selected backend. The
//! `ndarray` (CPU) arm is always compiled and is the default, so `cargo test`
//! and CI stay offline; the `wgpu`/`cuda`/`tch` arms are `#[cfg]`-gated on their
//! cargo features and a `#[cfg(not(...))]` arm fails loudly when a config selects
//! a backend this binary was not built with (never a silent CPU fallback).
//! Because selection flows through the config *into* the trainer, the front-end
//! trainer-construction seams do not change at all — the event abstraction is
//! over-satisfied.
//!
//! **Default run — synthetic demo.** With no `mnist` feature (or any
//! `model.base` other than `"mnist"`), the trainer fabricates a seeded,
//! in-memory Gaussian-blob classification set and trains on it. This keeps the
//! default `cargo test` / `loractl train` fully offline, fast, and dependency-
//! light while still exercising the *real* training loop (loss genuinely
//! decreases). It emits one honest [`Warning`](TrainEvent::Warning) saying so.
//!
//! **`--features mnist` + `model.base = "mnist"`.** The trainer instead loads
//! the real MNIST dataset (flattened, normalized) and trains the same LoRA-MLP
//! on it. That path pulls a networked dataset downloader, so it is strictly
//! opt-in and never part of the default build.
//!
//! **Task dispatch (M8, #19).** `config.task` selects the training objective
//! *inside* the backend-generic [`run_training`] — never around the
//! feature-gated backend ladder, which would double its `#[cfg]` arms.
//! `classification` (the default) is the M2 demo above; `flow-matching` trains
//! the same `LoraMlp` shape as a rectified-flow *velocity net* on a synthetic
//! latent toy — input `concat[x_t, t]`, output = predicted `v`, plain MSE
//! against `ε − x_0` — with all flow math routed through the golden-pinned
//! [`crate::flow`] helpers (see [`flow_batches`]). Unsupported combinations
//! (flow + `sample_every > 0`) are rejected up front in
//! [`BurnTrainer::train`](Trainer::train), before the backend match.
//!
//! **Honest I/O.** Checkpoints and the final adapter are written as
//! adapter-only `.safetensors` files via [`crate::adapter::save_adapter`] —
//! only the trainable LoRA factors are persisted; the frozen base is
//! regenerated deterministically at load time from the run's seed. See the
//! [`adapter`](crate::adapter) module docs for the tensor-naming scheme and
//! why a JSON sidecar carries the reconstruction metadata. This is milestone
//! 4 (#3): the interoperable-format adapter I/O milestone 2's `.mpk` stopgap
//! deferred.
//!
//! **Validation samples.** When `config.output.sample_every > 0`, every N
//! steps the trainer runs one deterministic forward pass (see
//! [`crate::sample`]) on a FIXED probe input and writes the result to
//! `sample-{step}.json`, emitting [`TrainEvent::Sample`]. Using the same
//! fixed probe across every periodic sample within a run is deliberate: it
//! lets you watch one input's prediction/logits evolve as training
//! progresses across the successive `sample-{step}.json` files.
//!
//! **Invariant.** This module imports only `burn`/`anyhow`/`serde_json`/`std`,
//! never `clap`, and never writes to stdout/stderr — all progress flows
//! through the `&mut dyn FnMut(TrainEvent)` sink.

use crate::adapter;
use crate::config::{BackendKind, FlowConfig, Precision, Quant, ShiftMode, TaskKind, TrainConfig};
use crate::event::TrainEvent;
use crate::flow;
use crate::model::LoraMlp;
use crate::sample;
use crate::train::Trainer;
use anyhow::{Context, Result};
use burn::backend::Autodiff;
use burn::backend::ndarray::{NdArray, NdArrayDevice};
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Distribution, ElementConversion, Int, Tensor, TensorData};
use std::path::PathBuf;

#[cfg(feature = "cuda")]
use burn::backend::{Cuda, cuda::CudaDevice};
#[cfg(feature = "tch")]
use burn::backend::{LibTorch, libtorch::LibTorchDevice};
#[cfg(feature = "wgpu")]
use burn::backend::{Wgpu, wgpu::WgpuDevice};

/// One training batch: features `[batch, 784]` and integer class labels
/// `[batch]`, on the run's selected backend `B`.
///
/// Public so [`synthetic_run_inputs`] can hand a run's real batches out to the
/// PyTorch reference generator.
pub type Batch<B> = (Tensor<B, 2>, Tensor<B, 1, Int>);

/// One flow-matching training batch: velocity-net input
/// `[batch, FLOW_LATENT_DIM + 1]` (`concat[x_t, t]`) and its v-prediction
/// target `[batch, FLOW_LATENT_DIM]`.
pub type FlowBatch<B> = (Tensor<B, 2>, Tensor<B, 2>);

/// Flattened MNIST-shaped input width (28×28).
const INPUT_DIM: usize = 784;
/// Hidden width of the frozen random-feature projection.
const HIDDEN_DIM: usize = 256;
/// Number of classes (MNIST digits, and the synthetic demo mirrors it).
const NUM_CLASSES: usize = 10;

/// Latent width of the synthetic flow-matching toy (M8, #19). The velocity
/// net's input is one column wider (`concat[x_t, t]`) and its output is this
/// wide (the predicted velocity). Duplicated in `tests/flow_convergence.rs`
/// with a MUST-match comment.
const FLOW_LATENT_DIM: usize = 16;
/// Hidden width of the flow velocity net's frozen random-feature projection.
const FLOW_HIDDEN: usize = 64;
/// Synthetic flow sample count and batch size — 2000/64 = 31 pre-generated
/// batches, cycled by the training loop (mirrors the classification demo's
/// `synthetic_batches` sizing).
const FLOW_SAMPLES: usize = 2_000;
/// Batch size of the synthetic flow toy.
const FLOW_BATCH_SIZE: usize = 64;

/// Fixed seed for every periodic validation sample within a run.
///
/// Deliberately NOT derived from `step`: using the SAME probe input for every
/// sample lets you watch the model's prediction/logits on one fixed input
/// evolve across the successive `sample-{step}.json` files as training
/// progresses — that comparison is the actual value of a "validation
/// sample," and it would be lost if each sample used a different input.
const VALIDATION_SAMPLE_SEED: u64 = 0;

/// A real LoRA trainer built on burn's autodiff backend.
///
/// Unit struct, like [`MockTrainer`](crate::MockTrainer) — constructed as
/// `BurnTrainer` and driven through the [`Trainer`] trait. It stays a concrete
/// (non-generic) type so `Trainer` remains object-safe (loractl-api boxes it as
/// `Box<dyn Trainer>`); the compute backend is selected at run time inside
/// [`train`](Trainer::train), not baked into the type.
pub struct BurnTrainer;

impl Trainer for BurnTrainer {
    fn validate(&self, config: &TrainConfig) -> Result<()> {
        config.validate()?;
        // `config.rs` carries no `deny_unknown_fields`, so a knob this trainer
        // merely ignored would be the schema's quietest failure: the synthetic
        // and MNIST tasks have no captions, so there is nothing to drop.
        for (key, rate) in [
            ("caption_dropout_rate", config.dataset.caption_dropout_rate),
            (
                "caption_tag_dropout_rate",
                config.dataset.caption_tag_dropout_rate,
            ),
        ] {
            if rate > 0.0 {
                anyhow::bail!(
                    "dataset.{key} = {rate} has no effect on this trainer — the \
                     synthetic/MNIST tasks have no captions to drop. It applies to the diffusion \
                     (image + caption) trainer only; set it to 0"
                );
            }
        }
        if config.task == TaskKind::FlowMatching && config.output.sample_every > 0 {
            anyhow::bail!(
                "validation sampling (output.sample_every = {}) is classification-specific — \
                 the flow-matching task trains a velocity net with no classifier sample path; \
                 set output.sample_every to 0",
                config.output.sample_every
            );
        }
        // The resolution-dependent shift (#84) needs an image-token count,
        // which only the diffusion trainer's latent batches carry — the
        // synthetic flow toy has no resolution. Fail loudly rather than
        // silently fall back to the constant shift.
        if config.task == TaskKind::FlowMatching && config.flow.shift_mode == ShiftMode::Resolution
        {
            anyhow::bail!(
                "flow.shift_mode: resolution derives the shift from the image-token count, \
                 which the synthetic flow toy does not have — it applies to the diffusion \
                 trainer only; set flow.shift_mode to constant"
            );
        }
        // Frozen-base int8 quantization (#96) applies only to the diffusion
        // trainer's ~12.8B MMDiT base — the synthetic/MNIST LoRA-MLP here has
        // no frozen base worth quantizing. Fail loudly rather than silently
        // ignore the knob.
        if config.compute.quant != Quant::None {
            anyhow::bail!(
                "compute.quant = {:?} applies to the diffusion trainer's frozen base, not the \
                 synthetic/MNIST trainer; set compute.quant to none",
                config.compute.quant
            );
        }
        Ok(())
    }

    fn train(&mut self, config: &TrainConfig, sink: &mut dyn FnMut(TrainEvent)) -> Result<PathBuf> {
        // Config validation FIRST — deliberately BEFORE the backend match, so
        // it is compiled once (not per backend arm) and an invalid combination
        // fails identically on every backend: before `B::seed`, before any
        // TrainEvent reaches the sink, before any filesystem I/O.
        self.validate(config)?;

        // Runtime dispatch over the config-selected backend. The ndarray arm is
        // always compiled; each GPU arm is `#[cfg]`-gated and paired with a
        // `#[cfg(not(...))]` arm that bails loudly (never a silent CPU
        // fallback) when the feature is absent.
        match config.compute.backend {
            BackendKind::Ndarray => {
                if config.compute.device != 0 {
                    sink(TrainEvent::Warning {
                        message: format!(
                            "ndarray (CPU) backend ignores device index {}; running on CPU",
                            config.compute.device
                        ),
                    });
                }
                require_f32(config, "ndarray")?;
                let device = NdArrayDevice::default();
                dispatch_checkpointing::<NdArray>(config, device, sink)
            }
            #[cfg(feature = "wgpu")]
            BackendKind::Wgpu => {
                let device = wgpu_device(config.compute.device);
                match config.compute.precision {
                    Precision::F32 => dispatch_checkpointing::<Wgpu>(config, device, sink),
                    Precision::F16 => {
                        dispatch_checkpointing::<Wgpu<burn::tensor::f16>>(config, device, sink)
                    }
                    Precision::Bf16 => anyhow::bail!(
                        "compute.precision = bf16 is only supported on the candle backend \
                         (selected backend: wgpu — burn-wgpu has no bf16 support)"
                    ),
                }
            }
            #[cfg(not(feature = "wgpu"))]
            BackendKind::Wgpu => anyhow::bail!(
                "config selected the 'wgpu' backend but this binary was built without it; \
                 rebuild with `--features wgpu` (Metal on macOS, Vulkan/DX12 elsewhere)"
            ),
            // The synthetic demo has no need for candle's Metal kernels —
            // it exists for the M14 diffusion trainer. Wire it here if a
            // use case appears; a silent fallback is never an option.
            BackendKind::Candle => anyhow::bail!(
                "the candle backend is wired for the diffusion trainer only; \
                 use ndarray or wgpu for the synthetic/mnist demo"
            ),
            #[cfg(feature = "cuda")]
            BackendKind::Cuda => {
                require_f32(config, "cuda")?;
                let device = CudaDevice::new(config.compute.device);
                dispatch_checkpointing::<Cuda>(config, device, sink)
            }
            #[cfg(not(feature = "cuda"))]
            BackendKind::Cuda => anyhow::bail!(
                "config selected the 'cuda' backend but this binary was built without it; \
                 rebuild with `--features cuda` on a Linux+NVIDIA host (CUDA toolkit \
                 required). cuda is not runnable on macOS"
            ),
            #[cfg(feature = "tch")]
            BackendKind::Tch => {
                require_f32(config, "tch")?;
                let device = tch_device(config.compute.device);
                dispatch_checkpointing::<LibTorch>(config, device, sink)
            }
            #[cfg(not(feature = "tch"))]
            BackendKind::Tch => anyhow::bail!(
                "config selected the 'tch' backend but this binary was built without it; \
                 rebuild with `--features tch` (a linked libtorch binary is required)"
            ),
        }
    }
}

/// Reject `precision: f16` on backends that don't wire it — loudly, per the
/// M7 no-silent-fallback rule. Only wgpu carries a verified f16 path (Metal
/// on the dev machine); cuda/tch f16 stays unwired until it can be verified
/// on real hardware rather than shipped blind.
fn require_f32(config: &TrainConfig, backend: &str) -> Result<()> {
    if config.compute.precision != Precision::F32 {
        anyhow::bail!(
            "compute.precision = f16 is only supported on the wgpu backend \
             (selected backend: {backend}); set compute.precision to f32 or \
             switch compute.backend to wgpu"
        );
    }
    Ok(())
}

/// The M13 gradient-checkpointing dispatch: wrap the chosen inner backend in
/// [`Autodiff`] with either the default stored-activation strategy or burn's
/// `BalancedCheckpointing` (recompute during backward — numerically identical,
/// substantially less activation memory, slower per step).
///
/// The checkpointing branch announces itself through the event stream (the
/// same advisory channel as the ndarray device-index notice). That is the
/// knob's ONLY observable effect besides its memory profile — recomputation
/// is bit-identical by design — so the advisory doubles as the proof, in
/// tests and in real runs alike, that the flag reached the dispatch rather
/// than dying somewhere in the config plumbing.
fn dispatch_checkpointing<B: burn::tensor::backend::Backend>(
    config: &TrainConfig,
    device: B::Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<PathBuf> {
    use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
    if config.compute.grad_checkpointing {
        sink(TrainEvent::Warning {
            message: "activation checkpointing enabled (BalancedCheckpointing): \
                      lower memory, slower steps, identical numerics"
                .into(),
        });
        run_training::<Autodiff<B, BalancedCheckpointing>>(config, device, sink)
    } else {
        run_training::<Autodiff<B>>(config, device, sink)
    }
}

/// Build the wgpu device for `index`.
///
/// Index `0` maps to `WgpuDevice::default()` — the auto-selected best GPU, which
/// on Apple Silicon is the single Metal GPU. This is the ONLY path verified on
/// the dev machine.
#[cfg(feature = "wgpu")]
fn wgpu_device(index: usize) -> WgpuDevice {
    if index == 0 {
        WgpuDevice::default()
    } else {
        // NOTE (unverified on this Mac): the Apple GPU is integrated (unified
        // memory), so `DiscreteGpu(index)` is correct only on an x86 host with
        // discrete GPUs. A non-zero index on Apple Silicon is host-dependent and
        // untested — index 0 (the default GPU) is the supported path.
        WgpuDevice::DiscreteGpu(index)
    }
}

/// Build the libtorch device for `index`.
///
/// UNVERIFIED on this Mac: libtorch is not linked here. `Cuda(index)` is the
/// NVIDIA mapping; `LibTorchDevice::Mps` would be the Apple path if a
/// libtorch-with-MPS build were linked. Validate the exact mapping on target
/// hardware before relying on the `tch` backend.
#[cfg(feature = "tch")]
fn tch_device(index: usize) -> LibTorchDevice {
    LibTorchDevice::Cuda(index)
}

/// Run one training job on the given backend `B` and device, driving the
/// whole event → I/O pipeline. Generic over `B: AutodiffBackend` so the same
/// pipeline runs on ndarray, wgpu, cuda, or tch.
///
/// Does the task-independent setup (seed, `Started`, output dir), then
/// dispatches on `config.task` — the task branch lives INSIDE this generic
/// fn, never around the feature-gated backend ladder in
/// [`BurnTrainer::train`](Trainer::train), which would double its `#[cfg]`
/// arms.
///
/// The seed → construct → data-generation ordering is preserved intact and is
/// backend-independent — see `.claude/rules/burn-lazy-param-init.md`:
/// `B::seed` runs first, then [`LoraMlp::new`] force-materializes the frozen
/// base, then `select_batches`/[`flow_batches`] draw the synthetic data.
fn run_training<B: AutodiffBackend>(
    config: &TrainConfig,
    device: B::Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<PathBuf> {
    // Seed FIRST — before the model's Kaiming init of `lora_a` and before any
    // synthetic data is drawn — so a run is fully reproducible.
    B::seed(&device, config.seed);

    let total = config.steps.max(1);
    sink(TrainEvent::Started { total_steps: total });

    // Ensure the output dir exists so checkpoint/finish records can be
    // written — the trainer owns its own honest I/O.
    std::fs::create_dir_all(&config.output.dir)
        .with_context(|| format!("creating output dir {}", config.output.dir.display()))?;

    match config.task {
        TaskKind::Classification => run_classification::<B>(config, device, sink),
        TaskKind::FlowMatching => run_flow_matching::<B>(config, device, sink),
    }
}

/// Reproduce the *initial state* of a default synthetic classification run —
/// the model exactly as [`run_classification`] constructs it, and the batches
/// it will train on — without running a single step (#49 H9).
///
/// This exists so the loss golden in `tests/burn_trainer_reference.rs` can be
/// a genuine **PyTorch** golden rather than a burn self-recording. The obstacle
/// is that both the frozen base and the synthetic data come out of burn's
/// seeded RNG (a ChaCha-based `StdRng`), which PyTorch cannot reproduce — so
/// the reference generator cannot *derive* the run's inputs, it has to be
/// *given* them. `examples/dump_synthetic_run.rs` calls this, writes the
/// tensors to disk, and `reference/burn_trainer_reference.py` replays the same
/// training loop over them in torch. See `just burn-trainer-reference`.
///
/// **The RNG ordering here is the contract, not a detail** (see
/// `.claude/rules/burn-lazy-param-init.md`): seed → construct (frozen base
/// materializes eagerly) → draw the batches → *only then* touch the LoRA
/// factors, whose lazy Kaiming draw in the real loop happens at the first
/// `forward()`, i.e. after the data. Reorder any of that and the reference is
/// fed weights the trainer never had. It is not asserted here — it is asserted
/// by the golden test itself: if this drifts from [`run_classification`], the
/// torch-replayed losses stop matching the trainer's emitted losses and the
/// test goes red.
pub fn synthetic_run_inputs<B: Backend>(
    config: &TrainConfig,
    device: &B::Device,
) -> (LoraMlp<B>, Vec<Batch<B>>) {
    B::seed(device, config.seed);

    let rank = config.lora.rank.max(1) as usize;
    let model = LoraMlp::<B>::new(
        INPUT_DIM,
        HIDDEN_DIM,
        NUM_CLASSES,
        rank,
        config.lora.alpha as f64,
        config.lora.dropout as f64,
        device,
    );

    let batches = select_batches::<B>(config, device, &mut |_| {});

    // Force the lazily-initialized LoRA factors to draw HERE — the same point
    // in the RNG stream where the training loop's first `forward()` would draw
    // them (after the batches), and in the same order the forward touches them
    // (`lora_a` then `lora_b`; `lora_b` is zero-init and draws nothing).
    let _ = model.fc2.lora_a.weight.val();
    let _ = model.fc2.lora_b.weight.val();

    (model, batches)
}

/// Train the LoRA-MLP classifier (the M2 demo / opt-in MNIST path) — the
/// former tail of [`run_training`], unchanged apart from the rename.
fn run_classification<B: AutodiffBackend>(
    config: &TrainConfig,
    device: B::Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<PathBuf> {
    let total = config.steps.max(1);
    let rank = config.lora.rank.max(1) as usize;
    let mut model = LoraMlp::<B>::new(
        INPUT_DIM,
        HIDDEN_DIM,
        NUM_CLASSES,
        rank,
        config.lora.alpha as f64,
        config.lora.dropout as f64,
        &device,
    );

    let batches = select_batches::<B>(config, &device, sink);

    // No resume on this path, deliberately (#180). `config.resume` is read by
    // `DiffusionTrainer` only, and this loop always starts at step 1 even when
    // `output.dir` already holds an adapter. Three reasons, none of them
    // "nobody got to it":
    //
    // 1. What this path writes is the burn-native snapshot (`crate::adapter`),
    //    not the kohya export the diffusion resume round-trips — a different
    //    format with a different reconstruction contract.
    // 2. `adapter::load_adapter` regenerates the FROZEN base from the seed, and
    //    `.claude/rules/burn-lazy-param-init.md` records that burn 0.21's lazy
    //    `Param` init makes that depend on the RNG *history*, not the seed
    //    alone. A warm start here would silently reconstruct a different frozen
    //    base and train on top of it.
    // 3. `metadata:` is documented as a no-op on this path
    //    (`config.rs`'s `MetadataConfig`), so there is no `ss_steps` to honour
    //    — resume would have nothing to key its step counter on.
    //
    // These runs are the synthetic/MNIST demos: seconds to minutes, where
    // restarting costs nothing and a silently-wrong warm start costs a
    // debugging session. Pinned by `tests/resume.rs`.
    //
    // AdamW (decoupled weight decay) so `optim.weight_decay` is honored; at the
    // default `0.0` this is numerically identical to plain Adam, so the numerics
    // goldens are unaffected. `AdamWConfig`'s own default decay is 1e-4, so we
    // always set it explicitly from config.
    let mut optim = AdamWConfig::new()
        .with_weight_decay(config.optim.weight_decay as f32)
        .init::<B, LoraMlp<B>>();
    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let checkpoint_every = config.output.checkpoint_every;
    let sample_every = config.output.sample_every;

    for step in 1..=total {
        // #212: the scheduled rate for this global step (== `optim.lr` by default).
        let lr = config.optim.lr_at(step, total);
        let (x, y) = &batches[(step as usize - 1) % batches.len()];
        let logits = model.forward(x.clone());
        let loss = loss_fn.forward(logits, y.clone());
        // Read the loss BEFORE `backward()` consumes the graph — this order
        // must match the PyTorch reference's record-before-step ordering.
        // `.elem()` converts `B::FloatElem` to `f32` so this compiles for any
        // backend (a concrete `AB` would let `into_scalar()` yield `f32`
        // directly, but the generic `B::FloatElem` is not provably `f32`).
        let loss_value: f32 = loss.clone().into_scalar().elem();
        sink(TrainEvent::Step {
            step,
            loss: loss_value,
            lr,
        });

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        // `step` consumes the module and returns a new one — must reassign.
        model = optim.step(lr, model, grads);

        let want_checkpoint = checkpoint_every > 0 && step % checkpoint_every == 0;
        let want_sample = sample_every > 0 && step % sample_every == 0;
        if want_checkpoint || want_sample {
            // Compute the eval-mode snapshot once and reuse it for both
            // writes below — `.valid()` clones the whole model.
            let valid_model = model.valid();

            if want_checkpoint {
                let path = config
                    .output
                    .dir
                    .join(format!("checkpoint-{step}.safetensors"));
                adapter::save_adapter(&valid_model, &path, config.seed, config.task)
                    .with_context(|| format!("writing checkpoint at step {step}"))?;
                sink(TrainEvent::Checkpoint { step, path });
            }

            if want_sample {
                let sample_out = sample::run_sample(&valid_model, VALIDATION_SAMPLE_SEED, &device)
                    .with_context(|| format!("running validation sample at step {step}"))?;
                let sample_path = config.output.dir.join(format!("sample-{step}.json"));
                let report = serde_json::json!({
                    "step": step,
                    "predicted_class": sample_out.predicted_class,
                    "logits": sample_out.logits,
                });
                let report_json = serde_json::to_string_pretty(&report)
                    .context("serializing validation sample")?;
                std::fs::write(&sample_path, report_json)
                    .with_context(|| format!("writing sample at step {step}"))?;
                sink(TrainEvent::Sample {
                    step,
                    path: sample_path,
                });
            }
        }
    }

    // Write the final adapter honestly, then report the path that exists.
    let adapter_path = config
        .output
        .dir
        .join(&config.output.name)
        .with_extension("safetensors");
    adapter::save_adapter(&model.valid(), &adapter_path, config.seed, config.task)
        .with_context(|| format!("writing final adapter to {}", adapter_path.display()))?;
    sink(TrainEvent::Finished {
        adapter_path: adapter_path.clone(),
    });
    Ok(adapter_path)
}

/// Train the LoRA readout of a [`LoraMlp`] *velocity net* on the synthetic
/// rectified-flow toy (M8, #19).
///
/// The velocity net IS the [`LoraMlp`] shape at flow dims — input
/// `concat[x_t, t]` (`FLOW_LATENT_DIM + 1` wide), frozen random-feature
/// projection, LoRA readout predicting `v ∈ ℝ^FLOW_LATENT_DIM`. ReLU is
/// hidden-only, so the linear readout handles negative velocities, and
/// checkpointing/adapter save-load (sidecar carries the dims and the task)
/// plus the eager frozen-param materialization are all inherited unchanged.
///
/// The loss is plain MSE against [`flow::velocity_target`] with weighting
/// ≡ 1.0: the logit-normal scheme's `t/(1−t)` emphasis is delivered by the
/// *sampling density* ([`flow::sample_timesteps`]), and a multiplicative loss
/// weight on top would double-count it.
fn run_flow_matching<B: AutodiffBackend>(
    config: &TrainConfig,
    device: B::Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<PathBuf> {
    sink(TrainEvent::Warning {
        message: "M8 flow-matching trains a synthetic latent-velocity toy (rectified-flow \
                  v-prediction); model.base and dataset.path are unused — real image-latent \
                  ingestion arrives with the Krea 2 stack (M9–M12)."
            .into(),
    });

    let total = config.steps.max(1);
    let rank = config.lora.rank.max(1) as usize;
    // Constructed BEFORE `flow_batches` so the frozen params' eager
    // materialization stays pinned right after `B::seed` — the same RNG
    // ordering contract as the classification path (see
    // `.claude/rules/burn-lazy-param-init.md`).
    let mut model = LoraMlp::<B>::new(
        FLOW_LATENT_DIM + 1,
        FLOW_HIDDEN,
        FLOW_LATENT_DIM,
        rank,
        config.lora.alpha as f64,
        config.lora.dropout as f64,
        &device,
    );

    let batches = flow_batches::<B>(
        FLOW_SAMPLES / FLOW_BATCH_SIZE,
        FLOW_BATCH_SIZE,
        config.flow,
        &device,
    );

    // AdamW (decoupled weight decay); see the note in `run_classification`.
    let mut optim = AdamWConfig::new()
        .with_weight_decay(config.optim.weight_decay as f32)
        .init::<B, LoraMlp<B>>();
    let checkpoint_every = config.output.checkpoint_every;

    for step in 1..=total {
        // #212: the scheduled rate for this global step (== `optim.lr` by default).
        let lr = config.optim.lr_at(step, total);
        let (input, target) = &batches[(step as usize - 1) % batches.len()];
        let pred = model.forward(input.clone());
        let diff = pred - target.clone();
        // Plain MSE, identical to the golden's ((pred - v)**2).mean().
        let loss = diff.clone().mul(diff).mean();
        // Read the loss BEFORE `backward()` consumes the graph — this order
        // must match the PyTorch reference's record-before-step ordering.
        // `.elem()` converts `B::FloatElem` to `f32` for any backend.
        let loss_value: f32 = loss.clone().into_scalar().elem();
        sink(TrainEvent::Step {
            step,
            loss: loss_value,
            lr,
        });

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        // `step` consumes the module and returns a new one — must reassign.
        model = optim.step(lr, model, grads);

        if checkpoint_every > 0 && step % checkpoint_every == 0 {
            let path = config
                .output
                .dir
                .join(format!("checkpoint-{step}.safetensors"));
            adapter::save_adapter(&model.valid(), &path, config.seed, config.task)
                .with_context(|| format!("writing checkpoint at step {step}"))?;
            sink(TrainEvent::Checkpoint { step, path });
        }
    }

    // Write the final adapter honestly, then report the path that exists.
    let adapter_path = config
        .output
        .dir
        .join(&config.output.name)
        .with_extension("safetensors");
    adapter::save_adapter(&model.valid(), &adapter_path, config.seed, config.task)
        .with_context(|| format!("writing final adapter to {}", adapter_path.display()))?;
    sink(TrainEvent::Finished {
        adapter_path: adapter_path.clone(),
    });
    Ok(adapter_path)
}

/// Build the synthetic rectified-flow training set (M8, #19).
///
/// The data distribution is a point mass: `x_0 ≡ c`, a FIXED constant vector
/// (`c[i] = ±1.5` alternating; no RNG). With `x_0` deterministic, `ε` is a
/// function of `(x_t, t)`, so `E[v | x_t, t] = (x_t − c)/t` exactly — the
/// irreducible conditional-variance floor is zero and any loss-ratio drop is
/// attributable purely to learning. (The model's own representational floor —
/// frozen random features + low-rank readout — remains nonzero, which is why
/// the convergence gate is a loss *ratio*, never an absolute near-zero loss.)
///
/// Per batch: `ε ~ N(0, I)` from the seeded device RNG, `t` from
/// [`flow::sample_timesteps`] (logit-normal + shift), then — MANDATORILY —
/// `x_t` from [`flow::interpolate`] and the target from
/// [`flow::velocity_target`]: routing through the golden-pinned helpers,
/// never inline `ε − c` arithmetic, is what keeps the sign conventions from
/// silently flipping here. The `t` column appended to the input is the SAME
/// shifted `t` tensor fed to `interpolate`.
///
/// Public (not `pub(crate)`) so the sign-pinning identity test in
/// `tests/flow_convergence.rs` can assert those conventions on real output —
/// the toy is exactly sign-symmetric, so the convergence gate alone cannot
/// see a flip.
pub fn flow_batches<B: Backend>(
    n_batches: usize,
    batch_size: usize,
    flow_cfg: FlowConfig,
    device: &B::Device,
) -> Vec<FlowBatch<B>> {
    // x_0 ≡ c, tiled to [batch, FLOW_LATENT_DIM] — fixed and RNG-free.
    let c: Vec<f32> = (0..FLOW_LATENT_DIM)
        .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
        .collect();
    let tiled: Vec<f32> = c
        .iter()
        .copied()
        .cycle()
        .take(batch_size * FLOW_LATENT_DIM)
        .collect();
    let x0 = Tensor::<B, 2>::from_data(
        TensorData::new(tiled, [batch_size, FLOW_LATENT_DIM]),
        device,
    );

    let n_batches = n_batches.max(1);
    let mut batches = Vec::with_capacity(n_batches);
    for _ in 0..n_batches {
        let eps = Tensor::<B, 2>::random(
            [batch_size, FLOW_LATENT_DIM],
            Distribution::Normal(0.0, 1.0),
            device,
        );
        let t = flow::sample_timesteps::<B>(batch_size, flow_cfg, device);
        let x_t = flow::interpolate(x0.clone(), eps.clone(), t.clone());
        let target = flow::velocity_target(x0.clone(), eps);
        let t_col: Tensor<B, 2> = t.unsqueeze_dim(1);
        let input = Tensor::cat(vec![x_t, t_col], 1);
        batches.push((input, target));
    }
    batches
}

/// Pick the training data for this run and emit the honest [`Warning`] that
/// explains which path was taken.
///
/// Default: a seeded synthetic classification set (offline, fast). With the
/// `mnist` feature *and* `model.base == "mnist"`: the real MNIST dataset.
/// Generic over `B: Backend` (the weaker bound — data building needs no
/// autodiff), instantiated with the run's autodiff backend.
///
/// [`Warning`]: TrainEvent::Warning
fn select_batches<B: Backend>(
    config: &TrainConfig,
    device: &B::Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Vec<Batch<B>> {
    #[cfg(feature = "mnist")]
    if config.model.base == "mnist" {
        // The one genuinely slow stretch on this trainer: the first run
        // downloads the MNIST archives, and even a warm run decodes 6k
        // images before step 1. The synthetic path is milliseconds and gets
        // no phase — a `Phase` per trivially-fast setup step is noise.
        sink(TrainEvent::Phase {
            name: crate::event::PhaseName::Dataset,
            detail: "loading the MNIST training split (downloads on first run)".into(),
            counters: None,
        });
        let batches = mnist_batches::<B>(device, 64, 6_000);
        sink(TrainEvent::Phase {
            name: crate::event::PhaseName::Dataset,
            detail: format!("MNIST ready — {} batches", batches.len()),
            counters: None,
        });
        return batches;
    }

    #[cfg(not(feature = "mnist"))]
    if config.model.base == "mnist" {
        sink(TrainEvent::Warning {
            message: "model.base=\"mnist\" requested but the crate was built without \
                      --features mnist; falling back to the synthetic demo."
                .into(),
        });
    }

    sink(TrainEvent::Warning {
        message: "M2 BurnTrainer trains a synthetic LoRA-MLP classifier demo; real \
                  base-model + image-dataset ingestion arrives in a later milestone. \
                  Build with --features mnist and set model.base=\"mnist\" to train on MNIST."
            .into(),
    });
    synthetic_batches::<B>(device, NUM_CLASSES, 2_000, 64)
}

/// Build a seeded synthetic classification set of Gaussian blobs.
///
/// Each class gets a random centroid (scaled out so classes are well separated);
/// samples are centroid + unit Gaussian noise. Labels cycle through the classes
/// so every batch is class-balanced. Uses burn's now-seeded RNG, so the whole
/// set is reproducible for a given seed.
fn synthetic_batches<B: Backend>(
    device: &B::Device,
    n_classes: usize,
    samples: usize,
    batch_size: usize,
) -> Vec<Batch<B>> {
    // Centroids `[n_classes, INPUT_DIM]`, pushed apart by the ×3 scale so the
    // task is separable and the LoRA readout converges decisively.
    let centroids = Tensor::<B, 2>::random(
        [n_classes, INPUT_DIM],
        Distribution::Normal(0.0, 1.0),
        device,
    )
    .mul_scalar(3.0);

    let n_batches = (samples / batch_size).max(1);
    let mut batches = Vec::with_capacity(n_batches);
    for b in 0..n_batches {
        let labels: Vec<i64> = (0..batch_size)
            .map(|j| ((b * batch_size + j) % n_classes) as i64)
            .collect();
        let idx = Tensor::<B, 1, Int>::from_data(TensorData::new(labels, [batch_size]), device);
        let centers = centroids.clone().select(0, idx.clone());
        let noise = Tensor::<B, 2>::random(
            [batch_size, INPUT_DIM],
            Distribution::Normal(0.0, 1.0),
            device,
        );
        batches.push((centers + noise, idx));
    }
    batches
}

/// Build training batches from the real MNIST training split (opt-in).
///
/// Flattens each 28×28 image to a 784-vector, normalizes pixels to `[0, 1]`, and
/// packs into fixed-size batches with `i64` labels. `cap` bounds how many samples
/// are used so an opt-in run stays short. Requires the `mnist` feature (which
/// pulls a networked dataset downloader).
#[cfg(feature = "mnist")]
fn mnist_batches<B: Backend>(device: &B::Device, batch_size: usize, cap: usize) -> Vec<Batch<B>> {
    use burn::data::dataset::Dataset;

    let dataset = burn::data::dataset::vision::MnistDataset::train();
    let n = dataset.len().min(cap);
    let mut batches = Vec::new();
    let mut i = 0;
    while i < n {
        let end = (i + batch_size).min(n);
        let rows = end - i;
        let mut features = Vec::with_capacity(rows * INPUT_DIM);
        let mut labels = Vec::with_capacity(rows);
        for idx in i..end {
            let item = dataset.get(idx).expect("index within dataset length");
            for row in item.image.iter() {
                for &px in row.iter() {
                    features.push(px / 255.0);
                }
            }
            labels.push(item.label as i64);
        }
        let x = Tensor::<B, 2>::from_data(TensorData::new(features, [rows, INPUT_DIM]), device);
        let y = Tensor::<B, 1, Int>::from_data(TensorData::new(labels, [rows]), device);
        batches.push((x, y));
        i = end;
    }
    batches
}

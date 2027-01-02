//! `loractl-core` — the training pipeline behind loractl.
//!
//! This crate is deliberately free of CLI and I/O-presentation concerns. It
//! defines the pipeline's contract and the ML building blocks behind it:
//!
//! - [`TrainConfig`] — the run's declarative schema (deserialized from YAML).
//! - [`TrainEvent`] — the stream a trainer emits as it works.
//! - [`Trainer`] — the contract a concrete backend implements.
//! - [`LoraLinear`] — the frozen-base, low-rank adapter a real trainer learns.
//! - [`LoraAdapters`] — a name-keyed set of low-rank deltas injected across a
//!   base module tree (milestone 6), with a kohya-ss [`export`] path.
//! - [`LoraMlp`] — the tiny LoRA-adapted classifier the real trainer trains.
//! - [`BurnTrainer`] — the real, burn-backed trainer (milestone 2).
//! - [`Gpt2`] — a hand-built GPT-2 that loads real HF safetensors weights,
//!   with forward-pass parity vs. PyTorch (milestone 3).
//! - [`adapter`] — safetensors adapter save/load (milestone 4).
//! - [`sample`] — deterministic sampling from a trained adapter (milestone 4).
//! - [`flow`] — the rectified-flow (flow-matching) objective's math: the
//!   data↔noise interpolation, the v-prediction target, and the logit-normal
//!   + shift timestep sampler (milestone 8).
//! - [`h3_flow`] — MiniMax H3's variant of it: reversed model time and target,
//!   and one shift per stream (#204).
//! - [`h3_layout`] — MiniMax H3's packed `[text | audio | video]` sequence: row
//!   order, modality tags, per-row times and rotary positions (#204).
//! - [`h3_step`] — one MiniMax H3 training step: a loss and the adapter
//!   gradients of one item, in a monolithic and a block-checkpointed form that
//!   agree (#204).
//! - [`QwenVae`] — the Qwen-Image latent VAE (Krea 2's autoencoder): images
//!   ↔ normalized f8/16-channel latents, with encode/decode parity vs.
//!   diffusers (milestone 9).
//! - [`Qwen3VlEncoder`]/[`Qwen3VlConditioner`] — Krea 2's caption
//!   conditioner: a frozen, text-only Qwen3-VL trunk emitting the 12-layer
//!   hidden-state stack the MMDiT cross-attends to (milestone 10).
//! - [`Mmdit`] — the Krea 2 single-stream MMDiT denoiser itself, with forward
//!   parity vs the official implementation and the M6 LoRA attach across its
//!   trunk projections (milestone 11).
//! - [`dataset`] — the image dataset pipeline: kohya-style folder scanning,
//!   aspect-ratio bucketing, and one-time latent/conditioning caching
//!   (milestone 12).
//! - [`DiffusionTrainer`] — the end-to-end Krea 2 LoRA trainer composing all
//!   of the above, exporting ComfyUI-loadable kohya-ss adapters
//!   (milestone 14).
//! - [`image_sample`] — preview images from the adapter while it trains (#221).
//! - [`H3Dit`] — the MiniMax H3 video + audio denoiser in its original weight
//!   layout, in the full and the pruned AdaLN form, with forward parity vs
//!   diffusers on a tiny model (#204). It loads float and int8 ConvRot
//!   checkpoints one tensor at a time, in float or quantized to int8 or int4
//!   on the way in. Not wired into a trainer yet.
//! - [`bench`] — throughput measurement for a real run: the burn-side adapter
//!   over the `loractl-bench` harness, timing a [`Trainer`]'s steps off its
//!   own event stream and reporting `RESULT`/`SANITY`/`MODEL` lines (#110).
//! - [`fp8`] — scaled-fp8 (e4m3fn + `weight_scale`) safetensors loading for
//!   ComfyUI-style Krea-2-Turbo repacks: lazy dequant snapshots feeding the
//!   same apply machinery as a stock checkpoint (milestone 15).
//!
//! The design rule that keeps a GUI honest: **core emits events, the
//! caller renders them.** A trainer never draws a progress bar and never
//! `println!`s. The `loractl` CLI renders events as a terminal progress bar;
//! the `loractl-api` HTTP server serializes the *same* events as SSE/JSON
//! (milestone 5; wire contract in `docs/api/events.md`). Both are just
//! different renderers over one pipeline.
//!
//! ## Compute backend (M7)
//!
//! The trainer's compute backend is selected at run time from
//! [`TrainConfig::compute`] ([`ComputeConfig`]/[`BackendKind`]). `ndarray` (CPU)
//! is always compiled and is the default, so `cargo test` / CI stay offline;
//! GPU backends (`wgpu`, `metal`, `cuda`, `tch`) are opt-in cargo features.
//! [`compute`] turns the config into a device, leaving every front-end seam
//! untouched.

// Core is the pipeline's public contract, and its front-ends read these docs;
// keep every public item documented. `just lint` runs clippy with `-D
// warnings`, so once the existing gaps are filled this warn is effectively a
// hard gate against undocumented additions.
#![warn(missing_docs)]

pub mod accuracy;
mod adamw;
pub mod adapter;
pub mod adapters;
mod atomic_file;
pub mod bench;
pub mod block_ckpt;
pub mod burn_trainer;
pub mod cache_guard;
pub mod captions;
pub mod compute;
pub mod config;
mod convrot;
pub mod dataset;
mod device_watch;
pub mod diffusion_trainer;
mod draws;
pub mod envelope;
pub mod event;
pub mod export;
pub mod flow;
pub mod fp8;
pub mod gpt2;
pub mod h3_dit;
pub mod h3_flow;
pub mod h3_layout;
pub mod h3_step;
pub mod hf;
pub mod history;
pub mod image_sample;
pub mod lora;
mod loss_scale;
pub mod metadata;
pub mod mmdit;
pub mod model;
pub mod probe;
pub mod quant;
pub mod qwen3vl;
pub mod qwen_vae;
pub mod resume;
pub mod sample;
pub mod schedule;
pub mod stop;
pub mod tag_dropout;
pub mod train;
pub mod training_adapter;

pub use adapters::{LoraAdapters, LoraSite, build_adapters};
pub use bench::{StepBench, StepWork};
pub use burn_trainer::BurnTrainer;
pub use config::{
    BackendKind, BucketMode, ComputeConfig, FlowConfig, MetadataConfig, ModelVariant, Precision,
    Quant, ResumeConfig, ScheduleConfig, ScheduleKind, ShiftMode, TaskKind, TrainConfig,
};
pub use diffusion_trainer::DiffusionTrainer;
pub use event::{PhaseCounters, PhaseName, TrainEvent};
pub use export::{ExportFormat, export_adapters, import_adapters};
pub use gpt2::{Gpt2, Gpt2Config, Gpt2Trace};
pub use h3_dit::{H3Dit, H3DitConfig};
pub use history::{RunRecord, read_history};
pub use lora::{LoraDelta, LoraLinear};
pub use metadata::{DatasetFacts, LoraMetadata, RunFacts, build_metadata, read_metadata};
pub use mmdit::{Mmdit, MmditConfig};
pub use model::LoraMlp;
pub use qwen_vae::{QwenVae, QwenVaeConfig};
pub use qwen3vl::{Qwen3VlConditioner, Qwen3VlConfig, Qwen3VlEncoder};
pub use resume::{ResumePlan, ResumeProvenance, optim_sidecar_path, plan_resume};
pub use stop::{RunOutcome, StopSignal};
pub use train::{MockTrainer, Trainer, is_builtin_demo_base, select_trainer};

// Re-exported so `loractl-cli` can name the inference device
// (`sample()` in `cli.rs`) without needing its own direct `burn` dependency —
// keeping the CLI's `Cargo.toml` from having to track burn's version/features
// a second time in lockstep with this crate's.
pub use burn::tensor::Device;
pub use compute::cpu_device;

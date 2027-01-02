//! One MiniMax H3 training step: the loss and the adapter gradients of one
//! item (#204).
//!
//! H3 trains one item per forward. The caption's length places every media
//! row and the denoiser has no attention mask, so two items share a forward
//! only if their layouts are equal ([`crate::h3_layout`]).
//! [`H3StepRows::new`] turns an item and its caller's draws into the rows the
//! denoiser reads and the target they are scored against. [`monolithic_step`]
//! and [`checkpointed_step`] run those rows and return the same loss and
//! gradients (`tests/h3_step.rs`).
//!
//! ## The objective
//!
//! | Quantity | Value |
//! |---|---|
//! | Noise level | the base value shifted at 12, the video stream's `σ` ([`stream_sigmas`]) |
//! | Video rows | the latent noised at the video `σ` ([`noised_sample`]), then patchified |
//! | Audio rows | the caller's noise as it is, or none ([`H3AudioPolicy`]) |
//! | Time of a row | `1 − σ`, unscaled ([`model_time`]), for caption and video rows; 0 for audio rows |
//! | Target | `x₀ − ε` on the video rows ([`data_ward_target`]) |
//! | Loss | the unweighted mean squared error over the video rows |
//!
//! Audio and caption rows are read by the attention and are not scored.
//! Caption rows carry the video time because that is what H3's pipeline gives
//! them: diffusers' `before_denoise.py` (commit `f53d5520`) starts every row
//! at the video time (line 1212).
//!
//! The audio rows hold the caller's noise `ε` as it is. Pure noise is an audio
//! latent at `σ = 1`, so the rows carry model time 0. H3's pipeline gives its
//! generated audio rows the audio scheduler's time at the same step (lines
//! 1214, 1224 to 1226 and 1243), which a step without a soundtrack cannot
//! reproduce: it has no audio `x₀` to noise to that level. Time 0 keeps the
//! rows' content and their time in agreement. Which choice trains the better
//! adapter is not known.
//!
//! The step draws no random numbers. The base value and both noises come from
//! the caller, so a resumed run can repeat them.
//!
//! ## The two forms
//!
//! [`monolithic_step`] is one autodiff graph over the whole forward.
//! [`checkpointed_step`] is [`crate::block_ckpt`]'s two-phase step over H3's
//! blocks: a capture forward on the plain device that keeps each block's
//! input, a small graph over the output layer and the loss, and the reverse
//! sweep that replays one block at a time. The sweep and the per-block adapter
//! subsets are that module's code. The capture forward and the head are
//! written here, because H3's differ from Krea 2's.
//!
//! Every LoRA site of H3 is under `blocks.{i}.`
//! ([`H3DitConfig::injectable_sites`]), so nothing outside the blocks needs a
//! gradient. What a replayed block reads besides its input is computed once,
//! in the capture forward, and enters each graph as a constant: the refined
//! caption rows (inside block 0's input), the timestep signal, the rotary
//! tables and the row indices. Each block projects the timestep signal to its
//! own modulation table inside its replay, as it does in the forward: that is
//! `timesteps × 18·hidden` values from a frozen `Linear`.
//!
//! ## What the checkpointed step holds: a prediction, not a measurement
//!
//! For a sequence of `S` rows, in values (multiply by the bytes of a float):
//!
//! - for the whole step, every block's input: `blocks · S · hidden`;
//! - during one block's replay, that block's interior, of which the largest
//!   tensors are the attention scores and their softmax, `heads · S²` each,
//!   the fused query/key/value projection, `S · 3 · heads · head_dim`, and the
//!   fused SwiGLU projection, `S · 2 · ffn`.
//!
//! burn's autodiff can pin further copies of these (ADR-0005 Addendum 2), so
//! the sum is a floor. At the released widths and `S = 1490` (a 320×320,
//! 39-frame clip with a 160-token caption) in f32 the terms are 1.49 GiB of
//! block inputs, 0.46 GiB per score tensor, 0.12 GiB and 0.16 GiB. Only the
//! score tensors grow with `S²`.

use crate::adapters::LoraAdapters;
use crate::block_ckpt::{adapters_by_block, reverse_sweep};
use crate::compute::cpu_device;
use crate::h3_dit::{H3Dit, H3DitConfig, H3Layout, H3Prepared};
use crate::h3_flow::{data_ward_target, model_time, noised_sample, stream_sigmas};
use crate::h3_layout::{AudioRows, H3SequenceLayout, patchify_video};
use anyhow::{Result, ensure};
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Tensor, TensorData, TensorReadError};

/// What a step puts in the audio rows. Neither choice scores them.
#[derive(Debug, Clone)]
pub enum H3AudioPolicy {
    /// The audio rows a clip of this length has, holding the caller's noise
    /// `[rows, audio_in_channels]` as it is, at model time 0 (`σ = 1`).
    NoiseRows(Tensor<2>),
    /// No audio rows. H3's own pipelines never build this sequence.
    NoRows,
}

/// One training item and the draws of its step.
#[derive(Debug, Clone)]
pub struct H3StepInputs {
    /// The clip's normalized video latent `x₀`, `[c, t, h, w]`.
    pub latents: Tensor<4>,
    /// The video noise `ε`, shaped like `latents`.
    pub noise: Tensor<4>,
    /// The caption's conditioning, `[rows, text_dim]`.
    pub text: Tensor<2>,
    /// The audio rows.
    pub audio: H3AudioPolicy,
    /// The step's base value in `[0, 1]`, before either shift
    /// ([`crate::h3_flow::base_sigma`]).
    pub base: f32,
}

/// The rows of one step, as the denoiser reads them, and their target.
#[derive(Debug, Clone)]
pub struct H3StepRows {
    /// The noised video rows, `[1, rows, video row width]`.
    pub video: Tensor<3>,
    /// The audio rows, `[1, rows, audio_in_channels]`, if the sequence has any.
    pub audio: Option<Tensor<3>>,
    /// The caption rows, `[1, rows, text_dim]`.
    pub text: Tensor<3>,
    /// Where each row sits and the time it carries.
    pub layout: H3Layout,
    /// What the video velocity is scored against, shaped like `video`.
    pub target: Tensor<3>,
}

impl H3StepRows {
    /// Noise an item at its base value and lay it out for `config`'s denoiser.
    ///
    /// # Errors
    ///
    /// If `config` does not pack video in 1×2×2 patches, a tensor's shape does
    /// not fit `config` or the item's other tensors, `base` is outside
    /// `[0, 1]`, or the latent is one [`H3SequenceLayout::new`] refuses.
    pub fn new(config: &H3DitConfig, inputs: H3StepInputs) -> Result<Self> {
        let H3StepInputs {
            latents,
            noise,
            text,
            audio,
            base,
        } = inputs;
        ensure!(
            config.patch_size == [1, 2, 2],
            "the H3 layout packs video in [1, 2, 2] patches, this denoiser in {:?}",
            config.patch_size
        );
        let shape = latents.dims();
        let [channels, frames, height, width] = shape;
        ensure!(
            channels == config.in_channels,
            "the latent has {channels} channels, the denoiser reads {}",
            config.in_channels
        );
        ensure!(
            noise.dims() == shape,
            "the noise is {:?}, the latent {shape:?}",
            noise.dims()
        );
        let [text_len, text_dim] = text.dims();
        ensure!(
            text_dim == config.text_dim,
            "the conditioning is {text_dim} wide, the denoiser reads {}",
            config.text_dim
        );
        ensure!(
            (0.0..=1.0).contains(&base),
            "the base value must be in [0, 1], got {base}"
        );

        let audio_rows = match audio {
            H3AudioPolicy::NoiseRows(_) => AudioRows::Present,
            H3AudioPolicy::NoRows => AudioRows::Absent,
        };
        let sequence = H3SequenceLayout::new(text_len, [frames, height, width], audio_rows)?;
        let audio = match audio {
            H3AudioPolicy::NoiseRows(rows) => {
                let expected = [sequence.audio_rows.len(), config.audio_in_channels];
                ensure!(
                    rows.dims() == expected,
                    "the audio noise is {:?}, this clip's audio rows are {expected:?}",
                    rows.dims()
                );
                Some(rows.unsqueeze::<3>())
            }
            H3AudioPolicy::NoRows => None,
        };

        let levels = StreamLevels::of(base);
        let layout = sequence.denoiser_layout(levels.video_time, levels.audio_time)?;

        let flat = shape.iter().product();
        let sigma = Tensor::from_data(
            TensorData::new(vec![levels.video_sigma], [1]),
            &latents.device(),
        );
        let (x0, eps) = (latents.reshape([1, flat]), noise.reshape([1, flat]));
        let rows = |sample: Tensor<2>| -> Result<Tensor<3>> {
            Ok(patchify_video(sample.reshape(shape))?.unsqueeze::<3>())
        };
        Ok(Self {
            video: rows(noised_sample(x0.clone(), eps.clone(), sigma))?,
            audio,
            text: text.unsqueeze::<3>(),
            layout,
            target: rows(data_ward_target(x0, eps))?,
        })
    }
}

/// The model time of audio rows that hold pure noise: `1 − σ` at `σ = 1`.
const NOISE_AUDIO_TIME: f32 = 0.0;

/// One base value as the video rows' noise level and model time, and the
/// audio rows' model time.
struct StreamLevels {
    video_sigma: f32,
    video_time: f32,
    audio_time: f32,
}

impl StreamLevels {
    /// `h3_flow` states its conventions on tensors, and the layout needs the
    /// times on the host. The three scalars are computed on the CPU device, so
    /// the training device is not read back for them.
    fn of(base: f32) -> Self {
        let sigmas = stream_sigmas(Tensor::from_data(
            TensorData::new(vec![base], [1]),
            &cpu_device(),
        ));
        Self {
            video_sigma: sigmas.video.clone().into_scalar(),
            video_time: model_time(sigmas.video).into_scalar(),
            audio_time: NOISE_AUDIO_TIME,
        }
    }
}

/// The unweighted mean squared error of the video velocity.
fn video_loss(velocity: Tensor<3>, target: Tensor<3>) -> Tensor<1> {
    let diff = velocity - target;
    diff.clone().mul(diff).mean()
}

/// One training step on a single autodiff graph: the loss and the gradient of
/// every adapter of `set`, keyed by its `ParamId`.
///
/// `model` is the frozen denoiser and `set` its adapters, tracked. `loss_scale`
/// multiplies the loss before the backward pass and not the loss returned: it
/// keeps half-precision gradients representable, and AdamW's update does not
/// depend on it.
///
/// # Errors
///
/// The loss readback is where the backend reports an error it recorded since
/// the last one; the caller adds which step it was.
///
/// # Panics
///
/// If `rows` were laid out for another denoiser than `model`.
pub fn monolithic_step(
    model: &H3Dit,
    set: &LoraAdapters,
    rows: H3StepRows,
    loss_scale: f32,
) -> Result<(f32, GradientsParams), TensorReadError> {
    let H3Prepared { mut x, shared, .. } =
        model.prepare(rows.video, rows.audio, rows.text, &rows.layout, Some(set));
    for (i, block) in model.blocks.iter().enumerate() {
        x = block.forward(x, &shared, Some(set), &format!("blocks.{i}"));
    }
    let (velocity, _) = model.final_layer.forward(x, &shared);
    let loss = video_loss(velocity, rows.target);
    let loss_value: f32 = loss.clone().try_into_scalar()?;
    let grads = (loss * loss_scale).backward();
    Ok((loss_value, GradientsParams::from_grads(grads, set)))
}

/// [`monolithic_step`] with block-level gradient checkpointing: the same loss
/// and gradients, with one block's interior alive at a time.
///
/// `model` is the frozen denoiser on the plain device. The rows may be on
/// either side of their device. LoRA dropout must be 0, as for
/// [`crate::block_ckpt::checkpointed_step`].
///
/// # Errors
///
/// As [`monolithic_step`].
///
/// # Panics
///
/// As [`monolithic_step`].
pub fn checkpointed_step(
    model: &H3Dit,
    set: &LoraAdapters,
    rows: H3StepRows,
    loss_scale: f32,
) -> Result<(f32, GradientsParams), TensorReadError> {
    // Capture: the forward on the plain device, keeping each block's input.
    let set_inner = set.valid();
    let H3Prepared { mut x, shared, .. } = model.prepare(
        rows.video.inner(),
        rows.audio.map(Tensor::inner),
        rows.text.inner(),
        &rows.layout,
        Some(&set_inner),
    );
    let mut block_inputs = Vec::with_capacity(model.blocks.len());
    for (i, block) in model.blocks.iter().enumerate() {
        block_inputs.push(x.clone());
        x = block.forward(x, &shared, Some(&set_inner), &format!("blocks.{i}"));
    }
    let per_block = adapters_by_block(&set_inner, model.blocks.len());

    // Head graph: the output layer and the loss over the last block's output.
    let (loss_value, grad_x) = {
        let x2 = Tensor::from_inner(x).require_grad();
        let head = model.final_layer.clone().no_grad();
        let (velocity, _) = head.forward(x2.clone(), &shared);
        let loss = video_loss(velocity, rows.target.inner());
        let loss_value: f32 = loss.clone().try_into_scalar()?;
        let mut grads = (loss * loss_scale).backward();
        let grad_x = x2
            .grad_remove(&mut grads)
            .expect("the last block's output feeds the loss, so its gradient exists");
        (loss_value, grad_x)
    };

    let grads = reverse_sweep(&block_inputs, &per_block, grad_x, |i, x2, adapters2| {
        let block2 = model.blocks[i].clone().no_grad();
        block2.forward(x2, &shared, Some(adapters2), &format!("blocks.{i}"))
    });
    Ok((loss_value, grads))
}

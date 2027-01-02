//! MiniMax H3's rectified-flow conventions (#204).
//!
//! H3 uses the same straight line between data and noise as [`crate::flow`]
//! and the same shift formula, with the model's time and its output reversed:
//!
//! | | [`crate::flow`] (SD3, Krea 2) | H3 |
//! |---|---|---|
//! | Noise level `σ` | `t` (0 is data, 1 is noise) | `σ` (same direction) |
//! | Time the model receives | `t · 1000` | `1 − σ`, unscaled; 1 is **clean** |
//! | Model output | `ε − x_0` (towards the noise) | `x_0 − ε` (towards the data) |
//! | Shift | one, from the run's config | 12 for video rows, 3 for audio rows |
//!
//! A wrong sign or a wrong time direction trains without an error. Each is
//! therefore stated once, in [`data_ward_target`], [`recover_x0`] and
//! [`model_time`], and `tests/h3_flow_reference.rs` pins them against
//! diffusers' `MiniMaxH3Scheduler`. The module is separate from `flow` so that
//! a caller's import says which convention it uses.
//!
//! Tensors follow `flow`'s shapes: samples are `[batch, dim]`, and per-item
//! values are `[batch]`.
//!
//! ## The base draw
//!
//! Training draws one base value per item and shifts it twice
//! ([`stream_sigmas`]), because inference steps both streams down one base
//! grid. MiniMax does not publish the distribution of that draw, and other H3
//! trainers differ: most use a uniform one, some a logit-normal one.
//! [`BaseDraw`] offers both. Its default is the standard logit-normal, because
//! that is what loractl already draws for every other flow model, not because
//! H3 is known to prefer it. The choice matters at shift 12: only 0.6 % of
//! logit-normal draws end below `σ = 0.5`, against 7.7 % of uniform ones.

use crate::config::FlowConfig;
use crate::flow;
use anyhow::{Result, ensure};
use burn::tensor::Tensor;

/// The shift the released H3 uses for video rows. MiniMax publishes it for
/// inference; other trainers train at it too.
pub const H3_VIDEO_SHIFT: f64 = 12.0;

/// The shift the released H3 uses for audio rows, as [`H3_VIDEO_SHIFT`].
pub const H3_AUDIO_SHIFT: f64 = 3.0;

/// The distribution of the per-item base draw, before any shift. See the
/// module docs for what is known about H3's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BaseDraw {
    /// `sigmoid(mean + std · u)`, the distribution [`flow::logit_to_t`] uses.
    LogitNormal {
        /// Mean of the normal under the sigmoid.
        mean: f64,
        /// Standard deviation of the normal under the sigmoid.
        std: f64,
    },
    /// Uniform on `[0, 1]`.
    Uniform,
}

impl Default for BaseDraw {
    /// [`FlowConfig`]'s default sampler: logit-normal, mean 0, deviation 1.
    fn default() -> Self {
        let flow = FlowConfig::default();
        Self::LogitNormal {
            mean: flow.logit_mean,
            std: flow.logit_std,
        }
    }
}

/// Map standard-normal draws `u` to base values in `[0, 1]`.
///
/// Both distributions start from a normal draw, so the choice does not change
/// which random numbers a step consumes. The uniform one is the normal's own
/// cumulative distribution, `Φ(u)`.
pub fn base_sigma(u: Tensor<1>, draw: BaseDraw) -> Tensor<1> {
    match draw {
        BaseDraw::LogitNormal { mean, std } => flow::logit_to_t(
            u,
            FlowConfig {
                logit_mean: mean,
                logit_std: std,
                shift: 1.0,
                ..FlowConfig::default()
            },
        ),
        BaseDraw::Uniform => u
            .mul_scalar(std::f64::consts::FRAC_1_SQRT_2)
            .erf()
            .add_scalar(1.0)
            .mul_scalar(0.5),
    }
}

/// The noise level `σ = s·b / (1 + (s − 1)·b)` of a base value `b`.
pub fn shifted_sigma(base: Tensor<1>, shift: f64) -> Tensor<1> {
    flow::shift_timesteps(base, shift)
}

/// The noise levels of one item's two streams, each `[batch]`.
#[derive(Debug, Clone)]
pub struct StreamSigmas {
    /// `σ` of the video rows.
    pub video: Tensor<1>,
    /// `σ` of the audio rows.
    pub audio: Tensor<1>,
}

/// Both streams' noise levels from one base draw per item.
pub fn stream_sigmas(base: Tensor<1>) -> StreamSigmas {
    StreamSigmas {
        video: shifted_sigma(base.clone(), H3_VIDEO_SHIFT),
        audio: shifted_sigma(base, H3_AUDIO_SHIFT),
    }
}

/// The time H3's denoiser takes for a noise level: `t = 1 − σ`, so 1 is clean.
/// It goes in as it is, without the factor 1000 Krea 2 applies.
pub fn model_time(sigma: Tensor<1>) -> Tensor<1> {
    sigma.neg().add_scalar(1.0)
}

/// The noised sample `x_σ = (1 − σ)·x_0 + σ·ε`.
pub fn noised_sample(x0: Tensor<2>, eps: Tensor<2>, sigma: Tensor<1>) -> Tensor<2> {
    flow::interpolate(x0, eps, sigma)
}

/// What H3's denoiser is trained to output: `u = x_0 − ε`, data minus noise.
/// The negative of [`flow::velocity_target`].
pub fn data_ward_target(x0: Tensor<2>, eps: Tensor<2>) -> Tensor<2> {
    x0 - eps
}

/// The data a prediction `u` at noise level `σ` implies: `x_0 = x_σ + σ·u`.
pub fn recover_x0(x: Tensor<2>, u: Tensor<2>, sigma: Tensor<1>) -> Tensor<2> {
    x + u * sigma.unsqueeze_dim(1)
}

/// The descending noise levels of an inference run, from 1 to 0 inclusive.
///
/// `points` is the scheduler's `num_inference_steps`. It counts grid points,
/// so the denoiser runs `points − 1` times. Levels that round to the same
/// float32 are dropped, as the scheduler does; that takes a shift far above
/// H3's own.
pub fn inference_sigmas(points: usize, shift: f64) -> Result<Vec<f32>> {
    ensure!(
        points >= 2,
        "an H3 grid needs 2 points or more, got {points}"
    );
    let shift = shift as f32;
    ensure!(
        shift > 0.0 && shift.is_finite(),
        "the H3 shift must be positive and finite, got {shift}"
    );
    let last = points - 1;
    let mut sigmas: Vec<f32> = (0..points)
        .map(|i| {
            let base = (last - i) as f32 / last as f32;
            shift * base / (1.0 + (shift - 1.0) * base)
        })
        .collect();
    sigmas.dedup();
    Ok(sigmas)
}

/// One Euler step from `sigma` to `sigma_next`, without added noise.
///
/// `x_next = r·x + (1 − r)·x_0` with `r = sigma_next / sigma` and `x_0` from
/// [`recover_x0`]. The scheduler computes this blend in float32 even for a
/// half-precision sample, so keep the sample in f32 between denoiser calls.
///
/// Panics when `sigma` is not positive: clean data has no next step, and the
/// ratio would turn the sample into NaN.
pub fn euler_step(x: Tensor<2>, u: Tensor<2>, sigma: f32, sigma_next: f32) -> Tensor<2> {
    assert!(sigma > 0.0, "sigma must be positive, got {sigma}");
    let levels = Tensor::full([x.dims()[0]], sigma, &x.device());
    let x0 = recover_x0(x.clone(), u, levels);
    let ratio = sigma_next / sigma;
    x * ratio + x0 * (1.0 - ratio)
}

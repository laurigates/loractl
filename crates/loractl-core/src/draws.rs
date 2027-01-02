//! The diffusion step's random inputs, keyed by position instead of history.
//!
//! Each value is a pure function of `(seed, global step, row)`, so a run
//! resumed at step `k` draws exactly what the uninterrupted run drew there and
//! there is no RNG state to save. burn's own generator is process-global and
//! cannot be saved or restored: reseeding it at every start made each resumed
//! segment repeat the same draws, and concurrent runs in one process perturbed
//! each other's. [`crate::dataset::CaptionDropout`] is keyed the same way.

use crate::config::FlowConfig;
use crate::dataset::splitmix64;
use crate::flow::logit_to_t;
use burn::tensor::Device;
use burn::tensor::{Tensor, TensorData};

/// Domain separators: the streams are unrelated to each other and to
/// caption dropout's under the same seed.
const TIMESTEP_DOMAIN: u64 = 0x7469_6d65_7374_6570; // "timestep"
const NOISE_DOMAIN: u64 = 0x666c_6f77_6e6f_6973; // "flownois"
const SAMPLE_DOMAIN: u64 = 0x7072_6576_6965_7773; // "previews"

/// `len` standard-normal values for one row: a splitmix64 stream whose start
/// is hashed from the key, through Box-Muller.
fn normals(domain: u64, seed: u64, step: u64, row: usize, len: usize) -> Vec<f32> {
    let key = splitmix64(splitmix64(splitmix64(domain ^ seed) ^ step) ^ row as u64);
    let uniform = |i: u64| {
        let h = splitmix64(key.wrapping_add(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        (h >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..len as u64)
        .map(|i| {
            // Values 2k and 2k+1 share one pair of uniforms. `1 - u` keeps the
            // logarithm's argument in (0, 1].
            let pair = i & !1;
            let radius = (-2.0 * (1.0 - uniform(pair)).ln()).sqrt();
            let angle = std::f64::consts::TAU * uniform(pair + 1);
            let (sin, cos) = angle.sin_cos();
            (radius * if i & 1 == 0 { cos } else { sin }) as f32
        })
        .collect()
}

/// The timesteps `t`, `[b]`, and the noise `ε`, in the latents' shape, of one
/// training step on a batch of latents: `[b, z, h, w]` for images,
/// `[b, z, t, h, w]` for clips. `flow` carries the shift resolved for the batch.
pub(crate) fn step_draws<const D: usize>(
    seed: u64,
    step: u64,
    latents: [usize; D],
    flow: FlowConfig,
    device: &Device,
) -> (Tensor<1>, Tensor<D>) {
    let u = timestep_normals(seed, step, latents[0], device);
    (
        logit_to_t(u, flow),
        latent_noise(seed, step, latents, device),
    )
}

/// The starting noise of a preview image, `[1, z, h, w]`. It depends on `seed`
/// and the shape only, so every preview of a prompt starts from the same noise.
pub(crate) fn sample_noise(seed: u64, [z, h, w]: [usize; 3], device: &Device) -> Tensor<4> {
    let values = normals(SAMPLE_DOMAIN, seed, 0, 0, z * h * w);
    Tensor::from_data(TensorData::new(values, [1, z, h, w]), device)
}

/// The standard-normal draws behind a batch's timesteps, `[batch]`.
fn timestep_normals(seed: u64, step: u64, batch: usize, device: &Device) -> Tensor<1> {
    let values = (0..batch)
        .flat_map(|row| normals(TIMESTEP_DOMAIN, seed, step, row, 1))
        .collect::<Vec<f32>>();
    Tensor::from_data(TensorData::new(values, [batch]), device)
}

/// The standard-normal noise `ε` for a batch of latents of any rank: axis 0 is
/// the batch, and row `i` is row `i`'s stream laid out over the other axes.
fn latent_noise<const D: usize>(
    seed: u64,
    step: u64,
    shape: [usize; D],
    device: &Device,
) -> Tensor<D> {
    let row_len: usize = shape[1..].iter().product();
    let values = (0..shape[0])
        .flat_map(|row| normals(NOISE_DOMAIN, seed, step, row, row_len))
        .collect::<Vec<f32>>();
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_device;

    #[test]
    fn the_values_are_standard_normal() {
        let v = normals(NOISE_DOMAIN, 42, 7, 0, 1 << 16);
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = v
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        let within = |k: f32| v.iter().filter(|x| x.abs() < k).count() as f64 / n;
        assert!(v.iter().all(|x| x.is_finite()));
        // Bounds are about five standard errors at this sample size.
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((var - 1.0).abs() < 0.03, "variance {var}");
        assert!((within(1.0) - 0.6827).abs() < 0.01, "{}", within(1.0));
        assert!((within(2.0) - 0.9545).abs() < 0.005, "{}", within(2.0));
        // Neighbours come from one Box-Muller pair and must be uncorrelated.
        let lag = v.chunks(2).map(|p| f64::from(p[0] * p[1])).sum::<f64>() / (n / 2.0);
        assert!(lag.abs() < 0.03, "pair correlation {lag}");
    }

    #[test]
    fn every_part_of_the_key_selects_a_different_stream() {
        let base = normals(NOISE_DOMAIN, 42, 7, 0, 8);
        assert_eq!(base, normals(NOISE_DOMAIN, 42, 7, 0, 8), "a pure function");
        for other in [
            normals(TIMESTEP_DOMAIN, 42, 7, 0, 8),
            normals(NOISE_DOMAIN, 43, 7, 0, 8),
            normals(NOISE_DOMAIN, 42, 8, 0, 8),
            normals(NOISE_DOMAIN, 42, 7, 1, 8),
        ] {
            assert!(base.iter().zip(&other).all(|(a, b)| a != b), "{other:?}");
        }
        assert_ne!(
            normals(NOISE_DOMAIN, 42, 8, 0, 8),
            normals(NOISE_DOMAIN, 42, 7, 1, 8),
            "step and row are separate parts"
        );
    }

    /// Checked apart, because either one alone makes the losses of two steps
    /// differ.
    #[test]
    fn a_step_and_a_seed_get_their_own_timesteps_and_noise() {
        let draws = |seed, step| {
            let (t, eps) = step_draws(
                seed,
                step,
                [2, 3, 2, 2],
                FlowConfig::default(),
                &cpu_device(),
            );
            let host = |data: TensorData| data.try_to_vec::<f32>().unwrap();
            (host(t.into_data()), host(eps.into_data()))
        };
        let (t, eps) = draws(42, 7);
        assert_eq!((t.clone(), eps.clone()), draws(42, 7), "a pure function");
        let all_differ = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a != b);
        for (seed, step) in [(42, 8), (43, 7)] {
            let (other_t, other_eps) = draws(seed, step);
            assert!(all_differ(&t, &other_t), "{t:?} {other_t:?}");
            assert!(all_differ(&eps, &other_eps), "{eps:?} {other_eps:?}");
        }
    }

    /// A clip latent `[b, z, t, h, w]` draws the same row stream an image
    /// latent of as many elements does, so the frame axis adds no new key.
    #[test]
    fn clip_noise_is_the_row_stream_over_five_axes() {
        let device = cpu_device();
        let (t, eps) = step_draws(42, 7, [2, 3, 4, 2, 2], FlowConfig::default(), &device);
        assert_eq!(t.dims(), [2]);
        assert_eq!(eps.dims(), [2, 3, 4, 2, 2]);
        let eps = eps.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(eps[..48], normals(NOISE_DOMAIN, 42, 7, 0, 48));
        assert_eq!(eps[48..], normals(NOISE_DOMAIN, 42, 7, 1, 48));

        let image = latent_noise(42, 7, [2, 12, 2, 2], &device);
        assert_eq!(image.into_data().try_to_vec::<f32>().unwrap(), eps);
        let (image_t, _) = step_draws(42, 7, [2, 12, 2, 2], FlowConfig::default(), &device);
        assert_eq!(
            image_t.into_data().try_to_vec::<f32>().unwrap(),
            t.into_data().try_to_vec::<f32>().unwrap()
        );
    }

    /// Row `i` of the batch is row `i`'s own stream, whatever the batch size.
    #[test]
    fn the_tensors_are_laid_out_one_row_per_example() {
        let device = cpu_device();
        let eps = latent_noise(42, 7, [2, 3, 2, 2], &device);
        assert_eq!(eps.dims(), [2, 3, 2, 2]);
        let eps = eps.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(eps[..12], normals(NOISE_DOMAIN, 42, 7, 0, 12));
        assert_eq!(eps[12..], normals(NOISE_DOMAIN, 42, 7, 1, 12));

        let u = timestep_normals(42, 7, 2, &device);
        assert_eq!(
            u.into_data().try_to_vec::<f32>().unwrap(),
            [
                normals(TIMESTEP_DOMAIN, 42, 7, 0, 1),
                normals(TIMESTEP_DOMAIN, 42, 7, 1, 1)
            ]
            .concat()
        );
    }
}

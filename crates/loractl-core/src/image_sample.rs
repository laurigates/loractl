//! Preview images from the adapter while it trains (#221).
//!
//! A port of the official Krea 2 sampler (`sampling.py` in `krea-ai/krea-2`):
//! Euler steps down the shifted timestep schedule, guidance as
//! `cond + guidance · (cond − uncond)`, then a VAE decode to a PNG.
//! `tests/image_sample.rs` checks the loop against that code on the tiny
//! denoiser (`reference/krea2_sample_reference.py`).
//!
//! What runs where follows from GPU memory, which training already fills on a
//! 24 GB card:
//!
//! - **Prompts** are encoded in the CPU encode phase and cached beside the
//!   dataset's captions, so the text encoder is gone before the denoiser loads.
//! - **Denoising** uses the denoiser already on the GPU, without autodiff, one
//!   guidance branch at a time.
//! - **The VAE** stays on the CPU in f32. Decoding there takes seconds to minutes
//!   by image size, and needs no GPU memory.
//!
//! Every preview of a prompt starts from the same noise, drawn on the host
//! (`crate::draws`). Nothing here touches a device RNG, so a run trains the
//! same adapter whether or not it samples.
//!
//! With `model.training_adapter` the weights in memory are Turbo plus that
//! adapter, but the LoRA is used on plain Turbo. A preview therefore cancels the
//! adapter in the forward.

use crate::adapters::LoraAdapters;
use crate::atomic_file::write_atomically;
use crate::compute::cpu_device;
use crate::config::{FlowConfig, ModelVariant, TrainConfig};
use crate::dataset::{BUCKET_ALIGN, SampleConditioning};
use crate::family::{Denoiser, DenoiserInputs};
use crate::flow::resolution_shift;
use crate::mmdit::{patchify, unpatchify};
use crate::qwen_vae::QwenVae;
use crate::training_adapter::TrainingAdapter;
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Device, Int, Tensor};
use std::path::{Path, PathBuf};

/// The timestep shift Krea fixes for Turbo, which was distilled at it.
const TURBO_MU: f64 = 1.15;

/// A run's [`SampleConfig`](crate::config::SampleConfig) with every default
/// filled in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleSettings {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Euler steps.
    pub steps: usize,
    /// Guidance strength; 0 skips the negative prompt.
    pub guidance: f64,
    /// Seed of the first prompt's noise.
    pub seed: u64,
    /// Timestep shift, as `exp(mu)`.
    pub shift: f64,
}

impl SampleSettings {
    /// Resolve `config.sample` for its model variant.
    pub fn resolve(config: &TrainConfig) -> Self {
        let sample = &config.sample;
        let turbo = config.model.variant == ModelVariant::Krea2Turbo;
        let default_side = (config.dataset.resolution / BUCKET_ALIGN).max(1) * BUCKET_ALIGN;
        let width = sample.width.unwrap_or(default_side);
        let height = sample.height.unwrap_or(default_side);
        let tokens = (width / BUCKET_ALIGN) * (height / BUCKET_ALIGN);
        Self {
            width: width as usize,
            height: height as usize,
            steps: sample.steps.unwrap_or(if turbo { 8 } else { 28 }) as usize,
            guidance: sample.guidance.unwrap_or(if turbo { 0.0 } else { 4.5 }),
            seed: sample.seed.unwrap_or(config.seed),
            // Krea's own interpolation, not the run's `flow` section: that
            // describes how timesteps are drawn for training.
            shift: if turbo {
                TURBO_MU.exp()
            } else {
                resolution_shift(tokens as usize, FlowConfig::default())
            },
        }
    }
}

/// The `steps + 1` timesteps from 1 (noise) down to 0 (image), shifted.
pub fn timesteps(steps: usize, shift: f64) -> Vec<f64> {
    (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / steps as f64;
            shift * t / (1.0 + (shift - 1.0) * t)
        })
        .collect()
}

/// A prompt's conditioning: the stack `[1, s, n, d]` and its mask `[1, s]`.
pub type Conditioning = (Tensor<4>, Tensor<2, Int>);

/// Denoise `noise` (`[1, z, h, w]`) along `timesteps` into a latent.
///
/// `negative` pairs the unconditional prompt with the guidance strength; `None`
/// runs the denoiser once per step. `after_step` can end the loop early, which
/// is how a device failure stops a preview.
pub fn denoise<D: Denoiser>(
    denoiser: &D,
    adapters: &LoraAdapters,
    noise: Tensor<4>,
    prompt: &Conditioning,
    negative: Option<(&Conditioning, f64)>,
    timesteps: &[f64],
    mut after_step: impl FnMut() -> Result<()>,
) -> Result<Tensor<4>> {
    let device = noise.device();
    let [b, _, h, w] = noise.dims();
    let patch = denoiser.patch();
    let grid = [h / patch, w / patch];
    let velocity = |img: &Tensor<3>, t: f64, (stack, text_mask): &Conditioning| {
        let inputs = DenoiserInputs {
            image: img.clone(),
            grid,
            t: Tensor::full([b], t, &device),
            text: stack.clone(),
            text_mask: text_mask.clone(),
            text_lengths: vec![stack.dims()[1]; b],
        };
        denoiser.velocity(inputs, adapters)
    };

    let mut img = patchify(noise, patch);
    for pair in timesteps.windows(2) {
        let (t, next) = (pair[0], pair[1]);
        let mut v = velocity(&img, t, prompt);
        if let Some((negative, guidance)) = negative {
            let uncond = velocity(&img, t, negative);
            v = v.clone() + (v - uncond) * guidance;
        }
        img = img + v * (next - t);
        after_step()?;
    }
    Ok(unpatchify(img, grid, patch))
}

/// Write a decoded image, `[1, 3, h, w]` in `[-1, 1]`, to `path` as a PNG.
fn write_png(image: Tensor<4>, path: &Path) -> Result<()> {
    let [_, _, h, w] = image.dims();
    let values = image
        .permute([0, 2, 3, 1])
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .context("reading the decoded image")?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "the VAE decoded the preview to non-finite pixels"
    );
    let bytes = values
        .iter()
        .map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    let image =
        image::RgbImage::from_raw(w as u32, h as u32, bytes).expect("three bytes per pixel");
    write_atomically(path, |tmp| {
        image
            .save_with_format(tmp, image::ImageFormat::Png)
            .with_context(|| format!("writing {}", tmp.display()))
    })
}

/// What a run keeps between previews.
///
/// The conditioning and the training adapter are read from disk for each
/// preview, like a training batch, rather than held in memory between them.
pub(crate) struct Sampler {
    pub settings: SampleSettings,
    pub prompts: Vec<SampleConditioning>,
    /// Set when guidance needs it.
    pub negative: Option<SampleConditioning>,
    /// On the CPU, in f32.
    pub vae: QwenVae,
    /// The adapter merged into the denoiser, which a preview cancels.
    pub training_adapter: Option<PathBuf>,
    pub output_dir: PathBuf,
}

impl Sampler {
    /// Render every prompt with `adapters` as they are after `step`, and pass
    /// each file to `written` once it is complete.
    ///
    /// `denoiser` and `adapters` must be off the autodiff device. `check` syncs the
    /// device and fails if any of its work did, or to abandon the preview.
    pub fn sample<D: Denoiser>(
        &self,
        step: u64,
        denoiser: &D,
        mut adapters: LoraAdapters,
        device: &Device,
        check: impl Fn(&str) -> Result<()>,
        mut written: impl FnMut(PathBuf),
    ) -> Result<()> {
        let during = format!("sampling at step {step}");
        // The allocator keeps the last step's buffers, which are sized for
        // training and leave a full card no room for a preview's.
        check(&during)?;
        device.memory_cleanup();

        let latents = {
            if let Some(path) = &self.training_adapter {
                let undo = TrainingAdapter::from_file(path, device)
                    .with_context(|| format!("reading training adapter {}", path.display()))?
                    .into_inverse();
                adapters.deltas.extend(undo.deltas);
                adapters.targets.extend(undo.targets);
            }
            self.denoise_all(denoiser, &adapters, device, || check(&during))
                .context(during.clone())?
        };
        drop(adapters);
        check(&during)?;
        device.memory_cleanup();

        for (i, latent) in latents.into_iter().enumerate() {
            check(&during)?;
            let name = if self.prompts.len() == 1 {
                format!("sample-{step}.png")
            } else {
                format!("sample-{step}-{i}.png")
            };
            let path = self.output_dir.join(name);
            write_png(self.vae.decode(latent), &path).context(during.clone())?;
            written(path);
        }
        Ok(())
    }

    /// The latents of every prompt, on the CPU.
    fn denoise_all<D: Denoiser>(
        &self,
        denoiser: &D,
        adapters: &LoraAdapters,
        device: &Device,
        check: impl Fn() -> Result<()>,
    ) -> Result<Vec<Tensor<4>>> {
        let SampleSettings {
            width,
            height,
            steps,
            guidance,
            seed,
            shift,
        } = self.settings;
        let cell = self.vae.config.spatial_compression();
        let schedule = timesteps(steps, shift);
        let negative = self.negative.as_ref().map(|n| n.load(device)).transpose()?;
        let negative = negative.as_ref().map(|n| (n, guidance));
        let mut latents = Vec::with_capacity(self.prompts.len());
        for (i, prompt) in self.prompts.iter().enumerate() {
            let shape = [self.vae.config.z_dim, height / cell, width / cell];
            let noise = crate::draws::sample_noise(seed.wrapping_add(i as u64), shape, device);
            let prompt = prompt.load(device)?;
            let latent = denoise(
                denoiser, adapters, noise, &prompt, negative, &schedule, &check,
            )?;
            let read = latent.try_into_data();
            check()?;
            let data = read.context("reading the latent")?.convert::<f32>();
            // A decoded NaN is a plain black image, so stop here instead.
            if !data.iter::<f32>().all(f32::is_finite) {
                bail!("the denoiser produced a non-finite latent, so there is no image to write");
            }
            latents.push(Tensor::from_data(data, &cpu_device()));
        }
        Ok(latents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmdit::{Mmdit, MmditConfig};
    use crate::training_adapter::merge_training_adapter;
    use burn::tensor::{Distribution, Tolerance};

    #[test]
    fn unpatchify_inverts_patchify() {
        let latent = Tensor::<4>::random([2, 3, 4, 6], Distribution::Default, &cpu_device());
        let tokens = patchify(latent.clone(), 2);
        assert_eq!(tokens.dims(), [2, 6, 12]);
        let back = unpatchify(tokens, [2, 3], 2);
        back.into_data().assert_eq(&latent.into_data(), true);
    }

    /// An adapter over every site it can merge into is cancelled at every one:
    /// each inverse delta reaches the forward, and together they restore the
    /// plain model.
    #[test]
    fn the_inverse_of_a_training_adapter_cancels_it_at_every_site() {
        let device = cpu_device();
        let mut mmdit = Mmdit::init(MmditConfig::tiny_krea2(), &device);
        // Random weights: `init` leaves some of these layers at zero.
        for (_, base) in mmdit.all_base_linears_mut() {
            let crate::mmdit::BaseLinear::Plain(linear) = base else {
                unreachable!("the model is not quantized");
            };
            let shape = linear.weight.dims();
            linear.weight = burn::module::Param::from_tensor(Tensor::random(
                shape,
                Distribution::Uniform(-0.1, 0.1),
                &device,
            ));
        }

        let sites: Vec<(String, [usize; 2])> = mmdit
            .all_base_linears_mut()
            .into_iter()
            .map(|(site, base)| match base {
                crate::mmdit::BaseLinear::Plain(l) => (site, l.weight.dims()),
                crate::mmdit::BaseLinear::Quant(_) => unreachable!(),
            })
            .collect();
        let factors: Vec<(String, Vec<usize>, Vec<u8>)> = sites
            .iter()
            .flat_map(|(site, [d_in, d_out])| {
                let ramp = |n: usize| -> Vec<u8> {
                    (0..n)
                        .flat_map(|i| (((i * 7) % 17) as f32 / 64.0 - 0.125).to_le_bytes())
                        .collect()
                };
                [
                    (
                        format!("{site}.lora_A.weight"),
                        vec![2, *d_in],
                        ramp(2 * d_in),
                    ),
                    (
                        format!("{site}.lora_B.weight"),
                        vec![*d_out, 2],
                        ramp(2 * d_out),
                    ),
                ]
            })
            .collect();
        let views = factors.iter().map(|(name, shape, data)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data);
            (name.clone(), view.unwrap())
        });
        let dir = std::env::temp_dir().join(format!("loractl-inverse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("adapter.safetensors");
        safetensors::serialize_to_file(views, None, &path).unwrap();

        let config = mmdit.config.clone();
        let mut merged = mmdit.clone();
        merge_training_adapter(&mut merged, &path, &device, &mut |_| {}).unwrap();
        let inverse = TrainingAdapter::from_file(&path, &device)
            .unwrap()
            .into_inverse();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(inverse.targets.len(), sites.len());

        let noise = Tensor::random([1, config.channels, 4, 4], Distribution::Default, &device);
        let stack = Tensor::random(
            [1, 3, config.txtlayers, config.txtdim],
            Distribution::Default,
            &device,
        );
        let prompt = (stack, Tensor::<2, Int>::ones([1, 3], &device));
        let run = |model: &Mmdit, adapters: &LoraAdapters| {
            denoise(
                model,
                adapters,
                noise.clone(),
                &prompt,
                None,
                &[1.0, 0.0],
                || Ok(()),
            )
            .unwrap()
            .into_data()
        };
        let none = LoraAdapters {
            deltas: vec![],
            targets: vec![],
        };
        let (plain, adapted) = (run(&mmdit, &none), run(&merged, &none));
        assert_ne!(plain, adapted, "the merge changed nothing");
        run(&merged, &inverse).assert_approx_eq::<f32>(&plain, Tolerance::absolute(1e-3));

        for (target, delta) in inverse.targets.iter().zip(&inverse.deltas) {
            let one = LoraAdapters {
                deltas: vec![delta.clone()],
                targets: vec![target.clone()],
            };
            assert_ne!(
                run(&merged, &one),
                adapted,
                "{target} is not an adapter site"
            );
        }
    }
}

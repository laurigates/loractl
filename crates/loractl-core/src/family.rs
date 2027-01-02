//! What the diffusion trainer needs from the model it trains.
//!
//! [`DiffusionTrainer`](crate::DiffusionTrainer) runs the same job for every
//! model family: cache the dataset, load a frozen denoiser, inject adapters,
//! step, export. What differs per family is here:
//!
//! - [`Denoiser`]: the transformer's part of a step;
//! - [`FamilyInfo`]: facts that need no model in memory, such as default file
//!   names, the cache fingerprint and the export format;
//! - `ModelFamily` and `Encoders`: how to build the denoiser and the encoders.
//!
//! `with_family!` maps each [`ModelVariant`] to its family and is the only
//! place that does.

use crate::adapters::{LoraAdapters, LoraSite};
use crate::config::{FlowConfig, ModelConfig, ModelVariant, Precision, TrainConfig};
use crate::dataset::CaptionLength;
use crate::diffusion_trainer::describe_checkpoint;
use crate::event::{PhaseCounters, PhaseName, TrainEvent};
use crate::export::ExportFormat;
use crate::mmdit::BaseLinear;
use crate::stop::StopSignal;
use anyhow::{Result, bail};
use burn::module::Module;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Int, Tensor};
use burn_store::burn_pack::Tensor as PackTensor;
use std::cell::RefCell;
use std::path::Path;

/// Run `$body` with `$family` bound to the [`ModelFamily`] of a
/// [`ModelVariant`].
macro_rules! with_family {
    ($variant:expr, |$family:ident| $body:expr) => {
        match $variant {
            variant @ (crate::config::ModelVariant::Krea2
            | crate::config::ModelVariant::Krea2Turbo
            | crate::config::ModelVariant::TinyKrea2) => {
                let $family = &crate::krea2::Krea2::new(variant);
                $body
            }
            variant @ (crate::config::ModelVariant::MossImage
            | crate::config::ModelVariant::TinyMossImage) => {
                let $family = &crate::moss_image::MossImage::new(variant);
                $body
            }
        }
    };
}
pub(crate) use with_family;

/// What is fixed about a model variant without loading it.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyInfo {
    /// The family's name in messages, for example `Krea 2`.
    pub name: &'static str,
    /// What messages call the denoiser.
    pub denoiser_label: &'static str,
    /// Default denoiser, relative to `model.base`: a file, or a folder of
    /// safetensors shards.
    pub denoiser_file: &'static str,
    /// Default text encoder, relative to `model.base`: a file, or a folder of
    /// safetensors shards.
    pub text_encoder_file: &'static str,
    /// Default VAE file, relative to `model.base`.
    pub vae_file: &'static str,
    /// Default tokenizer, relative to `model.base`.
    pub tokenizer_file: &'static str,
    /// Names the encoders and how they are run in every cache file's name. It
    /// has to change whenever their output does.
    pub fingerprint: String,
    /// How many text tokens a caption takes.
    pub caption_length: CaptionLength,
    /// Bytes one cached caption takes, where every caption takes the same.
    pub caption_bytes: Option<usize>,
    /// The adapter file's `ss_base_model_version`.
    pub base_model_version: &'static str,
    /// The key layout of the adapter file.
    pub export_format: ExportFormat,
    /// A `lora.targets` pattern that matches every injectable site in the
    /// denoiser's blocks and no other, as messages suggest it.
    pub block_targets: &'static str,
    /// The `flow` values a config file gets for the fields it leaves out.
    pub flow: FlowConfig,
    /// Whether `output.sample_every` works.
    pub preview_images: bool,
    /// Whether `model.training_adapter` works.
    pub training_adapter: bool,
    /// Why `compute.precision: f16` cannot hold this model's activations, if it
    /// cannot.
    pub f16_overflow: Option<&'static str>,
}

impl FamilyInfo {
    /// The facts of `variant`.
    pub fn of(variant: ModelVariant) -> Self {
        with_family!(variant, |family| family.info())
    }

    /// Refuse the parts of `config` this family does not support.
    pub(crate) fn check_supported(&self, config: &TrainConfig) -> Result<()> {
        if config.output.sample_every > 0 && !self.preview_images {
            bail!(
                "output.sample_every is {} but preview images are not supported for {}; set \
                 output.sample_every to 0",
                config.output.sample_every,
                self.name
            );
        }
        if config.model.training_adapter.is_some() && !self.training_adapter {
            bail!(
                "model.training_adapter is not supported for {}; remove it",
                self.name
            );
        }
        if let (Precision::F16, Some(reason)) = (config.compute.precision, self.f16_overflow) {
            bail!(
                "compute.precision = f16 is not supported for {}: {reason}; set \
                 compute.precision to f32",
                self.name
            );
        }
        Ok(())
    }
}

/// Every linear of `variant`'s denoiser that LoRA can adapt. Builds no model.
pub fn injectable_sites(variant: ModelVariant) -> Vec<LoraSite> {
    with_family!(variant, |family| family.injectable_sites())
}

/// A caption's conditioning `[1, s, n, d]` and its mask `[1, s]`, 1 where the
/// denoiser may attend.
pub(crate) type EncodedCaption = (Tensor<4>, Tensor<2, Int>);

/// How to build one family's models.
pub(crate) trait ModelFamily {
    type Denoiser: Denoiser;
    type Encoders: Encoders;

    fn info(&self) -> FamilyInfo;

    fn injectable_sites(&self) -> Vec<LoraSite>;

    /// The denoiser with unloaded weights.
    fn init_denoiser(&self, device: &Device) -> Self::Denoiser;

    /// The encoders for `model`. Must not read a checkpoint: with a warm cache
    /// nothing is encoded, and the files may be gone.
    fn encoders(&self, model: &ModelConfig, device: &Device) -> Self::Encoders;

    /// The image half of the VAE at `path`. Only called for a family with
    /// [`FamilyInfo::preview_images`].
    fn load_preview_decoder(&self, path: &Path, device: &Device)
    -> Result<Box<dyn PreviewDecoder>>;
}

/// A family's VAE and text encoder, each loaded when it is first used.
pub(crate) trait Encoders {
    /// How many captions one call of [`encode_captions`](Self::encode_captions)
    /// takes at most. Above 1 the trainer collects the missing captions of the
    /// whole dataset before it encodes any image.
    const CAPTIONS_AT_ONCE: usize;

    /// The latent `[1, z, h', w']` of an image `[1, 3, h, w]` in `[-1, 1]`.
    fn encode_image(&mut self, image: Tensor<4>, run: &EncodeRun<'_>) -> Result<Tensor<4>>;

    /// One result per caption, in order.
    fn encode_captions(
        &mut self,
        captions: &[&str],
        run: &EncodeRun<'_>,
    ) -> Result<Vec<EncodedCaption>>;
}

/// Turns latents into preview images, on the CPU.
pub(crate) trait PreviewDecoder {
    /// The latent shape `[z, h', w']` of an image.
    fn latent_shape(&self, height: usize, width: usize) -> [usize; 3];

    /// The image `[1, 3, h, w]` in `[-1, 1]` of a latent.
    fn decode(&self, latent: Tensor<4>) -> Tensor<4>;
}

/// The run an encoder works for: where its events go and whether to stop.
pub(crate) struct EncodeRun<'a> {
    pub stop: &'a StopSignal,
    /// Shared because the dataset pass reports progress between encodes.
    pub sink: RefCell<&'a mut dyn FnMut(TrainEvent)>,
}

impl EncodeRun<'_> {
    pub fn emit(&self, event: TrainEvent) {
        (self.sink.borrow_mut())(event);
    }

    /// Report a phase, with `done` of `total` if it can be counted.
    pub fn phase(&self, name: PhaseName, detail: String, count: Option<(u64, u64)>) {
        self.emit(TrainEvent::Phase {
            name,
            detail,
            counters: count.map(|(done, total)| PhaseCounters::new(done, total)),
        });
    }

    /// Report that the checkpoint at `path` is about to be loaded.
    pub fn loading(&self, what: &str, path: &Path) {
        self.phase(PhaseName::Load, describe_checkpoint(what, path), None);
    }

    /// Report a step of a long encode, and fail if the run was asked to stop.
    /// An encoder that takes many captions at once calls this as it goes.
    pub fn progress(&self, detail: String, done: u64, total: u64) -> Result<()> {
        self.stop.check()?;
        self.phase(PhaseName::Encode, detail, Some((done, total)));
        Ok(())
    }
}

/// One batch for a denoiser's forward.
///
/// Positions, the attention mask and the order of text and image in the
/// sequence differ per model, so a [`Denoiser`] derives them from this.
#[derive(Debug, Clone)]
pub struct DenoiserInputs {
    /// The noised latents as tokens, `[b, rows · columns, channels · patch²]`,
    /// row by row ([`patchify`](crate::mmdit::patchify) with
    /// [`Denoiser::patch`]).
    pub image: Tensor<3>,
    /// Rows and columns of the image tokens.
    pub grid: [usize; 2],
    /// Timesteps `[b]`, 0 at the image and 1 at the noise.
    pub t: Tensor<1>,
    /// Conditioning `[b, s, n, d]`: `s` text tokens of `n` hidden states each.
    pub text: Tensor<4>,
    /// 1 where `text` holds a token the model may attend to, `[b, s]`.
    pub text_mask: Tensor<2, Int>,
    /// How many of the `s` text tokens each row's caption was encoded to. The
    /// rest was added to fill the batch and is masked. A caption encoded to a
    /// fixed length may have masked tokens of its own among these.
    pub text_lengths: Vec<usize>,
}

impl DenoiserInputs {
    /// The same inputs off the autodiff device.
    pub fn inner(self) -> Self {
        Self {
            image: self.image.inner(),
            grid: self.grid,
            t: self.t.inner(),
            text: self.text.inner(),
            text_mask: self.text_mask.inner(),
            text_lengths: self.text_lengths,
        }
    }

    /// The same inputs as constants on the autodiff device.
    pub(crate) fn tracked(self) -> Self {
        Self {
            image: Tensor::from_inner(self.image),
            grid: self.grid,
            t: Tensor::from_inner(self.t),
            text: Tensor::from_inner(self.text),
            text_mask: Tensor::from_inner(self.text_mask),
            text_lengths: self.text_lengths,
        }
    }
}

/// A frozen transformer that predicts the flow velocity of image tokens, with
/// LoRA adapters added at named linears.
///
/// The forward is split at the blocks so that
/// [`checkpointed_step`](crate::block_ckpt::checkpointed_step) can replay one
/// block at a time: [`prepare`](Self::prepare), then every
/// [`block`](Self::block) in order, then [`head`](Self::head).
pub trait Denoiser: Module {
    /// What every block and the head read besides the token sequence, constant
    /// over a step: modulation, rotary tables, the mask.
    ///
    /// No adapter may influence it. Its gradient is not followed.
    type Context;

    /// Side length, in latent pixels, of the square one image token covers.
    fn patch(&self) -> usize;

    /// Regex and replacement pairs that turn checkpoint keys into module paths.
    fn key_remap() -> Vec<(&'static str, &'static str)>;

    /// Bring a checkpoint's tensors to this model's layout before their keys are
    /// remapped. They are lazy and have to stay lazy: the file is larger than
    /// the memory a quantized load may use.
    fn adapt_checkpoint(tensors: Vec<PackTensor>) -> Result<Vec<PackTensor>> {
        Ok(tensors)
    }

    /// Replace the base linears with quantized placeholders of the same shape,
    /// split into row chunks above `chunk_bytes`.
    fn into_quantized_chunked(self, value: QuantValue, chunk_bytes: u64, device: &Device) -> Self;

    /// Every base linear [`into_quantized_chunked`](Self::into_quantized_chunked)
    /// may quantize, with its module path. A checkpoint weight is looked up as
    /// `{path}.weight`.
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)>;

    /// The token sequence `[b, l, width]` the first block reads, and the
    /// context.
    fn prepare(
        &self,
        inputs: DenoiserInputs,
        adapters: &LoraAdapters,
    ) -> (Tensor<3>, Self::Context);

    /// `context` on the autodiff device, as constants.
    fn track(context: &Self::Context) -> Self::Context;

    /// How many blocks the sequence passes through.
    fn block_count(&self) -> usize;

    /// The module path of block `index`, which starts the path of every adapter
    /// site inside it.
    fn block_path(index: usize) -> String;

    /// Run block `index`.
    fn block(
        &self,
        index: usize,
        x: Tensor<3>,
        context: &Self::Context,
        adapters: &LoraAdapters,
    ) -> Tensor<3>;

    /// The velocity of the image tokens, in the order and shape of
    /// [`DenoiserInputs::image`].
    fn head(&self, x: Tensor<3>, context: &Self::Context) -> Tensor<3>;

    /// The whole forward.
    fn velocity(&self, inputs: DenoiserInputs, adapters: &LoraAdapters) -> Tensor<3> {
        let (mut x, context) = self.prepare(inputs, adapters);
        for index in 0..self.block_count() {
            x = self.block(index, x, &context, adapters);
        }
        self.head(x, &context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn in_a_block<F: ModelFamily>(_: &F, path: &str) -> bool {
        (0..100).any(|i| path.starts_with(&format!("{}.", F::Denoiser::block_path(i))))
    }

    /// The warning about targets that miss the blocks relies on it.
    #[test]
    fn block_targets_match_the_sites_in_blocks_and_no_others() {
        for variant in [
            ModelVariant::Krea2,
            ModelVariant::Krea2Turbo,
            ModelVariant::TinyKrea2,
            ModelVariant::MossImage,
            ModelVariant::TinyMossImage,
        ] {
            let pattern = regex::Regex::new(FamilyInfo::of(variant).block_targets).unwrap();
            for site in injectable_sites(variant) {
                let inside = with_family!(variant, |family| in_a_block(family, &site.path));
                assert_eq!(pattern.is_match(&site.path), inside, "{}", site.path);
            }
        }
    }
}

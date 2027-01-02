//! What the diffusion trainer needs from the model it trains.
//!
//! [`DiffusionTrainer`](crate::DiffusionTrainer) runs the same job for every
//! model: cache the dataset, load a frozen denoiser, inject adapters, step,
//! export. [`Denoiser`] is the model's part of a step.

use crate::adapters::LoraAdapters;
use crate::mmdit::BaseLinear;
use burn::module::Module;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Int, Tensor};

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

    /// Replace the base linears with quantized placeholders of the same shape,
    /// split into row chunks above `chunk_bytes`.
    fn into_quantized_chunked(self, value: QuantValue, chunk_bytes: u64, device: &Device) -> Self;

    /// Every base linear [`into_quantized_chunked`](Self::into_quantized_chunked)
    /// may quantize, with its module path.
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

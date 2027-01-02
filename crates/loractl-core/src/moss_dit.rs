//! The MOSS-Image denoiser (`MOSSImageTransformer`), a LoRA target (#236).
//!
//! Ported from the official `comfyui/moss-image/model.py` of
//! `OpenMOSS/MOSS-Image`. One stream of tokens, **image first, then text**, runs
//! through identical blocks:
//!
//! - **Inputs.** The latent is the packed FLUX.2 one, 128 channels at 1/16 of the
//!   image side, so a token is one latent pixel and there is no patchify here.
//!   The text goes through a projection and two refiner blocks before it joins.
//! - **Modulation.** The timestep embedding gives one set of six vectors
//!   (shift, scale, gate for attention, then for the feed-forward), which
//!   **every** block uses. The blocks have no modulation parameters.
//! - **RoPE.** Four axes `(r, f, h, w)` with the same bands on each, rotating
//!   the first half of a head against the second. Text token `i` is at `f = i`,
//!   the image at `f = ` the number of text tokens, and `h`/`w` are centred on 0.
//! - **SiTU.** The feed-forward multiplies two soft-capped halves, see [`situ`].
//!
//! ## Batches of unequal captions
//!
//! Upstream runs each sample alone at its true caption length. Here the batch
//! runs together: captions are right-padded, padding is masked as an attention
//! key in the refiner and in the blocks, and each row's image sits at its own
//! caption length on `f`. The result for a row does not depend on the others
//! (`tests/moss_dit_parity.rs`).
//!
//! ## Timestep and velocity
//!
//! `sigma` is [`crate::flow`]'s `t`: 0 is data, 1 is noise. The model was
//! trained on `1000 · sigma`, and [`MossDit`] does that multiplication
//! ([`TIMESTEP_SCALE`]). The prediction is `noise − data`, which is
//! [`velocity_target`](crate::flow::velocity_target).
//!
//! [`FlowConfig`](crate::config::FlowConfig) covers the timestep distribution
//! only in part, and upstream trainers do not agree on one:
//!
//! | Source | sigma |
//! |---|---|
//! | technical report, first stage | logit-normal(0, 1), shift 3: the `FlowConfig` default |
//! | technical report, last stage, and KohakuMossTrainer | logit-normal(1.09, 0.95), no shift, cut off at the noisy end, with 1% uniform |
//! | ai-toolkit | uniform, shift 5 |
//! | DiffSynth-Studio | uniform, no shift, with a bell-shaped loss weight |
//!
//! `logit_mean: 1.09, logit_std: 0.95, shift: 1.0` is the last stage without its
//! cutoff. The signs and the formulas are pinned by `tests/moss_flow.rs`.
//!
//! ## Checkpoints
//!
//! Parameters are named as in the official file. ComfyUI's repack fuses each
//! block's `proj.q`, `proj.k` and `proj.v` into `proj.qkv`;
//! [`adapt_checkpoint`] splits it back, so both load. `rope.bands`, a buffer
//! that upstream recomputes as well, is dropped.
//!
//! ## LoRA sites
//!
//! [`MossDitConfig::injectable_sites`] lists the blocks' projections, then the
//! text embedder's. ai-toolkit and KohakuMossTrainer train the blocks only,
//! DiffSynth-Studio the refiner blocks too. [`DEFAULT_TARGETS`] selects the
//! blocks.
//!
//! Parity: `tests/moss_dit_parity.rs` vs `reference/moss_dit_reference.py`.

use crate::adapters::{LoraAdapters, LoraSite};
use crate::compute::cat;
use crate::config::DEFAULT_DEQUANT_CHUNK_MIB;
use crate::diffusion_trainer::FloatParams;
use crate::fp8::{WeightFile, is_fp8_checkpoint, load_fp8_snapshots, load_plain_snapshots};
use crate::mmdit::{BaseLinear, MASK_NEG, QuantizableBase, RopeTables, quantize_field, site};
use anyhow::{Context, Result, bail, ensure};
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Device, Tensor, TensorData, TensorReadError};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{KeyRemapper, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, bridge};
use std::collections::HashSet;
use std::path::Path;

/// What the model's timestep input is `sigma` multiplied by.
pub const TIMESTEP_SCALE: f32 = 1000.0;

/// The `lora.targets` pattern that selects every projection of the blocks and
/// nothing of the text embedder.
pub const DEFAULT_TARGETS: &str = r"^layers\.\d+\.proj\.";

const RMS_EPS: f64 = 1e-6;

/// Static architecture of a MOSS-Image denoiser.
#[derive(Debug, Clone, PartialEq)]
pub struct MossDitConfig {
    /// Token width.
    pub dim: usize,
    /// Feed-forward width.
    pub ffn_dim: usize,
    /// Attention heads.
    pub heads: usize,
    /// Number of blocks.
    pub layers: usize,
    /// Width of the text conditioning.
    pub text_dim: usize,
    /// Width of the timestep sinusoid.
    pub freq_dim: usize,
    /// Channels of the packed latent.
    pub latent_channels: usize,
    /// RoPE base.
    pub rope_base: f32,
}

impl MossDitConfig {
    /// The fixture config. Must match `TINY` in
    /// `reference/moss_dit_reference.py`.
    pub fn tiny() -> Self {
        Self {
            dim: 64,
            ffn_dim: 96,
            heads: 2,
            layers: 3,
            text_dim: 40,
            freq_dim: 16,
            latent_channels: 12,
            rope_base: 1e4,
        }
    }

    /// The released model, Base and SFT alike.
    pub fn moss_image() -> Self {
        Self {
            dim: 3072,
            ffn_dim: 8192,
            heads: 24,
            layers: 42,
            text_dim: 4096,
            freq_dim: 256,
            latent_channels: 128,
            rope_base: 1e4,
        }
    }

    /// [`moss_image`](Self::moss_image) with only its first `layers` blocks.
    pub fn moss_image_truncated(layers: usize) -> Self {
        Self {
            layers,
            ..Self::moss_image()
        }
    }

    /// Width of one head.
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    /// Every injectable LoRA site, from the config alone: six per block, then
    /// the text embedder's. Paths are the official module paths.
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        let (d, f) = (self.dim, self.ffn_dim);
        let mut sites = Vec::with_capacity(self.layers * 6 + 11);
        let mut push = |path: String, d_in: usize, d_out: usize| {
            sites.push(LoraSite { path, d_in, d_out });
        };
        for i in 0..self.layers {
            for (name, d_in, d_out) in [
                ("q", d, d),
                ("k", d, d),
                ("v", d, d),
                ("o", d, d),
                ("ffn_up_gate", d, 2 * f),
                ("ffn_down", f, d),
            ] {
                push(format!("layers.{i}.proj.{name}"), d_in, d_out);
            }
        }
        push("text_embedder.proj".into(), self.text_dim, d);
        for i in 0..TEXT_BLOCKS {
            for (name, d_in, d_out) in [
                ("qkv", d, 3 * d),
                ("proj", d, d),
                ("ffn_gate", d, f),
                ("ffn_up", d, f),
                ("ffn_down", f, d),
            ] {
                push(format!("text_embedder.blocks.{i}.{name}"), d_in, d_out);
            }
        }
        sites
    }
}

const TEXT_BLOCKS: usize = 2;

/// RMS norm with a learned gain and eps 1e-6.
///
/// Reduced precisions are normalized in f32: this model's hidden states reach
/// about 6e4, whose square no f16 holds.
#[derive(Module, Debug)]
pub struct MossRmsNorm {
    /// The gain over the last dimension.
    pub weight: Param<Tensor<1>>,
}

impl MossRmsNorm {
    fn init(dim: usize, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([dim], device)),
        }
    }

    /// Normalize the last dimension.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let dtype = x.dtype();
        let normalize = |x: Tensor<D>| {
            let mean = x.clone().powi_scalar(2).mean_dim(D - 1);
            x / (mean + RMS_EPS).sqrt()
        };
        let y = if matches!(dtype, DType::F32 | DType::F64) {
            normalize(x)
        } else {
            normalize(x.cast(DType::F32)).cast(dtype)
        };
        y * self.weight.val().unsqueeze::<D>()
    }
}

/// The gated activation: `4·tanh(gate/4)·σ(gate)` times `25·tanh(hidden/25)`.
pub fn situ<const D: usize>(hidden: Tensor<D>, gate: Tensor<D>) -> Tensor<D> {
    let gate = (gate.clone() / 4.0).tanh() * 4.0 * sigmoid(gate);
    gate * ((hidden / 25.0).tanh() * 25.0)
}

/// The RoPE tables of a batch, `[b, h·w + text_steps, head_dim / 2]`: the image
/// tokens in row-major order, then the text. `text_lens` has each row's caption
/// length, at most `text_steps`.
///
/// In f32 throughout, as upstream.
pub fn moss_rope_tables(
    config: &MossDitConfig,
    [h, w]: [usize; 2],
    text_lens: &[usize],
    text_steps: usize,
    device: &Device,
) -> RopeTables {
    let n_bands = config.head_dim() / 8;
    let bands: Vec<f32> = (0..n_bands)
        .map(|j| 1.0 / config.rope_base.powf(j as f32 / n_bands as f32))
        .collect();
    let (b, len, half) = (text_lens.len(), h * w + text_steps, 4 * n_bands);
    let mut cos = Vec::with_capacity(b * len * half);
    let mut sin = Vec::with_capacity(b * len * half);
    let mut push = |coordinates: [f32; 4]| {
        for c in coordinates {
            for band in &bands {
                let (s, c) = (c * band).sin_cos();
                sin.push(s);
                cos.push(c);
            }
        }
    };
    let centred = |i: usize, side: usize| i as f32 - (side as f32 - 1.0) / 2.0;
    for &text_len in text_lens {
        for row in 0..h {
            for col in 0..w {
                push([0.0, text_len as f32, centred(row, h), centred(col, w)]);
            }
        }
        for i in 0..text_steps {
            push([0.0, i as f32, 0.0, 0.0]);
        }
    }
    let table = |values| Tensor::from_data(TensorData::new(values, [b, len, half]), device);
    RopeTables {
        cos: table(cos),
        sin: table(sin),
    }
}

/// Rotate the two halves of each head, `[b, heads, l, head_dim]`.
fn apply_rope(x: Tensor<4>, rope: &RopeTables) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let a = x.clone().narrow(3, 0, half);
    let b = x.narrow(3, half, half);
    let cos: Tensor<4> = rope.cos.clone().unsqueeze_dim(1);
    let sin: Tensor<4> = rope.sin.clone().unsqueeze_dim(1);
    let first = a.clone() * cos.clone() - b.clone() * sin.clone();
    let second = b * cos + a * sin;
    cat(vec![first, second], 3)
}

/// The q/k norms and the head count of one attention.
struct Heads<'a> {
    q_norm: &'a MossRmsNorm,
    k_norm: &'a MossRmsNorm,
    count: usize,
}

/// Self-attention of `[b, l, dim]` projections. `mask` is added to the scores.
fn attention(
    [q, k, v]: [Tensor<3>; 3],
    heads: Heads,
    rope: &RopeTables,
    mask: Option<Tensor<4>>,
) -> Tensor<3> {
    let [b, l, dim] = q.dims();
    let hd = dim / heads.count;
    let split = |t: Tensor<3>| t.reshape([b, l, heads.count, hd]).swap_dims(1, 2);
    let q = apply_rope(heads.q_norm.forward(split(q)), rope);
    let k = apply_rope(heads.k_norm.forward(split(k)), rope);
    let scale = (hd as f64).sqrt();
    let scores = q.matmul(k.swap_dims(2, 3) / scale);
    let scores = match mask {
        Some(mask) => scores + mask,
        None => scores,
    };
    softmax(scores, 3)
        .matmul(split(v))
        .swap_dims(1, 2)
        .reshape([b, l, dim])
}

/// A text refiner block. All its linears have a bias, and q/k/v are fused in
/// the official checkpoint too.
#[derive(Module, Debug)]
pub struct MossTextBlock {
    /// Pre-attention norm.
    pub norm1: MossRmsNorm,
    /// Pre-feed-forward norm.
    pub norm2: MossRmsNorm,
    /// Query norm, per head.
    pub q_norm: MossRmsNorm,
    /// Key norm, per head.
    pub k_norm: MossRmsNorm,
    /// Fused q, k and v.
    pub qkv: BaseLinear,
    /// Attention output.
    pub proj: BaseLinear,
    /// Feed-forward gate.
    pub ffn_gate: BaseLinear,
    /// Feed-forward input.
    pub ffn_up: BaseLinear,
    /// Feed-forward output.
    pub ffn_down: BaseLinear,
    /// Head count.
    #[module(skip)]
    pub heads: usize,
}

impl MossTextBlock {
    fn init(config: &MossDitConfig, device: &Device) -> Self {
        let (d, f) = (config.dim, config.ffn_dim);
        Self {
            norm1: MossRmsNorm::init(d, device),
            norm2: MossRmsNorm::init(d, device),
            q_norm: MossRmsNorm::init(config.head_dim(), device),
            k_norm: MossRmsNorm::init(config.head_dim(), device),
            qkv: base_linear(d, 3 * d, true, device),
            proj: base_linear(d, d, true, device),
            ffn_gate: base_linear(d, f, true, device),
            ffn_up: base_linear(d, f, true, device),
            ffn_down: base_linear(f, d, true, device),
            heads: config.heads,
        }
    }

    fn forward(
        &self,
        x: Tensor<3>,
        rope: &RopeTables,
        mask: Option<Tensor<4>>,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let run = |name: &str, base: &BaseLinear, x: Tensor<3>| {
            site(adapters, &format!("{prefix}.{name}"), base, x)
        };
        let qkv = run("qkv", &self.qkv, self.norm1.forward(x.clone()));
        let dim = qkv.dims()[2] / 3;
        let heads = Heads {
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            count: self.heads,
        };
        let parts = [0, 1, 2].map(|i| qkv.clone().narrow(2, i * dim, dim));
        let x = x + run("proj", &self.proj, attention(parts, heads, rope, mask));
        let y = self.norm2.forward(x.clone());
        let y = situ(
            run("ffn_up", &self.ffn_up, y.clone()),
            run("ffn_gate", &self.ffn_gate, y),
        );
        x + run("ffn_down", &self.ffn_down, y)
    }
}

/// The text path in front of the blocks.
#[derive(Module, Debug)]
pub struct MossTextEmbedder {
    /// `text_dim → dim`.
    pub proj: BaseLinear,
    /// The refiner blocks.
    pub blocks: Vec<MossTextBlock>,
}

impl MossTextEmbedder {
    /// Embed `[b, steps, text_dim]`. `shared` is the whole sequence's; the
    /// text's part of it is used.
    pub fn forward(
        &self,
        text: Tensor<3>,
        shared: &MossShared,
        adapters: Option<&LoraAdapters>,
    ) -> Tensor<3> {
        let steps = text.dims()[1];
        let image = shared.rope.cos.dims()[1] - steps;
        let rope = RopeTables {
            cos: shared.rope.cos.clone().narrow(1, image, steps),
            sin: shared.rope.sin.clone().narrow(1, image, steps),
        };
        let mask = shared.mask.clone().map(|m| m.narrow(3, image, steps));
        let mut x = site(adapters, "text_embedder.proj", &self.proj, text);
        for (i, block) in self.blocks.iter().enumerate() {
            let prefix = format!("text_embedder.blocks.{i}");
            x = block.forward(x, &rope, mask.clone(), adapters, &prefix);
        }
        x
    }
}

/// The timestep MLP, `time_embedding.0` and `.2` in the checkpoint.
#[derive(Module, Debug)]
pub struct MossTimeEmbedding {
    /// `freq_dim → dim`.
    pub fc1: Linear,
    /// `dim → dim`.
    pub fc2: Linear,
}

/// A block's projections, without biases.
#[derive(Module, Debug)]
pub struct MossProjections {
    /// Query.
    pub q: BaseLinear,
    /// Key.
    pub k: BaseLinear,
    /// Value.
    pub v: BaseLinear,
    /// Attention output.
    pub o: BaseLinear,
    /// Feed-forward input: the hidden half, then the gate half.
    pub ffn_up_gate: BaseLinear,
    /// Feed-forward output.
    pub ffn_down: BaseLinear,
}

/// One block of the joint image and text stream.
#[derive(Module, Debug)]
pub struct MossBlock {
    /// Pre-attention norm.
    pub norm1: MossRmsNorm,
    /// Pre-feed-forward norm.
    pub norm2: MossRmsNorm,
    /// Query norm, per head.
    pub q_norm: MossRmsNorm,
    /// Key norm, per head.
    pub k_norm: MossRmsNorm,
    /// The projections, which are the LoRA sites.
    pub proj: MossProjections,
    /// Head count.
    #[module(skip)]
    pub heads: usize,
}

impl MossBlock {
    fn init(config: &MossDitConfig, device: &Device) -> Self {
        let (d, f) = (config.dim, config.ffn_dim);
        Self {
            norm1: MossRmsNorm::init(d, device),
            norm2: MossRmsNorm::init(d, device),
            q_norm: MossRmsNorm::init(config.head_dim(), device),
            k_norm: MossRmsNorm::init(config.head_dim(), device),
            proj: MossProjections {
                q: base_linear(d, d, false, device),
                k: base_linear(d, d, false, device),
                v: base_linear(d, d, false, device),
                o: base_linear(d, d, false, device),
                ffn_up_gate: base_linear(d, 2 * f, false, device),
                ffn_down: base_linear(f, d, false, device),
            },
            heads: config.heads,
        }
    }

    /// Run block `index` on `[b, l, dim]`. The index only names its adapters.
    pub fn forward(
        &self,
        x: Tensor<3>,
        shared: &MossShared,
        adapters: Option<&LoraAdapters>,
        index: usize,
    ) -> Tensor<3> {
        let run = |name: &str, base: &BaseLinear, x: Tensor<3>| {
            site(adapters, &format!("layers.{index}.proj.{name}"), base, x)
        };
        let slot = |i: usize| shared.modulation.clone().narrow(1, i, 1);
        let modulate = |y: Tensor<3>, first: usize| y * (slot(first + 1) + 1.0) + slot(first);

        let y = modulate(self.norm1.forward(x.clone()), 0);
        let qkv = [
            run("q", &self.proj.q, y.clone()),
            run("k", &self.proj.k, y.clone()),
            run("v", &self.proj.v, y),
        ];
        let heads = Heads {
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            count: self.heads,
        };
        let y = attention(qkv, heads, &shared.rope, shared.mask.clone());
        let x = x + run("o", &self.proj.o, y) * slot(2);

        let y = modulate(self.norm2.forward(x.clone()), 3);
        let y = run("ffn_up_gate", &self.proj.ffn_up_gate, y);
        let half = y.dims()[2] / 2;
        let y = situ(y.clone().narrow(2, 0, half), y.narrow(2, half, half));
        x + run("ffn_down", &self.proj.ffn_down, y) * slot(5)
    }
}

/// A batch of caption embeddings, right-padded to one length.
#[derive(Debug, Clone)]
pub struct MossText {
    embeds: Tensor<3>,
    lens: Vec<usize>,
}

impl MossText {
    /// `embeds` is `[b, steps, text_dim]`, and row `i` has `lens[i]` tokens
    /// followed by padding, whose values do not matter. Steps that are padding
    /// in every row are cut off.
    ///
    /// Fails if there is not one length per row, or if one is 0 or more than
    /// `steps`.
    pub fn new(embeds: Tensor<3>, lens: Vec<usize>) -> Result<Self> {
        let [b, steps, _] = embeds.dims();
        ensure!(
            lens.len() == b,
            "{} caption lengths for a batch of {b}",
            lens.len()
        );
        if let Some(bad) = lens.iter().find(|n| !(1..=steps).contains(*n)) {
            bail!("a caption of {bad} tokens in embeddings of {steps} steps");
        }
        let longest = lens.iter().copied().max().unwrap_or(0);
        Ok(Self {
            embeds: embeds.narrow(1, 0, longest),
            lens,
        })
    }

    /// The caption length of each row.
    pub fn lens(&self) -> &[usize] {
        &self.lens
    }

    /// The embeddings, `[b, longest caption, text_dim]`.
    pub fn embeds(&self) -> Tensor<3> {
        self.embeds.clone()
    }

    /// The same batch on the plain device under an autodiff one.
    pub fn inner(&self) -> Self {
        Self {
            embeds: self.embeds.clone().inner(),
            lens: self.lens.clone(),
        }
    }
}

/// What every block of a step reads besides its input. None of it depends on
/// an adapter.
#[derive(Debug, Clone)]
pub struct MossShared {
    /// `[b, 6, dim]`: shift, scale and gate of the attention, then of the
    /// feed-forward.
    pub modulation: Tensor<3>,
    /// `[b, 2, dim]`: shift and scale of the head.
    pub head_modulation: Tensor<3>,
    /// The RoPE tables of the sequence.
    pub rope: RopeTables,
    /// `[b, 1, 1, l]`, added to the attention scores to hide padding. `None`
    /// if no row has padding.
    pub mask: Option<Tensor<4>>,
}

impl MossShared {
    /// These plain-device tensors as constants of an autodiff graph.
    fn lift(&self) -> Self {
        Self {
            modulation: Tensor::from_inner(self.modulation.clone()),
            head_modulation: Tensor::from_inner(self.head_modulation.clone()),
            rope: RopeTables {
                cos: Tensor::from_inner(self.rope.cos.clone()),
                sin: Tensor::from_inner(self.rope.sin.clone()),
            },
            mask: self.mask.clone().map(Tensor::from_inner),
        }
    }
}

/// What [`MossDit::forward_capture`] records for a block-wise backward.
pub struct MossCapture {
    /// The input of each block, in order.
    pub block_inputs: Vec<Tensor<3>>,
    /// The output of the last block.
    pub x_final: Tensor<3>,
    /// The constants the blocks, the text embedder and the head read.
    pub shared: MossShared,
}

/// Activations for locating a parity failure. Rows after a caption's end are
/// not defined.
pub struct MossTrace {
    /// The timestep MLP's output, `[b, dim]`.
    pub time: Tensor<2>,
    /// The constants of the step.
    pub shared: MossShared,
    /// The embedded image tokens.
    pub image: Tensor<3>,
    /// The refined text tokens.
    pub text: Tensor<3>,
    /// The output of each block.
    pub blocks: Vec<Tensor<3>>,
    /// The prediction, `[b, latent_channels, h, w]`.
    pub output: Tensor<4>,
}

/// The MOSS-Image denoiser. Build it with [`load`](Self::load).
#[derive(Module, Debug)]
pub struct MossDit {
    /// Latent pixel to token.
    pub video_embedder: Linear,
    /// The text path.
    pub text_embedder: MossTextEmbedder,
    /// The timestep MLP.
    pub time_embedding: MossTimeEmbedding,
    /// `dim → 6·dim`, shared by all blocks.
    pub shared_block_modulation: Linear,
    /// The blocks.
    pub layers: Vec<MossBlock>,
    /// The head's norm.
    pub final_norm_video: MossRmsNorm,
    /// Token to latent pixel, without a bias.
    pub final_linear_video: Linear,
    /// `dim → 2·dim`, the head's shift and scale.
    pub video_head_modulation: Linear,
    /// The architecture.
    #[module(skip)]
    pub config: MossDitConfig,
}

fn linear(d_in: usize, d_out: usize, bias: bool, device: &Device) -> Linear {
    LinearConfig::new(d_in, d_out).with_bias(bias).init(device)
}

fn base_linear(d_in: usize, d_out: usize, bias: bool, device: &Device) -> BaseLinear {
    BaseLinear::Plain(linear(d_in, d_out, bias, device))
}

impl MossDit {
    /// Build the model with placeholder weights.
    ///
    /// # Panics
    ///
    /// If `dim` is not a multiple of `heads`, a head's width not one of 8, or
    /// `freq_dim` is odd.
    pub fn init(config: MossDitConfig, device: &Device) -> Self {
        assert!(
            config.dim.is_multiple_of(config.heads)
                && config.head_dim().is_multiple_of(8)
                && config.freq_dim.is_multiple_of(2),
            "MOSS-Image needs dim divisible by heads, a head width divisible by 8 and an even \
             freq_dim: {config:?}"
        );
        let d = config.dim;
        Self {
            video_embedder: linear(config.latent_channels, d, true, device),
            text_embedder: MossTextEmbedder {
                proj: base_linear(config.text_dim, d, true, device),
                blocks: (0..TEXT_BLOCKS)
                    .map(|_| MossTextBlock::init(&config, device))
                    .collect(),
            },
            time_embedding: MossTimeEmbedding {
                fc1: linear(config.freq_dim, d, true, device),
                fc2: linear(d, d, true, device),
            },
            shared_block_modulation: linear(d, 6 * d, true, device),
            layers: (0..config.layers)
                .map(|_| MossBlock::init(&config, device))
                .collect(),
            final_norm_video: MossRmsNorm::init(d, device),
            final_linear_video: linear(d, config.latent_channels, false, device),
            video_head_modulation: linear(d, 2 * d, true, device),
            config,
        }
    }

    /// The renames from checkpoint keys to module paths, to apply after
    /// [`adapt_checkpoint`].
    pub fn key_remap() -> [(&'static str, &'static str); 2] {
        [
            (r"^time_embedding\.0\.", "time_embedding.fc1."),
            (r"^time_embedding\.2\.", "time_embedding.fc2."),
        ]
    }

    /// Load a single-file checkpoint with separate or fused q/k/v, in bf16, f16,
    /// f32 or ComfyUI's scaled fp8. Weights take the device's float precision.
    ///
    /// Fails on a missing parameter, on a tensor the model does not have, on a
    /// wrong shape and on integer weights. For a quantized base, call
    /// [`load_quant_module`](crate::diffusion_trainer::load_quant_module) on
    /// [`into_quantized_chunked`](Self::into_quantized_chunked)'s result.
    pub fn load(config: MossDitConfig, path: &Path, device: &Device) -> Result<Self> {
        let context = || format!("loading the MOSS-Image denoiser from {}", path.display());
        let tensors = if is_fp8_checkpoint(path)? {
            load_fp8_snapshots(path)
        } else {
            load_plain_snapshots(path, WeightFile::Denoiser)
        }
        .and_then(adapt_checkpoint)
        .with_context(context)?;
        let remapper = KeyRemapper::from_patterns(Self::key_remap().to_vec())
            .expect("the key patterns are valid");
        let (tensors, _) = remapper.remap(tensors);

        let mut model = Self::init(config, device);
        let adapter = PyTorchToBurnAdapter.chain(FloatParams::on(device));
        // `BaseLinear` is an enum: without the last argument its variant name
        // would be part of every key.
        let result = model.apply(tensors, None, Some(Box::new(adapter)), true);
        for (problem, found) in [
            ("could not load", format!("{:?}", result.errors)),
            ("lacks parameters", format!("{:?}", result.missing)),
            (
                "has tensors the model does not",
                format!("{:?}", result.unused),
            ),
        ] {
            if found != "[]" {
                return Err(anyhow::anyhow!("the file {problem}: {found}")).with_context(context);
            }
        }
        Ok(model)
    }

    /// [`MossDitConfig::injectable_sites`] of this model.
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        self.config.injectable_sites()
    }

    /// Quantize the blocks' projections (`Q8S` or `Q4S`) at the default
    /// row-chunk threshold.
    pub fn into_quantized(self, value: QuantValue, device: &Device) -> Self {
        self.into_quantized_chunked(value, u64::from(DEFAULT_DEQUANT_CHUNK_MIB) << 20, device)
    }

    /// [`into_quantized`](Self::into_quantized) with a row-chunk threshold in
    /// bytes (`0` disables chunking).
    ///
    /// The text embedder, the modulation, the embedders and the head keep full
    /// precision, as in ai-toolkit and in ComfyUI's int8 files. At the released
    /// size they are 0.33 of 5.1 billion parameters.
    pub fn into_quantized_chunked(
        mut self,
        value: QuantValue,
        chunk_bytes: u64,
        _device: &Device,
    ) -> Self {
        for (_, base) in self.all_base_linears_mut() {
            quantize_field(base, value, chunk_bytes);
        }
        self
    }

    /// Every injectable site with a mutable handle, in the order of
    /// [`injectable_sites`](Self::injectable_sites).
    pub fn base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        let mut out = block_sites(&mut self.layers);
        out.push(("text_embedder.proj".into(), &mut self.text_embedder.proj));
        for (i, block) in self.text_embedder.blocks.iter_mut().enumerate() {
            for (name, base) in [
                ("qkv", &mut block.qkv),
                ("proj", &mut block.proj),
                ("ffn_gate", &mut block.ffn_gate),
                ("ffn_up", &mut block.ffn_up),
                ("ffn_down", &mut block.ffn_down),
            ] {
                out.push((format!("text_embedder.blocks.{i}.{name}"), base));
            }
        }
        out
    }

    /// The linears [`into_quantized`](Self::into_quantized) quantizes: the
    /// blocks' projections.
    pub fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        block_sites(&mut self.layers)
    }

    /// Predict `noise − data` for the noisy `latent` `[b, latent_channels, h, w]`
    /// at each row's `sigma` in `[0, 1]`.
    ///
    /// # Panics
    ///
    /// If the batch sizes or the channel count do not fit.
    pub fn forward(&self, latent: Tensor<4>, text: &MossText, sigma: &[f32]) -> Tensor<4> {
        self.forward_inner(latent, text, sigma, None)
    }

    /// [`forward`](Self::forward) with LoRA updates added at their sites.
    pub fn forward_with_adapters(
        &self,
        latent: Tensor<4>,
        text: &MossText,
        sigma: &[f32],
        adapters: &LoraAdapters,
    ) -> Tensor<4> {
        self.forward_inner(latent, text, sigma, Some(adapters))
    }

    fn forward_inner(
        &self,
        latent: Tensor<4>,
        text: &MossText,
        sigma: &[f32],
        adapters: Option<&LoraAdapters>,
    ) -> Tensor<4> {
        let [_, _, h, w] = latent.dims();
        let shared = self.shared(&latent, text, sigma);
        let mut x = self.embed(latent, text, &shared, adapters);
        for (i, block) in self.layers.iter().enumerate() {
            x = block.forward(x, &shared, adapters, i);
        }
        self.head(x, &shared, [h, w])
    }

    /// [`forward`](Self::forward), keeping its intermediate activations.
    pub fn forward_trace(&self, latent: Tensor<4>, text: &MossText, sigma: &[f32]) -> MossTrace {
        let [_, _, h, w] = latent.dims();
        let time = self.time(sigma, &latent.device());
        let capture = self.forward_capture(latent, text, sigma, None);
        let joined = capture.block_inputs[0].clone();
        let steps = text.embeds.dims()[1];
        let mut blocks = capture.block_inputs[1..].to_vec();
        blocks.push(capture.x_final.clone());
        MossTrace {
            time,
            image: joined.clone().narrow(1, 0, h * w),
            text: joined.narrow(1, h * w, steps),
            blocks,
            output: self.head(capture.x_final, &capture.shared, [h, w]),
            shared: capture.shared,
        }
    }

    /// Run everything before the head, recording each block's input.
    pub fn forward_capture(
        &self,
        latent: Tensor<4>,
        text: &MossText,
        sigma: &[f32],
        adapters: Option<&LoraAdapters>,
    ) -> MossCapture {
        let shared = self.shared(&latent, text, sigma);
        let mut x = self.embed(latent, text, &shared, adapters);
        let mut block_inputs = Vec::with_capacity(self.layers.len());
        for (i, block) in self.layers.iter().enumerate() {
            block_inputs.push(x.clone());
            x = block.forward(x, &shared, adapters, i);
        }
        MossCapture {
            block_inputs,
            x_final: x,
            shared,
        }
    }

    /// The timestep embedding, `[b, dim]`. The sinusoid is computed in f64, as
    /// upstream.
    fn time(&self, sigma: &[f32], device: &Device) -> Tensor<2> {
        let (b, half) = (sigma.len(), self.config.freq_dim / 2);
        let mut values = Vec::with_capacity(b * 2 * half);
        for &sigma in sigma {
            let t = f64::from(sigma * TIMESTEP_SCALE);
            let phase = (0..half).map(|k| t * 1e4f64.powf(-(k as f64) / half as f64));
            values.extend(phase.clone().map(|p| p.cos() as f32));
            values.extend(phase.map(|p| p.sin() as f32));
        }
        let wave = Tensor::<2>::from_data(TensorData::new(values, [b, 2 * half]), device);
        let time = &self.time_embedding;
        time.fc2.forward(silu(time.fc1.forward(wave)))
    }

    /// The constants of a step on `latent`'s grid.
    fn shared(&self, latent: &Tensor<4>, text: &MossText, sigma: &[f32]) -> MossShared {
        let [b, c, h, w] = latent.dims();
        assert_eq!(c, self.config.latent_channels, "latent channels");
        assert_eq!(text.lens.len(), b, "captions for a batch of {b}");
        assert_eq!(sigma.len(), b, "timesteps for a batch of {b}");
        let device = latent.device();
        let d = self.config.dim;
        let time = self.time(sigma, &device);
        let steps = text.embeds.dims()[1];
        let image = h * w;
        let mask = text.lens.iter().any(|&n| n < steps).then(|| {
            let mut values = vec![0.0f32; b * (image + steps)];
            for (row, &n) in values.chunks_mut(image + steps).zip(&text.lens) {
                row[image + n..].fill(MASK_NEG);
            }
            Tensor::from_data(TensorData::new(values, [b, 1, 1, image + steps]), &device)
        });
        MossShared {
            modulation: self
                .shared_block_modulation
                .forward(time.clone())
                .reshape([b, 6, d]),
            head_modulation: self.video_head_modulation.forward(time).reshape([b, 2, d]),
            rope: moss_rope_tables(&self.config, [h, w], &text.lens, steps, &device),
            mask,
        }
    }

    /// The input of the first block: image tokens, then text tokens.
    fn embed(
        &self,
        latent: Tensor<4>,
        text: &MossText,
        shared: &MossShared,
        adapters: Option<&LoraAdapters>,
    ) -> Tensor<3> {
        let [b, c, h, w] = latent.dims();
        let pixels = latent.reshape([b, c, h * w]).swap_dims(1, 2);
        let image = self.video_embedder.forward(pixels);
        let text = self
            .text_embedder
            .forward(text.embeds.clone(), shared, adapters);
        cat(vec![image, text], 1)
    }

    /// The prediction `[b, latent_channels, h, w]` from the last block's output.
    pub fn head(&self, x: Tensor<3>, shared: &MossShared, [h, w]: [usize; 2]) -> Tensor<4> {
        let b = x.dims()[0];
        let slot = |i: usize| shared.head_modulation.clone().narrow(1, i, 1);
        let x = self.final_norm_video.forward(x.narrow(1, 0, h * w));
        let x = self
            .final_linear_video
            .forward(x * (slot(1) + 1.0) + slot(0));
        x.swap_dims(1, 2)
            .reshape([b, self.config.latent_channels, h, w])
    }
}

fn block_sites(layers: &mut [MossBlock]) -> Vec<(String, &mut BaseLinear)> {
    let mut out = Vec::with_capacity(layers.len() * 6);
    for (i, block) in layers.iter_mut().enumerate() {
        let p = &mut block.proj;
        for (name, base) in [
            ("q", &mut p.q),
            ("k", &mut p.k),
            ("v", &mut p.v),
            ("o", &mut p.o),
            ("ffn_up_gate", &mut p.ffn_up_gate),
            ("ffn_down", &mut p.ffn_down),
        ] {
            out.push((format!("layers.{i}.proj.{name}"), base));
        }
    }
    out
}

impl QuantizableBase for MossDit {
    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        MossDit::all_base_linears_mut(self)
    }

    fn adapt_checkpoint(tensors: Vec<PackTensor>) -> Result<Vec<PackTensor>> {
        adapt_checkpoint(tensors)
    }
}

/// Bring a checkpoint to the official layout: drop the `rope.bands` buffer and
/// split each block's `proj.qkv.weight` into `proj.q`, `proj.k` and `proj.v`.
///
/// Each part stays lazy: it reads the fused tensor when it is itself read, so
/// one fused weight is in memory at a time.
pub fn adapt_checkpoint(tensors: Vec<PackTensor>) -> Result<Vec<PackTensor>> {
    let names: HashSet<String> = tensors.iter().map(|t| t.name.clone()).collect();
    let mut out = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        if tensor.name == "rope.bands" {
            continue;
        }
        let Some(stem) = tensor.name.strip_suffix(".proj.qkv.weight") else {
            out.push(tensor);
            continue;
        };
        for part in ["q", "k", "v"] {
            let separate = format!("{stem}.proj.{part}.weight");
            ensure!(
                !names.contains(&separate),
                "the file has both {} and {separate}",
                tensor.name
            );
        }
        out.extend(split_rows(&tensor, stem)?);
    }
    Ok(out)
}

fn split_rows(fused: &PackTensor, stem: &str) -> Result<[PackTensor; 3]> {
    let shape = fused.shape.to_vec();
    ensure!(
        shape.len() == 2 && shape[0].is_multiple_of(3),
        "{} is {shape:?}, which does not split into q, k and v",
        fused.name
    );
    let part_shape = vec![shape[0] / 3, shape[1]];
    Ok([(0, "q"), (1, "k"), (2, "v")].map(|(i, part)| {
        let (source, shape, dtype) = (fused.clone(), part_shape.clone(), fused.dtype);
        bridge::deferred(
            format!("{stem}.proj.{part}.weight"),
            dtype,
            part_shape.clone().into(),
            None,
            move || {
                let bytes = source.to_bytes()?;
                let len = bytes.len() / 3;
                let rows = bytes[i * len..(i + 1) * len].to_vec();
                Ok(TensorData::from_bytes_vec(rows, shape.clone(), dtype))
            },
        )
    }))
}

/// One training step that keeps only the block inputs and recomputes each block
/// in the backward, as [`crate::block_ckpt`] does for Krea 2.
///
/// Returns the loss, `mean((prediction − target)²)`, and the gradients of every
/// adapter in `set`, scaled by `loss_scale`. `model` and the tensors are on the
/// plain device, `set` on the autodiff one. Adapter dropout must be 0, since a
/// block is run twice.
///
/// The text embedder runs before the blocks and its sites are adapters too, so
/// the sweep does not end at the first block: the gradient of that block's text
/// rows is carried through the text embedder when `set` has an adapter there.
///
/// # Errors
///
/// If the device reports an error when the loss is read.
///
/// # Panics
///
/// If `set` names a site this model does not have.
pub fn checkpointed_step(
    model: &MossDit,
    set: &LoraAdapters,
    latent: Tensor<4>,
    text: &MossText,
    sigma: &[f32],
    target: Tensor<4>,
    loss_scale: f32,
) -> Result<(f32, GradientsParams), TensorReadError> {
    let [_, _, h, w] = latent.dims();
    let set = set.valid();
    let capture = model.forward_capture(latent, text, sigma, Some(&set));
    let shared = capture.shared.lift();

    // The adapters whose path starts with `prefix`, tracked on a new graph.
    let subset = |prefix: &str| -> LoraAdapters {
        let (deltas, targets) = set
            .targets
            .iter()
            .zip(&set.deltas)
            .filter(|(path, _)| path.starts_with(prefix))
            .map(|(path, delta)| (delta.clone(), path.clone()))
            .unzip();
        LoraAdapters { deltas, targets }.train()
    };
    let mut out = GradientsParams::new();
    let mut register = |adapters: &LoraAdapters, grads: &mut burn::tensor::Gradients| {
        for delta in &adapters.deltas {
            for weight in [&delta.lora_a.weight, &delta.lora_b.weight] {
                let grad = weight
                    .val()
                    .grad_remove(grads)
                    .expect("the adapter's site is in the replayed part");
                out.register::<2>(weight.id, grad);
            }
        }
    };

    let (loss, mut cotangent) = {
        let x: Tensor<3> = Tensor::from_inner(capture.x_final).require_grad();
        let diff = model.head(x.clone(), &shared, [h, w]) - Tensor::from_inner(target);
        let loss = diff.clone().mul(diff).mean();
        let value: f32 = loss.clone().try_into_scalar()?;
        let mut grads = (loss * loss_scale).backward();
        let grad = x
            .grad_remove(&mut grads)
            .expect("the head reads the last block's output");
        (value, grad)
    };

    // `(y ⊙ g).sum().backward()` seeds the backward of `y` with `g` exactly.
    for (i, (block, input)) in model
        .layers
        .iter()
        .zip(capture.block_inputs)
        .enumerate()
        .rev()
    {
        let adapters = subset(&format!("layers.{i}."));
        let x: Tensor<3> = Tensor::from_inner(input).require_grad();
        let y = block.forward(x.clone(), &shared, Some(&adapters), i);
        let mut grads = (y * Tensor::from_inner(cotangent)).sum().backward();
        register(&adapters, &mut grads);
        cotangent = x
            .grad_remove(&mut grads)
            .expect("the block reads its input");
    }

    let adapters = subset("text_embedder.");
    if !adapters.deltas.is_empty() {
        let embeds = Tensor::from_inner(text.embeds.clone());
        let steps = text.embeds.dims()[1];
        let y = model
            .text_embedder
            .forward(embeds, &shared, Some(&adapters));
        let seed = Tensor::from_inner(cotangent.narrow(1, h * w, steps));
        let mut grads = (y * seed).sum().backward();
        register(&adapters, &mut grads);
    }
    assert_eq!(
        out.len(),
        2 * set.deltas.len(),
        "an adapter targets a site MOSS-Image does not have: {:?}",
        set.targets
    );
    Ok((loss, out))
}

//! The FLUX.2 autoencoder (`AutoencoderKLFlux2`), encode path only (#238): the
//! image → latent stage of MOSS-Image and Fibo 2.0.
//!
//! Where the Qwen-Image VAE ([`crate::qwen_vae`]) yields 16 channels at 1/8 of
//! the image, this one yields **128 channels at 1/16**: a 32-channel posterior
//! mean at 1/8, packed 2×2 into channels, then normalised by batch-norm
//! statistics. Those statistics are checkpoint tensors (`bn.running_mean`,
//! `bn.running_var`), not config values.
//!
//! ## Where the steps come from
//!
//! diffusers' `AutoencoderKLFlux2.encode` stops at the posterior. The packing
//! and the normalisation are in `Flux2Pipeline`; Black Forest Labs' own
//! `AutoEncoder.encode`, ComfyUI's and DiffSynth-Studio's (the MOSS-Image
//! training path) do all of it in the VAE. All four agree on both:
//!
//! - Packed channel `c * 4 + i * 2 + j` holds latent channel `c` at row
//!   `2y + i`, column `2x + j`.
//! - `latent = (packed - running_mean) / sqrt(running_var + 1e-4)`.
//!
//! ## Two key layouts, one network
//!
//! | File | Layout | quant conv |
//! |---|---|---|
//! | `flux2-vae_small.safetensors`, a diffusers `vae/` folder | [`Diffusers`](Flux2VaeLayout::Diffusers) | `quant_conv.*` |
//! | `flux2-vae.safetensors` | [`Bfl`](Flux2VaeLayout::Bfl) | `encoder.quant_conv.*` |
//!
//! BFL's encoder owns its `quant_conv`, so a BFL file has it under `encoder.`
//! and a search for a top-level `quant_conv` finds nothing. It is not an
//! identity and it is not folded into `conv_out`: [`Flux2Vae::load`] refuses a
//! file that has it in neither place.
//!
//! Parity is proven by `tests/flux2_vae_parity.rs` against
//! `reference/flux2_vae_reference.py`.

use crate::fp8::{WeightFile, load_plain_snapshots};
use anyhow::{Context, Result, bail, ensure};
use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, PaddingConfig2d};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{FloatCastAdapter, ModuleSnapshot, bridge};
use regex::Regex;
use std::collections::BTreeMap;
use std::path::Path;

/// Side of the square of latent pixels packed into channels.
const PATCH: usize = 2;

/// Epsilon of every group norm in the encoder, in diffusers and in BFL's code.
const NORM_EPS: f64 = 1e-6;

/// Static architecture of an `AutoencoderKLFlux2` encoder. Field names are those
/// of the diffusers config.
#[derive(Debug, Clone, PartialEq)]
pub struct Flux2VaeConfig {
    /// Channel width of each encoder stage. Every stage but the last halves the
    /// resolution.
    pub block_out_channels: Vec<usize>,
    /// Residual blocks per stage.
    pub layers_per_block: usize,
    /// Channels of the posterior mean, before packing.
    pub latent_channels: usize,
    /// Groups of every group norm.
    pub norm_num_groups: usize,
    /// Added to the running variance before its square root.
    pub batch_norm_eps: f64,
}

impl Flux2VaeConfig {
    /// The FLUX.2 encoder. Every published variant shares it: the "small
    /// decoder" one differs only in its decoder.
    pub fn flux2() -> Self {
        Self {
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            latent_channels: 32,
            norm_num_groups: 32,
            batch_norm_eps: 1e-4,
        }
    }

    /// The offline fixture's config. Must match `TINY_CFG` in
    /// `reference/flux2_vae_reference.py`.
    pub fn tiny() -> Self {
        Self {
            block_out_channels: vec![8, 16, 16, 16],
            layers_per_block: 2,
            latent_channels: 4,
            norm_num_groups: 4,
            batch_norm_eps: 1e-4,
        }
    }

    /// Image pixels per packed latent pixel, per side: 16 for the real model.
    pub fn spatial_compression(&self) -> usize {
        PATCH << (self.block_out_channels.len() - 1)
    }

    /// Channels of the packed latent: 128 for the real model.
    pub fn packed_channels(&self) -> usize {
        self.latent_channels * PATCH * PATCH
    }
}

fn group_norm(config: &Flux2VaeConfig, channels: usize, device: &Device) -> GroupNorm {
    GroupNormConfig::new(config.norm_num_groups, channels)
        .with_epsilon(NORM_EPS)
        .init(device)
}

fn conv3x3(from: usize, to: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([from, to], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .init(device)
}

fn conv1x1(from: usize, to: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([from, to], [1, 1]).init(device)
}

/// A residual block (`ResnetBlock2D` without a time embedding).
#[derive(Module, Debug)]
pub struct Flux2ResBlock {
    /// Norm before `conv1`.
    pub norm1: GroupNorm,
    /// First 3×3 conv (`in → out`).
    pub conv1: Conv2d,
    /// Norm before `conv2`.
    pub norm2: GroupNorm,
    /// Second 3×3 conv (`out → out`).
    pub conv2: Conv2d,
    /// 1×1 shortcut, present only when the width changes.
    pub conv_shortcut: Option<Conv2d>,
}

impl Flux2ResBlock {
    fn init(config: &Flux2VaeConfig, from: usize, to: usize, device: &Device) -> Self {
        Self {
            norm1: group_norm(config, from, device),
            conv1: conv3x3(from, to, device),
            norm2: group_norm(config, to, device),
            conv2: conv3x3(to, to, device),
            conv_shortcut: (from != to).then(|| conv1x1(from, to, device)),
        }
    }

    /// `[b, in, h, w]` → `[b, out, h, w]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let shortcut = match &self.conv_shortcut {
            Some(conv) => conv.forward(x.clone()),
            None => x.clone(),
        };
        let y = self.conv1.forward(silu(self.norm1.forward(x)));
        self.conv2.forward(silu(self.norm2.forward(y))) + shortcut
    }
}

/// The mid block's single-head spatial self-attention.
///
/// The projections are 1×1 convs, as BFL stores them; diffusers stores the same
/// weights as linears, which the loader reshapes.
#[derive(Module, Debug)]
pub struct Flux2Attention {
    /// Norm before the projections.
    pub group_norm: GroupNorm,
    /// Query projection.
    pub to_q: Conv2d,
    /// Key projection.
    pub to_k: Conv2d,
    /// Value projection.
    pub to_v: Conv2d,
    /// Output projection.
    pub to_out: Conv2d,
}

impl Flux2Attention {
    fn init(config: &Flux2VaeConfig, channels: usize, device: &Device) -> Self {
        let projection = || conv1x1(channels, channels, device);
        Self {
            group_norm: group_norm(config, channels, device),
            to_q: projection(),
            to_k: projection(),
            to_v: projection(),
            to_out: projection(),
        }
    }

    /// `[b, c, h, w]` → same shape, with the residual added.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let normed = self.group_norm.forward(x.clone());
        // Each [b, h·w, c].
        let project = |conv: &Conv2d| {
            conv.forward(normed.clone())
                .reshape([b, c, h * w])
                .swap_dims(1, 2)
        };
        let (q, k, v) = (
            project(&self.to_q),
            project(&self.to_k),
            project(&self.to_v),
        );
        let scores = q.matmul(k.swap_dims(1, 2)).div_scalar((c as f64).sqrt());
        let mixed = softmax(scores, 2).matmul(v);
        let mixed = mixed.swap_dims(1, 2).reshape([b, c, h, w]);
        self.to_out.forward(mixed) + x
    }
}

/// One encoder stage: residual blocks, then a downsample in every stage but the
/// last.
#[derive(Module, Debug)]
pub struct Flux2DownBlock {
    /// The stage's residual blocks.
    pub resnets: Vec<Flux2ResBlock>,
    /// Stride-2 3×3 conv over an input padded by one zero row and column at the
    /// bottom and right.
    pub downsample: Option<Conv2d>,
}

impl Flux2DownBlock {
    fn forward(&self, mut x: Tensor<4>) -> Tensor<4> {
        for resnet in &self.resnets {
            x = resnet.forward(x);
        }
        match &self.downsample {
            Some(conv) => conv.forward(x),
            None => x,
        }
    }
}

/// The mid block: residual block, attention, residual block.
#[derive(Module, Debug)]
pub struct Flux2MidBlock {
    /// The two residual blocks.
    pub resnets: Vec<Flux2ResBlock>,
    /// The attention between them.
    pub attention: Flux2Attention,
}

impl Flux2MidBlock {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.resnets[0].forward(x);
        let x = self.attention.forward(x);
        self.resnets[1].forward(x)
    }
}

/// The encoder trunk, up to the unquantised moments.
#[derive(Module, Debug)]
pub struct Flux2Encoder {
    /// Input conv, RGB → the first stage's width.
    pub conv_in: Conv2d,
    /// The stages.
    pub down_blocks: Vec<Flux2DownBlock>,
    /// Mid block at the deepest width.
    pub mid_block: Flux2MidBlock,
    /// Output norm.
    pub conv_norm_out: GroupNorm,
    /// Output conv, to `2 * latent_channels` moments.
    pub conv_out: Conv2d,
}

impl Flux2Encoder {
    fn init(config: &Flux2VaeConfig, device: &Device) -> Self {
        let widths = &config.block_out_channels;
        let (first, deepest) = (widths[0], widths[widths.len() - 1]);
        let mut from = first;
        let down_blocks = widths
            .iter()
            .enumerate()
            .map(|(i, &to)| {
                let resnets = (0..config.layers_per_block)
                    .map(|_| {
                        let block = Flux2ResBlock::init(config, from, to, device);
                        from = to;
                        block
                    })
                    .collect();
                let downsample = (i + 1 < widths.len()).then(|| {
                    Conv2dConfig::new([to, to], [3, 3])
                        .with_stride([2, 2])
                        // (top, left, bottom, right)
                        .with_padding(PaddingConfig2d::Explicit(0, 0, 1, 1))
                        .init(device)
                });
                Flux2DownBlock {
                    resnets,
                    downsample,
                }
            })
            .collect();
        let mid_resnet = || Flux2ResBlock::init(config, deepest, deepest, device);
        Self {
            conv_in: conv3x3(3, first, device),
            down_blocks,
            mid_block: Flux2MidBlock {
                resnets: vec![mid_resnet(), mid_resnet()],
                attention: Flux2Attention::init(config, deepest, device),
            },
            conv_norm_out: group_norm(config, deepest, device),
            conv_out: conv3x3(deepest, 2 * config.latent_channels, device),
        }
    }
}

/// The checkpoint's batch-norm statistics over the packed latent.
#[derive(Module, Debug)]
pub struct Flux2LatentNorm {
    /// Per-channel mean.
    pub running_mean: Param<Tensor<1>>,
    /// Per-channel variance.
    pub running_var: Param<Tensor<1>>,
}

impl Flux2LatentNorm {
    /// `(x - mean) / sqrt(var + eps)`, per channel.
    fn forward(&self, x: Tensor<4>, eps: f64) -> Tensor<4> {
        let per_channel = |t: Tensor<1>| {
            let [channels] = t.dims();
            t.reshape([1, channels, 1, 1])
        };
        let std = self.running_var.val().add_scalar(eps).sqrt();
        (x - per_channel(self.running_mean.val())) / per_channel(std)
    }
}

/// Pack each 2×2 square of latent pixels into channels:
/// `[b, c, 2h, 2w]` → `[b, 4c, h, w]`, with output channel `c * 4 + i * 2 + j`
/// holding channel `c` at row `2y + i`, column `2x + j`.
///
/// The order within a patch is [`crate::mmdit::patchify`]'s. A denoiser would
/// train on any other order without an error.
pub fn pack_latent(latent: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = latent.dims();
    let (h, w) = (h / PATCH, w / PATCH);
    latent
        .reshape([b, c, h, PATCH, w, PATCH])
        .permute([0, 1, 3, 5, 2, 4])
        .reshape([b, c * PATCH * PATCH, h, w])
}

/// Intermediate activations of [`Flux2Vae::encode_trace`], so that a parity
/// failure names its stage.
pub struct Flux2VaeEncodeTrace {
    /// After `encoder.conv_in`.
    pub after_conv_in: Tensor<4>,
    /// After the last down block.
    pub after_down: Tensor<4>,
    /// After the mid block.
    pub after_mid: Tensor<4>,
    /// The posterior's mean and log-variance, after `quant_conv`.
    pub moments: Tensor<4>,
    /// The posterior's mode, which is its mean.
    pub latent_mode: Tensor<4>,
    /// The mode packed 2×2 into channels.
    pub packed: Tensor<4>,
    /// The normalised packed latent: what training consumes.
    pub latent: Tensor<4>,
}

/// The key scheme of a FLUX.2 VAE file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flux2VaeLayout {
    /// diffusers: `encoder.down_blocks.N.resnets.M.*`.
    Diffusers,
    /// Black Forest Labs / LDM: `encoder.down.N.block.M.*`.
    Bfl,
}

impl Flux2VaeLayout {
    /// Recognise the layout from a file's tensor names.
    fn of<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let (mut diffusers, mut bfl) = (false, false);
        for name in names {
            diffusers |=
                name.starts_with("encoder.down_blocks.") || name.starts_with("encoder.mid_block.");
            bfl |= name.starts_with("encoder.down.") || name.starts_with("encoder.mid.");
        }
        match (diffusers, bfl) {
            (true, false) => Ok(Self::Diffusers),
            (false, true) => Ok(Self::Bfl),
            (true, true) => bail!(
                "it mixes two key layouts: both encoder.down_blocks.* / encoder.mid_block.* \
                 (diffusers) and encoder.down.* / encoder.mid.* (BFL) are present"
            ),
            (false, false) => bail!(
                "it is not a FLUX.2 VAE: it has neither encoder.down_blocks.* (diffusers) nor \
                 encoder.down.* (BFL) tensors"
            ),
        }
    }

    /// Regex → replacement pairs from this layout's keys to [`Flux2Vae`]'s
    /// parameter paths, applied in order.
    fn renames(self) -> Vec<(&'static str, &'static str)> {
        let mut renames = match self {
            Self::Diffusers => vec![
                (r"\.downsamplers\.0\.conv\.", ".downsample."),
                (r"\.attentions\.0\.to_out\.0\.", ".attention.to_out."),
                (r"\.attentions\.0\.", ".attention."),
            ],
            Self::Bfl => vec![
                // ComfyUI re-saves this layout with a top-level quant_conv,
                // which needs no rename.
                (r"^encoder\.quant_conv\.", "quant_conv."),
                (
                    r"^encoder\.down\.(\d+)\.block\.",
                    "encoder.down_blocks.${1}.resnets.",
                ),
                (
                    r"^encoder\.down\.(\d+)\.downsample\.conv\.",
                    "encoder.down_blocks.${1}.downsample.",
                ),
                (r"^encoder\.mid\.block_1\.", "encoder.mid_block.resnets.0."),
                (r"^encoder\.mid\.block_2\.", "encoder.mid_block.resnets.1."),
                (
                    r"^encoder\.mid\.attn_1\.norm\.",
                    "encoder.mid_block.attention.group_norm.",
                ),
                (
                    r"^encoder\.mid\.attn_1\.([qkv])\.",
                    "encoder.mid_block.attention.to_${1}.",
                ),
                (
                    r"^encoder\.mid\.attn_1\.proj_out\.",
                    "encoder.mid_block.attention.to_out.",
                ),
                (r"\.nin_shortcut\.", ".conv_shortcut."),
                (r"^encoder\.norm_out\.", "encoder.conv_norm_out."),
            ],
        };
        // burn's GroupNorm calls its weight and bias gamma and beta.
        renames.extend([
            (
                r"\.(norm1|norm2|group_norm|conv_norm_out)\.weight$",
                ".${1}.gamma",
            ),
            (
                r"\.(norm1|norm2|group_norm|conv_norm_out)\.bias$",
                ".${1}.beta",
            ),
        ]);
        renames
    }
}

/// Tensors of a FLUX.2 VAE file that encoding does not use. The batch counter
/// only matters while the statistics are being trained.
fn is_ignored(name: &str) -> bool {
    name.starts_with("decoder.")
        || name.starts_with("post_quant_conv.")
        || name == "bn.num_batches_tracked"
}

/// The FLUX.2 autoencoder's encode path. Build it with [`Flux2Vae::load`].
#[derive(Module, Debug)]
pub struct Flux2Vae {
    /// The encoder trunk.
    pub encoder: Flux2Encoder,
    /// 1×1 conv over the moments.
    pub quant_conv: Conv2d,
    /// Statistics that normalise the packed latent.
    pub bn: Flux2LatentNorm,
    /// The architecture.
    #[module(skip)]
    pub config: Flux2VaeConfig,
}

impl Flux2Vae {
    /// A VAE of the right shapes with placeholder weights.
    pub fn init(config: Flux2VaeConfig, device: &Device) -> Self {
        let moments = 2 * config.latent_channels;
        let packed = config.packed_channels();
        Self {
            encoder: Flux2Encoder::init(&config, device),
            quant_conv: conv1x1(moments, moments, device),
            bn: Flux2LatentNorm {
                running_mean: Param::from_tensor(Tensor::zeros([packed], device)),
                running_var: Param::from_tensor(Tensor::ones([packed], device)),
            },
            config,
        }
    }

    /// Load the encoder from a FLUX.2 VAE file in either key layout, recognised
    /// from the file's header. Weights are cast to `device`'s float dtype.
    ///
    /// Decoder tensors are ignored. Any other tensor the encoder does not use,
    /// and any encoder tensor the file lacks, is an error.
    pub fn load(path: &Path, config: Flux2VaeConfig, device: &Device) -> Result<Self> {
        load_plain_snapshots(path, WeightFile::Vae)
            .and_then(|tensors| Self::from_tensors(tensors, config, device))
            .with_context(|| format!("loading the FLUX.2 VAE from {}", path.display()))
    }

    fn from_tensors(
        tensors: Vec<PackTensor>,
        config: Flux2VaeConfig,
        device: &Device,
    ) -> Result<Self> {
        let layout = Flux2VaeLayout::of(tensors.iter().map(|t| t.name.as_str()))?;
        let renames: Vec<(Regex, &str)> = layout
            .renames()
            .into_iter()
            .map(|(pattern, to)| (Regex::new(pattern).expect("a valid rename pattern"), to))
            .collect();

        // Parameter path -> the file's name for it.
        let mut sources: BTreeMap<String, String> = BTreeMap::new();
        let mut renamed = Vec::new();
        for tensor in tensors {
            if is_ignored(&tensor.name) {
                continue;
            }
            ensure!(
                tensor.dtype.is_float(),
                "'{}' is stored as {:?}, but the encoder's weights are floats",
                tensor.name,
                tensor.dtype
            );
            let mut path = tensor.name.clone();
            for (pattern, to) in &renames {
                path = pattern.replace(&path, *to).into_owned();
            }
            if let Some(other) = sources.insert(path.clone(), tensor.name.clone()) {
                bail!(
                    "'{other}' and '{}' are both the encoder's {path}",
                    tensor.name
                );
            }
            renamed.push(as_parameter(tensor, path));
        }

        if !sources.contains_key("quant_conv.weight") {
            bail!(
                "it has no quant_conv: neither quant_conv.weight nor, in the BFL layout, \
                 encoder.quant_conv.weight. Every FLUX.2 VAE applies one, so leaving it out \
                 would give wrong latents"
            );
        }

        let mut vae = Self::init(config, device);
        let cast = FloatCastAdapter::to(device.settings().float_dtype.into());
        let result = vae.apply(renamed, None, Some(Box::new(cast)), true);
        ensure!(
            result.errors.is_empty(),
            "tensors do not fit the encoder: {:?}",
            result.errors
        );
        ensure!(
            result.missing.is_empty(),
            "encoder tensors are missing: {:?}",
            result.missing
        );
        let unexpected: Vec<&str> = result
            .unused
            .iter()
            .map(|path| sources.get(path).unwrap_or(path).as_str())
            .collect();
        ensure!(
            unexpected.is_empty(),
            "the encoder has no place for these tensors: {unexpected:?}"
        );
        Ok(vae)
    }

    /// Encode images `[b, 3, h, w]` with values in `[-1, 1]` into the
    /// normalised packed latent `[b, 128, h/16, w/16]`, deterministically (the
    /// posterior's mode).
    ///
    /// # Panics
    ///
    /// If `h` or `w` is not a multiple of
    /// [`spatial_compression`](Flux2VaeConfig::spatial_compression), or the
    /// images are not RGB.
    pub fn encode(&self, images: Tensor<4>) -> Tensor<4> {
        self.encode_trace(images).latent
    }

    /// [`encode`](Self::encode), keeping the intermediate activations.
    ///
    /// # Panics
    ///
    /// As [`encode`](Self::encode).
    pub fn encode_trace(&self, images: Tensor<4>) -> Flux2VaeEncodeTrace {
        let [_, channels, h, w] = images.dims();
        let f = self.config.spatial_compression();
        assert_eq!(channels, 3, "expected RGB input, got {channels} channels");
        assert!(
            h % f == 0 && w % f == 0,
            "the FLUX.2 VAE needs image sides that are multiples of {f}, got {h}x{w} (height x \
             width)"
        );

        let after_conv_in = self.encoder.conv_in.forward(images);
        let after_down = self
            .encoder
            .down_blocks
            .iter()
            .fold(after_conv_in.clone(), |x, block| block.forward(x));
        let after_mid = self.encoder.mid_block.forward(after_down.clone());
        let head = silu(self.encoder.conv_norm_out.forward(after_mid.clone()));
        let moments = self.quant_conv.forward(self.encoder.conv_out.forward(head));
        // The second half is the log-variance, which the mode does not use.
        let latent_mode = moments.clone().narrow(1, 0, self.config.latent_channels);
        let packed = pack_latent(latent_mode.clone());
        let latent = self.bn.forward(packed.clone(), self.config.batch_norm_eps);

        Flux2VaeEncodeTrace {
            after_conv_in,
            after_down,
            after_mid,
            moments,
            latent_mode,
            packed,
            latent,
        }
    }
}

/// Name `tensor` after its parameter. diffusers stores the attention
/// projections as `[c, c]` linears, which become `[c, c, 1, 1]` convs.
fn as_parameter(mut tensor: PackTensor, path: String) -> PackTensor {
    if path.contains(".attention.to_") && path.ends_with(".weight") && tensor.shape.len() == 2 {
        let conv: Vec<usize> = tensor.shape.iter().copied().chain([1, 1]).collect();
        let (dtype, shape) = (tensor.dtype, conv.clone());
        return bridge::map_data(tensor, path, dtype, conv.into(), move |data| {
            let (bytes, _, dtype) = data.into_parts();
            TensorData::from_bytes(bytes, shape.clone(), dtype)
        });
    }
    tensor.name = path;
    tensor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::cpu_device;
    use burn::tensor::DType;

    /// Every encoder key and shape of the two upstream classes at the real size,
    /// generated from them (`reference/flux2_vae_reference.py`).
    fn upstream_keys(layout: &str) -> BTreeMap<String, Vec<usize>> {
        let contract: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/flux2_vae_keys.json")).unwrap();
        serde_json::from_value(contract[layout].clone()).unwrap()
    }

    fn zeros(keys: &BTreeMap<String, Vec<usize>>) -> Vec<PackTensor> {
        keys.iter()
            .map(|(name, shape)| {
                let data = shape.clone();
                bridge::deferred(
                    name.clone(),
                    DType::F32,
                    shape.clone().into(),
                    None,
                    move || Ok(TensorData::zeros::<f32, _>(data.clone())),
                )
            })
            .collect()
    }

    fn load_real_size(keys: &BTreeMap<String, Vec<usize>>) -> Result<Flux2Vae> {
        Flux2Vae::from_tensors(zeros(keys), Flux2VaeConfig::flux2(), &cpu_device())
    }

    #[test]
    fn the_real_config_takes_every_key_of_both_upstream_classes() {
        for layout in ["diffusers", "bfl"] {
            let keys = upstream_keys(layout);
            assert!(keys.keys().any(|k| k.starts_with("decoder.")));
            load_real_size(&keys).unwrap_or_else(|e| panic!("{layout}: {e:#}"));
        }
    }

    #[test]
    fn a_real_size_tensor_of_the_wrong_shape_is_refused() {
        let mut keys = upstream_keys("bfl");
        keys.insert("encoder.conv_out.weight".into(), vec![32, 512, 3, 3]);
        let err = format!("{:#}", load_real_size(&keys).unwrap_err());
        assert!(err.contains("encoder.conv_out.weight"), "{err}");
    }

    #[test]
    fn packing_puts_row_before_column_inside_each_channel() {
        let device = cpu_device();
        // Each value spells its own position: channel, row, column.
        let (c, h, w) = (3, 4, 6);
        let values: Vec<f32> = (0..c * h * w)
            .map(|n| ((n / (h * w)) * 100 + (n / w % h) * 10 + n % w) as f32)
            .collect();
        let latent = Tensor::<4>::from_data(TensorData::new(values, [1, c, h, w]), &device);
        let packed = pack_latent(latent);
        assert_eq!(packed.dims(), [1, 12, 2, 3]);
        let got = packed.into_data().try_into_vec::<f32>().unwrap();
        let mut want = Vec::new();
        for channel in 0..12 {
            let (c, i, j) = (channel / 4, channel / 2 % 2, channel % 2);
            for y in 0..2 {
                for x in 0..3 {
                    want.push((c * 100 + (2 * y + i) * 10 + 2 * x + j) as f32);
                }
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn the_real_config_is_f16_with_128_channels() {
        let config = Flux2VaeConfig::flux2();
        assert_eq!(config.spatial_compression(), 16);
        assert_eq!(config.packed_channels(), 128);
    }
}

//! The encoder of MiniMax H3's video VAE (`AutoencoderKLMiniMaxH3`), for the H3
//! training target (#204).
//!
//! Training only encodes, so this is the encoder half and `quant_conv`. The
//! ViT decoder and `post_quant_conv` are not ported.
//!
//! ## Source
//!
//! Ported from diffusers' `autoencoder_kl_minimax_h3.py` at commit
//! `f53d552036a0d1bd5570782a39cd40cfabf112bc` (Apache-2.0, copyright The
//! MiniMax and HuggingFace Teams), which is the module the parity reference
//! runs. MiniMax's original implementation (`FL2VA/video_vae/`) computes the
//! same network under other parameter names.
//!
//! ## What the encoder is
//!
//! A causal 3-D CNN with no attention and no mid block: `conv_in`, six levels
//! of two residual blocks each, `norm_out`, SiLU, `conv_out`, then a 1x1x1
//! `quant_conv`. It compresses 16x spatially and 4x temporally into 24 latent
//! channels, and emits 48 channels of posterior moments (mean, then logvar).
//!
//! - Every 3x3x3 convolution pads height and width by **reflection** and time
//!   with two **zero frames in front** and none behind.
//! - GroupNorm (32 groups, eps 1e-6) takes its statistics **per frame**, never
//!   across frames.
//! - A level downsamples with one strided 3x3x3 convolution, after a reflect
//!   pad of one row and one column on the bottom and right only.
//!
//! ## Frames
//!
//! - One frame goes through the spatial path once: one latent frame.
//! - Two or more frames are cut into disjoint 17-frame clips. A short last clip
//!   is filled by repeating the last frame. Each clip is encoded on its own (5
//!   latent frames), the clips are joined, and the last 3 latent frames of the
//!   joined sequence are dropped once.
//! - So `17n + 5` frames give `5n + 2` latent frames, and only those counts
//!   encode every frame without a repeated one reaching a kept latent
//!   ([`H3VaeConfig::is_exact_frame_count`]).
//!
//! ## Tiling
//!
//! Upstream encodes frames above 256 px as overlapping 256 px tiles and blends
//! the tiles' moments linearly, and ships with that on. Each tile pads and
//! normalizes on its own, so the result differs from an untiled encode.
//! [`H3Vae::tiling`] carries the same geometry and the same default.
//!
//! ## Input and output
//!
//! - Input is `[batch, 3, frames, height, width]` RGB, **ImageNet-normalized
//!   over a `[0, 1]` base**, not `[-1, 1]`: [`imagenet_normalize`].
//! - [`H3Vae::encode`] returns the moments. [`H3Vae::encode_mean`] returns the
//!   mean, which is the deterministic latent.
//! - The per-channel `(z - mean) / std` normalization is a separate step, as in
//!   the diffusers pipeline: [`normalize_latents`]. There is no scalar scale.
//!
//! ## Weight loading
//!
//! Parameter paths are the **original** names (`encoder.down.N.block.N.*`,
//! `nin_shortcut`, `downsample.conv`), so the single-file checkpoint
//! (`minimax_h3_video_vae_fp16.safetensors`) loads without a rename.
//! [`H3Vae::load`] reads only `encoder.*` and `quant_conv.*`, casts to the
//! device's float type, and takes `latents_mean` / `latents_std` from the file
//! when it has them. Convolution weights are `[out, in, t, h, w]` in both
//! PyTorch and burn, so nothing is transposed.
//!
//! Proven against the reference by `tests/h3_vae_parity.rs`, whose fixture
//! `reference/h3_vae_reference.py` generates.

use crate::fp8::{WeightFile, refuse_integer_weights};
use crate::qwen_vae::CausalConv3d;
use anyhow::{Context, Result, bail};
use burn::module::{Module, Param};
use burn::tensor::activation::silu;
use burn::tensor::ops::PadMode;
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_store::{FloatCastAdapter, ModuleSnapshot, SafetensorsStore};
use memmap2::Mmap;
use regex::Regex;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashSet;
use std::path::Path;

/// Per-channel mean of the pixel normalization, RGB (ImageNet's).
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// Per-channel standard deviation of the pixel normalization, RGB.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Static architecture of an `AutoencoderKLMiniMaxH3` encoder.
///
/// Field names are the diffusers config's. The decoder fields are left out,
/// and `spatial_padding_mode` is not a field: reflect is the only mode ported.
#[derive(Debug, Clone, PartialEq)]
pub struct H3VaeConfig {
    /// Input channels (3, RGB).
    pub in_channels: usize,
    /// Latent channels; the encoder emits twice as many moment channels.
    pub latent_channels: usize,
    /// Channel width of each level.
    pub block_out_channels: Vec<usize>,
    /// Residual blocks per level.
    pub layers_per_block: usize,
    /// Spatial stride of each level's downsampler, 1 or 2.
    pub spatial_downsample_factors: Vec<usize>,
    /// Temporal stride of each level's downsampler, 1 or 2.
    pub temporal_downsample_factors: Vec<usize>,
    /// GroupNorm group count.
    pub norm_num_groups: usize,
    /// GroupNorm epsilon.
    pub norm_eps: f64,
    /// Frames encoded per clip.
    pub clip_length: usize,
    /// Latent frames dropped from the end of an encoded video.
    pub token_drop: usize,
    /// Per-channel latent means. [`H3Vae::load`] replaces them with the file's.
    pub latents_mean: Vec<f64>,
    /// Per-channel latent standard deviations, replaced the same way.
    pub latents_std: Vec<f64>,
}

impl H3VaeConfig {
    /// The tiny fixture config of the parity test. Must match `TINY` in
    /// `reference/h3_vae_reference.py`, which explains the choice of values.
    pub fn tiny() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 5,
            block_out_channels: vec![4, 6, 8, 12, 14, 16],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: vec![1, 2, 2, 1, 1, 1],
            norm_num_groups: 2,
            norm_eps: 1e-6,
            clip_length: 17,
            token_drop: 3,
            latents_mean: vec![0.125, -0.25, 0.375, -0.5, 0.0625],
            latents_std: vec![1.5, 0.75, 1.25, 2.0, 0.875],
        }
    }

    /// The released MiniMax H3 video VAE, per its `vae/config.json`.
    pub fn minimax_h3() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 24,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: vec![1, 2, 2, 1, 1, 1],
            norm_num_groups: 32,
            norm_eps: 1e-6,
            clip_length: 17,
            token_drop: 3,
            latents_mean: vec![
                0.858090341091156,
                -0.9606591463088989,
                1.0661640167236328,
                -0.5090325474739075,
                -0.2727581858634949,
                -1.3675414323806763,
                -0.2553254961967468,
                -0.26907554268836975,
                -0.5376840829849243,
                -0.0464097298681736,
                0.6657370328903198,
                0.19690127670764923,
                -0.5460608005523682,
                -0.4035342037677765,
                -0.23683024942874908,
                0.25928452610969543,
                -0.30133944749832153,
                0.211341992020607,
                -1.1206848621368408,
                0.3581933379173279,
                -0.04225143790245056,
                0.2604829967021942,
                0.22864092886447906,
                0.7056031823158264,
            ],
            latents_std: vec![
                1.2223774194717407,
                1.2767263650894165,
                1.6831774711608887,
                1.7549455165863037,
                1.5636216402053833,
                2.194143533706665,
                0.9653137922286987,
                1.0569885969161987,
                0.841948926448822,
                0.7729952931404114,
                1.8955937623977661,
                0.946841835975647,
                0.7996809482574463,
                0.44988900423049927,
                0.7197399735450745,
                0.6936293244361877,
                2.961095094680786,
                2.7694199085235596,
                3.0496184825897217,
                2.1088054180145264,
                3.276226282119751,
                3.1627357006073,
                2.2816812992095947,
                2.6127843856811523,
            ],
        }
    }

    /// Height and width shrink by this factor (16 for the released model).
    pub fn spatial_compression(&self) -> usize {
        self.spatial_downsample_factors.iter().product()
    }

    /// Frames of a clip shrink by this factor (4 for the released model).
    pub fn temporal_compression(&self) -> usize {
        self.temporal_downsample_factors.iter().product()
    }

    /// Latent frames one full clip encodes to (5 for the released model).
    pub fn tokens_chunk_size(&self) -> usize {
        self.clip_length.div_ceil(self.temporal_compression())
    }

    /// Latent frames [`H3Vae::encode`] returns for `pixel_frames` frames: 1 for
    /// a single frame, otherwise `5 * ceil(frames / 17) - 3` at the released
    /// geometry.
    pub fn latent_frames(&self, pixel_frames: usize) -> usize {
        assert!(pixel_frames >= 1, "a video has at least one frame");
        if pixel_frames == 1 {
            return 1;
        }
        self.tokens_chunk_size() * pixel_frames.div_ceil(self.clip_length) - self.token_drop
    }

    /// Whether every one of `pixel_frames` frames is encoded and no repeated
    /// frame reaches a kept latent: a single frame, or `17n + 5` frames at the
    /// released geometry.
    ///
    /// Latent `j` of a clip reads frames `0..=j * temporal_compression` of it,
    /// so the latents the last clip keeps cover exactly its first
    /// `(kept - 1) * temporal_compression + 1` frames.
    pub fn is_exact_frame_count(&self, pixel_frames: usize) -> bool {
        assert!(pixel_frames >= 1, "a video has at least one frame");
        let kept = self.tokens_chunk_size() - self.token_drop;
        let covered = (kept - 1) * self.temporal_compression() + 1;
        pixel_frames == 1 || pixel_frames % self.clip_length == covered
    }

    /// Name and shape of every tensor the encoder and `quant_conv` load, under
    /// the checkpoint's original names.
    pub fn expected_tensors(&self) -> Vec<(String, Vec<usize>)> {
        let mut tensors = Vec::new();
        let mut conv = |name: String, out: usize, inp: usize, kernel: usize| {
            tensors.push((
                format!("{name}.weight"),
                vec![out, inp, kernel, kernel, kernel],
            ));
            tensors.push((format!("{name}.bias"), vec![out]));
        };
        let widths = &self.block_out_channels;
        let moments = 2 * self.latent_channels;
        conv("encoder.conv_in".into(), widths[0], self.in_channels, 3);
        for (level, &out) in widths.iter().enumerate() {
            for block in 0..self.layers_per_block {
                let inp = self.block_in_channels(level, block);
                let prefix = format!("encoder.down.{level}.block.{block}");
                conv(format!("{prefix}.conv1"), out, inp, 3);
                conv(format!("{prefix}.conv2"), out, out, 3);
                if inp != out {
                    conv(format!("{prefix}.nin_shortcut"), out, inp, 1);
                }
            }
            if self.has_downsample(level) {
                conv(format!("encoder.down.{level}.downsample.conv"), out, out, 3);
            }
        }
        conv(
            "encoder.conv_out".into(),
            moments,
            widths[widths.len() - 1],
            3,
        );
        conv("quant_conv".into(), moments, moments, 1);

        let mut norm = |name: String, channels: usize| {
            tensors.push((format!("{name}.weight"), vec![channels]));
            tensors.push((format!("{name}.bias"), vec![channels]));
        };
        for (level, &out) in widths.iter().enumerate() {
            for block in 0..self.layers_per_block {
                let prefix = format!("encoder.down.{level}.block.{block}");
                norm(
                    format!("{prefix}.norm1"),
                    self.block_in_channels(level, block),
                );
                norm(format!("{prefix}.norm2"), out);
            }
        }
        norm("encoder.norm_out".into(), widths[widths.len() - 1]);
        tensors
    }

    /// Parameters of the encoder and `quant_conv` (180,337,888 for the released
    /// model, 0.72 GB in f32).
    pub fn encode_parameters(&self) -> usize {
        self.expected_tensors()
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum()
    }

    /// Input width of residual block `block` of `level`: the previous level's
    /// width for a level's first block, the level's own otherwise.
    fn block_in_channels(&self, level: usize, block: usize) -> usize {
        if block == 0 {
            self.block_out_channels[level.saturating_sub(1)]
        } else {
            self.block_out_channels[level]
        }
    }

    fn has_downsample(&self, level: usize) -> bool {
        self.spatial_downsample_factors[level] * self.temporal_downsample_factors[level] > 1
    }

    /// Panic on a config the encoder cannot be built from.
    fn validate(&self) {
        let levels = self.block_out_channels.len();
        assert!(levels >= 1, "block_out_channels is empty");
        assert_eq!(self.spatial_downsample_factors.len(), levels);
        assert_eq!(self.temporal_downsample_factors.len(), levels);
        assert!(self.layers_per_block >= 1);
        for level in 0..levels {
            let (space, time) = (
                self.spatial_downsample_factors[level],
                self.temporal_downsample_factors[level],
            );
            assert!(
                matches!((space, time), (1, 1) | (2, 1) | (2, 2)),
                "level {level}: a downsampler strides (time, space) by (1, 2) or (2, 2), \
                 got ({time}, {space})"
            );
            assert_eq!(
                self.block_out_channels[level] % self.norm_num_groups,
                0,
                "level {level}: the width is not a multiple of norm_num_groups"
            );
        }
        assert_eq!(self.latents_mean.len(), self.latent_channels);
        assert_eq!(self.latents_std.len(), self.latent_channels);
        assert!(self.clip_length >= 1);
        assert!(
            self.token_drop < self.tokens_chunk_size(),
            "token_drop would drop a whole clip"
        );
    }
}

/// Spatial tile geometry of an encode, in pixels. The default is upstream's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H3VaeTiling {
    /// Tile height; taller frames are split.
    pub tile_height: usize,
    /// Tile width; wider frames are split.
    pub tile_width: usize,
    /// Least overlap of two vertically adjacent tiles.
    pub min_overlap_height: usize,
    /// Least overlap of two horizontally adjacent tiles.
    pub min_overlap_width: usize,
}

impl Default for H3VaeTiling {
    fn default() -> Self {
        Self {
            tile_height: 256,
            tile_width: 256,
            min_overlap_height: 64,
            min_overlap_width: 64,
        }
    }
}

/// Where the tiles of one axis sit, in pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct TileLayout {
    /// First pixel of each tile.
    pub starts: Vec<usize>,
    /// Length of each tile.
    pub lengths: Vec<usize>,
    /// Overlap of each tile with the next; one fewer than the tiles.
    pub overlaps: Vec<usize>,
}

/// Lay `tile`-long tiles over `length` pixels (upstream's `_split_tiles`).
///
/// The fewest tiles that cover `length` with every overlap at least
/// `min_overlap`; the slack then widens the overlaps round-robin in steps of
/// `ratio`, the spatial compression, so tile edges stay on the latent grid.
pub fn split_tiles(length: usize, tile: usize, min_overlap: usize, ratio: usize) -> TileLayout {
    if tile >= length {
        return TileLayout {
            starts: vec![0],
            lengths: vec![length],
            overlaps: vec![],
        };
    }
    assert!(
        (ratio..tile).contains(&min_overlap),
        "a tile overlap of {min_overlap} px has to be at least the spatial compression \
         {ratio} and less than the tile ({tile} px)"
    );
    let mut count = length.div_ceil(tile);
    while tile * count < min_overlap * (count - 1) + length {
        count += 1;
    }
    let mut overlaps = vec![min_overlap; count - 1];
    let slack = tile * count - min_overlap * (count - 1) - length;
    for i in 0..slack / ratio {
        overlaps[i % (count - 1)] += ratio;
    }
    let mut starts = vec![0];
    for (i, overlap) in overlaps.iter().enumerate() {
        starts.push(starts[i] + tile - overlap);
    }
    TileLayout {
        starts,
        lengths: vec![tile; count],
        overlaps,
    }
}

/// ImageNet-normalize `[batch, 3, frames, height, width]` RGB pixels in
/// `[0, 1]` into the encoder's input: `(x - mean) / std` per channel.
pub fn imagenet_normalize(pixels: Tensor<5>) -> Tensor<5> {
    assert_eq!(pixels.dims()[1], 3, "expected RGB pixels");
    let device = pixels.device();
    let per_channel = |values: [f32; 3]| {
        Tensor::<1>::from_data(TensorData::new(values.to_vec(), [3]), &device)
            .reshape([1, 3, 1, 1, 1])
    };
    (pixels - per_channel(IMAGENET_MEAN)) / per_channel(IMAGENET_STD)
}

/// Normalize `[batch, channels, frames, height, width]` latents per channel:
/// `(z - mean) / std`. What the diffusers pipeline applies after encoding.
pub fn normalize_latents(latents: Tensor<5>, mean: &[f64], std: &[f64]) -> Tensor<5> {
    let channels = latents.dims()[1];
    assert_eq!(mean.len(), channels, "one mean per latent channel");
    assert_eq!(std.len(), channels, "one std per latent channel");
    let device = latents.device();
    let per_channel = |values: &[f64]| {
        let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        Tensor::<1>::from_data(TensorData::new(values, [channels]), &device)
            .reshape([1, channels, 1, 1, 1])
    };
    (latents - per_channel(mean)) / per_channel(std)
}

/// A causal convolution with placeholder zeros: kernel `kernel`³, `kernel - 1`
/// zero frames in front, no spatial padding of its own.
fn causal_conv(
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: [usize; 3],
    device: &Device,
) -> CausalConv3d {
    CausalConv3d {
        weight: Param::from_tensor(Tensor::zeros(
            [out_channels, in_channels, kernel, kernel, kernel],
            device,
        )),
        bias: Param::from_tensor(Tensor::zeros([out_channels], device)),
        stride,
        padding: [(kernel - 1) / 2, 0, 0],
    }
}

/// Reflect-pad height and width by `(before, after)` rows and columns.
fn reflect_pad(x: Tensor<5>, before: usize, after: usize) -> Tensor<5> {
    x.pad([(before, after), (before, after)], PadMode::Reflect)
}

/// GroupNorm whose statistics are taken within one frame
/// (`MiniMaxH3VideoGroupNorm`).
#[derive(Module, Debug)]
pub struct FrameGroupNorm {
    /// Per-channel gain, `[channels]`.
    pub weight: Param<Tensor<1>>,
    /// Per-channel bias, `[channels]`.
    pub bias: Param<Tensor<1>>,
    /// Group count.
    #[module(skip)]
    pub num_groups: usize,
    /// Added to the variance.
    #[module(skip)]
    pub eps: f64,
}

impl FrameGroupNorm {
    fn init(channels: usize, config: &H3VaeConfig, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([channels], device)),
            bias: Param::from_tensor(Tensor::zeros([channels], device)),
            num_groups: config.norm_num_groups,
            eps: config.norm_eps,
        }
    }

    /// `[b, c, t, h, w]` to the same shape. Mean and (population) variance are
    /// taken over one group's channels and one frame's pixels.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let [b, c, t, h, w] = x.dims();
        let groups = self.num_groups;
        let grouped = x
            .swap_dims(1, 2)
            .reshape([b * t, groups, (c / groups) * h * w]);
        let centered = grouped.clone() - grouped.mean_dim(2);
        let variance = centered.clone().powi_scalar(2).mean_dim(2);
        let normed = centered / (variance + self.eps).sqrt();
        let scaled = normed.reshape([b * t, c, h * w]) * self.weight.val().reshape([1, c, 1])
            + self.bias.val().reshape([1, c, 1]);
        scaled.reshape([b, t, c, h, w]).swap_dims(1, 2)
    }
}

/// A residual block (`MiniMaxH3VideoResnetBlock3d`): two norm, SiLU, 3x3x3
/// convolution stages and a shortcut, projected 1x1x1 when the width changes.
#[derive(Module, Debug)]
pub struct H3ResBlock {
    /// Norm before `conv1`.
    pub norm1: FrameGroupNorm,
    /// `in -> out`.
    pub conv1: CausalConv3d,
    /// Norm before `conv2`.
    pub norm2: FrameGroupNorm,
    /// `out -> out`.
    pub conv2: CausalConv3d,
    /// Shortcut projection, present only when `in != out`.
    pub nin_shortcut: Option<CausalConv3d>,
}

impl H3ResBlock {
    fn init(inp: usize, out: usize, config: &H3VaeConfig, device: &Device) -> Self {
        Self {
            norm1: FrameGroupNorm::init(inp, config, device),
            conv1: causal_conv(inp, out, 3, [1, 1, 1], device),
            norm2: FrameGroupNorm::init(out, config, device),
            conv2: causal_conv(out, out, 3, [1, 1, 1], device),
            nin_shortcut: (inp != out).then(|| causal_conv(inp, out, 1, [1, 1, 1], device)),
        }
    }

    /// `shortcut(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))`.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let residual = match &self.nin_shortcut {
            Some(conv) => conv.forward(x.clone()),
            None => x.clone(),
        };
        let y = self
            .conv1
            .forward(reflect_pad(silu(self.norm1.forward(x)), 1, 1));
        let y = self
            .conv2
            .forward(reflect_pad(silu(self.norm2.forward(y)), 1, 1));
        residual + y
    }
}

/// A level's downsampler (`MiniMaxH3VideoDownsample3d`): one strided 3x3x3
/// convolution does the spatial and the temporal reduction.
#[derive(Module, Debug)]
pub struct H3Downsample {
    /// The strided convolution; its stride is `[time, space, space]`.
    pub conv: CausalConv3d,
}

impl H3Downsample {
    /// Reflect-pad one row and one column on the bottom and right, then
    /// convolve. Every downsampler strides space by 2.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        self.conv.forward(reflect_pad(x, 0, 1))
    }
}

/// One level of the encoder: its residual blocks, then its downsampler if the
/// level has one.
#[derive(Module, Debug)]
pub struct H3DownLevel {
    /// The level's residual blocks.
    pub block: Vec<H3ResBlock>,
    /// The downsampler, absent on a level that strides by 1.
    pub downsample: Option<H3Downsample>,
}

impl H3DownLevel {
    /// Residual blocks, then the downsampler.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let x = self.block.iter().fold(x, |x, block| block.forward(x));
        match &self.downsample {
            Some(downsample) => downsample.forward(x),
            None => x,
        }
    }
}

/// The encoder trunk (`MiniMaxH3VideoEncoder3d`).
#[derive(Module, Debug)]
pub struct H3Encoder {
    /// `in_channels ->` the first level's width.
    pub conv_in: CausalConv3d,
    /// The levels.
    pub down: Vec<H3DownLevel>,
    /// Norm of the output head.
    pub norm_out: FrameGroupNorm,
    /// The last level's width `-> 2 * latent_channels`.
    pub conv_out: CausalConv3d,
}

impl H3Encoder {
    fn init(config: &H3VaeConfig, device: &Device) -> Self {
        let widths = &config.block_out_channels;
        let down = widths
            .iter()
            .enumerate()
            .map(|(level, &out)| H3DownLevel {
                block: (0..config.layers_per_block)
                    .map(|block| {
                        let inp = config.block_in_channels(level, block);
                        H3ResBlock::init(inp, out, config, device)
                    })
                    .collect(),
                downsample: config.has_downsample(level).then(|| {
                    let stride = [
                        config.temporal_downsample_factors[level],
                        config.spatial_downsample_factors[level],
                        config.spatial_downsample_factors[level],
                    ];
                    H3Downsample {
                        conv: causal_conv(out, out, 3, stride, device),
                    }
                }),
            })
            .collect();
        let last = widths[widths.len() - 1];
        Self {
            conv_in: causal_conv(config.in_channels, widths[0], 3, [1, 1, 1], device),
            down,
            norm_out: FrameGroupNorm::init(last, config, device),
            conv_out: causal_conv(last, 2 * config.latent_channels, 3, [1, 1, 1], device),
        }
    }
}

/// The stages of one encoder pass: one clip, or one tile of one clip.
pub struct H3VaePassTrace {
    /// After `encoder.conv_in`.
    pub conv_in: Tensor<5>,
    /// After each level.
    pub down: Vec<Tensor<5>>,
    /// After `encoder.norm_out`, before the SiLU.
    pub norm_out: Tensor<5>,
    /// After `encoder.conv_out`.
    pub conv_out: Tensor<5>,
    /// After `quant_conv`: this pass's moments.
    pub moments: Tensor<5>,
}

/// Intermediate activations of [`H3Vae::encode_trace`].
pub struct H3VaeEncodeTrace {
    /// One entry per encoder pass: clips in order, and within a clip its tiles
    /// row by row.
    pub passes: Vec<H3VaePassTrace>,
    /// What [`H3Vae::encode`] returns.
    pub moments: Tensor<5>,
}

/// The encoder half of `AutoencoderKLMiniMaxH3`.
///
/// Build with [`H3Vae::load`], or [`H3Vae::init`] for placeholder weights.
#[derive(Module, Debug)]
pub struct H3Vae {
    /// The encoder trunk.
    pub encoder: H3Encoder,
    /// 1x1x1 convolution over the moments.
    pub quant_conv: CausalConv3d,
    /// The architecture and the latent statistics.
    #[module(skip)]
    pub config: H3VaeConfig,
    /// Spatial tiling of an encode; `None` encodes each clip in one piece.
    /// Starts at upstream's default, which is on.
    #[module(skip)]
    pub tiling: Option<H3VaeTiling>,
}

impl H3Vae {
    /// An encoder with placeholder weights of the right shapes.
    pub fn init(config: H3VaeConfig, device: &Device) -> Self {
        config.validate();
        let moments = 2 * config.latent_channels;
        Self {
            encoder: H3Encoder::init(&config, device),
            quant_conv: causal_conv(moments, moments, 1, [1, 1, 1], device),
            config,
            tiling: Some(H3VaeTiling::default()),
        }
    }

    /// The tensors of a checkpoint this module reads. The decoder and
    /// `post_quant_conv` of the same file are not ported.
    pub fn load_filter() -> &'static str {
        r"^(encoder|quant_conv)\."
    }

    /// Load the encoder from a single-file checkpoint in the original key
    /// layout, of any float type.
    ///
    /// The file has to hold exactly the encoder tensors `config` describes,
    /// with their shapes; a pruned or differently shaped encoder is an error.
    /// `latents_mean` and `latents_std` tensors in the file replace the
    /// config's values.
    pub fn load(mut config: H3VaeConfig, path: &Path, device: &Device) -> Result<Self> {
        let context = || format!("loading the H3 video VAE from {}", path.display());
        refuse_integer_weights(path, WeightFile::Vae).with_context(context)?;
        if let Some((mean, std)) = check_file(&config, path).with_context(context)? {
            config.latents_mean = mean;
            config.latents_std = std;
        }

        let expected = config.expected_tensors().len();
        let float = FloatCastAdapter::to(device.settings().float_dtype.into());
        let mut store = SafetensorsStore::from_file(path)
            .with_regex(Self::load_filter())
            .allow_partial(true)
            .with_from_adapter(float);
        let mut module = Self::init(config, device);
        let result = module.load_from(&mut store).with_context(context)?;
        if !result.errors.is_empty() {
            bail!("{}: {:?}", context(), result.errors);
        }
        if !result.missing.is_empty() {
            bail!("{}: missing parameters {:?}", context(), result.missing);
        }
        if result.applied.len() != expected {
            bail!(
                "{}: {} of {expected} tensors were applied",
                context(),
                result.applied.len()
            );
        }
        Ok(module)
    }

    /// Encode `[batch, 3, frames, height, width]` ImageNet-normalized pixels
    /// into the posterior moments `[batch, 2 * latent_channels, latent frames,
    /// height / 16, width / 16]`: the mean in the first half of the channels,
    /// the log-variance, unclamped, in the second.
    ///
    /// Height and width have to be multiples of the spatial compression.
    pub fn encode(&self, x: Tensor<5>) -> Tensor<5> {
        self.encode_with(x, &mut None)
    }

    /// The posterior mean, un-normalized: the deterministic latent.
    pub fn encode_mean(&self, x: Tensor<5>) -> Tensor<5> {
        self.encode(x).narrow(1, 0, self.config.latent_channels)
    }

    /// [`encode`](Self::encode), keeping every pass's stages. The stages of a
    /// full-size clip are gigabytes; this is for parity tests.
    pub fn encode_trace(&self, x: Tensor<5>) -> H3VaeEncodeTrace {
        let mut passes = Some(Vec::new());
        let moments = self.encode_with(x, &mut passes);
        H3VaeEncodeTrace {
            passes: passes.unwrap_or_default(),
            moments,
        }
    }

    /// [`normalize_latents`] with this model's statistics.
    pub fn normalize(&self, latents: Tensor<5>) -> Tensor<5> {
        normalize_latents(latents, &self.config.latents_mean, &self.config.latents_std)
    }

    /// Upstream's `_encode`: the clip loop.
    fn encode_with(&self, x: Tensor<5>, trace: &mut Option<Vec<H3VaePassTrace>>) -> Tensor<5> {
        let [_, channels, frames, height, width] = x.dims();
        let ratio = self.config.spatial_compression();
        assert_eq!(channels, self.config.in_channels, "input channels");
        assert!(frames >= 1, "a video has at least one frame");
        assert!(
            height % ratio == 0 && width % ratio == 0,
            "input {height}x{width} is not a multiple of the spatial compression {ratio}"
        );
        if frames == 1 {
            return self.encode_clip(x, trace);
        }

        let clip = self.config.clip_length;
        let moments = (0..frames.div_ceil(clip))
            .map(|i| {
                let start = i * clip;
                let real = clip.min(frames - start);
                let mut frames_of_clip = x.clone().narrow(2, start, real);
                if real < clip {
                    // A short last clip is filled with copies of its last frame.
                    let last = frames_of_clip.clone().narrow(2, real - 1, 1);
                    let fill = last.repeat_dim(2, clip - real);
                    frames_of_clip = crate::compute::cat(vec![frames_of_clip, fill], 2);
                }
                self.encode_clip(frames_of_clip, trace)
            })
            .collect();
        let moments = crate::compute::cat(moments, 2);
        let kept = moments.dims()[2] - self.config.token_drop;
        moments.narrow(2, 0, kept)
    }

    /// Upstream's `_encode_clip`: one clip, split into tiles when tiling is on
    /// and the frame is larger than a tile.
    fn encode_clip(&self, x: Tensor<5>, trace: &mut Option<Vec<H3VaePassTrace>>) -> Tensor<5> {
        let Some(tiling) = self.tiling else {
            return self.encode_pass(x, trace);
        };
        let [_, _, _, height, width] = x.dims();
        let ratio = self.config.spatial_compression();
        let rows = split_tiles(height, tiling.tile_height, tiling.min_overlap_height, ratio);
        let columns = split_tiles(width, tiling.tile_width, tiling.min_overlap_width, ratio);

        let tiles = rows
            .starts
            .iter()
            .zip(&rows.lengths)
            .map(|(&top, &tile_height)| {
                columns
                    .starts
                    .iter()
                    .zip(&columns.lengths)
                    .map(|(&left, &tile_width)| {
                        let tile = x
                            .clone()
                            .narrow(3, top, tile_height)
                            .narrow(4, left, tile_width);
                        self.encode_pass(tile, trace)
                    })
                    .collect()
            })
            .collect();
        let in_latents = |overlaps: &[usize]| overlaps.iter().map(|o| o / ratio).collect();
        stitch_tiles(
            tiles,
            in_latents(&rows.overlaps),
            in_latents(&columns.overlaps),
        )
    }

    /// One run of the encoder and `quant_conv` over one tensor.
    fn encode_pass(&self, x: Tensor<5>, trace: &mut Option<Vec<H3VaePassTrace>>) -> Tensor<5> {
        let [_, _, _, height, width] = x.dims();
        let least = 2 * self.config.spatial_compression();
        assert!(
            height >= least && width >= least,
            "a {height}x{width} frame or tile is smaller than {least}x{least}, the least the \
             reflect padding of the deepest level can pad"
        );
        // A stage is kept only for a trace: an untraced pass holds no
        // activation longer than the next layer needs it.
        let tracing = trace.is_some();
        let keep = |stage: &Tensor<5>| tracing.then(|| stage.clone());

        let encoder = &self.encoder;
        let mut y = encoder.conv_in.forward(reflect_pad(x, 1, 1));
        let conv_in = keep(&y);
        let mut down = Vec::new();
        for level in &encoder.down {
            y = level.forward(y);
            down.extend(keep(&y));
        }
        let y = encoder.norm_out.forward(y);
        let norm_out = keep(&y);
        let y = encoder.conv_out.forward(reflect_pad(silu(y), 1, 1));
        let conv_out = keep(&y);
        let moments = self.quant_conv.forward(y);
        if let (Some(passes), Some(conv_in), Some(norm_out), Some(conv_out)) =
            (trace.as_mut(), conv_in, norm_out, conv_out)
        {
            passes.push(H3VaePassTrace {
                conv_in,
                down,
                norm_out,
                conv_out,
                moments: moments.clone(),
            });
        }
        moments
    }
}

/// Blend the end of `a` into the start of `b` along `dim` over `extent`
/// positions and return `b` with that start replaced (upstream's `_blend`).
///
/// Position `k` is `a * (1 - k / extent) + b * (k / extent)`: the first is all
/// `a`, and `b` never reaches full weight inside the blend.
fn blend(a: Tensor<5>, b: Tensor<5>, extent: usize, dim: usize) -> Tensor<5> {
    let (a_len, b_len) = (a.dims()[dim], b.dims()[dim]);
    let extent = extent.min(a_len).min(b_len);
    let weights = |of_b: bool| {
        let values: Vec<f32> = (0..extent)
            .map(|k| k as f32 / extent as f32)
            .map(|w| if of_b { w } else { 1.0 - w })
            .collect();
        let mut shape = [1; 5];
        shape[dim] = extent;
        Tensor::<1>::from_data(TensorData::new(values, [extent]), &b.device()).reshape(shape)
    };
    let blended = a.narrow(dim, a_len - extent, extent) * weights(false)
        + b.clone().narrow(dim, 0, extent) * weights(true);
    if extent == b_len {
        return blended;
    }
    crate::compute::cat(vec![blended, b.narrow(dim, extent, b_len - extent)], dim)
}

/// Join the moments of a clip's tiles (upstream's `_stitch_tiles`). Overlaps
/// are in latents.
///
/// Each tile is blended with the unblended tile above it, then with the
/// unblended tile to its left, and only then gives up its own bottom and right
/// overlap. The order matters where a tile's two overlaps exceed its size.
fn stitch_tiles(
    tiles: Vec<Vec<Tensor<5>>>,
    row_overlaps: Vec<usize>,
    column_overlaps: Vec<usize>,
) -> Tensor<5> {
    let mut stitched_rows = Vec::new();
    for (i, row) in tiles.iter().enumerate() {
        let mut stitched = Vec::new();
        for (j, tile) in row.iter().enumerate() {
            let mut tile = tile.clone();
            if i > 0 {
                tile = blend(tiles[i - 1][j].clone(), tile, row_overlaps[i - 1], 3);
            }
            if j > 0 {
                tile = blend(row[j - 1].clone(), tile, column_overlaps[j - 1], 4);
            }
            if i + 1 < tiles.len() {
                let kept = tile.dims()[3] - row_overlaps[i];
                tile = tile.narrow(3, 0, kept);
            }
            if j + 1 < row.len() {
                let kept = tile.dims()[4] - column_overlaps[j];
                tile = tile.narrow(4, 0, kept);
            }
            stitched.push(tile);
        }
        stitched_rows.push(crate::compute::cat(stitched, 4));
    }
    crate::compute::cat(stitched_rows, 3)
}

/// Check a checkpoint's header against `config` and read its latent
/// statistics, `(mean, std)`, if it carries them.
fn check_file(config: &H3VaeConfig, path: &Path) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let file = std::fs::File::open(path).context("opening the file")?;
    // SAFETY: as in `fp8::is_fp8_checkpoint`; a checkpoint is not rewritten
    // while it is being loaded.
    let mmap = unsafe { Mmap::map(&file) }.context("mapping the file")?;
    let tensors = SafeTensors::deserialize(&mmap).context("parsing the safetensors header")?;

    let expected = config.expected_tensors();
    let mut problems = Vec::new();
    for (name, shape) in &expected {
        match tensors.tensor(name) {
            Err(_) => problems.push(format!("{name} is missing")),
            Ok(view) if view.shape() != shape.as_slice() => {
                problems.push(format!("{name} is {:?}, expected {shape:?}", view.shape()))
            }
            Ok(view) if float_dtype(view.dtype()).is_none() => {
                problems.push(format!("{name} is {:?}, not a float type", view.dtype()))
            }
            Ok(_) => {}
        }
    }
    let known: HashSet<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
    let ours = Regex::new(H3Vae::load_filter()).expect("a valid load filter");
    for name in tensors.names() {
        if ours.is_match(name) && !known.contains(name) {
            problems.push(format!("{name} is not a tensor of this encoder"));
        }
    }
    if !problems.is_empty() {
        let shown = problems.len().min(8);
        bail!(
            "the file does not hold the encoder this config describes ({} problems): {}",
            problems.len(),
            problems[..shown].join("; ")
        );
    }

    let channels = config.latent_channels;
    let statistic = |name: &str| -> Result<Option<Vec<f64>>> {
        let Ok(view) = tensors.tensor(name) else {
            return Ok(None);
        };
        let Some(dtype) = float_dtype(view.dtype()) else {
            bail!("{name} is {:?}, not a float type", view.dtype());
        };
        if view.shape() != [channels] {
            bail!("{name} is {:?}, expected [{channels}]", view.shape());
        }
        let values = TensorData::from_bytes_vec(view.data().to_vec(), [channels], dtype)
            .convert::<f64>()
            .try_into_vec::<f64>()
            .map_err(|e| anyhow::anyhow!("reading {name}: {e:?}"))?;
        Ok(Some(values))
    };
    match (statistic("latents_mean")?, statistic("latents_std")?) {
        (Some(mean), Some(std)) => {
            if std.iter().any(|&s| !(s.is_finite() && s > 0.0)) {
                bail!("latents_std has to be positive, got {std:?}");
            }
            Ok(Some((mean, std)))
        }
        (None, None) => Ok(None),
        (Some(_), None) => bail!("the file has latents_mean but no latents_std"),
        (None, Some(_)) => bail!("the file has latents_std but no latents_mean"),
    }
}

/// The burn dtype of a float safetensors dtype burn can read.
fn float_dtype(dtype: Dtype) -> Option<DType> {
    match dtype {
        Dtype::F64 => Some(DType::F64),
        Dtype::F32 => Some(DType::F32),
        Dtype::F16 => Some(DType::F16),
        Dtype::BF16 => Some(DType::BF16),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::cpu_device;

    fn values(t: Tensor<5>) -> Vec<f32> {
        t.into_data().try_into_vec::<f32>().unwrap()
    }

    /// Black, white and ImageNet-mean pixels, by hand.
    #[test]
    fn imagenet_normalize_is_per_channel_over_a_unit_base() {
        let device = cpu_device();
        for (pixel, want) in [
            (0.0f32, [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]),
            (1.0, [0.515 / 0.229, 0.544 / 0.224, 0.594 / 0.225]),
        ] {
            let got = values(imagenet_normalize(Tensor::full(
                [1, 3, 2, 1, 1],
                pixel,
                &device,
            )));
            for (channel, want) in want.into_iter().enumerate() {
                for frame in 0..2 {
                    assert!((got[channel * 2 + frame] - want).abs() < 1e-6);
                }
            }
        }
        let mean = Tensor::<1>::from_data(TensorData::new(IMAGENET_MEAN.to_vec(), [3]), &device)
            .reshape([1, 3, 1, 1, 1]);
        assert!(
            values(imagenet_normalize(mean))
                .iter()
                .all(|v| v.abs() < 1e-6)
        );
    }

    /// A frame's normalization does not depend on the frames around it.
    #[test]
    fn group_norm_statistics_stay_inside_a_frame() {
        use burn::tensor::Distribution;
        let device = cpu_device();
        let norm = FrameGroupNorm::init(6, &H3VaeConfig::tiny(), &device);
        let video = Tensor::<5>::random([1, 6, 3, 4, 5], Distribution::Default, &device);
        let together = norm.forward(video.clone());
        for frame in 0..3 {
            let alone = norm.forward(video.clone().narrow(2, frame, 1));
            assert_eq!(values(alone), values(together.clone().narrow(2, frame, 1)));
        }
    }

    #[test]
    fn a_frame_no_larger_than_a_tile_is_one_tile() {
        let layout = split_tiles(256, 256, 64, 16);
        assert_eq!(layout.starts, [0]);
        assert_eq!(layout.lengths, [256]);
        assert!(layout.overlaps.is_empty());
        assert_eq!(split_tiles(48, 256, 64, 16).lengths, [48]);
    }
}

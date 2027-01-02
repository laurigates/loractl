//! The MiniMax H3 denoiser — a joint video + audio + text DiT (#204).
//!
//! A port of `MiniMaxH3Transformer3DModel` from Hugging Face diffusers
//! (`src/diffusers/models/transformers/transformer_minimax_h3.py` at commit
//! `f53d552036a0d1bd5570782a39cd40cfabf112bc`), which is licensed under the
//! Apache License 2.0, copyright The MiniMax Team and The HuggingFace Team.
//! The module tree and parameter names follow the original MiniMax checkpoint
//! layout instead of the diffusers one; see "Weight layout" below.
//!
//! One stack of blocks runs over **one packed sequence** that holds the text
//! rows, the conditioning and target video rows and the audio rows. There is
//! no cross-attention, no attention mask and no padding; the caller builds the
//! layout ([`H3Layout`]) and the model returns a velocity for the video rows
//! and one for the audio rows. A sequence may hold no audio rows: the audio
//! projection and the audio head are then skipped. H3's own pipelines never
//! build that sequence.
//!
//! ## What the source says, pinned by the parity fixture
//!
//! - **Inner width is not the hidden width.** Attention runs `heads ×
//!   head_dim` wide (7168 at the real config) over a 5376-wide residual
//!   stream, and `head_dim` is a config field, not `hidden / heads`.
//! - **Plain-gain RMSNorm** (`x / sqrt(mean(x²) + eps) · weight`) with three
//!   epsilons: block norms, the per-head q/k norms, and the two final norms.
//! - **Half-split RoPE over part of the head.** Each of the `(t, h, w)` axes
//!   contributes `rope_freq_dim` angles from one shared frequency table;
//!   channel `i` pairs with channel `i + 3·rope_freq_dim`, and the head
//!   channels past `6·rope_freq_dim` are not rotated. Positions are fractional
//!   and may be negative, text rows have a time coordinate, and the angles are
//!   computed in f32 like the reference. The token refiner uses no RoPE.
//! - **The timestep is unscaled** in `[0, 1]` (1 is clean data), cos first,
//!   and one forward serves several timesteps: each row carries an index into
//!   the distinct values.
//! - **AdaLN per (timestep, modality).** Every block projects the shared
//!   timestep embedding to `3 · 6 · hidden` values: row `tag · 6·hidden +
//!   chunk · hidden + j`, chunks in the order shift, scale, gate for attention
//!   and then for the MLP, tags 0 video, 1 text, 2 audio. A row reads the
//!   table at `timestep_index · 3 + tag`. Gates multiply the branch output
//!   directly. The final layer has one `(shift, scale)` pair per timestep.
//! - **Fused SwiGLU**: `fc2(silu(gate) · value)` from one `fc1` output.
//!
//! ## Weight layout
//!
//! Parameters are held, named and loaded in the **original layout**, the one
//! the `FL2VA/transformer` index and the ComfyUI single-file checkpoints use
//! and the one ComfyUI's LoRA key map for H3 is written in:
//!
//! - `attn.qkv_proj` is one fused weight with rows `[q_all; k_all; v_all]`.
//! - `mlp.fc1` is one fused weight with rows `[gate; value]`. diffusers'
//!   `ff.net.0.proj` holds the same two halves in the other order.
//! - Top-level names are `video_patch_proj`, `audio_patch_proj`,
//!   `condition_proj`, `time_embedder.{proj_in, proj_out}`,
//!   `token_refiner.{blocks, final_norm}`, `blocks`, and
//!   `final_layer.{norm, adaln_proj.linear, video_out, audio_out}`.
//!
//! Every field is named after its key segment, so [`H3Dit::load`] needs no
//! rename table; the `nn.Linear` weights go through the `PyTorchToBurnAdapter`
//! transpose and every float tensor is cast to the device's precision, except
//! the pruned AdaLN ones, which are held in f32. The file's `rope.inv_freq`
//! buffer is not a parameter: the frequencies are recomputed from the config
//! ([`H3DitConfig::rope_inv_freq`]) and the loader refuses a file whose buffer
//! disagrees. The diffusers converter describes the raw
//! `FL2VA/transformer` shards as storing `qkv_proj` per head
//! (`[head: q, k, v]`); this loader does not reorder them.
//!
//! ## The two AdaLN forms
//!
//! [`AdaLn::Full`] is the released model: a timestep MLP and a
//! `Linear(time_embed_dim → 18·hidden)` per block, 13 of the 33 billion
//! parameters. [`AdaLn::Pruned`] is what the pruned ComfyUI checkpoints ship.
//! The projection input is a function of one scalar, so it traces a curve
//! that lies in a few dimensions; those files store the curve's coordinates
//! on a grid (`adaln_t_table [grid, rank]`), drop the timestep MLP and hold
//! each projection folded to `[out, rank]`. The forward interpolates the table
//! at `clamp(t, 0, 1) · (grid − 1)` and feeds the coordinates to the
//! projection with no SiLU. The table, the projections and both steps are f32
//! on a device of any precision, as in ComfyUI; the modulation is cast to the
//! sequence's precision where it is applied. Everything after the projection
//! is the same code. [`H3Dit::load`] picks the form from the file.
//!
//! ## LoRA attach and quantization
//!
//! [`H3DitConfig::injectable_sites`] advertises the four token-path Linears of
//! each block (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`) under
//! their checkpoint names. They are [`BaseLinear`] sites behind the same
//! attach seam as the Krea 2 denoiser, so [`H3Dit::into_quantized`] swaps them
//! for int8 or int4 twins without touching the adapters.
//!
//! The rest of the forward runs at the device's float precision and is proven
//! in f32. Like the rest of `loractl-core`, this module emits no output and
//! imports no CLI. Parity: `tests/h3_dit_parity.rs` vs
//! `reference/h3_dit_reference.py`.

use crate::adapters::{LoraAdapters, LoraSite};
use crate::compute::cat;
use crate::config::DEFAULT_DEQUANT_CHUNK_MIB;
use crate::fp8::{WeightFile, refuse_integer_weights};
use crate::mmdit::{BaseLinear, quantize_field, site};
use crate::qwen3vl::RmsNorm;
use anyhow::{Context, Result, bail, ensure};
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleContext, ModuleSnapshot, PyTorchToBurnAdapter,
    SafetensorsStore,
};
use std::path::Path;

/// Modalities a row of the packed sequence can belong to; each has its own
/// set of AdaLN parameters per timestep.
pub const MODALITIES: usize = 3;

/// The key of the rotary frequency buffer in an original-layout checkpoint.
const ROPE_KEY: &str = "rope.inv_freq";

/// The key of the curve table in a pruned checkpoint.
const TABLE_KEY: &str = "adaln_t_table";

/// The LoRA-injectable Linears of one block, as path suffixes, in order.
const SITE_NAMES: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

/// Which form the AdaLN modulation is stored in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaLn {
    /// The released model: a timestep MLP and full-width projections.
    Full,
    /// The pruned checkpoints: curve coordinates on `grid` points, `rank`
    /// wide, and projections folded to `rank` inputs. No timestep MLP.
    Pruned {
        /// Rows of `adaln_t_table`.
        grid: usize,
        /// Columns of `adaln_t_table`, and the projections' input width.
        rank: usize,
    },
}

/// Static architecture of the H3 denoiser. Field names mirror the diffusers
/// config; the original config's name is given where it differs.
#[derive(Debug, Clone, PartialEq)]
pub struct H3DitConfig {
    /// Attention heads.
    pub num_attention_heads: usize,
    /// Channels per head. Not `hidden_size / num_attention_heads`.
    pub attention_head_dim: usize,
    /// Width of the packed sequence.
    pub hidden_size: usize,
    /// Depth of the block stack.
    pub num_layers: usize,
    /// Depth of the token refiner (`token_refiner_num_layers`).
    pub num_refiner_layers: usize,
    /// SwiGLU inner width (`ffn_hidden_size`).
    pub ffn_dim: usize,
    /// Video latent channels (`latents_dim`).
    pub in_channels: usize,
    /// Audio latent channels, the width of an audio row (`audio_latents_dim`).
    pub audio_in_channels: usize,
    /// The `(t, h, w)` patch that packs video latents into rows.
    pub patch_size: [usize; 3],
    /// Width of the text conditioning.
    pub text_dim: usize,
    /// Width of the sinusoidal timestep embedding (`timestep_input_dim`).
    pub freq_dim: usize,
    /// Inner width of the timestep MLP (`time_embed_hidden_size`).
    pub time_embed_hidden_dim: usize,
    /// Output width of the timestep MLP, the input of every full AdaLN
    /// projection.
    pub time_embed_dim: usize,
    /// Rotary frequencies per axis (`rope_inv_freq_len`).
    pub rope_freq_dim: usize,
    /// Base of the rotary frequency schedule.
    pub rope_theta: f64,
    /// Epsilon of the pre-attention and pre-MLP norms.
    pub norm_eps: f64,
    /// Epsilon of the per-head q/k norms.
    pub qk_norm_eps: f64,
    /// Epsilon of the token refiner's output norm and of the final norm.
    pub final_norm_eps: f64,
    /// The AdaLN form.
    pub adaln: AdaLn,
}

impl H3DitConfig {
    /// The tiny fixture config. Must match `reference/h3_dit_reference.py`'s
    /// `TINY` exactly. Deliberately non-degenerate: the hidden width, the
    /// inner width, `hidden / heads`, the head width, the FFN width, the text
    /// width and both timestep widths are pairwise distinct, the refiner
    /// depth differs from the block depth, 12 head channels are left
    /// unrotated and the three epsilons differ, so reading the wrong field
    /// fails the always-run parity test.
    pub fn tiny() -> Self {
        Self {
            num_attention_heads: 2,
            attention_head_dim: 48,
            hidden_size: 32,
            num_layers: 2,
            num_refiner_layers: 1,
            ffn_dim: 160,
            in_channels: 4,
            audio_in_channels: 6,
            patch_size: [1, 2, 2],
            text_dim: 56,
            freq_dim: 24,
            time_embed_hidden_dim: 112,
            time_embed_dim: 40,
            rope_freq_dim: 6,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-3,
            final_norm_eps: 1e-2,
            adaln: AdaLn::Full,
        }
    }

    /// [`tiny`](Self::tiny) in the pruned form the reference folds it to
    /// (`PRUNED_GRID`, `PRUNED_RANK`).
    pub fn tiny_pruned() -> Self {
        Self::tiny().with_adaln(AdaLn::Pruned { grid: 33, rank: 4 })
    }

    /// The released MiniMax H3 denoiser, 33,122,992,896 parameters.
    pub fn minimax_h3() -> Self {
        Self {
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            adaln: AdaLn::Full,
        }
    }

    /// [`minimax_h3`](Self::minimax_h3) as the pruned ComfyUI checkpoints
    /// store it: a 1025-row, rank-8 curve table.
    pub fn minimax_h3_pruned() -> Self {
        Self::minimax_h3().with_adaln(AdaLn::Pruned {
            grid: 1025,
            rank: 8,
        })
    }

    /// [`minimax_h3`](Self::minimax_h3) with `layers` blocks, for real-weights
    /// parity at a depth that fits in memory.
    pub fn minimax_h3_truncated(layers: usize) -> Self {
        Self {
            num_layers: layers,
            ..Self::minimax_h3()
        }
    }

    /// This architecture with another AdaLN form.
    pub fn with_adaln(self, adaln: AdaLn) -> Self {
        Self { adaln, ..self }
    }

    /// Attention width: `num_attention_heads · attention_head_dim`.
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Width of a video row: `in_channels` times the patch volume.
    pub fn video_patch_dim(&self) -> usize {
        self.in_channels * self.patch_size.iter().product::<usize>()
    }

    /// Input width of every AdaLN projection: `time_embed_dim`, or the curve
    /// rank in the pruned form.
    pub fn adaln_in_dim(&self) -> usize {
        match self.adaln {
            AdaLn::Full => self.time_embed_dim,
            AdaLn::Pruned { rank, .. } => rank,
        }
    }

    /// The rotary frequencies shared by the three axes,
    /// `theta^(−j / rope_freq_dim)`, in f32 as the reference computes them.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let n = self.rope_freq_dim;
        (0..n)
            .map(|j| 1.0 / (self.rope_theta as f32).powf((2 * j) as f32 / (2 * n) as f32))
            .collect()
    }

    /// Every tensor of an original-layout checkpoint of this architecture, as
    /// `(key, shape)` with `nn.Linear` weights `[out, in]`: the parameters
    /// [`H3Dit::load`] consumes plus the `rope.inv_freq` buffer. Derived from
    /// the config alone.
    pub fn native_tensors(&self) -> Vec<(String, Vec<usize>)> {
        fn linear(
            out: &mut Vec<(String, Vec<usize>)>,
            stem: &str,
            d_out: usize,
            d_in: usize,
            bias: bool,
        ) {
            out.push((format!("{stem}.weight"), vec![d_out, d_in]));
            if bias {
                out.push((format!("{stem}.bias"), vec![d_out]));
            }
        }
        let h = self.hidden_size;
        let (inner, ffn, head) = (self.inner_dim(), self.ffn_dim, self.attention_head_dim);
        let (patch, audio) = (self.video_patch_dim(), self.audio_in_channels);
        let adaln_in = self.adaln_in_dim();
        let block = |out: &mut Vec<(String, Vec<usize>)>, p: &str| {
            out.push((format!("{p}.norm1.weight"), vec![h]));
            out.push((format!("{p}.norm2.weight"), vec![h]));
            linear(out, &format!("{p}.attn.qkv_proj"), 3 * inner, h, false);
            out.push((format!("{p}.attn.q_norm.weight"), vec![head]));
            out.push((format!("{p}.attn.k_norm.weight"), vec![head]));
            linear(out, &format!("{p}.attn.out_proj"), h, inner, false);
            linear(out, &format!("{p}.mlp.fc1"), 2 * ffn, h, false);
            linear(out, &format!("{p}.mlp.fc2"), h, ffn, false);
        };

        let mut out = Vec::new();
        linear(&mut out, "video_patch_proj", h, patch, true);
        linear(&mut out, "audio_patch_proj", h, audio, true);
        linear(&mut out, "condition_proj", h, self.text_dim, true);
        match self.adaln {
            AdaLn::Full => {
                let hidden = self.time_embed_hidden_dim;
                linear(
                    &mut out,
                    "time_embedder.proj_in",
                    hidden,
                    self.freq_dim,
                    true,
                );
                linear(
                    &mut out,
                    "time_embedder.proj_out",
                    self.time_embed_dim,
                    hidden,
                    true,
                );
            }
            AdaLn::Pruned { grid, rank } => out.push((TABLE_KEY.into(), vec![grid, rank])),
        }
        out.push((ROPE_KEY.into(), vec![self.rope_freq_dim]));
        for i in 0..self.num_refiner_layers {
            block(&mut out, &format!("token_refiner.blocks.{i}"));
        }
        out.push(("token_refiner.final_norm.weight".into(), vec![h]));
        for i in 0..self.num_layers {
            let p = format!("blocks.{i}");
            block(&mut out, &p);
            linear(
                &mut out,
                &format!("{p}.adaln_proj.linear"),
                6 * MODALITIES * h,
                adaln_in,
                true,
            );
        }
        out.push(("final_layer.norm.weight".into(), vec![h]));
        linear(
            &mut out,
            "final_layer.adaln_proj.linear",
            2 * h,
            adaln_in,
            true,
        );
        linear(&mut out, "final_layer.video_out", patch, h, true);
        linear(&mut out, "final_layer.audio_out", audio, h, true);
        out
    }

    /// The parameter count, by shape arithmetic.
    pub fn param_count(&self) -> u64 {
        self.native_tensors()
            .iter()
            .filter(|(key, _)| key != ROPE_KEY)
            .map(|(_, shape)| shape.iter().map(|&d| d as u64).product::<u64>())
            .sum()
    }

    /// Every injectable LoRA site: the four token-path Linears of each block,
    /// under their checkpoint names (`blocks.{i}.attn.qkv_proj`, …), for
    /// [`build_adapters`](crate::adapters::build_adapters). Config-derived, so
    /// the real model's sites can be listed without building it.
    ///
    /// The AdaLN projections are left out, because an adapter on one does not
    /// carry between the full and the pruned form, and so is everything
    /// outside `blocks.`, which the block-checkpointed step gives no gradient.
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        let h = self.hidden_size;
        let (inner, ffn) = (self.inner_dim(), self.ffn_dim);
        let dims = [(h, 3 * inner), (inner, h), (h, 2 * ffn), (ffn, h)];
        (0..self.num_layers)
            .flat_map(|i| {
                SITE_NAMES
                    .iter()
                    .zip(dims)
                    .map(move |(name, (d_in, d_out))| LoraSite {
                        path: format!("blocks.{i}.{name}"),
                        d_in,
                        d_out,
                    })
            })
            .collect()
    }
}

/// The modality a row of the packed sequence belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3Modality {
    /// Video rows, conditioning and target (tag 0).
    Video,
    /// Text rows (tag 1).
    Text,
    /// Audio rows (tag 2).
    Audio,
}

impl H3Modality {
    /// The tag the AdaLN table is addressed with.
    pub fn tag(self) -> usize {
        match self {
            Self::Video => 0,
            Self::Text => 1,
            Self::Audio => 2,
        }
    }

    /// The modality of a tag, if it is one.
    pub fn from_tag(tag: usize) -> Option<Self> {
        [Self::Video, Self::Text, Self::Audio].get(tag).copied()
    }
}

/// The structure of one packed sequence, shared by every item of a batch.
///
/// It stays in host memory: the rotary tables, the timestep embedding and the
/// index tensors are all built from it on the host.
#[derive(Debug, Clone, PartialEq)]
pub struct H3Layout {
    /// The distinct timestep values in the sequence, in `[0, 1]`, unscaled.
    pub timesteps: Vec<f32>,
    /// For every row, the index of its timestep in `timesteps`.
    pub timestep_indices: Vec<usize>,
    /// For every row, its modality.
    pub token_tags: Vec<H3Modality>,
    /// For every row, its `(t, h, w)` rotary coordinate.
    pub position_ids: Vec<[f32; 3]>,
    /// Positions of the video rows, in the order of the video input.
    pub video_indices: Vec<usize>,
    /// Positions of the audio rows, in the order of the audio input.
    pub audio_indices: Vec<usize>,
    /// Positions of the text rows, in the order of the text input.
    pub text_indices: Vec<usize>,
}

impl H3Layout {
    /// Rows in the packed sequence.
    pub fn seq_len(&self) -> usize {
        self.position_ids.len()
    }

    /// For every packed row, its row in `cat(text, video, audio, zero)`. A row
    /// that no index set names reads the trailing zero row.
    ///
    /// # Panics
    ///
    /// If the per-row vectors differ in length, a timestep index is out of
    /// range, or an index is out of range or named twice.
    fn source_rows(&self) -> Vec<i64> {
        let s = self.seq_len();
        assert_eq!(self.timestep_indices.len(), s, "one timestep index per row");
        assert_eq!(self.token_tags.len(), s, "one modality tag per row");
        assert!(
            self.timestep_indices
                .iter()
                .all(|&i| i < self.timesteps.len()),
            "a timestep index past the {} timesteps",
            self.timesteps.len()
        );
        let sets = [&self.text_indices, &self.video_indices, &self.audio_indices];
        let uncovered = sets.iter().map(|set| set.len()).sum::<usize>() as i64;
        let mut rows = vec![uncovered; s];
        let mut source = 0;
        for set in sets {
            for &row in set {
                assert!(row < s, "row {row} is past the {s}-row sequence");
                assert_eq!(rows[row], uncovered, "row {row} is named twice");
                rows[row] = source;
                source += 1;
            }
        }
        rows
    }
}

/// Per-row rotary tables: `(cos, sin)`, each `[seq_len, 3 · rope_freq_dim]`
/// with the axes in `(t, h, w)` order.
pub struct H3RopeTables {
    /// Cosine table.
    pub cos: Tensor<2>,
    /// Sine table.
    pub sin: Tensor<2>,
}

/// Build [`H3RopeTables`] on the host. The angle products are f32, like the
/// reference's.
pub fn h3_rope_tables(
    position_ids: &[[f32; 3]],
    inv_freq: &[f32],
    device: &Device,
) -> H3RopeTables {
    let width = 3 * inv_freq.len();
    let mut cos = Vec::with_capacity(position_ids.len() * width);
    let mut sin = Vec::with_capacity(position_ids.len() * width);
    for position in position_ids {
        for coordinate in position {
            for freq in inv_freq {
                let angle = coordinate * freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
    }
    let shape = [position_ids.len(), width];
    H3RopeTables {
        cos: Tensor::from_data(TensorData::new(cos, shape), device),
        sin: Tensor::from_data(TensorData::new(sin, shape), device),
    }
}

/// Rotate `[b, heads, s, head_dim]`: channel `i` pairs with channel `i + n`
/// for `n` angles per row, and the channels past `2n` pass through.
fn apply_rope(x: Tensor<4>, tables: &H3RopeTables) -> Tensor<4> {
    let [_, _, s, head_dim] = x.dims();
    let n = tables.cos.dims()[1];
    let cos = tables.cos.clone().reshape([1, 1, s, n]);
    let sin = tables.sin.clone().reshape([1, 1, s, n]);
    let x1 = x.clone().narrow(3, 0, n);
    let x2 = x.clone().narrow(3, n, n);
    let mut parts = vec![
        x1.clone() * cos.clone() - x2.clone() * sin.clone(),
        x2 * cos + x1 * sin,
    ];
    if head_dim > 2 * n {
        parts.push(x.narrow(3, 2 * n, head_dim - 2 * n));
    }
    cat(parts, 3)
}

fn rms_norm(dim: usize, eps: f64, device: &Device) -> RmsNorm {
    RmsNorm {
        weight: Param::from_tensor(Tensor::ones([dim], device)),
        eps,
    }
}

fn base_linear(d_in: usize, d_out: usize, device: &Device) -> BaseLinear {
    BaseLinear::Plain(LinearConfig::new(d_in, d_out).with_bias(false).init(device))
}

fn index_tensor(rows: impl IntoIterator<Item = usize>, device: &Device) -> Tensor<1, Int> {
    let rows: Vec<i64> = rows.into_iter().map(|row| row as i64).collect();
    let len = rows.len();
    Tensor::from_data(TensorData::new(rows, [len]), device)
}

/// Full self-attention with a fused query/key/value projection.
#[derive(Module, Debug)]
pub struct H3Attention {
    /// Fused projection, `hidden → 3 · inner`, rows `[q_all; k_all; v_all]`.
    pub qkv_proj: BaseLinear,
    /// Query norm over the head width.
    pub q_norm: RmsNorm,
    /// Key norm over the head width.
    pub k_norm: RmsNorm,
    /// Output projection, `inner → hidden`.
    pub out_proj: BaseLinear,
    /// Head count.
    #[module(skip)]
    pub heads: usize,
}

impl H3Attention {
    fn init(config: &H3DitConfig, device: &Device) -> Self {
        let (h, inner) = (config.hidden_size, config.inner_dim());
        Self {
            qkv_proj: base_linear(h, 3 * inner, device),
            q_norm: rms_norm(config.attention_head_dim, config.qk_norm_eps, device),
            k_norm: rms_norm(config.attention_head_dim, config.qk_norm_eps, device),
            out_proj: base_linear(inner, h, device),
            heads: config.num_attention_heads,
        }
    }

    /// `x` is `[b, s, hidden]`; `rope` is `None` in the token refiner.
    fn forward(
        &self,
        x: Tensor<3>,
        rope: Option<&H3RopeTables>,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let [b, s, _] = x.dims();
        let qkv = site(adapters, &format!("{prefix}.qkv_proj"), &self.qkv_proj, x);
        let inner = qkv.dims()[2] / 3;
        let (heads, head_dim) = (self.heads, inner / self.heads);
        let part = |i: usize| {
            qkv.clone()
                .narrow(2, i * inner, inner)
                .reshape([b, s, heads, head_dim])
                .swap_dims(1, 2)
        };
        let q = self.q_norm.forward(part(0));
        let k = self.k_norm.forward(part(1));
        let v = part(2);
        let (q, k) = match rope {
            Some(tables) => (apply_rope(q, tables), apply_rope(k, tables)),
            None => (q, k),
        };

        let scores = q
            .matmul(k.swap_dims(2, 3))
            .div_scalar((head_dim as f64).sqrt());
        let merged = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, s, inner]);
        site(
            adapters,
            &format!("{prefix}.out_proj"),
            &self.out_proj,
            merged,
        )
    }
}

/// The fused SwiGLU feed-forward: `fc2(silu(gate) · value)`.
#[derive(Module, Debug)]
pub struct H3Mlp {
    /// Fused input projection, `hidden → 2 · ffn`, rows `[gate; value]`.
    pub fc1: BaseLinear,
    /// Output projection, `ffn → hidden`.
    pub fc2: BaseLinear,
}

impl H3Mlp {
    fn init(config: &H3DitConfig, device: &Device) -> Self {
        Self {
            fc1: base_linear(config.hidden_size, 2 * config.ffn_dim, device),
            fc2: base_linear(config.ffn_dim, config.hidden_size, device),
        }
    }

    fn forward(&self, x: Tensor<3>, adapters: Option<&LoraAdapters>, prefix: &str) -> Tensor<3> {
        let fused = site(adapters, &format!("{prefix}.fc1"), &self.fc1, x);
        let ffn = fused.dims()[2] / 2;
        let gate = fused.clone().narrow(2, 0, ffn);
        let value = fused.narrow(2, ffn, ffn);
        site(
            adapters,
            &format!("{prefix}.fc2"),
            &self.fc2,
            silu(gate) * value,
        )
    }
}

/// One token-refiner block: plain pre-norm attention and MLP residuals over
/// the text rows, with no RoPE and no modulation.
#[derive(Module, Debug)]
pub struct H3RefinerBlock {
    /// Pre-attention norm.
    pub norm1: RmsNorm,
    /// Pre-MLP norm.
    pub norm2: RmsNorm,
    /// The attention.
    pub attn: H3Attention,
    /// The feed-forward.
    pub mlp: H3Mlp,
}

impl H3RefinerBlock {
    fn init(config: &H3DitConfig, device: &Device) -> Self {
        Self {
            norm1: rms_norm(config.hidden_size, config.norm_eps, device),
            norm2: rms_norm(config.hidden_size, config.norm_eps, device),
            attn: H3Attention::init(config, device),
            mlp: H3Mlp::init(config, device),
        }
    }

    fn forward(&self, x: Tensor<3>, adapters: Option<&LoraAdapters>, prefix: &str) -> Tensor<3> {
        let attn_in = self.norm1.forward(x.clone());
        let x = x + self
            .attn
            .forward(attn_in, None, adapters, &format!("{prefix}.attn"));
        let mlp_in = self.norm2.forward(x.clone());
        x + self.mlp.forward(mlp_in, adapters, &format!("{prefix}.mlp"))
    }
}

/// The token refiner: blocks over the projected text, then a norm.
#[derive(Module, Debug)]
pub struct H3TokenRefiner {
    /// The refiner blocks.
    pub blocks: Vec<H3RefinerBlock>,
    /// The output norm.
    pub final_norm: RmsNorm,
}

/// An AdaLN projection of the timestep signal, named as in the checkpoint.
#[derive(Module, Debug)]
pub struct H3AdaLnProj {
    /// `adaln_in → 18 · hidden` in a block, `adaln_in → 2 · hidden` in the
    /// final layer.
    pub linear: Linear,
}

impl H3AdaLnProj {
    /// At the device's precision in the full form, f32 in the pruned one.
    fn init(config: &H3DitConfig, d_out: usize, device: &Device) -> Self {
        let linear = LinearConfig::new(config.adaln_in_dim(), d_out).init(device);
        let linear = match config.adaln {
            AdaLn::Full => linear,
            AdaLn::Pruned { .. } => Linear {
                weight: linear.weight.map(|w| w.cast(DType::F32)),
                bias: linear.bias.map(|bias| bias.map(|b| b.cast(DType::F32))),
            },
        };
        Self { linear }
    }
}

/// One block: attention and MLP residuals, each modulated per row.
#[derive(Module, Debug)]
pub struct H3Block {
    /// Pre-attention norm.
    pub norm1: RmsNorm,
    /// Pre-MLP norm.
    pub norm2: RmsNorm,
    /// The attention.
    pub attn: H3Attention,
    /// The feed-forward.
    pub mlp: H3Mlp,
    /// The modulation projection.
    pub adaln_proj: H3AdaLnProj,
}

impl H3Block {
    fn init(config: &H3DitConfig, device: &Device) -> Self {
        let h = config.hidden_size;
        Self {
            norm1: rms_norm(h, config.norm_eps, device),
            norm2: rms_norm(h, config.norm_eps, device),
            attn: H3Attention::init(config, device),
            mlp: H3Mlp::init(config, device),
            adaln_proj: H3AdaLnProj::init(config, 6 * MODALITIES * h, device),
        }
    }

    /// Run the block on `[b, s, hidden]`. A pure function of `x`, `shared`
    /// and the adapters registered under `prefix`.
    pub fn forward(
        &self,
        x: Tensor<3>,
        shared: &H3Shared,
        adapters: Option<&LoraAdapters>,
        prefix: &str,
    ) -> Tensor<3> {
        let h = x.dims()[2];
        // [timesteps, 18·hidden] -> one 6·hidden row per (timestep, modality),
        // then the row each packed row reads.
        let table = self.adaln_proj.linear.forward(shared.adaln_in.clone());
        let pairs = table.dims()[0] * MODALITIES;
        let rows = table
            .reshape([pairs, 6 * h])
            .select(0, shared.adaln_index.clone())
            .cast(x.dtype());
        let chunk = |i: usize| rows.clone().narrow(1, i * h, h).unsqueeze::<3>();
        let [
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ] = core::array::from_fn(chunk);

        let attn_in = self.norm1.forward(x.clone()) * (scale_msa + 1.0) + shift_msa;
        let x = x + gate_msa
            * self.attn.forward(
                attn_in,
                Some(&shared.rope),
                adapters,
                &format!("{prefix}.attn"),
            );
        let mlp_in = self.norm2.forward(x.clone()) * (scale_mlp + 1.0) + shift_mlp;
        x + gate_mlp * self.mlp.forward(mlp_in, adapters, &format!("{prefix}.mlp"))
    }
}

/// The output layer: a norm modulated per row by its timestep, and one head
/// for each output modality.
#[derive(Module, Debug)]
pub struct H3FinalLayer {
    /// The norm.
    pub norm: RmsNorm,
    /// The `(shift, scale)` projection.
    pub adaln_proj: H3AdaLnProj,
    /// `hidden → video row width`.
    pub video_out: Linear,
    /// `hidden → audio row width`.
    pub audio_out: Linear,
}

impl H3FinalLayer {
    /// The modulated norm over the whole sequence.
    fn modulate(&self, x: Tensor<3>, shared: &H3Shared) -> Tensor<3> {
        let h = x.dims()[2];
        let rows = self
            .adaln_proj
            .linear
            .forward(shared.adaln_in.clone())
            .select(0, shared.timestep_index.clone())
            .cast(x.dtype());
        let shift = rows.clone().narrow(1, 0, h).unsqueeze::<3>();
        let scale = rows.narrow(1, h, h).unsqueeze::<3>();
        self.norm.forward(x) * (scale + 1.0) + shift
    }

    /// Each head on the rows of its modality.
    fn heads(&self, x: Tensor<3>, shared: &H3Shared) -> (Tensor<3>, Option<Tensor<3>>) {
        let video = x.clone().select(1, shared.video_index.clone());
        let audio = shared
            .audio_index
            .clone()
            .map(|index| self.audio_out.forward(x.select(1, index)));
        (self.video_out.forward(video), audio)
    }

    /// The block stack's output to `(video velocity, audio velocity)`, for the
    /// video rows and the audio rows in the order of their index sets. The
    /// audio velocity is `None` for a sequence without audio rows.
    pub fn forward(&self, x: Tensor<3>, shared: &H3Shared) -> (Tensor<3>, Option<Tensor<3>>) {
        self.heads(self.modulate(x, shared), shared)
    }
}

/// The timestep MLP of the full AdaLN form.
#[derive(Module, Debug)]
pub struct H3TimeEmbedder {
    /// `freq_dim → time_embed_hidden_dim`.
    pub proj_in: Linear,
    /// `time_embed_hidden_dim → time_embed_dim`.
    pub proj_out: Linear,
}

impl H3TimeEmbedder {
    /// One `[time_embed_dim]` row per timestep: a cos-first sinusoid of the
    /// unscaled timestep (period 1e4), then `proj_out(silu(proj_in(·)))`.
    fn forward(&self, timesteps: &[f32], device: &Device) -> Tensor<2> {
        let half = self.proj_in.weight.dims()[0] / 2;
        let freqs: Vec<f32> = (0..half)
            .map(|j| (-(10000f32.ln()) * j as f32 / half as f32).exp())
            .collect();
        let args = |f: fn(f32) -> f32| {
            timesteps
                .iter()
                .flat_map(|&t| freqs.iter().map(move |&freq| f(t * freq)))
                .collect::<Vec<f32>>()
        };
        let table = |values: Vec<f32>| {
            Tensor::<2>::from_data(TensorData::new(values, [timesteps.len(), half]), device)
        };
        let embedding = cat(vec![table(args(f32::cos)), table(args(f32::sin))], 1);
        self.proj_out.forward(silu(self.proj_in.forward(embedding)))
    }
}

/// The curve coordinates of `timesteps`: the f32 `table` interpolated linearly
/// at `clamp(t, 0, 1) · (grid − 1)`.
fn curve_coordinates(table: Tensor<2>, timesteps: &[f32], device: &Device) -> Tensor<2> {
    let grid = table.dims()[0];
    let (lower, weight): (Vec<usize>, Vec<f32>) = timesteps
        .iter()
        .map(|&t| {
            let position = t.clamp(0.0, 1.0) * (grid - 1) as f32;
            // The last interval also serves t = 1.
            let lower = (position.floor() as usize).min(grid - 2);
            (lower, position - lower as f32)
        })
        .unzip();
    let upper = lower.iter().map(|&row| row + 1);
    let start = table
        .clone()
        .select(0, index_tensor(lower.iter().copied(), device));
    let end = table.select(0, index_tensor(upper, device));
    let count = timesteps.len();
    let weight = Tensor::<2>::from_data(TensorData::new(weight, [count, 1]), (device, DType::F32));
    start.clone() + (end - start) * weight
}

/// What every block and the final layer read besides the sequence: constant
/// for one forward, so blocks can be replayed one at a time.
pub struct H3Shared {
    /// The input of every AdaLN projection, one row per timestep: the
    /// activated timestep embedding, or the curve coordinates (f32) in the
    /// pruned form.
    pub adaln_in: Tensor<2>,
    /// For every row, its row in a block's modulation table:
    /// `timestep_index · 3 + tag`.
    pub adaln_index: Tensor<1, Int>,
    /// For every row, the index of its timestep.
    pub timestep_index: Tensor<1, Int>,
    /// The rotary tables.
    pub rope: H3RopeTables,
    /// Positions of the video rows.
    pub video_index: Tensor<1, Int>,
    /// Positions of the audio rows, or `None` when the sequence has none.
    pub audio_index: Option<Tensor<1, Int>>,
}

/// The state [`H3Dit::prepare`] hands the block stack.
pub struct H3Prepared {
    /// The packed sequence `[b, seq_len, hidden]`: the input of block 0.
    pub x: Tensor<3>,
    /// The per-forward constants.
    pub shared: H3Shared,
    /// The refined text rows `[b, text_len, hidden]`.
    pub after_refiner: Tensor<3>,
    /// The timestep signal before the AdaLN activation: the timestep MLP's
    /// output `[timesteps, time_embed_dim]`, or the curve coordinates
    /// `[timesteps, rank]` in the pruned form.
    pub temb: Tensor<2>,
}

/// Intermediate activations captured by [`H3Dit::forward_trace`], for parity
/// localization.
pub struct H3DitTrace {
    /// The refined text rows.
    pub after_refiner: Tensor<3>,
    /// The packed sequence after the projections, the input of block 0.
    pub after_scatter: Tensor<3>,
    /// The timestep signal, as [`H3Prepared::temb`].
    pub temb: Tensor<2>,
    /// The sequence after block 0.
    pub after_block0: Tensor<3>,
    /// The sequence after the final modulated norm.
    pub after_norm_out: Tensor<3>,
    /// The video velocity `[b, video rows, video row width]`.
    pub video_out: Tensor<3>,
    /// The audio velocity `[b, audio rows, audio row width]`.
    pub audio_out: Tensor<3>,
}

/// The MiniMax H3 denoiser.
///
/// Build with [`H3Dit::init`] or load an original-layout checkpoint with
/// [`H3Dit::load`], then run [`forward`](Self::forward) (or
/// [`forward_with_adapters`](Self::forward_with_adapters) with a LoRA set
/// injected).
#[derive(Module, Debug)]
pub struct H3Dit {
    /// Video rows into the sequence width.
    pub video_patch_proj: Linear,
    /// Audio rows into the sequence width.
    pub audio_patch_proj: Linear,
    /// Text conditioning into the sequence width.
    pub condition_proj: Linear,
    /// The timestep MLP. Present in the full AdaLN form only.
    pub time_embedder: Option<H3TimeEmbedder>,
    /// The curve table `[grid, rank]`, f32. Present in the pruned form only.
    pub adaln_t_table: Option<Param<Tensor<2>>>,
    /// The text refiner.
    pub token_refiner: H3TokenRefiner,
    /// The block stack.
    pub blocks: Vec<H3Block>,
    /// The output layer.
    pub final_layer: H3FinalLayer,
    /// The architecture, which drives the forward.
    #[module(skip)]
    pub config: H3DitConfig,
}

impl H3Dit {
    /// Build the model with placeholder weights of the right shapes, ready to
    /// be overwritten by a load.
    ///
    /// # Panics
    ///
    /// If the head is narrower than the `6 · rope_freq_dim` rotated channels,
    /// `freq_dim` is odd, or a pruned form has fewer than two grid rows.
    pub fn init(config: H3DitConfig, device: &Device) -> Self {
        assert!(
            config.attention_head_dim >= 6 * config.rope_freq_dim,
            "a {}-wide head cannot rotate {} channels",
            config.attention_head_dim,
            6 * config.rope_freq_dim
        );
        assert!(config.freq_dim.is_multiple_of(2), "freq_dim must be even");
        let h = config.hidden_size;
        let linear = |d_in: usize, d_out: usize| LinearConfig::new(d_in, d_out).init(device);
        let (time_embedder, adaln_t_table) = match config.adaln {
            AdaLn::Full => {
                let embedder = H3TimeEmbedder {
                    proj_in: linear(config.freq_dim, config.time_embed_hidden_dim),
                    proj_out: linear(config.time_embed_hidden_dim, config.time_embed_dim),
                };
                (Some(embedder), None)
            }
            AdaLn::Pruned { grid, rank } => {
                assert!(grid >= 2, "a curve table needs two rows, not {grid}");
                let table = Param::from_tensor(Tensor::zeros([grid, rank], (device, DType::F32)));
                (None, Some(table))
            }
        };
        Self {
            video_patch_proj: linear(config.video_patch_dim(), h),
            audio_patch_proj: linear(config.audio_in_channels, h),
            condition_proj: linear(config.text_dim, h),
            time_embedder,
            adaln_t_table,
            token_refiner: H3TokenRefiner {
                blocks: (0..config.num_refiner_layers)
                    .map(|_| H3RefinerBlock::init(&config, device))
                    .collect(),
                final_norm: rms_norm(h, config.final_norm_eps, device),
            },
            blocks: (0..config.num_layers)
                .map(|_| H3Block::init(&config, device))
                .collect(),
            final_layer: H3FinalLayer {
                norm: rms_norm(h, config.final_norm_eps, device),
                adaln_proj: H3AdaLnProj::init(&config, 2 * h, device),
                video_out: linear(h, config.video_patch_dim()),
                audio_out: linear(h, config.audio_in_channels),
            },
            config,
        }
    }

    /// Load an original-layout float checkpoint of `config`'s architecture.
    ///
    /// The AdaLN form is read from the file's header (an `adaln_t_table`
    /// makes it pruned, with the table's shape) and replaces `config.adaln`.
    /// Float tensors of any precision are cast to the device's, and the pruned
    /// AdaLN ones to f32. The load fails if a parameter has no tensor, a
    /// tensor has no parameter or the wrong shape, a weight is stored as
    /// integers, or the file's `rope.inv_freq` is not the buffer this config
    /// computes.
    pub fn load(config: H3DitConfig, path: &Path, device: &Device) -> Result<Self> {
        let context = || format!("loading the H3 denoiser from {}", path.display());
        refuse_integer_weights(path, WeightFile::H3Denoiser).with_context(context)?;
        let header = NativeHeader::read(path).with_context(context)?;
        let config = config.with_adaln(header.adaln);
        if let Some(stored) = &header.rope_inv_freq {
            let computed = config.rope_inv_freq();
            let same = stored.len() == computed.len()
                && stored
                    .iter()
                    .zip(&computed)
                    .all(|(a, b)| (a - b).abs() <= 1e-6 * b.abs());
            ensure!(
                same,
                "{}: {ROPE_KEY} is {stored:?}, but rope_theta {} over {} frequencies gives \
                 {computed:?}",
                path.display(),
                config.rope_theta,
                config.rope_freq_dim
            );
        }

        let cast = H3CastAdapter {
            pruned: matches!(config.adaln, AdaLn::Pruned { .. }),
            device: device.settings().float_dtype.into(),
        };
        let mut model = Self::init(config, device);
        // `BaseLinear` is an enum in the module tree; without this its variant
        // name would sit in every key path.
        let mut store = SafetensorsStore::from_file(path)
            .skip_enum_variants(true)
            .with_from_adapter(PyTorchToBurnAdapter.chain(cast));
        // The store itself fails on a missing parameter and on a wrong shape.
        let result = model.load_from(&mut store).with_context(context)?;
        let unused: Vec<&String> = result.unused.iter().filter(|k| *k != ROPE_KEY).collect();
        if !unused.is_empty() {
            bail!(
                "{} contains tensors the H3 denoiser does not consume: {unused:?}",
                path.display()
            );
        }
        Ok(model)
    }

    /// Every injectable LoRA site. Pure delegation to
    /// [`H3DitConfig::injectable_sites`].
    pub fn injectable_sites(&self) -> Vec<LoraSite> {
        self.config.injectable_sites()
    }

    /// Replace every block-aligned frozen [`BaseLinear`] with its quantized
    /// twin (`Q8S` or `Q4S`) at the default row-chunk threshold. The AdaLN
    /// projections, the input and output projections and the norms stay in
    /// full precision.
    pub fn into_quantized(self, value: QuantValue, device: &Device) -> Self {
        self.into_quantized_chunked(value, u64::from(DEFAULT_DEQUANT_CHUNK_MIB) << 20, device)
    }

    /// [`into_quantized`](Self::into_quantized) with an explicit row-chunk
    /// threshold in bytes (`0` disables chunking).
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

    /// Every injectable site with a mutable handle, in the paths and order of
    /// [`injectable_sites`](Self::injectable_sites).
    pub fn base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        let mut out = Vec::with_capacity(self.blocks.len() * SITE_NAMES.len());
        for (i, block) in self.blocks.iter_mut().enumerate() {
            push_sites(
                &mut out,
                &format!("blocks.{i}"),
                &mut block.attn,
                &mut block.mlp,
            );
        }
        out
    }

    /// **Every** [`BaseLinear`] with its checkpoint key stem: the injectable
    /// sites, then the token refiner's. This is what
    /// [`into_quantized`](Self::into_quantized) quantizes, so a loader that
    /// fills quantized weights from a checkpoint must walk the same list.
    pub fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        let mut out = Vec::new();
        for (i, block) in self.blocks.iter_mut().enumerate() {
            push_sites(
                &mut out,
                &format!("blocks.{i}"),
                &mut block.attn,
                &mut block.mlp,
            );
        }
        for (i, block) in self.token_refiner.blocks.iter_mut().enumerate() {
            let prefix = format!("token_refiner.blocks.{i}");
            push_sites(&mut out, &prefix, &mut block.attn, &mut block.mlp);
        }
        out
    }

    /// Denoise one packed sequence.
    ///
    /// `video` is `[b, video rows, video row width]` (conditioning and target
    /// rows), `audio` `[b, audio rows, audio_in_channels]`, `text`
    /// `[b, text rows, text_dim]`, each in the order of its index set in
    /// `layout`. Returns the velocities of the video rows and of the audio
    /// rows, in the same orders. The velocity points at the data:
    /// `x₀ = x_t + (1 − t) · v`. An `audio` of no rows is a sequence without
    /// audio rows, and comes back as the audio velocity.
    ///
    /// # Panics
    ///
    /// If `layout` is inconsistent with itself or with the inputs.
    pub fn forward(
        &self,
        video: Tensor<3>,
        audio: Tensor<3>,
        text: Tensor<3>,
        layout: &H3Layout,
    ) -> (Tensor<3>, Tensor<3>) {
        let trace = self.forward_inner(video, audio, text, layout, None);
        (trace.video_out, trace.audio_out)
    }

    /// [`forward`](Self::forward) with a LoRA set injected at every matching
    /// site. Zero-initialized deltas make this bit-identical to the plain
    /// forward.
    pub fn forward_with_adapters(
        &self,
        video: Tensor<3>,
        audio: Tensor<3>,
        text: Tensor<3>,
        layout: &H3Layout,
        adapters: &LoraAdapters,
    ) -> (Tensor<3>, Tensor<3>) {
        let trace = self.forward_inner(video, audio, text, layout, Some(adapters));
        (trace.video_out, trace.audio_out)
    }

    /// [`forward`](Self::forward) capturing localizing intermediates.
    pub fn forward_trace(
        &self,
        video: Tensor<3>,
        audio: Tensor<3>,
        text: Tensor<3>,
        layout: &H3Layout,
    ) -> H3DitTrace {
        self.forward_inner(video, audio, text, layout, None)
    }

    /// Everything before the block stack: the projections, the token refiner,
    /// the packed sequence and the per-forward constants. With
    /// [`H3Block::forward`] and [`H3FinalLayer::forward`] this is the forward
    /// in three steps, for a caller that drives the blocks itself. `audio` is
    /// `None`, or has no rows, for a sequence without audio rows.
    ///
    /// # Panics
    ///
    /// As [`forward`](Self::forward).
    pub fn prepare(
        &self,
        video: Tensor<3>,
        audio: Option<Tensor<3>>,
        text: Tensor<3>,
        layout: &H3Layout,
        adapters: Option<&LoraAdapters>,
    ) -> H3Prepared {
        let device = video.device();
        let source_rows = layout.source_rows();
        let audio = audio.filter(|rows| rows.dims()[1] > 0);
        for (name, rows, indices) in [
            ("video", video.dims()[1], &layout.video_indices),
            (
                "audio",
                audio.as_ref().map_or(0, |rows| rows.dims()[1]),
                &layout.audio_indices,
            ),
            ("text", text.dims()[1], &layout.text_indices),
        ] {
            assert_eq!(rows, indices.len(), "{name} rows and {name} indices");
        }

        let mut refined = self.condition_proj.forward(text);
        for (i, block) in self.token_refiner.blocks.iter().enumerate() {
            refined = block.forward(refined, adapters, &format!("token_refiner.blocks.{i}"));
        }
        let after_refiner = self.token_refiner.final_norm.forward(refined);

        // Scatter the three streams into the sequence, as a gather over
        // their concatenation; the trailing zero row serves uncovered rows.
        let [b, _, h] = after_refiner.dims();
        let mut streams = vec![after_refiner.clone(), self.video_patch_proj.forward(video)];
        streams.extend(audio.map(|rows| self.audio_patch_proj.forward(rows)));
        streams.push(Tensor::zeros([b, 1, h], &device));
        let len = source_rows.len();
        let source = Tensor::from_data(TensorData::new(source_rows, [len]), &device);
        let x = cat(streams, 1).select(1, source);

        let (temb, adaln_in) = match (&self.time_embedder, &self.adaln_t_table) {
            (Some(embedder), None) => {
                let temb = embedder.forward(&layout.timesteps, &device);
                (temb.clone(), silu(temb))
            }
            (None, Some(table)) => {
                let coordinates = curve_coordinates(table.val(), &layout.timesteps, &device);
                (coordinates.clone(), coordinates)
            }
            _ => panic!("an H3 denoiser holds exactly one AdaLN form"),
        };
        let adaln_rows = layout
            .timestep_indices
            .iter()
            .zip(&layout.token_tags)
            .map(|(&t, tag)| t * MODALITIES + tag.tag());
        let shared = H3Shared {
            adaln_in,
            adaln_index: index_tensor(adaln_rows, &device),
            timestep_index: index_tensor(layout.timestep_indices.iter().copied(), &device),
            rope: h3_rope_tables(&layout.position_ids, &self.config.rope_inv_freq(), &device),
            video_index: index_tensor(layout.video_indices.iter().copied(), &device),
            audio_index: (!layout.audio_indices.is_empty())
                .then(|| index_tensor(layout.audio_indices.iter().copied(), &device)),
        };
        H3Prepared {
            x,
            shared,
            after_refiner,
            temb,
        }
    }

    fn forward_inner(
        &self,
        video: Tensor<3>,
        audio: Tensor<3>,
        text: Tensor<3>,
        layout: &H3Layout,
        adapters: Option<&LoraAdapters>,
    ) -> H3DitTrace {
        let pre = self.prepare(video, Some(audio.clone()), text, layout, adapters);
        let mut x = pre.x.clone();
        let mut after_block0 = x.clone();
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, &pre.shared, adapters, &format!("blocks.{i}"));
            if i == 0 {
                after_block0 = x.clone();
            }
        }
        let after_norm_out = self.final_layer.modulate(x, &pre.shared);
        let (video_out, audio_out) = self.final_layer.heads(after_norm_out.clone(), &pre.shared);
        H3DitTrace {
            after_refiner: pre.after_refiner,
            after_scatter: pre.x,
            temb: pre.temb,
            after_block0,
            after_norm_out,
            video_out,
            // Without audio rows the velocity is the caller's own empty input.
            audio_out: audio_out.unwrap_or(audio),
        }
    }
}

/// Push one block's four base linears, in [`SITE_NAMES`] order.
fn push_sites<'a>(
    out: &mut Vec<(String, &'a mut BaseLinear)>,
    prefix: &str,
    attn: &'a mut H3Attention,
    mlp: &'a mut H3Mlp,
) {
    let bases = [
        &mut attn.qkv_proj,
        &mut attn.out_proj,
        &mut mlp.fc1,
        &mut mlp.fc2,
    ];
    for (name, base) in SITE_NAMES.iter().zip(bases) {
        out.push((format!("{prefix}.{name}"), base));
    }
}

/// Casts float tensors on load: the pruned AdaLN tensors to f32, every other
/// one to the device's precision.
#[derive(Clone)]
struct H3CastAdapter {
    pruned: bool,
    device: DType,
}

impl ModuleAdapter for H3CastAdapter {
    fn adapt(&self, tensor: PackTensor, ctx: ModuleContext<'_>) -> PackTensor {
        let adaln = tensor
            .name
            .split('.')
            .any(|segment| segment == TABLE_KEY || segment == "adaln_proj");
        let target = if self.pruned && adaln {
            DType::F32
        } else {
            self.device
        };
        FloatCastAdapter::to(target).adapt(tensor, ctx)
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// What [`H3Dit::load`] reads from a checkpoint's header before building the
/// model.
struct NativeHeader {
    adaln: AdaLn,
    rope_inv_freq: Option<Vec<f32>>,
}

impl NativeHeader {
    fn read(path: &Path) -> Result<Self> {
        use memmap2::Mmap;
        use safetensors::{Dtype, SafeTensors};
        let file = std::fs::File::open(path).context("opening the file")?;
        // SAFETY: as `fp8::is_fp8_checkpoint`: the mapping is undefined only if
        // the file is truncated or changed while mapped.
        let mmap = unsafe { Mmap::map(&file) }.context("mapping the file")?;
        let st = SafeTensors::deserialize(&mmap).context("parsing the safetensors header")?;

        let adaln = match st.tensor(TABLE_KEY) {
            Ok(table) => match table.shape() {
                &[grid, rank] => AdaLn::Pruned { grid, rank },
                shape => bail!("{TABLE_KEY} has shape {shape:?}, not [grid, rank]"),
            },
            Err(_) => AdaLn::Full,
        };
        let rope_inv_freq = match st.tensor(ROPE_KEY) {
            Ok(buffer) => {
                ensure!(
                    buffer.dtype() == Dtype::F32,
                    "{ROPE_KEY} is stored as {:?}, not F32",
                    buffer.dtype()
                );
                let (values, _) = buffer.data().as_chunks::<4>();
                Some(values.iter().map(|b| f32::from_le_bytes(*b)).collect())
            }
            Err(_) => None,
        };
        Ok(Self {
            adaln,
            rope_inv_freq,
        })
    }
}

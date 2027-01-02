//! The Qwen3.5 hybrid text trunk, MOSS-Image's caption encoder (#236).
//!
//! Three of every four decoder layers mix tokens with a **Gated DeltaNet**, a
//! linear-attention recurrence; the fourth uses softmax attention with an
//! output gate. MOSS-Image reads `last_hidden_state`, which is the last
//! decoder layer's output **after** the final norm.
//!
//! ## What the source pins down
//!
//! Read from transformers 5.27.1, `models/qwen3_5/modeling_qwen3_5.py`, on
//! its pure-torch path. Upstream swaps in fused kernels
//! (`flash-linear-attention`, `causal-conv1d`) when they are installed; they
//! compute the same functions.
//!
//! - **Zero-centred norms.** Every RMSNorm multiplies by `1 + weight`
//!   ([`ZeroCentredRmsNorm`]), except the one on the delta rule's output,
//!   which multiplies by `weight` and then by `silu(z)`.
//! - **Gated DeltaNet** ([`GatedDeltaNet`]): one projection gives q, k and v,
//!   which pass through a causal depthwise convolution and `silu`. q and k
//!   are L2-normalized (`x / sqrt(sum(x²) + 1e-6)`) and q is scaled by
//!   `head_dim^-0.5`. Per token and value head the state `S` is decayed by
//!   `exp(-exp(A_log) · softplus(a + dt_bias))`, corrected by
//!   `k ⊗ β(v - kᵀS)` with `β = sigmoid(b)`, and read as `qᵀS`. A key head
//!   serves `value_heads / key_heads` consecutive value heads.
//! - **Gated attention** ([`GatedAttention`]): `q_proj` is twice as wide and
//!   each head's second half is a gate, `sigmoid`-ed onto that head's output.
//!   Norms on q and k, grouped KV heads, and RoPE on the first quarter of
//!   each head only.
//! - **Interleaved M-RoPE is plain RoPE here.** Without images its three
//!   position streams are equal, so the sections select the same numbers.
//!   ComfyUI and transformers both compute it that way.
//!
//! ## The recurrence runs on the host
//!
//! It is sequential in the token index, and upstream's chunked form exists to
//! batch it for a GPU. Here the encoder is frozen and runs on the CPU, so
//! [`GatedDeltaNet::delta_rule`] is a loop over slices, parallel over heads:
//! it builds no graph and allocates one state per head. Gradients do not flow
//! through this module.
//!
//! Weights load through burn-store with the PyTorch adapter
//! (`nn.Linear` transposed, everything else verbatim). [`crate::moss_cond`]
//! loads and runs the trunk one layer at a time; [`Qwen35Trunk`] holds it
//! whole. Parity: `tests/qwen35_parity.rs`.

// `A_log` is the checkpoint's name; the lint also fires in the derive's code.
#![allow(non_snake_case)]

use crate::qwen3vl::RmsNorm;
use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::{sigmoid, silu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rayon::prelude::*;

/// Added to attention scores above the causal diagonal.
const MASK_NEG: f32 = -1.0e30;
/// `l2norm`'s epsilon on q and k, inside the square root.
const QK_NORM_EPS: f32 = 1.0e-6;

/// How a decoder layer mixes tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// [`GatedDeltaNet`] (`linear_attention`).
    Linear,
    /// [`GatedAttention`] (`full_attention`).
    Full,
}

/// Architecture of a Qwen3.5 text trunk. Field names follow the HF
/// `text_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    /// Rows of `embed_tokens`.
    pub vocab_size: usize,
    /// Hidden width.
    pub hidden_size: usize,
    /// SwiGLU inner width.
    pub intermediate_size: usize,
    /// Decoder layers.
    pub num_hidden_layers: usize,
    /// Every this-many-th layer is [`LayerKind::Full`].
    pub full_attention_interval: usize,
    /// Query heads of the full-attention layers.
    pub num_attention_heads: usize,
    /// Key/value heads of the full-attention layers.
    pub num_key_value_heads: usize,
    /// Width of one full-attention head.
    pub head_dim: usize,
    /// The leading part of each head that RoPE rotates.
    pub partial_rotary_factor: f64,
    /// RoPE base.
    pub rope_theta: f64,
    /// Key (and query) heads of the linear-attention layers.
    pub linear_num_key_heads: usize,
    /// Value heads of the linear-attention layers.
    pub linear_num_value_heads: usize,
    /// Width of one linear-attention key head.
    pub linear_key_head_dim: usize,
    /// Width of one linear-attention value head.
    pub linear_value_head_dim: usize,
    /// Kernel size of the causal convolution.
    pub linear_conv_kernel_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
}

impl Qwen35Config {
    /// Qwen3.5-9B, from `text_encoder/config.json` of
    /// OpenMOSS-Team/MOSS-Image-Base.
    pub fn qwen35_9b() -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_hidden_layers: 32,
            full_attention_interval: 4,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 1.0e7,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            rms_norm_eps: 1e-6,
        }
    }

    /// The test fixture's architecture, `TINY_TEXT` in
    /// `reference/qwen35_reference.py`.
    pub fn tiny() -> Self {
        Self {
            vocab_size: 320,
            hidden_size: 32,
            intermediate_size: 48,
            num_hidden_layers: 5,
            full_attention_interval: 4,
            num_attention_heads: 6,
            num_key_value_heads: 2,
            head_dim: 24,
            partial_rotary_factor: 0.25,
            rope_theta: 1.0e7,
            linear_num_key_heads: 2,
            linear_num_value_heads: 6,
            linear_key_head_dim: 12,
            linear_value_head_dim: 10,
            linear_conv_kernel_dim: 4,
            rms_norm_eps: 1e-6,
        }
    }

    /// What layer `index` (from 0) is.
    pub fn layer_kind(&self, index: usize) -> LayerKind {
        if (index + 1).is_multiple_of(self.full_attention_interval) {
            LayerKind::Full
        } else {
            LayerKind::Linear
        }
    }

    /// Dimensions of each full-attention head that RoPE rotates.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor) as usize
    }

    /// Width of all linear-attention keys (and of all queries).
    fn key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Width of all linear-attention values.
    fn value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Width of q, k and v together, the convolution's channel count.
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// The checkpoint tensors of one layer of `kind`, named relative to
    /// `layers.{i}.`, with their PyTorch shapes.
    pub fn layer_tensors(&self, kind: LayerKind) -> Vec<(&'static str, Vec<usize>)> {
        let (h, inner) = (self.hidden_size, self.intermediate_size);
        let mut tensors = vec![
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate_proj.weight", vec![inner, h]),
            ("mlp.up_proj.weight", vec![inner, h]),
            ("mlp.down_proj.weight", vec![h, inner]),
        ];
        match kind {
            LayerKind::Linear => {
                let heads = self.linear_num_value_heads;
                let (value, conv) = (self.value_dim(), self.conv_dim());
                tensors.extend([
                    ("linear_attn.in_proj_qkv.weight", vec![conv, h]),
                    ("linear_attn.in_proj_z.weight", vec![value, h]),
                    ("linear_attn.in_proj_b.weight", vec![heads, h]),
                    ("linear_attn.in_proj_a.weight", vec![heads, h]),
                    (
                        "linear_attn.conv1d.weight",
                        vec![conv, 1, self.linear_conv_kernel_dim],
                    ),
                    ("linear_attn.A_log", vec![heads]),
                    ("linear_attn.dt_bias", vec![heads]),
                    ("linear_attn.norm.weight", vec![self.linear_value_head_dim]),
                    ("linear_attn.out_proj.weight", vec![h, value]),
                ]);
            }
            LayerKind::Full => {
                let heads = self.num_attention_heads * self.head_dim;
                let kv = self.num_key_value_heads * self.head_dim;
                tensors.extend([
                    ("self_attn.q_proj.weight", vec![2 * heads, h]),
                    ("self_attn.k_proj.weight", vec![kv, h]),
                    ("self_attn.v_proj.weight", vec![kv, h]),
                    ("self_attn.o_proj.weight", vec![h, heads]),
                    ("self_attn.q_norm.weight", vec![self.head_dim]),
                    ("self_attn.k_norm.weight", vec![self.head_dim]),
                ]);
            }
        }
        tensors
    }
}

/// RMSNorm with a zero-centred gain (`Qwen3_5RMSNorm`):
/// `x / sqrt(mean(x²) + eps) · (1 + weight)`.
#[derive(Module, Debug)]
pub struct ZeroCentredRmsNorm {
    /// The gain minus one, per channel.
    pub weight: Param<Tensor<1>>,
    /// Variance epsilon.
    #[module(skip)]
    pub eps: f64,
}

impl ZeroCentredRmsNorm {
    pub(crate) fn init(dim: usize, eps: f64, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::zeros([dim], device)),
            eps,
        }
    }

    /// Normalize the last dimension.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let variance = x.clone().powi_scalar(2).mean_dim(D - 1);
        let gain = self.weight.val().add_scalar(1.0).unsqueeze::<D>();
        x / (variance + self.eps).sqrt() * gain
    }
}

/// The RoPE tables of one sequence length. They depend on nothing else, so
/// sequences of equal length share them.
#[derive(Debug, Clone)]
pub struct SequenceTables {
    /// `cos` per position, `[len, rotary_dim]`.
    pub cos: Tensor<2>,
    /// `sin` per position, `[len, rotary_dim]`.
    pub sin: Tensor<2>,
}

impl SequenceTables {
    /// Tables for positions `0..len`.
    pub fn new(len: usize, config: &Qwen35Config, device: &Device) -> Self {
        let dim = config.rotary_dim();
        // f32 throughout, like upstream: at position 4096 an f64 frequency
        // would give a visibly different phase.
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (config.rope_theta as f32).powf(i as f32 / dim as f32))
            .collect();
        let angles: Vec<f32> = (0..len)
            .flat_map(|p| {
                let row = inv_freq.iter().map(move |f| p as f32 * f);
                row.clone().chain(row)
            })
            .collect();
        let table = |f: fn(f32) -> f32| {
            let values: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
            Tensor::<2>::from_data(TensorData::new(values, [len, dim]), device)
        };
        Self {
            cos: table(f32::cos),
            sin: table(f32::sin),
        }
    }

    /// Rotate the first `rotary_dim` dimensions of `[1, heads, len, head_dim]`
    /// and pass the rest through.
    fn rotate(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, len, head_dim] = x.dims();
        let dim = self.cos.dims()[1];
        let half = dim / 2;
        let first = x.clone().narrow(3, 0, half);
        let second = x.clone().narrow(3, half, half);
        let turned = Tensor::cat(vec![second.neg(), first], 3);
        let cos = self.cos.clone().reshape([1, 1, len, dim]);
        let sin = self.sin.clone().reshape([1, 1, len, dim]);
        let rotated = x.clone().narrow(3, 0, dim) * cos + turned * sin;
        if dim == head_dim {
            return rotated;
        }
        Tensor::cat(vec![rotated, x.narrow(3, dim, head_dim - dim)], 3)
    }
}

/// A depthwise convolution's kernel, `[channels, 1, kernel]`, under the name
/// the checkpoint gives it.
#[derive(Module, Debug)]
pub struct DepthwiseKernel {
    /// One kernel per channel, oldest token first.
    pub weight: Param<Tensor<3>>,
}

/// What the delta rule consumes, on the host, for one sequence of `len`
/// tokens.
#[derive(Debug, Clone)]
pub struct DeltaInputs {
    /// Token count.
    pub len: usize,
    /// q, k and v of each token after the convolution and `silu`,
    /// `[len, conv_dim]`. Not yet L2-normalized.
    pub qkv: Vec<f32>,
    /// The write strength `β`, `[len, value_heads]`.
    pub beta: Vec<f32>,
    /// The logarithm of the state's decay, `[len, value_heads]`; never
    /// positive.
    pub log_decay: Vec<f32>,
}

/// The linear-attention token mixer (`Qwen3_5GatedDeltaNet`) — see the
/// [module docs](self).
#[derive(Module, Debug)]
pub struct GatedDeltaNet {
    /// `hidden → q, k, v`.
    pub in_proj_qkv: Linear,
    /// `hidden → ` the gate `z` on the output.
    pub in_proj_z: Linear,
    /// `hidden → ` one write-strength logit per value head.
    pub in_proj_b: Linear,
    /// `hidden → ` one decay input per value head.
    pub in_proj_a: Linear,
    /// The causal convolution over q, k and v.
    pub conv1d: DepthwiseKernel,
    /// Logarithm of each value head's decay rate.
    pub A_log: Param<Tensor<1>>,
    /// Offset of the decay input.
    pub dt_bias: Param<Tensor<1>>,
    /// Norm over each value head's output; its gain is `weight`, not
    /// `1 + weight`.
    pub norm: RmsNorm,
    /// `values → hidden`.
    pub out_proj: Linear,
    /// The architecture.
    #[module(skip)]
    config: Qwen35Config,
}

impl GatedDeltaNet {
    fn init(config: &Qwen35Config, device: &Device) -> Self {
        assert!(
            config
                .linear_num_value_heads
                .is_multiple_of(config.linear_num_key_heads),
            "every key head must serve the same number of value heads"
        );
        let h = config.hidden_size;
        let heads = config.linear_num_value_heads;
        let (value, conv) = (config.value_dim(), config.conv_dim());
        let zeros = || Param::from_tensor(Tensor::<1>::zeros([heads], device));
        Self {
            in_proj_qkv: linear(h, conv, device),
            in_proj_z: linear(h, value, device),
            in_proj_b: linear(h, heads, device),
            in_proj_a: linear(h, heads, device),
            conv1d: DepthwiseKernel {
                weight: Param::from_tensor(Tensor::zeros(
                    [conv, 1, config.linear_conv_kernel_dim],
                    device,
                )),
            },
            A_log: zeros(),
            dt_bias: zeros(),
            norm: RmsNorm {
                weight: Param::from_tensor(Tensor::ones([config.linear_value_head_dim], device)),
                eps: config.rms_norm_eps,
            },
            out_proj: linear(value, h, device),
            config: config.clone(),
        }
    }

    /// Project `[1, len, hidden]` and convolve: everything the recurrence
    /// reads.
    pub fn delta_inputs(&self, x: Tensor<3>) -> DeltaInputs {
        let [_, len, _] = x.dims();
        let qkv = self.convolve(&host(self.in_proj_qkv.forward(x.clone())));
        let mut beta = host(self.in_proj_b.forward(x.clone()));
        for b in &mut beta {
            *b = 1.0 / (1.0 + (-*b).exp());
        }
        let rate: Vec<f32> = host(self.A_log.val()).iter().map(|a| a.exp()).collect();
        let offset = host(self.dt_bias.val());
        let mut log_decay = host(self.in_proj_a.forward(x));
        for row in log_decay.chunks_mut(rate.len()) {
            for ((a, rate), offset) in row.iter_mut().zip(&rate).zip(&offset) {
                *a = -rate * softplus(*a + offset);
            }
        }
        DeltaInputs {
            len,
            qkv,
            beta,
            log_decay,
        }
    }

    /// `silu` of the causal depthwise convolution of `[len, channels]`:
    /// token `t` sees tokens `t + 1 - kernel ..= t`, with zeros before the
    /// first.
    fn convolve(&self, x: &[f32]) -> Vec<f32> {
        let channels = self.config.conv_dim();
        let taps = self.config.linear_conv_kernel_dim;
        let kernel = host(self.conv1d.weight.val());
        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(channels)
            .enumerate()
            .for_each(|(t, out)| {
                for tap in (taps - 1).saturating_sub(t)..taps {
                    let source = t + tap + 1 - taps;
                    let seen = &x[source * channels..][..channels];
                    for (c, (out, seen)) in out.iter_mut().zip(seen).enumerate() {
                        *out += kernel[c * taps + tap] * seen;
                    }
                }
                for v in out {
                    *v /= 1.0 + (-*v).exp();
                }
            });
        out
    }

    /// The gated delta rule over the whole sequence, `[len, value_dim]`.
    /// Equal to both `torch_recurrent_gated_delta_rule` and
    /// `torch_chunk_gated_delta_rule` up to rounding.
    pub fn delta_rule(&self, inputs: &DeltaInputs) -> Vec<f32> {
        let heads = self.config.linear_num_value_heads;
        let width = self.config.linear_value_head_dim;
        let by_head: Vec<Vec<f32>> = (0..heads)
            .into_par_iter()
            .map(|head| self.delta_rule_head(inputs, head))
            .collect();
        let mut out = vec![0.0f32; inputs.len * heads * width];
        for (t, row) in out.chunks_mut(heads * width).enumerate() {
            for (to, from) in row.chunks_mut(width).zip(&by_head) {
                to.copy_from_slice(&from[t * width..][..width]);
            }
        }
        out
    }

    /// One value head's recurrence, `[len, value_head_dim]`.
    fn delta_rule_head(&self, inputs: &DeltaInputs, head: usize) -> Vec<f32> {
        let config = &self.config;
        let heads = config.linear_num_value_heads;
        let (key_width, width) = (config.linear_key_head_dim, config.linear_value_head_dim);
        let key_dim = config.key_dim();
        let key_head = head / (heads / config.linear_num_key_heads);
        let q_scale = (key_width as f32).powf(-0.5);

        // `state[i * width + j]`: key dimension i, value dimension j.
        let mut state = vec![0.0f32; key_width * width];
        let (mut q, mut k) = (vec![0.0f32; key_width], vec![0.0f32; key_width]);
        let mut delta = vec![0.0f32; width];
        let mut out = vec![0.0f32; inputs.len * width];
        for (t, (qkv, out)) in inputs
            .qkv
            .chunks(config.conv_dim())
            .zip(out.chunks_mut(width))
            .enumerate()
        {
            l2_normalize(&qkv[key_head * key_width..][..key_width], q_scale, &mut q);
            l2_normalize(
                &qkv[key_dim + key_head * key_width..][..key_width],
                1.0,
                &mut k,
            );
            let v = &qkv[2 * key_dim + head * width..][..width];
            let beta = inputs.beta[t * heads + head];
            let decay = inputs.log_decay[t * heads + head].exp();

            // Decay the state and read what it holds under this key.
            delta.fill(0.0);
            for (row, &k) in state.chunks_mut(width).zip(&k) {
                for (s, held) in row.iter_mut().zip(&mut delta) {
                    *s *= decay;
                    *held += *s * k;
                }
            }
            for (delta, v) in delta.iter_mut().zip(v) {
                *delta = (v - *delta) * beta;
            }
            // Write the correction and read the updated state under the query.
            for ((row, &k), &q) in state.chunks_mut(width).zip(&k).zip(&q) {
                for ((s, delta), out) in row.iter_mut().zip(&delta).zip(&mut *out) {
                    *s += k * delta;
                    *out += *s * q;
                }
            }
        }
        out
    }

    /// Norm each value head of the delta rule's output.
    pub fn normalize(&self, values: Vec<f32>, device: &Device) -> Tensor<3> {
        let heads = self.config.linear_num_value_heads;
        let width = self.config.linear_value_head_dim;
        let len = values.len() / (heads * width);
        self.norm.forward(Tensor::<3>::from_data(
            TensorData::new(values, [len, heads, width]),
            device,
        ))
    }

    /// Mix `[1, len, hidden]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, len, _] = x.dims();
        let values = self.delta_rule(&self.delta_inputs(x.clone()));
        let gate = silu(self.in_proj_z.forward(x.clone()));
        let values = self
            .normalize(values, &x.device())
            .reshape([1, len, self.config.value_dim()]);
        self.out_proj.forward(values * gate)
    }
}

/// `x · scale / sqrt(sum(x²) + eps)` into `out`.
fn l2_normalize(x: &[f32], scale: f32, out: &mut [f32]) {
    let sum: f32 = x.iter().map(|x| x * x).sum();
    let factor = scale / (sum + QK_NORM_EPS).sqrt();
    for (out, x) in out.iter_mut().zip(x) {
        *out = x * factor;
    }
}

/// `ln(1 + exp(x))`, linear above 20 as in torch.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// A tensor's values in row-major order.
fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("the data was just converted to f32")
}

/// A projection without bias.
fn linear(d_in: usize, d_out: usize, device: &Device) -> Linear {
    LinearConfig::new(d_in, d_out).with_bias(false).init(device)
}

/// The additive causal mask `[1, 1, len, len]`. It takes 67 MB at 4096 tokens,
/// so it lives only as long as the attention that reads it.
fn causal_mask(len: usize, device: &Device) -> Tensor<4> {
    let mut mask = vec![0.0f32; len * len];
    for (row, values) in mask.chunks_mut(len.max(1)).enumerate() {
        values[row + 1..].fill(MASK_NEG);
    }
    Tensor::from_data(TensorData::new(mask, [1, 1, len, len]), device)
}

/// The softmax token mixer with an output gate (`Qwen3_5Attention`) — see
/// the [module docs](self).
#[derive(Module, Debug)]
pub struct GatedAttention {
    /// `hidden → ` per head, the query and then the gate.
    pub q_proj: Linear,
    /// `hidden → ` the keys of every KV head.
    pub k_proj: Linear,
    /// `hidden → ` the values of every KV head.
    pub v_proj: Linear,
    /// `heads → hidden`.
    pub o_proj: Linear,
    /// Per-head query norm, before RoPE.
    pub q_norm: ZeroCentredRmsNorm,
    /// Per-head key norm, before RoPE.
    pub k_norm: ZeroCentredRmsNorm,
    /// The architecture.
    #[module(skip)]
    config: Qwen35Config,
}

impl GatedAttention {
    fn init(config: &Qwen35Config, device: &Device) -> Self {
        assert!(
            config
                .num_attention_heads
                .is_multiple_of(config.num_key_value_heads),
            "every KV head must serve the same number of query heads"
        );
        assert!(
            config.rotary_dim().is_multiple_of(2) && config.rotary_dim() <= config.head_dim,
            "RoPE rotates pairs of dimensions within a head"
        );
        let h = config.hidden_size;
        let heads = config.num_attention_heads * config.head_dim;
        let kv = config.num_key_value_heads * config.head_dim;
        let norm = || ZeroCentredRmsNorm::init(config.head_dim, config.rms_norm_eps, device);
        Self {
            q_proj: linear(h, 2 * heads, device),
            k_proj: linear(h, kv, device),
            v_proj: linear(h, kv, device),
            o_proj: linear(heads, h, device),
            q_norm: norm(),
            k_norm: norm(),
            config: config.clone(),
        }
    }

    /// The normed queries and the gate logits of `[1, len, hidden]`, each
    /// `[1, len, heads, head_dim]`.
    pub fn queries_and_gate(&self, x: Tensor<3>) -> (Tensor<4>, Tensor<4>) {
        let [_, len, _] = x.dims();
        let (heads, width) = (self.config.num_attention_heads, self.config.head_dim);
        let both = self.q_proj.forward(x).reshape([1, len, heads, 2 * width]);
        let gate = both.clone().narrow(3, width, width);
        (self.q_norm.forward(both.narrow(3, 0, width)), gate)
    }

    /// The normed keys of `[1, len, hidden]`, `[1, len, kv_heads, head_dim]`.
    pub fn keys(&self, x: Tensor<3>) -> Tensor<4> {
        let [_, len, _] = x.dims();
        let (kv, width) = (self.config.num_key_value_heads, self.config.head_dim);
        self.k_norm
            .forward(self.k_proj.forward(x).reshape([1, len, kv, width]))
    }

    /// Mix `[1, len, hidden]`.
    pub fn forward(&self, x: Tensor<3>, tables: &SequenceTables) -> Tensor<3> {
        let [_, len, _] = x.dims();
        let device = x.device();
        let (heads, kv) = (
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
        );
        let width = self.config.head_dim;

        let (q, gate) = self.queries_and_gate(x.clone());
        let q = tables.rotate(q.swap_dims(1, 2));
        let k = tables.rotate(self.keys(x.clone()).swap_dims(1, 2));
        let v = self
            .v_proj
            .forward(x)
            .reshape([1, len, kv, width])
            .swap_dims(1, 2);

        // Query head h reads KV head h / groups.
        let groups = heads / kv;
        let per_query = |t: Tensor<4>| {
            t.reshape([1, kv, 1, len, width])
                .expand([1, kv, groups, len, width])
                .reshape([1, heads, len, width])
        };
        let scores = q
            .matmul(per_query(k).swap_dims(2, 3))
            .mul_scalar((width as f64).powf(-0.5))
            + causal_mask(len, &device);
        let mixed = softmax(scores, 3).matmul(per_query(v)).swap_dims(1, 2);
        let gated = mixed * sigmoid(gate);
        self.o_proj.forward(gated.reshape([1, len, heads * width]))
    }
}

/// The SwiGLU feed-forward (`Qwen3_5MLP`): `down(silu(gate(x)) · up(x))`.
#[derive(Module, Debug)]
pub struct Mlp {
    /// `hidden → intermediate`, through `silu`.
    pub gate_proj: Linear,
    /// `hidden → intermediate`.
    pub up_proj: Linear,
    /// `intermediate → hidden`.
    pub down_proj: Linear,
}

impl Mlp {
    /// Apply the feed-forward.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gate = silu(self.gate_proj.forward(x.clone()));
        self.down_proj.forward(gate * self.up_proj.forward(x))
    }
}

/// One decoder layer (`Qwen3_5DecoderLayer`): `x + mixer(norm(x))`, then
/// `x + mlp(norm(x))`. Exactly one of the two mixers is present.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    /// Norm before the mixer.
    pub input_layernorm: ZeroCentredRmsNorm,
    /// The mixer of a [`LayerKind::Linear`] layer.
    pub linear_attn: Option<GatedDeltaNet>,
    /// The mixer of a [`LayerKind::Full`] layer.
    pub self_attn: Option<GatedAttention>,
    /// Norm before the feed-forward.
    pub post_attention_layernorm: ZeroCentredRmsNorm,
    /// The feed-forward.
    pub mlp: Mlp,
}

impl DecoderLayer {
    /// A layer with placeholder weights, to be overwritten by a load.
    pub fn init(config: &Qwen35Config, kind: LayerKind, device: &Device) -> Self {
        let (h, inner) = (config.hidden_size, config.intermediate_size);
        let norm = || ZeroCentredRmsNorm::init(h, config.rms_norm_eps, device);
        Self {
            input_layernorm: norm(),
            linear_attn: (kind == LayerKind::Linear).then(|| GatedDeltaNet::init(config, device)),
            self_attn: (kind == LayerKind::Full).then(|| GatedAttention::init(config, device)),
            post_attention_layernorm: norm(),
            mlp: Mlp {
                gate_proj: linear(h, inner, device),
                up_proj: linear(h, inner, device),
                down_proj: linear(inner, h, device),
            },
        }
    }

    /// Run one unpadded sequence, `[1, len, hidden]`.
    pub fn forward(&self, x: Tensor<3>, tables: &SequenceTables) -> Tensor<3> {
        let normed = self.input_layernorm.forward(x.clone());
        let mixed = match (&self.linear_attn, &self.self_attn) {
            (Some(mixer), None) => mixer.forward(normed),
            (None, Some(mixer)) => mixer.forward(normed, tables),
            _ => unreachable!("init gives a layer exactly one mixer"),
        };
        let x = x + mixed;
        let fed = self
            .mlp
            .forward(self.post_attention_layernorm.forward(x.clone()));
        x + fed
    }
}

/// The whole text trunk resident in memory. The parameter names are the
/// checkpoint's below `language_model.`.
///
/// The 9B trunk is 31.7 GB in f32; [`crate::moss_cond::StreamedTrunk`]
/// computes the same output with one layer resident.
#[derive(Module, Debug)]
pub struct Qwen35Trunk {
    /// Token embedding, `[vocab, hidden]`.
    pub embed_tokens: Embedding,
    /// The decoder layers.
    pub layers: Vec<DecoderLayer>,
    /// The final norm, applied to `last_hidden_state`.
    pub norm: ZeroCentredRmsNorm,
    /// The architecture.
    #[module(skip)]
    pub config: Qwen35Config,
}

impl Qwen35Trunk {
    /// A trunk with placeholder weights, to be overwritten by a load.
    pub fn init(config: Qwen35Config, device: &Device) -> Self {
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device),
            layers: (0..config.num_hidden_layers)
                .map(|i| DecoderLayer::init(&config, config.layer_kind(i), device))
                .collect(),
            norm: ZeroCentredRmsNorm::init(config.hidden_size, config.rms_norm_eps, device),
            config,
        }
    }

    /// `last_hidden_state` of one unpadded sequence: `[1, len]` token ids to
    /// `[1, len, hidden]`, after the final norm.
    pub fn forward(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [batch, len] = ids.dims();
        assert_eq!(batch, 1, "one unpadded sequence per forward");
        let tables = SequenceTables::new(len, &self.config, &ids.device());
        let embedded = self.embed_tokens.forward(ids);
        let last = self
            .layers
            .iter()
            .fold(embedded, |x, layer| layer.forward(x, &tables));
        self.norm.forward(last)
    }
}

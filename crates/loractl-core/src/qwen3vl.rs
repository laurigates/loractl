//! The Qwen3-VL text-conditioning encoder — Krea 2's caption encoder (M10, #21).
//!
//! Krea 2 does not condition on FLUX's T5+CLIP stack; its conditioner
//! (`krea-ai/krea-2`'s `encoder.py`) is a **frozen Qwen3-VL** multimodal LLM
//! run **text-only**: tokenize a templated caption, forward the decoder trunk,
//! and hand the MMDiT a **stack of 12 intermediate hidden states**
//! (`select_layers = 2, 5, 8, …, 35`) sliced past the template prefix (34
//! tokens under the real tokenizer, but *measured* from the loaded one —
//! #163). There is *no* fusion stage in the encoder — the MMDiT itself
//! consumes the 12-layer stack (its config has `txtlayers = 12`,
//! `txtdim = 2560`).
//!
//! ## What the source pins down (all verified against
//! `transformers/models/qwen3_vl/modeling_qwen3_vl.py` and the checkpoint)
//!
//! - **Text-only M-RoPE collapses to plain RoPE.** With 2-D (text-only)
//!   position ids, all three M-RoPE streams share identical positions, so the
//!   interleaved section overwrites are no-ops: the rotation is standard
//!   **half-split** RoPE (`emb = cat(freqs, freqs)` + `rotate_half`) at
//!   `rope_theta = 5e6`. This is HF's convention, *not* burn's interleaved
//!   `RotaryEncoding` — hence the hand-rolled [`rope_tables`]/[`rotate_half`].
//! - **QK-Norm**: per-head RMSNorm over `head_dim`, applied to the projected
//!   q/k **before** the head transpose and **before** RoPE.
//! - **GQA**: 32 query heads over 8 KV heads (4B config); KV heads repeat in
//!   HF's `repeat_kv` grouping order (query head `h` reads KV head
//!   `h / groups`).
//! - **Pre-norm residuals**, SwiGLU MLP (`down(silu(gate(x)) * up(x))`),
//!   RMSNorm with `weight`-named parameters (T5-style), no biases anywhere.
//! - **`hidden_states[i]` is the output of decoder layer `i` (1-based;
//!   `[0]` is the embedding)**, so the largest selected layer (35) needs only
//!   decoder layers `0..35` — the 36th layer and the final `norm` are dead
//!   for conditioning and are neither built nor loaded.
//!
//! ## Weight loading
//!
//! The module tree mirrors Krea-2-Raw's shipped `text_encoder/` checkpoint (a
//! bare `Qwen3VLModel`: keys `language_model.*` + `visual.*`). ComfyUI's files
//! name the same tensors differently; [`Qwen3VlEncoder::key_remap`] maps those
//! names back. The vision tower is never used for conditioning, so loading
//! applies a
//! `^language_model\.` filter that **drops every `visual.*` tensor**, and the
//! projections are genuine PyTorch `nn.Linear`s (`[out, in]`), so — unlike
//! GPT-2's `Conv1D`s and the M9 VAE's convs — this load *does* attach
//! burn-store's `PyTorchToBurnAdapter` transpose. The custom [`RmsNorm`]
//! holds its parameter as `weight`, matching the checkpoint.
//!
//! Like the rest of `loractl-core`, this module emits no output and imports
//! no CLI. Parity: `tests/qwen3vl_parity.rs` (tiny fixture, offline,
//! including a right-padded row that pins key-padding masking) and
//! `tests/qwen3vl_real.rs` (opt-in, the real Krea-2-Raw text encoder).

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::Device;
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Int, Tensor, TensorData};

/// Additive-mask sentinel: large-negative but far from `f32::MIN`, so the
/// causal and padding masks can sum without overflowing to `-inf`.
const MASK_NEG: f32 = -1.0e30;

/// Static architecture of a Qwen3-VL *text* trunk used as a conditioner.
///
/// Field names follow the HF `text_config`. Held on [`Qwen3VlEncoder`] as a
/// non-parameter (`#[module(skip)]`) field.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlConfig {
    /// Hidden width (`hidden_size`): 2560 for the 4B model.
    pub hidden_size: usize,
    /// Query-head count (`num_attention_heads`).
    pub num_heads: usize,
    /// KV-head count (`num_key_value_heads`); GQA groups = heads / kv_heads.
    pub num_kv_heads: usize,
    /// Per-head width (`head_dim` — explicit in the config, NOT
    /// `hidden_size / num_heads`, which differs for the 4B model).
    pub head_dim: usize,
    /// SwiGLU inner width (`intermediate_size`).
    pub intermediate_size: usize,
    /// Vocabulary size (rows of `embed_tokens`).
    pub vocab_size: usize,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f64,
    /// RoPE base (`rope_theta`).
    pub rope_theta: f64,
    /// Which `hidden_states` indices feed the conditioning stack, 1-based
    /// (index `i` = output of decoder layer `i`; `0` would be the embedding).
    /// Sorted ascending. The trunk builds `max(select_layers)` layers — later
    /// checkpoint layers are dead for conditioning and never loaded.
    pub select_layers: Vec<usize>,
}

impl Qwen3VlConfig {
    /// The tiny fixture config. Must match `reference/qwen3vl_reference.py`'s
    /// `TINY_TEXT` + `TINY_SELECT_LAYERS` exactly. Deliberately
    /// non-degenerate, like the real 4B config: `head_dim ≠ hidden / heads`,
    /// `heads ≠ kv_heads ≠ GQA groups`, and `heads · head_dim ≠ hidden`
    /// (non-square projections), so conflating any of them fails the
    /// always-run parity test rather than only the opt-in real one.
    pub fn tiny() -> Self {
        Self {
            hidden_size: 32,
            num_heads: 6,
            num_kv_heads: 2,
            head_dim: 6,
            intermediate_size: 64,
            vocab_size: 93,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_layers: vec![1, 3],
        }
    }

    /// The real conditioner: Qwen3-VL-4B's text trunk with Krea 2's 12
    /// aggregation layers (`krea-ai/krea-2` `encoder.py`).
    pub fn krea2_4b() -> Self {
        Self {
            hidden_size: 2560,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 9728,
            vocab_size: 151_936,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_layers: vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
        }
    }

    /// MiniMax H3's conditioner (#204): Qwen3-VL-32B's text trunk, tapped once
    /// at `hidden_states[50]`. Fields are `text_config` of the checkpoint's
    /// `config.json`; the tap is diffusers' `text_encoder_layer`. The
    /// checkpoint has 64 decoder layers, of which the tap needs the first 50.
    /// Used by [`crate::h3_cond`].
    pub fn h3_32b() -> Self {
        Self {
            hidden_size: 5120,
            num_heads: 64,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 25_600,
            vocab_size: 151_936,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_layers: vec![50],
        }
    }

    /// The tiny H3 fixture config: [`tiny`](Self::tiny) with the vocabulary of
    /// the fixture's tokenizer and one tap, at layer 3 of the fixture's 4.
    /// Must match `reference/h3_cond_reference.py`.
    pub fn tiny_h3() -> Self {
        Self {
            vocab_size: 310,
            select_layers: vec![3],
            ..Self::tiny()
        }
    }

    /// Decoder layers the trunk must build/load: `max(select_layers)`.
    pub fn num_layers(&self) -> usize {
        *self
            .select_layers
            .last()
            .expect("select_layers is non-empty")
    }

    /// The tensors of one decoder layer as a checkpoint stores them: each
    /// name relative to the layer (`self_attn.q_proj.weight`) with its shape,
    /// projections in PyTorch's `[out, in]` order.
    pub fn layer_tensors(&self) -> Vec<(&'static str, Vec<usize>)> {
        let (h, hd, mlp) = (self.hidden_size, self.head_dim, self.intermediate_size);
        let (q, kv) = (self.num_heads * hd, self.num_kv_heads * hd);
        vec![
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![q, h]),
            ("self_attn.k_proj.weight", vec![kv, h]),
            ("self_attn.v_proj.weight", vec![kv, h]),
            ("self_attn.o_proj.weight", vec![h, q]),
            ("self_attn.q_norm.weight", vec![hd]),
            ("self_attn.k_norm.weight", vec![hd]),
            ("mlp.gate_proj.weight", vec![mlp, h]),
            ("mlp.up_proj.weight", vec![mlp, h]),
            ("mlp.down_proj.weight", vec![h, mlp]),
        ]
    }

    /// Parameters in one decoder layer.
    pub fn layer_param_count(&self) -> u64 {
        self.layer_tensors()
            .iter()
            .map(|(_, shape)| shape.iter().map(|&d| d as u64).product::<u64>())
            .sum()
    }

    /// Parameters the trunk loads: the embedding table and
    /// [`num_layers`](Self::num_layers) decoder layers.
    pub fn text_param_count(&self) -> u64 {
        self.vocab_size as u64 * self.hidden_size as u64
            + self.num_layers() as u64 * self.layer_param_count()
    }
}

/// T5-style RMSNorm (`Qwen3VLTextRMSNorm`): `x / sqrt(mean(x²) + eps) * weight`.
/// The parameter is named `weight`, matching the checkpoint key with no
/// rename (and, being a custom container, the PyTorch adapter leaves it
/// untouched).
#[derive(Module, Debug)]
pub struct RmsNorm {
    /// Per-channel gain over the last dimension.
    pub weight: Param<Tensor<1>>,
    /// Variance epsilon.
    #[module(skip)]
    pub eps: f64,
}

impl RmsNorm {
    fn init(dim: usize, eps: f64, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([dim], device)),
            eps,
        }
    }

    /// Normalize the last dimension of a rank-`D` tensor.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let variance = x.clone().powi_scalar(2).mean_dim(D - 1);
        let x = x / (variance + self.eps).sqrt();
        x * self.weight.val().unsqueeze::<D>()
    }
}

/// One attention block (`Qwen3VLTextAttention`): GQA projections with
/// per-head q/k RMSNorm and half-split RoPE.
#[derive(Module, Debug)]
pub struct SelfAttention {
    /// Query projection `hidden → heads · head_dim` (no bias).
    pub q_proj: Linear,
    /// Key projection `hidden → kv_heads · head_dim`.
    pub k_proj: Linear,
    /// Value projection `hidden → kv_heads · head_dim`.
    pub v_proj: Linear,
    /// Output projection `heads · head_dim → hidden`.
    pub o_proj: Linear,
    /// Per-head query norm (over `head_dim`), applied before RoPE.
    pub q_norm: RmsNorm,
    /// Per-head key norm (over `head_dim`), applied before RoPE.
    pub k_norm: RmsNorm,
}

impl SelfAttention {
    fn init(config: &Qwen3VlConfig, device: &Device) -> Self {
        let lin = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out).with_bias(false).init(device)
        };
        let (h, hd) = (config.hidden_size, config.head_dim);
        Self {
            q_proj: lin(h, config.num_heads * hd),
            k_proj: lin(h, config.num_kv_heads * hd),
            v_proj: lin(h, config.num_kv_heads * hd),
            o_proj: lin(config.num_heads * hd, h),
            q_norm: RmsNorm::init(hd, config.rms_norm_eps, device),
            k_norm: RmsNorm::init(hd, config.rms_norm_eps, device),
        }
    }

    /// `x` is `[b, s, hidden]`; `rope` the `(cos, sin)` tables `[s, head_dim]`;
    /// `mask` the additive attention mask `[b, 1, s, s]`.
    fn forward(
        &self,
        x: Tensor<3>,
        rope: &(Tensor<2>, Tensor<2>),
        mask: Tensor<4>,
        config: &Qwen3VlConfig,
    ) -> Tensor<3> {
        let [b, s, _] = x.dims();
        let (heads, kv, hd) = (config.num_heads, config.num_kv_heads, config.head_dim);

        // Project, norm per head (before the transpose and before RoPE —
        // exactly the reference's order), then split heads.
        let split = |t: Tensor<3>, n: usize| t.reshape([b, s, n, hd]).swap_dims(1, 2);
        let q = split(
            self.q_norm
                .forward(self.q_proj.forward(x.clone()).reshape([b, s, heads, hd]))
                .reshape([b, s, heads * hd]),
            heads,
        );
        let k = split(
            self.k_norm
                .forward(self.k_proj.forward(x.clone()).reshape([b, s, kv, hd]))
                .reshape([b, s, kv * hd]),
            kv,
        );
        let v = split(self.v_proj.forward(x), kv);

        // Half-split RoPE on q/k.
        let q = apply_rope(q, rope);
        let k = apply_rope(k, rope);

        // GQA: repeat each KV head over its query group (HF `repeat_kv`
        // order: query head h reads KV head h / groups).
        let groups = heads / kv;
        let expand_kv = |t: Tensor<4>| {
            t.reshape([b, kv, 1, s, hd])
                .expand([b, kv, groups, s, hd])
                .reshape([b, heads, s, hd])
        };
        let k = expand_kv(k);
        let v = expand_kv(v);

        // Scaled dot-product with the combined (causal + padding) mask.
        let scale = (hd as f64).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale) + mask;
        let ctx = softmax(scores, 3).matmul(v); // [b, heads, s, hd]

        let merged = ctx.swap_dims(1, 2).reshape([b, s, heads * hd]);
        self.o_proj.forward(merged)
    }
}

/// The SwiGLU feed-forward (`Qwen3VLTextMLP`): `down(silu(gate(x)) * up(x))`.
#[derive(Module, Debug)]
pub struct Mlp {
    /// Gate projection `hidden → intermediate`.
    pub gate_proj: Linear,
    /// Up projection `hidden → intermediate`.
    pub up_proj: Linear,
    /// Down projection `intermediate → hidden`.
    pub down_proj: Linear,
}

impl Mlp {
    fn init(config: &Qwen3VlConfig, device: &Device) -> Self {
        let lin = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out).with_bias(false).init(device)
        };
        Self {
            gate_proj: lin(config.hidden_size, config.intermediate_size),
            up_proj: lin(config.hidden_size, config.intermediate_size),
            down_proj: lin(config.intermediate_size, config.hidden_size),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gated = silu(self.gate_proj.forward(x.clone())) * self.up_proj.forward(x);
        self.down_proj.forward(gated)
    }
}

/// One pre-norm decoder layer (`Qwen3VLTextDecoderLayer`):
/// `x + attn(ln1(x))` then `x + mlp(ln2(x))`.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    /// Pre-attention RMSNorm.
    pub input_layernorm: RmsNorm,
    /// The GQA attention block.
    pub self_attn: SelfAttention,
    /// Pre-MLP RMSNorm.
    pub post_attention_layernorm: RmsNorm,
    /// The SwiGLU feed-forward.
    pub mlp: Mlp,
}

impl DecoderLayer {
    pub(crate) fn init(config: &Qwen3VlConfig, device: &Device) -> Self {
        Self {
            input_layernorm: RmsNorm::init(config.hidden_size, config.rms_norm_eps, device),
            self_attn: SelfAttention::init(config, device),
            post_attention_layernorm: RmsNorm::init(
                config.hidden_size,
                config.rms_norm_eps,
                device,
            ),
            mlp: Mlp::init(config, device),
        }
    }

    pub(crate) fn forward(
        &self,
        x: Tensor<3>,
        rope: &(Tensor<2>, Tensor<2>),
        mask: Tensor<4>,
        config: &Qwen3VlConfig,
    ) -> Tensor<3> {
        let attn =
            self.self_attn
                .forward(self.input_layernorm.forward(x.clone()), rope, mask, config);
        let x = x + attn;
        let mlp = self
            .mlp
            .forward(self.post_attention_layernorm.forward(x.clone()));
        x + mlp
    }
}

/// The text trunk, keyed `language_model.*` like the checkpoint. Only the
/// first `max(select_layers)` decoder layers exist — later layers and the
/// final norm are dead for conditioning (see the module docs).
#[derive(Module, Debug)]
pub struct LanguageModel {
    /// Token embedding `[vocab, hidden]` (loads verbatim — no transpose).
    pub embed_tokens: Embedding,
    /// Decoder layers `0 .. max(select_layers)`.
    pub layers: Vec<DecoderLayer>,
}

/// Intermediate activations captured by
/// [`forward_trace`](Qwen3VlEncoder::forward_trace), for parity localization.
pub struct Qwen3VlTrace {
    /// The embedding output (`hidden_states[0]`).
    pub after_embed: Tensor<3>,
    /// `hidden_states[select_layers[0]]` — the first selected state.
    pub first_select: Tensor<3>,
    /// `hidden_states[select_layers[last]]` — the last selected state.
    pub last_select: Tensor<3>,
    /// The conditioning stack `[b, s - prefix, n_select, hidden]`.
    pub conditioning: Tensor<4>,
}

/// A hand-built Qwen3-VL **text-only** encoder that loads the real
/// `text_encoder` checkpoint and produces Krea 2's conditioning stack.
///
/// Build with [`Qwen3VlEncoder::init`], populate with `burn_store`'s
/// `ModuleSnapshot::load_from` using [`load_filter`](Self::load_filter) and
/// the `PyTorchToBurnAdapter`, then call
/// [`forward_conditioning`](Self::forward_conditioning).
#[derive(Module, Debug)]
pub struct Qwen3VlEncoder {
    /// The text trunk (`language_model.*`).
    pub language_model: LanguageModel,
    /// The architecture — drives the forward, not a loadable parameter.
    #[module(skip)]
    pub config: Qwen3VlConfig,
}

impl Qwen3VlEncoder {
    /// Build an encoder with placeholder weights of the right shapes, ready
    /// to be overwritten by `load_from`.
    pub fn init(config: Qwen3VlConfig, device: &Device) -> Self {
        assert!(
            config.select_layers.windows(2).all(|w| w[0] < w[1]),
            "select_layers must be strictly ascending"
        );
        assert!(
            *config.select_layers.first().expect("non-empty") >= 1,
            "select_layers are 1-based (0 is the embedding)"
        );
        let language_model = LanguageModel {
            embed_tokens: EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device),
            layers: (0..config.num_layers())
                .map(|_| DecoderLayer::init(&config, device))
                .collect(),
        };
        Self {
            language_model,
            config,
        }
    }

    /// The regex → replacement rename pairs for the key layouts the encoder is
    /// published in, applied in order:
    ///
    /// - `language_model.*` + `visual.*` (Krea-2-Raw's `text_encoder/`): no change;
    /// - `model.language_model.*` + `model.visual.*` (ComfyUI's bf16 file);
    /// - `model.*` + `visual.*` (ComfyUI's fp8 repacks).
    pub fn key_remap() -> [(&'static str, &'static str); 3] {
        [
            (r"^model\.language_model\.", "language_model."),
            (r"^model\.visual\.", "visual."),
            (r"^model\.", "language_model."),
        ]
    }

    /// The load-time key filter: keep only the text trunk. Drops every
    /// `visual.*` tensor (the vision tower is never used text-only) — and the
    /// checkpoint's post-`max(select_layers)` decoder layers plus its final
    /// `norm` simply have no matching parameters (they land in `unused`).
    pub fn load_filter() -> &'static str {
        r"^language_model\."
    }

    /// Forward the trunk on token ids `[b, s]` with a 0/1 attention mask
    /// `[b, s]`, collecting the selected hidden states into the conditioning
    /// stack `[b, s - prefix_idx, n_select, hidden]` (the reference slices
    /// the templated prompt's first `prefix_idx` positions off).
    pub fn forward_conditioning(
        &self,
        ids: Tensor<2, Int>,
        attention_mask: Tensor<2, Int>,
        prefix_idx: usize,
    ) -> Tensor<4> {
        self.forward_trace(ids, attention_mask, prefix_idx)
            .conditioning
    }

    /// [`forward_conditioning`](Self::forward_conditioning) with localizing
    /// intermediates for the parity harness.
    pub fn forward_trace(
        &self,
        ids: Tensor<2, Int>,
        attention_mask: Tensor<2, Int>,
        prefix_idx: usize,
    ) -> Qwen3VlTrace {
        let [_, s] = ids.dims();
        let device = ids.device();

        // Combined additive mask: causal + key-padding, [b, 1, s, s].
        let mask = attention_masks(attention_mask, &device);

        // Position ids are a plain arange (text-only M-RoPE collapse).
        let rope = rope_tables(s, self.config.head_dim, self.config.rope_theta, &device);
        self.trace_with(ids, &rope, mask, prefix_idx)
    }

    /// Forward one sequence whose padding has been left out: `ids` is
    /// `[b, n]`, live tokens only, and `positions[i]` is the index token `i`
    /// had in the padded row. Returns the conditioning stack
    /// `[b, n - prefix_idx, n_select, hidden]`, equal up to float rounding to
    /// the live positions of [`forward_conditioning`](Self::forward_conditioning)
    /// on the padded row: there every padded key is masked out for every
    /// query, so padding reaches live tokens only through their positions.
    pub fn forward_live(
        &self,
        ids: Tensor<2, Int>,
        positions: &[usize],
        prefix_idx: usize,
    ) -> Tensor<4> {
        let [_, n] = ids.dims();
        assert_eq!(positions.len(), n, "one position per live token");
        let device = ids.device();
        let rope = rope_tables_at(
            positions,
            self.config.head_dim,
            self.config.rope_theta,
            &device,
        );
        self.trace_with(ids, &rope, causal_mask(n, &device), prefix_idx)
            .conditioning
    }

    /// The layer loop, given prepared RoPE tables and an additive mask that
    /// broadcasts to `[b, 1, s, s]`.
    fn trace_with(
        &self,
        ids: Tensor<2, Int>,
        rope: &(Tensor<2>, Tensor<2>),
        mask: Tensor<4>,
        prefix_idx: usize,
    ) -> Qwen3VlTrace {
        let [b, s] = ids.dims();
        let config = &self.config;

        let mut h = self.language_model.embed_tokens.forward(ids);
        let after_embed = h.clone();

        let mut selected: Vec<Tensor<3>> = Vec::with_capacity(config.select_layers.len());
        for (i, layer) in self.language_model.layers.iter().enumerate() {
            h = layer.forward(h, rope, mask.clone(), config);
            // hidden_states[i + 1] is this layer's output.
            if config.select_layers.contains(&(i + 1)) {
                selected.push(h.clone());
            }
        }

        let first_select = selected.first().expect("at least one select layer").clone();
        let last_select = selected.last().expect("at least one select layer").clone();

        // Stack on a new dim 2: [b, s, n_select, hidden], then slice off the
        // template prefix.
        let n = selected.len();
        let hidden = config.hidden_size;
        let stacked = Tensor::cat(
            selected
                .into_iter()
                .map(|t| t.reshape([b, s, 1, hidden]))
                .collect::<Vec<_>>(),
            2,
        );
        let conditioning = stacked.narrow(1, prefix_idx, s - prefix_idx);
        debug_assert_eq!(conditioning.dims()[2], n);

        Qwen3VlTrace {
            after_embed,
            first_select,
            last_select,
            conditioning,
        }
    }
}

/// Build the combined additive attention mask `[b, 1, s, s]`: large-negative
/// above the causal diagonal and at every key position whose `attention_mask`
/// is 0 (right-padding), `0.0` elsewhere. The two contributions use a finite
/// sentinel ([`MASK_NEG`]) so their sum cannot overflow to `-inf`.
fn attention_masks(attention_mask: Tensor<2, Int>, device: &Device) -> Tensor<4> {
    let [b, s] = attention_mask.dims();

    // Key-padding part [b, 1, 1, s]: (1 - mask) * MASK_NEG.
    let pad = attention_mask
        .float()
        .neg()
        .add_scalar(1.0)
        .mul_scalar(MASK_NEG)
        .reshape([b, 1, 1, s]);

    causal_mask(s, device) + pad
}

/// The additive causal mask `[1, 1, s, s]`: [`MASK_NEG`] above the diagonal.
pub(crate) fn causal_mask(s: usize, device: &Device) -> Tensor<4> {
    let mut causal = vec![0.0f32; s * s];
    for i in 0..s {
        for j in (i + 1)..s {
            causal[i * s + j] = MASK_NEG;
        }
    }
    Tensor::<2>::from_data(TensorData::new(causal, [s, s]), device).reshape([1, 1, s, s])
}

/// [`rope_tables_at`] for the plain positions `0..seq`.
pub(crate) fn rope_tables(
    seq: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let positions: Vec<usize> = (0..seq).collect();
    rope_tables_at(&positions, head_dim, theta, device)
}

/// Half-split RoPE tables for the given positions: `(cos, sin)` each
/// `[positions.len(), head_dim]`, with `emb = cat(freqs, freqs)` — HF's
/// convention (the reference's `apply_rotary_pos_emb`), *not* burn's
/// interleaved layout.
fn rope_tables_at(
    positions: &[usize],
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let seq = positions.len();
    let half = head_dim / 2;
    let mut freqs = Vec::with_capacity(seq * half);
    for &p in positions {
        for i in 0..half {
            let inv = theta.powf(-2.0 * i as f64 / head_dim as f64);
            freqs.push((p as f64 * inv) as f32);
        }
    }
    let f = Tensor::<2>::from_data(TensorData::new(freqs, [seq, half]), device);
    let emb = Tensor::cat(vec![f.clone(), f], 1); // [seq, head_dim]
    (emb.clone().cos(), emb.sin())
}

/// Apply half-split RoPE to `[b, heads, s, head_dim]`:
/// `x * cos + rotate_half(x) * sin`, `rotate_half(x) = cat(-x₂, x₁)`.
fn apply_rope(x: Tensor<4>, (cos, sin): &(Tensor<2>, Tensor<2>)) -> Tensor<4> {
    let [_, _, s, hd] = x.dims();
    let half = hd / 2;
    let cos = cos.clone().reshape([1, 1, s, hd]);
    let sin = sin.clone().reshape([1, 1, s, hd]);
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos + rotated * sin
}

/// Krea 2's caption-conditioning front door: the chat template, the
/// tokenizer, and the [`Qwen3VlEncoder`] composed into
/// "captions in → conditioning stack out" (`encoder.py`'s
/// `Qwen3VLConditioner`).
///
/// Not a burn `Module`: the tokenizer is runtime state, not checkpoint
/// state. The encoder inside is the loadable part.
pub struct Qwen3VlConditioner {
    /// The loaded text trunk.
    pub encoder: Qwen3VlEncoder,
    tokenizer: tokenizers::Tokenizer,
    max_length: usize,
    /// [`PROMPT_PREFIX`] measured through *this* tokenizer at construction
    /// (#163) — the index the conditioning slice starts at.
    prefix_len: usize,
    /// [`PROMPT_SUFFIX`]'s ids, encoded once at construction: they are
    /// concatenated after the padded body of every row.
    suffix_ids: Vec<i64>,
    /// [`PAD_TOKEN`]'s id in *this* tokenizer.
    pad_id: i64,
}

/// `encoder.py`'s prompt template, verbatim.
pub const PROMPT_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
/// The assistant-turn suffix appended (as separately-tokenized ids) *after*
/// the right-padded body — pad tokens sit between caption and suffix.
pub const PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
/// The pad token (Qwen vocabulary).
pub const PAD_TOKEN: &str = "<|endoftext|>";

/// [`PROMPT_PREFIX`]'s token length under the **real** Krea-2-Raw tokenizer,
/// as transcribed from `encoder.py`.
///
/// **Documentation only — not load-bearing.** Until #163 this was the
/// hardcoded slice offset in [`Qwen3VlConditioner::encode_captions`]; it is
/// now derived from the tokenizer that was actually loaded
/// ([`Qwen3VlConditioner::prefix_len`]), so a template or vocabulary change
/// can no longer silently misalign the conditioning. The constant survives as
/// the value the opt-in `tests/qwen3vl_real.rs` asserts the real tokenizer
/// still produces — the only place the claim can be *tested* rather than
/// assumed, since the real Qwen vocabulary is a multi-GB download.
pub const REAL_PROMPT_PREFIX_LEN: usize = 34;
/// [`PROMPT_SUFFIX`]'s token length under the **real** Krea-2-Raw tokenizer.
///
/// Same status as [`REAL_PROMPT_PREFIX_LEN`]: documentation, asserted by the
/// opt-in real test. `encoder.py` spends this number as the *suffix start
/// index* subtracted from the body's pad budget, never as a slice length;
/// deriving both from `suffix_ids.len()` is the claim that the two coincide,
/// which is exactly what makes the emitted length equal `max_length`.
pub const REAL_PROMPT_SUFFIX_LEN: usize = 5;

impl Qwen3VlConditioner {
    /// Wrap a loaded encoder with the tokenizer at `tokenizer_json`
    /// (a HF `tokenizer.json`, e.g. Krea-2-Raw's `tokenizer/tokenizer.json`).
    /// `max_length` is the caption budget (512 in `encoder.py`).
    pub fn new(
        encoder: Qwen3VlEncoder,
        tokenizer_json: &std::path::Path,
        max_length: usize,
    ) -> anyhow::Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json)
            .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
        // #163: measure the template through the tokenizer that was just
        // loaded instead of trusting the 34/5 transcribed from `encoder.py`.
        // The prefix length cancels out of the emitted length (`+prefix` in
        // the body budget, `-prefix` in the slice), so a wrong value used to
        // produce a right-shaped stack whose leading positions were still
        // template text — a failure no shape assertion could see. Measured on
        // the checked-in stub tokenizer, the transcribed pair was already
        // wrong (36/7, not 34/5), leaving two template tokens ahead of every
        // caption in the offline tiny-krea2 path.
        let prefix_len = tokenizer
            .encode(PROMPT_PREFIX, false)
            .map_err(|e| anyhow::anyhow!("tokenizing the template prefix: {e}"))?
            .get_ids()
            .len();
        let suffix_ids: Vec<i64> = tokenizer
            .encode(PROMPT_SUFFIX, false)
            .map_err(|e| anyhow::anyhow!("tokenizing the template suffix: {e}"))?
            .get_ids()
            .iter()
            .map(|&i| i as i64)
            .collect();
        // Resolved here rather than per-batch so an unusable tokenizer fails
        // at construction, where the path that named it is still in scope.
        let pad_id = tokenizer
            .token_to_id(PAD_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("tokenizer lacks the {PAD_TOKEN} pad token"))?
            as i64;
        // With the lengths derived, `body_len` below is no longer a
        // compile-time constant, so a tokenizer whose suffix outruns the
        // caption budget would underflow its usize subtraction.
        // `max_length >= suffix_len` is exactly `body_len >= prefix_len`:
        // the padded body still has room for the template it starts with.
        anyhow::ensure!(
            max_length >= suffix_ids.len(),
            "max_length {max_length} is below the {} template-suffix tokens this tokenizer emits",
            suffix_ids.len()
        );
        Ok(Self {
            encoder,
            tokenizer,
            max_length,
            prefix_len,
            suffix_ids,
            pad_id,
        })
    }

    /// [`PROMPT_PREFIX`]'s length in tokens of the **loaded** tokenizer — the
    /// index [`encode_captions`](Self::encode_captions) slices the
    /// conditioning at ([`REAL_PROMPT_PREFIX_LEN`] for the real Krea 2
    /// tokenizer).
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// [`PROMPT_SUFFIX`]'s length in tokens of the **loaded** tokenizer
    /// ([`REAL_PROMPT_SUFFIX_LEN`] for the real Krea 2 tokenizer).
    pub fn suffix_len(&self) -> usize {
        self.suffix_ids.len()
    }

    /// Tokenize captions through the template exactly like the reference:
    /// `prefix + caption` truncated/right-padded to
    /// [`max_length + prefix_len - suffix_len`](Self::prefix_len), then the
    /// suffix ids concatenated *after* the padding. Returns `(ids, mask)` as
    /// row-major `[b, s]` vectors.
    ///
    /// `s == max_length + prefix_len` by construction (#163), which is the
    /// whole point of deriving the two lengths: whatever the tokenizer does
    /// with the template, [`encode_captions`](Self::encode_captions)'s slice
    /// past the prefix is exactly `max_length` positions.
    pub fn tokenize(&self, captions: &[&str]) -> anyhow::Result<(Vec<i64>, Vec<i64>, [usize; 2])> {
        let suffix_ids = &self.suffix_ids;
        let pad_id = self.pad_id;
        let body_len = self.max_length + self.prefix_len - suffix_ids.len();

        let s = body_len + suffix_ids.len();
        let mut ids = Vec::with_capacity(captions.len() * s);
        let mut mask = Vec::with_capacity(captions.len() * s);
        for caption in captions {
            let text = format!("{PROMPT_PREFIX}{caption}");
            let enc = self
                .tokenizer
                .encode(text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("tokenizing caption: {e}"))?;
            let mut row: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
            row.truncate(body_len);
            let live = row.len();
            row.resize(body_len, pad_id);
            ids.extend_from_slice(&row);
            ids.extend_from_slice(suffix_ids);
            mask.extend(std::iter::repeat_n(1i64, live));
            mask.extend(std::iter::repeat_n(0i64, body_len - live));
            mask.extend(std::iter::repeat_n(1i64, suffix_ids.len()));
        }
        Ok((ids, mask, [captions.len(), s]))
    }

    /// Captions → the conditioning stack `[b, max_length, n_select, hidden]`
    /// plus the matching sliced 0/1 mask `[b, max_length]` the MMDiT
    /// consumes. The slice starts at [`prefix_len`](Self::prefix_len), so the
    /// first emitted position is the first *caption* token for any tokenizer
    /// (#163), and the emitted length is `max_length` by construction —
    /// which is what ADR-0008's 512-text-token sizing assumes.
    pub fn encode_captions(
        &self,
        captions: &[&str],
        device: &Device,
    ) -> anyhow::Result<(Tensor<4>, Tensor<2, Int>)> {
        let (ids, mask, [b, s]) = self.tokenize(captions)?;
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [b, s]), device);
        let mask = Tensor::<2, Int>::from_data(TensorData::new(mask, [b, s]), device);
        let conditioning = self
            .encoder
            .forward_conditioning(ids, mask.clone(), self.prefix_len);
        let mask_sliced = mask.narrow(1, self.prefix_len, s - self.prefix_len);
        Ok((conditioning, mask_sliced))
    }

    /// [`encode_captions`](Self::encode_captions) for one caption, running the
    /// trunk on its live tokens only ([`Qwen3VlEncoder::forward_live`]).
    ///
    /// Same shapes and same mask. Live positions agree up to float rounding;
    /// padded positions hold zeros where `encode_captions` holds the trunk's
    /// output for a pad token. The MMDiT masks those positions out, so the two
    /// are interchangeable as conditioning (`tests/qwen3vl_packed.rs`).
    pub fn encode_caption_packed(
        &self,
        caption: &str,
        device: &Device,
    ) -> anyhow::Result<(Tensor<4>, Tensor<2, Int>)> {
        let (ids, mask, [_, s]) = self.tokenize(&[caption])?;
        let positions: Vec<usize> = (0..s).filter(|&i| mask[i] == 1).collect();
        let n = positions.len();
        if n == s {
            return self.encode_captions(&[caption], device);
        }
        let live_ids: Vec<i64> = positions.iter().map(|&i| ids[i]).collect();
        let live_ids = Tensor::<2, Int>::from_data(TensorData::new(live_ids, [1, n]), device);
        let live = self
            .encoder
            .forward_live(live_ids, &positions, self.prefix_len);

        // Put the padding back between the caption and the suffix.
        let [_, live_len, n_select, hidden] = live.dims();
        let suffix_len = self.suffix_ids.len();
        let caption_len = live_len - suffix_len;
        let mut parts = Vec::with_capacity(3);
        if caption_len > 0 {
            parts.push(live.clone().narrow(1, 0, caption_len));
        }
        parts.push(Tensor::zeros(
            [1, s - n, n_select, hidden],
            (device, live.dtype()),
        ));
        parts.push(live.narrow(1, caption_len, suffix_len));
        let conditioning = Tensor::cat(parts, 1);

        let mask = Tensor::<2, Int>::from_data(TensorData::new(mask, [1, s]), device).narrow(
            1,
            self.prefix_len,
            s - self.prefix_len,
        );
        Ok((conditioning, mask))
    }
}

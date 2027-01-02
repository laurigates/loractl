//! MiniMax H3's caption conditioner (#204): the Qwen3-VL-32B text trunk, read
//! one decoder layer at a time.
//!
//! ## What H3 conditions on
//!
//! Read from diffusers at commit `f53d552036a0d1bd5570782a39cd40cfabf112bc`
//! (`modular_pipelines/minimax_h3/encoders.py`, `modular_pipeline.py`):
//!
//! - **One hidden state**, `hidden_states[50]`: the output of the 50th decoder
//!   layer, before the final norm. Krea 2 stacks twelve
//!   ([`crate::qwen3vl`]); H3 takes one, and nothing normalizes it before the
//!   denoiser, so its scale is part of the contract.
//! - **The caption verbatim.** No chat template, no special tokens, no
//!   padding, no truncation; one sequence per forward under the causal mask.
//!   The result is `[1, L, hidden]` for a caption of `L` tokens.
//! - The vision tower, the decoder layers after the tap, the final norm and
//!   the language-model head are never read.
//!
//! ## Tokenizer
//!
//! H3 uses the Qwen3-VL-32B `tokenizer.json` plus seven special tokens
//! ([`H3_ADDED_TOKENS`]) that its `tokenizer_config.json` alone names.
//! transformers gives them the seven ids after the file's own, 151669 to
//! 151675. A tokenizer loaded from `tokenizer.json` does not know them and
//! splits `<d>` into ordinary pieces, so [`H3Tokenizer`] registers them after
//! the load and refuses a tokenizer in which they land on other ids.
//!
//! A caption that tokenizes to nothing is encoded as one `<|endoftext|>` row.
//! That is ComfyUI's substitution; diffusers would forward zero tokens.
//!
//! ## Streaming
//!
//! The embedding and the 50 layers are 100.6 GB in f32, which ADR-0013 rules
//! out as a resident module, so [`StreamedTrunk`] never builds the trunk. It
//! keeps the checkpoint's lazy snapshots and, for a set of captions, embeds
//! all of them, then for each layer up to the tap loads that layer in f32,
//! runs it over every caption's hidden state, and frees it. One layer of
//! weights is resident at a time; the hidden states of all captions are held
//! between layers. The embedding table is read once in the file's own dtype,
//! only the captions' rows are cast, and the table is freed before the first
//! layer.
//!
//! The layer is the resident encoder's [`DecoderLayer`], loaded through the
//! same rename, transpose and float cast, so the result equals
//! [`Qwen3VlEncoder`]'s at the same tap. The snapshots are those of
//! [`crate::fp8::load_fp8_snapshots`], which serves float, scaled-fp8 and
//! int8 ConvRot files alike; a ConvRot weight is dequantized when its layer
//! is loaded.
//!
//! Like the rest of `loractl-core`, this module emits no output and imports
//! no CLI. Parity: `tests/h3_cond_parity.rs` against
//! `reference/h3_cond_reference.py`; memory: `tests/h3_cond_residency.rs`.

use crate::fp8::WeightFile;
use crate::qwen3vl::{
    DecoderLayer, PAD_TOKEN, Qwen3VlConfig, Qwen3VlEncoder, causal_mask, rope_tables,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::module::Module;
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{
    FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, bridge,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// The special tokens H3 adds to the Qwen3-VL-32B tokenizer, in id order
/// (`additional_special_tokens` of MiniMax-H3's `tokenizer_config.json`).
pub const H3_ADDED_TOKENS: [&str; 7] = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
];

/// The token ids an H3 tokenizer must produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3TokenIds {
    /// `<|endoftext|>`, the single row of an empty caption.
    pub endoftext: u32,
    /// The first of [`H3_ADDED_TOKENS`]; the rest follow consecutively.
    pub first_added: u32,
}

impl H3TokenIds {
    /// The ids under the real Qwen3-VL-32B tokenizer.
    pub const QWEN3VL_32B: Self = Self {
        endoftext: 151_643,
        first_added: 151_669,
    };
}

/// H3's tokenization: the caption verbatim, with [`H3_ADDED_TOKENS`]
/// registered.
pub struct H3Tokenizer {
    tokenizer: tokenizers::Tokenizer,
    empty_caption: i64,
}

impl H3Tokenizer {
    /// Load `tokenizer_json` (a HF `tokenizer.json`), register
    /// [`H3_ADDED_TOKENS`], and check that they and `<|endoftext|>` have the
    /// ids in `ids`. A file that already carries the tokens is accepted when
    /// they have those ids.
    pub fn from_file(tokenizer_json: &Path, ids: H3TokenIds) -> Result<Self> {
        let shown = tokenizer_json.display();
        let mut tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json)
            .map_err(|e| anyhow!("loading tokenizer {shown}: {e}"))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("disabling truncation in tokenizer {shown}: {e}"))?;
        tokenizer.with_padding(None);
        tokenizer
            .add_special_tokens(
                H3_ADDED_TOKENS
                    .iter()
                    .map(|token| tokenizers::AddedToken::from(*token, true)),
            )
            .map_err(|e| anyhow!("registering the H3 tokens in tokenizer {shown}: {e}"))?;

        let expected = std::iter::once((PAD_TOKEN, ids.endoftext))
            .chain(H3_ADDED_TOKENS.into_iter().zip(ids.first_added..));
        for (token, id) in expected {
            match tokenizer.token_to_id(token) {
                Some(got) if got == id => {}
                Some(got) => bail!(
                    "tokenizer {shown} maps {token} to id {got}, not {id}: it is not the \
                     tokenizer this text encoder was trained with"
                ),
                None => bail!("tokenizer {shown} has no {token} token (expected id {id})"),
            }
        }
        Ok(Self {
            tokenizer,
            empty_caption: i64::from(ids.endoftext),
        })
    }

    /// The token ids of `caption`, with nothing added, padded or cut. A
    /// caption that tokenizes to nothing (the empty string) is one
    /// `<|endoftext|>`.
    pub fn encode(&self, caption: &str) -> Result<Vec<i64>> {
        let encoding = self
            .tokenizer
            .encode(caption, false)
            .map_err(|e| anyhow!("tokenizing caption: {e}"))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
        Ok(if ids.is_empty() {
            vec![self.empty_caption]
        } else {
            ids
        })
    }
}

/// A Qwen3-VL text trunk that is read from its checkpoint one decoder layer
/// at a time — see the [module docs](self).
pub struct StreamedTrunk {
    config: Qwen3VlConfig,
    /// `embed_tokens.weight`, `[vocab_size, hidden_size]`.
    embedding: PackTensor,
    /// The tensors of decoder layers `0..tap`, named relative to their layer.
    layers: Vec<Vec<PackTensor>>,
    /// Where the snapshots come from, for error messages.
    source: String,
}

impl StreamedTrunk {
    /// Open the text encoder at `path`: a bf16/f16/f32, scaled-fp8 or int8
    /// ConvRot safetensors file, in any key layout
    /// [`Qwen3VlEncoder::key_remap`] covers. Reads the header only.
    pub fn open(path: &Path, config: Qwen3VlConfig) -> Result<Self> {
        let snapshots = crate::fp8::load_fp8_snapshots_of(path, WeightFile::TextEncoder)
            .with_context(|| format!("reading the text encoder at {}", path.display()))?;
        Self::from_snapshots(snapshots, config, &path.display().to_string())
    }

    /// Build the trunk over lazy `snapshots` under their checkpoint names.
    /// `config` must select one layer, the tap. Every tensor the tap needs
    /// must be present as a float tensor of the shape `config` gives it; no
    /// tensor data is drawn here. `source` names the snapshots in errors.
    pub fn from_snapshots(
        snapshots: Vec<PackTensor>,
        config: Qwen3VlConfig,
        source: &str,
    ) -> Result<Self> {
        ensure!(
            config.select_layers.len() == 1 && config.select_layers[0] >= 1,
            "the H3 conditioner taps one hidden state after a decoder layer, and this config \
             selects {:?}",
            config.select_layers
        );
        let remapper = KeyRemapper::from_patterns(Qwen3VlEncoder::key_remap().to_vec())
            .expect("the encoder's remap patterns are valid");
        let (snapshots, _) = remapper.remap(snapshots);
        let mut by_name: HashMap<String, PackTensor> = snapshots
            .into_iter()
            .map(|snapshot| (snapshot.name.clone(), snapshot))
            .collect();

        let tap = config.num_layers();
        let mut take = |name: String, load_as: &str, shape: &[usize]| -> Result<PackTensor> {
            let Some(mut snapshot) = by_name.remove(&name) else {
                bail!(
                    "{source} has no '{name}' (names after renaming): the tap at layer {tap} \
                     needs the embedding and decoder layers 0 to {}",
                    tap - 1
                );
            };
            ensure!(
                snapshot.shape.as_slice() == shape,
                "'{name}' in {source} is {:?}, and this architecture needs {shape:?}",
                snapshot.shape.as_slice()
            );
            ensure!(
                snapshot.dtype.is_float(),
                "'{name}' in {source} is {:?}, not a float tensor",
                snapshot.dtype
            );
            snapshot.name = load_as.to_string();
            Ok(snapshot)
        };

        let embedding = take(
            "language_model.embed_tokens.weight".to_string(),
            "weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        let tensors = config.layer_tensors();
        let layers = (0..tap)
            .map(|i| {
                tensors
                    .iter()
                    .map(|(name, shape)| {
                        take(format!("language_model.layers.{i}.{name}"), name, shape)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            config,
            embedding,
            layers,
            source: source.to_string(),
        })
    }

    /// The architecture, whose single selected layer is the tap.
    pub fn config(&self) -> &Qwen3VlConfig {
        &self.config
    }

    /// Run each row of token ids through the trunk and return its hidden
    /// state after the tapped layer, `[1, row.len(), hidden]`, not normed.
    ///
    /// Rows are separate sequences: none is padded and none sees another.
    /// `on_layer(done, total)` is called after each decoder layer has run
    /// over every row; an error from it ends the encode before the next layer
    /// is read.
    pub fn encode(
        &self,
        token_ids: &[Vec<i64>],
        device: &Device,
        on_layer: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<Tensor<3>>> {
        let config = &self.config;
        for (index, row) in token_ids.iter().enumerate() {
            ensure!(!row.is_empty(), "caption {index} has no tokens");
            if let Some(id) = row
                .iter()
                .find(|&&id| id < 0 || id >= config.vocab_size as i64)
            {
                bail!(
                    "caption {index} has token id {id}, outside the vocabulary of {}",
                    config.vocab_size
                );
            }
        }
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut states = self.embed(token_ids, device)?;

        // RoPE tables and the causal mask depend only on the length.
        let mut by_length = BTreeMap::new();
        for row in token_ids {
            by_length.entry(row.len()).or_insert_with(|| {
                (
                    rope_tables(row.len(), config.head_dim, config.rope_theta, device),
                    causal_mask(row.len(), device),
                )
            });
        }

        let total = self.layers.len();
        for index in 0..total {
            let layer = self.load_layer(index, device)?;
            states = states
                .into_iter()
                .map(|state| {
                    let (rope, mask) = &by_length[&state.dims()[1]];
                    layer.forward(state, rope, mask.clone(), config)
                })
                .collect();
            drop(layer);
            on_layer(index + 1, total)?;
        }
        Ok(states)
    }

    /// The embedding of each row of token ids, `[1, row.len(), hidden]`. The
    /// ids are inside the vocabulary. The table is freed on return.
    fn embed(&self, token_ids: &[Vec<i64>], device: &Device) -> Result<Vec<Tensor<3>>> {
        let hidden = self.config.hidden_size;
        let table = bridge::to_data(&self.embedding)
            .map_err(|e| anyhow!("reading the token embedding of {}: {e:?}", self.source))?;
        let dtype = table.dtype();
        let row_bytes = hidden * dtype.size();
        let float: DType = device.settings().float_dtype.into();
        Ok(token_ids
            .iter()
            .map(|ids| {
                let rows: Vec<u8> = ids
                    .iter()
                    .flat_map(|&id| &table.as_bytes()[id as usize * row_bytes..][..row_bytes])
                    .copied()
                    .collect();
                let rows = TensorData::from_bytes_vec(rows, [1, ids.len(), hidden], dtype);
                Tensor::from_data(rows.convert_dtype(float), device)
            })
            .collect())
    }

    fn load_layer(&self, index: usize, device: &Device) -> Result<DecoderLayer> {
        let mut layer = DecoderLayer::init(&self.config, device);
        apply(&mut layer, self.layers[index].clone(), device)
            .with_context(|| format!("loading decoder layer {index} of {}", self.source))?;
        Ok(layer.no_grad())
    }
}

/// Load `snapshots` into `module` the way the resident encoder is loaded:
/// PyTorch `[out, in]` projections transposed, every tensor cast to the
/// device's float dtype. Every snapshot must land and every parameter must be
/// filled.
fn apply<M: ModuleSnapshot>(
    module: &mut M,
    snapshots: Vec<PackTensor>,
    device: &Device,
) -> Result<()> {
    let cast = FloatCastAdapter::to(device.settings().float_dtype.into());
    let adapter: Box<dyn ModuleAdapter> = Box::new(PyTorchToBurnAdapter.chain(cast));
    let result = module.apply(snapshots, None, Some(adapter), true);
    ensure!(result.errors.is_empty(), "load errors: {:?}", result.errors);
    ensure!(
        result.missing.is_empty(),
        "missing parameters: {:?}",
        result.missing
    );
    ensure!(
        result.unused.is_empty(),
        "tensors no parameter took: {:?}",
        result.unused
    );
    Ok(())
}

/// H3's caption front door: [`H3Tokenizer`] and [`StreamedTrunk`] composed
/// into "captions in, conditioning out".
pub struct H3Conditioner {
    trunk: StreamedTrunk,
    tokenizer: H3Tokenizer,
}

impl H3Conditioner {
    /// Pair a trunk with the tokenizer of its vocabulary.
    pub fn new(trunk: StreamedTrunk, tokenizer: H3Tokenizer) -> Self {
        Self { trunk, tokenizer }
    }

    /// The tokenizer captions go through.
    pub fn tokenizer(&self) -> &H3Tokenizer {
        &self.tokenizer
    }

    /// The conditioning of each caption, `[1, L, hidden]` with `L` its token
    /// count, in the order given. One pass through the trunk for the whole
    /// set — see [`StreamedTrunk::encode`], which `on_layer` is passed to.
    pub fn encode_captions(
        &self,
        captions: &[&str],
        device: &Device,
        on_layer: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<Tensor<3>>> {
        let rows = captions
            .iter()
            .map(|caption| self.tokenizer.encode(caption))
            .collect::<Result<Vec<_>>>()?;
        self.trunk.encode(&rows, device, on_layer)
    }
}

/// The dataset-cache fingerprint of H3 conditioning produced by a trunk of
/// `config`: its width and tap, `enc32` for the f32 encode, and `v1` for this
/// module's tokenization. It starts with `h3-`, which no
/// [`encoder_fingerprint`](crate::diffusion_trainer::encoder_fingerprint)
/// does, so a cache directory never serves one model's entries to the other.
pub fn h3_encoder_fingerprint(config: &Qwen3VlConfig) -> String {
    format!(
        "h3-h{}-tap{}-enc32-v1",
        config.hidden_size,
        config.num_layers()
    )
}

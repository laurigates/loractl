//! MOSS-Image's caption conditioner (#236): the chat template, the tokenizer,
//! and Qwen3.5-9B's text trunk read one decoder layer at a time.
//!
//! ## What MOSS-Image conditions on
//!
//! `last_hidden_state` of the full trunk ([`crate::qwen35`]), after the final
//! norm, for **every** token of the templated caption. Unlike Krea 2 no
//! template prefix is sliced off: the denoiser sees the template's hidden
//! states too. Each caption is a sequence of its own, without padding, so the
//! result is `[1, L, hidden]` for a caption of `L` tokens.
//!
//! ## The template
//!
//! Qwen's chat template with `enable_thinking=True` and no system prompt,
//! which ends in an open think block ([`moss_prompt`]). The caption is
//! stripped of surrounding whitespace, because the template says
//! `content|trim`. The token sequence is then cut to its first
//! [`MAX_TOKENS`], so a caption past the limit loses the closing part of the
//! template.
//!
//! The implementations agree on the template and on slicing nothing, and
//! differ in two details:
//!
//! | | strips the caption | cuts at 4096 |
//! |---|---|---|
//! | `apply_chat_template` in DiffSynth-Studio, ai-toolkit, KohakuMossTrainer | yes | yes |
//! | ComfyUI (`comfy/text_encoders/moss_image.py`) | yes | no |
//! | MOSS-Image's own ComfyUI node (`text_encoder.py`) | **no** | yes |
//!
//! This module follows the first row. ComfyUI also takes a prompt that starts
//! with `<|im_start|>` as already templated; here it is a caption like any
//! other.
//!
//! ## Tokenizer
//!
//! MOSS-Image-Base's `tokenizer/tokenizer.json`. Special tokens written in a
//! caption are parsed as such, as upstream. A file that gives the template's
//! tokens other ids than [`MossTokenIds`] is refused. The ids cannot tell
//! that file from one with another pre-tokenizer: transformers' own
//! `Qwen3_5Tokenizer` keeps combining marks with their letters (`\p{M}`),
//! MOSS-Image's file and ComfyUI do not, and Hindi text tokenizes differently
//! under the two.
//!
//! ## Streaming
//!
//! The trunk is 31.7 GB in f32, about what a training host has free, so
//! [`StreamedTrunk`] never builds it. It keeps the checkpoint's lazy
//! snapshots and, for a set of captions, reads the embedding rows they use,
//! then loads each decoder layer in f32, runs it over every caption's hidden
//! state, and frees it. What is resident is the embedding table in the file's
//! dtype before the first layer (2 GB in bf16), then one layer (0.9 GB, and up
//! to half as much again while it loads), and throughout the hidden states of
//! all captions (16 KB a token). Every fourth layer attends over all pairs of
//! tokens, one caption at a time. That takes two copies of its scores and a
//! mask, 2.2 GB for a caption of 4096 tokens and 5 MB for one of 200.
//!
//! Like the rest of `loractl-core`, this module emits no output and imports
//! no CLI. Parity: `tests/moss_cond_parity.rs`; memory:
//! `tests/moss_cond_residency.rs`; the real files: `tests/qwen35_real.rs`.

use crate::fp8::{WeightFile, load_fp8_snapshots_of};
use crate::qwen35::{DecoderLayer, Qwen35Config, SequenceTables, ZeroCentredRmsNorm};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, bridge};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// The pipeline's `max_sequence_length`: a templated caption is cut to this
/// many tokens.
pub const MAX_TOKENS: usize = 4096;

/// The text MOSS-Image tokenizes for `caption` — see the
/// [module docs](self#the-template).
pub fn moss_prompt(caption: &str) -> String {
    // Jinja's `trim` is Python's `str.strip`, which also takes the four
    // separators U+001C to U+001F that Unicode does not class as whitespace.
    let caption =
        caption.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c));
    format!("<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n<think>\n")
}

/// The ids a tokenizer must give the tokens the trunk was trained with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MossTokenIds {
    /// `<|endoftext|>`.
    pub endoftext: u32,
    /// `<|im_start|>`.
    pub im_start: u32,
    /// `<|im_end|>`.
    pub im_end: u32,
    /// `<think>`.
    pub think: u32,
}

impl MossTokenIds {
    /// The ids in MOSS-Image-Base's tokenizer.
    pub const QWEN35_9B: Self = Self {
        endoftext: 248_044,
        im_start: 248_045,
        im_end: 248_046,
        think: 248_068,
    };
}

/// MOSS-Image's tokenization: template, tokenize, cut.
pub struct MossTokenizer {
    tokenizer: tokenizers::Tokenizer,
}

impl MossTokenizer {
    /// Load `tokenizer_json` (a HF `tokenizer.json`) and check that the
    /// template's tokens have the ids in `ids`.
    pub fn from_file(tokenizer_json: &Path, ids: MossTokenIds) -> Result<Self> {
        let shown = tokenizer_json.display();
        let mut tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json)
            .map_err(|e| anyhow!("loading tokenizer {shown}: {e}"))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("disabling truncation in tokenizer {shown}: {e}"))?;
        tokenizer.with_padding(None);
        for (token, id) in [
            ("<|endoftext|>", ids.endoftext),
            ("<|im_start|>", ids.im_start),
            ("<|im_end|>", ids.im_end),
            ("<think>", ids.think),
        ] {
            match tokenizer.token_to_id(token) {
                Some(got) if got == id => {}
                Some(got) => bail!(
                    "tokenizer {shown} maps {token} to id {got}, not {id}: it is not the \
                     tokenizer this text encoder was trained with"
                ),
                None => bail!("tokenizer {shown} has no {token} token (expected id {id})"),
            }
        }
        Ok(Self { tokenizer })
    }

    /// The token ids of `caption` under the template, at most
    /// [`MAX_TOKENS`].
    pub fn encode(&self, caption: &str) -> Result<Vec<i64>> {
        let encoding = self
            .tokenizer
            .encode(moss_prompt(caption), false)
            .map_err(|e| anyhow!("tokenizing caption: {e}"))?;
        Ok(encoding
            .get_ids()
            .iter()
            .take(MAX_TOKENS)
            .map(|&id| i64::from(id))
            .collect())
    }
}

/// The safetensors files of the text encoder at `path`: the file itself, the
/// shards an `*.index.json` names, or what a folder in the HF layout holds.
fn weight_files(path: &Path) -> Result<Vec<PathBuf>> {
    let index = if path.is_dir() {
        let index = path.join("model.safetensors.index.json");
        if !index.is_file() {
            let single = path.join("model.safetensors");
            ensure!(
                single.is_file(),
                "{} holds neither model.safetensors.index.json nor model.safetensors",
                path.display()
            );
            return Ok(vec![single]);
        }
        index
    } else if path.extension().is_some_and(|e| e == "json") {
        path.to_path_buf()
    } else {
        return Ok(vec![path.to_path_buf()]);
    };

    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let shown = index.display();
    let text = std::fs::read_to_string(&index).with_context(|| format!("reading {shown}"))?;
    let parsed: Index =
        serde_json::from_str(&text).with_context(|| format!("parsing the shard index {shown}"))?;
    let shards: BTreeSet<String> = parsed.weight_map.into_values().collect();
    ensure!(!shards.is_empty(), "the shard index {shown} names no files");
    shards
        .into_iter()
        .map(|shard| {
            ensure!(
                Path::new(&shard).file_name() == Some(shard.as_ref()),
                "the shard index {shown} names '{shard}', which is not a plain file name"
            );
            Ok(index.with_file_name(shard))
        })
        .collect()
}

/// A checkpoint tensor's name within the text trunk, `None` for the parts
/// that conditioning never reads, and an error for anything else.
///
/// MOSS-Image-Base's `text_encoder/` is a bare `Qwen3_5Model`
/// (`language_model.*`, `visual.*`). ComfyUI's files keep the names of the
/// whole `Qwen3_5ForConditionalGeneration` (`model.language_model.*`,
/// `model.visual.*`, `lm_head.*`) plus the multi-token-prediction head
/// (`mtp.*`).
fn trunk_name<'a>(name: &'a str, source: &str) -> Result<Option<&'a str>> {
    for prefix in ["language_model.", "model.language_model."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return Ok(Some(rest));
        }
    }
    let unread = ["visual.", "model.visual.", "mtp.", "lm_head."];
    ensure!(
        unread.iter().any(|prefix| name.starts_with(prefix)),
        "'{name}' in {source} belongs to no part of a Qwen3.5 text encoder"
    );
    Ok(None)
}

/// A Qwen3.5 text trunk that is read from its checkpoint one decoder layer at
/// a time — see the [module docs](self#streaming).
pub struct StreamedTrunk {
    config: Qwen35Config,
    /// `embed_tokens.weight`.
    embedding: PackTensor,
    /// The tensors of each decoder layer, named relative to their layer.
    layers: Vec<Vec<PackTensor>>,
    /// The final norm's gain, named `weight`.
    norm: PackTensor,
    /// Where the snapshots come from, for error messages.
    source: String,
}

impl StreamedTrunk {
    /// Open the text encoder at `path`: a HF `text_encoder/` folder (sharded
    /// or not), its `*.index.json`, or one safetensors file, in bf16, f16,
    /// f32 or scaled fp8. Reads headers only.
    pub fn open(path: &Path, config: Qwen35Config) -> Result<Self> {
        let source = path.display().to_string();
        let mut snapshots = Vec::new();
        for file in weight_files(path)? {
            snapshots.extend(
                load_fp8_snapshots_of(&file, WeightFile::TextEncoder)
                    .with_context(|| format!("reading the text encoder at {source}"))?,
            );
        }
        Self::from_snapshots(snapshots, config, &source)
    }

    /// Build the trunk over lazy `snapshots` under their checkpoint names.
    /// The text trunk must be exactly the tensors `config` describes, in
    /// float; no tensor data is read here. `source` names the snapshots in
    /// errors.
    pub fn from_snapshots(
        snapshots: Vec<PackTensor>,
        config: Qwen35Config,
        source: &str,
    ) -> Result<Self> {
        let mut by_name: HashMap<String, PackTensor> = HashMap::new();
        for snapshot in snapshots {
            let Some(name) = trunk_name(&snapshot.name, source)?.map(str::to_string) else {
                continue;
            };
            if let Some(first) = by_name.insert(name.clone(), snapshot) {
                bail!("{source} holds '{name}' twice, once as '{}'", first.name);
            }
        }

        let mut take = |name: &str, load_as: &str, shape: &[usize]| -> Result<PackTensor> {
            let Some(mut snapshot) = by_name.remove(name) else {
                bail!("{source} has no 'language_model.{name}', which the text trunk needs");
            };
            ensure!(
                snapshot.shape.as_slice() == shape,
                "'{}' in {source} is {:?}, and this architecture needs {shape:?}",
                snapshot.name,
                snapshot.shape.as_slice()
            );
            ensure!(
                snapshot.dtype.is_float(),
                "'{}' in {source} is {:?}, not a float tensor",
                snapshot.name,
                snapshot.dtype
            );
            snapshot.name = load_as.to_string();
            Ok(snapshot)
        };
        let embedding = take(
            "embed_tokens.weight",
            "weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        let norm = take("norm.weight", "weight", &[config.hidden_size])?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                config
                    .layer_tensors(config.layer_kind(i))
                    .iter()
                    .map(|(name, shape)| take(&format!("layers.{i}.{name}"), name, shape))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(extra) = by_name.values().map(|s| &s.name).min() {
            bail!(
                "{source} holds {} tensors that are not part of this {}-layer text trunk, \
                 '{extra}' among them",
                by_name.len(),
                config.num_hidden_layers
            );
        }
        Ok(Self {
            config,
            embedding,
            layers,
            norm,
            source: source.to_string(),
        })
    }

    /// The architecture.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// Run each row of token ids through the trunk and return its
    /// `last_hidden_state`, `[1, row.len(), hidden]`.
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
        let mut tables = BTreeMap::new();
        for row in token_ids {
            tables
                .entry(row.len())
                .or_insert_with(|| SequenceTables::new(row.len(), config, device));
        }
        let total = self.layers.len();
        for index in 0..total {
            let layer = self.load_layer(index, device)?;
            states = states
                .into_iter()
                .map(|state| {
                    let tables = &tables[&state.dims()[1]];
                    layer.forward(state, tables)
                })
                .collect();
            drop(layer);
            on_layer(index + 1, total)?;
        }

        let mut norm = ZeroCentredRmsNorm::init(config.hidden_size, config.rms_norm_eps, device);
        apply(&mut norm, vec![self.norm.clone()], device)
            .with_context(|| format!("loading the final norm of {}", self.source))?;
        let norm = norm.no_grad();
        Ok(states.into_iter().map(|s| norm.forward(s)).collect())
    }

    /// The embedding of every row. Only the rows of the table that occur are
    /// converted to f32; the table itself is read in the file's dtype and
    /// dropped on return.
    fn embed(&self, token_ids: &[Vec<i64>], device: &Device) -> Result<Vec<Tensor<3>>> {
        let hidden = self.config.hidden_size;
        let table = bridge::to_data(&self.embedding)
            .map_err(|e| anyhow!("reading the token embedding of {}: {e}", self.source))?;
        let stride = hidden * table.dtype().size();
        let bytes = table.as_bytes();
        Ok(token_ids
            .iter()
            .map(|row| {
                let picked = row
                    .iter()
                    .flat_map(|&id| &bytes[id as usize * stride..][..stride])
                    .copied()
                    .collect();
                let data =
                    TensorData::from_bytes_vec(picked, [1, row.len(), hidden], table.dtype());
                Tensor::from_data(data.convert::<f32>(), device)
            })
            .collect())
    }

    fn load_layer(&self, index: usize, device: &Device) -> Result<DecoderLayer> {
        let mut layer = DecoderLayer::init(&self.config, self.config.layer_kind(index), device);
        apply(&mut layer, self.layers[index].clone(), device)
            .with_context(|| format!("loading decoder layer {index} of {}", self.source))?;
        Ok(layer.no_grad())
    }
}

/// Load `snapshots` into `module`: PyTorch `[out, in]` projections
/// transposed, every tensor cast to the device's float dtype. Every snapshot
/// must land and every parameter must be filled.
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

/// MOSS-Image's caption front door: [`MossTokenizer`] and [`StreamedTrunk`]
/// composed into "captions in, conditioning out".
pub struct MossConditioner {
    trunk: StreamedTrunk,
    tokenizer: MossTokenizer,
}

impl MossConditioner {
    /// Pair a trunk with the tokenizer of its vocabulary.
    pub fn new(trunk: StreamedTrunk, tokenizer: MossTokenizer) -> Self {
        Self { trunk, tokenizer }
    }

    /// The tokenizer captions go through.
    pub fn tokenizer(&self) -> &MossTokenizer {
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

/// The dataset-cache fingerprint of MOSS-Image conditioning from a trunk of
/// `config`: its width and depth, `enc32` for the f32 encode, and `v1` for
/// this module's template and tokenization.
pub fn moss_encoder_fingerprint(config: &Qwen35Config) -> String {
    format!(
        "moss-h{}-l{}-enc32-v1",
        config.hidden_size, config.num_hidden_layers
    )
}

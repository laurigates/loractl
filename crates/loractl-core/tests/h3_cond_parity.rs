//! MiniMax H3's caption conditioner against its transformers reference (#204).
//!
//! `just h3-cond-reference` writes `tests/fixtures/tiny-h3-cond/` (a tiny
//! tokenizer without H3's seven added tokens, and a tiny
//! `Qwen3VLForConditionalGeneration` with one decoder layer more than the tap)
//! and `tests/fixtures/h3_cond_tiny_golden.json` (per caption, the token ids
//! and `hidden_states[3]`). The tests here assert, offline:
//!
//! - the token ids, including the seven added tokens and the empty caption;
//! - the tap tensor of the layer-streamed encode against the golden;
//! - that the streamed encode equals the resident [`Qwen3VlEncoder`] at the
//!   same tap bit for bit, over the float fixture and over the int8 ConvRot
//!   text encoder of `tests/fixtures/tiny-convrot/`;
//! - the order in which the trunk asks its source for tensors.
//!
//! What the streamed encode holds in memory is measured in
//! `tests/h3_cond_residency.rs`.

mod common;
use burn::module::Module;
use burn::tensor::{Int, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, bridge};
use common::{assert_stage, cosine, max_abs_diff};
use loractl_core::config::ModelVariant;
use loractl_core::cpu_device;
use loractl_core::diffusion_trainer::{encoder_fingerprint, load_fp8_encoder};
use loractl_core::fp8::{load_fp8_snapshots, needs_snapshot_loader};
use loractl_core::h3_cond::{
    H3_ADDED_TOKENS, H3Conditioner, H3TokenIds, H3Tokenizer, StreamedTrunk, h3_encoder_fingerprint,
};
use loractl_core::qwen3vl::{Qwen3VlConfig, Qwen3VlEncoder};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const GOLDEN: &str = include_str!("fixtures/h3_cond_tiny_golden.json");
const REAL_IDS: &str = include_str!("fixtures/tiny-h3-cond/real_tokenizer_ids.json");
const TOKENIZER: &str = "tests/fixtures/tiny-h3-cond/tokenizer/tokenizer.json";
const ENCODER: &str = "tests/fixtures/tiny-h3-cond/text_encoder/model.safetensors";
/// The tiny-krea2 text encoder under ComfyUI's names, its projections stored
/// as int8 ConvRot layers (`just convrot-reference`).
const CONVROT_ENCODER: &str = "tests/fixtures/tiny-convrot/text_encoder.safetensors";
/// The float file that one was quantized from.
const CONVROT_SOURCE: &str = "tests/fixtures/tiny-krea2/text_encoder/model.safetensors";

#[derive(Deserialize)]
struct Golden {
    tap_layer: usize,
    num_hidden_states: usize,
    vocab_size: usize,
    first_added_id: u32,
    endoftext_id: u32,
    added_token_ids: BTreeMap<String, u32>,
    unregistered_d_ids: Vec<u32>,
    captions: Vec<Caption>,
    safetensors_keys: Vec<String>,
}

#[derive(Deserialize)]
struct Caption {
    text: String,
    ids: Vec<i64>,
    tap: Vec<f32>,
    tap_shape: Vec<usize>,
}

#[derive(Deserialize)]
struct RealIds {
    file_sha256: String,
    file_len: usize,
    first_added_id: u32,
    endoftext_id: u32,
    added_token_ids: BTreeMap<String, u32>,
    captions: Vec<RealCaption>,
}

#[derive(Deserialize)]
struct RealCaption {
    text: String,
    ids: Vec<i64>,
}

fn golden() -> Golden {
    serde_json::from_str(GOLDEN).expect("parse the H3 conditioner golden")
}

fn token_ids(golden: &Golden) -> H3TokenIds {
    H3TokenIds {
        endoftext: golden.endoftext_id,
        first_added: golden.first_added_id,
    }
}

fn tokenizer(golden: &Golden) -> H3Tokenizer {
    H3Tokenizer::from_file(Path::new(TOKENIZER), token_ids(golden)).expect("the tokenizer loads")
}

/// The tiny-convrot text encoder's architecture, tapped at layer 3 of 4.
fn convrot_config() -> Qwen3VlConfig {
    Qwen3VlConfig {
        vocab_size: 93,
        ..Qwen3VlConfig::tiny_h3()
    }
}

fn flatten<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap()
        .0
}

/// A progress callback that never stops the encode.
fn no_progress() -> impl FnMut(usize, usize) -> anyhow::Result<()> {
    |_, _| Ok(())
}

/// The whole text trunk resident in memory, loaded by the Krea 2 recipe.
fn resident(path: &str, config: Qwen3VlConfig) -> Qwen3VlEncoder {
    let device = cpu_device();
    let mut encoder = Qwen3VlEncoder::init(config, &device);
    let remap = KeyRemapper::from_patterns(Qwen3VlEncoder::key_remap().to_vec()).unwrap();
    let mut store = SafetensorsStore::from_file(path)
        .remap(remap)
        .with_regex(Qwen3VlEncoder::load_filter())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let result = encoder.load_from(&mut store).expect("safetensors load");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(result.missing.is_empty(), "{:?}", result.missing);
    encoder
}

/// The resident encoder's tap for one unpadded sequence, `[1, L, hidden]`
/// flattened.
fn resident_tap(encoder: &Qwen3VlEncoder, ids: &[i64]) -> Vec<f32> {
    let device = cpu_device();
    let shape = [1, ids.len()];
    let ids = Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), shape), &device);
    let mask = Tensor::<2, Int>::ones(shape, &device);
    flatten(encoder.forward_conditioning(ids, mask, 0))
}

struct TempDir(PathBuf);

static SEQ: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "loractl-h3-cond-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Wrap every snapshot so that drawing its data appends its name to `log`.
fn recording(snapshots: Vec<PackTensor>, log: &Arc<Mutex<Vec<String>>>) -> Vec<PackTensor> {
    snapshots
        .into_iter()
        .map(|snapshot| {
            let log = Arc::clone(log);
            let name = snapshot.name.clone();
            bridge::deferred(
                snapshot.name.clone(),
                snapshot.dtype,
                snapshot.shape.clone(),
                None,
                move || {
                    log.lock().unwrap().push(name.clone());
                    bridge::to_data(&snapshot)
                },
            )
        })
        .collect()
}

// ---- The architecture ----

/// `text_config` of `text_encoder/config.json` in MiniMaxAI/MiniMax-H3, and
/// the tensor shapes of the 50-layer int8 repack on the GPU host
/// (`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`, header only).
#[test]
fn the_32b_config_is_the_hf_config_read_to_layer_50() {
    let config = Qwen3VlConfig::h3_32b();
    assert_eq!(config.hidden_size, 5120);
    assert_eq!(config.num_heads, 64);
    assert_eq!(config.num_kv_heads, 8);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.intermediate_size, 25_600);
    assert_eq!(config.vocab_size, 151_936);
    assert_eq!(config.rms_norm_eps, 1e-6);
    assert_eq!(config.rope_theta, 5_000_000.0);
    assert_eq!(config.select_layers, vec![50], "one tap, hidden_states[50]");
    assert_eq!(config.num_layers(), 50, "of the checkpoint's 64");

    let shapes: BTreeMap<&str, Vec<usize>> = config.layer_tensors().into_iter().collect();
    let header: [(&str, &[usize]); 11] = [
        ("input_layernorm.weight", &[5120]),
        ("post_attention_layernorm.weight", &[5120]),
        ("self_attn.q_proj.weight", &[8192, 5120]),
        ("self_attn.k_proj.weight", &[1024, 5120]),
        ("self_attn.v_proj.weight", &[1024, 5120]),
        ("self_attn.o_proj.weight", &[5120, 8192]),
        ("self_attn.q_norm.weight", &[128]),
        ("self_attn.k_norm.weight", &[128]),
        ("mlp.gate_proj.weight", &[25_600, 5120]),
        ("mlp.up_proj.weight", &[25_600, 5120]),
        ("mlp.down_proj.weight", &[5120, 25_600]),
    ];
    assert_eq!(shapes.len(), header.len());
    for (name, shape) in header {
        assert_eq!(shapes[name], shape, "{name}");
    }

    // Summed over that header: 487,598,336 elements in every layer, and
    // 25,157,829,120 in `model.embed_tokens` plus `model.layers.0..49`.
    assert_eq!(config.layer_param_count(), 487_598_336);
    assert_eq!(config.text_param_count(), 25_157_829_120);
    assert_eq!(
        config.text_param_count(),
        151_936 * 5120 + 50 * config.layer_param_count()
    );

    // The file's markers name no group size, so its projections are rotated
    // in groups of 256 input columns, which the reader requires every input
    // width to be a multiple of.
    for (name, shape) in &shapes {
        if name.ends_with("_proj.weight") {
            assert_eq!(shape[1] % 256, 0, "{name}");
        }
    }
}

/// `layer_tensors` describes the module tree the loader fills, not a
/// transcription of it.
#[test]
fn the_parameter_count_is_the_module_trees() {
    let device = cpu_device();
    for config in [Qwen3VlConfig::tiny_h3(), Qwen3VlConfig::tiny()] {
        let encoder = Qwen3VlEncoder::init(config.clone(), &device);
        assert_eq!(encoder.num_params() as u64, config.text_param_count());
    }
    let tiny = Qwen3VlConfig::tiny_h3();
    assert_eq!(tiny.select_layers, vec![3]);
    assert_eq!(
        Qwen3VlConfig {
            vocab_size: Qwen3VlConfig::tiny().vocab_size,
            select_layers: Qwen3VlConfig::tiny().select_layers,
            ..tiny
        },
        Qwen3VlConfig::tiny(),
        "the tiny H3 trunk is the tiny Krea 2 one with another vocabulary and tap"
    );
}

// ---- Tokenization ----

#[test]
fn captions_tokenize_verbatim_to_the_reference_ids() {
    let golden = golden();
    let tokenizer = tokenizer(&golden);
    for caption in &golden.captions {
        assert_eq!(
            tokenizer.encode(&caption.text).unwrap(),
            caption.ids,
            "{:?}",
            caption.text
        );
    }

    // The seven tokens take the seven ids after the tokenizer's own, in order.
    let expected: Vec<u32> = (golden.first_added_id..golden.first_added_id + 7).collect();
    let reference: Vec<u32> = H3_ADDED_TOKENS
        .iter()
        .map(|token| golden.added_token_ids[*token])
        .collect();
    assert_eq!(reference, expected);
    for (token, id) in H3_ADDED_TOKENS.iter().zip(&expected) {
        assert_eq!(tokenizer.encode(token).unwrap(), vec![i64::from(*id)]);
        assert!(
            golden
                .captions
                .iter()
                .any(|c| c.ids.contains(&i64::from(*id))),
            "no golden caption uses {token}"
        );
    }

    // A dialogue tag is one token between ordinary ones.
    let dialogue = &golden.captions[1];
    assert!(dialogue.text.contains("<d>hello there</d>"));
    let open = i64::from(golden.first_added_id);
    let at = |id| dialogue.ids.iter().position(|&i| i == id).unwrap();
    assert!(0 < at(open) && at(open) + 1 < at(open + 1) && at(open + 1) + 1 < dialogue.ids.len());
}

/// ComfyUI's encoding of the empty prompt. diffusers has none: it would run
/// the trunk over zero tokens.
#[test]
fn an_empty_caption_is_one_endoftext_row() {
    let golden = golden();
    let tokenizer = tokenizer(&golden);
    let empty = golden.captions.iter().find(|c| c.text.is_empty()).unwrap();
    assert_eq!(empty.ids, vec![i64::from(golden.endoftext_id)]);
    assert_eq!(tokenizer.encode("").unwrap(), empty.ids);
    assert_eq!(empty.tap_shape, vec![1, 1, 32]);
    // Only the empty string: whitespace is text.
    assert_ne!(tokenizer.encode(" ").unwrap(), empty.ids);
}

/// Why the tokens are registered after the load: `tokenizer.json` does not
/// carry them.
#[test]
fn a_tokenizer_loaded_from_the_file_alone_splits_the_tokens() {
    let golden = golden();
    let bare = tokenizers::Tokenizer::from_file(TOKENIZER).unwrap();
    let pieces = bare.encode("<d>", false).unwrap().get_ids().to_vec();
    assert_eq!(pieces, golden.unregistered_d_ids);
    assert!(pieces.len() > 1, "{pieces:?}");
    for token in H3_ADDED_TOKENS {
        assert_eq!(bare.token_to_id(token), None, "{token}");
    }
    assert_eq!(
        tokenizer(&golden).encode("<d>").unwrap(),
        vec![i64::from(golden.first_added_id)]
    );
}

#[test]
fn a_tokenizer_that_maps_the_tokens_elsewhere_is_refused() {
    let golden = golden();
    let ids = token_ids(&golden);
    let refused = |path: &Path, ids: H3TokenIds| -> String {
        match H3Tokenizer::from_file(path, ids) {
            Ok(_) => panic!("{} was accepted with {ids:?}", path.display()),
            Err(e) => format!("{e:#}"),
        }
    };

    // The ids this vocabulary is expected to give are part of the contract.
    let shifted = H3TokenIds {
        first_added: ids.first_added + 1,
        ..ids
    };
    let message = refused(Path::new(TOKENIZER), shifted);
    assert!(message.contains("<d>"), "{message}");
    assert!(
        message.contains(&ids.first_added.to_string())
            && message.contains(&shifted.first_added.to_string()),
        "{message}"
    );
    let message = refused(
        Path::new(TOKENIZER),
        H3TokenIds {
            endoftext: ids.endoftext + 1,
            ..ids
        },
    );
    assert!(message.contains("<|endoftext|>"), "{message}");

    // A file that already carries the tokens, two of them swapped.
    let dir = TempDir::new();
    let save = |name: &str, tokens: &[&str]| -> PathBuf {
        let mut tokenizer = tokenizers::Tokenizer::from_file(TOKENIZER).unwrap();
        let added = tokens
            .iter()
            .map(|token| tokenizers::AddedToken::from(*token, true));
        tokenizer.add_special_tokens(added).unwrap();
        let path = dir.0.join(name);
        tokenizer.save(&path, false).unwrap();
        path
    };
    let mut swapped = H3_ADDED_TOKENS;
    swapped.swap(0, 1);
    let message = refused(&save("swapped.json", &swapped), ids);
    assert!(message.contains("<d>"), "{message}");

    // A file with one more token of its own, which takes the first id.
    let message = refused(&save("extra.json", &["<|extra|>"]), ids);
    assert!(message.contains("<d>"), "{message}");

    // Control: a file that already carries them at the right ids is the same
    // tokenizer.
    let carried = H3Tokenizer::from_file(&save("carried.json", &H3_ADDED_TOKENS), ids).unwrap();
    for caption in &golden.captions {
        assert_eq!(carried.encode(&caption.text).unwrap(), caption.ids);
    }
}

/// The ids transformers gives the same captions under the real tokenizer,
/// through the pinned copy of it.
#[test]
#[ignore = "opt-in: reads the 7 MB Qwen3-VL-32B tokenizer from the loractl cache, fetching it \
            from HuggingFace when it is not there"]
fn the_real_tokenizer_gives_the_reference_ids() {
    let real: RealIds = serde_json::from_str(REAL_IDS).unwrap();
    let ids = H3TokenIds::QWEN3VL_32B;
    assert_eq!(
        (ids.endoftext, ids.first_added),
        (real.endoftext_id, real.first_added_id)
    );
    let expected: Vec<u32> = (ids.first_added..ids.first_added + 7).collect();
    let reference: Vec<u32> = H3_ADDED_TOKENS
        .iter()
        .map(|token| real.added_token_ids[*token])
        .collect();
    assert_eq!(reference, expected);

    let path = loractl_core::hf::fetch_h3_tokenizer().expect("the pinned tokenizer");
    assert_eq!(
        std::fs::metadata(&path).unwrap().len() as usize,
        real.file_len
    );
    loractl_core::hf::verify_h3_tokenizer(&path).expect("the pin");
    assert_eq!(
        real.file_sha256,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    );

    let tokenizer = H3Tokenizer::from_file(&path, ids).unwrap();
    for caption in &real.captions {
        assert_eq!(
            tokenizer.encode(&caption.text).unwrap(),
            caption.ids,
            "{:?}",
            caption.text
        );
    }
}

// ---- The tap ----

#[test]
fn the_streamed_tap_matches_the_transformers_golden() {
    let golden = golden();
    let config = Qwen3VlConfig::tiny_h3();

    // Config-drift guards. The tap is not the last hidden state, and the
    // fixture carries everything a real checkpoint has that the tap must not
    // touch: a later layer, the final norm, the language-model head and a
    // vision tower.
    assert_eq!(config.select_layers, vec![golden.tap_layer]);
    assert_eq!(config.vocab_size, golden.vocab_size);
    assert_eq!(
        golden.num_hidden_states,
        golden.tap_layer + 2,
        "embedding, the tapped layers and one more"
    );
    let has = |key: &str| golden.safetensors_keys.iter().any(|k| k == key);
    assert!(has(&format!(
        "model.language_model.layers.{}.mlp.down_proj.weight",
        golden.tap_layer
    )));
    assert!(has("model.language_model.norm.weight"));
    assert!(has("lm_head.weight"));
    assert!(
        golden
            .safetensors_keys
            .iter()
            .any(|k| k.starts_with("model.visual."))
    );

    let device = cpu_device();
    let trunk = StreamedTrunk::open(Path::new(ENCODER), config.clone()).expect("the trunk opens");
    let conditioner = H3Conditioner::new(trunk, tokenizer(&golden));
    let captions: Vec<&str> = golden.captions.iter().map(|c| c.text.as_str()).collect();
    let mut layers_done = Vec::new();
    let taps = conditioner
        .encode_captions(&captions, &device, &mut |done, total| {
            layers_done.push((done, total));
            Ok(())
        })
        .expect("the captions encode");
    assert_eq!(layers_done, vec![(1, 3), (2, 3), (3, 3)]);
    assert_eq!(taps.len(), golden.captions.len());

    let tol = 1e-4f32;
    let mut lengths = Vec::new();
    for (caption, tap) in golden.captions.iter().zip(taps) {
        // One row per token: no template, no padding, no truncation.
        assert_eq!(
            tap.dims().to_vec(),
            vec![1, caption.ids.len(), config.hidden_size]
        );
        assert_eq!(tap.dims().to_vec(), caption.tap_shape);
        lengths.push(caption.ids.len());
        let tap = flatten(tap);
        assert_stage(
            &format!("tap of {:?}", caption.text),
            &tap,
            &caption.tap,
            tol,
        );
        assert_eq!(argmax(&tap), argmax(&caption.tap), "{:?}", caption.text);
        let cos = cosine(&tap, &caption.tap);
        assert!(cos > 0.99999, "{:?}: cosine {cos}", caption.text);
    }
    lengths.dedup();
    assert!(lengths.len() > 2, "the captions differ in length");

    // The golden tells the tap from its neighbours: the state one layer
    // earlier, and the last layer's, are other tensors.
    let rows: Vec<Vec<i64>> = golden.captions.iter().map(|c| c.ids.clone()).collect();
    for other in [golden.tap_layer - 1, golden.tap_layer + 1] {
        let neighbour = Qwen3VlConfig {
            select_layers: vec![other],
            ..config.clone()
        };
        let trunk = StreamedTrunk::open(Path::new(ENCODER), neighbour).unwrap();
        let states = trunk.encode(&rows, &device, &mut no_progress()).unwrap();
        for (caption, state) in golden.captions.iter().zip(states) {
            let diff = max_abs_diff(&flatten(state), &caption.tap);
            assert!(
                diff > 1e-2,
                "hidden_states[{other}] is {diff:e} from the tap"
            );
        }
    }
}

/// Streaming changes when weights are resident, not the arithmetic: the same
/// kernels run on the same operands in the same order, so on the CPU backend
/// the two results are equal to the bit.
#[test]
fn the_streamed_encode_equals_the_resident_encoder_bit_for_bit() {
    let golden = golden();
    let config = Qwen3VlConfig::tiny_h3();
    let device = cpu_device();
    let rows: Vec<Vec<i64>> = golden.captions.iter().map(|c| c.ids.clone()).collect();

    let trunk = StreamedTrunk::open(Path::new(ENCODER), config.clone()).unwrap();
    let streamed = trunk.encode(&rows, &device, &mut no_progress()).unwrap();
    let resident = resident(ENCODER, config);
    for (row, tap) in rows.iter().zip(streamed) {
        assert_eq!(
            bits(&flatten(tap)),
            bits(&resident_tap(&resident, row)),
            "{row:?}"
        );
    }
}

/// Only the named rows of the embedding table are cast and uploaded. Every
/// row of the vocabulary, out of order and one of them repeated, is the one
/// the resident encoder looks up.
#[test]
fn every_embedding_row_is_the_one_the_resident_encoder_looks_up() {
    let config = Qwen3VlConfig {
        select_layers: vec![1],
        ..Qwen3VlConfig::tiny_h3()
    };
    let mut row: Vec<i64> = (0..config.vocab_size as i64).rev().collect();
    row.push(7);
    let rows = vec![row, vec![0], vec![config.vocab_size as i64 - 1]];
    let trunk = StreamedTrunk::open(Path::new(ENCODER), config.clone()).unwrap();
    let streamed = trunk
        .encode(&rows, &cpu_device(), &mut no_progress())
        .unwrap();
    let resident = resident(ENCODER, config);
    for (row, tap) in rows.iter().zip(streamed) {
        assert_eq!(bits(&flatten(tap)), bits(&resident_tap(&resident, row)));
    }
}

/// The int8 ConvRot text encoder, read through the snapshot loader one layer
/// at a time, against the same file loaded whole.
#[test]
fn the_streamed_encode_of_a_convrot_file_equals_the_resident_one() {
    let config = convrot_config();
    let device = cpu_device();
    assert!(needs_snapshot_loader(Path::new(CONVROT_ENCODER)).unwrap());
    let rows: Vec<Vec<i64>> = vec![
        vec![5, 17, 3, 88, 42, 0, 9, 61, 2],
        vec![92],
        vec![7, 7, 30, 1],
    ];

    let trunk = StreamedTrunk::open(Path::new(CONVROT_ENCODER), config.clone()).unwrap();
    let streamed: Vec<Vec<f32>> = trunk
        .encode(&rows, &device, &mut no_progress())
        .unwrap()
        .into_iter()
        .map(flatten)
        .collect();
    let resident = load_fp8_encoder(
        Qwen3VlEncoder::init(config.clone(), &device),
        Path::new(CONVROT_ENCODER),
        "text encoder",
        &device,
    )
    .unwrap();
    for (row, tap) in rows.iter().zip(&streamed) {
        assert_eq!(tap.len(), row.len() * config.hidden_size);
        assert_eq!(bits(tap), bits(&resident_tap(&resident, row)), "{row:?}");
    }

    // It is the int8 weights that were read: the float file they were
    // quantized from gives a nearby result, not the same one.
    let float = StreamedTrunk::open(Path::new(CONVROT_SOURCE), config).unwrap();
    let float = float.encode(&rows, &device, &mut no_progress()).unwrap();
    for (tap, float) in streamed.iter().zip(float) {
        let float = flatten(float);
        assert!(max_abs_diff(tap, &float) > 0.0);
        let cos = cosine(tap, &float);
        assert!(cos > 0.99, "cosine {cos}");
    }
}

/// The layout of the file on the GPU host: bf16 embedding and norms, int8
/// ConvRot projections, a vision tower, no final norm, and the repack's
/// metadata. Built from the tiny-convrot text encoder.
#[test]
fn the_streamed_encode_reads_the_layout_of_the_h3_repack() {
    let bytes = std::fs::read(CONVROT_ENCODER).unwrap();
    let source = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut bf16 = 0;
    for (name, view) in source.iter() {
        if name == "model.norm.weight" {
            continue;
        }
        if view.dtype() == Dtype::F32 && !name.ends_with("_scale") {
            // Truncated, not rounded: both readers below see the same file.
            let half: Vec<u8> = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| [c[2], c[3]])
                .collect();
            tensors.push((name.to_string(), Dtype::BF16, view.shape().to_vec(), half));
            bf16 += 1;
        } else {
            tensors.push((
                name.to_string(),
                view.dtype(),
                view.shape().to_vec(),
                view.data().to_vec(),
            ));
        }
    }
    assert!(bf16 > 0);
    assert!(tensors.iter().any(|(_, dtype, ..)| *dtype == Dtype::I8));
    assert!(tensors.iter().any(|(name, ..)| name.starts_with("visual.")));

    let dir = TempDir::new();
    let path = dir
        .0
        .join("qwen3vl_tiny_minimax_h3_int8_convrot.safetensors");
    let views: Vec<(&str, TensorView)> = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    let metadata = HashMap::from([(
        "minimax_h3_te".to_string(),
        r#"{"num_hidden_layers": 4, "output": "unnormalized_hidden_after_layer_4"}"#.to_string(),
    )]);
    safetensors::serialize_to_file(views, Some(metadata), &path).unwrap();

    let config = convrot_config();
    let device = cpu_device();
    let rows: Vec<Vec<i64>> = vec![vec![11, 4, 90, 33, 8], vec![60, 2]];
    let trunk = StreamedTrunk::open(&path, config.clone()).unwrap();
    let streamed = trunk.encode(&rows, &device, &mut no_progress()).unwrap();
    let resident = load_fp8_encoder(
        Qwen3VlEncoder::init(config, &device),
        &path,
        "text encoder",
        &device,
    )
    .unwrap();
    for (row, tap) in rows.iter().zip(streamed) {
        let tap = flatten(tap);
        assert!(tap.iter().all(|v| v.is_finite()));
        assert_eq!(bits(&tap), bits(&resident_tap(&resident, row)), "{row:?}");
    }
}

// ---- What the trunk reads, and when ----

/// The trunk draws the embedding, then each layer's eleven tensors while that
/// layer is the current one, each exactly once, and nothing else.
#[test]
fn the_trunk_asks_for_one_layer_at_a_time() {
    for (path, config, rows) in [
        (ENCODER, Qwen3VlConfig::tiny_h3(), vec![vec![1i64, 2, 3]]),
        (
            CONVROT_ENCODER,
            convrot_config(),
            vec![vec![4i64, 5], vec![6]],
        ),
    ] {
        let tap = config.num_layers();
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let snapshots = recording(load_fp8_snapshots(Path::new(path)).unwrap(), &log);
        let trunk = StreamedTrunk::from_snapshots(snapshots, config, path).unwrap();
        assert!(
            log.lock().unwrap().is_empty(),
            "opening draws nothing: {:?}",
            log.lock().unwrap()
        );

        let device = cpu_device();
        let events = Arc::clone(&log);
        trunk
            .encode(&rows, &device, &mut |done, _| {
                events.lock().unwrap().push(format!("layer {done} done"));
                Ok(())
            })
            .unwrap();

        let log = log.lock().unwrap().clone();
        let mut sections = log.split(|entry| entry.ends_with(" done"));
        let embedding = sections.next().unwrap();
        // The embedding is drawn first, before any layer.
        let (first, layer_0) = embedding.split_first().unwrap();
        assert!(first.ends_with("embed_tokens.weight"), "{path}: {first}");
        let mut per_layer = vec![layer_0.to_vec()];
        per_layer.extend(sections.map(<[String]>::to_vec));
        assert_eq!(per_layer.pop(), Some(Vec::new()), "nothing after the tap");
        assert_eq!(per_layer.len(), tap, "{path}");
        for (i, drawn) in per_layer.iter().enumerate() {
            assert_eq!(drawn.len(), 11, "{path} layer {i}: {drawn:?}");
            let mut distinct = drawn.clone();
            distinct.sort();
            distinct.dedup();
            assert_eq!(distinct.len(), 11, "{path} layer {i}: {drawn:?}");
            assert!(
                drawn
                    .iter()
                    .all(|name| name.contains(&format!("layers.{i}."))),
                "{path} layer {i}: {drawn:?}"
            );
        }
        assert!(
            !log.iter().any(|name| name.contains("visual")
                || name.contains("lm_head")
                || (name.contains("norm.weight") && !name.contains("layers."))
                || name.contains(&format!("layers.{tap}."))),
            "{path}: {log:?}"
        );
    }
}

/// A progress callback that fails stops the encode before the next layer is
/// read.
#[test]
fn a_failing_callback_stops_before_the_next_layer() {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let snapshots = recording(load_fp8_snapshots(Path::new(ENCODER)).unwrap(), &log);
    let trunk =
        StreamedTrunk::from_snapshots(snapshots, Qwen3VlConfig::tiny_h3(), ENCODER).unwrap();
    let error = trunk
        .encode(&[vec![1, 2]], &cpu_device(), &mut |done, _| {
            anyhow::ensure!(done < 2, "stopped after layer {done}");
            Ok(())
        })
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("stopped after layer 2"),
        "{error:#}"
    );
    let log = log.lock().unwrap();
    assert!(log.iter().any(|name| name.contains("layers.1.")));
    assert!(
        !log.iter().any(|name| name.contains("layers.2.")),
        "{log:?}"
    );
}

/// What cannot serve the tap is an error when the trunk is opened, from the
/// header alone, and not after hours of encoding.
#[test]
fn a_file_that_cannot_serve_the_tap_is_refused_before_any_tensor_is_read() {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let snapshots = || recording(load_fp8_snapshots(Path::new(ENCODER)).unwrap(), &log);
    let refused = |snapshots: Vec<PackTensor>, config: Qwen3VlConfig| -> String {
        match StreamedTrunk::from_snapshots(snapshots, config, ENCODER) {
            Ok(_) => panic!("the trunk opened"),
            Err(e) => format!("{e:#}"),
        }
    };

    // A tap past the file's last layer.
    let deep = Qwen3VlConfig {
        select_layers: vec![5],
        ..Qwen3VlConfig::tiny_h3()
    };
    let message = refused(snapshots(), deep);
    assert!(message.contains("layers.4."), "{message}");
    assert!(message.contains(ENCODER), "{message}");

    // One tensor of a tapped layer missing.
    let gone = "model.language_model.layers.1.self_attn.k_norm.weight";
    let mut without = snapshots();
    without.retain(|s| s.name != gone);
    let message = refused(without, Qwen3VlConfig::tiny_h3());
    assert!(
        message.contains("layers.1.self_attn.k_norm.weight"),
        "{message}"
    );

    // Another architecture.
    let wide = Qwen3VlConfig {
        intermediate_size: 128,
        ..Qwen3VlConfig::tiny_h3()
    };
    let message = refused(snapshots(), wide);
    assert!(message.contains("gate_proj.weight"), "{message}");
    assert!(
        message.contains("[64, 32]") && message.contains("[128, 32]"),
        "{message}"
    );

    // H3 taps one layer; Krea 2's twelve-layer stack is not this type's.
    let message = refused(snapshots(), Qwen3VlConfig::tiny());
    assert!(message.contains("one"), "{message}");

    assert!(log.lock().unwrap().is_empty(), "{:?}", log.lock().unwrap());

    // The file's integers are never read as weights: a layer stored as plain
    // int8, without a ConvRot marker, is refused by the loader.
    let dir = TempDir::new();
    let bytes = std::fs::read(CONVROT_ENCODER).unwrap();
    let source = SafeTensors::deserialize(&bytes).unwrap();
    let views: Vec<(String, TensorView)> = source
        .iter()
        .filter(|(name, _)| !name.ends_with("layers.0.mlp.up_proj.comfy_quant"))
        .map(|(name, view)| {
            (
                name.to_string(),
                TensorView::new(view.dtype(), view.shape().to_vec(), view.data()).unwrap(),
            )
        })
        .collect();
    let path = dir.0.join("unmarked.safetensors");
    safetensors::serialize_to_file(views, None, &path).unwrap();
    let error = match StreamedTrunk::open(&path, convrot_config()) {
        Ok(_) => panic!("an unmarked int8 weight was accepted"),
        Err(e) => format!("{e:#}"),
    };
    assert!(error.contains("layers.0.mlp.up_proj.weight"), "{error}");
}

#[test]
fn token_rows_outside_the_vocabulary_are_refused() {
    let trunk = StreamedTrunk::open(Path::new(ENCODER), Qwen3VlConfig::tiny_h3()).unwrap();
    let device = cpu_device();
    for (rows, needle) in [
        (vec![vec![1i64, 2], vec![]], "no tokens"),
        (vec![vec![1i64, 310]], "310"),
        (vec![vec![-1i64]], "-1"),
    ] {
        let error = trunk
            .encode(&rows, &device, &mut no_progress())
            .unwrap_err();
        assert!(format!("{error:#}").contains(needle), "{error:#}");
    }
    assert!(
        trunk
            .encode(&[], &device, &mut no_progress())
            .unwrap()
            .is_empty()
    );
}

// ---- The cache key ----

#[test]
fn h3_cache_entries_cannot_collide_with_krea_2s() {
    let real = h3_encoder_fingerprint(&Qwen3VlConfig::h3_32b());
    let tiny = h3_encoder_fingerprint(&Qwen3VlConfig::tiny_h3());
    assert_eq!(real, "h3-h5120-tap50-enc32-v1");
    assert_eq!(tiny, "h3-h32-tap3-enc32-v1");
    for variant in [
        ModelVariant::Krea2,
        ModelVariant::Krea2Turbo,
        ModelVariant::TinyKrea2,
    ] {
        for max_length in [3, 16, 50, 512] {
            let krea = encoder_fingerprint(variant, max_length);
            assert!(!krea.starts_with("h3-"), "{krea}");
            assert_ne!(krea, real);
            assert_ne!(krea, tiny);
        }
    }
    // `{fingerprint}.empty.cond.safetensors` is the shared empty-caption
    // entry, so no fingerprint may end in `empty` (see `dataset.rs`).
    assert!(!real.ends_with("empty") && !tiny.ends_with("empty"));
}

//! MOSS-Image's caption conditioner against its transformers reference
//! (#236).
//!
//! `just qwen35-reference` writes a tiny tokenizer, a tiny sharded
//! `text_encoder/` folder and, per caption, the token ids under the real chat
//! template and the model's `last_hidden_state`. `just moss-tokenizer-reference`
//! writes `moss_cond_real_ids.json`, the same captions under the real
//! tokenizer; `tests/qwen35_real.rs` reads that one against the real file.
//! What the streamed encode holds in memory is measured in
//! `tests/moss_cond_residency.rs`.

mod common;
#[path = "common/qwen35.rs"]
mod fixture;

use anyhow::Result;
use burn::tensor::Tensor;
use burn::tensor::{bf16, f16};
use burn_store::bridge;
use burn_store::burn_pack::Tensor as PackTensor;
use common::{assert_stage, cosine};
use fixture::{
    ENCODER, TempDir, Tensors, bits, checkpoint, flatten, golden, resident, row, shards,
};
use loractl_core::cpu_device;
use loractl_core::fp8::{e4m3fn_lut, load_fp8_snapshots};
use loractl_core::moss_cond::{
    MAX_TOKENS, MossConditioner, MossTokenIds, MossTokenizer, StreamedTrunk,
    moss_encoder_fingerprint, moss_prompt,
};
use loractl_core::qwen35::Qwen35Config;
use safetensors::tensor::{Dtype, TensorView};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const GOLDEN: &str = include_str!("fixtures/moss_cond_tiny_golden.json");
const REAL_IDS: &str = include_str!("fixtures/moss_cond_real_ids.json");
const TOKENIZER: &str = "tests/fixtures/tiny-qwen35/tokenizer/tokenizer.json";

#[derive(Deserialize)]
struct Golden {
    special_ids: BTreeMap<String, u32>,
    captions: Vec<Caption>,
    truncated: Truncated,
}

#[derive(Deserialize)]
struct Caption {
    text: String,
    ids: Vec<i64>,
}

#[derive(Deserialize)]
struct Truncated {
    unit: String,
    times: usize,
    len: usize,
    last: i64,
    sha256: String,
}

fn parse(json: &str) -> Golden {
    serde_json::from_str(json).unwrap()
}

fn special_ids(golden: &Golden) -> MossTokenIds {
    MossTokenIds {
        endoftext: golden.special_ids["<|endoftext|>"],
        im_start: golden.special_ids["<|im_start|>"],
        im_end: golden.special_ids["<|im_end|>"],
        think: golden.special_ids["<think>"],
    }
}

fn tokenizer() -> MossTokenizer {
    MossTokenizer::from_file(Path::new(TOKENIZER), special_ids(&parse(GOLDEN))).unwrap()
}

fn open(path: &Path) -> Result<StreamedTrunk> {
    StreamedTrunk::open(path, Qwen35Config::tiny())
}

fn refusal<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("this must be refused"),
        Err(e) => format!("{e:#}"),
    }
}

/// Token rows of several lengths, two of them equal.
fn rows() -> Vec<Vec<i64>> {
    let row = |len: i64, seed: i64| (0..len).map(|i| (i * 37 + seed) % 320).collect();
    vec![row(5, 1), row(70, 2), row(1, 3), row(5, 319)]
}

fn encode(trunk: &StreamedTrunk, rows: &[Vec<i64>]) -> Vec<Vec<f32>> {
    let out = trunk.encode(rows, &cpu_device(), &mut |_, _| Ok(()));
    out.unwrap().into_iter().map(flatten).collect()
}

fn all_bits(states: &[Vec<f32>]) -> Vec<Vec<u32>> {
    states.iter().map(|s| bits(s)).collect()
}

// ---- Template and tokens ----

#[test]
fn captions_tokenize_to_the_reference_ids() {
    let golden = parse(GOLDEN);
    let tokenizer = tokenizer();
    for caption in &golden.captions {
        let ids = tokenizer.encode(&caption.text).unwrap();
        assert_eq!(ids, caption.ids, "{:?}", caption.text);
    }
    // The template is in the ids: im_start first, an open think block last.
    let id = |token: &str| i64::from(golden.special_ids[token]);
    for Caption { ids, .. } in &golden.captions {
        assert_eq!(ids[0], id("<|im_start|>"));
        assert_eq!(ids[ids.len() - 2], id("<think>"));
        assert!(!ids.contains(&id("</think>")));
    }
}

/// The caption loses what Python's `str.strip` takes, which is more than
/// Rust's `str::trim` does.
#[test]
fn the_caption_is_stripped_like_jinja_trims_it() {
    assert_eq!(
        moss_prompt(" \n\u{3000}\x1ca \x1f b\x1f\t"),
        "<|im_start|>user\na \x1f b<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    let golden = parse(GOLDEN);
    let padded = &golden.captions[2];
    assert!(padded.text.ends_with("\x1f\n") && padded.text.starts_with(" \n\t"));
    let tokenizer = tokenizer();
    let bare = tokenizer.encode("a fox in the snow").unwrap();
    assert_eq!(bare, padded.ids, "upstream's ids are the bare caption's");
}

#[test]
fn a_long_caption_is_cut_to_its_first_4096_tokens() {
    let want = parse(GOLDEN).truncated;
    let ids = tokenizer().encode(&want.unit.repeat(want.times)).unwrap();
    assert_eq!((ids.len(), want.len), (MAX_TOKENS, MAX_TOKENS));
    assert_eq!(*ids.last().unwrap(), want.last, "the template's end is cut");
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| (i as u32).to_le_bytes()).collect();
    assert_eq!(format!("{:x}", Sha256::digest(bytes)), want.sha256);
}

/// The real tokenizer's ids are the constants a run checks for.
#[test]
fn the_expected_special_ids_are_the_real_tokenizers() {
    let real = parse(REAL_IDS);
    assert_eq!(special_ids(&real), MossTokenIds::QWEN35_9B);
    let vocab = Qwen35Config::qwen35_9b().vocab_size as i64;
    assert!(
        real.captions
            .iter()
            .flat_map(|c| &c.ids)
            .all(|&i| i < vocab)
    );
}

#[test]
fn a_tokenizer_with_other_special_ids_is_refused() {
    let path = Path::new(TOKENIZER);
    let ids = special_ids(&parse(GOLDEN));
    // Each of the four is checked.
    let wrong = [
        (
            "<|endoftext|>",
            MossTokenIds {
                endoftext: 7,
                ..ids
            },
        ),
        ("<|im_start|>", MossTokenIds { im_start: 7, ..ids }),
        ("<|im_end|>", MossTokenIds { im_end: 7, ..ids }),
        ("<think>", MossTokenIds { think: 7, ..ids }),
    ];
    for (token, ids) in wrong {
        let message = refusal(MossTokenizer::from_file(path, ids));
        assert!(
            message.contains(&format!("maps {token} to id")),
            "{message}"
        );
    }
    // A Qwen3 tokenizer without the token at all.
    let dir = TempDir::new();
    let without = dir.0.join("tokenizer.json");
    let text = std::fs::read_to_string(path).unwrap();
    std::fs::write(&without, text.replace("\"<think>\"", "\"<thing>\"")).unwrap();
    let message = refusal(MossTokenizer::from_file(&without, ids));
    assert!(message.contains("has no <think> token"), "{message}");
}

// ---- The encode ----

#[test]
fn captions_condition_like_transformers() {
    let golden_ids = parse(GOLDEN);
    let states = golden();
    let trunk = open(Path::new(ENCODER)).unwrap();
    let conditioner = MossConditioner::new(trunk, tokenizer());
    let captions: Vec<&str> = golden_ids
        .captions
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    let mut progress = Vec::new();
    let out: Vec<Tensor<3>> = conditioner
        .encode_captions(&captions, &cpu_device(), &mut |done, total| {
            progress.push((done, total));
            Ok(())
        })
        .unwrap();
    assert_eq!(progress, [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
    assert_eq!(out.len(), captions.len());
    for (i, out) in out.into_iter().enumerate() {
        // One state per token of the templated caption: nothing is sliced.
        assert_eq!(out.dims(), [1, golden_ids.captions[i].ids.len(), 32]);
        let (shape, want) = &states[&format!("caption{i}")];
        assert_eq!(out.dims().to_vec(), *shape);
        let got = flatten(out);
        assert_stage(&format!("caption {i}"), &got, want, 1e-4);
        assert!(cosine(&got, want) > 0.999_999);
    }
}

#[test]
fn the_streamed_encode_is_the_resident_trunks_bit_for_bit() {
    let rows = rows();
    let streamed = encode(&open(Path::new(ENCODER)).unwrap(), &rows);
    let trunk = resident();
    let whole: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| flatten(trunk.forward(row(r))))
        .collect();
    assert_eq!(all_bits(&streamed), all_bits(&whole));
    // A caption's encoding does not depend on its company.
    let alone = encode(&open(Path::new(ENCODER)).unwrap(), &rows[1..2]);
    assert_eq!(bits(&alone[0]), bits(&streamed[1]));
}

/// Every tensor is read once, a layer's only after the layer before it has
/// run.
#[test]
fn layers_are_read_one_at_a_time_in_order() {
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let snapshots: Vec<PackTensor> = shards()
        .iter()
        .flat_map(|file| load_fp8_snapshots(file).unwrap())
        .map(|snapshot| {
            let (log, name) = (Arc::clone(&log), snapshot.name.clone());
            let (dtype, shape) = (snapshot.dtype, snapshot.shape.clone());
            bridge::deferred(name.clone(), dtype, shape, None, move || {
                log.lock().unwrap().push(name.clone());
                bridge::to_data(&snapshot)
            })
        })
        .collect();
    let config = Qwen35Config::tiny();
    let trunk = StreamedTrunk::from_snapshots(snapshots, config.clone(), "the log").unwrap();
    assert!(log.lock().unwrap().is_empty(), "opening reads no data");

    let mut read = Vec::new();
    let seen = Arc::clone(&log);
    trunk
        .encode(&rows(), &cpu_device(), &mut |_, _| {
            read.push(std::mem::take(&mut *seen.lock().unwrap()));
            Ok(())
        })
        .unwrap();
    assert_eq!(read[0].remove(0), "language_model.embed_tokens.weight");
    for (i, names) in read.iter_mut().enumerate() {
        names.sort();
        let tensors = config.layer_tensors(config.layer_kind(i)).into_iter();
        let mut want: Vec<String> = tensors
            .map(|(name, _)| format!("language_model.layers.{i}.{name}"))
            .collect();
        want.sort();
        assert_eq!(*names, want, "read before layer {i} had run");
    }
    assert_eq!(*log.lock().unwrap(), ["language_model.norm.weight"]);
}

#[test]
fn an_error_from_the_callback_stops_the_encode() {
    let trunk = open(Path::new(ENCODER)).unwrap();
    let mut calls = 0;
    let message = refusal(trunk.encode(&rows(), &cpu_device(), &mut |done, _| {
        calls += 1;
        anyhow::ensure!(done < 2, "stopped");
        Ok(())
    }));
    assert_eq!((calls, message.as_str()), (2, "stopped"));
}

#[test]
fn rows_the_trunk_cannot_run_are_refused() {
    let trunk = open(Path::new(ENCODER)).unwrap();
    let run = |rows: &[Vec<i64>]| trunk.encode(rows, &cpu_device(), &mut |_, _| Ok(()));
    assert!(run(&[]).unwrap().is_empty());
    assert!(refusal(run(&[vec![1], vec![]])).contains("caption 1 has no tokens"));
    for id in [320, -1] {
        let message = refusal(run(&[vec![1, id]]));
        assert!(
            message.contains(&format!("token id {id}, outside")),
            "{message}"
        );
    }
}

// ---- Checkpoint layouts ----

/// The fixture's tensors under ComfyUI's names, with the heads its file adds.
fn comfy(tensors: &Tensors) -> Tensors {
    let mut out: Tensors = tensors
        .iter()
        .map(|(name, tensor)| (format!("model.{name}"), tensor.clone()))
        .collect();
    out.insert("lm_head.weight".into(), (vec![2, 2], vec![0.5; 4]));
    out.insert("mtp.fc.weight".into(), (vec![2, 2], vec![0.5; 4]));
    out
}

type Raw = (Vec<usize>, Dtype, Vec<u8>);

fn raw(tensors: &Tensors, dtype: Dtype) -> BTreeMap<String, Raw> {
    let bytes = |values: &[f32]| -> Vec<u8> {
        match dtype {
            Dtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Dtype::F16 => values
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                .collect(),
            Dtype::BF16 => values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect(),
            other => panic!("{other:?}"),
        }
    };
    tensors
        .iter()
        .map(|(name, (shape, values))| (name.clone(), (shape.clone(), dtype, bytes(values))))
        .collect()
}

fn write(path: &Path, tensors: &BTreeMap<String, Raw>) {
    let views = tensors.iter().map(|(name, (shape, dtype, data))| {
        let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).unwrap();
}

fn written(dir: &TempDir, tensors: &BTreeMap<String, Raw>) -> PathBuf {
    let path = dir.0.join("text_encoder.safetensors");
    write(&path, tensors);
    path
}

#[test]
fn comfyuis_single_file_loads_in_every_float_dtype() {
    let dir = TempDir::new();
    let rows = rows();
    let reference = encode(&open(Path::new(ENCODER)).unwrap(), &rows);
    let tensors = checkpoint();
    let path = written(&dir, &raw(&comfy(&tensors), Dtype::F32));
    assert_eq!(
        all_bits(&encode(&open(&path).unwrap(), &rows)),
        all_bits(&reference)
    );

    for dtype in [Dtype::BF16, Dtype::F16] {
        let path = written(&dir, &raw(&comfy(&tensors), dtype));
        let half = all_bits(&encode(&open(&path).unwrap(), &rows));
        // The half weights, widened by hand and stored as f32.
        let round = |v: f32| match dtype {
            Dtype::BF16 => bf16::from_f32(v).to_f32(),
            _ => f16::from_f32(v).to_f32(),
        };
        let mut widened = tensors.clone();
        for (_, values) in widened.values_mut() {
            values.iter_mut().for_each(|v| *v = round(*v));
        }
        let path = written(&dir, &raw(&widened, Dtype::F32));
        assert_eq!(half, all_bits(&encode(&open(&path).unwrap(), &rows)));
        assert_ne!(half, all_bits(&reference), "{dtype:?} does round");
    }
}

#[test]
fn scaled_fp8_weights_are_dequantized() {
    let dir = TempDir::new();
    let rows = rows();
    let lut = e4m3fn_lut();
    let scale = 0.01f32;
    let mut plain = comfy(&checkpoint());
    let mut packed = raw(&plain, Dtype::F32);
    for name in [
        "embed_tokens",
        "layers.0.linear_attn.in_proj_qkv",
        "layers.3.mlp.up_proj",
    ] {
        let name = format!("model.language_model.{name}.weight");
        let (shape, values) = plain.get_mut(&name).unwrap();
        // Any finite bytes will do.
        let bytes: Vec<u8> = (0..values.len()).map(|i| (i * 31 % 0x7e) as u8).collect();
        for (value, &byte) in values.iter_mut().zip(&bytes) {
            *value = lut[byte as usize] * scale;
        }
        packed.insert(name.clone(), (shape.clone(), Dtype::F8_E4M3, bytes));
        let scale = (vec![], Dtype::F32, scale.to_le_bytes().to_vec());
        packed.insert(format!("{name}_scale"), scale);
    }
    let path = written(&dir, &packed);
    let fp8 = encode(&open(&path).unwrap(), &rows);
    let path = written(&dir, &raw(&plain, Dtype::F32));
    assert_eq!(
        all_bits(&fp8),
        all_bits(&encode(&open(&path).unwrap(), &rows))
    );
}

#[test]
fn a_folder_an_index_and_an_unsharded_folder_all_open() {
    let rows = rows();
    let want = all_bits(&encode(&open(Path::new(ENCODER)).unwrap(), &rows));
    let index = Path::new(ENCODER).join("model.safetensors.index.json");
    assert_eq!(all_bits(&encode(&open(&index).unwrap(), &rows)), want);
    let dir = TempDir::new();
    let message = refusal(open(&dir.0));
    assert!(message.contains("neither"), "{message}");
    write(
        &dir.0.join("model.safetensors"),
        &raw(&checkpoint(), Dtype::F32),
    );
    assert_eq!(all_bits(&encode(&open(&dir.0).unwrap(), &rows)), want);
}

#[test]
fn a_broken_shard_index_is_refused() {
    let dir = TempDir::new();
    let index = dir.0.join("model.safetensors.index.json");
    let with = |map: &str| {
        std::fs::write(&index, format!("{{\"weight_map\": {map}}}")).unwrap();
        refusal(open(&dir.0))
    };
    assert!(with("{}").contains("names no files"));
    assert!(with(r#"{"a": "../b.safetensors"}"#).contains("not a plain file name"));
    assert!(with(r#"{"a": "absent.safetensors"}"#).contains("absent.safetensors"));
    // One of the two shards: the trunk is incomplete.
    let shard = &shards()[0];
    let name = shard.file_name().unwrap().to_str().unwrap();
    std::fs::copy(shard, dir.0.join(name)).unwrap();
    let message = with(&format!("{{\"a\": \"{name}\"}}"));
    assert!(message.contains("which the text trunk needs"), "{message}");
}

#[test]
fn a_checkpoint_that_is_not_exactly_the_trunk_is_refused() {
    let dir = TempDir::new();
    let base = raw(&checkpoint(), Dtype::F32);
    let layer = "language_model.layers.3.self_attn.q_norm.weight";
    let f32s = |n: usize| (vec![n], Dtype::F32, vec![0u8; 4 * n]);
    let refused = |edit: &dyn Fn(&mut BTreeMap<String, Raw>), want: &str| {
        let mut tensors = base.clone();
        edit(&mut tensors);
        let message = refusal(open(&written(&dir, &tensors)));
        assert!(message.contains(want), "{message}");
    };
    for name in [
        layer,
        "language_model.norm.weight",
        "language_model.embed_tokens.weight",
    ] {
        refused(
            &|t| drop(t.remove(name).unwrap()),
            &format!("has no '{name}'"),
        );
    }
    // A deeper trunk, a bias, a tensor of some other model.
    for name in [
        "layers.5.input_layernorm.weight",
        "layers.3.self_attn.q_proj.bias",
    ] {
        let name = format!("language_model.{name}");
        refused(&|t| drop(t.insert(name.clone(), f32s(32))), &name);
    }
    refused(
        &|t| drop(t.insert("transformer.h.0.weight".into(), f32s(4))),
        "'transformer.h.0.weight'",
    );
    refused(
        &|t| drop(t.insert(format!("model.{layer}"), f32s(24))),
        "twice",
    );
    refused(
        &|t| drop(t.insert(layer.into(), f32s(25))),
        "is [25], and this architecture needs [24]",
    );
    refused(
        &|t| drop(t.insert(layer.into(), (vec![24], Dtype::I8, vec![0; 24]))),
        "integer-quantized",
    );
    // Control: unedited, the same file opens.
    open(&written(&dir, &base)).unwrap();
}

#[test]
fn the_fingerprint_names_the_model() {
    assert_eq!(
        moss_encoder_fingerprint(&Qwen35Config::qwen35_9b()),
        "moss-h4096-l32-enc32-v1"
    );
}

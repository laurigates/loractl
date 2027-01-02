//! Opt-in checks of MOSS-Image's caption conditioner against the **real**
//! files (#236): MOSS-Image-Base's tokenizer, and its Qwen3.5-9B
//! `text_encoder/`.
//!
//! Gated behind the `qwen35-real` feature AND `#[ignore]`; nothing they read
//! is checked in.
//!
//! ```sh
//! just moss-tokenizer-reference   # 20 MB tokenizer, from GitHub
//! just test-moss-tokenizer-real   # the token ids
//!
//! just qwen35-real-reference      # text_encoder/ (18 GB) from Hugging Face
//! just test-qwen35-real           # the conditioning, one layer at a time
//! ```
//!
//! `LORACTL_QWEN35_TEXT_ENCODER` points the second test at another copy of
//! the same weights, such as ComfyUI's
//! `text_encoders/qwen3.5_9b_bf16.safetensors`.
#![cfg(feature = "qwen35-real")]

mod common;

use common::{cosine, max_abs_diff};
use loractl_core::cpu_device;
use loractl_core::moss_cond::{
    MAX_TOKENS, MossConditioner, MossTokenIds, MossTokenizer, StreamedTrunk,
};
use loractl_core::qwen35::Qwen35Config;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const REAL_IDS: &str = include_str!("fixtures/moss_cond_real_ids.json");
const TOKENIZER: &str = "tests/fixtures/qwen35-real/tokenizer.json";
const GOLDEN_JSON: &str = "tests/fixtures/qwen35_real_golden.json";
const GOLDEN_ST: &str = "tests/fixtures/qwen35_real_golden.safetensors";

fn need(path: &str, recipe: &str) {
    assert!(
        Path::new(path).exists(),
        "{path} is missing; generate it with:  just {recipe}"
    );
}

fn ids(value: &Value) -> Vec<i64> {
    let ids = value.as_array().unwrap().iter();
    ids.map(|id| id.as_i64().unwrap()).collect()
}

#[test]
#[ignore = "opt-in: needs the real tokenizer fetched by `just moss-tokenizer-reference`"]
fn real_moss_tokenizer_matches_transformers() {
    need(TOKENIZER, "moss-tokenizer-reference");
    let golden: Value = serde_json::from_str(REAL_IDS).unwrap();
    let digest = Sha256::digest(std::fs::read(TOKENIZER).unwrap());
    assert_eq!(
        format!("{digest:x}"),
        golden["tokenizer_sha256"].as_str().unwrap(),
        "{TOKENIZER} is not the file the ids were made with"
    );
    let tokenizer =
        MossTokenizer::from_file(Path::new(TOKENIZER), MossTokenIds::QWEN35_9B).unwrap();
    for caption in golden["captions"].as_array().unwrap() {
        let text = caption["text"].as_str().unwrap();
        assert_eq!(
            tokenizer.encode(text).unwrap(),
            ids(&caption["ids"]),
            "{text:?}"
        );
    }
    let cut = &golden["truncated"];
    let times = cut["times"].as_u64().unwrap() as usize;
    let got = tokenizer
        .encode(&cut["unit"].as_str().unwrap().repeat(times))
        .unwrap();
    assert_eq!(got.len(), MAX_TOKENS);
    let bytes: Vec<u8> = got.iter().flat_map(|&i| (i as u32).to_le_bytes()).collect();
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        cut["sha256"].as_str().unwrap()
    );
}

#[test]
#[ignore = "opt-in: needs the real text encoder and goldens produced by `just qwen35-real-reference` (18 GB, torch)"]
fn real_moss_conditioning_matches_transformers_golden() {
    for path in [GOLDEN_JSON, GOLDEN_ST] {
        need(path, "qwen35-real-reference");
    }
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(GOLDEN_JSON).unwrap()).unwrap();
    let path = |key: &str| PathBuf::from(golden[key].as_str().unwrap());
    let encoder = std::env::var_os("LORACTL_QWEN35_TEXT_ENCODER")
        .map_or_else(|| path("text_encoder"), PathBuf::from);

    let tokenizer = MossTokenizer::from_file(&path("tokenizer"), MossTokenIds::QWEN35_9B).unwrap();
    let caption = golden["caption"].as_str().unwrap();
    let want_ids = ids(&golden["ids"]);
    assert_eq!(tokenizer.encode(caption).unwrap(), want_ids);

    let trunk = StreamedTrunk::open(&encoder, Qwen35Config::qwen35_9b()).unwrap();
    let conditioner = MossConditioner::new(trunk, tokenizer);
    let start = std::time::Instant::now();
    let out = conditioner
        .encode_captions(&[caption], &cpu_device(), &mut |done, total| {
            eprintln!("layer {done}/{total} at {:.0?}", start.elapsed());
            Ok(())
        })
        .unwrap()
        .remove(0);
    assert_eq!(out.dims(), [1, want_ids.len(), 4096]);
    let got = out
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap();

    let bytes = std::fs::read(GOLDEN_ST).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let view = st.tensor("last_hidden_state").unwrap();
    let (values, _) = view.data().as_chunks::<4>();
    let want: Vec<f32> = values.iter().map(|b| f32::from_le_bytes(*b)).collect();

    // The maximum is reported, not bounded: no run has measured what 32 layers
    // of f32 rounding come to on the real weights.
    let cosine = cosine(&got, &want);
    eprintln!(
        "real conditioning: max|Δ| = {:e}, cosine = {cosine:.8}",
        max_abs_diff(&got, &want)
    );
    assert!(cosine > 0.9999, "cosine {cosine} must exceed 0.9999");
}

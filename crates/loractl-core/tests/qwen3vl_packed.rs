//! `encode_caption_packed` against `encode_captions`, on the tiny Krea 2
//! bundle: the trunk runs on live tokens only, the live conditioning is
//! unchanged, and the MMDiT cannot tell the two stacks apart.
//!
//! Comparisons are numerical, not bitwise: the matmul shapes differ.

mod common;

use burn::backend::NdArray;
use burn::tensor::backend::Backend;
use burn::tensor::{Distribution, Int, Tensor, TensorData};
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use common::max_abs_diff;
use loractl_core::config::{ModelConfig, ModelVariant, TargetSpec, TaskKind};
use loractl_core::mmdit::{Mmdit, MmditConfig, krea2_positions};
use loractl_core::qwen3vl::{Qwen3VlConditioner, Qwen3VlConfig, Qwen3VlEncoder};
use loractl_core::{DiffusionTrainer, TrainConfig, Trainer};
use std::path::{Path, PathBuf};

type B = NdArray;

const BUNDLE: &str = "tests/fixtures/tiny-krea2";
/// `TinyKrea2`'s `encoder_max_length`.
const MAX_LENGTH: usize = 16;
const TOL: f32 = 1e-5;

/// A temp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("loractl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn conditioner(tokenizer: &Path) -> Qwen3VlConditioner<B> {
    let mut encoder = Qwen3VlEncoder::<B>::init(Qwen3VlConfig::tiny(), &Default::default());
    let mut store = SafetensorsStore::from_file(format!("{BUNDLE}/text_encoder/model.safetensors"))
        .with_regex(Qwen3VlEncoder::<B>::load_filter())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let result = encoder.load_from(&mut store).expect("load text encoder");
    assert!(result.missing.is_empty(), "missing: {:?}", result.missing);
    Qwen3VlConditioner::new(encoder, tokenizer, MAX_LENGTH).expect("build conditioner")
}

fn bundle_conditioner() -> Qwen3VlConditioner<B> {
    conditioner(Path::new(&format!("{BUNDLE}/tokenizer/tokenizer.json")))
}

fn flatten<const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().into_vec::<f32>().unwrap()
}

fn ints(t: Tensor<B, 2, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().into_vec::<i64>().unwrap()
}

fn floats(le_bytes: &[u8]) -> Vec<f32> {
    let (words, _) = le_bytes.as_chunks::<4>();
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
}

/// `[1, l, n, d]` conditioning at position `i`, flattened.
fn at(cond: &Tensor<B, 4>, i: usize) -> Vec<f32> {
    flatten(cond.clone().narrow(1, i, 1))
}

/// Every comparison below rests on this: a NaN must not pass a tolerance.
#[test]
fn a_nan_on_either_side_is_not_a_match() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for (a, b) in [
        ([nan, 0.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.0, nan]),
        ([nan, nan], [nan, nan]),
        ([inf, 0.0], [inf, 0.0]),
    ] {
        let diff = max_abs_diff(&a, &b);
        assert!(diff.is_nan(), "{a:?} vs {b:?}: {diff}");
    }
}

#[test]
fn live_positions_match_the_padded_encode() {
    let c = bundle_conditioner();
    let device = Default::default();
    // The suffix takes 7 of the 16 positions under this tokenizer, so nine
    // words fill the caption budget and leave no padding.
    for (caption, live) in [
        ("", 7),
        ("a red fox", 10),
        ("a photo of a red fox green field blue", 16),
    ] {
        let (full, full_mask) = c.encode_captions(&[caption], &device).unwrap();
        let (packed, packed_mask) = c.encode_caption_packed(caption, &device).unwrap();
        assert_eq!(packed.dims(), full.dims(), "{caption:?}");
        let mask = ints(full_mask);
        assert_eq!(ints(packed_mask), mask, "{caption:?}: masks");
        assert_eq!(mask.iter().sum::<i64>(), live, "{caption:?}: live count");
        for (i, &m) in mask.iter().enumerate() {
            if m == 1 {
                let diff = max_abs_diff(&at(&packed, i), &at(&full, i));
                assert!(diff <= TOL, "{caption:?} position {i}: max|Δ| = {diff:e}");
            } else {
                assert!(
                    at(&packed, i).iter().all(|&v| v == 0.0),
                    "{caption:?} position {i}: padding must be zero"
                );
            }
        }
    }
}

/// The saving itself. The pad id is outside the embedding table here, so any
/// forward that is handed a pad token panics.
#[test]
fn the_trunk_never_sees_a_pad_token() {
    let dir = TempDir::new("packed-pad");
    let path = dir.0.join("tokenizer.json");
    let stub = std::fs::read_to_string(format!("{BUNDLE}/tokenizer/tokenizer.json")).unwrap();
    let far_pad = stub.replace("\"<|endoftext|>\": 1,", "\"<|endoftext|>\": 100000,");
    assert_ne!(far_pad, stub, "the pad entry must have been rewritten");
    std::fs::write(&path, far_pad).unwrap();
    let c = conditioner(&path);

    let device = Default::default();
    c.encode_caption_packed("a red fox", &device)
        .expect("the packed encode only embeds live tokens");
    let padded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        c.encode_captions(&["a red fox"], &device)
    }));
    assert!(padded.is_err(), "control: the padded encode embeds the pad");
}

/// What makes caches written by either encode interchangeable: the MMDiT's
/// prediction does not depend on conditioning at masked positions. Seeded
/// default init rather than the bundle's weights, whose small scale leaves the
/// prediction almost independent of the text.
#[test]
fn the_mmdit_ignores_conditioning_at_padded_positions() {
    let c = bundle_conditioner();
    let device = Default::default();
    B::seed(&device, 7);
    let config = MmditConfig::tiny_krea2();
    let model = Mmdit::<B>::init(config.clone(), &device);
    let (full, mask) = c.encode_captions(&["a red fox"], &device).unwrap();
    let (packed, _) = c.encode_caption_packed("a red fox", &device).unwrap();

    let (gh, gw) = (4, 4);
    let img = Tensor::<B, 3>::random(
        [1, gh * gw, config.channels * config.patch * config.patch],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let live = ints(mask.clone());
    let mask = Tensor::cat(vec![mask.float(), Tensor::ones([1, gh * gw], &device)], 1);
    let predict = |cond: Tensor<B, 4>| {
        flatten(model.forward(
            img.clone(),
            cond,
            Tensor::from_data(TensorData::from([0.5f32]), &device),
            krea2_positions(MAX_LENGTH, gh, gw, 1, &device),
            mask.clone(),
        ))
    };

    let want = predict(full.clone());
    let [_, _, n, d] = full.dims();
    let large = Tensor::<B, 4>::full([1, 1, n, d], 1.0e3, &device);
    let overwrite = |cond: Tensor<B, 4>, i: usize| {
        cond.slice_assign([0..1, i..i + 1, 0..n, 0..d], large.clone())
    };
    let padded = live.iter().enumerate().filter(|(_, m)| **m == 0);
    let garbage = padded.fold(full.clone(), |cond, (i, _)| overwrite(cond, i));

    for (what, cond) in [("zeros", packed), ("large values", garbage)] {
        let diff = max_abs_diff(&predict(cond), &want);
        assert!(diff <= TOL, "{what} at padded positions: max|Δ| = {diff:e}");
    }
    // Control: the same overwrite at a live position does change the output.
    let moved = max_abs_diff(&predict(overwrite(full, 0)), &want);
    assert!(moved > 100.0 * TOL, "live position 0: max|Δ| = {moved:e}");
}

/// The trainer's encode phase takes the packed path: padding reads back as
/// zeros from every conditioning entry it cached.
#[test]
fn the_encode_phase_caches_zeros_at_padded_positions() {
    let dir = TempDir::new("packed-train");
    let dataset = dir.0.join("dataset");
    std::fs::create_dir_all(&dataset).unwrap();
    for name in ["fox.png", "fox.txt", "sky.png", "sky.txt"] {
        std::fs::copy(
            format!("tests/fixtures/dataset-tiny/{name}"),
            dataset.join(name),
        )
        .unwrap();
    }
    let mut config = TrainConfig {
        steps: 1,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: BUNDLE.into(),
            variant: ModelVariant::TinyKrea2,
            ..ModelConfig::default()
        },
        ..TrainConfig::default()
    };
    config.lora.targets = vec![TargetSpec {
        pattern: r"blocks\.".into(),
        rank: None,
        alpha: None,
    }];
    config.dataset.path = dataset.clone();
    config.dataset.resolution = 32;
    config.output.dir = dir.0.join("out");
    std::fs::create_dir_all(&config.output.dir).unwrap();
    DiffusionTrainer.train(&config, &mut |_| {}).expect("train");

    let mut padded = 0;
    for entry in std::fs::read_dir(dataset.join(".loractl-cache")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let Ok(cond) = st.tensor("conditioning") else {
            continue; // a latent entry
        };
        let mask: Vec<f32> = floats(st.tensor("mask").unwrap().data());
        let cond = floats(cond.data());
        for (row, m) in cond.chunks(cond.len() / mask.len()).zip(&mask) {
            assert_eq!(row.iter().all(|&v| v == 0.0), *m == 0.0, "{path:?}");
            padded += usize::from(*m == 0.0);
        }
    }
    assert!(padded > 0, "no cached caption had padding");
}

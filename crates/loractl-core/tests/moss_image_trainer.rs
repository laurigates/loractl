//! MOSS-Image through the [`Trainer`] contract, offline: images and captions in,
//! a ComfyUI adapter out (#236).
//!
//! The denoiser is the tiny official-layout bundle of
//! `reference/moss_image_train_reference.py`; the text encoder and the VAE are
//! the fixtures of their own parity tests, whose widths it was made for. The
//! weights are random, so this says nothing about image quality. That the
//! training step itself is PyTorch's is pinned in `src/moss_image/tests.rs`.

use loractl_core::config::{
    BackendKind, ComputeConfig, DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OptimConfig,
    OutputConfig, Precision, Quant, TargetSpec, TaskKind,
};
use loractl_core::cpu_device;
use loractl_core::family::FamilyInfo;
use loractl_core::moss_cond::{MossConditioner, MossTokenIds, MossTokenizer, StreamedTrunk};
use loractl_core::moss_dit::DEFAULT_TARGETS;
use loractl_core::qwen35::Qwen35Config;
use loractl_core::{DiffusionTrainer, TrainConfig, TrainEvent, Trainer, read_metadata};
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const FIXTURES: &str = "tests/fixtures";

/// burn's RNG is process-global, so runs that are compared must not interleave.
static TRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let name = format!("loractl-moss-e2e-{tag}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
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

fn fixture(path: &str) -> PathBuf {
    Path::new(FIXTURES).join(path).canonicalize().unwrap()
}

/// Four images of one shape, and captions of four different lengths.
fn dataset(dir: &TempDir) -> PathBuf {
    let out = dir.0.join("dataset");
    std::fs::create_dir_all(&out).unwrap();
    let captions = [
        ("field", "a field"),
        ("fox", "a red fox that sits in the snow and looks at you"),
        ("sand", "sand"),
        ("sky", "a sky with two clouds"),
    ];
    for (name, caption) in captions {
        let image = fixture(&format!("dataset-tiny/{name}.png"));
        std::fs::copy(image, out.join(format!("{name}.png"))).unwrap();
        std::fs::write(out.join(format!("{name}.txt")), caption).unwrap();
    }
    out
}

fn config(dir: &TempDir, name: &str, steps: u64) -> TrainConfig {
    TrainConfig {
        steps,
        seed: 42,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: fixture("tiny-moss-image").to_str().unwrap().into(),
            variant: ModelVariant::TinyMossImage,
            text_encoder: Some(fixture("tiny-qwen35/text_encoder")),
            tokenizer: Some(fixture("tiny-qwen35/tokenizer/tokenizer.json")),
            vae: Some(fixture("tiny-flux2-vae/diffusers.safetensors")),
            ..Default::default()
        },
        lora: LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![TargetSpec {
                pattern: DEFAULT_TARGETS.into(),
                rank: None,
                alpha: None,
            }],
        },
        dataset: DatasetConfig {
            path: dir.0.join("dataset"),
            resolution: 32,
            batch_size: 2,
            ..Default::default()
        },
        optim: OptimConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..Default::default()
        },
        output: OutputConfig {
            dir: dir.0.join(name),
            name: "lora".into(),
            checkpoint_every: 0,
            sample_every: 0,
        },
        flow: FamilyInfo::of(ModelVariant::TinyMossImage).flow,
        ..Default::default()
    }
}

/// Train, and return the loss of every step and the adapter.
fn train(config: &TrainConfig) -> (Vec<f32>, PathBuf) {
    let mut losses = Vec::new();
    let adapter = DiffusionTrainer
        .train(config, &mut |event| {
            if let TrainEvent::Step { loss, .. } = event {
                losses.push(loss);
            }
        })
        .unwrap();
    (losses, adapter)
}

fn refusal(config: &TrainConfig) -> String {
    let err = DiffusionTrainer.train(config, &mut |_| {}).unwrap_err();
    format!("{err:#}")
}

/// Every tensor of a safetensors file: its dtype, shape and bytes.
fn tensors(path: &Path) -> BTreeMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)> {
    let bytes = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tensors = file.tensors().into_iter();
    tensors
        .map(|(k, v)| (k, (v.dtype(), v.shape().to_vec(), v.data().to_vec())))
        .collect()
}

fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len() as f32
}

/// Timesteps, noise and batches are functions of the seed and the step, so step
/// `n` of two runs sees the same data. A run whose learning rate is next to
/// nothing gives the loss of the untrained model on them.
#[test]
fn training_lowers_the_loss_in_every_memory_mode() {
    let _lock = lock();
    let dir = TempDir::new("modes");
    dataset(&dir);
    const STEPS: u64 = 16;

    let mut untrained = config(&dir, "untrained", STEPS);
    untrained.optim.lr = 1e-12;
    let (before, _) = train(&untrained);

    let checkpointed = ComputeConfig {
        grad_checkpointing: true,
        ..Default::default()
    };
    let quantized = |quant| ComputeConfig {
        quant,
        ..checkpointed
    };
    let modes = [
        ("plain", ComputeConfig::default()),
        ("checkpointed", checkpointed),
        ("int8", quantized(Quant::Int8)),
        ("int4", quantized(Quant::Int4)),
    ];
    let mut first = HashMap::new();
    for (mode, compute) in modes {
        let mut trained = config(&dir, mode, STEPS);
        trained.compute = compute;
        let (losses, adapter) = train(&trained);
        assert_eq!(losses.len(), STEPS as usize);
        assert!(losses.iter().all(|l| l.is_finite()), "{mode}: {losses:?}");
        let (late, late_before) = (mean(&losses[10..]), mean(&before[10..]));
        assert!(
            late < 0.9 * late_before,
            "{mode}: {late} after training, {late_before} without"
        );
        assert_accepted_by_comfyui(&adapter);
        first.insert(mode, losses[0]);
    }
    // The modes run one model, and quantization moves its loss a little.
    let plain = first["plain"];
    assert!((first["checkpointed"] - plain).abs() < 1e-5, "{first:?}");
    assert!((first["int8"] - plain).abs() < 0.01 * plain, "{first:?}");
    assert!((first["int4"] - plain).abs() < 0.05 * plain, "{first:?}");
    assert_ne!(first["int8"], plain, "nothing was quantized");
    assert_ne!(first["int4"], first["int8"]);
}

/// ComfyUI's own key maps, for the base with fused q/k/v and for the one with
/// separate ones, read every tensor of the file (`reference/moss_lora_keys_reference.py`).
fn assert_accepted_by_comfyui(adapter: &Path) {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("golden/moss_lora_keys.json")).unwrap();
    let suffixes: Vec<&str> = golden["suffixes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    let written: BTreeSet<String> = tensors(adapter).into_keys().collect();
    assert_eq!(written.len(), 3 * 6 * 3, "{written:?}");
    for base in ["fused", "split"] {
        let read: BTreeSet<String> = golden[base]
            .as_object()
            .unwrap()
            .keys()
            .flat_map(|key| suffixes.iter().map(move |suffix| format!("{key}{suffix}")))
            .collect();
        let unread: Vec<_> = written.difference(&read).collect();
        assert!(unread.is_empty(), "ComfyUI ({base}) ignores {unread:?}");
    }
}

#[test]
fn a_resumed_run_ends_where_an_uninterrupted_one_does() {
    let _lock = lock();
    let dir = TempDir::new("resume");
    dataset(&dir);
    for checkpointing in [false, true] {
        let tag = if checkpointing { "ckpt" } else { "plain" };
        let run = |name: String, steps| {
            let mut config = config(&dir, &name, steps);
            config.compute.grad_checkpointing = checkpointing;
            train(&config)
        };
        let (whole, in_one_go) = run(format!("{tag}-whole"), 6);
        let (start, _) = run(format!("{tag}-halves"), 3);
        let (rest, in_halves) = run(format!("{tag}-halves"), 6);
        assert_eq!(whole, [start, rest].concat());
        assert_eq!(tensors(&in_one_go), tensors(&in_halves), "{tag}");
        assert_accepted_by_comfyui(&in_halves);
    }
}

#[test]
fn the_adapter_says_what_it_was_trained_on_and_how() {
    let _lock = lock();
    let dir = TempDir::new("metadata");
    dataset(&dir);
    let (_, adapter) = train(&config(&dir, "out", 2));
    let meta = read_metadata(&adapter).unwrap();
    for (key, want) in [
        ("ss_base_model_version", "tiny-moss-image"),
        ("modelspec.architecture", "tiny-moss-image/lora"),
        // The model folder, not `transformer`.
        ("ss_sd_model_name", "tiny-moss-image"),
        ("ss_logit_mean", "1.09"),
        ("ss_logit_std", "0.95"),
        ("ss_discrete_flow_shift", "1"),
    ] {
        assert_eq!(meta.get(key), Some(want), "{key}");
    }
    let real = FamilyInfo::of(ModelVariant::MossImage);
    assert_eq!(real.base_model_version, "moss_image");
}

/// Captions keep their own lengths in the cache, and a warm cache needs neither
/// encoder.
#[test]
fn the_cache_holds_unpadded_captions_and_replaces_the_encoders() {
    let _lock = lock();
    let dir = TempDir::new("cache");
    let images = dataset(&dir);
    let (cold, _) = train(&config(&dir, "cold", 2));

    // What the encoders give for each caption on its own.
    let device = cpu_device();
    let files = &config(&dir, "", 1).model;
    let ids = MossTokenIds {
        endoftext: 300,
        im_start: 301,
        im_end: 302,
        think: 303,
    };
    let conditioner = MossConditioner::new(
        StreamedTrunk::open(files.text_encoder.as_ref().unwrap(), Qwen35Config::tiny()).unwrap(),
        MossTokenizer::from_file(files.tokenizer.as_ref().unwrap(), ids).unwrap(),
    );
    let cached: Vec<_> = std::fs::read_dir(images.join(".loractl-cache"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    let mut lengths = BTreeSet::new();
    for name in ["field", "fox", "sand", "sky"] {
        let caption = std::fs::read_to_string(images.join(format!("{name}.txt"))).unwrap();
        let want = conditioner
            .encode_captions(&[&caption], &device, &mut |_, _| Ok(()))
            .unwrap()
            .remove(0);
        let [_, tokens, width] = want.dims();
        let want: Vec<f32> = want.into_data().try_into_vec().unwrap();
        lengths.insert(tokens);

        let mut shapes = Vec::new();
        for path in &cached {
            let file = path.file_name().unwrap().to_str().unwrap();
            if !file.starts_with(&format!("{name}.")) {
                continue;
            }
            assert!(
                file.contains("moss-h32-l5-enc32-v1-flux2vae-p2x2-bn-enc32"),
                "{file}"
            );
            for (_, shape, bytes) in tensors(path).into_values() {
                if shape == [1, tokens, 1, width] {
                    let got = bytes.as_chunks::<4>().0.iter();
                    let got = got.map(|b| f32::from_le_bytes(*b));
                    let off = got.zip(&want).map(|(a, b)| (a - b).abs());
                    assert!(off.fold(0.0, f32::max) < 1e-5, "{name}: another caption");
                } else if shape == [1, tokens] {
                    assert!(bytes.iter().any(|&b| b != 0), "{name}: masked");
                }
                shapes.push(shape);
            }
        }
        shapes.sort();
        let all = [
            vec![1, 16, 2, 3],
            vec![1, tokens],
            vec![1, tokens, 1, width],
        ];
        let mut all = all.to_vec();
        all.sort();
        assert_eq!(shapes, all, "{name}");
    }
    assert_eq!(lengths.len(), 4, "{lengths:?}");

    let mut warm = config(&dir, "warm", 2);
    for file in [
        &mut warm.model.text_encoder,
        &mut warm.model.tokenizer,
        &mut warm.model.vae,
    ] {
        *file = Some("gone".into());
    }
    assert_eq!(train(&warm).0, cold);
}

/// The bundle's shards as one file, as ComfyUI's repack has them: q, k and v in
/// one matrix and no RoPE buffer.
fn comfyui_file(path: &Path) {
    let folder = fixture("tiny-moss-image/transformer");
    let mut state = BTreeMap::new();
    for part in ["00001-of-00002", "00002-of-00002"] {
        let shard = folder.join(format!("diffusion_pytorch_model-{part}.safetensors"));
        state.extend(tensors(&shard));
    }
    state.remove("rope.bands").unwrap();
    for layer in 0..3 {
        let parts: Vec<_> = ["q", "k", "v"]
            .iter()
            .map(|p| {
                state
                    .remove(&format!("layers.{layer}.proj.{p}.weight"))
                    .unwrap()
            })
            .collect();
        let rows = parts.iter().map(|(_, shape, _)| shape[0]).sum();
        let (dtype, columns) = (parts[0].0, parts[0].1[1]);
        let bytes = parts.into_iter().flat_map(|(_, _, bytes)| bytes).collect();
        let fused = (dtype, vec![rows, columns], bytes);
        state.insert(format!("layers.{layer}.proj.qkv.weight"), fused);
    }
    let views = state.iter().map(|(name, (dtype, shape, bytes))| {
        let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).unwrap();
}

/// The official folder of shards and ComfyUI's single file are one model, also
/// when the base is quantized while it loads.
#[test]
fn the_official_folder_and_a_comfyui_file_train_alike() {
    let _lock = lock();
    let dir = TempDir::new("layouts");
    dataset(&dir);
    let file = dir.0.join("moss_image_base_bf16.safetensors");
    comfyui_file(&file);
    for quant in [Quant::None, Quant::Int8] {
        let mut folder = config(&dir, &format!("folder-{quant:?}"), 2);
        folder.compute.quant = quant;
        let mut single = folder.clone();
        single.output.dir = dir.0.join(format!("single-{quant:?}"));
        single.model.denoiser = Some(file.clone());
        let (from_folder, _) = train(&folder);
        let (from_file, adapter) = train(&single);
        assert_eq!(from_folder, from_file, "{quant:?}");
        let meta = read_metadata(&adapter).unwrap();
        assert_eq!(
            meta.get("ss_sd_model_name"),
            Some("moss_image_base_bf16.safetensors")
        );
    }
}

#[test]
fn a_denoiser_folder_without_weights_or_with_integer_ones_is_refused_first() {
    let dir = TempDir::new("folders");
    let mut config = config(&dir, "out", 1);
    config.model.denoiser = Some(dir.0.clone());
    // No dataset exists, so getting as far as the encode would say so.
    let text = refusal(&config);
    assert!(
        text.contains("holds neither diffusion_pytorch_model.safetensors.index.json"),
        "{text}"
    );

    let weight = TensorView::new(safetensors::Dtype::I8, vec![1, 1], &[1]).unwrap();
    let path = dir.0.join("diffusion_pytorch_model.safetensors");
    safetensors::serialize_to_file([("layers.0.proj.o.weight", weight)], None, &path).unwrap();
    let text = refusal(&config);
    assert!(text.contains("compute.quant"), "{text}");
    assert!(!dir.0.join("out").exists());
}

/// Each refusal comes before any work and names the key to change.
#[test]
fn unsupported_settings_are_refused() {
    let dir = TempDir::new("refusals");
    let base = config(&dir, "out", 1);
    let check = |change: &dyn Fn(&mut TrainConfig), parts: &[&str]| {
        for variant in [ModelVariant::MossImage, ModelVariant::TinyMossImage] {
            let mut config = base.clone();
            config.model.variant = variant;
            change(&mut config);
            let text = refusal(&config);
            for part in parts {
                assert!(text.contains(part), "{text}");
            }
        }
    };
    check(
        &|c| {
            c.output.sample_every = 10;
            c.sample.prompts = vec!["a fox".into()];
        },
        &["output.sample_every", "MOSS-Image", "0"],
    );
    check(
        &|c| c.model.training_adapter = Some("a.safetensors".into()),
        &["model.training_adapter", "MOSS-Image", "remove it"],
    );
    check(
        &|c| {
            c.compute.backend = BackendKind::Wgpu;
            c.compute.precision = Precision::F16;
        },
        &["compute.precision", "MOSS-Image", "65,504", "to f32"],
    );
    check(
        &|c| {
            c.lora.dropout = 0.1;
            c.compute.grad_checkpointing = true;
        },
        &["lora.dropout: 0.0", "compute.grad_checkpointing"],
    );
    check(
        &|c| c.lora.targets.clear(),
        &["lora.targets", r"^layers\\.\\d+\\.proj\\."],
    );
    assert!(!dir.0.join("out").exists());
}

fn warnings_before_work(config: &TrainConfig) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut working = false;
    let _ = DiffusionTrainer.train(config, &mut |event| match event {
        TrainEvent::Warning { message } if !working => warnings.push(message),
        TrainEvent::Phase { .. } => working = true,
        _ => {}
    });
    warnings
}

/// `blocks\.` is the usual Krea 2 pattern. Here it matches the text refiner's
/// blocks alone.
#[test]
fn targets_that_miss_every_block_are_warned_about_and_still_train() {
    let _lock = lock();
    let dir = TempDir::new("targets");
    let mut config = config(&dir, "out", 1);
    let mut warned = |variant, pattern: &str| {
        config.model.variant = variant;
        config.lora.targets[0].pattern = pattern.into();
        let mut warnings = warnings_before_work(&config);
        warnings.retain(|w| w.contains("lora.targets"));
        warnings
    };
    let [warning] = &warned(ModelVariant::MossImage, r"blocks\.")[..] else {
        panic!("one warning");
    };
    for part in ["10 of MOSS-Image's 263", DEFAULT_TARGETS, "text_embedder"] {
        assert!(warning.contains(part), "{warning}");
    }
    for pattern in [DEFAULT_TARGETS, r"^layers\.41\.", r"proj"] {
        assert_eq!(warned(ModelVariant::MossImage, pattern), [""; 0]);
    }
    assert_eq!(warned(ModelVariant::Krea2, r"blocks\.27\."), [""; 0]);

    dataset(&dir);
    config.model.variant = ModelVariant::TinyMossImage;
    config.lora.targets[0].pattern = r"blocks\.".into();
    let (_, adapter) = train(&config);
    let names = tensors(&adapter);
    assert!(!names.is_empty());
    for name in names.keys() {
        assert!(name.contains("text_embedder"), "{name}");
    }
}

/// A copy of a checkpoint folder without its last shard, and that shard's name.
fn without_last_shard(from: &Path, to: &Path) -> String {
    std::fs::create_dir_all(to).unwrap();
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        std::fs::copy(&path, to.join(&name)).unwrap();
        if name.contains("-of-") {
            shards.push(name);
        }
    }
    shards.sort();
    let last = shards.pop().unwrap();
    assert!(!shards.is_empty());
    std::fs::remove_file(to.join(&last)).unwrap();
    last
}

#[test]
fn a_missing_denoiser_shard_is_reported_first() {
    let dir = TempDir::new("denoiser-shard");
    let mut config = config(&dir, "out", 1);
    let folder = dir.0.join("transformer");
    let missing = without_last_shard(&fixture("tiny-moss-image/transformer"), &folder);
    config.model.denoiser = Some(folder);
    // No dataset exists, so getting as far as the encode would say so.
    let text = refusal(&config);
    assert!(text.contains(&missing), "{text}");
    assert!(!dir.0.join("out").exists());
}

fn cached(images: &Path, kind: &str) -> usize {
    let Ok(entries) = std::fs::read_dir(images.join(".loractl-cache")) else {
        return 0;
    };
    entries
        .filter(|e| {
            let name = e.as_ref().unwrap().file_name();
            name.to_str()
                .unwrap()
                .ends_with(&format!(".{kind}.safetensors"))
        })
        .count()
}

/// The caption encode is the long part of a cold run, so a file that the run
/// needs after it is looked for before.
#[test]
fn missing_encoder_files_are_reported_before_the_caption_encode() {
    let _lock = lock();
    let dir = TempDir::new("encoder-files");
    let images = dataset(&dir);
    let whole = config(&dir, "out", 1);

    let mut no_vae = whole.clone();
    no_vae.model.vae = Some(dir.0.join("gone-vae.safetensors"));
    let text = refusal(&no_vae);
    assert!(text.contains("gone-vae.safetensors"), "{text}");
    assert!(text.contains("model.vae"), "{text}");
    assert_eq!(cached(&images, "cond"), 0, "captions were encoded");

    let mut no_shard = whole.clone();
    let folder = dir.0.join("text_encoder");
    let missing = without_last_shard(&fixture("tiny-qwen35/text_encoder"), &folder);
    no_shard.model.text_encoder = Some(folder);
    let text = refusal(&no_shard);
    assert!(text.contains(&missing), "{text}");
    assert_eq!(cached(&images, "cond"), 0, "captions were encoded");

    // With every latent cached, a new caption needs no VAE.
    train(&whole);
    std::fs::write(images.join("sky.txt"), "another sky").unwrap();
    train(&no_vae);
    assert_eq!(cached(&images, "cond"), 5);

    // One image more does.
    std::fs::copy(images.join("sky.png"), images.join("new.png")).unwrap();
    std::fs::write(images.join("new.txt"), "a new sky").unwrap();
    let text = refusal(&no_vae);
    assert!(text.contains("gone-vae.safetensors"), "{text}");
    assert_eq!(cached(&images, "cond"), 5, "captions were encoded");
}

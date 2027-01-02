//! Checkpoints whose weights are stored as integers (ComfyUI's int8 repacks)
//! are refused with an error naming the file, tensor and dtype, on every path
//! that loads one. The exception is a ConvRot layer of a denoiser or text
//! encoder, which is read (`tests/convrot.rs`). The files are the tiny-krea2
//! fixtures with some tensors rewritten.

use loractl_core::config::{
    DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OutputConfig, TargetSpec, TaskKind,
};
use loractl_core::cpu_device;
use loractl_core::fp8::load_fp8_snapshots;
use loractl_core::mmdit::{Mmdit, MmditConfig};
use loractl_core::training_adapter::merge_training_adapter;
use loractl_core::{DiffusionTrainer, PhaseName, Quant, TrainConfig, TrainEvent, Trainer};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const BUNDLE: &str = "tests/fixtures/tiny-krea2";
const SITE: &str = "blocks.0.attn.wq";

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

struct TempDir(PathBuf);

static SEQ: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "loractl-int-ckpt-{}-{}",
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

fn read(path: impl AsRef<Path>) -> Tensors {
    let bytes = std::fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    st.iter()
        .map(|(k, v)| {
            (
                k.to_string(),
                (v.dtype(), v.shape().to_vec(), v.data().to_vec()),
            )
        })
        .collect()
}

fn write(dir: &TempDir, name: &str, tensors: &Tensors) -> PathBuf {
    let path = dir.0.join(name);
    let views: Vec<(&str, TensorView)> = tensors
        .iter()
        .map(|(k, (d, s, b))| (k.as_str(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &path).unwrap();
    path
}

/// Rewrite the f32 tensor `key` as I8 of the same shape.
fn to_i8(tensors: &mut Tensors, key: &str) {
    let (dtype, _, bytes) = tensors.get_mut(key).unwrap_or_else(|| panic!("no {key}"));
    assert_eq!(*dtype, Dtype::F32);
    *bytes = bytes
        .chunks(4)
        .map(|c| (f32::from_le_bytes(c.try_into().unwrap()) * 127.0) as i8 as u8)
        .collect();
    *dtype = Dtype::I8;
}

/// The two tensors ComfyUI writes next to a quantized weight.
fn add_sidecars(tensors: &mut Tensors, site: &str, marker: &str) {
    let rows = tensors[&format!("{site}.weight")].1[0];
    tensors.insert(
        format!("{site}.weight_scale"),
        (
            Dtype::F32,
            vec![rows, 1],
            0.01f32.to_le_bytes().repeat(rows),
        ),
    );
    tensors.insert(
        format!("{site}.comfy_quant"),
        (Dtype::U8, vec![marker.len()], marker.as_bytes().to_vec()),
    );
}

/// Rewrite `{site}.weight` as scaled fp8, every element 1.0 with a scale of 1.
fn to_fp8(tensors: &mut Tensors, site: &str) {
    let (dtype, shape, bytes) = tensors.get_mut(&format!("{site}.weight")).unwrap();
    *dtype = Dtype::F8_E4M3;
    *bytes = vec![0x38; shape.iter().product()];
    tensors.insert(
        format!("{site}.weight_scale"),
        (Dtype::F32, vec![], 1f32.to_le_bytes().to_vec()),
    );
}

/// A rank-2 training adapter on one site.
fn lora_factors() -> Tensors {
    let f32s = |n: usize| 0.25f32.to_le_bytes().repeat(n);
    Tensors::from([
        (
            format!("{SITE}.lora_A.weight"),
            (Dtype::F32, vec![2, 64], f32s(128)),
        ),
        (
            format!("{SITE}.lora_B.weight"),
            (Dtype::F32, vec![64, 2], f32s(128)),
        ),
        // An integer alpha is a plain number, not a quantized weight.
        (
            format!("{SITE}.alpha"),
            (Dtype::I64, vec![1], 2i64.to_le_bytes().to_vec()),
        ),
    ])
}

/// The tiny denoiser with one weight stored as I8.
fn int8_denoiser(dir: &TempDir, marker: Option<&str>) -> PathBuf {
    let mut tensors = read(format!("{BUNDLE}/raw.safetensors"));
    to_i8(&mut tensors, &format!("{SITE}.weight"));
    if let Some(marker) = marker {
        add_sidecars(&mut tensors, SITE, marker);
    }
    write(dir, "int8.safetensors", &tensors)
}

/// A one-step run on the tiny bundle with a one-image dataset.
fn config(dir: &TempDir) -> TrainConfig {
    let dataset = dir.0.join("dataset");
    std::fs::create_dir_all(&dataset).unwrap();
    image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 9]))
        .save(dataset.join("a.png"))
        .unwrap();
    TrainConfig {
        steps: 1,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: std::fs::canonicalize(BUNDLE)
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            variant: ModelVariant::TinyKrea2,
            ..ModelConfig::default()
        },
        lora: LoraConfig {
            rank: 2,
            targets: vec![TargetSpec {
                pattern: r"blocks\.".into(),
                rank: None,
                alpha: None,
            }],
            ..LoraConfig::default()
        },
        dataset: DatasetConfig {
            path: dataset,
            resolution: 32,
            ..DatasetConfig::default()
        },
        output: OutputConfig {
            dir: dir.0.join("out"),
            ..OutputConfig::default()
        },
        ..TrainConfig::default()
    }
}

/// Runs `config` and returns its error and the events before it.
fn refused(config: &TrainConfig) -> (String, Vec<TrainEvent>) {
    let mut events = Vec::new();
    let err = DiffusionTrainer
        .train(config, &mut |e| events.push(e))
        .expect_err("the checkpoint must be refused");
    (format!("{err:#}"), events)
}

/// Suggestions that only apply to some files. `compute.quant` quantizes the
/// denoiser alone, and the VAE loader does not read fp8.
const FP8: &str = "scaled-fp8";
const QUANT: &str = "compute.quant";

/// The message names the file, tensor and dtype, and of the suggestions above
/// gives exactly `hints`.
fn assert_names_the_problem(message: &str, file: &str, tensor: &str, hints: &[&str]) {
    for expected in [file, tensor, "I8", "integer-quantized", "bf16, f16 or f32"] {
        assert!(message.contains(expected), "no {expected:?} in: {message}");
    }
    for hint in [FP8, QUANT] {
        assert_eq!(
            message.contains(hint),
            hints.contains(&hint),
            "{hint:?} in: {message}"
        );
    }
}

/// Refused before the run starts, with and without `compute.quant`. Without
/// sidecars the quantized load used to succeed and train on raw integers.
#[test]
fn an_int8_denoiser_is_refused_before_the_encode_phase() {
    for (quant, marker) in [
        (Quant::None, None),
        (Quant::Int8, None),
        (Quant::Int4, Some(r#"{"format":"int8_tensorwise"}"#)),
    ] {
        let dir = TempDir::new();
        let mut cfg = config(&dir);
        cfg.model.denoiser = Some(int8_denoiser(&dir, marker));
        cfg.compute.quant = quant;
        let (message, events) = refused(&cfg);
        assert_names_the_problem(
            &message,
            "int8.safetensors",
            "blocks.0.attn.wq.weight",
            &[FP8, QUANT],
        );
        assert_eq!(
            message.contains("int8_tensorwise"),
            marker.is_some(),
            "{message}"
        );
        assert!(!message.contains("Hadamard"), "{message}");
        assert!(events.is_empty(), "{quant:?}: {events:?}");
        assert!(!cfg.dataset.path.join(".loractl-cache").exists());
    }
}

/// The loaders check too, for callers that do not go through `train`.
#[test]
fn the_quantized_loader_refuses_an_int8_denoiser() {
    let dir = TempDir::new();
    let path = int8_denoiser(&dir, None);
    let device = cpu_device();
    let value = loractl_core::quant::quant_value(Quant::Int8).unwrap();
    let init =
        Mmdit::init(MmditConfig::tiny_krea2(), &device).into_quantized_chunked(value, 0, &device);
    let loaded = loractl_core::diffusion_trainer::load_quant_module(
        init,
        &path,
        &Mmdit::key_remap(),
        "MMDiT",
        value,
        0,
        None,
        &device,
        &mut |_| {},
    );
    let Err(err) = loaded else {
        panic!("raw integers must not be quantized");
    };
    assert_names_the_problem(
        &format!("{err:#}"),
        "int8.safetensors",
        "blocks.0.attn.wq.weight",
        &[FP8, QUANT],
    );
}

/// A ConvRot layer is read, wherever its marker puts the flag. The same weight
/// without the flag is plain int8, which is refused.
#[test]
fn a_convrot_layer_is_read_and_a_plain_int8_one_is_refused() {
    for (marker, read) in [
        (
            r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16}"#,
            true,
        ),
        (
            r#"{"format":"int8_tensorwise","params":{"convrot":true,"convrot_groupsize":16}}"#,
            true,
        ),
        (
            r#"{"format":"int8_tensorwise","convrot":false,"convrot_groupsize":16}"#,
            false,
        ),
        (
            r#"{"format":"int8_tensorwise","convrot_groupsize":16}"#,
            false,
        ),
    ] {
        let dir = TempDir::new();
        let mut cfg = config(&dir);
        cfg.model.denoiser = Some(int8_denoiser(&dir, Some(marker)));
        let result = DiffusionTrainer.train(&cfg, &mut |_| {});
        match (read, result) {
            (true, result) => {
                result.unwrap_or_else(|e| panic!("{marker}: {e:#}"));
            }
            (false, Ok(_)) => panic!("{marker}: plain int8 must be refused"),
            (false, Err(err)) => assert_names_the_problem(
                &format!("{err:#}"),
                "int8.safetensors",
                "blocks.0.attn.wq.weight",
                &[FP8, QUANT],
            ),
        }
    }
}

/// An integer weight that is not a ConvRot layer the reader can take is
/// refused before the run starts, by name: a marker that is not JSON or names
/// another format, a missing or mis-shaped scale, a group size that does not
/// divide the width.
#[test]
fn an_int8_weight_that_is_not_a_readable_convrot_layer_is_refused_by_name() {
    const CONVROT: &str = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16}"#;
    let scale = format!("{SITE}.weight_scale");
    type Edit<'a> = Box<dyn Fn(&mut Tensors) + 'a>;
    let cases: [(&str, Edit, &str); 6] = [
        ("not json", Box::new(|_| {}), "integer-quantized"),
        (
            r#"{"format":"int8_blockwise","convrot":true,"convrot_groupsize":16}"#,
            Box::new(|_| {}),
            "int8_blockwise",
        ),
        (
            CONVROT,
            Box::new(|t| {
                t.remove(&scale);
            }),
            "weight_scale",
        ),
        (
            CONVROT,
            Box::new(|t| t.get_mut(&scale).unwrap().1 = vec![64]),
            "[64, 1]",
        ),
        (
            CONVROT,
            Box::new(|t| t.get_mut(&scale).unwrap().0 = Dtype::I32),
            "F32",
        ),
        // No group size means 256, and the weight is 64 wide.
        (
            r#"{"format":"int8_tensorwise","convrot":true}"#,
            Box::new(|_| {}),
            "256",
        ),
    ];
    for (marker, edit, expected) in cases {
        let dir = TempDir::new();
        let mut tensors = read(format!("{BUNDLE}/raw.safetensors"));
        to_i8(&mut tensors, &format!("{SITE}.weight"));
        add_sidecars(&mut tensors, SITE, marker);
        edit(&mut tensors);
        let mut cfg = config(&dir);
        cfg.model.denoiser = Some(write(&dir, "int8.safetensors", &tensors));
        let (message, events) = refused(&cfg);
        for part in ["int8.safetensors", "blocks.0.attn.wq.weight", expected] {
            assert!(
                message.contains(part),
                "{marker}: no {part:?} in: {message}"
            );
        }
        assert!(events.is_empty(), "{marker}: {events:?}");
        assert!(!cfg.dataset.path.join(".loractl-cache").exists());
    }
}

/// Only the denoiser and the text encoder are read as ConvRot. A VAE or a
/// training adapter with such a layer is refused like any integer file.
#[test]
fn a_convrot_vae_or_training_adapter_is_still_refused() {
    const CONVROT: &str = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16}"#;
    let dir = TempDir::new();
    let mut vae = read(format!("{BUNDLE}/vae/diffusion_pytorch_model.safetensors"));
    to_i8(&mut vae, "decoder.conv_in.weight");
    add_sidecars(&mut vae, "decoder.conv_in", CONVROT);
    let mut cfg = config(&dir);
    cfg.model.vae = Some(write(&dir, "vae.safetensors", &vae));
    let (message, _) = refused(&cfg);
    assert_names_the_problem(&message, "vae.safetensors", "decoder.conv_in.weight", &[]);

    let mut adapter = lora_factors();
    let site = format!("{SITE}.lora_A");
    let key = format!("{site}.weight");
    to_i8(&mut adapter, &key);
    add_sidecars(&mut adapter, &site, CONVROT);
    let mut cfg = config(&dir);
    cfg.model.training_adapter = Some(write(&dir, "adapter.safetensors", &adapter));
    let (message, events) = refused(&cfg);
    assert_names_the_problem(&message, "adapter.safetensors", &key, &[FP8]);
    assert!(events.is_empty(), "{events:?}");
}

/// A file mixing fp8 and int8 weights gets the integer message, not the one
/// about a scale with no fp8 weight.
#[test]
fn a_mixed_fp8_and_int8_file_is_refused_as_integer() {
    let dir = TempDir::new();
    let mut tensors = read(format!("{BUNDLE}/turbo_fp8.safetensors"));
    let key = format!("{SITE}.weight");
    assert_eq!(tensors[&key].0, Dtype::F8_E4M3);
    tensors.get_mut(&key).unwrap().0 = Dtype::I8;
    let path = write(&dir, "mixed.safetensors", &tensors);
    let Err(err) = load_fp8_snapshots(&path) else {
        panic!("must be refused");
    };
    assert_names_the_problem(
        &format!("{err:#}"),
        "mixed.safetensors",
        &key,
        &[FP8, QUANT],
    );
}

/// The VAE and the text encoder load on a cache miss, so they are refused
/// there. The second encoder uses ComfyUI's `model.*` keys, which the load
/// filter would drop.
#[test]
fn an_int8_vae_or_text_encoder_is_an_error() {
    let dir = TempDir::new();
    let mut vae = read(format!("{BUNDLE}/vae/diffusion_pytorch_model.safetensors"));
    to_i8(&mut vae, "decoder.conv_in.weight");
    let mut cfg = config(&dir);
    cfg.model.vae = Some(write(&dir, "vae.safetensors", &vae));
    let (message, _) = refused(&cfg);
    assert_names_the_problem(&message, "vae.safetensors", "decoder.conv_in.weight", &[]);

    let stock = read(format!("{BUNDLE}/text_encoder/model.safetensors"));
    let comfy: Tensors = stock
        .iter()
        .map(|(k, v)| (k.replacen("language_model.", "model.", 1), v.clone()))
        .collect();
    for (mut tensors, prefix) in [(stock, "language_model"), (comfy, "model")] {
        let dir = TempDir::new();
        let key = format!("{prefix}.layers.0.mlp.down_proj.weight");
        to_i8(&mut tensors, &key);
        let mut cfg = config(&dir);
        cfg.model.text_encoder = Some(write(&dir, "encoder.safetensors", &tensors));
        let (message, _) = refused(&cfg);
        assert_names_the_problem(&message, "encoder.safetensors", &key, &[FP8]);
    }
}

/// The fp8 loaders give the advice for their own file too: `compute.quant` is
/// no way out for a text encoder or a training adapter.
#[test]
fn a_mixed_fp8_and_int8_encoder_or_adapter_is_not_told_to_set_compute_quant() {
    let dir = TempDir::new();
    let mut encoder = read(format!("{BUNDLE}/text_encoder/model.safetensors"));
    to_fp8(&mut encoder, "language_model.layers.0.mlp.up_proj");
    let key = "language_model.layers.0.mlp.down_proj.weight";
    to_i8(&mut encoder, key);
    let mut cfg = config(&dir);
    cfg.model.text_encoder = Some(write(&dir, "encoder.safetensors", &encoder));
    let (message, _) = refused(&cfg);
    assert_names_the_problem(&message, "encoder.safetensors", key, &[FP8]);

    let mut adapter = lora_factors();
    to_fp8(&mut adapter, &format!("{SITE}.lora_B"));
    let device = cpu_device();
    let mut mmdit = Mmdit::init(MmditConfig::tiny_krea2(), &device);
    let fp8 = write(&dir, "fp8.safetensors", &adapter);
    merge_training_adapter(&mut mmdit, &fp8, &device, &mut |_| {}).expect("fp8 factors merge");

    let key = format!("{SITE}.lora_A.weight");
    to_i8(&mut adapter, &key);
    let path = write(&dir, "adapter.safetensors", &adapter);
    let err = merge_training_adapter(&mut mmdit, &path, &device, &mut |_| {}).unwrap_err();
    assert_names_the_problem(&format!("{err:#}"), "adapter.safetensors", &key, &[FP8]);
}

/// An integer tensor that is not a `.weight` passes the header check. Aimed at
/// a float parameter it is a load error, where burn would panic.
#[test]
fn an_integer_tensor_in_a_float_parameter_is_an_error_not_a_panic() {
    let dir = TempDir::new();
    let mut tensors = read(format!("{BUNDLE}/raw.safetensors"));
    let key = "blocks.0.attn.qknorm.knorm.scale";
    to_i8(&mut tensors, key);
    let mut cfg = config(&dir);
    cfg.model.denoiser = Some(write(&dir, "scale.safetensors", &tensors));
    let (message, _) = refused(&cfg);
    assert!(message.contains(key), "{message}");
    assert!(message.contains("stores I8"), "{message}");
}

/// A full-precision denoiser with a tensor the model does not have (here a
/// baked-in LoRA) is refused, as the fp8 and quantized loaders already do.
#[test]
fn a_plain_denoiser_with_extra_tensors_is_refused() {
    let dir = TempDir::new();
    let mut tensors = read(format!("{BUNDLE}/raw.safetensors"));
    let extra = "blocks.0.attn.wq.lora_up.weight";
    tensors.insert(extra.into(), (Dtype::F32, vec![1], vec![0; 4]));
    let mut cfg = config(&dir);
    cfg.model.denoiser = Some(write(&dir, "extra.safetensors", &tensors));
    let (message, _) = refused(&cfg);
    assert!(message.contains(extra), "{message}");
    assert!(message.contains("does not consume"), "{message}");
}

/// An integer training adapter was merged as raw integers, scales ignored.
#[test]
fn an_int8_training_adapter_is_refused() {
    let dir = TempDir::new();
    let mut tensors = lora_factors();
    let device = cpu_device();
    let mut mmdit = Mmdit::init(MmditConfig::tiny_krea2(), &device);
    let float = write(&dir, "float.safetensors", &tensors);
    merge_training_adapter(&mut mmdit, &float, &device, &mut |_| {}).expect("float factors merge");

    let key = format!("{SITE}.lora_A.weight");
    to_i8(&mut tensors, &key);
    let path = write(&dir, "adapter.safetensors", &tensors);
    let err = merge_training_adapter(&mut mmdit, &path, &device, &mut |_| {}).unwrap_err();
    assert_names_the_problem(&format!("{err:#}"), "adapter.safetensors", &key, &[FP8]);

    // And up front in a run.
    let mut cfg = config(&dir);
    cfg.model.training_adapter = Some(path);
    let (message, events) = refused(&cfg);
    assert_names_the_problem(&message, "adapter.safetensors", &key, &[FP8]);
    assert!(events.is_empty(), "{events:?}");
}

/// Negative control: ComfyUI's scaled-fp8 files carry integer `comfy_quant`
/// markers and may bundle an integer vision tower, and still load.
#[test]
fn integer_markers_in_a_scaled_fp8_file_are_accepted() {
    let dir = TempDir::new();
    let mut tensors = read(format!("{BUNDLE}/turbo_fp8.safetensors"));
    let marker = br#"{"format":"float8_e4m3fn"}"#.to_vec();
    tensors.insert(
        format!("{SITE}.comfy_quant"),
        (Dtype::U8, vec![marker.len()], marker),
    );
    load_fp8_snapshots(&write(&dir, "fp8.safetensors", &tensors)).expect("loads");

    tensors.insert(
        "visual.patch_embed.weight".into(),
        (Dtype::I8, vec![1], vec![1]),
    );
    load_fp8_snapshots(&write(&dir, "visual.safetensors", &tensors)).expect("loads");

    let mut cfg = config(&dir);
    cfg.model.denoiser = Some(dir.0.join("fp8.safetensors"));
    let mut injected = false;
    DiffusionTrainer
        .train(&cfg, &mut |e| {
            injected |= matches!(
                e,
                TrainEvent::Phase {
                    name: PhaseName::Inject,
                    ..
                }
            );
        })
        .expect("trains");
    assert!(injected);
}

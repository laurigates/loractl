//! What a Krea 2 run does, pinned whole: every event in order, every cache file
//! and every exported file, by name, tensor layout, values and metadata.
//!
//! The other suites each assert one property of a run. This one exists for
//! changes that must not alter a run at all, such as moving code between the
//! trainer and a model family. It compares four runs of the tiny bundle against
//! `golden/krea2_pin.json`, which this crate recorded from itself; it is no
//! reference for correctness.
//!
//! Text, names and shapes must match exactly. Numbers may differ by [`TOL`],
//! because matrix kernels round differently between CPUs.
//!
//! `cargo test -p loractl-core --test krea2_pin -- --ignored` records it again.

use loractl_core::config::{
    ComputeConfig, DatasetConfig, FlowConfig, LoraConfig, ModelConfig, ModelVariant, OptimConfig,
    OutputConfig, Quant, SampleConfig, ShiftMode, TargetSpec, TaskKind,
};
use loractl_core::{DiffusionTrainer, TrainConfig, TrainEvent, Trainer};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/krea2_pin.json");

/// Relative tolerance on numbers.
const TOL: f64 = 1e-4;

/// Metadata that depends on the clock, the release, or the exact tensor bytes.
const VOLATILE: [&str; 6] = [
    "modelspec.date",
    "ss_training_started_at",
    "ss_training_finished_at",
    "ss_loractl_version",
    "sshs_model_hash",
    "sshs_legacy_hash",
];

fn config(root: &Path, out: &str) -> TrainConfig {
    TrainConfig {
        steps: 4,
        seed: 42,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: "tests/fixtures/tiny-krea2".into(),
            variant: ModelVariant::TinyKrea2,
            ..Default::default()
        },
        lora: LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![TargetSpec {
                pattern: r"blocks\.\d\.(attn\.w[qo]|mlp\.down)$".into(),
                rank: None,
                alpha: None,
            }],
        },
        dataset: DatasetConfig {
            path: root.join("dataset"),
            resolution: 32,
            // Of four images: a batch of three and a batch of one.
            batch_size: 3,
            ..Default::default()
        },
        optim: OptimConfig {
            lr: 0.001,
            ..Default::default()
        },
        output: OutputConfig {
            dir: root.join(out),
            name: "lora".into(),
            checkpoint_every: 2,
            sample_every: 0,
        },
        ..Default::default()
    }
}

/// Copies the checked-in images, whose bytes the cache file names depend on,
/// with captions that tag dropout can shorten.
fn write_dataset(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut images: Vec<PathBuf> = std::fs::read_dir("tests/fixtures/dataset-tiny")
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "png"))
        .collect();
    images.sort();
    let captions = [
        "red, square, flat",
        "blue, circle",
        "green, tall, gradient",
        "",
    ];
    assert_eq!(images.len(), captions.len());
    for (image, caption) in images.iter().zip(captions) {
        let copy = dir.join(image.file_name().unwrap());
        std::fs::copy(image, &copy).unwrap();
        std::fs::write(copy.with_extension("txt"), caption).unwrap();
    }
}

/// A LoRA on one base linear, to be merged into the frozen base.
fn write_training_adapter(path: &Path) {
    let factor: Vec<u8> = (0..2 * 64)
        .flat_map(|i| (((i * 7) % 17) as f32 / 8.0 - 1.0).to_le_bytes())
        .collect();
    let alpha = 2f32.to_le_bytes();
    let view = |shape: &[usize], data| {
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), data).unwrap()
    };
    let site = "diffusion_model.blocks.0.attn.wq";
    safetensors::serialize_to_file(
        [
            (format!("{site}.lora_A.weight"), view(&[2, 64], &factor)),
            (format!("{site}.lora_B.weight"), view(&[64, 2], &factor)),
            (format!("{site}.alpha"), view(&[], &alpha)),
        ],
        None,
        path,
    )
    .unwrap();
}

/// A tensor's layout and two sums of its values: the magnitudes, and one
/// weighted by position, which a reordering changes.
fn digest(view: &safetensors::tensor::TensorView<'_>) -> Value {
    let values: Vec<f64> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f64::from(f32::from_le_bytes(*c)))
        .collect();
    let magnitude: f64 = values.iter().map(|v| v.abs()).sum();
    let position: f64 = values
        .iter()
        .enumerate()
        .map(|(i, v)| v.abs() * (i % 97 + 1) as f64 / 97.0)
        .sum();
    json!({
        "dtype": format!("{:?}", view.dtype()),
        "shape": view.shape(),
        "magnitude": magnitude,
        "position": position,
    })
}

/// Every file of `dir`, by name: tensors and metadata of a safetensors file,
/// the mean pixel of an image.
fn files(dir: &Path) -> Value {
    let mut out = Map::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.ends_with(".png") {
            let image = image::open(&path).unwrap().to_rgb8();
            let sum: f64 = image.as_raw().iter().map(|&p| f64::from(p)).sum();
            out.insert(
                name,
                json!({
                    "size": [image.width(), image.height()],
                    "mean": sum / image.as_raw().len() as f64,
                }),
            );
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let tensors: Map<String, Value> = file
            .tensors()
            .iter()
            .map(|(key, view)| (key.clone(), digest(view)))
            .collect();
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        let mut metadata = Map::new();
        for (key, value) in header.metadata().iter().flatten() {
            if VOLATILE.contains(&key.as_str()) || key.ends_with("started_at") {
                continue;
            }
            // Nested JSON is compared as JSON, without its own timestamps.
            let mut value = serde_json::from_str(value).unwrap_or_else(|_| json!(value));
            for run in value.as_array_mut().into_iter().flatten() {
                if let Some(run) = run.as_object_mut() {
                    run.remove("started_at");
                }
            }
            metadata.insert(key.clone(), value);
        }
        out.insert(name, json!({ "tensors": tensors, "metadata": metadata }));
    }
    Value::Object(out)
}

fn train(root: &Path, config: &TrainConfig) -> Value {
    let mut events = Vec::new();
    DiffusionTrainer
        .train(config, &mut |event: TrainEvent| {
            let text = serde_json::to_string(&event).unwrap();
            let text = text.replace(&*root.to_string_lossy(), "<root>");
            events.push(serde_json::from_str::<Value>(&text).unwrap());
        })
        .expect("the run completes");
    json!({ "events": events, "files": files(&config.output.dir) })
}

/// The four runs, which between them take every branch of the trainer that
/// knows which model it trains.
fn record() -> Value {
    let root: PathBuf = std::env::temp_dir().join(format!("loractl-pin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    write_dataset(&root.join("dataset"));
    let adapter = root.join("assistant.safetensors");
    write_training_adapter(&adapter);

    let mut runs = Map::new();
    runs.insert("plain".into(), train(&root, &config(&root, "plain")));

    let mut resumed = config(&root, "plain");
    resumed.steps = 6;
    runs.insert("resumed".into(), train(&root, &resumed));

    let mut dropout = config(&root, "dropout");
    dropout.lora.dropout = 0.1;
    dropout.dataset.caption_dropout_rate = 0.3;
    dropout.dataset.caption_tag_dropout_rate = 0.5;
    dropout.dataset.caption_tag_dropout_variants = 2;
    dropout.model.checkpoint = Some("turbo_fp8.safetensors".into());
    dropout.flow = FlowConfig {
        shift_mode: ShiftMode::Resolution,
        ..Default::default()
    };
    dropout.output.sample_every = 2;
    dropout.sample = SampleConfig {
        prompts: vec!["red, circle".into()],
        steps: Some(2),
        ..Default::default()
    };
    runs.insert("dropout".into(), train(&root, &dropout));

    let mut int8 = config(&root, "int8");
    int8.compute = ComputeConfig {
        quant: Quant::Int8,
        grad_checkpointing: true,
        ..Default::default()
    };
    int8.model.training_adapter = Some(adapter);
    runs.insert("int8".into(), train(&root, &int8));

    let cache = files(&root.join("dataset/.loractl-cache"));
    std::fs::remove_dir_all(&root).unwrap();
    json!({ "runs": runs, "cache": cache })
}

/// Every place where `got` is not `want`, as `path: want -> got`.
fn differences(path: &str, want: &Value, got: &Value, out: &mut Vec<String>) {
    match (want, got) {
        (Value::Object(w), Value::Object(g)) => {
            for key in w.keys().chain(g.keys().filter(|k| !w.contains_key(*k))) {
                let (w, g) = (w.get(key), g.get(key));
                differences(
                    &format!("{path}/{key}"),
                    w.unwrap_or(&Value::Null),
                    g.unwrap_or(&Value::Null),
                    out,
                );
            }
        }
        (Value::Array(w), Value::Array(g)) if w.len() == g.len() => {
            for (i, (w, g)) in w.iter().zip(g).enumerate() {
                differences(&format!("{path}/{i}"), w, g, out);
            }
        }
        (Value::Number(w), Value::Number(g)) if w.is_f64() && g.is_f64() => {
            let (w, g) = (w.as_f64().unwrap(), g.as_f64().unwrap());
            if (w - g).abs() > TOL * w.abs().max(1e-6) {
                out.push(format!("{path}: {w} -> {g}"));
            }
        }
        _ if want == got => {}
        _ => out.push(format!("{path}: {want} -> {got}")),
    }
}

#[test]
fn a_krea2_run_is_unchanged() {
    let want: Value = serde_json::from_str(&std::fs::read_to_string(GOLDEN).unwrap()).unwrap();
    let mut out = Vec::new();
    differences("", &want, &record(), &mut out);
    assert!(out.is_empty(), "{} differences:\n{}", out.len(), {
        out.truncate(20);
        out.join("\n")
    });
}

#[test]
#[ignore = "records the golden"]
fn record_the_golden() {
    let text = serde_json::to_string(&record()).unwrap();
    let path = std::env::var("LORACTL_PIN_OUT").unwrap_or_else(|_| GOLDEN.into());
    std::fs::write(path, text + "\n").unwrap();
}

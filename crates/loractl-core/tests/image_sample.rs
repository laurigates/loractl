//! Preview images during a Krea 2 run (#221), offline on the tiny model.
//!
//! The denoise loop is compared with Krea's own `sampling.py`, run on the same
//! weights (`reference/krea2_sample_reference.py`; regenerate with
//! `just krea2-sample-reference`). The rest drives [`DiffusionTrainer`]: what is
//! written and when, and that sampling leaves training alone. The images
//! themselves are noise, because the tiny weights are random.

use burn::tensor::{Int, Tensor, TensorData};
use burn_store::{KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use loractl_core::adapters::LoraAdapters;
use loractl_core::config::{
    DatasetConfig, FlowConfig, LoraConfig, ModelConfig, ModelVariant, OptimConfig, OutputConfig,
    ResumeConfig, SampleConfig, TargetSpec, TaskKind,
};
use loractl_core::flow::resolution_shift;
use loractl_core::image_sample::{Conditioning, SampleSettings, denoise, timesteps};
use loractl_core::mmdit::{Mmdit, MmditConfig};
use loractl_core::{
    DiffusionTrainer, Quant, RunOutcome, StopSignal, TrainConfig, TrainEvent, Trainer, cpu_device,
};
use std::path::{Path, PathBuf};

const GOLDEN: &str = include_str!("golden/krea2_sample.json");
const BUNDLE: &str = "tests/fixtures/tiny-krea2";
const DATASET: &str = "tests/fixtures/dataset-tiny";
const STEPS: u64 = 4;

/// Trainings share burn's process-global RNG, so they take turns.
static TRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn train_lock() -> std::sync::MutexGuard<'static, ()> {
    TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A unique temp dir with its own copy of the dataset, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("loractl-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("dataset")).unwrap();
        for entry in std::fs::read_dir(DATASET).unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() {
                let to = dir.join("dataset").join(path.file_name().unwrap());
                std::fs::copy(&path, to).unwrap();
            }
        }
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Four steps, sampling every two at a size and step count that keep it quick.
fn config(dir: &TempDir) -> TrainConfig {
    TrainConfig {
        steps: STEPS,
        seed: 42,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: BUNDLE.into(),
            variant: ModelVariant::TinyKrea2,
            ..Default::default()
        },
        lora: LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![TargetSpec {
                pattern: r"blocks\.".into(),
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
            // High, so that a few steps show in an 8-bit image.
            lr: 1.0,
            ..Default::default()
        },
        output: OutputConfig {
            dir: dir.0.join("out"),
            name: "lora".into(),
            checkpoint_every: 0,
            sample_every: 2,
        },
        sample: SampleConfig {
            prompts: vec!["a red square".into()],
            width: Some(48),
            steps: Some(2),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// What a run reported.
#[derive(Default)]
struct Run {
    losses: Vec<f32>,
    samples: Vec<(u64, PathBuf)>,
    warnings: Vec<String>,
    phases: Vec<String>,
    /// `step`, `sample`, `checkpoint` and `finished`, in the order they came.
    order: Vec<String>,
    adapter: PathBuf,
}

fn train(config: &TrainConfig) -> Run {
    let mut run = Run::default();
    let adapter = DiffusionTrainer.train(config, &mut |event| match event {
        TrainEvent::Step { step, loss, .. } => {
            run.losses.push(loss);
            run.order.push(format!("step {step}"));
        }
        TrainEvent::Sample { step, path } => {
            assert!(path.is_file(), "{} was announced early", path.display());
            run.order.push(format!("sample {step}"));
            run.samples.push((step, path));
        }
        TrainEvent::Checkpoint { step, .. } => run.order.push(format!("checkpoint {step}")),
        TrainEvent::Finished { .. } => run.order.push("finished".into()),
        TrainEvent::Warning { message } => run.warnings.push(message),
        TrainEvent::Phase { detail, .. } => run.phases.push(detail),
        _ => {}
    });
    run.adapter = adapter.unwrap_or_else(|e| panic!("{e:#}"));
    run
}

fn pixels(path: &Path) -> image::RgbImage {
    image::open(path).unwrap().into_rgb8()
}

/// The largest difference between two images in any channel, 0 to 255.
fn distance(a: &Path, b: &Path) -> u8 {
    let (a, b) = (pixels(a), pixels(b));
    assert_eq!(a.dimensions(), b.dimensions());
    a.iter()
        .zip(b.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap()
}

fn numbers(value: &serde_json::Value) -> Vec<f32> {
    let values = value.as_array().unwrap().iter();
    values.map(|v| v.as_f64().unwrap() as f32).collect()
}

fn shape<const D: usize>(value: &serde_json::Value) -> [usize; D] {
    let dims: Vec<usize> = numbers(value).iter().map(|v| *v as usize).collect();
    dims.try_into().unwrap()
}

/// The schedule and the final latent match Krea's sampler, with guidance and a
/// size-dependent shift (Raw), and without guidance at the fixed shift (Turbo).
#[test]
fn denoising_matches_the_official_sampler() {
    let _rng = train_lock();
    let device = cpu_device();
    let mut mmdit = Mmdit::init(MmditConfig::tiny(), &device);
    let remapper = KeyRemapper::from_patterns(Mmdit::key_remap().to_vec()).unwrap();
    let mut store = SafetensorsStore::from_file("tests/fixtures/tiny-mmdit/model.safetensors")
        .remap(remapper)
        .skip_enum_variants(true)
        .with_from_adapter(PyTorchToBurnAdapter);
    let loaded = mmdit.load_from(&mut store).unwrap();
    assert!(loaded.missing.is_empty() && loaded.errors.is_empty());
    let no_adapters = LoraAdapters {
        deltas: vec![],
        targets: vec![],
    };

    let golden: serde_json::Value = serde_json::from_str(GOLDEN).unwrap();
    let noise_shape: [usize; 4] = shape(&golden["noise_shape"]);
    let context_shape: [usize; 4] = shape(&golden["context_shape"]);
    let conditioning = |name: &str| -> Conditioning {
        let mask = numbers(&golden[format!("{name}_mask")]);
        let mask_shape = [1, mask.len()];
        (
            Tensor::from_data(
                TensorData::new(numbers(&golden[name]), context_shape),
                &device,
            ),
            Tensor::<2>::from_data(TensorData::new(mask, mask_shape), &device).int()
                as Tensor<2, Int>,
        )
    };
    let (prompt, negative) = (conditioning("prompt"), conditioning("negative"));
    let steps = golden["steps"].as_u64().unwrap() as usize;
    let tokens = noise_shape[2] * noise_shape[3] / 4;

    for (case, shift) in [
        ("raw", resolution_shift(tokens, FlowConfig::default())),
        ("turbo", 1.15f64.exp()),
    ] {
        let want = &golden["cases"][case];
        let guidance = want["guidance"].as_f64().unwrap();
        let schedule = timesteps(steps, shift);
        for (got, want) in schedule.iter().zip(numbers(&want["timesteps"])) {
            assert!((*got as f32 - want).abs() < 1e-6, "{case}: {got} vs {want}");
        }
        let mut calls = 0;
        let latent = denoise(
            &mmdit,
            &no_adapters,
            Tensor::from_data(
                TensorData::new(numbers(&golden["noise"]), noise_shape),
                &device,
            ),
            &prompt,
            (guidance > 0.0).then_some((&negative, guidance)),
            &schedule,
            || {
                calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, steps);
        assert_eq!(latent.dims(), noise_shape);
        let got = latent.into_data().try_into_vec::<f32>().unwrap();
        let want = numbers(&want["latent"]);
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
        let worst = worst.fold(0.0, f32::max);
        assert!(worst < 2e-4, "{case}: the latent is off by {worst}");
    }
}

/// One image per prompt before step 1, at the cadence, and after the last step,
/// at the requested size, each announced once and after the file it follows.
#[test]
fn previews_are_written_at_the_cadence() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-cadence");
    let mut config = config(&dir);
    config.steps = 5;
    config.output.checkpoint_every = 2;
    config.sample.prompts.push("a blue circle".into());
    let run = train(&config);

    let names: Vec<_> = run
        .samples
        .iter()
        .map(|(step, path)| (*step, path.file_name().unwrap().to_str().unwrap()))
        .collect();
    let want = [
        (0, "sample-0-0.png"),
        (0, "sample-0-1.png"),
        (2, "sample-2-0.png"),
        (2, "sample-2-1.png"),
        (4, "sample-4-0.png"),
        (4, "sample-4-1.png"),
        (5, "sample-5-0.png"),
        (5, "sample-5-1.png"),
    ];
    assert_eq!(names, want);
    for (_, path) in &run.samples {
        assert_eq!(pixels(path).dimensions(), (48, 32), "{}", path.display());
    }
    let mut order = run.order.clone();
    order.dedup();
    let want = [
        "sample 0",
        "step 1",
        "step 2",
        "checkpoint 2",
        "sample 2",
        "step 3",
        "step 4",
        "checkpoint 4",
        "sample 4",
        "step 5",
        "checkpoint 5",
        "sample 5",
        "finished",
    ];
    assert_eq!(order, want);

    let at = |i: usize| run.samples[i].1.as_path();
    assert!(distance(at(0), at(1)) > 0, "the prompts share one image");
    assert!(
        distance(at(0), at(6)) > 0,
        "training did not reach the preview"
    );
}

/// Sampling draws nothing from the RNG that training uses, so losses and the
/// adapter are bit-identical with it on or off. LoRA dropout is what would move.
#[test]
fn sampling_does_not_change_training() {
    let _rng = train_lock();
    let factors = |path: &Path| -> Vec<(String, Vec<u8>)> {
        let bytes = std::fs::read(path).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut tensors: Vec<_> = file
            .iter()
            .map(|(name, view)| (name.to_string(), view.data().to_vec()))
            .collect();
        tensors.sort();
        tensors
    };
    let run = |sample_every: u64| {
        let dir = TempDir::new("sample-trajectory");
        let mut config = config(&dir);
        config.lora.dropout = 0.2;
        config.output.sample_every = sample_every;
        let run = train(&config);
        (run.losses.clone(), factors(&run.adapter), run.samples.len())
    };
    let (on, off) = (run(1), run(0));
    assert_eq!((on.2, off.2), (STEPS as usize + 1, 0));
    assert_eq!(on.0, off.0, "the losses moved");
    assert!(on.1 == off.1, "the adapter moved");
}

/// The route Krea 2 takes on a 24 GB card: an int4 base with block
/// checkpointing. The untouched model draws nearly the same image as at full
/// precision.
#[test]
fn previews_work_on_an_int4_base_with_checkpointing() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-int4");
    let mut config = config(&dir);
    let plain = train(&config);
    config.output.dir = dir.0.join("int4");
    config.compute.quant = Quant::Int4;
    config.compute.grad_checkpointing = true;
    let int4 = train(&config);
    let steps: Vec<u64> = int4.samples.iter().map(|(step, _)| *step).collect();
    assert_eq!(steps, [0, 2, 4]);
    let moved = distance(&plain.samples[0].1, &plain.samples[2].1);
    let rounding = distance(&plain.samples[0].1, &int4.samples[0].1);
    assert!(
        rounding < moved,
        "int4 moved it {rounding}, training {moved}"
    );
}

/// A LoRA trained with a training adapter is used without it, so the preview
/// before any training must be the plain model's.
#[test]
fn previews_leave_the_training_adapter_out() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-adapter");
    let mut config = config(&dir);
    config.steps = 1;
    let plain = train(&config);

    let adapter = dir.0.join("assistant.safetensors");
    let ramp = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((i * 7) % 17) as f32 / 32.0 - 0.25).to_le_bytes())
            .collect()
    };
    let (down, up) = (ramp(2 * 64), ramp(64 * 2));
    let view = |shape, data| {
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, data).unwrap()
    };
    let tensors = ["blocks.0.attn.wq", "blocks.1.attn.gate", "tmlp.2"].map(|site| {
        [
            (
                format!("diffusion_model.{site}.lora_A.weight"),
                view(vec![2, 64], &down),
            ),
            (
                format!("diffusion_model.{site}.lora_B.weight"),
                view(vec![64, 2], &up),
            ),
        ]
    });
    safetensors::serialize_to_file(tensors.into_iter().flatten(), None, &adapter).unwrap();
    config.model.training_adapter = Some(adapter);
    config.output.dir = dir.0.join("adapted");
    let adapted = train(&config);

    assert_ne!(plain.losses, adapted.losses, "the adapter was not merged");
    let off = distance(&plain.samples[0].1, &adapted.samples[0].1);
    assert!(off <= 1, "the untouched preview is off by {off}");
}

/// A warm cache needs no text encoder, for prompts as for captions, and a new
/// prompt is encoded on its own.
#[test]
fn prompts_are_encoded_once() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-cache");
    let mut config = config(&dir);
    config.steps = 1;
    let encoded = |run: &Run| {
        let prompts = run.phases.iter();
        prompts
            .filter(|d| d.starts_with("encoding sample prompt"))
            .count()
    };
    let cold = train(&config);
    assert_eq!(encoded(&cold), 2, "the prompt and the empty negative");

    let encoder = config.model.text_encoder.replace("/no/such/encoder".into());
    let warm = train(&TrainConfig {
        output: OutputConfig {
            dir: dir.0.join("warm"),
            ..config.output.clone()
        },
        ..config.clone()
    });
    assert_eq!(encoded(&warm), 0);
    for ((_, a), (_, b)) in cold.samples.iter().zip(&warm.samples) {
        assert_eq!(distance(a, b), 0, "a rerun drew another image");
    }

    config.model.text_encoder = encoder;
    config.sample.prompts = vec!["  something else  ".into()];
    config.sample.guidance = Some(0.0);
    config.output.dir = dir.0.join("other");
    assert_eq!(encoded(&train(&config)), 1, "guidance 0 needs no negative");
}

/// A resumed run has no untouched model to show, and one with no steps left
/// samples nothing.
#[test]
fn a_resumed_run_samples_only_its_own_steps() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-resume");
    let mut config = config(&dir);
    config.steps = 2;
    config.resume = ResumeConfig::default();
    train(&config);
    config.steps = 4;
    let steps = |run: Run| -> Vec<u64> { run.samples.iter().map(|(step, _)| *step).collect() };
    assert_eq!(steps(train(&config)), [4]);
    assert_eq!(steps(train(&config)), [0u64; 0]);
}

/// A stop raised while a preview renders skips the prompts that are left. Before
/// step 1 it ends the run there, and later the step that follows ends it.
#[test]
fn a_stop_abandons_the_preview() {
    let _rng = train_lock();
    for (stop_at, stopped_after) in [(0, 0), (2, 3)] {
        let dir = TempDir::new("sample-stop");
        let mut config = config(&dir);
        config.sample.prompts = vec!["a red square".into(), "a blue square".into()];

        let stop = StopSignal::new();
        let mut samples = Vec::new();
        let outcome = DiffusionTrainer
            .run(&config, &stop, &mut |event| {
                if let TrainEvent::Sample { step, .. } = event {
                    samples.push(step);
                    if step == stop_at {
                        stop.request();
                    }
                }
            })
            .unwrap();

        let checkpoint = config
            .output
            .dir
            .join(format!("checkpoint-{stopped_after}.safetensors"));
        assert_eq!(
            outcome,
            RunOutcome::Stopped {
                step: stopped_after,
                checkpoint: (stopped_after > 0).then_some(checkpoint),
            }
        );
        assert_eq!(samples.iter().filter(|s| **s == stop_at).count(), 1);
        assert_eq!(samples.last(), Some(&stop_at));
    }
}

#[test]
fn a_run_that_cannot_sample_fails_before_it_trains() {
    let _rng = train_lock();
    let dir = TempDir::new("sample-refused");
    let failure = |config: &TrainConfig| {
        let mut trained = false;
        let result = DiffusionTrainer.validate(config).and_then(|()| {
            DiffusionTrainer.train(config, &mut |event| {
                trained |= matches!(event, TrainEvent::Step { .. });
            })
        });
        assert!(!trained);
        format!("{:#}", result.unwrap_err())
    };

    let mut no_prompts = config(&dir);
    no_prompts.sample.prompts.clear();
    let message = failure(&no_prompts);
    assert!(message.contains("sample.prompts is empty"), "{message}");

    // The latents are cached by the first run, so nothing else needs the VAE.
    let mut cached = config(&dir);
    cached.steps = 1;
    cached.output.sample_every = 0;
    let quiet = train(&cached);
    assert!(
        quiet
            .warnings
            .iter()
            .any(|w| w.contains("sample.prompts is set")),
        "{:?}",
        quiet.warnings
    );
    let mut no_vae = config(&dir);
    no_vae.output.dir = dir.0.join("no-vae");
    no_vae.model.vae = Some("/no/such/vae.safetensors".into());
    let message = failure(&no_vae);
    assert!(message.contains("sample images need the VAE"), "{message}");
}

/// Defaults follow the variant the way Krea's `inference.py` does.
#[test]
fn defaults_follow_the_variant() {
    let mut config = TrainConfig {
        seed: 7,
        ..Default::default()
    };
    config.dataset.resolution = 1000;
    config.model.variant = ModelVariant::Krea2;
    let raw = SampleSettings::resolve(&config);
    assert_eq!((raw.width, raw.height, raw.seed), (992, 992, 7));
    assert_eq!((raw.steps, raw.guidance), (28, 4.5));
    assert_eq!(raw.shift, resolution_shift(62 * 62, FlowConfig::default()));

    config.model.variant = ModelVariant::Krea2Turbo;
    config.sample.height = Some(512);
    config.sample.seed = Some(9);
    let turbo = SampleSettings::resolve(&config);
    assert_eq!((turbo.width, turbo.height, turbo.seed), (992, 512, 9));
    assert_eq!((turbo.steps, turbo.guidance), (8, 0.0));
    assert_eq!(turbo.shift, 1.15f64.exp());
}

#[test]
fn settings_that_cannot_be_sampled_are_refused() {
    let refused = |edit: fn(&mut SampleConfig), key: &str| {
        let mut config = TrainConfig::default();
        config.sample.prompts = vec!["a dog".into()];
        config.validate().expect("the unedited config is valid");
        edit(&mut config.sample);
        let message = format!("{:#}", config.validate().unwrap_err());
        assert!(message.contains(key), "{key}: {message}");
    };
    refused(|s| s.width = Some(500), "sample.width");
    refused(|s| s.height = Some(0), "sample.height");
    refused(|s| s.steps = Some(0), "sample.steps");
    refused(|s| s.guidance = Some(-1.0), "sample.guidance");
    refused(|s| s.guidance = Some(f64::NAN), "sample.guidance");
    refused(|s| s.prompts.push("  ".into()), "sample.prompts[1]");
}

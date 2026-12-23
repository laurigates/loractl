//! Regression proof that `BurnTrainer` actually writes reloadable checkpoints
//! at the configured cadence (issue #46).
//!
//! Every other `BurnTrainer` test sets `checkpoint_every: 10_000` over ≤150
//! steps, so the `want_checkpoint` arm in `burn_trainer.rs` never fires: the
//! `checkpoint-{step}.safetensors` path format, the mid-run `save_adapter`
//! call, and the `TrainEvent::Checkpoint` emission were all completely
//! untested (`event_json.rs` builds a `Checkpoint` event by hand — schema
//! only; the API tests drive `MockTrainer`, which writes no files). A mutant
//! renaming the checkpoint path, dropping the emission, or corrupting the
//! `.valid()` snapshot would pass the whole suite.
//!
//! This drives the *public* `BurnTrainer` with a small `checkpoint_every` and
//! asserts the checkpoints are emitted at the right steps, exist on disk, and
//! reload via `load_adapter` into a working model. A second test exercises the
//! combined `want_checkpoint || want_sample` branch (both firing at the same
//! step). Offline, milliseconds.

use loractl_core::adapter;
use loractl_core::config::{
    BucketMode, DatasetConfig, LoraConfig, OptimConfig, OutputConfig, TaskKind,
};
use loractl_core::{BurnTrainer, Device, MockTrainer, NdArray, TrainConfig, TrainEvent, Trainer};
use std::path::PathBuf;

/// A unique temp output dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("loractl-{tag}-{}-{nanos}", std::process::id()));
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn base_config(out: &TempDir, steps: u64, checkpoint_every: u64, sample_every: u64) -> TrainConfig {
    TrainConfig {
        steps,
        seed: 42,
        task: TaskKind::Classification,
        lora: LoraConfig {
            rank: 8,
            alpha: 16.0,
            dropout: 0.0,
            targets: vec![],
        },
        dataset: DatasetConfig {
            path: PathBuf::from("unused"),
            resolution: 28,
            batch_size: 1,
            no_upscale: false,
            bucketing: BucketMode::Aspects,
            min_bucket_resolution: None,
            caption_dropout_rate: 0.0,
            ..Default::default()
        },
        optim: OptimConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..OptimConfig::default()
        },
        output: OutputConfig {
            dir: out.0.clone(),
            name: "adapter".into(),
            checkpoint_every,
            sample_every,
        },
        ..Default::default()
    }
}

#[test]
fn checkpoints_are_written_at_cadence_and_reload() {
    // steps=4, checkpoint_every=2 → checkpoints at steps 2 and 4.
    let out = TempDir::new("ckpt");
    let config = base_config(&out, 4, 2, 0);

    let mut checkpoints: Vec<(u64, PathBuf)> = Vec::new();
    let mut trainer = BurnTrainer;
    trainer
        .train(&config, &mut |event| {
            if let TrainEvent::Checkpoint { step, path } = event {
                checkpoints.push((step, path));
            }
        })
        .expect("training run succeeds");

    // Emitted at exactly the configured cadence.
    let steps: Vec<u64> = checkpoints.iter().map(|(s, _)| *s).collect();
    assert_eq!(
        steps,
        vec![2, 4],
        "checkpoint events must fire at steps 2 and 4"
    );

    // The path format is `checkpoint-{step}.safetensors`, the files exist, and
    // each reloads into a working model whose forward is finite — proving the
    // mid-run `save_adapter` wrote a valid adapter + sidecar.
    let device: Device<NdArray> = Default::default();
    for (step, path) in &checkpoints {
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            format!("checkpoint-{step}.safetensors"),
            "checkpoint path format"
        );
        assert!(
            path.exists(),
            "checkpoint file must exist: {}",
            path.display()
        );

        let reloaded = adapter::load_adapter::<NdArray>(path, &device)
            .unwrap_or_else(|e| panic!("checkpoint {} must reload: {e:#}", path.display()));
        let probe =
            burn::tensor::Tensor::<NdArray, 2>::zeros([1, reloaded.fc1.weight.dims()[0]], &device);
        let logits = reloaded.forward(probe);
        assert!(
            logits.into_data().iter::<f32>().all(|v| v.is_finite()),
            "reloaded checkpoint {} must forward to finite logits",
            path.display()
        );
    }
}

#[test]
fn checkpoint_and_sample_at_the_same_step_both_write() {
    // checkpoint_every == sample_every == 2, steps=2 → at step 2 the combined
    // `want_checkpoint || want_sample` branch fires both writes off the single
    // `.valid()` snapshot. Pins that neither clobbers the other.
    let out = TempDir::new("ckpt-sample");
    let config = base_config(&out, 2, 2, 2);

    let mut checkpoint_steps = Vec::new();
    let mut sample_steps = Vec::new();
    let mut trainer = BurnTrainer;
    trainer
        .train(&config, &mut |event| match event {
            TrainEvent::Checkpoint { step, .. } => checkpoint_steps.push(step),
            TrainEvent::Sample { step, .. } => sample_steps.push(step),
            _ => {}
        })
        .expect("training run succeeds");

    assert_eq!(checkpoint_steps, vec![2], "one checkpoint at step 2");
    assert_eq!(sample_steps, vec![2], "one sample at step 2");
    assert!(
        out.0.join("checkpoint-2.safetensors").exists(),
        "checkpoint file must exist alongside the sample"
    );
    assert!(
        out.0.join("sample-2.json").exists(),
        "sample file must exist alongside the checkpoint"
    );
}

/// `checkpoint_every: 0` disables checkpoints, as `sample_every: 0` disables
/// samples. It used to be clamped to 1 and wrote one at every step.
#[test]
fn a_zero_cadence_writes_no_checkpoint() {
    let checkpoints = |config: &TrainConfig, trainer: &mut dyn Trainer| {
        let mut checkpoints = Vec::new();
        trainer
            .train(config, &mut |event| {
                if let TrainEvent::Checkpoint { step, .. } = event {
                    checkpoints.push(step);
                }
            })
            .expect("training run succeeds");
        checkpoints
    };
    let out = TempDir::new("ckpt-off");
    let classification = base_config(&out, 3, 0, 0);
    let flow = TrainConfig {
        task: TaskKind::FlowMatching,
        ..classification.clone()
    };
    let none: Vec<u64> = Vec::new();
    assert_eq!(checkpoints(&classification, &mut BurnTrainer), none);
    assert_eq!(checkpoints(&flow, &mut BurnTrainer), none);
    assert_eq!(checkpoints(&classification, &mut MockTrainer), none);
}

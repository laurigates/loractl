//! A GPU task that fails must end the run before anything is saved from it.
//!
//! cubecl swallows a panic on its device threads, so these tests raise one on a
//! thread carrying cubecl's name, from inside the event sink, while the tiny
//! Krea 2 bundle trains on ndarray. The panic hook is process-wide, which is why
//! this is its own test binary and every test holds one lock.

use loractl_core::config::{
    DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OutputConfig, TargetSpec, TaskKind,
};
use loractl_core::{DiffusionTrainer, PhaseName, TrainConfig, TrainEvent, Trainer};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

static LOCK: Mutex<()> = Mutex::new(());

const OOM: &str = "called `Result::unwrap()` on an `Err` value: couldn't find resource for that \
                   handle: Memory page 0 doesn't exist";

struct Case {
    root: PathBuf,
    config: TrainConfig,
    _lock: MutexGuard<'static, ()>,
}

impl Case {
    fn new(tag: &str, steps: u64) -> Self {
        let lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("loractl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dataset = root.join("dataset");
        std::fs::create_dir_all(&dataset).unwrap();
        for entry in std::fs::read_dir("tests/fixtures/dataset-tiny").unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() {
                std::fs::copy(&path, dataset.join(path.file_name().unwrap())).unwrap();
            }
        }
        let config = TrainConfig {
            steps,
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
                    pattern: r"blocks\.".into(),
                    rank: None,
                    alpha: None,
                }],
            },
            dataset: DatasetConfig {
                path: dataset,
                resolution: 32,
                batch_size: 2,
                ..Default::default()
            },
            output: OutputConfig {
                dir: root.join("out"),
                name: "lora".into(),
                checkpoint_every: 2,
                sample_every: 0,
            },
            ..Default::default()
        };
        Self {
            root,
            config,
            _lock: lock,
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.config.output.dir.join(name)
    }

    /// Train, failing a device task when `step` is reported.
    fn fail_at(&self, step: u64) -> String {
        let err = DiffusionTrainer
            .train(&self.config, &mut |event| {
                if matches!(event, TrainEvent::Step { step: s, .. } if s == step) {
                    panic_on("DSD-0-0", OOM);
                }
            })
            .expect_err("a run whose GPU work failed must not report success");
        format!("{err:#}")
    }

    fn train(&self) -> anyhow::Result<PathBuf> {
        DiffusionTrainer.train(&self.config, &mut |_| {})
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn panic_on(thread: &str, message: &'static str) {
    std::thread::Builder::new()
        .name(thread.into())
        .spawn(move || panic!("{message}"))
        .unwrap()
        .join()
        .unwrap_err();
}

fn safetensors_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    names.sort();
    names
}

#[test]
fn nothing_is_written_when_the_first_step_fails_and_a_rerun_works() {
    for grad_checkpointing in [false, true] {
        let mut case = Case::new("device-first", 2);
        case.config.compute.grad_checkpointing = grad_checkpointing;
        let message = case.fail_at(1);
        assert!(message.contains("the GPU ran out of memory"), "{message}");
        assert!(
            message.contains("step 1: 1 GPU task(s) failed"),
            "{message}"
        );
        assert!(message.contains("Memory page 0"), "{message}");
        assert!(
            message.contains("same command can be run again"),
            "{message}"
        );
        assert_eq!(safetensors_in(&case.config.output.dir), [""; 0]);

        case.train()
            .expect("the same config runs once memory is free");
    }
}

#[test]
fn a_failure_while_loading_stops_before_the_first_step() {
    let case = Case::new("device-load", 2);
    let mut steps = 0;
    let err = DiffusionTrainer
        .train(&case.config, &mut |event| match event {
            TrainEvent::Phase {
                name: PhaseName::Inject,
                ..
            } => panic_on("DSD-0-0", OOM),
            TrainEvent::Step { .. } => steps += 1,
            _ => {}
        })
        .expect_err("the model did not load");
    assert!(format!("{err:#}").contains("loading the model"), "{err:#}");
    assert_eq!(steps, 0);
    assert_eq!(safetensors_in(&case.config.output.dir), [""; 0]);
}

#[test]
fn a_later_failure_keeps_the_last_good_checkpoint_and_names_it() {
    let mut case = Case::new("device-later", 4);
    let message = case.fail_at(3);
    let checkpoint = case.file("checkpoint-2.safetensors");
    let hint = format!("--resume {}", checkpoint.display());
    assert!(message.contains(&hint), "{message}");
    assert!(!case.file("lora.safetensors").exists());

    // The unchanged command must not start over on top of the checkpoint.
    let refused = format!("{:#}", case.train().expect_err("a blind retry is refused"));
    assert!(refused.contains(&hint), "{refused}");

    case.config.resume.from = Some(checkpoint);
    case.train().expect("the printed command continues the run");
    assert!(case.file("lora.safetensors").exists());
}

#[test]
fn extending_a_finished_adapter_leaves_it_untouched_on_failure() {
    let mut case = Case::new("device-extend", 2);
    let adapter = case.train().unwrap();
    let before = std::fs::read(&adapter).unwrap();
    case.config.steps = 4;
    case.fail_at(3);
    assert_eq!(std::fs::read(&adapter).unwrap(), before);
    case.train()
        .expect("the same command extends it afterwards");
}

/// A blocking read whose device task panics also panics the trainer's thread.
#[test]
fn a_panic_that_follows_a_device_failure_becomes_an_error() {
    let case = Case::new("device-unwind", 2);
    let err = DiffusionTrainer
        .train(&case.config, &mut |event| {
            if matches!(event, TrainEvent::Step { .. }) {
                panic_on("DSU-0-0", OOM);
                panic!("CallError");
            }
        })
        .expect_err("reported, not unwound");
    assert!(format!("{err:#}").contains("ran out of memory"), "{err:#}");
}

#[test]
fn unrelated_panics_are_left_alone() {
    let case = Case::new("device-unrelated", 2);
    panic_on("DSD-0-0", "from before this run");
    DiffusionTrainer
        .train(&case.config, &mut |event| {
            if matches!(event, TrainEvent::Step { .. }) {
                panic_on("some-worker", "not a device thread");
            }
        })
        .expect("neither panic belongs to this run's device work");

    let mut again = case.config.clone();
    again.steps = 3;
    let unwound = std::panic::catch_unwind(|| {
        DiffusionTrainer.train(&again, &mut |event| {
            if matches!(event, TrainEvent::Step { .. }) {
                panic!("a bug in the caller");
            }
        })
    });
    assert!(unwound.is_err(), "a panic without a device failure unwinds");
}

/// Since cubecl 0.11 a failed allocation marks its own buffer and is reported by
/// the reads of it, so one outside the run's graph must not end the run. It asks
/// for more than any card holds, so it takes no memory from other processes.
#[cfg(any(feature = "cuda", feature = "wgpu"))]
fn a_failed_allocation_outside_the_run_leaves_it_alone(backend: loractl_core::config::BackendKind) {
    use burn::tensor::Tensor;

    let mut case = Case::new("device-gpu", 4);
    case.config.compute.backend = backend;
    case.config.compute.grad_checkpointing = true;
    let device = loractl_core::compute::resolve_device(&case.config.compute).unwrap();
    let mut failed_reads = 0;
    let adapter = DiffusionTrainer
        .train(&case.config, &mut |event| {
            if matches!(event, TrainEvent::Step { step: 3, .. }) {
                let huge = Tensor::<2>::zeros([1 << 22, 1 << 22], &device);
                let read = (huge + 1.0).sum().try_into_scalar::<f32>();
                failed_reads += u32::from(read.is_err());
            }
        })
        .expect("the run does not use the failed buffer");
    assert_eq!(failed_reads, 1, "the read of the failed buffer must fail");
    assert!(adapter.is_file(), "{}", adapter.display());

    case.config.resume.from = Some(case.file("checkpoint-2.safetensors"));
    case.train().expect("the run continues on the same device");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU (CUDA toolkit at build time); run via `just test-cuda`"]
fn cuda_a_failed_allocation_outside_the_run_leaves_it_alone() {
    a_failed_allocation_outside_the_run_leaves_it_alone(loractl_core::config::BackendKind::Cuda);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a GPU (Metal on Apple Silicon); run via `just test-wgpu`"]
fn wgpu_a_failed_allocation_outside_the_run_leaves_it_alone() {
    a_failed_allocation_outside_the_run_leaves_it_alone(loractl_core::config::BackendKind::Wgpu);
}

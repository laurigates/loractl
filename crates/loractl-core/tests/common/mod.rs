//! Shared integration-test helpers.
//!
//! Two groups, with different compile profiles:
//!
//! - **Numeric comparison** ([`max_abs_diff`], [`cosine`], [`assert_stage`]) —
//!   used by the staged-parity suite (`*_parity.rs`, `*_real.rs`), which is
//!   partly always-compiled and partly behind the opt-in real-weights features.
//! - **GPU smoke** ([`smoke_config`], [`run_smoke`], [`gpu_device`],
//!   [`assert_in_use`], [`a_failed_allocation_fails_the_read`]) — used by `wgpu_smoke.rs`, `wgpu_f16_smoke.rs`,
//!   `cuda_smoke.rs` and the cuda tests of the diffusion suites, all
//!   feature-gated.
//!
//! Every integration test is its own crate, so Cargo compiles this module
//! separately into each consumer, and each consumer uses only a subset of it.
//! That makes unused items the norm here rather than a smell — hence the
//! blanket allow, which is what keeps `just lint`'s `-D warnings` green.
#![allow(dead_code)]

use burn::module::Param;
use burn::tensor::Tensor;
use loractl_core::compute::resolve_device;
use loractl_core::config::{
    ComputeConfig, DatasetConfig, LoraConfig, OptimConfig, OutputConfig, TaskKind,
};
use loractl_core::{BurnTrainer, TrainConfig, TrainEvent, Trainer};
use loractl_core::{Device, ExportFormat, LoraAdapters, LoraDelta, export_adapters};
use std::path::PathBuf;

/// Peak absolute elementwise difference between two flattened tensors.
///
/// Panics on a length mismatch rather than comparing a prefix: two staged
/// activations of different lengths mean the shapes diverged, which is a
/// bigger failure than any tolerance breach and should not be reported as one.
///
/// NaN if any difference is NaN, so that `diff <= tol` fails. `f32::max` would
/// discard it.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(
            0.0f32,
            |peak, d| if d.is_nan() || d > peak { d } else { peak },
        )
}

/// Cosine similarity, accumulated in f64.
///
/// The tolerance-free backstop in the parity suite: it is scale-invariant, so
/// it catches a structurally wrong result (permuted heads, a dropped residual)
/// that a generous absolute tolerance would wave through.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Assert one stage of a staged-parity comparison, reporting the margin.
///
/// The `eprintln!` is deliberate: on a green run `cargo test -- --nocapture`
/// shows how much headroom each stage had, which is what tells you a tolerance
/// is drifting toward its limit *before* it starts failing.
pub fn assert_stage(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let diff = max_abs_diff(got, want);
    assert!(diff <= tol, "{name}: max|Δ| = {diff:e} exceeds tol {tol:e}",);
    eprintln!("{name}: max|Δ| = {diff:e} (tol {tol:e})");
}

/// Held while a smoke uses the GPU, so that [`assert_in_use`] cannot see another
/// test's tensors.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The device `compute` selects, checked to belong to the GPU `runtime` ("Cuda"
/// or "Wgpu").
///
/// Backends share one tensor type, so a smoke that lands on the CPU compiles and
/// passes. Every GPU smoke takes its device from here.
pub fn gpu_device(compute: &ComputeConfig, runtime: &str) -> Device {
    let device = resolve_device(compute).expect("the smoke's backend is in this build");
    let name = format!("{device:?}");
    assert!(name.contains(runtime), "expected {runtime}, got {name}");
    device
}

/// Assert that `device` holds live tensors, which is what a run using it looks
/// like from outside. The CPU backend reports no pool at all.
pub fn assert_in_use(device: &Device) {
    let usage = device.memory_pool_usage();
    assert!(
        usage.as_ref().is_some_and(|u| u.bytes_in_use > 0),
        "nothing is allocated on {device:?}, so the run is on another device: {usage:?}"
    );
}

/// Build the smoke's TrainConfig for the given compute selection.
pub fn smoke_config(compute: ComputeConfig, tag: &str, steps: u64) -> (TrainConfig, PathBuf) {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let out_dir = std::env::temp_dir().join(format!("loractl-smoke-{tag}-{nanos}"));

    let config = TrainConfig {
        steps,
        seed: 42,
        task: TaskKind::Classification,
        lora: LoraConfig {
            rank: 8,
            ..Default::default()
        },
        dataset: DatasetConfig {
            resolution: 28,
            ..Default::default()
        },
        optim: OptimConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..OptimConfig::default()
        },
        output: OutputConfig {
            dir: out_dir.clone(),
            name: "gpu-adapter".into(),
            // Larger than `steps` so no mid-run checkpoints fire.
            checkpoint_every: 10_000,
            sample_every: 0,
        },
        // The whole point: run on the caller-selected GPU backend.
        compute,
        ..Default::default()
    };
    (config, out_dir)
}

/// Drive one training run and apply the portability assertions (on `device`;
/// finite, decreasing loss; one Step per step; adapter written).
pub fn run_smoke(config: &TrainConfig, steps: u64, device: &Device) -> PathBuf {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut losses = Vec::new();
    let mut started_total = None;
    let mut step_count = 0u64;
    let mut finished_path = None;

    let mut trainer = BurnTrainer;
    let adapter = trainer
        .train(config, &mut |event| match event {
            TrainEvent::Started { total_steps } => started_total = Some(total_steps),
            TrainEvent::Step { loss, .. } => {
                if step_count == 0 {
                    assert_in_use(device);
                }
                step_count += 1;
                losses.push(loss);
            }
            TrainEvent::Finished { adapter_path } => finished_path = Some(adapter_path),
            _ => {}
        })
        .expect("GPU training run should complete end-to-end");

    // Started announced the configured length.
    assert_eq!(started_total, Some(steps), "Started total_steps mismatch");
    // Exactly one Step event per step.
    assert_eq!(step_count, steps, "expected one Step event per step");
    // Every loss finite — a broken GPU kernel dispatch surfaces as NaN/Inf.
    assert!(
        losses.iter().all(|l| l.is_finite()),
        "non-finite loss on the GPU backend: {losses:?}"
    );
    // Loss decreased — a LOOSE portability bound (deliberately not
    // convergence.rs's 0.7, and never compared to the ndarray numerics golden).
    let first = losses.first().copied().expect("at least one loss");
    let last = losses.last().copied().expect("at least one loss");
    assert!(
        last < 0.9 * first,
        "loss should decrease: first={first}, last={last}"
    );

    // End-to-end proof: the GPU run actually wrote the adapter to disk.
    let adapter = finished_path.unwrap_or(adapter);
    assert!(
        adapter.exists(),
        "adapter file should exist at {}",
        adapter.display()
    );
    adapter
}

/// Reload a smoke's adapter on the GPU it was trained on and forward once.
///
/// This is the reseed, reconstruct, forward path of
/// `.claude/rules/burn-lazy-param-init.md`, off the CPU backend.
pub fn reload_and_sample(adapter: &std::path::Path, device: &Device) {
    let model = loractl_core::adapter::load_adapter(adapter, device).expect("reload the adapter");
    assert_eq!(&model.fc1.weight.val().device(), device);
    let out = loractl_core::sample::run_sample(&model, 0, device).expect("sample on the GPU");
    assert!(
        out.logits.iter().all(|l| l.is_finite()),
        "reloaded logits should be finite"
    );
}

/// An allocation the device cannot make has to come back as an error from the
/// read of anything computed from it. That is how the trainer learns of an
/// out-of-memory instead of training on garbage, and why an export cannot write
/// a factor that was never computed (ADR-0005, Addendum 5).
///
/// 64 TiB, so it fails on every card without filling it.
pub fn a_failed_allocation_fails_the_read(device: &Device) {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let sum = |t: Tensor<2>| t.sum().try_into_scalar::<f32>();
    let healthy = || Tensor::<2>::ones([2, 6], device);
    assert_eq!(sum(healthy()).unwrap(), 12.0);

    let huge = Tensor::<2>::zeros([1 << 22, 1 << 22], device);
    let dependent = huge.slice([0..2, 0..6]) + 1.0;
    let err = sum(dependent.clone()).expect_err("computed from a failed allocation");
    println!("the read reported: {err}");

    // Joined before a healthy piece, as the text is before the image.
    let joined = |cat: fn(Vec<Tensor<2>>, usize) -> Tensor<2>| {
        sum(cat(vec![dependent.clone(), healthy()], 0))
    };
    joined(loractl_core::compute::cat).expect_err("one piece was never computed");
    // When this fails, burn reports it by itself and `compute::cat` can go.
    joined(Tensor::cat).expect("burn's own cat hides the failure");

    let mut set = LoraAdapters {
        deltas: vec![LoraDelta::new(4, 6, 2, 8.0, 0.0, device)],
        targets: vec!["transformer.h.0.attn.c_attn".into()],
    };
    set.deltas[0].lora_b.weight = Param::from_tensor(dependent);
    let path = std::env::temp_dir().join(format!("loractl-failed-{}", std::process::id()));
    let err = export_adapters(&set, ExportFormat::KohyaSs, None, &path)
        .expect_err("a factor that was never computed");
    assert!(format!("{err:#}").contains("lora_up"), "{err:#}");
    assert!(!path.exists());

    assert_eq!(sum(healthy()).expect("unrelated work still runs"), 12.0);
}

//! GPU portability smoke (M7, #18).
//!
//! Double-gated so it can NEVER run in CI: the whole file is `#![cfg(feature =
//! "wgpu")]` (not compiled in the default/offline build), and the test is
//! `#[ignore]`d (skipped even under `cargo test --features wgpu`). Run it
//! explicitly on a Metal-capable Mac:
//!
//! ```text
//! just test-wgpu
//! ```
//!
//! This is a PORTABILITY check, not a numerics-golden target — per ADR-0001,
//! GPU float-reduction order differs from ndarray, so the bit-exact parity
//! tests stay offline on ndarray. Here we only prove the real `BurnTrainer`
//! runs end-to-end on wgpu (Metal on this Mac): it emits one `Step`
//! per step with finite, decreasing loss and writes an adapter to disk — the
//! local evidence for acceptance criterion #1 ("a training run executes
//! end-to-end on a GPU backend selected from config").
//!
//! The config builder and run-and-assert driver live in `common/mod.rs`,
//! shared with the cuda sibling (`cuda_smoke.rs`). The f16 smoke is a separate
//! binary (`wgpu_f16_smoke.rs`): a process has one float precision per device.
#![cfg(feature = "wgpu")]

mod common;

use common::{
    a_failed_allocation_fails_the_read, gpu_device, reload_and_sample, run_smoke, smoke_config,
};
use loractl_core::config::{BackendKind, ComputeConfig};

#[test]
#[ignore = "requires a GPU (Metal on Apple Silicon); run via `just test-wgpu`"]
fn wgpu_training_smoke() {
    let steps = 120u64;
    let compute = ComputeConfig {
        backend: BackendKind::Wgpu,
        ..ComputeConfig::default()
    };
    let device = gpu_device(&compute, "Wgpu");
    let (config, out_dir) = smoke_config(compute, "wgpu", steps);
    let adapter = run_smoke(&config, steps, &device);
    reload_and_sample(&adapter, &device);

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
#[ignore = "requires a GPU (Metal on Apple Silicon); run via `just test-wgpu`"]
fn wgpu_failed_allocation_reaches_the_read() {
    let compute = ComputeConfig {
        backend: BackendKind::Wgpu,
        ..ComputeConfig::default()
    };
    a_failed_allocation_fails_the_read(&gpu_device(&compute, "Wgpu"));
}

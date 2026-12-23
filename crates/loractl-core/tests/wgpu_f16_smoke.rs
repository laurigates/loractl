//! The f16 sibling of `wgpu_smoke.rs`, gated the same way (`just test-wgpu`).
//!
//! It has its own binary because burn fixes a device's float precision for the
//! life of the process.
#![cfg(feature = "wgpu")]

mod common;

use common::{gpu_device, reload_and_sample, run_smoke, smoke_config};
use loractl_core::config::{BackendKind, ComputeConfig, Precision};

/// The M13 (#24) memory knobs on real Metal: `precision: f16` (halved weight
/// memory — the knob that fits the ~12B base on this host) combined with
/// `grad_checkpointing: true` (recompute activations) must train end-to-end.
/// Portability only — f16 numerics are looser, so the shared loose
/// loss-decrease bound applies and nothing is compared to the f32 goldens.
///
/// The adapter is reloaded at the same precision, the supported round trip:
/// burn-store keeps the file's f16 dtype.
#[test]
#[ignore = "requires a GPU (Metal on Apple Silicon); run via `just test-wgpu`"]
fn wgpu_f16_checkpointing_smoke() {
    let steps = 120u64;
    let compute = ComputeConfig {
        backend: BackendKind::Wgpu,
        precision: Precision::F16,
        grad_checkpointing: true,
        ..ComputeConfig::default()
    };
    let device = gpu_device(&compute, "Wgpu");
    let (config, out_dir) = smoke_config(compute, "wgpu-f16-ckpt", steps);
    let adapter = run_smoke(&config, steps, &device);
    reload_and_sample(&adapter, &device);

    let _ = std::fs::remove_dir_all(&out_dir);
}

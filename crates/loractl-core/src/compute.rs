//! `compute.*` config → burn [`Device`]: the one place a backend is named.
//!
//! burn 0.22 erases the backend from tensor types and carries it on the
//! device, so selecting a backend is constructing a value. A backend whose
//! cargo feature is absent has no constructor, hence the `cfg` pairs below:
//! the missing arm bails rather than falling back to the CPU.

use crate::config::{BackendKind, ComputeConfig, Precision};
use anyhow::{Result, bail};
use burn::tensor::{Device, FloatDType};

/// The always-available CPU device: the dataset encode, `sample`, and tests.
#[allow(deprecated)]
pub fn cpu_device() -> Device {
    // Scratch-only switch for comparing CPU backends in one build.
    match std::env::var("LORACTL_SCRATCH_CPU").as_deref() {
        #[cfg(feature = "flex")]
        Ok("flex") => Device::flex(),
        #[cfg(feature = "cpu")]
        Ok("cubecl") => Device::cpu(),
        Ok(other) => panic!("unknown or uncompiled CPU backend {other}"),
        Err(_) => Device::ndarray(),
    }
}

/// Resolve `compute.backend`/`compute.device` to a plain (non-autodiff)
/// device and set `compute.precision` as its default float dtype.
///
/// burn fixes a device's default dtypes for the life of the process at the
/// first tensor created on it, so a second run at another precision on the
/// same device fails here instead of training at the wrong one.
pub fn resolve_device(compute: &ComputeConfig) -> Result<Device> {
    let device = match compute.backend {
        BackendKind::Ndarray => cpu_device(),
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => {
            use burn::tensor::DeviceKind;
            Device::wgpu(match compute.device {
                0 => DeviceKind::DefaultDevice,
                index => DeviceKind::DiscreteGpu(index),
            })
        }
        #[cfg(not(feature = "wgpu"))]
        BackendKind::Wgpu => bail!(
            "config selected the 'wgpu' backend but this binary was built without it; \
             rebuild with `--features wgpu` (Metal on macOS, Vulkan/DX12 elsewhere)"
        ),
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => Device::cuda(compute.device),
        #[cfg(not(feature = "cuda"))]
        BackendKind::Cuda => bail!(
            "config selected the 'cuda' backend but this binary was built without it; \
             rebuild with `--features cuda` on a Linux+NVIDIA host (CUDA toolkit \
             required). cuda is not runnable on macOS"
        ),
        #[cfg(feature = "tch")]
        #[allow(deprecated)]
        BackendKind::Tch => Device::libtorch_cuda(compute.device),
        #[cfg(not(feature = "tch"))]
        BackendKind::Tch => bail!(
            "config selected the 'tch' backend but this binary was built without it; \
             rebuild with `--features tch` (a linked libtorch binary is required)"
        ),
        BackendKind::Candle => bail!("the candle backend was removed in burn 0.22"),
    };
    with_precision(device, compute.precision)
}

/// Make `precision` the device's default float dtype, or fail.
fn with_precision(mut device: Device, precision: Precision) -> Result<Device> {
    let want = match precision {
        Precision::F32 => FloatDType::F32,
        Precision::F16 => FloatDType::F16,
        Precision::Bf16 => FloatDType::BF16,
    };
    if device.settings().float_dtype != want
        && let Err(err) = device.configure(want)
    {
        bail!("compute.precision = {precision:?} cannot be set on {device:?}: {err}");
    }
    Ok(device)
}

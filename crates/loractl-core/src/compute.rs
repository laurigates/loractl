//! `compute.*` config to burn [`Device`]: the one place a backend is named.
//!
//! burn 0.22 keeps the backend on the device instead of in the tensor type, so
//! selecting a backend is constructing a value. A backend whose cargo feature
//! is absent has no constructor, hence the `cfg` pairs below: the missing arm
//! is an error, never a fallback to the CPU.
//!
//! `Device::default()` is not used in this crate (`tests/device_defaults.rs`):
//! it means the best compiled backend, CUDA first and without autodiff, not the
//! one the config selected.

use crate::config::{BackendKind, CANDLE_REMOVED, ComputeConfig, Precision};
use anyhow::{Result, bail};
use burn::tensor::Tensor;
use burn::tensor::{Device, DeviceError, FloatDType};

/// The always-available CPU device: the dataset encode, `sample`, and tests.
#[allow(deprecated)] // ndarray stays the CPU backend until #226 decides on flex
pub fn cpu_device() -> Device {
    Device::ndarray()
}

/// Resolve `compute.backend` and `compute.device` to a device without autodiff,
/// with `compute.precision` as its default float dtype.
///
/// burn fixes that dtype for the life of the process at the first tensor
/// created on the device, so a second run at another precision on the same
/// device (possible inside one `loractl-api`) is an error here.
pub fn resolve_device(compute: &ComputeConfig) -> Result<Device> {
    check_precision(compute)?;
    with_precision(select_device(compute)?, compute.precision)
}

/// Is this binary able to run `compute` at all? Touches no hardware.
pub(crate) fn validate(compute: &ComputeConfig) -> Result<()> {
    check_precision(compute)?;
    select_device(compute).map(drop)
}

/// Refuse the precisions a backend cannot train at.
fn check_precision(compute: &ComputeConfig) -> Result<()> {
    let precision = compute.precision;
    match (compute.backend, precision) {
        (_, Precision::F32)
        | (BackendKind::Wgpu, Precision::F16)
        | (BackendKind::Metal, Precision::Bf16) => Ok(()),
        (BackendKind::Candle, _) => bail!(CANDLE_REMOVED),
        (BackendKind::Metal, Precision::F16) => bail!(
            "compute.precision = f16 is not wired on the metal backend; use bf16 (same \
             memory, f32-like range) or f32"
        ),
        // burn's f16 autodiff produced exactly-zero adapter gradients on the
        // RTX 4090 under burn 0.21 (tracel-ai/burn#5162,
        // examples/grad_compare.rs). Not re-measured on 0.22.
        (BackendKind::Cuda, _) => bail!(
            "compute.precision = {precision:?} is not supported on the cuda backend — burn's \
             non-f32 autodiff is broken on cuda (exactly-zero adapter gradients, \
             tracel-ai/burn#5162); set compute.precision to f32"
        ),
        (backend, Precision::F16) => bail!(
            "compute.precision = f16 is only supported on the wgpu backend (selected \
             backend: {backend:?}); set compute.precision to f32 or switch \
             compute.backend to wgpu"
        ),
        (backend, Precision::Bf16) => bail!(
            "compute.precision = bf16 is only supported on the metal backend (selected \
             backend: {backend:?}); set compute.precision to f32 or switch \
             compute.backend to metal"
        ),
    }
}

/// The device `compute.backend` and `compute.device` name.
fn select_device(compute: &ComputeConfig) -> Result<Device> {
    Ok(match compute.backend {
        BackendKind::Ndarray => cpu_device(),
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => Device::wgpu(gpu_kind(compute.device)),
        #[cfg(not(feature = "wgpu"))]
        BackendKind::Wgpu => bail!(
            "config selected the 'wgpu' backend but this binary was built without it; \
             rebuild with `--features wgpu` (Metal on macOS, Vulkan/DX12 elsewhere)"
        ),
        #[cfg(feature = "metal")]
        BackendKind::Metal => Device::metal(gpu_kind(compute.device)),
        #[cfg(not(feature = "metal"))]
        BackendKind::Metal => bail!(
            "config selected the 'metal' backend but this binary was built without it; \
             rebuild with `--features metal` on macOS"
        ),
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => Device::cuda(compute.device),
        #[cfg(not(feature = "cuda"))]
        BackendKind::Cuda => bail!(
            "config selected the 'cuda' backend but this binary was built without it; \
             rebuild with `--features cuda` on a Linux+NVIDIA host. cuda is not \
             runnable on macOS"
        ),
        #[cfg(feature = "tch")]
        #[allow(deprecated)]
        BackendKind::Tch => Device::libtorch_cuda(compute.device),
        #[cfg(not(feature = "tch"))]
        BackendKind::Tch => bail!(
            "config selected the 'tch' backend but this binary was built without it; \
             rebuild with `--features tch` (a linked libtorch binary is required)"
        ),
        BackendKind::Candle => bail!(CANDLE_REMOVED),
    })
}

/// The wgpu/Metal device for a config index. 0 is the adapter wgpu selects.
#[cfg(feature = "wgpu")]
fn gpu_kind(index: usize) -> burn::tensor::DeviceKind {
    use burn::tensor::DeviceKind;
    match index {
        0 => DeviceKind::DefaultDevice,
        index => DeviceKind::DiscreteGpu(index),
    }
}

/// [`Tensor::cat`], except that a failed input fails the result.
///
/// burn writes the pieces into one new buffer, and cubecl clears a buffer's
/// failure mark on every successful write. A healthy last piece would therefore
/// hide that an earlier one was never computed, and training would go on over
/// garbage. Adding a zero computed from one element of each earlier piece to the
/// last one carries the failure over without changing a value: a NaN or ±inf
/// element times zero is NaN, so those zeros are masked back to zero.
pub fn cat<const D: usize>(mut parts: Vec<Tensor<D>>, dim: usize) -> Tensor<D> {
    if let Some(mut last) = parts.pop() {
        for part in parts.iter().filter(|p| !p.dims().contains(&0)) {
            let zero = part.clone().detach().slice([(); D].map(|()| 0..1)) * 0.0;
            let zero = zero.clone().mask_fill(zero.is_nan(), 0.0);
            last = last + zero;
        }
        parts.push(last);
    }
    Tensor::cat(parts, dim)
}

/// Make `precision` the default float dtype of `device`, and hold it: a device
/// left at its default would still take another run's precision until its first
/// tensor.
fn with_precision(mut device: Device, precision: Precision) -> Result<Device> {
    let want = match precision {
        Precision::F32 => FloatDType::F32,
        Precision::F16 => FloatDType::F16,
        Precision::Bf16 => FloatDType::BF16,
    };
    match device.configure(want) {
        Ok(()) => {}
        Err(DeviceError::AlreadyInitialized { .. }) => {
            let current = device.settings().float_dtype;
            if current != want {
                bail!(
                    "compute.precision {want:?} cannot be used on {device:?}, which is set to \
                     {current:?}. A process fixes a device's precision at the first run that \
                     uses it, so a run at another one needs a new process"
                );
            }
        }
        Err(err) => bail!("compute.precision {want:?} cannot be used on {device:?}: {err}"),
    }
    Ok(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cat_changes_neither_values_nor_gradients() {
        let device = cpu_device().autodiff();
        let run = |join: fn(Vec<Tensor<2>>, usize) -> Tensor<2>| {
            let a = Tensor::<2>::from_floats([[1.5, -2.0]], &device).require_grad();
            let b = Tensor::<2>::from_floats([[3.0, 0.25]], &device).require_grad();
            let out = join(vec![a.clone(), b.clone()], 0);
            let grads = out.clone().powi_scalar(2).sum().backward();
            [
                out.inner(),
                a.grad(&grads).unwrap(),
                b.grad(&grads).unwrap(),
            ]
            .map(|t| t.into_data())
        };
        assert_eq!(run(cat), run(Tensor::cat));

        let empty = Tensor::<2>::zeros([0, 2], &device);
        let one = Tensor::<2>::ones([1, 2], &device);
        assert_eq!(cat(vec![empty, one], 0).dims(), [1, 2]);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let a = Tensor::<2>::from_floats([[bad, 1.0]], &device);
            let b = Tensor::<2>::from_floats([[3.0, 0.25]], &device);
            let last = cat(vec![a, b], 0).narrow(0, 1, 1).into_data();
            assert_eq!(last.try_to_vec::<f32>().unwrap(), [3.0, 0.25], "{bad}");
        }
    }

    /// The device's dtype is process-wide, so this shares the CPU device with
    /// every other test in the binary and must leave it at f32. ndarray has no
    /// f16, so burn refuses it before checking whether the device is in use; that
    /// is not a precision conflict, and a new process would not help.
    #[test]
    fn an_unsupported_precision_is_not_reported_as_a_conflict() {
        let compute = ComputeConfig::default();
        let device = resolve_device(&compute).expect("f32 on the CPU");
        let one = Tensor::<1>::ones([1], &device);
        assert_eq!(one.dtype(), burn::tensor::DType::F32);

        let err = with_precision(cpu_device(), Precision::F16)
            .expect_err("ndarray has no f16")
            .to_string();
        assert!(
            err.contains("F16") && err.contains("does not support"),
            "{err}"
        );
        assert!(!err.contains("new process"), "{err}");
        resolve_device(&compute).expect("the used device keeps its precision");
    }

    #[test]
    fn only_the_wired_precisions_pass() {
        let check = |backend, precision| {
            check_precision(&ComputeConfig {
                backend,
                precision,
                ..ComputeConfig::default()
            })
        };
        use BackendKind::*;
        for backend in [Ndarray, Wgpu, Metal, Cuda, Tch] {
            check(backend, Precision::F32).expect("f32 runs everywhere");
            let f16 = check(backend, Precision::F16);
            assert_eq!(f16.is_ok(), backend == Wgpu, "f16 on {backend:?}: {f16:?}");
            let bf16 = check(backend, Precision::Bf16);
            assert_eq!(
                bf16.is_ok(),
                backend == Metal,
                "bf16 on {backend:?}: {bf16:?}"
            );
        }
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn a_backend_that_was_not_compiled_in_is_named_with_its_feature() {
        let err = validate(&ComputeConfig {
            backend: BackendKind::Metal,
            ..ComputeConfig::default()
        })
        .expect_err("metal is not in this build")
        .to_string();
        assert!(err.contains("--features metal"), "{err}");
    }
}

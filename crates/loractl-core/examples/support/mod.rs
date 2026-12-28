//! Shared by the numerics diagnostics (`grad_compare`, `quant_grad_compare`,
//! `metal_bisect`): named backend arms, and one training step on the tiny-krea2
//! bundle with inputs that are identical on every arm.
//!
//! burn fixes a device's float precision at the first tensor of the process, so
//! two arms that differ only in precision cannot share one. [`run_arm`] runs an
//! arm in a child process of the same example.
#![allow(dead_code)] // each example uses a subset

use anyhow::{Context, Result, anyhow, bail};
use burn::module::{Module, Param};
use burn::optim::GradientsParams;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use burn_store::{
    FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter,
    SafetensorsStore,
};
use loractl_core::adapters::{LoraAdapters, build_adapters};
use loractl_core::config::{LoraConfig, TargetSpec};
use loractl_core::cpu_device;
use loractl_core::mmdit::{Mmdit, MmditConfig, Positions, krea2_positions, patchify};
use std::path::Path;
use std::process::{Command, Stdio};

/// The f32 CPU arm every other arm is compared with.
pub const TRUTH: &str = "ndarray-f32";

/// Every GPU arm, whether or not this build contains it.
pub const GPU_ARMS: [&str; 6] = [
    "wgpu-f32",
    "wgpu-f16",
    "metal-f32",
    "metal-bf16",
    "cuda-f32",
    "cuda-f16",
];

/// The device and the precision an arm's name stands for. `None` when the build
/// lacks the arm's backend.
fn parse_arm(arm: &str) -> Result<Option<(Device, FloatDType)>> {
    let (backend, precision) = arm
        .split_once('-')
        .with_context(|| format!("arm {arm:?} is not <backend>-<precision>"))?;
    let device = match backend {
        "ndarray" => Some(cpu_device()),
        #[cfg(feature = "wgpu")]
        "wgpu" => Some(Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)),
        #[cfg(feature = "metal")]
        "metal" => Some(Device::metal(burn::tensor::DeviceKind::DefaultDevice)),
        #[cfg(feature = "cuda")]
        "cuda" => Some(Device::cuda(0)),
        #[cfg(not(feature = "wgpu"))]
        "wgpu" => None,
        #[cfg(not(feature = "metal"))]
        "metal" => None,
        #[cfg(not(feature = "cuda"))]
        "cuda" => None,
        other => bail!("unknown backend {other:?} in arm {arm:?}"),
    };
    let dtype = match precision {
        "f32" => FloatDType::F32,
        "f16" => FloatDType::F16,
        "bf16" => FloatDType::BF16,
        other => bail!("unknown precision {other:?} in arm {arm:?}"),
    };
    Ok(device.map(|device| (device, dtype)))
}

/// The device behind an arm's name, with its precision set. `None` when the
/// build lacks the arm's backend.
///
/// Not `compute::resolve_device`: that refuses the precisions the trainer does
/// not support, and those are the arms these diagnostics exist for.
pub fn arm_device(arm: &str) -> Result<Option<Device>> {
    parse_arm(arm)?
        .map(|(mut device, dtype)| {
            if device.settings().float_dtype != dtype {
                device.configure(dtype).map_err(|e| anyhow!("{arm}: {e}"))?;
            }
            Ok(device)
        })
        .transpose()
}

/// Run `args` plus `--arm <arm>` in a child process of this example and return
/// its last stdout line parsed as a [`Step`]. `Ok(None)`: the arm is not in
/// this build. A child that crashes is an error, which the caller reports as
/// that arm's result.
pub fn run_arm(args: &[String], arm: &str) -> Result<Option<Step>> {
    // Only a lookup: a precision set here would stay for the later arms.
    if parse_arm(arm)?.is_none() {
        return Ok(None);
    }
    let output = Command::new(std::env::current_exe()?)
        .args(args)
        .args(["--arm", arm])
        .stderr(Stdio::inherit())
        .output()?;
    if !output.status.success() {
        bail!("the {arm} process ended with {}", output.status);
    }
    let stdout = String::from_utf8(output.stdout)?;
    let line = stdout.lines().last().context("no output")?;
    Ok(Some(Step::from_json(line)?))
}

/// The value of `--arm`, when this process is a child of [`run_arm`].
pub fn requested_arm(args: &[String]) -> Option<&str> {
    let at = args.iter().position(|a| a == "--arm")?;
    args.get(at + 1).map(String::as_str)
}

/// Deterministic pseudo-random values in [-1, 1], identical on every backend.
pub fn det_vals(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// The largest absolute element.
pub fn max_abs<const D: usize>(t: Tensor<D>) -> f32 {
    t.abs().max().into_scalar::<f32>()
}

/// The tiny-krea2 MMDiT with its checkpoint loaded, as the trainer loads it.
pub fn load_mmdit(base: &Path, device: &Device) -> Result<Mmdit> {
    let mut mmdit = Mmdit::init(MmditConfig::tiny_krea2(), device);
    let remapper = KeyRemapper::from_patterns(Mmdit::key_remap().to_vec()).unwrap();
    let cast = FloatCastAdapter::to(device.settings().float_dtype.into());
    let mut store = SafetensorsStore::from_file(base.join("raw.safetensors"))
        .remap(remapper)
        // `BaseLinear` is an enum: without this its variant name lands in the
        // key path and nothing matches the checkpoint.
        .skip_enum_variants(true)
        .with_from_adapter(PyTorchToBurnAdapter.chain(cast));
    let result = mmdit.load_from(&mut store)?;
    if !result.errors.is_empty() {
        bail!("load errors: {:?}", result.errors);
    }
    Ok(mmdit)
}

/// Rank-4 adapters on the sites `pattern` matches, with a deterministic `A`: the
/// backend RNG streams differ, and every arm has to train the same network.
pub fn det_adapters(mmdit: &Mmdit, pattern: &str, device: &Device) -> LoraAdapters {
    let lora = LoraConfig {
        rank: 4,
        alpha: 8.0,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: pattern.into(),
            rank: None,
            alpha: None,
        }],
    };
    let mut set =
        build_adapters(&mmdit.injectable_sites(), &lora, device).expect("valid target patterns");
    for (i, delta) in set.deltas.iter_mut().enumerate() {
        let [d_in, rank] = delta.lora_a.weight.dims();
        let vals: Vec<f32> = det_vals(d_in * rank, 100 + i as u32)
            .iter()
            .map(|v| v * 0.05)
            .collect();
        delta.lora_a.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(vals, [d_in, rank]),
            device,
        ));
    }
    set
}

/// The deterministic batch: latent `[1, 4, 8, 8]`, conditioning `[1, 16, 2, 32]`,
/// a full mask and t = 0.5.
pub struct Batch {
    /// The clean latent, tracked when the caller asked for its gradient.
    pub latent: Tensor<4>,
    pub img: Tensor<3>,
    pub cond: Tensor<4>,
    pub t: Tensor<1>,
    pub pos: Positions,
    pub mask: Tensor<2>,
    pub target: Tensor<3>,
}

pub fn det_batch(track_input: bool, device: &Device) -> Batch {
    const T: f32 = 0.5;
    let patch = MmditConfig::tiny_krea2().patch;
    let (b, z, h, w) = (1usize, 4usize, 8usize, 8usize);
    let image = |seed| {
        Tensor::<4>::from_data(
            TensorData::new(det_vals(b * z * h * w, seed), [b, z, h, w]),
            device,
        )
    };
    let latent = image(7);
    let latent = if track_input {
        latent.require_grad()
    } else {
        latent
    };
    let eps = image(13);
    let xt = latent.clone() * (1.0 - T) + eps.clone() * T;
    let (gh, gw) = (h / patch, w / patch);
    Batch {
        img: patchify(xt, patch),
        cond: Tensor::from_data(
            TensorData::new(det_vals(16 * 2 * 32, 11), [b, 16, 2, 32]),
            device,
        ),
        t: Tensor::from_data(TensorData::new(vec![T; b], [b]), device),
        pos: krea2_positions(16, gh, gw, b),
        mask: Tensor::ones([b, 16 + gh * gw], device),
        target: patchify(eps - latent.clone(), patch),
        latent,
    }
}

/// What varies between the diagnostics' steps.
#[derive(Clone, Copy)]
pub struct StepOptions {
    /// Quantize the base to int8, which routes it through `QuantMatmulT`.
    pub quantize: bool,
    /// Track the latent, which makes the backward unpruned.
    pub track_input: bool,
    /// Folded into the loss and divided back out of the reported gradients:
    /// without it the tiny model's ~1e-6 gradients underflow f16.
    pub loss_scale: f32,
}

impl Default for StepOptions {
    fn default() -> Self {
        Self {
            quantize: false,
            track_input: false,
            loss_scale: 16384.0,
        }
    }
}

/// The loss and the per-site `(path, max |dA|, max |dB|)`, sorted by path.
#[derive(Clone, Debug)]
pub struct Step {
    pub loss: f32,
    pub sites: Vec<(String, f32, f32)>,
}

impl Step {
    /// One line of JSON. The floats travel as bits: JSON has no NaN.
    pub fn to_json(&self) -> String {
        let sites: Vec<_> = (self.sites.iter())
            .map(|(s, a, b)| (s, a.to_bits(), b.to_bits()))
            .collect();
        serde_json::json!({ "loss": self.loss.to_bits(), "sites": sites }).to_string()
    }

    fn from_json(line: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(line)?;
        let sites: Vec<(String, u32, u32)> = serde_json::from_value(value["sites"].clone())?;
        let loss: u32 = serde_json::from_value(value["loss"].clone())?;
        Ok(Self {
            loss: f32::from_bits(loss),
            sites: (sites.into_iter())
                .map(|(s, a, b)| (s, f32::from_bits(a), f32::from_bits(b)))
                .collect(),
        })
    }

    /// The same sites with NaN values, for an arm that did not run.
    pub fn missing(&self) -> Self {
        Self {
            loss: f32::NAN,
            sites: (self.sites.iter())
                .map(|(s, _, _)| (s.clone(), f32::NAN, f32::NAN))
                .collect(),
        }
    }
}

/// One forward and backward over the loaded tiny-krea2 bundle, set up as the
/// trainer does it: the frozen base on `device`, the adapters and the batch on
/// its autodiff twin.
pub fn tiny_step(base: &Path, device: &Device, options: StepOptions) -> Result<Step> {
    let mmdit = load_mmdit(base, device)?;
    let mmdit = if options.quantize {
        mmdit.into_quantized(QuantValue::Q8S, device)
    } else {
        mmdit
    }
    .no_grad();

    let ad = device.clone().autodiff();
    let set = det_adapters(&mmdit, r"blocks\.", &ad);
    let batch = det_batch(options.track_input, &ad);
    let pred =
        mmdit.forward_with_adapters(batch.img, batch.cond, batch.t, batch.pos, batch.mask, &set);
    let diff = pred - batch.target;
    let loss = diff.clone().mul(diff).mean();
    let loss_value = loss.clone().into_scalar::<f32>();

    let grads = GradientsParams::from_grads((loss * options.loss_scale).backward(), &set);
    let largest = |id| {
        grads
            .get::<2>(id)
            .map_or(f32::NAN, |g| max_abs(g) / options.loss_scale)
    };
    let mut sites: Vec<_> = (set.deltas.iter().zip(&set.targets))
        .map(|(delta, site)| {
            (
                site.clone(),
                largest(delta.lora_a.weight.id),
                largest(delta.lora_b.weight.id),
            )
        })
        .collect();
    sites.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Step {
        loss: loss_value,
        sites,
    })
}

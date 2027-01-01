//! Resident footprint of a quantized frozen base, measured on the GPU with random
//! tensors (#204, Gate 1). No weights and no model code: what a quantized tensor
//! occupies depends on its shape only.
//!
//! For one arm (a list of weight shapes) it builds each `[d_out, d_in]` as a
//! random f32 tensor on the device, quantizes it as the trainer's loader does
//! (`quantize_linear_weight_chunked` at the default chunk threshold), keeps the
//! result and drops the f32. Then it runs `quant_probe`'s `sync`,
//! `memory_cleanup`, `sync` bracket and reads the card.
//!
//! ## Arms
//!
//! - `krea2`: every base linear of the Krea 2 MMDiT. The calibration arm:
//!   ADR-0005 has a measured resident figure for the real model.
//! - `h3-all`: every 2-D weight of the MiniMax H3 denoiser.
//! - `h3-no-adaln`: the same without the 50 `adaln_proj.linear.weight`.
//! - `h3-adaln-only`: those 50.
//! - `h3-pruned`: what a run on the pruned checkpoint would hold. The 200 block
//!   linears are quantized; the token refiner, the folded AdaLN, the embedders,
//!   heads, norms and biases stay f32, the precision the trainer requires with a
//!   quantized base on cuda. The other arms leave such tensors out.
//!
//! ## Reading the summary
//!
//! One `QUANT_FOOTPRINT_SUMMARY` line, every size in MiB:
//!
//! - `analytic_mib`: `packed_resident_bytes` plus the f32 tensors.
//! - `cuda_mib`: the same with cubecl's row padding (`cuda_resident_bytes`).
//!   `allocator_in_use_mib` is the allocator's own count and should match it
//!   to within a few MiB; if it does not, the padding rule is wrong.
//! - `plain_mib`: the share of both that is f32.
//! - `baseline_mib`, `peak_mib`, `after_load_mib`, `after_reclaim_mib`: memory
//!   used on the whole card, other processes included. `peak_mib` is polled every
//!   200 ms, so a shorter spike can be missed.
//! - `allocator_reserved_mib`: the pages this process holds after the reclaim. It
//!   does not depend on other processes. Above `allocator_in_use_mib` it is
//!   unused page space; what `after_reclaim_mib - baseline_mib` has on top is the
//!   CUDA context, unless another process changed.
//! - `tenants`, `tenants_after`: the other processes on the card and what each
//!   holds, before and after. If they differ, the whole-card figures moved for a
//!   reason that is not this probe.
//! - `missing_values`: values of the arm that the run was not holding when the
//!   card was read, counted from the kept tensors' own shapes.
//! - `status`: `ok`, or `INVALID` when the device logged a warning, a kept tensor
//!   could not be read back, or `missing_values` is not 0. Since cubecl 0.11 a
//!   failed allocation is logged and not raised, so an `INVALID` line is not a
//!   measurement. The exit code is non-zero then.
//!
//! It does not measure activations or a training step (`step_probe` does), and it
//! says nothing about whether the AdaLN projections can be removed or folded.
//!
//! ## `--cleanup-every N`
//!
//! On burn 0.22 the quantize pass, not the step, was the Krea 2 run's peak
//! (ADR-0005 Addendum 6): freed f32 buffers stay in the allocator's pool. This
//! returns them to the driver after every N tensors. The default is 1, the
//! setting that leaves the least behind: the largest arm needs nearly the whole
//! card, and one extra sync per tensor costs little over at most a few hundred
//! tensors. `0` never cleans up inside the loop, which is what the trainer's
//! loader does today.
//!
//! ## Usage
//!
//! Linux and NVIDIA, built with `--features cuda`:
//!
//! ```text
//! just quant-footprint h3-pruned [--quant int4|int8] [--cleanup-every N]
//! ```
//!
//! It refuses to start when the card has less free memory than the arm must
//! occupy. Filling the card would fail the other processes on it too.

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Distribution, Tensor};
use loractl_core::bench::resident_vram_mib;
use loractl_core::config::{DEFAULT_DEQUANT_CHUNK_MIB, Quant};
use loractl_core::cpu_device;
use loractl_core::mmdit::{BaseLinear, Mmdit, MmditConfig};
use loractl_core::quant::{
    cuda_resident_bytes, packed_resident_bytes, quant_value, quantize_linear_weight_chunked,
};
use std::fmt;
use std::process::Command;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const ARMS: [&str; 5] = [
    "krea2",
    "h3-all",
    "h3-no-adaln",
    "h3-adaln-only",
    "h3-pruned",
];

/// Every H3 denoiser tensor as diffusers names it (`just h3-shapes-reference`).
const H3_GOLDEN: &str = include_str!("../tests/golden/h3_shapes.json");

const ADALN_WEIGHT: &str = "adaln_proj.linear.weight";

/// The curve basis of the pruned checkpoint: its width, and the table of
/// timesteps that replaces the time embedder.
const ADALN_BASIS: usize = 8;
const ADALN_TABLE: [usize; 2] = [1025, ADALN_BASIS];

/// Prints and counts what the GPU stack logs at WARN and above.
struct DeviceLog;

static DEVICE_WARNINGS: AtomicU64 = AtomicU64::new(0);

impl log::Log for DeviceLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
            && ["cubecl", "cubek", "burn"]
                .iter()
                .any(|stack| metadata.target().starts_with(stack))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            DEVICE_WARNINGS.fetch_add(1, Ordering::Relaxed);
            eprintln!("  device {}: {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

#[derive(Debug, PartialEq)]
struct Args {
    arm: String,
    value: QuantValue,
    cleanup_every: usize,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut arm = None;
    let mut quant = Quant::Int4;
    let mut cleanup_every = 1;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quant" => {
                let val = args.next().context("--quant needs a value (int4|int8)")?;
                quant = Quant::from_str(&val).map_err(|e| anyhow!(e))?;
            }
            "--cleanup-every" => {
                let val = args.next().context("--cleanup-every needs a count")?;
                cleanup_every = val
                    .parse()
                    .with_context(|| format!("--cleanup-every expects a count, got {val:?}"))?;
            }
            flag if flag.starts_with("--") => {
                bail!("unknown flag {flag} (expected --quant, --cleanup-every)")
            }
            _ if arm.is_some() => bail!("one arm per run, got a second one: {arg:?}"),
            _ => arm = Some(arg),
        }
    }
    Ok(Args {
        arm: arm.with_context(|| format!("arg 1: an arm, one of {}", ARMS.join(", ")))?,
        value: quant_value(quant).context("--quant none has no quantized footprint")?,
        cleanup_every,
    })
}

/// What one run puts on the card.
#[derive(Debug, Default)]
struct Arm {
    /// Weights to quantize, `[d_out, d_in]`.
    quantized: Vec<[usize; 2]>,
    /// Shapes of the tensors that stay f32.
    plain: Vec<Vec<usize>>,
}

impl Arm {
    fn plain_bytes(&self) -> u64 {
        let values: usize = self.plain.iter().map(|s| s.iter().product::<usize>()).sum();
        values as u64 * 4
    }

    /// The whole arm: the quantized weights by `size`, plus the f32 tensors.
    fn resident_bytes(&self, size: fn(usize, usize, QuantValue) -> u64, value: QuantValue) -> u64 {
        let quantized: u64 = self.quantized.iter().map(|&[o, i]| size(o, i, value)).sum();
        quantized + self.plain_bytes()
    }

    fn params(&self) -> usize {
        self.quantized.iter().map(|[o, i]| o * i).sum()
    }

    /// The least free memory that can hold the arm while its largest f32 weight
    /// is still there. The CUDA context and unused page space come on top.
    fn bytes_needed(&self, value: QuantValue) -> u64 {
        let largest = self.quantized.iter().map(|[o, i]| o * i).max().unwrap_or(0);
        self.resident_bytes(cuda_resident_bytes, value) + largest as u64 * 4
    }
}

fn build_arm(name: &str) -> Result<Arm> {
    let quantized = match name {
        "krea2" => krea2_weights(),
        "h3-all" => h3_weights(|_| true)?,
        "h3-no-adaln" => h3_weights(|name| !name.ends_with(ADALN_WEIGHT))?,
        "h3-adaln-only" => h3_weights(|name| name.ends_with(ADALN_WEIGHT))?,
        "h3-pruned" => return h3_pruned(),
        other => bail!("unknown arm {other:?}, expected one of {}", ARMS.join(", ")),
    };
    Ok(Arm {
        quantized,
        plain: Vec::new(),
    })
}

/// Every Krea 2 base linear as `[d_out, d_in]`. The model's parameters are lazy,
/// so this draws no weight.
fn krea2_weights() -> Vec<[usize; 2]> {
    Mmdit::init(MmditConfig::krea2(), &cpu_device())
        .all_base_linears_mut()
        .into_iter()
        .filter_map(|(_, base)| match base {
            BaseLinear::Plain(linear) => {
                let [d_in, d_out] = linear.weight.lazy_shape().dims();
                Some([d_out, d_in])
            }
            BaseLinear::Quant(_) => None,
        })
        .collect()
}

fn h3_tensors() -> Result<Vec<(String, Vec<usize>)>> {
    let golden: serde_json::Value = serde_json::from_str(H3_GOLDEN)?;
    Ok(serde_json::from_value(golden["tensors"].clone())?)
}

fn h3_weights(keep: impl Fn(&str) -> bool) -> Result<Vec<[usize; 2]>> {
    Ok(h3_tensors()?
        .into_iter()
        .filter(|(name, _)| keep(name))
        .filter_map(|(_, shape)| shape.try_into().ok())
        .collect())
}

/// The pruned checkpoint in the original layout, derived from the diffusers
/// shapes: q, k and v are one weight, the AdaLN weights are folded onto
/// [`ADALN_BASIS`] inputs, and a table replaces the time embedder.
fn h3_pruned() -> Result<Arm> {
    let mut arm = Arm {
        quantized: Vec::new(),
        plain: vec![ADALN_TABLE.to_vec()],
    };
    for (name, mut shape) in h3_tensors()? {
        if name.starts_with("time_embedder.")
            || name.ends_with(".to_k.weight")
            || name.ends_with(".to_v.weight")
        {
            continue;
        }
        let folded = name.ends_with(ADALN_WEIGHT) || name == "norm_out.linear.weight";
        if name.ends_with(".to_q.weight") {
            shape[0] *= 3;
        } else if folded {
            shape[1] = ADALN_BASIS;
        }
        match shape[..] {
            [d_out, d_in] if name.starts_with("transformer_blocks.") && !folded => {
                arm.quantized.push([d_out, d_in]);
            }
            _ => arm.plain.push(shape),
        }
    }
    Ok(arm)
}

/// Another process's memory on the card.
#[derive(Debug, Clone, PartialEq)]
struct Tenant {
    name: String,
    /// As `nvidia-smi` prints it: a number of MiB, or a note such as `[N/A]`.
    mib: String,
}

/// `name:mib|name:mib`, without spaces so that the summary splits on them.
struct Tenants(Vec<Tenant>);

impl fmt::Display for Tenants {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("none");
        }
        let each: Vec<_> = (self.0.iter())
            .map(|t| format!("{}:{}", t.name, t.mib))
            .collect();
        f.write_str(&each.join("|").replace(char::is_whitespace, "_"))
    }
}

/// Parse `pid, process_name, used_gpu_memory` rows, leaving out `own_pid`.
fn parse_tenants(rows: &str, own_pid: u32) -> Vec<Tenant> {
    rows.lines()
        .filter_map(|row| {
            let (pid, rest) = row.split_once(',')?;
            let (path, mib) = rest.rsplit_once(',')?;
            (pid.trim() != own_pid.to_string()).then(|| Tenant {
                name: path.trim().rsplit('/').next().unwrap_or(path).to_string(),
                mib: mib.trim().to_string(),
            })
        })
        .collect()
}

fn nvidia_smi(query: &str) -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits", "--id=0"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `None` when `nvidia-smi` cannot answer.
fn tenants() -> Option<Tenants> {
    nvidia_smi("--query-compute-apps=pid,process_name,used_gpu_memory")
        .map(|rows| Tenants(parse_tenants(&rows, std::process::id())))
}

fn free_vram_mib() -> Option<u64> {
    nvidia_smi("--query-gpu=memory.free")?.trim().parse().ok()
}

/// Polls the card's used memory into a running maximum.
struct PeakWatch {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

impl PeakWatch {
    fn start() -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (peak, stop) = (Arc::clone(&peak), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Some(now) = resident_vram_mib() else {
                        return;
                    };
                    peak.fetch_max(now, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(200));
                }
            })
        };
        Self { peak, stop, thread }
    }

    fn finish(self) -> Option<u64> {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.join().ok()?;
        Some(self.peak.load(Ordering::Relaxed)).filter(|&mib| mib > 0)
    }
}

/// Bytes in whole MiB, rounded up.
fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// One run's readings. A reading is `None` where the host has no `nvidia-smi` or
/// the backend no allocator report.
struct Report {
    arm: String,
    value: QuantValue,
    cleanup_every: usize,
    sites: usize,
    params: usize,
    analytic_bytes: u64,
    cuda_bytes: u64,
    plain_bytes: u64,
    baseline_mib: Option<u64>,
    peak_mib: Option<u64>,
    after_load_mib: Option<u64>,
    after_reclaim_mib: Option<u64>,
    allocator_in_use_bytes: Option<u64>,
    allocator_reserved_bytes: Option<u64>,
    tenants: Option<Tenants>,
    tenants_after: Option<Tenants>,
    unreadable: usize,
    missing_values: u64,
    device_warnings: u64,
}

impl Report {
    fn is_valid(&self) -> bool {
        self.device_warnings == 0 && self.unreadable == 0 && self.missing_values == 0
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn or_unavailable(reading: Option<impl fmt::Display>) -> String {
            reading.map_or("unavailable".into(), |r| r.to_string())
        }
        write!(
            f,
            "QUANT_FOOTPRINT_SUMMARY arm={} value=int{} sites={} params={} analytic_mib={} \
             cuda_mib={} plain_mib={} cleanup_every={} baseline_mib={} peak_mib={} \
             after_load_mib={} after_reclaim_mib={} allocator_in_use_mib={} \
             allocator_reserved_mib={} tenants={} tenants_after={} unreadable={} \
             missing_values={} device_warnings={} status={}",
            self.arm,
            self.value.size_bits(),
            self.sites,
            self.params,
            mib(self.analytic_bytes),
            mib(self.cuda_bytes),
            mib(self.plain_bytes),
            self.cleanup_every,
            or_unavailable(self.baseline_mib),
            or_unavailable(self.peak_mib),
            or_unavailable(self.after_load_mib),
            or_unavailable(self.after_reclaim_mib),
            or_unavailable(self.allocator_in_use_bytes.map(mib)),
            or_unavailable(self.allocator_reserved_bytes.map(mib)),
            or_unavailable(self.tenants.as_ref()),
            or_unavailable(self.tenants_after.as_ref()),
            self.unreadable,
            self.missing_values,
            self.device_warnings,
            if self.is_valid() { "ok" } else { "INVALID" },
        )
    }
}

/// Random and not constant: min-max calibration of an all-zero weight gives a
/// zero scale.
fn random<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::random(shape, Distribution::Uniform(-1.0, 1.0), device)
}

/// Wait for the queued work, then return the allocator's free pages.
fn reclaim(device: &Device) -> Result<()> {
    let sync = || device.sync().map_err(|e| anyhow!("sync: {e:?}"));
    sync()?;
    device.memory_cleanup();
    sync()
}

/// Whether a kept tensor holds data. A buffer whose allocation failed fails the
/// read, and the maximum of thousands of uniform draws is above zero.
fn is_readable<const D: usize>(tensor: Tensor<D>) -> bool {
    (tensor.max().try_into_scalar::<f32>()).is_ok_and(|max| max > 0.0 && max.is_finite())
}

/// Put `arm` on `device` and read the card. The caller has checked that it fits.
fn measure(arm: &Arm, args: &Args, device: &Device) -> Result<Report> {
    let chunk_bytes = u64::from(DEFAULT_DEQUANT_CHUNK_MIB) << 20;
    let tenants_before = tenants();
    let baseline_mib = resident_vram_mib();
    let watch = PeakWatch::start();

    // Flat: only their size matters.
    let mut plain = Vec::with_capacity(arm.plain.len());
    for shape in &arm.plain {
        plain.push(random([shape.iter().product()], device));
    }
    let mut quantized = Vec::with_capacity(arm.quantized.len());
    for (i, &shape) in arm.quantized.iter().enumerate() {
        quantized.extend(quantize_linear_weight_chunked(
            random(shape, device),
            args.value,
            chunk_bytes,
        ));
        if args.cleanup_every > 0 && (i + 1) % args.cleanup_every == 0 {
            reclaim(device)?;
        }
    }
    device.sync().map_err(|e| anyhow!("sync: {e:?}"))?;
    let after_load_mib = resident_vram_mib();
    reclaim(device)?;
    let after_reclaim_mib = resident_vram_mib();
    let allocator = device.memory_pool_usage();
    let peak_mib = watch.finish();
    let tenants_after = tenants();

    let kept: usize = (plain.iter().map(|t| t.shape().num_elements()))
        .chain(quantized.iter().map(|q| q.shape().num_elements()))
        .sum();
    let plain_bytes = arm.plain_bytes();
    let expected = arm.params() as u64 + plain_bytes / 4;

    // After every reading, because it allocates.
    let unreadable = (plain.into_iter().map(is_readable))
        .chain(quantized.into_iter().map(|q| is_readable(q.dequantize())))
        .filter(|readable| !readable)
        .count();

    Ok(Report {
        arm: args.arm.clone(),
        value: args.value,
        cleanup_every: args.cleanup_every,
        sites: arm.quantized.len(),
        params: arm.params(),
        analytic_bytes: arm.resident_bytes(packed_resident_bytes, args.value),
        cuda_bytes: arm.resident_bytes(cuda_resident_bytes, args.value),
        plain_bytes,
        baseline_mib,
        peak_mib,
        after_load_mib,
        after_reclaim_mib,
        allocator_in_use_bytes: allocator.as_ref().map(|a| a.bytes_in_use),
        allocator_reserved_bytes: allocator.as_ref().map(|a| a.bytes_reserved),
        tenants: tenants_before,
        tenants_after,
        unreadable,
        missing_values: expected.abs_diff(kept as u64),
        device_warnings: DEVICE_WARNINGS.load(Ordering::Relaxed),
    })
}

/// The only code that depends on the cuda feature, so that a build without it
/// checks everything else.
#[cfg(feature = "cuda")]
fn gpu() -> Result<Device> {
    Ok(Device::cuda(0))
}

#[cfg(not(feature = "cuda"))]
fn gpu() -> Result<Device> {
    bail!("build with --features cuda on a Linux+NVIDIA host")
}

fn main() -> Result<()> {
    log::set_logger(&DeviceLog).expect("no other logger in this binary");
    log::set_max_level(log::LevelFilter::Warn);

    let args = parse_args(std::env::args().skip(1))?;
    let arm = build_arm(&args.arm)?;
    let device = gpu()?;

    let free = free_vram_mib().context("nvidia-smi gave no free memory; nothing to measure")?;
    let needed = mib(arm.bytes_needed(args.value));
    println!(
        "{}: needs at least {needed} MiB, {free} MiB free; other processes: {}",
        args.arm,
        tenants().map_or("unavailable".into(), |t| t.to_string())
    );
    ensure!(
        free >= needed,
        "{} does not fit: {needed} MiB needed, {free} MiB free",
        args.arm
    );

    let report = measure(&arm, &args, &device)?;
    println!("{report}");
    ensure!(
        report.is_valid(),
        "the device logged {} warning(s), {} tensor(s) could not be read back and {} value(s) were \
         not kept; the figures above are not a measurement",
        report.device_warnings,
        report.unreadable,
        report.missing_values
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Result<Args> {
        parse_args(line.split_whitespace().map(String::from))
    }

    #[test]
    fn arguments() {
        let defaults = Args {
            arm: "h3-all".into(),
            value: QuantValue::Q4S,
            cleanup_every: 1,
        };
        assert_eq!(args("h3-all").unwrap(), defaults);
        let all = Args {
            arm: "krea2".into(),
            value: QuantValue::Q8S,
            cleanup_every: 0,
        };
        assert_eq!(args("--quant int8 krea2 --cleanup-every 0").unwrap(), all);
        for bad in [
            "",
            "krea2 h3-all",
            "krea2 --quant none",
            "krea2 --quant",
            "krea2 --cleanup-every -1",
            "krea2 --cleanup 1",
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn arms_hold_the_expected_weights() {
        let sites = ARMS.map(|name| build_arm(name).unwrap().quantized.len());
        assert_eq!(sites, [261, 370, 320, 50, 200]);
        assert!(build_arm("h3").is_err());
    }

    /// The rule against the real pruned checkpoint. Shapes of one block's four
    /// quantized weights (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`),
    /// the same in all 50, and the number of values in every other tensor, read
    /// from that file's safetensors header on the GPU host (2027-01-01).
    #[test]
    fn the_pruned_arm_is_the_checkpoint_on_the_host() {
        const BLOCK: [[usize; 2]; 4] = [[21504, 5376], [5376, 7168], [28672, 5376], [5376, 14336]];
        // Without `rope.inv_freq` (16 values), which the model computes.
        const PLAIN_VALUES: u64 = 843_854_744 - 16;

        let arm = build_arm("h3-pruned").unwrap();
        assert_eq!(arm.quantized, BLOCK.repeat(50));
        assert_eq!(arm.plain_bytes(), PLAIN_VALUES * 4);
    }

    /// MiB at int4 as data, at int4 on cuda and at int8 on cuda. Worked out apart
    /// from this code, from the row rules in `quant.rs`'s docs.
    #[test]
    fn the_predicted_resident_base_of_each_arm() {
        let predicted = |arm: &Arm| {
            [
                arm.resident_bytes(packed_resident_bytes, QuantValue::Q4S),
                arm.resident_bytes(cuda_resident_bytes, QuantValue::Q4S),
                arm.resident_bytes(cuda_resident_bytes, QuantValue::Q8S),
            ]
            .map(mib)
        };
        for (name, expected) in [
            ("krea2", [7640, 8074, 14160]),
            ("h3-all", [19740, 23380, 39741]),
            ("h3-no-adaln", [11988, 13930, 23203]),
            ("h3-pruned", [14704, 16563, 25445]),
        ] {
            assert_eq!(predicted(&build_arm(name).unwrap()), expected, "{name}");
        }
        let mut quantized_part = build_arm("h3-pruned").unwrap();
        quantized_part.plain.clear();
        assert_eq!(predicted(&quantized_part), [11485, 13344, 22225]);
    }

    #[test]
    fn an_arm_needs_room_for_its_largest_f32_weight() {
        let arm = Arm {
            quantized: vec![[10, 5376], [20, 5376]],
            plain: vec![vec![100]],
        };
        // 4096 B per row, 400 B of f32, and 20 rows of f32 weight.
        assert_eq!(
            arm.bytes_needed(QuantValue::Q4S),
            30 * 4096 + 400 + 20 * 5376 * 4
        );
    }

    /// Rows as the GPU host printed them on 2027-01-01, plus this process.
    #[test]
    fn tenants_are_named_without_this_process() {
        let rows = "404185, /app/build/bin/whisper-server, 3934\n\
                    1784777, /mnt/comfy ui/.venv/bin/python, 18562\n\
                    42, /tmp/quant_footprint, 500\n\
                    7, [Not Found], [N/A]\n";
        let tenants = Tenants(parse_tenants(rows, 42));
        assert_eq!(
            tenants.to_string(),
            "whisper-server:3934|python:18562|[Not_Found]:[N/A]"
        );
        assert_eq!(Tenants(parse_tenants("", 42)).to_string(), "none");
    }

    #[test]
    fn only_warnings_of_the_gpu_stack_count() {
        use log::{Level, Log, Metadata};
        let counts = |target, level| {
            DeviceLog.enabled(&Metadata::builder().target(target).level(level).build())
        };
        assert!(counts("cubecl_runtime::logging::server", Level::Warn));
        assert!(counts("burn_cubecl", Level::Error));
        assert!(!counts("cubecl_runtime", Level::Info));
        assert!(!counts("tokenizers", Level::Warn));
    }

    /// The whole measuring path on the CPU backend, on an arm small enough for it.
    fn tiny_report(value: QuantValue) -> Report {
        let arm = Arm {
            quantized: vec![[8, 64], [4, 32]],
            plain: vec![vec![16, 8], vec![32]],
        };
        let args = Args {
            arm: "tiny".into(),
            value,
            cleanup_every: 1,
        };
        measure(&arm, &args, &cpu_device()).unwrap()
    }

    /// Row bytes of the two weights as payload plus scales: 32 + 8 and 16 + 4 at
    /// int4, 64 + 8 and 32 + 4 at int8. On cuda the 8 bytes of scales take 16.
    /// The 160 f32 values are 640 bytes.
    #[test]
    fn a_run_keeps_and_reads_back_the_whole_arm() {
        for (value, analytic, cuda) in [
            (QuantValue::Q4S, 8 * 40 + 4 * 20, 8 * 48 + 4 * 20),
            (QuantValue::Q8S, 8 * 72 + 4 * 36, 8 * 80 + 4 * 36),
        ] {
            let report = tiny_report(value);
            assert_eq!((report.sites, report.params), (2, 640));
            assert_eq!(report.analytic_bytes, analytic + 640);
            assert_eq!(report.cuda_bytes, cuda + 640);
            assert_eq!(report.plain_bytes, 640);
            assert_eq!(report.missing_values, 0);
            assert_eq!(report.unreadable, 0);
            assert!(report.is_valid());
        }
    }

    #[test]
    fn the_summary_is_one_line_with_every_reading_under_its_name() {
        let tenant = |name: &str| {
            Some(Tenants(vec![Tenant {
                name: name.into(),
                mib: "7".into(),
            }]))
        };
        let report = Report {
            arm: "tiny".into(),
            value: QuantValue::Q8S,
            cleanup_every: 1,
            sites: 2,
            params: 3,
            analytic_bytes: 4 << 20,
            // Not a whole MiB, so it rounds up.
            cuda_bytes: (4 << 20) + 1,
            plain_bytes: 6 << 20,
            baseline_mib: Some(7),
            peak_mib: Some(8),
            after_load_mib: Some(9),
            after_reclaim_mib: None,
            allocator_in_use_bytes: Some(11 << 20),
            allocator_reserved_bytes: Some(12 << 20),
            tenants: tenant("before"),
            tenants_after: tenant("after"),
            unreadable: 0,
            missing_values: 0,
            device_warnings: 0,
        };
        assert_eq!(
            report.to_string(),
            "QUANT_FOOTPRINT_SUMMARY arm=tiny value=int8 sites=2 params=3 analytic_mib=4 \
             cuda_mib=5 plain_mib=6 cleanup_every=1 baseline_mib=7 peak_mib=8 after_load_mib=9 \
             after_reclaim_mib=unavailable allocator_in_use_mib=11 allocator_reserved_mib=12 \
             tenants=before:7 tenants_after=after:7 unreadable=0 missing_values=0 \
             device_warnings=0 status=ok"
        );
    }

    #[test]
    fn a_warning_or_an_unreadable_or_missing_tensor_invalidates_the_run() {
        for (device_warnings, unreadable, missing_values) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
            let report = Report {
                device_warnings,
                unreadable,
                missing_values,
                ..tiny_report(QuantValue::Q4S)
            };
            assert!(!report.is_valid());
            assert!(report.to_string().ends_with("status=INVALID"));
        }
        assert!(!is_readable(Tensor::<1>::zeros([4], &cpu_device())));
    }
}

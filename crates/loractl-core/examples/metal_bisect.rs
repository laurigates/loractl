//! Diagnostic (wgpu feature): bisect the Metal gradient corruption that
//! `grad_compare` exposes, separating the burn-store load path from the
//! compute graph and localizing which backward variant breaks. This is the
//! fixture-free reproduction backing the upstream burn report
//! (tracel-ai/burn#5162, tracked on issue #25): on Apple Silicon, `no-load`
//! reports every LoRA gradient as NaN on wgpu (f16 AND f32) in a fresh
//! process while ndarray is finite. Whether tracking the model input avoids
//! the defect depends on the weight values — see `adapters` (random init:
//! yes) vs `workaround` (loaded weights: f32 becomes exactly correct, f16
//! shifts to a *wrong forward* with exactly-zero grads).
//!
//! Modes:
//!   verify-load <bundle>  — load the tiny MMDiT on wgpu-f32 AND ndarray-f32,
//!                           read every param back, compare elementwise.
//!                           Corruption here = bulk device-write bug.
//!                           (Observed clean: 92/92 tensors byte-identical.)
//!   no-load               — random-init tiny MMDiT per backend (no
//!                           safetensors, no burn-store), one forward+backward,
//!                           report loss finiteness + NaN grad count.
//!                           (Observed: 28/28 NaN grads on wgpu f16 + f32.)
//!   stages                — loss on each `MmditTrace` stage separately,
//!                           backward to the *inputs* (img/context/t).
//!                           (Observed finite everywhere on every backend.)
//!   adapters              — single-site adapter patterns × input-grad
//!                           on/off, random init. (Observed: with the input
//!                           tracked, all grads are finite; a prior
//!                           same-dtype full backward in the same process
//!                           also "heals" the params-only run — kernel/pool
//!                           state dependent.)
//!   workaround <bundle>   — loaded weights + input tracking, grads compared
//!                           NUMERICALLY vs CPU at two loss scales.
//!                           (Observed: wgpu-f32+tracking matches CPU to
//!                           ratio 1.000 on all 14 sites with a bit-identical
//!                           loss — while params-only f32 NaNs its forward.
//!                           wgpu-f16+tracking returns exactly-zero grads and
//!                           a wrong forward, 0.777 vs CPU 0.803, unchanged
//!                           at S=64 vs S=16384 — dropped values, not f16
//!                           range overflow.)
//!
//! The observations are from burn 0.21. On 0.22 every mode is clean at f32 on
//! Metal, and f16 still gives NaN gradients; the results are in
//! `.claude/rules/burn-wgpu-metal-numerics.md`. Arms that would mix precisions, and every `no-load` arm, run in their
//! own process (see `support/mod.rs`).
//!
//! Run: cargo run --release -p loractl-core --features wgpu \
//!        --example metal_bisect -- <mode> [bundle]

fn main() -> anyhow::Result<()> {
    #[cfg(not(feature = "wgpu"))]
    anyhow::bail!("build with --features wgpu");
    #[cfg(feature = "wgpu")]
    run::main()
}

#[cfg(feature = "wgpu")]
#[path = "support/mod.rs"]
mod support;

#[cfg(feature = "wgpu")]
mod run {
    use super::support::*;
    use anyhow::{Context, Result, bail};
    use burn::module::Module;
    use burn::optim::GradientsParams;
    use burn::tensor::{Device, Tensor, TensorData};
    use burn_store::{ModuleSnapshot, bridge};
    use loractl_core::mmdit::{Mmdit, MmditConfig, krea2_positions, patchify};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// The device of an arm this build is known to contain.
    fn device(arm: &str) -> Result<Device> {
        arm_device(arm)?.with_context(|| format!("{arm} is not in this build"))
    }

    /// Run this same mode for one arm in a child process, output inherited.
    fn in_own_process(args: &[String], arm: &str) -> Result<()> {
        let status = Command::new(std::env::current_exe()?)
            .args(args)
            .args(["--arm", arm])
            .status()?;
        if !status.success() {
            println!("{arm}: the process ended with {status}");
        }
        Ok(())
    }

    fn verify_load(base: &Path) -> Result<()> {
        println!("loading on ndarray f32 (reference)...");
        let cpu = load_mmdit(base, &device(TRUTH)?)?;
        println!("loading on wgpu f32...");
        let gpu = load_mmdit(base, &device("wgpu-f32")?)?;

        let cpu_tensors = cpu.collect(None, None, false);
        let gpu_tensors = gpu.collect(None, None, false);
        assert_eq!(cpu_tensors.len(), gpu_tensors.len());
        let count = cpu_tensors.len();
        let (mut n_bad, mut n_nan, mut worst, mut worst_path) =
            (0usize, 0usize, 0f32, String::new());
        for (c, g) in cpu_tensors.into_iter().zip(gpu_tensors) {
            let path = c.name.clone();
            assert_eq!(path, g.name);
            let host = |tensor| {
                bridge::into_data(tensor)
                    .unwrap()
                    .convert::<f32>()
                    .try_into_vec::<f32>()
                    .unwrap()
            };
            let mut tensor_bad = false;
            for (a, b) in host(c).iter().zip(host(g).iter()) {
                if !b.is_finite() {
                    n_nan += 1;
                    tensor_bad = true;
                    continue;
                }
                let d = (a - b).abs();
                if d > worst {
                    worst = d;
                    worst_path = path.clone();
                }
                if d > 1e-5 {
                    tensor_bad = true;
                }
            }
            if tensor_bad {
                n_bad += 1;
                if n_bad <= 8 {
                    println!("  CORRUPT: {path}");
                }
            }
        }
        println!(
            "\ntensors compared: {count}  corrupted: {n_bad}  non-finite elems: {n_nan}  worst |cpu-gpu|: {worst:.3e} ({worst_path})",
        );
        Ok(())
    }

    /// Loaded weights with the input tracked, so the input-tracking workaround
    /// can be verified *numerically* against CPU ground truth, not just for
    /// finiteness.
    fn tracked_step(base: &Path, device: &Device, loss_scale: f32) -> Result<Step> {
        let options = StepOptions {
            track_input: true,
            loss_scale,
            ..StepOptions::default()
        };
        tiny_step(base, device, options)
    }

    fn workaround(args: &[String]) -> Result<()> {
        let arm = |arm: &str, scale: &str| -> Result<Step> {
            println!("{arm}, input tracked, S={scale}...");
            let args: Vec<String> = args.iter().cloned().chain([scale.into()]).collect();
            run_arm(&args, arm)?.with_context(|| format!("{arm} is not in this build"))
        };
        let cpu = arm(TRUTH, "16384")?;
        let f32_ = arm("wgpu-f32", "16384")?;
        let f16 = arm("wgpu-f16", "16384")?;
        // The smaller scale rules out f16 range overflow.
        let f16_small = arm("wgpu-f16", "64")?;

        println!(
            "\nloss: cpu={:.6}  wgpu-f32(ig)={:.6}  wgpu-f16(ig)={:.6}  wgpu-f16(ig,S64)={:.6}",
            cpu.loss, f32_.loss, f16.loss, f16_small.loss
        );
        println!(
            "\n{:24} {:>11} {:>11} {:>11} {:>11} | {:>9} {:>9} {:>9}",
            "site", "B cpu", "B wf32+ig", "B wf16+ig", "B wf16+igS64", "r32", "r16", "r16s"
        );
        let mut bad32 = 0usize;
        for (i, (site, _, b_c)) in cpu.sites.iter().enumerate() {
            let [b_3, b_t, b_s] = [&f32_, &f16, &f16_small].map(|step| step.sites[i].2);
            let (r3, rt, rs) = (b_3 / b_c, b_t / b_c, b_s / b_c);
            println!(
                "{site:24} {b_c:>11.3e} {b_3:>11.3e} {b_t:>11.3e} {b_s:>11.3e} | {r3:>9.3} {rt:>9.3} {rs:>9.3}"
            );
            if !r3.is_finite() || (r3 - 1.0).abs() > 0.05 {
                bad32 += 1;
            }
        }
        println!(
            "\nwgpu-f32 + input tracking vs CPU: {}",
            if bad32 == 0 {
                "MATCHES (any f16 NaN above is then range, not kernel)".to_string()
            } else {
                format!("{bad32} site(s) diverge — kernel defect persists with input tracking")
            }
        );
        Ok(())
    }

    /// Random-init forward+backward on one device; no file I/O at all.
    fn no_load_step(label: &str, device: &Device, pattern: &str, track_input: bool) {
        device.seed(42);
        let mmdit = Mmdit::init(MmditConfig::tiny_krea2(), device).no_grad();
        let ad = device.clone().autodiff();
        let set = det_adapters(&mmdit, pattern, &ad);
        let batch = det_batch(track_input, &ad);
        let pred = mmdit
            .forward_with_adapters(batch.img, batch.cond, batch.t, batch.pos, batch.mask, &set);
        let diff = pred - batch.target;
        let loss = diff.clone().mul(diff).mean();
        let loss_v = loss.clone().into_scalar::<f32>();

        const S: f32 = 16384.0;
        let raw = (loss * S).backward();
        let d_img = match batch
            .latent
            .is_require_grad()
            .then(|| batch.latent.grad(&raw))
        {
            Some(Some(g)) => finite_or_nan(max_abs(g)),
            _ => "-".into(),
        };
        let grads = GradientsParams::from_grads(raw, &set);
        let largest: Vec<f32> = (set.deltas.iter())
            .flat_map(|d| [d.lora_a.weight.id, d.lora_b.weight.id])
            .filter_map(|id| grads.get::<2>(id).map(max_abs))
            .collect();
        println!(
            "{label:34} loss={loss_v:>12.6}  loss_finite={:<5}  grads={}  nan_grads={}  d/img={d_img}",
            loss_v.is_finite(),
            largest.len(),
            largest.iter().filter(|m| !m.is_finite()).count()
        );
    }

    fn finite_or_nan(value: f32) -> String {
        if value.is_finite() {
            format!("{value:.3e}")
        } else {
            "NaN".into()
        }
    }

    /// Stage-level localization: loss on each trace stage separately, then
    /// backward to the *inputs* (img/context/t require_grad). The earliest
    /// stage whose input grads NaN bounds the broken op.
    fn stages(label: &str, device: &Device) {
        device.seed(42);
        let cfg = MmditConfig::tiny_krea2();
        let patch = cfg.patch;
        let mmdit = Mmdit::init(cfg, device).no_grad();
        let device = &device.clone().autodiff();

        let (b, z, h, w) = (1usize, 4usize, 8usize, 8usize);
        let (gh, gw) = (h / patch, w / patch);
        println!("--- {label} ---");
        for stage in [
            "after_first",
            "tvec",
            "after_txtfusion",
            "after_txtmlp",
            "after_block0",
            "output",
        ] {
            // Fresh graph per stage (backward consumes it).
            let latent = Tensor::<4>::from_data(
                TensorData::new(det_vals(b * z * h * w, 7), [b, z, h, w]),
                device,
            );
            let img = patchify(latent, patch).require_grad();
            let context = Tensor::<4>::from_data(
                TensorData::new(det_vals(16 * 2 * 32, 11), [b, 16, 2, 32]),
                device,
            )
            .require_grad();
            let t = Tensor::<1>::from_data(TensorData::new(vec![0.5f32; b], [b]), device)
                .require_grad();
            let pos = krea2_positions(16, gh, gw, b, device);
            let mask = Tensor::ones([b, 16 + gh * gw], device);

            let trace = mmdit.forward_trace(img.clone(), context.clone(), t.clone(), pos, mask);
            let y = match stage {
                "after_first" => trace.after_first,
                "tvec" => trace.tvec,
                "after_txtfusion" => trace.after_txtfusion,
                "after_txtmlp" => trace.after_txtmlp,
                "after_block0" => trace.after_block0,
                _ => trace.output,
            };
            const S: f32 = 16384.0;
            let loss = (y.clone() * y).mean();
            let loss_v = loss.clone().into_scalar::<f32>();
            let grads = (loss * S).backward();
            let show = |m: Option<f32>| m.map_or("-".into(), |v| finite_or_nan(v / S));
            println!(
                "  {stage:16} loss={loss_v:>12.6e}  d/img={:>10}  d/ctx={:>10}  d/t={:>10}",
                show(img.grad(&grads).map(max_abs)),
                show(context.grad(&grads).map(max_abs)),
                show(t.grad(&grads).map(max_abs))
            );
        }
    }

    pub fn main() -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let arm = requested_arm(&args);
        let bundle = || args.get(1).map(PathBuf::from).context("arg 2: bundle dir");
        match (args.first().map(String::as_str), arm) {
            (Some("verify-load"), _) => verify_load(&bundle()?)?,
            (Some("no-load"), Some(arm)) => no_load_step(arm, &device(arm)?, r"blocks\.", false),
            (Some("stages"), Some(arm)) => stages(arm, &device(arm)?),
            (Some("no-load" | "stages"), None) => {
                for arm in [TRUTH, "wgpu-f16", "wgpu-f32"] {
                    in_own_process(&args, arm)?;
                }
            }
            // One process on purpose: the observation is that an earlier run
            // heals a later one.
            (Some("adapters"), _) => {
                for (name, pattern) in [
                    ("all", r"blocks\."),
                    ("b0.attn.wq", r"^blocks\.0\.attn\.wq$"),
                    ("b1.attn.wq", r"^blocks\.1\.attn\.wq$"),
                    ("b1.attn.wo", r"^blocks\.1\.attn\.wo$"),
                    ("b1.mlp.down", r"^blocks\.1\.mlp\.down$"),
                ] {
                    for tracked in [true, false] {
                        let tag = if tracked { "igrad" } else { "     " };
                        for (short, arm) in [("cpu ", TRUTH), ("wgpu", "wgpu-f32")] {
                            let label = format!("{short} {tag} {name}");
                            no_load_step(&label, &device(arm)?, pattern, tracked);
                        }
                    }
                }
            }
            (Some("workaround"), Some(arm)) => {
                let scale: f32 = args.get(2).context("arg 3: loss scale")?.parse()?;
                println!(
                    "{}",
                    tracked_step(&bundle()?, &device(arm)?, scale)?.to_json()
                );
            }
            (Some("workaround"), None) => {
                bundle()?;
                workaround(&args)?;
            }
            _ => bail!(
                "mode: verify-load <bundle> | no-load | stages | adapters | workaround <bundle>"
            ),
        }
        Ok(())
    }
}

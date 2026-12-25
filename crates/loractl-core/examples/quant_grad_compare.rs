//! Diagnostic: does routing the frozen base through the custom
//! `QuantMatmulT` autodiff op change whether f16 LoRA gradients survive the
//! burn#5162 defect? Self-contained: runs one training step on the tiny-krea2
//! bundle **twice per backend** — a **plain** base (generic burn autodiff, which
//! `grad_compare` shows returns exactly-zero f16 grads) and a **quantized** base
//! (`into_quantized`, so every block-aligned base linear routes through
//! `QuantMatmulT`) — with identical deterministic inputs, then compares
//! the LoRA gradient magnitudes to the ndarray-f32 ground truth.
//!
//! ## Why (burn#5162 probe)
//!
//! `QuantMatmulT` (src/quant.rs) prepares its op with the **activation `x` as the
//! tracked parent** and never calls `prep.checkpoint(...)` — structurally the
//! "input-tracked → heals f32" row in the burn#5162 truth table
//! (`.claude/rules/burn-wgpu-metal-numerics.md`). This path has never run on the
//! broken GPU configs (the int8 QLoRA trainer is guarded to `(ndarray|cuda,
//! f32)`), so the quant-vs-plain contrast below is a genuinely new datum:
//!
//! - quant f16 B-grads ~1.0 where plain f16 B-grads are ~0.0 → the custom-op
//!   activation-tracking shape dodges the generic-autodiff defect.
//! - quant f16 B-grads ALSO ~0.0 → the "hand-write a custom backward to
//!   sidestep burn#5162" avenue is dead; the pruning defect is upstream.
//!
//! Each arm runs in its own process (see `support/mod.rs`): a config that cannot
//! even quantize or run (e.g. wgpu int8) is a recorded result.
//!
//! Usage:
//!   cargo run --release -p loractl-core --features cuda,wgpu \
//!     --example quant_grad_compare -- crates/loractl-core/tests/fixtures/tiny-krea2

#[path = "support/mod.rs"]
mod support;

use anyhow::{Context, Result};
use std::path::PathBuf;
use support::{GPU_ARMS, Step, StepOptions, TRUTH, arm_device, requested_arm, run_arm, tiny_step};

/// Selects the quantized base in a child process.
const QUANTIZE: &str = "--quantize";

/// Mean per-site B-grad ratio vs the CPU ground truth (skips NaNs). ~1.0 =
/// clean; ~0.0 = the burn#5162 zero-grad defect; NaN = the arm failed.
fn mean_b_ratio(cpu: &Step, arm: &Step) -> f32 {
    let ratios: Vec<f32> = (cpu.sites.iter().zip(&arm.sites))
        .filter(|((_, _, bc), (_, _, ba))| bc.abs() > 0.0 && ba.is_finite())
        .map(|((_, _, bc), (_, _, ba))| ba / bc)
        .collect();
    ratios.iter().sum::<f32>() / ratios.len() as f32
}

/// Run every arm for one base mode (plain or quantized) and print one line per
/// arm with the mean B-grad ratio vs CPU.
fn run_mode(args: &[String], label: &str) -> Result<()> {
    println!("\n=== {label} ===");
    let truth = run_arm(args, TRUTH)?.context("the CPU arm is always built")?;
    println!("  {:<22} {:>12} {:>16}", "arm", "loss", "mean B/cpu");
    println!("  {TRUTH:<22} {:>12.6} {:>16.4}", truth.loss, 1.0);
    for arm in GPU_ARMS {
        match run_arm(args, arm) {
            Ok(Some(step)) => println!(
                "  {arm:<22} {:>12.6} {:>16.4}",
                step.loss,
                mean_b_ratio(&truth, &step)
            ),
            Ok(None) => println!("  {arm:<22} SKIPPED (its backend is not in this build)"),
            Err(err) => println!("  {arm:<22} FAILED ({err:#})"),
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base = PathBuf::from(args.first().context("arg 1: tiny-krea2 bundle dir")?);
    if let Some(arm) = requested_arm(&args) {
        let device = arm_device(arm)?.with_context(|| format!("{arm} is not in this build"))?;
        let options = StepOptions {
            quantize: args.iter().any(|a| a == QUANTIZE),
            ..StepOptions::default()
        };
        println!("{}", tiny_step(&base, &device, options)?.to_json());
        return Ok(());
    }

    run_mode(&args, "PLAIN base (generic autodiff — burn#5162)")?;
    let quantized: Vec<String> = args.iter().cloned().chain([QUANTIZE.into()]).collect();
    run_mode(&quantized, "QUANTIZED base (QuantMatmulT)")?;

    println!(
        "\nVerdict: compare the f16 rows across the two tables.\n\
         If PLAIN f16 mean B/cpu ~0.0 and QUANTIZED f16 mean B/cpu ~1.0, the\n\
         QuantMatmulT activation-tracking backward dodges the burn#5162 defect.\n\
         If both ~0.0, a custom attention backward would not unblock training."
    );
    Ok(())
}

//! Diagnostic: the same one training step on the tiny-krea2 bundle, once on
//! ndarray f32 (ground truth) and once per GPU arm in the build — wgpu f32/f16
//! (`--features wgpu`), metal f32/bf16 (`--features metal`), cuda f32/f16
//! (`--features cuda`) — with identical inputs, then compare the LoRA gradient
//! magnitudes. Localizes backend-level gradient corruption that same-backend
//! comparisons (e.g. ckpt-vs-stored, both on wgpu) structurally cannot see.
//!
//! Each arm runs in its own process (see `support/mod.rs`), so no arm can warm
//! another one's kernels or memory pool.
//!
//! Usage:
//!   cargo run --release -p loractl-core --features wgpu \
//!     --example grad_compare -- crates/loractl-core/tests/fixtures/tiny-krea2
//!   # on macOS, a second run with the bf16 arm: --features metal
//!   # (its wgpu arms use Metal shaders too, so keep the first run)
//!   # on a Linux+NVIDIA host:      --features cuda,wgpu

#[path = "support/mod.rs"]
mod support;

use anyhow::{Context, Result};
use std::path::PathBuf;
use support::{GPU_ARMS, Step, StepOptions, TRUTH, arm_device, requested_arm, run_arm, tiny_step};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base = PathBuf::from(args.first().context("arg 1: tiny-krea2 bundle dir")?);
    if let Some(arm) = requested_arm(&args) {
        let device = arm_device(arm)?.with_context(|| format!("{arm} is not in this build"))?;
        let step = tiny_step(&base, &device, StepOptions::default())?;
        println!("{}", step.to_json());
        return Ok(());
    }

    let truth = run_arm(&args, TRUTH)?.context("the CPU arm is always built")?;
    let mut arms: Vec<(&str, Step)> = vec![(TRUTH, truth.clone())];
    for arm in GPU_ARMS {
        match run_arm(&args, arm) {
            Ok(Some(step)) => arms.push((arm, step)),
            Ok(None) => println!("{arm}: SKIPPED (its backend is not in this build)"),
            Err(err) => {
                println!("{arm}: FAILED ({err:#})");
                arms.push((arm, truth.missing()));
            }
        }
    }

    println!("\nloss:");
    for (arm, step) in &arms {
        println!("  {arm:12} {:.6}", step.loss);
    }
    for (factor, pick) in [
        ("A", (|s| s.1) as fn(&(String, f32, f32)) -> f32),
        ("B", |s| s.2),
    ] {
        print!("\n{:24}", format!("max |d{factor}|"));
        for (arm, _) in &arms {
            print!(" {arm:>12}");
        }
        for (arm, _) in &arms[1..] {
            print!(" {:>12}", format!("{arm}/cpu"));
        }
        println!();
        for (i, site) in truth.sites.iter().enumerate() {
            print!("{:24}", site.0);
            for (_, step) in &arms {
                print!(" {:>12.3e}", pick(&step.sites[i]));
            }
            for (_, step) in &arms[1..] {
                print!(" {:>12.3}", pick(&step.sites[i]) / pick(site));
            }
            println!();
        }
    }
    Ok(())
}

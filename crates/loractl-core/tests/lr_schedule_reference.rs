//! `optim.schedule` against diffusers' own definitions (#247).
//!
//! `src/schedule.rs` pins each curve with hand-computed values, which can only
//! confirm loractl's own reading of it. This test compares against a golden
//! produced by executing diffusers' `get_*_schedule_with_warmup` at a pinned
//! tag (`reference/lr_schedule_reference.py`, `just lr-schedule-reference`),
//! the scheduler kohya-ss and most LoRA trainers use.
//!
//! # Mapping
//!
//! diffusers' `lr_lambda(k)` takes a 0-based scheduler index and its value is
//! applied during optimizer step `k + 1` (the scheduler is stepped after the
//! optimizer). loractl's [`ScheduleConfig::lr_at`] takes the 1-based step `s`
//! the rate is applied during. So at every step, warmup included,
//! `lr_at(1, s, total) == lambda[s - 1]`, with `min_lr = 0` (diffusers has no
//! floor). Step 1 of a warmup therefore runs at rate 0, as in diffusers and
//! kohya (#247).
//!
//! `exponential` and `step` have no diffusers equivalent and are not in the
//! golden.

use loractl_core::config::{ScheduleConfig, ScheduleKind};
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    source: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    kind: String,
    warmup_steps: u64,
    total: u64,
    lambda: Vec<f64>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("golden/lr_schedule.json")).expect("golden parses")
}

fn schedule(case: &Case) -> ScheduleConfig {
    ScheduleConfig {
        kind: case.kind.parse::<ScheduleKind>().expect("known kind"),
        warmup_steps: case.warmup_steps,
        ..ScheduleConfig::default()
    }
}

const TOL: f64 = 1e-12;

#[test]
fn every_step_matches_the_diffusers_curve() {
    let golden = golden();
    assert!(golden.source.starts_with("diffusers "), "{}", golden.source);
    let mut compared = 0;
    let mut warmup_compared = 0;
    for case in &golden.cases {
        let sched = schedule(case);
        assert_eq!(case.lambda.len() as u64, case.total + 1, "golden shape");
        for s in 1..=case.total {
            let ours = sched.lr_at(1.0, s, case.total);
            let theirs = case.lambda[(s - 1) as usize];
            assert!(
                (ours - theirs).abs() <= TOL,
                "{} W={} total={} step {s}: loractl {ours} vs diffusers {theirs}",
                case.kind,
                case.warmup_steps,
                case.total
            );
            compared += 1;
            warmup_compared += usize::from(s <= case.warmup_steps);
        }
        if case.warmup_steps > 0 {
            // The convention Lauri chose: a warmup's first step is a zero-rate
            // step, exactly, on both sides.
            assert_eq!(sched.lr_at(1.0, 1, case.total), 0.0);
            assert_eq!(case.lambda[0], 0.0);
        }
    }
    // Teeth: every kind contributed, warmup was exercised, and a vacuous loop
    // can't pass.
    for kind in ["constant", "linear", "cosine"] {
        assert!(
            golden.cases.iter().any(|c| c.kind == kind),
            "{kind} missing"
        );
    }
    assert!(compared > 100, "compared only {compared} steps");
    assert!(
        warmup_compared >= 15,
        "compared only {warmup_compared} warmup steps"
    );
}

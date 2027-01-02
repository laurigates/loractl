//! MOSS-Image's flow conventions against [`loractl_core::flow`] (#236).
//!
//! The golden runs ComfyUI's, DiffSynth-Studio's and KohakuMossTrainer's own
//! code at pinned commits, and fails to generate unless they agree on the
//! noising, the target's sign and the timestep scale. Regenerate with
//! `just moss-flow-reference`.

mod common;

use burn::tensor::{Tensor, TensorData};
use common::assert_stage;
use loractl_core::config::FlowConfig;
use loractl_core::cpu_device;
use loractl_core::flow::{interpolate, logit_to_t, velocity_target};
use loractl_core::moss_dit::TIMESTEP_SCALE;
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    sigma: Vec<f32>,
    sinusoid: Vec<f32>,
    x0: Vec<f32>,
    eps: Vec<f32>,
    noisy: Vec<f32>,
    target: Vec<f32>,
    normal_quantiles: Vec<f64>,
    distributions: Vec<Distribution>,
}

/// One stage of the technical report's schedule, as quantiles of sigma.
#[derive(Deserialize)]
struct Distribution {
    mu: f64,
    std: f64,
    shift: f64,
    logit_normal: Vec<f32>,
    as_trained: Vec<f32>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("golden/moss_flow.json")).unwrap()
}

fn flat<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_into_vec().unwrap()
}

/// `t` is sigma, and the prediction is `noise − data`.
#[test]
fn the_noising_and_the_target_are_this_crates() {
    let (g, device) = (golden(), cpu_device());
    let n = g.sigma.len();
    let rows = |v: &[f32]| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [n, 5]), &device);
    let t = Tensor::<1>::from_data(TensorData::new(g.sigma.clone(), [n]), &device);
    let noisy = interpolate(rows(&g.x0), rows(&g.eps), t);
    assert_stage("noisy", &flat(noisy), &g.noisy, 1e-6);
    let target = velocity_target(rows(&g.x0), rows(&g.eps));
    assert_stage("target", &flat(target), &g.target, 1e-6);
}

/// The sinusoid of every upstream is the one at `1000 · sigma`.
#[test]
fn the_timestep_is_a_thousand_sigma() {
    let g = golden();
    let half = g.sinusoid.len() / g.sigma.len() / 2;
    for (row, sigma) in g.sinusoid.chunks(2 * half).zip(&g.sigma) {
        let t = f64::from(sigma * TIMESTEP_SCALE);
        let phase = (0..half).map(|k| t * 1e4f64.powf(-(k as f64) / half as f64));
        let want = phase.clone().map(|p| p.cos() as f32);
        let want: Vec<f32> = want.chain(phase.map(|p| p.sin() as f32)).collect();
        assert_stage(&format!("sigma {sigma}"), row, &want, 1e-6);
    }
}

/// `FlowConfig` gives the report's logit-normal stages with the mean's sign
/// flipped, since the report draws `1 − sigma`. What was trained differs from
/// that by the cutoff and the uniform part, which `FlowConfig` cannot express.
#[test]
fn flow_config_gives_the_reports_logit_normals() {
    let (g, device) = (golden(), cpu_device());
    let u: Vec<f32> = g.normal_quantiles.iter().map(|v| *v as f32).collect();
    let n = u.len();
    // Upstream samples a grid of 1000 sigmas.
    let grid = 1.5e-3;
    for d in &g.distributions {
        let config = FlowConfig {
            logit_mean: -d.mu,
            logit_std: d.std,
            shift: d.shift,
            ..FlowConfig::default()
        };
        let u = Tensor::<1>::from_data(TensorData::new(u.clone(), [n]), &device);
        let got = flat(logit_to_t(u, config));
        assert_stage(&format!("mu {}", d.mu), &got, &d.logit_normal, grid);
    }

    let (first, last) = (&g.distributions[0], g.distributions.last().unwrap());
    let default = FlowConfig::default();
    assert_eq!(
        (first.mu, first.std, first.shift),
        (default.logit_mean, default.logit_std, default.shift)
    );
    assert_eq!((last.mu, last.std, last.shift), (-1.09, 0.95, 1.0));
    // The cutoff moves the last stage's median from 0.75 to 0.78.
    let median = n / 2;
    let moved = last.as_trained[median] - last.logit_normal[median];
    assert!((0.02..0.05).contains(&moved), "{moved}");
}

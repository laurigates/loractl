//! The MiniMax H3 flow conventions against diffusers' `MiniMaxH3Scheduler`
//! (#204).
//!
//! The golden holds outputs of the real scheduler at a pinned commit
//! (`reference/h3_flow_reference.py`, `just h3-flow-reference`). The tests
//! below the golden ones need no reference: they check the algebra between the
//! functions, and the relation to [`loractl_core::flow`].

use burn::tensor::{Tensor, TensorData, Tolerance};
use loractl_core::config::FlowConfig;
use loractl_core::h3_flow::{
    BaseDraw, H3_AUDIO_SHIFT, H3_VIDEO_SHIFT, base_sigma, data_ward_target, euler_step,
    inference_sigmas, model_time, noised_sample, recover_x0, shifted_sigma, stream_sigmas,
};
use loractl_core::{cpu_device, flow};

#[derive(serde::Deserialize)]
struct Golden {
    default_shift: f64,
    grids: Vec<Grid>,
    noise: Noise,
    trajectories: Vec<Trajectory>,
    uniform_base: UniformBase,
}

#[derive(serde::Deserialize)]
struct Grid {
    points: usize,
    shift: f64,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Noise {
    x0: Vec<f32>,
    eps: Vec<f32>,
    time: Vec<f32>,
    x: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Trajectory {
    points: usize,
    shift: f64,
    start: Vec<f32>,
    steps: Vec<Step>,
}

#[derive(serde::Deserialize)]
struct Step {
    model_output: Vec<f32>,
    prev_sample: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct UniformBase {
    u: Vec<f32>,
    base: Vec<f32>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("golden/h3_flow.json")).expect("golden fixture parses")
}

fn vector(values: &[f32]) -> Tensor<1> {
    Tensor::from_data(
        TensorData::new(values.to_vec(), [values.len()]),
        &cpu_device(),
    )
}

fn rows(values: &[f32], batch: usize) -> Tensor<2> {
    vector(values).reshape([batch, values.len() / batch])
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec().unwrap()
}

fn assert_close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tolerance, "{what}[{i}]: {g} vs {w}");
    }
}

/// Two float32 steps below 1. The grid is the same float32 arithmetic as the
/// scheduler's, apart from torch's vectorised `linspace`.
const GRID_TOLERANCE: f32 = 1.2e-7;

/// A batch whose four items sit at different noise levels, both ends included.
const SIGMAS: [f32; 4] = [0.0, 0.3, 0.8, 1.0];

fn batch() -> (Tensor<2>, Tensor<2>, Tensor<1>) {
    let g = golden().noise;
    (rows(&g.x0, 4), rows(&g.eps, 4), vector(&SIGMAS))
}

#[test]
fn inference_grids_and_model_times_match_the_scheduler() {
    let g = golden();
    assert_eq!(g.default_shift, H3_VIDEO_SHIFT);
    for shift in [H3_VIDEO_SHIFT, H3_AUDIO_SHIFT] {
        assert!(g.grids.iter().filter(|c| c.shift == shift).count() >= 5);
    }
    // Without a collapsing case the length check below proves nothing about
    // dropped duplicates.
    assert!(g.grids.iter().any(|c| c.sigmas.len() < c.points));

    for case in &g.grids {
        let what = format!("N = {}, shift {}", case.points, case.shift);
        let sigmas = inference_sigmas(case.points, case.shift).unwrap();
        assert_close(&sigmas, &case.sigmas, GRID_TOLERANCE, &what);
        assert_eq!((sigmas[0], sigmas[sigmas.len() - 1]), (1.0, 0.0), "{what}");

        let evaluated = vector(&sigmas[..sigmas.len() - 1]);
        let times = values(model_time(evaluated));
        assert_close(&times, &case.timesteps, GRID_TOLERANCE, &what);
    }
}

#[test]
fn a_grid_without_a_step_or_a_usable_shift_is_an_error() {
    for (points, shift) in [
        (0, 12.0),
        (1, 12.0),
        (9, 0.0),
        (9, -3.0),
        (9, f64::NAN),
        (9, f64::INFINITY),
    ] {
        assert!(inference_sigmas(points, shift).is_err(), "{points} {shift}");
    }
}

#[test]
fn noised_sample_matches_the_scheduler() {
    let g = golden().noise;
    // The scheduler takes H3's time; the Rust side takes sigma.
    let sigma = 1.0 - vector(&g.time);
    let x = noised_sample(rows(&g.x0, 4), rows(&g.eps, 4), sigma);
    assert_close(&values(x), &g.x, 1e-6, "noised");
}

#[test]
fn euler_steps_match_the_scheduler() {
    for case in golden().trajectories {
        let sigmas = inference_sigmas(case.points, case.shift).unwrap();
        assert_eq!(case.steps.len(), sigmas.len() - 1);
        let mut x = rows(&case.start, 2);
        for (i, step) in case.steps.iter().enumerate() {
            x = euler_step(x, rows(&step.model_output, 2), sigmas[i], sigmas[i + 1]);
            let what = format!("shift {} step {i}", case.shift);
            assert_close(&values(x.clone()), &step.prev_sample, 2e-6, &what);
        }
    }
}

#[test]
fn uniform_base_is_the_normal_cdf_of_the_draw() {
    let g = golden().uniform_base;
    let base = values(base_sigma(vector(&g.u), BaseDraw::Uniform));
    assert_close(&base, &g.base, 1e-6, "uniform base");
}

#[test]
fn the_target_recovers_the_data_at_every_sigma() {
    let (x0, eps, sigma) = batch();
    let x = noised_sample(x0.clone(), eps.clone(), sigma.clone());
    let target = data_ward_target(x0.clone(), eps);
    recover_x0(x, target, sigma)
        .into_data()
        .assert_approx_eq::<f32>(&x0.into_data(), Tolerance::absolute(1e-6));
}

/// A step along the true target stays on the line between the data and the
/// noise, and a step to sigma 0 ends at the data.
#[test]
fn a_step_along_the_target_lands_on_the_next_noised_sample() {
    let (x0, eps, _) = batch();
    let at = |sigma: f32| noised_sample(x0.clone(), eps.clone(), vector(&[sigma; 4]));
    let target = data_ward_target(x0.clone(), eps.clone());
    for (sigma, next) in [(1.0, 0.9), (0.9, 0.2), (0.2, 0.0)] {
        euler_step(at(sigma), target.clone(), sigma, next)
            .into_data()
            .assert_approx_eq::<f32>(&at(next).into_data(), Tolerance::absolute(1e-6));
    }
}

#[test]
#[should_panic(expected = "sigma must be positive")]
fn a_step_from_sigma_zero_panics() {
    let (x0, eps, _) = batch();
    euler_step(x0, eps, 0.0, 0.0);
}

/// How H3 relates to `flow`: one interpolation with `t = sigma`, the same
/// shift, the opposite target and the opposite model time.
#[test]
fn h3_is_flow_with_time_and_target_reversed() {
    let (x0, eps, sigma) = batch();
    let (x0_raw, eps_raw) = (values(x0.clone()), values(eps.clone()));

    // Written out by hand as well, so a change to `flow::interpolate` that
    // both sides would follow still fails.
    let by_hand: Vec<f32> = (0..x0_raw.len())
        .map(|i| (1.0 - SIGMAS[i / 3]) * x0_raw[i] + SIGMAS[i / 3] * eps_raw[i])
        .collect();
    let h3 = noised_sample(x0.clone(), eps.clone(), sigma.clone());
    let flow = flow::interpolate(x0.clone(), eps.clone(), sigma.clone());
    assert_close(&values(h3), &by_hand, 1e-6, "noised sample");
    assert_close(&values(flow), &by_hand, 1e-6, "flow::interpolate");

    let target = values(data_ward_target(x0.clone(), eps.clone()));
    assert!(target.iter().all(|v| *v != 0.0));
    assert_eq!(target, values(-flow::velocity_target(x0, eps)));

    let base = vector(&[0.0, 0.25, 0.5, 1.0]);
    assert_eq!(
        values(shifted_sigma(base.clone(), 12.0)),
        values(flow::shift_timesteps(base, 12.0))
    );

    assert_close(
        &values(model_time(sigma)),
        &SIGMAS.map(|s| 1.0 - s),
        0.0,
        "model time",
    );
}

/// The default base draw is `flow`'s own sampler with its shift left out, so
/// shifting it gives exactly what a Krea 2 run draws at that shift.
#[test]
fn the_default_base_draw_is_the_existing_sampler() {
    let u = vector(&[-2.5, -0.3, 0.0, 0.4, 3.0]);
    for (draw, mean, std) in [
        (BaseDraw::default(), 0.0, 1.0),
        (
            BaseDraw::LogitNormal {
                mean: 0.5,
                std: 2.0,
            },
            0.5,
            2.0,
        ),
    ] {
        let cfg = FlowConfig {
            logit_mean: mean,
            logit_std: std,
            shift: H3_VIDEO_SHIFT,
            ..FlowConfig::default()
        };
        assert_eq!(
            values(shifted_sigma(base_sigma(u.clone(), draw), H3_VIDEO_SHIFT)),
            values(flow::logit_to_t(u.clone(), cfg)),
            "{draw:?}"
        );
    }
}

#[test]
fn shift_one_is_the_identity() {
    let base = [0.0, 0.1, 0.5, 0.9, 1.0];
    assert_eq!(values(shifted_sigma(vector(&base), 1.0)), base);
}

#[test]
fn both_streams_come_from_one_base_draw() {
    let base = [0.0f32, 0.125, 0.5, 0.875, 1.0];
    let sigmas = stream_sigmas(vector(&base));
    let (video, audio) = (values(sigmas.video), values(sigmas.audio));

    assert_close(
        &video,
        &[0.0, 12.0 / 19.0, 12.0 / 13.0, 84.0 / 85.0, 1.0],
        2e-7,
        "video",
    );
    assert_close(
        &audio,
        &[0.0, 3.0 / 10.0, 3.0 / 4.0, 21.0 / 22.0, 1.0],
        2e-7,
        "audio",
    );
    // The larger shift is the noisier stream, and both are noisier than the
    // draw; the ends are fixed points.
    for i in 1..4 {
        assert!(
            base[i] < audio[i] && audio[i] < video[i],
            "base {}",
            base[i]
        );
    }
}

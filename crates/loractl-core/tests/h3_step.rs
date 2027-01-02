//! The MiniMax H3 training step (#204): one item in, a host loss and the
//! adapter gradients out, in a monolithic and a block-checkpointed form.
//!
//! Three things are pinned on the tiny denoiser fixtures, on the CPU in f32:
//!
//! - **The two forms agree.** The comparisons are exact, as in
//!   `tests/block_ckpt.rs`: the capture forward is the monolithic forward's
//!   kernel sequence, and each replayed block differentiates the subgraph the
//!   monolithic graph holds, from the exact boundary gradient.
//! - **The gradients are complete.** `GradientsParams` leaves out a parameter
//!   nobody registered and the optimizer skips it, so every comparison also
//!   counts: two gradients per site, each non-zero, and no others.
//! - **The math is the one the sampler implies.** The loss is compared with a
//!   reference written out here from `h3_flow` and a plain forward, and the
//!   rows, the times and the target each have a test of their own.
//!
//! The CPU device's generator belongs to the process, and
//! `the_step_draws_nothing_from_the_device` watches it. The tests keep off it:
//! the weights are the fixtures', and both LoRA factors are replaced before
//! anything reads the lazily drawn ones. Loading the pruned fixture is the
//! exception, so loads take turns with that test ([`GENERATOR`]).

use burn::module::{Module, Param};
use burn::optim::GradientsParams;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Distribution, Tensor, TensorData};
use loractl_core::adapters::{LoraAdapters, build_adapters};
use loractl_core::config::{LoraConfig, TargetSpec};
use loractl_core::cpu_device;
use loractl_core::h3_dit::{H3Dit, H3DitConfig, H3Layout};
use loractl_core::h3_flow::{data_ward_target, model_time, noised_sample, stream_sigmas};
use loractl_core::h3_layout::{AudioRows, H3SequenceLayout, patchify_video};
use loractl_core::h3_step::{
    H3AudioPolicy, H3StepInputs, H3StepRows, checkpointed_step, monolithic_step,
};
use loractl_core::mmdit::BaseLinear;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

const FULL: &str = "tests/fixtures/tiny-h3-dit/model.safetensors";
const PRUNED: &str = "tests/fixtures/tiny-h3-dit-pruned/model.safetensors";

/// Caption rows of the test item.
const TEXT_LEN: usize = 5;
/// The test latent, `[c, t, h, w]`: two frames of 2×3 patches, 12 video rows,
/// and 8 audio latents per channel.
const LATENT: [usize; 4] = [4, 2, 4, 6];
const VIDEO_ROWS: usize = 12;
const AUDIO_ROWS: usize = 16;
/// The base value: σ is 3.6/4.3 for video and 0.9/1.6 for audio, so the two
/// times differ from each other and each from its own σ.
const BASE: f32 = 0.3;
/// The trainer's initial loss scale, as in `tests/block_ckpt.rs`.
const SCALE: f32 = 16384.0;

type Step = (f32, GradientsParams);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Audio {
    Noise,
    None,
}

const POLICIES: [Audio; 2] = [Audio::Noise, Audio::None];

/// Deterministic values in [-1, 1] without the backend's generator
/// (`tests/block_ckpt.rs`).
fn det_vals(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn flatten<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// Held by whoever may draw from the CPU device's generator, or watches it.
/// Loading a pruned checkpoint draws: its AdaLN projections are cast to f32,
/// which materializes their initial values.
static GENERATOR: Mutex<()> = Mutex::new(());

fn generator() -> MutexGuard<'static, ()> {
    GENERATOR
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A fixture denoiser, frozen, on the plain device.
fn load(path: &str) -> H3Dit {
    let _turn = generator();
    H3Dit::load(H3DitConfig::tiny(), Path::new(path), &cpu_device())
        .expect("the fixture loads")
        .no_grad()
}

/// The rank of the test adapters.
const RANK: usize = 4;

/// Adapters on all 4 sites of both blocks, both factors off zero: with the
/// stock zero `lora_b` every `lora_a` gradient is zero. The factors are sized
/// from the sites, because reading a stock factor's shape would draw it.
fn det_adapters(model: &H3Dit, device: &Device) -> LoraAdapters {
    let sites = model.injectable_sites();
    let lora = LoraConfig {
        rank: RANK as u32,
        alpha: 8.0,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: r"blocks\.".into(),
            rank: None,
            alpha: None,
        }],
    };
    let mut set = build_adapters(&sites, &lora, device).expect("valid targets");
    assert_eq!(set.deltas.len(), 4 * model.blocks.len(), "every site");
    for (i, (delta, site)) in set.deltas.iter_mut().zip(&sites).enumerate() {
        let a = det_vals(site.d_in * RANK, 100 + i as u32);
        let a = a.iter().map(|v| v * 0.05).collect();
        delta.lora_a.weight = Param::from_tensor(tensor(a, [site.d_in, RANK], device));
        let b = det_vals(RANK * site.d_out, 500 + i as u32);
        let b = b.iter().map(|v| v * 0.02).collect();
        delta.lora_b.weight = Param::from_tensor(tensor(b, [RANK, site.d_out], device));
    }
    set
}

fn latents(device: &Device) -> Tensor<4> {
    tensor(det_vals(LATENT.iter().product(), 7), LATENT, device)
}

fn noise(device: &Device) -> Tensor<4> {
    tensor(det_vals(LATENT.iter().product(), 13), LATENT, device)
}

fn text(device: &Device) -> Tensor<2> {
    let width = H3DitConfig::tiny().text_dim;
    tensor(det_vals(TEXT_LEN * width, 11), [TEXT_LEN, width], device)
}

fn audio_noise(device: &Device) -> Tensor<2> {
    let width = H3DitConfig::tiny().audio_in_channels;
    tensor(
        det_vals(AUDIO_ROWS * width, 17),
        [AUDIO_ROWS, width],
        device,
    )
}

fn inputs(audio: Audio, device: &Device) -> H3StepInputs {
    H3StepInputs {
        latents: latents(device),
        noise: noise(device),
        text: text(device),
        audio: match audio {
            Audio::Noise => H3AudioPolicy::NoiseRows(audio_noise(device)),
            Audio::None => H3AudioPolicy::NoRows,
        },
        base: BASE,
    }
}

fn rows(audio: Audio, device: &Device) -> H3StepRows {
    H3StepRows::new(&H3DitConfig::tiny(), inputs(audio, device)).expect("a valid item")
}

/// Both step forms on the same item: `(monolithic, checkpointed)`.
fn both_steps(model: &H3Dit, set: &LoraAdapters, audio: Audio, scale: f32) -> (Step, Step) {
    let device = cpu_device().autodiff();
    let rows = rows(audio, &device);
    let mono = monolithic_step(model, set, rows.clone(), scale).expect("the loss reads back");
    let ckpt = checkpointed_step(model, set, rows, scale).expect("the loss reads back");
    (mono, ckpt)
}

/// The gradient of every adapter factor, as `(site and factor, values)`.
///
/// # Panics
///
/// If `grads` lacks one, holds one that is all zero, or holds any other.
fn complete_gradients(set: &LoraAdapters, grads: &GradientsParams, form: &str) -> Vec<Vec<f32>> {
    let mut all = Vec::new();
    for (delta, site) in set.deltas.iter().zip(&set.targets) {
        for (name, id) in [
            ("lora_a", delta.lora_a.weight.id),
            ("lora_b", delta.lora_b.weight.id),
        ] {
            let grad = grads
                .get::<2>(id)
                .unwrap_or_else(|| panic!("{form}: no gradient for {site} {name}"));
            let values = flatten(grad);
            assert!(
                values.iter().any(|v| *v != 0.0),
                "{form}: an all-zero gradient at {site} {name}"
            );
            all.push(values);
        }
    }
    assert_eq!(all.len(), 2 * set.deltas.len(), "{form}: two per site");
    assert_eq!(grads.len(), all.len(), "{form}: and no other gradient");
    all
}

/// The two forms give one loss and one set of gradients, and each set is
/// complete.
fn assert_forms_agree(model: &H3Dit, audio: Audio, what: &str) {
    let device = cpu_device().autodiff();
    let set = det_adapters(model, &device);
    let ((loss_mono, grads_mono), (loss_ckpt, grads_ckpt)) = both_steps(model, &set, audio, SCALE);
    let at = format!("{what}, audio {audio:?}");

    assert!(
        loss_mono.is_finite() && loss_mono > 0.0,
        "{at}: {loss_mono}"
    );
    assert_eq!(loss_ckpt, loss_mono, "{at}: the forward diverged");
    let mono = complete_gradients(&set, &grads_mono, "monolithic");
    let ckpt = complete_gradients(&set, &grads_ckpt, "checkpointed");
    assert_eq!(mono.len(), 16, "{at}: 2 gradients at each of 4 × 2 sites");
    for (i, (mono, ckpt)) in mono.iter().zip(&ckpt).enumerate() {
        let (site, factor) = (&set.targets[i / 2], ["lora_a", "lora_b"][i % 2]);
        assert_eq!(ckpt, mono, "{at}: gradient of {site} {factor}");
    }
}

#[test]
fn checkpointed_step_matches_monolithic_and_both_are_complete() {
    for (path, form) in [(FULL, "full AdaLN"), (PRUNED, "pruned AdaLN")] {
        let model = load(path);
        for audio in POLICIES {
            assert_forms_agree(&model, audio, form);
        }
    }
}

/// The fixture quantized in row chunks: the tiny weights are far below the
/// default threshold, so this one is set to split them.
fn quantized(value: QuantValue) -> H3Dit {
    let plain = cpu_device();
    let mut model = load(FULL).into_quantized_chunked(value, 4 << 10, &plain);
    for (path, base) in model.base_linears_mut() {
        let BaseLinear::Quant(quant) = base else {
            panic!("{path} is not quantized");
        };
        assert!(quant.weight.len() > 1, "{path} is one chunk");
    }
    model
}

#[test]
fn checkpointed_step_matches_monolithic_on_an_int8_base() {
    let model = quantized(QuantValue::Q8S);
    for audio in POLICIES {
        assert_forms_agree(&model, audio, "int8");
    }
}

#[test]
fn checkpointed_step_matches_monolithic_on_an_int4_base() {
    let model = quantized(QuantValue::Q4S);
    for audio in POLICIES {
        assert_forms_agree(&model, audio, "int4");
    }
}

// --- the math ------------------------------------------------------------------

/// σ and the model time `1 − σ` of a stream at [`BASE`], by the shift formula
/// `s·b / (1 + (s − 1)·b)`.
fn sigma_and_time(shift: f64) -> (f64, f64) {
    let base = f64::from(BASE);
    let sigma = shift * base / (1.0 + (shift - 1.0) * base);
    (sigma, 1.0 - sigma)
}

/// The item's layout with the times assigned here: caption and video rows at
/// the video time, audio rows at the audio time.
fn layout_by_hand(audio: Audio, video_time: f32, audio_time: f32) -> H3Layout {
    let [_, frames, height, width] = LATENT;
    let audio_rows = match audio {
        Audio::Noise => AudioRows::Present,
        Audio::None => AudioRows::Absent,
    };
    let built = H3SequenceLayout::new(TEXT_LEN, [frames, height, width], audio_rows).unwrap();
    let (timesteps, video_at, audio_at) = match audio {
        Audio::None => (vec![video_time], 0, 0),
        Audio::Noise if video_time < audio_time => (vec![video_time, audio_time], 0, 1),
        Audio::Noise => (vec![audio_time, video_time], 1, 0),
    };
    let timestep_indices = (0..built.sequence_len())
        .map(|row| {
            if built.audio_rows.contains(&row) {
                audio_at
            } else {
                video_at
            }
        })
        .collect();
    H3Layout {
        timesteps,
        timestep_indices,
        token_tags: built.tags.clone(),
        position_ids: built.positions.clone(),
        video_indices: built.video_rows.clone().collect(),
        audio_indices: built.audio_rows.clone().collect(),
        text_indices: built.text_rows.clone().collect(),
    }
}

/// The step's loss, written out from `h3_flow` and the plain forward: noise the
/// latent at the video σ, run the denoiser at `1 − σ`, and average the squared
/// distance to `x₀ − ε` over the video rows alone.
fn reference_loss(model: &H3Dit, set: &LoraAdapters, audio: Audio) -> f64 {
    let device = cpu_device();
    let flat: usize = LATENT.iter().product();
    let sigmas = stream_sigmas(tensor(vec![BASE], [1], &device));
    let video_time = model_time(sigmas.video.clone()).into_scalar::<f32>();
    // Audio rows hold pure noise, which is an audio latent at σ = 1.
    let audio_time = 0.0_f32;

    let x0 = latents(&device).reshape([1, flat]);
    let eps = noise(&device).reshape([1, flat]);
    let noised = noised_sample(x0.clone(), eps.clone(), sigmas.video).reshape(LATENT);
    let target = data_ward_target(x0, eps).reshape(LATENT);

    let audio_rows = match audio {
        Audio::Noise => audio_noise(&device).unsqueeze::<3>(),
        Audio::None => Tensor::zeros([1, 0, model.config.audio_in_channels], &device),
    };
    let (velocity, _) = model.forward_with_adapters(
        patchify_video(noised).unwrap().unsqueeze::<3>(),
        audio_rows,
        text(&device).unsqueeze::<3>(),
        &layout_by_hand(audio, video_time, audio_time),
        &set.valid(),
    );
    let (velocity, target) = (flatten(velocity), flatten(patchify_video(target).unwrap()));
    assert_eq!(velocity.len(), VIDEO_ROWS * model.config.video_patch_dim());
    assert_eq!(velocity.len(), target.len());
    let squared = velocity
        .iter()
        .zip(&target)
        .map(|(v, t)| (f64::from(*v) - f64::from(*t)).powi(2));
    squared.sum::<f64>() / velocity.len() as f64
}

/// A wrong target sign, a wrong time, a wrong row's time, or a loss that
/// counts audio or text rows each move the step away from this reference.
///
/// The reference averages in f64 on the host and the step in f32 on the
/// device, which differ by less than 1e-7 of the loss here. The smallest of
/// those mistakes, caption rows at the audio time, moves the loss by 6e-3 of
/// it.
#[test]
fn the_loss_is_the_mean_squared_error_over_the_video_rows() {
    let model = load(FULL);
    let set = det_adapters(&model, &cpu_device().autodiff());
    let mut losses = Vec::new();
    for audio in POLICIES {
        let reference = reference_loss(&model, &set, audio);
        let ((mono, _), (ckpt, _)) = both_steps(&model, &set, audio, SCALE);
        for (form, loss) in [("monolithic", mono), ("checkpointed", ckpt)] {
            let drift = (f64::from(loss) - reference).abs() / reference;
            assert!(
                drift < 1e-5,
                "{form}, audio {audio:?}: {loss} against {reference}"
            );
        }
        losses.push(mono);
    }
    // The audio rows are read: without them the prediction moves.
    assert!(
        (losses[0] - losses[1]).abs() > 1e-4 * losses[0],
        "{losses:?}"
    );
}

#[test]
fn the_model_times_are_one_minus_sigma() {
    let (video_sigma, video_time) = sigma_and_time(12.0);
    // The test would not tell `σ` from `1 − σ` at a base where they coincide.
    assert!((video_sigma - video_time).abs() > 0.5);
    // Audio rows hold pure noise: σ = 1, so their time is 0, below the video's.
    let audio_time = 0.0;
    assert!(audio_time < video_time);

    let device = cpu_device();
    let close = |ours: f32, by_hand: f64| (f64::from(ours) - by_hand).abs() < 1e-6;
    let with_audio = rows(Audio::Noise, &device).layout.timesteps;
    assert_eq!(with_audio.len(), 2);
    assert!(close(with_audio[0], audio_time), "{with_audio:?}");
    assert!(close(with_audio[1], video_time), "{with_audio:?}");
    let without = rows(Audio::None, &device).layout.timesteps;
    assert_eq!(without.len(), 1);
    assert!(close(without[0], video_time), "{without:?}");
}

#[test]
fn caption_and_video_rows_carry_the_video_time_and_audio_rows_the_audio_time() {
    let device = cpu_device();
    let (video_time, audio_time) = (sigma_and_time(12.0).1 as f32, 0.0_f32);
    for audio in POLICIES {
        let layout = rows(audio, &device).layout;
        let by_hand = layout_by_hand(audio, video_time, audio_time);
        assert_eq!(
            layout.timestep_indices, by_hand.timestep_indices,
            "{audio:?}"
        );
        // The times are compared in their own test; the rest is exact.
        let timesteps = by_hand.timesteps.clone();
        assert_eq!(
            H3Layout {
                timesteps,
                ..layout
            },
            by_hand,
            "{audio:?}"
        );
    }
    let text_and_video = TEXT_LEN + VIDEO_ROWS;
    let with_audio = rows(Audio::Noise, &device).layout;
    assert_eq!(with_audio.seq_len(), text_and_video + AUDIO_ROWS);
    // Time 0, the audio rows', sorts first, so the video time is entry 1.
    assert_eq!(with_audio.timestep_indices[..TEXT_LEN], [1; TEXT_LEN]);
    assert_eq!(rows(Audio::None, &device).layout.seq_len(), text_and_video);
}

#[test]
fn the_video_rows_are_the_latent_noised_at_the_video_sigma() {
    let device = cpu_device();
    let sigma = sigma_and_time(12.0).0 as f32;
    let (x0, eps) = (flatten(latents(&device)), flatten(noise(&device)));
    let noised: Vec<f32> = x0
        .iter()
        .zip(&eps)
        .map(|(x, e)| (1.0 - sigma) * x + sigma * e)
        .collect();
    let by_hand = flatten(patchify_video(tensor(noised, LATENT, &device)).unwrap());

    let rows = rows(Audio::Noise, &device);
    assert_eq!(rows.video.dims(), [1, VIDEO_ROWS, 16]);
    let drift = flatten(rows.video)
        .iter()
        .zip(&by_hand)
        .map(|(ours, theirs)| (ours - theirs).abs())
        .fold(0.0f32, f32::max);
    assert!(drift < 1e-6, "{drift:e}");
}

#[test]
fn the_target_is_data_minus_noise_on_the_video_rows() {
    let device = cpu_device();
    let by_hand = flatten(patchify_video(latents(&device) - noise(&device)).unwrap());
    for audio in POLICIES {
        let rows = rows(audio, &device);
        assert_eq!(rows.target.dims(), [1, VIDEO_ROWS, 16], "{audio:?}");
        assert_eq!(flatten(rows.target), by_hand, "{audio:?}");
    }
}

#[test]
fn the_audio_rows_are_the_callers_noise_or_absent() {
    let device = cpu_device();
    let with_audio = rows(Audio::Noise, &device).audio.expect("audio rows");
    assert_eq!(with_audio.dims(), [1, AUDIO_ROWS, 6]);
    assert_eq!(flatten(with_audio), flatten(audio_noise(&device)));
    assert!(rows(Audio::None, &device).audio.is_none());
}

/// The scale reaches the gradients and leaves the reported loss alone. It is a
/// power of two, so the comparison is exact.
#[test]
fn the_loss_scale_multiplies_the_gradients_and_not_the_loss() {
    let model = load(FULL);
    let set = det_adapters(&model, &cpu_device().autodiff());
    let (mono_1, ckpt_1) = both_steps(&model, &set, Audio::Noise, 1.0);
    let (mono_s, ckpt_s) = both_steps(&model, &set, Audio::Noise, SCALE);
    for (form, (loss_1, grads_1), (loss_s, grads_s)) in [
        ("monolithic", mono_1, mono_s),
        ("checkpointed", ckpt_1, ckpt_s),
    ] {
        assert_eq!(loss_s, loss_1, "{form}");
        let unscaled = complete_gradients(&set, &grads_1, form);
        let scaled = complete_gradients(&set, &grads_s, form);
        for (unscaled, scaled) in unscaled.iter().zip(&scaled) {
            let expected: Vec<f32> = unscaled.iter().map(|g| g * SCALE).collect();
            assert_eq!(scaled, &expected, "{form}");
        }
    }
}

/// Resume and these tests rely on the step's randomness coming from its caller.
#[test]
fn the_step_draws_nothing_from_the_device() {
    let plain = cpu_device();
    let draw = || flatten(Tensor::<1>::random([4], Distribution::Default, &plain));
    let model = load(FULL);
    let set = det_adapters(&model, &plain.clone().autodiff());

    let _turn = generator();
    plain.seed(204);
    let next = draw();
    plain.seed(204);
    for audio in POLICIES {
        both_steps(&model, &set, audio, SCALE);
    }
    assert_eq!(draw(), next, "a step drew, or a test outside its turn");

    // The probe does notice a draw.
    plain.seed(204);
    draw();
    assert_ne!(draw(), next);
}

#[test]
fn an_item_the_denoiser_cannot_read_is_refused_by_name() {
    let device = cpu_device();
    let refused = |edit: fn(&mut H3StepInputs, &Device)| {
        let mut item = inputs(Audio::Noise, &device);
        edit(&mut item, &device);
        let built = H3StepRows::new(&H3DitConfig::tiny(), item);
        built.expect_err("refused").to_string()
    };

    let error = refused(|item, device| item.latents = tensor(vec![0.0; 96], [2, 2, 4, 6], device));
    assert!(error.contains("2 channels"), "{error}");
    let error = refused(|item, device| item.noise = tensor(vec![0.0; 96], [4, 1, 4, 6], device));
    assert!(error.contains("[4, 1, 4, 6]"), "{error}");
    let error = refused(|item, device| item.text = tensor(vec![0.0; 40], [5, 8], device));
    assert!(error.contains("8 wide"), "{error}");
    let error = refused(|item, device| {
        item.audio = H3AudioPolicy::NoiseRows(tensor(vec![0.0; 90], [15, 6], device));
    });
    assert!(
        error.contains("[15, 6]") && error.contains("[16, 6]"),
        "{error}"
    );
    for (base, shown) in [(1.5, "1.5"), (-0.1, "-0.1"), (f32::NAN, "NaN")] {
        let mut item = inputs(Audio::Noise, &device);
        item.base = base;
        let error = H3StepRows::new(&H3DitConfig::tiny(), item).unwrap_err();
        assert!(error.to_string().contains(shown), "{error}");
    }
    // The layout's own refusals pass through: 3 latent frames is no clip.
    let error = refused(|item, device| {
        item.latents = tensor(vec![0.0; 288], [4, 3, 4, 6], device);
        item.noise = tensor(vec![0.0; 288], [4, 3, 4, 6], device);
    });
    assert!(error.contains("got 3"), "{error}");

    let other_patch = H3DitConfig {
        patch_size: [1, 4, 4],
        ..H3DitConfig::tiny()
    };
    let error = H3StepRows::new(&other_patch, inputs(Audio::Noise, &device)).unwrap_err();
    assert!(error.to_string().contains("[1, 4, 4]"), "{error}");
}

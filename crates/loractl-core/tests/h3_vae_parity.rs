//! Offline encode parity: the burn MiniMax H3 video VAE encoder vs. diffusers'
//! `AutoencoderKLMiniMaxH3`, on identical weights (#204, stage 3).
//!
//! `reference/h3_vae_reference.py` builds the real class at a tiny config,
//! re-keys it into the original MiniMax namespace, and writes
//! `tests/fixtures/tiny-h3-vae/minimax_h3_video_vae_fp16.safetensors` (float16,
//! with the decoder and the latent statistics, like the released file) and
//! `tests/fixtures/h3_vae_tiny_golden.json` (regenerate both with
//! `just h3-vae-reference`). These tests load that file through
//! [`H3Vae::load`], the production loader, and compare the encode stage by
//! stage.
//!
//! Five inputs, one per behaviour the encode has:
//!
//! | case | frames | what it pins |
//! |---|---|---|
//! | `still` | 1 | the single-frame path: one latent frame, nothing dropped |
//! | `short` | 5 | one clip padded to 17 frames, 3 of its 5 latents dropped |
//! | `off_grid` | 20 | two clips, and the repeated last frame reaches a kept latent |
//! | `exact` | 22 | two clips, latents dropped once after joining them |
//! | `tiled` | 1 | 2 x 3 spatial tiles, blended on both axes |
//!
//! Inputs are `uint8` pixels from a SplitMix64 counter, rebuilt here from
//! `(seed, shape)`; the golden carries their sum. Stages above 128 values are
//! stored as a strided sample plus the sum of absolute values over the whole
//! tensor; the final moments are stored and compared in full.

mod common;
use burn::tensor::{DType, Tensor, TensorData};
use common::{assert_stage, cosine};
use loractl_core::cpu_device;
use loractl_core::h3_vae::{
    H3Vae, H3VaeConfig, H3VaeTiling, imagenet_normalize, normalize_latents, split_tiles,
};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

const GOLDEN: &str = include_str!("fixtures/h3_vae_tiny_golden.json");
const SAFETENSORS: &str = "tests/fixtures/tiny-h3-vae/minimax_h3_video_vae_fp16.safetensors";

/// Per-stage bound, the one `qwen_vae_parity.rs` uses.
const TOL: f32 = 1e-4;

#[derive(Deserialize)]
struct Golden {
    config: GoldenConfig,
    pixel_mean: Vec<f32>,
    pixel_std: Vec<f32>,
    safetensors_keys: Vec<String>,
    encode_keys: Vec<String>,
    cases: BTreeMap<String, Case>,
    frame_table: Vec<[usize; 3]>,
    tile_table: Vec<TileRow>,
}

/// `[length, starts, tile lengths, overlaps]` of one axis, in pixels.
#[derive(Deserialize)]
struct TileRow(usize, Vec<usize>, Vec<usize>, Vec<usize>);

#[derive(Deserialize)]
struct GoldenConfig {
    in_channels: usize,
    latent_channels: usize,
    block_out_channels: Vec<usize>,
    layers_per_block: usize,
    spatial_downsample_factors: Vec<usize>,
    temporal_downsample_factors: Vec<usize>,
    norm_num_groups: usize,
    norm_eps: f64,
    spatial_padding_mode: String,
    clip_length: usize,
    token_drop: usize,
    latents_mean: Vec<f64>,
    latents_std: Vec<f64>,
}

/// One dumped tensor: every `stride`-th value of its row-major flattening.
#[derive(Deserialize)]
struct Stage {
    shape: Vec<usize>,
    stride: usize,
    values: Vec<f32>,
    abs_sum: f64,
}

/// The stages of one encoder call: one clip, or one tile of one clip.
#[derive(Deserialize)]
struct Pass {
    conv_in: Stage,
    down: Vec<Stage>,
    norm_out: Stage,
    conv_out: Stage,
    moments: Stage,
}

#[derive(Deserialize)]
struct Case {
    seed: u64,
    frames: usize,
    height: usize,
    width: usize,
    tiling: Option<[usize; 4]>,
    input: Stage,
    input_u8_sum: u64,
    passes: Vec<Pass>,
    moments: Stage,
    mode: Stage,
    latent_norm: Stage,
    pipeline_sample: Stage,
    pipeline_latents: Stage,
}

fn golden() -> Golden {
    serde_json::from_str(GOLDEN).expect("parse golden json")
}

fn flatten<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap()
        .0
}

/// Compare a tensor with a dumped stage: the shape, the sampled values within
/// `tol`, and the mean absolute value over the whole tensor within `tol / 10`,
/// which covers the elements the sample skips.
fn check_stage(name: &str, got: Tensor<5>, want: &Stage, tol: f32) {
    assert_eq!(got.dims().to_vec(), want.shape, "{name}: shape");
    let flat = flatten(got);
    let sampled: Vec<f32> = flat.iter().copied().step_by(want.stride).collect();
    assert_stage(name, &sampled, &want.values, tol);
    let abs_sum: f64 = flat.iter().map(|v| f64::from(v.abs())).sum();
    let drift = (abs_sum - want.abs_sum).abs() / flat.len() as f64;
    assert!(
        drift <= f64::from(tol) / 10.0,
        "{name}: mean |value| is off by {drift:e}"
    );
}

/// A full (unsampled) stage as a tensor.
fn stage_tensor(stage: &Stage) -> Tensor<5> {
    assert_eq!(stage.stride, 1, "a full stage is stored unsampled");
    let shape: [usize; 5] = stage.shape.clone().try_into().expect("a rank-5 stage");
    Tensor::from_data(TensorData::new(stage.values.clone(), shape), &cpu_device())
}

/// `count` bytes: the top byte of SplitMix64's output for counters `0..count`.
/// The generator `reference/h3_vae_reference.py` builds its inputs from.
fn splitmix_u8(seed: u64, count: usize) -> Vec<u8> {
    let offset = seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    (0..count as u64)
        .map(|i| {
            let mut z = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(offset);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 56) as u8
        })
        .collect()
}

/// The case's input as the pipeline builds it: `uint8 / 255`, then the
/// ImageNet normalization.
fn case_input(case: &Case) -> Tensor<5> {
    let shape = [1, 3, case.frames, case.height, case.width];
    let bytes = splitmix_u8(case.seed, shape.iter().product());
    assert_eq!(
        bytes.iter().map(|&b| u64::from(b)).sum::<u64>(),
        case.input_u8_sum,
        "the rebuilt input is not the reference's"
    );
    let unit: Vec<f32> = bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
    imagenet_normalize(Tensor::from_data(
        TensorData::new(unit, shape),
        &cpu_device(),
    ))
}

fn load_tiny() -> H3Vae {
    H3Vae::load(H3VaeConfig::tiny(), SAFETENSORS.as_ref(), &cpu_device())
        .expect("load the tiny fixture")
}

#[test]
fn tiny_config_matches_the_reference_config() {
    let golden = golden();
    let want = &golden.config;
    let config = H3VaeConfig::tiny();
    assert_eq!(config.in_channels, want.in_channels);
    assert_eq!(config.latent_channels, want.latent_channels);
    assert_eq!(config.block_out_channels, want.block_out_channels);
    assert_eq!(config.layers_per_block, want.layers_per_block);
    assert_eq!(
        config.spatial_downsample_factors,
        want.spatial_downsample_factors
    );
    assert_eq!(
        config.temporal_downsample_factors,
        want.temporal_downsample_factors
    );
    assert_eq!(config.norm_num_groups, want.norm_num_groups);
    assert_eq!(config.norm_eps, want.norm_eps);
    assert_eq!(config.clip_length, want.clip_length);
    assert_eq!(config.token_drop, want.token_drop);
    assert_eq!(config.latents_mean, want.latents_mean);
    assert_eq!(config.latents_std, want.latents_std);
    // The port has no padding-mode switch: reflect is the only mode it has.
    assert_eq!(want.spatial_padding_mode, "reflect");

    // The config names exactly the encoder and quant_conv tensors of the file.
    let mut expected: Vec<String> = config
        .expected_tensors()
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    expected.sort();
    assert_eq!(expected, golden.encode_keys);
}

#[test]
fn tiny_h3_vae_encode_matches_diffusers_golden() {
    let golden = golden();
    let mut model = load_tiny();
    let config = model.config.clone();
    let z = config.latent_channels;

    let names = ["still", "short", "off_grid", "exact", "tiled"];
    assert_eq!(golden.cases.len(), names.len(), "a case is not compared");
    for name in names {
        let case = &golden.cases[name];
        model.tiling = Some(match case.tiling {
            None => H3VaeTiling::default(),
            Some(
                [
                    tile_height,
                    tile_width,
                    min_overlap_height,
                    min_overlap_width,
                ],
            ) => H3VaeTiling {
                tile_height,
                tile_width,
                min_overlap_height,
                min_overlap_width,
            },
        });

        let input = case_input(case);
        check_stage(&format!("{name}.input"), input.clone(), &case.input, 1e-6);

        let trace = model.encode_trace(input.clone());
        assert_eq!(
            trace.passes.len(),
            case.passes.len(),
            "{name}: encoder passes"
        );
        for (i, (got, want)) in trace.passes.into_iter().zip(&case.passes).enumerate() {
            let at = |stage: &str| format!("{name}.pass{i}.{stage}");
            check_stage(&at("conv_in"), got.conv_in, &want.conv_in, TOL);
            assert_eq!(got.down.len(), want.down.len(), "{name}: levels");
            for (level, (got, want)) in got.down.into_iter().zip(&want.down).enumerate() {
                check_stage(&at(&format!("down{level}")), got, want, TOL);
            }
            check_stage(&at("norm_out"), got.norm_out, &want.norm_out, TOL);
            check_stage(&at("conv_out"), got.conv_out, &want.conv_out, TOL);
            check_stage(&at("moments"), got.moments, &want.moments, TOL);
        }

        // The joined, stitched and trimmed moments, in full.
        assert_eq!(
            case.moments.shape[2],
            config.latent_frames(case.frames),
            "{name}: latent frames"
        );
        let trace_moments = trace.moments;
        let moments = flatten(trace_moments.clone());
        check_stage(
            &format!("{name}.moments"),
            trace_moments.clone(),
            &case.moments,
            TOL,
        );
        assert_eq!(moments.len(), case.moments.values.len());
        assert_eq!(
            argmax(&moments),
            argmax(&case.moments.values),
            "{name}: argmax"
        );
        let cos = cosine(&moments, &case.moments.values);
        assert!(cos > 0.99999, "{name}: moments cosine {cos}");
        eprintln!("{name}: moments cosine = {cos:.8}");

        // The mean is the first half of the moments. The untraced entry point
        // runs the same code as the trace; the two-clip cases skip the second
        // encode, which costs seconds on an unoptimized build.
        let mean = trace_moments.narrow(1, 0, z);
        if case.passes.len() != 2 {
            assert_eq!(
                flatten(model.encode_mean(input)),
                flatten(mean.clone()),
                "{name}: encode_mean"
            );
        }
        check_stage(&format!("{name}.mode"), mean.clone(), &case.mode, TOL);
        check_stage(
            &format!("{name}.latent_norm"),
            model.normalize(mean),
            &case.latent_norm,
            TOL,
        );
    }
}

/// The normalization alone, on the latent the released pipeline normalizes:
/// its seed-42 sample rounded through float16. The sample comes from the
/// golden, because torch's generator is not reproducible here.
#[test]
fn latent_normalization_matches_the_diffusers_pipeline() {
    let golden = golden();
    let config = H3VaeConfig::tiny();
    for (name, case) in &golden.cases {
        let got = normalize_latents(
            stage_tensor(&case.pipeline_sample),
            &config.latents_mean,
            &config.latents_std,
        );
        check_stage(
            &format!("{name}.pipeline_latents"),
            got,
            &case.pipeline_latents,
            1e-6,
        );
    }
}

#[test]
fn imagenet_constants_are_the_pipelines() {
    let golden = golden();
    assert_eq!(
        loractl_core::h3_vae::IMAGENET_MEAN.to_vec(),
        golden.pixel_mean
    );
    assert_eq!(
        loractl_core::h3_vae::IMAGENET_STD.to_vec(),
        golden.pixel_std
    );
}

/// `latent_frames` against the length of a real encode, and
/// `is_exact_frame_count` against the count the pipeline snaps a request to.
#[test]
fn frame_rule_matches_the_reference() {
    let golden = golden();
    let config = H3VaeConfig::tiny();
    assert!(golden.frame_table.len() >= 10);
    for [frames, latent_frames, aligned] in golden.frame_table {
        assert_eq!(
            config.latent_frames(frames),
            latent_frames,
            "{frames} frames"
        );
        assert_eq!(
            config.is_exact_frame_count(frames),
            frames == 1 || aligned == frames,
            "{frames} frames"
        );
    }
    // The released geometry is the tiny one: 17n + 5 frames give 5n + 2.
    let real = H3VaeConfig::minimax_h3();
    for n in 0..9 {
        assert!(real.is_exact_frame_count(17 * n + 5));
        assert_eq!(real.latent_frames(17 * n + 5), 5 * n + 2);
    }
    assert_eq!(real.latent_frames(120), 37);
    assert!(!real.is_exact_frame_count(120));
}

/// The tile layout at the released geometry (256 px tiles, 64 px minimum
/// overlap), read off the reference class for sizes no tiny encode reaches.
#[test]
fn tile_layout_matches_the_reference() {
    let golden = golden();
    assert!(golden.tile_table.len() >= 10);
    for TileRow(length, starts, lengths, overlaps) in golden.tile_table {
        let layout = split_tiles(length, 256, 64, 16);
        assert_eq!(layout.starts, starts, "{length} px");
        assert_eq!(layout.lengths, lengths, "{length} px");
        assert_eq!(layout.overlaps, overlaps, "{length} px");
    }
}

/// The loader reads a float16 file with a decoder in it: it casts, and it
/// takes the latent statistics from the file over the ones in the config.
#[test]
fn loader_casts_float16_and_reads_the_files_statistics() {
    let golden = golden();
    let bytes = std::fs::read(SAFETENSORS).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    assert!(file.iter().all(|(_, view)| view.dtype() == Dtype::F16));
    assert_eq!(file.len(), golden.safetensors_keys.len());
    // The file holds what the loader has to leave alone.
    let dropped = golden.safetensors_keys.len() - golden.encode_keys.len();
    assert!(dropped > 30, "the fixture carries no decoder");
    for name in ["decoder.proj_out.weight", "post_quant_conv.weight"] {
        assert!(file.names().contains(&name), "{name}");
    }

    let mut config = H3VaeConfig::tiny();
    config.latents_mean = vec![9.0; config.latent_channels];
    config.latents_std = vec![7.0; config.latent_channels];
    let model = H3Vae::load(config, SAFETENSORS.as_ref(), &cpu_device()).unwrap();
    assert_eq!(model.config.latents_mean, golden.config.latents_mean);
    assert_eq!(model.config.latents_std, golden.config.latents_std);
    assert_eq!(model.quant_conv.weight.val().dtype(), DType::F32);
    assert_eq!(model.encoder.conv_in.weight.val().dtype(), DType::F32);
}

/// One tensor of the fixture as `(dtype, shape, bytes)`.
type Entry = (Dtype, Vec<usize>, Vec<u8>);

/// Write a copy of the fixture with `edit` applied to its tensors.
fn edited_fixture(tag: &str, edit: impl FnOnce(&mut BTreeMap<String, Entry>)) -> PathBuf {
    let bytes = std::fs::read(SAFETENSORS).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: BTreeMap<String, Entry> = file
        .iter()
        .map(|(name, view)| {
            let entry = (view.dtype(), view.shape().to_vec(), view.data().to_vec());
            (name.to_string(), entry)
        })
        .collect();
    edit(&mut tensors);
    let views = tensors.iter().map(|(name, (dtype, shape, data))| {
        let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
        (name.clone(), view)
    });
    let dir = std::env::temp_dir().join(format!("loractl-h3-vae-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("vae.safetensors");
    std::fs::write(&path, safetensors::serialize(views, None).unwrap()).unwrap();
    path
}

fn load_edited(
    tag: &str,
    config: H3VaeConfig,
    edit: impl FnOnce(&mut BTreeMap<String, Entry>),
) -> anyhow::Result<H3Vae> {
    let path = edited_fixture(tag, edit);
    let loaded = H3Vae::load(config, &path, &cpu_device());
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    loaded
}

#[test]
fn loader_falls_back_to_the_configs_statistics() {
    let mut config = H3VaeConfig::tiny();
    config.latents_mean = vec![9.0; config.latent_channels];
    let model = load_edited("no-stats", config.clone(), |tensors| {
        tensors.remove("latents_mean").unwrap();
        tensors.remove("latents_std").unwrap();
    })
    .unwrap();
    assert_eq!(model.config, config);

    // Float32 statistics are read as well as float16 ones.
    let model = load_edited("f32-stats", config, |tensors| {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.insert("latents_mean".into(), (Dtype::F32, vec![5], bytes));
    })
    .unwrap();
    assert_eq!(model.config.latents_mean, [1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn loader_refuses_an_incomplete_or_mismatched_file() {
    let tiny = H3VaeConfig::tiny;
    let message = |result: anyhow::Result<H3Vae>| format!("{:#}", result.expect_err("an error"));

    // A pruned encoder, as third-party "lite" repacks ship.
    let pruned = "encoder.down.2.block.1.conv2.weight";
    let error = message(load_edited("pruned", tiny(), |tensors| {
        tensors.remove(pruned).unwrap();
    }));
    assert!(error.contains(pruned), "{error}");

    // An encoder tensor the model has no parameter for.
    let extra = "encoder.mid.block_1.conv1.bias";
    let error = message(load_edited("extra", tiny(), |tensors| {
        let entry = tensors["encoder.conv_in.bias"].clone();
        tensors.insert(extra.into(), entry);
    }));
    assert!(error.contains(extra), "{error}");

    // The statistics come as a pair.
    let error = message(load_edited("half-stats", tiny(), |tensors| {
        tensors.remove("latents_std").unwrap();
    }));
    assert!(error.contains("latents_std"), "{error}");

    // A config of another shape.
    let mut wide = tiny();
    wide.block_out_channels[3] += 2;
    let error = message(H3Vae::load(wide, SAFETENSORS.as_ref(), &cpu_device()));
    assert!(
        error.contains("encoder.down.3.block.0.conv1.weight"),
        "{error}"
    );
}

/// The encoder and `quant_conv` tensors of the released single-file checkpoint
/// (`minimax_h3_video_vae_fp16.safetensors`), `name shape`, copied from its
/// safetensors header. [`H3VaeConfig::minimax_h3`] has to expect exactly these.
const RELEASED_ENCODE_TENSORS: &str = "\
encoder.conv_in.bias 128
encoder.conv_in.weight 128x3x3x3x3
encoder.conv_out.bias 48
encoder.conv_out.weight 48x1024x3x3x3
encoder.down.0.block.0.conv1.bias 128
encoder.down.0.block.0.conv1.weight 128x128x3x3x3
encoder.down.0.block.0.conv2.bias 128
encoder.down.0.block.0.conv2.weight 128x128x3x3x3
encoder.down.0.block.0.norm1.bias 128
encoder.down.0.block.0.norm1.weight 128
encoder.down.0.block.0.norm2.bias 128
encoder.down.0.block.0.norm2.weight 128
encoder.down.0.block.1.conv1.bias 128
encoder.down.0.block.1.conv1.weight 128x128x3x3x3
encoder.down.0.block.1.conv2.bias 128
encoder.down.0.block.1.conv2.weight 128x128x3x3x3
encoder.down.0.block.1.norm1.bias 128
encoder.down.0.block.1.norm1.weight 128
encoder.down.0.block.1.norm2.bias 128
encoder.down.0.block.1.norm2.weight 128
encoder.down.0.downsample.conv.bias 128
encoder.down.0.downsample.conv.weight 128x128x3x3x3
encoder.down.1.block.0.conv1.bias 256
encoder.down.1.block.0.conv1.weight 256x128x3x3x3
encoder.down.1.block.0.conv2.bias 256
encoder.down.1.block.0.conv2.weight 256x256x3x3x3
encoder.down.1.block.0.nin_shortcut.bias 256
encoder.down.1.block.0.nin_shortcut.weight 256x128x1x1x1
encoder.down.1.block.0.norm1.bias 128
encoder.down.1.block.0.norm1.weight 128
encoder.down.1.block.0.norm2.bias 256
encoder.down.1.block.0.norm2.weight 256
encoder.down.1.block.1.conv1.bias 256
encoder.down.1.block.1.conv1.weight 256x256x3x3x3
encoder.down.1.block.1.conv2.bias 256
encoder.down.1.block.1.conv2.weight 256x256x3x3x3
encoder.down.1.block.1.norm1.bias 256
encoder.down.1.block.1.norm1.weight 256
encoder.down.1.block.1.norm2.bias 256
encoder.down.1.block.1.norm2.weight 256
encoder.down.1.downsample.conv.bias 256
encoder.down.1.downsample.conv.weight 256x256x3x3x3
encoder.down.2.block.0.conv1.bias 256
encoder.down.2.block.0.conv1.weight 256x256x3x3x3
encoder.down.2.block.0.conv2.bias 256
encoder.down.2.block.0.conv2.weight 256x256x3x3x3
encoder.down.2.block.0.norm1.bias 256
encoder.down.2.block.0.norm1.weight 256
encoder.down.2.block.0.norm2.bias 256
encoder.down.2.block.0.norm2.weight 256
encoder.down.2.block.1.conv1.bias 256
encoder.down.2.block.1.conv1.weight 256x256x3x3x3
encoder.down.2.block.1.conv2.bias 256
encoder.down.2.block.1.conv2.weight 256x256x3x3x3
encoder.down.2.block.1.norm1.bias 256
encoder.down.2.block.1.norm1.weight 256
encoder.down.2.block.1.norm2.bias 256
encoder.down.2.block.1.norm2.weight 256
encoder.down.2.downsample.conv.bias 256
encoder.down.2.downsample.conv.weight 256x256x3x3x3
encoder.down.3.block.0.conv1.bias 512
encoder.down.3.block.0.conv1.weight 512x256x3x3x3
encoder.down.3.block.0.conv2.bias 512
encoder.down.3.block.0.conv2.weight 512x512x3x3x3
encoder.down.3.block.0.nin_shortcut.bias 512
encoder.down.3.block.0.nin_shortcut.weight 512x256x1x1x1
encoder.down.3.block.0.norm1.bias 256
encoder.down.3.block.0.norm1.weight 256
encoder.down.3.block.0.norm2.bias 512
encoder.down.3.block.0.norm2.weight 512
encoder.down.3.block.1.conv1.bias 512
encoder.down.3.block.1.conv1.weight 512x512x3x3x3
encoder.down.3.block.1.conv2.bias 512
encoder.down.3.block.1.conv2.weight 512x512x3x3x3
encoder.down.3.block.1.norm1.bias 512
encoder.down.3.block.1.norm1.weight 512
encoder.down.3.block.1.norm2.bias 512
encoder.down.3.block.1.norm2.weight 512
encoder.down.3.downsample.conv.bias 512
encoder.down.3.downsample.conv.weight 512x512x3x3x3
encoder.down.4.block.0.conv1.bias 512
encoder.down.4.block.0.conv1.weight 512x512x3x3x3
encoder.down.4.block.0.conv2.bias 512
encoder.down.4.block.0.conv2.weight 512x512x3x3x3
encoder.down.4.block.0.norm1.bias 512
encoder.down.4.block.0.norm1.weight 512
encoder.down.4.block.0.norm2.bias 512
encoder.down.4.block.0.norm2.weight 512
encoder.down.4.block.1.conv1.bias 512
encoder.down.4.block.1.conv1.weight 512x512x3x3x3
encoder.down.4.block.1.conv2.bias 512
encoder.down.4.block.1.conv2.weight 512x512x3x3x3
encoder.down.4.block.1.norm1.bias 512
encoder.down.4.block.1.norm1.weight 512
encoder.down.4.block.1.norm2.bias 512
encoder.down.4.block.1.norm2.weight 512
encoder.down.5.block.0.conv1.bias 1024
encoder.down.5.block.0.conv1.weight 1024x512x3x3x3
encoder.down.5.block.0.conv2.bias 1024
encoder.down.5.block.0.conv2.weight 1024x1024x3x3x3
encoder.down.5.block.0.nin_shortcut.bias 1024
encoder.down.5.block.0.nin_shortcut.weight 1024x512x1x1x1
encoder.down.5.block.0.norm1.bias 512
encoder.down.5.block.0.norm1.weight 512
encoder.down.5.block.0.norm2.bias 1024
encoder.down.5.block.0.norm2.weight 1024
encoder.down.5.block.1.conv1.bias 1024
encoder.down.5.block.1.conv1.weight 1024x1024x3x3x3
encoder.down.5.block.1.conv2.bias 1024
encoder.down.5.block.1.conv2.weight 1024x1024x3x3x3
encoder.down.5.block.1.norm1.bias 1024
encoder.down.5.block.1.norm1.weight 1024
encoder.down.5.block.1.norm2.bias 1024
encoder.down.5.block.1.norm2.weight 1024
encoder.norm_out.bias 1024
encoder.norm_out.weight 1024
quant_conv.bias 48
quant_conv.weight 48x48x1x1x1
";

#[test]
fn released_config_expects_the_released_files_encoder() {
    let mut want: Vec<(String, Vec<usize>)> = RELEASED_ENCODE_TENSORS
        .lines()
        .map(|line| {
            let (name, shape) = line.split_once(' ').expect("`name shape`");
            let shape = shape.split('x').map(|d| d.parse().unwrap()).collect();
            (name.to_string(), shape)
        })
        .collect();
    want.sort();
    assert_eq!(want.len(), 118);

    let config = H3VaeConfig::minimax_h3();
    let mut got = config.expected_tensors();
    got.sort();
    assert_eq!(got, want);

    let parameters: usize = got
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    assert_eq!(parameters, 180_337_888);
    assert_eq!(config.encode_parameters(), 180_337_888);
    assert_eq!(config.latents_mean.len(), 24);
    assert_eq!(config.latents_std.len(), 24);
}

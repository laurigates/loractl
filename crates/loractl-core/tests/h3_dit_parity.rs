//! Offline forward parity for the MiniMax H3 denoiser (#204), both AdaLN forms.
//!
//! `reference/h3_dit_reference.py` builds diffusers'
//! `MiniMaxH3Transformer3DModel` at a tiny seeded config and writes two
//! fixtures in the original (native) key layout (regenerate with
//! `just h3-dit-reference`):
//!
//! - `tiny-h3-dit/` + `h3_dit_tiny_golden.json`: the full AdaLN form, staged
//!   goldens captured by hooks on the real modules.
//! - `tiny-h3-dit-pruned/` + `h3_dit_pruned_golden.json`: the pruned form
//!   (`adaln_t_table` and folded `[out, k]` projections), goldens from the
//!   same diffusers model with only the modulation replaced by the folded
//!   tensors.
//!
//! The packed sequence carries all three modality tags, three distinct
//! timesteps, a non-contiguous video index set and fractional and negative
//! rotary positions. The remaining tests pin what the fixture must be
//! sensitive to (row order of the two fused weights), the loader's refusals
//! and dtype cast, and the LoRA attach seam.

mod common;
use burn::module::Module;
use burn::tensor::{DType, Device, Tensor, TensorData};
use common::{assert_stage, cosine, max_abs_diff};
use loractl_core::adapters::LoraAdapters;
use loractl_core::cpu_device;
use loractl_core::h3_dit::{AdaLn, H3Dit, H3DitConfig, H3Layout, H3Modality};
use loractl_core::lora::LoraDelta;
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, View};
use serde::Deserialize;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

const GOLDEN: &str = include_str!("fixtures/h3_dit_tiny_golden.json");
const PRUNED_GOLDEN: &str = include_str!("fixtures/h3_dit_pruned_golden.json");
const FULL: &str = "tests/fixtures/tiny-h3-dit/model.safetensors";
const PRUNED: &str = "tests/fixtures/tiny-h3-dit-pruned/model.safetensors";

/// Per-stage bound, as in `mmdit_parity.rs`.
const TOL: f32 = 1e-4;

/// Bound on pruned-vs-full output drift at the fixture's grid 33, rank 4.
/// The reference measures 3.09e-4 against an output peak of 5.00
/// (`fold.output_max_abs_diff` in the pruned golden). Reading the nearest
/// table row without interpolating drifts 1.5e-2, and a folded bias without
/// the mean term 4.8.
const FOLD_TOL: f32 = 1e-3;

#[derive(Deserialize)]
struct GoldenConfig {
    num_attention_heads: usize,
    attention_head_dim: usize,
    hidden_size: usize,
    num_layers: usize,
    num_refiner_layers: usize,
    ffn_dim: usize,
    in_channels: usize,
    audio_in_channels: usize,
    patch_size: [usize; 3],
    text_dim: usize,
    freq_dim: usize,
    time_embed_hidden_dim: usize,
    time_embed_dim: usize,
    rope_freq_dim: usize,
    rope_theta: f64,
    norm_eps: f64,
    qk_norm_eps: f64,
    final_norm_eps: f64,
}

#[derive(Deserialize)]
struct Golden {
    config: GoldenConfig,
    safetensors_keys: Vec<String>,
    timesteps: Vec<f32>,
    timestep_indices: Vec<usize>,
    token_tags: Vec<usize>,
    video_indices: Vec<usize>,
    audio_indices: Vec<usize>,
    text_indices: Vec<usize>,
    position_ids: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    video: Vec<f32>,
    video_shape: [usize; 3],
    audio: Vec<f32>,
    audio_shape: [usize; 3],
    text: Vec<f32>,
    text_shape: [usize; 3],
    after_refiner: Vec<f32>,
    after_scatter: Vec<f32>,
    temb: Vec<f32>,
    after_block0: Vec<f32>,
    after_norm_out: Vec<f32>,
    video_out: Vec<f32>,
    video_out_shape: [usize; 3],
    audio_out: Vec<f32>,
    audio_out_shape: [usize; 3],
}

#[derive(Deserialize)]
struct Fold {
    grid: usize,
    rank: usize,
    retained_energy: f64,
    output_max_abs_diff: f32,
}

#[derive(Deserialize)]
struct PrunedGolden {
    fold: Fold,
    safetensors_keys: Vec<String>,
    temb: Vec<f32>,
    after_block0: Vec<f32>,
    after_norm_out: Vec<f32>,
    video_out: Vec<f32>,
    audio_out: Vec<f32>,
}

fn golden() -> Golden {
    serde_json::from_str(GOLDEN).expect("parse the full golden")
}

fn pruned_golden() -> PrunedGolden {
    serde_json::from_str(PRUNED_GOLDEN).expect("parse the pruned golden")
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

fn tensor3(values: &[f32], shape: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::<1>::from_data(TensorData::new(values.to_vec(), [values.len()]), device).reshape(shape)
}

/// The golden's packed inputs: (video rows, audio rows, text rows, layout).
fn inputs(golden: &Golden, device: &Device) -> (Tensor<3>, Tensor<3>, Tensor<3>, H3Layout) {
    let layout = H3Layout {
        timesteps: golden.timesteps.clone(),
        timestep_indices: golden.timestep_indices.clone(),
        token_tags: golden
            .token_tags
            .iter()
            .map(|&tag| H3Modality::from_tag(tag).expect("a modality tag"))
            .collect(),
        position_ids: golden.position_ids.as_chunks::<3>().0.to_vec(),
        video_indices: golden.video_indices.clone(),
        audio_indices: golden.audio_indices.clone(),
        text_indices: golden.text_indices.clone(),
    };
    (
        tensor3(&golden.video, golden.video_shape, device),
        tensor3(&golden.audio, golden.audio_shape, device),
        tensor3(&golden.text, golden.text_shape, device),
        layout,
    )
}

/// `(video, audio)` outputs of a plain forward on the golden inputs, flattened.
fn outputs(model: &H3Dit, golden: &Golden) -> (Vec<f32>, Vec<f32>) {
    let (video, audio, text, layout) = inputs(golden, &cpu_device());
    let (v, a) = model.forward(video, audio, text, &layout);
    (flatten(v), flatten(a))
}

/// The file's key set is exactly the one the config expects.
fn assert_key_contract(config: &H3DitConfig, keys: &[String]) {
    let mut expected: Vec<String> = config
        .native_tensors()
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    expected.sort();
    assert_eq!(expected, keys, "native key set of {config:?}");
}

// --- in-test safetensors rewriting -----------------------------------------

struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl View for &RawTensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.bytes)
    }
    fn data_len(&self) -> usize {
        self.bytes.len()
    }
}

impl RawTensor {
    fn f32(shape: Vec<usize>, values: &[f32]) -> Self {
        Self {
            dtype: Dtype::F32,
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn values(&self) -> Vec<f32> {
        assert_eq!(self.dtype, Dtype::F32);
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// The rows `range` of a rank-2 f32 tensor.
    fn rows(&self, range: std::ops::Range<usize>) -> Vec<f32> {
        let width = self.shape[1];
        self.values()[range.start * width..range.end * width].to_vec()
    }
}

fn read_tensors(path: &str) -> Vec<(String, RawTensor)> {
    let bytes = std::fs::read(path).expect("read the fixture");
    let st = SafeTensors::deserialize(&bytes).expect("parse the fixture");
    st.iter()
        .map(|(name, view)| {
            (
                name.to_string(),
                RawTensor {
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    bytes: view.data().to_vec(),
                },
            )
        })
        .collect()
}

struct TempFile(PathBuf);

impl TempFile {
    fn write(tag: &str, tensors: &[(String, RawTensor)]) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "loractl-h3-{tag}-{}-{nanos}.safetensors",
            std::process::id()
        ));
        safetensors::serialize_to_file(tensors.iter().map(|(k, t)| (k.as_str(), t)), None, &path)
            .expect("write the rewritten fixture");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A copy of `path` with `edit` applied to its tensor list.
fn rewritten(path: &str, tag: &str, edit: impl FnOnce(&mut Vec<(String, RawTensor)>)) -> TempFile {
    let mut tensors = read_tensors(path);
    edit(&mut tensors);
    TempFile::write(tag, &tensors)
}

fn tensor_mut<'a>(tensors: &'a mut [(String, RawTensor)], key: &str) -> &'a mut RawTensor {
    &mut tensors
        .iter_mut()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("{key} is in the fixture"))
        .1
}

// --- parity -----------------------------------------------------------------

#[test]
fn tiny_h3_dit_forward_matches_diffusers_golden() {
    let golden = golden();
    let config = H3DitConfig::tiny();

    // Config-drift guard: the fixture was generated at exactly the Rust tiny
    // config.
    let g = &golden.config;
    let expected = H3DitConfig {
        num_attention_heads: g.num_attention_heads,
        attention_head_dim: g.attention_head_dim,
        hidden_size: g.hidden_size,
        num_layers: g.num_layers,
        num_refiner_layers: g.num_refiner_layers,
        ffn_dim: g.ffn_dim,
        in_channels: g.in_channels,
        audio_in_channels: g.audio_in_channels,
        patch_size: g.patch_size,
        text_dim: g.text_dim,
        freq_dim: g.freq_dim,
        time_embed_hidden_dim: g.time_embed_hidden_dim,
        time_embed_dim: g.time_embed_dim,
        rope_freq_dim: g.rope_freq_dim,
        rope_theta: g.rope_theta,
        norm_eps: g.norm_eps,
        qk_norm_eps: g.qk_norm_eps,
        final_norm_eps: g.final_norm_eps,
        adaln: AdaLn::Full,
    };
    assert_eq!(config, expected);
    assert_key_contract(&config, &golden.safetensors_keys);

    let device = cpu_device();
    let model = H3Dit::load(config.clone(), Path::new(FULL), &device).expect("fixture loads");
    assert_eq!(model.config, config, "a file with a timestep MLP is full");

    let (video, audio, text, layout) = inputs(&golden, &device);
    let trace = model.forward_trace(video, audio, text, &layout);

    assert_stage(
        "after_refiner",
        &flatten(trace.after_refiner),
        &golden.after_refiner,
        TOL,
    );
    assert_stage(
        "after_scatter",
        &flatten(trace.after_scatter),
        &golden.after_scatter,
        TOL,
    );
    assert_stage("temb", &flatten(trace.temb), &golden.temb, TOL);
    assert_stage(
        "after_block0",
        &flatten(trace.after_block0),
        &golden.after_block0,
        TOL,
    );
    assert_stage(
        "after_norm_out",
        &flatten(trace.after_norm_out),
        &golden.after_norm_out,
        TOL,
    );
    assert_eq!(trace.video_out.dims(), golden.video_out_shape);
    assert_eq!(trace.audio_out.dims(), golden.audio_out_shape);
    let video_out = flatten(trace.video_out);
    let audio_out = flatten(trace.audio_out);
    assert_stage("video_out", &video_out, &golden.video_out, TOL);
    assert_stage("audio_out", &audio_out, &golden.audio_out, TOL);

    // Tolerance-free backstops.
    for (name, got, want) in [
        ("video", &video_out, &golden.video_out),
        ("audio", &audio_out, &golden.audio_out),
    ] {
        assert_eq!(argmax(got), argmax(want), "{name} argmax");
        let cos = cosine(got, want);
        assert!(cos > 0.99999, "{name} cosine {cos} must exceed 0.99999");
    }
}

#[test]
fn pruned_h3_dit_forward_matches_folded_diffusers_golden() {
    let golden = golden();
    let pruned = pruned_golden();
    let device = cpu_device();

    // The loader reads the AdaLN form off the file, whatever the config says.
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");
    let config = H3DitConfig::tiny_pruned();
    assert_eq!(model.config, config);
    assert_eq!(
        config.adaln,
        AdaLn::Pruned {
            grid: pruned.fold.grid,
            rank: pruned.fold.rank
        }
    );
    assert_key_contract(&config, &pruned.safetensors_keys);

    let (video, audio, text, layout) = inputs(&golden, &device);
    let trace = model.forward_trace(video, audio, text, &layout);

    // The curve coordinates the AdaLN projections consume.
    assert_eq!(
        trace.temb.dims(),
        [golden.timesteps.len(), pruned.fold.rank]
    );
    assert_stage("temb", &flatten(trace.temb), &pruned.temb, TOL);
    assert_stage(
        "after_block0",
        &flatten(trace.after_block0),
        &pruned.after_block0,
        TOL,
    );
    assert_stage(
        "after_norm_out",
        &flatten(trace.after_norm_out),
        &pruned.after_norm_out,
        TOL,
    );
    let video_out = flatten(trace.video_out);
    let audio_out = flatten(trace.audio_out);
    assert_stage("video_out", &video_out, &pruned.video_out, TOL);
    assert_stage("audio_out", &audio_out, &pruned.audio_out, TOL);
    let cos = cosine(&video_out, &pruned.video_out);
    assert!(cos > 0.99999, "video cosine {cos} must exceed 0.99999");
}

#[test]
fn pruned_forward_tracks_the_full_forward_within_the_fold_residual() {
    let golden = golden();
    let fold = pruned_golden().fold;
    let device = cpu_device();
    let full = H3Dit::load(H3DitConfig::tiny(), Path::new(FULL), &device).expect("loads");
    let pruned = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");

    let (full_video, full_audio) = outputs(&full, &golden);
    let (pruned_video, pruned_audio) = outputs(&pruned, &golden);
    let drift =
        max_abs_diff(&full_video, &pruned_video).max(max_abs_diff(&full_audio, &pruned_audio));
    eprintln!(
        "pruned vs full: max|Δ| = {drift:e} (reference measured {:e}, retained energy {})",
        fold.output_max_abs_diff, fold.retained_energy
    );

    // The fold is a truncated SVD on a sampled curve: close, and not equal.
    assert!(
        drift > 0.0,
        "the pruned forward is the full one bit for bit"
    );
    assert!(
        drift <= FOLD_TOL,
        "pruned drifts {drift:e} from full (tol {FOLD_TOL:e})"
    );
    // Rust and the reference measure the same residual.
    assert!(
        (drift - fold.output_max_abs_diff).abs() <= TOL,
        "residual {drift:e} vs the reference's {:e}",
        fold.output_max_abs_diff
    );
    assert!(fold.retained_energy > 0.999_999, "{}", fold.retained_energy);
}

/// The ends of the curve: `t = 1` (clean data) reads the last table row, and a
/// timestep outside `[0, 1]` reads the nearer end.
#[test]
fn pruned_timesteps_at_and_past_the_ends_read_the_end_rows() {
    let golden = golden();
    let device = cpu_device();
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");
    let table = model.adaln_t_table.as_ref().expect("a pruned model").val();
    let [grid, rank] = table.dims();
    let table = flatten(table);
    let (first, last) = (&table[..rank], &table[(grid - 1) * rank..]);
    assert!(max_abs_diff(first, last) > 1e-2, "the ends must differ");

    let (video, audio, text, layout) = inputs(&golden, &device);
    let layout = H3Layout {
        timesteps: vec![0.0, 1.0, -0.5, 1.5],
        ..layout
    };
    let trace = model.forward_trace(video, audio, text, &layout);
    let want = [first, last, first, last].concat();
    let drift = max_abs_diff(&flatten(trace.temb), &want);
    assert!(drift <= 1e-6, "end rows drift {drift:e}");
}

/// A row that no index set names enters the block stack as zeros, as in
/// diffusers, and leaves the named rows alone.
#[test]
fn a_row_no_index_set_names_is_zero_in_the_packed_sequence() {
    let golden = golden();
    let device = cpu_device();
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(FULL), &device).expect("loads");
    let (video, audio, text, layout) = inputs(&golden, &device);
    let mut longer = layout.clone();
    longer.timestep_indices.push(0);
    longer.token_tags.push(H3Modality::Video);
    longer.position_ids.push([0.0; 3]);

    let packed = |layout: &H3Layout| {
        let pre = model.prepare(
            video.clone(),
            Some(audio.clone()),
            text.clone(),
            layout,
            None,
        );
        flatten(pre.x)
    };
    let (named, all) = (packed(&layout), packed(&longer));
    let (rows, extra) = all.split_at(named.len());
    assert_eq!(rows, named, "the named rows");
    assert_eq!(extra, vec![0.0; golden.config.hidden_size], "the extra row");
}

/// A sequence without audio rows runs. The text and video rows enter the block
/// stack as they do beside audio rows, and the audio output has no rows.
#[test]
fn a_sequence_without_audio_rows_runs() {
    let golden = golden();
    let device = cpu_device();
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(FULL), &device).expect("loads");
    let (video, audio, text, layout) = inputs(&golden, &device);

    // The fixture's sequence with its audio rows taken out.
    let kept: Vec<usize> = (0..layout.seq_len())
        .filter(|row| !layout.audio_indices.contains(row))
        .collect();
    let moved = |rows: &[usize]| -> Vec<usize> {
        let at = |row: &usize| kept.iter().position(|k| k == row).expect("a kept row");
        rows.iter().map(at).collect()
    };
    let silent = H3Layout {
        timesteps: layout.timesteps.clone(),
        timestep_indices: kept.iter().map(|&r| layout.timestep_indices[r]).collect(),
        token_tags: kept.iter().map(|&r| layout.token_tags[r]).collect(),
        position_ids: kept.iter().map(|&r| layout.position_ids[r]).collect(),
        video_indices: moved(&layout.video_indices),
        audio_indices: vec![],
        text_indices: moved(&layout.text_indices),
    };
    assert_eq!(
        silent.seq_len() + layout.audio_indices.len(),
        layout.seq_len()
    );
    let [batch, _, audio_width] = audio.dims();
    let no_audio = Tensor::<3>::zeros([batch, 0, audio_width], &device);

    let with = model.forward_trace(video.clone(), audio, text.clone(), &layout);
    let without = model.forward_trace(video, no_audio, text, &silent);

    let hidden = golden.config.hidden_size;
    let packed = flatten(with.after_scatter);
    let expected: Vec<f32> = kept
        .iter()
        .flat_map(|&row| packed[row * hidden..(row + 1) * hidden].to_vec())
        .collect();
    assert_eq!(flatten(without.after_scatter), expected, "the packed rows");

    assert_eq!(without.audio_out.dims(), [batch, 0, audio_width]);
    assert_eq!(without.video_out.dims(), golden.video_out_shape);
    let (quiet, loud) = (flatten(without.video_out), flatten(with.video_out));
    assert!(quiet.iter().all(|v| v.is_finite()), "{quiet:?}");
    // Attention no longer reads the audio rows, so the video output moves.
    assert!(
        max_abs_diff(&quiet, &loud) > 1e-3,
        "the audio rows were read"
    );
}

#[test]
fn rope_frequencies_recompute_to_the_shipped_buffer() {
    let golden = golden();
    let recomputed = H3DitConfig::tiny().rope_inv_freq();
    assert_eq!(recomputed.len(), golden.rope_inv_freq.len());
    for (mine, shipped) in recomputed.iter().zip(&golden.rope_inv_freq) {
        assert!(
            (mine - shipped).abs() <= 1e-6 * shipped.abs(),
            "{mine} vs {shipped}"
        );
    }
}

/// The batch axis replicates: every item is its own sequence under one
/// shared layout.
#[test]
fn batch_items_share_the_layout_and_stay_independent() {
    let golden = golden();
    let device = cpu_device();
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(FULL), &device).expect("loads");
    let (video, audio, text, layout) = inputs(&golden, &device);
    // A second item with different content.
    let other = |t: Tensor<3>| t.clone().flip([1]) * 0.5 + 0.25;
    let (video2, audio2, text2) = (
        other(video.clone()),
        other(audio.clone()),
        other(text.clone()),
    );

    let single = |v: Tensor<3>, a: Tensor<3>, t: Tensor<3>| {
        let (v, a) = model.forward(v, a, t, &layout);
        [flatten(v), flatten(a)].concat()
    };
    let first = single(video.clone(), audio.clone(), text.clone());
    let second = single(video2.clone(), audio2.clone(), text2.clone());
    assert!(
        max_abs_diff(&first, &second) > 1e-3,
        "the items must differ"
    );

    let pair = |a: Tensor<3>, b: Tensor<3>| Tensor::cat(vec![a, b], 0);
    let (v, a) = model.forward(
        pair(video, video2),
        pair(audio, audio2),
        pair(text, text2),
        &layout,
    );
    let item = |t: Tensor<3>, i: usize| flatten(t.narrow(0, i, 1));
    for (i, want) in [first, second].iter().enumerate() {
        let got = [item(v.clone(), i), item(a.clone(), i)].concat();
        assert!(max_abs_diff(&got, want) < 1e-5, "batch item {i}");
    }
}

// --- the loader --------------------------------------------------------------

/// The storage dtype the on-host pruned checkpoint uses for `key`: bf16 norms,
/// text projection and token refiner, f16 folded AdaLN projections, f32
/// elsewhere. The four block Linears are int8 there and stay f32 here.
fn on_host_dtype(key: &str) -> DType {
    if key.contains("adaln_proj.linear.") {
        DType::F16
    } else if key.starts_with("token_refiner.")
        || key.starts_with("condition_proj.")
        || key.ends_with("norm.weight")
        || key.ends_with("norm1.weight")
        || key.ends_with("norm2.weight")
    {
        DType::BF16
    } else {
        DType::F32
    }
}

#[test]
fn float_loader_casts_the_on_host_dtype_mix_to_the_device_precision() {
    let golden = golden();
    let mixed = rewritten(PRUNED, "dtypes", |tensors| {
        for (key, tensor) in tensors.iter_mut() {
            let dtype = on_host_dtype(key);
            let data = TensorData::new(tensor.values(), tensor.shape.clone()).convert_dtype(dtype);
            tensor.bytes = data.as_bytes().to_vec();
            tensor.dtype = match dtype {
                DType::F16 => Dtype::F16,
                DType::BF16 => Dtype::BF16,
                _ => Dtype::F32,
            };
        }
        let count = |d: Dtype| tensors.iter().filter(|(_, t)| t.dtype == d).count();
        assert!(count(Dtype::F16) > 0 && count(Dtype::BF16) > 0 && count(Dtype::F32) > 0);
    });

    let device = cpu_device();
    let model = H3Dit::load(H3DitConfig::tiny(), mixed.path(), &device).expect("mixed file loads");
    // Every parameter came out at the device's precision.
    assert_eq!(
        model.blocks[0].norm1.weight.val().dtype(),
        DType::F32,
        "bf16"
    );
    assert_eq!(
        model.blocks[0].adaln_proj.linear.weight.val().dtype(),
        DType::F32,
        "f16"
    );
    assert_eq!(
        model.token_refiner.blocks[0]
            .attn
            .out_proj
            .as_plain()
            .weight
            .val()
            .dtype(),
        DType::F32
    );

    // Same model up to the storage rounding (bf16 keeps 8 mantissa bits).
    let reference = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");
    let (want, _) = outputs(&reference, &golden);
    let (got, _) = outputs(&model, &golden);
    let drift = max_abs_diff(&got, &want);
    let cos = cosine(&got, &want);
    eprintln!("mixed-dtype file vs f32: max|Δ| = {drift:e}, cos = {cos:.8}");
    assert!(drift > 0.0, "the rounding must be visible");
    assert!(cos > 0.9999, "cosine {cos}");
}

#[test]
fn loader_refuses_missing_foreign_and_inconsistent_tensors() {
    let device = cpu_device();
    let load = |file: &TempFile| H3Dit::load(H3DitConfig::tiny(), file.path(), &device).map(|_| ());

    let missing = rewritten(FULL, "missing", |t| {
        t.retain(|(k, _)| k != "blocks.1.attn.k_norm.weight")
    });
    let err = format!(
        "{:#}",
        load(&missing).expect_err("a parameter has no tensor")
    );
    assert!(err.contains("blocks.1.attn.k_norm.weight"), "{err}");

    let foreign = rewritten(FULL, "foreign", |t| {
        t.push((
            "blocks.0.attn.to_gate_compress.weight".into(),
            RawTensor::f32(vec![2, 2], &[0.0; 4]),
        ))
    });
    let err = format!(
        "{:#}",
        load(&foreign).expect_err("a tensor has no parameter")
    );
    assert!(err.contains("to_gate_compress"), "{err}");

    let misshapen = rewritten(FULL, "shape", |t| {
        *tensor_mut(t, "blocks.1.attn.k_norm.weight") = RawTensor::f32(vec![3], &[1.0; 3]);
    });
    let err = format!("{:#}", load(&misshapen).expect_err("a wrong shape"));
    assert!(err.contains("blocks.1.attn.k_norm.weight"), "{err}");

    // `rope.inv_freq` is recomputed, so a file whose buffer disagrees is not
    // this architecture.
    let rope = rewritten(FULL, "rope", |t| {
        let tensor = tensor_mut(t, "rope.inv_freq");
        let mut values = tensor.values();
        values[1] *= 1.01;
        *tensor = RawTensor::f32(tensor.shape.clone(), &values);
    });
    let err = format!("{:#}", load(&rope).expect_err("a foreign rope buffer"));
    assert!(err.contains("rope.inv_freq"), "{err}");

    // The buffer is optional: the diffusers layout drops it.
    let without = rewritten(FULL, "norope", |t| t.retain(|(k, _)| k != "rope.inv_freq"));
    load(&without).expect("loads without the rope buffer");

    // An integer-weight file is refused before anything is read.
    let int8 = rewritten(FULL, "int8", |t| {
        let tensor = tensor_mut(t, "blocks.0.mlp.fc2.weight");
        let n: usize = tensor.shape.iter().product();
        tensor.dtype = Dtype::I8;
        tensor.bytes = vec![1u8; n];
    });
    let err = format!("{:#}", load(&int8).expect_err("int8 weights"));
    assert!(err.contains("integer-quantized"), "{err}");
    // The advice is about this loader, not the Krea 2 one.
    assert!(err.contains("only bf16, f16 and f32"), "{err}");
    assert!(
        !err.contains("fp8") && !err.contains("compute.quant"),
        "{err}"
    );
}

/// The two fused weights have a row order that the shape cannot show. Both
/// orders the loader must NOT accept change the output far beyond the parity
/// tolerance, so the parity test pins them.
#[test]
fn the_fixture_pins_the_row_order_of_both_fused_weights() {
    let golden = golden();
    let config = H3DitConfig::tiny();
    let (inner, ffn) = (config.inner_dim(), config.ffn_dim);
    let device = cpu_device();
    let reference = H3Dit::load(config.clone(), Path::new(FULL), &device).expect("loads");
    let (want, _) = outputs(&reference, &golden);

    // fc1 as diffusers stores it: [value; gate].
    let swapped_fc1 = rewritten(FULL, "fc1", |t| {
        let tensor = tensor_mut(t, "blocks.0.mlp.fc1.weight");
        let values = [tensor.rows(ffn..2 * ffn), tensor.rows(0..ffn)].concat();
        *tensor = RawTensor::f32(tensor.shape.clone(), &values);
    });
    // qkv_proj with the q and k row blocks exchanged.
    let swapped_qk = rewritten(FULL, "qk", |t| {
        let tensor = tensor_mut(t, "blocks.0.attn.qkv_proj.weight");
        let values = [
            tensor.rows(inner..2 * inner),
            tensor.rows(0..inner),
            tensor.rows(2 * inner..3 * inner),
        ]
        .concat();
        *tensor = RawTensor::f32(tensor.shape.clone(), &values);
    });
    for (name, file) in [("fc1 halves", swapped_fc1), ("q/k blocks", swapped_qk)] {
        let model = H3Dit::load(config.clone(), file.path(), &device).expect("same shapes");
        let (got, _) = outputs(&model, &golden);
        let drift = max_abs_diff(&got, &want);
        eprintln!("swapped {name}: max|Δ| = {drift:e}");
        assert!(drift > 100.0 * TOL, "swapped {name} moves only {drift:e}");
    }
}

// --- LoRA attach --------------------------------------------------------------

#[test]
fn lora_attach_on_every_site_is_a_noop_at_zero_init_and_trains() {
    use burn::nn::loss::{MseLoss, Reduction};
    use burn::optim::{AdamConfig, GradientsParams};

    let golden = golden();
    let device = cpu_device().autodiff();
    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(FULL), &cpu_device())
        .expect("loads")
        .no_grad();
    let (video, audio, text, layout) = inputs(&golden, &device);

    let sites = model.injectable_sites();
    assert_eq!(sites.len(), golden.config.num_layers * 4);
    let mut set = LoraAdapters {
        deltas: sites
            .iter()
            .map(|s| LoraDelta::new(s.d_in, s.d_out, 4, 8.0, 0.0, &device))
            .collect(),
        targets: sites.iter().map(|s| s.path.clone()).collect(),
    };

    let (plain_video, plain_audio) = outputs(&model, &golden);
    let (v, a) = model.forward_with_adapters(video, audio, text, &layout, &set);
    assert_eq!(
        max_abs_diff(&flatten(v.clone()), &plain_video),
        0.0,
        "zero-init B"
    );
    assert_eq!(max_abs_diff(&flatten(a.clone()), &plain_audio), 0.0);

    // One step: every delta is in the graph and the frozen base is not.
    let loss = MseLoss::new().forward(v.clone(), v.zeros_like(), Reduction::Mean)
        + MseLoss::new().forward(a.clone(), a.zeros_like(), Reduction::Mean);
    let grads = loss.backward();
    for (delta, target) in set.deltas.iter().zip(&set.targets) {
        for (factor, weight) in [("A", &delta.lora_a.weight), ("B", &delta.lora_b.weight)] {
            assert!(
                weight.val().grad(&grads).is_some(),
                "LoRA `{factor}` at {target} must receive a gradient"
            );
        }
    }
    let block = &model.blocks[0];
    for base in [
        &block.attn.qkv_proj,
        &block.attn.out_proj,
        &block.mlp.fc1,
        &block.mlp.fc2,
    ] {
        assert!(base.as_plain().weight.val().grad(&grads).is_none());
    }

    let mut optim = AdamConfig::new().init();
    let grad_params = GradientsParams::from_grads(grads, &set);
    set = optim.step(1e-3, set, grad_params);
    for (delta, target) in set.deltas.iter().zip(&set.targets) {
        let moved: f32 = delta.lora_b.weight.val().abs().sum().into_scalar();
        assert!(moved > 0.0, "LoRA `B` at {target} must have moved off zero");
    }
}

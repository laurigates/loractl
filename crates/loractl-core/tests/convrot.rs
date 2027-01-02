//! ComfyUI int8 ConvRot checkpoints (#204) load as dequantized f32.
//!
//! The fixtures come from `just convrot-reference`, which quantizes with
//! comfy-kitchen itself: `fixtures/convrot_golden.json` holds what its own
//! dequantize returns for `tiny-convrot/cases.safetensors`, and the
//! tiny-convrot denoiser and text encoder are the tiny-krea2 ones with their
//! projections stored as ConvRot layers.

use burn::tensor::DType;
use burn_store::ModuleSnapshot;
use burn_store::bridge::to_data;
use burn_store::burn_pack::Tensor as PackTensor;
use loractl_core::config::{
    DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OutputConfig, TargetSpec, TaskKind,
};
use loractl_core::cpu_device;
use loractl_core::diffusion_trainer::{load_fp8_encoder, load_fp8_module, load_quant_module};
use loractl_core::fp8::{is_fp8_checkpoint, load_fp8_snapshots, needs_snapshot_loader};
use loractl_core::mmdit::{Mmdit, MmditConfig};
use loractl_core::qwen3vl::{Qwen3VlConfig, Qwen3VlEncoder};
use loractl_core::{DiffusionTrainer, PhaseName, Quant, TrainConfig, TrainEvent, Trainer};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const GOLDEN: &str = include_str!("fixtures/convrot_golden.json");
const CASES: &str = "tests/fixtures/tiny-convrot/cases.safetensors";
const DENOISER: &str = "tests/fixtures/tiny-convrot/denoiser.safetensors";
const ENCODER: &str = "tests/fixtures/tiny-convrot/text_encoder.safetensors";
const BUNDLE: &str = "tests/fixtures/tiny-krea2";

#[derive(Deserialize)]
struct Golden {
    cases: Vec<Case>,
    denoiser: Twin,
    text_encoder: Twin,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    shape: Vec<usize>,
    group_size: usize,
    /// The float weight comfy-kitchen quantized.
    weight: Vec<f32>,
    /// comfy-kitchen's dequantize of the stored tensors.
    dequantized: Vec<f32>,
}

#[derive(Deserialize)]
struct Twin {
    group_size: usize,
    layers: usize,
}

fn golden() -> Golden {
    serde_json::from_str(GOLDEN).expect("parse the ConvRot golden")
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

struct TempDir(PathBuf);

static SEQ: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "loractl-convrot-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn read(path: impl AsRef<Path>) -> Tensors {
    let bytes = std::fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    st.iter()
        .map(|(k, v)| {
            (
                k.to_string(),
                (v.dtype(), v.shape().to_vec(), v.data().to_vec()),
            )
        })
        .collect()
}

fn write(dir: &TempDir, name: &str, tensors: &Tensors) -> PathBuf {
    let path = dir.0.join(name);
    let views: Vec<(&str, TensorView)> = tensors
        .iter()
        .map(|(k, (d, s, b))| (k.as_str(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &path).unwrap();
    path
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn find<'a>(snaps: &'a [PackTensor], name: &str) -> &'a PackTensor {
    snaps
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no snapshot '{name}'"))
}

fn values(snaps: &[PackTensor], name: &str) -> Vec<f32> {
    to_data(find(snaps, name))
        .expect("snapshot materializes")
        .convert_dtype(DType::F32)
        .try_into_vec::<f32>()
        .expect("f32 data")
}

/// The `comfy_quant` marker of a ConvRot layer, as ComfyUI writes it.
fn marker(group_size: usize) -> (Dtype, Vec<usize>, Vec<u8>) {
    let json = format!(
        r#"{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {group_size}}}"#
    );
    (Dtype::U8, vec![json.len()], json.into_bytes())
}

/// How far the dequantized row may be from the float weight it was quantized
/// from. Rounding moves each rotated element by at most `scale / 2`; the
/// rotation is orthogonal, so a group's error keeps its length, at most
/// `scale / 2 · √group`, and no element of it is larger than that. The factor
/// covers the float arithmetic on both sides.
fn quantization_bound(scale: f32, group: usize) -> f32 {
    scale * 0.5 * (group as f32).sqrt() * (1.0 + 1e-4)
}

/// How far two correct dequantizations of one row may differ. comfy-kitchen
/// sums `group` f32 products, each at most `127 · scale / √group` in size, so
/// every partial sum is at most `127 · scale · √group` and each of its `group`
/// additions rounds by at most half an epsilon of that.
fn float_tolerance(scale: f32, group: usize) -> f32 {
    let group = group as f32;
    group * (f32::EPSILON / 2.0) * 127.0 * scale * group.sqrt()
}

/// Every element of `got` is within its row's `bound` of `want`. Returns the
/// largest difference.
fn assert_rows_within(
    what: &str,
    got: &[f32],
    want: &[f32],
    d_in: usize,
    bound: impl Fn(usize) -> f32,
) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}");
    let mut worst = 0f32;
    for (row, (got, want)) in got.chunks(d_in).zip(want.chunks(d_in)).enumerate() {
        let bound = bound(row);
        for (col, (g, w)) in got.iter().zip(want).enumerate() {
            let diff = (g - w).abs();
            assert!(
                diff <= bound,
                "{what} [{row}, {col}]: {g} vs {w}, |Δ| {diff:e} > {bound:e}"
            );
            worst = worst.max(diff);
        }
    }
    worst
}

#[test]
fn the_dequant_matches_comfy_kitchen() {
    let golden = golden();
    let file = read(CASES);
    let snaps = load_fp8_snapshots(Path::new(CASES)).expect("the cases load");
    let names: Vec<&str> = snaps.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        snaps.len(),
        golden.cases.len(),
        "only the weights are emitted, not their scales and markers: {names:?}"
    );
    for case in &golden.cases {
        let name = format!("{}.weight", case.name);
        let snap = find(&snaps, &name);
        assert_eq!(snap.dtype, DType::F32, "{name}");
        assert_eq!(
            snap.shape.iter().copied().collect::<Vec<_>>(),
            case.shape,
            "{name}"
        );
        let scale = f32s(&file[&format!("{name}_scale")].2);
        let got = values(&snaps, &name);
        let worst = assert_rows_within(&name, &got, &case.dequantized, case.shape[1], |row| {
            float_tolerance(scale[row], case.group_size)
        });
        // Shown by `cargo test -p loractl-core --test convrot -- --nocapture comfy_kitchen`.
        println!("{name}: max |Δ| from comfy-kitchen {worst:e}");
        assert_rows_within(&name, &got, &case.weight, case.shape[1], |row| {
            quantization_bound(scale[row], case.group_size)
        });
    }
}

/// comfy-kitchen quantizes an all-zero row to zeros under its smallest scale.
#[test]
fn an_all_zero_row_dequantizes_to_zero() {
    let golden = golden();
    let case = &golden.cases[0];
    let d_in = case.shape[1];
    let zero_row = case
        .weight
        .chunks(d_in)
        .position(|row| row.iter().all(|v| *v == 0.0))
        .expect("the first case has an all-zero row");
    let snaps = load_fp8_snapshots(Path::new(CASES)).unwrap();
    let got = values(&snaps, &format!("{}.weight", case.name));
    assert!(
        got.chunks(d_in)
            .nth(zero_row)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );
}

/// The 4×4 matrix comfy-kitchen builds its rotation from.
const H4: [[f64; 4]; 4] = [
    [1.0, 1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, 1.0],
];

/// Entry `[i, j]` of the normalized `size`-wide rotation: the Kronecker power
/// of [`H4`], so the product of one `H4` entry per base-4 digit of `i` and `j`.
fn hadamard_entry(mut i: usize, mut j: usize, size: usize) -> f64 {
    let mut value = 1.0 / (size as f64).sqrt();
    let mut span = size;
    while span > 1 {
        value *= H4[i % 4][j % 4];
        i /= 4;
        j /= 4;
        span /= 4;
    }
    value
}

/// The dequantization written out from its definition, one matrix product per
/// group: `(codes · scale) · Hᵀ`.
fn dequantize_by_definition(codes: &[i8], scale: &[f32], d_in: usize, group: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(codes.len());
    for (row, codes) in codes.chunks(d_in).enumerate() {
        for codes in codes.chunks(group) {
            for j in 0..group {
                let sum: f64 = codes
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| {
                        f64::from(c) * f64::from(scale[row]) * hadamard_entry(j, k, group)
                    })
                    .sum();
                out.push(sum as f32);
            }
        }
    }
    out
}

/// Weights large enough to be split across threads, at every group size up to
/// the real files' 256, equal the matrix product on any pool size.
#[test]
fn the_fast_rotation_equals_the_matrix_product_on_any_thread_count() {
    let dir = TempDir::new();
    let mut tensors = Tensors::new();
    let mut expected = Vec::new();
    for (site, d_out, d_in, group) in [
        ("a", 300usize, 64usize, 4usize),
        ("b", 129, 256, 16),
        ("c", 41, 1024, 64),
        ("d", 67, 1280, 256),
    ] {
        // Every code value, in an order that differs from row to row.
        let codes: Vec<i8> = (0..d_out * d_in)
            .map(|i| ((i * 37 + i / d_in * 11) % 256) as u8 as i8)
            .collect();
        let scale: Vec<f32> = (0..d_out).map(|row| 0.001 + row as f32 * 0.0007).collect();
        expected.push((
            site,
            d_in,
            group,
            scale.clone(),
            dequantize_by_definition(&codes, &scale, d_in, group),
        ));
        tensors.insert(
            format!("{site}.weight"),
            (
                Dtype::I8,
                vec![d_out, d_in],
                codes.iter().map(|&c| c as u8).collect(),
            ),
        );
        tensors.insert(
            format!("{site}.weight_scale"),
            (
                Dtype::F32,
                vec![d_out, 1],
                scale.iter().flat_map(|s| s.to_le_bytes()).collect(),
            ),
        );
        tensors.insert(format!("{site}.comfy_quant"), marker(group));
    }
    let path = write(&dir, "wide.safetensors", &tensors);

    let mut per_pool = Vec::new();
    for threads in [1, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let snaps = load_fp8_snapshots(&path).expect("loads");
        let got: Vec<Vec<f32>> = pool.install(|| {
            expected
                .iter()
                .map(|(site, ..)| values(&snaps, &format!("{site}.weight")))
                .collect()
        });
        for ((site, d_in, group, scale, want), got) in expected.iter().zip(&got) {
            assert_rows_within(site, got, want, *d_in, |row| {
                float_tolerance(scale[row], *group)
            });
        }
        per_pool.push(got);
    }
    assert_eq!(per_pool[0], per_pool[1], "1 thread vs 3");
    assert_eq!(per_pool[0], per_pool[2], "1 thread vs 8");
}

/// A weight with no columns has nothing to rotate.
#[test]
fn a_zero_width_convrot_weight_is_empty() {
    let dir = TempDir::new();
    let tensors = Tensors::from([
        ("w.weight".to_string(), (Dtype::I8, vec![3, 0], vec![])),
        (
            "w.weight_scale".to_string(),
            (Dtype::F32, vec![3, 1], 0.5f32.to_le_bytes().repeat(3)),
        ),
        ("w.comfy_quant".to_string(), marker(256)),
    ]);
    let snaps = load_fp8_snapshots(&write(&dir, "empty.safetensors", &tensors)).expect("loads");
    assert!(values(&snaps, "w.weight").is_empty());
}

/// The float tensors of a module, by name.
fn params<M: ModuleSnapshot>(module: &M) -> BTreeMap<String, Vec<f32>> {
    module
        .collect(None, None, true)
        .iter()
        .map(|t| {
            let data = to_data(t)
                .expect("materializes")
                .convert_dtype(DType::F32)
                .try_into_vec::<f32>()
                .expect("float parameter");
            (t.name.clone(), data)
        })
        .collect()
}

/// The largest [`quantization_bound`] over the ConvRot layers of a file, with
/// the number of layers.
fn file_bound(path: &str, group: usize) -> (f32, usize) {
    let file = read(path);
    let scales: Vec<f32> = file
        .iter()
        .filter(|(name, _)| name.ends_with(".weight_scale"))
        .map(|(_, (_, _, bytes))| f32s(bytes).into_iter().fold(0f32, f32::max))
        .collect();
    let largest = scales.iter().copied().fold(0f32, f32::max);
    (quantization_bound(largest, group), scales.len())
}

/// Every ConvRot layer of `path`, dequantized, is within its row's bound of
/// the float tensor `original` holds under `rename(name)`; every other tensor
/// is the same bytes.
fn assert_file_within_bound(
    path: &str,
    original: &Tensors,
    group: usize,
    layers: usize,
    rename: impl Fn(&str) -> String,
) {
    let file = read(path);
    let snaps = load_fp8_snapshots(Path::new(path)).expect("loads");
    let mut quantized = 0;
    for snap in &snaps {
        let (dtype, shape, bytes) = &file[&snap.name];
        let (_, original_shape, original_bytes) = &original[&rename(&snap.name)];
        assert_eq!(shape, original_shape, "{}", snap.name);
        if *dtype != Dtype::I8 {
            assert_eq!(bytes, original_bytes, "{}", snap.name);
            continue;
        }
        quantized += 1;
        let scale = f32s(&file[&format!("{}_scale", snap.name)].2);
        assert_rows_within(
            &snap.name,
            &values(&snaps, &snap.name),
            &f32s(original_bytes),
            shape[1],
            |row| quantization_bound(scale[row], group),
        );
    }
    assert_eq!(quantized, layers, "{path}");
    assert_eq!(snaps.len(), original.len(), "{path}");
}

#[test]
fn the_convrot_denoiser_and_encoder_hold_the_float_weights_within_the_bound() {
    let golden = golden();
    assert_file_within_bound(
        DENOISER,
        &read(format!("{BUNDLE}/raw.safetensors")),
        golden.denoiser.group_size,
        golden.denoiser.layers,
        str::to_string,
    );
    assert_file_within_bound(
        ENCODER,
        &read(format!("{BUNDLE}/text_encoder/model.safetensors")),
        golden.text_encoder.group_size,
        golden.text_encoder.layers,
        |name| name.replacen("model.", "language_model.", 1),
    );
}

/// Loaded into the model, the ConvRot denoiser differs from the float one in
/// exactly its quantized weights, and there by no more than the bound.
#[test]
fn a_convrot_denoiser_loads_as_the_float_one_within_the_bound() {
    let golden = golden();
    let device = cpu_device();
    let load = |path: &str| {
        load_fp8_module(
            Mmdit::init(MmditConfig::tiny_krea2(), &device),
            Path::new(path),
            &Mmdit::key_remap(),
            "MMDiT",
            &device,
        )
        .unwrap_or_else(|e| panic!("{path} loads: {e:#}"))
    };
    let convrot = params(&load(DENOISER));
    let float = params(&load(&format!("{BUNDLE}/raw.safetensors")));
    let (bound, layers) = file_bound(DENOISER, golden.denoiser.group_size);
    assert_eq!(layers, golden.denoiser.layers);

    assert_eq!(
        convrot.keys().collect::<Vec<_>>(),
        float.keys().collect::<Vec<_>>()
    );
    let mut differing = 0;
    for (name, got) in &convrot {
        let want = &float[name];
        if got == want {
            continue;
        }
        differing += 1;
        assert_rows_within(name, got, want, got.len(), |_| bound);
    }
    assert_eq!(differing, layers, "only the quantized weights differ");
}

#[test]
fn a_convrot_text_encoder_loads_as_the_float_one_within_the_bound() {
    let golden = golden();
    let dir = TempDir::new();
    let device = cpu_device();
    let load = |path: &Path| {
        load_fp8_encoder(
            Qwen3VlEncoder::init(Qwen3VlConfig::tiny(), &device),
            path,
            "text encoder",
            &device,
        )
        .unwrap_or_else(|e| panic!("{} loads: {e:#}", path.display()))
    };
    let convrot = params(&load(Path::new(ENCODER)));
    // The float encoder under the same ComfyUI names.
    let float: Tensors = read(format!("{BUNDLE}/text_encoder/model.safetensors"))
        .into_iter()
        .map(|(k, v)| (k.replacen("language_model.", "model.", 1), v))
        .collect();
    let float = params(&load(&write(&dir, "float.safetensors", &float)));
    let (bound, layers) = file_bound(ENCODER, golden.text_encoder.group_size);
    assert_eq!(layers, golden.text_encoder.layers);

    let mut differing = 0;
    for (name, got) in &convrot {
        let want = &float[name];
        if got == want {
            continue;
        }
        differing += 1;
        assert_rows_within(name, got, want, got.len(), |_| bound);
    }
    // The file quantizes every projection; the encoder holds those of the
    // layers up to its last selected one.
    let projections = convrot
        .keys()
        .filter(|name| name.ends_with("_proj.weight"))
        .count();
    assert!(projections > 0 && projections <= layers, "{projections}");
    assert_eq!(differing, projections, "only the quantized weights differ");
}

/// The header probe the trainer picks its loader by.
#[test]
fn a_convrot_file_needs_the_snapshot_loader() {
    for path in [DENOISER, ENCODER, CASES] {
        assert!(needs_snapshot_loader(Path::new(path)).unwrap(), "{path}");
        assert!(!is_fp8_checkpoint(Path::new(path)).unwrap(), "{path}");
    }
    let fp8 = format!("{BUNDLE}/turbo_fp8.safetensors");
    assert!(needs_snapshot_loader(Path::new(&fp8)).unwrap());
    let float = format!("{BUNDLE}/raw.safetensors");
    assert!(!needs_snapshot_loader(Path::new(&float)).unwrap());
}

/// The quantize-on-load path reads a ConvRot denoiser one weight at a time,
/// like a float one, and quantizes the same sites.
#[test]
fn the_quantized_loader_reads_a_convrot_denoiser() {
    let device = cpu_device();
    let value = loractl_core::quant::quant_value(Quant::Int8).unwrap();
    let load = |path: &str| {
        let mut events = Vec::new();
        let init = Mmdit::init(MmditConfig::tiny_krea2(), &device)
            .into_quantized_chunked(value, 0, &device);
        load_quant_module(
            init,
            Path::new(path),
            &Mmdit::key_remap(),
            "MMDiT",
            value,
            0,
            None,
            &device,
            &mut |e| events.push(e),
        )
        .unwrap_or_else(|e| panic!("{path} loads: {e:#}"));
        events
            .into_iter()
            .filter_map(|e| match e {
                TrainEvent::Warning { message } => Some(message),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let convrot = load(DENOISER);
    assert!(
        convrot.iter().any(|m| m.contains("int8-quantized")),
        "{convrot:?}"
    );
    assert_eq!(convrot, load(&format!("{BUNDLE}/raw.safetensors")));
}

/// A one-step run on the tiny bundle with a one-image dataset.
fn config(dir: &TempDir) -> TrainConfig {
    let dataset = dir.0.join("dataset");
    std::fs::create_dir_all(&dataset).unwrap();
    image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 9]))
        .save(dataset.join("a.png"))
        .unwrap();
    TrainConfig {
        steps: 1,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: std::fs::canonicalize(BUNDLE)
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            variant: ModelVariant::TinyKrea2,
            ..ModelConfig::default()
        },
        lora: LoraConfig {
            rank: 2,
            targets: vec![TargetSpec {
                pattern: r"blocks\.".into(),
                rank: None,
                alpha: None,
            }],
            ..LoraConfig::default()
        },
        dataset: DatasetConfig {
            path: dataset,
            resolution: 32,
            ..DatasetConfig::default()
        },
        output: OutputConfig {
            dir: dir.0.join("out"),
            ..OutputConfig::default()
        },
        ..TrainConfig::default()
    }
}

/// A run trains on a ConvRot denoiser and text encoder, full precision and
/// quantized on load.
#[test]
fn a_run_trains_on_a_convrot_denoiser_and_text_encoder() {
    for quant in [Quant::None, Quant::Int8, Quant::Int4] {
        let dir = TempDir::new();
        let mut cfg = config(&dir);
        cfg.model.denoiser = Some(std::fs::canonicalize(DENOISER).unwrap());
        cfg.model.text_encoder = Some(std::fs::canonicalize(ENCODER).unwrap());
        cfg.compute.quant = quant;
        let mut losses = Vec::new();
        let mut injected = false;
        DiffusionTrainer
            .train(&cfg, &mut |e| match e {
                TrainEvent::Step { loss, .. } => losses.push(loss),
                TrainEvent::Phase {
                    name: PhaseName::Inject,
                    ..
                } => injected = true,
                _ => {}
            })
            .unwrap_or_else(|e| panic!("{quant:?}: {e:#}"));
        assert!(injected, "{quant:?}");
        assert_eq!(losses.len(), 1, "{quant:?}");
        assert!(
            losses[0].is_finite() && losses[0] > 0.0,
            "{quant:?}: {losses:?}"
        );
    }
}

/// The cases file with one tensor of its 256-wide layer changed.
fn broken_case(dir: &TempDir, edit: impl FnOnce(&mut Tensors)) -> PathBuf {
    let mut tensors = read(CASES);
    edit(&mut tensors);
    write(dir, "broken.safetensors", &tensors)
}

/// A layer marked ConvRot that comfy-kitchen could not have written is an
/// error naming its weight, not a guess at what was meant.
#[test]
fn a_convrot_layer_that_cannot_be_dequantized_is_refused_by_name() {
    let site = "g256_wide";
    let weight = format!("{site}.weight");
    let scale = format!("{site}.weight_scale");
    let quant = format!("{site}.comfy_quant");
    let with_marker = |json: &str| (Dtype::U8, vec![json.len()], json.as_bytes().to_vec());
    type Edit<'a> = Box<dyn FnOnce(&mut Tensors) + 'a>;
    let cases: Vec<(&str, Edit, &str)> = vec![
        (
            "a width that is not a multiple of the group size",
            Box::new(|t| {
                let (_, shape, bytes) = t.get_mut(&weight).unwrap();
                *shape = vec![3, 760];
                bytes.truncate(3 * 760);
            }),
            "multiple",
        ),
        (
            "a group size that is not a power of 4",
            Box::new(|t| {
                t.insert(
                    quant.clone(),
                    with_marker(
                        r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 128}"#,
                    ),
                );
            }),
            "power of 4",
        ),
        (
            "a group size that is not a number",
            Box::new(|t| {
                t.insert(
                    quant.clone(),
                    with_marker(
                        r#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": null}"#,
                    ),
                );
            }),
            "power of 4",
        ),
        (
            "no scale",
            Box::new(|t| {
                t.remove(&scale);
            }),
            "weight_scale",
        ),
        (
            "a scale without the trailing axis",
            Box::new(|t| t.get_mut(&scale).unwrap().1 = vec![3]),
            "[3, 1]",
        ),
        (
            "a scalar scale",
            Box::new(|t| {
                let entry = t.get_mut(&scale).unwrap();
                entry.1 = vec![];
                entry.2.truncate(4);
            }),
            "[3, 1]",
        ),
        (
            "a half-precision scale",
            Box::new(|t| {
                let entry = t.get_mut(&scale).unwrap();
                entry.0 = Dtype::F16;
                entry.2.truncate(6);
            }),
            "F32",
        ),
        (
            "a weight that is not a matrix",
            Box::new(|t| t.get_mut(&weight).unwrap().1 = vec![3, 3, 256]),
            "[3, 3, 256]",
        ),
    ];
    for (what, edit, expected) in cases {
        let dir = TempDir::new();
        let path = broken_case(&dir, edit);
        let err = match load_fp8_snapshots(&path) {
            Ok(_) => panic!("{what} must be refused"),
            Err(err) => format!("{err:#}"),
        };
        for part in ["broken.safetensors", weight.as_str(), expected] {
            assert!(err.contains(part), "{what}: no {part:?} in: {err}");
        }
        let probed = needs_snapshot_loader(&path).expect_err(what);
        assert!(
            format!("{probed:#}").contains(&weight),
            "{what}: {probed:#}"
        );
    }
}

/// A marker without a group size means ComfyUI's default of 256, and the
/// flags may sit under `params`.
#[test]
fn the_marker_defaults_and_nesting_follow_comfyui() {
    let golden = golden();
    let case = golden.cases.iter().find(|c| c.name == "g256_wide").unwrap();
    let want = values(
        &load_fp8_snapshots(Path::new(CASES)).unwrap(),
        "g256_wide.weight",
    );
    assert_eq!(case.group_size, 256);
    for json in [
        r#"{"format": "int8_tensorwise", "convrot": true}"#,
        r#"{"format": "int8_tensorwise", "params": {"convrot": true}}"#,
        r#"{"format": "int8_tensorwise", "params": {"convrot": true, "convrot_groupsize": 256}}"#,
    ] {
        let dir = TempDir::new();
        let path = broken_case(&dir, |t| {
            t.insert(
                "g256_wide.comfy_quant".into(),
                (Dtype::U8, vec![json.len()], json.as_bytes().to_vec()),
            );
        });
        let snaps = load_fp8_snapshots(&path).unwrap_or_else(|e| panic!("{json}: {e:#}"));
        assert_eq!(values(&snaps, "g256_wide.weight"), want, "{json}");
    }
}

/// The largest ConvRot tensor of the MiniMax H3 denoiser, `[28672, 5376]` at
/// group size 256, dequantized once per pool size. Prints the wall time:
/// `cargo test --release -p loractl-core --test convrot -- --ignored --nocapture largest`.
#[test]
#[ignore = "timing; writes and maps a 154 MB file"]
fn dequantizing_the_largest_h3_tensor_is_timed() {
    let (d_out, d_in, group) = (28672usize, 5376usize, 256usize);
    let dir = TempDir::new();
    let codes: Vec<u8> = (0..d_out * d_in)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    let tensors = Tensors::from([
        (
            "w.weight".to_string(),
            (Dtype::I8, vec![d_out, d_in], codes),
        ),
        (
            "w.weight_scale".to_string(),
            (
                Dtype::F32,
                vec![d_out, 1],
                0.001f32.to_le_bytes().repeat(d_out),
            ),
        ),
        ("w.comfy_quant".to_string(), marker(group)),
    ]);
    let path = write(&dir, "largest.safetensors", &tensors);
    drop(tensors);
    let snaps = load_fp8_snapshots(&path).unwrap();
    for threads in [1, rayon::current_num_threads()] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let runs: Vec<f64> = (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                let data = pool.install(|| to_data(find(&snaps, "w.weight")).unwrap());
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(data.num_elements(), d_out * d_in);
                elapsed
            })
            .collect();
        println!("dequantize [{d_out}, {d_in}] group {group}, {threads} thread(s): {runs:.3?} s");
    }
}

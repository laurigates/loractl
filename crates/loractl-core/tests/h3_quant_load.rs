//! Loading the MiniMax H3 denoiser the way a training run needs it (#204):
//! streamed one tensor at a time from a float or an int8 ConvRot checkpoint in
//! the original layout, into a float or an int8/int4 quantized [`H3Dit`].
//!
//! `fixtures/tiny-h3-dit-convrot/` (`just h3-dit-reference`) is the tiny pruned
//! denoiser stored as the ComfyUI `*_pruned_int8_convrot` file stores the real
//! one: the four token-path Linears of each block as int8 ConvRot layers
//! written by comfy-kitchen, the token refiner, norms and `condition_proj` in
//! bf16, the folded AdaLN projections in f16, the rest in f32.
//!
//! One counting allocator serves the streaming test, so every test here holds
//! [`serial`] for its whole run.

mod common;

use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_store::ModuleSnapshot;
use burn_store::bridge::to_data;
use common::{cosine, max_abs_diff};
use loractl_core::cpu_device;
use loractl_core::h3_dit::{H3Checkpoint, H3Dit, H3DitConfig, H3Layout, H3Modality, H3QuantLoad};
use loractl_core::mmdit::BaseLinear;
use loractl_core::{PhaseName, TrainEvent};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

const CONVROT: &str = "tests/fixtures/tiny-h3-dit-convrot/model.safetensors";
const PRUNED: &str = "tests/fixtures/tiny-h3-dit-pruned/model.safetensors";
const FULL: &str = "tests/fixtures/tiny-h3-dit/model.safetensors";
const KREA2: &str = "tests/fixtures/tiny-krea2/raw.safetensors";
const FACTS: &str = include_str!("fixtures/tiny-h3-dit-convrot/golden.json");
const GOLDEN: &str = include_str!("fixtures/h3_dit_tiny_golden.json");

/// The crate's quantized-forward tolerances (`tests/h3_dit_sites.rs`,
/// `tests/quant_mmdit.rs`): the largest output difference over the output
/// peak, and the cosine.
const REL_TOL_INT8: f32 = 5.0e-2;
const REL_TOL_INT4: f32 = 5.0e-1;
const COS_MIN_INT8: f64 = 0.999;

/// The four Linears of a block that the repack stores as ConvRot layers.
const SITES: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

// --- the counting allocator ---------------------------------------------------

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
static SERIAL: Mutex<()> = Mutex::new(());

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let bytes = layout.size() as isize;
        let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        PEAK.fetch_max(now, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// What `work` returns, how far the heap rose above its start while it ran,
/// and how much of that is still live with the result held.
fn measured<T>(work: impl FnOnce() -> T) -> (T, isize, isize) {
    let start = LIVE.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let out = work();
    let peak = PEAK.load(Ordering::Relaxed) - start;
    let retained = LIVE.load(Ordering::Relaxed) - start;
    (out, peak, retained)
}

// --- safetensors rewriting ----------------------------------------------------

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

struct TempDir(PathBuf);

static SEQ: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "loractl-h3-quant-load-{}-{}",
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

/// A copy of `source` with `edit` applied to its tensors.
fn rewritten(dir: &TempDir, source: &str, edit: impl FnOnce(&mut Tensors)) -> PathBuf {
    let mut tensors = read(source);
    edit(&mut tensors);
    write(dir, "edited.safetensors", &tensors)
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn f32_tensor(shape: &[usize], values: &[f32]) -> (Dtype, Vec<usize>, Vec<u8>) {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    (Dtype::F32, shape.to_vec(), bytes)
}

/// The `comfy_quant` marker of a ConvRot layer, as ComfyUI writes it.
fn marker(group_size: usize) -> (Dtype, Vec<usize>, Vec<u8>) {
    let json = format!(
        r#"{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {group_size}}}"#
    );
    (Dtype::U8, vec![json.len()], json.into_bytes())
}

// --- loading ------------------------------------------------------------------

fn events_of(events: &[TrainEvent]) -> (Vec<(u64, u64)>, Vec<&str>) {
    let mut quantize = Vec::new();
    let mut warnings = Vec::new();
    for event in events {
        match event {
            TrainEvent::Phase {
                name: PhaseName::Quantize,
                counters: Some(counters),
                ..
            } => quantize.push((counters.done, counters.total)),
            TrainEvent::Warning { message } => warnings.push(message.as_str()),
            _ => {}
        }
    }
    (quantize, warnings)
}

fn load_quantized(
    config: H3DitConfig,
    path: impl AsRef<Path>,
    options: H3QuantLoad,
) -> anyhow::Result<(H3Dit, Vec<TrainEvent>)> {
    let mut events = Vec::new();
    let model = H3Dit::load_quantized(config, path.as_ref(), &options, &cpu_device(), &mut |e| {
        events.push(e)
    })?;
    Ok((model, events))
}

fn options(value: QuantValue, chunk_bytes: u64) -> H3QuantLoad {
    H3QuantLoad {
        chunk_bytes,
        ..H3QuantLoad::new(value)
    }
}

fn error_of<T>(result: anyhow::Result<T>, what: &str) -> String {
    match result {
        Ok(_) => panic!("{what} must be refused"),
        Err(err) => format!("{err:#}"),
    }
}

/// Every tensor `model` holds, by module path: its dtype, shape and bytes. A
/// quantized weight is one entry per row chunk, `<site>.weight.<i>`.
fn tensors_of(model: &H3Dit) -> BTreeMap<String, (String, Vec<usize>, Vec<u8>)> {
    model
        .collect(None, None, true)
        .iter()
        .map(|t| {
            let data = to_data(t).unwrap_or_else(|e| panic!("{}: {e:?}", t.name));
            let shape = data.shape().iter().copied().collect();
            let entry = (
                format!("{:?}", data.dtype()),
                shape,
                data.as_bytes().to_vec(),
            );
            (t.name.clone(), entry)
        })
        .collect()
}

/// The float tensors of a model as f32, by module path.
fn floats_of(model: &H3Dit) -> BTreeMap<String, Vec<f32>> {
    model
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

fn quantized_sites(model: &mut H3Dit) -> Vec<(String, usize)> {
    model
        .all_base_linears_mut()
        .into_iter()
        .filter_map(|(site, base)| match base {
            BaseLinear::Quant(q) => Some((site, q.weight.len())),
            BaseLinear::Plain(_) => None,
        })
        .collect()
}

// --- the seeded inputs of the parity golden -----------------------------------

fn golden_floats(golden: &Value, key: &str) -> Vec<f32> {
    serde_json::from_value(golden[key].clone()).expect(key)
}

fn golden_indices(golden: &Value, key: &str) -> Vec<usize> {
    serde_json::from_value(golden[key].clone()).expect(key)
}

fn golden_rows(golden: &Value, key: &str, device: &Device) -> Tensor<3> {
    let shape: [usize; 3] =
        serde_json::from_value(golden[format!("{key}_shape")].clone()).expect(key);
    Tensor::from_data(TensorData::new(golden_floats(golden, key), shape), device)
}

fn flatten(t: Tensor<3>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// The forward of `model` on the seeded packed sequence of
/// `h3_dit_tiny_golden.json`: the video and the audio velocities.
fn seeded_forward(model: &H3Dit) -> (Vec<f32>, Vec<f32>) {
    let device = cpu_device();
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let layout = H3Layout {
        timesteps: golden_floats(&golden, "timesteps"),
        timestep_indices: golden_indices(&golden, "timestep_indices"),
        token_tags: golden_indices(&golden, "token_tags")
            .into_iter()
            .map(|tag| H3Modality::from_tag(tag).unwrap())
            .collect(),
        position_ids: golden_floats(&golden, "position_ids")
            .as_chunks::<3>()
            .0
            .to_vec(),
        video_indices: golden_indices(&golden, "video_indices"),
        audio_indices: golden_indices(&golden, "audio_indices"),
        text_indices: golden_indices(&golden, "text_indices"),
    };
    let (video, audio) = model.forward(
        golden_rows(&golden, "video", &device),
        golden_rows(&golden, "audio", &device),
        golden_rows(&golden, "text", &device),
        &layout,
    );
    (flatten(video), flatten(audio))
}

// --- the fixture --------------------------------------------------------------

/// The dtype the real pruned ConvRot checkpoint stores each key pattern in,
/// from its safetensors header on the GPU host (2027-01-01). `N` is an index.
const ON_HOST_DTYPES: &[(&str, Dtype)] = &[
    ("adaln_t_table", Dtype::F32),
    ("audio_patch_proj.bias", Dtype::F32),
    ("audio_patch_proj.weight", Dtype::F32),
    ("blocks.N.adaln_proj.linear.bias", Dtype::F16),
    ("blocks.N.adaln_proj.linear.weight", Dtype::F16),
    ("blocks.N.attn.k_norm.weight", Dtype::BF16),
    ("blocks.N.attn.out_proj.comfy_quant", Dtype::U8),
    ("blocks.N.attn.out_proj.weight", Dtype::I8),
    ("blocks.N.attn.out_proj.weight_scale", Dtype::F32),
    ("blocks.N.attn.q_norm.weight", Dtype::BF16),
    ("blocks.N.attn.qkv_proj.comfy_quant", Dtype::U8),
    ("blocks.N.attn.qkv_proj.weight", Dtype::I8),
    ("blocks.N.attn.qkv_proj.weight_scale", Dtype::F32),
    ("blocks.N.mlp.fc1.comfy_quant", Dtype::U8),
    ("blocks.N.mlp.fc1.weight", Dtype::I8),
    ("blocks.N.mlp.fc1.weight_scale", Dtype::F32),
    ("blocks.N.mlp.fc2.comfy_quant", Dtype::U8),
    ("blocks.N.mlp.fc2.weight", Dtype::I8),
    ("blocks.N.mlp.fc2.weight_scale", Dtype::F32),
    ("blocks.N.norm1.weight", Dtype::BF16),
    ("blocks.N.norm2.weight", Dtype::BF16),
    ("condition_proj.bias", Dtype::BF16),
    ("condition_proj.weight", Dtype::BF16),
    ("final_layer.adaln_proj.linear.bias", Dtype::F16),
    ("final_layer.adaln_proj.linear.weight", Dtype::F16),
    ("final_layer.audio_out.bias", Dtype::F32),
    ("final_layer.audio_out.weight", Dtype::F32),
    ("final_layer.norm.weight", Dtype::BF16),
    ("final_layer.video_out.bias", Dtype::F32),
    ("final_layer.video_out.weight", Dtype::F32),
    ("rope.inv_freq", Dtype::F32),
    ("token_refiner.blocks.N.attn.k_norm.weight", Dtype::BF16),
    ("token_refiner.blocks.N.attn.out_proj.weight", Dtype::BF16),
    ("token_refiner.blocks.N.attn.q_norm.weight", Dtype::BF16),
    ("token_refiner.blocks.N.attn.qkv_proj.weight", Dtype::BF16),
    ("token_refiner.blocks.N.mlp.fc1.weight", Dtype::BF16),
    ("token_refiner.blocks.N.mlp.fc2.weight", Dtype::BF16),
    ("token_refiner.blocks.N.norm1.weight", Dtype::BF16),
    ("token_refiner.blocks.N.norm2.weight", Dtype::BF16),
    ("token_refiner.final_norm.weight", Dtype::BF16),
    ("video_patch_proj.bias", Dtype::F32),
    ("video_patch_proj.weight", Dtype::F32),
];

/// `blocks.1.norm1.weight` as `blocks.N.norm1.weight`.
fn pattern(key: &str) -> String {
    key.split('.')
        .map(|segment| {
            if segment.bytes().all(|b| b.is_ascii_digit()) {
                "N"
            } else {
                segment
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

#[test]
fn the_fixture_is_stored_as_the_checkpoint_on_the_host_is() {
    let _serial = serial();
    let facts: Value = serde_json::from_str(FACTS).unwrap();
    let file = read(CONVROT);
    assert_eq!(file.len(), facts["tensors"].as_u64().unwrap() as usize);

    let expected: BTreeMap<String, Dtype> = ON_HOST_DTYPES
        .iter()
        .map(|(pattern, dtype)| (pattern.to_string(), *dtype))
        .collect();
    let found: BTreeMap<String, Dtype> = file
        .iter()
        .map(|(key, (dtype, ..))| (pattern(key), *dtype))
        .collect();
    assert_eq!(found, expected);

    // The model tensors are the pruned fixture's, shape for shape.
    let pruned = read(PRUNED);
    let model: Vec<&String> = file
        .keys()
        .filter(|k| !k.ends_with(".weight_scale") && !k.ends_with(".comfy_quant"))
        .collect();
    assert_eq!(model, pruned.keys().collect::<Vec<_>>());
    for key in model {
        assert_eq!(file[key].1, pruned[key].1, "{key}");
    }
    let layers = file.values().filter(|(d, ..)| *d == Dtype::I8).count();
    assert_eq!(layers, facts["layers"].as_u64().unwrap() as usize);
    assert_eq!(layers, H3DitConfig::tiny().num_layers * SITES.len());
}

// --- the header-only preflight --------------------------------------------------

#[test]
fn the_preflight_reads_the_form_and_the_depth_from_the_header() {
    let _serial = serial();
    let facts: Value = serde_json::from_str(FACTS).unwrap();

    // Asked for the full form, the pruned file answers with its own.
    let checkpoint = H3Dit::preflight(&H3DitConfig::tiny(), Path::new(CONVROT)).expect("matches");
    assert_eq!(checkpoint.config, H3DitConfig::tiny_pruned());
    assert_eq!(
        checkpoint.convrot_layers,
        facts["layers"].as_u64().unwrap() as usize
    );
    assert_eq!(
        checkpoint.tensors,
        facts["tensors"].as_u64().unwrap() as usize
    );
    let dtypes: Vec<(&str, usize)> = checkpoint
        .dtypes
        .iter()
        .map(|(dtype, count)| (dtype.as_str(), *count))
        .collect();
    assert_eq!(
        dtypes,
        [("BF16", 20), ("F16", 6), ("F32", 18), ("I8", 8), ("U8", 8)]
    );
    assert!(checkpoint.missing.is_empty() && checkpoint.unused.is_empty());

    // And the other way round.
    let full = H3Dit::preflight(&H3DitConfig::tiny_pruned(), Path::new(FULL)).expect("matches");
    assert_eq!(full.config, H3DitConfig::tiny());
    assert_eq!(full.convrot_layers, 0);

    // A file with fewer blocks is that architecture at its depth.
    let dir = TempDir::new();
    let truncated = rewritten(&dir, CONVROT, |t| {
        t.retain(|k, _| !k.starts_with("blocks.1."))
    });
    let checkpoint = H3Dit::preflight(&H3DitConfig::tiny(), &truncated).expect("matches");
    assert_eq!(checkpoint.config.num_layers, 1);
    assert_eq!(checkpoint.convrot_layers, SITES.len());
}

#[test]
fn the_preflight_names_the_first_mismatch() {
    let _serial = serial();
    let tiny = H3DitConfig::tiny;
    let preflight = |config: H3DitConfig, path: &Path, what: &str| {
        error_of(H3Dit::preflight(&config, path), what)
    };
    let dir = TempDir::new();

    let err = preflight(tiny(), &dir.0.join("absent.safetensors"), "a missing file");
    assert!(err.contains("absent.safetensors"), "{err}");

    std::fs::write(dir.0.join("text.safetensors"), "not a checkpoint").unwrap();
    let err = preflight(tiny(), &dir.0.join("text.safetensors"), "a text file");
    assert!(err.contains("text.safetensors"), "{err}");

    // Another model's checkpoint, and H3 in the layout loractl does not read.
    let err = preflight(tiny(), Path::new(KREA2), "a Krea 2 denoiser");
    assert!(err.contains("not a MiniMax H3 denoiser"), "{err}");
    assert!(err.contains("blocks.N.attn.qkv_proj.weight"), "{err}");
    let diffusers = rewritten(&dir, FULL, |t| {
        *t = std::mem::take(t)
            .into_iter()
            .map(|(k, v)| (k.replacen("blocks.", "transformer_blocks.", 1), v))
            .collect();
    });
    let err = preflight(tiny(), &diffusers, "the diffusers layout");
    assert!(err.contains("diffusers layout"), "{err}");

    // A width the file does not have: the first tensor of that width, in
    // checkpoint order, with both shapes.
    let wider = H3DitConfig {
        ffn_dim: 192,
        ..tiny()
    };
    let err = preflight(wider, Path::new(CONVROT), "another FFN width");
    for part in [
        "model.safetensors",
        "'token_refiner.blocks.0.mlp.fc1.weight' is [320, 32], expected [384, 32]",
        "5 more",
    ] {
        assert!(err.contains(part), "no {part:?} in: {err}");
    }
    // The refiner depth is the request's, so a deeper one misses tensors.
    let deeper = H3DitConfig {
        num_refiner_layers: 2,
        ..tiny()
    };
    let err = preflight(deeper, Path::new(CONVROT), "a deeper refiner");
    assert!(
        err.contains("no 'token_refiner.blocks.1.norm1.weight' [32]"),
        "{err}"
    );

    // A gap in the blocks is not a shallower model.
    let gap = rewritten(&dir, CONVROT, |t| {
        t.retain(|k, _| !k.starts_with("blocks.0."))
    });
    let checkpoint = H3Checkpoint::read(&tiny(), &gap).expect("the header is readable");
    assert_eq!(checkpoint.config.num_layers, 2);
    assert_eq!(checkpoint.missing.len(), 10, "{:?}", checkpoint.missing);
    let err = error_of(checkpoint.check(), "a gap in the blocks");
    assert!(err.contains("no 'blocks.0.norm1.weight' [32]"), "{err}");

    // A tensor the model has no parameter for, and a scale with no layer.
    let foreign = rewritten(&dir, CONVROT, |t| {
        t.insert(
            "blocks.0.attn.gate.weight".into(),
            f32_tensor(&[2], &[0.0; 2]),
        );
        t.insert(
            "condition_proj.weight_scale".into(),
            f32_tensor(&[1], &[1.0]),
        );
    });
    let checkpoint = H3Checkpoint::read(&tiny(), &foreign).expect("the header is readable");
    assert_eq!(
        checkpoint.unused,
        ["blocks.0.attn.gate.weight", "condition_proj.weight_scale"]
    );
    let err = error_of(checkpoint.check(), "a foreign tensor");
    assert!(err.contains("'blocks.0.attn.gate.weight'"), "{err}");
    assert!(err.contains("does not consume"), "{err}");

    // The rotary buffer is recomputed, so one that disagrees is another model.
    let rope = rewritten(&dir, CONVROT, |t| {
        let (_, shape, bytes) = &t["rope.inv_freq"];
        let mut values = f32s(bytes);
        values[1] *= 1.01;
        t.insert("rope.inv_freq".into(), f32_tensor(&shape.clone(), &values));
    });
    let err = preflight(tiny(), &rope, "a foreign rotary buffer");
    assert!(err.contains("rope.inv_freq"), "{err}");

    // A scaled-fp8 weight has no reader here.
    let fp8 = rewritten(&dir, CONVROT, |t| {
        let (dtype, shape, bytes) = t.get_mut("condition_proj.weight").unwrap();
        *dtype = Dtype::F8_E4M3;
        bytes.truncate(shape.iter().product());
    });
    let err = preflight(tiny(), &fp8, "a scaled-fp8 weight");
    assert!(
        err.contains("'condition_proj.weight' is stored as F8_E4M3"),
        "{err}"
    );
}

/// The refusal of a plain integer weight says what the H3 loader reads.
#[test]
fn integer_weights_that_are_not_convrot_layers_are_refused_by_name() {
    let _serial = serial();
    let dir = TempDir::new();
    let site = "blocks.1.mlp.fc2";
    let load = |path: &Path| {
        let float = error_of(
            H3Dit::load(H3DitConfig::tiny(), path, &cpu_device()),
            "the float load",
        );
        let quantized = error_of(
            load_quantized(H3DitConfig::tiny(), path, H3QuantLoad::new(QuantValue::Q4S)),
            "the quantized load",
        );
        let preflight = error_of(
            H3Dit::preflight(&H3DitConfig::tiny(), path),
            "the preflight",
        );
        [float, quantized, preflight]
    };

    // Without its marker an int8 weight is raw integers.
    let unmarked = rewritten(&dir, CONVROT, |t| {
        t.remove(&format!("{site}.comfy_quant"));
    });
    for err in load(&unmarked) {
        for part in [
            "integer-quantized",
            "'blocks.1.mlp.fc2.weight' is I8",
            "int8 ConvRot",
            "original layout",
        ] {
            assert!(err.contains(part), "no {part:?} in: {err}");
        }
        assert!(
            !err.contains("fp8") && !err.contains("compute.quant"),
            "{err}"
        );
    }

    // A ConvRot layer comfy-kitchen could not have written.
    let bad_group = rewritten(&dir, CONVROT, |t| {
        t.insert(format!("{site}.comfy_quant"), marker(64));
    });
    for err in load(&bad_group) {
        assert!(err.contains("blocks.1.mlp.fc2.weight"), "{err}");
        assert!(err.contains("multiple"), "{err}");
    }
}

// --- the float load ------------------------------------------------------------

/// How far a dequantized ConvRot row may be from the float weight it was
/// quantized from, as `tests/convrot.rs` derives it: rounding moves each
/// rotated element by at most `scale / 2`, and the rotation is orthogonal, so
/// a group's error is at most `scale / 2 · √group` long.
fn quantization_bound(scale: f32, group: usize) -> f32 {
    scale * 0.5 * (group as f32).sqrt() * (1.0 + 1e-4)
}

#[test]
fn a_convrot_checkpoint_loads_as_the_float_one_within_the_convrot_bound() {
    let _serial = serial();
    let facts: Value = serde_json::from_str(FACTS).unwrap();
    let group = facts["group_size"].as_u64().unwrap() as usize;
    let device = cpu_device();
    let file = read(CONVROT);

    let convrot = H3Dit::load(H3DitConfig::tiny(), Path::new(CONVROT), &device).expect("loads");
    let float = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");
    assert_eq!(convrot.config, float.config);
    let (got, want) = (floats_of(&convrot), floats_of(&float));
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        want.keys().collect::<Vec<_>>()
    );

    let mut dequantized = 0;
    for (name, got) in &got {
        let want = &want[name];
        let (dtype, ..) = &file[name];
        // What the storage dtype may move a value by.
        let bound = |want: f32| match dtype {
            Dtype::F32 => 0.0,
            // 8 significant bits, over the f32 exponent range.
            Dtype::BF16 => want.abs() * 2f32.powi(-8),
            // 11 significant bits, and subnormals spaced 2^-24 apart.
            Dtype::F16 => want.abs() * 2f32.powi(-11) + 2f32.powi(-25),
            Dtype::I8 => {
                let scale = f32s(&file[&format!("{name}_scale")].2);
                quantization_bound(scale.into_iter().fold(0.0, f32::max), group)
            }
            other => panic!("{name} is stored as {other:?}"),
        };
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let diff = (g - w).abs();
            assert!(
                diff <= bound(*w),
                "{name}[{i}] ({dtype:?}): {g} vs {w}, |Δ| {diff:e} > {:e}",
                bound(*w)
            );
        }
        if *dtype == Dtype::I8 {
            dequantized += 1;
            assert!(max_abs_diff(got, want) > 0.0, "{name}: was it quantized?");
        }
    }
    assert_eq!(dequantized, facts["layers"].as_u64().unwrap() as usize);

    // The two models agree on the seeded sequence.
    let (got, want) = (seeded_forward(&convrot), seeded_forward(&float));
    for (name, got, want) in [("video", &got.0, &want.0), ("audio", &got.1, &want.1)] {
        let cos = cosine(got, want);
        eprintln!(
            "{name}: ConvRot vs float max|Δ| = {:e}, cos = {cos:.8}",
            max_abs_diff(got, want)
        );
        assert!(cos > 0.999, "{name} cosine {cos}");
    }
}

/// A repack may quantize more layers than the one on the host does.
#[test]
fn a_convrot_layer_outside_the_blocks_is_read_too() {
    let _serial = serial();
    let dir = TempDir::new();
    let key = "condition_proj.weight";
    let requantized = rewritten(&dir, PRUNED, |t| {
        // Codes under a unit scale and group size 4.
        let shape = t[key].1.clone();
        let (d_out, d_in) = (shape[0], shape[1]);
        assert_eq!(d_in % 4, 0);
        let codes = (0..d_out * d_in).map(|i| (i % 7) as u8).collect();
        t.insert(key.into(), (Dtype::I8, shape, codes));
        t.insert(
            format!("{key}_scale"),
            f32_tensor(&[d_out, 1], &vec![1.0; d_out]),
        );
        t.insert("condition_proj.comfy_quant".into(), marker(4));
    });
    let checkpoint = H3Dit::preflight(&H3DitConfig::tiny(), &requantized).expect("matches");
    assert_eq!(checkpoint.convrot_layers, 1);
    let model = H3Dit::load(H3DitConfig::tiny(), &requantized, &cpu_device()).expect("loads");
    let weight = model.condition_proj.weight.val();
    assert_eq!(weight.dtype(), DType::F32);
    // The 4-point rotation maps the codes (0, 1, 2, 3) to themselves.
    let first: Vec<f32> = weight
        .slice([0..4, 0..1])
        .into_data()
        .try_into_vec()
        .unwrap();
    assert_eq!(first, [0.0, 1.0, 2.0, 3.0]);
}

// --- quantize on load ----------------------------------------------------------

/// Quantizing while loading gives the model that loading in float and then
/// quantizing gives, tensor for tensor, from a ConvRot and from a float file.
#[test]
fn quantize_on_load_equals_a_float_load_then_into_quantized() {
    let _serial = serial();
    let device = cpu_device();
    // 0 never splits a weight; 4 KiB splits every weight of more than 1024
    // values into row chunks.
    for (path, chunk_bytes) in [(CONVROT, 0), (CONVROT, 4096), (PRUNED, 4096), (FULL, 0)] {
        for value in [QuantValue::Q8S, QuantValue::Q4S] {
            let what = format!("{path} at {value:?}, chunks of {chunk_bytes} B");
            let (mut streamed, events) =
                load_quantized(H3DitConfig::tiny(), path, options(value, chunk_bytes))
                    .unwrap_or_else(|e| panic!("{what}: {e:#}"));
            let mut twice = H3Dit::load(H3DitConfig::tiny(), Path::new(path), &device)
                .expect("the float load")
                .into_quantized_chunked(value, chunk_bytes, &device);
            assert_eq!(streamed.config, twice.config, "{what}");

            let sites = quantized_sites(&mut streamed);
            assert_eq!(sites, quantized_sites(&mut twice), "{what}");
            // Every block and refiner Linear, as Decision 3 of ADR-0015 has it.
            assert_eq!(sites.len(), 12, "{what}");
            let split = sites.iter().filter(|(_, chunks)| *chunks > 1).count();
            assert_eq!(split > 0, chunk_bytes > 0, "{what}: {sites:?}");

            let (got, want) = (tensors_of(&streamed), tensors_of(&twice));
            assert_eq!(
                got.keys().collect::<Vec<_>>(),
                want.keys().collect::<Vec<_>>(),
                "{what}"
            );
            for (name, got) in &got {
                assert!(got == &want[name], "{what}: {name} differs");
            }
            let chunks: usize = sites.iter().map(|(_, chunks)| chunks).sum();
            let quantized = got.values().filter(|(dtype, ..)| dtype.contains("QFloat"));
            assert_eq!(quantized.count(), chunks, "{what}");

            // The phase counts every site and closes, and the count is said.
            let (quantize, warnings) = events_of(&events);
            assert_eq!(quantize.first(), Some(&(0, 12)), "{what}");
            assert_eq!(quantize.last(), Some(&(12, 12)), "{what}");
            let summary = format!(
                "H3 denoiser: int{}-quantized 12 frozen-base linear sites, 0 left",
                value.size_bits()
            );
            assert!(
                warnings.iter().any(|w| w.starts_with(&summary)),
                "{warnings:?}"
            );
        }
    }
}

/// Reclaiming device memory inside the loop does not change what is loaded.
#[test]
fn the_reclaim_cadence_does_not_change_the_model() {
    let _serial = serial();
    assert_eq!(H3QuantLoad::new(QuantValue::Q4S).reclaim_every, 1);
    let load = |reclaim_every: usize| {
        let options = H3QuantLoad {
            reclaim_every,
            ..H3QuantLoad::new(QuantValue::Q4S)
        };
        let (model, _) = load_quantized(H3DitConfig::tiny(), CONVROT, options).expect("loads");
        tensors_of(&model)
    };
    let never = load(0);
    assert!(never == load(1) && never == load(5) && never == load(1000));
}

/// The quantized model stays within the crate's int8 and int4 relative
/// tolerances of the float model of the same file, on the parity golden's
/// seeded sequence. The int8 cosine bound holds too. At int4 this fixture's
/// cosines are 0.986 (video) and 0.984 (audio), under the 0.99 that
/// `tests/h3_dit_sites.rs` holds a randomly initialized tiny model to, so they
/// are printed and not asserted. The model is equal tensor for tensor to the
/// one `into_quantized` makes (see above), so that is the int4 error of these
/// 32-wide weights and not the loader's.
#[test]
fn the_quantized_forward_tracks_the_float_forward_of_the_same_file() {
    let _serial = serial();
    let float = H3Dit::load(H3DitConfig::tiny(), Path::new(CONVROT), &cpu_device()).unwrap();
    let (float_video, float_audio) = seeded_forward(&float);
    for (value, rel_tol, cos_min) in [
        (QuantValue::Q8S, REL_TOL_INT8, Some(COS_MIN_INT8)),
        (QuantValue::Q4S, REL_TOL_INT4, None),
    ] {
        let (quant, _) =
            load_quantized(H3DitConfig::tiny(), CONVROT, H3QuantLoad::new(value)).expect("loads");
        let (video, audio) = seeded_forward(&quant);
        for (name, float, quant) in [
            ("video", &float_video, &video),
            ("audio", &float_audio, &audio),
        ] {
            let peak = float.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            assert!(peak > 0.0, "degenerate float {name} output");
            let max_abs = max_abs_diff(float, quant);
            let rel = max_abs / peak;
            let cos = cosine(float, quant);
            eprintln!("{name} quant vs float ({value:?}): max|Δ|/peak = {rel:e}, cos = {cos:.6}");
            assert!(max_abs > 0.0, "{name}: did quantization run?");
            assert!(rel <= rel_tol, "{name} drifts {rel:e} ({value:?})");
            if let Some(cos_min) = cos_min {
                assert!(cos >= cos_min, "{name} cosine {cos:.6} ({value:?})");
            }
        }
    }
}

#[test]
fn a_truncated_depth_checkpoint_loads_at_its_depth() {
    let _serial = serial();
    let dir = TempDir::new();
    let device = cpu_device();
    let truncated = rewritten(&dir, CONVROT, |t| {
        t.retain(|k, _| !k.starts_with("blocks.1."))
    });

    let float = H3Dit::load(H3DitConfig::tiny(), &truncated, &device).expect("the float load");
    let (mut quant, _) = load_quantized(
        H3DitConfig::tiny(),
        &truncated,
        H3QuantLoad::new(QuantValue::Q8S),
    )
    .expect("the quantized load");
    for model in [&float, &quant] {
        assert_eq!(model.config.num_layers, 1);
        assert_eq!(model.blocks.len(), 1);
        assert_eq!(model.injectable_sites().len(), SITES.len());
    }
    assert_eq!(quantized_sites(&mut quant).len(), 2 * SITES.len());

    let (want, _) = seeded_forward(&float);
    let (got, _) = seeded_forward(&quant);
    assert!(want.iter().all(|v| v.is_finite()));
    let cos = cosine(&got, &want);
    assert!(cos >= COS_MIN_INT8, "cosine {cos}");
}

/// A load that cannot be complete is an error naming the tensor, from either
/// loader.
#[test]
fn a_missing_or_unused_tensor_fails_either_load_by_name() {
    let _serial = serial();
    let dir = TempDir::new();
    let load = |path: &Path, what: &str| {
        let float = error_of(H3Dit::load(H3DitConfig::tiny(), path, &cpu_device()), what);
        let quantized = error_of(
            load_quantized(H3DitConfig::tiny(), path, H3QuantLoad::new(QuantValue::Q4S)),
            what,
        );
        [float, quantized]
    };
    type Edit = fn(&mut Tensors);
    let cases: [(&str, &str, Edit, &str); 6] = [
        (
            "a quantized site without its weight",
            CONVROT,
            |t| {
                for suffix in ["weight", "weight_scale", "comfy_quant"] {
                    t.remove(&format!("blocks.1.mlp.fc1.{suffix}"));
                }
            },
            "no 'blocks.1.mlp.fc1.weight' [320, 32]",
        ),
        (
            "a refiner site without its weight",
            CONVROT,
            |t| {
                t.remove("token_refiner.blocks.0.attn.out_proj.weight");
            },
            "no 'token_refiner.blocks.0.attn.out_proj.weight' [32, 96]",
        ),
        (
            "a parameter without its tensor",
            CONVROT,
            |t| {
                t.remove("final_layer.adaln_proj.linear.bias");
            },
            "no 'final_layer.adaln_proj.linear.bias' [64]",
        ),
        (
            "a tensor without a parameter",
            PRUNED,
            |t| {
                t.insert(
                    "blocks.0.attn.gate.weight".into(),
                    f32_tensor(&[2], &[0.0; 2]),
                );
            },
            "'blocks.0.attn.gate.weight', which the H3 denoiser does not consume",
        ),
        (
            "a quantized site of another shape",
            CONVROT,
            |t| {
                let (_, shape, bytes) = t.get_mut("blocks.0.attn.out_proj.weight").unwrap();
                *shape = vec![16, 96];
                bytes.truncate(16 * 96);
                let (_, shape, bytes) = t.get_mut("blocks.0.attn.out_proj.weight_scale").unwrap();
                *shape = vec![16, 1];
                bytes.truncate(16 * 4);
            },
            "'blocks.0.attn.out_proj.weight' is [16, 96], expected [32, 96]",
        ),
        (
            "a bias stored as integers",
            PRUNED,
            |t| {
                let (dtype, shape, bytes) = t.get_mut("video_patch_proj.bias").unwrap();
                *dtype = Dtype::I32;
                *bytes = vec![0; shape[0] * 4];
            },
            "'video_patch_proj.bias' is stored as I32",
        ),
    ];
    for (what, source, edit, expected) in cases {
        let path = rewritten(&dir, source, edit);
        for err in load(&path, what) {
            assert!(err.contains("edited.safetensors"), "{what}: {err}");
            assert!(err.contains(expected), "{what}: no {expected:?} in: {err}");
        }
    }
}

// --- streaming -----------------------------------------------------------------

/// A pruned denoiser wide enough to measure: every block holds 655,360 Linear
/// weights, and the widest one is `[1024, 256]`.
fn wide_config(layers: usize) -> H3DitConfig {
    H3DitConfig {
        num_attention_heads: 2,
        attention_head_dim: 128,
        hidden_size: 256,
        num_layers: layers,
        num_refiner_layers: 1,
        ffn_dim: 512,
        text_dim: 64,
        rope_freq_dim: 16,
        ..H3DitConfig::tiny_pruned()
    }
}

/// The largest weight of [`wide_config`] as f32.
const WIDEST_BYTES: isize = 1024 * 256 * 4;

/// A checkpoint of `config` in the on-host layout, with generated values: the
/// block Linears as int8 ConvRot layers at the real group size of 256, the
/// refiner in bf16, everything else in f32.
fn write_wide(dir: &TempDir, config: &H3DitConfig) -> PathBuf {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut tensors = Tensors::new();
    for (key, shape) in config.native_tensors() {
        let count: usize = shape.iter().product();
        if key == "rope.inv_freq" {
            tensors.insert(key, f32_tensor(&shape, &config.rope_inv_freq()));
            continue;
        }
        let block_linear = key.starts_with("blocks.")
            && SITES
                .iter()
                .any(|site| key.ends_with(&format!("{site}.weight")));
        if block_linear {
            let codes: Vec<u8> = (0..count).map(|_| (next() >> 32) as u8).collect();
            let site = key.strip_suffix(".weight").unwrap();
            tensors.insert(format!("{site}.comfy_quant"), marker(256));
            tensors.insert(
                format!("{key}_scale"),
                f32_tensor(&[shape[0], 1], &vec![1.0e-3; shape[0]]),
            );
            tensors.insert(key, (Dtype::I8, shape, codes));
            continue;
        }
        let values: Vec<f32> = (0..count)
            .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1)
            .collect();
        if key.starts_with("token_refiner.") {
            let data = TensorData::new(values, shape.clone()).convert_dtype(DType::BF16);
            tensors.insert(key, (Dtype::BF16, shape, data.as_bytes().to_vec()));
        } else {
            tensors.insert(key, f32_tensor(&shape, &values));
        }
    }
    write(
        dir,
        &format!("wide-{}.safetensors", config.num_layers),
        &tensors,
    )
}

/// Heap the load needs above the model it returns. On the CPU backend device
/// memory is heap memory, so this is what a device and the host hold together.
fn transient_of(load: impl FnOnce() -> H3Dit) -> isize {
    let (model, peak, retained) = measured(load);
    drop(model);
    peak - retained
}

/// Quantize-on-load holds one weight in float at a time: what it needs above
/// the model it returns does not grow with the model. Loading in float and
/// quantizing afterwards is the control, and holds the float model.
#[test]
fn quantize_on_load_holds_one_float_weight_at_a_time() {
    let _serial = serial();
    let dir = TempDir::new();
    let device = cpu_device();
    let (shallow, deep) = (wide_config(3), wide_config(12));
    let (shallow_path, deep_path) = (write_wide(&dir, &shallow), write_wide(&dir, &deep));
    let value = QuantValue::Q8S;
    // Splits the widest weight in two, as the default does on the real model.
    let chunk_bytes = WIDEST_BYTES as u64 / 2;

    let streamed = |config: &H3DitConfig, path: &Path| {
        H3Dit::load_quantized(
            config.clone(),
            path,
            &options(value, chunk_bytes),
            &device,
            &mut |_| {},
        )
        .expect("the quantized load")
    };
    let twice = |config: &H3DitConfig, path: &Path| {
        H3Dit::load(config.clone(), path, &device)
            .expect("the float load")
            .into_quantized_chunked(value, chunk_bytes, &device)
    };
    // The first load fills the thread pool's and the backend's own caches.
    drop(streamed(&shallow, &shallow_path));
    drop(twice(&shallow, &shallow_path));

    let stream_shallow = transient_of(|| streamed(&shallow, &shallow_path));
    let stream_deep = transient_of(|| streamed(&deep, &deep_path));
    let twice_shallow = transient_of(|| twice(&shallow, &shallow_path));
    let twice_deep = transient_of(|| twice(&deep, &deep_path));
    eprintln!(
        "transient heap in units of the widest f32 weight ({WIDEST_BYTES} B): streamed {:.2} at \
         3 blocks and {:.2} at 12; float-then-quantize {:.2} and {:.2}",
        stream_shallow as f64 / WIDEST_BYTES as f64,
        stream_deep as f64 / WIDEST_BYTES as f64,
        twice_shallow as f64 / WIDEST_BYTES as f64,
        twice_deep as f64 / WIDEST_BYTES as f64,
    );

    // Nine more blocks are 23.6 MB of float weights, which that load holds
    // until it has quantized them.
    assert!(
        twice_deep - twice_shallow > 8 * WIDEST_BYTES,
        "control: the float load holds the float model, {twice_shallow} B then {twice_deep} B"
    );
    assert!(
        stream_deep - stream_shallow < WIDEST_BYTES / 4,
        "the streamed load grew with the model: {stream_shallow} B then {stream_deep} B"
    );
    // The widest weight in float, and what is being made of it.
    assert!(
        stream_deep < 2 * WIDEST_BYTES,
        "the streamed load held {stream_deep} B above the model, two float weights"
    );

    // The preflight reads the header: a fraction of one weight.
    let (checkpoint, peak, _) = measured(|| H3Dit::preflight(&deep, &deep_path));
    assert_eq!(
        checkpoint.expect("matches").convrot_layers,
        12 * SITES.len()
    );
    assert!(
        peak < WIDEST_BYTES / 4,
        "the preflight held {peak} B, against a {WIDEST_BYTES} B weight"
    );
}

//! The layer-streamed H3 encode (`src/h3_cond.rs`, #204) holds one decoder
//! layer of weights, however deep the tap.
//!
//! `tests/h3_cond_parity.rs` shows the streamed result equals the resident
//! encoder's, so it stays green if the trunk is loaded whole. The difference
//! is what is resident: about 2 GB against 100 GB on the real model. Device
//! memory is heap memory on ndarray and the checkpoint is memory-mapped, so a
//! counting allocator sees every weight that is materialized and nothing of
//! the file.
//!
//! The trunk is written in the test, 12 layers of about 3.5 MB each: the
//! committed tiny fixtures are 37 KB a layer, below the allocator's noise. A
//! second trunk, one layer under a bf16 embedding table larger than anything
//! else in it, measures what the embedding costs.
//!
//! One test in this binary: the counter is global.

use burn::tensor::Tensor;
use burn_store::{KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use loractl_core::cpu_device;
use loractl_core::h3_cond::StreamedTrunk;
use loractl_core::qwen3vl::{Qwen3VlConfig, Qwen3VlEncoder};
use safetensors::tensor::{Dtype, TensorView};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, Ordering};

/// Live heap bytes.
static LIVE: AtomicIsize = AtomicIsize::new(0);
/// High-water mark of [`LIVE`]. A layer is loaded and freed inside one
/// `encode` call, so only the peak sees it.
static PEAK: AtomicIsize = AtomicIsize::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let bytes = layout.size() as isize;
            let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let grown = new_size as isize - layout.size() as isize;
            let now = LIVE.fetch_add(grown, Ordering::Relaxed) + grown;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// How far the live total rises above its starting point while `work` runs.
fn peak_during<T>(work: impl FnOnce() -> T) -> (T, isize) {
    let before = live();
    PEAK.store(before, Ordering::Relaxed);
    let out = work();
    (out, PEAK.load(Ordering::Relaxed) - before)
}

const LAYERS: usize = 12;
const VOCAB: usize = 1024;

/// A trunk wide enough that one layer dwarfs everything else the encode
/// allocates, tapped after `tap` layers.
fn config(tap: usize) -> Qwen3VlConfig {
    Qwen3VlConfig {
        hidden_size: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        intermediate_size: 1024,
        vocab_size: VOCAB,
        rms_norm_eps: 1e-6,
        rope_theta: 5_000_000.0,
        select_layers: vec![tap],
    }
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write the trunk of `config` under ComfyUI's names with small deterministic
/// values: f32 layers, and an embedding in `embedding`, f32 or bf16.
fn write_trunk(path: &Path, config: &Qwen3VlConfig, embedding: Dtype) {
    let mut state = 0x2040_u32;
    let mut values = |len: usize, norm: bool| -> Vec<u8> {
        (0..len)
            .flat_map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = if norm {
                    1.0
                } else {
                    ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1
                };
                value.to_le_bytes()
            })
            .collect()
    };

    let mut table = values(config.vocab_size * config.hidden_size, false);
    if embedding == Dtype::BF16 {
        let halves = table.as_chunks::<4>().0.iter().flat_map(|c| [c[2], c[3]]);
        table = halves.collect();
    }
    let mut tensors = vec![(
        "model.embed_tokens.weight".to_string(),
        embedding,
        vec![config.vocab_size, config.hidden_size],
        table,
    )];
    for layer in 0..config.num_layers() {
        for (name, shape) in config.layer_tensors() {
            let len = shape.iter().product();
            let data = values(len, name.contains("norm"));
            tensors.push((
                format!("model.layers.{layer}.{name}"),
                Dtype::F32,
                shape,
                data,
            ));
        }
    }
    let views: Vec<(&str, TensorView)> = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn the_streamed_encode_holds_one_layer_whatever_the_depth() {
    let dir = TempDir(
        std::env::temp_dir().join(format!("loractl-h3-cond-residency-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("text_encoder.safetensors");
    write_trunk(&path, &config(LAYERS), Dtype::F32);

    let device = cpu_device();
    let layer_bytes = config(1).layer_param_count() as isize * 4;
    let embedding_bytes = (VOCAB * config(1).hidden_size * 4) as isize;
    assert!(layer_bytes > 3_000_000);
    let rows: Vec<Vec<i64>> = vec![vec![1, 2, 3, 4, 5, 6], vec![7, 8]];
    // The encode's result, its peak, and what was live each time a layer had
    // finished, all above the live total the encode started at.
    let measure = |tap: usize| -> (Vec<Tensor<3>>, isize, Vec<isize>) {
        let trunk = StreamedTrunk::open(&path, config(tap)).unwrap();
        let mut between_layers = Vec::with_capacity(tap);
        let before = live();
        let (out, peak) = peak_during(|| {
            trunk
                .encode(&rows, &device, &mut |_, _| {
                    between_layers.push(live() - before);
                    Ok(())
                })
                .unwrap()
        });
        (out, peak, between_layers)
    };

    // The first call fills thread pools that later calls reuse.
    drop(measure(1));

    let (shallow, shallow_peak, _) = measure(2);
    drop(shallow);
    let (deep, deep_peak, between_layers) = measure(LAYERS);
    let held = *between_layers.last().unwrap();
    assert_eq!(between_layers.len(), LAYERS);
    let finite = deep
        .iter()
        .all(|t| t.clone().into_data().iter::<f32>().all(f32::is_finite));
    assert!(finite, "the measured encode is a real forward");
    drop(deep);
    eprintln!(
        "layer {layer_bytes} B, embedding {embedding_bytes} B: peak {shallow_peak} B at tap 2, \
         {deep_peak} B at tap {LAYERS}; live between layers {between_layers:?}"
    );

    // Ten more layers are read and the peak does not move by one of them.
    assert!(
        (deep_peak - shallow_peak).abs() < layer_bytes / 2,
        "peak {deep_peak} B at tap {LAYERS} against {shallow_peak} B at tap 2, \
         with {layer_bytes} B a layer"
    );
    // The peak is one layer and the two copies its largest tensor passes
    // through while it is loaded (read, then transposed): 1.6 layers here.
    // It is never two layers.
    assert!(
        deep_peak < 2 * layer_bytes,
        "peak {deep_peak} B, against a {layer_bytes} B layer"
    );
    // Between layers, and at the end, the hidden states are what is alive:
    // the embedding table went before the first layer was loaded, and each
    // layer before the next.
    assert!(
        between_layers
            .iter()
            .all(|&live| live < embedding_bytes / 4),
        "{between_layers:?} B live after each layer, against a {embedding_bytes} B embedding \
         table and a {layer_bytes} B layer"
    );
    assert!(held > 0, "the hidden states are counted");

    // Control: the resident encoder at the same tap holds every layer.
    let before = live();
    let mut resident = Qwen3VlEncoder::init(config(LAYERS), &device);
    let remap = KeyRemapper::from_patterns(Qwen3VlEncoder::key_remap().to_vec()).unwrap();
    let mut store = SafetensorsStore::from_file(&path)
        .remap(remap)
        .with_regex(Qwen3VlEncoder::load_filter())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let result = resident.load_from(&mut store).unwrap();
    assert!(result.errors.is_empty() && result.missing.is_empty());
    drop(store);
    let resident_held = live() - before;
    assert!(
        resident_held >= LAYERS as isize * layer_bytes,
        "control: the resident trunk holds {resident_held} B, under {LAYERS} layers of \
         {layer_bytes} B"
    );
    drop(resident);

    the_embedding_table_is_never_cast_whole(&dir.0);
}

/// The table is read in the file's own dtype, and only the rows the captions
/// name become f32. Reading it takes two copies for a moment (the file's bytes,
/// then burn's buffer), so an encode over a bf16 table peaks at two tables.
/// Cast whole, the f32 one would make it three.
fn the_embedding_table_is_never_cast_whole(dir: &Path) {
    let config = Qwen3VlConfig {
        vocab_size: 32 * VOCAB,
        ..config(1)
    };
    let path = dir.join("wide.safetensors");
    write_trunk(&path, &config, Dtype::BF16);
    let table = (config.vocab_size * config.hidden_size * 2) as isize;
    let layer = config.layer_param_count() as isize * 4;
    assert!(
        table > 4 * layer,
        "the table is what an unwanted copy shows in"
    );

    let trunk = StreamedTrunk::open(&path, config.clone()).unwrap();
    let rows = vec![vec![0, 5, 5], vec![config.vocab_size as i64 - 1]];
    let (_, peak) = peak_during(|| {
        trunk
            .encode(&rows, &cpu_device(), &mut |_, _| Ok(()))
            .unwrap()
    });
    eprintln!("bf16 embedding table {table} B, layer {layer} B: peak {peak} B");
    assert!(
        peak < 2 * table + table / 4,
        "peak {peak} B over a {table} B table"
    );
}

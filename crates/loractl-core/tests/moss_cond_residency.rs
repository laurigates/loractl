//! The layer-streamed MOSS-Image encode (`src/moss_cond.rs`, #236) holds one
//! decoder layer of weights, however deep the trunk.
//!
//! `tests/moss_cond_parity.rs` shows the streamed result equals the resident
//! trunk's, so it stays green if the trunk is loaded whole. The difference is
//! what is resident: about 1 GB against 32 GB on the real model. Device memory
//! is heap memory on ndarray and the checkpoint is memory-mapped, so a
//! counting allocator sees every weight that is materialized and nothing of
//! the file.
//!
//! A second part bounds what long captions add: nothing between layers but
//! their own states, and two copies of the attention scores inside one.
//!
//! One test in this binary: the counter is global.

use burn::module::Module;
use burn::tensor::{Int, Tensor, TensorData};
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter};
use loractl_core::cpu_device;
use loractl_core::fp8::load_fp8_snapshots;
use loractl_core::moss_cond::StreamedTrunk;
use loractl_core::qwen35::{LayerKind, Qwen35Config, Qwen35Trunk};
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

fn grow(bytes: isize) {
    let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            grow(layout.size() as isize);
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
            grow(new_size as isize - layout.size() as isize);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

const DEPTH: usize = 12;

/// A trunk whose layers dwarf everything else the encode allocates, in the
/// 9B model's proportions.
fn config(depth: usize) -> Qwen35Config {
    Qwen35Config {
        vocab_size: 4096,
        hidden_size: 256,
        intermediate_size: 1024,
        num_hidden_layers: depth,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        linear_num_key_heads: 4,
        linear_num_value_heads: 8,
        linear_key_head_dim: 32,
        linear_value_head_dim: 32,
        ..Qwen35Config::tiny()
    }
}

fn layer_bytes(kind: LayerKind) -> isize {
    let tensors = config(1).layer_tensors(kind);
    let params: usize = tensors
        .iter()
        .map(|(_, s)| s.iter().product::<usize>())
        .sum();
    4 * params as isize
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a trunk of `depth` layers in f32 with small deterministic values.
fn write_trunk(path: &Path, depth: usize) {
    let config = config(depth);
    let hidden = config.hidden_size;
    let mut shapes = vec![
        (
            "embed_tokens.weight".to_string(),
            vec![config.vocab_size, hidden],
        ),
        ("norm.weight".to_string(), vec![hidden]),
    ];
    for i in 0..depth {
        for (name, shape) in config.layer_tensors(config.layer_kind(i)) {
            shapes.push((format!("layers.{i}.{name}"), shape));
        }
    }
    let mut state = 0x2360_u32;
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = shapes
        .into_iter()
        .map(|(name, shape)| {
            let data = (0..shape.iter().product())
                .flat_map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1).to_le_bytes()
                })
                .collect();
            (format!("language_model.{name}"), shape, data)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).unwrap();
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn the_streamed_encode_holds_one_layer_whatever_the_depth() {
    let dir = TempDir(
        std::env::temp_dir().join(format!("loractl-moss-residency-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).unwrap();
    let file = |depth: usize| dir.0.join(format!("{depth}.safetensors"));
    for depth in [4, DEPTH] {
        write_trunk(&file(depth), depth);
    }

    let device = cpu_device();
    let layer = layer_bytes(LayerKind::Linear).max(layer_bytes(LayerKind::Full));
    assert!(layer > 3_000_000);
    let table = (4 * config(1).vocab_size * config(1).hidden_size) as isize;
    let short: Vec<Vec<i64>> = vec![vec![1, 2, 3, 4, 5, 6], vec![7, 8]];
    // The encode's peak, and what was live each time a layer had finished,
    // above the live total the encode started at.
    let measure = |depth: usize, rows: &[Vec<i64>]| -> (isize, Vec<isize>) {
        let trunk = StreamedTrunk::open(&file(depth), config(depth)).unwrap();
        let mut between = Vec::with_capacity(depth);
        let mut layers_peak = 0;
        let before = live();
        // The embedding table is read whole before the first layer; the peak
        // of interest starts after it.
        let out = trunk
            .encode(rows, &device, &mut |done, _| {
                if done == 1 {
                    PEAK.store(live(), Ordering::Relaxed);
                }
                layers_peak = PEAK.load(Ordering::Relaxed) - before;
                between.push(live() - before);
                Ok(())
            })
            .unwrap();
        for state in out {
            let values = state.into_data();
            assert!(values.iter::<f32>().all(f32::is_finite), "a real forward");
        }
        (layers_peak, between)
    };

    // The first call fills thread pools that later calls reuse.
    measure(4, &short);
    let (shallow, _) = measure(4, &short);
    let (deep, between) = measure(DEPTH, &short);
    eprintln!(
        "layer {layer} B: peak {shallow} B over 4, {deep} B over {DEPTH}; between {between:?}"
    );
    assert_eq!(between.len(), DEPTH);

    // Eight more layers are read and the peak does not move by one of them.
    assert!(
        (deep - shallow).abs() < layer / 2,
        "peak {deep} B over {DEPTH} layers against {shallow} B over 4, {layer} B a layer"
    );
    // One layer, and the two copies its largest tensor passes through while it
    // is loaded (read, then transposed). Never two layers.
    assert!(deep < 2 * layer, "peak {deep} B, against a {layer} B layer");
    assert!(deep > layer / 2, "the allocator does see the weights");
    // Between layers the hidden states are what is alive.
    assert!(
        between.iter().all(|&live| live < layer / 10),
        "{between:?} B live after each layer, against a {layer} B layer and a {table} B table"
    );

    // Captions of 16 lengths. What stays between layers is their hidden states
    // and RoPE tables, and nothing that grows with the square of a length.
    let rows: Vec<Vec<i64>> = (241..=256).map(|len| vec![7; len]).collect();
    let (_, between) = measure(4, &rows);
    let tokens: usize = rows.iter().map(Vec::len).sum();
    let per_token = config(1).hidden_size + 2 * config(1).rotary_dim();
    let linear = (4 * tokens * per_token) as isize;
    let square = 4 * 256 * 256;
    eprintln!("16 lengths: {linear} B of states and tables, {square} B a mask; {between:?}");
    assert!(
        between.iter().all(|&live| live < linear + square / 2),
        "{between:?} B live after each layer, against {linear} B of states and tables"
    );

    // Full attention holds two arrays of one value per head and pair of tokens
    // at its peak, and the mask. On the real model at 4096 tokens that is
    // 2.2 GB, which the memory figures of ADR-0016 count.
    let long = [vec![7; 2048]];
    let (peak, _) = measure(4, &long);
    let scores = (4 * config(1).num_attention_heads * 2048 * 2048) as isize;
    eprintln!("2048 tokens: peak {peak} B, {scores} B a copy of the scores");
    assert!(
        2 * scores < peak && 2 * peak < 5 * scores,
        "peak {peak} B is not two copies of {scores} B and a little more"
    );

    // Control: the resident trunk holds every layer.
    let before = live();
    let snapshots = load_fp8_snapshots(&file(DEPTH))
        .unwrap()
        .into_iter()
        .map(|mut s| {
            s.name = s.name.replace("language_model.", "");
            s
        })
        .collect();
    let mut trunk = Qwen35Trunk::init(config(DEPTH), &device);
    let result = trunk.apply(snapshots, None, Some(Box::new(PyTorchToBurnAdapter)), true);
    assert!(result.errors.is_empty() && result.missing.is_empty());
    let trunk = trunk.no_grad();
    let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![7i64, 8], [1, 2]), &device);
    drop(trunk.forward(ids));
    let held = live() - before;
    let every = (0..DEPTH).map(|i| layer_bytes(config(DEPTH).layer_kind(i)));
    let every: isize = every.sum::<isize>() + table;
    assert!(
        held >= every,
        "the resident trunk holds {held} B of {every} B"
    );
}

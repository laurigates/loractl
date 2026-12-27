//! The memory half of `quant_matmul_t` (`src/quant.rs`): while the graph is
//! held between forward and backward, no dequantized weight is.
//!
//! `tests/quant.rs` shows the gradients equal those of a stock matmul over the
//! dequantized weight, so it stays green if the custom op is replaced by one.
//! The difference is what the graph retains, about 49 GB on the real model.
//! Device memory is heap memory on ndarray, so a counting allocator sees it.
//!
//! One test in this binary: the counter is global.

use burn::tensor::quantization::QuantValue;
use burn::tensor::{Tensor, TensorData};
use loractl_core::cpu_device;
use loractl_core::quant::{quant_matmul_t, quantize_linear_weight};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

static LIVE: AtomicIsize = AtomicIsize::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// Bytes still live after `forward`, with its output (and so its graph) held.
fn held_by(forward: impl Fn() -> Tensor<2>) -> isize {
    // The first call fills thread-pool and autodiff bookkeeping that later
    // calls reuse.
    drop(forward());
    let before = LIVE.load(Ordering::Relaxed);
    let output = forward();
    let held = LIVE.load(Ordering::Relaxed) - before;
    drop(output);
    held
}

#[test]
fn the_graph_does_not_retain_the_dequantized_weight() {
    const SIDE: usize = 1024;
    const WEIGHT_BYTES: isize = (SIDE * SIDE * 4) as isize;

    let device = cpu_device();
    let weight = TensorData::new(vec![0.5f32; SIDE * SIDE], [SIDE, SIDE]);
    let wq = quantize_linear_weight(Tensor::from_data(weight, &device), QuantValue::Q8S);
    let x = Tensor::<2>::ones([4, SIDE], &device.autodiff()).require_grad();

    let stock = held_by(|| x.clone().matmul(wq.clone().dequantize().transpose()));
    assert!(
        stock >= WEIGHT_BYTES,
        "control: a stock matmul keeps its {WEIGHT_BYTES} B f32 weight, saw {stock} B"
    );
    let custom = held_by(|| quant_matmul_t(x.clone(), &wq));
    assert!(
        custom < WEIGHT_BYTES / 4,
        "quant_matmul_t holds {custom} B, against a {WEIGHT_BYTES} B f32 weight"
    );
}

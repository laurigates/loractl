use burn::tensor::{Tensor, TensorData};
use loractl_core::cpu_device;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};
struct A;
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
unsafe impl GlobalAlloc for A {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let n = LIVE.fetch_add(l.size() as isize, SeqCst) + l.size() as isize;
        PEAK.fetch_max(n, SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, SeqCst);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static G: A = A;
fn peak<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let base = LIVE.load(SeqCst);
    PEAK.store(base, SeqCst);
    let out = f();
    println!(
        "PROBE {name}: peak {} live {}",
        PEAK.load(SeqCst) - base,
        LIVE.load(SeqCst) - base
    );
    out
}
#[test]
fn probe() {
    let d = cpu_device();
    let n = 3 * 128 * 128;
    let _warm = Tensor::<1>::from_data(TensorData::new(vec![0f32; 4], [4]), &d);
    let v = vec![0.5f32; n];
    let x = peak("from_data", || {
        Tensor::<4>::from_data(TensorData::new(v, [1, 3, 128, 128]), &d)
    });
    let y = peak("avg_pool", || {
        burn::tensor::module::avg_pool2d(
            x,
            burn::tensor::ops::AvgPoolOptions::new([8, 8]).with_stride([8, 8]),
        )
    });
    peak("avg_pool again", || {
        let x = Tensor::<4>::from_data(TensorData::new(vec![0.5f32; n], [1, 3, 128, 128]), &d);
        burn::tensor::module::avg_pool2d(
            x,
            burn::tensor::ops::AvgPoolOptions::new([8, 8]).with_stride([8, 8]),
        )
    });
    peak("into_data", || y.into_data());
}
#[test]
fn retention() {
    use burn::tensor::quantization::QuantValue;
    use loractl_core::quant::{quant_matmul_t, quantize_linear_weight};
    let d = cpu_device();
    let ad = d.clone().autodiff();
    let wq = quantize_linear_weight(Tensor::<2>::ones([1024, 1024], &d) * 0.5, QuantValue::Q8S);
    let x = Tensor::<2>::ones([4, 1024], &ad).require_grad();
    let _warm = quant_matmul_t(x.clone(), &wq);
    let a = peak("custom op (graph held)", || quant_matmul_t(x.clone(), &wq));
    drop(a);
    let b = peak("stock matmul over dequantize (graph held)", || x.clone().matmul(wq.clone().dequantize().transpose()));
    drop(b);
    let c = peak("stock matmul with quantized rhs (graph held)", || x.clone().matmul(wq.clone().transpose()));
    println!("PROBE f32 weight bytes {}", 1024 * 1024 * 4);
    drop(c);
}

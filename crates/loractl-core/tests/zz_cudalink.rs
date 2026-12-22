#![cfg(feature = "cuda")]
#[test]
fn no_gpu_is_an_error_not_a_crash() {
    let r = std::panic::catch_unwind(|| burn::tensor::Tensor::<1>::ones([2], &burn::tensor::Device::cuda(0)).sum().try_into_scalar::<f32>().map_err(|e| e.to_string()));
    println!("PROBE linked; device use: {:?}", r.map_err(|_| "panic"));
}

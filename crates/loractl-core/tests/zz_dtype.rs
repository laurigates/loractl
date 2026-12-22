use burn::tensor::{FloatDType, Tensor};
#[test]
fn a_device_default_dtype_is_fixed_for_the_process() {
    let mut d = loractl_core::cpu_device();
    println!("PROBE f64 first {:?}", d.configure(FloatDType::F64).is_ok());
    println!(
        "PROBE f32 second {:?}",
        d.configure(FloatDType::F32).map_err(|e| e.to_string())
    );
    let mut e = loractl_core::cpu_device();
    let x = Tensor::<1>::ones([2], &e);
    println!(
        "PROBE fresh handle dtype {:?}, reconfigure {:?}",
        x.dtype(),
        e.configure(FloatDType::F32).is_ok()
    );
    let a = Tensor::<1>::ones([2], (&e, burn::tensor::DType::F32));
    println!("PROBE explicit {:?}", a.dtype());
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (a + x).into_data()));
    println!("PROBE mixed add ok={}", r.is_ok());
}

#![cfg(feature = "cpu")]
use burn::tensor::{Device, Tensor};
#[test]
fn a_failed_allocation_reaches_the_dependent_read() {
    let d = Device::cpu();
    let ok: Result<f32, _> = Tensor::<1>::ones([4], &d).sum().try_into_scalar();
    println!("PROBE control {ok:?}");
    let huge = Tensor::<2>::zeros([1 << 22, 1 << 22], &d); // 64 TiB
    println!("PROBE huge created");
    let small = huge.slice([0..1, 0..1]) + 1.0;
    println!(
        "PROBE sync {:?}",
        d.sync()
            .map_err(|e| format!("{e}").chars().take(200).collect::<String>())
    );
    let r: Result<f32, _> = small.sum().try_into_scalar();
    println!(
        "PROBE dependent {:?}",
        r.map_err(|e| format!("{e}").chars().take(400).collect::<String>())
    );
    let after: Result<f32, _> = Tensor::<1>::ones([4], &d).sum().try_into_scalar();
    println!("PROBE unrelated-after {after:?}");
}

//! A run claims its device's precision when it resolves the device, not at its
//! first tensor, which comes after the dataset encode.
//!
//! One test in this binary: a device's precision is fixed for the process.

use burn::tensor::FloatDType;
use loractl_core::compute::resolve_device;
use loractl_core::config::ComputeConfig;
use loractl_core::cpu_device;

#[test]
fn resolving_a_device_claims_its_precision() {
    resolve_device(&ComputeConfig::default()).expect("f32 on the CPU");
    cpu_device()
        .configure(FloatDType::F64)
        .expect_err("a later run cannot change it");
    resolve_device(&ComputeConfig::default()).expect("the same precision still resolves");
}

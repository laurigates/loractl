//! The pruned MiniMax H3 AdaLN path is f32 whatever the device's precision
//! (#204).
//!
//! It has its own binary because burn fixes a device's float precision for the
//! life of the process. The CPU backend has no f16 or bf16, so the device runs
//! at f64: what is f32 here is f32 by the module's choice.

mod common;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use common::assert_stage;
use loractl_core::cpu_device;
use loractl_core::h3_dit::{H3Dit, H3DitConfig, H3Layout, H3Modality};
use serde_json::Value;
use std::path::Path;

const GOLDEN: &str = include_str!("fixtures/h3_dit_tiny_golden.json");
const PRUNED_GOLDEN: &str = include_str!("fixtures/h3_dit_pruned_golden.json");
const PRUNED: &str = "tests/fixtures/tiny-h3-dit-pruned/model.safetensors";

fn floats(golden: &Value, key: &str) -> Vec<f32> {
    serde_json::from_value(golden[key].clone()).expect(key)
}

fn indices(golden: &Value, key: &str) -> Vec<usize> {
    serde_json::from_value(golden[key].clone()).expect(key)
}

fn rows(golden: &Value, key: &str, device: &Device) -> Tensor<3> {
    let shape: [usize; 3] =
        serde_json::from_value(golden[format!("{key}_shape")].clone()).expect(key);
    Tensor::from_data(TensorData::new(floats(golden, key), shape), device)
}

fn flatten<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// Every AdaLN tensor of `model`: the table, the block projections and the
/// final one.
fn adaln_dtypes(model: &H3Dit) -> Vec<DType> {
    let projections = model
        .blocks
        .iter()
        .map(|block| &block.adaln_proj)
        .chain([&model.final_layer.adaln_proj]);
    let mut dtypes = vec![model.adaln_t_table.as_ref().unwrap().val().dtype()];
    for projection in projections {
        dtypes.push(projection.linear.weight.val().dtype());
        dtypes.push(projection.linear.bias.as_ref().unwrap().val().dtype());
    }
    dtypes
}

#[test]
fn the_pruned_adaln_path_is_f32_on_a_device_of_another_precision() {
    let mut device = cpu_device();
    device.configure(FloatDType::F64).expect("f64 on the CPU");

    let model = H3Dit::load(H3DitConfig::tiny(), Path::new(PRUNED), &device).expect("loads");
    assert_eq!(adaln_dtypes(&model), [DType::F32; 7]);
    assert_eq!(model.blocks[0].norm1.weight.val().dtype(), DType::F64);
    let fresh = H3Dit::init(H3DitConfig::tiny_pruned(), &device);
    assert_eq!(adaln_dtypes(&fresh), [DType::F32; 7]);

    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let pruned: Value = serde_json::from_str(PRUNED_GOLDEN).unwrap();
    let layout = H3Layout {
        timesteps: floats(&golden, "timesteps"),
        timestep_indices: indices(&golden, "timestep_indices"),
        token_tags: indices(&golden, "token_tags")
            .into_iter()
            .map(|tag| H3Modality::from_tag(tag).unwrap())
            .collect(),
        position_ids: floats(&golden, "position_ids").as_chunks::<3>().0.to_vec(),
        video_indices: indices(&golden, "video_indices"),
        audio_indices: indices(&golden, "audio_indices"),
        text_indices: indices(&golden, "text_indices"),
    };
    let trace = model.forward_trace(
        rows(&golden, "video", &device),
        rows(&golden, "audio", &device),
        rows(&golden, "text", &device),
        &layout,
    );
    assert_eq!(trace.temb.dtype(), DType::F32, "the curve coordinates");
    assert_eq!(trace.video_out.dtype(), DType::F64, "the trunk");
    for (name, got) in [
        ("temb", flatten(trace.temb)),
        ("after_block0", flatten(trace.after_block0)),
        ("after_norm_out", flatten(trace.after_norm_out)),
        ("video_out", flatten(trace.video_out)),
        ("audio_out", flatten(trace.audio_out)),
    ] {
        assert_stage(name, &got, &floats(&pruned, name), 1e-4);
    }
}

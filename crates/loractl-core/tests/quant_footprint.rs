//! The analytic footprint of a quantized frozen base (#204, Gate 1), from tensor
//! shapes alone: `packed_resident_bytes` and `cuda_resident_bytes` over every
//! Krea 2 base linear and over the MiniMax H3 denoiser's 2-D weights.
//!
//! The H3 shapes come from `tests/golden/h3_shapes.json`, which `just
//! h3-shapes-reference` enumerates from pinned upstream code. No weights are
//! involved.
//!
//! ## What these tests can and cannot observe offline
//!
//! The CPU backend stores one i8 per value for both schemes, so its int8 size
//! equals the packed one and its int4 size does not. The packed-u32 size is
//! therefore checked against `quantized_data_len`, the length burn itself
//! computes for a packed tensor's buffer. The row padding of
//! `cuda_resident_bytes` happens inside cubecl's CUDA server and has no offline
//! counterpart; `examples/quant_footprint.rs` prints what the allocator holds on
//! the card beside it.

use burn::tensor::quantization::{QuantStore, QuantValue, quantized_data_len};
use burn::tensor::{Shape, Tensor, TensorData};
use loractl_core::config::DEFAULT_DEQUANT_CHUNK_MIB;
use loractl_core::cpu_device;
use loractl_core::mmdit::{BaseLinear, Mmdit, MmditConfig};
use loractl_core::quant::{
    QUANT_BLOCK, cuda_resident_bytes, dequant_chunk_rows, packed_resident_bytes, quant_scheme,
    quantize_linear_weight, quantize_linear_weight_chunked,
};
use std::collections::BTreeSet;

const BOTH: [QuantValue; 2] = [QuantValue::Q4S, QuantValue::Q8S];
const ADALN: &str = "adaln_proj.linear.weight";

fn golden() -> serde_json::Value {
    let raw = std::fs::read_to_string("tests/golden/h3_shapes.json")
        .expect("h3_shapes.json present; regenerate with `just h3-shapes-reference`");
    serde_json::from_str(&raw).unwrap()
}

fn h3_tensors() -> Vec<(String, Vec<usize>)> {
    serde_json::from_value(golden()["tensors"].clone()).unwrap()
}

/// `[d_out, d_in]` of every H3 2-D weight whose name passes `keep`.
fn h3_weights(keep: impl Fn(&str) -> bool) -> Vec<[usize; 2]> {
    h3_tensors()
        .into_iter()
        .filter(|(name, _)| keep(name))
        .filter_map(|(_, shape)| shape.try_into().ok())
        .collect()
}

/// `[d_out, d_in]` of every Krea 2 site `into_quantized` converts. The
/// parameters are lazy, so no weight is drawn.
fn krea2_weights() -> Vec<[usize; 2]> {
    Mmdit::init(MmditConfig::krea2(), &cpu_device())
        .all_base_linears_mut()
        .into_iter()
        .map(|(path, base)| {
            let BaseLinear::Plain(linear) = base else {
                panic!("{path} is quantized already")
            };
            assert!(!linear.weight.is_initialized(), "{path} was drawn");
            let [d_in, d_out] = linear.weight.lazy_shape().dims();
            assert_eq!(d_in % QUANT_BLOCK, 0, "{path} would stay full precision");
            [d_out, d_in]
        })
        .collect()
}

fn total(
    weights: &[[usize; 2]],
    value: QuantValue,
    bytes: fn(usize, usize, QuantValue) -> u64,
) -> u64 {
    weights.iter().map(|&[o, i]| bytes(o, i, value)).sum()
}

fn params(weights: &[[usize; 2]]) -> usize {
    weights.iter().map(|[o, i]| o * i).sum()
}

/// Sites, parameters, then packed and CUDA bytes at int4 and at int8.
fn figures(weights: &[[usize; 2]]) -> (usize, usize, [u64; 2], [u64; 2]) {
    (
        weights.len(),
        params(weights),
        BOTH.map(|v| total(weights, v, packed_resident_bytes)),
        BOTH.map(|v| total(weights, v, cuda_resident_bytes)),
    )
}

#[test]
fn krea2_base() {
    assert_eq!(
        figures(&krea2_weights()),
        (
            261,
            12_817_793_024,
            [8_011_120_640, 14_420_017_152],
            [8_466_137_088, 14_847_508_480],
        )
    );
}

#[test]
fn h3_every_2d_weight() {
    assert_eq!(
        figures(&h3_weights(|_| true)),
        (
            370,
            33_117_536_256,
            [20_698_460_160, 37_257_228_288],
            [24_514_876_416, 41_670_435_840],
        )
    );
}

#[test]
fn h3_without_the_adaln_projections() {
    assert_eq!(
        figures(&h3_weights(|name| !name.ends_with(ADALN))),
        (
            320,
            20_111_917_056,
            [12_569_948_160, 22_625_906_688],
            [14_605_833_216, 24_329_610_240],
        )
    );
}

/// A changed upstream model, or a width the scheme cannot tile, has to be looked
/// at before any figure above is used.
#[test]
fn the_golden_is_the_published_model_and_every_width_quantizes() {
    let tensors = h3_tensors();
    let params: usize = tensors
        .iter()
        .map(|(_, s)| s.iter().product::<usize>())
        .sum();
    assert_eq!(params, 33_122_992_896);
    assert_eq!(golden()["transformer_params"], params);
    for (name, shape) in tensors {
        if let [_, d_in] = shape[..] {
            assert_eq!(d_in % QUANT_BLOCK, 0, "{name} {shape:?}");
        }
    }
}

/// Two H3 widths exceed the default dequant threshold, and both split in half.
#[test]
fn the_h3_weights_above_the_chunk_threshold() {
    let threshold = u64::from(DEFAULT_DEQUANT_CHUNK_MIB) << 20;
    let split: BTreeSet<[usize; 2]> = h3_weights(|_| true)
        .into_iter()
        .filter(|&[o, i]| dequant_chunk_rows(o, i, threshold).len() > 1)
        .collect();
    assert_eq!(split, BTreeSet::from([[28672, 5376], [96768, 2688]]));
    assert_eq!(dequant_chunk_rows(28672, 5376, threshold), [14336; 2]);
    assert_eq!(dequant_chunk_rows(96768, 2688, threshold), [48384; 2]);
}

/// Chunks are whole rows, and both sizes are a per-row cost times the rows.
#[test]
fn a_chunked_weight_costs_the_same_as_an_unchunked_one() {
    for value in BOTH {
        for bytes in [packed_resident_bytes, cuda_resident_bytes] {
            for [d_out, d_in] in [[96768, 2688], [28672, 5376], [7, 64]] {
                for threshold in [1, 1 << 20, 512 << 20] {
                    let chunks: u64 = dequant_chunk_rows(d_out, d_in, threshold)
                        .into_iter()
                        .map(|rows| bytes(rows, d_in, value))
                        .sum();
                    assert_eq!(chunks, bytes(d_out, d_in, value));
                }
            }
        }
    }
}

/// The formula against the buffer length burn computes for a packed tensor.
#[test]
fn packed_bytes_match_burns_own_packed_length() {
    for value in BOTH {
        let scheme = quant_scheme(value, &cpu_device()).with_store(QuantStore::PackedU32(0));
        for [d_out, d_in] in [[1, 32], [3, 96], [5376, 7168], [96768, 2688]] {
            assert_eq!(
                packed_resident_bytes(d_out, d_in, value),
                quantized_data_len(&scheme, &Shape::new([d_out, d_in])) as u64,
                "[{d_out}, {d_in}] {value:?}"
            );
        }
    }
}

/// The formula against tensors the CPU backend really quantized, whole and in
/// chunks. int8 only: see the module docs.
#[test]
fn packed_int8_bytes_match_a_quantized_tensor() {
    let device = cpu_device();
    for [d_out, d_in] in [[1, 32], [6, 64], [5, 160]] {
        let values = (0..d_out * d_in).map(|i| i as f32 - 7.0).collect();
        let weight = Tensor::<2>::from_data(TensorData::new(values, [d_out, d_in]), &device);
        let expected = packed_resident_bytes(d_out, d_in, QuantValue::Q8S);
        let size = |t: Tensor<2>| t.into_data().as_bytes().len() as u64;
        assert_eq!(
            size(quantize_linear_weight(weight.clone(), QuantValue::Q8S)),
            expected
        );
        let chunks = quantize_linear_weight_chunked(weight, QuantValue::Q8S, 256);
        assert_eq!(chunks.into_iter().map(size).sum::<u64>(), expected);
    }
}

/// Rows worked out by hand from cubecl's `optimal_align` and its 512-byte CUDA
/// alignment.
#[test]
fn cuda_rows_are_padded() {
    for (d_in, payload, scales) in [
        // 2688 B and 672 B, each up to the next 512.
        (5376, 3072, 1024),
        // The payload is a multiple of 512 already; 896 B of scales are not.
        (7168, 3584, 1024),
        // Under 512 B the alignment is the next power of two: 48 to 64, 12 to 16.
        (96, 64, 16),
        // One scale per row is not padded.
        (32, 16, 4),
    ] {
        assert_eq!(
            cuda_resident_bytes(10, d_in, QuantValue::Q4S),
            10 * (payload + scales),
            "d_in {d_in}"
        );
    }
}

#[test]
#[should_panic(expected = "multiple of the quant block")]
fn an_unaligned_width_has_no_footprint() {
    packed_resident_bytes(4, 40, QuantValue::Q4S);
}

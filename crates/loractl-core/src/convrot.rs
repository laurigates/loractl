//! ComfyUI int8 "ConvRot" layers (#204): the weights of the `*_int8_convrot`
//! repacks, dequantized lazily to f32 for [`crate::fp8::load_fp8_snapshots`].
//!
//! ## On disk
//!
//! A quantized Linear `X` is three tensors. There is no file-level switch:
//!
//! - `X.weight`: `I8`, `[d_out, d_in]`.
//! - `X.weight_scale`: `F32`, `[d_out, 1]`, one scale per output row.
//! - `X.comfy_quant`: the UTF-8 JSON
//!   `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`.
//!   `convrot` and `convrot_groupsize` may instead sit under `params`, and the
//!   group size defaults to 256 (ComfyUI `comfy/ops.py`).
//!
//! ## Math
//!
//! From comfy-kitchen 0.2.44 (Apache-2.0, Copyright 2025 Comfy Org,
//! <https://github.com/Comfy-Org/comfy-kitchen>): `_build_hadamard` and
//! `_rotate_weight` in `tensor/int8_utils.py`, `quantize_int8_convrot_weight`
//! and `dequantize_int8_convrot_weight` in `backends/eager/quantization.py`.
//!
//! `H` is the `G × G` regular Hadamard matrix, `G` a power of 4: the Kronecker
//! power of `[[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]`
//! divided by `√G`. It is symmetric and orthogonal, so it is its own inverse.
//! The quantizer splits each row of `W` into consecutive groups of `G` input
//! columns, multiplies each group by `Hᵀ`, then stores
//! `round(row / scale)` with `scale = max|row| / 127`. There is no zero point.
//! A width that is not a multiple of `G` is an error there, and here.
//!
//! Dequantizing applies the same rotation to the scaled codes:
//! `W[i, group] = (q[i, group] · scale[i]) · Hᵀ`.
//!
//! [`dequantize`] does the rotation on the integer codes, as one pass per
//! factor of 4 in `G`, and scales once at the end. Every sum is exact, so an
//! element is the product above rounded once.

use anyhow::{Context, Result, bail};
use burn::tensor::{DType, TensorData};
use burn_store::bridge;
use burn_store::burn_pack::{Error as PackError, Tensor as PackTensor};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// The group size of a marker that names none.
const DEFAULT_GROUP_SIZE: u64 = 256;

/// The largest group size read. Up to here every rotated sum of int8 codes
/// (at most `128 · G`) is exact in both `i32` and `f32`.
const MAX_GROUP_SIZE: u64 = 1 << 16;

/// The ConvRot layers of a file: weight name → rotation group size.
pub(crate) type Layers = HashMap<String, usize>;

/// Find every ConvRot layer in a parsed file, from its header and markers.
///
/// A layer is an `I8` tensor `X.weight` whose `X.comfy_quant` marker says
/// `int8_tensorwise` with `convrot` set. One that cannot be dequantized (no
/// `F32` `[d_out, 1]` scale, a weight that is not a matrix, a group size that
/// is not a power of 4 or does not divide the width) is an error naming the
/// weight.
pub(crate) fn layers(st: &SafeTensors, path: &Path) -> Result<Layers> {
    let mut layers = Layers::new();
    for (name, view) in st.iter() {
        if view.dtype() != Dtype::I8 {
            continue;
        }
        let Some(site) = name.strip_suffix(".weight") else {
            continue;
        };
        let Some(marker) = convrot_marker(st, site) else {
            continue;
        };
        let group = group_size(&marker, view.shape())
            .and_then(|group| check_scale(st, site, view.shape()).map(|()| group))
            .with_context(|| format!("ConvRot layer '{name}' in {}", path.display()))?;
        layers.insert(name.to_string(), group);
    }
    Ok(layers)
}

/// The `comfy_quant` marker of `site`, if it describes a ConvRot layer.
fn convrot_marker(st: &SafeTensors, site: &str) -> Option<serde_json::Value> {
    let marker = st.tensor(&format!("{site}.comfy_quant")).ok()?;
    let marker: serde_json::Value = serde_json::from_slice(marker.data()).ok()?;
    let convrot = option(&marker, "convrot").and_then(serde_json::Value::as_bool);
    (marker["format"] == "int8_tensorwise" && convrot == Some(true)).then_some(marker)
}

/// A marker option: the top-level key, else the one under `params`.
fn option<'a>(marker: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    marker.get(key).or_else(|| marker["params"].get(key))
}

/// The rotation group size a marker asks for, checked against the weight.
fn group_size(marker: &serde_json::Value, shape: &[usize]) -> Result<usize> {
    let &[_, d_in] = shape else {
        bail!("the weight is {shape:?}, not a [d_out, d_in] matrix");
    };
    let requested = option(marker, "convrot_groupsize");
    let group = requested
        .map_or(Some(DEFAULT_GROUP_SIZE), serde_json::Value::as_u64)
        // A power of 4 has a single bit set, at an even position.
        .filter(|g| {
            (4..=MAX_GROUP_SIZE).contains(g) && g.is_power_of_two() && g.trailing_zeros() % 2 == 0
        });
    let Some(group) = group else {
        bail!(
            "convrot_groupsize {} is not a power of 4 from 4 to {MAX_GROUP_SIZE}",
            requested.unwrap_or(&serde_json::Value::Null)
        );
    };
    let group = group as usize;
    if d_in % group != 0 {
        bail!("the weight is {d_in} wide, not a multiple of its convrot_groupsize {group}");
    }
    Ok(group)
}

/// `site` has the per-row scale a ConvRot layer is dequantized with.
fn check_scale(st: &SafeTensors, site: &str, shape: &[usize]) -> Result<()> {
    let name = format!("{site}.weight_scale");
    let Ok(scale) = st.tensor(&name) else {
        bail!("there is no '{name}'");
    };
    let expected = [shape[0], 1];
    if scale.dtype() != Dtype::F32 || scale.shape() != expected {
        bail!(
            "'{name}' is {:?} {:?}, expected F32 {expected:?}",
            scale.dtype(),
            scale.shape()
        );
    }
    Ok(())
}

/// Elements one rayon task dequantizes at a minimum.
const DEQUANT_TASK_LEN: usize = 1 << 16;

/// Dequantize a whole `[d_out, d_in]` weight, its rows split across the rayon
/// pool: `(codes · scale) · Hᵀ` per row and group of `group` columns.
///
/// The result does not depend on the thread count: each element is an exact
/// integer sum times one scale.
fn dequantize(codes: &[u8], scale: &[f32], d_in: usize, group: usize) -> Vec<f32> {
    let mut out = vec![0f32; codes.len()];
    // `group` is a power of 4, so its root is a power of 2 and dividing by it
    // is exact.
    let norm = (group as f32).sqrt();
    // `max(1)`: a weight with no columns has no elements, and a chunk size of
    // 0 panics.
    let row = d_in.max(1);
    out.par_chunks_mut(row)
        .zip(codes.par_chunks(row))
        .zip(scale)
        .with_min_len(DEQUANT_TASK_LEN.div_ceil(row))
        .for_each_init(
            || vec![0i32; group],
            |sums, ((out, codes), &scale)| {
                let scale = scale / norm;
                for (out, codes) in out.chunks_exact_mut(group).zip(codes.chunks_exact(group)) {
                    for (sum, &code) in sums.iter_mut().zip(codes) {
                        *sum = i32::from(code as i8);
                    }
                    rotate(sums);
                    for (o, &sum) in out.iter_mut().zip(sums.iter()) {
                        *o = sum as f32 * scale;
                    }
                }
            },
        );
    out
}

/// Multiply a group, in place, by the Hadamard matrix without its `1/√G`.
///
/// The matrix is a Kronecker power, so it factors into one 4-point step per
/// base-4 digit of the index. The 4×4 matrix is all ones with `-1` on the
/// anti-diagonal, which makes its product `sum - 2 · x` read back to front.
fn rotate(x: &mut [i32]) {
    let mut stride = 1;
    while stride < x.len() {
        for block in x.chunks_exact_mut(4 * stride) {
            let (a, rest) = block.split_at_mut(stride);
            let (b, rest) = rest.split_at_mut(stride);
            let (c, d) = rest.split_at_mut(stride);
            for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
                let sum = *a + *b + *c + *d;
                (*a, *b, *c, *d) = (sum - 2 * *d, sum - 2 * *c, sum - 2 * *b, sum - 2 * *a);
            }
        }
        stride *= 4;
    }
}

/// One lazily-dequantizing snapshot of a ConvRot weight: f32, in the file's
/// `[d_out, d_in]` shape, materialized only when the applier asks.
pub(crate) fn snapshot(
    mmap: Arc<Mmap>,
    range: Range<usize>,
    name: String,
    scale: Vec<f32>,
    shape: Vec<usize>,
    group: usize,
) -> PackTensor {
    let data_shape = shape.clone();
    let d_in = shape[1];
    let data_fn = move || -> Result<TensorData, PackError> {
        let out = dequantize(&mmap[range.clone()], &scale, d_in, group);
        Ok(TensorData::new(out, data_shape.clone()))
    };
    bridge::deferred(name, DType::F32, shape.into(), None, data_fn)
}

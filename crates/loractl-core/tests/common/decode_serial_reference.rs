//! The image loader #178 replaced. `tests/dataset_pipeline.rs` compares the
//! current one against it bit for bit, and `examples/decode_probe.rs` times it
//! as the `legacy` arm, so both use the same code.

use loractl_core::dataset::Bucket;
use std::path::Path;

/// The **pre-#178 image loader, verbatim** (`load_image_for_bucket` at 115b6db,
/// the parent of #197's merge): `image::open` → `to_rgb8` →
/// Lanczos3 cover-resize → `crop_imm` → `to_image()` (the second full-frame
/// allocation + copy #178 removes) → a per-pixel
/// `data[c * bh * bw + y * bw + x]` write.
///
/// This oracle exists because the cache keys cover the source bytes and
/// **never the decoded values**: a resize or transpose change invalidates nothing on
/// disk, so an optimization that shifted a value would silently mix
/// old-algorithm and new-algorithm latents inside one adapter, with no error
/// anywhere. "Bit-identical to the serial path" is therefore the acceptance
/// criterion, and this function is what it is measured against — so it is
/// copied here rather than deleted, and must not be "tidied" to track the
/// implementation.
pub fn decode_serial_reference(path: &Path, bucket: Bucket) -> image::ImageResult<Vec<f32>> {
    let img = image::open(path)?.to_rgb8();
    let (w, h) = (img.width(), img.height());
    let (bw, bh) = (bucket.width, bucket.height);

    let scale = f64::max(bw as f64 / w as f64, bh as f64 / h as f64);
    let rw = (w as f64 * scale).ceil() as u32;
    let rh = (h as f64 * scale).ceil() as u32;
    let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::Lanczos3);
    let cropped = image::imageops::crop_imm(&resized, (rw - bw) / 2, (rh - bh) / 2, bw, bh);

    let (bw, bh) = (bw as usize, bh as usize);
    let mut data = vec![0.0f32; 3 * bh * bw];
    for (x, y, pixel) in cropped.to_image().enumerate_pixels() {
        let (x, y) = (x as usize, y as usize);
        for c in 0..3 {
            data[c * bh * bw + y * bw + x] = pixel.0[c] as f32 / 127.5 - 1.0;
        }
    }
    Ok(data)
}

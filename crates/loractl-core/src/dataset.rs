//! The image dataset pipeline — aspect-ratio bucketing + latent/conditioning
//! caching (M12, #23) — and its clip counterpart (#204, at the end).
//!
//! Implements the kohya/ai-toolkit folder convention the roadmap targets: a
//! directory of images with same-named `.txt` caption files. Images are
//! grouped into **aspect-ratio buckets** (each dimension a multiple of
//! [`BUCKET_ALIGN`] = 16 — the Krea 2 constraint `ae.compression · patch`),
//! resized cover-style + center-cropped to their bucket, VAE-encoded once,
//! and the latents cached to disk; captions are conditioning-encoded once and
//! cached the same way. Caching is what makes per-step cost tractable at 12B:
//! after the first pass, training never touches the image decoder, the VAE,
//! or the text encoder again.
//!
//! ## Which buckets, and how images land in them
//!
//! [`bucket_set`] generates the set from
//! [`DatasetConfig::bucketing`](crate::config::DatasetConfig::bucketing):
//! [`generate_buckets`] (the default seven fixed ratios) or
//! [`generate_grid_buckets`] (#148, an opt-in kohya-style symmetric 2-D grid
//! that trades batch density for much tighter aspect coverage). Either way,
//! [`assign_bucket`] then places each image in the nearest bucket **in
//! log-aspect space** — the metric that minimizes the crop, since the
//! discarded fraction is `1 − min(r, r_b)/max(r, r_b)`.
//!
//! [`DatasetConfig::no_upscale`](crate::config::DatasetConfig::no_upscale)
//! (#147) then shrinks a bucket per image rather than stretching the image:
//! see [`fit_bucket`] for why that is the whole feature, and why it costs no
//! cache-fingerprint bump.
//!
//! ## Decoupled from the concrete models
//!
//! [`prepare_dataset`] takes the two encoders as **closures** rather than
//! depending on [`QwenVae`](crate::QwenVae)/[`Qwen3VlConditioner`](crate::Qwen3VlConditioner)
//! directly: the pipeline's job is files → buckets → cache → batches, and the
//! encode step is whatever the trainer wires in (M14 passes the real frozen
//! models; the offline tests pass mocks). This keeps the pipeline fully
//! testable without checkpoints and keeps model choices out of the data
//! layer.
//!
//! ## Cache layout
//!
//! Under `<dataset>/.loractl-cache/`, keyed by the image file name (latents)
//! or stem (conditioning — captions are stem-keyed by convention, so images
//! sharing a stem share a caption), a **content hash** of what was encoded
//! (the image file's bytes, or the trimmed caption text; [`HASH_LEN`] hex
//! digits of SHA-256), the bucket shape, and a caller-supplied
//! **fingerprint** (encoder identity — e.g. `"qwen-vae-f8x16+krea2-4b-ml512"`);
//! change the fingerprint — by *any* character — and the cache misses rather
//! than serving stale tensors from a different encoder setup (the filename
//! carries a sanitized prefix plus an FNV-1a hash of the raw string, so
//! sanitization cannot alias two fingerprints):
//!
//! ```text
//! {file_name}.{w}x{h}.{hash}.{fingerprint}.latent.safetensors  "latent"        [1, z, h', w']
//! {stem}.{hash}.{fingerprint}.cond.safetensors                 "conditioning"  [1, s, n, d]
//!                                                              "mask"          [1, s] (f32 0/1)
//! {hash}.{fingerprint}.sample.safetensors                      the same, for a preview prompt
//! ```
//!
//! So an image or caption edited *in place* misses and is re-encoded, and
//! reverting the edit hits again. The superseded file stays until
//! [`stale_cache_files`] is used to prune it: a concurrent run over the same
//! dataset may still be reading it, so nothing here deletes on its own.
//! The cost is one full read of every image per scan, in parallel.
//!
//! ## Residency: O(batch), never O(dataset) (#175)
//!
//! [`PreparedDataset`] is a **plan over the on-disk cache** — a list of file
//! paths and shapes. It holds no tensor. The type system does not enforce
//! that: a burn 0.22 `Tensor<D>` carries no backend parameter that would show
//! up in this struct's signature, so `tests/dataset_residency.rs` is what
//! catches a tensor put back into it.
//!
//! It used to hold every example's latent + conditioning as live device
//! tensors, so peak VRAM scaled with **dataset size** rather than batch
//! size — Krea 2 conditioning is `[1, 512, 12, 2560]` f32 = 60 MiB *per
//! example*, resident for the whole run, against the ~4 GB of headroom
//! ADR-0005 Addendum 3 measured at 512px int4. Worse, the trainer also
//! materialized every concatenated batch up front, so the data was resident
//! **twice**. Now [`PreparedDataset::batches`] returns [`BatchPlan`]s and the
//! step loop calls [`PreparedDataset::load_batch`], which reads, uploads,
//! and drops one batch per step.
//!
//! **What the step now pays, stated in full.** Per batch: a `read` of each
//! item's two cache files, a scalar `u8 → f32` decode of their payloads
//! ([`read_cache`] collects `as_chunks::<4>()`, so ~2× the payload is
//! allocated transiently), and the upload. Only the *first* of those three is
//! served by the OS page cache — batches are visited round-robin over files
//! that were just written, so the hot working set stays cached for free while
//! host RAM allows and is evicted under pressure, which a resident `Vec`
//! could not do. The decode and the upload are genuinely new per-step work,
//! and they are worst in the common small-dataset shape (`plans.len() == 1`
//! with `steps: 1000` re-reads the same file 1000 times). **The ms/step delta
//! is unmeasured** — it needs a `gh workflow run gpu.yml` bench dispatch, and
//! nothing here estimates it. The trade was made deliberately: residency was
//! a *fit* problem (the run did not start), throughput is not. If it does
//! show up, the cheap wins are reading from the mmap rather than into a
//! `Vec<u8>` first, and `f32::from_le_bytes` over an aligned slice instead of
//! the scalar loop; an in-process cache is the one fix that would undo the
//! property this module now has.
//!
//! One consequence to know: [`plan_dataset`] reads only file **headers**, so
//! a cache file with an intact header and a garbled payload surfaces at
//! [`PreparedDataset::load_batch`] time — possibly mid-run — rather than at
//! plan time. A *truncated* file is still caught up front (safetensors'
//! `read_metadata` validates the total buffer length), and every loader
//! error names the file.
//!
//! ## Parallelism: host-side pixels only (#178)
//!
//! The encode phase's CPU floor was [`decode_image_for_bucket`] — decode,
//! Lanczos3 cover-resize, HWC→CHW transpose — run one image at a time.
//! [`prepare_dataset`] now runs it across examples on rayon, one bounded
//! window ahead of an otherwise unchanged serial loop ([`decode_window`]).
//!
//! The split is where it is because of what *cannot* move: the encode
//! closures are `FnMut` and bound by the device, so nothing about
//! `encode_image` is useful to run concurrently. Decode is a pure function of
//! `(file, bucket)`, so it is the entire parallelizable surface.
//!
//! Two invariants make that safe to have done at all, and both are pinned by
//! tests: the decode is **bit-identical** to the serial path it replaced
//! (cache keys cover the source bytes and never the decoded values, so a
//! changed value would invalidate nothing and corrupt silently), and everything
//! observable — encoder call order, progress order, error order, cached
//! bytes — is still scan order, independent of the machine's core count.
//!
//! Neither loader draws RNG or seeds the device. That is load-bearing:
//! a draw here would shift where every lazily-initialized `Param`
//! materializes in the seed stream (see `.claude/rules/burn-lazy-param-init.md`)
//! and silently change frozen-base values across the suite.
//!
//! ## Caption dropout (#219)
//!
//! [`DatasetConfig::caption_dropout_rate`](crate::config::DatasetConfig::caption_dropout_rate)
//! swaps an example's cached conditioning for the conditioning of the **empty
//! caption** with that probability, per example, per step. Three decisions
//! carry the design, and each is the way it is because the obvious alternative
//! is a silent bug that still trains and still converges:
//!
//! - **Applied at batch assembly, not at encode time.** Conditioning is
//!   stem-keyed and encoded once; deciding "dropped or not" while encoding
//!   would freeze each example's decision into its cache entry and it would
//!   stop varying across epochs. The per-stem cache therefore never knows
//!   dropout exists.
//! - **One shared empty entry, not one per example.** [`prepare_dataset`]
//!   encodes `""` through the same `encode_caption` closure and caches it once,
//!   fingerprint-keyed, as `{fingerprint}.empty.cond.safetensors` (a name no
//!   `{stem}.{hash}.{fingerprint}.cond.safetensors` can equal: equality would force
//!   the fingerprint to end in `empty`, and every real one ends in an encoder
//!   tag such as `-t2`). Conditioning is 60 MiB per
//!   example on the real model, and the empty caption is the same for all.
//!   With the rate at `0.0` nothing is encoded and nothing is written.
//! - **A dedicated, pure, host-side generator — never `Device::seed`.**
//!   [`CaptionDropout`] hashes `(seed, global step, row)` and draws from
//!   nothing else, so the drop pattern needs no state to checkpoint (a resumed
//!   run, which restarts its step counter at `plan.start_step()`, reproduces it
//!   exactly), varies across epochs (the step differs), and cannot move the
//!   burn RNG stream that lazily-initialized `Param`s materialize against. At
//!   rate `0.0` the trainer takes the original [`PreparedDataset::load_batch`]
//!   path, which still draws nothing — bit-identical default trajectories.
//!
//! The substitution seam is [`ConditioningPolicy`]: [`PreparedDataset::load_batch_with`]
//! asks it, per row, which conditioning to use.
//!
//! ## Per-tag dropout (#220)
//!
//! With `dataset.caption_tag_dropout_rate > 0`, [`prepare_dataset`] also
//! encodes [`caption_tag_dropout_variants`](crate::config::DatasetConfig::caption_tag_dropout_variants)
//! versions of each caption with some tags removed
//! ([`crate::tag_dropout::tag_variant`]), and training cycles through them
//! ([`ConditioningChoice::Variant`]):
//!
//! ```text
//! {stem}.{hash}.{fingerprint}.{variant hash}.tagdrop.safetensors
//! ```
//!
//! `{hash}` is the full caption's, so editing a caption supersedes its
//! variants; `{variant hash}` is the shortened text's, so equal subsets of one
//! caption share a file. A variant that drops nothing is the caption's own `.cond` entry, and
//! one that drops everything is the shared empty entry. The suffix is not
//! `.cond.safetensors` because `reference/krea2_lora_train.py` selects a
//! caption's entry by that glob and must find exactly one.
//!
//! ## Clips (#204)
//!
//! A video model family trains stills and clips through a second, parallel
//! pipeline: [`prepare_clip_dataset`] / [`plan_clip_dataset`] /
//! [`ClipDataset`]. Everything above describes the image pipeline, which it
//! leaves as it was; the two share the scan of image files, the cover-resize,
//! the conditioning cache and the cache writer.
//!
//! What a family asks for is data, a [`DatasetFamily`]: the bucket alignment
//! (16 px for Krea 2, 32 px for MiniMax H3), the pixel convention its VAE
//! takes, and its [`FrameGrid`].
//!
//! - **A clip is a directory of numbered frames** beside its caption
//!   (`walk/0001.png …` + `walk.txt`), read when
//!   [`DatasetConfig::clips`](crate::config::DatasetConfig::clips) is not
//!   `none`. No video container is decoded, and the frames a run used are
//!   listed in [`ClipEntry::frames`]. An image file is a one-frame entry.
//! - **Frame counts are on the family's grid**: 1, or `17n + 5` for H3. A
//!   directory off the grid keeps its first frames (`clips: snap`) or is an
//!   error (`clips: exact`); one shorter than the shortest clip is always an
//!   error. A trim is recorded in the plan and sent to the caller as
//!   [`ClipReport::FramesSnapped`] before anything is encoded, and every
//!   entry's report carries the frame count it trains on.
//! - **The latent is rank 5**, `[1, c, t, h', w']`, and its bucket carries the
//!   frame count:
//!
//!   ```text
//!   {name}.{w}x{h}x{frames}.{hash}.{fingerprint}.latent.safetensors
//!   ```
//!
//!   `{name}` is the image's file name or the directory's name, and `{hash}`
//!   covers an image's bytes or a directory's trained frames. No such name
//!   equals an image-pipeline latent's, and each pipeline refuses a latent of
//!   the other's rank.
//! - **One item per forward** ([`ClipBatchPlan`]): conditioning is cached at
//!   its own length, unpadded.
//! - **Caption and tag dropout are refused**: an empty caption has no defined
//!   conditioning for such a family yet.
//!
//! Like the rest of `loractl-core`, this module emits no output and imports
//! no CLI.

use crate::atomic_file::with_ordinary_mode;
use crate::config::{BucketMode, ClipMode, DatasetConfig};
use crate::export::{OwnedF32Tensor, to_owned_f32};
use crate::tag_dropout::{has_droppable_tags, tag_variant};
use anyhow::{Context, Result, bail};
use burn::tensor::Device;
use burn::tensor::{Int, Tensor, TensorData};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

/// Every bucket dimension is a multiple of this: Krea 2's
/// `ae.compression (8) · patch (2)` — the resolution granularity the latent
/// patch grid supports.
pub const BUCKET_ALIGN: u32 = 16;

/// The aspect ratios buckets are generated for (width : height) under
/// [`BucketMode::Aspects`].
const ASPECTS: [(u32, u32); 7] = [(1, 1), (4, 3), (3, 4), (3, 2), (2, 3), (16, 9), (9, 16)];

/// The largest `align` multiple not exceeding `v`, floored at one full
/// alignment step — a zero-sided bucket is not a bucket.
fn align_down(v: f64, align: u32) -> u32 {
    ((v.max(0.0) as u32) / align * align).max(align)
}

/// The pixel values a model family's VAE encoder takes, as a map from an
/// 8-bit channel value `p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PixelConvention {
    /// `p / 127.5 − 1`: `[-1, 1]`.
    SignedUnit,
    /// `(p / 255 − mean) / std` per RGB channel: `[0, 1]`, then normalised.
    Normalized {
        /// Per-channel mean, on the `[0, 1]` scale.
        mean: [f32; 3],
        /// Per-channel standard deviation, on the `[0, 1]` scale.
        std: [f32; 3],
    },
}

impl PixelConvention {
    /// The value of every 8-bit level, per channel.
    fn table(self) -> [[f32; 256]; 3] {
        let mut table = [[0.0f32; 256]; 3];
        for (channel, values) in table.iter_mut().enumerate() {
            for (level, value) in values.iter_mut().enumerate() {
                *value = match self {
                    Self::SignedUnit => level as f32 / 127.5 - 1.0,
                    Self::Normalized { mean, std } => {
                        (level as f32 / 255.0 - mean[channel]) / std[channel]
                    }
                };
            }
        }
        table
    }
}

/// The frame counts a video VAE encodes without padding or loss: one frame (a
/// still), or `chunk · n + tail` frames for `n ≥ 1`.
///
/// Such a VAE encodes disjoint chunks of `chunk` frames to `chunk_latents`
/// latent frames each and keeps `tail_latents` of the last chunk, which cover
/// its first `tail` frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameGrid {
    /// Frames per chunk.
    pub chunk: u32,
    /// Frames of the last chunk that reach a kept latent frame.
    pub tail: u32,
    /// Latent frames a whole chunk encodes to.
    pub chunk_latents: u32,
    /// Latent frames kept of the last chunk.
    pub tail_latents: u32,
}

impl FrameGrid {
    /// The shortest clip on the grid that is not a still.
    pub fn shortest_clip(&self) -> u32 {
        self.chunk + self.tail
    }

    /// Whether `frames` is on the grid.
    pub fn is_valid(&self, frames: u32) -> bool {
        self.snap_down(frames) == Some(frames)
    }

    /// The largest count on the grid not above `frames`; `None` when `frames`
    /// is neither one frame nor at least [`Self::shortest_clip`].
    pub fn snap_down(&self, frames: u32) -> Option<u32> {
        if frames == 1 {
            Some(1)
        } else if frames < self.shortest_clip() {
            None
        } else {
            Some((frames - self.tail) / self.chunk * self.chunk + self.tail)
        }
    }

    /// Latent frames a clip of `frames` encodes to; `None` off the grid.
    pub fn latent_frames(&self, frames: u32) -> Option<u32> {
        if !self.is_valid(frames) {
            None
        } else if frames == 1 {
            Some(1)
        } else {
            Some((frames - self.tail) / self.chunk * self.chunk_latents + self.tail_latents)
        }
    }
}

impl std::fmt::Display for FrameGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}n + {}", self.chunk, self.tail)
    }
}

/// What a model family asks of the dataset pipeline: the bucket grid, the
/// pixel convention of its VAE encoder, and its frame rule if it has one.
///
/// The trainer picks the family; nothing here names a model beyond the two
/// constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatasetFamily {
    /// The family's name, for messages.
    pub name: &'static str,
    /// Every bucket dimension is a multiple of this: the VAE's spatial
    /// compression times the denoiser's patch size.
    pub align: u32,
    /// The pixel values the VAE encoder takes.
    pub pixels: PixelConvention,
    /// The frame rule of a video family; `None` for an image family, whose
    /// latents are rank 4.
    pub frames: Option<FrameGrid>,
}

impl DatasetFamily {
    /// Krea 2: 16-px boxes (VAE ×8, patch 2), `[-1, 1]` pixels, stills only.
    /// The family of [`prepare_dataset`] and [`plan_dataset`].
    pub const KREA2: Self = Self {
        name: "Krea 2",
        align: BUCKET_ALIGN,
        pixels: PixelConvention::SignedUnit,
        frames: None,
    };

    /// MiniMax H3 (#204): 32-px boxes (VAE ×16, patch 2), ImageNet-normalised
    /// `[0, 1]` pixels, and clips of `17n + 5` frames encoding to `5n + 2`
    /// latent frames. The family of [`prepare_clip_dataset`].
    pub const MINIMAX_H3: Self = Self {
        name: "MiniMax H3",
        align: 32,
        pixels: PixelConvention::Normalized {
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        },
        frames: Some(FrameGrid {
            chunk: 17,
            tail: 5,
            chunk_latents: 5,
            tail_latents: 2,
        }),
    };

    /// The spatial bucket set of `config` on this family's grid: what
    /// [`bucket_set`] is for Krea 2.
    pub fn bucket_set(&self, config: &DatasetConfig) -> Result<Vec<Bucket>> {
        match config.bucketing {
            BucketMode::Aspects => {
                // A knob that is known but ignored is this schema's quietest
                // failure — a user sets `min_bucket_resolution`, sees the seven
                // fixed buckets, and has nothing to read that says why. Refuse
                // it instead.
                if let Some(min_side) = config.min_bucket_resolution {
                    bail!(
                        "dataset.min_bucket_resolution = {min_side} is only meaningful with \
                         `bucketing: grid`; the aspects set is generated from a fixed ratio \
                         list and has no minimum side"
                    );
                }
                aspect_buckets(config.resolution, self)
            }
            BucketMode::Grid => grid_buckets(
                config.resolution,
                config
                    .min_bucket_resolution
                    .unwrap_or_else(|| default_min_side(config.resolution, self.align)),
                self,
            ),
        }
    }
}

/// One resolution bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bucket {
    /// Pixel width (multiple of [`BUCKET_ALIGN`]).
    pub width: u32,
    /// Pixel height (multiple of [`BUCKET_ALIGN`]).
    pub height: u32,
}

impl Bucket {
    fn aspect(&self) -> f64 {
        self.width as f64 / self.height as f64
    }
}

/// Generate the bucket set for a target `resolution`: for each aspect ratio
/// in [`ASPECTS`], the [`BUCKET_ALIGN`]-aligned box with roughly
/// `resolution²` pixels. Deduplicated; the square `resolution × resolution`
/// bucket is always present. Errors on an unaligned `resolution` —
/// this value arrives straight from user YAML, so misconfiguration must
/// surface as an error, not a panic.
pub fn generate_buckets(resolution: u32) -> Result<Vec<Bucket>> {
    aspect_buckets(resolution, &DatasetFamily::KREA2)
}

/// [`generate_buckets`] on `family`'s grid.
fn aspect_buckets(resolution: u32, family: &DatasetFamily) -> Result<Vec<Bucket>> {
    let grid = family.align;
    if !resolution.is_multiple_of(grid) {
        bail!(
            "dataset.resolution = {resolution} must be a multiple of {grid} \
             ({}'s compression × patch grid)",
            family.name
        );
    }
    let align = |v: f64| -> u32 {
        let stepped = (v / grid as f64).round().max(1.0) as u32;
        stepped * grid
    };
    let mut buckets = Vec::new();
    for (aw, ah) in ASPECTS {
        let aspect = aw as f64 / ah as f64;
        let w = align(resolution as f64 * aspect.sqrt());
        let h = align(resolution as f64 / aspect.sqrt());
        let bucket = Bucket {
            width: w,
            height: h,
        };
        if !buckets.contains(&bucket) {
            buckets.push(bucket);
        }
    }
    Ok(buckets)
}

/// Generate the [`BucketMode::Grid`] bucket set (#148): every
/// [`BUCKET_ALIGN`]-aligned box whose area fits inside `resolution²` and
/// whose **shorter** side is at least `min_side`, plus each box's transpose.
///
/// The transpose pass is kohya's own symmetrization (`make_bucket_resolutions`
/// emits both orientations), and it is what makes portrait and landscape
/// sources provably equally served — the fixed [`ASPECTS`] list is symmetric
/// only because it was written that way by hand.
///
/// The *longest* side is derived rather than configured: `h ≥ min_side`
/// already implies `w ≤ resolution²/min_side`, so a `max_bucket_resolution`
/// knob would only add a second value to validate against the same budget.
///
/// Every argument arrives from user YAML, so every violation is an `Err`
/// naming the field, never a panic:
///
/// - `resolution` must be a multiple of [`BUCKET_ALIGN`] (as in
///   [`generate_buckets`]).
/// - `min_side` must be a multiple of [`BUCKET_ALIGN`], so the grid's own
///   step lands on it.
/// - `min_side < resolution`. Above it the square `resolution × resolution`
///   bucket falls outside the grid and the "the square bucket is always
///   present" contract dies silently; *at* it the grid collapses to **only**
///   that square, so every image is center-cropped square — strictly worse
///   than the [`BucketMode::Aspects`] set the user opted out of. Both are the
///   same silent-surprise shape the other rules exist to prevent.
/// - `min_side ≥ resolution/4`, which caps the extreme aspect at
///   `(resolution/min_side)² = 16:1`. Note this bounds the *aspect*, not the
///   bucket count: at that floor the loop runs `(4·r − r/4)/16 + 1` times, so
///   the count is `≈ 0.23 · resolution` and scales with it — 193 buckets at
///   512px, 385 at 1024px, 769 at 2048px (pinned by
///   `dataset_pipeline.rs::grid_buckets_are_aligned_symmetric_and_area_bounded`).
///   Beyond the floor the set is dominated by boxes no real image lands in,
///   and the partial-batch cost (batches never mix buckets) stops being worth
///   it — a cost that grows with resolution for exactly the same reason.
pub fn generate_grid_buckets(resolution: u32, min_side: u32) -> Result<Vec<Bucket>> {
    grid_buckets(resolution, min_side, &DatasetFamily::KREA2)
}

/// [`generate_grid_buckets`] on `family`'s grid.
fn grid_buckets(resolution: u32, min_side: u32, family: &DatasetFamily) -> Result<Vec<Bucket>> {
    let grid = family.align;
    if !resolution.is_multiple_of(grid) {
        bail!(
            "dataset.resolution = {resolution} must be a multiple of {grid} \
             ({}'s compression × patch grid)",
            family.name
        );
    }
    if min_side == 0 || !min_side.is_multiple_of(grid) {
        bail!(
            "dataset.min_bucket_resolution = {min_side} must be a non-zero multiple of \
             {grid} ({}'s compression × patch grid)",
            family.name
        );
    }
    if min_side > resolution {
        bail!(
            "dataset.min_bucket_resolution = {min_side} exceeds dataset.resolution = \
             {resolution}; the square {resolution}×{resolution} bucket would fall outside \
             the grid"
        );
    }
    if min_side == resolution {
        bail!(
            "dataset.min_bucket_resolution = {min_side} equals dataset.resolution = \
             {resolution}, so the grid collapses to the single {resolution}×{resolution} \
             square bucket and every image is center-cropped square — strictly worse than \
             the `bucketing: aspects` set this mode was chosen over. Lower it (the default \
             is resolution / 2) or drop `bucketing: grid`"
        );
    }
    // u64 throughout: this function's whole contract is "report, never
    // panic", and a debug-build overflow on an absurd resolution would be a
    // panic on exactly the misconfiguration path it exists to describe.
    if min_side as u64 * 4 < resolution as u64 {
        bail!(
            "dataset.min_bucket_resolution = {min_side} is below dataset.resolution / 4 = \
             {}; the grid's extreme aspect is (resolution / min)² = {}:1, which is past \
             the 16:1 cap",
            resolution / 4,
            (resolution as u64 / min_side as u64).pow(2)
        );
    }

    let area = resolution as f64 * resolution as f64;
    let max_side = align_down(area / min_side as f64, grid);
    let mut buckets = Vec::new();
    let mut width = min_side;
    while width <= max_side {
        let height = align_down(area / width as f64, grid);
        if height >= min_side {
            for bucket in [
                Bucket { width, height },
                Bucket {
                    width: height,
                    height: width,
                },
            ] {
                if !buckets.contains(&bucket) {
                    buckets.push(bucket);
                }
            }
        }
        width += grid;
    }
    Ok(buckets)
}

/// `resolution / 2`, aligned down — the [`BucketMode::Grid`] default shortest
/// side when [`DatasetConfig::min_bucket_resolution`] is unset. Yields
/// aspects from 1:4 to 4:1, which covers ordinary photography plus the
/// panoramas the fixed list handles worst, without the bucket count a 16:1
/// grid carries.
fn default_min_side(resolution: u32, align: u32) -> u32 {
    align_down(resolution as f64 / 2.0, align)
}

/// The bucket set a run uses: dispatches on
/// [`DatasetConfig::bucketing`] (#148). This is the single entry point
/// [`prepare_dataset`] calls; [`generate_buckets`] and
/// [`generate_grid_buckets`] stay callable directly so each generator can be
/// tested for what it is.
pub fn bucket_set(config: &DatasetConfig) -> Result<Vec<Bucket>> {
    // The image pipeline does not list subdirectories, so a clips mode here
    // would be accepted and ignored.
    if config.clips != ClipMode::None {
        bail!(
            "dataset.clips = {} is only read by a video model family; this pipeline trains \
             still images and does not read frame directories",
            config.clips
        );
    }
    DatasetFamily::KREA2.bucket_set(config)
}

/// The largest [`BUCKET_ALIGN`]-aligned box with `bucket`'s aspect ratio that
/// fits inside a `width × height` source — [`DatasetConfig::no_upscale`]'s
/// whole implementation (#147). Returns `bucket` unchanged when the source
/// already covers it (the common case: a downscale, which was never the
/// problem). Floors each side at [`BUCKET_ALIGN`].
///
/// Expressing "don't upscale" as a *smaller bucket* rather than as a scale cap
/// inside [`load_image_for_bucket`] is deliberate, and load-bearing three ways:
///
/// - A capped scale leaves the crop rectangle larger than the unscaled source,
///   so it would have to **pad** — feeding synthetic borders into the VAE,
///   which is strictly worse than the upscaling it replaces.
/// - The pixel pipeline stays a pure function of `(image, bucket box)`, so
///   [`load_image_for_bucket`] needs no edit at all: the cover scale it
///   computes for a fitted box is `≤ 1` by construction.
/// - The latent cache key already carries `{w}x{h}`, so flipping the knob
///   needs **no fingerprint bump**. An image whose treatment changes gets a
///   strictly smaller box, hence a different filename; one whose treatment
///   does not keeps its box and correctly reuses its latent — and the
///   conditioning cache (stem-keyed) is untouched either way, so the 4B text
///   encoder never re-runs.
pub fn fit_bucket(bucket: Bucket, width: u32, height: u32) -> Bucket {
    fit_bucket_aligned(bucket, width, height, BUCKET_ALIGN)
}

/// [`fit_bucket`] on a grid of `align` pixels.
fn fit_bucket_aligned(bucket: Bucket, width: u32, height: u32, align: u32) -> Bucket {
    let scale = f64::max(
        bucket.width as f64 / width as f64,
        bucket.height as f64 / height as f64,
    );
    if scale <= 1.0 {
        return bucket;
    }
    Bucket {
        width: align_down(bucket.width as f64 / scale, align),
        height: align_down(bucket.height as f64 / scale, align),
    }
}

/// The bucket whose aspect ratio is nearest (in log space) to
/// `width × height`'s.
pub fn assign_bucket(buckets: &[Bucket], width: u32, height: u32) -> usize {
    let aspect = (width as f64 / height as f64).ln();
    buckets
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = (a.aspect().ln() - aspect).abs();
            let db = (b.aspect().ln() - aspect).abs();
            da.partial_cmp(&db).expect("finite aspects")
        })
        .expect("bucket set is non-empty")
        .0
}

/// One dataset entry: an image, its caption, and its assigned bucket.
#[derive(Debug, Clone)]
pub struct DatasetEntry {
    /// The image file.
    pub image_path: PathBuf,
    /// The caption (contents of the same-stem `.txt`, trimmed; empty when no
    /// caption file exists — an unconditional example).
    pub caption: String,
    /// Index into the bucket set.
    pub bucket: usize,
}

/// Image formats a user may expect to be trained on, but the scan skips.
const SKIPPED_EXTENSIONS: [&str; 10] = [
    "webp", "bmp", "gif", "tif", "tiff", "avif", "heic", "heif", "jxl", "jfif",
];

/// Whether `path` is an image in a format the scan skips, judged by extension.
pub(crate) fn is_skipped_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| SKIPPED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// The warning for images in `dir` that training skips because of their
/// format, or `None` when there are none. Lists the directory only.
pub(crate) fn skipped_images_warning(dir: &Path) -> Result<Option<String>> {
    let mut skipped = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading dataset directory {}", dir.display()))?
    {
        let path = entry?.path();
        if is_skipped_image(&path) {
            skipped.push(path);
        }
    }
    Ok(skipped_images_advisory(dir, &skipped))
}

/// The warning text for `skipped`, the images of `dir` in formats training
/// does not read, or `None` when there are none. Names at most three.
pub fn skipped_images_advisory(dir: &Path, skipped: &[PathBuf]) -> Option<String> {
    if skipped.is_empty() {
        return None;
    }
    Some(format!(
        "training skips {} in {}: only .png, .jpg and .jpeg files are read. Convert the skipped \
         files to train on them; `loractl captions check` lists them all",
        describe_skipped(skipped.to_vec()),
        dir.display()
    ))
}

/// `2 image(s) in other formats (a.webp, b.webp)`, naming at most three.
fn describe_skipped(mut skipped: Vec<PathBuf>) -> String {
    skipped.sort();
    let mut names: Vec<String> = skipped
        .iter()
        .take(3)
        .filter_map(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .collect();
    if skipped.len() > names.len() {
        names.push("…".into());
    }
    format!(
        "{} image(s) in other formats ({})",
        skipped.len(),
        names.join(", ")
    )
}

/// Whether the scan reads `path` as a training image, judged by extension.
pub(crate) fn is_dataset_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg"))
}

/// The trimmed contents of `image`'s same-stem `.txt`; `None` when there is no
/// such file.
pub(crate) fn read_caption(image: &Path) -> Result<Option<String>> {
    let path = image.with_extension("txt");
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(Some(text.trim().to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading caption {}", path.display())),
    }
}

/// One image of a dataset folder: its path, caption, width and height.
type ListedImage = (PathBuf, String, u32, u32);

/// Every training image directly in `dir`, in `read_dir` order, and the
/// images skipped for their format. Subdirectories are not entered.
fn list_images(dir: &Path) -> Result<(Vec<ListedImage>, Vec<PathBuf>)> {
    let mut images = Vec::new();
    let mut skipped = Vec::new();
    let read = std::fs::read_dir(dir)
        .with_context(|| format!("reading dataset directory {}", dir.display()))?;
    for entry in read {
        let path = entry?.path();
        if !is_dataset_image(&path) {
            if is_skipped_image(&path) {
                skipped.push(path);
            }
            continue;
        }
        let (width, height) = image::image_dimensions(&path)
            .with_context(|| format!("reading dimensions of {}", path.display()))?;
        let caption = read_caption(&path)?.unwrap_or_default();
        images.push((path, caption, width, height));
    }
    Ok((images, skipped))
}

/// The error for a dataset folder with nothing to train on. `what` names what
/// was looked for.
fn no_media_error(dir: &Path, what: &str, skipped: Vec<PathBuf>) -> anyhow::Error {
    let note = if skipped.is_empty() {
        String::new()
    } else {
        format!("; skipped {}", describe_skipped(skipped))
    };
    anyhow::anyhow!("no .png/.jpg/.jpeg {what} found in {}{note}", dir.display())
}

/// Scan a kohya-style dataset folder: every `.png`/`.jpg`/`.jpeg` image (with
/// an optional same-stem `.txt` caption), each assigned to its nearest
/// bucket. Sorted by filename for determinism. Errors when the folder holds
/// no images (fail fast — an empty dataset is a configuration mistake).
///
/// `buckets` is the generated set on entry and is taken by `&mut` because
/// `no_upscale` can **grow** it: an image smaller than its nearest bucket
/// gets a [`fit_bucket`]-derived box appended (deduplicated), which is what
/// keeps [`load_image_for_bucket`] from ever scaling up.
///
/// **The two passes are not a style choice.** Sorting happens *before* any
/// assignment because the moment the bucket set can grow during assignment,
/// bucket *indices* would depend on `read_dir` order — and
/// [`PreparedDataset::batches`] iterates buckets by index, so batch order
/// (which every pinned loss trajectory depends on) would become
/// filesystem-dependent. Assignment is a pure function, so this is
/// behavior-preserving with `no_upscale` off.
pub(crate) fn scan_dataset(
    dir: &Path,
    buckets: &mut Vec<Bucket>,
    no_upscale: bool,
) -> Result<Vec<DatasetEntry>> {
    // Pass 1: enumerate. No bucket is assigned here — `read_dir` order is
    // unspecified and must not reach any output.
    let (mut scanned, skipped) = list_images(dir)?;
    if scanned.is_empty() {
        return Err(no_media_error(dir, "images", skipped));
    }
    scanned.sort_by(|a, b| a.0.cmp(&b.0));

    // Pass 2: assign, in the sorted order. Nearest-aspect is always resolved
    // against the *generated* set — derived boxes are per-image consequences,
    // never candidates another image could be attracted to.
    let generated = buckets.len();
    let mut entries = Vec::with_capacity(scanned.len());
    for (image_path, caption, width, height) in scanned {
        let nearest = assign_bucket(&buckets[..generated], width, height);
        let bucket = if no_upscale {
            let fitted = fit_bucket(buckets[nearest], width, height);
            match buckets.iter().position(|b| *b == fitted) {
                Some(existing) => existing,
                None => {
                    buckets.push(fitted);
                    buckets.len() - 1
                }
            }
        } else {
            nearest
        };
        entries.push(DatasetEntry {
            image_path,
            caption,
            bucket,
        });
    }
    Ok(entries)
}

/// Decode an image, resize it cover-style to its bucket (preserving aspect,
/// so the shorter relative side fits exactly), center-crop the overflow, and
/// return it as **host-side CHW f32** in `[-1, 1]` (the VAE's input range),
/// laid out `data[c · height · width + y · width + x]` — exactly the buffer
/// [`load_image_for_bucket`] hands to `Tensor::from_data`.
///
/// Split out of the tensor constructor for #178 because this is the whole CPU
/// cost of the encode phase (decode + Lanczos3 resize + transpose), it touches
/// no backend, and it is a **pure function of `(file, bucket)`** — which is
/// what lets [`prepare_dataset`] run it across examples on rayon while the
/// GPU-bound encode stays strictly serial. Nothing here draws RNG (see the
/// module docs' residency section for why that matters).
///
/// ## Bit-identical to the pre-#178 serial path, by construction
///
/// Same decode, same filter at the same target size, same center-crop origin,
/// same `p / 127.5 − 1.0`. Two things changed, and neither touches a value:
///
/// - The crop is **read** by indexing the resized buffer at the crop origin,
///   rather than materializing `crop_imm(…).to_image()` — a second full-frame
///   allocation and copy of pixels that are then read exactly once.
/// - The transpose is **written** as three contiguous channel planes, filled
///   row by row, rather than recomputing `c · bh · bw + y · bw + x` per pixel
///   per channel — the least efficient possible form of a transpose, and the
///   one shape that defeats both the prefetcher and autovectorization.
///
/// That this stays exact is not a nicety. Cache keys cover
/// the source bytes and **never the decoded values**, so a resize or transpose
/// change invalidates nothing on disk: a shifted value would silently mix
/// old-algorithm and new-algorithm latents inside one adapter, with no error
/// anywhere. Pinned by `dataset_pipeline.rs`'s
/// `decode_is_bit_identical_to_the_serial_reference`, which keeps the old
/// loader verbatim as its oracle.
pub fn decode_image_for_bucket(path: &Path, bucket: Bucket) -> Result<Vec<f32>> {
    let (resized, ox, oy) = cover_resize(path, bucket)?;

    // HWC u8 → CHW f32 in [-1, 1], one contiguous plane per channel. The
    // crop is applied as an offset into the resized frame's raw samples
    // (`ImageBuffer` is row-major RGB with no padding, so the row for output
    // `y` starts at `((oy + y) · rw + ox) · 3`).
    let (bw, bh, rw) = (
        bucket.width as usize,
        bucket.height as usize,
        resized.width() as usize,
    );
    let raw = resized.as_raw();
    let mut data = vec![0.0f32; 3 * bh * bw];
    let (red, rest) = data.split_at_mut(bh * bw);
    let (green, blue) = rest.split_at_mut(bh * bw);
    for y in 0..bh {
        let start = ((oy + y) * rw + ox) * 3;
        let src = &raw[start..start + bw * 3];
        let row = y * bw..(y + 1) * bw;
        let red = &mut red[row.clone()];
        let green = &mut green[row.clone()];
        let blue = &mut blue[row];
        for (((px, r), g), b) in src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(red.iter_mut())
            .zip(green.iter_mut())
            .zip(blue.iter_mut())
        {
            *r = px[0] as f32 / 127.5 - 1.0;
            *g = px[1] as f32 / 127.5 - 1.0;
            *b = px[2] as f32 / 127.5 - 1.0;
        }
    }
    Ok(data)
}

/// Decode `path` and cover-resize it for `bucket`: the resized RGB8 frame, and
/// the origin `(x, y)` of the centered `bucket`-sized crop inside it.
fn cover_resize(path: &Path, bucket: Bucket) -> Result<(image::RgbImage, usize, usize)> {
    let img = image::open(path)
        .with_context(|| format!("decoding {}", path.display()))?
        .to_rgb8();
    let (w, h) = (img.width(), img.height());
    let (bw, bh) = (bucket.width, bucket.height);

    // Cover: scale so both dimensions reach the bucket, then center-crop.
    // `rw ≥ bw` and `rh ≥ bh` hold by construction (the scale is the max of
    // the two ratios and the resize rounds up), so the crop window is always
    // inside the resized frame.
    let scale = f64::max(bw as f64 / w as f64, bh as f64 / h as f64);
    let rw = (w as f64 * scale).ceil() as u32;
    let rh = (h as f64 * scale).ceil() as u32;
    let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::Lanczos3);
    Ok((resized, ((rw - bw) / 2) as usize, ((rh - bh) / 2) as usize))
}

/// Decode the frames of a clip for one bucket: host-side f32 laid out
/// `data[c · f · h · w + t · h · w + y · w + x]`, the `[3, f, h, w]` a video
/// VAE takes, in the `pixels` convention. Each frame is cover-resized and
/// center-cropped exactly as [`decode_image_for_bucket`] does it.
///
/// Frames decode in parallel, at most [`decode_window`] at a time, because
/// each in-flight decode also holds its RGB8 source and the resized frame. A
/// failing frame is reported at the lowest failing index. Draws no RNG.
pub fn decode_clip_for_bucket(
    frames: &[PathBuf],
    bucket: Bucket,
    pixels: PixelConvention,
) -> Result<Vec<f32>> {
    let (bw, bh) = (bucket.width as usize, bucket.height as usize);
    let plane = bw * bh;
    let table = pixels.table();
    let mut data = vec![0.0f32; 3 * frames.len() * plane];
    let (red, rest) = data.split_at_mut(frames.len() * plane);
    let (green, blue) = rest.split_at_mut(frames.len() * plane);
    let window = decode_window();
    let windows = frames
        .chunks(window)
        .zip(red.chunks_mut(window * plane))
        .zip(green.chunks_mut(window * plane))
        .zip(blue.chunks_mut(window * plane));
    for (((frames, red), green), blue) in windows {
        let decoded: Vec<Result<()>> = frames
            .par_iter()
            .zip(red.par_chunks_mut(plane))
            .zip(green.par_chunks_mut(plane))
            .zip(blue.par_chunks_mut(plane))
            .map(|(((path, red), green), blue)| {
                let (resized, ox, oy) = cover_resize(path, bucket)?;
                let rw = resized.width() as usize;
                let raw = resized.as_raw();
                for y in 0..bh {
                    let start = ((oy + y) * rw + ox) * 3;
                    let src = raw[start..start + bw * 3].as_chunks::<3>().0;
                    let row = y * bw..(y + 1) * bw;
                    for (i, px) in src.iter().enumerate() {
                        red[row.start + i] = table[0][px[0] as usize];
                        green[row.start + i] = table[1][px[1] as usize];
                        blue[row.start + i] = table[2][px[2] as usize];
                    }
                }
                Ok(())
            })
            .collect();
        decoded.into_iter().collect::<Result<()>>()?;
    }
    Ok(data)
}

/// Wrap a [`decode_image_for_bucket`] buffer as the `[1, 3, h, w]` tensor the
/// image encoder takes. The upload is the only backend-touching part of the
/// image path, which is why it is separated from the decode.
fn image_tensor(data: Vec<f32>, bucket: Bucket, device: &Device) -> Tensor<4> {
    let (bw, bh) = (bucket.width as usize, bucket.height as usize);
    Tensor::from_data(TensorData::new(data, [1, 3, bh, bw]), device)
}

/// [`decode_image_for_bucket`] uploaded to `device` as a `[1, 3, height,
/// width]` tensor — the whole image path in one call, for callers with no
/// reason to hold the host buffer.
pub fn load_image_for_bucket(path: &Path, bucket: Bucket, device: &Device) -> Result<Tensor<4>> {
    Ok(image_tensor(
        decode_image_for_bucket(path, bucket)?,
        bucket,
        device,
    ))
}

/// A cache-file tensor as raw values + shape.
type CachedTensor = (Vec<f32>, Vec<usize>);

/// FNV-1a (64-bit) over a string — the injective-enough suffix that keeps
/// distinct fingerprints from colliding after filename sanitization.
pub(crate) fn fnv1a64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in s.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Hex digits of SHA-256 kept in a cache file name (64 bits).
const HASH_LEN: usize = 16;

fn short_hash(hasher: Sha256) -> String {
    hasher.finalize()[..HASH_LEN / 2]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The cache-key hash of a caption (already trimmed by [`scan_dataset`]).
fn caption_hash(caption: &str) -> String {
    short_hash(Sha256::new_with_prefix(caption))
}

/// The cache-key hash of an image file's bytes, streamed so a scan never holds
/// a whole file.
fn image_hash(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).with_context(|| format!("hashing {}", path.display()))?;
    Ok(short_hash(hasher))
}

/// Read named f32 tensors from a cache file; `None` on a miss (and *only* on
/// `NotFound` — a present-but-corrupt file is an `Err`, never a silent
/// re-encode).
fn read_cache(path: &Path, names: &[&str]) -> Result<Option<Vec<CachedTensor>>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parsing cache file {}", path.display()))?;
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let view = st
            .tensor(name)
            .with_context(|| format!("cache file {} lacks '{name}'", path.display()))?;
        if view.dtype() != safetensors::Dtype::F32 {
            bail!("cache tensor '{name}' in {} is not F32", path.display());
        }
        let values: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.push((values, view.shape().to_vec()));
    }
    Ok(Some(out))
}

/// Like [`read_cache`], but a **missing file is an error**, not `None`.
///
/// This is the bail-on-miss contract at *step* granularity: a per-step read
/// has far more chances to miss than a single up-front pass, and every one of
/// them must be loud. Threading it through the type — `Result<Vec<_>>`, not
/// `Result<Option<Vec<_>>>` — is what keeps a future edit from quietly
/// treating a miss as "nothing to do".
fn read_cache_required(path: &Path, names: &[&str]) -> Result<Vec<CachedTensor>> {
    match read_cache(path, names)? {
        Some(tensors) => Ok(tensors),
        None => bail!(
            "cache file {} disappeared mid-run — the dataset must not change while training",
            path.display()
        ),
    }
}

/// Shapes for named f32 tensors **without reading their data**; `None` on a
/// miss, with the same `NotFound`-only rule as [`read_cache`].
///
/// The file is mmapped and only its header is parsed, so planning a 5000-image
/// dataset faults in a few KiB per entry rather than 5000 × 60 MiB of
/// conditioning payload (#175). Two properties come along for free:
/// `SafeTensors::read_metadata` validates `header + data == file length`, so a
/// **truncated** cache file is caught here, before the model loads; and the
/// dtype check stays exactly where [`read_cache`]'s is, so a non-F32 cache
/// file is rejected at plan time too.
///
/// `unsafe`: mmap's standard caveat — a file **shrinking** while it is mapped
/// raises SIGBUS on the next page touch, which `std::fs::read` (what this
/// replaced) cannot do. Two facts bound it, and the second is why
/// [`DatasetCache::write`] publishes by `rename`:
///
/// - **Within a process**, no cache file is ever mapped and written at the
///   same time. [`prepare_dataset`] calls this from its decode pre-pass, in
///   the same loop that writes — but each entry's paths are unique to that
///   entry and each is mapped strictly *before* it is written, never
///   concurrently. (`plan_dataset` writes nothing at all.)
/// - **Across processes**, two runs over one dataset directory share cache
///   filenames byte-for-byte (the fingerprint is encoder identity, not run
///   identity), so a sweep started with a cold cache used to be able to
///   truncate a file another run had mapped. `write` therefore serializes to
///   a temp file and renames into place: a cache file is only ever created
///   whole and replaced atomically, so it never shrinks under a mapping.
///
/// (A header-only `read` is not an alternative: `read_metadata` rejects a
/// prefix, by the very length check that makes it useful.)
fn read_cache_shapes(path: &Path, names: &[&str]) -> Result<Option<Vec<Vec<usize>>>> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mmapping {}", path.display()))?;
    let (_, meta) = safetensors::SafeTensors::read_metadata(&mmap)
        .with_context(|| format!("parsing cache file {}", path.display()))?;
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let info = meta
            .info(name)
            .with_context(|| format!("cache file {} lacks '{name}'", path.display()))?;
        if info.dtype != safetensors::Dtype::F32 {
            bail!("cache tensor '{name}' in {} is not F32", path.display());
        }
        out.push(info.shape.clone());
    }
    Ok(Some(out))
}

/// A cached tensor's shape as a fixed-rank array. Rank is checked at **plan**
/// time (it used to be checked per load), so a wrong-rank cache file fails
/// before the MMDiT is loaded rather than at the first step.
fn ranked<const N: usize>(shape: &[usize], name: &str, path: &Path) -> Result<[usize; N]> {
    shape.try_into().map_err(|_| {
        anyhow::anyhow!(
            "cached '{name}' in {} is rank-{}, expected rank-{N}",
            path.display(),
            shape.len()
        )
    })
}

/// The planned-vs-found shape check every load runs.
///
/// The plan records what each cache file contained when the run started; a
/// file rewritten *since* then is a different training example wearing the
/// same name. The previous design could not detect that at all — it read
/// whatever was on disk and trained on it. Cheap (two slice compares per
/// tensor) and the only guard against a silently swapped example.
fn check_shape(path: &Path, name: &str, planned: &[usize], found: &[usize]) -> Result<()> {
    if planned != found {
        bail!(
            "cache file {} changed since the run was planned: '{name}' was {planned:?}, \
             is now {found:?} — the dataset must not change while training",
            path.display()
        );
    }
    Ok(())
}

/// The on-disk latent/conditioning cache (see the module docs for layout).
///
/// Owns key derivation and writing only; reads are the free functions above,
/// because [`PreparedDataset`] holds resolved paths and must be able to load
/// from them without carrying a cache handle (and therefore a fingerprint it
/// could disagree with).
struct DatasetCache {
    dir: PathBuf,
    fingerprint: String,
}

impl DatasetCache {
    fn new(dataset_dir: &Path, fingerprint: &str) -> Result<Self> {
        let dir = dataset_dir.join(".loractl-cache");
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("creating cache dir {}", dir.display()))?;
        // Filename-safe AND injective: a readable sanitized prefix plus an
        // FNV-1a hash of the RAW fingerprint, so fingerprints differing only
        // in sanitized-away characters ("qwen_vae.f8" vs "qwen-vae+f8", both
        // sanitizing to "qwen-vae-f8") cannot serve each other's cache.
        let sanitized: String = fingerprint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let fingerprint = format!("{sanitized}-{:016x}", fnv1a64(fingerprint));
        Ok(Self { dir, fingerprint })
    }

    fn latent_path(&self, file_name: &str, bucket: Bucket, hash: &str) -> PathBuf {
        self.dir.join(format!(
            "{file_name}.{}x{}.{hash}.{}.latent.safetensors",
            bucket.width, bucket.height, self.fingerprint
        ))
    }

    /// A clip-path latent: the bucket segment carries the frame count, so no
    /// name here equals a [`Self::latent_path`], whatever the fingerprint.
    fn clip_latent_path(&self, name: &str, bucket: ClipBucket, hash: &str) -> PathBuf {
        self.dir.join(format!(
            "{name}.{}x{}x{}.{hash}.{}.latent.safetensors",
            bucket.width, bucket.height, bucket.frames, self.fingerprint
        ))
    }

    fn cond_path(&self, stem: &str, hash: &str) -> PathBuf {
        self.dir.join(format!(
            "{stem}.{hash}.{}.cond.safetensors",
            self.fingerprint
        ))
    }

    /// The one shared empty-caption conditioning (#219). See the module docs
    /// for why this name cannot collide with a [`Self::cond_path`].
    fn empty_cond_path(&self) -> PathBuf {
        self.dir
            .join(format!("{}.empty.cond.safetensors", self.fingerprint))
    }

    /// One tag-dropout variant of a caption (#220). `hash` is the full
    /// caption's.
    fn variant_path(&self, stem: &str, hash: &str, text: &str) -> PathBuf {
        self.dir.join(format!(
            "{stem}.{hash}.{}.{}.tagdrop.safetensors",
            self.fingerprint,
            caption_hash(text)
        ))
    }

    /// Write one cache file **atomically**: serialize to a per-process temp
    /// name in the same directory, then `rename` into place.
    ///
    /// Without that, an interrupted run could leave a short-but-present file
    /// that the next run reads as a hit, and a *concurrent* run over the same
    /// dataset directory could truncate a file this process has mmapped, which
    /// is a SIGBUS rather than an error. `rename` within one directory is
    /// atomic, so a cache file is only ever absent or complete.
    fn write(&self, path: &Path, tensors: Vec<(&str, OwnedF32Tensor)>) -> Result<()> {
        let views: Vec<(&str, &OwnedF32Tensor)> = tensors.iter().map(|(k, t)| (*k, t)).collect();
        // Per-process temp name: two concurrent runs must not share the
        // staging file either, or the rename would publish a torn one.
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        with_ordinary_mode(&tmp, |tmp| {
            Ok(safetensors::serialize_to_file(views, None, tmp)?)
        })
        .with_context(|| format!("writing cache file {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("publishing cache file {}", path.display()))
    }
}

/// One prepared example, **loaded**: cached tensors plus its bucket,
/// batchable with any other example from the same bucket.
///
/// Produced on demand by [`PreparedDataset::load_item`]; nothing retains one
/// for longer than a step. The plan-side counterpart is [`CachedItem`].
pub struct PreparedItem {
    /// Normalized VAE latent `[1, z, h', w']`.
    pub latent: Tensor<4>,
    /// Conditioning stack `[1, s, n, d]`.
    pub conditioning: Tensor<4>,
    /// The conditioning key mask `[1, s]` (0/1).
    pub mask: Tensor<2, Int>,
    /// Index into [`PreparedDataset::buckets`].
    pub bucket: usize,
}

/// One prepared example, **planned**: *where* its cached tensors live and
/// what shape they are. Deliberately holds no tensor — see the module docs'
/// residency section.
///
/// The recorded shapes are not redundant with the files: they are the plan's
/// record of what each file contained when the run started, which is what
/// makes a mid-run rewrite detectable ([`check_shape`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedItem {
    /// The `*.latent.safetensors` file holding `"latent"`.
    pub latent_path: PathBuf,
    /// The `*.cond.safetensors` file holding `"conditioning"` + `"mask"`.
    pub cond_path: PathBuf,
    /// `[1, z, h', w']`.
    pub latent_shape: [usize; 4],
    /// `[1, s, n, d]`.
    pub cond_shape: [usize; 4],
    /// `[1, s]`.
    pub mask_shape: [usize; 2],
    /// Conditioning file of each tag-dropout variant (#220), same shapes as
    /// [`Self::cond_path`]'s. Empty when `caption_tag_dropout_rate` is `0`.
    pub variants: Vec<PathBuf>,
    /// Index into [`PreparedDataset::buckets`].
    pub bucket: usize,
}

/// The prepared dataset: a **plan** over the on-disk cache.
///
/// It holds no tensor on purpose (#175) — see the module docs.
#[derive(Debug, Clone)]
pub struct PreparedDataset {
    /// One entry per training image, in scan order.
    pub items: Vec<CachedItem>,
    /// The bucket set the items reference.
    pub buckets: Vec<Bucket>,
    /// The scan that produced [`Self::items`], index-for-index — captions and
    /// bucket assignments kept alongside the cache plan so the adapter's
    /// `ss_tag_frequency`/`ss_bucket_info` metadata
    /// ([`crate::metadata`]) describes the data this run actually consumed,
    /// rather than a second scan of a folder that may have changed since.
    pub entries: Vec<DatasetEntry>,
    /// The shared empty-caption conditioning, present exactly when the run was
    /// planned with `caption_dropout_rate > 0` (#219).
    pub empty_conditioning: Option<EmptyConditioning>,
    /// One hash over every image's file name, bytes and caption (#296).
    /// Editing a caption, replacing an image or adding one changes it; the
    /// order files were created in does not. Settings such as the resolution
    /// are not part of it.
    pub content_hash: String,
}

/// Where the shared empty-caption conditioning lives (#219) — the plan-side
/// record of the one extra cache file caption dropout needs. Holds no tensor,
/// like [`CachedItem`], and for the same reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmptyConditioning {
    /// The `*.empty.cond.safetensors` file holding `"conditioning"` + `"mask"`.
    pub path: PathBuf,
    /// `[1, s, n, d]` — must equal every item's, or a mixed batch could not
    /// be concatenated ([`plan_dataset`] enforces it).
    pub cond_shape: [usize; 4],
    /// `[1, s]`.
    pub mask_shape: [usize; 2],
}

/// Which conditioning a row of a batch trains against.
///
/// Every choice selects a cached file; none builds conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConditioningChoice {
    /// The example's own cached caption conditioning.
    Cached,
    /// The shared empty-caption conditioning (an unconditional example).
    Empty,
    /// The example's own caption with some tags dropped (#220): an index into
    /// [`CachedItem::variants`].
    Variant(u32),
}

/// The per-row substitution hook of [`PreparedDataset::load_batch_with`].
///
/// `step` is the 1-based **global** step and `row` the position within the
/// batch. A policy that is a pure function of those two (plus its own
/// construction-time constants) is what makes a resumed run reproduce the
/// original run's choices; [`CaptionDropout`] and
/// [`CaptionPolicy`](crate::tag_dropout::CaptionPolicy) are.
pub trait ConditioningPolicy {
    /// Which conditioning row `row` of step `step`'s batch uses.
    fn choose(&self, step: u64, row: usize) -> ConditioningChoice;
}

/// Whole-caption dropout (#219): [`ConditioningChoice::Empty`] with probability
/// `rate`, independently per `(step, row)`.
///
/// The generator is a counter-mode hash of `(seed, step, row)` — SplitMix64's
/// finalizer chained over the three — so it has **no state**: nothing to
/// advance, nothing to checkpoint, and no call order that could make a resumed
/// run diverge. It is host-side and entirely separate from the burn backend's
/// RNG (`Device::seed`), whose stream decides where every lazily-initialized `Param`
/// materializes; drawing from that stream here would silently change
/// frozen-base values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptionDropout {
    rate: f32,
    seed: u64,
}

/// Domain separator, so this generator's stream is unrelated to any other use
/// of the run seed.
const DROPOUT_DOMAIN: u64 = 0x6361_7074_696f_6e64; // "caption d"

/// One step of splitmix64: a bijective mix of `z`.
pub(crate) fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl CaptionDropout {
    /// A dropout policy. `rate` must be a probability in `[0, 1]` (NaN is
    /// rejected); `seed` is the run seed.
    pub fn new(rate: f32, seed: u64) -> Result<Self> {
        if !(0.0..=1.0).contains(&rate) {
            bail!("caption dropout rate = {rate} must be a probability in [0, 1]");
        }
        Ok(Self { rate, seed })
    }

    /// The policy for a run, or `None` when the rate is `0.0` — in which case
    /// the caller takes the plain [`PreparedDataset::load_batch`] path and
    /// nothing is drawn at all.
    pub fn from_config(config: &DatasetConfig, seed: u64) -> Result<Option<Self>> {
        config.validate()?;
        if config.caption_dropout_rate > 0.0 {
            Ok(Some(Self::new(config.caption_dropout_rate, seed)?))
        } else {
            Ok(None)
        }
    }

    /// The configured per-example drop probability.
    pub fn rate(&self) -> f32 {
        self.rate
    }

    /// Uniform in `[0, 1)`, a pure function of `(seed, step, row)`.
    fn uniform(&self, step: u64, row: usize) -> f64 {
        let h = splitmix64(DROPOUT_DOMAIN ^ self.seed);
        let h = splitmix64(h ^ step);
        let h = splitmix64(h ^ row as u64);
        (h >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// How many batch rows a [`CaptionDropout`] substitutes over a step range
/// (#251): the figure a run reports so the observed rate can be checked
/// against the configured one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DropoutTally {
    /// Rows that took the empty-caption conditioning.
    pub dropped: u64,
    /// All rows the range trains on.
    pub rows: u64,
}

impl DropoutTally {
    /// `dropped / rows`, or `0.0` for an empty range.
    pub fn fraction(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            self.dropped as f64 / self.rows as f64
        }
    }
}

impl CaptionDropout {
    /// The rows this policy substitutes over global `steps`, batched as the
    /// step loop batches them ([`plan_for_step`]). The policy is a pure
    /// function of `(seed, step, row)`, so this is exactly what
    /// [`PreparedDataset::load_batch_with`] will swap, not an estimate.
    pub fn tally(&self, plans: &[BatchPlan], steps: RangeInclusive<u64>) -> DropoutTally {
        let mut tally = DropoutTally::default();
        if plans.is_empty() {
            return tally;
        }
        for step in steps {
            for row in 0..plan_for_step(plans, step).items.len() {
                tally.rows += 1;
                if self.choose(step, row) == ConditioningChoice::Empty {
                    tally.dropped += 1;
                }
            }
        }
        tally
    }
}

/// The plan the step loop trains on at 1-based global `step`: round-robin
/// over `plans`, so a resumed run lands on the same batch the uninterrupted
/// run would have. Panics on an empty `plans` (the trainer refuses one first).
pub fn plan_for_step(plans: &[BatchPlan], step: u64) -> &BatchPlan {
    &plans[((step.max(1) - 1) as usize) % plans.len()]
}

impl ConditioningPolicy for CaptionDropout {
    fn choose(&self, step: u64, row: usize) -> ConditioningChoice {
        // Rate 0 computes no draw at all (rather than computing one that can
        // never be below 0): "draws nothing" is the property worth pinning.
        if self.rate > 0.0 && self.uniform(step, row) < f64::from(self.rate) {
            ConditioningChoice::Empty
        } else {
            ConditioningChoice::Cached
        }
    }
}

/// Which items make up one batch, and from which bucket.
///
/// A plan rather than tensors: the step loop turns exactly one of these into
/// device memory at a time via [`PreparedDataset::load_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    /// Index into [`PreparedDataset::buckets`] — every item shares it.
    pub bucket: usize,
    /// Indices into [`PreparedDataset::items`], in scan order.
    pub items: Vec<usize>,
}

/// One training batch: same-bucket examples concatenated on the batch dim.
pub struct DatasetBatch {
    /// Latents `[b, z, h', w']`.
    pub latents: Tensor<4>,
    /// Conditioning `[b, s, n, d]`.
    pub conditioning: Tensor<4>,
    /// Conditioning mask `[b, s]`.
    pub mask: Tensor<2, Int>,
}

impl PreparedDataset {
    /// Group items per bucket and chunk into batches of at most
    /// `batch_size`. Batches never mix buckets (shapes differ across
    /// buckets); the final chunk of a bucket may be smaller.
    ///
    /// Returns **plans**, not tensors — but `batches().len()` still means
    /// exactly what it did, including as the exported
    /// `ss_num_batches_per_epoch`.
    ///
    /// `batch_size == 0` asserts rather than errors: it is a caller bug, not
    /// user input (the trainer pre-clamps with `.max(1)`).
    pub fn batches(&self, batch_size: usize) -> Vec<BatchPlan> {
        assert!(batch_size > 0, "batch_size must be positive");
        let mut batches = Vec::new();
        for bucket in 0..self.buckets.len() {
            let indices: Vec<usize> = (0..self.items.len())
                .filter(|&i| self.items[i].bucket == bucket)
                .collect();
            for chunk in indices.chunks(batch_size) {
                batches.push(BatchPlan {
                    bucket,
                    items: chunk.to_vec(),
                });
            }
        }
        batches
    }

    /// Read one item's cached tensors and upload them to `device`.
    ///
    /// Every file must be present and must still hold the shape the plan
    /// recorded; both failures are hard errors naming the file (see
    /// [`read_cache_required`] and [`check_shape`]).
    ///
    /// **Draws no RNG and never seeds the device** — `Tensor::from_data` and
    /// `.int()` draw none, which is what keeps every pinned loss trajectory
    /// bit-identical now that loading happens inside the step loop. Do not
    /// add a shuffle, a random crop, or a jitter here.
    pub fn load_item(&self, index: usize, device: &Device) -> Result<PreparedItem> {
        let item = self.items.get(index).with_context(|| {
            format!(
                "dataset item {index} is out of range ({} items)",
                self.items.len()
            )
        })?;

        let latent = load_latent(item, device)?;
        let (conditioning, mask) =
            load_conditioning(&item.cond_path, &item.cond_shape, &item.mask_shape, device)?;
        Ok(PreparedItem {
            latent,
            conditioning,
            mask,
            bucket: item.bucket,
        })
    }

    /// Read one batch's items and concatenate them on the batch dim. Rows
    /// stay in the plan's order, latent paired with conditioning paired with
    /// mask. Draws no RNG — see [`Self::load_item`].
    pub fn load_batch(&self, plan: &BatchPlan, device: &Device) -> Result<DatasetBatch> {
        self.assemble_batch(plan, device, |_| ConditioningChoice::Cached)
    }

    /// [`Self::load_batch`], with `policy` choosing each row's conditioning
    /// (#219). `step` is the 1-based **global** step, which is what makes a
    /// resumed run's choices reproduce the original's.
    ///
    /// A [`ConditioningChoice::Empty`] row skips reading that item's own
    /// conditioning file entirely and takes the shared empty entry (read once
    /// per batch, however many rows use it). The latent is always the item's.
    /// Errors if the policy asks for an empty row but the dataset was planned
    /// without one — i.e. `caption_dropout_rate` was `0` at plan time.
    ///
    /// Draws nothing from the burn RNG and never seeds the device; whatever
    /// randomness the policy has is its own.
    pub fn load_batch_with(
        &self,
        plan: &BatchPlan,
        step: u64,
        policy: &dyn ConditioningPolicy,
        device: &Device,
    ) -> Result<DatasetBatch> {
        self.assemble_batch(plan, device, |row| policy.choose(step, row))
    }

    fn assemble_batch(
        &self,
        plan: &BatchPlan,
        device: &Device,
        choose: impl Fn(usize) -> ConditioningChoice,
    ) -> Result<DatasetBatch> {
        if plan.items.is_empty() {
            // `batches()` never emits one, but this is a `pub` entry point and
            // `Tensor::cat` panics on an empty list.
            bail!("empty batch plan for bucket {}", plan.bucket);
        }
        let mut latents = Vec::with_capacity(plan.items.len());
        let mut conditioning = Vec::with_capacity(plan.items.len());
        let mut masks = Vec::with_capacity(plan.items.len());
        // Read lazily and at most once per batch.
        let mut empty: Option<(Tensor<4>, Tensor<2, Int>)> = None;
        for (row, &index) in plan.items.iter().enumerate() {
            let item = self.items.get(index).with_context(|| {
                format!(
                    "dataset item {index} is out of range ({} items)",
                    self.items.len()
                )
            })?;
            latents.push(load_latent(item, device)?);
            match choose(row) {
                ConditioningChoice::Cached => {
                    let (cond, mask) = load_conditioning(
                        &item.cond_path,
                        &item.cond_shape,
                        &item.mask_shape,
                        device,
                    )?;
                    conditioning.push(cond);
                    masks.push(mask);
                }
                ConditioningChoice::Empty => {
                    if empty.is_none() {
                        let planned = self.empty_conditioning.as_ref().context(
                            "the batch asked for the empty-caption conditioning, but the dataset \
                             was planned without one (dataset.caption_dropout_rate was 0 at plan \
                             time)",
                        )?;
                        empty = Some(load_conditioning(
                            &planned.path,
                            &planned.cond_shape,
                            &planned.mask_shape,
                            device,
                        )?);
                    }
                    let (cond, mask) = empty.as_ref().expect("just loaded");
                    conditioning.push(cond.clone());
                    masks.push(mask.clone());
                }
                ConditioningChoice::Variant(variant) => {
                    let path = item.variants.get(variant as usize).with_context(|| {
                        format!(
                            "the batch asked for tag-dropout variant {variant}, but the dataset was \
                             planned with {} (dataset.caption_tag_dropout_*)",
                            item.variants.len()
                        )
                    })?;
                    let (cond, mask) =
                        load_conditioning(path, &item.cond_shape, &item.mask_shape, device)?;
                    conditioning.push(cond);
                    masks.push(mask);
                }
            }
        }
        Ok(DatasetBatch {
            latents: crate::compute::cat(latents, 0),
            conditioning: crate::compute::cat(conditioning, 0),
            // compute::cat is float-only; the masks are 0/1, so the round trip is exact.
            mask: crate::compute::cat(masks.into_iter().map(|m| m.float()).collect(), 0).int(),
        })
    }
}

/// Read and upload one item's latent, checking it against the plan.
fn load_latent(item: &CachedItem, device: &Device) -> Result<Tensor<4>> {
    read_latent(&item.latent_path, &item.latent_shape, device)
}

/// Read and upload the latent at `path`, checking it against the planned shape.
fn read_latent<const D: usize>(
    path: &Path,
    planned: &[usize; D],
    device: &Device,
) -> Result<Tensor<D>> {
    let mut cached = read_cache_required(path, &["latent"])?;
    let (values, shape) = cached.remove(0);
    check_shape(path, "latent", planned, &shape)?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

/// Read and upload one conditioning file (an item's, or the shared empty one),
/// checking it against the planned shapes.
///
/// The mask rides inside the conditioning file (the cache is single-dtype, so
/// it is stored as f32 0/1 and converted back here).
fn load_conditioning(
    path: &Path,
    planned_cond: &[usize; 4],
    planned_mask: &[usize; 2],
    device: &Device,
) -> Result<(Tensor<4>, Tensor<2, Int>)> {
    let mut cached = read_cache_required(path, &["conditioning", "mask"])?;
    let (mask_values, mask_shape) = cached.remove(1);
    let (cond_values, cond_shape) = cached.remove(0);
    check_shape(path, "conditioning", planned_cond, &cond_shape)?;
    check_shape(path, "mask", planned_mask, &mask_shape)?;
    let conditioning = Tensor::from_data(TensorData::new(cond_values, cond_shape), device);
    let mask = Tensor::<2>::from_data(TensorData::new(mask_values, mask_shape), device).int();
    Ok((conditioning, mask))
}

/// One progress report from [`prepare_dataset`], emitted **before** each
/// entry is processed, and before each tag-dropout variant it has to encode.
///
/// Deliberately not a [`TrainEvent`](crate::TrainEvent): this module's job is
/// files → buckets → cache → batches, and it stays decoupled from the event
/// stream (see the module docs). The trainer maps these to
/// [`TrainEvent::Phase`](crate::TrainEvent::Phase).
///
/// It is emitted *before* the work because the work is the slow part: on the
/// real 4B text encoder a single cache miss costs minutes, so a report that
/// arrived afterwards would name the entry the operator already waited for.
#[derive(Debug, Clone, Copy)]
pub struct DatasetProgress<'a> {
    /// Entries fully processed before this one (0-based index of this entry).
    pub done: usize,
    /// Total entries in the dataset scan.
    pub total: usize,
    /// File name of the entry about to be processed.
    pub name: &'a str,
    /// `true` when both this entry's latent and conditioning are already
    /// cached, so processing it is a pair of disk reads rather than an encode.
    /// Missing tag-dropout variants are reported separately, below.
    pub cached: bool,
    /// `Some(k)` when the work is encoding tag-dropout variant `k` of this
    /// entry's caption (#220), reported only on a miss.
    pub variant: Option<u32>,
}

/// One entry's cache coordinates — derived identically by [`prepare_dataset`]
/// and [`plan_dataset`], so the two can never disagree about where a file is.
struct EntryPaths<'a> {
    file_name: &'a str,
    stem: &'a str,
    /// The image's content hash, as keyed into `latent`.
    image_hash: String,
    /// The caption's content hash, as keyed into `cond`.
    caption_hash: String,
    latent: PathBuf,
    cond: PathBuf,
}

/// Resolve one entry's cache paths.
///
/// The latent keys on the **full file name**: `a.png` and `a.jpg` share a stem
/// (and thus a caption — the kohya convention keys captions by stem, so the
/// conditioning file sharing below is correct) but are different pixels, so
/// their latents must not collide.
fn entry_paths<'a>(
    entry: &'a DatasetEntry,
    bucket: Bucket,
    cache: &DatasetCache,
) -> Result<EntryPaths<'a>> {
    let file_name = entry
        .image_path
        .file_name()
        .and_then(|s| s.to_str())
        .with_context(|| format!("non-UTF-8 image name {}", entry.image_path.display()))?;
    let stem = file_stem(entry)?;
    let image_hash = image_hash(&entry.image_path)?;
    let caption_hash = caption_hash(&entry.caption);
    Ok(EntryPaths {
        file_name,
        stem,
        latent: cache.latent_path(file_name, bucket, &image_hash),
        cond: cache.cond_path(stem, &caption_hash),
        image_hash,
        caption_hash,
    })
}

/// [`PreparedDataset::content_hash`], from the per-file hashes the cache keys
/// already needed.
///
/// A file name cannot hold a NUL and the two hashes have a fixed length, so no
/// two datasets feed the hasher the same bytes.
fn content_hash(paths: &[EntryPaths<'_>]) -> String {
    hash_files(
        paths
            .iter()
            .map(|p| (p.file_name, &p.image_hash, &p.caption_hash))
            .collect(),
    )
}

/// One hash over `(name, media hash, caption hash)` of every entry, in name
/// order.
fn hash_files(mut files: Vec<(&str, &String, &String)>) -> String {
    files.sort_unstable();
    let mut hasher = Sha256::new();
    for (name, image, caption) in files {
        hasher.update(format!("{name}\0{image}\0{caption}\0"));
    }
    short_hash(hasher)
}

/// One tag-dropout variant of an entry's caption (#220).
struct Variant {
    path: PathBuf,
    /// What to encode on a miss; `None` when the file is the caption's own
    /// entry, which is handled before its variants.
    text: Option<String>,
}

/// Every tag-dropout variant of one entry, derived identically by
/// [`prepare_dataset`] and [`plan_dataset`]. Empty at rate `0`.
fn entry_variants(
    entry: &DatasetEntry,
    stem: &str,
    cache: &DatasetCache,
    config: &DatasetConfig,
) -> Vec<Variant> {
    if config.caption_tag_dropout_rate <= 0.0 {
        return Vec::new();
    }
    let hash = caption_hash(&entry.caption);
    (0..config.caption_tag_dropout_variants)
        .map(|variant| {
            let text = tag_variant(
                &entry.caption,
                stem,
                variant,
                config.caption_tag_dropout_rate,
                config.caption_keep_tags,
            );
            let path = match text.as_deref() {
                None => cache.cond_path(stem, &hash),
                Some("") => cache.empty_cond_path(),
                Some(text) => cache.variant_path(stem, &hash, text),
            };
            Variant { path, text }
        })
        .collect()
}

/// Refuse a tag-dropout rate that no caption can act on: training would run as
/// if the knob were off.
fn check_tags_droppable(entries: &[DatasetEntry], config: &DatasetConfig) -> Result<usize> {
    let droppable = entries
        .iter()
        .filter(|e| has_droppable_tags(&e.caption, config.caption_keep_tags))
        .count();
    if config.caption_tag_dropout_rate > 0.0 && droppable == 0 {
        bail!(
            "dataset.caption_tag_dropout_rate = {} has nothing to drop: no caption in {} has \
             more than dataset.caption_keep_tags = {} comma-separated tag(s)",
            config.caption_tag_dropout_rate,
            config.path.display(),
            config.caption_keep_tags
        );
    }
    Ok(droppable)
}

/// What tag dropout will cost a run, known before anything is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagDropoutCost {
    /// Images in the dataset.
    pub images: usize,
    /// Images whose caption has a tag that can be dropped.
    pub droppable: usize,
    /// Distinct shortened captions across the dataset. `0` when no draw dropped
    /// anything, which a low rate can do.
    pub subsets: usize,
    /// Variant encodes missing from the cache.
    pub encodes: usize,
}

/// The [`TagDropoutCost`] of `config`, or `None` at rate `0`. Reads image
/// headers and captions only.
pub fn tag_dropout_cost(
    config: &DatasetConfig,
    fingerprint: &str,
) -> Result<Option<TagDropoutCost>> {
    config.validate()?;
    if config.caption_tag_dropout_rate <= 0.0 {
        return Ok(None);
    }
    let mut buckets = bucket_set(config)?;
    let entries = scan_dataset(&config.path, &mut buckets, config.no_upscale)?;
    let cache = DatasetCache::new(&config.path, fingerprint)?;
    let droppable = check_tags_droppable(&entries, config)?;
    let mut subsets = HashSet::new();
    for entry in &entries {
        let variants = entry_variants(entry, file_stem(entry)?, &cache, config);
        subsets.extend(
            variants
                .into_iter()
                .filter(|v| v.text.is_some())
                .map(|v| v.path),
        );
    }
    Ok(Some(TagDropoutCost {
        images: entries.len(),
        droppable,
        subsets: subsets.len(),
        encodes: subsets.iter().filter(|path| !path.is_file()).count(),
    }))
}

/// How many of the configured tag-dropout variants a run of `steps` total steps
/// trains on: one per epoch, so a short run needs fewer. Never below the two
/// [`DatasetConfig::validate`] requires. Choices are unchanged, because a
/// variant does not depend on the count.
pub fn reachable_tag_variants(config: &DatasetConfig, steps: u64) -> Result<u32> {
    config.validate()?;
    let mut buckets = bucket_set(config)?;
    let entries = scan_dataset(&config.path, &mut buckets, config.no_upscale)?;
    let mut occupancy = vec![0usize; buckets.len()];
    for entry in &entries {
        occupancy[entry.bucket] += 1;
    }
    let batches: usize = occupancy
        .iter()
        .map(|n| n.div_ceil(config.batch_size as usize))
        .sum();
    let epochs = steps.div_ceil(batches.max(1) as u64);
    Ok(epochs
        .clamp(2, u64::from(config.caption_tag_dropout_variants.max(2)))
        .try_into()
        .expect("at most the configured u32"))
}

/// The stem an entry's captions are keyed by.
fn file_stem(entry: &DatasetEntry) -> Result<&str> {
    entry
        .image_path
        .file_stem()
        .and_then(|s| s.to_str())
        .with_context(|| format!("non-UTF-8 image name {}", entry.image_path.display()))
}

/// [`entry_paths`] for every entry, in scan order. Parallel because each one
/// reads its whole image; the first failing entry's error is the one returned.
fn all_entry_paths<'a>(
    entries: &'a [DatasetEntry],
    buckets: &[Bucket],
    cache: &DatasetCache,
) -> Result<Vec<EntryPaths<'a>>> {
    entries
        .par_iter()
        .map(|entry| entry_paths(entry, buckets[entry.bucket], cache))
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// Cache files under `dataset_dir` that no current image or caption maps to:
/// entries superseded by an edit, entries for removed files, and entries
/// written before names carried a content hash. Sorted.
///
/// Entries for other fingerprints and bucket shapes are **kept** while their
/// content is current, since another config over the same dataset may use them.
/// A run still training on superseded entries fails if they are deleted.
///
/// A frame directory's entries (#204) are judged the same way: its latent is
/// current while the frames it was encoded from are still the directory's
/// first ones, its conditioning while `<directory>.txt` is unchanged.
/// Subdirectories are read only when the cache holds a clip-pipeline latent.
///
/// A folder with no image is an error, unless the cache holds a latent of one
/// of its frame directories: images that are missing by mistake must not make
/// their whole cache stale.
pub fn stale_cache_files(dataset_dir: &Path) -> Result<Vec<PathBuf>> {
    let (images, skipped) = list_images(dataset_dir)?;
    let cache_dir = dataset_dir.join(".loractl-cache");
    let cached: Vec<PathBuf> = match std::fs::read_dir(&cache_dir) {
        Ok(read) => read
            .map(|file| Ok(file?.path()))
            .collect::<Result<_>>()
            .with_context(|| format!("reading {}", cache_dir.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", cache_dir.display())),
    };
    let clip_sources: HashSet<&str> = cached
        .iter()
        .filter_map(|path| clip_latent_key(path.file_name()?.to_str()?))
        .map(|(source, _, _)| source)
        .collect();
    // Frame directories (#204), by name. Read leniently: whatever else a
    // subdirectory holds, its numbered frames are what a clip entry hashed.
    let mut clips: HashMap<String, (Vec<PathBuf>, String)> = HashMap::new();
    if !clip_sources.is_empty() {
        for directory in frame_directories(dataset_dir)? {
            let frames = numbered_frames(&directory)?;
            if let (Some(name), false) = (
                directory.file_name().and_then(|s| s.to_str()),
                frames.is_empty(),
            ) {
                let frames = frames.into_iter().map(|(_, _, path)| path).collect();
                clips.insert(name.to_string(), (frames, read_clip_caption(&directory)?));
            }
        }
    }
    if images.is_empty()
        && !clips
            .keys()
            .any(|name| clip_sources.contains(name.as_str()))
    {
        return Err(no_media_error(dataset_dir, "images", skipped));
    }
    let entries: Vec<(PathBuf, String)> = images
        .into_iter()
        .map(|(path, caption, _, _)| (path, caption))
        .collect();

    let mut live = entries
        .par_iter()
        .map(|(image_path, caption)| {
            let name = |part: Option<&std::ffi::OsStr>| {
                part.and_then(|s| s.to_str())
                    .map(str::to_string)
                    .with_context(|| format!("non-UTF-8 image name {}", image_path.display()))
            };
            Ok([
                (name(image_path.file_name())?, image_hash(image_path)?),
                (name(image_path.file_stem())?, caption_hash(caption)),
            ])
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<HashSet<_>>();
    // A clip's caption entries are keyed by its directory name.
    live.extend(
        clips
            .iter()
            .map(|(name, (_, caption))| (name.clone(), caption_hash(caption))),
    );

    // The hash of a clip's first `frames` frames, once per length.
    let mut clip_hashes: HashMap<(String, usize), Option<String>> = HashMap::new();
    let mut stale = Vec::new();
    for path in &cached {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let is_stale = match clip_latent_key(name) {
            // A frame directory's latent is live while the frames it was
            // encoded from are still the directory's first ones.
            Some((source, frames, hash)) if clips.contains_key(source) => {
                let current = match clip_hashes.entry((source.to_string(), frames)) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(match clips[source].0.get(..frames) {
                            Some(frames) => Some(frames_hash(frames)?),
                            None => None,
                        })
                    }
                };
                current.as_deref() != Some(hash)
            }
            _ => cache_key(name).is_some_and(|key| !key.is_some_and(|key| live.contains(&key))),
        };
        if is_stale {
            stale.push(path.clone());
        }
    }
    stale.sort();
    Ok(stale)
}

/// Split a cache file name into its `(image file name or stem, content hash)`.
///
/// Outer `None`: not a per-entry cache file (the shared empty-caption entry, a
/// temp file, anything foreign). Inner `None`: a per-entry file whose name has
/// no content hash. Parsed from the right, because only the leading image name
/// may itself contain dots.
fn cache_key(name: &str) -> Option<Option<(String, String)>> {
    let is_hash =
        |s: &&str| s.len() == HASH_LEN && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if let Some(rest) = name.strip_suffix(".latent.safetensors") {
        let mut parts = rest.rsplitn(4, '.').skip(1);
        let hash = parts.next().filter(is_hash);
        let source = parts.nth(1);
        return Some(
            source
                .zip(hash)
                .map(|(s, h)| (s.to_string(), h.to_string())),
        );
    }
    if let Some(rest) = name.strip_suffix(".tagdrop.safetensors") {
        let mut parts = rest.rsplitn(4, '.').skip(2);
        let hash = parts.next().filter(is_hash);
        let source = parts.next();
        return Some(
            source
                .zip(hash)
                .map(|(s, h)| (s.to_string(), h.to_string())),
        );
    }
    let rest = name.strip_suffix(".cond.safetensors")?;
    if rest.ends_with(".empty") {
        return None;
    }
    let mut parts = rest.rsplitn(3, '.').skip(1);
    let hash = parts.next().filter(is_hash);
    let source = parts.next();
    Some(
        source
            .zip(hash)
            .map(|(s, h)| (s.to_string(), h.to_string())),
    )
}

/// A clip-pipeline latent name as `(source name, frames, content hash)`:
/// `{source}.{w}x{h}x{frames}.{hash}.{fingerprint}.latent.safetensors`.
/// `None` for any other name, an image-pipeline latent's included.
fn clip_latent_key(name: &str) -> Option<(&str, usize, &str)> {
    let rest = name.strip_suffix(".latent.safetensors")?;
    let mut parts = rest.rsplitn(4, '.').skip(1);
    let hash = parts.next()?;
    let mut sides = parts.next()?.split('x');
    let source = parts.next()?;
    let (_, _, frames) = (sides.next()?, sides.next()?, sides.next()?);
    (sides.next().is_none() && hash.len() == HASH_LEN).then_some(())?;
    Some((source, frames.parse().ok()?, hash))
}

/// A conditioning entry's `[1, s, n, d]` and mask `[1, s]` shapes.
type CondShapes = ([usize; 4], [usize; 2]);

/// The shapes of the conditioning file at `path`, or `None` on a miss.
fn cached_cond_shapes(path: &Path) -> Result<Option<CondShapes>> {
    let Some(shapes) = read_cache_shapes(path, &["conditioning", "mask"])? else {
        return Ok(None);
    };
    Ok(Some((
        ranked::<4>(&shapes[0], "conditioning", path)?,
        ranked::<2>(&shapes[1], "mask", path)?,
    )))
}

/// Write one encoded caption. The mask is stored as f32 0/1 (the cache is a
/// single-dtype format) and converted back to Int on load.
fn write_conditioning(
    cache: &DatasetCache,
    path: &Path,
    (conditioning, mask): (Tensor<4>, Tensor<2, Int>),
) -> Result<CondShapes> {
    let shapes = (conditioning.dims(), mask.dims());
    cache.write(
        path,
        vec![
            ("conditioning", to_owned_f32(conditioning)?),
            ("mask", to_owned_f32(mask.float())?),
        ],
    )?;
    Ok(shapes)
}

/// The cached conditioning of a preview prompt.
///
/// Its file ends in `.sample.safetensors`: no caption reads one, and
/// [`prune_cache`] leaves them alone because it cannot tell which prompts a
/// config still names.
pub(crate) struct SampleConditioning {
    path: PathBuf,
    cond_shape: [usize; 4],
    mask_shape: [usize; 2],
}

impl SampleConditioning {
    /// Find `prompt` in the dataset's cache, or `encode` it into there.
    pub(crate) fn prepare(
        dataset_dir: &Path,
        fingerprint: &str,
        prompt: &str,
        encode: impl FnOnce(&str) -> Result<(Tensor<4>, Tensor<2, Int>)>,
    ) -> Result<Self> {
        let prompt = prompt.trim();
        let cache = DatasetCache::new(dataset_dir, fingerprint)?;
        let path = cache.dir.join(format!(
            "{}.{}.sample.safetensors",
            caption_hash(prompt),
            cache.fingerprint
        ));
        let (cond_shape, mask_shape) = match cached_cond_shapes(&path)? {
            Some(shapes) => shapes,
            None => {
                let encoded = encode(prompt)
                    .with_context(|| format!("encoding the sample prompt {prompt:?}"))?;
                write_conditioning(&cache, &path, encoded)?
            }
        };
        Ok(Self {
            path,
            cond_shape,
            mask_shape,
        })
    }

    /// The stack `[1, s, n, d]` and its mask `[1, s]`.
    pub(crate) fn load(&self, device: &Device) -> Result<(Tensor<4>, Tensor<2, Int>)> {
        load_conditioning(&self.path, &self.cond_shape, &self.mask_shape, device)
    }
}

/// Where one entry's latent comes from — the **single** hit/miss decision, made
/// once by [`prepare_dataset`]'s parallel pre-pass and then acted on by its
/// serial loop.
///
/// Deciding once is what keeps the two halves from disagreeing. An earlier
/// draft let the pre-pass guess with a cheap `is_file` probe and re-decided in
/// the loop; the two can only ever agree, so the second decision was dead
/// weight — and it made a pre-pass that decoded more than it should
/// *unobservable*, because the surplus buffers (errors included) were dropped
/// unread. Here every decode the pre-pass performs is one the loop encodes.
enum LatentSource {
    /// Already on disk; the recorded shape came from the file header.
    Cached([usize; 4]),
    /// A cache miss, decoded to host-side CHW f32 by
    /// [`decode_image_for_bucket`] and waiting for the encoder.
    Decoded(Vec<f32>),
}

/// Upper bound of [`decode_window`], whatever the machine's core count.
pub const MAX_DECODE_WINDOW: usize = 16;

/// How many entries [`prepare_dataset`]'s pre-pass holds in flight.
///
/// Bounded on purpose. A whole-dataset pre-pass would be the #175 residency
/// bug reintroduced in *host* memory: the CHW buffer the pre-pass **retains**
/// per entry is `3 · bucket.width · bucket.height · 4` bytes (~3 MiB at
/// 512px, ~12.6 MiB at 1024px), so 5000 of them is 15–63 GB. One window per
/// `rayon::current_num_threads()` (capped at [`MAX_DECODE_WINDOW`]) keeps every core fed while
/// the serial encode drains it. Pinned by
/// `dataset_residency.rs::the_cold_encode_pre_pass_is_bounded_by_the_decode_window`,
/// because a comment is not a bound.
///
/// **The retained buffer is not the peak, though.** Each *in-flight* decode
/// also holds its decoded RGB8 source and the full-frame Lanczos3 result,
/// `rw · rh · 3` bytes — and `rw · rh` is `w · h · scale²`, which the bucket
/// area does **not** bound for an aspect-mismatched source: a 4000×250 banner
/// into a 688×384 bucket resizes to 6144×384 = 7.1 MB, and a degenerate
/// 8000×20 strip to 177 MB. With `window` decodes in flight that term is
/// multiplied by the machine's core count, which is the one quantity nothing
/// else here is allowed to depend on. Two levers if it bites:
/// `RAYON_NUM_THREADS=1`, and
/// [`no_upscale`](crate::config::DatasetConfig::no_upscale) (a fitted box
/// forces `scale ≤ 1`, so the resized frame cannot exceed the source).
///
/// `RAYON_NUM_THREADS=1` collapses the window to one, which is exactly the
/// pre-#178 decode/encode interleaving — a free escape hatch if a decode ever
/// needs bisecting, and the reason nothing observable may depend on the
/// window size.
pub fn decode_window() -> usize {
    rayon::current_num_threads().clamp(1, MAX_DECODE_WINDOW)
}

/// Scan, bucket, and encode-into-the-cache every example of the dataset at
/// `config.path` (see the module docs). **The encoding entry point** — the
/// training path uses [`plan_dataset`] instead.
///
/// - `fingerprint` names the encoder setup for cache keying.
/// - `encode_image` maps a `[1, 3, h, w]` image in `[-1, 1]` to its latent
///   `[1, z, h', w']` (M14 wires [`QwenVae::encode`](crate::QwenVae::encode)).
/// - `encode_caption` maps a caption to its conditioning stack + mask (M14
///   wires
///   [`Qwen3VlConditioner::encode_caption_packed`](crate::Qwen3VlConditioner::encode_caption_packed)).
/// - `progress` is called once per entry, before that entry is processed —
///   see [`DatasetProgress`]. Pass `|_| {}` when nothing surfaces it.
///
/// Both closures run **once per example on a cache miss and never on a
/// hit** — after the first pass, epochs re-read pure tensor files. (When
/// `config.caption_dropout_rate > 0`, `encode_caption` additionally runs once
/// with `""` on a miss of the shared empty-caption entry — #219, see the
/// module docs. When `config.caption_tag_dropout_rate > 0` it also runs once per
/// missing tag-dropout variant — #220.)
///
/// The returned plan holds **no tensor** (#175): on a hit only the file
/// header is read, and on a miss the freshly encoded tensor is written and
/// dropped at the end of the iteration. So this pass is O(1)-resident too —
/// it used to materialize every 60 MiB conditioning into host memory and keep
/// all of them.
///
/// ## Parallel decode, serial encode (#178)
///
/// The CPU half of a cache miss — decode, Lanczos3 cover-resize, HWC→CHW
/// transpose ([`decode_image_for_bucket`]) — is a pure function of
/// `(file, bucket)` and was the encode phase's single-threaded floor. It now
/// runs on rayon, one bounded window ahead of the loop below
/// ([`decode_window`]), together with the cache-header read that decides
/// whether a decode is needed at all ([`LatentSource`]).
///
/// The **encode stays serial, and must**: both closures are `FnMut`, they are
/// GPU-bound, and burn device tensors carry no `Send` bound anywhere in this
/// tree — nothing about `encode_image` is safe or useful to run concurrently.
/// So the parallelism is confined to the host-side pixel work, which feeds an
/// unchanged serial loop. Three properties follow, and are tested:
///
/// - **Scan order is preserved.** The window is collected into a
///   position-indexed `Vec` and consumed by `zip`, so the encoders (and the
///   progress sink, and therefore the cache writes) see exactly the order they
///   saw before — including for *errors*, which surface at the lowest failing
///   index rather than from whichever thread lost the race.
/// - **A hit still decodes nothing**, so a warm epoch does no pixel work at
///   all. That is a property of [`LatentSource`], not of an eager decode whose
///   result is discarded: the pre-pass reads the header first and decodes only
///   on a miss, and every buffer it produces is one the loop then encodes.
/// - **Nothing observable depends on the window size**, so a machine's core
///   count cannot change a single cached byte.
pub fn prepare_dataset(
    config: &DatasetConfig,
    fingerprint: &str,
    device: &Device,
    mut encode_image: impl FnMut(Tensor<4>) -> Result<Tensor<4>>,
    mut encode_caption: impl FnMut(&str) -> Result<(Tensor<4>, Tensor<2, Int>)>,
    mut progress: impl FnMut(DatasetProgress<'_>),
) -> Result<PreparedDataset> {
    config.validate()?;
    let mut buckets = bucket_set(config)?;
    let entries = scan_dataset(&config.path, &mut buckets, config.no_upscale)?;
    let cache = DatasetCache::new(&config.path, fingerprint)?;
    check_tags_droppable(&entries, config)?;

    let total = entries.len();
    // Resolved up front so the decode pre-pass can consult a latent path
    // without re-deriving it, and so the two derivations cannot disagree.
    let cache_paths = all_entry_paths(&entries, &buckets, &cache)?;
    let content_hash = content_hash(&cache_paths);

    let mut items = Vec::with_capacity(entries.len());
    let window = decode_window();
    for start in (0..total).step_by(window) {
        let end = (start + window).min(total);

        // The parallel half (#178): for every entry in this window, read the
        // latent cache header and — only on a miss — decode/resize/transpose
        // the image into a host CHW buffer. The `Result` is *carried* rather
        // than propagated, so a failure surfaces from the serial loop below at
        // the lowest failing index, not from whichever thread lost the race.
        let sources: Vec<Result<LatentSource>> = (start..end)
            .into_par_iter()
            .map(|i| {
                let entry = &entries[i];
                let latent = &cache_paths[i].latent;
                match read_cache_shapes(latent, &["latent"])? {
                    Some(shapes) => Ok(LatentSource::Cached(ranked::<4>(
                        &shapes[0], "latent", latent,
                    )?)),
                    None => {
                        let pixels =
                            decode_image_for_bucket(&entry.image_path, buckets[entry.bucket])?;
                        // The key was hashed at scan time, possibly hours ago:
                        // storing newer pixels under it would poison the cache.
                        if image_hash(&entry.image_path)? != cache_paths[i].image_hash {
                            bail!(
                                "{} changed while the dataset was being encoded — re-run to \
                                 encode the new version",
                                entry.image_path.display()
                            );
                        }
                        Ok(LatentSource::Decoded(pixels))
                    }
                }
            })
            .collect();

        // The serial half: one entry at a time, in scan order. `zip` over the
        // window's indices consumes `sources` positionally, which is what
        // makes that order structural rather than a convention.
        for (done, source) in (start..end).zip(sources) {
            let entry = &entries[done];
            let bucket = buckets[entry.bucket];
            let paths = &cache_paths[done];
            // Reported BEFORE the work, so a consumer names the entry it is
            // waiting on. Two `stat`s summarize hit-vs-miss for display; the
            // authority is the header read (a truncated file is an error, not
            // a hit) — done for the latent in the pre-pass above and for the
            // conditioning below — so this flag is advisory display detail,
            // never control flow.
            progress(DatasetProgress {
                done,
                total,
                name: paths.file_name,
                cached: paths.latent.is_file() && paths.cond.is_file(),
                variant: None,
            });

            // Latent: cache hit → the header the pre-pass already read; miss →
            // encode the buffer it already decoded, store it, and let the
            // tensor drop with this iteration.
            let latent_shape = match source? {
                LatentSource::Cached(shape) => shape,
                LatentSource::Decoded(data) => {
                    let image = image_tensor(data, bucket, device);
                    let latent = encode_image(image)
                        .with_context(|| format!("encoding {}", entry.image_path.display()))?;
                    let shape = latent.dims();
                    cache.write(&paths.latent, vec![("latent", to_owned_f32(latent)?)])?;
                    shape
                }
            };

            // Conditioning: same shape of hit/miss, two tensors per file.
            let (cond_shape, mask_shape) = match cached_cond_shapes(&paths.cond)? {
                Some(shapes) => shapes,
                None => {
                    let encoded = encode_caption(&entry.caption)
                        .with_context(|| format!("encoding caption for {}", paths.stem))?;
                    write_conditioning(&cache, &paths.cond, encoded)?
                }
            };

            // Tag-dropout variants (#220): none at rate 0.
            let variants = entry_variants(entry, paths.stem, &cache, config);
            for (k, variant) in variants.iter().enumerate() {
                let Some(text) = &variant.text else { continue };
                let shapes = match cached_cond_shapes(&variant.path)? {
                    Some(shapes) => shapes,
                    None => {
                        progress(DatasetProgress {
                            done,
                            total,
                            name: paths.file_name,
                            cached: false,
                            variant: Some(k as u32),
                        });
                        let encoded = encode_caption(text).with_context(|| {
                            format!("encoding tag-dropout variant {k} for {}", paths.stem)
                        })?;
                        write_conditioning(&cache, &variant.path, encoded)?
                    }
                };
                check_batchable(&variant.path, shapes, &paths.cond, (cond_shape, mask_shape))?;
            }

            items.push(CachedItem {
                latent_path: paths.latent.clone(),
                cond_path: paths.cond.clone(),
                latent_shape,
                cond_shape,
                mask_shape,
                variants: variants.into_iter().map(|v| v.path).collect(),
                bucket: entry.bucket,
            });
        }
    }

    // Caption dropout (#219): the one shared empty-caption entry, encoded here
    // through the same closure as every caption and so under the same
    // fingerprint. Skipped entirely at rate 0 — no encode, no file — which is
    // what keeps a default run (and a fully warm, encoders-deleted rerun)
    // byte-for-byte what it was before the knob existed.
    let empty_conditioning = if config.caption_dropout_rate > 0.0 {
        let path = cache.empty_cond_path();
        let (cond_shape, mask_shape) = match cached_cond_shapes(&path)? {
            Some(shapes) => shapes,
            None => {
                let encoded = encode_caption("")
                    .context("encoding the empty caption for dataset.caption_dropout_rate")?;
                write_conditioning(&cache, &path, encoded)?
            }
        };
        let empty = EmptyConditioning {
            path,
            cond_shape,
            mask_shape,
        };
        check_empty_matches_items(&empty, &items)?;
        Some(empty)
    } else {
        None
    };

    Ok(PreparedDataset {
        items,
        buckets,
        entries,
        empty_conditioning,
        content_hash,
    })
}

/// A dropped row's conditioning is concatenated with kept rows' on the batch
/// dim, so it must be the same `[1, s, n, d]`. The real encoder pads every
/// caption to one length, so this holds there by construction; it is checked
/// rather than assumed because `Tensor::cat` on mismatched shapes panics
/// mid-run, at whichever step first mixes the two.
fn check_empty_matches_items(empty: &EmptyConditioning, items: &[CachedItem]) -> Result<()> {
    for item in items {
        if item.cond_shape != empty.cond_shape {
            bail!(
                "the empty-caption conditioning {} is {:?} but {} is {:?}; caption dropout \
                 would mix them in one batch. Delete the dataset's .loractl-cache/ so both \
                 are re-encoded under one conditioning build",
                empty.path.display(),
                empty.cond_shape,
                item.cond_path.display(),
                item.cond_shape
            );
        }
    }
    Ok(())
}

/// The same check for one tag-dropout variant against its caption's own entry,
/// whose recorded shapes it is loaded with.
fn check_batchable(
    path: &Path,
    shapes: CondShapes,
    caption_path: &Path,
    caption: CondShapes,
) -> Result<()> {
    if shapes != caption {
        bail!(
            "the tag-dropout conditioning {} is {:?} but {} is {:?}; tag dropout would mix \
             them in one batch. Delete the dataset's .loractl-cache/ so both are re-encoded \
             under one conditioning build",
            path.display(),
            shapes.0,
            caption_path.display(),
            caption.0
        );
    }
    Ok(())
}

/// Plan a run over an **already-encoded** dataset: scan, bucket, and record
/// where every example's cached tensors live.
///
/// Takes no encoder closures and no device, which is the whole point. On a
/// warm cache there is nothing to call, so "epochs never re-encode" becomes a
/// property of this **signature** rather than of closures that happen not to
/// fire — the training path structurally cannot re-encode at the training
/// precision (f16 encoders are exactly the bug the encode/train split exists
/// to prevent).
///
/// Every entry whose cache file is missing, truncated, non-F32, or the wrong
/// rank is a hard error naming the file. A miss here means the dataset
/// changed between the encode phase and now.
pub fn plan_dataset(
    config: &DatasetConfig,
    fingerprint: &str,
    mut progress: impl FnMut(DatasetProgress<'_>),
) -> Result<PreparedDataset> {
    config.validate()?;
    let mut buckets = bucket_set(config)?;
    let entries = scan_dataset(&config.path, &mut buckets, config.no_upscale)?;
    let cache = DatasetCache::new(&config.path, fingerprint)?;
    check_tags_droppable(&entries, config)?;

    let total = entries.len();
    let mut items = Vec::with_capacity(entries.len());
    let cache_paths = all_entry_paths(&entries, &buckets, &cache)?;
    let content_hash = content_hash(&cache_paths);
    for (done, (entry, paths)) in entries.iter().zip(cache_paths).enumerate() {
        progress(DatasetProgress {
            done,
            total,
            name: paths.file_name,
            cached: paths.latent.is_file() && paths.cond.is_file(),
            variant: None,
        });

        // The bail-on-miss contract. Wording kept recognizable from when it
        // lived in the trainer's closures — it moved from convention into
        // this signature, not away.
        let latent_shape = match read_cache_shapes(&paths.latent, &["latent"])? {
            Some(shapes) => ranked::<4>(&shapes[0], "latent", &paths.latent)?,
            None => bail!(
                "latent cache miss after the encode phase — did the dataset change mid-run? \
                 (missing {})",
                paths.latent.display()
            ),
        };
        let (cond_shape, mask_shape) = match cached_cond_shapes(&paths.cond)? {
            Some(shapes) => shapes,
            None => bail!(
                "conditioning cache miss after the encode phase — did the dataset change \
                 mid-run? (missing {})",
                paths.cond.display()
            ),
        };
        let variants = entry_variants(entry, paths.stem, &cache, config);
        for variant in variants.iter().filter(|v| v.text.is_some()) {
            let Some(shapes) = cached_cond_shapes(&variant.path)? else {
                bail!(
                    "tag-dropout conditioning cache miss after the encode phase — did the \
                     dataset or dataset.caption_tag_dropout_* change mid-run? (missing {})",
                    variant.path.display()
                );
            };
            check_batchable(&variant.path, shapes, &paths.cond, (cond_shape, mask_shape))?;
        }

        items.push(CachedItem {
            latent_path: paths.latent,
            cond_path: paths.cond,
            latent_shape,
            cond_shape,
            mask_shape,
            variants: variants.into_iter().map(|v| v.path).collect(),
            bucket: entry.bucket,
        });
    }

    // Caption dropout (#219): the shared empty entry must already be in the
    // cache — the encode phase wrote it — and this signature has no encoder to
    // make one.
    let empty_conditioning = if config.caption_dropout_rate > 0.0 {
        let path = cache.empty_cond_path();
        let (cond_shape, mask_shape) = match cached_cond_shapes(&path)? {
            Some(shapes) => shapes,
            None => bail!(
                "empty-caption conditioning cache miss after the encode phase — was \
                 dataset.caption_dropout_rate changed mid-run? (missing {})",
                path.display()
            ),
        };
        let empty = EmptyConditioning {
            path,
            cond_shape,
            mask_shape,
        };
        check_empty_matches_items(&empty, &items)?;
        Some(empty)
    } else {
        None
    };

    Ok(PreparedDataset {
        items,
        buckets,
        entries,
        empty_conditioning,
        content_hash,
    })
}

// ---------------------------------------------------------------------------
// Clips (#204): frame directories and the rank-5 latent cache
// ---------------------------------------------------------------------------

/// One bucket of the clip pipeline: a pixel box and a frame count. Entries
/// share a bucket only when all three agree, so every latent in a bucket has
/// one shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipBucket {
    /// Pixel width, a multiple of the family's [`DatasetFamily::align`].
    pub width: u32,
    /// Pixel height, a multiple of the family's [`DatasetFamily::align`].
    pub height: u32,
    /// Frames trained on: 1 for a still, otherwise a count on the family's
    /// [`FrameGrid`].
    pub frames: u32,
}

impl ClipBucket {
    /// The pixel box every frame is resized to.
    fn spatial(&self) -> Bucket {
        Bucket {
            width: self.width,
            height: self.height,
        }
    }
}

/// One entry of a clip dataset: a still image or a frame directory, its
/// caption, and its bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipEntry {
    /// The image file, or the frame directory.
    pub source: PathBuf,
    /// The frames trained on, in order: the image itself, or the first
    /// `frames.len()` frames of the directory by frame number.
    pub frames: Vec<PathBuf>,
    /// Frames found in the directory (1 for an image). Above `frames.len()`
    /// when the clip was trimmed to the frame grid.
    pub found_frames: u32,
    /// The caption: the same-stem `.txt` of an image, or `<directory>.txt`
    /// beside a frame directory; empty when there is none.
    pub caption: String,
    /// Index into [`ClipDataset::buckets`].
    pub bucket: usize,
}

impl ClipEntry {
    fn is_frame_directory(&self) -> bool {
        self.frames.first() != Some(&self.source)
    }
}

/// A clip trimmed to the frame grid: the frames after `used` are not trained
/// on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameSnap {
    /// The frame directory.
    pub source: PathBuf,
    /// Frames in the directory.
    pub found: u32,
    /// Frames trained on: the first `used`.
    pub used: u32,
}

/// One message for every clip a scan trimmed, or `None` when it trimmed none.
/// Names at most three clips.
///
/// The text of a [`TrainEvent::Warning`](crate::TrainEvent::Warning), like the
/// [`crate::envelope`] advisory.
pub fn frame_snap_advisory(snaps: &[FrameSnap], family: &DatasetFamily) -> Option<String> {
    if snaps.is_empty() {
        return None;
    }
    let mut named: Vec<String> = snaps
        .iter()
        .take(3)
        .map(|snap| {
            format!(
                "{} {} → {}",
                snap.source
                    .file_name()
                    .unwrap_or(snap.source.as_os_str())
                    .to_string_lossy(),
                snap.found,
                snap.used
            )
        })
        .collect();
    if snaps.len() > named.len() {
        named.push("…".into());
    }
    let grid = family
        .frames
        .map(|grid| format!("{grid} "))
        .unwrap_or_default();
    let (count, train, their) = match snaps.len() {
        1 => ("1 clip is".to_string(), "trains", "its"),
        n => (format!("{n} clips are"), "train", "their"),
    };
    Some(format!(
        "{count} off {}'s {grid}frame grid and {train} on {their} first frames only ({}); the \
         frames after those are not encoded. Set `dataset.clips: exact` to make an off-grid \
         clip an error instead",
        family.name,
        named.join(", ")
    ))
}

/// One report from [`prepare_clip_dataset`] or [`plan_clip_dataset`].
///
/// Not a [`TrainEvent`](crate::TrainEvent), for the reason
/// [`DatasetProgress`] is not one; the trainer maps it.
#[derive(Debug, Clone, Copy)]
pub enum ClipReport<'a> {
    /// The dataset folder holds these images in formats the scan does not read
    /// (`.webp` and similar), sorted. Sent once, before any other report, and
    /// not at all when there are none. [`skipped_images_advisory`] is its
    /// message.
    ImagesSkipped(&'a [PathBuf]),
    /// The scan trimmed these clips to the frame grid. Sent once, before any
    /// entry is hashed or encoded, and not at all when nothing was trimmed.
    /// [`frame_snap_advisory`] is its message.
    FramesSnapped(&'a [FrameSnap]),
    /// An entry is about to be processed.
    Entry {
        /// As [`DatasetProgress`]; `name` is the image's file name or the
        /// frame directory's name.
        progress: DatasetProgress<'a>,
        /// Frames the entry trains on: 1 for a still.
        frames: u32,
    },
}

/// One prepared clip-pipeline example, planned: where its cached tensors live
/// and their shapes. Holds no tensor, like [`CachedItem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipItem {
    /// The `*.latent.safetensors` file holding `"latent"`.
    pub latent_path: PathBuf,
    /// The `*.cond.safetensors` file holding `"conditioning"` + `"mask"`.
    pub cond_path: PathBuf,
    /// `[1, c, t, h', w']`, `t` the latent frames.
    pub latent_shape: [usize; 5],
    /// `[1, s, n, d]`. `s` may differ between items.
    pub cond_shape: [usize; 4],
    /// `[1, s]`.
    pub mask_shape: [usize; 2],
    /// Index into [`ClipDataset::buckets`].
    pub bucket: usize,
}

/// A prepared clip dataset: a plan over the on-disk cache, holding no tensor.
#[derive(Debug, Clone)]
pub struct ClipDataset {
    /// One entry per still or clip, in path order.
    pub items: Vec<ClipItem>,
    /// The buckets the items use, in the order the scan first met them.
    pub buckets: Vec<ClipBucket>,
    /// The scan that produced [`Self::items`], index-for-index.
    pub entries: Vec<ClipEntry>,
    /// One hash over every entry's name, trained frames and caption, as
    /// [`PreparedDataset::content_hash`] is over images.
    pub content_hash: String,
}

/// The one item a forward trains on.
///
/// A single index and not a list: a clip family's conditioning is unpadded and
/// unmasked, and its length sets where the media tokens sit, so two captions
/// cannot share a forward. `dataset.batch_size` is not read here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipBatchPlan {
    /// Index into [`ClipDataset::buckets`].
    pub bucket: usize,
    /// Index into [`ClipDataset::items`].
    pub item: usize,
}

/// One loaded item of a clip dataset.
pub struct ClipBatch {
    /// Latents `[1, c, t, h', w']`.
    pub latents: Tensor<5>,
    /// Conditioning `[1, s, n, d]`.
    pub conditioning: Tensor<4>,
    /// Conditioning mask `[1, s]`.
    pub mask: Tensor<2, Int>,
}

impl ClipDataset {
    /// One plan per item, bucket by bucket and in scan order within a bucket,
    /// so consecutive steps train one shape.
    pub fn batches(&self) -> Vec<ClipBatchPlan> {
        (0..self.buckets.len())
            .flat_map(|bucket| {
                (0..self.items.len())
                    .filter(move |&item| self.items[item].bucket == bucket)
                    .map(move |item| ClipBatchPlan { bucket, item })
            })
            .collect()
    }

    /// Read one plan's cached tensors and upload them to `device`. Both files
    /// must be present and hold the shapes the plan recorded. Draws no RNG.
    pub fn load_batch(&self, plan: &ClipBatchPlan, device: &Device) -> Result<ClipBatch> {
        let item = self.items.get(plan.item).with_context(|| {
            format!(
                "dataset item {} is out of range ({} items)",
                plan.item,
                self.items.len()
            )
        })?;
        let latents = read_latent(&item.latent_path, &item.latent_shape, device)?;
        let (conditioning, mask) =
            load_conditioning(&item.cond_path, &item.cond_shape, &item.mask_shape, device)?;
        Ok(ClipBatch {
            latents,
            conditioning,
            mask,
        })
    }

    /// Every clip the scan trimmed to the frame grid, in scan order.
    pub fn frame_snaps(&self) -> Vec<FrameSnap> {
        frame_snaps(&self.entries)
    }
}

fn frame_snaps(entries: &[ClipEntry]) -> Vec<FrameSnap> {
    entries
        .iter()
        .filter(|entry| entry.found_frames as usize != entry.frames.len())
        .map(|entry| FrameSnap {
            source: entry.source.clone(),
            found: entry.found_frames,
            used: entry.frames.len() as u32,
        })
        .collect()
}

/// Whether `path`'s name starts with a dot.
fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with('.'))
}

/// A frame file's name prefix and frame number: the digits its stem ends in,
/// and what comes before them. `None` when `path` is not a training image or
/// its stem does not end in a number.
fn frame_number(path: &Path) -> Option<(String, u64)> {
    if !is_dataset_image(path) || !path.is_file() {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let digits = stem.bytes().rev().take_while(u8::is_ascii_digit).count();
    let (prefix, number) = stem.split_at(stem.len() - digits);
    Some((prefix.to_string(), number.parse().ok()?))
}

/// The numbered frames of `dir` as `(prefix, number, path)`, by frame number.
/// Anything else in the directory is left out.
fn numbered_frames(dir: &Path) -> Result<Vec<(String, u64, PathBuf)>> {
    let mut frames = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading frame directory {}", dir.display()))?
    {
        let path = entry?.path();
        if is_hidden(&path) {
            continue;
        }
        if let Some((prefix, number)) = frame_number(&path) {
            frames.push((prefix, number, path));
        }
    }
    frames.sort_by(|a, b| (a.1, &a.2).cmp(&(b.1, &b.2)));
    Ok(frames)
}

/// The non-hidden subdirectories of a dataset folder, sorted.
fn frame_directories(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut directories = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading dataset directory {}", dir.display()))?
    {
        let path = entry?.path();
        if path.is_dir() && !is_hidden(&path) {
            directories.push(path);
        }
    }
    directories.sort();
    Ok(directories)
}

/// The trimmed caption of a frame directory: `<directory>.txt` beside it, or
/// empty.
fn read_clip_caption(dir: &Path) -> Result<String> {
    let mut name = dir.file_name().unwrap_or_default().to_os_string();
    name.push(".txt");
    let path = dir.with_file_name(name);
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(text.trim().to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e).with_context(|| format!("reading caption {}", path.display())),
    }
}

/// A scanned still or clip, before it has a bucket.
struct ScannedMedia {
    source: PathBuf,
    frames: Vec<PathBuf>,
    found_frames: u32,
    caption: String,
    width: u32,
    height: u32,
}

/// Read one frame directory as a clip.
///
/// Every non-hidden entry must be a `.png`/`.jpg`/`.jpeg` file whose stem ends
/// in its frame number; the numbers must be consecutive, under one name
/// prefix, and the frames one size. Each violation is an error naming the
/// file. The frame count is then resolved against `grid` as `mode` says.
fn scan_frame_directory(
    dir: &Path,
    mode: ClipMode,
    family: &DatasetFamily,
    grid: &FrameGrid,
) -> Result<ScannedMedia> {
    let name = |path: &Path| {
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading frame directory {}", dir.display()))?
    {
        let path = entry?.path();
        if !is_hidden(&path) && frame_number(&path).is_none() {
            bail!(
                "{} is not a numbered .png/.jpg/.jpeg frame. With dataset.clips = {mode}, every \
                 subfolder of the dataset folder is a frame directory (hidden ones are skipped)",
                path.display()
            );
        }
    }
    let frames = numbered_frames(dir)?;
    let Some((prefix, _, first)) = frames.first() else {
        bail!("frame directory {} holds no frames", dir.display());
    };
    if let Some((_, _, other)) = frames.iter().find(|(p, _, _)| p != prefix) {
        bail!(
            "frame directory {} mixes frame names: {} and {} do not share a prefix before the \
             frame number",
            dir.display(),
            name(first),
            name(other)
        );
    }
    for pair in frames.windows(2) {
        let ((_, a, a_path), (_, b, b_path)) = (&pair[0], &pair[1]);
        if a == b {
            bail!(
                "frame {a} appears twice in {}: {} and {}",
                dir.display(),
                name(a_path),
                name(b_path)
            );
        }
        if *b != a + 1 {
            bail!(
                "frame directory {} is missing frame {}: {} is followed by {}",
                dir.display(),
                a + 1,
                name(a_path),
                name(b_path)
            );
        }
    }

    let sizes = frames
        .par_iter()
        .map(|(_, _, path)| {
            image::image_dimensions(path)
                .with_context(|| format!("reading dimensions of {}", path.display()))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let (width, height) = sizes[0];
    if let Some(((_, _, path), (w, h))) = frames
        .iter()
        .zip(&sizes)
        .find(|(_, size)| **size != sizes[0])
    {
        bail!(
            "{} is {w}×{h} but {} is {width}×{height}; the frames of a clip must be one size",
            path.display(),
            name(first)
        );
    }

    let found = frames.len() as u32;
    let Some(used) = grid.snap_down(found) else {
        bail!(
            "clip {} has {found} frames: {} trains a still (1 frame) or a clip of at least {} \
             frames ({grid})",
            dir.display(),
            family.name,
            grid.shortest_clip()
        );
    };
    if used != found && mode == ClipMode::Exact {
        bail!(
            "clip {} has {found} frames, which is off {}'s {grid} frame grid ({used} below, {} \
             above), and dataset.clips = exact does not trim. Remove frames, or set \
             dataset.clips: snap to train on the first {used}",
            dir.display(),
            family.name,
            used + grid.chunk
        );
    }
    Ok(ScannedMedia {
        source: dir.to_path_buf(),
        frames: frames
            .into_iter()
            .take(used as usize)
            .map(|(_, _, path)| path)
            .collect(),
        found_frames: found,
        caption: read_clip_caption(dir)?,
        width,
        height,
    })
}

/// Scan a dataset folder for the clip pipeline: every image as a one-frame
/// entry and, unless `config.clips` is [`ClipMode::None`], every non-hidden
/// subdirectory as a clip. Entries are in path order; each gets the nearest
/// box of `family`'s bucket set and its resolved frame count. The last element
/// is the images skipped for their format, sorted.
fn scan_clip_dataset(
    config: &DatasetConfig,
    family: &DatasetFamily,
    grid: &FrameGrid,
) -> Result<(Vec<ClipEntry>, Vec<ClipBucket>, Vec<PathBuf>)> {
    let generated = family.bucket_set(config)?;
    let dir = &config.path;
    let (images, mut skipped) = list_images(dir)?;
    skipped.sort();
    let mut scanned: Vec<ScannedMedia> = images
        .into_iter()
        .map(|(path, caption, width, height)| ScannedMedia {
            frames: vec![path.clone()],
            source: path,
            found_frames: 1,
            caption,
            width,
            height,
        })
        .collect();
    if config.clips != ClipMode::None {
        for directory in frame_directories(dir)? {
            scanned.push(scan_frame_directory(
                &directory,
                config.clips,
                family,
                grid,
            )?);
        }
    }
    if scanned.is_empty() {
        let what = match config.clips {
            ClipMode::None => "images",
            ClipMode::Snap | ClipMode::Exact => "images or frame directories",
        };
        return Err(no_media_error(dir, what, skipped));
    }
    scanned.sort_by(|a, b| a.source.cmp(&b.source));

    let mut buckets: Vec<ClipBucket> = Vec::new();
    let entries = scanned
        .into_iter()
        .map(|media| {
            let nearest = generated[assign_bucket(&generated, media.width, media.height)];
            let spatial = if config.no_upscale {
                fit_bucket_aligned(nearest, media.width, media.height, family.align)
            } else {
                nearest
            };
            let bucket = ClipBucket {
                width: spatial.width,
                height: spatial.height,
                frames: media.frames.len() as u32,
            };
            let index = buckets
                .iter()
                .position(|b| *b == bucket)
                .unwrap_or_else(|| {
                    buckets.push(bucket);
                    buckets.len() - 1
                });
            ClipEntry {
                source: media.source,
                frames: media.frames,
                found_frames: media.found_frames,
                caption: media.caption,
                bucket: index,
            }
        })
        .collect();
    Ok((entries, buckets, skipped))
}

/// The cache-key hash of a frame directory's frames: the hash of their
/// [`image_hash`]es, in order. Fixed-length parts, so no two frame lists feed
/// the hasher the same bytes.
fn frames_hash(frames: &[PathBuf]) -> Result<String> {
    let hashes = frames
        .par_iter()
        .map(|frame| image_hash(frame))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let mut hasher = Sha256::new();
    for hash in hashes {
        hasher.update(hash);
    }
    Ok(short_hash(hasher))
}

/// The cache-key hash of what an entry trains on: an image's bytes, or a frame
/// directory's trained frames. Frames past the trained count are not part of
/// it.
fn media_hash(entry: &ClipEntry) -> Result<String> {
    if entry.is_frame_directory() {
        frames_hash(&entry.frames)
    } else {
        image_hash(&entry.source)
    }
}

/// One clip-pipeline entry's cache coordinates.
struct ClipPaths<'a> {
    /// The image's file name or the frame directory's name: the latent key.
    name: &'a str,
    /// The image's stem or the frame directory's name: the caption key.
    stem: &'a str,
    media_hash: String,
    caption_hash: String,
    latent: PathBuf,
    cond: PathBuf,
}

fn clip_paths<'a>(
    entry: &'a ClipEntry,
    bucket: ClipBucket,
    cache: &DatasetCache,
) -> Result<ClipPaths<'a>> {
    let utf8 = |part: Option<&'a std::ffi::OsStr>| {
        part.and_then(|s| s.to_str())
            .with_context(|| format!("non-UTF-8 name {}", entry.source.display()))
    };
    let name = utf8(entry.source.file_name())?;
    let stem = if entry.is_frame_directory() {
        name
    } else {
        utf8(entry.source.file_stem())?
    };
    let media_hash = media_hash(entry)?;
    let caption_hash = caption_hash(&entry.caption);
    Ok(ClipPaths {
        name,
        stem,
        latent: cache.clip_latent_path(name, bucket, &media_hash),
        cond: cache.cond_path(stem, &caption_hash),
        media_hash,
        caption_hash,
    })
}

/// Everything [`prepare_clip_dataset`] and [`plan_clip_dataset`] derive before
/// they touch a cache file, derived once so the two cannot disagree.
struct ClipScan {
    grid: FrameGrid,
    entries: Vec<ClipEntry>,
    buckets: Vec<ClipBucket>,
    cache: DatasetCache,
}

/// Validate `config` for the clip pipeline, scan the folder, and report
/// skipped images and trimmed clips.
fn scan_clips(
    config: &DatasetConfig,
    family: &DatasetFamily,
    fingerprint: &str,
    report: &mut impl FnMut(ClipReport<'_>),
) -> Result<ClipScan> {
    config.validate()?;
    let Some(grid) = family.frames else {
        bail!(
            "{} is an image family with no frame grid; its datasets go through prepare_dataset",
            family.name
        );
    };
    // An empty caption has no defined conditioning here: it encodes to zero
    // tokens, and nothing consumes an unconditional branch.
    for (key, rate) in [
        ("dataset.caption_dropout_rate", config.caption_dropout_rate),
        (
            "dataset.caption_tag_dropout_rate",
            config.caption_tag_dropout_rate,
        ),
    ] {
        if rate > 0.0 {
            bail!(
                "{key} = {rate} is not supported for {} datasets: set it to 0",
                family.name
            );
        }
    }
    let (entries, buckets, skipped) = scan_clip_dataset(config, family, &grid)?;
    if !skipped.is_empty() {
        report(ClipReport::ImagesSkipped(&skipped));
    }
    let snaps = frame_snaps(&entries);
    if !snaps.is_empty() {
        report(ClipReport::FramesSnapped(&snaps));
    }
    Ok(ClipScan {
        grid,
        entries,
        buckets,
        cache: DatasetCache::new(&config.path, fingerprint)?,
    })
}

/// [`clip_paths`] for every entry, in scan order; each reads every frame it
/// trains on.
fn all_clip_paths<'a>(scan: &'a ClipScan) -> Result<Vec<ClipPaths<'a>>> {
    scan.entries
        .par_iter()
        .map(|entry| clip_paths(entry, scan.buckets[entry.bucket], &scan.cache))
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// The shape of the clip latent at `path`, or `None` on a miss. A latent of
/// another rank, or with a latent-frame count `bucket`'s frames do not encode
/// to, is an error.
fn cached_clip_latent_shape(
    path: &Path,
    bucket: ClipBucket,
    grid: &FrameGrid,
) -> Result<Option<[usize; 5]>> {
    let Some(shapes) = read_cache_shapes(path, &["latent"])? else {
        return Ok(None);
    };
    let shape = ranked::<5>(&shapes[0], "latent", path)?;
    check_clip_latent(shape, bucket, grid, path)?;
    Ok(Some(shape))
}

fn check_clip_latent(
    shape: [usize; 5],
    bucket: ClipBucket,
    grid: &FrameGrid,
    path: &Path,
) -> Result<()> {
    let expected = grid
        .latent_frames(bucket.frames)
        .expect("a scanned frame count is on the grid");
    crate::cache_guard::check_latent_frames(shape[2], bucket.frames, expected as usize, path)
}

/// Scan, bucket, and encode-into-the-cache a dataset of stills and clips for
/// a video model `family`: the clip counterpart of [`prepare_dataset`], and
/// like it the encoding entry point ([`plan_clip_dataset`] is the training
/// one).
///
/// - `encode_clip` maps `[1, 3, f, h, w]` pixels in `family`'s convention to
///   the latent `[1, c, t, h', w']`. `f` is 1 or on the family's frame grid,
///   and `t` must be the latent-frame count the grid gives it.
/// - `encode_caption` maps a caption to its conditioning `[1, s, n, d]` and
///   mask `[1, s]`. `s` may differ between captions.
/// - `report` receives a [`ClipReport`]: skipped images, then trimmed clips,
///   then each entry before it is processed, with the frame count it trains on.
///
/// Both encoders run once per entry on a cache miss and never on a hit. The
/// returned plan holds no tensor.
///
/// Entries are processed one at a time. A cache miss decodes the entry's
/// frames into one `3 · f · h · w · 4`-byte buffer, which is the encoder's
/// input and is dropped with the iteration, so the pass holds one clip however
/// many the dataset has (`dataset_residency.rs`).
pub fn prepare_clip_dataset(
    config: &DatasetConfig,
    family: &DatasetFamily,
    fingerprint: &str,
    device: &Device,
    mut encode_clip: impl FnMut(Tensor<5>) -> Result<Tensor<5>>,
    mut encode_caption: impl FnMut(&str) -> Result<(Tensor<4>, Tensor<2, Int>)>,
    mut report: impl FnMut(ClipReport<'_>),
) -> Result<ClipDataset> {
    let scan = scan_clips(config, family, fingerprint, &mut report)?;
    let cache_paths = all_clip_paths(&scan)?;
    let total = scan.entries.len();

    let mut items = Vec::with_capacity(total);
    for (done, (entry, paths)) in scan.entries.iter().zip(&cache_paths).enumerate() {
        let bucket = scan.buckets[entry.bucket];
        report(ClipReport::Entry {
            progress: DatasetProgress {
                done,
                total,
                name: paths.name,
                cached: paths.latent.is_file() && paths.cond.is_file(),
                variant: None,
            },
            frames: bucket.frames,
        });

        let latent_shape = match cached_clip_latent_shape(&paths.latent, bucket, &scan.grid)? {
            Some(shape) => shape,
            None => {
                let pixels =
                    decode_clip_for_bucket(&entry.frames, bucket.spatial(), family.pixels)?;
                // The key was hashed at scan time: storing newer pixels under
                // it would poison the cache.
                if media_hash(entry)? != paths.media_hash {
                    bail!(
                        "{} changed while the dataset was being encoded — re-run to encode the \
                         new version",
                        entry.source.display()
                    );
                }
                let clip = Tensor::<5>::from_data(
                    TensorData::new(
                        pixels,
                        [
                            1,
                            3,
                            bucket.frames as usize,
                            bucket.height as usize,
                            bucket.width as usize,
                        ],
                    ),
                    device,
                );
                let latent = encode_clip(clip)
                    .with_context(|| format!("encoding {}", entry.source.display()))?;
                let shape = latent.dims();
                check_clip_latent(shape, bucket, &scan.grid, &paths.latent)?;
                scan.cache
                    .write(&paths.latent, vec![("latent", to_owned_f32(latent)?)])?;
                shape
            }
        };

        let (cond_shape, mask_shape) = match cached_cond_shapes(&paths.cond)? {
            Some(shapes) => shapes,
            None => {
                let encoded = encode_caption(&entry.caption)
                    .with_context(|| format!("encoding caption for {}", paths.stem))?;
                write_conditioning(&scan.cache, &paths.cond, encoded)?
            }
        };

        items.push(ClipItem {
            latent_path: paths.latent.clone(),
            cond_path: paths.cond.clone(),
            latent_shape,
            cond_shape,
            mask_shape,
            bucket: entry.bucket,
        });
    }

    let content_hash = clip_content_hash(&cache_paths);
    drop(cache_paths);
    Ok(ClipDataset {
        items,
        buckets: scan.buckets,
        entries: scan.entries,
        content_hash,
    })
}

/// [`ClipDataset::content_hash`], from the per-entry hashes the cache keys
/// already needed.
fn clip_content_hash(paths: &[ClipPaths<'_>]) -> String {
    hash_files(
        paths
            .iter()
            .map(|p| (p.name, &p.media_hash, &p.caption_hash))
            .collect(),
    )
}

/// Plan a run over an already-encoded clip dataset: the clip counterpart of
/// [`plan_dataset`]. Takes no encoder and no device, so the training path
/// cannot re-encode. An entry whose cache file is missing, truncated, non-F32,
/// of the wrong rank or of the wrong latent-frame count is an error naming the
/// file.
pub fn plan_clip_dataset(
    config: &DatasetConfig,
    family: &DatasetFamily,
    fingerprint: &str,
    mut report: impl FnMut(ClipReport<'_>),
) -> Result<ClipDataset> {
    let scan = scan_clips(config, family, fingerprint, &mut report)?;
    let cache_paths = all_clip_paths(&scan)?;
    let total = scan.entries.len();

    let mut items = Vec::with_capacity(total);
    for (done, (entry, paths)) in scan.entries.iter().zip(&cache_paths).enumerate() {
        let bucket = scan.buckets[entry.bucket];
        report(ClipReport::Entry {
            progress: DatasetProgress {
                done,
                total,
                name: paths.name,
                cached: paths.latent.is_file() && paths.cond.is_file(),
                variant: None,
            },
            frames: bucket.frames,
        });
        let Some(latent_shape) = cached_clip_latent_shape(&paths.latent, bucket, &scan.grid)?
        else {
            bail!(
                "latent cache miss after the encode phase — did the dataset change mid-run? \
                 (missing {})",
                paths.latent.display()
            );
        };
        let Some((cond_shape, mask_shape)) = cached_cond_shapes(&paths.cond)? else {
            bail!(
                "conditioning cache miss after the encode phase — did the dataset change \
                 mid-run? (missing {})",
                paths.cond.display()
            );
        };
        items.push(ClipItem {
            latent_path: paths.latent.clone(),
            cond_path: paths.cond.clone(),
            latent_shape,
            cond_shape,
            mask_shape,
            bucket: entry.bucket,
        });
    }

    let content_hash = clip_content_hash(&cache_paths);
    drop(cache_paths);
    Ok(ClipDataset {
        items,
        buckets: scan.buckets,
        entries: scan.entries,
        content_hash,
    })
}

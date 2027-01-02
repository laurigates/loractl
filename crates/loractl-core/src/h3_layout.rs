//! MiniMax H3's packed sequence: the index math that turns one caption and one
//! clip into the rows the denoiser reads (#204).
//!
//! H3 runs self-attention over a single sequence and leaves its construction to
//! the caller. For text-to-video the order is `[text | audio | video]`:
//!
//! | Rows | Count | Tag | Time | Position `(t, h, w)` |
//! |---|---|---|---|---|
//! | text | `L` | 1 | video's | `(row, 0, 0)` |
//! | audio | `2·A` | 2 | audio's | `(L + a, 0, left or right column)` |
//! | video | `t·(h/2)·(w/2)` | 0 | video's | `(L + frame time, h, w)` |
//!
//! Text length shifts every media row in time, and the forward has no attention
//! mask, so items with different captions cannot share a forward. The sequence
//! length `S` is the sum of the three counts; attention cost follows `S²`.
//!
//! One unit of rotary time is one audio latent, 1/40 s, so a pixel frame at
//! 24 fps lasts 5/3 units. The VAE turns 17 pixel frames into 5 latent frames
//! that cover 1, 4, 4, 4 and 4 of them, which makes video times fractional and
//! unevenly spaced.
//!
//! Ported from diffusers' H3 modular pipeline (Apache-2.0, © The MiniMax and
//! HuggingFace Teams) at commit `f53d552036a0d1bd5570782a39cd40cfabf112bc`, and
//! pinned against it by `tests/h3_layout_reference.rs`. Keyframe and reference
//! rows are not built. What the audio rows contain is the trainer's choice.
//!
//! [`H3SequenceLayout::denoiser_layout`] hands the sequence to the denoiser as
//! the [`H3Layout`] it reads.

use crate::h3_dit::{H3Layout, H3Modality};
use anyhow::{Result, ensure};
use burn::tensor::Tensor;
use std::ops::Range;

/// Stereo: each channel is its own block of audio rows.
const AUDIO_CHANNELS: usize = 2;

/// Latent pixels per video row, along each spatial axis.
const PATCH: usize = 2;

/// Rotary time units per pixel frame.
const UNITS_PER_FRAME: f64 = 5.0 / 3.0;

/// Pixel frames each latent frame covers, repeating.
const FRAMES_PER_LATENT: [usize; 5] = [1, 4, 4, 4, 4];

/// The rotary extent of a square frame.
const SPATIAL_SCALE: f64 = 32.0;

/// Whether the sequence holds audio rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioRows {
    /// As many as the clip's duration needs, as H3's own pipelines do.
    Present,
    /// None. H3's own pipelines never build this sequence.
    Absent,
}

/// The layout of one item's packed sequence. It does not depend on the
/// training step; [`row_timesteps`](Self::row_timesteps) adds the part that
/// does.
#[derive(Debug, Clone, PartialEq)]
pub struct H3SequenceLayout {
    /// Where the text rows sit in the sequence.
    pub text_rows: Range<usize>,
    /// Where the audio rows sit: all of the left channel, then the right.
    pub audio_rows: Range<usize>,
    /// Where the video rows sit, in [`patchify_video`] order.
    pub video_rows: Range<usize>,
    /// The modality of every row.
    pub tags: Vec<H3Modality>,
    /// The `(t, h, w)` rotary position of every row.
    pub positions: Vec<[f32; 3]>,
}

/// The distinct times in a sequence, and which one each row carries.
#[derive(Debug, Clone, PartialEq)]
pub struct RowTimesteps {
    /// The distinct times, ascending.
    pub values: Vec<f32>,
    /// For every row, the index of its time in `values`.
    pub indices: Vec<usize>,
}

impl H3SequenceLayout {
    /// Lay out `text_len` caption rows and a latent of `[frames, height, width]`.
    ///
    /// # Errors
    ///
    /// If `text_len` is 0, the latent height or width is odd or 0, or the
    /// latent frame count is not one H3's VAE produces (1 or `5n + 2`).
    pub fn new(text_len: usize, latent: [usize; 3], audio: AudioRows) -> Result<Self> {
        ensure!(text_len >= 1, "H3 needs at least 1 text row, got 0");
        check_latent(latent)?;
        let [frames, height, width] = latent;
        let audio_latents = match audio {
            AudioRows::Present => audio_latents_per_channel(frames)?,
            AudioRows::Absent => 0,
        };

        let text = (0..text_len).map(|row| [row as f64, 0.0, 0.0]);
        // Text and media share the time axis: media starts where text ends.
        let origin = text_len as f64;
        let sqrt_area = ((height * width) as f64).sqrt();
        let rows = spatial_axis(height, sqrt_area);
        let columns = spatial_axis(width, sqrt_area);

        let audio = [columns[0], columns[columns.len() - 1]]
            .into_iter()
            .flat_map(|w| (0..audio_latents).map(move |a| [origin + a as f64, 0.0, w]));
        let video = frame_times(frames).into_iter().flat_map(|time| {
            let columns = &columns;
            rows.iter()
                .flat_map(move |&h| columns.iter().map(move |&w| [origin + time, h, w]))
        });
        let positions: Vec<[f32; 3]> = text
            .chain(audio)
            .chain(video)
            .map(|position| position.map(|v| v as f32))
            .collect();

        let text_rows = 0..text_len;
        let audio_rows = text_rows.end..text_rows.end + AUDIO_CHANNELS * audio_latents;
        let video_rows = audio_rows.end..positions.len();
        let tags = [
            (H3Modality::Text, text_rows.len()),
            (H3Modality::Audio, audio_rows.len()),
            (H3Modality::Video, video_rows.len()),
        ]
        .into_iter()
        .flat_map(|(tag, len)| std::iter::repeat_n(tag, len))
        .collect();

        Ok(Self {
            text_rows,
            audio_rows,
            video_rows,
            tags,
            positions,
        })
    }

    /// The sequence length `S`: text, audio and video rows together.
    pub fn sequence_len(&self) -> usize {
        self.positions.len()
    }

    /// Assign the step's two model times (`t = 1 − σ`, 1 is clean) to the rows.
    ///
    /// Text rows carry the video time. `audio` is unused without audio rows.
    /// Equal times collapse to one value.
    ///
    /// # Errors
    ///
    /// If a time some row carries is outside `[0, 1]`.
    pub fn row_timesteps(&self, video: f32, audio: f32) -> Result<RowTimesteps> {
        let audio = if self.audio_rows.is_empty() {
            video
        } else {
            audio
        };
        for (stream, time) in [("video", video), ("audio", audio)] {
            ensure!(
                (0.0..=1.0).contains(&time),
                "the {stream} time must be in [0, 1], got {time}"
            );
        }
        let mut values = vec![video.min(audio), video.max(audio)];
        values.dedup();
        let index = |time: f32| usize::from(time > values[0]);
        let (video_index, audio_index) = (index(video), index(audio));
        let indices = (0..self.sequence_len())
            .map(|row| {
                if self.audio_rows.contains(&row) {
                    audio_index
                } else {
                    video_index
                }
            })
            .collect();
        Ok(RowTimesteps { values, indices })
    }

    /// This sequence as the denoiser reads it, with the step's two model times
    /// assigned by [`row_timesteps`](Self::row_timesteps).
    ///
    /// # Errors
    ///
    /// As [`row_timesteps`](Self::row_timesteps).
    pub fn denoiser_layout(&self, video: f32, audio: f32) -> Result<H3Layout> {
        let RowTimesteps { values, indices } = self.row_timesteps(video, audio)?;
        Ok(H3Layout {
            timesteps: values,
            timestep_indices: indices,
            token_tags: self.tags.clone(),
            position_ids: self.positions.clone(),
            video_indices: self.video_rows.clone().collect(),
            audio_indices: self.audio_rows.clone().collect(),
            text_indices: self.text_rows.clone().collect(),
        })
    }
}

/// How many audio latents one channel needs to cover a clip of `latent_frames`:
/// 40 per second of its pixel frames at 24 fps, rounded to the nearest.
///
/// # Errors
///
/// If `latent_frames` is not 1 or `5n + 2`.
pub fn audio_latents_per_channel(latent_frames: usize) -> Result<usize> {
    // `5/3` of a whole number is never halfway between two others.
    Ok((5 * pixel_frames(latent_frames)? + 1) / 3)
}

/// Cut a latent `[c, t, h, w]` into video rows `[t·(h/2)·(w/2), c·4]`.
///
/// Rows run frame by frame, then top to bottom, then left to right. Within a
/// row the values run channel by channel, each a 2×2 patch in reading order.
///
/// # Errors
///
/// As [`H3SequenceLayout::new`], for the latent's shape.
pub fn patchify_video(latent: Tensor<4>) -> Result<Tensor<2>> {
    let [c, t, h, w] = latent.dims();
    check_latent([t, h, w])?;
    let (rows, columns) = (h / PATCH, w / PATCH);
    Ok(latent
        .reshape([c, t, rows, PATCH, columns, PATCH])
        .permute([1, 2, 4, 0, 3, 5])
        .reshape([t * rows * columns, c * PATCH * PATCH]))
}

/// The inverse of [`patchify_video`], for a latent of `[frames, height, width]`.
///
/// # Errors
///
/// As [`H3SequenceLayout::new`] for `latent`, or if `rows` does not hold that
/// latent.
pub fn unpatchify_video(rows: Tensor<2>, latent: [usize; 3]) -> Result<Tensor<4>> {
    check_latent(latent)?;
    let [t, h, w] = latent;
    let (grid_rows, columns) = (h / PATCH, w / PATCH);
    let [count, width] = rows.dims();
    ensure!(
        count == t * grid_rows * columns && width.is_multiple_of(PATCH * PATCH),
        "video rows of shape [{count}, {width}] do not hold a {t}x{h}x{w} latent"
    );
    let c = width / (PATCH * PATCH);
    Ok(rows
        .reshape([t, grid_rows, columns, c, PATCH, PATCH])
        .permute([3, 0, 1, 4, 2, 5])
        .reshape([c, t, h, w]))
}

fn check_latent([frames, height, width]: [usize; 3]) -> Result<()> {
    pixel_frames(frames)?;
    for (axis, size) in [("height", height), ("width", width)] {
        ensure!(
            size > 0 && size.is_multiple_of(PATCH),
            "the latent {axis} must be even (pixels in multiples of 32), got {size}"
        );
    }
    Ok(())
}

/// The pixel frames a latent frame count stands for: 1 for a still, `17n + 5`
/// for a clip of `5n + 2`.
fn pixel_frames(latent_frames: usize) -> Result<usize> {
    ensure!(
        latent_frames == 1 || latent_frames % 5 == 2,
        "the latent frame count must be 1 or 5n + 2, got {latent_frames}"
    );
    Ok((0..latent_frames).map(frames_covered).sum())
}

/// Pixel frames the latent frame at `index` covers.
fn frames_covered(index: usize) -> usize {
    FRAMES_PER_LATENT[index % FRAMES_PER_LATENT.len()]
}

/// When each latent frame starts, in rotary units from the first.
fn frame_times(latent_frames: usize) -> Vec<f64> {
    (0..latent_frames)
        .scan(0.0, |clock, index| {
            let start = *clock;
            *clock += UNITS_PER_FRAME * frames_covered(index) as f64;
            Some(start)
        })
        .collect()
}

/// The positions of the patches along one axis of a frame. Both axes share one
/// scale and are centred on 16, so the longer one starts below 0.
fn spatial_axis(size: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = size as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let patches = size / PATCH;
    // numpy's `linspace(left, left + ratio, patches, endpoint=False)`, in its
    // order of operations.
    let step = ((left + ratio) - left) / patches as f64;
    (0..patches)
        .map(|i| (i as f64 * step + left) * SPATIAL_SCALE)
        .collect()
}

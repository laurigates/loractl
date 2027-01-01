//! Clip datasets (#204, stage 5): frame directories, the `17n + 5` frame grid,
//! 32-px buckets and the rank-5 latent cache, offline.
//!
//! The encoders are mocks, as in `dataset_pipeline.rs`. The model family under
//! test is [`DatasetFamily::MINIMAX_H3`]; the Krea 2 image path is exercised
//! only where the two must not meet (bucket alignment, cache keys).

use burn::tensor::{Int, Tensor, TensorData};
use loractl_core::TrainEvent;
use loractl_core::config::{ClipMode, DatasetConfig};
use loractl_core::cpu_device;
use loractl_core::dataset::{
    Bucket, ClipBucket, ClipDataset, ClipReport, DatasetFamily, FrameSnap, PixelConvention,
    decode_clip_for_bucket, decode_image_for_bucket, frame_snap_advisory, generate_buckets,
    plan_clip_dataset, plan_dataset, prepare_clip_dataset, prepare_dataset,
    skipped_images_advisory, stale_cache_files,
};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

const H3: DatasetFamily = DatasetFamily::MINIMAX_H3;
/// The filename form of the fingerprint `"mock-v1"`, as
/// `dataset_pipeline.rs::default_cache_filenames_are_frozen` pins it.
const FP: &str = "mock-v1-98a68dc3451e9947";
const SIDE: u32 = 64;

fn temp_dataset_dir(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    let dir = std::env::temp_dir().join(format!(
        "loractl-{tag}-{}-{nanos}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The red value frame `index` is filled with; distinct for every index used
/// here, so a frame's position in the encoder input names the file it came from.
fn red(index: u32) -> u8 {
    (index * 7 % 251) as u8
}

/// A `width × height` frame of one colour.
fn write_frame(path: &Path, width: u32, height: u32, red: u8) {
    image::RgbImage::from_pixel(width, height, image::Rgb([red, 40, 200]))
        .save(path)
        .expect("write frame");
}

/// A frame directory `name` holding `SIDE`-square frames `indices`, named by
/// `file_name`.
fn write_clip_named(
    dir: &Path,
    name: &str,
    indices: impl IntoIterator<Item = u32>,
    file_name: impl Fn(u32) -> String,
) -> PathBuf {
    let clip = dir.join(name);
    std::fs::create_dir_all(&clip).unwrap();
    for index in indices {
        write_frame(&clip.join(file_name(index)), SIDE, SIDE, red(index));
    }
    clip
}

/// Frames `1..=count`, zero-padded to four digits.
fn write_clip(dir: &Path, name: &str, count: u32) -> PathBuf {
    write_clip_named(dir, name, 1..=count, |i| format!("{i:04}.png"))
}

fn config(dir: &Path, clips: ClipMode) -> DatasetConfig {
    DatasetConfig {
        path: dir.to_path_buf(),
        resolution: SIDE,
        clips,
        ..Default::default()
    }
}

fn flat<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.clone()
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// What H3's pixel convention makes of a channel value.
fn imagenet(value: u8, channel: usize) -> f32 {
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    (value as f32 / 255.0 - mean[channel]) / std[channel]
}

/// The mock video VAE: latent frame `j` is the 16× spatial average of pixel
/// frame `min(4j, last)`, and there are as many latent frames as the family's
/// grid gives the clip.
fn mock_encode_clip(x: Tensor<5>) -> anyhow::Result<Tensor<5>> {
    let [_, c, f, h, w] = x.dims();
    let latents = H3
        .frames
        .expect("H3 has a frame grid")
        .latent_frames(f as u32)
        .expect("the pipeline hands the encoder an on-grid frame count") as usize;
    let frames: Vec<Tensor<5>> = (0..latents)
        .map(|j| {
            let src = (4 * j).min(f - 1);
            let frame: Tensor<4> = x
                .clone()
                .slice([0..1, 0..c, src..src + 1, 0..h, 0..w])
                .reshape([1, c, h, w]);
            burn::tensor::module::avg_pool2d(
                frame,
                burn::tensor::ops::AvgPoolOptions::new([16, 16]).with_stride([16, 16]),
            )
            .reshape([1, c, 1, h / 16, w / 16])
        })
        .collect();
    Ok(Tensor::cat(frames, 2))
}

/// The mock conditioner: one tap, no padding, so the sequence length follows
/// the caption — `[1, s, 1, 8]` with `s = max(len, 1)`.
fn mock_encode_caption(caption: &str) -> anyhow::Result<(Tensor<4>, Tensor<2, Int>)> {
    let device = cpu_device();
    let s = caption.len().max(1);
    let cond = Tensor::from_data(
        TensorData::new(vec![caption.len() as f32; s * 8], [1, s, 1, 8]),
        &device,
    );
    let mask = Tensor::from_data(TensorData::new(vec![1i64; s], [1, s]), &device);
    Ok((cond, mask))
}

/// What a run did, in the order it did it.
#[derive(Debug, Clone, PartialEq)]
enum Seen {
    Skipped(Vec<PathBuf>),
    Snapped(Vec<FrameSnap>),
    Entry {
        name: String,
        cached: bool,
        frames: u32,
    },
    /// The red value of each frame the clip encoder was handed.
    EncodeClip(Vec<f32>),
    EncodeCaption(String),
}

/// The first-pixel red value of every frame of a `[1, 3, f, h, w]` input.
fn frame_reds(x: &Tensor<5>) -> Vec<f32> {
    let [_, _, f, h, w] = x.dims();
    let values = flat(x);
    (0..f).map(|t| values[t * h * w]).collect()
}

/// `prepare_clip_dataset` with the mocks, recording everything observable.
fn prepare(config: &DatasetConfig) -> anyhow::Result<(ClipDataset, Vec<Seen>)> {
    let seen = RefCell::new(Vec::new());
    let prepared = prepare_clip_dataset(
        config,
        &H3,
        "mock-v1",
        &cpu_device(),
        |x| {
            seen.borrow_mut().push(Seen::EncodeClip(frame_reds(&x)));
            mock_encode_clip(x)
        },
        |caption| {
            seen.borrow_mut()
                .push(Seen::EncodeCaption(caption.to_string()));
            mock_encode_caption(caption)
        },
        |report| {
            seen.borrow_mut().push(match report {
                ClipReport::ImagesSkipped(images) => Seen::Skipped(images.to_vec()),
                ClipReport::FramesSnapped(snaps) => Seen::Snapped(snaps.to_vec()),
                ClipReport::Entry { progress, frames } => Seen::Entry {
                    name: progress.name.to_string(),
                    cached: progress.cached,
                    frames,
                },
            })
        },
    )?;
    Ok((prepared, seen.into_inner()))
}

/// The error text of a failed `prepare`.
fn prepare_err(config: &DatasetConfig, must_fail: &str) -> String {
    match prepare(config) {
        Ok(_) => panic!("{must_fail}"),
        Err(e) => format!("{e:#}"),
    }
}

/// The events a trainer emits for a run's reports: a frame snap is one
/// `warning`, as the #179 envelope advisory is.
fn warnings(seen: &[Seen]) -> Vec<TrainEvent> {
    seen.iter()
        .filter_map(|s| match s {
            Seen::Snapped(snaps) => frame_snap_advisory(snaps, &H3),
            _ => None,
        })
        .map(|message| TrainEvent::Warning { message })
        .collect()
}

fn encoded_clips(seen: &[Seen]) -> Vec<&Vec<f32>> {
    seen.iter()
        .filter_map(|s| match s {
            Seen::EncodeClip(reds) => Some(reds),
            _ => None,
        })
        .collect()
}

fn cache_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join(".loractl-cache"))
        .expect("cache dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The content part of a cache file name, computed independently of the crate.
fn content_hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))[..16].to_string()
}

/// A frame directory's content hash: the hash of its frames' hashes, in order.
fn clip_hash(frames: &[PathBuf]) -> String {
    let joined: String = frames
        .iter()
        .map(|f| content_hash(&std::fs::read(f).unwrap()))
        .collect();
    content_hash(joined.as_bytes())
}

// ---------------------------------------------------------------------------
// The frame grid
// ---------------------------------------------------------------------------

/// The rule itself: a still, or `17n + 5` frames for `n ≥ 1`, and `5n + 2`
/// latent frames for the latter.
#[test]
fn the_h3_frame_grid_is_one_or_17n_plus_5() {
    let grid = H3.frames.expect("H3 has a frame grid");
    assert_eq!(grid.to_string(), "17n + 5");
    assert_eq!(grid.shortest_clip(), 22);

    let valid: Vec<u32> = (0..=145).filter(|&f| grid.is_valid(f)).collect();
    assert_eq!(valid, [1, 22, 39, 56, 73, 90, 107, 124, 141]);

    for (frames, latents) in [(1, 1), (22, 7), (39, 12), (56, 17), (124, 37)] {
        assert_eq!(grid.latent_frames(frames), Some(latents), "{frames} frames");
    }
    // Off the grid there is no latent count to promise. 5 is `17n + 5` at
    // `n = 0`, which upstream's own entry point refuses.
    for frames in [0, 2, 5, 17, 21, 23, 120] {
        assert_eq!(grid.latent_frames(frames), None, "{frames} frames");
    }

    // Snapping goes down, never up, and never below the shortest clip.
    for (found, used) in [(1, 1), (22, 22), (23, 22), (38, 22), (39, 39), (120, 107)] {
        assert_eq!(grid.snap_down(found), Some(used), "{found} frames");
    }
    for found in [0, 2, 5, 17, 21] {
        assert_eq!(grid.snap_down(found), None, "{found} frames");
    }

    assert!(
        DatasetFamily::KREA2.frames.is_none(),
        "Krea 2 trains stills"
    );
}

// ---------------------------------------------------------------------------
// Buckets
// ---------------------------------------------------------------------------

/// H3 boxes are multiples of 32 (VAE ×16, patch 2); Krea 2's stay on 16 and
/// stay exactly the set `default_bucket_sets_are_frozen` pins.
#[test]
fn h3_buckets_align_to_32_and_krea2_buckets_are_unchanged() {
    let at = |resolution| DatasetConfig {
        resolution,
        ..Default::default()
    };
    let b = |width, height| Bucket { width, height };

    assert_eq!(H3.align, 32);
    assert_eq!(
        H3.bucket_set(&at(512)).unwrap(),
        vec![
            b(512, 512),
            b(576, 448),
            b(448, 576),
            b(640, 416),
            b(416, 640),
            b(672, 384),
            b(384, 672),
        ]
    );
    assert_eq!(
        H3.bucket_set(&at(64)).unwrap(),
        vec![b(64, 64), b(96, 64), b(64, 96)]
    );

    assert_eq!(DatasetFamily::KREA2.align, 16);
    for resolution in [32, 64, 512, 1024] {
        assert_eq!(
            DatasetFamily::KREA2.bucket_set(&at(resolution)).unwrap(),
            generate_buckets(resolution).unwrap(),
            "the Krea 2 family is the existing generator at {resolution}"
        );
    }
    assert_eq!(
        generate_buckets(512).unwrap()[1..3],
        [b(592, 448), b(448, 592)],
        "16-px boxes, not the 32-px ones above"
    );

    // 528 is on Krea 2's grid and off H3's.
    DatasetFamily::KREA2.bucket_set(&at(528)).unwrap();
    let err = H3.bucket_set(&at(528)).unwrap_err().to_string();
    assert!(
        err.contains("multiple of 32") && err.contains("MiniMax H3"),
        "{err}"
    );
    let err = generate_buckets(1000).unwrap_err().to_string();
    assert!(
        err.contains("multiple of 16") && err.contains("Krea 2"),
        "{err}"
    );

    // The grid mode and its default shortest side follow the family too.
    let grid = DatasetConfig {
        bucketing: loractl_core::config::BucketMode::Grid,
        ..at(512)
    };
    let boxes = H3.bucket_set(&grid).unwrap();
    assert!(
        boxes.len() > 7 && boxes.contains(&b(1024, 256)),
        "{boxes:?}"
    );
    for bucket in boxes {
        assert_eq!(
            (bucket.width % 32, bucket.height % 32),
            (0, 0),
            "{bucket:?}"
        );
    }

    // At 512 half the resolution is on both grids. At 544 it is 272, which is
    // on Krea 2's grid only, so the default shortest side has to follow H3's.
    let grid = DatasetConfig {
        bucketing: loractl_core::config::BucketMode::Grid,
        ..at(544)
    };
    for bucket in H3.bucket_set(&grid).unwrap() {
        assert_eq!(
            (bucket.width % 32, bucket.height % 32),
            (0, 0),
            "{bucket:?}"
        );
    }
}

/// `no_upscale` shrinks to the family's grid: a 50×50 still is a 32×32 box for
/// H3, where Krea 2's 16-px grid would give 48×48.
#[test]
fn no_upscale_fits_to_the_family_alignment() {
    let dir = temp_dataset_dir("clips-no-upscale");
    write_frame(&dir.join("small.png"), 50, 50, 9);
    let (prepared, _) = prepare(&DatasetConfig {
        no_upscale: true,
        ..config(&dir, ClipMode::None)
    })
    .expect("prepare");
    assert_eq!(
        prepared.buckets,
        [ClipBucket {
            width: 32,
            height: 32,
            frames: 1
        }]
    );
    assert_eq!(prepared.items[0].latent_shape, [1, 3, 1, 2, 2]);
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Scanning frame directories
// ---------------------------------------------------------------------------

/// Frames are ordered by their number, not their name: `10.png` follows
/// `9.png`. The encoder input is `[1, 3, f, h, w]` with the frames in that
/// order, in the family's pixel convention.
#[test]
fn frames_are_ordered_by_numeric_index() {
    let dir = temp_dataset_dir("clips-order");
    let clip = write_clip_named(&dir, "walk", 1..=22, |i| format!("{i}.png"));
    std::fs::write(dir.join("walk.txt"), "a dog walks\n").unwrap();

    let (prepared, seen) = prepare(&config(&dir, ClipMode::Snap)).expect("prepare");

    let entry = &prepared.entries[0];
    assert_eq!(entry.source, clip);
    assert_eq!(entry.caption, "a dog walks");
    assert_eq!(entry.found_frames, 22);
    let names: Vec<String> = entry
        .frames
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        (1..=22).map(|i| format!("{i}.png")).collect::<Vec<_>>()
    );

    let want: Vec<f32> = (1..=22).map(|i| imagenet(red(i), 0)).collect();
    assert_eq!(encoded_clips(&seen), [&want]);
    std::fs::remove_dir_all(&dir).ok();
}

/// A prefix before the number is fine (`frame_0001.png`), a start index other
/// than 1 is fine, and hidden files are not frames.
#[test]
fn frame_names_may_carry_a_prefix_and_start_anywhere() {
    let dir = temp_dataset_dir("clips-prefix");
    let clip = write_clip_named(&dir, "pan", 100..122, |i| format!("frame_{i:05}.png"));
    std::fs::write(clip.join(".DS_Store"), "").unwrap();
    let (prepared, seen) = prepare(&config(&dir, ClipMode::Exact)).expect("prepare");
    assert_eq!(prepared.entries[0].frames.len(), 22);
    assert_eq!(prepared.entries[0].caption, "", "no caption file");
    let want: Vec<f32> = (100..122).map(|i| imagenet(red(i), 0)).collect();
    assert_eq!(encoded_clips(&seen), [&want]);
    std::fs::remove_dir_all(&dir).ok();
}

/// Everything wrong with a frame directory is an error that names the file or
/// the directory; nothing is skipped.
#[test]
fn a_malformed_frame_directory_is_an_error_naming_the_file() {
    let fresh = |tag: &str| {
        let dir = temp_dataset_dir(tag);
        let clip = write_clip(&dir, "clip", 22);
        (dir, clip)
    };
    let check = |dir: &Path, fragments: &[&str]| {
        let err = prepare_err(&config(dir, ClipMode::Snap), "a malformed clip must error");
        for fragment in fragments {
            assert!(err.contains(fragment), "expected {fragment:?} in: {err}");
        }
        std::fs::remove_dir_all(dir).ok();
    };

    // A gap.
    let (dir, clip) = fresh("clips-gap");
    std::fs::remove_file(clip.join("0007.png")).unwrap();
    check(&dir, &["clip", "missing frame 7", "0008.png"]);

    // A file that is not an image.
    let (dir, clip) = fresh("clips-notes");
    std::fs::write(clip.join("notes.txt"), "shot on a tripod").unwrap();
    check(&dir, &["notes.txt", "not a numbered"]);

    // An image in a format the scan does not read.
    let (dir, clip) = fresh("clips-webp");
    std::fs::write(clip.join("0023.webp"), "").unwrap();
    check(&dir, &["0023.webp", "not a numbered"]);

    // An image with no number.
    let (dir, clip) = fresh("clips-cover");
    write_frame(&clip.join("cover.png"), SIDE, SIDE, 1);
    check(&dir, &["cover.png", "not a numbered"]);

    // A nested directory.
    let (dir, clip) = fresh("clips-nested");
    std::fs::create_dir(clip.join("takes")).unwrap();
    check(&dir, &["takes", "not a numbered"]);

    // One number twice.
    let (dir, clip) = fresh("clips-twice");
    write_frame(&clip.join("7.png"), SIDE, SIDE, 1);
    check(&dir, &["frame 7", "0007.png", "7.png"]);

    // Two sequences in one directory.
    let (dir, clip) = fresh("clips-prefixes");
    write_frame(&clip.join("b_0023.png"), SIDE, SIDE, 1);
    check(&dir, &["b_0023.png", "prefix"]);

    // A frame of another size.
    let (dir, clip) = fresh("clips-size");
    write_frame(&clip.join("0009.png"), SIDE, SIDE / 2, 1);
    check(&dir, &["0009.png", "64×32", "64×64"]);

    // No frames at all.
    let dir = temp_dataset_dir("clips-empty");
    std::fs::create_dir(dir.join("empty")).unwrap();
    write_frame(&dir.join("still.png"), SIDE, SIDE, 1);
    check(&dir, &["empty", "no frames"]);
}

/// Hidden directories (the cache itself) are never clips, and with
/// `clips: none` no directory is.
#[test]
fn directories_are_clips_only_when_asked_for() {
    let dir = temp_dataset_dir("clips-off");
    write_frame(&dir.join("still.png"), SIDE, SIDE, 1);
    let junk = dir.join("notes");
    std::fs::create_dir(&junk).unwrap();
    std::fs::write(junk.join("todo.md"), "").unwrap();

    let (prepared, _) = prepare(&config(&dir, ClipMode::None)).expect("directories are ignored");
    assert_eq!(prepared.entries.len(), 1);
    assert!(dir.join(".loractl-cache").is_dir());

    // The same folder with clips on: the stray directory is refused, the
    // cache directory still is not looked at.
    let err = prepare_err(
        &config(&dir, ClipMode::Snap),
        "a stray directory must error",
    );
    assert!(err.contains("todo.md"), "{err}");
    std::fs::remove_dir_all(&junk).unwrap();
    prepare(&config(&dir, ClipMode::Snap)).expect("only the hidden cache directory is left");

    // A folder of frame directories alone is empty to `clips: none`.
    std::fs::remove_file(dir.join("still.png")).unwrap();
    write_clip(&dir, "clip", 22);
    let err = prepare_err(&config(&dir, ClipMode::None), "no stills and no clips read");
    assert!(err.contains("no .png/.jpg/.jpeg images"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Frame snapping, and how it is reported
// ---------------------------------------------------------------------------

/// A clip on the grid is used whole, and nothing is reported about it.
#[test]
fn an_on_grid_clip_is_not_snapped_and_raises_no_event() {
    let dir = temp_dataset_dir("clips-on-grid");
    write_clip(&dir, "a", 22);
    write_clip(&dir, "b", 39);
    for mode in [ClipMode::Snap, ClipMode::Exact] {
        let (prepared, seen) = prepare(&config(&dir, mode)).expect("prepare");
        assert!(prepared.frame_snaps().is_empty());
        assert!(warnings(&seen).is_empty(), "{seen:?}");
        let used: Vec<(u32, usize)> = prepared
            .entries
            .iter()
            .map(|e| (e.found_frames, e.frames.len()))
            .collect();
        assert_eq!(used, [(22, 22), (39, 39)]);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A clip off the grid keeps its FIRST frames, and the loss is reported once,
/// before anything is encoded, and recorded in the plan.
#[test]
fn an_off_grid_clip_snaps_down_to_its_first_frames_and_raises_one_event() {
    let dir = temp_dataset_dir("clips-off-grid");
    let long = write_clip(&dir, "long", 45);
    let short = write_clip(&dir, "short", 25);
    write_clip(&dir, "whole", 22);

    let (prepared, seen) = prepare(&config(&dir, ClipMode::Snap)).expect("prepare");

    let snaps = vec![
        FrameSnap {
            source: long,
            found: 45,
            used: 39,
        },
        FrameSnap {
            source: short,
            found: 25,
            used: 22,
        },
    ];
    assert_eq!(prepared.frame_snaps(), snaps, "recorded in the plan");
    assert_eq!(
        seen[0],
        Seen::Snapped(snaps.clone()),
        "reported first: before any entry and any encode"
    );
    assert_eq!(
        seen.iter()
            .filter(|s| matches!(s, Seen::Snapped(_)))
            .count(),
        1
    );

    // The event a trainer emits for it.
    let events = warnings(&seen);
    assert_eq!(events.len(), 1, "one warning, not one per clip");
    let json = serde_json::to_value(&events[0]).unwrap();
    assert_eq!(json["type"], "warning");
    let message = json["message"].as_str().unwrap();
    for fragment in [
        "2 clips",
        "MiniMax H3",
        "17n + 5",
        "long 45 → 39",
        "short 25 → 22",
        "first frames",
        "dataset.clips: exact",
    ] {
        assert!(
            message.contains(fragment),
            "expected {fragment:?} in: {message}"
        );
    }
    assert!(!message.contains("whole"), "{message}");

    // Each entry is reported with the count it trains on, not the count found.
    let reported: Vec<(&str, u32)> = seen
        .iter()
        .filter_map(|s| match s {
            Seen::Entry { name, frames, .. } => Some((name.as_str(), *frames)),
            _ => None,
        })
        .collect();
    assert_eq!(reported, [("long", 39), ("short", 22), ("whole", 22)]);

    // The frames kept are the first ones: the encoder saw 1..=39 and 1..=22.
    let first = |n: u32| -> Vec<f32> { (1..=n).map(|i| imagenet(red(i), 0)).collect() };
    assert_eq!(encoded_clips(&seen), [&first(39), &first(22), &first(22)]);
    assert_eq!(prepared.entries[0].frames.len(), 39);
    assert!(prepared.entries[0].frames[38].ends_with("0039.png"));
    assert_eq!(prepared.buckets[prepared.entries[0].bucket].frames, 39);

    // The training-side entry point reports the same thing.
    let mut planned_snaps = Vec::new();
    plan_clip_dataset(&config(&dir, ClipMode::Snap), &H3, "mock-v1", |r| {
        if let ClipReport::FramesSnapped(s) = r {
            planned_snaps.push(s.to_vec());
        }
    })
    .expect("warm plan");
    assert_eq!(planned_snaps, [snaps]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The advisory names at most three clips and counts the rest.
#[test]
fn the_snap_advisory_stays_one_line_for_many_clips() {
    let snaps: Vec<FrameSnap> = (0..5)
        .map(|i| FrameSnap {
            source: PathBuf::from(format!("/data/clip_{i}")),
            found: 30,
            used: 22,
        })
        .collect();
    let message = frame_snap_advisory(&snaps, &H3).expect("five clips were trimmed");
    assert!(message.contains("5 clips"), "{message}");
    assert!(message.contains("clip_2 30 → 22"), "{message}");
    assert!(!message.contains("clip_3"), "{message}");
    assert!(message.contains('…'), "{message}");
    assert_eq!(frame_snap_advisory(&[], &H3), None, "nothing to report");
}

/// Images in a format the scan does not read are reported before anything
/// else, by both entry points, and not at all when there are none.
#[test]
fn stills_in_unread_formats_are_reported_before_anything_else() {
    let dir = temp_dataset_dir("clips-skipped");
    write_frame(&dir.join("photo.png"), SIDE, SIDE, 30);
    write_clip(&dir, "long", 25);
    let config = config(&dir, ClipMode::Snap);
    let (_, seen) = prepare(&config).expect("nothing to skip");
    assert!(
        !seen.iter().any(|s| matches!(s, Seen::Skipped(_))),
        "{seen:?}"
    );

    let skipped = vec![dir.join("a.webp"), dir.join("b.HEIC")];
    for path in skipped.iter().rev() {
        std::fs::write(path, "not read").unwrap();
    }
    let (_, seen) = prepare(&config).expect("skipped images are not an error");
    assert_eq!(seen[0], Seen::Skipped(skipped.clone()));
    assert!(matches!(seen[1], Seen::Snapped(_)), "{seen:?}");
    assert_eq!(
        seen.iter()
            .filter(|s| matches!(s, Seen::Skipped(_)))
            .count(),
        1
    );
    let message = skipped_images_advisory(&dir, &skipped).expect("two images are skipped");
    assert!(
        message.contains("2 image(s) in other formats (a.webp, b.HEIC)"),
        "{message}"
    );
    assert_eq!(skipped_images_advisory(&dir, &[]), None);

    let mut planned = Vec::new();
    plan_clip_dataset(&config, &H3, "mock-v1", |r| {
        if let ClipReport::ImagesSkipped(images) = r {
            planned.push(images.to_vec());
        }
    })
    .expect("warm plan");
    assert_eq!(planned, [skipped]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The advisories `text` (a source file) must turn into warnings and does not.
/// Empty for a file that does not run the clip encode.
fn missing_clip_advisories(text: &str) -> Vec<&'static str> {
    let code: String = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    if !code.contains("prepare_clip_dataset(") {
        return Vec::new();
    }
    ["frame_snap_advisory(", "skipped_images_advisory("]
        .into_iter()
        .filter(|call| !code.contains(call))
        .collect()
}

/// Tripwire for #204: nothing in core runs the clip encode yet, so nothing
/// emits its warnings. The file that first calls `prepare_clip_dataset` must
/// send both advisories to its event sink.
#[test]
fn whatever_runs_the_clip_encode_also_reports_its_advisories() {
    assert_eq!(
        missing_clip_advisories("prepare_clip_dataset(&c, |r| {})"),
        ["frame_snap_advisory(", "skipped_images_advisory("]
    );
    assert!(missing_clip_advisories("// prepare_clip_dataset(").is_empty());

    let mut pending = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    let mut scanned = 0;
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).expect("read src") {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                scanned += 1;
                // The definition site.
                if path.ends_with("src/dataset.rs") {
                    continue;
                }
                let missing = missing_clip_advisories(&std::fs::read_to_string(&path).unwrap());
                assert!(
                    missing.is_empty(),
                    "{} calls prepare_clip_dataset without {missing:?}: emit each as a \
                     TrainEvent::Warning from the ClipReport callback",
                    path.display()
                );
            }
        }
    }
    assert!(scanned > 10, "the scan read only {scanned} files");
}

/// Under `clips: exact` an off-grid clip is an error, not a trim.
#[test]
fn exact_mode_refuses_an_off_grid_clip() {
    let dir = temp_dataset_dir("clips-exact");
    write_clip(&dir, "long", 45);
    let err = prepare_err(&config(&dir, ClipMode::Exact), "exact must not trim");
    for fragment in ["long", "45 frames", "17n + 5", "39", "56", "dataset.clips"] {
        assert!(err.contains(fragment), "expected {fragment:?} in: {err}");
    }
    assert!(
        !dir.join(".loractl-cache").exists(),
        "refused before the cache was touched"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A clip shorter than the shortest the VAE round-trips is an error naming the
/// directory and the count, in either mode. One frame is a still.
#[test]
fn a_too_short_clip_is_an_error_unless_it_is_one_frame() {
    for (frames, mode) in [
        (21, ClipMode::Snap),
        (2, ClipMode::Snap),
        (5, ClipMode::Exact),
    ] {
        let dir = temp_dataset_dir("clips-short");
        write_clip(&dir, "brief", frames);
        let err = prepare_err(&config(&dir, mode), "a too-short clip must error");
        for fragment in ["brief", &format!("{frames} frames"), "22", "17n + 5"] {
            assert!(err.contains(fragment), "expected {fragment:?} in: {err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    let dir = temp_dataset_dir("clips-one");
    write_clip(&dir, "single", 1);
    let (prepared, seen) = prepare(&config(&dir, ClipMode::Exact)).expect("one frame is a still");
    assert_eq!(prepared.buckets[0].frames, 1);
    assert_eq!(prepared.items[0].latent_shape, [1, 3, 1, 4, 4]);
    assert!(warnings(&seen).is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// The rank-5 latent cache
// ---------------------------------------------------------------------------

/// The fixture the cache tests share: a 4:3 still, a 22-frame clip, a 39-frame
/// clip and a second 22-frame clip, with captions of different lengths.
fn write_mixed_fixture(dir: &Path) {
    write_frame(&dir.join("photo.png"), 100, 75, 90);
    write_clip(dir, "a_walk", 22);
    write_clip(dir, "b_run", 39);
    write_clip(dir, "c_jump", 22);
    std::fs::write(dir.join("photo.txt"), "a photo").unwrap();
    std::fs::write(dir.join("a_walk.txt"), "a dog walks across a field").unwrap();
    std::fs::write(dir.join("c_jump.txt"), "jump").unwrap();
}

/// Cold encode, warm rerun, plan and load: the latents are `[1, c, t, h, w]`,
/// the second pass calls no encoder, and what loads is what was encoded.
#[test]
fn clips_round_trip_the_rank_5_cache_and_a_warm_rerun_never_encodes() {
    let dir = temp_dataset_dir("clips-round-trip");
    write_mixed_fixture(&dir);
    let config = config(&dir, ClipMode::Snap);
    let device = cpu_device();

    let (cold, seen) = prepare(&config).expect("cold prepare");

    // Scan order is path order, stills and clips alike, and every entry is
    // reported with the frame count it trains on.
    let entries: Vec<(&str, u32)> = seen
        .iter()
        .filter_map(|s| match s {
            Seen::Entry {
                name,
                cached,
                frames,
            } => {
                assert!(!cached, "{name} cannot be cached on a cold run");
                Some((name.as_str(), *frames))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        entries,
        [
            ("a_walk", 22),
            ("b_run", 39),
            ("c_jump", 22),
            ("photo.png", 1)
        ]
    );
    assert_eq!(encoded_clips(&seen).len(), 4);

    // The bucket carries the frame count; the latent is rank 5 with the
    // grid's latent frames on axis 2.
    let bucket = |width, height, frames| ClipBucket {
        width,
        height,
        frames,
    };
    assert_eq!(
        cold.buckets,
        [bucket(64, 64, 22), bucket(64, 64, 39), bucket(96, 64, 1)]
    );
    let shapes: Vec<[usize; 5]> = cold.items.iter().map(|i| i.latent_shape).collect();
    assert_eq!(
        shapes,
        [
            [1, 3, 7, 4, 4],
            [1, 3, 12, 4, 4],
            [1, 3, 7, 4, 4],
            [1, 3, 1, 4, 6]
        ]
    );
    // One tap, no padding: the conditioning length follows the caption.
    let lengths: Vec<usize> = cold.items.iter().map(|i| i.cond_shape[1]).collect();
    assert_eq!(lengths, [26, 1, 4, 7]);
    assert_eq!(cold.items[0].cond_shape, [1, 26, 1, 8]);
    assert_eq!(cold.items[0].mask_shape, [1, 26]);

    // The file names: `{name}.{w}x{h}x{frames}.{hash}.{fingerprint}`.
    let frames_of = |name: &str, count: u32| -> Vec<PathBuf> {
        (1..=count)
            .map(|i| dir.join(name).join(format!("{i:04}.png")))
            .collect()
    };
    let caption = |text: &str| content_hash(text.as_bytes());
    let mut expected = vec![
        format!(
            "a_walk.64x64x22.{}.{FP}.latent.safetensors",
            clip_hash(&frames_of("a_walk", 22))
        ),
        format!(
            "b_run.64x64x39.{}.{FP}.latent.safetensors",
            clip_hash(&frames_of("b_run", 39))
        ),
        format!(
            "c_jump.64x64x22.{}.{FP}.latent.safetensors",
            clip_hash(&frames_of("c_jump", 22))
        ),
        format!(
            "photo.png.96x64x1.{}.{FP}.latent.safetensors",
            content_hash(&std::fs::read(dir.join("photo.png")).unwrap())
        ),
        format!(
            "a_walk.{}.{FP}.cond.safetensors",
            caption("a dog walks across a field")
        ),
        format!("b_run.{}.{FP}.cond.safetensors", caption("")),
        format!("c_jump.{}.{FP}.cond.safetensors", caption("jump")),
        format!("photo.{}.{FP}.cond.safetensors", caption("a photo")),
    ];
    expected.sort();
    assert_eq!(cache_names(&dir), expected);

    // Warm: encoders that panic, and every entry reported as cached.
    let mut cached = Vec::new();
    let warm = prepare_clip_dataset(
        &config,
        &H3,
        "mock-v1",
        &device,
        |_: Tensor<5>| -> anyhow::Result<Tensor<5>> {
            panic!("the clip encoder ran on a warm cache")
        },
        |_: &str| -> anyhow::Result<(Tensor<4>, Tensor<2, Int>)> {
            panic!("the caption encoder ran on a warm cache")
        },
        |report| {
            if let ClipReport::Entry { progress, .. } = report {
                cached.push(progress.cached);
            }
        },
    )
    .expect("warm prepare");
    assert_eq!(cached, [true; 4]);
    assert_eq!(warm.items, cold.items);
    assert_eq!(warm.content_hash, cold.content_hash);

    // The training path takes no encoder at all.
    let planned = plan_clip_dataset(&config, &H3, "mock-v1", |_| {}).expect("warm plan");
    assert_eq!(planned.items, cold.items);
    assert_eq!(planned.buckets, cold.buckets);
    assert_eq!(planned.content_hash, cold.content_hash);

    // One item per batch, shape by shape: the two 22-frame clips, then the
    // 39-frame one, then the still.
    let plans = planned.batches();
    let order: Vec<(usize, usize)> = plans.iter().map(|p| (p.bucket, p.item)).collect();
    assert_eq!(order, [(0, 0), (0, 2), (1, 1), (2, 3)]);

    // What loads is what the encoder produced.
    let batch = planned.load_batch(&plans[2], &device).expect("load b_run");
    assert_eq!(batch.latents.dims(), [1, 3, 12, 4, 4]);
    assert_eq!(batch.conditioning.dims(), [1, 1, 1, 8]);
    assert_eq!(batch.mask.dims(), [1, 1]);
    let latents = flat(&batch.latents);
    for (j, frame) in latents[..12 * 16].chunks(16).enumerate() {
        // Latent frame `j` of the mock is pixel frame `min(4j, 38)`, i.e.
        // file `min(4j, 38) + 1`.
        let want = imagenet(red((4 * j as u32).min(38) + 1), 0);
        for &got in frame {
            assert!(
                (got - want).abs() < 1e-5,
                "latent frame {j}: {got} vs {want}"
            );
        }
    }
    let still = planned.load_batch(&plans[3], &device).expect("load photo");
    assert_eq!(still.latents.dims(), [1, 3, 1, 4, 6]);
    // Through a real resize, so within one 8-bit level.
    assert!((flat(&still.latents)[0] - imagenet(90, 0)).abs() < 0.02);
    assert_eq!(flat(&still.conditioning), vec![7.0; 7 * 8]);

    // A planned file that changes shape under the run is a loud error.
    std::fs::copy(&planned.items[0].latent_path, &planned.items[1].latent_path).unwrap();
    let err = match planned.load_batch(&plans[2], &device) {
        Ok(_) => panic!("a reshaped latent must error"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        err.contains("changed since the run was planned") && err.contains("[1, 3, 12, 4, 4]"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A cold cache on the training path is an error naming the file it wanted.
#[test]
fn planning_cold_clips_names_the_missing_file() {
    let dir = temp_dataset_dir("clips-plan-cold");
    write_clip(&dir, "walk", 22);
    let err = plan_clip_dataset(&config(&dir, ClipMode::Snap), &H3, "mock-v1", |_| {})
        .expect_err("a cold cache must error");
    let err = format!("{err:#}");
    assert!(err.contains("cache miss after the encode phase"), "{err}");
    assert!(err.contains("walk.64x64x22."), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// An encoder whose latent-frame count disagrees with the grid is caught when
/// it is written, and a cached one when it is read.
#[test]
fn a_latent_with_the_wrong_frame_count_is_refused() {
    let dir = temp_dataset_dir("clips-latent-frames");
    write_clip(&dir, "walk", 22);
    let config = config(&dir, ClipMode::Snap);
    let device = cpu_device();
    // Ten latent frames for 22 pixel frames: a VAE that forgot its token drop.
    let wrong = |_: Tensor<5>| -> anyhow::Result<Tensor<5>> {
        Ok(Tensor::zeros([1, 3, 10, 4, 4], &cpu_device()))
    };

    let err = prepare_clip_dataset(
        &config,
        &H3,
        "mock-v1",
        &device,
        wrong,
        mock_encode_caption,
        |_| {},
    )
    .err()
    .map(|e| format!("{e:#}"))
    .expect("a wrong latent frame count must error");
    for fragment in ["walk", "10 latent frames", "22 frames", "7"] {
        assert!(err.contains(fragment), "expected {fragment:?} in: {err}");
    }
    assert!(
        !cache_names(&dir)
            .iter()
            .any(|n| n.ends_with(".latent.safetensors")),
        "the wrong latent must not be cached"
    );

    // The same tensor planted in the cache under the right name.
    let (prepared, _) = prepare(&config).expect("prepare");
    let bytes: Vec<u8> = vec![0u8; 3 * 10 * 4 * 4 * 4];
    safetensors::serialize_to_file(
        vec![(
            "latent",
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![1, 3, 10, 4, 4],
                &bytes,
            )
            .unwrap(),
        )],
        None,
        &prepared.items[0].latent_path,
    )
    .unwrap();
    for err in [
        plan_clip_dataset(&config, &H3, "mock-v1", |_| {})
            .err()
            .map(|e| format!("{e:#}")),
        prepare(&config).err().map(|e| format!("{e:#}")),
    ] {
        let err = err.expect("a cached latent with the wrong frame count must error");
        assert!(
            err.contains("10 latent frames") && err.contains(".loractl-cache"),
            "{err}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A Krea 2 entry and an H3 entry for the same image can never stand in for
/// each other: the names differ even under one fingerprint, and each path
/// refuses the other's tensor when it is planted under its own name.
#[test]
fn an_h3_cache_entry_and_a_krea2_cache_entry_never_collide() {
    let dir = temp_dataset_dir("clips-collision");
    write_frame(&dir.join("a.png"), SIDE, SIDE, 30);
    std::fs::write(dir.join("a.txt"), "a caption").unwrap();
    let krea2 = DatasetConfig {
        path: dir.clone(),
        resolution: SIDE,
        ..Default::default()
    };
    let h3 = config(&dir, ClipMode::None);
    let device = cpu_device();
    let krea2_latent = |x: Tensor<4>| -> anyhow::Result<Tensor<4>> {
        Ok(burn::tensor::module::avg_pool2d(
            x,
            burn::tensor::ops::AvgPoolOptions::new([8, 8]).with_stride([8, 8]),
        ))
    };
    let krea2_caption = |_: &str| -> anyhow::Result<(Tensor<4>, Tensor<2, Int>)> {
        let device = cpu_device();
        Ok((
            Tensor::zeros([1, 4, 2, 8], &device),
            Tensor::from_data(TensorData::new(vec![1i64; 4], [1, 4]), &device),
        ))
    };

    // Distinct fingerprints, as two trainers have: nothing is shared.
    let image = prepare_dataset(
        &krea2,
        "krea2-fp",
        &device,
        krea2_latent,
        krea2_caption,
        |_| {},
    )
    .expect("Krea 2 prepare");
    let clip = prepare_clip_dataset(
        &h3,
        &H3,
        "h3-fp",
        &device,
        mock_encode_clip,
        mock_encode_caption,
        |_| {},
    )
    .expect("H3 prepare");
    let names = cache_names(&dir);
    assert_eq!(
        names.len(),
        4,
        "two latents and two conditionings: {names:?}"
    );
    assert_eq!(image.items[0].latent_shape, [1, 3, 8, 8]);
    assert_eq!(clip.items[0].latent_shape, [1, 3, 1, 4, 4]);

    // One fingerprint for both, which only a caller's mistake produces: the
    // latents still have names of their own.
    std::fs::remove_dir_all(dir.join(".loractl-cache")).unwrap();
    let image = prepare_dataset(
        &krea2,
        "mock-v1",
        &device,
        krea2_latent,
        krea2_caption,
        |_| {},
    )
    .expect("Krea 2 prepare");
    let (clip, _) = prepare(&h3).expect("H3 prepare");
    let hash = content_hash(&std::fs::read(dir.join("a.png")).unwrap());
    let (image_path, clip_path) = (&image.items[0].latent_path, &clip.items[0].latent_path);
    assert!(image_path.ends_with(format!("a.png.64x64.{hash}.{FP}.latent.safetensors")));
    assert!(clip_path.ends_with(format!("a.png.64x64x1.{hash}.{FP}.latent.safetensors")));

    // Planted under the other family's name, each is refused by rank.
    let (image_bytes, clip_bytes) = (
        std::fs::read(image_path).unwrap(),
        std::fs::read(clip_path).unwrap(),
    );
    std::fs::write(clip_path, &image_bytes).unwrap();
    let err = format!(
        "{:#}",
        plan_clip_dataset(&h3, &H3, "mock-v1", |_| {}).expect_err("a rank-4 latent is not H3's")
    );
    assert!(err.contains("rank-4, expected rank-5"), "{err}");
    let err = prepare_err(&h3, "a rank-4 latent must not be a hit");
    assert!(err.contains("rank-4, expected rank-5"), "{err}");

    std::fs::write(clip_path, &clip_bytes).unwrap();
    std::fs::write(image_path, &clip_bytes).unwrap();
    let err = format!(
        "{:#}",
        plan_dataset(&krea2, "mock-v1", |_| {}).expect_err("a rank-5 latent is not Krea 2's")
    );
    assert!(err.contains("rank-5, expected rank-4"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Editing a frame the clip trains on re-encodes that clip; editing one past
/// the snapped length, or another clip's caption, does not.
#[test]
fn only_an_edit_to_a_trained_frame_re_encodes_the_clip() {
    let dir = temp_dataset_dir("clips-edit");
    let clip = write_clip(&dir, "long", 25);
    write_clip(&dir, "other", 22);
    let config = config(&dir, ClipMode::Snap);
    let (first, seen) = prepare(&config).expect("cold");
    assert_eq!(encoded_clips(&seen).len(), 2);

    // Frame 24 is past the 22 the clip trains on.
    write_frame(&clip.join("0024.png"), SIDE, SIDE, 250);
    let (same, seen) = prepare(&config).expect("an untrained frame changed");
    assert!(encoded_clips(&seen).is_empty(), "{seen:?}");
    assert_eq!(same.content_hash, first.content_hash);

    // Frame 5 is trained on.
    write_frame(&clip.join("0005.png"), SIDE, SIDE, 250);
    assert!(
        plan_clip_dataset(&config, &H3, "mock-v1", |_| {}).is_err(),
        "planning must not serve the latent of the old frames"
    );
    let (edited, seen) = prepare(&config).expect("a trained frame changed");
    let encoded = encoded_clips(&seen);
    assert_eq!(encoded.len(), 1, "only the edited clip");
    assert_eq!(encoded[0][4], imagenet(250, 0), "frame 5 is the new one");
    assert_ne!(edited.content_hash, first.content_hash);
    assert_ne!(edited.items[0].latent_path, first.items[0].latent_path);
    assert_eq!(edited.items[1], first.items[1]);

    // A caption edit re-encodes a caption and no clip.
    std::fs::write(dir.join("other.txt"), "now captioned").unwrap();
    let (_, seen) = prepare(&config).expect("a caption changed");
    assert!(encoded_clips(&seen).is_empty());
    assert!(seen.contains(&Seen::EncodeCaption("now captioned".into())));
    std::fs::remove_dir_all(&dir).ok();
}

/// A frame rewritten while its clip is being encoded must not be cached under
/// the hash taken before the edit.
#[test]
fn a_frame_edited_during_the_encode_is_an_error() {
    let dir = temp_dataset_dir("clips-edit-race");
    let clip = write_clip(&dir, "a", 22);
    write_clip(&dir, "b", 22);
    let target = dir.join("b").join("0003.png");
    let err = prepare_clip_dataset(
        &config(&dir, ClipMode::Snap),
        &H3,
        "mock-v1",
        &cpu_device(),
        |x| {
            // Runs while `a` is encoded, before `b` is decoded.
            write_frame(&target, SIDE, SIDE, 250);
            mock_encode_clip(x)
        },
        mock_encode_caption,
        |_| {},
    )
    .err()
    .map(|e| format!("{e:#}"))
    .expect("a frame that changed under the encode must error");
    assert!(
        err.contains("changed while") && err.contains(&dir.join("b").display().to_string()),
        "{err}"
    );
    assert!(
        !cache_names(&dir)
            .iter()
            .any(|n| n.starts_with("b.64x64x22."))
    );
    assert!(clip.is_dir());
    std::fs::remove_dir_all(&dir).ok();
}

/// `loractl cache prune` must keep a live clip's entries and list superseded
/// ones, including in a folder that holds no still at all.
#[test]
fn stale_cache_files_understands_clip_entries() {
    let dir = temp_dataset_dir("clips-stale");
    let clip = write_clip(&dir, "long.take", 25);
    write_clip(&dir, "other", 22);
    std::fs::write(dir.join("long.take.txt"), "a long take").unwrap();
    let config = config(&dir, ClipMode::Snap);
    let (first, _) = prepare(&config).expect("cold");
    assert_eq!(
        stale_cache_files(&dir).unwrap(),
        Vec::<PathBuf>::new(),
        "every entry is live: {:?}",
        cache_names(&dir)
    );

    // An untrained frame changes nothing.
    write_frame(&clip.join("0025.png"), SIDE, SIDE, 250);
    assert_eq!(stale_cache_files(&dir).unwrap(), Vec::<PathBuf>::new());

    // A trained frame and a caption change: both old entries are stale, the
    // re-encoded ones and the other clip's are not.
    write_frame(&clip.join("0001.png"), SIDE, SIDE, 250);
    std::fs::write(dir.join("long.take.txt"), "edited").unwrap();
    prepare(&config).expect("re-encode");
    let mut expected = vec![
        first.items[0].latent_path.clone(),
        first.items[0].cond_path.clone(),
    ];
    expected.sort();
    assert_eq!(stale_cache_files(&dir).unwrap(), expected);

    // A removed clip's entries are stale too.
    std::fs::remove_dir_all(dir.join("other")).unwrap();
    let stale = stale_cache_files(&dir).unwrap();
    assert!(stale.contains(&first.items[1].latent_path), "{stale:?}");
    assert!(stale.contains(&first.items[1].cond_path), "{stale:?}");
    assert_eq!(stale.len(), 4);
    std::fs::remove_dir_all(&dir).ok();
}

/// A still the clip pipeline cached is judged by its own bytes: live as
/// encoded, stale once the image is edited or removed.
#[test]
fn stale_cache_files_judges_a_clip_pipeline_still_by_its_content() {
    let dir = temp_dataset_dir("clips-stale-still");
    let photo = dir.join("photo.png");
    write_frame(&photo, 100, 75, 90);
    write_clip(&dir, "walk", 22);
    let config = config(&dir, ClipMode::Snap);
    let (first, _) = prepare(&config).expect("cold");
    let (old_still, clip) = (&first.items[0], &first.items[1]);
    let name = old_still.latent_path.file_name().unwrap().to_string_lossy();
    assert!(name.starts_with("photo.png.96x64x1."), "{name}");
    assert_eq!(stale_cache_files(&dir).unwrap(), Vec::<PathBuf>::new());

    write_frame(&photo, 100, 75, 250);
    let old_latent = vec![old_still.latent_path.clone()];
    assert_eq!(stale_cache_files(&dir).unwrap(), old_latent);
    let (second, _) = prepare(&config).expect("re-encode");
    assert_eq!(stale_cache_files(&dir).unwrap(), old_latent);

    // With the image gone its entries are stale, and the clip's are not.
    std::fs::remove_file(&photo).unwrap();
    let mut expected = vec![
        old_still.latent_path.clone(),
        second.items[0].latent_path.clone(),
        old_still.cond_path.clone(),
    ];
    expected.sort();
    let stale = stale_cache_files(&dir).unwrap();
    assert_eq!(stale, expected);
    assert!(!stale.contains(&clip.latent_path) && !stale.contains(&clip.cond_path));
    std::fs::remove_dir_all(&dir).ok();
}

/// A cache the image pipeline wrote is judged by the images alone, whatever
/// the subfolders hold: loractl's own previews (`sample-100.png`) are numbered
/// frames by name, and a folder whose images were moved away must still be an
/// error, not a cache to delete.
#[test]
fn a_subfolder_of_previews_does_not_make_an_image_cache_prunable() {
    let dir = temp_dataset_dir("clips-stale-previews");
    let dog = dir.join("dog.png");
    write_frame(&dog, SIDE, SIDE, 30);
    write_frame(&dir.join("out.png"), SIDE, SIDE, 60);
    let out = dir.join("out");
    std::fs::create_dir(&out).unwrap();
    write_frame(&out.join("sample-100.png"), SIDE, SIDE, 90);
    let krea2 = DatasetConfig {
        path: dir.clone(),
        resolution: SIDE,
        ..Default::default()
    };
    let image = prepare_dataset(
        &krea2,
        "mock-v1",
        &cpu_device(),
        |x: Tensor<4>| Ok(x),
        mock_encode_caption,
        |_| {},
    )
    .expect("Krea 2 prepare");
    assert_eq!(stale_cache_files(&dir).unwrap(), Vec::<PathBuf>::new());

    // `out/` does not stand in for the removed `out.png`.
    std::fs::remove_file(dir.join("out.png")).unwrap();
    let mut expected = vec![
        image.items[1].latent_path.clone(),
        image.items[1].cond_path.clone(),
    ];
    expected.sort();
    assert_eq!(stale_cache_files(&dir).unwrap(), expected);

    // With every image gone the folder is refused, with or without a cache.
    std::fs::rename(&dog, out.join("dog.png")).unwrap();
    let refused = |why: &str| {
        let err = stale_cache_files(&dir).expect_err(why).to_string();
        assert!(err.contains("no .png/.jpg/.jpeg images"), "{why}: {err}");
    };
    refused("an image cache whose images are gone");

    // Clip-pipeline latents of stills that are gone too change nothing: `out`
    // is not a clip this cache knows.
    let still = dir.join("photo.png");
    write_frame(&still, SIDE, SIDE, 120);
    prepare(&config(&dir, ClipMode::None)).expect("a still through the clip pipeline");
    std::fs::remove_file(&still).unwrap();
    refused("no cached latent belongs to a subfolder");

    std::fs::remove_dir_all(dir.join(".loractl-cache")).unwrap();
    refused("no cache at all");
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Pixels, RNG, config
// ---------------------------------------------------------------------------

/// The decode hands back `[3, f, h, w]` in the convention it was asked for:
/// ImageNet-normalised `[0, 1]` for H3, and for `[-1, 1]` exactly the values
/// the image path produces.
#[test]
fn clip_pixels_follow_the_requested_convention() {
    let dir = temp_dataset_dir("clips-pixels");
    let frames: Vec<PathBuf> = (0..3)
        .map(|i| {
            let path = dir.join(format!("{i}.png"));
            image::RgbImage::from_fn(64, 32, |x, y| {
                image::Rgb([(x * 3 + i) as u8, (y * 5) as u8, (x + y + 100) as u8])
            })
            .save(&path)
            .unwrap();
            path
        })
        .collect();
    let bucket = Bucket {
        width: 64,
        height: 32,
    };
    let plane = 64 * 32;

    assert_eq!(
        H3.pixels,
        PixelConvention::Normalized {
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    );
    let h3 = decode_clip_for_bucket(&frames, bucket, H3.pixels).expect("decode");
    assert_eq!(h3.len(), 3 * 3 * plane);
    for t in 0..3usize {
        for y in 0..32usize {
            for x in 0..64usize {
                let pixel = [(x * 3 + t) as u8, (y * 5) as u8, (x + y + 100) as u8];
                for c in 0..3usize {
                    let got = h3[c * 3 * plane + t * plane + y * 64 + x];
                    let want = imagenet(pixel[c], c);
                    assert_eq!(got, want, "frame {t} pixel ({x},{y}) channel {c}");
                }
            }
        }
    }
    assert_eq!(imagenet(0, 0), (0.0 - 0.485) / 0.229);
    assert_eq!(imagenet(255, 2), (1.0 - 0.406) / 0.225);

    assert_eq!(DatasetFamily::KREA2.pixels, PixelConvention::SignedUnit);
    let signed = decode_clip_for_bucket(&frames, bucket, PixelConvention::SignedUnit).unwrap();
    for (t, frame) in frames.iter().enumerate() {
        let image = decode_image_for_bucket(frame, bucket).unwrap();
        for c in 0..3usize {
            let clip_plane = &signed[c * 3 * plane + t * plane..][..plane];
            let image_plane = &image[c * plane..][..plane];
            assert!(
                clip_plane
                    .iter()
                    .zip(image_plane)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "frame {t} channel {c} differs from the image path"
            );
        }
    }

    // A corrupt frame is an error naming it, at the lowest failing index.
    std::fs::write(&frames[1], "not a png").unwrap();
    std::fs::write(&frames[2], "not a png").unwrap();
    let err = format!(
        "{:#}",
        decode_clip_for_bucket(&frames, bucket, H3.pixels).unwrap_err()
    );
    assert!(err.contains("1.png") && !err.contains("2.png"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Loading draws nothing from the backend RNG, as the image loader does not
/// (`dataset_pipeline.rs::loading_a_batch_draws_no_rng`). No other test in
/// this binary draws from it.
#[test]
fn loading_a_clip_batch_draws_no_rng() {
    use burn::tensor::Distribution;

    let dir = temp_dataset_dir("clips-rng");
    write_mixed_fixture(&dir);
    let config = config(&dir, ClipMode::Snap);
    let device = cpu_device();
    prepare(&config).expect("cold prepare");
    let planned = plan_clip_dataset(&config, &H3, "mock-v1", |_| {}).expect("warm plan");
    let plans = planned.batches();
    assert_eq!(plans.len(), 4);

    let draw = |device: &burn::tensor::Device| -> Vec<f32> {
        flat(&Tensor::<4>::random(
            [1, 2, 4, 4],
            Distribution::Default,
            device,
        ))
    };
    device.seed(20270101);
    let reference = draw(&device);

    device.seed(20270101);
    for plan in &plans {
        std::hint::black_box(planned.load_batch(plan, &device).expect("load"));
    }
    assert_eq!(
        reference,
        draw(&device),
        "loading clip batches consumed backend RNG"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The knobs the clip path cannot honour are refused, and so is `clips` on the
/// image path, which would otherwise be silently ignored there.
#[test]
fn unsupported_combinations_are_refused_by_name() {
    let dir = temp_dataset_dir("clips-refused");
    write_frame(&dir.join("a.png"), SIDE, SIDE, 30);
    write_clip(&dir, "clip", 22);
    let device = cpu_device();

    // The image path does not read frame directories.
    for mode in [ClipMode::Snap, ClipMode::Exact] {
        let err = prepare_dataset(
            &config(&dir, mode),
            "mock-v1",
            &device,
            |x: Tensor<4>| Ok(x),
            mock_encode_caption,
            |_| {},
        )
        .err()
        .map(|e| format!("{e:#}"))
        .expect("clips on the image path must error");
        assert!(err.starts_with("dataset.clips"), "{err}");
        let err = format!(
            "{:#}",
            plan_dataset(&config(&dir, mode), "mock-v1", |_| {}).unwrap_err()
        );
        assert!(err.starts_with("dataset.clips"), "{err}");
    }

    // The clip path needs a family with a frame grid.
    let err = prepare_clip_dataset(
        &config(&dir, ClipMode::Snap),
        &DatasetFamily::KREA2,
        "mock-v1",
        &device,
        mock_encode_clip,
        mock_encode_caption,
        |_| {},
    )
    .err()
    .map(|e| format!("{e:#}"))
    .expect("Krea 2 has no frame grid");
    assert!(
        err.contains("Krea 2") && err.contains("frame grid"),
        "{err}"
    );

    // Caption dropout has no defined dropped caption for a clip family yet.
    type Edit = fn(&mut DatasetConfig);
    let edits: [(&str, Edit); 2] = [
        ("dataset.caption_dropout_rate", |c| {
            c.caption_dropout_rate = 0.1
        }),
        ("dataset.caption_tag_dropout_rate", |c| {
            c.caption_tag_dropout_rate = 0.1
        }),
    ];
    for (key, edit) in edits {
        let mut config = config(&dir, ClipMode::Snap);
        edit(&mut config);
        let err = prepare_err(&config, "dropout on the clip path must error");
        assert!(err.starts_with(key), "{err}");
        let err = format!(
            "{:#}",
            plan_clip_dataset(&config, &H3, "mock-v1", |_| {}).unwrap_err()
        );
        assert!(err.starts_with(key), "{err}");
    }
    assert!(
        !dir.join(".loractl-cache").exists(),
        "every refusal comes before the cache is touched"
    );
    std::fs::remove_dir_all(&dir).ok();
}

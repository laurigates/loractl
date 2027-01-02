//! MiniMax H3's packed-sequence layout against diffusers' own (#204).
//!
//! The golden is the output of diffusers' H3 pipeline functions at a pinned
//! commit (`reference/h3_layout_reference.py`, `just h3-layout-reference`).
//! Positions are compared exactly: upstream builds them in f64 and the denoiser
//! casts them to f32, which is the form loractl returns.
//!
//! Cases marked `loractl_own` are layouts the upstream layout functions are
//! never asked for: no audio rows, or a single frame. Their numbers come from
//! the same upstream functions, called with those inputs. Clips under 5 seconds
//! are not marked, although the upstream pipeline refuses them by duration.

use burn::tensor::{Tensor, TensorData};
use loractl_core::cpu_device;
use loractl_core::h3_dit::{H3Layout, H3Modality};
use loractl_core::h3_layout::{
    AudioRows, H3SequenceLayout, audio_latents_per_channel, patchify_video, unpatchify_video,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    provenance: Provenance,
    audio_latents: Vec<(usize, usize)>,
    patchify: Patchify,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Provenance {
    diffusers_commit: String,
}

#[derive(Deserialize)]
struct Patchify {
    latent: [usize; 4],
    rows: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    loractl_own: bool,
    text_len: usize,
    latent: [usize; 3],
    audio: bool,
    sequence_len: usize,
    text_rows: [usize; 2],
    audio_rows: [usize; 2],
    video_rows: [usize; 2],
    tags: Vec<(usize, usize)>,
    row_timesteps: Vec<RowTimesteps>,
    positions: Vec<[f64; 3]>,
}

#[derive(Deserialize)]
struct RowTimesteps {
    video: f32,
    audio: f32,
    timesteps: Vec<f32>,
    indices: Vec<(usize, usize)>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("golden/h3_layout.json")).expect("golden parses")
}

impl Case {
    fn layout(&self) -> H3SequenceLayout {
        let audio = if self.audio {
            AudioRows::Present
        } else {
            AudioRows::Absent
        };
        H3SequenceLayout::new(self.text_len, self.latent, audio).expect("a valid case")
    }
}

fn named<'a>(golden: &'a Golden, name: &str) -> &'a Case {
    let found = golden.cases.iter().find(|c| c.name == name);
    found.unwrap_or_else(|| panic!("no case {name}"))
}

fn expand(runs: &[(usize, usize)]) -> Vec<usize> {
    runs.iter()
        .flat_map(|&(value, len)| std::iter::repeat_n(value, len))
        .collect()
}

/// `0, 1, 2, …` in the given shape, so an element names where it came from.
fn arange<const D: usize>(shape: [usize; D]) -> Tensor<D> {
    let n = shape.iter().product::<usize>();
    let values: Vec<f32> = (0..n).map(|i| i as f32).collect();
    Tensor::from_data(TensorData::new(values, shape), &cpu_device())
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_into_vec()
        .expect("f32 values")
}

#[test]
fn the_golden_covers_the_cases_it_is_meant_to() {
    let golden = golden();
    assert_eq!(
        golden.provenance.diffusers_commit,
        "f53d552036a0d1bd5570782a39cd40cfabf112bc"
    );
    for case in &golden.cases {
        let own = !case.audio || case.latent[0] == 1;
        assert_eq!(case.loractl_own, own, "{}", case.name);
    }
    let has = |f: fn(&Case) -> bool| golden.cases.iter().any(f);
    assert!(has(|c| c.latent[0] == 1));
    assert!(has(|c| c.latent[0] == 7));
    assert!(has(|c| !c.audio) && has(|c| c.audio && !c.loractl_own));
    assert!(has(|c| c.latent[1] > c.latent[2]) && has(|c| c.latent[1] < c.latent[2]));
}

#[test]
fn row_ranges_and_sequence_length_match_diffusers() {
    for case in golden().cases {
        let layout = case.layout();
        for (stream, ours, [start, end]) in [
            ("text", layout.text_rows.clone(), case.text_rows),
            ("audio", layout.audio_rows.clone(), case.audio_rows),
            ("video", layout.video_rows.clone(), case.video_rows),
        ] {
            let (ours, theirs): (Vec<_>, Vec<_>) = (ours.collect(), (start..end).collect());
            assert_eq!(ours, theirs, "{}: {stream} rows", case.name);
        }
        assert_eq!(layout.sequence_len(), case.sequence_len, "{}", case.name);
    }
}

#[test]
fn modality_tags_match_diffusers() {
    for case in golden().cases {
        let tags: Vec<usize> = case.layout().tags.iter().map(|tag| tag.tag()).collect();
        assert_eq!(tags, expand(&case.tags), "{}", case.name);
    }
}

#[test]
fn positions_match_diffusers_exactly() {
    for case in golden().cases {
        let layout = case.layout();
        assert_eq!(
            layout.positions.len(),
            case.positions.len(),
            "{}",
            case.name
        );
        for (row, (ours, theirs)) in layout.positions.iter().zip(&case.positions).enumerate() {
            let theirs = theirs.map(|v| v as f32);
            assert_eq!(*ours, theirs, "{}: row {row}", case.name);
        }
    }
}

#[test]
fn row_timesteps_match_diffusers() {
    for case in golden().cases {
        let layout = case.layout();
        for expected in &case.row_timesteps {
            let ours = layout
                .row_timesteps(expected.video, expected.audio)
                .expect("times in [0, 1]");
            let at = format!("{} at {}/{}", case.name, expected.video, expected.audio);
            assert_eq!(ours.values, expected.timesteps, "{at}");
            assert_eq!(ours.indices, expand(&expected.indices), "{at}");
        }
    }
}

#[test]
fn text_rows_carry_the_video_time() {
    let layout = H3SequenceLayout::new(2, [1, 2, 2], AudioRows::Present).unwrap();
    let times = layout.row_timesteps(0.25, 0.75).unwrap();
    assert_eq!(times.values, [0.25, 0.75]);
    // Two text rows, four audio rows, one video row.
    assert_eq!(times.indices, [0, 0, 1, 1, 1, 1, 0]);
}

/// The layout the denoiser reads, written out by hand for 2 caption rows and a
/// 1×2×4 latent: 2 audio latents per channel and 2 video rows.
#[test]
fn the_denoiser_reads_the_sequence_the_builder_made() {
    use H3Modality::{Audio, Text, Video};
    let built = H3SequenceLayout::new(2, [1, 2, 4], AudioRows::Present).unwrap();
    // The frame's one patch row, and its left and right patch columns.
    let (h, left, right) = (4.686_291_7, -6.627_417, 16.0);
    let by_hand = H3Layout {
        timesteps: vec![0.25, 0.75],
        timestep_indices: vec![0, 0, 1, 1, 1, 1, 0, 0],
        token_tags: vec![Text, Text, Audio, Audio, Audio, Audio, Video, Video],
        position_ids: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, left],
            [3.0, 0.0, left],
            [2.0, 0.0, right],
            [3.0, 0.0, right],
            [2.0, h, left],
            [2.0, h, right],
        ],
        video_indices: vec![6, 7],
        audio_indices: vec![2, 3, 4, 5],
        text_indices: vec![0, 1],
    };
    assert_eq!(built.denoiser_layout(0.25, 0.75).unwrap(), by_hand);

    // The audio time is the later one here: the values stay ascending.
    let swapped = built.denoiser_layout(0.75, 0.25).unwrap();
    assert_eq!(swapped.timesteps, [0.25, 0.75]);
    assert_eq!(swapped.timestep_indices, [1, 1, 0, 0, 0, 0, 1, 1]);

    let silent = H3SequenceLayout::new(2, [1, 2, 4], AudioRows::Absent).unwrap();
    let without_audio = H3Layout {
        timesteps: vec![0.25],
        timestep_indices: vec![0; 4],
        token_tags: vec![Text, Text, Video, Video],
        position_ids: [0, 1, 6, 7].map(|row| by_hand.position_ids[row]).to_vec(),
        video_indices: vec![2, 3],
        audio_indices: vec![],
        text_indices: vec![0, 1],
    };
    assert_eq!(silent.denoiser_layout(0.25, 0.75).unwrap(), without_audio);

    let error = built.denoiser_layout(1.5, 0.5).unwrap_err().to_string();
    assert!(error.contains("1.5"), "{error}");
}

/// The denoiser's parity fixture was laid out by diffusers for 5 caption rows
/// and a 2×4×6 latent, with a keyframe block and half the audio rows a clip of
/// that length has. Its caption rows, its target video rows and the audio rows
/// it does hold are the ones the builder makes.
#[test]
fn the_builder_reproduces_the_denoiser_fixtures_text_to_video_rows() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/h3_dit_tiny_golden.json")).unwrap();
    let list = |key: &str| -> Vec<f64> { serde_json::from_value(fixture[key].clone()).unwrap() };
    let rows = |key: &str| -> Vec<usize> { list(key).iter().map(|&v| v as usize).collect() };
    let position = |row: usize| -> [f32; 3] {
        let flat = list("position_ids");
        [0, 1, 2].map(|axis| flat[row * 3 + axis] as f32)
    };
    let tag = |row: usize| rows("token_tags")[row];

    let built = H3SequenceLayout::new(5, [2, 4, 6], AudioRows::Present).unwrap();
    let layout = built.denoiser_layout(0.35, 0.62).unwrap();
    let ours = |row: usize| (layout.position_ids[row], layout.token_tags[row].tag());

    // Caption rows. The fixture's row 2 is a keyframe's vision row, tagged video.
    let text = rows("text_indices");
    assert_eq!(text, layout.text_indices);
    for &row in &text {
        assert_eq!(layout.position_ids[row], position(row), "text row {row}");
    }
    assert_eq!(tag(2), H3Modality::Video.tag());
    let captions = text.iter().filter(|&&row| row != 2);
    assert!(captions.clone().all(|&row| ours(row).1 == tag(row)));

    // Audio rows: the fixture holds the first 4 latents of each channel.
    let audio = rows("audio_indices");
    let per_channel = layout.audio_indices.len() / 2;
    assert_eq!((audio.len(), per_channel), (8, 8));
    for (i, &theirs) in audio.iter().enumerate() {
        let (channel, latent) = (i / 4, i % 4);
        let mine = layout.audio_indices[channel * per_channel + latent];
        assert_eq!(ours(mine), (position(theirs), tag(theirs)), "audio row {i}");
    }

    // Target video rows: the fixture's last 12, after its 6 keyframe rows.
    let video = rows("video_indices");
    let targets = &video[video.len() - layout.video_indices.len()..];
    assert_eq!(targets.len(), 12);
    for (&mine, &theirs) in layout.video_indices.iter().zip(targets) {
        assert_eq!(
            ours(mine),
            (position(theirs), tag(theirs)),
            "video row {theirs}"
        );
    }
}

#[test]
fn audio_counts_match_diffusers_at_every_clip_length() {
    let counts = golden().audio_latents;
    assert_eq!(counts.len(), 23);
    for (latent_frames, expected) in counts {
        assert_eq!(
            audio_latents_per_channel(latent_frames).unwrap(),
            expected,
            "{latent_frames} latent frames"
        );
    }
}

/// 512×512, 39 frames: the clip size #204 works through.
#[test]
fn the_worked_example_has_the_documented_counts() {
    let golden = golden();
    let case = named(&golden, "worked_example");
    assert_eq!(case.latent, [12, 32, 32]);
    let layout = case.layout();
    assert_eq!(layout.video_rows.len(), 3072);
    assert_eq!(layout.audio_rows.len(), 130);
    assert_eq!(layout.sequence_len(), case.text_len + 130 + 3072);
}

/// Dropping the audio rows removes them and moves nothing else.
#[test]
fn without_audio_the_other_rows_keep_their_positions() {
    let golden = golden();
    let with = named(&golden, "clip").layout();
    let without = named(&golden, "clip_without_audio").layout();
    assert!(without.audio_rows.is_empty());
    assert_eq!(
        without.positions[without.text_rows.clone()],
        with.positions[with.text_rows.clone()]
    );
    assert_eq!(
        without.positions[without.video_rows.clone()],
        with.positions[with.video_rows.clone()]
    );
}

#[test]
fn patchify_matches_diffusers() {
    let Patchify { latent, rows } = golden().patchify;
    let ours = patchify_video(arange(latent)).unwrap();
    assert_eq!(ours.dims(), [rows.len(), latent[0] * 4]);
    let theirs: Vec<f32> = rows.concat().into_iter().map(|i| i as f32).collect();
    assert_eq!(values(ours), theirs);
}

#[test]
fn unpatchify_inverts_patchify() {
    for shape in [[24, 2, 4, 6], [3, 7, 6, 2], [5, 1, 2, 8]] {
        let [_, t, h, w] = shape;
        let latents = arange(shape);
        let rows = patchify_video(latents.clone()).unwrap();
        let back = unpatchify_video(rows, [t, h, w]).unwrap();
        assert_eq!(back.dims(), shape);
        assert_eq!(values(back), values(latents));
    }
}

#[test]
fn invalid_inputs_are_refused_by_value() {
    let layout = |text, latent| {
        let built = H3SequenceLayout::new(text, latent, AudioRows::Present);
        built.expect_err("refused").to_string()
    };
    assert!(layout(0, [1, 4, 4]).contains("got 0"));
    for t in [0, 3, 5, 6, 8] {
        let error = layout(1, [t, 4, 4]);
        assert!(error.contains(&format!("got {t}")), "{error}");
        assert!(audio_latents_per_channel(t).is_err(), "{t}");
    }
    for (h, w, named) in [(5, 4, "height"), (4, 7, "width"), (0, 4, "height")] {
        let error = layout(1, [1, h, w]);
        let bad = if named == "height" { h } else { w };
        assert!(error.contains(named), "{error}");
        assert!(error.contains(&format!("got {bad}")), "{error}");
    }

    let built = H3SequenceLayout::new(1, [1, 4, 4], AudioRows::Present).unwrap();
    for (video, audio, bad) in [(1.5, 0.5, "1.5"), (0.5, f32::NAN, "NaN")] {
        let error = built.row_timesteps(video, audio).unwrap_err().to_string();
        assert!(error.contains(bad), "{error}");
    }

    let error = patchify_video(arange([2, 1, 3, 4])).unwrap_err();
    assert!(error.to_string().contains("got 3"), "{error}");
    let error = unpatchify_video(arange([5, 8]), [1, 4, 4]).unwrap_err();
    assert!(error.to_string().contains("[5, 8]"), "{error}");
    let error = unpatchify_video(arange([4, 7]), [1, 4, 4]).unwrap_err();
    assert!(error.to_string().contains("[4, 7]"), "{error}");
}

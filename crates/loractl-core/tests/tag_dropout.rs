//! Per-tag caption dropout (`dataset.caption_tag_dropout_rate`, #220) —
//! offline, ndarray.
//!
//! - **the sampler** (`tag_variant`) drops tags independently of each other, of
//!   the image and of the variant count;
//! - **the policy** (`CaptionPolicy`) cycles through the variants once per epoch
//!   and lets whole-caption dropout win;
//! - **the cache** holds each distinct subset once, and nothing extra at rate 0;
//! - **the diffusion trainer** trains on the variants.

use burn::tensor::{Int, Tensor, TensorData};
use loractl_core::config::{
    DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OptimConfig, OutputConfig, TargetSpec,
    TaskKind,
};
use loractl_core::dataset::{
    ConditioningChoice, ConditioningPolicy, PreparedDataset, plan_dataset, plan_for_step,
    prepare_dataset, reachable_tag_variants, tag_dropout_cost,
};
use loractl_core::tag_dropout::{CaptionPolicy, tag_variant};
use loractl_core::{
    BurnTrainer, DiffusionTrainer, NdArray, PhaseName, TrainConfig, TrainEvent, Trainer,
    read_metadata,
};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

type B = NdArray;

const FINGERPRINT: &str = "mock-v1";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("loractl-{tag}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

/// The property the feature exists for: two tags on every caption stop
/// co-occurring, and each is seen without the other. Whole-caption dropout, or
/// one draw shared by a caption's tags, leaves `P(b | a)` at 1.
#[test]
fn two_tags_on_every_caption_are_dropped_independently() {
    let (mut both, mut only_a, mut only_b, mut neither) = (0u32, 0u32, 0u32, 0u32);
    for stem in 0..200 {
        for variant in 0..8 {
            let text = tag_variant("sks, a, b", &format!("img{stem}"), variant, 0.3, 1)
                .unwrap_or_else(|| "sks, a, b".into());
            let tags: Vec<&str> = text.split(", ").collect();
            assert_eq!(tags[0], "sks", "the kept tag never drops: {text}");
            match (tags.contains(&"a"), tags.contains(&"b")) {
                (true, true) => both += 1,
                (true, false) => only_a += 1,
                (false, true) => only_b += 1,
                (false, false) => neither += 1,
            }
        }
    }
    let b_given_a = f64::from(both) / f64::from(both + only_a);
    assert!((b_given_a - 0.7).abs() < 0.05, "P(b|a) = {b_given_a}");
    let a = f64::from(both + only_a) / 1600.0;
    assert!((a - 0.7).abs() < 0.05, "P(a) = {a}");
    assert!(only_b > 0 && neither > 0, "{only_b} {neither}");
}

/// Otherwise every image loses the same tag position in the same epoch.
#[test]
fn images_do_not_drop_in_lockstep() {
    let caption = "t, a, b, c, d, e, f, g";
    for variant in 0..4 {
        let subsets: std::collections::HashSet<_> = (0..20)
            .map(|i| tag_variant(caption, &format!("img{i}"), variant, 0.5, 1))
            .collect();
        assert!(subsets.len() > 10, "variant {variant}: {subsets:?}");
    }
}

#[test]
fn the_first_tags_are_kept_and_an_unchanged_caption_has_no_variant() {
    let at = |rate, keep| tag_variant("sks,  a ,b", "x", 0, rate, keep);
    assert_eq!(at(1.0, 1).as_deref(), Some("sks"));
    assert_eq!(at(1.0, 2).as_deref(), Some("sks, a"));
    assert_eq!(at(1.0, 0).as_deref(), Some(""));
    assert_eq!(at(1.0, 3), None, "nothing droppable");
    assert_eq!(at(0.0, 0), None, "nothing dropped");
    assert_eq!(tag_variant("", "x", 0, 1.0, 0), None);
    assert_eq!(tag_variant("one long sentence", "x", 0, 1.0, 1), None);
}

// ---------------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------------

fn policy(config: &DatasetConfig, seed: u64, batches: usize) -> CaptionPolicy {
    CaptionPolicy::from_config(config, seed, batches)
        .unwrap()
        .expect("a rate is above zero")
}

#[test]
fn training_cycles_through_the_variants_once_per_epoch() {
    let config = DatasetConfig {
        caption_tag_dropout_rate: 0.5,
        caption_tag_dropout_variants: 3,
        ..Default::default()
    };
    let policy = policy(&config, 42, 2);
    let seen: Vec<_> = (1..=8).map(|step| policy.choose(step, 0)).collect();
    let expected = [0, 0, 1, 1, 2, 2, 0, 0].map(ConditioningChoice::Variant);
    assert_eq!(seen, expected);
}

#[test]
fn whole_caption_dropout_wins_over_tag_dropout() {
    let config = |whole| DatasetConfig {
        caption_dropout_rate: whole,
        caption_tag_dropout_rate: 0.5,
        ..Default::default()
    };
    let all = policy(&config(1.0), 42, 1);
    let some = policy(&config(0.4), 42, 1);
    let draws: Vec<_> = (1..=500).map(|step| some.choose(step, 0)).collect();
    assert!((1..=20).all(|step| all.choose(step, 0) == ConditioningChoice::Empty));
    let empty = draws
        .iter()
        .filter(|c| **c == ConditioningChoice::Empty)
        .count();
    assert!((150..250).contains(&empty), "{empty} of 500 at rate 0.4");
    assert!(
        !draws.contains(&ConditioningChoice::Cached),
        "a row that keeps its caption trains on a variant"
    );
}

#[test]
fn both_rates_at_zero_give_no_policy() {
    let none = CaptionPolicy::from_config(&DatasetConfig::default(), 42, 3).unwrap();
    assert_eq!(none, None);
}

#[test]
fn malformed_tag_dropout_settings_are_refused_by_key() {
    let with = |rate, variants| DatasetConfig {
        caption_tag_dropout_rate: rate,
        caption_tag_dropout_variants: variants,
        ..Default::default()
    };
    for (config, key) in [
        (with(-0.1, 4), "caption_tag_dropout_rate"),
        (with(1.1, 4), "caption_tag_dropout_rate"),
        (with(f32::NAN, 4), "caption_tag_dropout_rate"),
        (with(0.5, 1), "caption_tag_dropout_variants"),
        (with(0.5, 0), "caption_tag_dropout_variants"),
        (with(0.5, u32::MAX), "caption_tag_dropout_variants"),
    ] {
        let err = config.validate().expect_err(key);
        assert!(format!("{err:#}").contains(key), "{err:#}");
    }
    with(0.0, 0).validate().expect("ignored while off");

    let synthetic = TrainConfig {
        dataset: with(0.5, 4),
        ..TrainConfig::default()
    };
    let err = BurnTrainer.validate(&synthetic).expect_err("no captions");
    assert!(
        format!("{err:#}").contains("caption_tag_dropout_rate"),
        "{err:#}"
    );
}

// ---------------------------------------------------------------------------
// The cache and batch assembly (mock encoders)
// ---------------------------------------------------------------------------

fn write_png(dir: &Path, name: &str, seed: u32) {
    image::RgbImage::from_fn(64, 64, |x, y| {
        image::Rgb([(x * (seed + 1)) as u8, (y + seed * 40) as u8, (x + y) as u8])
    })
    .save(dir.join(name))
    .expect("write test png");
}

/// Four square images in one bucket: three with four tags, one with a single
/// tag that has nothing to drop.
fn fixture(tag: &str) -> TempDir {
    let dir = TempDir::new(tag);
    for (i, (name, caption)) in [
        ("a", "sks, red, fox, snow"),
        ("b.v2", "sks, green, field, noon"),
        ("c", "sks, sand, dune, wind"),
        ("d", "sks"),
    ]
    .into_iter()
    .enumerate()
    {
        write_png(&dir.0, &format!("{name}.png"), i as u32);
        std::fs::write(dir.0.join(format!("{name}.txt")), caption).unwrap();
    }
    dir
}

fn config(dir: &Path, rate: f32, variants: u32) -> DatasetConfig {
    DatasetConfig {
        path: dir.to_path_buf(),
        resolution: 64,
        batch_size: 2,
        caption_tag_dropout_rate: rate,
        caption_tag_dropout_variants: variants,
        ..Default::default()
    }
}

fn encode_image(x: Tensor<B, 4>) -> anyhow::Result<Tensor<B, 4>> {
    Ok(burn::tensor::module::avg_pool2d(
        x,
        [8, 8],
        [8, 8],
        [0, 0],
        true,
        false,
    ))
}

/// A value that identifies `text`, exact in f32.
fn fill(text: &str) -> f32 {
    text.bytes()
        .fold(7u32, |h, b| (h * 31 + u32::from(b)) % 1_000_003) as f32
}

/// How many mask positions `text` leaves live.
fn live(text: &str) -> usize {
    1 + text.len() % 4
}

fn encode_caption(text: &str) -> anyhow::Result<(Tensor<B, 4>, Tensor<B, 2, Int>)> {
    let device = Default::default();
    let mask: Vec<i64> = (0..4).map(|i| i64::from(i < live(text))).collect();
    Ok((
        Tensor::from_data(
            TensorData::new(vec![fill(text); 4 * 2 * 8], [1, 4, 2, 8]),
            &device,
        ),
        Tensor::from_data(TensorData::new(mask, [1, 4]), &device),
    ))
}

/// The prepared dataset and every text the caption encoder was given.
fn prepare(config: &DatasetConfig) -> (PreparedDataset, Vec<String>) {
    let seen = RefCell::new(Vec::new());
    let prepared = prepare_dataset::<B>(
        config,
        FINGERPRINT,
        &Default::default(),
        encode_image,
        |text| {
            seen.borrow_mut().push(text.to_string());
            encode_caption(text)
        },
        |_| {},
    )
    .expect("prepare");
    (prepared, seen.into_inner())
}

fn cache_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join(".loractl-cache"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// `(conditioning fill, live mask positions)` of every row of a batch.
fn rows(
    prepared: &PreparedDataset,
    policy: &CaptionPolicy,
    batches: usize,
    step: u64,
) -> Vec<(f32, usize)> {
    let plans = prepared.batches(2);
    assert_eq!(plans.len(), batches);
    let batch = prepared
        .load_batch_with::<B>(
            plan_for_step(&plans, step),
            step,
            policy,
            &Default::default(),
        )
        .expect("load");
    let cond = batch.conditioning.into_data().into_vec::<f32>().unwrap();
    let mask = batch
        .mask
        .into_data()
        .convert::<i64>()
        .into_vec::<i64>()
        .unwrap();
    cond.chunks(4 * 2 * 8)
        .zip(mask.chunks(4))
        .map(|(c, m)| (c[0], m.iter().sum::<i64>() as usize))
        .collect()
}

const CAPTIONS: [(&str, &str); 4] = [
    ("a", "sks, red, fox, snow"),
    ("b.v2", "sks, green, field, noon"),
    ("c", "sks, sand, dune, wind"),
    ("d", "sks"),
];

/// Each step loads the variant the sampler names, conditioning and mask
/// together, and a run restarted at step 5 loads the same ones.
#[test]
fn every_step_trains_on_the_variant_its_epoch_names() {
    let dir = fixture("tag-steps");
    let config = config(&dir.0, 0.5, 3);
    prepare(&config);
    let expected = |step: u64| -> Vec<(f32, usize)> {
        let (batch, epoch) = ((step - 1) % 2, (step - 1) / 2);
        CAPTIONS[batch as usize * 2..][..2]
            .iter()
            .map(|(stem, caption)| {
                let text = tag_variant(caption, stem, (epoch % 3) as u32, 0.5, 1)
                    .unwrap_or_else(|| (*caption).into());
                (fill(&text), live(&text))
            })
            .collect()
    };
    for start in [1, 5] {
        let planned = plan_dataset(&config, FINGERPRINT, |_| {}).expect("plan");
        let policy = policy(&config, 42, 2);
        for step in start..=12 {
            assert_eq!(rows(&planned, &policy, 2, step), expected(step), "{step}");
        }
    }
    let distinct: std::collections::HashSet<_> = (1..=12)
        .flat_map(expected)
        .map(|(f, _)| f.to_bits())
        .collect();
    assert!(distinct.len() > 4, "the fixture must actually drop tags");
}

#[test]
fn rate_zero_encodes_and_writes_nothing_extra() {
    let dir = fixture("tag-off");
    let (prepared, seen) = prepare(&config(&dir.0, 0.0, 4));
    assert_eq!(seen.len(), 4, "{seen:?}");
    assert!(prepared.items.iter().all(|i| i.variants.is_empty()));
    assert!(!cache_files(&dir.0).iter().any(|n| n.contains("tagdrop")));
    assert_eq!(
        tag_dropout_cost(&config(&dir.0, 0.0, 4), FINGERPRINT).unwrap(),
        None
    );
}

/// The announced cost is what is then encoded, equal subsets are encoded once,
/// and neither a warm rerun nor another run seed encodes anything. More
/// variants encode only the new ones.
#[test]
fn each_distinct_subset_is_encoded_once_and_reused() {
    let dir = fixture("tag-cache");
    let four = config(&dir.0, 0.5, 4);
    let cost = tag_dropout_cost(&four, FINGERPRINT).unwrap().unwrap();
    assert_eq!((cost.images, cost.droppable), (4, 3));
    assert_eq!(cost.subsets, cost.encodes, "nothing is cached yet");

    let (_, seen) = prepare(&four);
    assert_eq!(seen.len(), 4 + cost.encodes, "{seen:?}");
    let distinct: std::collections::HashSet<_> = seen.iter().collect();
    assert_eq!(distinct.len(), seen.len(), "{seen:?}");
    let files = cache_files(&dir.0);
    assert_eq!(
        files.iter().filter(|n| n.contains(".tagdrop.")).count(),
        cost.encodes
    );

    assert_eq!(prepare(&four).1, Vec::<String>::new(), "warm");
    let warm = tag_dropout_cost(&four, FINGERPRINT).unwrap().unwrap();
    assert_eq!((warm.subsets, warm.encodes), (cost.subsets, 0));

    let (prepared, more) = prepare(&config(&dir.0, 0.5, 8));
    assert!(more.iter().all(|text| !seen.contains(text)), "{more:?}");
    assert!(prepared.items.iter().all(|i| i.variants.len() == 8));
}

/// Four images at batch 2 are two batches per epoch, and each epoch uses one
/// variant.
#[test]
fn a_short_run_needs_only_the_variants_it_reaches() {
    let dir = fixture("tag-reach");
    let config = config(&dir.0, 0.5, 4);
    let reachable: Vec<u32> = [1, 4, 5, 6, 7, 8, 1000]
        .map(|steps| reachable_tag_variants(&config, steps).unwrap())
        .to_vec();
    assert_eq!(reachable, [2, 2, 3, 3, 4, 4, 4]);
}

/// `reference/krea2_lora_train.py` globs `{stem}.{hash}.*.cond.safetensors` and
/// takes the first match, so a caption must have exactly one.
#[test]
fn variants_do_not_match_the_reference_scripts_conditioning_glob() {
    let dir = fixture("tag-glob");
    prepare(&config(&dir.0, 0.5, 4));
    let files = cache_files(&dir.0);
    for (stem, _) in CAPTIONS {
        let matches = files
            .iter()
            .filter(|n| n.starts_with(&format!("{stem}.")) && n.ends_with(".cond.safetensors"))
            .count();
        assert_eq!(matches, 1, "{stem}: {files:?}");
    }
}

/// With `caption_keep_tags: 0` a caption can lose every tag. That is the shared
/// empty entry, encoded once and only when needed.
#[test]
fn a_caption_that_loses_every_tag_uses_the_shared_empty_entry() {
    let dir = fixture("tag-empty");
    let config = DatasetConfig {
        caption_keep_tags: 0,
        ..config(&dir.0, 1.0, 2)
    };
    let (prepared, seen) = prepare(&config);
    assert_eq!(seen.iter().filter(|t| t.is_empty()).count(), 1, "{seen:?}");
    assert_eq!(seen.len(), 5);
    assert!(prepared.empty_conditioning.is_none());
    let policy = policy(&config, 42, 2);
    assert_eq!(
        rows(&prepared, &policy, 2, 1),
        vec![(fill(""), live("")); 2]
    );
}

#[test]
fn a_dataset_with_nothing_to_drop_is_refused_by_name() {
    let dir = TempDir::new("tag-none");
    write_png(&dir.0, "a.png", 1);
    std::fs::write(dir.0.join("a.txt"), "one long sentence").unwrap();
    let config = config(&dir.0, 0.5, 4);
    let err = prepare_dataset::<B>(
        &config,
        FINGERPRINT,
        &Default::default(),
        |_| panic!("refused before any encode"),
        |_| panic!("refused before any encode"),
        |_| {},
    )
    .expect_err("nothing to drop");
    let err = format!("{err:#}");
    assert!(
        err.contains("caption_tag_dropout_rate") && err.contains("caption_keep_tags"),
        "{err}"
    );
    assert!(tag_dropout_cost(&config, FINGERPRINT).is_err());
}

#[test]
fn planning_without_the_variants_or_over_a_misshapen_one_is_an_error() {
    let dir = fixture("tag-miss");
    prepare(&config(&dir.0, 0.0, 4));
    let err = plan_dataset(&config(&dir.0, 0.5, 4), FINGERPRINT, |_| {})
        .expect_err("the training phase cannot encode");
    let err = format!("{err:#}");
    assert!(
        err.contains("tag-dropout conditioning cache miss") && err.contains(".tagdrop."),
        "{err}"
    );

    let err = prepare_dataset::<B>(
        &config(&dir.0, 0.5, 4),
        FINGERPRINT,
        &Default::default(),
        encode_image,
        |_| {
            let device = Default::default();
            Ok((
                Tensor::zeros([1, 2, 2, 8], &device),
                Tensor::zeros([1, 2], &device),
            ))
        },
        |_| {},
    )
    .expect_err("a shorter stack cannot share a batch");
    assert!(format!("{err:#}").contains("would mix"), "{err:#}");
}

// ---------------------------------------------------------------------------
// End to end on the tiny Krea 2 bundle
// ---------------------------------------------------------------------------

/// burn's backend RNG is process-global, so trainings must not interleave.
static TRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const STEPS: u64 = 6;

/// The checked-in tiny dataset with tag captions; its own have no commas.
fn tagged_dataset(out: &TempDir) -> PathBuf {
    let dst = out.0.join("dataset");
    std::fs::create_dir_all(&dst).unwrap();
    for entry in std::fs::read_dir("tests/fixtures/dataset-tiny").expect("fixture present") {
        let path = entry.unwrap().path();
        if is_image(&path) {
            let copy = dst.join(path.file_name().unwrap());
            std::fs::copy(&path, &copy).unwrap();
            std::fs::write(copy.with_extension("txt"), "photo, red, fox, snow").unwrap();
        }
    }
    dst
}

fn is_image(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| ["png", "jpg", "jpeg"].iter().any(|x| e == *x))
}

/// The losses, every encode/dataset phase line and warning in order, and the
/// adapter.
fn train(
    out: &TempDir,
    dataset: &Path,
    name: &str,
    rate: f32,
    variants: u32,
) -> (Vec<f32>, Vec<String>, PathBuf) {
    let config = TrainConfig {
        steps: STEPS,
        seed: 42,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: "tests/fixtures/tiny-krea2".into(),
            variant: ModelVariant::TinyKrea2,
            ..Default::default()
        },
        lora: LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![TargetSpec {
                pattern: r"blocks\.".into(),
                rank: None,
                alpha: None,
            }],
        },
        dataset: DatasetConfig {
            resolution: 32,
            ..config(dataset, rate, variants)
        },
        optim: OptimConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..OptimConfig::default()
        },
        output: OutputConfig {
            dir: out.0.join(name),
            name: "krea2-lora".into(),
            checkpoint_every: 0,
            sample_every: 0,
        },
        ..Default::default()
    };
    let (mut losses, mut phases) = (Vec::new(), Vec::new());
    let adapter = DiffusionTrainer
        .train(&config, &mut |event| match event {
            TrainEvent::Step { loss, .. } => losses.push(loss),
            TrainEvent::Phase {
                name: PhaseName::Encode | PhaseName::Dataset,
                detail,
                ..
            } => phases.push(detail),
            TrainEvent::Warning { message } => phases.push(format!("warning: {message}")),
            _ => {}
        })
        .expect("the run completes");
    (losses, phases, adapter)
}

#[test]
fn a_diffusion_run_trains_on_the_variants_and_says_what_they_cost() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("tag-e2e");
    let dataset = tagged_dataset(&out);

    let (off, off_lines, off_adapter) = train(&out, &dataset, "off", 0.0, 3);
    let (three, three_lines, three_adapter) = train(&out, &dataset, "three", 0.5, 3);
    let (again, again_lines, _) = train(&out, &dataset, "again", 0.5, 3);
    let (two, ..) = train(&out, &dataset, "two", 0.5, 2);
    let (off_again, ..) = train(&out, &dataset, "off-again", 0.0, 3);

    assert_eq!(off.len(), STEPS as usize);
    assert!(three.iter().all(|l| l.is_finite()), "{three:?}");
    assert_eq!(three, again, "reproducible");
    assert_eq!(off, off_again, "variants in the cache do not affect rate 0");
    assert_ne!(three, off, "rate 0.5 must change the loss trajectory");
    // Two batches per epoch: epoch 3 is the first where 2 and 3 variants differ.
    assert_eq!(
        three[..4],
        two[..4],
        "the first two epochs use variants 0 and 1"
    );
    assert_ne!(three[4..], two[4..], "epoch 3 uses variant 2, not 0 again");

    let find = |lines: &[String], needle: &str| lines.iter().position(|l| l.contains(needle));
    let encodes = three_lines
        .iter()
        .filter(|l| l.contains("(tag variant "))
        .count();
    assert!(encodes > 0, "{three_lines:?}");
    let announced = find(
        &three_lines,
        &format!(
            "warning: tag dropout 0.5: 3 variants per caption, 4 of 4 captions have droppable \
             tags; {encodes} extra captions to encode first ("
        ),
    );
    assert!(
        announced.expect("announced") < find(&three_lines, "encoding ").expect("encoded"),
        "{three_lines:?}"
    );
    let file = std::fs::read(
        cache_files(&dataset)
            .iter()
            .find(|n| n.contains(".tagdrop."))
            .map(|n| dataset.join(".loractl-cache").join(n))
            .unwrap(),
    )
    .unwrap();
    let entry = safetensors::SafeTensors::deserialize(&file)
        .unwrap()
        .tensor("conditioning")
        .unwrap()
        .data()
        .len();
    let size = format!("({:.0} KiB of cache)", (encodes * entry) as f64 / 1024.0);
    assert!(
        find(&three_lines, &size).is_some(),
        "{size}: {three_lines:?}"
    );
    let closing = format!("(0 encoded this pass, plus {encodes} tag variants)");
    assert!(find(&three_lines, &closing).is_some(), "{three_lines:?}");
    assert!(find(&again_lines, "warning: tag dropout").is_none());
    assert!(find(&again_lines, "all ").is_some(), "{again_lines:?}");
    assert!(find(&off_lines, "tag dropout").is_none());

    let header = |path: &Path, key: &str| read_metadata(path).unwrap().get(key).map(str::to_string);
    for (key, off, on) in [
        ("ss_caption_tag_dropout_rate", Some("0"), "0.5"),
        ("ss_keep_tokens", None, "1"),
        ("ss_loractl_caption_tag_dropout_variants", None, "3"),
    ] {
        assert_eq!(header(&off_adapter, key).as_deref(), off, "{key}");
        assert_eq!(header(&three_adapter, key).as_deref(), Some(on), "{key}");
    }
}

//! The trainer on a model that differs from Krea 2 wherever a family may:
//! captions of different lengths that are encoded together, latents that need
//! no patchify, image tokens before text tokens, positions that depend on the
//! text length, an adapter in front of the blocks, another key layout and
//! another export format.

use super::*;
use crate::adapters::LoraSite;
use crate::config::{DatasetConfig, FlowConfig, LoraConfig, OutputConfig, TargetSpec};
use crate::dataset::{
    BatchPlan, CaptionLength, ConditioningChoice, ConditioningPolicy, PreparedDataset,
};
use crate::family::{EncodedCaption, PreviewDecoder};
use crate::mmdit::quantize_field;
use burn::nn::LinearConfig;
use burn::tensor::TensorData;
use std::rc::Rc;

/// Text width, model width and latent channels.
const WIDTH: usize = 32;
const CHANNELS: usize = 3;
const BLOCKS: usize = 2;
const LONGEST: usize = 6;

#[derive(Module, Debug)]
struct ToyBlock {
    mix: BaseLinear,
}

#[derive(Module, Debug)]
struct ToyDenoiser {
    text_in: BaseLinear,
    image_in: BaseLinear,
    blocks: Vec<ToyBlock>,
    out: BaseLinear,
}

struct ToyContext {
    /// `[b, l, 1]`, image tokens first.
    mask: Tensor<3>,
    image_tokens: usize,
}

fn linear(base: &BaseLinear, path: &str, x: Tensor<3>, adapters: &LoraAdapters) -> Tensor<3> {
    adapters.apply(path, x.clone(), base.forward(x))
}

impl ToyDenoiser {
    fn init(device: &Device) -> Self {
        let linear = |d_in, d_out| {
            BaseLinear::Plain(LinearConfig::new(d_in, d_out).with_bias(false).init(device))
        };
        Self {
            text_in: linear(WIDTH, WIDTH),
            image_in: linear(CHANNELS, WIDTH),
            blocks: (0..BLOCKS)
                .map(|_| ToyBlock {
                    mix: linear(WIDTH, WIDTH),
                })
                .collect(),
            out: linear(WIDTH, CHANNELS),
        }
    }
}

impl Denoiser for ToyDenoiser {
    type Context = ToyContext;

    fn patch(&self) -> usize {
        1
    }

    fn key_remap() -> Vec<(&'static str, &'static str)> {
        vec![(r"^layers\.(\d+)\.", "blocks.$1.")]
    }

    fn into_quantized_chunked(mut self, value: QuantValue, chunk: u64, _: &Device) -> Self {
        for (_, base) in self.all_base_linears_mut() {
            quantize_field(base, value, chunk);
        }
        self
    }

    fn all_base_linears_mut(&mut self) -> Vec<(String, &mut BaseLinear)> {
        let mut out = vec![
            ("text_in".to_string(), &mut self.text_in),
            ("image_in".to_string(), &mut self.image_in),
            ("out".to_string(), &mut self.out),
        ];
        for (i, block) in self.blocks.iter_mut().enumerate() {
            out.push((format!("blocks.{i}.mix"), &mut block.mix));
        }
        out
    }

    fn prepare(&self, inputs: DenoiserInputs, adapters: &LoraAdapters) -> (Tensor<3>, ToyContext) {
        let device = inputs.image.device();
        let [b, image_tokens, channels] = inputs.image.dims();
        assert_eq!(image_tokens, inputs.grid[0] * inputs.grid[1]);
        assert_eq!(channels, CHANNELS);
        let text = inputs.text.squeeze_dim::<3>(2);
        let text = linear(&self.text_in, "text_in", text, adapters);
        // Position and time, both per row.
        let lengths: Vec<f32> = inputs.text_lengths.iter().map(|&l| l as f32).collect();
        let unmasked = inputs.text_mask.clone().float().sum_dim(1);
        assert_eq!(values(unmasked), lengths, "the true length of every row");
        let lengths = Tensor::<3>::from_data(TensorData::new(lengths, [b, 1, 1]), &device);
        let t = inputs.t.reshape([b, 1, 1]);
        let image = self.image_in.forward(inputs.image) + lengths * 0.1 + t;
        let text_mask = inputs.text_mask.float().unsqueeze_dim::<3>(2);
        let image_mask = Tensor::ones([b, image_tokens, 1], &device);
        let context = ToyContext {
            mask: Tensor::cat(vec![image_mask, text_mask], 1),
            image_tokens,
        };
        (Tensor::cat(vec![image, text], 1), context)
    }

    fn track(context: &ToyContext) -> ToyContext {
        ToyContext {
            mask: Tensor::from_inner(context.mask.clone()),
            image_tokens: context.image_tokens,
        }
    }

    fn block_count(&self) -> usize {
        self.blocks.len()
    }

    fn block_path(index: usize) -> String {
        format!("blocks.{index}")
    }

    fn block(
        &self,
        index: usize,
        x: Tensor<3>,
        context: &ToyContext,
        adapters: &LoraAdapters,
    ) -> Tensor<3> {
        let path = format!("blocks.{index}.mix");
        let y = linear(&self.blocks[index].mix, &path, x.clone(), adapters).tanh();
        let seen = (y.clone() * context.mask.clone()).sum_dim(1) / context.mask.clone().sum_dim(1);
        x + y + seen
    }

    fn head(&self, x: Tensor<3>, context: &ToyContext) -> Tensor<3> {
        self.out.forward(x.narrow(1, 0, context.image_tokens))
    }
}

/// What the encoders were asked for, and when to ask the run to stop.
#[derive(Default)]
struct Calls {
    captions: RefCell<Vec<Vec<String>>>,
    images: std::cell::Cell<usize>,
    stop_at_layer: Option<(u64, StopSignal)>,
}

struct ToyFamily(Rc<Calls>);

struct ToyEncoders {
    calls: Rc<Calls>,
    text_encoder: PathBuf,
    device: Device,
}

/// One token per word and one more, so the empty caption has one.
fn encode_toy_caption(caption: &str, device: &Device) -> EncodedCaption {
    let tokens: Vec<&str> = std::iter::once("<s>")
        .chain(caption.split_whitespace())
        .collect();
    let values: Vec<f32> = tokens
        .iter()
        .flat_map(|word| {
            let sum: u32 = word.bytes().map(u32::from).sum();
            (0..WIDTH).map(move |i| ((sum as f32) * 0.37 + i as f32).sin())
        })
        .collect();
    let shape = [1, tokens.len(), 1, WIDTH];
    (
        Tensor::from_data(TensorData::new(values, shape), device),
        Tensor::ones([1, tokens.len()], device),
    )
}

impl Encoders for ToyEncoders {
    const CAPTIONS_AT_ONCE: usize = usize::MAX;

    fn encode_image(&mut self, image: Tensor<4>, _: &EncodeRun<'_>) -> Result<Tensor<4>> {
        self.calls.images.set(self.calls.images.get() + 1);
        let [_, c, h, w] = image.dims();
        let (rows, columns) = (h / 16, w / 16);
        Ok(image
            .reshape([c, rows, 16, columns, 16])
            .mean_dim(2)
            .mean_dim(4)
            .reshape([1, c, rows, columns]))
    }

    fn encode_captions(
        &mut self,
        captions: &[&str],
        run: &EncodeRun<'_>,
    ) -> Result<Vec<EncodedCaption>> {
        run.loading("text encoder", &self.text_encoder);
        let texts = captions.iter().map(|c| c.to_string()).collect();
        self.calls.captions.borrow_mut().push(texts);
        for layer in 0..3 {
            if let Some((at, stop)) = &self.calls.stop_at_layer
                && layer == *at
            {
                stop.request();
            }
            run.progress(format!("text encoder layer {}", layer + 1), layer, 3)?;
        }
        Ok(captions
            .iter()
            .map(|caption| encode_toy_caption(caption, &self.device))
            .collect())
    }
}

impl ModelFamily for ToyFamily {
    type Denoiser = ToyDenoiser;
    type Encoders = ToyEncoders;

    fn info(&self) -> FamilyInfo {
        FamilyInfo {
            name: "Toy",
            denoiser_label: "toy denoiser",
            denoiser_file: "toy.safetensors",
            text_encoder_file: "text_encoder",
            vae_file: "toy-vae.safetensors",
            tokenizer_file: "toy.json",
            fingerprint: "toy-1".into(),
            caption_length: CaptionLength::UpTo(LONGEST),
            caption_bytes: None,
            base_model_version: "toy",
            export_format: ExportFormat::KohyaSs,
            flow: FlowConfig {
                shift: 5.0,
                ..Default::default()
            },
            preview_images: false,
            training_adapter: false,
        }
    }

    fn injectable_sites(&self) -> Vec<LoraSite> {
        let blocks = (0..BLOCKS).map(|i| format!("blocks.{i}.mix"));
        std::iter::once("text_in".to_string())
            .chain(blocks)
            .map(|path| LoraSite {
                path,
                d_in: WIDTH,
                d_out: WIDTH,
            })
            .collect()
    }

    fn init_denoiser(&self, device: &Device) -> ToyDenoiser {
        ToyDenoiser::init(device)
    }

    fn encoders(&self, model: &ModelConfig, device: &Device) -> ToyEncoders {
        ToyEncoders {
            calls: self.0.clone(),
            text_encoder: Path::new(&model.base).join("text_encoder"),
            device: device.clone(),
        }
    }

    fn load_preview_decoder(&self, _: &Path, _: &Device) -> Result<Box<dyn PreviewDecoder>> {
        bail!("the toy family has no previews")
    }
}

/// A directory with a toy checkpoint, a sharded text encoder and a dataset
/// whose four captions have 3, 6, 3 and 1 tokens, the third equal to the first.
struct Bundle(PathBuf);

impl Bundle {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!("loractl-toy-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dataset = root.join("dataset");
        std::fs::create_dir_all(&dataset).unwrap();
        for (i, caption) in ["red, fox", "a, bb, ccc, dddd, eeeee", "red, fox", ""]
            .iter()
            .enumerate()
        {
            image::RgbImage::from_fn(32, 32, |x, y| {
                image::Rgb([(x * 7) as u8, (y * 5) as u8, (i * 60) as u8])
            })
            .save(dataset.join(format!("{i}.png")))
            .unwrap();
            std::fs::write(dataset.join(format!("{i}.txt")), caption).unwrap();
        }
        let shards = root.join("text_encoder");
        std::fs::create_dir_all(&shards).unwrap();
        std::fs::write(shards.join("a.safetensors"), [0; 1024]).unwrap();
        std::fs::write(shards.join("b.safetensors"), [0; 2048]).unwrap();
        std::fs::write(shards.join("index.json"), [0; 4096]).unwrap();

        // `[out, in]`, as PyTorch stores a linear.
        let weight = |name: &str, d_out: usize, d_in: usize, phase: f32| {
            let values = (0..d_out * d_in).map(|i| (i as f32 * 1.7 + phase).sin() * 0.1);
            let bytes: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
            (format!("{name}.weight"), vec![d_out, d_in], bytes)
        };
        let weights = [
            weight("text_in", WIDTH, WIDTH, 0.0),
            weight("image_in", WIDTH, CHANNELS, 1.0),
            weight("layers.0.mix", WIDTH, WIDTH, 2.0),
            weight("layers.1.mix", WIDTH, WIDTH, 3.0),
            weight("out", CHANNELS, WIDTH, 4.0),
        ];
        let views = weights.iter().map(|(name, shape, bytes)| {
            let dtype = safetensors::Dtype::F32;
            let view = safetensors::tensor::TensorView::new(dtype, shape.clone(), bytes);
            (name.clone(), view.unwrap())
        });
        safetensors::serialize_to_file(views, None, &root.join("raw.safetensors")).unwrap();
        Self(root)
    }

    /// `model.variant` stays a Krea 2 one: the tests pass the family itself.
    fn config(&self, out: &str, steps: u64) -> TrainConfig {
        TrainConfig {
            steps,
            task: TaskKind::FlowMatching,
            model: ModelConfig {
                base: self.0.to_string_lossy().into_owned(),
                variant: ModelVariant::TinyKrea2,
                ..Default::default()
            },
            lora: LoraConfig {
                rank: 2,
                dropout: 0.0,
                targets: vec![TargetSpec {
                    pattern: ".".into(),
                    rank: None,
                    alpha: None,
                }],
                ..Default::default()
            },
            dataset: DatasetConfig {
                path: self.0.join("dataset"),
                resolution: 32,
                batch_size: 4,
                ..Default::default()
            },
            output: OutputConfig {
                dir: self.0.join(out),
                name: "lora".into(),
                checkpoint_every: 0,
                sample_every: 0,
            },
            ..Default::default()
        }
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn encode(calls: Calls, config: &TrainConfig) -> (Rc<Calls>, Vec<TrainEvent>, Result<()>) {
    let calls = Rc::new(calls);
    let stop = match &calls.stop_at_layer {
        Some((_, stop)) => stop.clone(),
        None => StopSignal::new(),
    };
    let mut events = Vec::new();
    let family = ToyFamily(calls.clone());
    let result = encode_with(&family, config, cpu_device(), &stop, &mut |e| {
        events.push(e)
    });
    (calls, events, result)
}

/// Encode and train, returning the losses.
fn train(config: &TrainConfig) -> Vec<f32> {
    let (_, _, encoded) = encode(Calls::default(), config);
    encoded.unwrap();
    std::fs::create_dir_all(&config.output.dir).unwrap();
    let mut losses = Vec::new();
    run_diffusion(
        &ToyFamily(Rc::default()),
        config,
        &StopSignal::new(),
        &DeviceWatch::start(),
        cpu_device().autodiff(),
        &mut |event| {
            if let TrainEvent::Step { loss, .. } = event {
                losses.push(loss);
            }
        },
    )
    .unwrap();
    losses
}

fn phases(events: &[TrainEvent]) -> Vec<String> {
    let line = |event: &TrainEvent| match event {
        TrainEvent::Phase {
            detail, counters, ..
        } => match counters {
            Some(c) => Some(format!("{detail} {}/{}", c.done, c.total)),
            None => Some(detail.clone()),
        },
        _ => None,
    };
    events.iter().filter_map(line).collect()
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().iter().collect()
}

#[test]
fn missing_captions_are_encoded_in_one_call_before_any_image() {
    let bundle = Bundle::new("together");
    let mut config = bundle.config("out", 1);
    config.dataset.caption_dropout_rate = 0.5;
    let (calls, events, result) = encode(Calls::default(), &config);
    result.unwrap();
    assert_eq!(
        *calls.captions.borrow(),
        [["red, fox", "a, bb, ccc, dddd, eeeee", ""]],
        "one call, each text once"
    );
    assert_eq!(calls.images.get(), 4);
    let phases = phases(&events);
    assert_eq!(
        phases[1..7],
        [
            "encoding 3 captions together",
            "text encoder (3 KiB) from text_encoder",
            "text encoder layer 1 0/3",
            "text encoder layer 2 1/3",
            "text encoder layer 3 2/3",
            "encoding 0.png 0/4",
        ]
    );
    assert!(
        phases
            .last()
            .unwrap()
            .contains("(4 encoded this pass, plus 3 captions)"),
        "{phases:?}"
    );

    let (calls, _, result) = encode(Calls::default(), &config);
    result.unwrap();
    assert!(calls.captions.borrow().is_empty(), "the cache is warm");
    assert_eq!(calls.images.get(), 0);

    std::fs::write(bundle.0.join("dataset/3.txt"), "new").unwrap();
    let (calls, _, result) = encode(Calls::default(), &config);
    result.unwrap();
    assert_eq!(*calls.captions.borrow(), [["new"]]);
}

#[test]
fn tag_variants_join_the_shared_encode() {
    let bundle = Bundle::new("variants");
    let mut config = bundle.config("out", 1);
    config.dataset.caption_tag_dropout_rate = 0.5;
    config.dataset.caption_tag_dropout_variants = 3;
    let (calls, events, result) = encode(Calls::default(), &config);
    result.unwrap();
    let calls = calls.captions.borrow();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert!(calls[0].len() > 3, "no variant was encoded: {calls:?}");
    let size_unknown = |e: &TrainEvent| {
        matches!(e, TrainEvent::Warning { message }
            if message.ends_with("extra captions to encode first"))
    };
    assert!(events.iter().any(size_unknown), "{events:?}");
    // Every variant is loaded with its own shape.
    config.steps = 6;
    assert_eq!(train(&config).len(), 6);
}

#[test]
fn a_stop_request_ends_a_shared_encode_between_layers() {
    let bundle = Bundle::new("stop");
    let calls = Calls {
        stop_at_layer: Some((1, StopSignal::new())),
        ..Default::default()
    };
    let (calls, events, result) = encode(calls, &bundle.config("out", 1));
    assert!(result.unwrap_err().is::<StopRequested>());
    assert_eq!(calls.images.get(), 0);
    let phases = phases(&events);
    assert_eq!(phases.last().unwrap(), "text encoder layer 1 0/3");
}

/// A group that finished stays cached when a later one fails.
#[test]
fn an_encoder_with_a_limit_gets_the_captions_in_groups() {
    let bundle = Bundle::new("groups");
    let config = bundle.config("out", 1).dataset;
    let missing = || MissingCaptions::find(&config, "toy-1").unwrap();
    let mut sizes = Vec::new();
    let result = missing().encode(2, |captions| {
        sizes.push(captions.len());
        ensure!(sizes.len() == 1, "the second group fails");
        let encode = |c: &&str| encode_toy_caption(c, &cpu_device());
        Ok(captions.iter().map(encode).collect())
    });
    assert!(result.is_err());
    assert_eq!(sizes, [2, 1]);
    assert_eq!(missing().len(), 1);

    let err = missing().encode(2, |_| Ok(Vec::new())).unwrap_err();
    assert!(format!("{err:#}").contains("0 results for 1 captions"));
}

/// Picks the same conditioning for a row at every step.
struct Fixed(Vec<ConditioningChoice>);

impl ConditioningPolicy for Fixed {
    fn choose(&self, _: u64, row: usize) -> ConditioningChoice {
        self.0[row]
    }
}

fn planned(config: &TrainConfig) -> PreparedDataset {
    encode(Calls::default(), config).2.unwrap();
    plan_with(
        &config.dataset,
        "toy-1",
        CaptionLength::UpTo(LONGEST).into(),
        |_| {},
    )
    .unwrap()
}

#[test]
fn a_batch_pads_short_captions_on_the_right_and_masks_the_padding() {
    let device = cpu_device();
    let bundle = Bundle::new("padding");
    let mut config = bundle.config("out", 1);
    config.dataset.caption_dropout_rate = 0.5;
    config.dataset.caption_tag_dropout_rate = 0.5;
    config.dataset.caption_tag_dropout_variants = 8;
    let prepared = planned(&config);
    // A variant of the longest caption that lost some tags but not all.
    let variant = prepared.items[1]
        .variant_shapes
        .iter()
        .position(|(cond, _)| (2..LONGEST).contains(&cond[1]))
        .expect("a shortened variant");
    let shortened = prepared.items[1].variant_shapes[variant].0[1];
    let plan = BatchPlan {
        bucket: prepared.items[0].bucket,
        items: vec![0, 1, 1, 1],
    };
    let policy = Fixed(vec![
        ConditioningChoice::Cached,
        ConditioningChoice::Cached,
        ConditioningChoice::Empty,
        ConditioningChoice::Variant(variant as u32),
    ]);
    let batch = prepared
        .load_batch_with(&plan, 1, &policy, &device)
        .unwrap();
    assert_eq!(batch.text_lengths, [3, 6, 1, shortened]);
    assert_eq!(batch.conditioning.dims(), [4, 6, 1, WIDTH]);
    assert_eq!(batch.mask.dims(), [4, 6]);
    for (row, &length) in batch.text_lengths.iter().enumerate() {
        let mask = values(batch.mask.clone().float().narrow(0, row, 1));
        let expected: Vec<f32> = (0..6).map(|i| f32::from(u8::from(i < length))).collect();
        assert_eq!(mask, expected, "row {row}");
        let text = values(batch.conditioning.clone().narrow(0, row, 1));
        assert!(text[length * WIDTH..].iter().all(|&v| v == 0.0));
        assert!(text[..length * WIDTH].iter().any(|&v| v != 0.0));
    }
    let text = values(batch.conditioning.narrow(0, 0, 1));
    let own = values(encode_toy_caption("red, fox", &device).0);
    assert_eq!(text[..own.len()], own);

    // Rows of one length are not padded.
    let plan = BatchPlan {
        items: vec![0, 2],
        ..plan
    };
    let batch = prepared.load_batch(&plan, &device).unwrap();
    assert_eq!(batch.conditioning.dims(), [2, 3, 1, WIDTH]);
    assert_eq!(batch.text_lengths, [3, 3]);
}

/// The public entry points promise equal shapes, so they refuse these.
#[test]
fn the_strict_plan_refuses_an_empty_caption_of_another_length() {
    let bundle = Bundle::new("strict");
    let mut config = bundle.config("out", 1);
    config.dataset.caption_dropout_rate = 0.5;
    planned(&config);
    let err = crate::dataset::plan_dataset(&config.dataset, "toy-1", |_| {}).unwrap_err();
    assert!(format!("{err:#}").contains("would mix them"), "{err:#}");
}

#[test]
fn a_cache_an_encoder_of_varying_length_cannot_have_written_is_refused() {
    let bundle = Bundle::new("guard");
    let mut config = bundle.config("out", 1);
    config.dataset.caption_dropout_rate = 0.5;
    config.dataset.caption_tag_dropout_rate = 0.5;
    let good = planned(&config);
    let check = |prepared: &PreparedDataset, longest| {
        let length = CaptionLength::UpTo(longest);
        crate::cache_guard::check_conditioning(prepared, length, &config.dataset.path, "toy-1")
            .map_err(|e| e.to_string())
    };
    check(&good, LONGEST).unwrap();
    let err = check(&good, LONGEST - 1).unwrap_err();
    assert!(err.contains("1 to 5 tokens"), "{err}");
    assert!(err.contains("dataset/.loractl-cache"), "{err}");

    type Spoil = fn(&mut PreparedDataset);
    let cases: [(&str, Spoil); 4] = [
        ("its mask is [1, 2]", |p| p.items[0].mask_shape = [1, 2]),
        ("a batch may hold both", |p| p.items[1].cond_shape[3] += 1),
        ("1 to 6 tokens", |p| {
            p.items[1].variant_shapes[0].0[1] = LONGEST + 1;
        }),
        ("1 to 6 tokens", |p| {
            p.empty_conditioning.as_mut().unwrap().cond_shape[1] = 0;
        }),
    ];
    for (expected, spoil) in cases {
        let mut bad = good.clone();
        spoil(&mut bad);
        let err = check(&bad, LONGEST).unwrap_err();
        assert!(err.contains(expected), "{expected}: {err}");
    }
}

/// Three captions of different lengths in one batch, as the trainer builds it.
fn unequal_inputs(device: &Device) -> (DenoiserInputs, Tensor<3>) {
    let captions = ["one", "one two three four", ""];
    let encoded = captions.map(|c| encode_toy_caption(c, &cpu_device()).0);
    let text_lengths: Vec<usize> = encoded.iter().map(|c| c.dims()[1]).collect();
    let rows = encoded.map(|c| {
        let length = c.dims()[1];
        let padding = Tensor::zeros([1, 5 - length, 1, WIDTH], &cpu_device());
        if length == 5 {
            c
        } else {
            Tensor::cat(vec![c, padding], 1)
        }
    });
    let mask: Vec<i32> = text_lengths
        .iter()
        .flat_map(|&length| (0..5).map(move |i| i32::from(i < length)))
        .collect();
    let wave = |phase: f32| {
        let values: Vec<f32> = (0..3 * 4 * CHANNELS)
            .map(|i| (i as f32 + phase).cos())
            .collect();
        Tensor::<3>::from_data(TensorData::new(values, [3, 4, CHANNELS]), device)
    };
    let text = Tensor::cat(rows.to_vec(), 0).into_data();
    let inputs = DenoiserInputs {
        image: wave(0.0),
        grid: [2, 2],
        t: Tensor::from_data([0.2, 0.5, 0.9], device),
        text: Tensor::from_data(text, device),
        text_mask: Tensor::from_data(TensorData::new(mask, [3, 5]), device),
        text_lengths,
    };
    (inputs, wave(0.5))
}

/// Adapters on every site with both factors away from zero.
fn adapters(device: &Device) -> LoraAdapters {
    let config = LoraConfig {
        rank: 2,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: ".".into(),
            rank: None,
            alpha: None,
        }],
        ..Default::default()
    };
    let sites = ToyFamily(Rc::default()).injectable_sites();
    let mut set = build_adapters(&sites, &config, device).unwrap();
    for (i, delta) in set.deltas.iter_mut().enumerate() {
        for (j, weight) in [&mut delta.lora_a.weight, &mut delta.lora_b.weight]
            .into_iter()
            .enumerate()
        {
            let [rows, columns] = weight.dims();
            let values: Vec<f32> = (0..rows * columns)
                .map(|k| ((k * 3 + i * 5 + j) as f32).sin() * 0.2)
                .collect();
            let data = TensorData::new(values, [rows, columns]);
            *weight = Param::from_tensor(Tensor::from_data(data, device).require_grad());
        }
    }
    set
}

/// The adapter in front of the blocks gets its gradient too.
#[test]
fn the_checkpointed_step_matches_the_plain_one_with_adapters_in_front_of_the_blocks() {
    let device = cpu_device().autodiff();
    device.seed(3);
    let model = ToyDenoiser::init(&cpu_device()).no_grad();
    let set = adapters(&device);
    let (inputs, target) = unequal_inputs(&device);

    let diff = model.velocity(inputs.clone(), &set) - target.clone();
    let loss = diff.clone().mul(diff).mean();
    let expected_loss = values(loss.clone())[0];
    let expected = GradientsParams::from_grads((loss * 8.0).backward(), &set);

    let (loss, grads) = crate::block_ckpt::checkpointed_step(
        &model.valid(),
        &set,
        inputs.inner(),
        target.inner(),
        8.0,
    )
    .unwrap();
    assert!((loss - expected_loss).abs() < 1e-6);
    assert_eq!(set.targets.len(), 3);
    for (path, delta) in set.targets.iter().zip(&set.deltas) {
        for weight in [&delta.lora_a.weight, &delta.lora_b.weight] {
            let want = values(expected.get::<2>(weight.id).expect("a plain gradient"));
            let got = values(grads.get::<2>(weight.id).expect("a replayed gradient"));
            assert!(want.iter().any(|v| v.abs() > 1e-4), "{path} has no signal");
            for (w, g) in want.iter().zip(&got) {
                assert!((w - g).abs() < 1e-5, "{path}: {w} vs {g}");
            }
        }
    }
}

/// The compared runs all resume from one file. Their factors then do not come
/// from burn's generator, which other tests in this process draw from too.
#[test]
fn the_family_trains_plain_checkpointed_quantized_and_resumed() {
    let bundle = Bundle::new("train");
    let first = bundle.config("first", 2);
    assert_eq!(train(&first).len(), 2);
    let resumed = |out: &str| {
        let mut config = bundle.config(out, 6);
        config.resume.from = Some(first.output.dir.join("lora.safetensors"));
        config
    };

    let plain = resumed("plain");
    let losses = train(&plain);
    assert_eq!(losses.len(), 4, "it continues at step 3");

    let mut checkpointed = resumed("checkpointed");
    checkpointed.compute.grad_checkpointing = true;
    let mut quantized = resumed("quantized");
    quantized.compute.quant = Quant::Int8;
    let (checkpointed, quantized) = (train(&checkpointed), train(&quantized));
    assert_eq!((checkpointed.len(), quantized.len()), (4, 4));
    for ((a, b), q) in losses.iter().zip(checkpointed).zip(quantized) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b} checkpointed");
        assert!((a - q).abs() < 1e-2, "{a} vs {q} int8");
        assert_ne!(*a, q, "the base was not quantized");
    }

    let bytes = std::fs::read(plain.output.dir.join("lora.safetensors")).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    for site in ["text_in", "blocks_0_mix", "blocks_1_mix"] {
        let up = file.tensor(&format!("lora_{site}.lora_up.weight")).unwrap();
        assert!(up.data().iter().any(|&b| b != 0), "{site} did not train");
    }
}

#[test]
fn what_a_family_lacks_is_refused_by_name() {
    let toy = ToyFamily(Rc::default()).info();
    let krea = FamilyInfo::of(ModelVariant::TinyKrea2);
    let mut config = TrainConfig::default();
    toy.check_supported(&config).unwrap();

    config.output.sample_every = 5;
    let err = toy.check_supported(&config).unwrap_err().to_string();
    assert!(
        err.contains("output.sample_every") && err.contains("Toy"),
        "{err}"
    );
    krea.check_supported(&config).unwrap();

    config.output.sample_every = 0;
    config.model.training_adapter = Some("a.safetensors".into());
    let err = toy.check_supported(&config).unwrap_err().to_string();
    assert!(
        err.contains("model.training_adapter") && err.contains("Toy"),
        "{err}"
    );
    krea.check_supported(&config).unwrap();
}

#[test]
fn a_family_sets_the_timesteps_only_while_the_config_does_not() {
    let toy = ToyFamily(Rc::default()).info();
    let untouched = FlowConfig::default();
    assert_eq!(toy.flow_in_place_of(untouched), Some(toy.flow));
    let chosen = FlowConfig {
        logit_mean: 0.5,
        ..untouched
    };
    assert_eq!(toy.flow_in_place_of(chosen), None);
    for variant in [
        ModelVariant::Krea2,
        ModelVariant::Krea2Turbo,
        ModelVariant::TinyKrea2,
    ] {
        assert_eq!(FamilyInfo::of(variant).flow_in_place_of(untouched), None);
    }
}

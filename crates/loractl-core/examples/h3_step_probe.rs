//! Measure which sequence lengths a MiniMax H3 training step fits on the card,
//! and what each costs in memory and time (#204, "Gate 1, step two" of
//! ADR-0015).
//!
//! The probe quantizes the real pruned checkpoint on load at int4, as
//! `h3_load_probe` does, and then climbs a ladder of clip shapes in order of
//! sequence length `S`. For each shape it
//!
//! 1. builds fresh LoRA adapters on every site of the denoiser (200 on the real
//!    model) and a fresh AdamW state;
//! 2. runs a few block-checkpointed training steps
//!    ([`checkpointed_step`]) on seeded synthetic items, each followed by the
//!    gradient check and the optimizer update the trainer makes;
//! 3. drops the adapters, returns the allocator's free pages and reads the card
//!    again.
//!
//! It stops at the first shape that is not `ok`: a longer sequence would only
//! fail louder.
//!
//! ## What it does not measure
//!
//! Latents, captions and noise are random numbers in the real shapes, because
//! memory and time depend on shapes and not on values. There is no text
//! encoder, no VAE and no dataset, and a run that trains on real items holds
//! whatever those leave on the card as well. The losses say that the work was
//! done, and nothing about the quality of an adapter.
//!
//! ## Reading the output
//!
//! One `H3_STEP_PROBE_SHAPE` line per shape and one `H3_STEP_PROBE_SUMMARY`
//! line at the end, every size in MiB. A reading the host cannot give, or one a
//! stopped shape never reached, is `unavailable`.
//!
//! Per shape:
//!
//! - `s`, `text`, `audio`, `video`: the sequence length and its rows.
//! - `losses`: the loss of each step, read back to the host.
//! - `first_ms`, `median_ms`: wall time of the first step, which also compiles
//!   the kernels the shape needs, and the median of the later ones. A step runs
//!   from the upload of its item to a read of the updated adapters, so none of
//!   its work is left in the device's queue.
//! - `predicted_step_mib`: what `h3_step`'s memory note says a step holds, the
//!   block inputs and the largest tensors of one block. It is a floor: the
//!   autodiff graph can pin more copies, and the allocator keeps free pages.
//! - `predicted_adapters_mib`: the adapters' values, gradients and two AdamW
//!   moments, which that note does not count.
//! - `peak_above_base_mib`: `peak_mib − baseline_mib`, the measurement to hold
//!   against the sum of the two predictions.
//! - `baseline_mib`, `peak_mib`, `after_mib`, `free_mib`: the whole card, other
//!   processes included. The peak is polled every 200 ms, so a shorter spike
//!   can be missed.
//! - `allocator_in_use_mib`, `allocator_reserved_mib`: this process's own count
//!   after the steps, before the adapters are dropped.
//! - `tenants`, `tenants_after`: the other processes on the card. If they
//!   differ, the whole-card figures moved for a reason that is not this probe.
//! - `status`: one of
//!   - `ok`;
//!   - `INVALID`, with the reason: a step failed or panicked, a loss, a gradient
//!     or an adapter is not a number a healthy step gives, or the device logged
//!     a warning. Since cubecl 0.11 a failed allocation is logged and can be
//!     retried, so a shape can finish its steps and still be `INVALID`. Its
//!     numbers are then not a measurement, apart from the fact that it does not
//!     fit cleanly;
//!   - `REFUSED`: nothing was run, because the two predictions together exceed
//!     the free memory and filling the card would fail the other processes on it
//!     too. `--ignore-prediction` runs it anyway.
//!
//! The summary's `largest_ok_s` is the last shape that fits and
//! `first_failing_s` the first `INVALID` one. A refused shape is under
//! `refused_s`: it was predicted not to fit, not seen failing. Reaching the end
//! of what fits is what the probe is for, so the summary is `ok` and the exit
//! code 0 as soon as one shape is `ok`.
//!
//! ## Usage
//!
//! Linux and NVIDIA, built with `--features cuda`:
//!
//! ```text
//! just h3-step-probe <checkpoint> [--shape HxWxF]... [--text-rows N]
//!     [--audio noise|none] [--rank N] [--steps K] [--ignore-prediction]
//! ```
//!
//! `--shape` is a height and a width in pixels, multiples of 32, and a frame
//! count, 1 for a still or `17n + 5` for a clip. Given at least once it replaces
//! the default ladder ([`DEFAULT_LADDER`]).

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::module::Param;
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Tensor, TensorData};
use loractl_core::adapters::{LoraAdapters, build_adapters};
use loractl_core::config::{LoraConfig, TargetSpec};
use loractl_core::h3_dit::{H3Checkpoint, H3Dit, H3DitConfig, H3QuantLoad};
use loractl_core::h3_layout::{AudioRows, H3SequenceLayout};
use loractl_core::h3_step::{H3AudioPolicy, H3StepInputs, H3StepRows, checkpointed_step};
use loractl_core::quant::QUANT_BLOCK;
use loractl_core::{PhaseName, TrainEvent};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

#[path = "common/card.rs"]
mod card;
use card::{Card, DeviceLog, Nvidia, Tenants, mib, peak_during, reclaim};

/// Pixels per latent pixel, along each side.
const VAE_FACTOR: usize = 16;

/// Pixels a side has to be a multiple of: a video row is 2×2 latent pixels.
const SIDE_STEP: usize = 2 * VAE_FACTOR;

/// The learning rate and loss scale of the steps. Neither affects what is
/// measured; they are the trainer's usual ones.
const LEARNING_RATE: f64 = 1e-4;
const LOSS_SCALE: f32 = 16384.0;

/// A still or a clip, in pixels and frames.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Shape {
    height: usize,
    width: usize,
    frames: usize,
}

/// From a 512 px still, at `S = 420` with the default caption, to the clip size
/// third-party trainers quote, at `S = 3362`.
const DEFAULT_LADDER: [Shape; 8] = [
    Shape::new(512, 512, 1),
    Shape::new(768, 768, 1),
    Shape::new(256, 256, 39),
    Shape::new(1024, 1024, 1),
    Shape::new(320, 320, 39),
    Shape::new(512, 512, 22),
    Shape::new(448, 448, 39),
    Shape::new(512, 512, 39),
];

impl Shape {
    const fn new(height: usize, width: usize, frames: usize) -> Self {
        Self {
            height,
            width,
            frames,
        }
    }

    /// The latent `[frames, height, width]` H3's VAE gives this shape: 17 pixel
    /// frames are 5 latent frames, and the last 3 latent frames are dropped.
    fn latent(self) -> Result<[usize; 3]> {
        for side in [self.height, self.width] {
            ensure!(
                side > 0 && side.is_multiple_of(SIDE_STEP),
                "height and width are multiples of {SIDE_STEP}, got {side}"
            );
        }
        let frames = match self.frames {
            1 => 1,
            n if n % 17 == 5 => n / 17 * 5 + 2,
            n => bail!("a clip has 1 or 17n + 5 frames, got {n}"),
        };
        Ok([frames, self.height / VAE_FACTOR, self.width / VAE_FACTOR])
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}x{}", self.height, self.width, self.frames)
    }
}

impl FromStr for Shape {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let parts: Vec<usize> = text
            .split('x')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .with_context(|| format!("a shape is HxWxF, e.g. 512x512x1, got {text:?}"))?;
        let [height, width, frames] = parts[..] else {
            bail!("a shape is HxWxF, e.g. 512x512x1, got {text:?}");
        };
        Ok(Self::new(height, width, frames))
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Args {
    checkpoint: PathBuf,
    shapes: Vec<Shape>,
    text_rows: usize,
    audio: AudioRows,
    rank: usize,
    steps: usize,
    ignore_prediction: bool,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args> {
    fn count(flag: &str, value: String) -> Result<usize> {
        let count = value
            .parse()
            .with_context(|| format!("{flag} expects a count, got {value:?}"))?;
        ensure!(count > 0, "{flag} must be at least 1");
        Ok(count)
    }

    let mut checkpoint = None;
    let mut shapes = Vec::new();
    let mut text_rows = 160;
    let mut audio = AudioRows::Present;
    let mut rank = 16;
    let mut steps = 3;
    let mut ignore_prediction = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--shape" => shapes.push(value()?.parse()?),
            "--text-rows" => text_rows = count(&arg, value()?)?,
            "--audio" => {
                audio = match value()?.as_str() {
                    "noise" => AudioRows::Present,
                    "none" => AudioRows::Absent,
                    other => bail!("--audio is noise or none, got {other:?}"),
                }
            }
            "--rank" => rank = count(&arg, value()?)?,
            "--steps" => steps = count(&arg, value()?)?,
            "--ignore-prediction" => ignore_prediction = true,
            flag if flag.starts_with("--") => bail!(
                "unknown flag {flag} (expected --shape, --text-rows, --audio, --rank, --steps, \
                 --ignore-prediction)"
            ),
            _ if checkpoint.is_some() => bail!("one checkpoint per run, got a second: {arg:?}"),
            _ => checkpoint = Some(PathBuf::from(arg)),
        }
    }
    if shapes.is_empty() {
        shapes = DEFAULT_LADDER.to_vec();
    }
    Ok(Args {
        checkpoint: checkpoint.context("arg 1: the denoiser checkpoint")?,
        shapes,
        text_rows,
        audio,
        rank,
        steps,
        ignore_prediction,
    })
}

/// One shape of the ladder: its rows and what it is predicted to hold.
#[derive(Debug, Clone, PartialEq)]
struct Plan {
    shape: Shape,
    latent: [usize; 3],
    text: usize,
    audio: usize,
    video: usize,
    retained_bytes: u64,
    adapter_bytes: u64,
}

impl Plan {
    fn new(shape: Shape, args: &Args, config: &H3DitConfig) -> Result<Self> {
        let latent = shape.latent()?;
        let layout = H3SequenceLayout::new(args.text_rows, latent, args.audio)?;
        Ok(Self {
            shape,
            latent,
            text: layout.text_rows.len(),
            audio: layout.audio_rows.len(),
            video: layout.video_rows.len(),
            retained_bytes: retained_bytes(config, layout.sequence_len()),
            adapter_bytes: adapter_state_bytes(config, args.rank),
        })
    }

    /// The sequence length `S`.
    fn rows(&self) -> usize {
        self.text + self.audio + self.video
    }

    fn predicted_mib(&self) -> u64 {
        mib(self.retained_bytes + self.adapter_bytes)
    }
}

/// The requested shapes by ascending sequence length. All of them are checked
/// here, before the load.
fn ladder(args: &Args, config: &H3DitConfig) -> Result<Vec<Plan>> {
    let mut plans = (args.shapes.iter())
        .map(|&shape| Plan::new(shape, args, config).with_context(|| format!("shape {shape}")))
        .collect::<Result<Vec<_>>>()?;
    plans.sort_by_key(Plan::rows);
    Ok(plans)
}

/// What `h3_step`'s memory note says the checkpointed step holds for `rows`
/// rows in f32: every block's input, and of one block the attention scores and
/// their softmax, the fused query/key/value projection and the fused SwiGLU
/// projection.
fn retained_bytes(config: &H3DitConfig, rows: usize) -> u64 {
    let block_inputs = config.num_layers * rows * config.hidden_size;
    let scores = 2 * config.num_attention_heads * rows * rows;
    let qkv = rows * 3 * config.inner_dim();
    let swiglu = rows * 2 * config.ffn_dim;
    4 * (block_inputs + scores + qkv + swiglu) as u64
}

/// Adapters of `rank` on every site, in f32: the values, their gradients and
/// AdamW's two moments.
fn adapter_state_bytes(config: &H3DitConfig, rank: usize) -> u64 {
    let values: usize = (config.injectable_sites().iter())
        .map(|site| rank * (site.d_in + site.d_out))
        .sum();
    4 * 4 * values as u64
}

/// The least the int4 load can occupy, in bytes: every parameter at 4 bits and
/// its share of the f32 scale of its [`QUANT_BLOCK`].
fn load_floor_bytes(config: &H3DitConfig) -> u64 {
    config.param_count() / 2 + config.param_count() / QUANT_BLOCK as u64 * 4
}

/// A stream of values in `[-1, 1)` that is the same on every host.
struct Seeded(u64);

impl Seeded {
    /// SplitMix64.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn data<const D: usize>(&mut self, shape: [usize; D]) -> TensorData {
        let values: Vec<f32> = (0..shape.iter().product()).map(|_| self.next()).collect();
        TensorData::new(values, shape)
    }
}

/// One synthetic training item on the host.
struct Item {
    latents: TensorData,
    noise: TensorData,
    text: TensorData,
    /// `None` for a sequence without audio rows.
    audio: Option<TensorData>,
    base: f32,
}

impl Item {
    fn draw(plan: &Plan, config: &H3DitConfig, seeded: &mut Seeded) -> Self {
        let [frames, height, width] = plan.latent;
        let latent = [config.in_channels, frames, height, width];
        Self {
            latents: seeded.data(latent),
            noise: seeded.data(latent),
            text: seeded.data([plan.text, config.text_dim]),
            audio: (plan.audio > 0).then(|| seeded.data([plan.audio, config.audio_in_channels])),
            base: (seeded.next() + 1.0) / 2.0,
        }
    }

    fn rows(self, config: &H3DitConfig, device: &Device) -> Result<H3StepRows> {
        let inputs = H3StepInputs {
            latents: Tensor::from_data(self.latents, device),
            noise: Tensor::from_data(self.noise, device),
            text: Tensor::from_data(self.text, device),
            audio: match self.audio {
                Some(noise) => H3AudioPolicy::NoiseRows(Tensor::from_data(noise, device)),
                None => H3AudioPolicy::NoRows,
            },
            base: self.base,
        };
        H3StepRows::new(config, inputs)
    }
}

/// What one training step gave.
#[derive(Debug, Clone, PartialEq)]
struct StepReading {
    loss: f32,
    ms: f64,
    /// The sum of the adapters' absolute values after the update. `None` if the
    /// loss ended the step.
    adapter_sum: Option<f32>,
}

impl StepReading {
    /// Whether the loss is one a healthy step gives. A mean of squares below
    /// zero is what lost device work has left behind (ADR-0005).
    fn has_healthy_loss(&self) -> bool {
        self.loss.is_finite() && self.loss >= 0.0
    }
}

/// This process's own count of its device memory.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Allocator {
    in_use_bytes: u64,
    reserved_bytes: u64,
}

impl Allocator {
    fn read(device: &Device) -> Option<Self> {
        device.memory_pool_usage().map(|usage| Self {
            in_use_bytes: usage.bytes_in_use,
            reserved_bytes: usage.bytes_reserved,
        })
    }
}

/// What the steps of one shape gave, up to where they stopped.
#[derive(Debug, Default)]
struct Readings {
    sites: usize,
    steps: Vec<StepReading>,
    allocator: Option<Allocator>,
}

/// Every factor of the set.
fn factors(set: &LoraAdapters) -> impl Iterator<Item = &Param<Tensor<2>>> {
    set.deltas
        .iter()
        .flat_map(|delta| [&delta.lora_a.weight, &delta.lora_b.weight])
}

/// The sum of every absolute value, read back. This is where the device reports
/// work on `tensors` that failed.
fn read_abs_sum(tensors: impl Iterator<Item = Tensor<2>>, what: &str) -> Result<f32> {
    tensors
        .map(|tensor| tensor.abs().sum())
        .reduce(|sum, next| sum + next)
        .with_context(|| format!("there are no {what}"))?
        .try_into_scalar()
        .with_context(|| format!("reading the {what}"))
}

/// Train fresh adapters on `args.steps` synthetic items of one shape.
/// `readings` keeps what was read before an error.
fn train(
    model: &H3Dit,
    plan: &Plan,
    args: &Args,
    device: &Device,
    readings: &mut Readings,
) -> Result<()> {
    device.seed(204);
    let lora = LoraConfig {
        rank: args.rank as u32,
        alpha: args.rank as f32,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: ".".into(),
            rank: None,
            alpha: None,
        }],
    };
    let sites = model.injectable_sites();
    let mut set = build_adapters(&sites, &lora, &device.clone().autodiff())?;
    readings.sites = set.deltas.len();
    // The trainer's optimizer is private to the crate. It runs this one, and
    // differs only in where a resumed state waits.
    let mut optim = ModuleOptimizer::from(AdamWConfig::new().with_weight_decay(0.0).build());

    let mut seeded = Seeded(204);
    for step in 1..=args.steps {
        let item = Item::draw(plan, &model.config, &mut seeded);
        let start = Instant::now();
        let ms = || start.elapsed().as_secs_f64() * 1e3;
        let rows = item.rows(&model.config, device)?;
        let (loss, grads) = checkpointed_step(model, &set, rows, LOSS_SCALE)
            .with_context(|| format!("reading the loss of step {step}"))?;
        let reading = StepReading {
            loss,
            ms: ms(),
            adapter_sum: None,
        };
        // Recorded before the backward's readings: a step that fails after its
        // loss was read keeps that loss in the shape's line.
        let healthy = reading.has_healthy_loss();
        readings.steps.push(reading);
        if !healthy {
            return Ok(());
        }

        let gradients = factors(&set).filter_map(|factor| grads.get::<2>(factor.id));
        let sum = read_abs_sum(gradients, "gradients").with_context(|| format!("step {step}"))?;
        ensure!(sum.is_finite(), "the gradients of step {step} sum to {sum}");
        set = optim.step(LEARNING_RATE, set, grads);
        let updated = factors(&set).map(|factor| factor.val().inner());
        let sum = read_abs_sum(updated, "adapters").with_context(|| format!("step {step}"))?;
        let reading = readings.steps.last_mut().expect("pushed above");
        reading.adapter_sum = Some(sum);
        reading.ms = ms();
    }
    readings.allocator = Allocator::read(device);
    Ok(())
}

/// How a shape ended.
#[derive(Debug, Clone, PartialEq)]
enum Outcome {
    Ok,
    /// Its numbers are not a measurement, and why.
    Invalid(String),
    /// It was not run, and why.
    Refused(String),
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (status, reason) = match self {
            Self::Ok => return f.write_str("status=ok"),
            Self::Invalid(reason) => ("INVALID", reason),
            Self::Refused(reason) => ("REFUSED", reason),
        };
        let words: Vec<_> = reason.split_whitespace().collect();
        let reason = words.join(" ").replace('"', "'");
        write!(f, "status={status} reason=\"{reason}\"")
    }
}

/// What the readings of a shape that was run amount to.
fn verdict(steps: &[StepReading], failure: Option<String>, device_warnings: u64) -> Outcome {
    if let Some(failure) = failure {
        return Outcome::Invalid(failure);
    }
    for (i, step) in steps.iter().enumerate() {
        if !step.has_healthy_loss() {
            return Outcome::Invalid(format!("the loss of step {} is {}", i + 1, step.loss));
        }
        if let Some(sum) = step.adapter_sum.filter(|sum| !sum.is_finite()) {
            let step = i + 1;
            return Outcome::Invalid(format!("the adapters sum to {sum} after step {step}"));
        }
    }
    if device_warnings > 0 {
        return Outcome::Invalid(format!("{device_warnings} device warning(s)"));
    }
    Outcome::Ok
}

/// The median time of the steps after the first.
fn median_later_ms(steps: &[StepReading]) -> Option<f64> {
    let mut ms: Vec<f64> = steps.iter().skip(1).map(|step| step.ms).collect();
    ms.sort_by(f64::total_cmp);
    let (low, high) = (ms.len().checked_sub(1)? / 2, ms.len() / 2);
    Some((ms[low] + ms[high]) / 2.0)
}

/// A reading, or `unavailable`.
fn show(reading: Option<impl fmt::Display>) -> String {
    reading.map_or("unavailable".into(), |r| r.to_string())
}

/// One shape's readings.
#[derive(Debug, Clone, PartialEq)]
struct Rung {
    plan: Plan,
    rank: usize,
    requested_steps: usize,
    /// Sites with an adapter; 0 if none were built.
    sites: usize,
    steps: Vec<StepReading>,
    free_mib: Option<u64>,
    baseline_mib: Option<u64>,
    peak_mib: Option<u64>,
    /// After the adapters were dropped and the free pages returned.
    after_mib: Option<u64>,
    allocator: Option<Allocator>,
    tenants: Option<Tenants>,
    tenants_after: Option<Tenants>,
    device_warnings: u64,
    outcome: Outcome,
}

impl fmt::Display for Rung {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plan = &self.plan;
        let losses: Vec<_> = (self.steps.iter())
            .map(|step| format!("{:.6}", step.loss))
            .collect();
        let above = (self.peak_mib.zip(self.baseline_mib))
            .map(|(peak, baseline)| peak.saturating_sub(baseline));
        write!(
            f,
            "H3_STEP_PROBE_SHAPE shape={} s={} text={} audio={} video={} sites={} rank={} \
             steps={}/{} losses={} first_ms={} median_ms={} predicted_step_mib={} \
             predicted_adapters_mib={} free_mib={} baseline_mib={} peak_mib={} \
             peak_above_base_mib={} after_mib={} allocator_in_use_mib={} \
             allocator_reserved_mib={} device_warnings={} tenants={} tenants_after={} {}",
            plan.shape,
            plan.rows(),
            plan.text,
            plan.audio,
            plan.video,
            self.sites,
            self.rank,
            self.steps.len(),
            self.requested_steps,
            if losses.is_empty() {
                "none".into()
            } else {
                losses.join(",")
            },
            show(self.steps.first().map(|step| format!("{:.0}", step.ms))),
            show(median_later_ms(&self.steps).map(|ms| format!("{ms:.0}"))),
            mib(plan.retained_bytes),
            mib(plan.adapter_bytes),
            show(self.free_mib),
            show(self.baseline_mib),
            show(self.peak_mib),
            show(above),
            show(self.after_mib),
            show(self.allocator.map(|a| mib(a.in_use_bytes))),
            show(self.allocator.map(|a| mib(a.reserved_bytes))),
            self.device_warnings,
            show(self.tenants.as_ref()),
            show(self.tenants_after.as_ref()),
            self.outcome,
        )
    }
}

/// A caught panic's message.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    (payload.downcast_ref::<String>().map(String::as_str))
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("no message")
}

/// Run one shape and read the card around it.
fn run_shape(model: &H3Dit, plan: &Plan, args: &Args, device: &Device, card: &impl Card) -> Rung {
    let free_mib = card.free_mib();
    let mut rung = Rung {
        plan: plan.clone(),
        rank: args.rank,
        requested_steps: args.steps,
        sites: 0,
        steps: Vec::new(),
        free_mib,
        baseline_mib: card.used_mib(),
        peak_mib: None,
        after_mib: None,
        allocator: None,
        tenants: card.tenants(),
        tenants_after: None,
        device_warnings: 0,
        outcome: Outcome::Ok,
    };
    let needed = plan.predicted_mib();
    if let Some(free) = free_mib.filter(|&free| free < needed && !args.ignore_prediction) {
        rung.outcome = Outcome::Refused(format!(
            "the prediction is at least {needed} MiB and the card has {free} MiB free"
        ));
        return rung;
    }

    let warnings = card.warnings();
    let mut readings = Readings::default();
    let (result, peak_mib) = peak_during(card, || {
        catch_unwind(AssertUnwindSafe(|| {
            train(model, plan, args, device, &mut readings)
        }))
    });
    let trained = result
        .unwrap_or_else(|payload| Err(anyhow!("panicked: {}", panic_message(payload.as_ref()))));
    // The reclaim also drains the queue, so a late warning counts for this shape.
    let reclaimed = reclaim(device);
    let failure = trained.and(reclaimed).err().map(|e| format!("{e:#}"));

    rung.device_warnings = card.warnings() - warnings;
    rung.outcome = verdict(&readings.steps, failure, rung.device_warnings);
    rung.sites = readings.sites;
    rung.steps = readings.steps;
    rung.allocator = readings.allocator;
    rung.peak_mib = peak_mib;
    rung.after_mib = card.used_mib();
    rung.tenants_after = card.tenants();
    rung
}

/// Run the shapes in order, printing each, up to and including the first that
/// is not `ok`.
fn climb(plans: &[Plan], args: &Args, mut run: impl FnMut(&Plan) -> Rung) -> Vec<Rung> {
    let mut rungs = Vec::new();
    for plan in plans {
        println!(
            "shape {}: S={}, {} step(s), predicted to hold at least {} MiB for the step and {} \
             MiB for the adapters",
            plan.shape,
            plan.rows(),
            args.steps,
            mib(plan.retained_bytes),
            mib(plan.adapter_bytes)
        );
        let rung = run(plan);
        println!("{rung}");
        let stop = rung.outcome != Outcome::Ok;
        rungs.push(rung);
        if stop {
            break;
        }
    }
    rungs
}

/// What a finished load left on the card, after its free pages were returned.
#[derive(Debug, Clone, PartialEq)]
struct Loaded {
    used_mib: Option<u64>,
    allocator: Option<Allocator>,
    seconds: f64,
}

/// The whole run.
#[derive(Debug, Clone, PartialEq)]
struct Summary {
    args: Args,
    planned: usize,
    /// The card before the load.
    base_mib: Option<u64>,
    /// `None` when the load did not finish.
    loaded: Option<Loaded>,
    rungs: Vec<Rung>,
    /// Why no shape was run.
    failure: Option<String>,
}

impl Summary {
    fn outcome(&self) -> Outcome {
        if let Some(failure) = &self.failure {
            Outcome::Invalid(failure.clone())
        } else if self.last_ok().is_none() {
            Outcome::Invalid("no shape finished cleanly".into())
        } else {
            Outcome::Ok
        }
    }

    fn is_valid(&self) -> bool {
        self.outcome() == Outcome::Ok
    }

    fn last_ok(&self) -> Option<&Rung> {
        (self.rungs.iter()).rfind(|rung| rung.outcome == Outcome::Ok)
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = |rung: Option<&Rung>| {
            rung.map_or(["none".to_string(), "none".to_string()], |rung| {
                [rung.plan.rows().to_string(), rung.plan.shape.to_string()]
            })
        };
        let first = |is: fn(&Outcome) -> bool| at(self.rungs.iter().find(|r| is(&r.outcome)));
        let [ok_s, ok_shape] = at(self.last_ok());
        let [failing_s, failing_shape] = first(|o| matches!(o, Outcome::Invalid(_)));
        let [refused_s, refused_shape] = first(|o| matches!(o, Outcome::Refused(_)));
        let loaded = self.loaded.as_ref();
        write!(
            f,
            "H3_STEP_PROBE_SUMMARY value=int4 audio={} text_rows={} rank={} steps={} \
             before_load_mib={} loaded_mib={} loaded_allocator_in_use_mib={} load_s={} \
             shapes={}/{} largest_ok_s={ok_s} largest_ok_shape={ok_shape} \
             first_failing_s={failing_s} first_failing_shape={failing_shape} \
             refused_s={refused_s} refused_shape={refused_shape} {}",
            match self.args.audio {
                AudioRows::Present => "noise",
                AudioRows::Absent => "none",
            },
            self.args.text_rows,
            self.args.rank,
            self.args.steps,
            show(self.base_mib),
            show(loaded.and_then(|l| l.used_mib)),
            show(
                loaded
                    .and_then(|l| l.allocator)
                    .map(|a| mib(a.in_use_bytes))
            ),
            show(loaded.map(|l| format!("{:.1}", l.seconds))),
            self.rungs.len(),
            self.planned,
            self.outcome(),
        )
    }
}

/// Quantize the checkpoint on load at int4 and read the card afterwards.
fn load(checkpoint: &H3Checkpoint, device: &Device, card: &impl Card) -> Result<(H3Dit, Loaded)> {
    if let Some(free) = card.free_mib() {
        let floor = mib(load_floor_bytes(&checkpoint.config));
        ensure!(
            free >= floor,
            "it needs at least {floor} MiB and the card has {free} MiB free"
        );
    }
    let start = Instant::now();
    let model = H3Dit::load_quantized(
        checkpoint.config.clone(),
        &checkpoint.path,
        &H3QuantLoad::new(QuantValue::Q4S),
        device,
        &mut |event| match event {
            TrainEvent::Phase {
                name: PhaseName::Quantize,
                detail,
                counters: Some(counters),
            } if counters.done % 16 == 0 || counters.done == counters.total => {
                println!("  quantize {}/{}: {detail}", counters.done, counters.total);
            }
            TrainEvent::Warning { message } => println!("  {message}"),
            _ => {}
        },
    )?;
    reclaim(device)?;
    let seconds = start.elapsed().as_secs_f64();
    let warnings = card.warnings();
    ensure!(warnings == 0, "the device logged {warnings} warning(s)");
    let loaded = Loaded {
        used_mib: card.used_mib(),
        allocator: Allocator::read(device),
        seconds,
    };
    Ok((model, loaded))
}

/// The whole probe on `device`: the load, then the ladder. Only a header that
/// cannot be read and a shape H3 has no layout for are errors; everything later
/// is in the summary.
fn probe(
    requested: &H3DitConfig,
    args: &Args,
    device: &Device,
    card: &impl Card,
) -> Result<Summary> {
    let checkpoint = H3Checkpoint::read(requested, &args.checkpoint)?;
    let plans = ladder(args, &checkpoint.config)?;
    let mut summary = Summary {
        args: args.clone(),
        planned: plans.len(),
        base_mib: card.used_mib(),
        loaded: None,
        rungs: Vec::new(),
        failure: None,
    };
    match load(&checkpoint, device, card) {
        Ok((model, loaded)) => {
            summary.loaded = Some(loaded);
            summary.rungs = climb(&plans, args, |plan| {
                run_shape(&model, plan, args, device, card)
            });
        }
        Err(err) => summary.failure = Some(format!("the load failed: {err:#}")),
    }
    Ok(summary)
}

/// The only code that depends on the cuda feature, so that a build without it
/// checks everything else.
#[cfg(feature = "cuda")]
fn gpu() -> Result<Device> {
    Ok(Device::cuda(0))
}

#[cfg(not(feature = "cuda"))]
fn gpu() -> Result<Device> {
    bail!("build with --features cuda on a Linux+NVIDIA host")
}

fn main() -> Result<()> {
    DeviceLog::install();
    let args = parse_args(std::env::args().skip(1))?;
    let device = gpu()?;
    println!(
        "{}: int4, rank {}, {} caption rows; other processes: {}",
        args.checkpoint.display(),
        args.rank,
        args.text_rows,
        show(Nvidia.tenants())
    );
    let summary = probe(&H3DitConfig::minimax_h3_pruned(), &args, &device, &Nvidia)?;
    println!("{summary}");
    ensure!(summary.is_valid(), "the run measured no shape");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use card::Tenant;
    use loractl_core::cpu_device;
    use std::sync::atomic::{AtomicU64, Ordering};

    const CONVROT: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tiny-h3-dit-convrot/model.safetensors"
    );

    /// A card with scripted readings. `warn_after` is the number of warning
    /// readings that return 0 before a device warning shows up.
    struct Scripted {
        used: Option<u64>,
        free: Option<u64>,
        warn_after: u64,
        warning_reads: AtomicU64,
    }

    impl Scripted {
        fn healthy() -> Self {
            Self {
                used: Some(1000),
                free: Some(1 << 20),
                warn_after: u64::MAX,
                warning_reads: AtomicU64::new(0),
            }
        }
    }

    impl Card for Scripted {
        fn used_mib(&self) -> Option<u64> {
            self.used
        }
        fn free_mib(&self) -> Option<u64> {
            self.free
        }
        fn tenants(&self) -> Option<Tenants> {
            self.used.map(|_| {
                Tenants(vec![Tenant {
                    name: "other".into(),
                    mib: "7".into(),
                }])
            })
        }
        fn warnings(&self) -> u64 {
            u64::from(self.warning_reads.fetch_add(1, Ordering::Relaxed) >= self.warn_after)
        }
    }

    fn args(line: &str) -> Result<Args> {
        parse_args(line.split_whitespace().map(String::from))
    }

    /// Two shapes the tiny model runs quickly, given largest first.
    fn tiny_args(flags: &str) -> Args {
        args(&format!(
            "{CONVROT} --text-rows 5 --rank 2 --steps 2 --shape 64x96x5 --shape 32x32x1 {flags}"
        ))
        .unwrap()
    }

    fn tiny_probe(flags: &str, card: &Scripted) -> Summary {
        probe(&H3DitConfig::tiny(), &tiny_args(flags), &cpu_device(), card).unwrap()
    }

    fn tiny_model() -> H3Dit {
        H3Dit::load_quantized(
            H3DitConfig::tiny(),
            CONVROT.as_ref(),
            &H3QuantLoad::new(QuantValue::Q4S),
            &cpu_device(),
            &mut |_| {},
        )
        .unwrap()
    }

    /// The ladder alone, on a model the test has changed.
    fn tiny_climb(model: &H3Dit) -> Vec<Rung> {
        let args = tiny_args("");
        let plans = ladder(&args, &model.config).unwrap();
        climb(&plans, &args, |plan| {
            run_shape(model, plan, &args, &cpu_device(), &Scripted::healthy())
        })
    }

    #[test]
    fn arguments() {
        let defaults = args("a.safetensors").unwrap();
        assert_eq!(
            defaults,
            Args {
                checkpoint: "a.safetensors".into(),
                shapes: DEFAULT_LADDER.to_vec(),
                text_rows: 160,
                audio: AudioRows::Present,
                rank: 16,
                steps: 3,
                ignore_prediction: false,
            }
        );
        let all = args(
            "--shape 320x256x39 b.safetensors --text-rows 7 --audio none --rank 4 --steps 1 \
             --shape 64x64x1 --ignore-prediction",
        )
        .unwrap();
        assert_eq!(
            all,
            Args {
                checkpoint: "b.safetensors".into(),
                shapes: vec![Shape::new(320, 256, 39), Shape::new(64, 64, 1)],
                text_rows: 7,
                audio: AudioRows::Absent,
                rank: 4,
                steps: 1,
                ignore_prediction: true,
            }
        );
        for bad in [
            "",
            "a b",
            "a --shape",
            "a --shape 512x512",
            "a --shape 512x512x1x1",
            "a --shape 512xax1",
            "a --audio silence",
            "a --rank 0",
            "a --steps 0",
            "a --text-rows -1",
            "a --frames 1",
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    /// Pixels to latents: 16 to one on each side, and 17 frames to 5 latent
    /// frames after the first 5, which give 2.
    #[test]
    fn the_latent_of_a_shape() {
        for (shape, latent) in [
            (Shape::new(512, 512, 1), [1, 32, 32]),
            (Shape::new(320, 256, 5), [2, 20, 16]),
            (Shape::new(320, 256, 22), [7, 20, 16]),
            (Shape::new(512, 768, 39), [12, 32, 48]),
        ] {
            assert_eq!(shape.latent().unwrap(), latent, "{shape}");
        }
        for (bad, why) in [
            (Shape::new(512, 512, 2), "frames"),
            (Shape::new(512, 512, 17), "frames"),
            (Shape::new(512, 512, 0), "frames"),
            (Shape::new(520, 512, 1), "multiples of 32"),
            (Shape::new(512, 528, 1), "multiples of 32"),
            (Shape::new(0, 512, 1), "multiples of 32"),
        ] {
            let error = bad.latent().unwrap_err().to_string();
            assert!(error.contains(why), "{bad}: {error}");
        }
    }

    /// The sequence lengths of ADR-0015 finding 4, which counts a still's audio
    /// rows as none: the layout gives one frame 4.
    #[test]
    fn the_default_ladder_rises_from_a_512_still() {
        let config = H3DitConfig::minimax_h3_pruned();
        let plans = ladder(&args("a").unwrap(), &config).unwrap();
        let rows: Vec<_> = (plans.iter())
            .map(|p| (p.shape.to_string(), p.video, p.audio, p.rows()))
            .collect();
        let expected = [
            ("512x512x1", 256, 4, 420),
            ("768x768x1", 576, 4, 740),
            ("256x256x39", 768, 130, 1058),
            ("1024x1024x1", 1024, 4, 1188),
            ("320x320x39", 1200, 130, 1490),
            ("512x512x22", 1792, 74, 2026),
            ("448x448x39", 2352, 130, 2642),
            ("512x512x39", 3072, 130, 3362),
        ]
        .map(|(shape, video, audio, s)| (shape.to_string(), video, audio, s));
        assert_eq!(rows, expected);

        let silent = ladder(&args("a --audio none").unwrap(), &config).unwrap();
        assert!(silent.iter().all(|p| p.audio == 0));
        assert_eq!(silent[0].rows(), 416);
    }

    #[test]
    fn the_ladder_is_sorted_by_sequence_length_and_checked_before_it_runs() {
        let config = H3DitConfig::minimax_h3_pruned();
        let plans = ladder(
            &args("a --shape 512x512x22 --shape 1024x1024x1 --shape 256x256x39").unwrap(),
            &config,
        )
        .unwrap();
        let rows: Vec<_> = plans.iter().map(Plan::rows).collect();
        assert_eq!(rows, [1058, 1188, 2026]);
        let error = ladder(
            &args("a --shape 512x512x1 --shape 512x512x20").unwrap(),
            &config,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("512x512x20"), "{error:#}");
    }

    /// The terms `h3_step`'s memory note gives for the released widths at
    /// `S = 1490`: 1.49 GiB of block inputs, 0.46 GiB per score tensor, 0.12
    /// and 0.16 GiB of projections.
    #[test]
    fn the_prediction_is_the_memory_note_of_the_step() {
        let config = H3DitConfig::minimax_h3_pruned();
        let s = 1490u64;
        let terms = [
            50 * s * 5376,
            2 * 56 * s * s,
            s * 3 * 56 * 128,
            s * 2 * 14336,
        ]
        .map(|values| values * 4);
        let gib = |bytes: u64| format!("{:.2}", bytes as f64 / (1u64 << 30) as f64);
        assert_eq!(gib(terms[0]), "1.49");
        assert_eq!(gib(terms[1] / 2), "0.46");
        assert_eq!(gib(terms[2]), "0.12");
        assert_eq!(gib(terms[3]), "0.16");
        assert_eq!(retained_bytes(&config, 1490), terms.iter().sum::<u64>());

        // Rank 16 on 200 sites: a value, a gradient and two moments each.
        let values = 50 * 16 * (5376 + 21504 + 7168 + 5376 + 5376 + 28672 + 14336 + 5376u64);
        assert_eq!(adapter_state_bytes(&config, 16), values * 4 * 4);
        // 20,111,438,728 parameters at 0.625 bytes, ADR-0015's packed size.
        assert_eq!(mib(load_floor_bytes(&config)), 11_988);
        let plans = ladder(&args("a --shape 320x320x39").unwrap(), &config).unwrap();
        assert_eq!(plans[0].retained_bytes, retained_bytes(&config, 1490));
        assert_eq!(
            plans[0].adapter_bytes,
            adapter_state_bytes(&config, 16),
            "the rank of the flags"
        );
    }

    #[test]
    fn the_probe_runs_the_whole_ladder_on_the_fixture() {
        for (flags, audio_rows) in [("", [4, 16]), ("--audio none", [0, 0])] {
            let summary = tiny_probe(flags, &Scripted::healthy());
            assert!(summary.is_valid(), "{summary}");
            let loaded = summary.loaded.as_ref().unwrap();
            assert!(loaded.seconds > 0.0);
            assert_eq!(summary.rungs.len(), 2);
            for (rung, (audio, video)) in summary
                .rungs
                .iter()
                .zip(audio_rows.into_iter().zip([1, 12]))
            {
                assert_eq!(rung.outcome, Outcome::Ok, "{rung}");
                assert_eq!(rung.plan.rows(), 5 + audio + video);
                assert_eq!((rung.plan.text, rung.plan.audio), (5, audio));
                assert_eq!(rung.sites, 8, "4 sites in each of 2 blocks");
                assert_eq!(rung.steps.len(), 2);
                assert!(rung.steps.iter().all(|s| s.loss > 0.0 && s.ms > 0.0));
                // The update moved the adapters: the second step is another item,
                // so the adapters' own size is what shows it.
                assert!(rung.steps[1].adapter_sum != rung.steps[0].adapter_sum);
                let line = rung.to_string();
                assert!(line.starts_with("H3_STEP_PROBE_SHAPE "), "{line}");
                assert!(line.ends_with("status=ok"), "{line}");
            }
            let line = summary.to_string();
            let largest = summary.rungs[1].plan.rows();
            assert!(
                line.contains(&format!("largest_ok_s={largest} largest_ok_shape=64x96x5 ")),
                "{line}"
            );
            assert!(line.contains("first_failing_s=none"), "{line}");
            assert!(line.ends_with("status=ok"), "{line}");
        }
    }

    /// `lora_b` starts at zero, so the first loss does not depend on the
    /// adapters' random factors.
    #[test]
    fn the_synthetic_items_are_the_same_on_every_run() {
        let first = |summary: Summary| -> Vec<f32> {
            summary.rungs.iter().map(|r| r.steps[0].loss).collect()
        };
        let losses = first(tiny_probe("", &Scripted::healthy()));
        assert_eq!(losses, first(tiny_probe("", &Scripted::healthy())));
        assert_ne!(losses[0], losses[1]);
    }

    #[test]
    fn a_device_warning_invalidates_the_shape_and_stops_the_ladder() {
        // Read once after the load, then before and after each shape.
        let card = Scripted {
            warn_after: 2,
            ..Scripted::healthy()
        };
        let summary = tiny_probe("", &card);
        let [rung] = &summary.rungs[..] else {
            panic!("the ladder went on: {summary}");
        };
        assert_eq!(rung.steps.len(), 2, "the steps themselves finished");
        assert_eq!(rung.device_warnings, 1);
        assert!(matches!(rung.outcome, Outcome::Invalid(_)), "{rung}");
        let line = summary.to_string();
        assert!(line.contains(" largest_ok_s=none "), "{line}");
        assert!(line.contains(" first_failing_s=10 "), "{line}");
        assert!(!summary.is_valid());
    }

    #[test]
    fn a_warning_during_the_load_stops_before_the_first_shape() {
        let card = Scripted {
            warn_after: 0,
            ..Scripted::healthy()
        };
        let summary = tiny_probe("", &card);
        assert!(summary.rungs.is_empty());
        let line = summary.to_string();
        assert!(line.contains("status=INVALID reason=\"the load"), "{line}");
    }

    #[test]
    fn a_non_finite_loss_invalidates_the_shape_and_stops_the_ladder() {
        let mut model = tiny_model();
        let weight = &model.final_layer.video_out.weight;
        let nan = weight.val() * f32::NAN;
        model.final_layer.video_out.weight = Param::from_tensor(nan);
        let rungs = tiny_climb(&model);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].steps.len(), 1, "no update from a NaN loss");
        let line = rungs[0].to_string();
        assert!(line.contains(" steps=1/2 losses=NaN "), "{line}");
        assert!(line.contains("status=INVALID reason=\""), "{line}");
    }

    /// An allocation failure reaches the host as a failed read or as a panic.
    #[test]
    fn a_panic_in_a_step_is_reported_and_stops_the_ladder() {
        let mut model = tiny_model();
        // The rows no longer divide into the heads.
        model.blocks[0].attn.heads = 5;
        let rungs = tiny_climb(&model);
        assert_eq!(rungs.len(), 1);
        assert!(rungs[0].steps.is_empty());
        let line = rungs[0].to_string();
        assert!(line.contains(" losses=none "), "{line}");
        assert!(
            line.contains("status=INVALID reason=\"panicked: "),
            "{line}"
        );
        assert!(!line.contains('\n'), "{line}");
    }

    #[test]
    fn a_shape_whose_prediction_does_not_fit_is_not_started() {
        // The load has its own floor, which the tiny model meets at 1 MiB; the
        // first shape needs 1 MiB too.
        let full = Scripted {
            free: Some(0),
            ..Scripted::healthy()
        };
        let model = tiny_model();
        let args = tiny_args("");
        let plans = ladder(&args, &model.config).unwrap();
        let rung = run_shape(&model, &plans[0], &args, &cpu_device(), &full);
        assert!(rung.steps.is_empty());
        let line = rung.to_string();
        assert!(line.contains(" free_mib=0 "), "{line}");
        assert!(line.contains("status=REFUSED reason=\""), "{line}");

        let forced = tiny_args("--ignore-prediction");
        let rung = run_shape(&model, &plans[0], &forced, &cpu_device(), &full);
        assert_eq!(rung.outcome, Outcome::Ok);
        // A host that cannot say what is free refuses nothing.
        let unknown = Scripted {
            free: None,
            ..Scripted::healthy()
        };
        let rung = run_shape(&model, &plans[0], &args, &cpu_device(), &unknown);
        assert_eq!(rung.outcome, Outcome::Ok);
    }

    #[test]
    fn a_load_that_cannot_fit_or_fails_is_in_the_summary() {
        let full = Scripted {
            free: Some(0),
            ..Scripted::healthy()
        };
        let line = tiny_probe("", &full).to_string();
        assert!(line.contains(" shapes=0/2 "), "{line}");
        assert!(line.contains("status=INVALID reason=\"the load"), "{line}");

        // Another architecture than the file's.
        let wider = H3DitConfig {
            ffn_dim: 192,
            ..H3DitConfig::tiny()
        };
        let summary = probe(&wider, &tiny_args(""), &cpu_device(), &Scripted::healthy()).unwrap();
        assert!(summary.loaded.is_none() && !summary.is_valid());
    }

    fn a_rung() -> Rung {
        let args = args("a --shape 320x320x39").unwrap();
        let config = H3DitConfig::minimax_h3_pruned();
        let plan = ladder(&args, &config).unwrap().remove(0);
        let step = |loss, ms| StepReading {
            loss,
            ms,
            adapter_sum: Some(1.0),
        };
        Rung {
            plan,
            rank: 16,
            requested_steps: 4,
            sites: 200,
            steps: vec![
                step(1.25, 9000.4),
                step(1.5, 4000.0),
                step(0.5, 6000.0),
                step(0.75, 5000.0),
            ],
            free_mib: Some(9000),
            baseline_mib: Some(15_000),
            peak_mib: Some(20_000),
            after_mib: Some(15_010),
            allocator: Some(Allocator {
                in_use_bytes: 11 << 20,
                // Not a whole MiB, so it rounds up.
                reserved_bytes: (12 << 20) + 1,
            }),
            tenants: Some(Tenants(vec![])),
            tenants_after: None,
            device_warnings: 0,
            outcome: Outcome::Ok,
        }
    }

    #[test]
    fn a_shape_is_one_line_with_every_reading_under_its_name() {
        assert_eq!(
            a_rung().to_string(),
            "H3_STEP_PROBE_SHAPE shape=320x320x39 s=1490 text=160 audio=130 video=1200 \
             sites=200 rank=16 steps=4/4 losses=1.250000,1.500000,0.500000,0.750000 \
             first_ms=9000 median_ms=5000 predicted_step_mib=2762 predicted_adapters_mib=1138 \
             free_mib=9000 baseline_mib=15000 peak_mib=20000 peak_above_base_mib=5000 \
             after_mib=15010 allocator_in_use_mib=11 allocator_reserved_mib=13 \
             device_warnings=0 tenants=none tenants_after=unavailable status=ok"
        );
        // With one step there is no later one to take a median of.
        let mut once = a_rung();
        once.steps.truncate(1);
        assert!(once.to_string().contains(" median_ms=unavailable "));
    }

    #[test]
    fn the_median_leaves_out_the_first_step() {
        let of = |ms: &[f64]| {
            let steps: Vec<_> = (ms.iter())
                .map(|&ms| StepReading {
                    loss: 1.0,
                    ms,
                    adapter_sum: Some(1.0),
                })
                .collect();
            median_later_ms(&steps)
        };
        assert_eq!(of(&[]), None);
        assert_eq!(of(&[9.0]), None);
        assert_eq!(of(&[9.0, 2.0]), Some(2.0));
        assert_eq!(of(&[9.0, 4.0, 2.0]), Some(3.0));
        assert_eq!(of(&[9.0, 7.0, 2.0, 3.0]), Some(3.0));
    }

    #[test]
    fn what_makes_a_shape_invalid() {
        let good = a_rung().steps;
        let with_loss = |loss| {
            let mut steps = good.clone();
            steps[2].loss = loss;
            steps
        };
        assert_eq!(verdict(&good, None, 0), Outcome::Ok);
        for (steps, failure, warnings, why) in [
            (
                good.clone(),
                Some("read failed\nbacktrace"),
                0,
                "read failed",
            ),
            (good.clone(), None, 2, "2 device warning"),
            (with_loss(f32::INFINITY), None, 0, "step 3"),
            // A mean of squares below zero is what lost work left behind
            // (ADR-0005).
            (with_loss(-0.1), None, 0, "step 3"),
        ] {
            let outcome = verdict(&steps, failure.map(String::from), warnings);
            let Outcome::Invalid(reason) = &outcome else {
                panic!("{why}: {outcome:?}");
            };
            assert!(reason.contains(why), "{reason}");
            assert!(!outcome.to_string().contains('\n'));
        }
    }

    #[test]
    fn the_summary_names_the_last_fit_and_the_first_failure() {
        let args = args("a --shape 320x320x39 --shape 512x512x22 --shape 512x512x39").unwrap();
        let config = H3DitConfig::minimax_h3_pruned();
        let plans = ladder(&args, &config).unwrap();
        let rung = |i: usize, outcome| Rung {
            plan: plans[i].clone(),
            outcome,
            ..a_rung()
        };
        let summary = |rungs| Summary {
            args: args.clone(),
            planned: plans.len(),
            base_mib: Some(677),
            loaded: Some(Loaded {
                used_mib: Some(15_826),
                allocator: None,
                seconds: 32.84,
            }),
            rungs,
            failure: None,
        };
        let oom = || Outcome::Invalid("out of memory".into());
        let failed = summary(vec![rung(0, Outcome::Ok), rung(1, oom())]);
        assert_eq!(
            failed.to_string(),
            "H3_STEP_PROBE_SUMMARY value=int4 audio=noise text_rows=160 rank=16 steps=3 \
             before_load_mib=677 loaded_mib=15826 loaded_allocator_in_use_mib=unavailable \
             load_s=32.8 shapes=2/3 largest_ok_s=1490 largest_ok_shape=320x320x39 \
             first_failing_s=2026 first_failing_shape=512x512x22 refused_s=none \
             refused_shape=none status=ok"
        );
        assert!(failed.is_valid(), "a ladder that found its end is a result");

        // A refusal is not a failure: nothing was run at that length.
        let refused = summary(vec![
            rung(0, Outcome::Ok),
            rung(1, Outcome::Refused("no room".into())),
        ]);
        let line = refused.to_string();
        assert!(
            line.contains(
                "first_failing_s=none first_failing_shape=none refused_s=2026 \
                 refused_shape=512x512x22 status=ok"
            ),
            "{line}"
        );

        let none = summary(vec![rung(0, oom())]);
        assert!(!none.is_valid());
        let line = none.to_string();
        assert!(line.contains("largest_ok_s=none"), "{line}");
        assert!(line.contains("status=INVALID reason=\"no shape"), "{line}");
    }
}

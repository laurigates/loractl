//! Load the real MiniMax H3 denoiser on the GPU the way a training run would,
//! and run one forward through it (#204).
//!
//! The checkpoint is the pruned int8 ConvRot file ComfyUI uses. The probe
//!
//! 1. reads its header against [`H3DitConfig::minimax_h3_pruned`]
//!    ([`H3Checkpoint::read`]) and stops there if a tensor is missing or not
//!    consumed;
//! 2. records what the card holds and who holds it;
//! 3. quantizes the denoiser on load ([`H3Dit::load_quantized`]): every Linear
//!    of the blocks and the token refiner read one at a time, dequantized,
//!    quantized on the device and dropped;
//! 4. reads the card after the load and again after returning the allocator's
//!    free pages;
//! 5. runs one forward on a synthetic text-to-video sequence of 256 rows with
//!    seeded inputs and reads both velocities back.
//!
//! ## Reading the summary
//!
//! One `H3_LOAD_PROBE_SUMMARY` line, every size in MiB. A reading the host
//! cannot give, or one a stopped run never reached, is `unavailable`.
//!
//! - `layers`, `adaln`: the depth and the AdaLN form the file's header gives.
//! - `sites`, `chunks`, `left_float`: base Linears held quantized, the row
//!   chunks they are stored as, and base Linears left in float.
//! - `params`, `quantized_params`: the model's parameters by shape arithmetic,
//!   and the values the quantized sites hold.
//! - `tensors`, `dtypes`, `convrot_layers`: what the file stores, from its
//!   header.
//! - `missing`, `unused`: tensors the model expects and the file lacks, and
//!   tensors the model does not consume.
//! - `floor_mib`: the least the load can occupy, the packed weights plus the
//!   float tensors plus the largest weight in f32, before the device's row
//!   padding, the CUDA context and unused page space.
//! - `baseline_mib`, `peak_mib`, `after_load_mib`, `after_reclaim_mib`: memory
//!   used on the whole card, other processes included. `peak_mib` covers the
//!   load and the forward and is polled every 200 ms, so a shorter spike can
//!   be missed.
//! - `allocator_in_use_mib`, `allocator_reserved_mib`: this process's own
//!   count after the reclaim, before the forward.
//! - `tenants`, `tenants_after`: the other processes on the card and what each
//!   holds, before and after. If they differ, the whole-card figures moved for
//!   a reason that is not this probe.
//! - `load_s`, `forward_s`: wall time of the load and of the forward with its
//!   read-back.
//! - `finite`, `video_mean_abs`, `audio_mean_abs`: whether every value of both
//!   velocities is finite, and their mean absolute values.
//! - `status`: `ok`, or `INVALID` when a tensor is missing or unused, the load
//!   or the forward failed, an output value is not finite, or the device
//!   logged a warning. Since cubecl 0.11 a failed allocation is logged and not
//!   raised, so an `INVALID` line is not a measurement. The exit code is
//!   non-zero then.
//!
//! It runs no backward pass and no training step, and a finite output says
//! nothing about parity with ComfyUI.
//!
//! ## Usage
//!
//! Linux and NVIDIA, built with `--features cuda`:
//!
//! ```text
//! just h3-load-probe <checkpoint> [--quant int4|int8] [--reclaim-every N]
//! ```
//!
//! `--reclaim-every` is [`H3QuantLoad::reclaim_every`]; the default of 1 is the
//! loader's. It refuses to start when the card has less free memory than
//! `floor_mib`: filling the card would fail the other processes on it too.

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Tensor, TensorData};
use loractl_core::bench::resident_vram_mib;
use loractl_core::config::Quant;
use loractl_core::h3_dit::{
    AdaLn, H3Checkpoint, H3Dit, H3DitConfig, H3Layout, H3Modality, H3QuantLoad,
};
use loractl_core::mmdit::BaseLinear;
use loractl_core::quant::{QUANT_BLOCK, quant_value};
use loractl_core::{PhaseName, TrainEvent};
use std::fmt;
use std::path::PathBuf;
use std::process::Command;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Prints and counts what the GPU stack logs at WARN and above.
struct DeviceLog;

static DEVICE_WARNINGS: AtomicU64 = AtomicU64::new(0);

impl log::Log for DeviceLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
            && ["cubecl", "cubek", "burn"]
                .iter()
                .any(|stack| metadata.target().starts_with(stack))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            DEVICE_WARNINGS.fetch_add(1, Ordering::Relaxed);
            eprintln!("  device {}: {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

#[derive(Debug, PartialEq)]
struct Args {
    checkpoint: PathBuf,
    load: H3QuantLoad,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut checkpoint = None;
    let mut quant = Quant::Int4;
    let mut reclaim_every = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quant" => {
                let val = args.next().context("--quant needs a value (int4|int8)")?;
                quant = Quant::from_str(&val).map_err(|e| anyhow!(e))?;
            }
            "--reclaim-every" => {
                let val = args.next().context("--reclaim-every needs a count")?;
                let count = val
                    .parse()
                    .with_context(|| format!("--reclaim-every expects a count, got {val:?}"))?;
                reclaim_every = Some(count);
            }
            flag if flag.starts_with("--") => {
                bail!("unknown flag {flag} (expected --quant, --reclaim-every)")
            }
            _ if checkpoint.is_some() => bail!("one checkpoint per run, got a second: {arg:?}"),
            _ => checkpoint = Some(PathBuf::from(arg)),
        }
    }
    let value = quant_value(quant).context("--quant none is a float load, not this probe")?;
    let defaults = H3QuantLoad::new(value);
    Ok(Args {
        checkpoint: checkpoint.context("arg 1: the denoiser checkpoint")?,
        load: H3QuantLoad {
            reclaim_every: reclaim_every.unwrap_or(defaults.reclaim_every),
            ..defaults
        },
    })
}

/// The shape of the synthetic text-to-video sequence.
#[derive(Debug, Clone, Copy)]
struct Sequence {
    text_rows: usize,
    /// Audio latents per stereo channel.
    audio_steps: usize,
    /// Latent frames.
    frames: usize,
    /// Latent height and width; both even.
    latent: [usize; 2],
}

impl Sequence {
    /// 48 text rows, 16 audio rows and two latent frames of a 256×384 canvas:
    /// 256 rows.
    const PROBE: Self = Self {
        text_rows: 48,
        audio_steps: 8,
        frames: 2,
        latent: [16, 24],
    };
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

    fn rows(&mut self, rows: usize, width: usize, device: &Device) -> Tensor<3> {
        let values: Vec<f32> = (0..rows * width).map(|_| self.next()).collect();
        Tensor::from_data(TensorData::new(values, [1, rows, width]), device)
    }
}

/// The packed layout of a text-to-video-and-audio sequence, in the order the
/// reference pipeline builds it: text, target audio, target video.
///
/// Text rows sit at `(i, 0, 0)` and share the video timestep. The media clock
/// starts at the text length: audio latent `a` is at time `text + a`, and
/// latent frame `k` at `text + 5/3 · (index of its first pixel frame)`. Of
/// every five latent frames the first holds one pixel frame and the others
/// four. The spatial
/// grid of an `h × w` latent frame is `32 · ((1 − r) / 2 + i · r / n)` with
/// `r = side / sqrt(h · w)` over its `n = side / patch` rows or columns. The
/// two stereo channels sit at the first and the last grid column.
fn t2va_layout(config: &H3DitConfig, sequence: &Sequence) -> H3Layout {
    let [_, patch_h, patch_w] = config.patch_size;
    let [latent_h, latent_w] = sequence.latent;
    let area = ((latent_h * latent_w) as f64).sqrt();
    let axis = |side: usize, patch: usize| -> Vec<f64> {
        let (ratio, count) = (side as f64 / area, side / patch);
        (0..count)
            .map(|i| 32.0 * ((1.0 - ratio) / 2.0 + i as f64 * ratio / count as f64))
            .collect()
    };
    let (heights, widths) = (axis(latent_h, patch_h), axis(latent_w, patch_w));
    let origin = sequence.text_rows as f64;

    // The distinct timesteps, ascending: audio, then video and text.
    let (audio_t, video_t) = (0, 1);
    let mut layout = H3Layout {
        timesteps: vec![0.4, 0.6],
        timestep_indices: Vec::new(),
        token_tags: Vec::new(),
        position_ids: Vec::new(),
        video_indices: Vec::new(),
        audio_indices: Vec::new(),
        text_indices: Vec::new(),
    };
    let mut push = |position: [f64; 3], tag: H3Modality, timestep: usize| {
        let row = layout.position_ids.len();
        match tag {
            H3Modality::Video => layout.video_indices.push(row),
            H3Modality::Text => layout.text_indices.push(row),
            H3Modality::Audio => layout.audio_indices.push(row),
        }
        layout.position_ids.push(position.map(|p| p as f32));
        layout.token_tags.push(tag);
        layout.timestep_indices.push(timestep);
    };
    for i in 0..sequence.text_rows {
        push([i as f64, 0.0, 0.0], H3Modality::Text, video_t);
    }
    for column in [widths[0], widths[widths.len() - 1]] {
        for a in 0..sequence.audio_steps {
            push([origin + a as f64, 0.0, column], H3Modality::Audio, audio_t);
        }
    }
    let mut pixel_frame = 0;
    for k in 0..sequence.frames {
        let time = origin + 5.0 / 3.0 * pixel_frame as f64;
        for &h in &heights {
            for &w in &widths {
                push([time, h, w], H3Modality::Video, video_t);
            }
        }
        pixel_frame += if k % 5 == 0 { 1 } else { 4 };
    }
    layout
}

/// What one forward returned.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Forward {
    rows: usize,
    finite: bool,
    video_mean_abs: f32,
    audio_mean_abs: f32,
    seconds: f64,
}

/// Run `model` once on the seeded sequence and read both velocities back.
fn forward(model: &H3Dit, sequence: &Sequence, device: &Device) -> Result<Forward> {
    let config = &model.config;
    let layout = t2va_layout(config, sequence);
    let mut seeded = Seeded(204);
    let video = seeded.rows(layout.video_indices.len(), config.video_patch_dim(), device);
    let audio = seeded.rows(layout.audio_indices.len(), config.audio_in_channels, device);
    let text = seeded.rows(layout.text_indices.len(), config.text_dim, device);

    let start = Instant::now();
    let (video, audio) = model.forward(video, audio, text, &layout);
    let read = |name: &str, velocity: Tensor<3>| -> Result<Vec<f32>> {
        let data = velocity
            .try_into_data()
            .map_err(|e| anyhow!("reading the {name} velocity: {e:?}"))?;
        (data.convert::<f32>().try_into_vec::<f32>())
            .map_err(|e| anyhow!("reading the {name} velocity: {e:?}"))
    };
    let (video, audio) = (read("video", video)?, read("audio", audio)?);
    let seconds = start.elapsed().as_secs_f64();

    let mean_abs =
        |values: &[f32]| values.iter().map(|v| v.abs()).sum::<f32>() / values.len() as f32;
    Ok(Forward {
        rows: layout.seq_len(),
        finite: video.iter().chain(&audio).all(|v| v.is_finite()),
        video_mean_abs: mean_abs(&video),
        audio_mean_abs: mean_abs(&audio),
        seconds,
    })
}

/// The base Linears of `config`, as `(values, widest)`: every weight the
/// loader quantizes, and the largest of them.
fn base_linear_values(config: &H3DitConfig) -> (u64, u64) {
    const SITES: [&str; 4] = [
        ".attn.qkv_proj.weight",
        ".attn.out_proj.weight",
        ".mlp.fc1.weight",
        ".mlp.fc2.weight",
    ];
    let mut total = 0;
    let mut widest = 0;
    for (key, shape) in config.native_tensors() {
        let aligned = shape.last().is_some_and(|d_in| d_in % QUANT_BLOCK == 0);
        if aligned && SITES.iter().any(|site| key.ends_with(site)) {
            let values = shape.iter().map(|&d| d as u64).product::<u64>();
            total += values;
            widest = widest.max(values);
        }
    }
    (total, widest)
}

/// The least memory a quantized load of `config` occupies, in bytes: the
/// packed base Linears (the values, and one f32 scale per [`QUANT_BLOCK`] of
/// them), every other tensor in f32, and the widest Linear in f32 while it is
/// being quantized.
fn floor_bytes(config: &H3DitConfig, value: QuantValue) -> u64 {
    let (quantized, widest) = base_linear_values(config);
    let packed = quantized * value.size_bits() as u64 / 8 + quantized / QUANT_BLOCK as u64 * 4;
    let float = (config.param_count() - quantized) * 4;
    packed + float + widest * 4
}

/// Another process's memory on the card.
#[derive(Debug, Clone, PartialEq)]
struct Tenant {
    name: String,
    /// As `nvidia-smi` prints it: a number of MiB, or a note such as `[N/A]`.
    mib: String,
}

/// `name:mib|name:mib`, without spaces so that the summary splits on them.
#[derive(Debug, Clone, PartialEq)]
struct Tenants(Vec<Tenant>);

impl fmt::Display for Tenants {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("none");
        }
        let each: Vec<_> = (self.0.iter())
            .map(|t| format!("{}:{}", t.name, t.mib))
            .collect();
        f.write_str(&each.join("|").replace(char::is_whitespace, "_"))
    }
}

/// Parse `pid, process_name, used_gpu_memory` rows, leaving out `own_pid`.
fn parse_tenants(rows: &str, own_pid: u32) -> Vec<Tenant> {
    rows.lines()
        .filter_map(|row| {
            let (pid, rest) = row.split_once(',')?;
            let (path, mib) = rest.rsplit_once(',')?;
            (pid.trim() != own_pid.to_string()).then(|| Tenant {
                name: path.trim().rsplit('/').next().unwrap_or(path).to_string(),
                mib: mib.trim().to_string(),
            })
        })
        .collect()
}

fn nvidia_smi(query: &str) -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits", "--id=0"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `None` when `nvidia-smi` cannot answer.
fn tenants() -> Option<Tenants> {
    nvidia_smi("--query-compute-apps=pid,process_name,used_gpu_memory")
        .map(|rows| Tenants(parse_tenants(&rows, std::process::id())))
}

fn free_vram_mib() -> Option<u64> {
    nvidia_smi("--query-gpu=memory.free")?.trim().parse().ok()
}

/// Polls the card's used memory into a running maximum.
struct PeakWatch {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

impl PeakWatch {
    fn start() -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (peak, stop) = (Arc::clone(&peak), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Some(now) = resident_vram_mib() else {
                        return;
                    };
                    peak.fetch_max(now, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(200));
                }
            })
        };
        Self { peak, stop, thread }
    }

    fn finish(self) -> Option<u64> {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.join().ok()?;
        Some(self.peak.load(Ordering::Relaxed)).filter(|&mib| mib > 0)
    }
}

/// Bytes in whole MiB, rounded up.
fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// What a finished load holds and what the card read around it.
#[derive(Debug, Clone, PartialEq)]
struct Loaded {
    sites: usize,
    chunks: usize,
    left_float: usize,
    quantized_params: u64,
    after_load_mib: Option<u64>,
    after_reclaim_mib: Option<u64>,
    allocator_in_use_bytes: Option<u64>,
    allocator_reserved_bytes: Option<u64>,
    seconds: f64,
}

/// One run's readings.
#[derive(Debug, Clone, PartialEq)]
struct Report {
    load: H3QuantLoad,
    checkpoint: H3Checkpoint,
    floor_bytes: u64,
    baseline_mib: Option<u64>,
    peak_mib: Option<u64>,
    tenants: Option<Tenants>,
    tenants_after: Option<Tenants>,
    /// `None` when the load did not finish.
    loaded: Option<Loaded>,
    /// `None` when the forward did not finish.
    forward: Option<Forward>,
    /// Why the run stopped early.
    failure: Option<String>,
    device_warnings: u64,
}

impl Report {
    fn is_valid(&self) -> bool {
        self.checkpoint.mismatches.is_empty()
            && self.failure.is_none()
            && self.loaded.is_some()
            && self.forward.is_some_and(|forward| forward.finite)
            && self.device_warnings == 0
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn show(reading: Option<impl fmt::Display>) -> String {
            reading.map_or("unavailable".into(), |r| r.to_string())
        }
        let checkpoint = &self.checkpoint;
        let adaln = match checkpoint.config.adaln {
            AdaLn::Full => "full".to_string(),
            AdaLn::Pruned { grid, rank } => format!("pruned:{grid}x{rank}"),
        };
        let dtypes: Vec<_> = (checkpoint.dtypes.iter())
            .map(|(dtype, count)| format!("{dtype}:{count}"))
            .collect();
        let loaded = self.loaded.as_ref();
        let forward = self.forward.as_ref();
        write!(
            f,
            "H3_LOAD_PROBE_SUMMARY value=int{} reclaim_every={} layers={} adaln={adaln} sites={} \
             chunks={} left_float={} params={} quantized_params={} tensors={} dtypes={} \
             convrot_layers={} missing={} unused={} floor_mib={} baseline_mib={} peak_mib={} \
             after_load_mib={} after_reclaim_mib={} allocator_in_use_mib={} \
             allocator_reserved_mib={} tenants={} tenants_after={} load_s={} forward_rows={} \
             forward_s={} finite={} video_mean_abs={} audio_mean_abs={} device_warnings={} \
             status={}",
            self.load.value.size_bits(),
            self.load.reclaim_every,
            checkpoint.config.num_layers,
            show(loaded.map(|l| l.sites)),
            show(loaded.map(|l| l.chunks)),
            show(loaded.map(|l| l.left_float)),
            checkpoint.config.param_count(),
            show(loaded.map(|l| l.quantized_params)),
            checkpoint.tensors,
            dtypes.join(","),
            checkpoint.convrot_layers,
            checkpoint.missing.len(),
            checkpoint.unused.len(),
            mib(self.floor_bytes),
            show(self.baseline_mib),
            show(self.peak_mib),
            show(loaded.and_then(|l| l.after_load_mib)),
            show(loaded.and_then(|l| l.after_reclaim_mib)),
            show(loaded.and_then(|l| l.allocator_in_use_bytes).map(mib)),
            show(loaded.and_then(|l| l.allocator_reserved_bytes).map(mib)),
            show(self.tenants.as_ref()),
            show(self.tenants_after.as_ref()),
            show(loaded.map(|l| format!("{:.1}", l.seconds))),
            show(forward.map(|f| f.rows)),
            show(forward.map(|f| format!("{:.2}", f.seconds))),
            show(forward.map(|f| f.finite)),
            show(forward.map(|f| format!("{:.6e}", f.video_mean_abs))),
            show(forward.map(|f| format!("{:.6e}", f.audio_mean_abs))),
            self.device_warnings,
            if self.is_valid() { "ok" } else { "INVALID" },
        )
    }
}

/// Wait for the queued work, then return the allocator's free pages.
fn reclaim(device: &Device) -> Result<()> {
    let sync = || device.sync().map_err(|e| anyhow!("sync: {e:?}"));
    sync()?;
    device.memory_cleanup();
    sync()
}

/// Quantize the checkpoint on load and read the card around it.
fn load(
    checkpoint: &H3Checkpoint,
    options: &H3QuantLoad,
    device: &Device,
) -> Result<(H3Dit, Loaded)> {
    let start = Instant::now();
    let mut model = H3Dit::load_quantized(
        checkpoint.config.clone(),
        &checkpoint.path,
        options,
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
    device.sync().map_err(|e| anyhow!("sync: {e:?}"))?;
    let seconds = start.elapsed().as_secs_f64();
    let after_load_mib = resident_vram_mib();
    reclaim(device)?;
    let after_reclaim_mib = resident_vram_mib();
    let allocator = device.memory_pool_usage();

    let mut loaded = Loaded {
        sites: 0,
        chunks: 0,
        left_float: 0,
        quantized_params: 0,
        after_load_mib,
        after_reclaim_mib,
        allocator_in_use_bytes: allocator.as_ref().map(|a| a.bytes_in_use),
        allocator_reserved_bytes: allocator.as_ref().map(|a| a.bytes_reserved),
        seconds,
    };
    for (_, base) in model.all_base_linears_mut() {
        match base {
            BaseLinear::Quant(quant) => {
                loaded.sites += 1;
                loaded.chunks += quant.weight.len();
                loaded.quantized_params += (quant.weight.iter())
                    .map(|chunk| chunk.val().shape().num_elements() as u64)
                    .sum::<u64>();
            }
            BaseLinear::Plain(_) => loaded.left_float += 1,
        }
    }
    Ok((model, loaded))
}

/// The whole probe on `device`: the header, the load, the forward. Only a
/// header that cannot be read at all is an error; everything later is in the
/// report.
fn probe(
    requested: &H3DitConfig,
    args: &Args,
    sequence: &Sequence,
    device: &Device,
) -> Result<Report> {
    let checkpoint = H3Checkpoint::read(requested, &args.checkpoint)?;
    let mut report = Report {
        load: args.load,
        floor_bytes: floor_bytes(&checkpoint.config, args.load.value),
        checkpoint,
        baseline_mib: resident_vram_mib(),
        peak_mib: None,
        tenants: tenants(),
        tenants_after: None,
        loaded: None,
        forward: None,
        failure: None,
        device_warnings: 0,
    };
    if let Err(mismatch) = report.checkpoint.check() {
        report.failure = Some(format!("{mismatch:#}"));
        return Ok(report);
    }
    if let Some(free) = free_vram_mib() {
        let floor = mib(report.floor_bytes);
        if free < floor {
            report.failure = Some(format!(
                "the load needs at least {floor} MiB and the card has {free} MiB free"
            ));
            return Ok(report);
        }
    }

    let watch = PeakWatch::start();
    let outcome = load(&report.checkpoint, &args.load, device).and_then(|(model, loaded)| {
        report.loaded = Some(loaded);
        forward(&model, sequence, device)
    });
    match outcome {
        Ok(forward) => report.forward = Some(forward),
        Err(err) => report.failure = Some(format!("{err:#}")),
    }
    report.peak_mib = watch.finish();
    report.tenants_after = tenants();
    report.device_warnings = DEVICE_WARNINGS.load(Ordering::Relaxed);
    Ok(report)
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
    log::set_logger(&DeviceLog).expect("no other logger in this binary");
    log::set_max_level(log::LevelFilter::Warn);

    let args = parse_args(std::env::args().skip(1))?;
    let device = gpu()?;
    println!(
        "{}: int{}, reclaiming every {} Linear(s); other processes: {}",
        args.checkpoint.display(),
        args.load.value.size_bits(),
        args.load.reclaim_every,
        tenants().map_or("unavailable".into(), |t| t.to_string())
    );

    let requested = H3DitConfig::minimax_h3_pruned();
    let report = probe(&requested, &args, &Sequence::PROBE, &device)?;
    for mismatch in &report.checkpoint.mismatches {
        println!("  mismatch: {mismatch}");
    }
    if let Some(failure) = &report.failure {
        println!("  stopped: {failure}");
    }
    println!("{report}");
    ensure!(
        report.is_valid(),
        "the run is not a measurement: {} header mismatch(es), {} device warning(s), {}",
        report.checkpoint.mismatches.len(),
        report.device_warnings,
        report.failure.as_deref().unwrap_or("no early stop")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use loractl_core::cpu_device;

    const CONVROT: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tiny-h3-dit-convrot/model.safetensors"
    );
    const FULL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tiny-h3-dit/model.safetensors"
    );

    /// A sequence the tiny model runs quickly: 5 text rows, 6 audio rows and
    /// two latent frames of 2×3 patches.
    const SMALL: Sequence = Sequence {
        text_rows: 5,
        audio_steps: 3,
        frames: 2,
        latent: [4, 6],
    };

    fn args(line: &str) -> Result<Args> {
        parse_args(line.split_whitespace().map(String::from))
    }

    fn tiny_args(value: QuantValue) -> Args {
        Args {
            checkpoint: CONVROT.into(),
            load: H3QuantLoad::new(value),
        }
    }

    fn tiny_report(value: QuantValue) -> Report {
        probe(
            &H3DitConfig::tiny(),
            &tiny_args(value),
            &SMALL,
            &cpu_device(),
        )
        .unwrap()
    }

    #[test]
    fn arguments() {
        let defaults = Args {
            checkpoint: "a.safetensors".into(),
            load: H3QuantLoad::new(QuantValue::Q4S),
        };
        assert_eq!(defaults.load.reclaim_every, 1);
        assert_eq!(args("a.safetensors").unwrap(), defaults);
        let all = Args {
            checkpoint: "b.safetensors".into(),
            load: H3QuantLoad {
                reclaim_every: 0,
                ..H3QuantLoad::new(QuantValue::Q8S)
            },
        };
        assert_eq!(
            args("--quant int8 b.safetensors --reclaim-every 0").unwrap(),
            all
        );
        for bad in [
            "",
            "a b",
            "a --quant none",
            "a --quant",
            "a --reclaim-every -1",
            "a --reclaim 1",
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    /// The probe's sequence against the rules it is built by.
    #[test]
    fn the_layout_is_text_then_audio_then_video() {
        let config = H3DitConfig::minimax_h3_pruned();
        let layout = t2va_layout(&config, &Sequence::PROBE);
        assert_eq!(layout.seq_len(), 256);
        assert_eq!(layout.text_indices, (0..48).collect::<Vec<_>>());
        assert_eq!(layout.audio_indices, (48..64).collect::<Vec<_>>());
        assert_eq!(layout.video_indices, (64..256).collect::<Vec<_>>());
        assert_eq!(layout.timesteps, [0.4, 0.6]);
        let count = |tag| layout.token_tags.iter().filter(|t| **t == tag).count();
        assert_eq!(
            [H3Modality::Text, H3Modality::Audio, H3Modality::Video].map(count),
            [48, 16, 192]
        );
        // Audio rows read the first timestep, every other row the second.
        for (row, &timestep) in layout.timestep_indices.iter().enumerate() {
            assert_eq!(timestep, usize::from(!(48..64).contains(&row)), "row {row}");
        }

        let position = |row: usize| layout.position_ids[row];
        assert_eq!(position(47), [47.0, 0.0, 0.0]);
        // 16 × 24 latents: the grid is centred on 16, 8 rows by 12 columns.
        let side = (16.0f64 * 24.0).sqrt();
        let first_h = (32.0 * (1.0 - 16.0 / side) / 2.0) as f32;
        let first_w = (32.0 * (1.0 - 24.0 / side) / 2.0) as f32;
        let last_h = (32.0 * ((1.0 - 16.0 / side) / 2.0 + 7.0 * (16.0 / side) / 8.0)) as f32;
        let last_w = (32.0 * ((1.0 - 24.0 / side) / 2.0 + 11.0 * (24.0 / side) / 12.0)) as f32;
        assert_eq!(position(48), [48.0, 0.0, first_w], "left channel");
        assert_eq!(position(56), [48.0, 0.0, last_w], "right channel");
        assert_eq!(position(63), [55.0, 0.0, last_w]);
        assert_eq!(position(64), [48.0, first_h, first_w], "frame 0");
        assert_eq!(position(64 + 11), [48.0, first_h, last_w]);
        // The second latent frame starts one pixel frame later: 5/3 units.
        let second = (48.0f64 + 5.0 / 3.0) as f32;
        assert_eq!(position(64 + 96), [second, first_h, first_w], "frame 1");
        assert_eq!(position(255), [second, last_h, last_w]);

        // A third latent frame is four pixel frames after the second.
        let longer = Sequence {
            frames: 3,
            ..Sequence::PROBE
        };
        let third = t2va_layout(&config, &longer).position_ids[64 + 192][0];
        assert_eq!(third, (48.0f64 + 5.0 / 3.0 * 5.0) as f32);
    }

    #[test]
    fn the_seeded_inputs_are_the_same_on_every_run() {
        let draw = || -> Vec<f32> {
            let mut seeded = Seeded(204);
            (0..4096).map(|_| seeded.next()).collect()
        };
        let values = draw();
        assert_eq!(values, draw());
        assert!(values.iter().all(|v| (-1.0..1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!(values.iter().any(|v| *v < -0.9) && values.iter().any(|v| *v > 0.9));
    }

    /// The real pruned model: 52 blocks of four Linears, and what the rest of
    /// the checkpoint on the GPU host holds (its header, 2027-01-01, without
    /// the two refiner blocks and `rope.inv_freq`).
    #[test]
    fn the_floor_of_the_real_model() {
        let config = H3DitConfig::minimax_h3_pruned();
        let block: u64 = 21504 * 5376 + 5376 * 7168 + 28672 * 5376 + 5376 * 14336;
        let (quantized, widest) = base_linear_values(&config);
        assert_eq!(quantized, 52 * block);
        assert_eq!(widest, 28672 * 5376);
        let float = 843_854_744 - 16 - 2 * block;
        assert_eq!(config.param_count() - quantized, float);
        assert_eq!(config.param_count(), 20_111_438_728);

        let int4 = floor_bytes(&config, QuantValue::Q4S);
        assert_eq!(int4, quantized / 2 + quantized / 8 + float * 4 + widest * 4);
        assert_eq!(mib(int4), 12_811);
        assert_eq!(mib(floor_bytes(&config, QuantValue::Q8S)), 22_366);
    }

    #[test]
    fn a_run_loads_the_fixture_and_reads_back_a_finite_forward() {
        for value in [QuantValue::Q4S, QuantValue::Q8S] {
            let report = tiny_report(value);
            assert!(report.is_valid(), "{report}");
            assert_eq!(report.checkpoint.config, H3DitConfig::tiny_pruned());
            let loaded = report.loaded.as_ref().unwrap();
            assert_eq!((loaded.sites, loaded.left_float), (12, 0));
            assert_eq!(loaded.chunks, 12);
            let (quantized, _) = base_linear_values(&report.checkpoint.config);
            assert_eq!(loaded.quantized_params, quantized);
            let forward = report.forward.unwrap();
            assert_eq!(forward.rows, 5 + 6 + 12);
            assert!(forward.finite);
            assert!(forward.video_mean_abs > 0.0 && forward.audio_mean_abs > 0.0);
            let line = report.to_string();
            assert!(line.ends_with("status=ok"), "{line}");
            assert!(!line.contains('\n'));
        }
        // The forward is a function of the seed, and of the weights.
        let int4 = tiny_report(QuantValue::Q4S).forward.unwrap();
        let again = tiny_report(QuantValue::Q4S).forward.unwrap();
        let int8 = tiny_report(QuantValue::Q8S).forward.unwrap();
        assert_eq!(int4.video_mean_abs, again.video_mean_abs);
        assert_ne!(int4.video_mean_abs, int8.video_mean_abs);
    }

    #[test]
    fn the_summary_is_one_line_with_every_reading_under_its_name() {
        let tenant = |name: &str| {
            Some(Tenants(vec![Tenant {
                name: name.into(),
                mib: "7".into(),
            }]))
        };
        let report = Report {
            baseline_mib: Some(7),
            peak_mib: Some(8),
            tenants: tenant("before"),
            tenants_after: tenant("after"),
            loaded: Some(Loaded {
                sites: 12,
                chunks: 13,
                left_float: 1,
                quantized_params: 14,
                after_load_mib: Some(9),
                after_reclaim_mib: None,
                allocator_in_use_bytes: Some(11 << 20),
                // Not a whole MiB, so it rounds up.
                allocator_reserved_bytes: Some((11 << 20) + 1),
                seconds: 15.04,
            }),
            forward: Some(Forward {
                rows: 16,
                finite: true,
                video_mean_abs: 0.25,
                audio_mean_abs: 1.5,
                seconds: 0.017,
            }),
            ..tiny_report(QuantValue::Q4S)
        };
        assert_eq!(
            report.to_string(),
            "H3_LOAD_PROBE_SUMMARY value=int4 reclaim_every=1 layers=2 adaln=pruned:33x4 sites=12 \
             chunks=13 left_float=1 params=93018 quantized_params=14 tensors=60 \
             dtypes=BF16:20,F16:6,F32:18,I8:8,U8:8 convrot_layers=8 missing=0 unused=0 \
             floor_mib=1 baseline_mib=7 peak_mib=8 after_load_mib=9 after_reclaim_mib=unavailable \
             allocator_in_use_mib=11 allocator_reserved_mib=12 tenants=before:7 \
             tenants_after=after:7 load_s=15.0 forward_rows=16 forward_s=0.02 finite=true \
             video_mean_abs=2.500000e-1 audio_mean_abs=1.500000e0 device_warnings=0 status=ok"
        );
    }

    #[test]
    fn a_warning_a_non_finite_value_or_an_early_stop_invalidates_the_run() {
        let valid = tiny_report(QuantValue::Q4S);
        let not_finite = Forward {
            finite: false,
            ..valid.forward.unwrap()
        };
        let broken = [
            Report {
                device_warnings: 1,
                ..valid.clone()
            },
            Report {
                forward: Some(not_finite),
                ..valid.clone()
            },
            Report {
                forward: None,
                ..valid.clone()
            },
            Report {
                failure: Some("the load failed".into()),
                ..valid.clone()
            },
        ];
        for report in broken {
            assert!(!report.is_valid());
            assert!(report.to_string().ends_with("status=INVALID"));
        }
    }

    /// A file that is not the requested model is reported, not loaded.
    #[test]
    fn a_missing_or_unused_tensor_stops_the_run_before_the_load() {
        // The full-form fixture against a request for another FFN width.
        let wider = H3DitConfig {
            ffn_dim: 192,
            ..H3DitConfig::tiny()
        };
        let args = Args {
            checkpoint: FULL.into(),
            ..tiny_args(QuantValue::Q4S)
        };
        let report = probe(&wider, &args, &SMALL, &cpu_device()).unwrap();
        assert_eq!(report.checkpoint.mismatches.len(), 6);
        assert!(report.loaded.is_none() && report.forward.is_none());
        let failure = report.failure.as_deref().unwrap();
        assert!(
            failure.contains("token_refiner.blocks.0.mlp.fc1.weight"),
            "{failure}"
        );
        let line = report.to_string();
        assert!(line.contains(" sites=unavailable "), "{line}");
        assert!(line.ends_with("status=INVALID"), "{line}");

        // A file with a tensor taken out and one put in.
        let dir = std::env::temp_dir().join(format!("loractl-h3-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("edited.safetensors");
        let bytes = std::fs::read(CONVROT).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut views: Vec<_> = (st.iter())
            .filter(|(name, _)| *name != "final_layer.norm.weight")
            .collect();
        let extra = st.tensor("final_layer.norm.weight").unwrap();
        views.push(("final_layer.norm.gain", extra));
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let args = Args {
            checkpoint: path,
            ..tiny_args(QuantValue::Q4S)
        };
        let report = probe(&H3DitConfig::tiny(), &args, &SMALL, &cpu_device()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let line = report.to_string();
        assert!(line.contains(" missing=1 unused=1 "), "{line}");
        assert!(line.ends_with("status=INVALID"), "{line}");

        // A path with no file is an error, before anything else.
        let args = Args {
            checkpoint: "/nonexistent/h3.safetensors".into(),
            ..tiny_args(QuantValue::Q4S)
        };
        let err = probe(&H3DitConfig::tiny(), &args, &SMALL, &cpu_device()).unwrap_err();
        assert!(format!("{err:#}").contains("/nonexistent/h3.safetensors"));
    }

    /// Rows as the GPU host printed them on 2027-01-01, plus this process.
    #[test]
    fn tenants_are_named_without_this_process() {
        let rows = "404185, /app/build/bin/whisper-server, 3934\n\
                    1784777, /mnt/comfy ui/.venv/bin/python, 18562\n\
                    42, /tmp/h3_load_probe, 500\n\
                    7, [Not Found], [N/A]\n";
        let tenants = Tenants(parse_tenants(rows, 42));
        assert_eq!(
            tenants.to_string(),
            "whisper-server:3934|python:18562|[Not_Found]:[N/A]"
        );
        assert_eq!(Tenants(parse_tenants("", 42)).to_string(), "none");
    }

    #[test]
    fn only_warnings_of_the_gpu_stack_count() {
        use log::{Level, Log, Metadata};
        let counts = |target, level| {
            DeviceLog.enabled(&Metadata::builder().target(target).level(level).build())
        };
        assert!(counts("cubecl_runtime::logging::server", Level::Warn));
        assert!(counts("burn_cubecl", Level::Error));
        assert!(!counts("cubecl_runtime", Level::Info));
        assert!(!counts("tokenizers", Level::Warn));
    }
}

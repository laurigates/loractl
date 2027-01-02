//! The MiniMax H3 video VAE encoder on its real weights (#204): does the file
//! load, and what does one encode cost on the CPU and on the GPU?
//!
//! It loads `minimax_h3_video_vae_fp16.safetensors` through [`H3Vae::load`], the
//! loader a training run would use, encodes synthetic clips in f32, and prints
//! the time and memory of each. The CPU is where the dataset encode runs today;
//! ADR-0015 leaves open whether this encoder can stay there. One process measures
//! one backend, and the lines of the two have the same fields, so the arms are
//! compared by reading them side by side.
//!
//! ## What it does not show
//!
//! - **That the latents are right.** No reference output of the real weights is
//!   compared; that needs a ComfyUI run on the same file. `mean`, `std` and
//!   `abs_max` of the same case should agree between the two backends, and that
//!   is all they say. `tests/h3_vae_parity.rs` has the parity on tiny weights.
//! - **The latents of real footage.** The clips are a moving gradient under noise.
//!   The time does not depend on the pixels; the statistics do.
//! - **Decoding, caching or normalizing** a dataset: only the encode is timed,
//!   from the input on the device to the latent in host memory.
//!
//! ## Output
//!
//! - `H3_VAE_LOAD`: the tensors of the file by what became of them, where the
//!   latent statistics came from (`file` or `config`), and the load time.
//!   `unexpected` tensors belong to no known part of this VAE.
//! - `H3_VAE_CASE`, one per case and pass: shapes, `encoder_passes` (clips times
//!   256 px tiles, which is what the time scales with above one tile), whether
//!   every value is finite, statistics of the posterior mean, `wall_ms`, and the
//!   peak memory during the encode.
//! - `H3_VAE_PROBE_SUMMARY`: the totals and `status`. It is `INVALID`, with a
//!   non-zero exit, when the file did not load, a tensor was unexpected, an
//!   output had the wrong shape, a non-finite value or only one value, or the
//!   device logged a warning: since cubecl 0.11 a failed allocation is logged and
//!   not raised. A `problem:` line names each cause. A log without a summary line
//!   is a run that was killed.
//!
//! `peak_anon_mib` is the memory the process allocated, `peak_rss_mib` adds the
//! file pages it touched, and `peak_vram_mib` is the whole card, other processes
//! included, to be read against the summary's `baseline_vram_mib`.
//!
//! On cuda the first pass of a shape also compiles its kernels. `--repeats 2`
//! shows the encode without that.
//!
//! ## Usage
//!
//! ```text
//! just h3-vae-probe <vae.safetensors> [--backend ndarray|cuda]
//!     [--clip WxHxF]... [--repeats N]
//! ```
//!
//! `--clip` is repeatable and replaces the default cases, a 256x256 still and a
//! 256x256 clip of 22 frames. Frame counts of `17n + 5` encode every frame.

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use loractl_core::compute::resolve_device;
use loractl_core::config::{BackendKind, ComputeConfig};
use loractl_core::h3_vae::{H3Vae, H3VaeConfig, H3VaeTiling, imagenet_normalize, split_tiles};
use regex::Regex;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[path = "common/h3_probe.rs"]
mod h3_probe;
use h3_probe::{MemoryWatch, Stats, dims, or_unavailable, sample, tensor_dtypes};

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

/// The size of one synthetic input. One frame is a still.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Clip {
    width: usize,
    height: usize,
    frames: usize,
}

impl fmt::Display for Clip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}x{}", self.width, self.height, self.frames)
    }
}

impl FromStr for Clip {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        let sides: Option<Vec<usize>> = raw.split('x').map(|side| side.parse().ok()).collect();
        match sides.as_deref() {
            Some(&[width, height, frames]) if frames > 0 => Ok(Self {
                width,
                height,
                frames,
            }),
            _ => bail!("a clip is WxHxF with at least one frame, got {raw:?}"),
        }
    }
}

impl Clip {
    /// `[batch, channels, frames, height, width]`.
    fn input_shape(self) -> [usize; 5] {
        [1, 3, self.frames, self.height, self.width]
    }

    fn latent_shape(self, config: &H3VaeConfig) -> [usize; 5] {
        let ratio = config.spatial_compression();
        [
            1,
            config.latent_channels,
            config.latent_frames(self.frames),
            self.height / ratio,
            self.width / ratio,
        ]
    }

    /// The encoder asserts on a side it cannot encode; refuse it before the load.
    fn check(self, config: &H3VaeConfig) -> Result<()> {
        let ratio = config.spatial_compression();
        for side in [self.width, self.height] {
            ensure!(
                side % ratio == 0 && side >= 2 * ratio,
                "--clip {self}: {side} px is not a multiple of {ratio} of at least {}",
                2 * ratio
            );
        }
        Ok(())
    }

    /// Runs of the encoder one encode takes: clips times tiles.
    fn encoder_passes(self, config: &H3VaeConfig, tiling: Option<H3VaeTiling>) -> usize {
        let tiles = tiling.map_or(1, |t| {
            let ratio = config.spatial_compression();
            let rows = split_tiles(self.height, t.tile_height, t.min_overlap_height, ratio);
            let columns = split_tiles(self.width, t.tile_width, t.min_overlap_width, ratio);
            rows.starts.len() * columns.starts.len()
        });
        tiles * self.frames.div_ceil(config.clip_length)
    }

    /// The encoder's input on `device`.
    fn input(self, device: &Device) -> Tensor<5> {
        let pixels = TensorData::new(self.pixels(), self.input_shape());
        imagenet_normalize(Tensor::from_data(pixels, device))
    }

    /// RGB in `[0, 1]`: a diagonal gradient that moves with the frame, under
    /// noise. The same values on every host and backend.
    fn pixels(self) -> Vec<f32> {
        let span = (self.width + self.height) as f32;
        let mut state = SEED;
        let mut values = Vec::with_capacity(self.input_shape().iter().product());
        for channel in 0..3 {
            for frame in 0..self.frames {
                for y in 0..self.height {
                    for x in 0..self.width {
                        let ramp = ((x + y + 4 * frame) as f32 / span + channel as f32 / 3.0) % 1.0;
                        values.push(0.8 * ramp + 0.2 * noise(&mut state));
                    }
                }
            }
        }
        values
    }
}

const SEED: u64 = 204;

/// The next SplitMix64 output as a value in `[0, 1)`.
fn noise(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

#[derive(Debug, PartialEq)]
struct Args {
    vae: PathBuf,
    backend: BackendKind,
    clips: Vec<Clip>,
    repeats: usize,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut vae = None;
    let mut backend = BackendKind::Ndarray;
    let mut clips = Vec::new();
    let mut repeats = 1;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--backend" => {
                backend = match BackendKind::from_str(&value()?).map_err(|e| anyhow!(e))? {
                    kind @ (BackendKind::Ndarray | BackendKind::Cuda) => kind,
                    other => bail!("--backend is ndarray or cuda, got {other:?}"),
                }
            }
            "--clip" => clips.push(value()?.parse()?),
            "--repeats" => {
                let raw = value()?;
                repeats = raw.parse().ok().filter(|&n| n > 0).with_context(|| {
                    format!("--repeats expects a count of at least 1, got {raw:?}")
                })?;
            }
            flag if flag.starts_with("--") => {
                bail!("unknown flag {flag} (expected --backend, --clip, --repeats)")
            }
            _ if vae.is_some() => bail!("one VAE file per run, got a second one: {arg:?}"),
            _ => vae = Some(PathBuf::from(arg)),
        }
    }
    if clips.is_empty() {
        clips = vec!["256x256x1".parse()?, "256x256x22".parse()?];
    }
    Ok(Args {
        vae: vae.context("arg 1: the video VAE's .safetensors file")?,
        backend,
        clips,
        repeats,
    })
}

/// The tensors of a file by what [`H3Vae::load`] does with them.
#[derive(Debug, Default, PartialEq)]
struct Census {
    encoder: usize,
    decoder: usize,
    statistics: usize,
    unexpected: Vec<String>,
}

impl Census {
    fn of<'a>(names: impl IntoIterator<Item = &'a String>) -> Self {
        let encoder = Regex::new(H3Vae::load_filter()).expect("a valid load filter");
        let mut census = Self::default();
        for name in names {
            if encoder.is_match(name) {
                census.encoder += 1;
            } else if name.starts_with("decoder.") || name.starts_with("post_quant_conv.") {
                census.decoder += 1;
            } else if name == "latents_mean" || name == "latents_std" {
                census.statistics += 1;
            } else {
                census.unexpected.push(name.clone());
            }
        }
        census
    }

    /// The loader takes both statistics from the file or neither.
    fn statistics_source(&self) -> &'static str {
        if self.statistics == 2 {
            "file"
        } else {
            "config"
        }
    }
}

/// One encode.
struct CaseLine<'a> {
    backend: BackendKind,
    clip: Clip,
    pass: usize,
    repeats: usize,
    latent: &'a [usize],
    encoder_passes: usize,
    stats: Stats,
    wall_ms: f64,
    memory: h3_probe::Memory,
}

impl fmt::Display for CaseLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "H3_VAE_CASE backend={} clip={} pass={}/{} input={} latent={} encoder_passes={} \
             finite={} mean={:.6} std={:.6} abs_max={:.6} wall_ms={:.1} {} peak_vram_mib={}",
            label(self.backend),
            self.clip,
            self.pass,
            self.repeats,
            dims(&self.clip.input_shape()),
            dims(self.latent),
            self.encoder_passes,
            self.stats.finite,
            self.stats.mean,
            self.stats.std,
            self.stats.abs_max,
            self.wall_ms,
            self.memory,
            or_unavailable(self.memory.vram),
        )
    }
}

fn label(backend: BackendKind) -> String {
    format!("{backend:?}").to_lowercase()
}

/// The whole run.
struct Report {
    backend: BackendKind,
    encodes: usize,
    encodes_done: usize,
    load_ms: Option<f64>,
    encode_ms: f64,
    baseline_vram_mib: Option<u64>,
    memory: h3_probe::Memory,
    device_warnings: u64,
    problems: Vec<String>,
}

impl Report {
    fn is_valid(&self) -> bool {
        self.problems.is_empty() && self.device_warnings == 0 && self.encodes_done == self.encodes
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "H3_VAE_PROBE_SUMMARY backend={} encodes={}/{} load_ms={} encode_ms={:.1} {} \
             peak_vram_mib={} baseline_vram_mib={} device_warnings={} problems={} status={}",
            label(self.backend),
            self.encodes_done,
            self.encodes,
            (self.load_ms).map_or("unavailable".into(), |ms| format!("{ms:.1}")),
            self.encode_ms,
            self.memory,
            or_unavailable(self.memory.vram),
            or_unavailable(self.baseline_vram_mib),
            self.device_warnings,
            self.problems.len(),
            if self.is_valid() { "ok" } else { "INVALID" },
        )
    }
}

/// Run the probe over a VAE of `config`, sending every line but the summary to
/// `emit`. A failure ends the run and is one of the report's problems; so is a
/// panic, which is how a GPU backend reports some failures.
fn run(args: &Args, config: &H3VaeConfig, emit: &mut dyn FnMut(String)) -> Report {
    let on_gpu = args.backend != BackendKind::Ndarray;
    let watch = MemoryWatch::start(on_gpu);
    let mut report = Report {
        backend: args.backend,
        encodes: args.clips.len() * args.repeats,
        encodes_done: 0,
        load_ms: None,
        encode_ms: 0.0,
        baseline_vram_mib: watch.lap().vram,
        memory: h3_probe::Memory::default(),
        device_warnings: 0,
        problems: Vec::new(),
    };
    let measured = catch_unwind(AssertUnwindSafe(|| {
        measure(args, config, &watch, &mut report, emit)
    }));
    match measured {
        Ok(Ok(())) => {}
        Ok(Err(error)) => report.problems.push(format!("{error:#}")),
        Err(_) => report
            .problems
            .push("the run panicked, see the message above".to_string()),
    }
    for problem in &report.problems {
        emit(format!("problem: {problem}"));
    }
    report.memory = watch.overall();
    report.device_warnings = DEVICE_WARNINGS.load(Ordering::Relaxed);
    report
}

fn measure(
    args: &Args,
    config: &H3VaeConfig,
    watch: &MemoryWatch,
    report: &mut Report,
    emit: &mut dyn FnMut(String),
) -> Result<()> {
    for clip in &args.clips {
        clip.check(config)?;
    }
    let device = resolve_device(&ComputeConfig {
        backend: args.backend,
        ..ComputeConfig::default()
    })?;

    let started = Instant::now();
    let vae = H3Vae::load(config.clone(), &args.vae, &device)?;
    sync(&device)?;
    let load_ms = started.elapsed().as_secs_f64() * 1e3;
    report.load_ms = Some(load_ms);
    let census = Census::of(tensor_dtypes(&args.vae)?.keys());
    emit(format!(
        "H3_VAE_LOAD encoder_read={} decoder_skipped={} unexpected={} latent_statistics={} \
         load_ms={load_ms:.1} {}",
        census.encoder,
        census.decoder,
        census.unexpected.len(),
        census.statistics_source(),
        watch.lap(),
    ));
    if !census.unexpected.is_empty() {
        report.problems.push(format!(
            "{} tensor(s) belong to no known part of this VAE: {}",
            census.unexpected.len(),
            sample(&census.unexpected)
        ));
    }

    for &clip in &args.clips {
        for pass in 1..=args.repeats {
            let input = clip.input(&device);
            sync(&device)?;
            watch.lap();
            let (shape, values, wall_ms) = encode(&vae, input)
                .with_context(|| format!("encoding {clip} on {}", label(args.backend)))?;
            let memory = watch.lap();
            // Return the freed pages, so that the next peak is the next case's
            // own.
            device.memory_cleanup();
            sync(&device)?;

            let stats = Stats::of(&values);
            let line = CaseLine {
                backend: args.backend,
                clip,
                pass,
                repeats: args.repeats,
                latent: &shape,
                encoder_passes: clip.encoder_passes(config, vae.tiling),
                stats,
                wall_ms,
                memory,
            };
            emit(line.to_string());
            if let Some(problem) = stats.problem(&shape, &clip.latent_shape(config)) {
                report.problems.push(format!("{clip}: {problem}"));
            }
            report.encode_ms += wall_ms;
            report.encodes_done += 1;
        }
    }
    Ok(())
}

/// The posterior mean of `input` in host memory: its shape, its values and the
/// milliseconds it took to get there.
fn encode(vae: &H3Vae, input: Tensor<5>) -> Result<([usize; 5], Vec<f32>, f64)> {
    let started = Instant::now();
    let latent = vae.encode_mean(input);
    let shape = latent.dims();
    let values = latent
        .try_into_data_as::<f32>()
        .map_err(|e| anyhow!("reading the latent: {e:?}"))?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow!("reading the latent: {e:?}"))?;
    Ok((shape, values, started.elapsed().as_secs_f64() * 1e3))
}

/// Wait for the queued work.
fn sync(device: &Device) -> Result<()> {
    device.sync().map_err(|e| anyhow!("sync: {e:?}"))
}

fn main() -> Result<()> {
    log::set_logger(&DeviceLog).expect("no other logger in this binary");
    log::set_max_level(log::LevelFilter::Warn);

    let args = parse_args(std::env::args().skip(1))?;
    println!(
        "{} on {}, {} CPU threads",
        args.vae.display(),
        label(args.backend),
        std::thread::available_parallelism().map_or(0, |n| n.get())
    );
    let report = run(&args, &H3VaeConfig::minimax_h3(), &mut |line| {
        println!("{line}")
    });
    println!("{report}");
    ensure!(report.is_valid(), "the run is not a measurement, see above");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};
    use std::path::Path;

    fn args(line: &str) -> Result<Args> {
        parse_args(line.split_whitespace().map(String::from))
    }

    fn clip(raw: &str) -> Clip {
        raw.parse().unwrap()
    }

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny-h3-vae/minimax_h3_video_vae_fp16.safetensors")
    }

    /// Run over a tiny VAE, returning the lines and the report.
    fn probe(vae: &Path, flags: &str) -> (Vec<String>, Report) {
        let args = args(&format!("{} {flags}", vae.display())).unwrap();
        let mut lines = Vec::new();
        let report = run(&args, &H3VaeConfig::tiny(), &mut |line| lines.push(line));
        (lines, report)
    }

    /// `key=value` of a line.
    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("no {key}= in {line}"))
    }

    struct TempFile(PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The fixture with each tensor passed through `edit`, which may drop it, and
    /// `extra` tensors of one zero added.
    fn edited(
        name: &str,
        extra: &[&str],
        edit: impl Fn(&str, &[u8]) -> Option<Vec<u8>>,
    ) -> TempFile {
        let bytes = std::fs::read(fixture()).unwrap();
        let source = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut tensors: Vec<_> = source
            .iter()
            .filter_map(|(name, view)| {
                let data = edit(name, view.data())?;
                Some((name.to_string(), view.dtype(), view.shape().to_vec(), data))
            })
            .collect();
        for name in extra {
            tensors.push((name.to_string(), Dtype::F16, vec![1], vec![0, 0]));
        }
        let views = tensors.iter().map(|(name, dtype, shape, data)| {
            let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
            (name.as_str(), view)
        });
        let file = format!("loractl-h3-vae-probe-{}-{name}", std::process::id());
        let path = std::env::temp_dir().join(file);
        safetensors::serialize_to_file(views, None, &path).unwrap();
        TempFile(path)
    }

    #[test]
    fn arguments() {
        let defaults = Args {
            vae: "vae.safetensors".into(),
            backend: BackendKind::Ndarray,
            clips: vec![clip("256x256x1"), clip("256x256x22")],
            repeats: 1,
        };
        assert_eq!(args("vae.safetensors").unwrap(), defaults);
        let all = Args {
            vae: "vae.safetensors".into(),
            backend: BackendKind::Cuda,
            clips: vec![Clip {
                width: 512,
                height: 384,
                frames: 39,
            }],
            repeats: 2,
        };
        let line = "--backend cuda --clip 512x384x39 vae.safetensors --repeats 2";
        assert_eq!(args(line).unwrap(), all);
        for bad in [
            "",
            "a b",
            "a --backend",
            "a --backend wgpu",
            "a --backend gpu",
            "a --clip 256x256",
            "a --clip 256x256x0",
            "a --clip 256x256x1x1",
            "a --clip 256x-256x1",
            "a --repeats 0",
            "a --tiles 1",
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn the_shapes_of_a_case() {
        let config = H3VaeConfig::minimax_h3();
        let tiling = Some(H3VaeTiling::default());
        for (raw, input, latent, passes) in [
            ("256x256x1", [1, 3, 1, 256, 256], [1, 24, 1, 16, 16], 1),
            ("256x256x22", [1, 3, 22, 256, 256], [1, 24, 7, 16, 16], 2),
            // 3 x 3 tiles of 3 clips, and a landscape of 3 x 2.
            ("512x512x39", [1, 3, 39, 512, 512], [1, 24, 12, 32, 32], 27),
            ("512x384x1", [1, 3, 1, 384, 512], [1, 24, 1, 24, 32], 6),
        ] {
            let case = clip(raw);
            case.check(&config).unwrap();
            assert_eq!(case.to_string(), raw);
            assert_eq!(case.input_shape(), input, "{raw}");
            assert_eq!(case.latent_shape(&config), latent, "{raw}");
            assert_eq!(case.encoder_passes(&config, tiling), passes, "{raw}");
        }
        assert_eq!(clip("512x512x39").encoder_passes(&config, None), 3);
        for bad in ["250x256x1", "256x16x1", "0x256x1"] {
            assert!(clip(bad).check(&config).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn the_synthetic_clip_is_fixed_and_moves() {
        let case = clip("32x48x2");
        let pixels = case.pixels();
        assert_eq!(pixels.len(), 3 * 2 * 48 * 32);
        assert!(pixels.iter().all(|v| (0.0..1.0).contains(v)));
        assert_eq!(pixels, case.pixels());
        let (first, second) = pixels[..2 * 48 * 32].split_at(48 * 32);
        assert_ne!(first, second);
    }

    #[test]
    fn the_probe_runs_end_to_end_on_the_tiny_vae() {
        let (lines, report) = probe(
            &fixture(),
            "--clip 32x32x1 --clip 48x32x22 --clip 288x32x1 --repeats 2",
        );
        assert!(report.is_valid(), "{report}\n{lines:#?}");
        assert_eq!(lines.len(), 1 + 3 * 2, "{lines:#?}");

        let load = &lines[0];
        assert!(load.starts_with("H3_VAE_LOAD "), "{load}");
        let encoder = H3VaeConfig::tiny().expected_tensors().len();
        assert_eq!(field(load, "encoder_read"), encoder.to_string());
        assert_ne!(field(load, "decoder_skipped"), "0");
        assert_eq!(field(load, "unexpected"), "0");
        assert_eq!(field(load, "latent_statistics"), "file");

        for (line, (clip, pass, latent, passes)) in lines[1..].iter().zip([
            ("32x32x1", "1/2", "1x5x1x2x2", "1"),
            ("32x32x1", "2/2", "1x5x1x2x2", "1"),
            ("48x32x22", "1/2", "1x5x7x2x3", "2"),
            ("48x32x22", "2/2", "1x5x7x2x3", "2"),
            ("288x32x1", "1/2", "1x5x1x2x18", "2"),
            ("288x32x1", "2/2", "1x5x1x2x18", "2"),
        ]) {
            assert!(line.starts_with("H3_VAE_CASE backend=ndarray "), "{line}");
            assert_eq!(field(line, "clip"), clip);
            assert_eq!(field(line, "pass"), pass);
            assert_eq!(field(line, "latent"), latent);
            assert_eq!(field(line, "encoder_passes"), passes);
            assert_eq!(field(line, "finite"), "true");
            assert!(field(line, "wall_ms").parse::<f64>().unwrap() > 0.0);
            assert_ne!(field(line, "peak_rss_mib"), "unavailable");
            assert_eq!(field(line, "peak_vram_mib"), "unavailable");
        }
        // The same input gives the same latent on the second pass.
        assert_eq!(field(&lines[3], "mean"), field(&lines[4], "mean"));

        let summary = report.to_string();
        assert!(
            summary.starts_with("H3_VAE_PROBE_SUMMARY backend=ndarray encodes=6/6 "),
            "{summary}"
        );
        assert!(summary.ends_with("problems=0 status=ok"), "{summary}");
    }

    /// The reported passes are the encoder's own count.
    #[test]
    fn encoder_passes_are_the_ones_the_encoder_runs() {
        let config = H3VaeConfig::tiny();
        let device = loractl_core::cpu_device();
        let vae = H3Vae::load(config, &fixture(), &device).unwrap();
        for raw in ["32x32x1", "288x32x18"] {
            let case = clip(raw);
            let input =
                Tensor::from_data(TensorData::new(case.pixels(), case.input_shape()), &device);
            let passes = vae.encode_trace(input).passes.len();
            assert_eq!(
                case.encoder_passes(&vae.config, vae.tiling),
                passes,
                "{raw}"
            );
        }
    }

    #[test]
    fn a_file_without_statistics_uses_the_configs() {
        let file = edited("no-statistics", &[], |name, data| {
            (!name.starts_with("latents_")).then(|| data.to_vec())
        });
        let (lines, report) = probe(&file.0, "--clip 32x32x1");
        assert!(report.is_valid(), "{lines:#?}");
        assert_eq!(field(&lines[0], "latent_statistics"), "config");
    }

    /// Every way a run is not a measurement ends in `status=INVALID` and says
    /// why.
    #[test]
    fn invalid_runs() {
        // f16 NaN in one bias of the last layer.
        let nan = edited("nan", &[], |name, data| {
            let mut data = data.to_vec();
            if name == "quant_conv.bias" {
                data[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
            }
            Some(data)
        });
        let dead = edited("dead", &[], |name, data| {
            let zeroed = name.starts_with("quant_conv.");
            Some(if zeroed {
                vec![0; data.len()]
            } else {
                data.to_vec()
            })
        });
        let pruned = edited("pruned", &[], |name, data| {
            (name != "encoder.conv_in.bias").then(|| data.to_vec())
        });
        let stranger = edited("stranger", &["audio.weight"], |_, data| Some(data.to_vec()));
        let missing = PathBuf::from("/nonexistent/vae.safetensors");
        for (vae, flags, encodes, needle) in [
            (&nan.0, "--clip 32x32x1", "1/1", "non-finite"),
            (&dead.0, "--clip 32x32x1", "1/1", "every output value is 0"),
            (&stranger.0, "--clip 32x32x1", "1/1", "audio.weight"),
            (&pruned.0, "--clip 32x32x1", "0/1", "encoder.conv_in.bias"),
            (&missing, "--clip 32x32x1", "0/1", "/nonexistent"),
            (&fixture(), "--clip 32x40x1", "0/1", "multiple of 16"),
        ] {
            let (lines, report) = probe(vae, flags);
            assert!(!report.is_valid(), "{needle}: {lines:#?}");
            let problem = lines.last().unwrap();
            assert!(
                problem.starts_with("problem: ") && problem.contains(needle),
                "{needle}: {lines:#?}"
            );
            let summary = report.to_string();
            assert_eq!(field(&summary, "encodes"), encodes, "{summary}");
            assert!(summary.ends_with("problems=1 status=INVALID"), "{summary}");
        }
    }

    /// A GPU backend may panic instead of returning an error. The run still ends
    /// in a summary.
    #[test]
    fn a_panic_is_an_invalid_run() {
        let vae = fixture();
        let args = args(&format!("{} --clip 32x32x1", vae.display())).unwrap();
        let mut lines = Vec::new();
        let report = run(&args, &H3VaeConfig::tiny(), &mut |line| {
            assert!(!line.starts_with("H3_VAE_CASE"), "a panic for this test");
            lines.push(line);
        });
        assert!(
            report.to_string().ends_with("problems=1 status=INVALID"),
            "{report}"
        );
        assert!(lines.last().unwrap().contains("panicked"), "{lines:#?}");
    }

    /// A failed allocation is only logged, so the count alone voids a run.
    #[test]
    fn a_device_warning_voids_the_run() {
        let (_, mut report) = probe(&fixture(), "--clip 32x32x1");
        assert!(report.is_valid());
        report.device_warnings = 1;
        assert!(report.to_string().ends_with("status=INVALID"), "{report}");
    }

    /// A build without the cuda feature says so instead of measuring the CPU.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn the_cuda_arm_needs_the_cuda_feature() {
        let (lines, report) = probe(&fixture(), "--backend cuda --clip 32x32x1");
        assert!(!report.is_valid());
        assert!(lines[0].contains("--features cuda"), "{lines:#?}");
    }
}

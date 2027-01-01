//! What `h3_vae_probe` and `h3_cond_probe` share: a safetensors header listing,
//! the statistics of an output tensor, and memory readings (#204).
//!
//! ## Memory figures
//!
//! - `rss`: the resident set of the process. Both loaders map the checkpoint, and
//!   the file pages they touched count towards it, up to the size of the file.
//!   The kernel takes those back when memory is short.
//! - `anon`: the part that is not file pages (`RssAnon`): weights, activations
//!   and everything else the process allocated. This is what has to fit in RAM.
//!   Linux only.
//! - `vram`: memory used on the whole card, other processes included.
//!
//! A background thread reads them every [`INTERVAL`] and keeps the largest, so a
//! shorter spike can be missed. The kernel's own high-water mark of `rss`
//! (`VmHWM`) misses nothing and goes into [`MemoryWatch::overall`].

use anyhow::{Context, Result, ensure};
use loractl_core::bench::resident_vram_mib;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// Name to dtype (as the file spells it, `"F16"`) of every tensor in a
/// safetensors file. Reads the header only.
pub fn tensor_dtypes(path: &Path) -> Result<BTreeMap<String, String>> {
    let context = || format!("reading the safetensors header of {}", path.display());
    let mut file = std::fs::File::open(path).with_context(context)?;
    let file_len = file.metadata().with_context(context)?.len();
    let mut length = [0u8; 8];
    file.read_exact(&mut length).with_context(context)?;
    let length = u64::from_le_bytes(length);
    ensure!(
        length <= file_len,
        "{} is not a safetensors file: its header would be {length} bytes of {file_len}",
        path.display()
    );
    let mut header = vec![0u8; length as usize];
    file.read_exact(&mut header).with_context(context)?;
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).with_context(context)?;
    header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, entry)| {
            let dtype = entry["dtype"]
                .as_str()
                .with_context(|| format!("'{name}' has no dtype in {}", path.display()))?
                .to_string();
            Ok((name, dtype))
        })
        .collect()
}

/// The first few of `names`, for a message.
pub fn sample(names: &[String]) -> String {
    let shown = names.len().min(5);
    let more = if names.len() > shown { ", ..." } else { "" };
    format!("{}{more}", names[..shown].join(", "))
}

/// Statistics over every value of an output tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    /// Whether every value is finite. The others are NaN or infinite if not.
    pub finite: bool,
    pub mean: f64,
    /// Population standard deviation.
    pub std: f64,
    pub abs_max: f64,
}

impl Stats {
    pub fn of(values: &[f32]) -> Self {
        let count = values.len() as f64;
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
        let squares = values.iter().map(|&v| (f64::from(v) - mean).powi(2));
        Self {
            finite: values.iter().all(|v| v.is_finite()),
            mean,
            std: (squares.sum::<f64>() / count).sqrt(),
            abs_max: values.iter().fold(0.0, |m, &v| f64::from(v).abs().max(m)),
        }
    }

    /// What is wrong with a tensor that should hold `expected` and holds
    /// `shape`: another shape, a non-finite value, or one value throughout, which
    /// is what a forward whose work was lost gives.
    pub fn problem(&self, shape: &[usize], expected: &[usize]) -> Option<String> {
        if shape != expected {
            Some(format!("the output is {shape:?}, expected {expected:?}"))
        } else if !self.finite {
            Some("the output has non-finite values".to_string())
        } else if self.std == 0.0 {
            Some(format!("every output value is {}", self.mean))
        } else {
            None
        }
    }
}

/// `1x24x7x16x16`.
pub fn dims(shape: &[usize]) -> String {
    let each: Vec<_> = shape.iter().map(usize::to_string).collect();
    each.join("x")
}

/// One reading, or the largest of several, in MiB. `None` where the host cannot
/// say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Memory {
    pub rss: Option<u64>,
    pub anon: Option<u64>,
    pub vram: Option<u64>,
}

impl Memory {
    fn max(self, other: Self) -> Self {
        // `None` is below every reading.
        Self {
            rss: self.rss.max(other.rss),
            anon: self.anon.max(other.anon),
            vram: self.vram.max(other.vram),
        }
    }

    fn now(vram: bool) -> Self {
        let vram = vram.then(resident_vram_mib).flatten();
        match std::fs::read_to_string("/proc/self/status") {
            Ok(status) => Self {
                rss: status_mib(&status, "VmRSS"),
                anon: status_mib(&status, "RssAnon"),
                vram,
            },
            Err(_) => Self {
                rss: ps_rss_mib(),
                anon: None,
                vram,
            },
        }
    }
}

/// The host's share; only a probe that uses the card prints `vram`.
impl std::fmt::Display for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (rss, anon) = (or_unavailable(self.rss), or_unavailable(self.anon));
        write!(f, "peak_rss_mib={rss} peak_anon_mib={anon}")
    }
}

/// A reading, or `unavailable`.
pub fn or_unavailable(mib: Option<u64>) -> String {
    mib.map_or("unavailable".to_string(), |mib| mib.to_string())
}

/// `field` of a `/proc/<pid>/status` text, whose sizes are in KiB.
fn status_mib(status: &str, field: &str) -> Option<u64> {
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))?;
    let kib: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib.div_ceil(1024))
}

/// The resident set where there is no `/proc`.
fn ps_rss_mib() -> Option<u64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let kib: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kib.div_ceil(1024))
}

/// How often [`MemoryWatch`] reads.
const INTERVAL: Duration = Duration::from_millis(100);

#[derive(Default)]
struct Peaks {
    lap: Memory,
    overall: Memory,
    stop: bool,
}

/// Keeps the largest [`Memory`] readings until it is dropped.
pub struct MemoryWatch {
    peaks: Arc<Mutex<Peaks>>,
    vram: bool,
    thread: Option<JoinHandle<()>>,
}

impl MemoryWatch {
    /// Start reading. `vram` also asks `nvidia-smi` each time.
    pub fn start(vram: bool) -> Self {
        let peaks = Arc::new(Mutex::new(Peaks::default()));
        let thread = {
            let peaks = Arc::clone(&peaks);
            std::thread::spawn(move || {
                while !read_into(&peaks, vram).stop {
                    std::thread::park_timeout(INTERVAL);
                }
            })
        };
        Self {
            peaks,
            vram,
            thread: Some(thread),
        }
    }

    /// The largest readings since the last call, and one taken now.
    pub fn lap(&self) -> Memory {
        std::mem::take(&mut read_into(&self.peaks, self.vram).lap)
    }

    /// The largest readings since the start.
    pub fn overall(&self) -> Memory {
        let mut peak = read_into(&self.peaks, self.vram).overall;
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            peak.rss = peak.rss.max(status_mib(&status, "VmHWM"));
        }
        peak
    }
}

/// Take a reading under the lock, so that none straddles a [`MemoryWatch::lap`].
fn read_into(peaks: &Mutex<Peaks>, vram: bool) -> std::sync::MutexGuard<'_, Peaks> {
    let mut peaks = peaks.lock().expect("no reader panicked");
    let now = Memory::now(vram);
    peaks.lap = peaks.lap.max(now);
    peaks.overall = peaks.overall.max(now);
    peaks
}

impl Drop for MemoryWatch {
    fn drop(&mut self) {
        if let Ok(mut peaks) = self.peaks.lock() {
            peaks.stop = true;
        }
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_by_hand() {
        let stats = Stats::of(&[1.0, -3.0, 1.0, -3.0]);
        let expected = Stats {
            finite: true,
            mean: -1.0,
            std: 2.0,
            abs_max: 3.0,
        };
        assert_eq!(stats, expected);
        assert!(!Stats::of(&[1.0, f32::NAN]).finite);
        assert!(!Stats::of(&[1.0, f32::INFINITY]).finite);
    }

    #[test]
    fn what_makes_an_output_invalid() {
        let good = Stats::of(&[1.0, 2.0]);
        assert_eq!(good.problem(&[1, 2], &[1, 2]), None);
        for (stats, shape, needle) in [
            (good, [2, 1], "expected [1, 2]"),
            (Stats::of(&[1.0, f32::NAN]), [1, 2], "non-finite"),
            (Stats::of(&[0.0, 0.0]), [1, 2], "every output value is 0"),
        ] {
            let problem = stats.problem(&shape, &[1, 2]).expect(needle);
            assert!(problem.contains(needle), "{problem}");
        }
    }

    #[test]
    fn proc_status_sizes_are_kib() {
        let status = "Name:\tprobe\nVmHWM:\t 2097153 kB\nVmRSS:\t 1048576 kB\n\
                      RssAnon:\t  524288 kB\nThreads:\t24\n";
        assert_eq!(status_mib(status, "VmHWM"), Some(2049));
        assert_eq!(status_mib(status, "VmRSS"), Some(1024));
        assert_eq!(status_mib(status, "RssAnon"), Some(512));
        assert_eq!(status_mib(status, "Vm"), None);
        assert_eq!(status_mib(status, "Threads"), None);
    }

    #[test]
    fn a_reading_nobody_has_is_printed_as_unavailable() {
        let one = Memory {
            rss: Some(3),
            ..Memory::default()
        };
        let other = Memory {
            rss: Some(2),
            vram: Some(7),
            anon: None,
        };
        let largest = one.max(other);
        assert_eq!(largest.vram, Some(7));
        assert_eq!(
            largest.to_string(),
            "peak_rss_mib=3 peak_anon_mib=unavailable"
        );
    }

    /// An allocation made and freed between two laps is in the second one's peak.
    #[test]
    fn the_watch_sees_memory_that_is_gone_again() {
        const MIB: u64 = 256;
        let watch = MemoryWatch::start(false);
        let before = watch.lap().rss.expect("this host reports the resident set");
        let block = vec![1u8; (MIB as usize) << 20];
        std::hint::black_box(&block);
        std::thread::sleep(5 * INTERVAL);
        drop(block);
        let during = watch.lap().rss.unwrap();
        assert!(during >= before + MIB / 2, "{before} then {during} MiB");
        assert!(watch.overall().rss.unwrap() >= during);
    }

    #[test]
    fn the_header_listing_refuses_another_format() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let vae = fixtures.join("tiny-h3-vae/minimax_h3_video_vae_fp16.safetensors");
        let dtypes = tensor_dtypes(&vae).unwrap();
        assert_eq!(dtypes["encoder.conv_in.weight"], "F16");
        assert!(!dtypes.contains_key("__metadata__"));
        let json = fixtures.join("h3_vae_tiny_golden.json");
        let error = tensor_dtypes(&json).unwrap_err();
        assert!(
            error.to_string().contains("not a safetensors file"),
            "{error:#}"
        );
    }
}

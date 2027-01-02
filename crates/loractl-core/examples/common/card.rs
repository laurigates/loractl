//! What a probe reads off the GPU around its work (#204): used and free
//! memory, the other processes on the card, and the warnings the GPU stack
//! logs.
//!
//! The readings go through [`Card`], so a probe's rules can be tested with
//! scripted ones on a host without a GPU.

use anyhow::{Result, anyhow};
use burn::tensor::Device;
use loractl_core::bench::resident_vram_mib;
use std::fmt;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::Thread;
use std::time::Duration;

/// Prints and counts what the GPU stack logs at WARN and above. Since cubecl
/// 0.11 a failed allocation is logged and not raised.
pub struct DeviceLog;

static DEVICE_WARNINGS: AtomicU64 = AtomicU64::new(0);

impl DeviceLog {
    /// Make this the process's logger.
    pub fn install() {
        log::set_logger(&DeviceLog).expect("no other logger in this binary");
        log::set_max_level(log::LevelFilter::Warn);
    }
}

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

/// Readings of one card. `None` is a reading the host cannot give.
pub trait Card: Sync {
    /// Memory used on the whole card, other processes included.
    fn used_mib(&self) -> Option<u64>;
    fn free_mib(&self) -> Option<u64>;
    /// The other processes on the card.
    fn tenants(&self) -> Option<Tenants>;
    /// Device warnings logged since the process started.
    fn warnings(&self) -> u64;
}

/// Card 0 as `nvidia-smi` reports it, and [`DeviceLog`]'s count.
pub struct Nvidia;

impl Card for Nvidia {
    fn used_mib(&self) -> Option<u64> {
        resident_vram_mib()
    }

    fn free_mib(&self) -> Option<u64> {
        nvidia_smi("--query-gpu=memory.free")?.trim().parse().ok()
    }

    fn tenants(&self) -> Option<Tenants> {
        nvidia_smi("--query-compute-apps=pid,process_name,used_gpu_memory")
            .map(|rows| Tenants(parse_tenants(&rows, std::process::id())))
    }

    fn warnings(&self) -> u64 {
        DEVICE_WARNINGS.load(Ordering::Relaxed)
    }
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

/// Another process's memory on the card.
#[derive(Debug, Clone, PartialEq)]
pub struct Tenant {
    pub name: String,
    /// As `nvidia-smi` prints it: a number of MiB, or a note such as `[N/A]`.
    pub mib: String,
}

/// `name:mib|name:mib`, without spaces so that a summary splits on them.
#[derive(Debug, Clone, PartialEq)]
pub struct Tenants(pub Vec<Tenant>);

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

/// How often [`peak_during`] reads the card.
const INTERVAL: Duration = Duration::from_millis(200);

/// Run `work` and return the largest [`Card::used_mib`] read while it ran, at
/// its start and at its end included. A spike shorter than [`INTERVAL`] can be
/// missed.
///
/// Every rise of 256 MiB is printed, so that a run the driver kills still
/// leaves its last reading.
pub fn peak_during<T>(card: &impl Card, work: impl FnOnce() -> T) -> (T, Option<u64>) {
    let Some(start) = card.used_mib() else {
        return (work(), None);
    };
    let peak = AtomicU64::new(start);
    let done = AtomicBool::new(false);
    let read = || {
        card.used_mib()
            .map(|now| peak.fetch_max(now, Ordering::Relaxed).max(now))
    };
    let result = std::thread::scope(|scope| {
        let poller = scope.spawn(|| {
            let mut printed = start;
            while !done.load(Ordering::Relaxed) {
                if let Some(peak) = read().filter(|&peak| peak >= printed + 256) {
                    println!("  vram peak so far: {peak} MiB");
                    printed = peak;
                }
                std::thread::park_timeout(INTERVAL);
            }
        });
        let _stop = StopOnDrop(&done, poller.thread());
        work()
    });
    read();
    (result, Some(peak.into_inner()))
}

/// Ends the poller also when the work panics: the scope waits for it.
struct StopOnDrop<'a>(&'a AtomicBool, &'a Thread);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        self.1.unpark();
    }
}

/// Wait for the queued work, then return the allocator's free pages.
pub fn reclaim(device: &Device) -> Result<()> {
    let sync = || device.sync().map_err(|e| anyhow!("sync: {e:?}"));
    sync()?;
    device.memory_cleanup();
    sync()
}

/// Bytes in whole MiB, rounded up.
pub fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows as the GPU host printed them on 2027-01-01, plus this process.
    #[test]
    fn tenants_are_named_without_this_process() {
        let rows = "404185, /app/build/bin/whisper-server, 3934\n\
                    1784777, /mnt/comfy ui/.venv/bin/python, 18562\n\
                    42, /tmp/h3_step_probe, 500\n\
                    7, [Not Found], [N/A]\n";
        assert_eq!(
            Tenants(parse_tenants(rows, 42)).to_string(),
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
        // Where cubecl logs a task that failed on the device thread.
        assert!(counts(
            "cubecl_common::device::handle::channel",
            Level::Warn
        ));
        assert!(counts("burn_cubecl", Level::Error));
        assert!(!counts("cubecl_runtime", Level::Info));
        assert!(!counts("tokenizers", Level::Warn));
    }

    /// A card whose use rises to `high` while the work runs and is back at
    /// `low` when it ends.
    struct Spike {
        low: u64,
        high: u64,
        working: AtomicBool,
        seen: AtomicBool,
    }

    impl Card for Spike {
        fn used_mib(&self) -> Option<u64> {
            let working = self.working.load(Ordering::SeqCst);
            self.seen.fetch_or(working, Ordering::SeqCst);
            Some(if working { self.high } else { self.low })
        }
        fn free_mib(&self) -> Option<u64> {
            None
        }
        fn tenants(&self) -> Option<Tenants> {
            None
        }
        fn warnings(&self) -> u64 {
            0
        }
    }

    #[test]
    fn the_peak_is_read_while_the_work_runs() {
        let card = Spike {
            low: 100,
            high: 900,
            working: AtomicBool::new(false),
            seen: AtomicBool::new(false),
        };
        let (result, peak) = peak_during(&card, || {
            card.working.store(true, Ordering::SeqCst);
            while !card.seen.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            card.working.store(false, Ordering::SeqCst);
            7
        });
        assert_eq!((result, peak), (7, Some(900)));
    }
}

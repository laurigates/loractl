//! Detects GPU work that failed without stopping the run.
//!
//! Since cubecl 0.11 a failed launch or allocation is an error that the next read
//! of its buffer returns ([`DeviceFailure::from_read`]). A device task that
//! panics elsewhere is still caught and only logged, so the trainer would keep
//! receiving numbers from work that did not execute (ADR-0005). Those tasks run
//! on threads that cubecl names `DSU-*` and `DSD-*`. A [`DeviceWatch`] counts the
//! panics on those threads through a chained panic hook, which leaves the
//! previous hook's output as it was.
//!
//! The device threads are shared by the whole process, so with several runs at
//! once a failure ends all of them: which run's buffers it hit is not known.

use crate::config::{BackendKind, ComputeConfig, TrainConfig};
use anyhow::{Result, bail};
use burn::tensor::TensorReadError;
use std::fmt;
use std::panic::PanicHookInfo;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError, Weak};

static INSTALL_HOOK: Once = Once::new();
static WATCHES: Mutex<Vec<Weak<Mutex<Option<DeviceFailure>>>>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The panics seen on the device threads during one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeviceFailure {
    tasks: u64,
    first: String,
    out_of_memory: bool,
}

impl DeviceFailure {
    fn new(message: &str) -> Self {
        Self {
            tasks: 1,
            // cubecl appends a backtrace note on the following lines.
            first: message.lines().next().unwrap_or_default().to_string(),
            out_of_memory: is_out_of_memory(message),
        }
    }

    /// The device's own error behind a failed read, or `None` for any other error.
    pub(crate) fn from_read(err: &anyhow::Error) -> Option<Self> {
        match err.downcast_ref()? {
            TensorReadError::Execution(err) => Some(Self::new(&err.to_string())),
            _ => None,
        }
    }

    fn add(&mut self, message: &str) {
        self.tasks += 1;
        self.out_of_memory |= is_out_of_memory(message);
    }
}

/// Whether a failure is a failed allocation, or a later task missing the buffer
/// that allocation should have made.
fn is_out_of_memory(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "can't allocate buffer of size",
        "couldn't find resource for that handle",
        "out_of_memory",
        "out of memory",
        // cubecl 0.11, for an allocation and for a launch
        "out of device memory",
        "out-of-memory",
    ]
    .iter()
    .any(|text| message.contains(text))
}

impl fmt::Display for DeviceFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} GPU task(s) failed, first: {}",
            self.tasks, self.first
        )
    }
}

/// Collects device-thread panics from [`start`](Self::start) until it drops.
pub(crate) struct DeviceWatch(Arc<Mutex<Option<DeviceFailure>>>);

impl DeviceWatch {
    /// Start watching. Panics from before this call are not reported.
    pub(crate) fn start() -> Self {
        INSTALL_HOOK.call_once(|| {
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                record(info);
                previous(info);
            }));
        });
        let seen = Arc::new(Mutex::new(None));
        let mut watches = lock(&WATCHES);
        watches.retain(|watch| watch.strong_count() > 0);
        watches.push(Arc::downgrade(&seen));
        Self(seen)
    }

    /// The failure seen so far, if any.
    pub(crate) fn failure(&self) -> Option<DeviceFailure> {
        lock(&self.0).clone()
    }

    /// An error once any device task has failed. Device work is queued, so this
    /// covers only what ran before the last readback or sync.
    pub(crate) fn check(&self) -> Result<()> {
        match self.failure() {
            Some(failure) => bail!("{failure}"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The step whose update fails, for trainer tests on this thread.
    pub(crate) static FAIL_UPDATE_AT: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
    /// The adapter whose readback fails, for trainer tests on this thread.
    pub(crate) static FAIL_READBACK_OF: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
impl DeviceWatch {
    /// Report the update of `step` as failed when the test asked for it.
    pub(crate) fn inject_update_failure(&self, step: u64) {
        if FAIL_UPDATE_AT.get() == Some(step) {
            *lock(&self.0) = Some(DeviceFailure::new("the update failed"));
        }
    }

    /// Report a readback of the adapter at `path` as failed when the test asked
    /// for it.
    pub(crate) fn inject_readback_failure(&self, path: &Path) {
        if FAIL_READBACK_OF
            .get()
            .is_some_and(|name| path.ends_with(name))
        {
            *lock(&self.0) = Some(DeviceFailure::new("the readback failed"));
        }
    }
}

fn record(info: &PanicHookInfo<'_>) {
    if !std::thread::current().name().is_some_and(is_device_thread) {
        return;
    }
    let message = info.payload_as_str().unwrap_or("unknown panic");
    for watch in lock(&WATCHES).iter().filter_map(Weak::upgrade) {
        match &mut *lock(&watch) {
            Some(failure) => failure.add(message),
            unseen => *unseen = Some(DeviceFailure::new(message)),
        }
    }
}

/// cubecl names its device threads `DS{U,D}-<type>-<index>`.
fn is_device_thread(name: &str) -> bool {
    name.starts_with("DSU-") || name.starts_with("DSD-")
}

/// What happened, what is on disk, and how to continue.
///
/// `last_checkpoint` is the newest checkpoint this run finished writing.
pub(crate) fn explain(
    failure: &DeviceFailure,
    config: &TrainConfig,
    last_checkpoint: Option<&Path>,
) -> String {
    let (cause, remedy) = if failure.out_of_memory {
        (
            "the GPU ran out of memory",
            "Free GPU memory first. If nothing else is using the card, this config does not \
             fit: lower dataset.resolution or dataset.batch_size, or set compute.quant: int4 \
             with compute.grad_checkpointing: true. If it ran out while sampling, lower \
             sample.width and sample.height, or set output.sample_every to 0.",
        )
    } else {
        (
            "a GPU task failed",
            "The error is not a known out-of-memory one, so check the log above for its cause.",
        )
    };
    let memory = gpu_memory(&config.compute)
        .map(|report| format!(" {report}"))
        .unwrap_or_default();
    let next = match last_checkpoint {
        Some(path) => format!(
            "The last good checkpoint is {}. Continue from it with `--resume {}`",
            path.display(),
            crate::resume::shell_path(path)
        ),
        None => {
            "No adapter or checkpoint was written, so the same command can be run again".to_string()
        }
    };
    format!(
        "{cause}, so the run was stopped before saving weights from the failed work.{memory} \
         {remedy} {next}"
    )
}

/// Who holds memory on the configured card, or `None` when it cannot be read.
fn gpu_memory(compute: &ComputeConfig) -> Option<String> {
    if compute.backend != BackendKind::Cuda {
        return None;
    }
    let query = |fields: &str| {
        let out = std::process::Command::new("nvidia-smi")
            .args([fields, "--format=csv,noheader,nounits"])
            .arg(format!("--id={}", compute.device))
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    };
    describe_memory(
        &query("--query-gpu=memory.used,memory.total")?,
        &query("--query-compute-apps=pid,used_gpu_memory,process_name").unwrap_or_default(),
        std::process::id(),
    )
}

/// Render `nvidia-smi` rows, leaving out this process.
fn describe_memory(card: &str, apps: &str, own_pid: u32) -> Option<String> {
    let (used, total) = card.lines().next()?.split_once(',')?;
    let others: Vec<String> = apps
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(3, ',').map(str::trim);
            let (pid, mib, path) = (fields.next()?, fields.next()?, fields.next()?);
            let name = path.rsplit('/').next().unwrap_or(path);
            (pid.parse() != Ok(own_pid)).then(|| format!("{name} (pid {pid}) {mib} MiB"))
        })
        .collect();
    let others = if others.is_empty() {
        "no other compute process".to_string()
    } else {
        format!("other processes: {}", others.join(", "))
    };
    Some(format!(
        "Right after the failure the card had {} of {} MiB in use; {others}.",
        used.trim(),
        total.trim()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_cubecl_device_threads_count() {
        assert!(is_device_thread("DSD-0-0"));
        assert!(is_device_thread("DSU-0-1"));
        assert!(!is_device_thread("main"));
        assert!(!is_device_thread("tokio-runtime-worker"));
    }

    #[test]
    fn the_memory_report_names_the_other_processes() {
        let apps = "2747710, 4174, /app/build/bin/whisper-server\n\
                    99, 17000, /home/u/.cargo/bin/loractl\n\
                    4003343, 1472, /x/ComfyUI/.venv/bin/python\n";
        let report = describe_memory("23800, 24564\n", apps, 99).unwrap();
        assert!(report.contains("23800 of 24564 MiB"), "{report}");
        assert!(
            report.contains("whisper-server (pid 2747710) 4174 MiB, python (pid 4003343) 1472 MiB"),
            "{report}"
        );
        assert!(!report.contains("loractl"), "{report}");
    }

    #[test]
    fn an_unreadable_card_gives_no_report() {
        assert_eq!(describe_memory("", "", 1), None);
        let report = describe_memory("100, 24564", "", 1).unwrap();
        assert!(report.contains("no other compute process"), "{report}");
    }

    /// The panics of a real failed allocation, in order (RTX 4090, cubecl 0.10).
    #[test]
    fn a_failed_allocation_is_called_out_of_memory() {
        let first = "called `Result::unwrap()` on an `Err` value: can't allocate buffer of \
                     size: 1099511627776\nNo backtrace available";
        let next = "called `Result::unwrap()` on an `Err` value: couldn't find resource for \
                    that handle: Memory page 0 doesn't exist\nNo backtrace available";
        for message in [first, next] {
            assert!(DeviceFailure::new(message).out_of_memory, "{message}");
        }
        let mut failure = DeviceFailure::new("index out of bounds");
        failure.add(next);
        assert!(failure.out_of_memory, "a later panic can name the cause");

        let shown = DeviceFailure::new(first).to_string();
        assert!(shown.ends_with("size: 1099511627776"), "{shown}");
    }

    /// cubecl 0.11 returns a failed allocation from the read instead of panicking.
    #[test]
    fn a_device_error_from_a_read_is_a_failure_and_other_errors_are_not() {
        let read = |reason: &str| {
            let err = burn::backend::ExecutionError::WithContext {
                reason: reason.into(),
            };
            anyhow::Error::new(TensorReadError::from(err)).context("the loss")
        };
        let oom = "out of device memory allocating 1024 bytes\nNo backtrace available";
        let failure = DeviceFailure::from_read(&read(oom)).unwrap();
        assert!(failure.out_of_memory);
        assert!(
            !DeviceFailure::from_read(&read("lost"))
                .unwrap()
                .out_of_memory
        );
        assert_eq!(DeviceFailure::from_read(&anyhow::anyhow!("{oom}")), None);
    }

    #[test]
    fn an_unknown_failure_is_not_called_out_of_memory() {
        let failure = DeviceFailure::new("index out of bounds");
        let text = explain(&failure, &TrainConfig::default(), None);
        assert!(text.contains("a GPU task failed"), "{text}");
        assert!(!text.contains("ran out of memory"), "{text}");
    }
}

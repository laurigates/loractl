//! Asking a run to stop early, and how a run says that it did.

use anyhow::Result;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A request to end a run after its current step. Clones share one request, so
/// a front-end keeps one and hands another to
/// [`Trainer::run`](crate::Trainer::run).
///
/// It cannot be withdrawn; use a new signal for each run.
#[derive(Debug, Clone, Default)]
pub struct StopSignal(Arc<AtomicBool>);

impl StopSignal {
    /// A signal nobody has raised.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ask the run to stop. Returns `false` if it had been asked already.
    pub fn request(&self) -> bool {
        !self.0.swap(true, Ordering::Relaxed)
    }

    /// Whether a stop was requested.
    pub fn is_requested(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// An error of type [`StoppedInSetup`] once a stop was requested, for the
    /// phases before the first step.
    pub(crate) fn check_setup(&self) -> Result<()> {
        if self.is_requested() {
            return Err(StoppedInSetup.into());
        }
        Ok(())
    }
}

/// How a run that did not fail ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunOutcome {
    /// Every step ran. Carries the path of the final adapter.
    Finished(PathBuf),
    /// The run ended early because its [`StopSignal`] was raised.
    Stopped {
        /// The last completed step, counted over the whole training: a resumed
        /// run that stops before its first step reports its source's step.
        step: u64,
        /// The checkpoint that holds this run's progress, or `None` when the
        /// run applied no update.
        checkpoint: Option<PathBuf>,
    },
}

/// Carries a stop out of the setup phases, through callbacks that can only
/// return an error.
#[derive(Debug)]
pub(crate) struct StoppedInSetup;

impl std::fmt::Display for StoppedInSetup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stopped before the first step")
    }
}

impl std::error::Error for StoppedInSetup {}

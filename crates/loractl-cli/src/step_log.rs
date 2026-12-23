//! The per-step log behind the curve PNG (`plot` feature, #250).
//!
//! `<output.dir>/<output.name>.steps.jsonl` holds one line per `step`,
//! `checkpoint` and `sample` event, in the wire shape of `docs/api/events.md`.
//! A resumed run emits only its own steps, so the curve of the whole training
//! is assembled from the rows the earlier runs left here.
//!
//! Nothing touches the disk before the first [`TrainEvent::Step`], so a run
//! that dies in setup leaves the previous log as it was. That first step's
//! number says how much history is still valid: rows at or after it belong to
//! a branch this run replaces, and a fresh run (step 1) keeps none.
//!
//! A log failure never fails the run and is never reported from the event
//! callback, where it would tear the progress bar: it stops the logging and
//! waits in [`StepLog::notes`].

use loractl_core::{TrainConfig, TrainEvent};
use std::fs::File;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

const EXTENSION: &str = "steps.jsonl";

/// One logged event, as much of it as the curve uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Row {
    /// An optimization step. A non-finite loss or lr reads back as NaN.
    Step {
        /// Global step number.
        step: u64,
        /// Loss measured on the step.
        loss: f32,
        /// Learning rate applied on the step.
        lr: f64,
    },
    /// A checkpoint was written at this step.
    Checkpoint {
        /// Global step number.
        step: u64,
    },
    /// A validation sample was written at this step.
    Sample {
        /// Global step number.
        step: u64,
    },
}

impl Row {
    fn step(&self) -> u64 {
        match self {
            Row::Step { step, .. } | Row::Checkpoint { step } | Row::Sample { step } => *step,
        }
    }

    fn parse(line: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(line).ok()?;
        let step = value.get("step")?.as_u64()?;
        // serde_json writes NaN and the infinities as null.
        let number = |key: &str| match value.get(key)? {
            serde_json::Value::Null => Some(f64::NAN),
            v => v.as_f64(),
        };
        match value.get("type")?.as_str()? {
            "step" => Some(Row::Step {
                step,
                loss: number("loss")? as f32,
                lr: number("lr")?,
            }),
            "checkpoint" => Some(Row::Checkpoint { step }),
            "sample" => Some(Row::Sample { step }),
            _ => None,
        }
    }
}

/// Where a run writes its log.
fn log_path(config: &TrainConfig) -> PathBuf {
    let output = &config.output;
    output.dir.join(format!("{}.{EXTENSION}", output.name))
}

/// The log a run continues: the one the resume **source** left, which is not
/// this run's own when `resume.from` points into another directory. A final
/// export's log shares its stem. A `checkpoint-N` file name does not say which
/// run wrote it, so its log is looked up beside it under this run's
/// `output.name`.
fn history_path(config: &TrainConfig) -> PathBuf {
    let Some(from) = &config.resume.from else {
        return log_path(config);
    };
    let is_checkpoint = from
        .file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with("checkpoint-"));
    if is_checkpoint {
        from.with_file_name(format!("{}.{EXTENSION}", config.output.name))
    } else {
        from.with_extension(EXTENSION)
    }
}

/// The readable `(line, row)` pairs of a log, and how many lines were not
/// readable. A final line cut short by a killed run is dropped uncounted.
fn parse(text: &str) -> (Vec<(&str, Row)>, usize) {
    let mut rows = Vec::new();
    let mut unreadable = 0;
    for segment in text.split_inclusive('\n') {
        let line = segment.trim_end();
        match Row::parse(line) {
            Some(row) => rows.push((line, row)),
            None => unreadable += usize::from(segment.ends_with('\n')),
        }
    }
    (rows, unreadable)
}

/// Appends a run's events to its log and restores the rows it continues from.
#[derive(Debug)]
pub struct StepLog {
    path: PathBuf,
    history: PathBuf,
    /// Set by the first `Step`; until then nothing has been read or written.
    started: bool,
    /// `None` before the first step, and after a failure.
    file: Option<File>,
    notes: Vec<String>,
}

impl StepLog {
    /// A log for a run of `config`. Does no I/O.
    pub fn new(config: &TrainConfig) -> Self {
        Self {
            path: log_path(config),
            history: history_path(config),
            started: false,
            file: None,
            notes: Vec::new(),
        }
    }

    /// Problems to report once the progress bar is done.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// Log one event. Returns the rows of earlier runs, once: on the first
    /// step those before it, or all of them if the run finishes without a step
    /// (its source was already complete).
    pub fn record(&mut self, event: &TrainEvent) -> Vec<Row> {
        let mut restored = Vec::new();
        match event {
            TrainEvent::Step { step, .. } if !self.started => {
                self.started = true;
                restored = self.begin(*step);
            }
            TrainEvent::Finished { .. } if !self.started => {
                let text = self.read_history().unwrap_or_default();
                return self.parse_history(&text).into_iter().map(|r| r.1).collect();
            }
            _ => {}
        }
        if matches!(
            event,
            TrainEvent::Step { .. } | TrainEvent::Checkpoint { .. } | TrainEvent::Sample { .. }
        ) && let Some(file) = &mut self.file
            && let Err(err) = append(file, event)
        {
            self.file = None;
            self.fail("write", &self.path.clone(), &err);
        }
        restored
    }

    /// Start the log at `first`: keep the history before it, drop the rest.
    fn begin(&mut self, first: u64) -> Vec<Row> {
        let Some(text) = self.read_history() else {
            return Vec::new();
        };
        let mut kept = self.parse_history(&text);
        kept.retain(|(_, row)| row.step() < first);

        let last = kept.iter().map(|(_, row)| row.step()).max().unwrap_or(0);
        if last + 1 < first {
            self.notes.push(format!(
                "the curve omits steps {}..={}: no rows for them in {}",
                last + 1,
                first - 1,
                self.history.display()
            ));
        }
        match rewrite(&self.path, &kept) {
            Ok(file) => self.file = Some(file),
            Err(err) => self.fail("write", &self.path.clone(), &err),
        }
        kept.into_iter().map(|(_, row)| row).collect()
    }

    /// The history file's text, empty when there is none. `None` when it
    /// exists but cannot be read; the log is then left alone.
    fn read_history(&mut self) -> Option<String> {
        match std::fs::read(&self.history) {
            Ok(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
            Err(err) if err.kind() == ErrorKind::NotFound => Some(String::new()),
            Err(err) => {
                self.fail("read", &self.history.clone(), &err);
                None
            }
        }
    }

    fn parse_history<'a>(&mut self, text: &'a str) -> Vec<(&'a str, Row)> {
        let (rows, unreadable) = parse(text);
        if unreadable > 0 {
            self.notes.push(format!(
                "skipped {unreadable} unreadable line(s) of the step log {}",
                self.history.display()
            ));
        }
        rows
    }

    fn fail(&mut self, what: &str, path: &Path, err: &std::io::Error) {
        self.notes.push(format!(
            "could not {what} the step log {} (the run is unaffected): {err}",
            path.display()
        ));
    }
}

/// Replace `path` with `rows` and leave it open for appending. Written beside
/// and renamed over, so an interrupted rewrite cannot lose the old log.
fn rewrite(path: &Path, rows: &[(&str, Row)]) -> std::io::Result<File> {
    let tmp = path.with_extension("jsonl.tmp");
    let text: String = rows.iter().map(|(line, _)| format!("{line}\n")).collect();
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    File::options().append(true).open(path)
}

fn append(file: &mut File, event: &TrainEvent) -> std::io::Result<()> {
    let line = serde_json::to_string(event)?;
    file.write_all(format!("{line}\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temp dir, removed on drop.
    struct Dir(PathBuf);

    impl Dir {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("loractl-steplog-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn config(dir: &Path) -> TrainConfig {
        let mut config = TrainConfig::default();
        config.output.dir = dir.to_path_buf();
        config.output.name = "run".into();
        config
    }

    fn step(step: u64) -> TrainEvent {
        TrainEvent::Step {
            step,
            loss: 1.0 / step as f32,
            lr: 1e-4,
        }
    }

    fn checkpoint(step: u64) -> TrainEvent {
        TrainEvent::Checkpoint {
            step,
            path: format!("checkpoint-{step}.safetensors").into(),
        }
    }

    fn finished() -> TrainEvent {
        TrainEvent::Finished {
            adapter_path: "run.safetensors".into(),
        }
    }

    /// Feed `events` to a new log; returns it and every row it restored.
    fn run(config: &TrainConfig, events: &[TrainEvent]) -> (StepLog, Vec<Row>) {
        let mut log = StepLog::new(config);
        let restored = events.iter().flat_map(|e| log.record(e)).collect();
        (log, restored)
    }

    /// `(kind, step)` of every line on disk; panics on an unparseable one.
    fn on_disk(path: &Path) -> Vec<(char, u64)> {
        let text = std::fs::read_to_string(path).expect("log exists");
        text.lines()
            .map(|l| kind(&Row::parse(l).unwrap_or_else(|| panic!("bad line {l:?}"))))
            .collect()
    }

    fn kind(row: &Row) -> (char, u64) {
        match row {
            Row::Step { step, .. } => ('s', *step),
            Row::Checkpoint { step } => ('c', *step),
            Row::Sample { step } => ('v', *step),
        }
    }

    fn steps(range: std::ops::RangeInclusive<u64>) -> Vec<(char, u64)> {
        range.map(|s| ('s', s)).collect()
    }

    fn step_events(range: std::ops::RangeInclusive<u64>) -> Vec<TrainEvent> {
        range.map(step).collect()
    }

    #[test]
    fn a_resumed_run_restores_and_extends_the_log() {
        let dir = Dir::new("resume");
        let config = config(&dir.0);
        run(&config, &step_events(1..=4));
        let (log, restored) = run(&config, &step_events(5..=6));
        assert_eq!(restored.iter().map(kind).collect::<Vec<_>>(), steps(1..=4));
        assert_eq!(on_disk(&log_path(&config)), steps(1..=6));
        assert!(log.notes().is_empty(), "{:?}", log.notes());
    }

    #[test]
    fn rows_from_the_resumed_step_on_are_dropped() {
        let dir = Dir::new("truncate");
        let config = config(&dir.0);
        let mut first = step_events(1..=8);
        first.push(checkpoint(4));
        first.push(checkpoint(8));
        run(&config, &first);
        let (_, restored) = run(&config, &[step(6)]);
        let mut want = steps(1..=5);
        want.push(('c', 4));
        assert_eq!(restored.iter().map(kind).collect::<Vec<_>>(), want);
        want.push(('s', 6));
        assert_eq!(on_disk(&log_path(&config)), want);
    }

    #[test]
    fn a_line_cut_short_by_a_killed_run_is_repaired() {
        let dir = Dir::new("torn");
        let config = config(&dir.0);
        run(&config, &step_events(1..=4));
        let path = log_path(&config);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, &text[..text.len() - 9]).unwrap();
        let (log, _) = run(&config, &[step(4)]);
        assert_eq!(on_disk(&path), steps(1..=4));
        assert!(log.notes().is_empty(), "{:?}", log.notes());
    }

    #[test]
    fn an_unreadable_line_is_skipped_and_reported() {
        let dir = Dir::new("garbage");
        let config = config(&dir.0);
        run(&config, &step_events(1..=2));
        let path = log_path(&config);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("not json\n{text}")).unwrap();
        let (log, _) = run(&config, &[step(3)]);
        assert_eq!(on_disk(&path), steps(1..=3));
        assert!(log.notes()[0].contains("1 unreadable"), "{:?}", log.notes());
    }

    #[test]
    fn a_fresh_run_replaces_an_old_log() {
        let dir = Dir::new("fresh");
        let config = config(&dir.0);
        run(&config, &step_events(1..=9));
        let (_, restored) = run(&config, &step_events(1..=2));
        assert!(restored.is_empty());
        assert_eq!(on_disk(&log_path(&config)), steps(1..=2));
    }

    #[test]
    fn a_run_that_dies_in_setup_leaves_the_log_alone() {
        let dir = Dir::new("setup");
        let config = config(&dir.0);
        run(&config, &step_events(1..=3));
        let before = std::fs::read(log_path(&config)).unwrap();
        run(
            &config,
            &[
                TrainEvent::Started { total_steps: 9 },
                TrainEvent::Warning {
                    message: "w".into(),
                },
            ],
        );
        assert_eq!(std::fs::read(log_path(&config)).unwrap(), before);
    }

    #[test]
    fn a_run_without_steps_restores_everything_and_writes_nothing() {
        let dir = Dir::new("zero");
        let config = config(&dir.0);
        run(&config, &step_events(1..=3));
        let before = std::fs::read(log_path(&config)).unwrap();
        let (_, restored) = run(&config, &[finished()]);
        assert_eq!(restored.iter().map(kind).collect::<Vec<_>>(), steps(1..=3));
        assert_eq!(std::fs::read(log_path(&config)).unwrap(), before);
    }

    #[test]
    fn values_round_trip_and_non_finite_ones_come_back_as_nan() {
        let dir = Dir::new("values");
        let config = config(&dir.0);
        let event = |step, loss, lr| TrainEvent::Step { step, loss, lr };
        run(&config, &[event(1, 0.1, 3e-5), event(2, f32::NAN, 1e-4)]);
        let (_, restored) = run(&config, &[step(3)]);
        let [Row::Step { loss, lr, .. }, Row::Step { loss: nan, .. }] = restored[..] else {
            panic!("{restored:?}");
        };
        assert_eq!(loss, 0.1);
        // serde_json's default float parser may be off in the last place.
        assert!((lr - 3e-5).abs() < 1e-15, "{lr}");
        assert!(nan.is_nan());
    }

    #[test]
    fn the_history_is_the_resume_sources_not_the_output_dirs() {
        let (old, new) = (Dir::new("source"), Dir::new("target"));
        let config_in = |dir: &Dir| config(&dir.0);
        run(&config_in(&old), &step_events(1..=4));
        run(&config_in(&new), &step_events(1..=20)); // an unrelated run
        for source in ["run.safetensors", "checkpoint-4.safetensors"] {
            let mut config = config_in(&new);
            config.resume.from = Some(old.0.join(source));
            let (_, restored) = run(&config, &[step(5)]);
            assert_eq!(
                restored.iter().map(kind).collect::<Vec<_>>(),
                steps(1..=4),
                "{source}"
            );
            assert_eq!(on_disk(&new.0.join("run.steps.jsonl")), steps(1..=5));
        }
        assert_eq!(on_disk(&old.0.join("run.steps.jsonl")), steps(1..=4));

        // A source with no log of its own does not borrow a neighbour's.
        let mut config = config_in(&new);
        config.resume.from = Some(old.0.join("other.safetensors"));
        let (log, restored) = run(&config, &[step(5)]);
        assert!(restored.is_empty());
        assert!(log.notes()[0].contains("1..=4"), "{:?}", log.notes());
    }

    /// A checkpoint's file name does not say which run wrote it, so a renamed
    /// run misses its source's log. The note says where it looked.
    #[test]
    fn a_checkpoint_resumed_under_a_new_name_reports_the_log_it_looked_for() {
        let dir = Dir::new("renamed");
        let mut config = config(&dir.0);
        run(&config, &step_events(1..=8));
        config.output.name = "v2".into();
        config.resume.from = Some(dir.0.join("checkpoint-4.safetensors"));
        let (log, restored) = run(&config, &step_events(5..=6));
        assert!(restored.is_empty());
        let [note] = log.notes() else {
            panic!("{:?}", log.notes());
        };
        let looked_for = dir.0.join("v2.steps.jsonl");
        assert!(note.contains(&looked_for.display().to_string()), "{note}");
        assert!(note.contains("1..=4"), "{note}");
    }

    #[test]
    fn a_write_failure_is_noted_once_and_history_still_restored() {
        let dir = Dir::new("unwritable");
        let old = config(&dir.0);
        run(&old, &step_events(1..=2));
        let mut config = config(&dir.0.join("missing"));
        config.resume.from = Some(dir.0.join("run.safetensors"));
        let (log, restored) = run(&config, &step_events(3..=6));
        assert_eq!(restored.len(), 2);
        assert_eq!(log.notes().len(), 1, "{:?}", log.notes());
        assert!(log.notes()[0].contains("could not write"));
    }
}

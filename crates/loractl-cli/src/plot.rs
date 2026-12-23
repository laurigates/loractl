//! Loss / learning-rate curve PNG (`plot` feature, #215).
//!
//! A CLI-side renderer over the [`TrainEvent`] stream, exactly like the
//! `indicatif` bar: [`CurveRecorder`] accumulates `(step, loss, lr)` from
//! [`TrainEvent::Step`] and, on [`TrainEvent::Finished`], writes
//! `<adapter stem>.curve.png` next to the adapter (the path comes from the
//! `Finished` event, so it can never disagree with where the adapter went).
//! The steps of the runs a resumed run continues come from
//! [`step_log`](crate::step_log).
//! `loractl-core` knows nothing about it — core emits events, front-ends render.
//!
//! The PNG is written by [`CurveRecorder::finish`], which the caller invokes
//! *after* the trainer returns — not from inside the event callback — so its
//! `tracing` output cannot interleave with a live progress bar. A failed plot
//! must never fail a run that already produced a good adapter, so `finish`
//! logs a warning and swallows the error; [`CurveRecorder::write_to`] is the
//! fallible, testable half.
//!
//! The font is embedded (`assets/fonts/DejaVuSansMono.ttf`, license alongside)
//! and drawn through plotters' pure-Rust `ab_glyph` path, so the feature needs
//! no system freetype/fontconfig.

use crate::step_log::{Row, StepLog};
use anyhow::{Result, anyhow};
use loractl_core::{TrainConfig, TrainEvent};
use plotters::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Family name the embedded font is registered under.
const FONT: &str = "loractl-mono";

/// Image size in pixels: two stacked panels (loss over LR), one shared x axis
/// meaning (step) so the schedule can be read against the loss it produced.
const SIZE: (u32, u32) = (1000, 700);

static FONT_REGISTERED: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Register the embedded font with plotters, once per process.
fn register_font() -> Result<()> {
    FONT_REGISTERED
        .get_or_init(|| {
            plotters::style::register_font(
                FONT,
                plotters::style::FontStyle::Normal,
                include_bytes!("../assets/fonts/DejaVuSansMono.ttf"),
            )
            .map_err(|_| "embedded curve font failed to parse".to_string())
        })
        .clone()
        .map_err(|e| anyhow!(e))
}

/// Where the curve lands: beside the adapter, sharing its stem
/// (`out/lora.safetensors` -> `out/lora.curve.png`). Derived from the adapter
/// path the trainer reported rather than re-derived from `output.name`, so a
/// name with dots or separators lands exactly where the adapter did.
pub fn curve_path(adapter: &Path) -> PathBuf {
    adapter.with_extension("curve.png")
}

/// One recorded optimization step.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    step: u64,
    loss: f32,
    lr: f64,
}

/// A step at which the run wrote a file.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Marker {
    step: u64,
    kind: MarkerKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum MarkerKind {
    Checkpoint,
    Sample,
}

impl MarkerKind {
    /// In drawing order: samples last, so both show at a shared step.
    const ALL: [Self; 2] = [Self::Checkpoint, Self::Sample];

    fn color(self) -> RGBColor {
        match self {
            Self::Checkpoint => RGBColor(230, 120, 0),
            Self::Sample => RGBColor(0, 150, 0),
        }
    }

    /// Fraction of the panel height the marker line spans, from the bottom.
    fn height(self) -> f64 {
        match self {
            Self::Checkpoint => 1.0,
            Self::Sample => 0.5,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Checkpoint => "orange: checkpoint",
            Self::Sample => "green: sample",
        }
    }
}

/// Accumulates the step series and writes the curve PNG at the end of a run.
#[derive(Debug)]
pub struct CurveRecorder {
    /// The adapter path from `Finished`; `None` until the run completes, so an
    /// aborted run (no `Finished`) writes no curve.
    adapter: Option<PathBuf>,
    points: Vec<Point>,
    markers: Vec<Marker>,
    log: StepLog,
}

impl CurveRecorder {
    /// An empty recorder for a run of `config`. Does no I/O.
    pub fn new(config: &TrainConfig) -> Self {
        Self {
            adapter: None,
            points: Vec::new(),
            markers: Vec::new(),
            log: StepLog::new(config),
        }
    }

    /// Number of steps recorded so far.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Feed one event. `Step`, `Checkpoint` and `Sample` are recorded, after
    /// any earlier runs' rows the log restores, and `Finished` remembers where
    /// the adapter went. Only the step log is written before
    /// [`finish`](Self::finish).
    pub fn observe(&mut self, event: &TrainEvent) {
        for row in self.log.record(event) {
            match row {
                Row::Step { step, loss, lr } => self.points.push(Point { step, loss, lr }),
                Row::Checkpoint { step } => self.mark(step, MarkerKind::Checkpoint),
                Row::Sample { step } => self.mark(step, MarkerKind::Sample),
            }
        }
        match event {
            TrainEvent::Step { step, loss, lr } => self.points.push(Point {
                step: *step,
                loss: *loss,
                lr: *lr,
            }),
            TrainEvent::Checkpoint { step, .. } => self.mark(*step, MarkerKind::Checkpoint),
            TrainEvent::Sample { step, .. } => self.mark(*step, MarkerKind::Sample),
            TrainEvent::Finished { adapter_path } => self.adapter = Some(adapter_path.clone()),
            _ => {}
        }
    }

    fn mark(&mut self, step: u64, kind: MarkerKind) {
        self.markers.push(Marker { step, kind });
    }

    /// Steps whose loss or lr is NaN/inf. They cannot be placed on an axis, so
    /// the plot omits them; a diverged run is exactly when the operator needs
    /// to be told rather than shown a curve that quietly stops.
    fn non_finite(&self) -> usize {
        self.points
            .iter()
            .filter(|p| !(p.loss.is_finite() && p.lr.is_finite()))
            .count()
    }

    /// Report the step log's problems and, if the run reached `Finished`, write
    /// the curve beside the adapter. A failure is logged and swallowed — the
    /// adapter already exists. Call this after the trainer returns (the
    /// progress bar is done by then).
    pub fn finish(&self) {
        for note in self.log.notes() {
            tracing::warn!("{note}");
        }
        let Some(adapter) = &self.adapter else {
            return;
        };
        // A run that had nothing left to train and no log to restore must not
        // replace an existing curve with empty axes.
        if self.points.is_empty() {
            return;
        }
        let path = curve_path(adapter);
        match self.write_to(&path) {
            Ok(()) => tracing::info!(path = %path.display(), "wrote loss/LR curve"),
            Err(err) => tracing::warn!(
                path = %path.display(),
                "could not write loss/LR curve (the adapter is unaffected): {err:#}"
            ),
        }
        let skipped = self.non_finite();
        if skipped > 0 {
            tracing::warn!(
                "{skipped} of {} steps had a non-finite loss or learning rate and are omitted from the curve",
                self.points.len()
            );
        }
    }

    /// Render the recorded series to the PNG at `path`.
    ///
    /// An empty series still produces a valid (axes-only) image rather than
    /// panicking on an empty range; non-finite values are skipped.
    pub fn write_to(&self, path: &Path) -> Result<()> {
        let root = BitMapBackend::new(path, SIZE).into_drawing_area();
        self.draw(&root)?;
        // `present` is where the PNG is actually encoded and written; the
        // drop-time flush swallows its error, so call it explicitly.
        root.present().map_err(plot_err)?;
        Ok(())
    }

    fn draw(&self, root: &DrawingArea<BitMapBackend<'_>, plotters::coord::Shift>) -> Result<()> {
        register_font()?;
        let finite: Vec<&Point> = self
            .points
            .iter()
            .filter(|p| p.loss.is_finite() && p.lr.is_finite())
            .collect();
        let xs: Vec<f64> = finite.iter().map(|p| p.step as f64).collect();
        let loss: Vec<f64> = finite.iter().map(|p| f64::from(p.loss)).collect();
        let lr: Vec<f64> = finite.iter().map(|p| p.lr).collect();

        // The key names only the marker kinds the run has.
        let keys: Vec<&str> = MarkerKind::ALL
            .into_iter()
            .filter(|kind| self.markers.iter().any(|m| m.kind == *kind))
            .map(MarkerKind::key)
            .collect();
        let title = if keys.is_empty() {
            "loss".to_string()
        } else {
            format!("loss ({})", keys.join(", "))
        };

        root.fill(&WHITE).map_err(plot_err)?;
        let (top, bottom) = root.split_vertically(SIZE.1 / 2);
        let markers = &self.markers;
        panel(&top, &title, &xs, &loss, markers, &BLUE, fmt_loss)?;
        panel(&bottom, "learning rate", &xs, &lr, markers, &RED, |v| {
            format!("{v:.2e}")
        })?;
        Ok(())
    }
}

/// plotters' backend errors are not `Send + Sync`; keep the message only.
fn plot_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow!("plot: {e}")
}

/// Loss tick label. Fixed-point is readable for ordinary losses but overflows
/// the label gutter for a diverged run (1e30) and collapses to `0.0000` for a
/// tiny one (1e-6), so those fall back to scientific notation.
fn fmt_loss(v: &f64) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e4).contains(&a) {
        format!("{v:.2e}")
    } else {
        format!("{v:.4}")
    }
}

/// `(lo, hi)` padded so a flat or single-value series still has a non-empty
/// y range (a constant LR is the common case until a schedule varies it).
fn padded(values: &[f64]) -> (f64, f64) {
    let (mut lo, mut hi) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    let span = hi - lo;
    let pad = if span > 0.0 {
        span * 0.05
    } else if hi != 0.0 {
        hi.abs() * 0.1
    } else {
        1.0
    };
    lo -= pad;
    hi += pad;
    (lo, hi)
}

/// One chart panel: a line (plus point markers, so a single step is visible)
/// of `ys` against `xs` in the given drawing area, over a vertical line per
/// run marker inside the x range.
fn panel(
    area: &DrawingArea<BitMapBackend<'_>, plotters::coord::Shift>,
    title: &str,
    xs: &[f64],
    ys: &[f64],
    markers: &[Marker],
    color: &RGBColor,
    fmt_y: impl Fn(&f64) -> String,
) -> Result<()> {
    // min/max, not first/last: nothing in the event contract forbids a step
    // sequence that is not strictly increasing, and a resumed run starts at
    // `resume_step + 1`, not 1.
    let (x_lo, x_hi) = match xs.iter().copied().reduce(f64::min) {
        Some(a) => {
            let b = xs.iter().copied().fold(a, f64::max);
            if b > a { (a, b) } else { (a, a + 1.0) }
        }
        None => (0.0, 1.0),
    };
    let (y_lo, y_hi) = padded(ys);

    let mut chart = ChartBuilder::on(area)
        .caption(title, (FONT, 20))
        .margin(10)
        .x_label_area_size(36)
        .y_label_area_size(90)
        .build_cartesian_2d(x_lo..x_hi, y_lo..y_hi)
        .map_err(plot_err)?;
    chart
        .configure_mesh()
        .x_desc("step")
        .x_label_formatter(&|v| format!("{v:.0}"))
        .y_label_formatter(&fmt_y)
        // Only the major grid: the default minor lines make a dense hatch.
        .light_line_style(TRANSPARENT)
        .label_style((FONT, 12))
        .axis_desc_style((FONT, 14))
        .draw()
        .map_err(plot_err)?;
    for kind in MarkerKind::ALL {
        let y_top = y_lo + (y_hi - y_lo) * kind.height();
        let lines = markers
            .iter()
            .filter(|m| m.kind == kind)
            .map(|m| m.step as f64)
            .filter(|x| (x_lo..=x_hi).contains(x))
            .map(|x| PathElement::new([(x, y_lo), (x, y_top)], kind.color()));
        chart.draw_series(lines).map_err(plot_err)?;
    }
    chart
        .draw_series(LineSeries::new(
            xs.iter().copied().zip(ys.iter().copied()),
            color.stroke_width(2),
        ))
        .map_err(plot_err)?;
    // A one-point series has no line to draw; markers keep it visible.
    if xs.len() <= 1 {
        chart
            .draw_series(
                xs.iter()
                    .zip(ys)
                    .map(|(&x, &y)| Circle::new((x, y), 4, color.filled())),
            )
            .map_err(plot_err)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const PNG_MAGIC: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    fn step(step: u64, loss: f32, lr: f64) -> TrainEvent {
        TrainEvent::Step { step, loss, lr }
    }

    fn finished_at(adapter: &Path) -> TrainEvent {
        TrainEvent::Finished {
            adapter_path: adapter.to_path_buf(),
        }
    }

    /// A recorder for a run named `run` into `dir`.
    fn recorder(dir: &Path) -> CurveRecorder {
        let mut config = TrainConfig::default();
        config.output.dir = dir.to_path_buf();
        config.output.name = "run".into();
        CurveRecorder::new(&config)
    }

    fn tmp() -> tempdir::Dir {
        tempdir::Dir::new()
    }

    /// Tiny scoped temp dir (no extra dev-dependency for one test helper).
    mod tempdir {
        use std::path::{Path, PathBuf};
        pub struct Dir(PathBuf);
        impl Dir {
            pub fn new() -> Self {
                let p = std::env::temp_dir().join(format!(
                    "loractl-plot-{}-{:?}",
                    std::process::id(),
                    std::thread::current().id()
                ));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).expect("create temp dir");
                Dir(p)
            }
            pub fn path(&self) -> &Path {
                &self.0
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    fn png(path: &Path) -> Vec<u8> {
        std::fs::read(path).expect("curve written")
    }

    #[test]
    fn curve_path_shares_the_adapter_stem() {
        assert_eq!(
            curve_path(Path::new("out/lora.safetensors")),
            PathBuf::from("out/lora.curve.png")
        );
        // A dotted name must not lose its tail to `with_extension`.
        assert_eq!(
            curve_path(Path::new("out/lora.v2.safetensors")),
            PathBuf::from("out/lora.v2.curve.png")
        );
    }

    #[test]
    fn finish_after_finished_writes_a_valid_nonempty_png() {
        let dir = tmp();
        let adapter = dir.path().join("run.safetensors");
        let mut rec = recorder(dir.path());
        for i in 1..=50u64 {
            rec.observe(&step(i, 2.0 / i as f32, 1e-4 * (1.0 - i as f64 / 60.0)));
        }
        assert_eq!(rec.len(), 50);
        rec.observe(&finished_at(&adapter));
        rec.finish();

        let bytes = png(&dir.path().join("run.curve.png"));
        assert!(bytes.len() > 1000, "suspiciously small: {}", bytes.len());
        assert_eq!(&bytes[..8], PNG_MAGIC);
    }

    #[test]
    fn observe_alone_writes_nothing_and_unfinished_runs_write_no_curve() {
        let dir = tmp();
        let mut rec = recorder(dir.path());
        rec.observe(&TrainEvent::Started { total_steps: 3 });
        rec.observe(&TrainEvent::Warning {
            message: "w".into(),
        });
        assert_eq!(rec.len(), 0);
        rec.observe(&step(1, 0.5, 1e-4));
        // No `Finished` (an aborted run): finish() is a no-op.
        rec.finish();
        // And even with `Finished`, observe() itself never touches the disk.
        rec.observe(&finished_at(&dir.path().join("a.safetensors")));
        assert!(!dir.path().join("a.curve.png").exists());
    }

    /// The curve of a resumed run covers the steps of the run it continues.
    #[test]
    fn a_resumed_run_plots_the_earlier_steps_too() {
        let dir = tmp();
        let mut first = recorder(dir.path());
        for i in 1..=4 {
            first.observe(&step(i, 1.0, 1e-4));
        }
        let mut resumed = recorder(dir.path());
        for i in 5..=6 {
            resumed.observe(&step(i, 1.0, 1e-4));
        }
        let steps: Vec<u64> = resumed.points.iter().map(|p| p.step).collect();
        assert_eq!(steps, [1, 2, 3, 4, 5, 6]);
    }

    /// Re-running a completed config trains no step. It must plot the logged
    /// ones, and without a log leave the existing curve alone.
    #[test]
    fn a_run_without_steps_does_not_blank_the_curve() {
        let dir = tmp();
        let finished = finished_at(&dir.path().join("run.safetensors"));
        let curve = dir.path().join("run.curve.png");

        std::fs::write(&curve, "earlier curve").unwrap();
        let mut rerun = recorder(dir.path());
        rerun.observe(&finished);
        rerun.finish();
        assert_eq!(png(&curve), b"earlier curve");

        let mut first = recorder(dir.path());
        for i in 1..=3 {
            first.observe(&step(i, 1.0, 1e-4));
        }
        let mut rerun = recorder(dir.path());
        rerun.observe(&finished);
        assert_eq!(rerun.len(), 3);
        rerun.finish();
        assert_eq!(&png(&curve)[..8], PNG_MAGIC);
    }

    #[test]
    fn an_unwritable_step_log_does_not_cost_the_curve() {
        let dir = tmp();
        let adapter = dir.path().join("run.safetensors");
        let mut rec = recorder(&dir.path().join("missing"));
        rec.observe(&step(1, 0.5, 1e-4));
        rec.observe(&step(2, 0.4, 1e-4));
        rec.observe(&finished_at(&adapter));
        rec.finish();
        assert_eq!(&png(&curve_path(&adapter))[..8], PNG_MAGIC);
        assert_eq!(rec.log.notes().len(), 1);
    }

    fn checkpoint(step: u64) -> TrainEvent {
        TrainEvent::Checkpoint {
            step,
            path: PathBuf::new(),
        }
    }

    fn sample(step: u64) -> TrainEvent {
        TrainEvent::Sample {
            step,
            path: PathBuf::new(),
        }
    }

    /// Render `rec` and return the `(x, pixels)` of every column of the top
    /// (loss) panel holding a vertical line of `kind`'s colour.
    fn marker_columns(rec: &CurveRecorder, kind: MarkerKind, panel: usize) -> Vec<(usize, usize)> {
        let (w, h) = (SIZE.0 as usize, SIZE.1 as usize);
        let mut buf = vec![0u8; w * h * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf, SIZE).into_drawing_area();
            rec.draw(&root).expect("render");
        }
        let RGBColor(r, g, b) = kind.color();
        (0..w)
            .map(|x| {
                let pixels = (panel * h / 2..(panel + 1) * h / 2)
                    .filter(|y| buf[(y * w + x) * 3..][..3] == [r, g, b])
                    .count();
                (x, pixels)
            })
            // Antialiased caption glyphs can hit the colour by chance.
            .filter(|&(_, pixels)| pixels > 50)
            .collect()
    }

    #[test]
    fn checkpoints_and_samples_are_marked_at_their_steps() {
        let dir = tmp();
        let mut rec = recorder(dir.path());
        for i in 1..=101 {
            rec.observe(&step(i, 1.0 / i as f32, 1e-4));
            match i {
                26 | 76 => rec.observe(&checkpoint(i)),
                51 => rec.observe(&sample(i)),
                _ => {}
            }
        }
        let checkpoints = marker_columns(&rec, MarkerKind::Checkpoint, 0);
        let samples = marker_columns(&rec, MarkerKind::Sample, 0);
        let [(a, tall), (c, _)] = checkpoints[..] else {
            panic!("two checkpoint lines, got {checkpoints:?}");
        };
        let [(b, short)] = samples[..] else {
            panic!("one sample line, got {samples:?}");
        };
        // Steps 26, 51 and 76 are evenly spaced, to a pixel of rounding.
        assert!(a < b && b < c, "{a} {b} {c}");
        assert!((b - a).abs_diff(c - b) <= 1, "{a} {b} {c}");
        assert!(tall > 200 && short > 100 && short < tall, "{tall} {short}");
        // The learning-rate panel carries the same marks, to a pixel of rounding.
        for (kind, loss) in [
            (MarkerKind::Checkpoint, &checkpoints),
            (MarkerKind::Sample, &samples),
        ] {
            let lr = marker_columns(&rec, kind, 1);
            assert_eq!(lr.len(), loss.len(), "{lr:?} {loss:?}");
            for ((x, _), (y, _)) in lr.iter().zip(loss) {
                assert!(x.abs_diff(*y) <= 1, "{lr:?} {loss:?}");
            }
        }
    }

    #[test]
    fn a_checkpoint_and_a_sample_at_one_step_are_both_visible() {
        let dir = tmp();
        let mut rec = recorder(dir.path());
        for i in 1..=9 {
            rec.observe(&step(i, 1.0, 1e-4));
        }
        rec.observe(&checkpoint(4));
        rec.observe(&sample(4));
        let [(c, _)] = marker_columns(&rec, MarkerKind::Checkpoint, 0)[..] else {
            panic!("no checkpoint line");
        };
        let [(s, _)] = marker_columns(&rec, MarkerKind::Sample, 0)[..] else {
            panic!("no sample line");
        };
        assert_eq!(c, s);
    }

    /// No marker at all, and one whose step is outside the plotted range
    /// because the steps around it were not finite.
    #[test]
    fn a_marker_outside_the_plotted_range_is_not_drawn() {
        let dir = tmp();
        let mut rec = recorder(dir.path());
        for i in 1..=10 {
            rec.observe(&step(i, 1.0, 1e-4));
        }
        for kind in MarkerKind::ALL {
            assert_eq!(marker_columns(&rec, kind, 0), []);
        }
        rec.observe(&step(11, f32::NAN, 1e-4));
        rec.observe(&checkpoint(11));
        assert_eq!(marker_columns(&rec, MarkerKind::Checkpoint, 0), []);
    }

    #[test]
    fn a_resumed_run_restores_the_markers_before_its_first_step() {
        let dir = tmp();
        let mut first = recorder(dir.path());
        for i in 1..=8 {
            first.observe(&step(i, 1.0, 1e-4));
            if i % 4 == 0 {
                first.observe(&checkpoint(i));
                first.observe(&sample(i));
            }
        }
        let mut resumed = recorder(dir.path());
        resumed.observe(&step(5, 1.0, 1e-4));
        let restored = MarkerKind::ALL.map(|kind| Marker { step: 4, kind });
        assert_eq!(resumed.markers, restored);
    }

    #[test]
    fn empty_series_does_not_panic_and_still_yields_a_png() {
        let dir = tmp();
        let path = dir.path().join("empty.curve.png");
        recorder(dir.path())
            .write_to(&path)
            .expect("empty series renders");
        assert_eq!(&png(&path)[..8], PNG_MAGIC);
    }

    #[test]
    fn single_point_and_constant_series_do_not_panic() {
        let dir = tmp();
        let one = dir.path().join("one.curve.png");
        let mut rec = recorder(dir.path());
        rec.observe(&step(1, 0.5, 1e-4));
        rec.write_to(&one).expect("single point renders");
        assert_eq!(&png(&one)[..8], PNG_MAGIC);

        // Flat loss and flat LR: a degenerate y range must be padded, not
        // handed to plotters as an empty interval.
        let flat = dir.path().join("flat.curve.png");
        let mut rec = recorder(dir.path());
        for i in 1..=5 {
            rec.observe(&step(i, 1.0, 1e-4));
        }
        rec.write_to(&flat).expect("flat series renders");
        assert_eq!(&png(&flat)[..8], PNG_MAGIC);
    }

    #[test]
    fn resumed_and_out_of_order_steps_render() {
        let dir = tmp();
        let path = dir.path().join("resume.curve.png");
        let mut rec = recorder(dir.path());
        // A resumed run starts mid-count; a (contract-legal) non-monotonic
        // sequence must not collapse the x range to first..last.
        for s in [501, 502, 503, 700, 650, 600] {
            rec.observe(&step(s, 1.0 / s as f32, 1e-4));
        }
        rec.write_to(&path).expect("resumed series renders");
        assert_eq!(&png(&path)[..8], PNG_MAGIC);
    }

    #[test]
    fn extreme_losses_render() {
        let dir = tmp();
        let path = dir.path().join("extreme.curve.png");
        let mut rec = recorder(dir.path());
        rec.observe(&step(1, 1e-9, 1e-4));
        rec.observe(&step(2, 3.0e38, 1e-4));
        rec.write_to(&path).expect("extreme magnitudes render");
        assert_eq!(&png(&path)[..8], PNG_MAGIC);
    }

    #[test]
    fn non_finite_points_are_skipped_and_counted() {
        let dir = tmp();
        let path = dir.path().join("nan.curve.png");
        let mut rec = recorder(dir.path());
        rec.observe(&step(1, f32::NAN, 1e-4));
        rec.observe(&step(2, 0.4, 1e-4));
        rec.observe(&step(3, f32::INFINITY, 1e-4));
        rec.observe(&step(4, 0.3, f64::NAN));
        assert_eq!(rec.non_finite(), 3);
        rec.write_to(&path).expect("non-finite values are filtered");
        assert_eq!(&png(&path)[..8], PNG_MAGIC);

        // Entirely non-finite (a run that diverged on step 1) still renders.
        let mut all = recorder(dir.path());
        all.observe(&step(1, f32::NAN, 1e-4));
        all.write_to(&dir.path().join("all.curve.png"))
            .expect("all-NaN series renders axes only");
    }

    #[test]
    fn unwritable_destination_is_an_error_and_finish_swallows_it() {
        let dir = tmp();
        // The parent directory does not exist, so the PNG cannot be created.
        let adapter = dir
            .path()
            .join("missing")
            .join("nested")
            .join("run.safetensors");
        let mut rec = recorder(dir.path());
        rec.observe(&step(1, 0.5, 1e-4));
        assert!(
            rec.write_to(&curve_path(&adapter)).is_err(),
            "write must report the failure"
        );
        // The run-facing path must not panic or propagate.
        rec.observe(&finished_at(&adapter));
        rec.finish();
        assert!(!curve_path(&adapter).exists());
    }

    #[test]
    fn loss_labels_stay_short_at_both_extremes() {
        assert_eq!(fmt_loss(&0.0), "0.0000");
        assert_eq!(fmt_loss(&0.1234), "0.1234");
        assert_eq!(fmt_loss(&1e-6), "1.00e-6");
        assert_eq!(fmt_loss(&1e30), "1.00e30");
        assert_eq!(fmt_loss(&-2.5), "-2.5000");
    }

    #[test]
    fn padded_range_is_never_empty() {
        for vals in [
            &[][..],
            &[0.0][..],
            &[3.0][..],
            &[1.0, 1.0][..],
            &[1.0, 2.0][..],
        ] {
            let (lo, hi) = padded(vals);
            assert!(hi > lo, "{vals:?} -> ({lo}, {hi})");
        }
    }
}

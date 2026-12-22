//! The `plot` feature's wiring in `loractl train`, through the real binary:
//! the recorder must be fed the run's events and finished after it.
#![cfg(feature = "plot")]

use std::path::{Path, PathBuf};
use std::process::Command;

const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";

/// A temp `output.dir`, removed on drop.
struct OutDir(PathBuf);

impl OutDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("loractl-plot-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for OutDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Train the synthetic demo for four steps into `dir`; returns the adapter
/// path the command printed.
fn train(dir: &Path) -> PathBuf {
    let config = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/examples/lora.yaml"
    );
    let out = Command::new(env!("CARGO_BIN_EXE_loractl"))
        .args(["train", config, "--steps", "4"])
        .env_remove("RUST_LOG")
        .env("LORACTL_OUTPUT__DIR", dir)
        .env("LORACTL_OUTPUT__CHECKPOINT_EVERY", "2")
        .env("LORACTL_OUTPUT__SAMPLE_EVERY", "2")
        .output()
        .expect("run `loractl train`");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "train failed:\n{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("adapter: "))
        .unwrap_or_else(|| panic!("no adapter line in:\n{stdout}"))
        .into()
}

#[test]
fn train_writes_the_curve_beside_the_adapter_it_reports() {
    let out = OutDir::new("curve");
    let adapter = train(&out.0);
    assert!(adapter.is_file());
    let png = std::fs::read(adapter.with_extension("curve.png")).expect("curve written");
    assert!(png.starts_with(PNG_MAGIC));
}

/// The step log gets every step, checkpoint and sample, and a second fresh run
/// into the same directory replaces it.
#[test]
fn train_logs_its_events_and_a_fresh_run_starts_the_log_over() {
    let out = OutDir::new("log");
    for _ in 0..2 {
        let adapter = train(&out.0);
        let log = std::fs::read_to_string(adapter.with_extension("steps.jsonl")).expect("log");
        let rows: Vec<(String, u64)> = log
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).expect("a JSON line"))
            .map(|v| {
                (
                    v["type"].as_str().unwrap().to_string(),
                    v["step"].as_u64().unwrap(),
                )
            })
            .collect();
        for (kind, want) in [
            ("step", vec![1, 2, 3, 4]),
            ("checkpoint", vec![2, 4]),
            ("sample", vec![2, 4]),
        ] {
            let got: Vec<u64> = rows.iter().filter(|r| r.0 == kind).map(|r| r.1).collect();
            assert_eq!(got, want, "{kind} rows in:\n{log}");
        }
    }
}

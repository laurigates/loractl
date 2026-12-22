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

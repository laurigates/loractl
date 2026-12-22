//! `loractl cache prune`: the CLI's own deletion loop. Which files count as
//! stale is covered by core's `dataset_pipeline.rs`.

use std::path::Path;
use std::process::Command;

/// A valid 1×1 PNG.
const PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x60, 0x60, 0x00,
    0x00, 0x00, 0x04, 0x00, 0x01, 0xf6, 0x17, 0x38, 0x55, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

fn prune(dataset: &Path, extra: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_loractl"))
        .args(["cache", "prune"])
        .arg(dataset)
        .args(extra)
        .output()
        .expect("run `loractl cache prune`");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn prune_deletes_only_stale_entries_and_dry_run_deletes_nothing() {
    let dir = std::env::temp_dir().join(format!("loractl-cli-prune-{}", std::process::id()));
    let cache = dir.join(".loractl-cache");
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::write(dir.join("a.png"), PNG).unwrap();
    // No caption file, so the live entry carries the empty string's hash.
    let live = cache.join("a.e3b0c44298fc1c14.fp-1.cond.safetensors");
    let stale = cache.join("a.0000000000000000.fp-1.cond.safetensors");
    std::fs::write(&live, "live").unwrap();
    std::fs::write(&stale, "stale").unwrap();

    let listed = prune(&dir, &["--dry-run"]);
    assert!(listed.contains("would delete 1 stale"), "{listed}");
    assert!(listed.contains(stale.to_str().unwrap()), "{listed}");
    assert!(stale.exists(), "--dry-run must not delete");

    let deleted = prune(&dir, &[]);
    assert!(deleted.contains("deleted 1 stale"), "{deleted}");
    assert!(!stale.exists());
    assert!(live.exists());
    assert!(dir.join("a.png").exists());

    std::fs::remove_dir_all(&dir).ok();
}

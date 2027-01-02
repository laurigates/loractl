//! No code in the workspace takes burn's default device.
//!
//! `Device::default()` means the best backend compiled into the binary (CUDA
//! first), without autodiff, whatever `compute.backend` says. It satisfies every
//! `&Device` argument, so using it by mistake compiles, and the run trains on
//! the wrong backend or without gradients.

use regex::Regex;
use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a readable source tree") {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs") {
            found.push(path);
        }
    }
}

/// The ways to write a defaulted device. `Default::default()` is allowed as a
/// field value (`..Default::default()`, `name: Default::default()`), where the
/// types in this workspace are configs.
fn defaulted_device() -> Regex {
    Regex::new(concat!(
        r"\bDevice::default\(\)",
        r"|&\s*(?:mut\s+)?Default::default\(\)",
        r"|[(,]\s*Default::default\(\)",
        r"|^\s*Default::default\(\),",
        r"|\blet\s+(?:mut\s+)?\w*[Dd]evice\w*\s*(?::[^=]*)?=\s*Default::default\(\)",
    ))
    .unwrap()
}

#[test]
fn no_source_file_defaults_a_device() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    rust_files(crates, &mut files);
    assert!(files.len() > 60, "only {} files scanned", files.len());

    let pattern = defaulted_device();
    let mut hits = Vec::new();
    for file in files {
        if file.file_name().is_some_and(|n| n == "device_defaults.rs") {
            continue;
        }
        let source = std::fs::read_to_string(&file).unwrap();
        for (i, line) in source.lines().enumerate() {
            let code = line.trim_start();
            if !code.starts_with("//") && pattern.is_match(line) {
                hits.push(format!("{}:{}: {code}", file.display(), i + 1));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "use compute::resolve_device or cpu_device instead of a default:\n{}",
        hits.join("\n")
    );
}

#[test]
fn the_pattern_sees_each_spelling_and_leaves_configs_alone() {
    let pattern = defaulted_device();
    for bad in [
        "let d = Device::default();",
        "Tensor::<2>::ones([1, 1], &Default::default());",
        "encode_phase(&config, Default::default(), sink)",
        "init(Default::default())",
        "            Default::default(),",
        "let device = Default::default();",
        "let mut base_device: Device = Default::default();",
    ] {
        assert!(pattern.is_match(bad), "missed: {bad}");
    }
    for fine in [
        "        ..Default::default()",
        "    resume: Default::default(),",
        "let config = ComputeConfig::default();",
    ] {
        assert!(!pattern.is_match(fine), "false hit: {fine}");
    }
}

/// burn's `Tensor::cat` hides a piece whose GPU work failed (`compute::cat`
/// explains why), so the training forward and the batch it reads must not use it.
#[test]
fn the_model_joins_tensors_without_hiding_a_failure() {
    for path in ["src/mmdit.rs", "src/h3_dit.rs", "src/dataset.rs"] {
        let src = std::fs::read_to_string(path).expect("a training source");
        assert!(
            src.contains("cat("),
            "{path}: the pattern still matches something"
        );
        assert!(
            !src.contains("Tensor::cat("),
            "{path}: use crate::compute::cat"
        );
    }
}

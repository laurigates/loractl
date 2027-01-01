//! `loractl train FOLDER`, with the config next to the images, and
//! `--caption-with`, which captions them first. Runs the diffusion trainer on
//! core's tiny Krea 2 fixture.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../loractl-core/tests/fixtures"
);

struct Fixture {
    root: PathBuf,
    images: PathBuf,
    captioner: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl Fixture {
    /// A folder of two images, `fox` captioned by hand and `sky` not, with a
    /// config that names no dataset. The captioner logs its call, then runs
    /// `script`.
    fn new(tag: &str, script: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("loractl-folder-{tag}-{}", std::process::id()));
        let images = root.join("images");
        std::fs::create_dir_all(&images).unwrap();
        for image in ["fox.png", "sky.png"] {
            std::fs::copy(
                Path::new(FIXTURES).join("dataset-tiny").join(image),
                images.join(image),
            )
            .unwrap();
        }
        std::fs::write(images.join("fox.txt"), "by hand").unwrap();
        std::fs::write(
            images.join("run.yaml"),
            format!(
                "steps: 1\n\
                 task: flow-matching\n\
                 model:\n  base: {FIXTURES}/tiny-krea2\n  variant: tiny-krea2\n\
                 dataset:\n  resolution: 32\n\
                 lora:\n  rank: 2\n  targets:\n    - pattern: 'blocks\\.'\n\
                 output:\n  dir: {}\n\
                 metadata:\n  trigger_words: [sks sky, other]\n",
                root.join("out").display()
            ),
        )
        .unwrap();
        let captioner = root.join("captioner");
        std::fs::write(
            &captioner,
            format!("#!/bin/sh\necho called >> \"$0.calls\"\n{script}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&captioner, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self {
            root,
            images,
            captioner,
        }
    }

    /// `loractl -q train CONFIG [ARGS]...` from inside the image folder.
    fn train(&self, config: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_loractl"))
            .current_dir(&self.images)
            .args(["-q", "train", config])
            .args(args)
            .env_remove("RUST_LOG")
            .output()
            .expect("run `loractl train`")
    }

    fn captioner(&self) -> &str {
        self.captioner.to_str().unwrap()
    }
}

#[test]
fn a_folder_is_captioned_then_trained_on() {
    let run = Fixture::new("ok", r#"echo "$1 clouds""#);
    let output = run.train(".", &["--caption-with", run.captioner(), "--", "grey"]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");

    let caption = |name: &str| std::fs::read_to_string(run.images.join(name)).unwrap();
    assert_eq!(caption("fox.txt"), "by hand");
    assert_eq!(caption("sky.txt"), "sks sky, grey clouds\n");
    assert!(stderr.contains("2 images, 2 captioned"), "{stderr}");

    let adapter = run.root.join("out/lora.safetensors");
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("adapter: {}\n", adapter.display()),
        "stdout carries the adapter path only"
    );
    // The header names the folder and counts the tags training read.
    let metadata = loractl_core::read_metadata(&adapter).unwrap();
    let tags: serde_json::Value =
        serde_json::from_str(metadata.get("ss_tag_frequency").unwrap()).unwrap();
    assert_eq!(
        tags,
        serde_json::json!({"images": {"by hand": 1, "sks sky": 1, "grey clouds": 1}})
    );
}

/// The captioner follows `dataset.path`, not the config's own folder.
#[test]
fn a_config_elsewhere_captions_its_dataset() {
    let run = Fixture::new("elsewhere", "echo clouds");
    let inside = run.images.join("run.yaml");
    let yaml = std::fs::read_to_string(&inside).unwrap();
    let path = format!("dataset:\n  path: {}\n", run.images.display());
    std::fs::write(run.root.join("run.yaml"), yaml.replace("dataset:\n", &path)).unwrap();
    std::fs::remove_file(inside).unwrap();

    let output = run.train("../run.yaml", &["--caption-with", run.captioner()]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    let caption = std::fs::read_to_string(run.images.join("sky.txt")).unwrap();
    assert_eq!(caption, "sks sky, clouds\n");
}

#[test]
fn a_failed_caption_stops_before_training() {
    let run = Fixture::new("fail", "echo no vision >&2; exit 3");
    let output = run.train(".", &["--caption-with", run.captioner()]);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    for part in ["training was not started", "sky.png", "no vision"] {
        assert!(stderr.contains(part), "{stderr}");
    }
    assert!(!run.root.join("out").exists());
}

#[test]
fn a_config_the_trainer_refuses_is_reported_before_captioning() {
    let run = Fixture::new("refused", "echo clouds");
    let output = run.train(
        ".",
        &[
            "--task",
            "classification",
            "--caption-with",
            run.captioner(),
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("flow-matching"), "{stderr}");
    assert!(!run.root.join("captioner.calls").exists());
    assert!(!run.images.join("sky.txt").exists());
}

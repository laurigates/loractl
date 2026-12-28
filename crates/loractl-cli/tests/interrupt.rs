//! Ctrl-C on `loractl train`: the run stops between steps, saves a checkpoint
//! and exits with 130.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Kills the run if the test fails before it has ended.
struct Running(Option<Child>);

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn checkpoints(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .filter(|name| name.starts_with("checkpoint-") && name.ends_with(".safetensors"))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn ctrl_c_saves_a_checkpoint_and_exits_130() {
    let dir =
        TempDir(std::env::temp_dir().join(format!("loractl-interrupt-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let out = dir.0.join("out");
    let config = dir.0.join("run.yaml");
    std::fs::write(
        &config,
        format!(
            "steps: 100000000\nmodel:\n  base: synthetic\nlora: {{}}\ndataset:\n  path: unused\n\
             output:\n  dir: {}\n  checkpoint_every: 50\n",
            out.display()
        ),
    )
    .unwrap();

    let mut running = Running(Some(
        Command::new(env!("CARGO_BIN_EXE_loractl"))
            .arg("train")
            .arg(&config)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn loractl"),
    ));
    wait_for("the first checkpoint", || !checkpoints(&out).is_empty());

    let child = running.0.as_mut().unwrap();
    let sent = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("run kill");
    assert!(sent.success());
    wait_for("the run to end", || child.try_wait().unwrap().is_some());

    let output = running.0.take().unwrap().wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(130), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("adapter:"), "nothing finished: {stdout}");
    let saved = stderr
        .lines()
        .find_map(|line| line.split_once("; saved "))
        .unwrap_or_else(|| panic!("no checkpoint named in: {stderr}"))
        .1;
    assert!(Path::new(saved).is_file(), "{saved}");
}

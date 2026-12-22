//! `loractl captions check`, end to end over a real folder.

use std::process::Command;

#[test]
fn check_reports_every_kind_of_finding() {
    let dir = std::env::temp_dir().join(format!("loractl-cli-captions-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // The check reads names and captions only, so the images can be empty.
    for (image, caption) in [
        ("a.png", Some("sks woman with tight braids, outdoors")),
        ("b.JPG", Some("sks woman with tight braids at a desk")),
        ("c.png", Some("SKS woman, tight braids")),
        ("d.png", Some("a woman with tight braids")),
        ("e.png", Some("  \n")),
        ("f.png", None),
        ("g.webp", Some("sks woman")),
    ] {
        let path = dir.join(image);
        std::fs::write(&path, "").unwrap();
        if let Some(caption) = caption {
            std::fs::write(path.with_extension("txt"), caption).unwrap();
        }
    }
    std::fs::write(dir.join("typo.txt"), "sks woman").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_loractl"))
        .args(["captions", "check"])
        .arg(&dir)
        .args(["--trigger-word", "sks woman"])
        .output()
        .expect("run `loractl captions check`");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let path = |name: &str| dir.join(name).display().to_string();
    let expected = format!(
        "6 images, 4 captioned\n\
         \nno caption file (trains unconditioned): 1\n  {}\n\
         \nempty caption (trains unconditioned): 1\n  {}\n\
         \ncaption without a trigger word: 1\n  {}\n\
         \nimage format training skips: 1\n  {}\n\
         \ncaption file with no image: 1\n  {}\n\
         \nin nearly every caption, so hard to separate from the subject:\n  4/4  tight braids\n",
        path("f.png"),
        path("e.png"),
        path("d.png"),
        path("g.webp"),
        path("typo.txt"),
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_folder_of_only_skipped_formats_is_reported_and_an_empty_one_is_an_error() {
    let dir = std::env::temp_dir().join(format!("loractl-cli-webp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let check = || {
        Command::new(env!("CARGO_BIN_EXE_loractl"))
            .args(["captions", "check"])
            .arg(&dir)
            .output()
            .expect("run `loractl captions check`")
    };
    assert!(!check().status.success());

    std::fs::write(dir.join("a.webp"), "").unwrap();
    let output = check();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("0 images, 0 captioned\n"), "{stdout}");
    assert!(stdout.contains("a.webp"), "{stdout}");

    std::fs::remove_dir_all(&dir).ok();
}

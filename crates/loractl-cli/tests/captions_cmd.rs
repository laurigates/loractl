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
        (
            "h.png",
            Some("sks woman, I can't provide a caption for this image."),
        ),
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
        "7 images, 5 captioned\n\
         \nno caption file (trains unconditioned): 1\n  {}\n\
         \nempty caption (trains unconditioned): 1\n  {}\n\
         \nreply from the captioner, not a caption: 1\n  {}\n\
         \ncaption without a trigger word: 1\n  {}\n\
         \nimage format training skips: 1\n  {}\n\
         \ncaption file with no image: 1\n  {}\n\
         \nin nearly every caption, so hard to separate from the subject:\n  4/5  tight braids\n",
        path("f.png"),
        path("e.png"),
        path("h.png"),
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

#[cfg(unix)]
mod draft {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};

    /// A dataset of empty `images`, plus a captioner running `script`.
    fn fixture(tag: &str, images: &[&str], script: &str) -> (PathBuf, PathBuf) {
        let root =
            std::env::temp_dir().join(format!("loractl-cli-draft-{tag}-{}", std::process::id()));
        let dataset = root.join("data set");
        std::fs::create_dir_all(&dataset).unwrap();
        for image in images {
            std::fs::write(dataset.join(image), "").unwrap();
        }
        let captioner = root.join("captioner");
        std::fs::write(&captioner, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&captioner, std::fs::Permissions::from_mode(0o755)).unwrap();
        (dataset, captioner)
    }

    fn draft(dataset: &Path, captioner: &Path, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_loractl"))
            .args(["captions", "draft"])
            .arg(dataset)
            .arg("--with")
            .arg(captioner)
            .args(args)
            .output()
            .expect("run `loractl captions draft`")
    }

    fn read(dataset: &Path, name: &str) -> String {
        std::fs::read_to_string(dataset.join(name)).unwrap()
    }

    #[test]
    fn it_captions_only_images_without_a_file_and_passes_arguments_through() {
        let (dataset, captioner) = fixture(
            "ok",
            &["a.png", "b.png", "c.png"],
            r#"echo "$1 $2"; basename "$3""#,
        );
        std::fs::write(dataset.join("a.txt"), "mine").unwrap();
        std::fs::write(dataset.join("b.txt"), "").unwrap();

        let output = draft(
            &dataset,
            &captioner,
            &["--trigger-word", "sks woman", "--", "--style", "two words"],
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read(&dataset, "a.txt"), "mine");
        assert_eq!(read(&dataset, "b.txt"), "", "an empty caption is a choice");
        assert_eq!(
            read(&dataset, "c.txt"),
            "sks woman, --style two words c.png\n"
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("3 images, 2 captioned"), "{stdout}");
        assert!(
            stdout.contains("caption without a trigger word: 1"),
            "{stdout}"
        );
        std::fs::remove_dir_all(dataset.parent().unwrap()).ok();
    }

    #[test]
    fn a_failed_image_is_skipped_reported_last_and_logged() {
        for (tag, on_b, reason) in [
            (
                "fail",
                "echo partial; echo loading >&2; echo no vision >&2; exit 3",
                "exit status: 3: no vision",
            ),
            ("silent", "exit 0", "captioner printed nothing"),
            (
                "refusal",
                "echo \"I can't provide a caption for this image.\"; exit 0",
                "captioner sent a reply, not a caption: I can't provide a caption for this image.",
            ),
        ] {
            let (dataset, captioner) = fixture(
                tag,
                &["a.png", "b.png", "c.png"],
                &format!("case \"$1\" in *b.png) {on_b};; esac\necho ok"),
            );
            let output = draft(&dataset, &captioner, &[]);
            assert!(!output.status.success());
            assert_eq!(read(&dataset, "a.txt"), "ok\n");
            assert!(!dataset.join("b.txt").exists());
            assert_eq!(read(&dataset, "c.txt"), "ok\n");

            let failure = format!("{}: {reason}", dataset.join("b.png").display());
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.contains("failed on 1 of 3 images"), "{stderr}");
            assert!(stderr.trim_end().ends_with(&failure), "{stderr}");
            let log = read(&dataset, "captions-draft.log");
            assert!(log.contains(&failure), "{log}");
            assert_eq!(log.contains("loading\nno vision\n"), tag == "fail", "{log}");

            // Only the failed image is tried again, and the log is kept.
            std::fs::write(&captioner, "#!/bin/sh\necho retried\n").unwrap();
            assert!(draft(&dataset, &captioner, &[]).status.success());
            assert_eq!(read(&dataset, "a.txt"), "ok\n");
            assert_eq!(read(&dataset, "b.txt"), "retried\n");
            assert_eq!(read(&dataset, "captions-draft.log"), log);
            std::fs::remove_dir_all(dataset.parent().unwrap()).ok();
        }
    }

    #[test]
    fn a_captioner_that_cannot_be_run_stops_the_run() {
        let (dataset, captioner) = fixture("absent", &["a.png", "b.png"], "");
        std::fs::remove_file(&captioner).unwrap();
        let output = draft(&dataset, &captioner, &[]);
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("running captioner"), "{stderr}");
        assert!(!dataset.join("captions-draft.log").exists());
        std::fs::remove_dir_all(dataset.parent().unwrap()).ok();
    }

    /// Answer one HTTP request with `status` and `body`; returns the API URL.
    fn answer_once(status: &'static str, body: &'static str) -> String {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", server.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut request = BufReader::new(server.accept().unwrap().0);
            let mut length = 0;
            loop {
                let mut line = String::new();
                request.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
                if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
            }
            request.read_exact(&mut vec![0; length]).unwrap();
            write!(
                request.get_mut(),
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        url
    }

    fn draft_with_openai(tag: &str, url: String) -> (PathBuf, Output) {
        let (dataset, _) = fixture(tag, &["a.png"], "");
        let output = Command::new(env!("CARGO_BIN_EXE_loractl"))
            .args(["captions", "draft"])
            .arg(&dataset)
            .arg("--with")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../scripts/caption-openai.py"
            ))
            .env("CAPTION_MODEL", "any")
            .env("CAPTION_API_URL", url)
            .env("no_proxy", "127.0.0.1")
            .output()
            .expect("run `loractl captions draft`");
        (dataset, output)
    }

    #[test]
    fn the_openai_captioner_says_why_there_is_no_caption() {
        for (tag, status, body, reason) in [
            (
                "openai-400",
                "400 Bad Request",
                r#"{"error":{"message":"this model does not support images"}}"#,
                r#": {"error":{"message":"this model does not support images"}}"#,
            ),
            (
                "openai-refusal",
                "200 OK",
                r#"{"choices":[{"finish_reason":"stop","message":{"content":null,"refusal":"not this one"}}]}"#,
                "the model refused: not this one",
            ),
            (
                "openai-filter",
                "200 OK",
                r#"{"choices":[{"finish_reason":"content_filter","message":{"content":"red co"}}]}"#,
                "incomplete reply (finish_reason: content_filter)",
            ),
            (
                "openai-length",
                "200 OK",
                r#"{"choices":[{"finish_reason":"length","message":{"content":"red co"}}]}"#,
                "incomplete reply (finish_reason: length)",
            ),
            (
                "openai-null",
                "200 OK",
                r#"{"choices":[{"finish_reason":"stop","message":{"content":null}}]}"#,
                "the reply has no text",
            ),
        ] {
            let (dataset, output) = draft_with_openai(tag, answer_once(status, body));
            assert!(!output.status.success(), "{tag}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.trim_end().ends_with(reason), "{tag}: {stderr}");
            assert!(!stderr.contains("Traceback"), "{tag}: {stderr}");
            assert!(!dataset.join("a.txt").exists(), "{tag}");
            std::fs::remove_dir_all(dataset.parent().unwrap()).ok();
        }
    }

    #[test]
    fn the_openai_captioner_prints_the_reply() {
        let body = r#"{"choices":[{"finish_reason":"stop","message":{"content":"red coat","refusal":null}}]}"#;
        let (dataset, output) = draft_with_openai("openai-ok", answer_once("200 OK", body));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read(&dataset, "a.txt"), "red coat\n");
        std::fs::remove_dir_all(dataset.parent().unwrap()).ok();
    }
}

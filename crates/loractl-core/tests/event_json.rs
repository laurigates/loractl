//! Golden test pinning the `TrainEvent` wire schema byte-for-byte.
//!
//! These strings are the canonical JSON contract consumed by any renderer
//! that serializes events (the M5 HTTP/SSE API) and are reproduced verbatim
//! in `docs/api/events.md` — if this test and that doc ever disagree, the
//! doc has drifted.

use std::path::PathBuf;

use loractl_core::{PhaseCounters, PhaseName, TrainEvent};

#[test]
fn train_event_wire_shapes() {
    let cases: Vec<(TrainEvent, &str)> = vec![
        (
            TrainEvent::Started { total_steps: 1000 },
            r#"{"type":"started","total_steps":1000}"#,
        ),
        (
            TrainEvent::Phase {
                name: PhaseName::Load,
                detail: "MMDiT (13.1 GiB)".to_string(),
                counters: None,
            },
            r#"{"type":"phase","name":"load","detail":"MMDiT (13.1 GiB)"}"#,
        ),
        (
            TrainEvent::Phase {
                name: PhaseName::Encode,
                detail: "caching latents".to_string(),
                counters: Some(PhaseCounters::new(3, 40)),
            },
            r#"{"type":"phase","name":"encode","detail":"caching latents","done":3,"total":40}"#,
        ),
        (
            TrainEvent::Step {
                step: 42,
                loss: 1.2345,
                lr: 0.0001,
            },
            r#"{"type":"step","step":42,"loss":1.2345,"lr":0.0001}"#,
        ),
        (
            TrainEvent::Checkpoint {
                step: 250,
                path: PathBuf::from("output/checkpoint-250.safetensors"),
            },
            r#"{"type":"checkpoint","step":250,"path":"output/checkpoint-250.safetensors"}"#,
        ),
        (
            TrainEvent::Sample {
                step: 500,
                path: PathBuf::from("output/sample-500.png"),
            },
            r#"{"type":"sample","step":500,"path":"output/sample-500.png"}"#,
        ),
        (
            TrainEvent::Warning {
                message: "lr clipped".to_string(),
            },
            r#"{"type":"warning","message":"lr clipped"}"#,
        ),
        (
            TrainEvent::Stopped {
                step: 420,
                checkpoint: Some(PathBuf::from("output/checkpoint-420.safetensors")),
            },
            r#"{"type":"stopped","step":420,"checkpoint":"output/checkpoint-420.safetensors"}"#,
        ),
        (
            TrainEvent::Stopped {
                step: 0,
                checkpoint: None,
            },
            r#"{"type":"stopped","step":0,"checkpoint":null}"#,
        ),
        (
            TrainEvent::Finished {
                adapter_path: PathBuf::from("output/lora.safetensors"),
            },
            r#"{"type":"finished","adapter_path":"output/lora.safetensors"}"#,
        ),
    ];

    for (event, expected) in cases {
        let actual = serde_json::to_string(&event).expect("TrainEvent must serialize");
        assert_eq!(actual, expected, "wire shape drifted for {event:?}");
    }
}

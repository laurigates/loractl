//! Explicit, lossless resume on the diffusion path (#180) — offline, ndarray,
//! against the checked-in tiny Krea 2 bundle.
//!
//! The *headline* acceptance case (train N, stop, continue) and the
//! rank-mismatch refusal are asserted where the issue asked for them, on the
//! existing int8 e2e (`tests/quant_trainer.rs`) and the fp32 e2e
//! (`tests/diffusion_trainer.rs`), rather than duplicated here. What this file
//! adds is everything those two cannot reach without becoming something else:
//! the optimizer sidecar's *effect*, the three provenance states the
//! `__metadata__` header can express, the corrupt-source refusal, and the
//! recorded decision that the synthetic path does not resume.
//!
//! Every assertion here is about a *trajectory*, never about a file existing:
//! a sidecar that is written and then ignored is precisely the failure this
//! feature is meant to be immune to, and "the file is there" cannot see it.

use loractl_core::config::{
    DatasetConfig, LoraConfig, ModelConfig, ModelVariant, OptimConfig, OutputConfig, TargetSpec,
    TaskKind,
};
use loractl_core::{
    BurnTrainer, DiffusionTrainer, PhaseName, RunOutcome, RunRecord, StopSignal, TrainConfig,
    TrainEvent, Trainer, optim_sidecar_path, read_history, read_metadata,
};
use std::path::{Path, PathBuf};

const BUNDLE: &str = "tests/fixtures/tiny-krea2";
const DATASET: &str = "tests/fixtures/dataset-tiny";
/// The kohya key whose weights every trajectory assertion below compares.
/// `lora_up` starts at zero, so any movement in it is training, not init.
const PROBE: &str = "transformer_blocks.0.attn.to_q.lora_up.weight";

/// burn's backend RNG is process-global, so trainings must not interleave
/// (mirrors `tests/diffusion_trainer.rs`).
static TRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("loractl-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The pipeline writes `.loractl-cache/` INTO the dataset folder, so tests
/// stage a copy rather than dirtying the repo tree.
fn staged_dataset(out: &TempDir) -> PathBuf {
    let dst = out.0.join("dataset");
    std::fs::create_dir_all(&dst).unwrap();
    for entry in std::fs::read_dir(DATASET).expect("checked-in dataset present") {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::copy(&path, dst.join(path.file_name().unwrap())).unwrap();
        }
    }
    dst
}

fn config(dir: PathBuf, dataset: PathBuf, steps: u64) -> TrainConfig {
    TrainConfig {
        steps,
        seed: 42,
        task: TaskKind::FlowMatching,
        model: ModelConfig {
            base: BUNDLE.into(),
            variant: ModelVariant::TinyKrea2,
            checkpoint: None,
            denoiser: None,
            text_encoder: None,
            vae: None,
            tokenizer: None,
            training_adapter: None,
        },
        lora: LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![TargetSpec {
                pattern: r"blocks\.".into(),
                rank: None,
                alpha: None,
            }],
        },
        dataset: DatasetConfig {
            path: dataset,
            resolution: 32,
            batch_size: 2,
            ..Default::default()
        },
        optim: OptimConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..OptimConfig::default()
        },
        output: OutputConfig {
            dir,
            name: "krea2-lora".into(),
            // Larger than any `steps` here unless a test lowers it, so mid-run
            // checkpoints only appear where a test wants them. The final step's
            // snapshot is written regardless.
            checkpoint_every: 10_000,
            sample_every: 0,
        },
        ..Default::default()
    }
}

/// One training run, returning the step numbers it emitted and the resume
/// Warning it emitted (if any).
fn run(config: &TrainConfig) -> (Vec<u64>, Option<String>, PathBuf) {
    let mut steps = Vec::new();
    let mut note = None;
    let adapter = DiffusionTrainer
        .train(config, &mut |event| match event {
            TrainEvent::Step { step, .. } => steps.push(step),
            TrainEvent::Warning { message } if message.contains("resuming") => note = Some(message),
            _ => {}
        })
        .expect("the run completes");
    (steps, note, adapter)
}

fn tensor_f32(path: &Path, key: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read the artifact");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("parse the artifact");
    st.tensor(key)
        .unwrap_or_else(|_| panic!("{key} present in {}", path.display()))
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Copy every regular file of `src` into a fresh `dst` — used to fork one
/// training state into two independent continuations.
fn fork_state(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::copy(&path, dst.join(path.file_name().unwrap())).unwrap();
        }
    }
}

/// Overwrite the first `f32` of `tensor` in place (mirrors
/// `tests/adapter_guards.rs`): the container stays structurally valid, so only
/// the *value* is under test.
fn poison_first_element(path: &Path, tensor: &str, poison: f32) {
    let mut bytes = std::fs::read(path).expect("read the adapter file");
    let header_len =
        u64::from_le_bytes(bytes[..8].try_into().expect("8-byte header length")) as usize;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("safetensors header parses");
    let start = header[tensor]["data_offsets"][0]
        .as_u64()
        .expect("tensor is present with data_offsets") as usize;
    let at = 8 + header_len + start;
    bytes[at..at + 4].copy_from_slice(&poison.to_le_bytes());
    std::fs::write(path, bytes).expect("write the poisoned adapter file");
}

/// The optimizer sidecar is not decoration: restoring AdamW's moments changes
/// the very next update, and the bias-correction step counter round-trips.
///
/// Two continuations are forked from the *same* trained state — one with the
/// sidecar beside it, one with it deleted — so the only difference between
/// them is the optimizer state. If `load_optimizer_state` were a no-op the two
/// would be identical, which is the kill-test for this whole feature (a file
/// that is written and then ignored looks exactly like a working one from the
/// outside).
#[test]
fn restored_optimizer_moments_change_the_next_update() {
    const BASE: u64 = 4;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-moments");
    let dataset = staged_dataset(&out);

    let base_dir = out.0.join("base");
    let (steps, note, _) = run(&config(base_dir.clone(), dataset.clone(), BASE));
    assert_eq!(steps, (1..=BASE).collect::<Vec<_>>());
    assert!(note.is_none(), "a fresh run must not announce a resume");
    let sidecar_name = "krea2-lora.optim.safetensors";
    assert_eq!(
        read_metadata(&base_dir.join(sidecar_name))
            .unwrap()
            .get("loractl_adamw_time"),
        Some("4"),
        "the sidecar records AdamW's step count, which no moment tensor implies"
    );

    let with_dir = out.0.join("with");
    let without_dir = out.0.join("without");
    fork_state(&base_dir, &with_dir);
    fork_state(&base_dir, &without_dir);
    std::fs::remove_file(without_dir.join(sidecar_name)).unwrap();

    // `resume.allow_unfinished` is left at its default `false` here: a genuine
    // FINISHED artifact resumes without the escape hatch, so the refusal below
    // cannot be passing merely because "auto resume is refused".
    let (steps_with, note_with, adapter_with) =
        run(&config(with_dir.clone(), dataset.clone(), BASE + 1));
    let (steps_without, note_without, adapter_without) =
        run(&config(without_dir.clone(), dataset.clone(), BASE + 1));

    assert_eq!(
        steps_with,
        vec![BASE + 1],
        "the continuation runs step 5 only"
    );
    assert_eq!(steps_without, vec![BASE + 1]);

    let note_with = note_with.expect("the resumed run announces itself");
    assert!(
        note_with.contains("AdamW moments for") && note_with.contains("at step 4"),
        "{note_with}"
    );
    let note_without = note_without.expect("the resumed run announces itself");
    assert!(
        note_without.contains("NOT restored: AdamW's moments"),
        "a run with no sidecar must SAY the moments were not restored: {note_without}"
    );

    // The trajectories diverge: same weights in, different optimizer state,
    // different weights out.
    assert_ne!(
        tensor_f32(&adapter_with, PROBE),
        tensor_f32(&adapter_without, PROBE),
        "restoring AdamW's moments must change the update — if these are equal \
         the sidecar is being written and ignored"
    );
    // ...and the step counter continued rather than restarting from 1.
    assert_eq!(
        read_metadata(&with_dir.join(sidecar_name))
            .unwrap()
            .get("loractl_adamw_time"),
        Some("5"),
        "a restored optimizer continues its bias correction"
    );
    assert_eq!(
        read_metadata(&without_dir.join(sidecar_name))
            .unwrap()
            .get("loractl_adamw_time"),
        Some("1"),
        "an unrestored optimizer starts its bias correction over"
    );
}

/// Extending a run overwrites the final export it resumed from, so the final
/// step is also saved as `checkpoint-{step}`, whatever `checkpoint_every` is.
#[test]
fn the_final_step_snapshot_survives_extending_the_run() {
    const BASE: u64 = 2;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-snapshot");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");
    let snapshot = dir.join("checkpoint-2.safetensors");

    let mut events = Vec::new();
    let adapter = DiffusionTrainer
        .train(
            &config(dir.clone(), dataset.clone(), BASE),
            &mut |event| match event {
                TrainEvent::Checkpoint { step, path } => events.push((step, path)),
                TrainEvent::Finished { adapter_path } => events.push((0, adapter_path)),
                _ => {}
            },
        )
        .expect("the run completes");
    assert_eq!(
        events,
        vec![(BASE, snapshot.clone()), (0, adapter.clone())],
        "the snapshot is announced once, before `finished`"
    );

    let trained = tensor_f32(&adapter, PROBE);
    assert_eq!(tensor_f32(&snapshot, PROBE), trained);
    assert_eq!(
        read_metadata(&snapshot).unwrap(),
        read_metadata(&adapter).unwrap(),
        "the snapshot carries the final export's own record, finish time included"
    );

    // Extending replaces the final export and leaves the snapshot alone.
    run(&config(dir.clone(), dataset.clone(), BASE + 1));
    let extended = tensor_f32(&adapter, PROBE);
    assert_ne!(extended, trained);
    assert_eq!(tensor_f32(&snapshot, PROBE), trained);
    // ...and the extended run keeps its own final step the same way.
    let second = dir.join("checkpoint-3.safetensors");
    assert_eq!(tensor_f32(&second, PROBE), extended);
    assert_eq!(
        read_metadata(&second).unwrap(),
        read_metadata(&adapter).unwrap()
    );

    // What a kill between the snapshot and the final file leaves: the old final
    // file behind a finished checkpoint. Resuming that one completes the run.
    std::fs::copy(&snapshot, &adapter).unwrap();
    let mut killed = config(dir.clone(), dataset.clone(), BASE + 1);
    killed.resume.from = Some(second.clone());
    let (steps, _, _) = run(&killed);
    assert!(steps.is_empty());
    assert_eq!(tensor_f32(&adapter, PROBE), extended);

    // The snapshot is a complete resume source: weights and optimizer state.
    let mut again = config(out.0.join("again"), dataset.clone(), BASE + 1);
    again.resume.from = Some(snapshot.clone());
    let (steps, note, _) = run(&again);
    assert_eq!(steps, vec![BASE + 1]);
    let note = note.expect("announced");
    assert!(note.contains("AdamW moments for"), "{note}");

    // A rerun that trains no steps writes no snapshot.
    let before = std::fs::read(&snapshot).unwrap();
    let (steps, _, _) = run(&config(dir.clone(), dataset.clone(), BASE));
    assert!(steps.is_empty());
    assert_eq!(std::fs::read(&snapshot).unwrap(), before);
}

/// An UNFINISHED artifact at the automatic path is refused by name, and the
/// documented escape hatch gets an operator through.
///
/// The final export is only ever written with a finish timestamp, so an
/// unfinished file there means a checkpoint was copied into place (exactly the
/// recovery workflow the issue describes). Refusing costs one flag; not
/// refusing costs a run that silently trains on a file nobody chose.
#[test]
fn an_unfinished_auto_target_is_refused_by_name_with_a_documented_way_through() {
    const BASE: u64 = 4;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-unfinished");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    let mut first = config(dir.clone(), dataset.clone(), BASE);
    first.output.checkpoint_every = 2;
    run(&first);

    // The issue's workflow verbatim: copy a mid-run checkpoint into place.
    let checkpoint = dir.join("checkpoint-2.safetensors");
    std::fs::copy(&checkpoint, dir.join("krea2-lora.safetensors")).unwrap();

    let refused = config(dir.clone(), dataset.clone(), BASE + 2);
    let err = DiffusionTrainer
        .train(&refused, &mut |_| {})
        .expect_err("an unfinished auto-target must be refused");
    let message = format!("{err:#}");
    assert!(message.contains("krea2-lora.safetensors"), "{message}");
    assert!(
        message.contains("records 2 of 4 steps"),
        "the refusal must quote the file's own ss_steps/ss_max_train_steps: {message}"
    );
    assert!(
        message.contains("resume.allow_unfinished"),
        "the refusal must name the way through: {message}"
    );

    // The way through works, and says the source was unfinished.
    let mut allowed = config(dir.clone(), dataset.clone(), BASE + 2);
    allowed.resume.allow_unfinished = true;
    let (steps, note, _) = run(&allowed);
    assert_eq!(
        steps,
        (3..=BASE + 2).collect::<Vec<_>>(),
        "the run continues from the checkpoint's step 2"
    );
    let note = note.expect("announced");
    assert!(note.contains("did not finish"), "{note}");
    // The copy moved the WEIGHTS (step 2) and left the finished run's sidecar
    // (step 4) beside them. Pairing those is invisible — same shapes, same
    // sites — so the mismatch is caught on the two recorded step counts and
    // reported here rather than restored (`resume::stale_sidecar`).
    assert!(
        note.contains("NOT restored: AdamW's moments"),
        "a step-4 sidecar must not be paired with step-2 weights: {note}"
    );
    assert!(note.contains("krea2-lora.optim.safetensors"), "{note}");
    assert!(
        note.contains("records 4 steps") && note.contains("the source records 2"),
        "the skip must quote both step counts: {note}"
    );
}

/// Naming a checkpoint explicitly is itself the statement of intent, so
/// `resume.from` does NOT require `allow_unfinished` — every mid-run
/// checkpoint is unfinished by construction, and requiring the flag would make
/// the flag mandatory for the feature's main use.
///
/// This is the twin of the test above: the two paths deliberately differ, and
/// applying the finished-check to both would break exactly this.
#[test]
fn an_explicitly_named_checkpoint_resumes_without_the_escape_hatch() {
    const BASE: u64 = 4;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-explicit");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    let mut first = config(dir.clone(), dataset.clone(), BASE);
    first.output.checkpoint_every = 2;
    run(&first);

    // Into a CLEAN output directory, from a source in another one — the
    // "recover into a fresh dir" workflow. The sidecar is looked for beside
    // the SOURCE, so the moments still come back.
    let mut explicit = config(out.0.join("recovered"), dataset.clone(), BASE + 1);
    explicit.resume.from = Some(dir.join("checkpoint-2.safetensors"));
    assert!(!explicit.resume.allow_unfinished);
    let (steps, note, _) = run(&explicit);
    assert_eq!(steps, (3..=BASE + 1).collect::<Vec<_>>());
    let note = note.expect("announced");
    assert!(note.contains("resume.from"), "{note}");
    assert!(note.contains("checkpoint-2.safetensors"), "{note}");
    assert!(
        note.contains("AdamW moments for"),
        "the sidecar beside the SOURCE must still be found: {note}"
    );
}

/// `metadata.embed: false` writes no `__metadata__` at all, so "no header" is
/// a THIRD state, not a synonym for unfinished. It must proceed — refusing
/// would break every `--no-metadata` user — while saying plainly that the step
/// count was not restored.
#[test]
fn an_export_without_metadata_resumes_but_cannot_restore_the_step_count() {
    const BASE: u64 = 3;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-nometa");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    let mut first = config(dir.clone(), dataset.clone(), BASE);
    first.metadata.embed = false;
    run(&first);
    assert!(
        read_metadata(&dir.join("krea2-lora.safetensors"))
            .unwrap()
            .get("ss_steps")
            .is_none(),
        "the premise: metadata.embed = false writes no ss_steps"
    );

    let mut second = config(dir.clone(), dataset.clone(), BASE);
    second.metadata.embed = false;
    let (steps, note, _) = run(&second);
    assert_eq!(
        steps,
        (1..=BASE).collect::<Vec<_>>(),
        "an unrecorded source numbers its steps from 1"
    );
    let note = note.expect("announced");
    assert!(note.contains("no ss_steps"), "{note}");
    assert!(note.contains("NOT"), "{note}");
}

/// A resume source with a non-finite weight is refused at import, by tensor
/// name. Without this the run proceeds and every subsequent loss is NaN — a
/// forward that "works" on poison (ADR-0010's shape).
#[test]
fn a_corrupt_resume_source_is_refused_by_tensor_name() {
    const BASE: u64 = 2;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-corrupt");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    run(&config(dir.clone(), dataset.clone(), BASE));
    let adapter = dir.join("krea2-lora.safetensors");
    poison_first_element(&adapter, PROBE, f32::NAN);

    let mut resumed = config(dir.clone(), dataset.clone(), BASE + 1);
    // The escape hatch is about PROVENANCE, not content: it must not wave a
    // corrupt file through.
    resumed.resume.allow_unfinished = true;
    let err = DiffusionTrainer
        .train(&resumed, &mut |_| {})
        .expect_err("a NaN weight must not be resumed from");
    let message = format!("{err:#}");
    assert!(message.contains(PROBE), "{message}");
    assert!(message.contains("not finite"), "{message}");
}

/// The sidecar twin of the test above: a non-finite *moment* is refused by key,
/// not merely a non-finite weight.
///
/// The asymmetry is what makes this worth its own test. `import_adapters`
/// guards the weights, so a corrupt adapter dies at the read with the tensor
/// named. A corrupt moment restores cleanly, poisons the first update, and the
/// run dies one step later inside `check_step_loss`, which can only suggest the
/// hyperparameters or the device and not this file.
/// (A *truncated* sidecar is a different failure: it does not parse. See
/// `a_rewrite_never_touches_the_previous_artifacts_in_place`.)
#[test]
fn a_corrupt_optimizer_sidecar_is_refused_by_key() {
    const BASE: u64 = 2;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-corrupt-optim");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    run(&config(dir.clone(), dataset.clone(), BASE));

    // The sidecar is keyed by SITE PATH (`blocks.0.attn.wq`), where the export
    // is keyed by kohya name (`transformer_blocks.0.attn.to_q`) — that
    // difference is deliberate (`save_optimizer_state`: this file is ours
    // alone), so this is PROBE's site-path twin rather than PROBE itself.
    let moment = "blocks.0.attn.wq.lora_up.exp_avg";
    let sidecar = dir.join("krea2-lora.optim.safetensors");
    poison_first_element(&sidecar, moment, f32::NAN);

    let mut resumed = config(dir.clone(), dataset.clone(), BASE + 1);
    resumed.resume.allow_unfinished = true;
    let err = DiffusionTrainer
        .train(&resumed, &mut |_| {})
        .expect_err("a NaN moment must not be resumed from");
    let message = format!("{err:#}");
    assert!(message.contains(moment), "{message}");
    assert!(message.contains("not finite"), "{message}");
    // Named as the sidecar, not as the adapter: the whole point is that the
    // operator is sent to the right file.
    assert!(message.contains("sidecar"), "{message}");
}

/// The final export of a resumed run replaces the file it resumed from, so
/// both artifacts must be written beside the old ones and renamed into place:
/// an interrupted in-place write would lose the only finished adapter.
///
/// A hard link to each old artifact is the detector. A rename gives the path a
/// new inode and leaves the link's contents alone; a truncating write goes
/// through to the link.
#[test]
fn a_rewrite_never_touches_the_previous_artifacts_in_place() {
    const BASE: u64 = 2;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-atomic");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");
    run(&config(dir.clone(), dataset.clone(), BASE));

    let artifacts = ["krea2-lora.safetensors", "krea2-lora.optim.safetensors"];
    let before: Vec<Vec<u8>> = artifacts
        .iter()
        .map(|name| {
            std::fs::hard_link(dir.join(name), out.0.join(name)).unwrap();
            std::fs::read(dir.join(name)).unwrap()
        })
        .collect();

    run(&config(dir.clone(), dataset.clone(), BASE + 1));
    for (name, before) in artifacts.iter().zip(&before) {
        assert_eq!(
            &std::fs::read(out.0.join(name)).unwrap(),
            before,
            "{name} was rewritten in place"
        );
        assert_ne!(&std::fs::read(dir.join(name)).unwrap(), before, "{name}");
    }

    // A short sidecar is a parse error, not a silently partial restore.
    let sidecar = dir.join(artifacts[1]);
    let bytes = std::fs::read(&sidecar).unwrap();
    std::fs::write(&sidecar, &bytes[..bytes.len() - 1]).unwrap();
    let err = DiffusionTrainer
        .train(&config(dir, dataset, BASE + 2), &mut |_| {})
        .expect_err("a truncated sidecar must not be resumed from");
    let message = format!("{err:#}");
    assert!(message.contains("parsing optimizer state"), "{message}");
}

/// `resume.auto` finds its source by name, so a second, unrelated config with
/// the same (often default) output would continue and overwrite the first run's
/// adapter. It is refused, and the file is left as it was.
///
/// The controls share the one trained adapter: a dataset that only grew still
/// resumes, a run with nothing left to train rewrites nothing, and naming the
/// file explicitly is a statement of intent.
#[test]
fn auto_resume_refuses_an_adapter_from_another_run() {
    const BASE: u64 = 2;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-foreign");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");
    let own = config(dir.clone(), dataset.clone(), BASE);
    let (_, _, adapter) = run(&own);
    let trained = std::fs::read(&adapter).unwrap();

    let refuse = |cfg: &TrainConfig, needle: &str| {
        let mut events = 0;
        let err = DiffusionTrainer
            .train(cfg, &mut |_| events += 1)
            .expect_err("another run's adapter must be refused");
        let message = format!("{err:#}");
        assert!(message.contains(needle), "{needle}: {message}");
        assert_eq!(events, 0, "refused before the encode phase");
        assert_eq!(std::fs::read(&adapter).unwrap(), trained, "{needle}");
        message
    };

    let cats = out.0.join("cats");
    fork_state(&dataset, &cats);
    let message = refuse(
        &config(dir.clone(), cats, BASE),
        "its dataset is dataset and this run's is cats",
    );
    assert!(message.contains("--no-resume"), "{message}");
    assert!(
        message.contains(&format!("--resume {}", adapter.display())),
        "{message}"
    );

    let mut turbo = own.clone();
    turbo.model.variant = ModelVariant::Krea2Turbo;
    refuse(
        &turbo,
        "trained on tiny-krea2 and this run uses krea-2-turbo",
    );

    let mut narrower = own.clone();
    narrower.lora.targets[0].pattern = r"blocks\.0\.attn\.wq$".into();
    refuse(
        &narrower,
        "it trains 13 sites that lora.targets here does not match",
    );

    // Naming the file skips the provenance check, but a narrower site set would
    // still drop trained weights. Refused as early as the automatic path.
    narrower.resume.from = Some(adapter.clone());
    narrower.output.dir = out.0.join("narrower");
    refuse(&narrower, "it trains 13 sites");

    // Control: one more image in the same folder, and the same model under
    // another file name. Both continue; nothing is left to train, so the file
    // stays byte-identical instead of being restamped by this config.
    let first_image = std::fs::read_dir(&dataset)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "png"))
        .expect("a fixture image");
    std::fs::copy(&first_image, dataset.join("added.png")).unwrap();
    std::fs::write(dataset.join("added.txt"), "an added image").unwrap();
    let renamed = out.0.join("raw-fp8.safetensors");
    std::fs::copy(Path::new(BUNDLE).join("raw.safetensors"), &renamed).unwrap();
    let mut grown = own.clone();
    grown.model.denoiser = Some(renamed);
    let mut warnings = Vec::new();
    let mut steps = 0;
    let mut started = false;
    DiffusionTrainer
        .train(&grown, &mut |event| match event {
            TrainEvent::Started { .. } => started = true,
            TrainEvent::Warning { message } => {
                assert!(started, "warnings follow `started`: {message}");
                warnings.push(message);
            }
            TrainEvent::Step { .. } => steps += 1,
            TrainEvent::Phase { .. } => {
                assert!(!warnings.is_empty(), "the file-name warning comes first");
            }
            _ => {}
        })
        .expect("a grown dataset still resumes");
    assert_eq!(steps, 0);
    assert_eq!(std::fs::read(&adapter).unwrap(), trained);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("raw.safetensors") && w.contains("raw-fp8.safetensors")),
        "{warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("trains nothing")),
        "{warnings:?}"
    );

    // An explicit source into another directory has an output to write even
    // when there is nothing to train.
    let mut copy = own.clone();
    copy.resume.from = Some(adapter);
    copy.output.dir = out.0.join("copy");
    // Fewer steps than the source has: its own count is what gets recorded.
    copy.steps = 1;
    let (steps, _, copied) = run(&copy);
    assert!(steps.is_empty());
    assert_eq!(
        read_metadata(&copied).unwrap().get("ss_steps"),
        Some("2"),
        "the destination is written"
    );
}

/// A crash leaves checkpoints and no final artifact. Re-running the same
/// command used to train from step 1 in silence and overwrite them.
#[test]
fn rerunning_an_interrupted_run_is_refused_before_it_overwrites_its_checkpoints() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-interrupted");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");
    let mut cfg = config(dir.clone(), dataset, 3);
    cfg.output.checkpoint_every = 1;
    run(&cfg);
    // What a kill during step 3 leaves behind.
    for name in ["krea2-lora", "checkpoint-3"] {
        std::fs::remove_file(dir.join(format!("{name}.safetensors"))).unwrap();
        std::fs::remove_file(dir.join(format!("{name}.optim.safetensors"))).unwrap();
    }
    let checkpoint = dir.join("checkpoint-2.safetensors");
    let before = std::fs::read(&checkpoint).unwrap();

    let mut events = 0;
    let err = DiffusionTrainer
        .train(&cfg, &mut |_| events += 1)
        .expect_err("starting over would overwrite the checkpoints");
    let message = format!("{err:#}");
    assert!(
        message.contains(&format!("--resume {}", checkpoint.display())),
        "{message}"
    );
    assert_eq!(events, 0, "refused before the encode phase");
    assert_eq!(std::fs::read(&checkpoint).unwrap(), before);

    // The command the message names finishes the run.
    cfg.resume.from = Some(checkpoint);
    let (steps, _, _) = run(&cfg);
    assert_eq!(steps, vec![3]);
}

/// A run trained in sessions is the run trained in one go: same losses at the
/// same steps, same final weights.
///
/// Every start used to reseed one RNG, so each resumed segment repeated the
/// timesteps and noise of the one before it. The draws are now a function of
/// the global step, and with the moments restored nothing else differs.
#[test]
fn a_run_resumed_twice_matches_the_uninterrupted_run() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-exact");
    let dataset = staged_dataset(&out);
    let losses = |dir: &str, steps: u64| {
        let mut losses = Vec::new();
        let adapter = DiffusionTrainer
            .train(
                &config(out.0.join(dir), dataset.clone(), steps),
                &mut |event| {
                    if let TrainEvent::Step { step, loss, .. } = event {
                        losses.push((step, loss));
                    }
                },
            )
            .expect("the run completes");
        (losses, adapter)
    };

    let (whole, whole_adapter) = losses("whole", 6);
    let first = losses("sessions", 2).0;
    let second = losses("sessions", 4).0;
    let (third, sessions_adapter) = losses("sessions", 6);

    assert_eq!([first, second, third].concat(), whole);
    assert_eq!(
        tensor_f32(&sessions_adapter, PROBE),
        tensor_f32(&whole_adapter, PROBE)
    );
}

/// Runs `trainer` and raises the stop signal from the event `when` picks.
fn run_stopping(
    trainer: &mut dyn Trainer,
    config: &TrainConfig,
    when: impl Fn(&TrainEvent) -> bool,
) -> (RunOutcome, Vec<TrainEvent>) {
    let stop = StopSignal::new();
    let mut events = Vec::new();
    let outcome = trainer
        .run(config, &stop, &mut |event| {
            if when(&event) {
                stop.request();
            }
            events.push(event);
        })
        .expect("a stop is not a failure");
    (outcome, events)
}

fn at_step(n: u64) -> impl Fn(&TrainEvent) -> bool {
    move |event| matches!(event, TrainEvent::Step { step, .. } if *step == n)
}

fn step_losses(events: &[TrainEvent]) -> Vec<(u64, f32)> {
    events
        .iter()
        .filter_map(|event| match event {
            TrainEvent::Step { step, loss, .. } => Some((*step, *loss)),
            _ => None,
        })
        .collect()
}

/// Stopping loses nothing: the run writes a checkpoint for the step it reached,
/// and resuming from it gives the losses and weights of a run left alone.
#[test]
fn a_stopped_run_resumes_to_the_uninterrupted_result() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("stop-resume");
    let dataset = staged_dataset(&out);
    let never = |_: &TrainEvent| false;

    let whole_cfg = config(out.0.join("whole"), dataset.clone(), 5);
    let (whole, whole_events) = run_stopping(&mut DiffusionTrainer, &whole_cfg, never);
    let RunOutcome::Finished(whole_adapter) = whole else {
        panic!("nobody asked this run to stop: {whole:?}");
    };

    let dir = out.0.join("stopped");
    let mut cfg = config(dir.clone(), dataset, 5);
    let (outcome, first) = run_stopping(&mut DiffusionTrainer, &cfg, at_step(2));
    let checkpoint = dir.join("checkpoint-2.safetensors");
    assert_eq!(
        outcome,
        RunOutcome::Stopped {
            step: 2,
            checkpoint: Some(checkpoint.clone()),
        }
    );
    assert!(
        matches!(first.last(), Some(TrainEvent::Stopped { step: 2, checkpoint: Some(c) }) if *c == checkpoint),
        "{:?}",
        first.last()
    );
    assert!(checkpoint.is_file() && optim_sidecar_path(&checkpoint).is_file());
    assert!(!dir.join("krea2-lora.safetensors").exists());

    cfg.resume.from = Some(checkpoint);
    let (outcome, second) = run_stopping(&mut DiffusionTrainer, &cfg, never);
    let RunOutcome::Finished(adapter) = outcome else {
        panic!("the resumed run finishes: {outcome:?}");
    };
    assert_eq!(
        [step_losses(&first), step_losses(&second)].concat(),
        step_losses(&whole_events)
    );
    assert_eq!(
        tensor_f32(&adapter, PROBE),
        tensor_f32(&whole_adapter, PROBE)
    );
}

/// The dataset encode can take minutes, so a stop must not wait for step 1.
#[test]
fn a_stop_during_setup_ends_the_run_before_it_trains() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("stop-setup");
    let dataset = staged_dataset(&out);
    let cfg = config(out.0.join("out"), dataset, 3);
    for phase in [PhaseName::Encode, PhaseName::Inject] {
        let (outcome, events) = run_stopping(
            &mut DiffusionTrainer,
            &cfg,
            |event| matches!(event, TrainEvent::Phase { name, .. } if *name == phase),
        );
        assert_eq!(
            outcome,
            RunOutcome::Stopped {
                step: 0,
                checkpoint: None,
            },
            "{phase:?}"
        );
        assert!(step_losses(&events).is_empty(), "{phase:?}");
        assert!(matches!(events.last(), Some(TrainEvent::Stopped { .. })));
    }
    // It left nothing that blocks a plain rerun.
    assert_eq!(run(&cfg).0, vec![1, 2, 3]);
}

/// A request that arrives during the last step changes nothing: the work is
/// done, so the run finishes.
#[test]
fn a_stop_during_the_last_step_still_finishes() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("stop-last");
    let dataset = staged_dataset(&out);
    let cfg = config(out.0.join("out"), dataset, 2);
    let (outcome, events) = run_stopping(&mut DiffusionTrainer, &cfg, at_step(2));
    assert!(matches!(outcome, RunOutcome::Finished(_)), "{outcome:?}");
    assert!(matches!(events.last(), Some(TrainEvent::Finished { .. })));
}

#[test]
fn the_demo_trainer_stops_with_a_checkpoint() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("stop-demo");
    for task in [TaskKind::Classification, TaskKind::FlowMatching] {
        let dir = out.0.join(format!("{task:?}"));
        let mut cfg = config(dir.clone(), out.0.clone(), 5);
        cfg.model.base = "synthetic".into();
        cfg.task = task;
        let (outcome, _) = run_stopping(&mut BurnTrainer, &cfg, at_step(2));
        let checkpoint = dir.join("checkpoint-2.safetensors");
        assert!(checkpoint.is_file(), "{task:?}");
        assert_eq!(
            outcome,
            RunOutcome::Stopped {
                step: 2,
                checkpoint: Some(checkpoint),
            },
            "{task:?}"
        );
    }
}

/// The other half of `a_run_resumed_twice_matches_the_uninterrupted_run`, which
/// a trainer that drew the same values
/// at every step would also pass. A learning rate too small to move the weights
/// leaves the draws as the only difference between two steps on one batch.
#[test]
fn each_step_on_the_same_batch_gets_its_own_draws() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-fresh-draws");
    let dataset = staged_dataset(&out);
    let mut cfg = config(out.0.join("out"), dataset, 4);
    cfg.optim.lr = 1e-30;
    let mut losses = Vec::new();
    DiffusionTrainer
        .train(&cfg, &mut |event| {
            if let TrainEvent::Step { loss, .. } = event {
                losses.push(loss);
            }
        })
        .expect("the run completes");
    // `lora_up` stays zero at this rate, so the loss depends only on the data
    // and the draws, and the draws must follow the run's seed.
    let mut reseeded = cfg.clone();
    reseeded.seed = 43;
    reseeded.steps = 1;
    reseeded.output.dir = out.0.join("reseeded");
    let mut other = Vec::new();
    DiffusionTrainer
        .train(&reseeded, &mut |event| {
            if let TrainEvent::Step { loss, .. } = event {
                other.push(loss);
            }
        })
        .expect("the run completes");
    assert_ne!(losses[0], other[0], "the seed reaches the draws");
    // Four images at batch 2: steps 1 and 3 train one batch, 2 and 4 the other.
    assert_ne!(losses[0], losses[2], "{losses:?}");
    assert_ne!(losses[1], losses[3], "{losses:?}");
}

/// `resume.auto: false` (`--no-resume`) forces a fresh start into a directory
/// that already holds an adapter — the surprise the implicit trigger used to
/// have no answer for.
#[test]
fn no_resume_starts_over_in_a_populated_directory() {
    const BASE: u64 = 3;
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-off");
    let dataset = staged_dataset(&out);

    let dir = out.0.join("out");
    run(&config(dir.clone(), dataset.clone(), BASE));

    let mut fresh = config(dir.clone(), dataset.clone(), BASE);
    fresh.resume.auto = false;
    let (steps, note, _) = run(&fresh);
    assert_eq!(steps, (1..=BASE).collect::<Vec<_>>());
    assert!(note.is_none(), "--no-resume must not resume: {note:?}");
}

/// The recorded decision (#180): the synthetic/MNIST path has **no** resume,
/// intentionally — see the comment in `burn_trainer.rs`'s training loop for
/// the three reasons. Made observable so "intentional" cannot decay into
/// "someone added it and nobody noticed": two runs into the same output dir
/// must emit no resume Warning and the identical loss stream.
#[test]
fn the_synthetic_trainer_does_not_resume() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-synthetic");
    let dir = out.0.join("out");
    let mut cfg = config(dir, PathBuf::from("unused"), 4);
    cfg.model.base = "synthetic".into();
    cfg.model.variant = ModelVariant::Krea2;
    cfg.task = TaskKind::Classification;

    let collect = || {
        let mut losses = Vec::new();
        let mut note = None;
        BurnTrainer
            .train(&cfg, &mut |event| match event {
                TrainEvent::Step { loss, .. } => losses.push(loss),
                TrainEvent::Warning { message } if message.contains("resuming") => {
                    note = Some(message)
                }
                _ => {}
            })
            .expect("the synthetic run completes");
        (losses, note)
    };

    let (first, note_first) = collect();
    let (second, note_second) = collect();
    assert!(note_first.is_none() && note_second.is_none());
    assert_eq!(
        first, second,
        "the synthetic path restarts from scratch every run — a warm start \
         would diverge here (and `load_adapter` regenerates the frozen base \
         from the seed, which burn's lazy Param init makes \
         RNG-history-dependent)"
    );
}

/// The run history and the dataset hash of a header (#296).
fn history(path: &Path) -> (Vec<RunRecord>, Option<String>) {
    let meta = read_metadata(path).unwrap();
    let hash = meta.get("ss_loractl_dataset_hash").map(str::to_string);
    (read_history(&meta).unwrap_or_default(), hash)
}

/// The step range of each entry.
fn ranges(history: &[RunRecord]) -> Vec<(Option<u64>, Option<u64>)> {
    history
        .iter()
        .map(|run| (run.first_step, run.last_step))
        .collect()
}

/// A resumed run keeps the record of the runs before it, with the data each one
/// trained on, and says when that data changed (#296).
#[test]
fn the_run_history_survives_a_resume_and_a_changed_dataset_is_announced() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-history");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");
    let checkpoint = |step: u64| dir.join(format!("checkpoint-{step}.safetensors"));
    const CHANGED: &str = "The dataset has CHANGED";

    // A fresh run: one entry, in the mid-run checkpoint and the final export.
    let mut first = config(dir.clone(), dataset.clone(), 2);
    first.output.checkpoint_every = 1;
    let (_, _, adapter) = run(&first);
    let (runs, hash) = history(&adapter);
    assert_eq!(ranges(&runs), [(Some(1), Some(2))]);
    assert_eq!(runs[0].dataset_hash, hash);
    assert!(hash.is_some());
    assert_eq!(runs[0].learning_rate, Some(0.01));
    assert!(runs[0].started_at.is_some());
    assert_eq!(runs[0].resumed_from, None);
    let (mid, mid_hash) = history(&checkpoint(1));
    assert_eq!(ranges(&mid), [(Some(1), Some(1))]);
    assert_eq!(mid_hash, hash);
    // Each sidecar names the run its adapter names (#297).
    for file in [&adapter, &checkpoint(1), &checkpoint(2)] {
        let started = read_metadata(&optim_sidecar_path(file)).unwrap();
        assert_eq!(
            started.get("loractl_training_started_at"),
            read_metadata(file).unwrap().get("ss_training_started_at"),
            "{}",
            file.display()
        );
        assert!(started.get("loractl_training_started_at").is_some());
    }

    // Extended on the same data: no dataset note.
    let (_, note, _) = run(&config(dir.clone(), dataset.clone(), 3));
    let note = note.expect("announced");
    assert!(!note.contains(CHANGED), "{note}");
    let (extended, extended_hash) = history(&adapter);
    assert_eq!(ranges(&extended), [(Some(1), Some(2)), (Some(3), Some(3))]);
    assert_eq!(extended[0], runs[0], "the earlier entry is kept as it was");
    assert_eq!(extended_hash, hash);
    assert_eq!(
        extended[1].resumed_from.as_deref(),
        Some("krea2-lora.safetensors")
    );

    // Extended after a caption edit: announced, and each entry keeps its hash.
    let caption = std::fs::read_dir(&dataset)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "txt"))
        .expect("a caption file");
    std::fs::write(&caption, "an edited caption").unwrap();
    let mut third = config(dir.clone(), dataset.clone(), 4);
    third.optim.lr = 0.005;
    let (_, note, _) = run(&third);
    let note = note.expect("announced");
    assert!(note.contains(CHANGED), "{note}");
    let (edited, edited_hash) = history(&adapter);
    assert_eq!(edited[..2], extended[..]);
    assert_eq!(ranges(&edited[2..]), [(Some(4), Some(4))]);
    assert_eq!(edited[2].learning_rate, Some(0.005));
    assert_ne!(edited_hash, hash);
    assert_eq!(edited[2].dataset_hash, edited_hash);

    // Nothing left to train: no entry, not even in a copy written elsewhere.
    let mut copy = config(out.0.join("copy"), dataset.clone(), 4);
    copy.resume.from = Some(adapter.clone());
    let (steps, _, copied) = run(&copy);
    assert!(steps.is_empty());
    assert_eq!(history(&copied), (edited, edited_hash));

    // A checkpoint from before the edit brings only its own runs.
    let mut branch = config(out.0.join("branch"), dataset.clone(), 3);
    branch.resume.from = Some(checkpoint(2));
    let (_, note, branched) = run(&branch);
    assert!(note.expect("announced").contains(CHANGED));
    let (branched, _) = history(&branched);
    assert_eq!(branched[0], runs[0]);
    assert_eq!(ranges(&branched), [(Some(1), Some(2)), (Some(3), Some(3))]);
    assert_eq!(
        branched[1].resumed_from.as_deref(),
        Some("checkpoint-2.safetensors")
    );
}

/// A source that recorded no history still resumes, and its steps are listed as
/// unrecorded instead of being credited to the new run (#296).
#[test]
fn steps_from_a_source_without_a_history_are_listed_as_unrecorded() {
    let _lock = TRAIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = TempDir::new("resume-no-history");
    let dataset = staged_dataset(&out);
    let dir = out.0.join("out");

    let mut first = config(dir.clone(), dataset.clone(), 1);
    first.metadata.embed = false;
    let (_, _, adapter) = run(&first);
    assert_eq!(history(&adapter), (Vec::new(), None));

    // Without a step count the new run numbers its steps from 1.
    let (_, note, _) = run(&config(dir.clone(), dataset.clone(), 1));
    let note = note.expect("announced");
    assert!(!note.contains("CHANGED"), "nothing to compare: {note}");
    let (runs, _) = history(&adapter);
    assert_eq!(ranges(&runs), [(None, None), (Some(1), Some(1))]);
    assert!(runs[0].unrecorded && !runs[1].unrecorded);
}

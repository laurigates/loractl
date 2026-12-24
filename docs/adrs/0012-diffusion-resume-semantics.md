---
id: ADR-0012
status: Accepted
date: 2026-08-07
---

# 0012 — Diffusion resume: `steps` is a total, provenance is read, and the optimizer state lives in a sidecar

- **Status:** Accepted
- **Date:** 2026-08-07
- **Milestones:** post-M15;
  [#180](https://github.com/laurigates/loractl/issues/180)
- **Deciders:** loractl maintainers
- **Builds on:** [ADR-0002](0002-adapter-format-and-sample-semantics.md) (the
  adapter is a real, interoperable artifact — which is why the optimizer state
  cannot go inside it), and the `__metadata__` contract added for
  [#154](https://github.com/laurigates/loractl/issues/154)
  (`crates/loractl-core/src/metadata.rs`), whose `ss_*` keys this ADR promotes
  from *provenance a consumer displays* to *provenance loractl itself reads*.

## Context

Resume existed on the diffusion path before #180, but nobody had decided it.
Its whole specification was an `if` in `DiffusionTrainer`: if
`output.dir/output.name.safetensors` exists, import its factors and carry on.
Three consequences, none of them chosen:

1. **The trigger was the *side effect* of a previous run**, not an input to
   this one. There was no way to say "resume *that* file", and no way to say
   "don't" short of moving the directory.
2. **The step counter restarted at 1.** A 200-step artifact re-run with
   `steps: 500` trained 500 more steps, exported a header claiming 500, and
   emitted `step` events numbered 1..=500 — while `Started.total_steps`, sent
   before the file was even opened, said 500 too. Every number was internally
   consistent and none of them described the adapter.
3. **AdamW re-warmed from zero.** The moments and the bias-correction step
   count are not in the kohya export (they are not something ComfyUI reads), so
   a resumed run spent its first tens of steps rebuilding an optimizer state it
   had already paid for. This is the *lossy* half, and it is invisible: the run
   trains, the loss is noise-dominated by construction (M14), and nothing looks
   wrong.

Meanwhile the repo had already grown the thing that makes a *decided* resume
possible: #154's `__metadata__` header records `ss_steps`,
`ss_max_train_steps`, and `ss_training_finished_at` on every export. Resume was
still keying on the file's mere existence while the file itself was carrying
the answer.

## Decision 1 — `resume:` is a top-level config block, not a field on `output:`

`resume: { from, auto, allow_unfinished }`
(`crates/loractl-core/src/config.rs`), with `--resume <file>` / `--no-resume` /
`--resume-unfinished` layered on top by post-extraction mutation, per the house
config-layering pattern (YAML → `LORACTL_` env → flags).

Rejected: `output.resume_from`. Resume is an **input** to a run; `OutputConfig`
describes what a run *writes*, and the source is frequently in another
directory (the recovery workflow resumes `run-3/checkpoint-50.safetensors` into
a clean `output.dir`). Mechanically it is also the cheaper of the two: adding a
field to `OutputConfig` would have broken 24 exhaustive struct literals in the
test suite against `TrainConfig`'s 2.

Consequence handled at the API boundary: `resume.from` is a *read* path
arriving over `POST /runs`, and `output.dir` was already confined while this
was not. `crates/loractl-api/src/paths.rs::confine_resume` closes it.
`output.name`'s single-component rule deliberately does **not** apply — naming
a sibling run's checkpoint is the workflow, not an escape.

## Decision 2 — `steps` is a **total**, not a remainder

An artifact recording 200 steps, resumed with `steps: 500`, executes
201..=500.

The alternative — `steps` meaning "this many more" — was rejected on a wire
argument rather than a taste one. `Started.total_steps` is emitted **before**
the resume source is opened, so under remainder semantics an SSE consumer would
be told 500 and then watch a run that means something else, with no event able
to correct it without a new field. Total semantics also match what
`ss_max_train_steps` has meant in every export this repo has ever written, so
one number can serve both.

Two consequences, both taken deliberately:

- **Re-running an already-complete config trains zero further steps.** That is
  a behaviour change from the pre-#180 "train `steps` more". It is idempotent
  rather than an error, the final export is re-written, and the resume
  `Warning` names both numbers.
- **A resumed run emits fewer `step` events than `started.total_steps`.**
  Documented in `docs/api/events.md`; a progress bar that assigns rather than
  increments (already the documented contract) is unaffected.

Amended 2026-12-23: extending a run overwrites the final export it resumed
from, so the final step is also written as `checkpoint-{step}.safetensors` with
its optimizer sidecar, whatever `checkpoint_every` is. It carries the final
export's metadata, finish timestamp included. A hash in the final export's name
was rejected: `auto` looks for exactly `{name}.safetensors`, and ComfyUI
workflows refer to a LoRA by file name.

## Decision 3 — the implicit trigger is kept, as `auto: true`

Removing it was on the table: the whole complaint in #180 is that resume used
to be implicit. It is kept because the surprise it causes is recoverable in one
flag (`--no-resume`) while removing it silently strands every workflow that
re-runs a config to extend an adapter — those runs would start over from
random factors and *look* fine. The fix for "implicit" is that it is now
**named and documented**, not that it is gone.

## Decision 4 — provenance has three states, and only the `auto` path is policed

`ResumeProvenance` (`crates/loractl-core/src/resume.rs`) reads the header into
**finished** (`ss_training_finished_at` present), **unfinished**, and
**unrecorded**.

- Auto + unfinished is a hard `bail!` quoting the path, `ss_steps`,
  `ss_max_train_steps`, and `resume.allow_unfinished`. The final export is only
  ever written on a completed run, so an unfinished file *at that path* means a
  checkpoint was copied over it or a write was interrupted — and the cost of
  guessing wrong is the multi-hour run that follows. A warning scrolls past;
  this does not.
- Explicit `resume.from` is **never** subject to it. Every
  mid-run `checkpoint-N.safetensors` is unfinished by construction, and naming one is
  the statement of intent that the check exists to ask for.
- **Unrecorded is not unfinished.** `metadata.embed: false` (`--no-metadata`)
  writes no header at all, and neither does a third-party file. Folding that
  into the unfinished branch would refuse every `--no-metadata` user's resume;
  instead the run resumes and the `Warning` says the step count could not be
  restored.

A second, independent guard covers *content* rather than provenance:
`import_adapters` refuses a non-finite factor by tensor name, mirroring
`adapter.rs`'s `all_finite`. Provenance and corruption are different failures,
and the escape hatch for one must not wave the other through.

## Decision 5 — optimizer state in a sidecar, keyed by **site path**

`{name}.optim.safetensors` beside the *source*, holding `moment_1`,
`moment_2`, **and** AdamW's `time`, plus the f16 loss scale and clean streak.

Rejected — **inside the kohya export**: ADR-0002 made that file an interop
artifact, and #137/#154 made its key set and header something pinned against
consumers' actual code. Optimizer moments have no consumer out there; adding
them would roughly double the artifact for tensors no reader wants, and any
reader that *did* pattern-match them would be matching something we invented.
The proof that this held: `tests/krea2_lora_keys.rs`,
`tests/adapter_export.rs`, `tests/adapter_roundtrip.rs` and the metadata-key
tests are untouched by #180.

Rejected — **burn's `Recorder` dump of `Optimizer::Record`**: that map is
keyed by `ParamId`, which burn 0.21 generates **randomly per construction**. A
`ParamId`-keyed dump therefore restores *nothing* in the next process, with no
error — the exact "wrote a file, read it back, silently meant nothing" shape
this repo keeps running into. Keying by the LoRA site path is the only key that
survives a process boundary. (Recorded as a trap in
`.claude/rules/burn-optimizer-and-dropout.md` §3, along with the fact that the
record's map is `hashbrown`'s, whose type error reads as if it were `std`'s.)

`time` is persisted explicitly because it is not implied by the moments and
dropping it changes the very next update's magnitude. Key suffixes
(`.lora_down.exp_avg`, …) are composed in one function so that no key can end
in `.weight`/`.alpha` and be matched by a LoRA loader's key map if the file is
ever dropped into `models/loras/`.

The naming is the one point worth revisiting: `{name}.optim.safetensors` will
appear in a ComfyUI LoRA dropdown if a user copies the whole output directory.
Mitigated by a `loractl_artifact_kind = "optimizer-state"` header key and by
unmatched key suffixes. The alternative — an `optim/` subdirectory — was
rejected because it splits one checkpoint across two paths.

## Decision 6 — a sidecar whose provenance disagrees is **skipped and named**, not fatal

The sidecar records `loractl_steps_done`; the adapter records `ss_steps`. A
disagreement means the two files come from different runs — which the
*documented recovery workflow produces*: copy `checkpoint-2.safetensors` over
the final export and the step-4 sidecar is still sitting beside it. Shapes
match in that case, so no other check can see it; without this one, weights
from step 2 get step-4 moments and a step-4 bias correction, with no error.

Erroring was rejected: re-warming AdamW is survivable, and a hard failure would
stop the recovery workflow dead at exactly the moment the operator is already
recovering from something. So the sidecar is skipped, and the resume `Warning`
names the file and both step counts. Not checked where undecidable —
`Unrecorded` provenance has no `ss_steps` to compare against.

## Decision 7 — the announcement reuses `TrainEvent::Warning`

One `Warning` per resumed run, naming the source, the step it continues from,
what **was** restored, and what was **not**. No new variant and no new field,
so `docs/api/events.md`'s golden (`tests/event_json.rs`) is correctly
untouched — the wire contract did not change, only what flows over it.

It carries no machine-readable fields by design: a client that needs the step
number reads it off the `step` events, whose numbering continues.

The clause that must never be dropped is the one about what is *not* restored:
**the RNG stream**. burn 0.21 exposes no save/restore, so a resumed run draws
timesteps and noise from a stream that has not consumed the draws of the steps
it skipped. A resumed run is a **continuation, not a bit-identical replay**,
and the event says so rather than leaving it to be discovered. This is also why
the offline tests assert *step numbering* and *moment divergence* rather than
weight equality against an uninterrupted run — that assertion would be false,
and writing it would have been faking the criterion.

## Decision 8 — the synthetic `BurnTrainer` has no resume

It writes burn-native snapshots rather than the kohya export, `metadata:` is a
no-op on that path (so there is no provenance to read), and burn 0.21's lazy
`Param` init makes seed-based reconstruction of its frozen base
RNG-history-dependent (`.claude/rules/burn-lazy-param-init.md`). Recorded in a
comment at the loop and made *observable* by
`tests/resume.rs::the_synthetic_trainer_does_not_resume`, so "intentional"
cannot decay into "someone added it and nobody noticed".

## Consequences

- A resumed run is honest about being a continuation, and the numbers in the
  header, the events, and the config now all mean the same thing.
- Interop is unchanged: same file, same keys, same header. The extra file is
  ignorable and self-describing.
- The `.optim.safetensors` roughly doubles the bytes written per checkpoint
  (arithmetic, not measured — tens of MB for a LoRA).
- Two things stay unproven on this box and want a GPU/real-run pass: the
  sidecar's write cost at real rank and site count, and resume across a real
  multi-hour Krea 2 run rather than the tiny fixture.

## What would revive this

- **burn gaining RNG save/restore** would make bit-identical replay possible,
  which changes Decision 7's text and lets the test suite assert weight
  equality.
- **A second optimizer** (8-bit Adam was explicitly rejected in M13 as
  pointless for adapter-only state) would need the sidecar's key schema to
  carry which optimizer wrote it; today `ARTIFACT_KIND` records only that it is
  optimizer state.
- **Multi-file / sharded adapters** would break the "sidecar beside the source,
  same stem" rule, which assumes one artifact per run.

## Addendum (2026-12-22)

**Artifact writes are atomic.** The adapter export, its optimizer sidecar and
the synthetic path's snapshot were written in place, so a kill or a full disk
during the final export of a resumed run destroyed the file it had resumed
from. All three now write a temporary sibling, sync it and rename it
(`crates/loractl-core/src/atomic_file.rs`). Decision 4 lists "a write was
interrupted" as a source of an unfinished file at the final path; that was
wrong before this change as well, because a short safetensors file does not
parse. The one remaining source is a copied checkpoint.

A symlink at the output path is followed, so an adapter linked into another
program's model folder keeps being updated there. A filesystem that cannot sync
does not fail the write. The final step's checkpoint is written before the final
artifact, so a kill between them leaves a finished file to resume from.

**The `auto` path checks that the source is this run's (Decisions 2 and 3).**
Decision 3 kept the implicit trigger on the grounds that its surprise is
recoverable with `--no-resume`. It is not when the source belongs to another
run: `output.dir` and `output.name` have defaults, so a second config can name
the first one's adapter, and the final export then replaced it, header and
all, even when the second run trained zero steps. The `auto` path now refuses a
source whose recorded base model version, dataset folder name or set of trained
sites differs from the config, and names `--no-resume` and `--resume`. The
denoiser file name only warns, because a bf16 and an fp8 file of one model
differ in it. A source without a header is not checked.

Decision 2's zero-step re-run no longer re-writes the export when the source is
also the destination. `resume.from` into a different path still writes one.
`import_adapters` refuses a file with LoRA sites the config does not build, on
both paths: they used to be ignored on read and were then missing from the next
export.

The site set is also compared for `resume.from`, before the encode phase: the
import refuses a different set anyway, and it runs only after the model load.

**The `auto` path does not start behind a checkpoint (Decision 3).** The final
artifact exists only after a completed run, so after a crash `auto` found
nothing, trained from step 1 and overwrote the `checkpoint-N` files that were
the recovery. A finished run that was extended and then interrupted had the same
problem from the final artifact's step. When `output.dir` holds a checkpoint of
this `output.name` with a higher step than the final artifact, or there is no
final artifact, the run now stops before the encode phase and names the
`--resume` command for the newest one, and `--no-resume`. Resuming that
checkpoint automatically was not chosen: it is unfinished by construction, and
Decision 4 already refuses to pick an unfinished file on the `auto` path. (The
final step's checkpoint is a finished file, but it is ahead of the final artifact
only after a kill between the two writes.) It is an error rather than a warning for the reason Decision 4 gives.

Ownership is read from `ss_output_name`. A checkpoint without a header is
refused only when there is no final artifact.

An unfinished file at the final path is not refused for this. It is there because
someone copied a mid-run checkpoint over the final artifact, and
`allow_unfinished` accepted it, so going back behind the newer checkpoints is
deliberate. When a later run left one of them, the run warns and names it,
because repeating the command after a crash would otherwise overwrite it
unannounced. A finished `checkpoint-N` copied there cannot be told from an
interrupted extension, so it is refused behind newer checkpoints; `resume.from`
on the copied file is the way through.

The step number alone does not decide, in either direction. A restart or a
rewind begins below the final artifact, so a checkpoint of a run that started
after the artifact was finished counts at any step. `--no-resume` does not delete the
older run's checkpoints, so after a shorter restart they stay ahead of a finished
artifact and would block every later run. A checkpoint whose run started
(`ss_training_started_at`) before the final artifact was finished
(`ss_training_finished_at`) therefore does not count. The headers are compared
rather than the file times, which a copied directory does not keep; when either
is missing the step numbers decide alone. A run with no steps left to train is
let through, since it writes nothing, with a warning when a later run was
interrupted.

The error names the last checkpoint of the run that started last, not the
highest-numbered one, and says when the higher-numbered ones are leftovers. That
checkpoint is also compared with the config the way the final artifact is. When
it was trained on another dataset folder, base model or set of sites, the error
does not offer `--resume`, which would relabel those weights, and names
`output.dir` and `--no-resume` instead. Another `output.name` would not help:
checkpoint file names do not carry it.

**Timestep and noise draws follow the step (Decision 7).** Decision 7 lists the
RNG stream as not restored and waits for burn to add RNG save/restore. It did
not say what that meant in practice: `AB::seed(config.seed)` ran at every start,
so every resumed segment drew the same timesteps and noise as the one before
it, and an adapter trained in several sessions saw far fewer distinct draws than
steps. burn's RNG is also process-global, so concurrent runs in `loractl-api`
perturbed each other's draws.

RNG save/restore is not needed. The draws are now a pure function of
`(seed, global step, row)` (`crates/loractl-core/src/draws.rs`), the way caption
dropout already worked. With the sidecar restored and `lora.dropout: 0`, a
resumed run on ndarray reproduces the uninterrupted one exactly, and
`tests/resume.rs::a_run_resumed_twice_matches_the_uninterrupted_run` asserts it.
The first entry under "What would revive this" is therefore done, except for
LoRA dropout masks, which still come from burn's RNG; the resume `Warning` names
them when `lora.dropout` is set. A source without a recorded step count restarts
the draws along with the numbering.

The loss values of a given seed changed once with this. The objective and the
timestep distribution did not: the draws go through the same `flow::logit_to_t`
that the golden pins.

**Considered: `burn_train::checkpoint` (Decision 5, #214).** burn-train has a
checkpointer, so `crates/loractl-core/src/resume.rs` was compared with it at
0.21.0, the pinned version, and at 0.22.1. The module stays as it is.

- burn keys the optimizer record by `ParamId`, which is random per construction,
  and `import_adapters` mints new ids. A record written by burn would restore
  nothing here, without an error. 0.22.1 still keys it that way.
- Most of the module is loractl's own policy: the source checks, the provenance
  states, the step-count match between adapter and sidecar, the site-path keys
  and the operator message. Delegating would replace only the file read and
  write, and would add a dependency and a second file format.
- `LearningCheckpointer` needs a `Learner` and panics on IO errors.
  `KeepLastNCheckpoints` deletes `epoch - N`, which names no file when
  checkpoints are numbered by step.

Revisit if burn keys optimizer records by module path on load, or if the kohya
file stops being the resume source.

## Addendum (2026-12-23)

**The header records every run (#296).** It was built from the current config and
dataset, so a resumed file claimed that its last run had trained all its steps on
the current data. `ss_loractl_run_history` now holds one entry per run: first and
last step, start time, dataset hash, image count, peak learning rate and the
source's file name. A resume copies the source's list and appends its own entry
(`crates/loractl-core/src/history.rs`). The rest of the header still describes the
last run, because the tools that read those keys expect one value.

- The dataset hash covers each image's file name, bytes and caption, not the
  settings. When it differs from the source's, the resume `Warning` says so. It is
  not refused: Decision 3's workflow of extending an adapter includes extending
  its data.
- The header travels with every shared LoRA, so an entry holds no caption, image
  name or path.
- Steps whose run left no history get an entry marked `unrecorded`. A list that
  does not end at the file's `ss_steps` is treated as missing.
- A run that trains no step adds no entry.

Not added: a hash of the source's weights, which would let a chain of files be
verified and not only described. #296 leaves that question open.

**A sidecar must come from the same run (Decision 6, #297).** The step count alone
let one case through. The adapter is written before its sidecar, so a run
restarted in a used directory and killed between the two left its `checkpoint-N`
beside the older run's sidecar for the same N. The sidecar now also records its
run's start time, and one that differs from the adapter's
`ss_training_started_at` is skipped and named. Files without a start time are
compared by step count, as before. Times are whole seconds, so two runs that
started within the same second are not told apart.

## Addendum (2026-12-23): burn 0.22

The sidecar format did not change, and a 0.21 run's artifacts resume (#79).

- The moments no longer come from `Optimizer::Record`, whose replacement has
  private fields. `resume.rs` reads and writes them through the record's burnpack
  bytes, which name each entry `{param_id}.momentum.{field}`. Parameter ids are
  still random per construction, so Decision 5's rejection of burn's own format
  stands.
- burn would build a loaded optimizer state on its default device, the best backend
  compiled in. In a `cuda,wgpu` build that made a CPU resume fail on a machine
  without CUDA. `src/adamw.rs` wraps burn's AdamW and keeps the loaded moments on
  the host until the first step says where they belong.
- burn still cannot save or restore its RNG state.
- safetensors 0.8 writes through a temporary file with mode 0600. The atomic
  writer restores the ordinary mode.

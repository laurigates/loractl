# Usage

## Training & the correctness harness

- **Default trainer.** `loractl train` runs the real `BurnTrainer` on a seeded
  synthetic classification set — no network, no dataset needed (it warns that
  this is the synthetic demo). Point `model.base` at a `krea/Krea-2-Raw`-layout
  directory instead and core's `select_trainer` routes to the
  `DiffusionTrainer`.
- **Checkpoints** and the final adapter are written as real, interoperable
  **`.safetensors`** files — only the trainable LoRA tensors, never the frozen
  base — with a JSON sidecar carrying the seed/shape to reconstruct the base,
  and (on the diffusion path) an embedded `__metadata__` header carrying the
  trigger words and training record (see [below](#adapter-metadata--trigger-words-and-the-training-record)).
- **Resume** (diffusion path). Re-running a config against an output dir that
  already holds an adapter *continues* it. See [Extending or resuming a
  run](#extending-or-resuming-a-run).
- **Learning-rate schedules** (#212). `optim.lr` is the peak rate; an optional
  `optim.schedule` block adds linear warmup and a `linear` / `cosine` /
  `exponential` / `step` decay (`constant` is the default, so existing configs
  are unchanged — see `config/examples/lora.yaml`). The rate is a pure function
  of the global step, so a resumed run continues on the curve rather than
  restarting its warmup; each `step` event carries the rate that was applied.
  Warmup and the `linear` / `cosine` decay match diffusers and kohya exactly
  (step 1 of a warmup runs at rate 0; pinned by a golden, #247). Resuming with a
  different `steps` changes the decay horizon and is reported as a warning.
- **Caption dropout** (#219). `dataset.caption_dropout_rate` (default `0.0`)
  replaces an example's caption with the empty string for a step with that
  probability, so the adapter also trains the unconditional branch that
  classifier-free guidance is built from (kohya's `--caption_dropout_rate`).
  Applied per example at batch assembly from a seeded host-side generator keyed
  by `(seed, global step, row)` — so it varies across epochs and a resumed run
  reproduces it — against one shared cached empty-caption conditioning. Off by
  default; see `config/examples/lora.yaml`. Before the first step the run
  reports how many rows it will train unconditioned (`caption dropout: 37 of
  400 rows over steps 1..=200 (9.3%)`, #251), exact rather than estimated
  because the generator is pure.
- **Per-tag caption dropout** (#220). `dataset.caption_tag_dropout_rate`
  (default `0.0`) drops each comma-separated tag with that probability,
  independently (kohya's `--caption_tag_dropout_rate`), so tags that are on
  every caption still work in a prompt that has only some of them. It does not
  detach a look that every image shares from its token; that needs images
  without it. See [Per-tag caption dropout](configuration.md#per-tag-caption-dropout) for the
  cost.
- **Numerics proof.** `just test` runs an always-on, offline test that pins the
  LoRA toy's trained factors and per-step losses against a checked-in PyTorch
  golden (`1e-5` tolerance; frozen base bit-exact), plus a black-box
  convergence test. `just test-mnist` adds an opt-in real-MNIST accuracy proof.

## Stopping a run

Ctrl-C ends a run after the step in progress, saves `checkpoint-N.safetensors`
and exits with code 130. The message names the file and the `--resume` option
that continues from it. A model load is not interrupted, so stopping can take a
while before step 1. A sample image being rendered is abandoned, and one more
step may run after it. A second Ctrl-C quits at once without saving.

## Extending or resuming a run

This applies to the diffusion trainer. The synthetic and MNIST demo trainers
never resume: a rerun starts over.

`steps` is a **total**. To train a finished 500-step LoRA to 1000 steps, set
`steps: 1000` and run the same config again: it loads
`<output.dir>/<output.name>.safetensors` and runs steps 501 to 1000. Running a
finished config again without raising `steps` trains nothing and leaves the file
as it is.

| Flag | Effect |
|---|---|
| `--resume <file>` | Continue from this file, such as a `checkpoint-N.safetensors` |
| `--no-resume` | Start over, even though the output dir holds an adapter |
| `--resume-unfinished` | Accept an adapter at the final path whose metadata says its run did not finish |

The weights, the step count and the optimizer state (from
`<name>.optim.safetensors`, next to the adapter) carry over. Timesteps and noise
depend only on the seed and the step number, so they continue as well. The masks
of `lora.dropout` do not. The run prints a warning that says what was and was
not restored.

Before you extend a run:

- **The final file is overwritten.** The 500-step version stays available as
  `checkpoint-500.safetensors`. Adapters finished with version 1.1.0 or earlier
  have no such file, so copy theirs (and `<name>.optim.safetensors`) first.
  Checkpoint names hold only the step number, so give each experiment its own
  `output.dir`; another `output.name` is not enough.
- **After an interruption, name the checkpoint.** A plain rerun stops when the
  output dir holds a checkpoint newer than the final file, or checkpoints and no
  final file. It prints the `--resume` command for the newest one and does not
  pick it up by itself. Checkpoints older than the final file are ignored. Moving
  a finished adapter out of the output dir has the same effect, because its
  `checkpoint-N` stays: pass `--no-resume` or use a new `output.dir` to train
  again. A killed run can leave a `*.tmp<number>-<number>` file, which is safe to
  delete.
- **Keep `lora.rank` and `lora.alpha`.** Changing either one is an error.
- **Keep the base model, the dataset folder's name and `lora.targets`.** If one
  of them differs, a plain rerun stops, because the adapter at that path looks
  like another experiment's. `--resume <file>` accepts a different base model or
  folder name; different targets are always an error.
- **`linear` and `cosine` schedules follow the new total**, so the learning rate
  jumps back up at step 501. The run warns about this.
- **`--no-metadata` files have no step count.** The weights load, but numbering
  restarts at 1, so `steps: 1000` trains 1000 more steps.

**Changing the images or captions in between** is allowed. The remaining steps use the new
images and captions, and only what changed is re-encoded. The resume warning says so when the
dataset is different, unless the source is from version 1.2.0 or earlier, which
recorded no dataset hash. A new image gets fewer passes than the others,
and the earlier steps keep the influence of the old captions. That is fine for
caption fixes or a few extra images. After changing the trigger word, rewriting
most captions or removing bad images, start over with `--no-resume` and a new
`output.dir`.

The reasons behind these rules are in
[ADR-0012](adrs/0012-diffusion-resume-semantics.md).

## Loss / LR curve (opt-in `plot` feature)

A finished run normally leaves no visual record — the `TrainEvent` stream is
rendered live and gone. Build the CLI with the `plot` feature and `loractl train`
also writes **`<output.dir>/<output.name>.curve.png`** beside the adapter (same
stem) at the end of the run: the loss series on top, the learning rate beneath it (flat
unless `optim.schedule` is set), both against step.

```
cargo install --path crates/loractl-cli --features plot      # or: just install wgpu,plot
```

Off by default so the stock build stays small. It is a renderer over the same
event stream as the progress bar (core is untouched), pure Rust — `plotters`
with an embedded font, no system freetype/fontconfig. A failed plot is logged
as a warning and **never fails the run**: the adapter already exists by then.
It is only written when the run reaches `Finished`, so an aborted run leaves
no curve. Vertical lines mark where the run wrote a checkpoint (orange) or a
validation sample (green, half height). Steps with a NaN/inf loss are omitted
with a warning saying how many. `just lint-plot` / `just test-plot` cover it in
CI.

While it trains, the same build appends every step, checkpoint and sample event
to **`<output.dir>/<output.name>.steps.jsonl`**, one line each in the wire shape
of [`docs/api/events.md`](api/events.md). A resumed run restores the steps
before its own from the log beside its resume source, so its curve covers the
whole training. For a final adapter that is the log with the same stem; for a
`checkpoint-N` file it is `<output.name>.steps.jsonl` under the resuming run's
`output.name`, so resuming a checkpoint under a new name does not find the
earlier steps. To keep them, first copy the old log to the new name beside the
checkpoint. Rows at or after the resume step are dropped: resuming from an
earlier checkpoint discards the abandoned branch, and a fresh run starts the log
over. A run with no step left to train plots everything in the log. Steps trained by a build without the feature are missing from the log.
When earlier steps are missing, the run warns and names the log it looked for.

## Sampling & adapter I/O

`loractl sample` runs a real, reproducible forward pass through a saved
adapter. Because `LoraMlp` is a synthetic classifier with no tokenizer, a
prompt is hashed into a seed that deterministically derives the input — an
honest, reproducible effect, distinct from text generation (the CLI prints this
framing). Setting `output.sample_every: N` writes periodic validation samples
during training: a JSON file from the synthetic trainer, and
[images](configuration.md#sample-images) from a Krea 2 run. Design and trade-offs:
[ADR-0002](adrs/0002-adapter-format-and-sample-semantics.md).

```sh
cargo run -p loractl-cli -- sample output/my-lora.safetensors --prompt "a test prompt"
```

## Adapter metadata — trigger words and the training record

Every interop export (checkpoints and the final adapter) carries a
safetensors `__metadata__` header, the JSON block ahead of the tensor data
that ComfyUI, Forge, A1111, and Civitai read a LoRA's provenance from. loractl
writes both ecosystem vocabularies: kohya-ss/sd-scripts' `ss_*` training record
(`ss_network_dim`/`ss_network_alpha`, `ss_learning_rate`, `ss_optimizer`,
`ss_bucket_info`, `ss_tag_frequency` derived from your captions, …), Stability
AI's `modelspec.*` fields, and the two `sshs_*` file hashes
sd-webui-additional-networks indexes by.

Everything a run already knows is **derived** — you only configure what it
cannot infer:

```yaml
metadata:
  trigger_words: ["sks dog"]   # -> ss_trained_words + modelspec.trigger_phrase
  title: SKS dog
  author: you
  license: apache-2.0
  tags: [dog, pet]
```

`--trigger-word` overrides the list per run; `metadata.embed: false` (or
`--no-metadata`) writes no header at all, for a byte-reproducible export. The
block applies to the **diffusion** trainer's exports — the synthetic/MNIST
demo writes a burn-native adapter plus a JSON sidecar and ignores it.

Which keys a consumer actually reads is recorded (with where it was checked)
in `crates/loractl-core/src/metadata.rs` — notably `ss_tag_frequency`, which
is what surfaces a trigger word in A1111's LoRA metadata editor.
Read any `.safetensors` file's header back — tensors are never touched, so it
is instant even on a multi-gigabyte checkpoint:

```sh
loractl inspect output/my-lora.safetensors        # grouped listing
loractl inspect output/my-lora.safetensors --json # the raw map
```

Two limits to know about:

- **Most of the header describes only the latest run.** After a resume, the start
  time, settings and dataset facts are those of the last run. The runs before it
  are in the *run history* that `inspect` prints: one line per run with its steps,
  start time, image count, dataset hash, learning rate and the file it resumed
  from. Two runs with the same dataset hash used the same images and captions.
  Steps from a file without a history (version 1.2.0 or earlier,
  `--no-metadata`, another tool) are listed as not recorded.
- **Your captions are in the file.** `ss_tag_frequency` holds every
  comma-separated piece of every caption, and a caption without commas appears
  whole. `--no-metadata` leaves them out, along with the trigger words and the
  step count.

## HTTP API

`just serve` runs `loractl-api` (bind via `LORACTL_API_ADDR`, default
`127.0.0.1:3000`) — the same event pipeline as the CLI, rendered as JSON over
SSE:

- `POST /runs` — start a run from a JSON `TrainConfig`; returns
  `201 {"id":1,"events_url":"/runs/1/events"}`.
- `GET /runs/{id}/events` — SSE stream: full replay from event 0, then live
  tail, ending with exactly one terminal event (`finished`/`failed`).

The API is **unauthenticated by default**; the localhost bind is what makes
that safe and it is enforced — a non-loopback bind refuses to start unless
`LORACTL_API_TOKEN` is set. Output paths are confined under
`LORACTL_OUTPUT_BASE` and dataset/model paths under `LORACTL_INPUT_BASE`, with `LORACTL_MAX_CONCURRENT_RUNS` and
`LORACTL_RUN_RETENTION` bounding concurrency and memory. The full wire contract
lives in [docs/api/events.md](api/events.md); the design decisions in
[ADR-0003](adrs/0003-http-api-event-streaming.md).

## Real base models

loractl's first real base model was the **GPT-2 family**
(`openai-community/gpt2`): a hand-built, pre-LayerNorm GPT-2 loads unmodified HF
safetensors via `burn-store` and re-expresses the forward pass, checked against
PyTorch for parity stage by stage (always-run tiny fixture + opt-in real
`gpt2`). See [ADR-0001](adrs/0001-first-real-target-model.md). The current
target is **Krea 2** ([`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw)),
an open-weights ~12B rectified-flow image model — its
VAE, text encoder, MMDiT denoiser, dataset pipeline, and end-to-end
`DiffusionTrainer` are all in place. See
[ADR-0004](adrs/0004-krea2-image-diffusion-target.md) and the
[roadmap](roadmap.md). The second image model is **MOSS-Image**
(`model.variant: moss-image`), which has only been run on tiny test weights so
far: see [its settings](configuration.md#moss-image) and
[ADR-0016](adrs/0016-moss-image-target.md).

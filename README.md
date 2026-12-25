<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/header-dark.png">
  <img alt="loractl — a terminal-native LoRA trainer" src="docs/brand/header-light.png" width="440">
</picture>

**A terminal-native LoRA trainer, in Rust.**

[![CI](https://github.com/laurigates/loractl/actions/workflows/ci.yml/badge.svg)](https://github.com/laurigates/loractl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](Cargo.toml)

</div>

Most LoRA trainers bolt a half-baked web GUI onto a Python training core.
`loractl` inverts that: the **CLI is the primary surface** — config-driven,
completion-friendly, pipe-able — and a GUI, if anyone wants one, is just
another renderer layered on the same core over an API. The name says the
thesis: a `*ctl` tool, like `kubectl` or `systemctl`.

> **Status.** An early-stage learning project. The text-domain harness
> (M1–M5) and the Krea 2 image-diffusion stack (M6–M15) have landed, including
> the real-run interop proof — a LoRA trained on `krea/Krea-2-Raw` visibly
> conditions Krea-2-Turbo generation in ComfyUI, on a 24 GB card. Full
> milestone history: **[docs/roadmap.md](docs/roadmap.md)**.

## Why

- **The pipeline is the product.** No GUI plumbing to distract from
  dataloading, bucketing, the LoRA module, and the training loop.
- **CLI-first UX.** `clap`-generated shell completions, YAML configs with
  env/flag overrides, structured progress output.
- **GUI-optional by construction.** Core emits events; it never draws. The CLI
  renders them as a progress bar, and the HTTP API streams the same events as
  JSON — a GUI is just one more renderer.

## Architecture

Three crates, one direction of dependency (`cli → core`, `api → core`):

| Crate | Role |
|---|---|
| `loractl-core` | The pipeline: config schema, `TrainEvent` stream, `Trainer` trait, the LoRA modules + trainers, model loaders, generic adapter injection + kohya-ss export. **No CLI, no stdout.** |
| `loractl-cli` | The `loractl` binary. Parses args, layers config, renders events. |
| `loractl-api` | The HTTP/SSE server: streams the same events as JSON for an optional GUI. |

The load-bearing rule: **`loractl-core` never imports `clap` and never
prints.** A trainer reports progress by emitting `TrainEvent`s through a
callback; the caller decides how to surface them. That single discipline is
what makes "someone can build a GUI later" true instead of aspirational.

## Install

Releases from the first one after 0.23.0 ship prebuilt `loractl` binaries for
Apple Silicon macOS and x86_64 Linux (default features, no GPU backends; see
[ADR-0014](docs/adrs/0014-binary-releases-with-dist-and-homebrew.md)):

```sh
brew install laurigates/tap/loractl
```

The shell installer is attached to each
[GitHub Release](https://github.com/laurigates/loractl/releases). To build
from source, including GPU backends, use the Quickstart below.

## Quickstart

```sh
# Build
cargo build

# Scaffold a starter config from a template (presets: synthetic, wgpu, flow, krea2)
cargo run -p loractl-cli -- init --preset krea2 -o config/my-lora.yaml

# Train the default synthetic LoRA-MLP demo from the example config
cargo run -p loractl-cli -- train config/examples/lora.yaml

# Override config fields from the CLI...
cargo run -p loractl-cli -- train config/examples/lora.yaml --lr 5e-5 --steps 2000

# ...or from the environment
LORACTL_OPTIM__LR=5e-5 cargo run -p loractl-cli -- train config/examples/lora.yaml
# Unknown keys fail the load, in the file and under a LORACTL_<SECTION>__ env
# var alike. Other LORACTL_* variables (API_TOKEN, OUTPUT_BASE, …) are not
# config and are left alone.

# Say more (or less): -v info, -vv debug, -vvv trace; -q errors only.
# Warnings print by default; RUST_LOG, when set, overrides these flags.
cargo run -p loractl-cli -- -v train config/examples/lora.yaml

# Generate shell completions
cargo run -p loractl-cli -- completions zsh > ~/.zfunc/_loractl
```

Recipes live in the `justfile` (`just` to list): `just build`, `just init`,
`just train`, `just completions fish`, `just lint`, `just fmt`, `just test`.

### Install

The workspace root is a virtual manifest, so `cargo install` must point at the
CLI crate. Default features are **empty** (CPU/ndarray only — this keeps `just
test` and CI offline and GPU-free), so pick the backend feature for your
hardware:

| Host | Features | Command |
|---|---|---|
| Any (CPU only) | — | `cargo install --path crates/loractl-cli` |
| macOS / Apple Silicon | `wgpu` (Metal) | `cargo install --path crates/loractl-cli --features wgpu` |
| macOS / Apple Silicon, for bf16 (untested) | `metal` | `cargo install --path crates/loractl-cli --features metal` |
| Linux + NVIDIA, CUDA toolkit (`nvcc`) | `cuda,wgpu` | `cargo install --path crates/loractl-cli --features cuda,wgpu` |
| Linux without the CUDA toolkit | `wgpu` (Vulkan) | `cargo install --path crates/loractl-cli --features wgpu` |

`just install` runs this detection for you and prints what it picked; override
with `just install <features>` or `just install cpu`. On a Linux/NVIDIA host
that lacks the CUDA toolkit, `just install-cuda` installs it from NVIDIA's
official apt repo (toolkit only, never the driver). The first `cuda` build also
downloads a prebuilt LLVM (45 MB, 320 MB unpacked in `~/.local/share/tracel`).

When `~/.zfunc` exists, `just install` also rewrites `~/.zfunc/_loractl` from the
new binary, so zsh completions match it. A plain `cargo install` does not.

Beyond the backends, one opt-in CLI feature exists: `plot` (see [Loss / LR
curve](#loss--lr-curve-opt-in-plot-feature)).

A compiled-in feature only makes a backend *available* — the backend a run
actually uses is selected at runtime by `compute.backend` (see [Compute
backend](#compute-backend)), and selecting one the binary wasn't built with
fails loudly rather than falling back to CPU. The HTTP/SSE server is a
separate, CPU-only binary: `cargo install --path crates/loractl-api`.

## Usage

### Training & the correctness harness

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
  without it. See [Per-tag caption dropout](#per-tag-caption-dropout) for the
  cost.
- **Numerics proof.** `just test` runs an always-on, offline test that pins the
  LoRA toy's trained factors and per-step losses against a checked-in PyTorch
  golden (`1e-5` tolerance; frozen base bit-exact), plus a black-box
  convergence test. `just test-mnist` adds an opt-in real-MNIST accuracy proof.

### Stopping a run

Ctrl-C ends a run after the step in progress, saves `checkpoint-N.safetensors`
and exits with code 130. The message names the file and the `--resume` option
that continues from it. A model load is not interrupted, so stopping can take a
while before step 1. A second Ctrl-C quits at once without saving.

### Extending or resuming a run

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
[ADR-0012](docs/adrs/0012-diffusion-resume-semantics.md).

### Loss / LR curve (opt-in `plot` feature)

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
of [`docs/api/events.md`](docs/api/events.md). A resumed run restores the steps
before its own from the log beside its resume source, so its curve covers the
whole training. For a final adapter that is the log with the same stem; for a
`checkpoint-N` file it is `<output.name>.steps.jsonl` under the resuming run's
`output.name`, so resuming a checkpoint under a new name does not find the
earlier steps. To keep them, first copy the old log to the new name beside the
checkpoint. Rows at or after the resume step are dropped: resuming from an
earlier checkpoint discards the abandoned branch, and a fresh run starts the log
over. A run with no step left to train plots everything in the log. Steps trained by a build without the feature are missing from the log.
When earlier steps are missing, the run warns and names the log it looked for.

### Sampling & adapter I/O

`loractl sample` runs a real, reproducible forward pass through a saved
adapter. Because `LoraMlp` is a synthetic classifier with no tokenizer, a
prompt is hashed into a seed that deterministically derives the input — an
honest, reproducible effect, distinct from text generation (the CLI prints this
framing). Setting `output.sample_every: N` writes periodic validation samples
during training. Design and trade-offs:
[ADR-0002](docs/adrs/0002-adapter-format-and-sample-semantics.md).

```sh
cargo run -p loractl-cli -- sample output/my-lora.safetensors --prompt "a test prompt"
```

### Adapter metadata — trigger words and the training record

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

### HTTP API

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
lives in [docs/api/events.md](docs/api/events.md); the design decisions in
[ADR-0003](docs/adrs/0003-http-api-event-streaming.md).

### Real base models

loractl's first real base model was the **GPT-2 family**
(`openai-community/gpt2`): a hand-built, pre-LayerNorm GPT-2 loads unmodified HF
safetensors via `burn-store` and re-expresses the forward pass, checked against
PyTorch for parity stage by stage (always-run tiny fixture + opt-in real
`gpt2`). See [ADR-0001](docs/adrs/0001-first-real-target-model.md). The current
target is **Krea 2** ([`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw)),
an open-weights ~12B rectified-flow image model — its
VAE, text encoder, MMDiT denoiser, dataset pipeline, and end-to-end
`DiffusionTrainer` are all in place. See
[ADR-0004](docs/adrs/0004-krea2-image-diffusion-target.md) and the
[roadmap](docs/roadmap.md).

## Config

A run is fully described by a YAML config (see `config/examples/lora.yaml`).
Precedence, lowest to highest: **YAML file → `LORACTL_`-prefixed env vars →
CLI flags.** Nested keys use `__` in env vars (`LORACTL_OUTPUT__DIR=/tmp/out`).

### Dataset

The diffusion path reads a **kohya-style folder**: images alongside same-stem
`.txt` caption files. An image with no caption file trains as an
*unconditional* example — valid data, not an error.

```yaml
dataset:
  path: /path/to/my-images   # images + same-stem .txt captions
  resolution: 512            # must be a multiple of 16
  batch_size: 1              # per bucket — batches never mix buckets
  # Optional (both default off — see "Bucketing knobs" below):
  # no_upscale: false        # never enlarge an image to fill its bucket
  # bucketing: aspects       # aspects | grid
  # min_bucket_resolution:   # grid only; defaults to resolution / 2
  # caption_dropout_rate: 0.05  # (#219) chance per example per step that the
  #                          # caption is replaced by "" — default 0 (off)
  # caption_tag_dropout_rate: 0.2   # (#220) chance per tag — default 0 (off)
  # caption_tag_dropout_variants: 4 # cached tag subsets per caption
  # caption_keep_tags: 1            # leading tags that never drop
```

- **Any size and aspect ratio is accepted — no pre-processing needed.** Each
  image is cover-resized and center-cropped into the nearest of seven
  aspect-ratio buckets (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16), each sized to
  roughly `resolution²` pixels. That crop is **lossy at the edges**: an image
  far from every bucket's aspect loses the overflow, so crop it yourself when
  the subject sits near a border — or see `bucketing: grid` below.
- **`.png`, `.jpg`, `.jpeg` only** — images in other formats (`.webp`, `.heic`,
  `.tiff`, …) are skipped. A run warns once about them before the encode phase,
  with the count and the first few names, and `loractl captions check` lists
  them all. A folder holding nothing else fails fast (`no .png/.jpg/.jpeg images
  found in …`).
- **`resolution` must be a multiple of 16** (Krea 2's compression × patch
  grid). An unaligned value is a config error, not a panic.

#### Captions

A trait you describe in the captions tends to attach to those words; a trait you
leave out is learned as part of the trigger. To keep a hairstyle from becoming
part of a person, describe it in the photos that have it and include photos
without it: `a photo of sks woman with tight braids, outdoors`.

```sh
loractl captions check path/to/my-images --trigger-word "sks woman"
```

This reports missing and empty captions, captions without the trigger, image
files that training skips, caption files with no image, and phrases that at least
80% of the captions share. A shared phrase is a trait the captions cannot
separate well, so it needs more varied photos. The command changes nothing.

`captions draft` writes a first version for images that have no caption file,
using any program you supply:

```sh
loractl captions draft path/to/my-images --with ./my-captioner --trigger-word "sks woman"
```

loractl runs `my-captioner IMAGE` once per image and saves what it prints,
putting the trigger in front if it is missing. Existing `.txt` files are never
changed, and arguments after `--` are passed to the program. Read the drafts
before training: anything they leave out is learned as part of the trigger.

[`scripts/caption-openai.py`](scripts/caption-openai.py) is a ready-made
captioner for any OpenAI-compatible vision server, such as a local Ollama:

```sh
CAPTION_MODEL=<vision-model> loractl captions draft path/to/my-images --with scripts/caption-openai.py --trigger-word "sks woman"
```

#### Per-tag caption dropout

Each tag subset is a separate text encoding (60 MiB on Krea 2), so subsets are
not drawn freely at every step. Each caption gets
`caption_tag_dropout_variants` of them, encoded up front, and training cycles
through them, one per epoch.

- **Cost.** At the default 4 variants, 50 images need up to 200 extra encodes
  and 11.7 GiB of cache on top of the 2.9 GiB for the captions. Equal subsets
  of a caption are stored once, so the real figure is lower. The run warns with
  the number of encodes and their size before the first one, and skips variants
  it is too short to reach (one is used per epoch).
- **Reuse.** The subsets depend on the caption, the file name, the rate and
  `caption_keep_tags`, not on `seed`, so a seed or learning-rate sweep shares them. Raising the variant
  count encodes only the new ones.
- **`caption_keep_tags: 1`** keeps the first tag, normally the trigger word, so
  no image is ever trained with another tag but without the trigger. Set it to
  `0` to let the trigger drop as well.
- **Choosing the count.** For two tags that can both drop, the share of images
  that never show one without the other is about 21% at rate 0.2 with 4
  variants, and 5% with 8. At rate 0.1 it is 45% and 20%. Use 8 or more at low
  rates or for sets of about 10 images. These are computed, not measured on a
  trained adapter.
- **Tag captions only.** A sentence is split at its commas too. A run whose
  captions have nothing to drop is refused.
- **Cleaning up.** `loractl cache prune` removes the variants of edited or
  deleted captions. It keeps those of a rate you no longer use; delete them with
  `rm <dataset>/.loractl-cache/*.tagdrop.safetensors`.

With `caption_dropout_rate` also set, the whole caption is decided first.

#### Bucketing knobs

Two opt-in knobs change *which* box an image is fitted to. Both are
YAML + env only (`LORACTL_DATASET__NO_UPSCALE`, `LORACTL_DATASET__BUCKETING`,
`LORACTL_DATASET__MIN_BUCKET_RESOLUTION`) — there is no CLI flag, because
these are properties of a dataset, not of an invocation. A typo'd
`no_upscaled:` fails the load with the offending key named, like any unknown
key in the config (#246).

`no_upscale: true` stops a small image being enlarged to fill its bucket.
Instead of Lanczos-inventing detail, it gets a smaller 16-px-aligned box of
the same aspect that fits inside the source (a 40×40 thumbnail in a 512px
dataset trains as a 32×32 box, which is visible in the exported
`ss_bucket_info` and is a near-useless example either way). Images that
already cover their bucket are untouched. **One exception, by construction:**
boxes are floored at 16×16, since a zero-sided bucket is not a bucket — so a
source under 16 px on a side is still scaled up into a 16×16 box. Nothing
else is.

`bucketing: grid` replaces the seven fixed ratios with a kohya-style
symmetric 2-D grid: every aligned box whose area fits inside `resolution²`
and whose shorter side is at least `min_bucket_resolution` (default
`resolution / 2`), plus each box's transpose — 65 buckets at 512/256. The
trade, measured offline over the whole 0.25–4.0 aspect range:

| source | `aspects` (default) | `grid` (512 / 256) |
|---|---|---|
| worst case over 0.25–4.0 | **55.2 %** discarded | **3.8 %** discarded |
| 4:1 banner (1600×400) | 688×384, 55.2 % lost | 1024×256, **0 %** |
| 3:1 (3000×1000) | 688×384, 40.3 % lost | 864×288, **0 %** |
| 4:3 photo (1024×768) | 592×448, **0.9 %** lost | 592×432, 2.7 % lost |

Read the last row before switching: **grid mode is a large win for extreme
aspects and a small loss for ordinary 4:3/3:2 photography**, because the
hand-picked list nails exactly the ratios it was built for while the 16-px
grid quantizes aspect to ~3 %. That is why `aspects` stays the default.

Two consequences worth planning for:

- **More buckets means more partial batches.** Batches never mix buckets, so
  65 grid buckets over a 20-image folder leaves most batches at size 1:
  `batch_size` quietly stops being honored, and the exported
  `ss_num_batches_per_epoch` / `ss_num_epochs` change with it. The encode
  phase reports the bucket and batch counts it actually produced — read that
  line. Grid mode earns its keep on aspect-diverse datasets, not small ones.
- **The bucket count scales with `resolution`, not just with
  `min_bucket_resolution`.** 65 buckets is the count at 512/256; the same
  ratio at 1024 gives 129, and the lowest `min_bucket_resolution` the
  validator accepts (`resolution / 4`) gives 193 at 512px, 385 at 1024px and
  769 at 2048px. A validation error names the field for every rejected value,
  including a `min_bucket_resolution` equal to `resolution` (which would leave
  only the square bucket) and one set at all under `bucketing: aspects`
  (where it means nothing).
- **Switching `bucketing` re-encodes every latent** (the cache key carries the
  bucket box, and essentially every box changes), so expect a long `encoding`
  phase on the first run. It does **not** re-encode the conditioning, which is
  the expensive half — the text encoder is keyed on caption identity, not
  geometry. Flipping `no_upscale` re-encodes only the images it actually
  affects.

Latents and conditioning are encoded once and cached under
`<dataset>/.loractl-cache/`, keyed by file name, **content**, bucket shape, and
encoder identity. Editing `dog.png` or `dog.txt` in place therefore re-encodes
just that image or caption on the next run, and undoing the edit reuses the
earlier entry. Superseded entries stay on disk (about 60 MiB per Krea 2
caption) until you prune them, which should not be done while a run is using
the dataset:

```sh
loractl cache prune path/to/my-images --dry-run  # list what would go
loractl cache prune path/to/my-images
```

A cache written before keys included content is not reused, because it cannot be
checked against the current files: the first run re-encodes the dataset, and
`cache prune` removes the old entries.

Two runs over the same `dataset.path` **share** that cache — the key
holds no run identity — which is the point (a rank/lr sweep pays
the encode once). Each file is written to a temp name and renamed into place,
so a concurrent or interrupted run leaves no half-written cache entry behind.

The encode phase decodes and resizes images **across all cores** while the VAE
and text encoder run one example at a time (they are GPU-bound and cannot be
parallelized). Set `RAYON_NUM_THREADS=1` to force the old fully-serial
behaviour — the cached tensors are bit-identical either way, so this is a
debugging lever, never a correctness one. It is also the lever to reach for on
a small machine: each in-flight decode holds the full-frame resized image,
which for an extreme aspect is much larger than the bucket (a 4000×250 banner
into a 688×384 bucket resizes to 6144×384 before the crop), and up to one
decode per core is in flight. `no_upscale: true` caps that too, since a fitted
box never scales the source up.

The pipeline itself — bucket generation, the cache layout and its fingerprint
keying, and the encode-once-per-example contract — is documented in
[`crates/loractl-core/src/dataset.rs`](crates/loractl-core/src/dataset.rs).

### Compute backend

An optional `compute:` block selects the backend and device at run time:

```yaml
compute:
  backend: ndarray          # ndarray (default, CPU) | wgpu (GPU) | metal | cuda | tch
  device: 0                 # GPU ordinal; ignored by ndarray
  precision: f32            # f32 (default) | f16 (wgpu only) | bf16 (metal only); both halve weight memory, see below
  grad_checkpointing: false # recompute activations during backward (numerically identical)
  quant: none               # none (default) | int8 | int4 (frozen-base quant; ndarray/cuda + f32 only)
```

- **`ndarray`** is the default and always available — no build feature, so
  `just test` and CI stay offline and GPU-free.
- **`wgpu`** is the GPU backend (Metal on macOS, Vulkan/DX12 elsewhere), opt-in
  behind a build feature and the one GPU path verified on the dev machine
  (`just test-wgpu` — an end-to-end training smoke on the small synthetic
  model; burn#5162 needs the MMDiT graph to fire, which this smoke never
  builds — see `.claude/rules/burn-wgpu-metal-numerics.md`).
- **`metal`** (macOS) uses burn's native Metal shaders and is the one backend
  with bf16, the dtype the Krea 2 checkpoint ships in. It replaces the `candle`
  backend, which burn 0.22 no longer has. **No training run has been made on it
  yet.**
- **`cuda`** (needs the NVIDIA driver and CUDA toolkit to run) is wired into both
  trainers, **f32-only** — under burn 0.21 the non-f32 autodiff produced
  exactly-zero adapter gradients on cuda
  ([burn#5162](https://github.com/tracel-ai/burn/issues/5162)). cuda f32 was
  the first fully-clean GPU configuration: the wgpu f32 path matched CPU
  bit-identically only with the input-tracking workaround, and every f16 path
  was broken on both backends. These GPU results are from burn 0.21 and have not
  been repeated on 0.22. `tch` (libtorch) remains compile-gated.

Selecting a GPU backend in a binary built **without** its feature fails loudly
(never a silent CPU fallback). The GPU backend is a **portability** target (the
loop runs, loss decreases), not a bit-exact numerics one — the numerics-golden
tests stay on ndarray, since GPU float-reduction order differs.

A device keeps the float precision of the first run that uses it. `loractl-api`
therefore refuses a later run at another precision on the same device; restart it
to change precision.

### Memory knobs — precision, checkpointing, quantization

Fitting the ~12.8B Krea 2 base on a single GPU is a memory problem, addressed
by three orthogonal knobs above: `precision: f16` (wgpu, ~24.6 GB on a 48 GiB
host — **[burn#5162](https://github.com/tracel-ai/burn/issues/5162) blocked the
wgpu f16 route under burn 0.21, and it has not been retried on a GPU since; cuda
f32 + int4 is the 24 GB route, measured on 0.21**), `grad_checkpointing`, and frozen-base `quant:
int8`/`int4` (the QLoRA pattern — quantized frozen base, f32 adapters;
`ndarray`/`cuda` + f32 only).
The monolithic training step is **VRAM-bound** on a 24 GB card at *any* LoRA
target set — a single trained site peaks like all 196, because retention is
topology-driven; **int4 + block-level gradient checkpointing is the route that fixes
it**, measured at 19.4 GB peak (512px, 196/196 sites; burn 0.21, not
re-measured on 0.22). The full analysis is
[ADR-0005](docs/adrs/0005-int4-training-vram-bound.md); the precision-accuracy
trade-off is [ADR-0006](docs/adrs/0006-reduced-precision-accuracy-gate.md).

What that route costs in time: on an **RTX 4090**, Krea 2 at 512px with
`quant: int4` and `grad_checkpointing: true` trains at **~4.5 s/step with a
19.7 GB peak** (batch 1, cuda + f32). Measured on burn 0.21, single run — see
[the roadmap](docs/roadmap.md#first-measured-throughput-on-the-4090-110-2026-08-05)
for the configuration it holds for and what it does not license. It is **not**
comparable to other trainers' published `s/it`: a step time belongs to the
model and config, not the trainer.

**512px is the only point any of that was measured at.** A config with a larger
`dataset.resolution` gets one warning *before* the encode phase, naming what
changed and by how much (the trunk sequence at both resolutions, the retained
block inputs at both) and pointing at `just step-probe`. The number of images
does not matter: training loads one batch at a time. The warning is advisory, not a refusal: a large resolution is legal, merely
unmeasured. There is no knob to silence it.

## Observability (GlitchTip / Sentry)

`loractl` reports errors and panics to a [GlitchTip](https://glitchtip.com) /
Sentry-protocol instance. Telemetry is **opt-in via one env var** and a
complete no-op when unset:

```sh
export SENTRY_DSN='http://<key>@<host>/<project-id>'
loractl train config/examples/lora.yaml
```

Panics and fatal command errors become issues; `tracing::error!` events become
issues and `warn!`/`info!` become breadcrumbs. Delivery is independent of the
console log level (`-v`/`-q`/`RUST_LOG`), so telemetry never hinges on how
verbose the terminal output is.

Console verbosity itself: warnings and errors print by default, `-v`/`-vv`/`-vvv`
add info/debug/trace, and `-q` drops to errors only. The flags raise the level
for **loractl's own logs only** — third-party crates stay at `warn`, so `-vv` on
a GPU build does not bury the run under wgpu/naga chatter. A non-empty
`RUST_LOG` overrides the flags entirely and is the escape hatch for everything
else (`RUST_LOG=wgpu_core=debug,warn`).

At `-v` and above, each setup phase — the one-time dataset encode, the
multi-gigabyte checkpoint loads, quantization, LoRA injection — also leaves a
scrollback line, throttled to roughly one per 10% of a countable phase — except
dataset-encode cache misses, which report per example because each miss is
minutes of work.

Progress goes to **stderr** (the bar, the log lines); stdout carries only the
final `adapter: <path>`. When *stderr* is not a terminal — `nohup … > train.log
2>&1`, a dispatched `gpu.yml` — indicatif draws nothing, so the phase lines
print at the default level instead, and a redirected log never sits empty
through a 40-minute setup. Redirecting stdout alone (`… > train.log`) leaves
stderr a terminal, so there you still get the live bar. `-q` silences the lines
either way.

## Roadmap

Milestones are tracked as GitHub issues; the detailed history lives in
**[docs/roadmap.md](docs/roadmap.md)**.

- [x] **M1–M5 — Text-domain harness.** Skeleton + config layering + events
      (M1); burn `BurnTrainer` with a PyTorch numerics golden (M2, [#1](https://github.com/laurigates/loractl/issues/1));
      real GPT-2 loader with forward-pass parity (M3, [#2](https://github.com/laurigates/loractl/issues/2)); safetensors
      adapter I/O + sampling (M4, [#3](https://github.com/laurigates/loractl/issues/3)); HTTP/SSE API crate (M5, [#4](https://github.com/laurigates/loractl/issues/4)).
- [x] **M6–M13 — Krea 2 building blocks.** Generic LoRA injection + kohya-ss
      export (M6, [#17](https://github.com/laurigates/loractl/issues/17)); GPU compute backend (M7, [#18](https://github.com/laurigates/loractl/issues/18)); rectified-flow
      objective (M8, [#19](https://github.com/laurigates/loractl/issues/19)); Qwen-Image VAE (M9, [#20](https://github.com/laurigates/loractl/issues/20)); Qwen3-VL text encoder
      (M10, [#21](https://github.com/laurigates/loractl/issues/21)); MMDiT denoiser (M11, [#22](https://github.com/laurigates/loractl/issues/22)); image dataset pipeline (M12,
      [#23](https://github.com/laurigates/loractl/issues/23)); single-GPU 12B memory knobs (M13, [#24](https://github.com/laurigates/loractl/issues/24)).
- [x] **M14 — End-to-end + interop** ([#25](https://github.com/laurigates/loractl/issues/25)). `DiffusionTrainer` composes
      the whole stack; a 300-step LoRA trained on `krea/Krea-2-Raw` visibly
      conditions Krea-2-Turbo generation in ComfyUI
      (`config/examples/krea2-dog.yaml`). The 24 GB training route — cuda +
      int4 + block-level gradient checkpointing ([#134](https://github.com/laurigates/loractl/issues/134)) —
      measured 19.4 GB peak on burn 0.21; the VRAM investigation is
      [ADR-0005](docs/adrs/0005-int4-training-vram-bound.md).
- [x] **M15 — Train on Krea-2-Turbo** ([#82](https://github.com/laurigates/loractl/issues/82)). `variant: krea2-turbo` +
      scaled-fp8 checkpoint loading; resolution-based timestep shift
      ([#84](https://github.com/laurigates/loractl/issues/84)).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Conventional commits are required
(release-please drives versioning); the local gate mirrors CI — run
`just fmt-check && just lint && just test` before opening a PR.

## License

MIT © Lauri Gates

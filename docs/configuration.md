# Config

A run is fully described by a YAML config (see `config/examples/lora.yaml`).
Precedence, lowest to highest: **YAML file → `LORACTL_`-prefixed env vars →
CLI flags.** Nested keys use `__` in env vars (`LORACTL_OUTPUT__DIR=/tmp/out`).

### Keeping the config with the images

`loractl train` also takes a folder, and uses the `.yaml` or `.yml` file in it:

```sh
loractl init --preset krea2 -o path/to/my-images/lora.yaml
loractl train path/to/my-images
```

- **`dataset.path` can be left out.** It defaults to the folder the config is
  in, also when you pass the file itself. Delete the placeholder that `init`
  writes, and the `dataset:` line too if nothing is left under it. Only
  `loractl train` has this default: `just step-probe`, `just bench` and
  `loractl-api` need the path in the config.
- **One config per folder.** With several, the run stops and lists them; pass
  the file you want instead. Hidden files and subfolders are not searched.
- **Other relative paths are unchanged.** `output.dir`, `model.base` and a
  `dataset.path` you do set are relative to the directory you run from, not to
  the config.
- **Do not write output into the image folder itself.** Preview images would be
  trained on by the next run. A subfolder is fine, because subfolders are not
  scanned — unless [`dataset.clips`](#clips) is set, which reads every
  subfolder as a clip.

## Dataset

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
  # clips: none              # (#204) none | snap | exact — subfolders of
  #                          # frames as clips; video models only, see "Clips"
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

### Captions

A trait you describe in the captions tends to attach to those words; a trait you
leave out is learned as part of the trigger. To keep a hairstyle from becoming
part of a person, describe it in the photos that have it and include photos
without it: `a photo of sks woman with tight braids, outdoors`.

```sh
loractl captions check path/to/my-images --trigger-word "sks woman"
```

This reports missing and empty captions, refusals and other chat replies saved as
captions, captions without the trigger, image files that training skips, caption
files with no image, and phrases that at least 80% of the captions share. A
shared phrase is a trait the captions cannot separate well, so it needs more
varied photos. The command changes nothing.

`captions draft` writes a first version for images that have no caption file,
using any program you supply:

```sh
loractl captions draft path/to/my-images --with ./my-captioner --trigger-word "sks woman"
```

loractl runs `my-captioner IMAGE` once per image and saves what it prints,
putting the trigger in front if it is missing. Existing `.txt` files are never
changed, and arguments after `--` are passed to the program. Read the drafts
before training: anything they leave out is learned as part of the trigger.

If the captioner fails on an image, loractl goes on to the next one. It lists
the failures at the end, exits non-zero, and appends each one with the
captioner's full error output to `captions-draft.log` in the dataset folder.
Run the command again to retry only those images.

A refusal ("I can't provide a caption for this image") or other chat reply counts
as a failure and is not saved. It is recognised by its wording, so read the
drafts anyway. To redo one that `captions check` finds in an existing `.txt` file,
delete the file and run `captions draft` again.

[`scripts/caption-openai.py`](../scripts/caption-openai.py) is a ready-made
captioner for any OpenAI-compatible vision server, such as a local Ollama:

```sh
CAPTION_MODEL=<vision-model> loractl captions draft path/to/my-images --with scripts/caption-openai.py --trigger-word "sks woman"
```

To draft and train in one command, pass the captioner to `train`:

```sh
CAPTION_MODEL=<vision-model> loractl train path/to/my-images --caption-with scripts/caption-openai.py
```

This drafts the missing captions in `dataset.path` and then trains on them, so
there is no pause to read them. The trigger is the first entry of
`metadata.trigger_words`; without one, drafts are saved as the captioner wrote
them. If the captioner fails on any image, training does not start. Invalid
config values are refused before the captioner runs, but a missing model or a
conflict with an earlier run in `output.dir` shows only after it; the captions
are kept. Run the command again to retry those images, or without
`--caption-with` to train them without a caption. The captioner is a flag and
not a config key because `loractl-api` accepts configs over HTTP, and a config
must not be able to name a program to run.

### Per-tag caption dropout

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

### Bucketing knobs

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

### Clips

`clips` makes the subfolders of the dataset folder train as clips. Only a video
model reads them: MiniMax H3 (#204), whose trainer has not landed. With a Krea 2
model any value but `none` is refused, because that pipeline does not read
subfolders. YAML + env only (`LORACTL_DATASET__CLIPS`).

| `clips` | Subfolders | A frame count off the model's grid |
|---|---|---|
| `none` (default) | not read | — |
| `snap` | each one is a clip | trimmed down to the grid, keeping the first frames, with a warning that counts the trimmed clips and names the first three |
| `exact` | each one is a clip | an error naming the folder |

A clip is a folder of numbered frames with its caption beside it. An image file
in the dataset folder is a one-frame example, as before.

```text
my-clips/
  walk/0001.png … 0039.png
  walk.txt
  portrait.png
  portrait.txt
```

- **Frames** are `.png`, `.jpg` or `.jpeg` files whose name ends in the frame
  number (`0001.png`, `frame_0001.png`). They are ordered by that number. The
  numbers must run without a gap, under one name prefix, and the frames must
  be one size; anything else in the folder is an error naming the file. Hidden
  files and hidden folders are skipped. Video files are not decoded: extract
  the frames first, for example
  `mkdir walk && ffmpeg -i walk.mp4 -vf fps=24 walk/%04d.png`.
- **Frame rate.** MiniMax H3 works at a fixed 24 frames per second, and a folder
  of frames does not record a rate. The frames are taken to be 24 fps, and
  loractl cannot check this: frames extracted at 60 fps train as slow motion.
- **Frame counts.** MiniMax H3 encodes one frame, or `17n + 5` frames (22, 39,
  56, …). Under `snap` a 45-frame clip trains on its first 39 and the other six
  are not encoded. A clip of 2 to 21 frames is an error under either setting.
- **`resolution` must be a multiple of 32** for MiniMax H3 (16 for Krea 2).
- **`caption_dropout_rate` and `caption_tag_dropout_rate` must be 0** for a
  clip dataset.
- **Keep output out of the dataset folder** while `clips` is set: an output
  subfolder would be read as a clip and refused.
- **The cache** holds one latent per clip, keyed by the folder name, the frames
  it trained on and their count. Editing a frame past the trained count
  re-encodes nothing. `loractl cache prune` keeps the entries of current clips.
  In a folder without images it runs only when the cache holds a latent of one
  of the clips, and is an error otherwise.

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
[`crates/loractl-core/src/dataset.rs`](../crates/loractl-core/src/dataset.rs).

## Sample images

A Krea 2 run can render images from the adapter while it trains, so a run that
overfits or never learns the subject shows before it ends:

```yaml
output:
  sample_every: 100            # steps between previews; 0 (default) is off

sample:
  prompts:                     # one image each
    - "a photo of sks dog on a beach"
  # negative_prompt: ""        # used only with guidance
  # width: 512                 # multiples of 16; default dataset.resolution
  # height: 512
  # steps: 28                  # default 28, or 8 for krea2-turbo
  # guidance: 4.5              # default 4.5, or 0 (off) for krea2-turbo
  # seed: 42                   # default: the run's seed; prompt i uses seed + i
```

The files are `sample-{step}.png` in `output.dir`, or `sample-{step}-{i}.png`
with several prompts, counted from 0. A new run first writes step 0, the model
without the LoRA, to compare the rest with. The last step is always sampled.

- **Guidance is Krea's scale**: ComfyUI's CFG value is this plus 1, so
  `guidance: 4.5` is CFG 5.5 and `guidance: 0` is CFG 1. Anything above 0 runs
  the denoiser twice per step.
- **Same noise every time.** Images of one prompt differ only by what the
  adapter learned. The noise is not ComfyUI's, so the same seed gives another
  picture there.
- **Training is unaffected.** The losses and the adapter are the same with
  previews on or off.
- **Turbo with a training adapter** is previewed without that adapter, because
  the LoRA is used without it.
- **Time.** Training waits for each preview: `steps` denoiser passes (twice that
  with guidance), then a decode on the CPU. The decode took 8 s at 256px, 35 s at
  512px and 3 minutes at 1024px on four cloud CPU cores.
- **GPU memory.** Denoising has no backward pass, but the text and image tokens
  attend to each other all at once, so memory grows steeply with image size.
  Step 0 runs before any training, so a size that does not fit fails there.
- **Prompt cache.** Each prompt is encoded once and kept in the dataset's
  `.loractl-cache/` (60 MiB each on Krea 2). `loractl cache prune` leaves these
  alone; delete them with `rm <dataset>/.loractl-cache/*.sample.safetensors`.

## Compute backend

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
  backend, which burn 0.22 no longer has. On the tiny test model its f32
  gradients match the CPU and its bf16 gradients are within about 6%. One step on
  the real Krea 2 weights (bf16, 512px, `grad_checkpointing: true`, no quant) ran on
  an M4 Pro with 48 GB, with a 35.8 GB peak. **Longer runs have not been tested.**
- **`cuda`** (needs the NVIDIA driver and CUDA toolkit to run) is wired into both
  trainers, **f32-only**. `tch` (libtorch) remains compile-gated.

On burn 0.22, f32 gradients match the CPU on every GPU backend tested: cuda and
wgpu on an RTX 4090, wgpu and metal on an M4 Pro. **f16 gradients are NaN on both
cuda and wgpu** ([burn#5162](https://github.com/tracel-ai/burn/issues/5162)), so
`precision: f16` is not usable for training Krea 2.

Selecting a GPU backend in a binary built **without** its feature fails loudly
(never a silent CPU fallback). The GPU backend is a **portability** target (the
loop runs, loss decreases), not a bit-exact numerics one — the numerics-golden
tests stay on ndarray, since GPU float-reduction order differs.

A device keeps the float precision of the first run that uses it. `loractl-api`
therefore refuses a later run at another precision on the same device; restart it
to change precision.

## Memory knobs — precision, checkpointing, quantization

Fitting the ~12.8B Krea 2 base on a single GPU is a memory problem, addressed
by three orthogonal knobs above: `precision: f16` (wgpu, ~24.6 GB on a 48 GiB
host — **blocked by
[burn#5162](https://github.com/tracel-ai/burn/issues/5162); cuda f32 + int4 is
the working 24 GB route**), `grad_checkpointing`, and frozen-base `quant:
int8`/`int4` (the QLoRA pattern — quantized frozen base, f32 adapters;
`ndarray`/`cuda` + f32 only).
The monolithic training step is **VRAM-bound** on a 24 GB card at *any* LoRA
target set — a single trained site peaks like all 196, because retention is
topology-driven; **int4 + block-level gradient checkpointing is the route that fixes
it**, measured at 19.4 GB peak on burn 0.21 (512px, 196/196 sites). On burn 0.22
the training steps hold at most 14.6 GB (112 attention sites) and the peak, 21.5 GB,
comes earlier, while the base is quantized (22.4 GB for the whole card with the
Turbo training adapter, all 196 sites). The full analysis is
[ADR-0005](adrs/0005-int4-training-vram-bound.md); the precision-accuracy
trade-off is [ADR-0006](adrs/0006-reduced-precision-accuracy-gate.md).

What that route costs in time: on an **RTX 4090**, Krea 2 at 512px with
`quant: int4` and `grad_checkpointing: true` trains at **~4.6 s/step**
(batch 1, cuda + f32) on burn 0.22. On 0.21 it was ~4.5 s/step with a 19.7 GB
peak, a single run — see
[the roadmap](roadmap.md#first-measured-throughput-on-the-4090-110-2026-08-05)
for the configuration it holds for and what it does not license. It is **not**
comparable to other trainers' published `s/it`: a step time belongs to the
model and config, not the trainer.

**512px is the only point any of that was measured at.** A config with a larger
`dataset.resolution` gets one warning *before* the encode phase, naming what
changed and by how much (the trunk sequence at both resolutions, the retained
block inputs at both) and pointing at `just step-probe`. The number of images
does not matter: training loads one batch at a time. The warning is advisory, not a refusal: a large resolution is legal, merely
unmeasured. There is no knob to silence it.

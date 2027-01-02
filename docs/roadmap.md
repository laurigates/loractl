# Roadmap & milestone history

The detailed, per-milestone record for `loractl`. The [README](../README.md)
carries a compact checklist; this document is the long-form history and the
current-direction detail. Milestones are tracked as GitHub issues #1–#4,
#17–#25, plus #82; keep the two in sync when a milestone lands.

## Where the project is

Milestones M1–M15 (#1–#4, #17–#25, plus #82) have landed, **M14 included** —
its real-run interop proof closed 2026-07-23: a LoRA trained on
`krea/Krea-2-Raw` through `DiffusionTrainer` visibly conditions Krea-2-Turbo
generation in ComfyUI, on a 24 GB card (details below).

The strategy and gap analysis for the Krea 2 image-diffusion target is
[ADR-0004](adrs/0004-krea2-image-diffusion-target.md).

The second image target is **MOSS-Image**
([#236](https://github.com/laurigates/loractl/issues/236),
[ADR-0016](adrs/0016-moss-image-target.md)): `model.variant: moss-image`. Each of
its three models, and four whole training steps, match PyTorch on tiny weights,
and the exported file is checked against ComfyUI's key map. What is open needs the
real files and a GPU: a fit probe (`just step-probe`), the opt-in real-weight
parity tests, and a LoRA that visibly works in ComfyUI.
`gh workflow run gpu.yml -f moss_image=true` runs the first two.

## Text-domain harness (M1–M5)

- **M1 — Skeleton.** Workspace, CLI (`train`/`sample`/`completions`), config
  layering, event → progress-bar rendering, `MockTrainer`.
- **M2 — Correctness harness** ([#1](https://github.com/laurigates/loractl/issues/1)).
  burn-backed `BurnTrainer` trains a LoRA `Module` (frozen base, trained A·B)
  on a tiny MLP; numerics pinned against a PyTorch reference (offline,
  always-run); real MNIST convergence + accuracy proven behind an opt-in
  `mnist` feature. The loop is verified in isolation before any large model.
- **M3 — Real base model** ([#2](https://github.com/laurigates/loractl/issues/2)).
  Hand-built GPT-2 loads real HF safetensors into burn (transpose-free
  state-dict mapping via burn-store), forward-pass parity proven against
  PyTorch on a checked-in tiny GPT-2 (offline, always-run) and real `gpt2`
  (opt-in); LoRA attached to the loaded model runs a training step. See
  [ADR-0001](adrs/0001-first-real-target-model.md).
- **M4 — Sampling & adapter I/O** ([#3](https://github.com/laurigates/loractl/issues/3)).
  Adapters save to and load from real `.safetensors` files (adapter-only + a
  JSON sidecar), `loractl sample` runs a deterministic, prompt-seeded forward
  pass, and periodic validation samples are written and reported during
  training. See [ADR-0002](adrs/0002-adapter-format-and-sample-semantics.md).
- **M5 — API crate** ([#4](https://github.com/laurigates/loractl/issues/4)).
  `loractl-api` exposes the event stream over HTTP so a GUI can be built
  independently: `POST /runs` starts a training run, `GET /runs/{id}/events`
  streams its events as SSE (full replay from event 0, then live tail), with
  the wire shapes pinned byte-for-byte by a golden test. See
  [ADR-0003](adrs/0003-http-api-event-streaming.md).

## Krea 2 image-diffusion LoRA (M6–M15)

M1–M5 built a complete but **text-domain** harness. The remaining goal is a
different domain entirely: training LoRA adapters for **Krea 2**, an
open-weights (`krea/Krea-2-Raw`) ~12B rectified-flow **image** model. This
reuses loractl's architecture (event stream, config, `burn-store` loading, the
parity-golden methodology) but almost none of its model code — the denoiser,
VAE, and text encoder were all greenfield in burn.

- **M6 — Generic LoRA injection + kohya-ss export** ([#17](https://github.com/laurigates/loractl/issues/17)).
  `LoraAdapters` injects a name-keyed set of low-rank deltas across a module
  tree (config `targets` patterns → `build_adapters` over a model's
  `injectable_sites`); GPT-2's attach is re-expressed through it.
  `export_adapters` writes a kohya-ss `.safetensors` (transposed
  `lora_down`/`lora_up` + `.alpha` scalar) so a LoRA loads in ComfyUI/Krea,
  proven offline against a golden. A `PeftDiffusers` format is reserved behind
  the `AdapterNameMapper` seam. The Krea 2 export's key names are additionally
  pinned against ComfyUI's *own* LoRA key map (`tests/krea2_lora_keys.rs`,
  golden from pinned upstream source) — a golden alone pins our convention, not
  the consumer's, which is the gap
  [#137](https://github.com/laurigates/loractl/issues/137) surfaced. ComfyUI
  accepts both the bare diffusers key we emit and the native
  `diffusion_model.blocks.N.*` form community LoRAs use. Every export also
  carries a safetensors `__metadata__` header (`src/metadata.rs`): kohya
  `ss_*` (network topology, optimizer, buckets, `ss_tag_frequency`,
  `ss_trained_words`), `modelspec.*`, and the `sshs_*` sd-webui hashes — the
  provenance ComfyUI/Forge/Civitai read back. Author-supplied fields live in a
  `metadata:` config block; everything a run knows is derived. `loractl
  inspect` prints any file's header.
- **M7 — GPU compute backend** ([#18](https://github.com/laurigates/loractl/issues/18)).
  The training loop takes a burn device (generic over the backend until burn
  0.22); `BurnTrainer`
  dispatches a config-selected backend (`compute.backend`) at run time —
  `ndarray` (CPU, always compiled, the offline/CI default), `wgpu` (GPU: Metal
  on Apple Silicon), and compile-gated `cuda`/`tch`. Selecting a backend the
  binary wasn't built with fails loudly, never a silent CPU fallback. `just
  test` stays offline on ndarray; the GPU path is verified locally on Metal
  (`just test-wgpu`).
- **M8 — Rectified-flow objective** ([#19](https://github.com/laurigates/loractl/issues/19)).
  Flow-matching v-prediction (`v = ε − x₀`, SD3 time convention: t=0 data, t=1
  noise) with logit-normal + shifted timestep sampling
  (`crates/loractl-core/src/flow.rs`; kohya/SD3 `shift: 3.0` default). `task:
  flow-matching` trains a LoRA velocity net on a synthetic latent toy, pinned
  against a PyTorch golden (M2 methodology, `just flow-reference`); adapter
  sidecars record the task and `loractl sample` refuses velocity nets.
- **M9 — Krea 2 latent VAE** ([#20](https://github.com/laurigates/loractl/issues/20)).
  Krea 2's autoencoder is the **stock Qwen-Image VAE** (diffusers
  `AutoencoderKLQwenImage` + per-channel latent stats), so `QwenVae`
  (`src/qwen_vae.rs`) ports it: an f8, 16-latent-channel *video* VAE run
  image-only (`T = 1`), causal 3-D convs, Qwen RMS-norms, mid-block
  single-head attention. Weights load verbatim (one `resample.1` rename),
  proven by staged encode/decode parity vs diffusers on a checked-in tiny
  fixture (`just vae-reference`) and an opt-in real-weights proof. `encode`
  emits the **normalized** latents training consumes and M12 caches.
- **M10 — Qwen 3 VL text encoder** ([#21](https://github.com/laurigates/loractl/issues/21)).
  `Qwen3VlEncoder` (`src/qwen3vl.rs`) ports the Qwen3-VL *text* trunk (GQA
  32/8 heads, per-head QK-RMSNorm before half-split RoPE at θ=5e6, SwiGLU,
  pre-norm residuals) and loads Krea-2-Raw's own `text_encoder/` text-only (a
  `^language_model\.` filter drops the vision tower; first 35 decoder layers
  load). `Qwen3VlConditioner` adds the exact chat template + tokenizer and
  emits the conditioning stack `[b, max_length, 12, 2560]` (512 for Krea 2) +
  mask the MMDiT consumes — a length the conditioner now guarantees by
  deriving the template's token lengths from the loaded tokenizer
  ([#163](https://github.com/laurigates/loractl/issues/163)).
  Proven by staged parity vs transformers on a checked-in tiny fixture
  (including a right-padded row) plus an opt-in real-weights + tokenizer-parity
  proof. The encode phase runs the trunk on each caption's live tokens only
  (`encode_caption_packed`), at their positions in the padded row, and writes
  zeros for the padding. The MMDiT masks padded positions out, so entries cached
  before and after this are interchangeable (`tests/qwen3vl_packed.rs`). The
  per-caption encode time on the real 4B encoder has not been measured in either
  form.
- **M11 — Krea 2 MMDiT denoiser** ([#22](https://github.com/laurigates/loractl/issues/22)).
  `Mmdit` (`src/mmdit.rs`) ports `krea-ai/krea-2`'s ~12B **single-stream**
  `SingleStreamDiT` (text + image tokens concatenated through 28 identical
  blocks): zero-centered RMSNorm, gated-sigmoid GQA attention (48/12), QK-norm,
  rotation-matrix RoPE over 3 position axes at θ=1e3, shared 6-way timestep
  modulation, the 2+2-block text-fusion transformer collapsing M10's 12-layer
  stack, and pad-to-256/masking/output-slice semantics. Proven by staged
  parity vs the official `mmdit.py` (pinned commit, `just mmdit-reference`) on
  a tiny fixture, plus an opt-in real-weights staged proof depth-truncated to
  fit a 48 GiB host. The M6 LoRA attaches across every trunk projection.
- **M12 — Image dataset pipeline** ([#23](https://github.com/laurigates/loractl/issues/23)).
  `dataset` (`src/dataset.rs`) implements the kohya/ai-toolkit convention: scan
  a folder of images + same-named `.txt` captions (missing caption =
  unconditional example), group into **aspect-ratio buckets** (every dimension
  a multiple of 16), resize cover-style + center-crop, and cache **VAE latents
  + conditioning stacks** as safetensors under `<dataset>/.loractl-cache/`,
  keyed by file name, bucket shape, and a hashed encoder fingerprint. Encoders
  are injected as closures — M14 wires the real frozen models; the offline
  tests wire mocks (and a cache-reuse test passes encoders that *panic*,
  proving warm epochs are pure tensor reads). Per-bucket batching never mixes
  shapes. Two opt-in knobs were added later:
  **`dataset.no_upscale`** ([#147](https://github.com/laurigates/loractl/issues/147)),
  which gives an image smaller than its bucket a smaller aligned box of the
  same aspect instead of Lanczos-inventing detail, and
  **`dataset.bucketing: grid`** ([#148](https://github.com/laurigates/loractl/issues/148)),
  a kohya-style symmetric 2-D grid that caps the worst-case crop loss near 4%
  across the whole 0.25–4.0 aspect range (against 55% for the fixed
  seven-ratio set) at the cost of many more buckets — and therefore many more
  partial batches, since batches never mix. Both default off; the fixed set
  remains slightly *better* at the seven ratios it was hand-picked for.
  The host-side decode/resize also became parallel
  ([#178](https://github.com/laurigates/loractl/issues/178)) — rayon across
  examples in a bounded window, with the GPU-bound encode still strictly
  serial and the decoded buffer bit-identical to the serial path it replaced
  (cache keys are name/bucket/fingerprint and never content, so a shifted
  value would invalidate nothing). The cold-cache encode-phase wall time that
  buys is **not** claimed here: it needs a real dataset on a real machine.
  Even there it would be noise: the decode is ~36 ms/image against an encode
  phase of 68.6 s/image, so a phase-level delta cannot resolve it
  ([#217](https://github.com/laurigates/loractl/issues/217)). `just
  decode-probe` (`examples/decode_probe.rs`) prices the decode **in
  isolation** instead — CPU-only, with an identical-output gate. Three arms: the
  loader from before the rewrite, the current `decode_image_for_bucket` serial,
  and the same in `prepare_dataset`'s bounded rayon window. The absolute
  per-image deltas, in the `loractl-bench` `RESULT` schema, separate the rewrite
  from the pool. Its offline arm (generated synthetic images)
  keeps the harness runnable anywhere. Measured 2026-12-30 on the RTX 4090 host
  (Ryzen 9 3900X, 24 threads, 32 Tuxemon images averaging 2.57 Mpx, 512x512
  bucket, every arm `sanity=ok`): 54.2 ms/image before the rewrite, 51.9 ms
  serial, 6.6 ms in the window. The pool gives 45.3 ms of the 47.6 ms saved.
- **M13 — Single-GPU 12B fit** ([#24](https://github.com/laurigates/loractl/issues/24)).
  Two config-toggleable memory knobs, both overridable per layer:
  **`compute.precision: f16`** (wgpu only; any other backend fails loudly)
  halves resident weight memory, fitting the ~12B Krea 2 base (~49 GB f32 →
  ~24.6 GB f16) on a 48 GiB host; **`compute.grad_checkpointing: true`** swaps
  burn's `Autodiff` to `BalancedCheckpointing` — proven bit-identical to stored
  activations. Deliberately *not* built: 8-bit Adam (LoRA optimizer state is
  adapter-only, tens of MB) and — at the time — base quantization; int8/int4
  became the #24 follow-up for ≤16 GB GPUs (landed via #96/#119, below).
- **M14 — End-to-end + interop** ([#25](https://github.com/laurigates/loractl/issues/25)).
  *Landed in full, real-run interop proof included (see below).*
  `DiffusionTrainer` (`src/diffusion_trainer.rs`) composes the whole stack as
  one `impl Trainer` behind core's two-armed `select_trainer` factory on
  `model.base`: the M12 pipeline caches M9 latents + M10 conditioning **then
  drops the encoders before the MMDiT loads** (peak memory never holds both),
  the M8 objective drives the M11 denoiser through the M6 adapter injection,
  and every checkpoint + the final artifact is a kohya-ss export. The offline
  proof composes the per-milestone tiny fixtures into a dimension-matched
  **tiny Krea 2** (`just krea2-reference`, `tests/diffusion_trainer.rs`) and
  trains it end to end through the real loading paths (events framed, `B` off
  zero, kohya key grammar pinned, reseeded warm-cache rerun bit-identical).
  Per-step loss is deliberately not asserted to decrease — fresh `(t, ε)` each
  step makes it noise-dominated by construction.
- **M15 — Train on Krea-2-Turbo** ([#82](https://github.com/laurigates/loractl/issues/82)).
  Turbo is architecturally identical to Raw — the same 430 tensor keys,
  per-tensor distillation deltas of 3–11% — so the M11 port, key remap, and M8
  objective apply unchanged (amending
  [ADR-0004](adrs/0004-krea2-image-diffusion-target.md)'s "train on Raw"
  decision). `variant: krea2-turbo` defaults the denoiser filename to
  `turbo.safetensors`, and an optional `model.checkpoint` overrides it for any
  variant. The ComfyUI-style **scaled-fp8** repacks (`float8_e4m3fn` weights +
  f32 `weight_scale` sidecars) now load: burn-store has no fp8 dtype, so
  `src/fp8.rs` lazily dequantizes `LUT[byte] · weight_scale` to f32 (exact
  256-entry e4m3fn LUT), auto-detected from the safetensors header so bf16/f32
  checkpoints keep the proven burn-store path. Out-of-contract files fail
  loudly. The Turbo training adapter
  ([#83](https://github.com/laurigates/loractl/issues/83)) **landed** as
  optional `model.training_adapter`: a LoRA `.safetensors` (diffusers/PEFT
  `lora_A`/`lora_B` or kohya `lora_down`/`lora_up`, `diffusion_model.*`-prefixed)
  merged into the frozen base *before* LoRA injection — `W += (alpha/rank)·B·A`
  per targeted base-linear site, rank auto-detected (`src/training_adapter.rs`).
  This is ai-toolkit's distillation-aware turbo recipe; the trained LoRA still
  deploys on plain turbo, so preview images cancel the adapter. Golden-pinned merge math plus a producer-contract read
  test that is loud on any unmatched key. With `compute.quant` the
  delta is folded into `load_quant_module`'s f32 transient, just before each
  weight is quantized. Measured 2026-12-28 on the RTX 4090 (real fp8 Turbo
  denoiser, 512px, int4 + block checkpointing, 5-image DreamBooth dog set, 196
  LoRA sites at rank 16, 300 steps): 256 of 256 adapter sites merged, whole-card
  peak 22,422 of 24,564 MiB while loading, 14.7 GB during the steps of a
  5-step run before it (`nvidia-smi`, sampled every second), median 4.8 s/step, mean loss 0.053 over the first 50
  steps and 0.033 over the last 50. In ComfyUI on plain fp8 Turbo all 196 LoRA
  layers attached, and all five subject renders closely matched the training
  dog where the same seeds without the LoRA did not; the one unrelated prompt (a cat)
  shifted a little. That is a judgement by eye on six image pairs. Dynamic
  timestep-shift parity ([#84](https://github.com/laurigates/loractl/issues/84))
  landed as `flow.shift_mode: resolution` — per-batch `exp(μ(gh·gw))` with Krea
  2's ai-toolkit-documented anchors (0.5@256 → 1.15@6400 image tokens),
  golden-pinned; the krea2 example configs train with it.

## Frozen-base quantization (int8/int4, #96/#119)

`compute.quant: int8` / `int4` (Q4S) load the frozen ~12.8B MMDiT base
per-block quantized (weight-only, symmetric) while adapters train in f32 — the
**QLoRA** pattern. A custom autodiff matmul dequantizes transiently per layer,
so gradients flow to the adapters, never the base. Restricted to
`(ndarray|cuda, f32)` by the trainer guard; the synthetic `BurnTrainer` rejects
the knob. Loading is streamed from an mmap'd file (bf16/f32 or auto-detected
scaled-fp8), so peak load memory is the quantized skeleton plus one transient
f32 tensor.

## M14 landed in full — the real run (#25, closed 2026-07-23)

A LoRA trained on `krea/Krea-2-Raw` through `DiffusionTrainer` now demonstrably
conditions Krea-2-Turbo generation in ComfyUI: a 300-step "sks dog" DreamBooth
run at 512px (`config/examples/krea2-dog.yaml`), whose kohya export applies
**with no key conversion** (the A/B is `docs/evidence/m14-krea2-dog-interop.jpg`).

Getting there meant solving a VRAM wall. The #132 retention-ledger attribution
([ADR-0005](adrs/0005-int4-training-vram-bound.md) Addendum 2, PR #133)
measured the monolithic step's true logical demand at **67.9 GiB pinned per
forward** (~3× the RTX 4090) — burn-autodiff eagerly pins the whole tracked
trunk interior, topology-driven: independent of trained-site count and LoRA
rank, and scaling with sequence (67.9 GiB at seq 1536 / 512px vs 51.7 GiB at
seq 1280 / 384px), so resolution was a *non-lever* for the monolithic step
rather than irrelevant — even 384px demand was >2x the card (ADR-0005
Addendum 2 §Corrections item 1). The fix was **#134 — block-level gradient
checkpointing** (`src/block_ckpt.rs::checkpointed_step`):
`compute.grad_checkpointing: true` on
the diffusion path runs the trunk forward graph-free storing only block inputs,
then replays each block on its own standalone graph in backward (grads
bit-identical to the monolithic path; incompatible with `lora.dropout > 0`; a
nested-backward custom op was impossible on burn 0.21 — verified deadlock, fixed
in 0.22 by burn#5194).

**int4 (~10.1 GiB reclaimed resident base) + block checkpointing is the 24 GB
training route**, measured: a zero-panic `just step-probe` (#126) at 512px int4
peaks at **19.4 GB** — 3/3 steps, 196/196 sites, ~4 GB headroom (ADR-0005
Addendum 3). The gate is always a **zero-panic** run, never a survived OOM
storm. The wgpu f16 route (`config/examples/krea2-lora.yaml`, the 48 GiB Metal
host) stays blocked by burn's GPU autodiff bug (burn#5162, unchanged).

Open from here: step **throughput** is unmeasured on real hardware — the extra
per-block forward costs something, and the #110 harness that can now price it
(`just bench`, `crates/loractl-bench` + `loractl-core::bench`) has only been
exercised on the offline fixture; the number needs a GPU dispatch. int4's
dequant error vs adapter quality is a separate question from fit (now tracked
as #159) — the fit-vs-quality separation and the adapter-parameterization menu
behind it are [ADR-0007](adrs/0007-adapter-algorithm-strategy.md). #147
(`dataset.no_upscale`) and #148 (`dataset.bucketing: grid`) have landed as
opt-in `DatasetConfig` knobs (see M12 above), leaving **#149** as the
remaining dataset-pipeline ergonomics gap. The next *memory* lever — offloading the #134 block-boundary
activations to host RAM (#158) — is now scoped and priced by
[ADR-0008](adrs/0008-host-offload-mechanism-and-scope.md): explicit scheduled
transfer rather than demand paging, worth ~1.06 GB of the 19.4 GB peak at 512px
(~3.17 GB at 1024px; batch-1, derived), and blocked on that dispatch because it
is the first lever that spends throughput to buy VRAM.

The *throughput* levers are triaged ahead of that dispatch by
[ADR-0010](adrs/0010-rtx4090-throughput-lever-triage.md), which records which of
them are already shipped (M12's latent cache; cubecl's own pinned H2D staging;
zune-jpeg via `image` 0.25), which are dead at loractl's layer, and the two that
are real: **`fusion` is compiled off on the CUDA path** (burn declares burn-cuda
`default-features = false`, so `burn::backend::Cuda` is the raw `CubeBackend`,
not `Fusion<CubeBackend>`), which still
needs a dispatch, and the quantized load's single-threaded CPU dequant. **#176
closed the second**: the dequant uses all cores, and the int4 load of the fp8
denoiser went from 33.6 s to 13.8 s on the RTX 4090 host (ADR-0010's 2026-12-30
addendum). It also recorded a *fit* finding the memory work had not accounted
for — `prepare_dataset` held every example's conditioning on the device for the
whole run, at a fixed `[1, 512, 12, 2560]` f32 = 60 MiB per example, so VRAM
scaled with **dataset size** against ADR-0005's ~4 GB of headroom. **#175 closed
it**: `PreparedDataset` is now a *plan* over the on-disk
cache and the step loop materializes one batch at a time, so residency is
O(batch). The structural claim is proven offline by `tests/dataset_residency.rs`
(a counting global allocator over the ndarray backend, where device memory is
heap memory) and, at the call site, by
`diffusion_trainer.rs::the_trainer_reads_the_cache_inside_the_step_loop` —
deleting the latents after one full epoch must fail the next step, which a
trainer that hoisted every batch out of the loop would survive. Two numbers are
**not** claimed: the peak-VRAM figure needs a `gpu.yml` dispatch of
`just step-probe` against a ≥50-example dataset (the 4-image `dataset-tiny`
fixture cannot stand in for it), and the per-step cost this trades for it — one
batch's read, f32 decode and upload, of which only the read is served by the
page cache — needs a `just bench` dispatch.

Sharing ComfyUI's *resident* VRAM — importing its already-loaded Krea 2 weights
over CUDA IPC so training and generation alias one copy — is closed by
[ADR-0011](adrs/0011-comfyui-cross-process-vram-sharing.md). cubecl 0.10's
`ComputeStorage` admits memory only through `alloc(size)`, and `GpuStorage`'s
pointer map is private with no non-allocating insertion, so there is nothing to
hand a foreign pointer to; had there been, `perform_deallocations` would free it
out from under ComfyUI. The budget also fails independently: the only shareable
copy is ComfyUI's ~13.5 GB int8 (or ~13.1 GB scaled-fp8) base, *larger* than the
~10.1 GB int4 base loractl already uses. Co-tenancy stays a time-division
problem. Reading ComfyUI's model **directory** was never blocked and remains
shipped (`config/examples/krea2-comfyui.yaml`).

That ADR's Decision 5 records a separate, closer-to-home gap it turned up: the
ComfyUI **int8** repack (`krea2_turbo_int8_convrot.safetensors` — `I8` weights +
`weight_scale` + `comfy_quant`) is not readable. Such a file, as a denoiser, text
encoder, VAE or training adapter, is refused with an error naming the tensor and
its dtype; for the denoiser and the training adapter that happens before the
encode phase. Before the refusal existed, the full-precision load panicked, and
`compute.quant` or a training adapter could train on the raw integers without an
error (ADR-0011's addendum). Supported denoiser inputs are bf16/f16/f32 or a
scaled-**fp8** repack.

## First measured throughput on the 4090 (#110, 2026-08-05)

Every memory lever so far — int4, block-level gradient checkpointing — was
adopted on a memory argument with **no throughput price attached**, which is
what [ADR-0010](adrs/0010-rtx4090-throughput-lever-triage.md) means by calling
its own premise unmeasured. The first valid `just bench` dispatch
([run 30982204201](https://github.com/laurigates/loractl/actions/runs/30982204201))
closes that gap:

| | |
|---|---|
| median step | **4482.18 ms** (~4.5 s) |
| peak VRAM | **19,691 MiB** |
| derived | `tok_s=342.6901`, `tflops=26.4414` |
| validity | `sanity=ok`, `plausible=true`, `x2_ratio=2.002`, `steps_counted=6` |

Configuration: RTX 4090 (24 GB), cuda + `precision: f32` + `quant: int4` +
`grad_checkpointing: true`, batch 1, 512px, `--seq-len 1536` declared. The
denoiser was a ComfyUI **scaled-fp8** repack of `krea/Krea-2-Raw`, which
loractl quantizes to int4 on device (the supported input forms are recorded in
[ADR-0011](adrs/0011-comfyui-cross-process-vram-sharing.md) Decision 5).

**`vram_peak_mib=19691` independently corroborates
[ADR-0005](adrs/0005-int4-training-vram-bound.md) Addendum 3's ~19.4 GB** for
this configuration — a different tool, a different day, within ~1%. That is the
strongest thing about this measurement, and it is worth more than the step time
itself: two instruments agreeing on the peak is what makes the 24 GB route a
measured fact rather than a single observation.

### What these numbers do and do not license

- **`tok_s` and `tflops` are quotients of the run's own `MODEL` line and must
  never be quoted without it.** That line's
  `excludes=text_fusion,modulation,norms,rope,softmax,patch_embed,lora_delta`
  makes both an **under**-count, and `seq_len_source=declared` means 1536 was
  supplied rather than measured.
- **They are not comparable to other LoRA trainers.** The FLOP count is a
  loractl accounting choice, so a cross-tool comparison would be dividing by two
  different denominators. Only `ms=` and `vram_peak_mib=` are measured
  quantities, and those are comparable solely against a run matching on base
  model, quantization, checkpointing, batch, resolution, sequence length, and
  GPU. A step time is a property of model + config + hardware, not of the
  trainer.
- **The timed window excludes encoding.** The dataset's cache was warm, so text
  and VAE encode sit outside it. Trainers differ on whether their published
  `s/it` includes that, which is one more reason the figure does not travel.
- **This is one run over 6 counted steps on a 5-image dataset.** Adequate for
  step timing, which is driven by resolution and bucket shape rather than corpus
  size; not a repeated-trial benchmark, and not a statement about adapter
  quality ([#159](https://github.com/laurigates/loractl/issues/159) is that
  question).

The decision record for the timing mechanism itself is
[ADR-0009](adrs/0009-bench-step-timing-mechanism.md) (#162).

Two failure modes had to be fixed before a number existed at all, both of which
produced a *plausible-looking wrong answer* rather than an error: a contended
GPU (ComfyUI holding 17.6 GB of the card while idle) surfaced as
`non-finite loss (NaN) at step 1` on an f32 config, and a full runner disk
surfaced as `ld terminated with signal 7 [Bus error]`. Both are now preflighted
in `gpu.yml`.

## Caption-template lengths are derived, not transcribed (#163, 2026-08-07)

M10's conditioner wrapped every caption in Krea 2's chat template and then
sliced the template back off using two **hardcoded** lengths — 34 prefix
tokens, 5 suffix tokens — transcribed from the reference encoder and checked by
nothing. `Qwen3VlConditioner::new` now encodes `PROMPT_PREFIX` and
`PROMPT_SUFFIX` through the tokenizer it has just loaded and keeps the result
(`crates/loractl-core/src/qwen3vl.rs`), so the body budget and the slice offset
are the *same* derived value rather than two literals that can disagree.

- **Both failure modes become unrepresentable, not merely unlikely.** The
  emitted length is `max_length` by construction (`s = max_length +
  prefix_len`), and the slice offset is the value that budget was computed
  from, so a right-shaped-but-shifted stack cannot be produced.
  `tests/qwen3vl_template_length.rs` pins both over two tokenizers ×
  `max_length ∈ {8, 16, 33}`. Five kill-tests were run and reverted; the one
  that matters is a **shape-preserving** off-by-one, which every `dims()` check
  passes and only the mask-content assertions catch.
- **The offline path was already wrong, not merely unprotected.** Measured, not
  inferred: the checked-in tiny-krea2 stub tokenizer makes **36/7** of the same
  template, so every offline tiny run had been feeding the MMDiT two leftover
  template tokens ahead of the caption. The tiny path's conditioning length
  moves 18 → 16 and its loss values move with it; nothing pinned the old
  numbers, and they should not be restored.
- **The 34/5 claim is still not verifiable offline, deliberately.** Checking the
  numbers needs the real Qwen BPE vocabulary; the always-run tests pin the
  *invariant* instead. The opt-in `tests/qwen3vl_real.rs` asserts the derived
  pair equals both the golden's and the documented `(34, 5)`, and
  `reference/qwen3vl_reference.py` derives them from the real tokenizer and
  hard-asserts them before writing the golden — a transcribed pair drifts
  silently, a derived one fails loud. **That golden has to be regenerated
  before this is proven** (`just qwen3vl-real-reference && just
  test-qwen3vl-real`, network + GPU box): it gained `prefix_len`/`suffix_len`
  fields the old file does not carry. A stale local golden now fails with a
  "regenerate with `just qwen3vl-real-reference`" message instead of a bare
  serde error (#203, offline half); the run itself is still outstanding.
- **The encoder cache fingerprint was bumped** (`enc32` → `enc32-t2`,
  `diffusion_trainer.rs::encoder_fingerprint`) because the change provably
  moves the conditioning the tiny path produces while the cache reader
  validated only tensor *rank* — a warm pre-#163 `.loractl-cache/` would have
  been accepted and trained on the old alignment with no error and no shape
  mismatch. Belt-and-braces beside it: `src/cache_guard.rs` refuses any cached
  stack whose length is not the variant's `max_length`, which is also the only
  thing that catches a half-warm cache mixing two alignments inside one run.
  Both `prepare_dataset` call sites are wired to it; `dataset.rs` is untouched.

The residual assumption, stated rather than fixed: the slice lands on the first
caption token only if `encode(prefix ++ caption)` begins with `encode(prefix)`.
Nothing enforces that — `tokenize` encodes the joint string while `prefix_len`
is measured on the prefix alone. It holds for every tokenizer in the repo
(captions are trimmed and `PROMPT_PREFIX` ends in a newline that closes the
pre-tokenizer), and it is recorded at the two places a reader would ask.

## The tokenizer fallback authenticates and fails fast (#200, 2026-08-09)

The ComfyUI layout ships no `tokenizer.json`, so `hf::fetch_qwen3vl_tokenizer`
pulls it from `krea/Krea-2-Raw` — which is **gated** (`gated: "auto"`; verified
against the HF API 2026-08-07), not the "ungated" repo the docs claimed. An
anonymous GET is a 401; a valid token without accepted terms is a 403. The
failure was expensive because the tokenizer was first needed at the first
caption encode, after the 4.9 GiB text encoder had loaded (~9 minutes per
attempt). Only a warm `$HF_HOME/loractl/` cache, which predates the gating,
hid it.

- **Fail fast.** `encode_phase` resolves the tokenizer on the first cache
  *miss*, before the VAE or the text encoder is read. It stays lazy on
  purpose: a fully warm cache still needs no tokenizer and no network (pinned
  by the existing encoders-deleted warm-rerun test).
  `an_unresolvable_tokenizer_fails_before_any_checkpoint_is_loaded` pins the
  order (no `Load` phase may precede the error) and was kill-tested by
  removing the call.
- **Authenticate.** `hf::download` sends `Authorization: Bearer` from
  `HF_TOKEN` (or legacy `HUGGING_FACE_HUB_TOKEN`), else `HF_TOKEN_PATH`, else
  `$HF_HOME/token`, else `huggingface/token` under `$XDG_CACHE_HOME` or
  `~/.cache` (the official client's lookup order). The
  header is not forwarded to the CDN host the file redirects to
  (`RedirectAuthHeaders::SameHost` since #249, pinned by loopback tests for both the cross-host and same-host hop), and the
  token never appears in an error. 401
  and 403 map to distinct, actionable messages (accept the terms / set
  `HF_TOKEN` / set `model.tokenizer`). The pinned length and SHA-256 are
  unchanged and apply to authenticated downloads too.
- **Tests are offline**: a loopback `TcpListener` stub serves 200/401/403/500
  and the test asserts the header the client actually sent; token discovery
  takes explicit paths so no test mutates the process environment.
- **Not done, on purpose.** No ungated mirror (needs a repo serving the
  identical 11 422 650-byte file, and someone to own it) and no `hf-hub`
  adoption; both remain options on #200's thread. Setting `model.tokenizer` to
  any copy matching the SHA-256 pin still skips the network entirely.

## The measured fit envelope is advisory, not enforced (#179, 2026-08-07)

Everything this repo says about a Krea 2 step *fitting* says it about one
point: 512px, int4, block-level gradient checkpointing, 24 GB RTX 4090, 19.4 GB
peak (ADR-0005 Addendum 3, corroborated to ~1% by #110's `vram_peak_mib=19691`
above). Every other resolution is arithmetic. Nothing checked a config against
that, so a `resolution: 1024` edit — one line, no flag — bought a 3× trunk
sequence and found out at OOM time, minutes into an encode phase.

`crates/loractl-core/src/envelope.rs` is the check, and it is **advisory, never
fatal**: a large resolution is legal, merely unmeasured. It emits one
`TrainEvent::Warning` — no new variant, so no wire-contract change — naming
what changes and by how much, then handing over to `just step-probe`.

- **It says what moved, never a predicted peak.** For 1024px + int4 it names
  the trunk sequence at both resolutions (4608 vs 1536), the retained
  block-input set at both (~1.06 GB → ~3.17 GB at batch 1, reproducing
  ADR-0008's table), labels them **derived**, and quotes the 19.4 GB as an
  anchor with its two still-open ambiguities (GB-vs-GiB, total-vs-above-
  baseline) attached. Restating an inference as a measurement is the thing
  ADR-0005's provenance sweep exists to prevent.
- **Dataset size is not part of it.** The advisory first shipped with a second
  half about dataset residency (60 MiB of conditioning per example, held on the
  device for the whole run). #175 made the step loop load one batch at a time,
  so that half was false from then on and was removed on 2026-12-22.
- **The token derivation is now shared, not copied.** `mmdit::token_geometry`
  plus `mmdit::SEQUENCE_PAD` are the single home of `resolution / compression /
  patch` and the pad-to-256; `bench::StepWork::for_config` was switched onto
  it, and the bench's own three pre-existing tests are the behaviour-preserving
  proof (they fail when `token_geometry` is sabotaged). `token_geometry`
  deliberately has **no `max(1)` clamp** — the bench relies on seeing a derived
  `0` to refuse a degenerate denominator rather than print `tok_s=0.0000` as if
  it were a measurement.
- **It is delivered before the phase it warns about.** The advisory is emitted
  ahead of the first `encode` phase event, and so ahead of the ~16 GB text
  encoder, the VAE, every image decode, the MMDiT load and step 1
  (`diffusion_trainer.rs::encode_phase`, pinned by
  `the_fit_advisory_reaches_the_sink_before_the_encode_phase`).
- **Not noise.** One message, never a list. It is gated on the real Krea 2
  variants (the tiny fixture never fires), on `quant != none`, and on `> 512`
  and not `>=`. A
  test enumerates `config/examples/*.yaml` from the directory — rather than a
  hand-picked quiet subset — and asserts every shipped 512px example stays
  silent. There is deliberately **no knob to silence it**: a switch on an
  advisory is an invitation to turn it off.

Consciously not done: the eight lines of emit glue are exercised by one
integration test on the real `encode_phase`, but the pure function under it
carries the rest of the coverage, and 12 kill-tests were run and reverted
against it.

## Explicit, lossless resume (#180, 2026-08-07)

Resume on the diffusion path used to be implicit and lossy: the only trigger was
"the final artifact happens to exist in `output.dir`", the step counter restarted
at 1, and AdamW re-warmed its moments from zero. The decisions below — and the
alternatives they were chosen over — are
[ADR-0012](adrs/0012-diffusion-resume-semantics.md).

- **The trigger is named.** `resume: { from, auto, allow_unfinished }`
  (`crates/loractl-core/src/config.rs`), with `--resume` / `--no-resume` /
  `--resume-unfinished` on the CLI. `auto: true` is the documented default, so
  no existing workflow changes shape.
- **`steps` is a total, not a remainder.** An artifact recording 200 steps
  resumed with `steps: 500` runs 201..=500 — which matches what
  `ss_max_train_steps` already meant, and what `Started.total_steps` (emitted
  before the resume source is opened) already reported. Re-running an
  already-complete config therefore trains **zero** further steps, and leaves
  the artifact as it was.
- **The `auto` source must be this run's.** It is found by file name, so its
  recorded base model version, dataset folder name and trained sites are
  compared with the config, and a mismatch is refused before the encode phase
  (`check_same_run`). `import_adapters` refuses LoRA sites the config does not
  build on the `resume.from` path too.
- **Provenance is read, not assumed.** The `__metadata__` header this repo
  already writes has three states, not two: finished (`ss_training_finished_at`
  present), unfinished (every mid-run checkpoint, by construction), and
  unrecorded (`metadata.embed: false`, or a third-party file). The `auto` path
  refuses an unfinished artifact by name — the final export is only ever written
  on a completed run, so one there means a checkpoint was copied into place —
  and `resume.allow_unfinished` is the documented way through. `resume.from` is
  explicit and never subject to that check.
- **An interrupted run is not restarted over its own checkpoints.** The `auto`
  path stops when `output.dir` holds a `checkpoint-N` of this `output.name`
  ahead of the final artifact, or without one, and names the `--resume` command
  for the newest (`refuse_newer_checkpoint`). Checkpoints of a run that started
  before the final artifact was finished do not count, and one trained on
  another dataset, base model or set of sites is refused without that hint.
- **Optimizer state round-trips through a sidecar** (`{name}.optim.safetensors`,
  `crates/loractl-core/src/resume.rs`), keyed by **site path** rather than
  `ParamId` — burn's ids are random per construction, so a `ParamId`-keyed dump
  would silently restore nothing in the next process. The kohya artifact is
  byte-shape unchanged; `tests/krea2_lora_keys.rs` and `tests/adapter_export.rs`
  are untouched.
- **The sidecar is checked against the source's provenance**, not merely found
  beside it: `save_optimizer_state` records `loractl_steps_done` and the adapter
  records `ss_steps`, and a disagreement means the sidecar belongs to another
  run (the documented recovery workflow — copy `checkpoint-N.safetensors` over
  the final export — produces exactly that). Shapes match in that case, so
  nothing else can see it. It is skipped and named in the resume `Warning`
  rather than restored, since re-warming AdamW is survivable and erroring would
  stop a recovery dead.
- **Both halves of a resume are checked for finiteness, not just the weights.**
  `import_adapters` refuses a non-finite factor by tensor name; the sidecar read
  refuses a non-finite *moment* by key, and says "sidecar". The asymmetry
  mattered: a NaN moment restores cleanly and kills the run one step later
  inside `check_step_loss`, which can only suggest the hyperparameters or the
  device, not the file. A truncated file is a separate failure and does not parse.
- **A diverged or untrained adapter is not exported.** `export_adapters` refuses
  a non-finite weight before it opens the file, since an update that diverges
  right before a write has been seen by no loss check. A run whose updates were
  all skipped for non-finite gradients fails, and one that keeps skipping with
  the loss scale at its minimum stops early. Finite gradients that overflow when
  AdamW squares them are applied as zero updates, so its state is checked before
  every write and a non-finite value ends the run (`check_optimizer_state`). f16
  is exempt from that last check: a scaled gradient above 256 overflows there,
  which freezes single weights while the rest trains. A sidecar written from
  such a state is refused on resume.
- **Adapters and sidecars are written to a temporary file and renamed**
  (`crates/loractl-core/src/atomic_file.rs`), so an interrupted write leaves the
  previous artifact intact. The adapter and its sidecar are still two renames;
  the step-count check above covers a kill between them.
- **Timestep and noise draws continue with the step counter.** They are a pure
  function of `(seed, global step, row)` (`crates/loractl-core/src/draws.rs`),
  not burn's RNG, which cannot be saved and used to be reseeded at every start,
  so each resumed segment repeated the same draws. On ndarray a run resumed with
  its sidecar and `lora.dropout: 0` matches the uninterrupted one exactly. Not
  restored: LoRA dropout masks, which the resume `Warning` names.
- **The synthetic/`BurnTrainer` path has no resume, deliberately** — see the
  comment in its training loop for the three reasons, pinned by
  `tests/resume.rs::the_synthetic_trainer_does_not_resume`.

## Learning-rate schedules (#212)

`optim.lr` used to be applied unchanged for a whole run. `optim.schedule`
(`crates/loractl-core/src/schedule.rs`) adds warmup plus a `constant` (default),
`linear`, `cosine`, `exponential` or `step` curve, validated before any backend
work and defaulting to constant so every existing config — and every pinned loss
trajectory — is bit-identical.

- **A pure function of the 1-based global step**, not a stateful scheduler. That
  is what makes resume correct with nothing to persist: the diffusion loop
  resumes at `plan.start_step()` and evaluates the same function at the same
  global step. `burn::lr_scheduler` was considered and not used for this reason
  (its schedulers are `.step()`ped iterators, so a resume would need its
  position saved alongside the optimizer sidecar). Pinned by
  `tests/lr_schedule.rs::a_resumed_run_continues_on_the_curve`, which fails under
  a sabotaged loop-relative step.
- **`steps` is the decay horizon**, consistent with its resume meaning (a
  total). Resuming with a different `steps` therefore stretches the decay.
- **`--lr` stays the peak.** The schedule has no CLI flags; env overrides work
  (`LORACTL_OPTIM__SCHEDULE__KIND`, `..__WARMUP_STEPS`, ...).
- **`TrainEvent::Step.lr` is the applied rate** (no wire-shape change).
  `ss_learning_rate`/`ss_unet_lr` remain the peak; `ss_lr_scheduler`
  (`constant_with_warmup` for flat-after-warmup) and `ss_lr_warmup_steps` are
  written in kohya's vocabulary. No A1111-family
  consumer reads them, so `tests/lora_metadata_keys.rs` and its omission list
  are unchanged.

## Caption dropout (#219)

`dataset.caption_dropout_rate` (f32, default `0.0`, validated to `[0, 1]` with
NaN rejected; kohya's `--caption_dropout_rate`) replaces an example's caption
with the empty string for a step with that probability, so the adapter also
trains the unconditional branch classifier-free guidance is built from. Without
it the adapter only ever moves `ε_cond` and a consumer's guidance scale
multiplies its whole contribution; with it only the *difference* between the
branches is amplified. It is a style/regularization tool more than a subject
tool, hence off by default. It is **not** `lora.dropout` (that perturbs the
model; this perturbs the task).

- **Applied at batch assembly, never at encode time.** Conditioning is
  stem-keyed and encoded once; baking the decision into it would freeze each
  example's drop for the whole run — a bug that still trains and converges. The
  per-stem cache is untouched.
- **One shared empty entry.** `prepare_dataset` encodes `""` once through the
  same `encode_caption` closure and caches it as
  `{fingerprint}.empty.cond.safetensors` (60 MiB on the real model, once per
  run — not per example). At rate `0.0` nothing is encoded or written, so a
  default run, and a fully warm encoders-deleted rerun, are exactly what they
  were. `plan_dataset` finds the entry or errors by name, and refuses an empty
  entry whose `[1, s, n, d]` differs from any item's.
- **A pure host-side generator, not `B::seed`.** `CaptionDropout` hashes
  `(seed, global step, row)`; it has no state, so a resumed run (which restarts
  at `plan.start_step()`) reproduces the original pattern, the pattern varies
  across epochs, and the burn RNG stream that lazily-initialized `Param`s
  materialize against is not perturbed. At rate `0.0` the trainer takes the
  original `load_batch` path (which draws nothing) — bit-identical default
  trajectories.
- **The seam is `ConditioningPolicy`** (`PreparedDataset::load_batch_with`,
  per-row `ConditioningChoice`, `#[non_exhaustive]`). Per-tag dropout (#220,
  below) plugs in here.
- **Env/file only**, no CLI flag (`LORACTL_DATASET__CAPTION_DROPOUT_RATE`). The
  synthetic/MNIST trainers reject a non-zero rate rather than ignore it.
- **Metadata:** `ss_caption_dropout_rate` is written next to
  `ss_network_dropout`. No A1111-family consumer reads it, so
  `tests/lora_metadata_keys.rs` and its omission list are unchanged.
- Proof: `tests/caption_dropout.rs` (policy purity/rate/variation, cache layout,
  batch substitution, resume reproduction, and the diffusion loss trajectory
  changing with a non-zero rate — kill-tested by routing the loop back through
  `load_batch`).

## Per-tag caption dropout (#220)

`dataset.caption_tag_dropout_rate` drops each comma-separated tag independently,
so tags that are on every caption stop being collinear. Every tag subset is its
own conditioning tensor (60 MiB on Krea 2), which left three designs:

- **A resident text encoder** (kohya's choice) samples exactly. It is a ~16 GB
  f32 module, and the training phase takes no encoder by design, so it cannot
  re-encode at training precision.
- **Masking a tag's span in the cached embedding** is wrong here: the encoder is
  causal, so every later token has already attended to the dropped tag.
- **A bounded cache of variants**, chosen: `caption_tag_dropout_variants`
  (default 4) subsets per caption, encoded once.

How it works (`crates/loractl-core/src/tag_dropout.rs`):

- **The subsets are a pure function of `(file stem, variant, tag index)`.** The
  run seed is left out so that a sweep over seeds shares the cache; the price is
  that every seed sees the same subsets.
- **Training cycles through the variants, one per epoch**, from the global step,
  so a resumed run continues the pattern and nothing is stored. A run shorter
  than the variant count encodes only the ones it reaches.
- **`caption_keep_tags` defaults to 1**, unlike kohya, because `captions draft`
  writes the trigger first and dropping it weakens it.
- **Files** are `{stem}.{caption hash}.{fingerprint}.{variant hash}.tagdrop.safetensors`.
  They are superseded with their caption, so `cache prune` handles them.
- **Metadata:** `ss_caption_tag_dropout_rate` and `ss_keep_tokens` are kohya's
  keys; `ss_loractl_caption_tag_dropout_variants` records the approximation.
- **Not measured:** whether it makes an adapter more robust to partial prompts,
  and the encode time per variant on the real encoder.
- Proof: `tests/tag_dropout.rs`, and
  `tests/dataset_pipeline.rs::stale_cache_files_keeps_the_variants_of_a_current_caption`.

## Opt-in loss/LR curve PNG (#215)

A finished run used to leave no visual artifact: the `TrainEvent` stream was
rendered live (indicatif bar, SSE) and gone, so comparing two runs meant reading
numbers out of logs. `loractl-cli`'s opt-in **`plot`** feature
(`crates/loractl-cli/src/plot.rs`) adds a second renderer over the same stream:
it accumulates `(step, loss, lr)` from `TrainEvent::Step`, remembers the adapter
path from `TrainEvent::Finished`, and — after the trainer returns, so its log
lines cannot tear the progress bar — writes `<adapter stem>.curve.png` beside
the adapter (`<output.dir>/<output.name>.curve.png`): loss above, learning rate
below. With `optim.schedule` (#212, above) the LR panel shows the applied
warmup/decay curve; under the default constant schedule it is a flat line.

- **Core is untouched.** The recorder lives in the CLI beside `render_event`;
  `loractl-core` gains no plotting dependency and no new event.
- **Pure Rust, off by default.** `plotters` with only the bitmap backend and the
  `ab_glyph` font path (`default-features = false`; the default `ttf` feature
  would pull system freetype/fontconfig). The one font is embedded —
  `assets/fonts/DejaVuSansMono.ttf`, unmodified, with its Bitstream Vera license
  beside it. The new crates (plotters, png, image, ab_glyph, ttf-parser) are all
  MIT/Apache-compatible and pass `cargo deny` with no allow-list change;
  `ttf-parser` carries a RustSec *unmaintained* advisory (RUSTSEC-2026-0192), a
  warning that does not fail `cargo audit`, reachable only through this feature.
- **Never fails a run.** `finish` logs a `tracing` warning and swallows a
  render/write error; the fallible `write_to` is what the offline tests drive.
  Empty, single-point, all-NaN and out-of-order series produce a valid image
  rather than panicking; non-finite steps are omitted and counted in a warning.
- **Covers a resumed training**
  ([#250](https://github.com/laurigates/loractl/issues/250)).
  `crates/loractl-cli/src/step_log.rs`, behind the same feature, appends the
  `step`, `checkpoint` and `sample` events to `<output.name>.steps.jsonl`. The
  first step's number decides what an earlier log contributes: the rows before
  it, from the resume source's directory. A checkpoint's log is looked up by
  the resuming run's `output.name`, so a rename loses the earlier steps, and the
  run's warning names the path it tried. Nothing is written before that step,
  so a run that dies in setup keeps the old log. A run with no step left to
  train plots the logged ones; it used to overwrite the curve with empty axes.
- **Marks checkpoints and samples.** An orange line per `Checkpoint` and a
  half-height green one per `Sample`, on both panels, restored across a resume
  like the steps.
- **Gated.** `just lint-plot` (CI `feature-lints`) and `just test-plot` (CI
  `test` job) cover the feature.
- **`rerun` is a separate, later evaluation** (live scalars plus validation
  samples on one timeline) and is deliberately not bundled — it is a far larger
  dependency that has to earn its place.

## Content-keyed dataset cache

Cache keys used to be name, bucket and encoder identity only, so a caption or
image edited in place kept training on the old tensors until
`.loractl-cache/` was deleted by hand. The names now also carry 16 hex digits of
SHA-256: over the image file's bytes for a latent, over the trimmed caption for
conditioning.

- **An edit re-encodes only what changed, and a revert is a hit.** Superseded
  files are left in place, because a concurrent run may be reading them;
  `loractl cache prune <dataset>` deletes them.
- **An image that changes during the encode phase is an error**, so new pixels
  are never stored under the old hash.
- **Older caches are not reused.** Nothing in them records which caption or
  pixels they were encoded from, so the first run after upgrading re-encodes.
- `reference/krea2_lora_train.py` computes the same hashes to select current
  entries.
- Proof: `tests/dataset_pipeline.rs` (in-place edits, revert, mid-encode edit,
  stale listing) and `loractl-cli`'s `tests/cache_cmd.rs`.

## Sample images during Krea 2 training (#221)

`output.sample_every` works on the diffusion trainer: `src/image_sample.rs`
renders the config's `sample.prompts` from the live adapter, at step 0, at the
cadence and after the last step ([settings](configuration.md#sample-images)).

- **The loop is Krea's sampler**, golden-pinned against `sampling.py` on the tiny
  denoiser, with guidance (Raw) and without (Turbo).
- **Only the denoiser runs on the GPU.** Prompts go through the text encoder in
  the encode phase and are cached; the VAE decodes on the CPU in f32.
- **The VAE got faster on the CPU.** A single frame now takes a 2-D convolution
  instead of a zero-padded 3-D one, with identical values. That also applies to
  encoding a dataset.
- **Training is bit-identical with previews on or off**, LoRA dropout included.
- Proof: `tests/image_sample.rs`. Not yet run on the RTX 4090, so its time and
  memory cost on the real model is unmeasured.

## burn 0.22 (#79, 2026-12-23)

The workspace moved from burn 0.21.0 to 0.22.1 (cubecl 0.10 to 0.11.4).

- **Backends are chosen at run time.** Tensors have no backend type parameter;
  `src/compute.rs` turns `compute.*` into a `Device`. Both trainers have one body
  instead of one copy per backend.
- **`candle` is gone**, because burn 0.22 has no candle backend. A config that
  selects it gets an error naming `compute.backend: metal`, burn's native Metal
  backend and the new home of bf16. Nothing has been trained on it.
- **One precision per device and process.** burn fixes it at the first tensor.
  `loractl-api` refuses a run at another precision on a used device.
- **The minimum Rust version is 1.95.**
- **A failed GPU allocation ends the run** at the next loss or gradient read
  (ADR-0005 Addendum 6).
- **The numerics did not move on the CPU.** Every golden passes without being
  regenerated. Short synthetic, flow and tiny-krea2 runs (plain, checkpointed,
  int8, int4) gave the same loss bits and the same adapter tensors as 0.21, and a
  checkpoint written by 0.21 resumed to the same final adapter.

What is not known yet, because it needs the RTX 4090 or a Mac: every VRAM and
throughput figure in this file under 0.22, whether burn#5162 still corrupts wgpu
and f16 gradients on real GPUs, and whether bf16 trains correctly on `metal`.

ndarray stays the CPU backend although burn deprecates it; moving the encode to
flex is #226. fusion stays off (#174).

## A note on the text side

A smaller optional detour on the *text* side is **SmolLM2-135M** — a modern
LLaMA-style architecture (RoPE + RMSNorm + SwiGLU) that reuses M3's loader and
parity harness and would bank the RoPE-convention work
([ADR-0001](adrs/0001-first-real-target-model.md)) ahead of M11's 3D axial
RoPE — but it is not on the critical path to Krea 2.

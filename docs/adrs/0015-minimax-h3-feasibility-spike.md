---
id: ADR-0015
status: Proposed
date: 2027-01-01
---

# 0015 — MiniMax H3 feasibility spike: the int4 base fits once AdaLN leaves the quantized set, the weights on the GPU host are pruned int8 repacks, and sequence length is the new bound

- **Status:** Proposed
- **Date:** 2027-01-01
- **Milestones:** stage 1 of
  [#204](https://github.com/laurigates/loractl/issues/204) ("Feasibility spike +
  ADR")
- **Deciders:** loractl maintainers
- **Builds on:** [ADR-0004](0004-krea2-image-diffusion-target.md) (the analogous
  target decision), [ADR-0005](0005-int4-training-vram-bound.md) (the 24 GB
  envelope and block-level gradient checkpointing),
  [ADR-0006](0006-reduced-precision-accuracy-gate.md) (f32 frozen encoders)
- **Amends:** [ADR-0013](0013-minimax-h3-conditioner.md) — its open questions are
  answered below, and Decision 5 here replaces its Decisions 2–4

## Context

#204 stages MiniMax H3 behind a spike: confirm the AdaLN shape claim against
real tensor shapes, decide the partition and the video-only scope, and take
"Gate 1", the resident int4 footprint of the denoiser with and without an AdaLN
factorisation. ADR-0013 added a second gate on the conditioner.

This ADR records what the spike established and the decisions that follow.
Findings 1–9 were established without MiniMax weights. On 2027-01-01 the
repository owner confirmed that the written authorization #204 asked for is
granted and that the weights are on the GPU host; finding 10 reads those files
at header level.

## How the facts were established

Sources, all read at pinned commits:

| Source | Pin | Licence |
|---|---|---|
| `huggingface/diffusers` — H3 model classes, pipeline, scheduler, layout converter | `f53d552036a0d1bd5570782a39cd40cfabf112bc` (the commit upstream's `requirements.txt` pins) | Apache-2.0 |
| `MiniMax-AI/MiniMax-H3` — configs, index JSONs, README | `199b7d0e1fd95e7b3eafa8c15eca692534142427` | see [Licence](#licence) |
| `comfyanonymous/ComfyUI` — native H3 model, LoRA key map | `507b58302b1a4c466d64be50aca5173c88c30da6` | GPL-3.0 (facts only) |
| Hugging Face API for `MiniMaxAI/MiniMax-H3` and `Qwen/Qwen3-VL-32B-Instruct` | revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`, read 2027-01-01 | — |
| Safetensors headers of the H3 files on the GPU host | read 2027-01-01 | MiniMax authorization held by the repository owner |

Tensor shapes were **not** read from safetensors headers. They come from
instantiating diffusers' `MiniMaxH3Transformer3DModel` and
`AutoencoderKLMiniMaxH3` at the published `config.json` on torch's `meta`
device, which allocates no storage (`reference/h3_shapes_reference.py`, recipe
`just h3-shapes-reference`, added with the Gate 1 harness in
[#331](https://github.com/laurigates/loractl/pull/331)). Three independent
totals agree with that enumeration:

| Check | Enumerated | Published |
|---|---|---|
| Transformer parameters | 33,122,992,896 | 33,122,992,896 (`safetensors.total`, Hugging Face API) |
| Transformer bytes (five float32 modules at 4 B, the rest at 2 B) | 66,280,430,080 | 66,280,430,080 (`total_size`, `transformer/diffusion_pytorch_model.safetensors.index.json`) |
| VAE bytes at 4 B | 10,415,475,936 | 10,415,475,936 (`total_size`, `vae/…index.json`) |

The headers of the files on the GPU host, read after the authorization was
confirmed, agree with the enumeration for every tensor both contain
(finding 10).

Claims about third-party trainers are marked **relayed**: they were read from
those projects' source or docs during the spike and are not reproducible here.

## Findings

### 1. The AdaLN claim is exact

Each of the 50 blocks has `adaln_proj.linear`, a `Linear(2688 → 96768)` with
bias. Weight `[96768, 2688]` is 260,112,384 parameters; over 50 blocks the
weights are 13,005,619,200 and weights plus biases 13,010,457,600, which is
39.28 % of the model. #204 derived this from `config.json` and asked for it to
be confirmed first.

### 2. AdaLN is a function of the scalar timestep, and nothing else

`96768 = 3 modalities × 6 parameters × 5376`. The projection's only input is
`silu(time_embedder(sinusoid(t)))`; its output is a table with one row per
(distinct timestep, modality) pair, and each token gathers its row
(`transformer_minimax_h3.py`, `MiniMaxH3AdaLayerNormModulation` and the
`adaln_indices` line of `forward`). Conditioning content never reaches it. A
text-to-video forward uses three table rows.

Two consequences:

- **The 13.0 B parameters do not have to be GPU-resident.** Upstream says the
  same for inference: the modulation outputs "can be precomputed and cached"
  (MiniMax-H3 `README.md`, model-architecture section).
- **"AdaLN factorisation" is not a decomposition of the weight.** Relayed, from
  three implementations that agree (OmniChar/Inline Studio, the Comfy-Org and
  Wan2GP "pruned" checkpoints, musubi-tuner `--prune_adaln`): the curve
  `x(t) = silu(temb(t))` for `t ∈ [0, 1]` lies in a subspace of about 8
  dimensions, because `t` is fed unscaled and the sinusoid arguments never
  exceed one radian. One SVD of that curve, sampled on about a thousand points,
  gives a basis; each weight becomes `W @ basis`, `[96768, 8]`. The fold is
  streamable per block and needs the four `time_embedder` tensors up front. It
  is approximate: reported error is 1e-5 to 1e-4 relative on the modulation,
  below the rounding of the bfloat16 weights it replaces. Those figures need
  weights to reproduce.

  The input-side rank can be checked without weights: the 1025 × 256 sinusoid
  matrix over `t ∈ [0, 1]` has numerical rank 4 at 1e-5.

The denoiser on the GPU host is already in this folded form (finding 10).

This answers two open questions. #204 asked whether the factorisation changes
the LoRA target set: no, every open trainer excludes `adaln_proj` from the
adapter whether or not the model is folded (relayed). ADR-0013 asked whether it
interacts with conditioning: no.

### 3. Gate 1: the all-sites base does not fit, the base without AdaLN does

loractl's int4 scheme stores 4 bits per weight plus one f32 scale per 32
weights (`quant.rs`, `QUANT_BLOCK`), 0.625 bytes per parameter. Every 2-D
weight in H3 has a `d_in` divisible by 32, so every one is quantizable.

| Set | Sites | Parameters | int4 packed | int8 packed |
|---|---|---|---|---|
| Krea 2 MMDiT, for calibration | 261 | 12,817,793,024 | 8.01 GB (7,640 MiB) | 14.42 GB |
| H3, every 2-D weight | 370 | 33,117,536,256 | 20.70 GB (19,740 MiB) | 37.26 GB |
| H3 without `adaln_proj.linear.weight` | 320 | 20,111,917,056 | 12.57 GB (11,988 MiB) | 22.63 GB |

These are arithmetic, pinned by `tests/quant_footprint.rs`. On cuda the
resident size is larger: cubecl pads each payload row and each scale row to up
to 512 bytes, which adds 22 % at int4 for a 5376-wide weight.

Measured on the RTX 4090 with random tensors in the real shapes
([run 53161712350](https://github.com/laurigates/loractl/actions/runs/53161712350),
`gh workflow run gpu.yml -f bench_dataset=unused -f quant_footprint="krea2 h3-pruned h3-no-adaln"`
on #331's branch; int4, MiB):

| Arm | Packed arithmetic | Predicted on cuda | Allocator in use | Whole card above baseline |
|---|---|---|---|---|
| Krea 2, 261 sites | 7,640 | 8,074 | 8,074 | 8,780 |
| H3, every Linear except AdaLN (320 sites) | 11,988 | 13,930 | 13,930 | 15,732 |
| H3 as the pruned file ships it: 200 block Linears int4, the rest f32 | 14,704 | 16,563 | 16,563 | 18,100 |

The allocator's count equals the padded prediction for all three arms, and all
three runs report no device warning. The baseline was 4,840 MiB, of which
`whisper-server` held 3,934 and ComfyUI 580 after its idle cache was released.
The peak did not exceed the after-load reading, so reclaiming inside the site
loop leaves no quantize-pass transient above the resident base (ADR-0005's
burn 0.22 addendum recorded one for Krea 2, whose loader reclaims once at the
end).

Reading:

- With all sites quantized the base alone would be 23,380 MiB on cuda. That arm
  was not run, because it cannot fit.
- With AdaLN folded and every other Linear at int4 the H3 base is 15,732 MiB
  of card (15.4 GiB), against 8,780 MiB (8.6 GiB) for Krea 2. On a 24,564 MiB
  card with no other tenant that leaves about 8,800 MiB (8.6 GiB) for a
  training step.
- The pruned file's own split, with the two token-refiner blocks in float,
  costs 2,368 MiB (2.3 GiB) more. loractl quantizes the refiner's Linears too (Decision 3).
- The folded AdaLN projections add 50 × 96768 × 8 parameters, 0.15 GB in f32.
- #204's naive estimate of ~28 GB was scaled from the measured Krea 2 figure
  and is too high; its conclusion that the naive path cannot fit is right.
- The real checkpoint gives the same picture. loractl loaded the pruned int8
  ConvRot file on the host at int4 in 32.8 s: 932 tensors, 200 ConvRot layers,
  50 blocks, nothing missing or unused, 14,158 MiB in the allocator and
  15,149 MiB of card above baseline, and a forward over 256 rows with every
  value finite
  ([run 53266080584](https://github.com/laurigates/loractl/actions/runs/53266080584),
  probe in [#340](https://github.com/laurigates/loractl/pull/340)).
- Row padding costs 1,942 MiB (1.9 GiB) on the H3 base. A contiguous layout would recover
  it; that is a cubecl-side change and is not planned here.

### 4. Sequence length is a new bound

Krea 2 trains at a fixed 1536 tokens. H3's sequence is
`text + audio + (H/32)·(W/32)·(5n+2)` for a clip of `17n+5` frames, and loractl
materialises attention scores (burn has no fused attention kernel), at
`56 heads × S² × 4` bytes per score tensor.

| Shape | Video rows | S (160 text tokens) | One score tensor | × Krea 2's |
|---|---|---|---|---|
| 512×512 still | 256 | 416 | 0.04 GiB | 0.1 |
| 1024×1024 still | 1,024 | 1,184 | 0.29 GiB | 0.7 |
| 256×256, 39 frames | 768 | 1,058 | 0.23 GiB | 0.6 |
| 320×320, 39 frames | 1,200 | 1,490 | 0.46 GiB | 1.1 |
| 512×512, 22 frames | 1,792 | 2,026 | 0.86 GiB | 2.0 |
| 512×512, 39 frames | 3,072 | 3,362 | 2.36 GiB | 5.6 |
| 768×768, 39 frames | 6,912 | 7,202 | 10.82 GiB | 25.6 |

Arithmetic from the formula above; "× Krea 2's" compares against
`48 × 1536²`. Audio rows are `2·round(F/24·40)`.

Under block checkpointing the step peak is one block interior, which ADR-0005
measured at roughly 9 GB over the resident base for Krea 2 at 1,536 tokens.
The measured H3 base leaves about 8.6 GiB (finding 3), so the H3 envelope is
expected at or below Krea 2's sequence length: stills up to about 1024 px, or
clips around 256–320 px × 39 frames. 512 px × 39 frames, the third-party
trainer's headline clip size, is 5.6× Krea 2's score tensor and is not
expected to fit. This is an estimate until a step probe measures it. The
third-party trainers run PyTorch's fused attention, which never materialises
scores, so their clip sizes do not transfer.

Captions of different lengths cannot share a forward: there is no attention
mask and no padding, and text length sets the positions of the media rows. One
item per forward is structural, which answers #204's batch-semantics question:
`batch_size > 1` would have to mean gradient accumulation, and must say so.

### 5. Two weight layouts ship, and every LoRA consumer reads the original one

| | Diffusers layout | Original layout |
|---|---|---|
| Where | `transformer/`, `transformer_ref/` | `FL2VA/transformer/`, `Ref2VA/transformer/`, ComfyUI single files |
| Keys | 638; `transformer_blocks.N.attn.to_q/to_k/to_v`, `ff.net.0.proj` | 535; `blocks.N.attn.qkv_proj`, `mlp.fc1` |
| QKV | three `[7168, 5376]` weights | one fused `[21504, 5376]` weight |
| SwiGLU input | rows `[value; gate]` | rows `[gate; value]` |

The two differ in weight space, not only in names, and the raw MiniMax shards
additionally store the fused QKV rows interleaved per head (diffusers'
`scripts/convert_minimax_h3_to_diffusers.py`).

#204 said the denoiser "ships a diffusers-standard key namespace" that is the
surface `build_adapters` already walks, and that no H3 key map exists to pin an
export against. Both are out of date:

- ComfyUI has an H3 LoRA key map (`comfy/lora.py`, the
  `isinstance(model, comfy.model_base.MiniMaxH3)` branch). It registers the
  **original** names and no diffusers alias, so a LoRA keyed on
  `to_q/to_k/to_v` matches zero keys there, silently.
- Relayed: diffusers' own LoRA loader (added after the pinned commit),
  musubi-tuner, ai-toolkit and diffusion-pipe all read
  `diffusion_model.<original path>`.

`transformer_ref/` has the same config, key set and size as `transformer/`: a
second weight set, not a different architecture. An FL2VA LoRA therefore loads
on Ref2VA without a log line, and diffusers' documentation says the result
degrades because the partitions were trained independently.

### 6. The conditioner: one tap, no template, and weights that are not MiniMax's

Read from the diffusers pipeline (`modular_pipelines/minimax_h3/encoders.py`,
`modular_pipeline.py`) and confirmed against ComfyUI:

- H3 conditions on **one** hidden state: `hidden_states[50]` of the Qwen3-VL
  text decoder, the raw output of the 50th layer, **before** the final norm.
  There is no aggregation like Krea 2's 12 layers. This answers ADR-0013's
  first open question.
- 64 layers ship and 50 are read; both statements in #204 are true. The
  text-only path through 50 layers is about 25.2 B parameters, 100.6 GB in f32.
- The caption is tokenized verbatim: no chat template, no system prompt, no
  special tokens, no padding, no truncation, one sequence per forward. The
  vision tower is unused for text-to-video.
- H3's tokenizer adds 7 special tokens (`<d>`, `</d>` and five more, ids
  151669–151675) through `tokenizer_config.json` only. A tokenizer loaded from
  `tokenizer.json` alone splits them into ordinary pieces, and H3 prompts write
  dialogue inside `<d>` tags.
- Nothing normalises the tap before the denoiser's `context_embedder`, so its
  absolute scale is part of the contract.
- The streamed encode runs on the real repack on the GPU host: 408 s for a
  one-token caption, which is the cost of reading and dequantizing the 50
  layers, and 753 s for 89 tokens, with about 3 GiB of anonymous memory (same
  run as the VAE figures in finding 9).
- The H3 tokenizer file and the Krea 2 one give the same token ids apart from
  the seven added tokens: vocabulary, merges, normalizer and the 26 shared
  added tokens are identical, compared structurally (the conditioner PR,
  [#339](https://github.com/laurigates/loractl/pull/339)). They differ in
  offset trimming and decoder settings, which do not change ids.

**The 14 `text_encoder/` shards in the H3 repository are byte-identical to
`Qwen/Qwen3-VL-32B-Instruct`**, which is Apache-2.0 and ungated. Checked by
comparing file name, size and LFS SHA-256 for all 14 through the Hugging Face
tree API. The conditioner therefore needs no MiniMax authorization; only the
denoiser (66.28 GB) and the VAE (10.42 GB) do.

### 7. The objective's conventions are reversed

#204 said `flow.rs` "transfers unchanged". The interpolation and the shift
formula do; the conventions are reversed (diffusers `scheduling_minimax_h3.py`,
module docstring):

| | loractl `flow.rs` (SD3) | H3 |
|---|---|---|
| Model time | `t = σ`, `t = 0` is data | `t = 1 − σ`, `t = 1` is clean |
| Timestep fed to the model | `t × 1000` (Krea 2) | `t`, unscaled |
| Target | `ε − x₀` | `x₀ − ε` (data-ward) |
| Shift | `σ' = sσ / (1 + (s−1)σ)`, `s = 3` | same formula, `s = 12` video, `s = 3` audio |

H3 also carries a timestep per row: target video rows, audio rows and any
conditioning rows sit at different noise levels in one forward.

### 8. The released checkpoints are CFG-distilled

Upstream states it (MiniMax-H3 `README.md`: "The released checkpoints are
CFG-distilled Omni Transformer model weights"), and there is no guidance input
or negative prompt. #204 does not mention it.

Relayed: four trainers (musubi-tuner, diffusion-pipe, ai-toolkit, SimpleTuner)
report that a LoRA trained with the plain flow-matching target degrades the
distilled behaviour, and each ships a countermeasure: a guidance-style loss or
CFG-augmented target (one extra no-grad forward per step), a frozen-base drift
loss (one extra forward), or a de-distillation training adapter loaded during
training and absent at inference (no extra forward). The trainer #204 takes its
numbers from applies none.

### 9. The video VAE encoder is small, and its frame rule is `17n + 5`

- The encoder is a causal 3-D CNN with no attention: 180,337,888 parameters
  with `quant_conv`, 0.72 GB in f32. The checkpoint is float32, not bf16 as
  #204's table headed it, and 93 % of it is the ViT decoder, which training
  does not need.
- Frames are padded at the end to a multiple of 17, encoded as disjoint
  17-frame clips of 5 latents each, and the last 3 latents are dropped once:
  `L = 5·ceil(T/17) − 3`. `T = 17n + 5` is exactly the set that loses nothing
  (`L = 5n + 2`). A single image encodes to one latent frame.
- Snapping differs by path: generation targets snap **up**, reference clips
  snap **down keeping the first frames**. #204's "trimming from the start" is
  the reverse of what upstream does; its own example (120 → 107 frames, loses
  its ending) is right.
- Height and width must be multiples of 32 (VAE ×16, patch 2); loractl's
  buckets align to 16.
- Pixels are ImageNet-normalised over `[0, 1]`, not `[−1, 1]`.
- Spatial tiling (256 px tiles, blended overlap) is on by default in all three
  implementations and changes the latents above 256 px.
- Whether an encoded clip is the posterior mean or a sample differs by source
  (ComfyUI: mean; diffusers pipeline: seeded sample; original: unseeded
  sample). What MiniMax fed the denoiser in training is not published.
- The encoder is too slow on the CPU for clips. On the GPU host with the real
  weights, a 256×256 clip of 22 frames took 2,065 s on the CPU and 13.6 s on
  cuda f32, with latent statistics equal to six digits; a still took 3.9 s and
  0.13 s
  ([run 53273294587](https://github.com/laurigates/loractl/actions/runs/53273294587),
  probes in [#346](https://github.com/laurigates/loractl/pull/346)). A 512×512
  clip of 39 frames is 27 encoder passes against that clip's 2. One 17-frame
  256 px tile peaked about 8.7 GiB of VRAM above the baseline.

### 10. What is on the GPU host

Read 2027-01-01 from the safetensors headers (names, dtypes, shapes, metadata;
no tensor data) under `ComfyUI/models` on the RTX 4090 host:

| File | Size | Contents |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20.97 GB | 932 tensors, original layout. The 200 block Linears are int8 with a per-row `weight_scale` and a `comfy_quant` blob: `int8_tensorwise`, `convrot: true`, group size 256. AdaLN is folded: `adaln_t_table [1025, 8]`, `blocks.N.adaln_proj.linear.weight [96768, 8]`, no `time_embedder`. Token refiner, norms and `condition_proj` are bfloat16 |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27.14 GB | 50 decoder layers, 350 Linears int8 ConvRot, metadata `{"num_hidden_layers": 50, "output": "unnormalized_hidden_after_layer_50"}` |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | original layout, float16, with `latents_mean` / `latents_std` tensors |

The Ref2VA denoiser and an int8 VAE are there too.

What this settles:

- The original-layout shapes of finding 5 are the real ones: `qkv_proj
  [21504, 5376]`, `out_proj [5376, 7168]`, `mlp.fc1 [28672, 5376]`, `mlp.fc2
  [5376, 14336]`.
- The fold of finding 2 is real and is rank 8 on a 1025-point table.
- The encoder's metadata states the tap of finding 6 in words.
- The quantized set in the shipped file is exactly the four token-path Linears
  per block, the same 200 sites Decision 2 trains.

What it constrains: no bfloat16 H3 checkpoint is on the host, and the working
volume has 24 GB free, so one cannot be fetched. loractl has to read these
files. Today `load_module` refuses integer weights by design.

The int8 format is implemented by `comfy-kitchen` (Apache-2.0), which ComfyUI
calls; the host runs version 0.2.44.

### Licence

The `LICENSE` file has one hash across every commit on the Hugging Face
repository, and the Excluded Territories are still the EU, the UK, the Republic
of Korea and the USA. The repository owner holds the written authorization
(confirmed 2027-01-01), which covers their own use. Also relevant:

- The conditioner weights are available under Apache-2.0 from Qwen (finding 6).
- The H3 model classes in diffusers are Apache-2.0 with a worldwide grant, so
  porting from them and testing on randomly initialised tiny models is outside
  the Community License.
- The licence limits distribution of Model Derivatives and Outputs by
  territory, and the maintainers' replies in the repository's discussion thread
  are looser than its text. Publishing an H3 adapter or a real-weight sample is
  therefore a separate decision for the repository owner; nothing in this ADR
  needs it.

This is a reading of published text, not legal advice.

## Decisions

Each is the recommended option and is reversible until a real run depends on
it.

### 1. Scope of v1: text-to-video on the FL2VA weights

No image-conditioning rows, no Ref2VA. Stills (`T = 1`) are in scope because
they are the same path with one latent frame, and they are what fits most
comfortably (finding 4).

### 2. Train in the original layout; export is a rename

The in-memory denoiser uses the original names and row orders (fused
`qkv_proj` as `[q; k; v]`, `mlp.fc1` as `[gate; value]`). Default LoRA sites
are the four token-path Linears of each block, 200 in total, the same default
as musubi-tuner. Export writes `diffusion_model.<site>.lora_down/lora_up/alpha`,
which ComfyUI, diffusers and musubi-tuner read.

The file on the GPU host is already in that layout. A checkpoint in the
diffusers layout or the raw interleaved layout would be converted to it at
load; neither is needed for a first run. A LoRA on a fused site has its rows in
the consumer's order, so the in-memory row order is part of the export contract
and is pinned by forward parity.

### 3. AdaLN is evaluated outside the quantized trunk

`adaln_proj` is not a LoRA site and is not quantized; every other Linear of
the denoiser is quantized, the token refiner's included. The denoiser module
holds AdaLN in one of two forms:

- **Pruned**, the form on the GPU host and the primary one: the `[1025, 8]`
  table, linearly interpolated at `t`, then the `[96768, 8]` projection, in
  f32, with no SiLU at run time.
- **Full**, the form diffusers has: `time_embedder` and the `[96768, 2688]`
  projection. It exists for exact parity against the Apache-2.0 reference.

The tiny parity fixture tests the full form exactly, folds the same tiny model
in the reference script, and tests the pruned form against a reference of the
pruned math and against the full form with a measured tolerance. Folding a
full checkpoint at load is deferred until a full checkpoint is wanted.

### 4. Gate 1 is taken in two steps, and the first needs no weights

Step one, done: the analytic table plus a measured footprint on the 4090 with
random tensors in the real shapes (finding 3). Step two, after the denoiser and trainer
exist: a step probe over S, again on random weights, which measures the
envelope of finding 4. Neither needs real weights. Those are needed for parity
of the pruned forward against ComfyUI and for an actual training run.

### 5. The conditioner is the real 32 B, streamed one layer at a time

This replaces ADR-0013's Decisions 2–4 (the projected 4 B candidate, its
training-side gate, and calibrating our own matrix). ADR-0013's Decision 1
stands as written: the 32 B cannot be *resident* in f32 on this host. Its own
"alternatives considered" named blockwise streaming as "the honest fix, and the
only one that preserves H3's real conditioning distribution end to end", and
rejected it on cost and disk while the denoiser was unproven. Three things
changed:

- The weights are Apache-2.0 (finding 6), so this path no longer waits on the
  MiniMax authorization, and it can be proven on real weights first.
- Only 50 layers and no vision tower are needed: about 2 GB per layer in f32,
  one layer resident at a time, activations for the whole caption set held
  between layers. The encode runs once and is cached, as today.
- It removes the training-side gate. The projected conditioner needed a
  real-versus-projected training comparison on rented hardware with both
  encoders resident, and no surveyed trainer uses a projection for training
  (relayed).

What is new in `qwen3vl.rs`: a 32 B config, the single pre-norm tap, verbatim
tokenization with the seven added tokens, and a layer-streamed encode that
reads the 50-layer int8 repack on the GPU host (Decision 11). That file is
what ComfyUI on the same host conditions with, so training and inference there
see the same encoder.

### 6. Audio: rows present, loss masked, as a config knob

Both reference pipelines always put audio rows in the sequence, and a majority
of the surveyed trainers keep them with the loss masked (relayed). v1 default:
audio rows carrying pure noise at the audio schedule's start (`σ = 1`), no
audio loss, no audio VAE. The alternative, no audio rows at all, stays
selectable. #204's "audio branch trained as zeros" does not name a single
behaviour: zero in the normalised latent space is the mean latent, not silence.

Which of these gives the better adapter is not settled by any source and needs
real runs.

### 7. Objective: an H3 arm beside `flow.rs`, plain target first

The H3 arm owns the reversed time and sign conventions and the two shifts
(finding 7), pinned against diffusers' `MiniMaxH3Scheduler`. The base draw
defaults to uniform for H3: MiniMax publishes none, most surveyed H3 trainers
use uniform (relayed), and at shift 12 a logit-normal draw puts 0.65 % of steps
below σ = 0.5 against 7.7 % for uniform. v1 trains the
plain flow-matching target and supports the existing training-adapter
mechanism (`training_adapter.rs`), which costs no extra forward. A
guidance-style loss is deferred: it doubles the forward cost and so changes
what Gate 1 step two measures.

### 8. A second trainer, not a generalised `DiffusionTrainer`

`select_trainer` gains an arm keyed on a model-family accessor of
`ModelVariant`; existing configs parse unchanged because Krea 2 stays the
default. `DiffusionTrainer`'s model-independent parts (resume, optimizer,
device watch, loss scale, loaders, adapters) are shared; the denoiser-typed
parts (`block_ckpt::checkpointed_step`, `load_quant_module`, the sampler, the
bench) get an H3 counterpart or a narrow generalisation where the code is
identical. This is the shape `CLAUDE.md` already prescribes for a new target.

### 9. Clips enter as frame directories first

A clip is a directory of numbered frames beside its caption. That adds no
video-decode dependency, keeps the decode path the existing image one, and
makes the resolved frame count inspectable. Frame counts off the `17n + 5`
grid snap down keeping the first frames, with the resolved count reported as
an event, never silently (the #179 class). Container decode is a follow-up.

### 10. VAE latents are the posterior mean, with upstream's tiling

The cache stores the mean, as the Krea 2 path does, because it is the only
reproducible choice across the three implementations. Tiling follows upstream's
default so that cached latents match what the inference consumers encode.

The VAE encode runs on the compute device when that is cuda at f32, before the
denoiser loads, and on the CPU otherwise (finding 9). ADR-0006's reasons for
encoding on the CPU concern the Qwen encoders; cuda f32 is numerically clean.
The conditioner stays on the CPU.

### 11. int8 ConvRot checkpoints are read by dequantizing on load

The refusal of integer weights narrows to integer tensors that are not a
recognised ConvRot layer. A recognised layer is served as a lazily dequantized
f32 snapshot, one tensor at a time, the way `fp8.rs` serves scaled-fp8 files,
and then goes through loractl's own int4 quantize-on-load like any float
weight. Peak host memory stays one f32 tensor (588 MiB for the largest H3
site).

The base is therefore quantized twice, int8 then int4. int8's error is small
beside int4's, but the combination is unmeasured (open question).

The exact inverse rotation is taken from `comfy-kitchen`'s source, and the
parity fixture is generated by that library.

## Gate status

| Gate | Status |
|---|---|
| AdaLN shape claim | Confirmed (finding 1) |
| Gate 1, resident int4 base | Passed: 13,930 MiB in the allocator, 15,732 MiB of card, measured on the 4090 with AdaLN out of the quantized set (finding 3) |
| Gate 1, step peak as a function of S | Open; needs the denoiser and trainer, no weights |
| Gate 2, conditioner | Resolved by Decision 5: no projection, so no training-side comparison |
| The real checkpoint loads through loractl and runs a forward | Passed (finding 3) |
| Parity of the pruned forward against ComfyUI on the real file | Open; weights are on the host |
| A real training run and a ComfyUI load proof | Open; weights are on the host, needs the trainer |

## Consequences

- **#204's staging changes.** Stage 1b (projection calibration and the
  real-versus-projected comparison) is dropped. An int8 ConvRot reader becomes
  a prerequisite for the denoiser and the encoder. The export stage is
  unblocked, since a consumer key map exists. A sharded-checkpoint source is
  needed only for Hugging Face-layout files and is deferred.
- **`lora.targets` for H3 is block-scoped.** Under block-level checkpointing
  only adapters whose path starts with `blocks.{i}.` receive gradients, so
  token-refiner and top-level sites would silently not train. They are not
  offered.
- **The fit envelope is two-dimensional.** `envelope.rs` and the step probe
  treat resolution as the variable; for H3 it is S, which resolution and frame
  count set together.
- **Third-party VRAM figures transfer even less than ADR-0013 said.** Beyond
  the caption-pass difference, their attention never materialises scores.
- **Bucket alignment, pixel normalisation and cache rank are per family.**
  32-px alignment, ImageNet normalisation and a rank-5 latent cache are H3's;
  Krea 2's defaults must stay byte-identical.
- **An ADR-0013 caveat narrows.** Its warning that ComfyUI drops image
  position information applies to `SDClipModel.generate()` only, not to the
  conditioning path.

## Alternatives considered

- **Keep AdaLN in the quantized set.** 23,380 MiB of base on a 24,564 MiB
  card, and relayed measurements put 4-bit AdaLN error above 8-bit. Rejected.
- **Evaluate AdaLN on the host from the full weights, no fold.** Exact, and
  needs no rank assumption, but keeps 13 B parameters in host RAM (about
  14.6 GB at int8) and needs a full checkpoint, which the host does not have.
- **Fold a full checkpoint at load instead of reading a pruned one.** Keeps
  loractl's own basis and `time_embedder`. Not the first path because no full
  checkpoint is on the host and none fits its disk; the basis does not matter
  while `adaln_proj` is not a LoRA site.
- **Train in the diffusers layout.** Matches the Apache-2.0 reference
  one-to-one, but export would have to fuse three rank-r adapters into one of
  rank 3r and swap the `fc1` factor halves, and two of the possible mistakes
  pass both a key-name and a shape test.
- **The projected 4 B conditioner** (ADR-0013). Superseded by Decision 5.
- **int8 for the base.** Four of six surveyed trainers default to int8
  (relayed). At 23,203 MiB on cuda without AdaLN it does not fit a 24 GB card
  resident;
  it would need block swapping, which loractl does not have (ADR-0008).

## Open questions

- Does loractl's pruned forward match ComfyUI's on the real file, and what does
  quantizing the base twice (int8 ConvRot, then int4) cost?
- `whisper-server` holds 3.9 GB of the card. Does the envelope hold with it
  resident?
- What is the measured S envelope on the 4090?
- Which audio policy gives the better adapter?
- How much does plain-target training degrade the distilled model in practice,
  and is the training-adapter route enough?
- Does loractl's int4 (about 7 % worst-case dequant error, ADR-0006) hold up on
  H3? One relayed measurement of a different 4-bit scheme puts the velocity
  error at 0.165 relative against 0.033 at 8 bits.

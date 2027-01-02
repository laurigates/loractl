---
id: ADR-0016
status: Accepted
date: 2027-01-02
---

# 0016 — MOSS-Image as the second image target

- **Status:** Accepted
- **Date:** 2027-01-02
- **Deciders:** loractl maintainers
- **Issue:** [#236](https://github.com/laurigates/loractl/issues/236)

## Context

The diffusion trainer was written for Krea 2. MOSS-Image (`OpenMOSS-Team/MOSS-Image-Base`
and `-SFT`) is an open, ungated 5.1B rectified-flow model that ComfyUI supports,
less than half Krea 2's size. It shares nothing with Krea 2 but the objective:

| | Krea 2 | MOSS-Image |
|---|---|---|
| Denoiser | 12.8B MMDiT, latent 1/8, patch 2 | 5.1B single stream, 42 blocks, latent 1/16, patch 1 |
| Text encoder | Qwen3-VL-4B, 12 hidden states, 512 tokens fixed | Qwen3.5-9B, last hidden state, as many tokens as the caption has |
| VAE | Qwen-Image | FLUX.2 |

## Decision

1. **One trainer, a family per model.** `loractl_core::family` holds what
   differs. `model.variant: moss-image` selects `moss_image.rs`. Base and SFT are
   one variant, because they have one architecture.

2. **q, k and v are separate.** The official checkpoint has three matrices,
   ComfyUI's repack one fused `proj.qkv`. loractl trains on separate ones and
   splits the fused matrix while it loads. The adapter names `proj.q`, `proj.k`
   and `proj.v`, and ComfyUI applies those to both layouts: it maps each to its
   third of the fused rows. A LoRA on the fused matrix would be a different one,
   with a shared `down`, and would not load on the official layout.

3. **The text encoder is streamed.** In f32, which the encode phase always uses,
   the 9B trunk takes 31.7 GB. It is read one decoder layer at a time instead,
   over all captions of a call, so a call costs one pass over the file. Up to 64
   captions share a call. Each call is cached before the next, so a stopped run
   loses at most one.

   The most a call can need is about 8 GB, for 64 captions of the full 4096
   tokens: 4.3 GB of hidden states (16 KB a token), 0.9 GB for the layer, 2.2 GB
   for full attention over one caption (two copies of its `[1, 16, L, L]` scores
   at 1.07 GB each, and a 67 MB mask), and about 0.4 GB for queries, keys, values
   and position tables. 64 captions of 200 tokens have 0.2 GB of hidden states
   and next to no scores; their peak is the 2 GB embedding table, read before the
   first layer. These are calculated, except for the two copies, which
   `tests/moss_cond_residency.rs` measures on a small trunk.

4. **The cache key names both encoders**:
   `moss-h4096-l32-enc32-v1-flux2vae-p2x2-bn-enc32`. Captions are cached without
   padding.

5. **Timesteps default to logit-normal(1.09, 0.95) without a shift.** That is the
   last training stage in MOSS-Image's technical report, and KohakuMossTrainer's
   default. Both also cut off the noisy end and draw 1% of the timesteps
   uniformly; loractl does neither, because `flow` cannot say so. ai-toolkit
   (uniform, shift 5) and DiffSynth-Studio (uniform, weighted loss) do something
   else again, and nobody has published a comparison.

   The default fills in only the `flow` fields that no config layer wrote. A
   written value is kept, also one that equals the general default. Krea 2's
   defaults are unchanged.

6. **The documented targets are the blocks only**, `^layers\.\d+\.proj\.`, 252 of
   263 sites. ai-toolkit and KohakuMossTrainer train those. The other 11, in the
   text refiner, can be named but are left out of the examples.

7. **Unsupported settings are refused before any work**, with the key to change:
   - `output.sample_every`: the FLUX.2 decoder and a sampler for this model do
     not exist here.
   - `model.training_adapter`: there is no such adapter for MOSS-Image, and the
     merge assumes Krea 2's names.
   - `compute.precision: f16`: token values reach about 62,000, and f16 ends at
     65,504.
   - `lora.dropout` with `compute.grad_checkpointing`, as for every model.
   - Another tokenizer than MOSS-Image's own, by SHA-256. transformers' Qwen3.5
     tokenizer has the same ids for the template and splits some scripts
     differently, so nothing else would notice.
   - ComfyUI's int8 files, like every file with integer weights.

8. **The adapter says `moss_image`** in `ss_base_model_version`, the name
   ai-toolkit writes and ComfyUI uses for the model, and `moss_image/lora` in
   `modelspec.architecture`. The ModelSpec has no registered name for it that the
   upstream sources show, so the second is loractl's choice.

## Evidence

All offline, on tiny random models:

- Denoiser, VAE and conditioner each match PyTorch running the upstream code
  (`moss_dit_parity`, `flux2_vae_parity`, `moss_cond_parity`).
- Four AdamW steps on a batch with captions of unequal length give PyTorch's
  losses and weights, with and without checkpointing
  (`src/moss_image/tests.rs`, `reference/moss_image_train_reference.py`).
- The whole run, from images to a file that ComfyUI's own key map accepts in full
  for both layouts, in f32, checkpointed, int8 and int4; a resumed run ends in the
  same weights as an uninterrupted one (`tests/moss_image_trainer.rs`).

## Not measured

Nothing here has run on real weights or on a GPU. In particular:

- **Fit on 24 GB.** Estimated, not measured. In int8 the frozen base takes
  6.7 GB (4.76B block weights at 1.125 bytes, 0.33B others in f32), in int4
  4.3 GB. At 512px and 200 caption tokens, checkpointing keeps 0.6 GB of block
  inputs, a rank 16 adapter on all blocks takes 0.6 GB with its gradients and
  moments, and the replay of one block about 2 GB. That makes some 10 GB, before
  what the allocator holds back. At 1024px one attention map is 1.8 GB and the
  replay holds several, so the estimate is about 20 GB and the fit is open.
- **Step time**, and the time the 9B encoder takes per caption on a CPU.
- **Parity of the real weights.** Opt-in tests exist for all three models
  (`test-moss-dit-real`, `test-flux2-vae-real`, `test-qwen35-real`).
- **Whether a trained adapter changes images** in ComfyUI as it should, which for
  Krea 2 was the acceptance test.
- **The tokenizer download.** Its path logic is tested against a local server.

`gh workflow run gpu.yml -f moss_image=true` runs the fit probe and the parity
tests once the files are on the runner.

## Consequences

- A third family needs a module like `moss_image.rs` and a line in
  `with_family!`; the trainer stays as it is.
- The pre-run fit warning stays Krea 2's, since it quotes a measurement. MOSS-Image
  gets one when there is something to quote.

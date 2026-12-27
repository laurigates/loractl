---
paths:
  - "crates/**/*.rs"
---
# wgpu/Metal Numerics Were Broken on burn 0.21 — Suspect the Backend Before Your Math

**The workspace is on burn 0.22.1; the two truth tables further down are from 0.21.** On
Vulkan, cuda and Metal, 0.22 clears f32 and still breaks f16, so treat #5162 as open for
f16.

`grad_compare` on burn 0.22 (popos, RTX 4090, driver 595.104.02, 2026-12-23), loaded
weights, params-only:

| arm | loss | LoRA B-grads |
|---|---|---|
| ndarray f32 | 0.802559 | ground truth |
| wgpu-Vulkan f32 | 0.802559 | ratio 1.000, all 14 sites |
| cuda f32 | 0.802561 | ratio 0.999–1.001, all 14 sites |
| wgpu-Vulkan f16 | 0.801758 | **all NaN** |
| cuda f16 | 0.801758 | **all NaN** (on 0.21: a wrong loss and exact zeros) |

The same comparison on an M4 Pro (48 GB, macOS 26.7.5, 2026-12-27, `fc11a06`). The first
two GPU rows are from the `wgpu` build, the last two from the `metal` build:

| arm | loss | LoRA B-grads |
|---|---|---|
| ndarray f32 | 0.802559 | ground truth |
| wgpu f32 | 0.802559 | ratio 1.000, all 14 sites |
| wgpu f16 | 0.801758 | **all NaN** |
| metal f32 | 0.802559 | ratio 1.000, all 14 sites |
| metal bf16 | 0.804688 | finite, ratio 0.939–1.009 |

`metal_bisect` there agrees: 92 of 92 tensors load exactly, and f32 has no NaN gradient in
any mode, `no-load` included (28 of 28 on 0.21). f16 gradients are NaN in `no-load` and
`workaround`, and also in `stages` for `after_txtfusion`, `after_txtmlp` and `output`,
which was finite on 0.21. `just test-wgpu` passes 4 of 4, `wgpu_f16_checkpointing_smoke`
included. That smoke never builds the MMDiT graph, so its pass does not clear f16.

The synthetic smokes of `just test-wgpu` ran on both versions on the RTX 4090, on the
same day:

| smoke | burn 0.21 (`b43ace6`) | burn 0.22 (`c89ffdf`) |
|---|---|---|
| `wgpu_training_smoke` (f32) | NaN adapter, save refused | pass |
| `wgpu_f16_checkpointing_smoke` | NaN adapter, save refused | **NaN adapter, save refused** |

`just test-cuda` passes on 0.22 there. Mesa's software Vulkan driver (lavapipe) gives the
same three `grad_compare` rows for ndarray and wgpu.

`DiffusionTrainer` agrees on the same driver. Twenty f32 steps on tiny-krea2 end
1.7e-4 (relative) from the CPU loss, with the same loss bits with and without block
checkpointing; at f16 it skips updates over non-finite gradients from step 1. There
is no 0.21 run on lavapipe to compare with.

On this Apple-Silicon host, burn 0.21's wgpu (Metal) backend produced **silent
numeric corruption** in exactly the configuration LoRA training uses: a
`.no_grad()` model with a few tracked adapter params. Filed upstream with a
deterministic repro as [tracel-ai/burn#5162]; the third burn rule in this
directory, and the one with a hard behavioral consequence:

> **On ANY wgpu numeric anomaly (NaN loss, zero/absurd grads, drifting
> outputs), run `examples/metal_bisect.rs` and `examples/grad_compare.rs`
> FIRST — before touching loractl-side math.** A full night was spent fixing
> real (but secondary) f16 range issues in loractl while the primary defect
> was the backend all along.

## The truth table (loaded weights, deterministic, verified 2026-07-15)

| arm | forward loss | LoRA B-grads |
|---|---|---|
| ndarray f32 | 0.802559 | ground truth |
| wgpu f32, params-only | **NaN — the forward itself** | — |
| wgpu f32 + input tracked | 0.802559 (bit-identical to CPU) | ratio 1.000, all sites |
| wgpu f16, params-only | 0.8018 (≈ correct) | **all NaN** |
| wgpu f16 + input tracked | **0.7771 (wrong)** | **exactly 0.0** |

The f16 zeros are loss-scale invariant (S=64 vs S=16384) → dropped values,
**not** f16 range overflow. The exactly-zero-B signature is what the real 12B
probes showed. Tracking one extra tensor flipping f32 between NaN and
bit-exact means the defect is lazy-execution/kernel-boundary dependent.

## Cross-platform truth table (2026-07-16, popos RTX 4090, driver 580.126.18)

First-ever cuda execution plus the same ladder on wgpu-Vulkan (loractl PR #94,
cuda arms added to `grad_compare` + `tests/cuda_smoke.rs`):

| arm (loaded weights, params-only unless noted) | result |
|---|---|
| **cuda f32** | **CLEAN** — loss matches CPU to 1e-6 (0.802561 vs 0.802559), B-grad ratio 1.00 at every site; smoke + CLI train green |
| cuda f16 | wrong forward (**0.7771 — the same value as Metal's broken f16-tracked row**) + exact-zero/denormal B-grads |
| wgpu-Vulkan f32 | forward loss **NaN**; grad readbacks impossible values (a negative "abs max", −3.998) |
| wgpu-Vulkan f16 | forward ≈ correct (0.8018); grad readbacks the same −3.998 garbage |
| wgpu-Vulkan f32 + input tracked (`workaround`) | MATCHES CPU (ratio 1.000 every site) — same healing as Metal |
| wgpu-Vulkan f16 + input tracked | exactly 0.0 grads — same as Metal |
| wgpu-Vulkan `no-load` (random init) | clean, 0 NaN grads — **differs from Metal**, which breaks fixture-free |
| wgpu-Vulkan `verify-load` / `stages` | clean (92/92 tensors exact; all stages finite) |

Consequences:

- The params-only pruned-backward corruption is **not Metal-specific** — it
  reproduces on Vulkan with different surface signatures but identical
  discriminators (load clean, input-backward clean, params-only broken,
  input-tracking heals f32). The f16 exact-zero-grads defect reproduces on
  **cuda** too, so it lives in burn/cubecl's f16 autodiff path, not in any
  one GPU compiler.
- **cuda f32 is the first fully-clean GPU configuration** for loractl: the
  synthetic path runs end-to-end (`just test-cuda`; CLI `--backend cuda`).
  A real ~12B run on the 24 GB box needs frozen-base quantization — f32
  weights (~49 GB) don't fit. int4 (Q4S) landed via #119, but int4 alone
  never fit the monolithic step at **any** target set: a single trained site
  peaked (~24 GB) and failed identically to all 196, because retention is
  topology-driven, not trained-site-count-driven
  ([ADR-0005](../../docs/adrs/0005-int4-training-vram-bound.md) Addendum 1,
  item 1 — the "fewer trained sites" lever is **withdrawn**; `lora.targets`
  is a scope/quality choice only). The measured route is int4 + **block-level
  gradient checkpointing** (#134, PR #135): **19.4 GB** peak, zero-panic,
  3/3 steps, 196/196 sites at 512px int4 (ADR-0005 Addendum 3). Re-probe
  with `just step-probe` after changing resolution — under block
  checkpointing the peak is one block interior, so resolution is a live
  variable again.
  (f16-on-cuda stays blocked on the f16 defect above.)

## Discriminators already established (don't re-derive)

- **Load path is clean**: 92/92 tensors byte-identical after a wgpu
  `SafetensorsStore` load (`metal_bisect verify-load`).
- **Base-model backward is clean on 0.21** (not for f16 on Metal with 0.22): per-stage backward to the inputs is
  finite everywhere (`stages`). Only the params-only pruned backward breaks.
- **Process-warm healing, same dtype only**: a prior full backward in the
  same process makes a later params-only run come back clean (random init).
- **Not autotune** (`CUBECL_AUTOTUNE_LEVEL` no effect), **not fusion**
  (burn-fusion is not in loractl's dependency graph — plain `CubeBackend`).
- **Not distillable to plain burn**: six standalone attempts (generic
  transformer block, expand-GQA, pad-row masks, broadcast-matmul micro)
  all pass — the trigger needs the MMDiT graph.
- **bf16 on Metal has run one real step.** burn 0.21's candle backend trained
  correctly in bf16 (one 12B 512px step, 35.6 GB peak, with two candle patches:
  huggingface/candle#4134 and #3851). burn 0.22 has no candle backend. Its
  replacement here is `compute.backend: metal`, burn's native Metal shaders, which
  has bf16; its gradients are in the 0.22 table above. One Krea-2-Raw step at 512px
  (batch 1, rank 16 on 196 sites, `grad_checkpointing: true`; M4 Pro 48 GB, `fc11a06`,
  2026-12-27) peaked at 35.8 GB with no device warning or swap growth. The loss
  (0.003418) and all saved tensors were finite and every B weight moved. That loss has
  no reference run, and nothing longer than one step has been tried.
- f32 weights (~49 GB) do not fit the 48 GB Mac, so wgpu f32 is no real-model route
  there. The pure-Rust real run closed on the Linux RTX 4090 instead (#25,
  2026-07-23): cuda f32 + `quant: int4` + `grad_checkpointing: true` (ADR-0005
  Addendum 3).

## The validation ladder (in order, after any burn/cubecl version bump)

1. `cargo run --release -p loractl-core --features wgpu --example metal_bisect -- no-load`
   (fixture-free; expect 0 NaN grads when fixed)
2. `metal_bisect -- verify-load / stages / adapters / workaround <bundle>`
   (mode semantics + observed baselines: the example's doc header)
3. `cargo run --release -p loractl-core --features wgpu --example grad_compare -- <bundle>`
   (value-level comparison of every backend in the build). On a Mac run it a
   second time with `--features metal` for the metal f32 and bf16 arms. That does
   not replace the first run: with `metal` compiled in, cubecl also gives the
   `wgpu` arms the MSL compiler, so they say nothing about the WGSL build
   burn#5162 was measured on (read from cubecl-wgpu 0.11.4; on 2026-12-27 both builds
   gave the same `wgpu` rows)
4. `just test-wgpu`, then a 2-step real-model probe, then the #25 real run.

## Watch / status

- Upstream: [tracel-ai/burn#5162] (the bug), [tracel-ai/cubecl#1375]
  (open Metal if/else miscompilation, same cubecl 0.10.0 — possibly related).
  The 2026-07-16 cross-platform table above (Vulkan repro + cuda-f16 repro +
  cuda-f32 clean) belongs on #5162 — it moves the bug from "Metal compiler"
  to "cubecl/burn autodiff path".
- burn 0.22 reworked graph capture, fusion and memory in exactly this
  neighborhood. The ladder has been run on it, with one real-model step on Metal
  instead of two.

[tracel-ai/burn#5162]: https://github.com/tracel-ai/burn/issues/5162
[tracel-ai/cubecl#1375]: https://github.com/tracel-ai/cubecl/issues/1375

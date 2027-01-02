---
summary: The two pieces of code structure the 24 GB training route depends on.
anchors:
  - claim: >
      `checkpointed_step` is a two-phase step, not a custom autodiff op: a capture
      forward runs the trunk graph-free on the plain device storing only each block's
      input, then the backward replays each block on its own standalone graph. No
      backward runs inside another: that deadlocked on burn 0.21, and burn 0.22 allows
      it. It also requires `lora.dropout == 0`, since the capture forward runs without
      autodiff.
    at:
      - crates/loractl-core/src/block_ckpt.rs > checkpointed_step
    hash: 2:dcc28e3b8d9b
    id: c_18c63b4af2b909e00003
    verified_at: 2027-01-02T07:24:45Z
    verified_commit: 26af2aae9b8047d800497a0a6a4d452e02740ada
  - claim: >
      Every denoiser checkpoint load must skip enum variant names (the last argument of
      `ModuleSnapshot::apply`, or `skip_enum_variants(true)` on a store), because the
      `BaseLinear` Plain/Quant module enum injects its active variant name as a path
      segment; without it the checkpoint's `blocks.0.attn.wq.weight` never matches
      `...wq.Plain.weight`, the parameters report as missing and the tensors as unused.
      `apply_tensors` is the canonical site.
    at:
      - crates/loractl-core/src/diffusion_trainer.rs > apply_tensors
    hash: 2:48b194cde700
    id: c_18c63b4af45c1f080005
    verified_at: 2027-01-02T07:59:02Z
    verified_commit: 493d9cc796eb289f2c239ba09608c60489e3f0e9
refs: []
---

# The 24 GB training route

int4 base + block-level gradient checkpointing is the measured route onto a 24 GB card.
The monolithic step's demand was ~67.9 GiB pinned per forward; block checkpointing brings
the measured peak to ~19.4 GB. Those numbers, and the levers that turned out to be dead
ends, live in ADR-0005 — not here, because they are measurements and this gate does not
guard measurements.

What this hub guards is the two pieces of **code structure** that route depends on.
Each one compiles, runs, and produces plausible output when broken.

| If this regresses | You observe |
|---|---|
| The step goes back to one graph | Correct losses, and the peak grows from one block interior to 28 |
| A load path drops `skip_enum_variants` | Base silently at random init; "Unused Tensors" |

A green compile catches neither, which is why they are anchored here and not left to
review.

The quantized matmul has the same property (correct gradients, ~49 GB retained if its
custom op goes) and is measured by `tests/quant_retention.rs`.

**Boundary.** This hub guards the structure, not the measurements. A change elsewhere can
falsify the VRAM numbers in ADR-0005 while every anchor here stays green.

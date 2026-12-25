---
id: ADR-0005
status: Accepted
date: 2026-07-18
---

# 0005 — int4 real-model training is VRAM-bound, not a cubecl reclaim bug; offloading is burn/loractl's job

- **Status:** Accepted
- **Date:** 2026-07-18
- **Milestones:** M15 ([#119](https://github.com/laurigates/loractl/issues/119) int4 real run; [#96](https://github.com/laurigates/loractl/issues/96) memory)
- **Deciders:** loractl maintainers
- **Supersedes framing in:** laurigates/cubecl#2, and the working assumption in
  [#96](https://github.com/laurigates/loractl/issues/96) that the blocker is a
  cubecl pool reclaim race (upstream tracel-ai/cubecl#1401 / #1384).

## Context

The int4 (Q4S) real-model training step for Krea-2-Raw (ADR-0004) panicked on
the RTX 4090 with `couldn't find resource for that handle: Memory page N
doesn't exist` at `cubecl-cuda/src/compute/server.rs:{124,701}`. This was
attributed — in laurigates/cubecl#2, in #96, and upstream in
tracel-ai/cubecl#1401/#1384 — to a **CUDA pool reclaim race**: `cleanup` under
pool pressure tombstoning a page whose kernel binding was still pending. Two
fixes were attempted against that theory on the `laurigates/cubecl` fork
(branch `fix/stable-page-indices-v0.10`) and **neither unblocked the run**.

This ADR records what the failure actually is, established by instrumented
on-hardware measurement, so the effort is not spent again chasing the wrong
layer.

## Investigation (on-hardware, RTX 4090, CUDA 13.0)

Pool + storage instrumentation of the fork under the real int4 step, plus
`cuMemGetInfo` at the exact allocation-failure point and per-process VRAM
attribution:

1. **It is genuine VRAM exhaustion.** At the first `malloc` failure the driver
   reports **~0.58 GB free of 25.2 GB** — the card is ~98% full. Both
   `malloc_async` and `malloc_sync` fail with real `CUDA_ERROR_OUT_OF_MEMORY`.
   Not fragmentation (free is truly near-zero), not a reclaim race.
2. **There is no reclaim race.** Zero exclusive-pool tombstone events fired.
   The "Memory page 0" in the panic is the **uninitialized-handle default**
   (`MemoryLocation::uninit() = {pool:0, page:0}`): a failed allocation leaves
   its handle unbound, and every downstream lookup of an unbound handle reports
   "page 0 doesn't exist." The count of distinct missing handles equalled the
   count of allocation failures exactly (1264 = 1264). The 6368 "page 0" errors
   are **OOM fallout**, not the cause.
3. **The command queue cannot pile up.** cubecl's device command channel is
   bounded (`CHANNEL_MAX_TASK = 32`, double-buffered ≤ 64) with built-in
   client backpressure. A "queued transients pile up" mechanism is structurally
   impossible there; the memory pressure is genuinely-live tensors held above
   cubecl (the burn autodiff graph), not a queue artifact.
4. **A stream sync before reclaim does nothing.** Draining GPU work does not
   drop the host-side references keeping the memory live — byte-identical
   failure with and without it.
5. **Peak attribution.** loractl alone climbs to **~23.4 GB**; the only other
   GPU consumer is an idle ComfyUI at a constant **386 MiB**. The working set
   is a slow activation ramp then a **~+7 GB spike** at the backward pass. Total
   working set ≈ 25.5 GB, ~1.5–2 GB over the 24 GB card.
   *(The third sentence's **both** figures — the ≈ 25.5 GB total and the
   "~1.5–2 GB over" gap — are withdrawn by Addendum 2 §Corrections item 3,
   which retires that framing wholesale. Like fact 6 below, they were read off
   a saturated card, so they measured what fit rather than what was needed; the
   ledger puts true unconstrained demand at ~2.5–3× the card. What stands is
   the device-side observation in the first two sentences: the ~23.4 GB
   loractl peak, the 386 MiB ComfyUI tenant, and the ramp-then-spike shape.)*
6. **The pressure is resolution-INDEPENDENT (measured, not assumed).**
   *(Withdrawn as stated — see Addendum 2 §Corrections item 1: both arms rode
   the 24 GB ceiling, so these identical peaks measured the card, not the
   demand.)* Re-running
   at 384px (from 512px) produced a **byte-identical peak** (~23.67 GB in_use)
   and the same OOM. The dominant pool holds **~10.9 GB in 328 weight-tile-sized
   buffers (~33 MB each)** plus a second pool of ~3.5 GB in 161 buffers — these
   are **dequantized-weight / gradient** allocations that scale with the number
   of *trained sites*, not image size. Image activations are a minor fraction.
   **Lowering resolution does not help** — the earlier assumption that the +7 GB
   spike was resolution-driven attention activations is falsified.

## Decision

1. **The int4-real-run blocker is reclassified as VRAM capacity, not a cubecl
   reclaim/queue defect.** No cubecl-side allocator change can fix it —
   verified: cubecl has no offload/spill/unified-memory mechanism; it hands out
   GPU buffers and OOMs when the card is full.
2. **Offloading is out of cubecl's scope by design.** The layering:
   - **cubecl** — buffer *mechanism* only (GPU + CPU-pinned pools; the pinned
     pool is a transfer-staging buffer, not a GPU spill target). No policy.
   - **burn** — owns the autodiff tape, activations, and checkpoint strategy;
     activation offload/recompute lives here.
   - **loractl** — owns the model, training loop, and config; base-weight
     streaming and resolution/batch/target choices live here.
3. **The unblock is a loractl/burn memory-reduction on the resolution-INDEPENDENT
   weight/gradient/dequant footprint** (lowering resolution is measured NOT to
   help — see Investigation #6). *(Largely withdrawn: Addendum 1 item 1 retires
   the "fewer trained sites" lever, and Addendum 2 §Corrections item 1 retires
   the weight/dequant framing — the footprint is **activations** — and the
   resolution-independence **as a literal claim** (demand does scale with
   sequence length), while sustaining the practical conclusion that lowering
   resolution was still no rescue in this monolithic regime, since even 384px
   demanded >2× the card. The unblock was block-level gradient checkpointing;
   see Addendum 3.)* Effective levers, weight-side: ~~**fewer trained
   sites** (fewer LoRA targets → less optimizer state and fewer simultaneous
   dequant/gradient buffers)~~ *(**WITHDRAWN** by Addendum 1 item 1: a single
   trained site peaks like all 196, because retention is topology-driven, so
   `lora.targets` is a scope/quality choice, not a memory lever)*,
   **base-weight streaming**, and **reducing simultaneous
   dequantized-weight retention in the backward pass** (a
   burn-autodiff memory concern — `QuantMatmulT` already dequantizes transiently,
   but ~10.9 GB of weight-tile buffers are co-resident at peak). Ineffective:
   lower resolution, LoRA rank (params are a small fraction).
4. **The one cubecl change worth keeping** is defensive only:
   `laurigates/cubecl` PR #3 makes the four `NotFound` panic sites recover as
   stream errors instead of aborting the device thread (the same direction as
   the already-merged PR #1 / upstream #1384). It is hardening, **not** a fix
   for this OOM, and is documented as such.

## Consequences

- **Rejected:** any further cubecl-side reclaim/queue engineering for this
  blocker — GPU-cursor-aware cleanup (the maintainer's #1401 direction),
  sync-before-reclaim (attempt below), command-queue drain/backpressure. All
  target a race that does not occur here.
- **The sync-before-reclaim attempt** (a `ComputeStorage::sync()` primitive +
  a stream sync before the OOM reclaim) is closed and its fork branch deleted.
  This ADR is its record: it had zero measured effect because the memory is
  genuinely live above cubecl, not GPU-work-in-flight.
- ~~**Open follow-up (loractl):**~~ **CLOSED by Addendum 3 — not pending work.**
  Every direction below was retired before the fit was found: "fewer LoRA
  targets" by Addendum 1 item 1, the weight/gradient framing by Addendum 2
  (the footprint is **activations**), and "reducing simultaneous dequant
  retention" by #128/#130, which landed measured peak-neutral. The actual
  unblock was block-level gradient checkpointing (#134, PR #135) — not the
  trackers named here. Original text: *reduce the resolution-independent
  weight/gradient footprint so int4/real fits 24 GB — start with fewer LoRA
  targets (measure the co-resident dequant/gradient buffers per site), then
  base-weight streaming or reducing simultaneous dequant retention in
  backward. A 384px probe confirmed resolution is not a lever. Tracked under
  #119 / #96.*
- **Upstream note:** tracel-ai/cubecl#1401's "reclaim race" framing does not
  explain this particular failure; PR #3's graceful-abort is the only
  upstreamable slice.

## Addendum 1 (2026-07-18, same day — the prescribed measurement ran)

The `step_probe` sweep this ADR's follow-up called for (landed in #126) ran on
the RTX 4090 the same day: 5 LoRA target sets (1 / 56 / 84 / 112 / 196 of 196
injectable sites) × {no reclaim, post-load reclaim}, uncontended card, int4,
512px, 3 steps. Full table: the 2026-07-18 sweep comment on
[#96](https://github.com/laurigates/loractl/issues/96). Two of this ADR's
directions are **falsified by the measurement**, one is narrowed:

1. **"Fewer trained sites" is NOT a memory lever.** A single trained site
   peaks (~24 GB) and fails identically to all 196. The co-resident
   dequant/gradient transients arise at **every** quantized site because the
   activations are tracked through the whole autodiff graph regardless of
   which sites carry adapters — trained-site count changes optimizer state
   only, a rounding error here. (Decision 3's "fewer trained sites" lever is
   withdrawn; the attention-only config default in #126 stands as a
   scope/quality choice only.)
2. **Post-load pool reclaim is safe but NOT sufficient.** The explicit
   `sync → memory_cleanup → sync` bracket works on stock cubecl 0.10 at
   quiescence (validated twice: 15,113 MiB → 10,345 MiB, i.e. 14.8 → 10.1 GiB;
   the "15.1 → 10.3 GB" originally reported here was MiB/1000, not GB —
   15113/1000 and 10345/1000, so the artifact is self-evident from the raw
   MiB) but the step's ~14–15 GB
   transient working set refills the card regardless: reclaimed base
   ~10.3 GB + step state ≈ 24.7 GB vs ~23.6 GB usable. *(That sum is
   left in the basis it was derived in — the same MiB/1000 artifact
   corrected just above. On the corrected basis the resident base is
   10.1 GiB, so the arithmetic does not carry over unchanged; it is
   kept as-reported rather than silently re-footed.)* PR #125 closed on
   this data (branch kept — it composes with the retention fix below).
   *(The "~14–15 GB transient" magnitude is withdrawn by Addendum 2
   §Corrections item 3 — it was read off a saturated card, so it measured
   what fit, not what was needed. The ledger's 67.9 GiB is not this quantity
   restated: both are step demand above the same resident base (quoted here
   in the as-reported basis noted above), but this one was device-observed
   under saturation while that one is host-side
   logical demand, which no saturated card can show. Both point the same way
   — the real figure is larger — so the conclusion is **sustained**: reclaim
   is safe but insufficient.)*
3. **The binding constraint is the backward dequant-transient working set,
   and the gap is only ~1–2 GB.** *(Withdrawn by Addendum 2 §Corrections:
   item 3 retires the "~1–2 GB gap" framing — it was derived from watching a
   saturated card — and item 2 explains why the chunked dequant this
   prescribes could not help: the recurring alloc sizes are pool page-ladder
   artifacts with no tensor behind them. #128/#130 landed measured
   peak-neutral.)* The recurring failed allocations are
   1,576,693,760 B (identity unresolved — it matches no single weight's
   dequant size; the largest weight dequant is `tproj.fc` at ≈ 864 MiB) and
   37,748,736 B (trunk tiles).
   The route is now **chunked dequant in `QuantMatmulT`** at the
   packed-int/byte level (burn 0.21's `q_slice` is `unimplemented!()` on
   cuda — no QFloat `Tensor::slice`), largest transient first; base-weight
   streaming remains the fallback. Tracked as
   [#128](https://github.com/laurigates/loractl/issues/128).

Two operational findings from the same sweep, recorded here because they
change how future measurements must be read:

- **A run that "survives" at the pool ceiling is not a working run.** The
  3/3-step runs rode 13k–92k OOM panics and died before export; one produced
  a *finite but garbage* loss (4.9e8) with no preceding panic — **silent
  forward corruption at the ceiling**. The fit gate is a run with **zero**
  panics, not a survived storm.
- Device-global VRAM telemetry is meaningless on the shared box without a
  contention guard — an idle ComfyUI can hold ~18 GB of cached models and
  re-grab the card mid-run.

## Addendum 2 (2026-07-19 — retention-ledger attribution; #132, PR #133)

The per-op attribution the addendum above called for ran on the RTX 4090:
three instrumented arms (Balanced@512px / NoCheckpointing@512px /
Balanced@384px, int4, `blocks\.` targets) through a burn-autodiff fork ledger
that records every checkpoint retention decision host-side —
measured **logical demand**, valid even while the card storms (logs:
`loractl-training/ledger-*.{tsv.gz,report.txt,stdout.log}`). Three
corrections to the record, then the attribution and the verdict.

### Corrections

1. **Fact 6 of the Investigation ("resolution-INDEPENDENT") is withdrawn as
   stated, and Addendum 1's step framing shrinks-with-resolution.** Two
   compounding measurement artifacts: `mmdit.rs` pads the trunk sequence to a
   multiple of 256, and aspect bucketing changes token counts — the "512px"
   probe actually trains at seq **1536**, the "384px" probe at seq **1280**
   (not 832). Both prior arms rode the 24 GB ceiling, so their "byte-identical
   peaks" measured the card, not the demand. Ledger-measured demand DOES scale
   with sequence (67.9 → 51.7 GiB), but resolution remains a **non-lever**:
   even 384px demand is >2x the card.
2. **The recurring failed-allocation sizes are pool page-ladder artifacts, not
   tensors.** cubecl-runtime `memory_manage.rs` builds its SlicedPages pools
   by repeatedly dividing `max_page_size` by 4 (with alignment rounding):
   1,576,693,760 / 394,173,440 / 98,543,616 B are page sizes in that ladder.
   A failed-alloc size carries no tensor identity — which is why #130's
   complete weight chunking could not remove the "1.58 GB alloc": nothing
   tensor-shaped was ever behind it.
3. **The "~14-15 GB step transient / ~1-2 GB fit gap" framing is withdrawn.**
   It was derived from watching a saturated card. The true unconstrained
   step demand (below) is ~2.5-3x the card; no marginal lever closes that.

### The measured attribution (per step, seq 1536 unless noted)

| arm | pinned during forward | retained into backward | dropped unused at build | backward live peak |
|---|---|---|---|---|
| Balanced@512 | **67.9 GiB** | 32.8 GiB | **19.5 GiB** | 32.9 GiB |
| NoCheckpointing@512 | 60.8 GiB | 60.8 GiB (all) | 0 | 60.8 GiB |
| Balanced@384 (seq 1280) | 51.7 GiB | — (died at NaN loss) | — | — |

Composition of the Balanced 67.9 GiB (top classes): the **attention-score
trio** — raw `q·kT` scores, the mask add, and softmax's max-subtract, each
`[1, 48, 1536, 1536]` f32 = 432 MiB x 28 blocks x 3 = **35.4 GiB**; SwiGLU
gate/up outputs, each `[1536, 16384]` f32 = 96 MiB, across 28 blocks x {gate,
up} = 56 sites, retained as both the QuantMatmulT output and the adapter-path
copy = **10.5 GiB** for the class; quant-site outputs ~9.6 GiB; misc
elementwise `[1536, 6144]` classes ~8 GiB. Mechanism (code-verified in burn-autodiff 0.21): `BalancedCheckpointing`
eagerly clones any compute-bound tensor's primitive at forward
checkpoint-registration, and flips ops with **untracked parents** (masks, RoPE
tables, modulation, every `.no_grad()` base param) to compute-bound
(1,561 flip events/step measured) — cascading eager pins across the whole
tracked graph. This is also the real reason **trained-site count was a
non-lever**: one adapter early in the graph makes the entire downstream trunk
tracked; retention is topology-driven.

Also settled: **`grad_checkpointing: false` is not a lever** (60.8 vs
67.9 GiB, and it retains MORE into backward); and the storm-mode "completed"
steps are confirmed garbage — the NoCheckpointing arm printed a **negative
MSE loss**, which is impossible for a mean of squares (fact 6's zero-panic
gate stands).

### Verdict

The route is **manual per-block gradient checkpointing** (#134): wrap
`SingleStreamBlock::forward` in a custom autodiff op that stores only the
block inputs (~36 MiB each; ~1 GiB for 28 blocks) and recomputes the block
interior during backward — QuantMatmulT already re-dequantizes transiently,
so recompute adds one forward per block, not weight traffic. Every dominant
class above (scores trio, SwiGLU, site outputs) becomes a within-block
transient. Post-fix demand estimate: ~10.1 GiB quantized base + ~1 GiB block
pins + ~2-3 GiB single-block recompute transient + optimizer state ≈
**16-18 GB — fits the 24 GB card with real margin**. Chunked attention inside
the recomputed block is the follow-on if the transient needs shrinking.

**Executed — see Addendum 3.** The estimate held (measured **19.4 GB**), but
the prescribed *mechanism* did not survive contact: a custom autodiff op
cannot recompute a block on burn 0.21.

## Addendum 3 (2026-07-25 — the fix landed and the fit is MEASURED; #134, PR #135)

*Records events of 2026-07-19 (fix merged, fit probed) through 2026-07-24
(the upstream deadlock fix merged).*

Addendum 2's verdict is executed. Its arithmetic held; its prescribed
mechanism did not.

### The custom-op design is impossible on burn 0.21

"Wrap `SingleStreamBlock::forward` in a custom autodiff op that ... recomputes
the block interior during backward" cannot be built here: a `Tensor::backward()`
call *inside* a `Backward::backward` impl **deadlocks unconditionally**. The
outer backward holds its graph's `state` mutex across the entire step execution
(`burn-autodiff/src/runtime/graph.rs`), and every `backward()` ends with
`cleanup_orphaned_entries()`, which blocking-locks **every** registered graph's
mutex — including the outer one the same thread already holds; `parking_lot`
mutexes are non-reentrant. Established by source read **and an executed
watchdog probe** (now `crates/loractl-core/tests/nested_backward.rs`),
then filed upstream as [burn#5193]; the two-line `try_lock` fix
[burn#5194] was merged upstream **2026-07-24**, so the op-shaped design
becomes available at burn 0.22 ([#79](https://github.com/laurigates/loractl/issues/79)) —
not before.

### What shipped instead: a two-phase step

`src/block_ckpt.rs::checkpointed_step` restructures the step so no backward
ever runs inside another:

1. **Capture** — pre-trunk stages and the trunk run on the **plain inner
   backend** (`Mmdit::forward_capture`): no autodiff graph exists, nothing is
   pinned, and only each block's input residual stream is recorded
   (`blocks.len()` × `[b, l, features]`).
2. **Head graph** — head + flow-matching loss on a small standalone
   `Autodiff` graph, yielding the trunk cotangent (the loss scale folds in
   here, once).
3. **Reverse sweep** — blocks replay last→first, each on its **own fresh**
   `Autodiff` graph, seeded by the incoming cotangent via the exact VJP
   identity `(out ⊙ g).sum().backward()` (0.21 has no seeded-backward API;
   `1.0 · g == g` is bit-exact). Each graph drops before the next lift, so the
   peak is ONE block interior instead of 28.

Every dominant class in Addendum 2's table (scores trio, SwiGLU, quant-site
outputs) becomes a within-block recompute transient, exactly as predicted —
the restructuring just happens at the step level rather than the op level.

### The measured fit (RTX 4090, 24 GB)

| | monolithic (Addendum 2) | block-checkpointed |
|---|---|---|
| figure | **67.9 GiB** logical demand pinned per forward | **19.4 GB** peak device memory |
| outcome at 512px int4 | OOM storm, garbage loss | **zero-panic**, 3/3 steps, 196/196 sites |

**The two columns are different quantities and are not subtractable.** The
67.9 GiB is host-side *logical demand* from the retention ledger — what the
step would need if nothing failed, measurable only because the ledger records
retention decisions rather than allocations. The 19.4 GB is *actual peak
device memory*, `nvidia-smi`-sampled by `just step-probe`. The pairing shows
a step that could not fit now fits; it does not express a ~48 GiB "saving".

~4 GB of headroom on the card, so Addendum 2's 16–18 GB projection landed
~1.4 GB under the measured peak. The gate was the one this ADR insists on —
**zero panics**, not a survived storm.

**Provenance and units — read before comparing your own run.** The 19.4 GB
figure is as reported on [#134] from the on-box run (2026-07-19); the probe's
raw summary line was not captured into the repo, so two things are *not*
pinned here and a re-run should fix that by pasting the literal
`STEP_PROBE_SUMMARY … baseline_mib=… peak_mib=…` line into this addendum:

- **Unit basis (GB vs GiB) is unresolved** — `step_probe.rs` reports MiB, and
  the reported figure was rounded to "19.4 GB"; at this magnitude the GB/GiB
  distinction is ~7%, which is the same order as the gap to the projection.
  Addendum 2's "16–18 GB" carries the same ambiguity, so the comparison
  between them is at least self-consistent.
- **Total vs above-baseline**: `step_probe` prints both. The reported ~4 GB
  headroom against a 24 GB card implies the *total* reading, but that is an
  inference from the arithmetic, not a stated basis.

Neither ambiguity threatens the verdict — the discriminator was always
zero-panic vs OOM, not a specific byte count — but the number is quoted
downstream (README, roadmap, example configs, and since #179 in code —
`crates/loractl-core/src/envelope.rs` carries it as `MEASURED_PEAK_GB` /
`MEASURED_HEADROOM_GB` and prints it in the pre-flight advisory), so its basis
should be pinned on the next probe run. *(2026-12-22: `MEASURED_HEADROOM_GB` is
gone; only the removed dataset-residency half of the advisory used it.)*

Numerics: `tests/block_ckpt.rs` pins the checkpointed loss and **every**
per-`ParamId` adapter gradient bit-identical to the monolithic path on the
tiny-krea2 fixture, plain and Q8S arms, with completeness teeth (2× per delta,
all non-zero) plus a cuda `#[ignore]` twin — green on-box.

**The real run followed and closed M14** ([#25], PR #150, 2026-07-23): a
300-step "sks dog" DreamBooth LoRA on Krea-2-Raw at 512px through
`DiffusionTrainer` — `config/examples/krea2-dog.yaml`, cuda f32 + `quant:
int4` + `grad_checkpointing: true`, i.e. this exact route — whose kohya export
visibly conditions Krea-2-Turbo generation in ComfyUI.

### What this leaves open

- **`lora.dropout > 0` is refused** by a loud `bail!`: the graph-free capture
  forward never draws masks (burn's `Dropout` is identity off-autodiff), so a
  replay would draw *different* ones. Supporting it means recording masks
  during capture.
- **Throughput is unmeasured.** The fit is measured; the cost of one extra
  trunk forward per step is not — loractl has no benchmark harness
  ([#110](https://github.com/laurigates/loractl/issues/110)).
  *(Refined by [ADR-0008](0008-host-offload-mechanism-and-scope.md) Decision 3,
  then by [ADR-0010](0010-rtx4090-throughput-lever-triage.md) §Context: #110's
  reusable core landed as `crates/loractl-bench` and its driver followed in
  PR #161 (merged 2026-07-27) — `crates/loractl-core/src/bench.rs` is the
  burn-side adapter, `just bench` exists, and the `RESULT` schema reports
  `vram_mib=`/`vram_peak_mib=`. But it has only ever run the offline two-block
  toy at 32px, whose numbers the justfile itself calls meaningless, so the
  conclusion is unchanged: no step on the real model has been timed on real
  hardware.)*
- **Chunked attention inside the recomputed block** stays the reserved
  follow-on, now unneeded at 19.4 GB but relevant if sequence length grows
  (demand scales with seq; the trunk pads to multiples of 256).
- **Two workarounds are deletable at burn 0.22** (#79): the two-phase
  structure could become a native custom op now that [burn#5194] is merged,
  and `track_adapters` — which re-marks `require_grad` that 0.21's
  `Param::clone` silently drops on initialized params — is unnecessary once
  burn#5045's `Param` rewrite is released. Both are recorded in
  `.claude/rules/burn-nested-backward-and-param-clone.md`.
- int4's ~7% worst-case dequant error vs adapter quality remains a separate
  question from fit, unchanged by this addendum. *(Now tracked as
  [#159](https://github.com/laurigates/loractl/issues/159).)*

## Addendum 4 (2026-12-22 — how a device failure reaches the run; #181)

A device task that panics is caught and logged by cubecl 0.10
(`WARN Task failed`), and the run continues on whatever is in the buffer. #181
asked for a way to end the run instead, either a fallible sync or a panic hook in
the front-ends.

**What burn 0.21 already offers.** `Backend::sync` and `Tensor::try_into_scalar`
return the errors cubecl recorded, and the trainer's readbacks used
`into_scalar`, which turns such an error into a panic of its own. The loss and
gradient readbacks on the diffusion path now use `try_into_scalar` and end
the run with the device's reason, the reading and the step. This adds no
readback: `just bench` depends on the one per step.

**What it does not cover.** A panic unwinds past the point where cubecl 0.10
records an error (`cubecl-cuda-0.10.0/src/compute/server.rs`), so after a failed
allocation both `sync` and the read return `Ok`. The non-finite and negative-loss
checks remain the only in-run signal, and the gate stays a zero-panic
`just step-probe`.

**No front-end panic hook.** *(Superseded by Addendum 5: the hook is in core.)*
Decided against, for these reasons:

- A hook cannot stop a run. `Trainer::train` takes an event sink and gives the
  front-end no way to abort, so the flag would have to be threaded through core
  or the front-end would have to exit the process.
- In `loractl-api` the hook is process-wide and the device thread is shared, so a
  panic cannot be attributed to a job.
- The panic is already printed. The hook would add an exit status, not a
  diagnosis.
- It would be removed at the burn 0.22 migration (#79). cubecl 0.11 marks the
  outputs of a failed launch, skips launches that depend on them and returns the
  original error when a marked buffer is read, so the loss readback above becomes
  the signal. This is from reading the 0.11.1 source; it has not been run on a
  GPU. After the migration, force an out-of-memory on the RTX 4090 and confirm
  that the loss read returns the device error.

If #79 slips for long, the version to build is a CLI-only counter of panics on
`DS*` threads that turns a finished run into a non-zero exit.

## Addendum 5 (2026-12-23 — a swallowed device panic ends the run; #181)

A real run on 2026-12-22 ran out of memory and continued. Its log had the
`Memory page 0 doesn't exist` panic, and nothing told the operator that the
weights were affected or that repeating the command would fail the same way.

**Decision.** Core installs a chained panic hook (`device_watch.rs`) that counts
panics on cubecl's `DSU-*` / `DSD-*` threads. `DiffusionTrainer` checks the count
after the model load, after each loss and gradient readback, and, following a
`Backend::sync`, before every checkpoint and final write. A write reads tensors
back from the device, so the check runs again after those reads and before
either file is written. A failure ends the run
with an error that names the cause, who holds memory on the card (cuda only), the
last good checkpoint and the command that continues from it.

This answers the reasons in Addendum 4. The trainer does the check, so no abort
path through the front-ends is needed, and the error adds the diagnosis the panic
text lacks. The hook calls the previous one, so the log output is unchanged.

**Limits.**

- The hook and the device threads are process-wide. With several runs at once in
  `loractl-api`, one run's failure ends all of them.
- The thread names and panic texts are cubecl implementation details. In a real
  failed allocation the first panic is `can't allocate buffer of size: N`
  (`server.rs:124`), and the `Memory page 0` panics follow it. An ignored cuda
  test forced a real failed allocation (replaced in Addendum 6).
- `BurnTrainer` (synthetic and MNIST) does not check.

Remove the watch at the burn 0.22 migration (#79) if that test passes without it.
*(Kept: Addendum 6.)*

## Addendum 6 (2026-12-23 — burn 0.22; #79, #181)

The workspace moved from burn 0.21.0 (cubecl 0.10) to burn 0.22.1 (cubecl
0.11.4). cubecl 0.11 has a new allocator, so figures elsewhere in this ADR are 0.21
results. The step fit was measured again on 2026-12-25 (RTX 4090, 512px, int4,
`grad_checkpointing: true`, attention targets):

```text
STEP_PROBE_SUMMARY targets=blocks\.\d+\.attn\. sites=112/196 steps=3/3 baseline_mib=677 peak_mib=21516 device_warnings=0
```

- The peak is now the quantize pass. Resident memory was at most 14,586 MiB at the
  three steps.
- The trainer calls `memory_cleanup` after that pass. Without it the first step
  started with the pass's f32 buffers still held, one 402,653,184-byte allocation
  failed and was retried, and the peak was 22,454 MiB. Both results repeated in two
  runs each, with the same losses.
- `just bench` with `--seq-len 1536`: median 4.61 s/step, against about 4.5 on 0.21.
- At 1024px the first step runs out of memory. The run stops with the device's error
  and writes no file (measured before the cleanup was added).

**Both memory mechanisms stay.** Addendum 3 lists two workarounds as deletable at
0.22, and `quant.rs` expected burn's native QLoRA to replace it.

- `quant_matmul_t` stays. burn-autodiff still checkpoints the right-hand side of a
  tracked matmul (`burn-autodiff-0.22.1/src/ops/tensor.rs:667`), and the docs of
  burn's `QLora` say that autodiff keeps the dense weight for the backward
  (`burn-core-0.22.1/src/module/lora.rs`, "Memory limitations"). For a 1024×1024
  int8 weight on ndarray, the bytes still held after the forward were:

  | Forward | Held |
  |---|---|
  | `quant_matmul_t` | 148,128 B |
  | stock matmul over the dequantized weight | 4,211,536 B |
  | stock matmul with the quantized weight as right-hand side | 4,211,536 B |

  The f32 weight is 4,194,304 B. `tests/quant_retention.rs` pins the first two.
- The two-phase `checkpointed_step` stays. A backward inside a custom op's
  backward returns on 0.22 (`tests/nested_backward.rs`), so the op-shaped design
  is possible now, but the current one is measured and bit-identical to the
  monolithic step.
- `track_adapters` is deleted. `Param::clone` keeps its training flag, and
  `Module::train()` marks the replayed adapters.

**How a device failure reaches the run.** This replaces what Addendum 4 expected
from reading the source. A buffer whose allocation or launch failed carries that
error, and so do results computed from it; `Device::sync` does not report it, only
a read does. There is one gap: a later successful write into the same buffer
clears the error, and burn's `cat` writes its pieces one by one, so a healthy last
piece hides a failed earlier one. In a trial with a failed allocation in the image
path, a run finished and exported an adapter. `compute::cat` carries the failure
over, and the model uses it wherever it joins tensors. The loss, the gradient check and the adapter export read
fallibly, so such a run ends with the device's reason and writes no adapter. The
optimizer sidecar goes through burn's record, whose read panics on the same error.
The forward itself reads nothing back: the RoPE tables are computed from host
positions (`mmdit::Positions`, #311).
Tested by asking for a 64 TiB tensor
(`a_failed_allocation_fails_the_read` in `tests/common/mod.rs`): it holds on wgpu
under Mesa's software Vulkan driver, and `just test-cuda` runs the same test.
A failed allocation outside the run's graph no longer affects the run, so the cuda
test of Addendum 5 now checks that the run finishes (`tests/device_failure.rs`; it
passes on the same software driver).

Still open: a real out-of-memory in the middle of a step on the RTX 4090. A panic
on the device thread outside a launch is still caught and only logged
(`cubecl-common-0.11.4/src/device/handle/channel.rs:188`), so the negative-loss
check stays as a backstop and so does the device watch of Addendum 5, which counts
those panics. The trainer reports a device error from a read in the same way as a
panic the watch saw: cause, memory on the card, last good checkpoint. A failed allocation is now logged instead of
panicking, so the fit gate is a run with zero panics and zero device warnings;
`step_probe` prints and counts those.

[burn#5193]: https://github.com/tracel-ai/burn/issues/5193
[burn#5194]: https://github.com/tracel-ai/burn/pull/5194
[#25]: https://github.com/laurigates/loractl/issues/25
[#134]: https://github.com/laurigates/loractl/issues/134

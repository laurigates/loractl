//! Block-level gradient checkpointing for a denoiser's trunk (#134).
//!
//! The #132 retention-ledger attribution (ADR-0005 Addendum 2) measured the
//! monolithic autodiff training step at **67.9 GiB of logical demand pinned
//! per forward** (~3× the 24 GB card): burn-autodiff eagerly clones every
//! compute-bound tensor at checkpoint registration, and the untracked-parent
//! fallback (masks, RoPE, modulation, every `.no_grad()` base param) flips
//! most elementwise ops compute-bound, so essentially the whole trunk
//! interior — attention scores, SwiGLU intermediates, quant-site outputs —
//! is pinned from forward until backward. This module removes all of it by
//! restructuring the step, not the ops:
//!
//! 1. **Capture**: [`Denoiser::prepare`] and the trunk run on the **plain
//!    device** — no autodiff graph exists, nothing is pinned — recording only
//!    each block's input residual stream (`block_count()` × `[b, l, features]`).
//! 2. **Head graph**: the head + flow-matching loss run on a small
//!    standalone autodiff graph over the trunk output, yielding the trunk
//!    cotangent `∂loss/∂x_final` (the loss scale is folded in here, once).
//! 3. **Reverse sweep**: blocks replay last→first, each on its **own fresh
//!    autodiff graph** (the block's frozen weights join as constants, its
//!    adapters tracked with their `ParamId`s preserved), seeded by the
//!    incoming cotangent; adapter gradients go straight into the returned
//!    [`GradientsParams`], and the block-input gradient becomes the next
//!    block's seed. Each graph drops before the next lift — the peak is ONE
//!    block interior instead of 28. Adapters in front of the trunk, if there
//!    are any, get their gradients from a last replay of `prepare`.
//!
//! ## Why not a custom autodiff op?
//!
//! The natural design is a `QuantMatmulT`-style op whose `Backward::backward`
//! recomputes the block on an inner graph. On burn 0.21 that deadlocked
//! (tracel-ai/burn#5193), so the step is split in two phases and no backward
//! runs inside another. burn 0.22 fixes the deadlock
//! (`tests/nested_backward.rs`); the two-phase step was kept.
//!
//! burn 0.22's native QLoRA does not replace this module or
//! [`quant`](crate::quant), see there.
//!
//! ## Seeding without a seeded-backward API
//!
//! burn's `Tensor::backward()` always seeds the root with ones. The
//! VJP with an arbitrary cotangent `g` is obtained exactly via
//! `(out ⊙ g).sum().backward()` — `d/d(out) Σ out⊙g = g`, bit-exact
//! (`1.0 · g == g` in IEEE 754).
//!
//! ## Correctness boundaries
//!
//! - `ParamId`s survive `valid()` and `train()`, so the returned
//!   [`GradientsParams`] keys line up with the trainer's `set` — the optimizer
//!   and the grad-finiteness check consume it unchanged.
//! - LoRA dropout must be 0: the capture forward runs on the plain
//!   device where `Dropout` is identity, and a replay would redraw masks.
//!   The trainer refuses `grad_checkpointing` + `lora.dropout > 0`.

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Gradients, Tensor, TensorReadError};

use crate::adapters::LoraAdapters;
use crate::family::{Denoiser, DenoiserInputs};

/// One block-checkpointed training step: forward capture + head loss +
/// reverse per-block sweep. Returns the (unscaled) loss value and the
/// complete adapter [`GradientsParams`] (every `lora_a`/`lora_b` of `set`,
/// keyed by the same `ParamId`s the trainer's optimizer uses).
///
/// `denoiser` is the frozen model on the plain device (`valid()`, hoisted once
/// by the trainer — an Arc rewrap, not a copy). The tensors of `inputs` and
/// `target` (the velocity, shaped like [`DenoiserInputs::image`]) are on the
/// plain device too. `loss_scale` is folded into the head seed
/// exactly like the monolithic path's `loss * loss_scale` (AdamW is
/// scale-invariant; the scale exists to keep f16 gradients representable).
///
/// # Errors
///
/// The loss readback is where the backend reports an error it recorded since
/// the last one; the caller adds which step it was.
pub fn checkpointed_step<D: Denoiser>(
    denoiser: &D,
    set: &LoraAdapters,
    inputs: DenoiserInputs,
    target: Tensor<3>,
    loss_scale: f32,
) -> Result<(f32, GradientsParams), TensorReadError> {
    let set_inner = set.valid();
    // Dot-terminated, so `blocks.1.` cannot match `blocks.10.attn.wq`.
    let prefixes: Vec<String> = (0..denoiser.block_count())
        .map(|index| format!("{}.", D::block_path(index)))
        .collect();
    let in_front = subset(&set_inner, |path| {
        !prefixes.iter().any(|prefix| path.starts_with(prefix))
    });
    let replay_inputs = (!in_front.deltas.is_empty()).then(|| inputs.clone());

    // Phase 1 — capture: pre-trunk + trunk on the plain backend, adapter
    // values included (their contribution is part of the forward), storing
    // each block's input. No graph, no pinning.
    let (mut x, context) = denoiser.prepare(inputs, &set_inner);
    let mut block_inputs = Vec::with_capacity(prefixes.len());
    for index in 0..prefixes.len() {
        block_inputs.push(x.clone());
        x = denoiser.block(index, x, &context, &set_inner);
    }

    // Phase 2a — head graph: trunk output re-tracked, the trainer's exact loss
    // replicated, loss scale folded into the seed.
    let (loss_value, mut grad_x) = {
        let x2: Tensor<3> = Tensor::from_inner(x).require_grad();
        let pred = denoiser.head(x2.clone(), &D::track(&context));
        let diff = pred - Tensor::from_inner(target);
        let loss = diff.clone().mul(diff).mean();
        let loss_value: f32 = loss.clone().try_into_scalar()?;
        let mut grads = (loss * loss_scale).backward();
        let grad_x = x2
            .grad_remove(&mut grads)
            .expect("the trunk output feeds the loss — its gradient must exist");
        (loss_value, grad_x)
    };

    // Phase 2b — reverse sweep. Each iteration builds ONE standalone graph,
    // extracts its gradients, and drops it before the next lift.
    let mut out = GradientsParams::new();
    for (index, input) in block_inputs.into_iter().enumerate().rev() {
        let adapters = subset(&set_inner, |path| path.starts_with(&prefixes[index])).train();
        let x2: Tensor<3> = Tensor::from_inner(input).require_grad();
        let out2 = denoiser.block(index, x2.clone(), &D::track(&context), &adapters);
        let mut grads = backward_from(out2, grad_x);
        register(&adapters, &mut grads, &mut out);
        grad_x = x2
            .grad_remove(&mut grads)
            .expect("the block input feeds the block output — its gradient must exist");
    }

    // Phase 2c — the adapters in front of the trunk.
    if let Some(inputs) = replay_inputs {
        let adapters = in_front.train();
        let (x, _) = denoiser.prepare(inputs.tracked(), &adapters);
        register(&adapters, &mut backward_from(x, grad_x), &mut out);
    }

    Ok((loss_value, out))
}

/// The adapters of `set` whose site path `keep` accepts.
fn subset(set: &LoraAdapters, keep: impl Fn(&str) -> bool) -> LoraAdapters {
    let (deltas, targets) = set
        .targets
        .iter()
        .zip(&set.deltas)
        .filter(|(path, _)| keep(path))
        .map(|(path, delta)| (delta.clone(), path.clone()))
        .unzip();
    LoraAdapters { deltas, targets }
}

/// Backpropagate the cotangent `seed` from `out`: `d/d(out) Σ out⊙g = g`,
/// bit-exact.
fn backward_from(out: Tensor<3>, seed: Tensor<3>) -> Gradients {
    (out * Tensor::from_inner(seed)).sum().backward()
}

/// Move every gradient of `adapters` from `grads` to `out`.
fn register(adapters: &LoraAdapters, grads: &mut Gradients, out: &mut GradientsParams) {
    for delta in &adapters.deltas {
        for weight in [&delta.lora_a.weight, &delta.lora_b.weight] {
            let grad = weight.val().grad_remove(grads).expect(
                "every adapter site is applied in its own part of the model — \
                 its gradient must exist",
            );
            out.register::<2>(weight.id, grad);
        }
    }
}

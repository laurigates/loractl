//! Block-level gradient checkpointing for the MMDiT trunk (#134).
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
//! 1. **Capture** ([`Mmdit::forward_capture`]): the pre-trunk stages and the
//!    trunk run on the **plain device** — no autodiff graph exists,
//!    nothing is pinned — recording only each block's input residual stream
//!    (`blocks.len()` × `[b, l, features]`).
//! 2. **Head graph**: the head + flow-matching loss run on a small
//!    standalone autodiff graph over the trunk output, yielding the trunk
//!    cotangent `∂loss/∂x_final` (the loss scale is folded in here, once).
//! 3. **Reverse sweep**: blocks replay last→first, each on its **own fresh
//!    autodiff graph** (block lifted `.no_grad()`, the block's adapters
//!    lifted tracked with their `ParamId`s preserved), seeded by the
//!    incoming cotangent; adapter gradients go straight into the returned
//!    [`GradientsParams`], and the block-input gradient becomes the next
//!    block's seed. Each graph drops before the next lift — the peak is ONE
//!    block interior instead of 28.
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
//!
//! ## Shared with the MiniMax H3 step
//!
//! The per-block adapter subsets (`adapters_by_block`) and the reverse sweep
//! (`reverse_sweep`) do not depend on the denoiser: the sweep takes the block
//! replay as a function. [`crate::h3_step::checkpointed_step`] runs the same
//! two over H3's blocks, with its own capture forward and head.

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Tensor, TensorReadError};

use crate::adapters::LoraAdapters;
use crate::mmdit::{Mmdit, Positions, RopeTables};

/// One block-checkpointed training step: forward capture + head loss +
/// reverse per-block sweep. Returns the (unscaled) loss value and the
/// complete adapter [`GradientsParams`] (every `lora_a`/`lora_b` of `set`,
/// keyed by the same `ParamId`s the trainer's optimizer uses).
///
/// `mmdit_inner` is the frozen denoiser on the plain device
/// (`mmdit.valid()`, hoisted once by the trainer — an Arc rewrap, not a
/// copy). All tensor inputs are on the plain device too (`.inner()` of the
/// trainer's batch tensors). `loss_scale` is folded into the head seed
/// exactly like the monolithic path's `loss * loss_scale` (AdamW is
/// scale-invariant; the scale exists to keep f16 gradients representable).
///
/// # Errors
///
/// The loss readback is where the backend reports an error it recorded since
/// the last one; the caller adds which step it was.
#[allow(clippy::too_many_arguments)]
pub fn checkpointed_step(
    mmdit_inner: &Mmdit,
    set: &LoraAdapters,
    img: Tensor<3>,
    context: Tensor<4>,
    t: Tensor<1>,
    pos: Positions,
    mask: Tensor<2>,
    target: Tensor<3>,
    loss_scale: f32,
) -> Result<(f32, GradientsParams), TensorReadError> {
    // Phase 1 — capture: pre-trunk + trunk on the plain backend, adapter
    // values included (their contribution is part of the forward), storing
    // each block's input. No graph, no pinning.
    let set_inner = set.valid();
    let cap = mmdit_inner.forward_capture(img, context, t, pos, mask, Some(&set_inner));

    let per_block = adapters_by_block(&set_inner, mmdit_inner.blocks.len());

    // Phase 2a — head graph: trunk output re-tracked, head lifted frozen,
    // the trainer's exact loss replicated, loss scale folded into the seed.
    let (loss_value, grad_x) = {
        let x2: Tensor<3> = Tensor::from_inner(cap.x_final).require_grad();
        let last2 = mmdit_inner.last.clone().no_grad();
        let t2 = Tensor::from_inner(cap.t_embed.clone());
        let pred = last2
            .forward(x2.clone(), t2)
            .narrow(1, cap.txt_len, cap.img_len);
        let diff = pred - Tensor::from_inner(target);
        let loss = diff.clone().mul(diff).mean();
        let loss_value: f32 = loss.clone().try_into_scalar()?;
        let mut grads = (loss * loss_scale).backward();
        let grad_x = x2
            .grad_remove(&mut grads)
            .expect("the trunk output feeds the loss — its gradient must exist");
        (loss_value, grad_x)
    };

    // Phase 2b — reverse sweep, one standalone graph per block.
    let out = reverse_sweep(&cap.block_inputs, &per_block, grad_x, |i, x2, adapters2| {
        let block2 = mmdit_inner.blocks[i].clone().no_grad();
        let tvec2 = Tensor::from_inner(cap.tvec.clone());
        let rope2 = RopeTables {
            cos: Tensor::from_inner(cap.rope.cos.clone()),
            sin: Tensor::from_inner(cap.rope.sin.clone()),
        };
        let mask2 = Tensor::from_inner(cap.mask4.clone());
        block2.forward(
            x2,
            tvec2,
            &rope2,
            mask2,
            Some(adapters2),
            &format!("blocks.{i}"),
        )
    });

    Ok((loss_value, out))
}

/// The adapters of each of `blocks` trunk blocks: entry `i` holds the deltas
/// of `set` whose path starts with `blocks.{i}.`, under their full paths, so a
/// replayed block looks them up as the whole set would. The prefix ends in a
/// dot, so `blocks.1.` does not match `blocks.10.attn.wq`.
pub(crate) fn adapters_by_block(set: &LoraAdapters, blocks: usize) -> Vec<LoraAdapters> {
    (0..blocks)
        .map(|i| {
            let prefix = format!("blocks.{i}.");
            let (deltas, targets) = set
                .targets
                .iter()
                .zip(&set.deltas)
                .filter(|(path, _)| path.starts_with(&prefix))
                .map(|(path, delta)| (delta.clone(), path.clone()))
                .unzip();
            LoraAdapters { deltas, targets }
        })
        .collect()
}

/// The reverse sweep of a block-checkpointed step: the adapter gradients of
/// every block, from the gradient of the loss at the trunk's output.
///
/// `block_inputs[i]` is the input the capture forward gave block `i`,
/// `per_block[i]` its adapters ([`adapters_by_block`]) and `grad_x` the
/// gradient at the last block's output, all on the plain device.
/// `replay(i, x, adapters)` runs block `i` on `x` with those adapters. It is
/// called last block first, each time on a fresh autodiff graph that is
/// dropped before the next block's is built, so one block interior is alive
/// at a time.
pub(crate) fn reverse_sweep(
    block_inputs: &[Tensor<3>],
    per_block: &[LoraAdapters],
    mut grad_x: Tensor<3>,
    replay: impl Fn(usize, Tensor<3>, &LoraAdapters) -> Tensor<3>,
) -> GradientsParams {
    let mut out = GradientsParams::new();
    for i in (0..block_inputs.len()).rev() {
        let adapters2: LoraAdapters = per_block[i].clone().train();
        let x2: Tensor<3> = Tensor::from_inner(block_inputs[i].clone()).require_grad();
        let out2 = replay(i, x2.clone(), &adapters2);

        // VJP seed: d/d(out2) Σ out2⊙g = g, bit-exact.
        let seed = Tensor::from_inner(grad_x);
        let mut grads = (out2 * seed).sum().backward();

        for delta in &adapters2.deltas {
            for weight in [&delta.lora_a.weight, &delta.lora_b.weight] {
                let grad = weight.val().grad_remove(&mut grads).expect(
                    "every filtered adapter site is applied inside its block — \
                     its gradient must exist",
                );
                out.register::<2>(weight.id, grad);
            }
        }
        grad_x = x2
            .grad_remove(&mut grads)
            .expect("the block input feeds the block output — its gradient must exist");
    }
    out
}

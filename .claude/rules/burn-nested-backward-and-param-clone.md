---
paths:
  - "crates/**/*.rs"
---
# A Replayed or Wrapped Gradient Path Needs a Completeness Test

Any code that computes adapter gradients outside one plain `backward()`
(`src/block_ckpt.rs`, a custom autodiff op, a future offload path) must be tested
for gradients that are **missing**, not only for gradients that differ.
`GradientsParams` omits a parameter nobody registered and the optimizer skips it,
so the forward runs, the loss is right, and part of the adapter never trains.

Assert that `2 × deltas.len()` gradients are present and non-zero, as
`tests/block_ckpt.rs` does. A comparison of values alone passes on an empty set.

## What taught this

On burn 0.21 `Param::clone` dropped `require_grad` on an initialized parameter of a
backend without autodiff. The per-block adapter filtering clones between `valid()`
and the lift, so every replayed block computed **zero** adapter gradients (#134).
Only the completeness assertion caught it.

burn 0.22 copies the flag (`burn-core-0.22.1/src/module/param/base.rs`,
`impl Clone for Param`), and `Module::train()` marks a module trainable, so the
`track_adapters` workaround is gone. The test stays: the same silence follows from
any other way of losing the flag, such as building a parameter on a device without
autodiff ([`burn-devices.md`](burn-devices.md)).

## Nested `backward()` works on 0.22

On 0.21 a `Tensor::backward()` inside a `Backward::backward` impl deadlocked
([tracel-ai/burn#5193], fixed by [tracel-ai/burn#5194]). `tests/nested_backward.rs`
runs one and fails through a watchdog if it hangs again.

`checkpointed_step` predates the fix and runs no backward inside another. That is
not a reason to rewrite it: it is measured at 19.4 GB on the RTX 4090 (ADR-0005
Addendum 3, burn 0.21) and bit-identical to the monolithic step.

To seed a backward with a cotangent `g`, use `(out ⊙ g).sum().backward()`. It is
exact, because `1.0 · g == g`.

[tracel-ai/burn#5193]: https://github.com/tracel-ai/burn/issues/5193
[tracel-ai/burn#5194]: https://github.com/tracel-ai/burn/pull/5194

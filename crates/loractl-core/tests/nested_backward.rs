//! `Tensor::backward()` called inside a custom op's `Backward::backward`.
//!
//! On burn 0.21 this deadlocked: the outer backward held its graph's mutex, and
//! the inner one's cleanup locked every registered graph (tracel-ai/burn#5193,
//! fixed by #5194). `block_ckpt.rs` predates the fix and does not nest.
//!
//! A regression would hang instead of failing, so a watchdog ends the process.

use burn::backend::autodiff::checkpoint::{base::Checkpointer, strategy::CheckpointStrategy};
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind, unary};
use burn::backend::tensor::FloatTensor;
use burn::backend::{Autodiff, Backend, Dispatch, backend_extension};
use burn::tensor::Tensor;
use loractl_core::cpu_device;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

static INNER_RETURNED: AtomicBool = AtomicBool::new(false);

/// The identity, whose backward runs a disjoint autodiff graph: the shape of
/// op-level gradient checkpointing.
#[allow(deprecated)] // names burn's NdArray, still this crate's CPU backend
mod op {
    use super::*;

    #[backend_extension(NdArray, Autodiff)]
    pub trait NestedIdentity: Backend {
        fn nested_identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
            x
        }
    }

    impl NestedIdentity for burn::backend::NdArray {}
}

#[derive(Debug)]
struct Nested;

impl<B: Backend> Backward<B, 1> for Nested {
    type State = ();

    fn backward(self, ops: Ops<(), 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        let y = Tensor::<1>::ones([3], &cpu_device().autodiff()).require_grad();
        let inner = (y.clone() * y.clone()).sum().backward();
        let dy = y.grad(&inner).expect("the inner graph has a gradient");
        assert_eq!(dy.sum().into_scalar::<f32>(), 6.0);
        INNER_RETURNED.store(true, Ordering::SeqCst);
        unary::<B, _>(ops.parents, ops.node, grads, |g| g);
    }
}

impl<B: op::NestedIdentity, C: CheckpointStrategy> op::NestedIdentity for Autodiff<B, C> {
    fn nested_identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
        let (x, node) = x.into_parts();
        match Nested.prepare::<C>([node]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((), x),
            OpsKind::UnTracked(prep) => prep.finish(x),
        }
    }
}

#[test]
fn a_backward_inside_a_backward_returns() {
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(60));
        eprintln!("the nested backward did not return within 60 s");
        std::process::exit(1);
    });

    let x = Tensor::<1>::ones([3], &cpu_device().autodiff()).require_grad();
    let y = Tensor::<1>::from_dispatch(<Dispatch as op::NestedIdentity>::nested_identity(
        x.clone().into_dispatch(),
    ));
    let grads = (y * 2.0).sum().backward();
    assert!(INNER_RETURNED.load(Ordering::SeqCst), "the op ran");
    let dx = x.grad(&grads).expect("the outer graph has a gradient");
    assert_eq!(dx.sum().into_scalar::<f32>(), 6.0);
}

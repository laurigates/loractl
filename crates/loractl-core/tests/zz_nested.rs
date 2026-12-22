#![allow(deprecated)]
use burn::backend::autodiff::checkpoint::{base::Checkpointer, strategy::CheckpointStrategy};
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind, unary};
use burn::backend::tensor::FloatTensor;
use burn::backend::{Autodiff, Backend, Dispatch, NdArray, backend_extension};
use burn::tensor::Tensor;
use loractl_core::cpu_device;

#[backend_extension(NdArray, Autodiff)]
pub trait NestedOp: Backend {
    fn nested_identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
        x
    }
}
impl NestedOp for NdArray {}
#[derive(Debug)]
struct Nested;
impl<B: Backend> Backward<B, 1> for Nested {
    type State = ();
    fn backward(self, ops: Ops<(), 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        let y = Tensor::<1>::ones([3], &cpu_device().autodiff()).require_grad();
        let g = (y.clone() * y.clone()).sum().backward();
        println!(
            "PROBE inner {:?}",
            y.grad(&g).map(|t| t.sum().into_scalar::<f32>())
        );
        unary::<B, _>(ops.parents, ops.node, grads, |g| g);
    }
}
impl<B: NestedOp, C: CheckpointStrategy> NestedOp for Autodiff<B, C> {
    fn nested_identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
        let (x, node) = x.into_parts();
        match Nested.prepare::<C>([node]).compute_bound().stateless(x) {
            t => t,
        }
    }
}
#[test]
fn nested_backward_returns() {
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(20));
        println!("PROBE HANG");
        std::process::exit(1)
    });
    let x = Tensor::<1>::ones([3], &cpu_device().autodiff()).require_grad();
    let out = Tensor::<1>::from_dispatch(<Dispatch as NestedOp>::nested_identity(
        x.clone().into_dispatch(),
    ));
    let g = (out * 2.0).sum().backward();
    println!(
        "PROBE outer {:?}",
        x.grad(&g).map(|t| t.sum().into_scalar::<f32>())
    );
    let _ = std::marker::PhantomData::<
        OpsKind<
            Nested,
            NdArray,
            (),
            burn::backend::autodiff::checkpoint::strategy::NoCheckpointing,
            1,
        >,
    >;
}

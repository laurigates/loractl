//! AdamW, with a restored state that waits on the host until its device is known.
//!
//! burn rebuilds a loaded optimizer state on `Device::default()`, the best
//! backend compiled into the binary, and moves it to each parameter's device at
//! the next step. In a `cuda,wgpu` build that initializes CUDA for a resume on
//! any backend, and the resume fails on a machine without it. [`LoraAdamW`]
//! keeps the loaded moments as host data until burn asks for that move.
//!
//! The update is burn's own [`AdamW`], and the state has the field names burn
//! gives it, so records are interchangeable.

use burn::optim::{
    AdamW, AdamWConfig, AdamWState, AdaptiveMomentumState, LearningRate, ModuleOptimizer,
    Optimizer, RecordState, StateSink, StateSource, join_path,
};
use burn::tensor::{Device, Tensor, TensorData};

/// The prefix burn's `AdamWState` gives its moments.
const MOMENTUM: &str = "momentum";

/// The optimizer both the training step and the resume sidecar work on.
pub(crate) fn lora_adamw(weight_decay: f32) -> ModuleOptimizer {
    ModuleOptimizer::from(LoraAdamW(
        AdamWConfig::new().with_weight_decay(weight_decay).build(),
    ))
}

#[derive(Clone)]
struct LoraAdamW(AdamW);

/// The loaded state of one parameter.
#[derive(Clone)]
struct HostMoments {
    time: usize,
    moment_1: TensorData,
    moment_2: TensorData,
}

#[derive(Clone)]
enum State<const D: usize> {
    /// Loaded from a sidecar, before the first step.
    Restored(Box<HostMoments>),
    /// On the parameter's device.
    Live(Box<AdamWState<D>>),
}

impl<const D: usize> State<D> {
    fn on(self, device: &Device) -> AdamWState<D> {
        match self {
            State::Live(state) => AdamW::to_device(*state, device),
            State::Restored(host) => AdamWState::new(AdaptiveMomentumState::new(
                host.time,
                Tensor::from_data(host.moment_1, device),
                Tensor::from_data(host.moment_2, device),
            )),
        }
    }
}

impl Optimizer for LoraAdamW {
    type State<const D: usize> = State<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<State<D>>,
    ) -> (Tensor<D>, Option<State<D>>) {
        let state = state.map(|state| state.on(&grad.device()));
        let (tensor, state) = self.0.step(lr, tensor, grad, state);
        (tensor, state.map(|state| State::Live(Box::new(state))))
    }

    fn to_device<const D: usize>(state: State<D>, device: &Device) -> State<D> {
        State::Live(Box::new(state.on(device)))
    }
}

impl<const D: usize> RecordState for State<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        match self {
            State::Live(state) => state.state_flatten(prefix, out),
            State::Restored(host) => {
                let prefix = join_path(prefix, MOMENTUM);
                out.push_scalar(&prefix, "time", host.time.into());
                out.push_tensor(&prefix, "moment_1", host.moment_1.clone());
                out.push_tensor(&prefix, "moment_2", host.moment_2.clone());
            }
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, _device: &Device) -> Option<Self> {
        let prefix = join_path(prefix, MOMENTUM);
        Some(State::Restored(Box::new(HostMoments {
            time: src.take_scalar(&prefix, "time")?.try_into().ok()?,
            moment_1: src.take_tensor(&prefix, "moment_1")?,
            moment_2: src.take_tensor(&prefix, "moment_2")?,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_device;
    use std::collections::BTreeMap;

    fn flatten(state: &impl RecordState) -> (Vec<(String, TensorData)>, StateSource) {
        let mut sink = StateSink::default();
        state.state_flatten("7", &mut sink);
        let scalars: BTreeMap<_, _> = sink.scalars.iter().cloned().collect();
        let mut source = StateSource::new(scalars);
        for (name, data) in sink.tensors.clone() {
            source.insert_tensor(name, data);
        }
        (sink.tensors, source)
    }

    /// Run `steps` updates of a 2×2 weight and return it with the state.
    fn run<O: Optimizer>(
        optim: &O,
        mut weight: Tensor<2>,
        mut state: Option<O::State<2>>,
        steps: std::ops::Range<i32>,
    ) -> (Tensor<2>, Option<O::State<2>>) {
        for step in steps {
            let grad = weight.clone() * 0.5 + f64::from(step);
            (weight, state) = optim.step(1e-2, weight, grad, state);
        }
        (weight, state)
    }

    /// The record of burn's own AdamW loads here without a device, survives being
    /// saved again before any step, and continues to the same weights.
    #[test]
    fn a_burn_record_continues_exactly_and_touches_no_device_until_it_steps() {
        let start = Tensor::<2>::from_data([[1.0, -2.0], [3.0, 4.0]], &cpu_device());
        let burns = AdamWConfig::new().with_weight_decay(0.1).build();
        let (weight, state) = run(&burns, start, None, 0..3);
        let state = state.expect("three steps");
        let (expected, _) = run(&burns, weight.clone(), Some(state.clone()), 3..6);

        let (tensors, mut source) = flatten(&state);
        let restored = State::<2>::state_unflatten("7", &mut source, &cpu_device())
            .expect("burn's field names");
        assert!(matches!(&restored, State::Restored(host) if host.time == 3));
        let (again, mut source) = flatten(&restored);
        assert_eq!(again, tensors);
        assert!(State::<2>::state_unflatten("7", &mut source, &cpu_device()).is_some());

        let ours = LoraAdamW(burns);
        let (continued, _) = run(&ours, weight, Some(restored), 3..6);
        assert_eq!(continued.into_data(), expected.into_data());
    }
}

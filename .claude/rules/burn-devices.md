---
paths:
  - "crates/**/*.rs"
---
# On burn 0.22 the Device Decides the Backend, Autodiff and Precision — Always Pass One Explicitly

A burn 0.22 tensor has no backend type parameter. Which backend runs, whether
gradients are recorded and the float dtype all come from the `Device` value it was
created on, so a mistake that used to be a type error now compiles.

## Never use a default device

`Device::default()` and `&Default::default()` mean the best backend compiled into
the binary (CUDA, then Metal, …, ndarray last), without autodiff. They satisfy
every `&Device` argument. Take the device from `compute::resolve_device`, from
`cpu_device()`, or from the tensor or parameter being replaced.
`tests/device_defaults.rs` greps every crate for it, tests and examples included.

It happened twice during the port:

- `import_adapters` put the loaded factors on the default device. It compiled, and
  the resumed run failed with "backward requires a tracked autodiff tensor".
- A cuda smoke reloaded its adapter on `&Default::default()`, which would have been
  the CPU in another build.

## Autodiff is a property of the device

- `device.autodiff()` and `device.without_autodiff()` are the two sides of one
  device. `==` ignores the difference; use `is_autodiff()`.
- The frozen base lives on the plain device, adapters and batches on the autodiff
  one. Base weights then join the graph as constants.

## One float precision per device and process

`device.configure(dtype)` works once, before the first tensor. Afterwards it fails,
and every later tensor has the first dtype. `resolve_device` turns that into an
error naming both precisions. Two consequences:

- Tests at different precisions need different test binaries
  (`tests/wgpu_f16_smoke.rs`), and `cargo test` runs all tests of one binary in one
  process.
- A diagnostic that compares precisions runs each arm in a child process
  (`examples/support/mod.rs`).

## A GPU test has to prove it used the GPU

Nothing in the types stops a smoke from training on the CPU. Take the device from
`common::gpu_device`, which checks the runtime, and call `common::assert_in_use`
during the run, which checks that the device holds allocations.

## burn itself uses the default device in one place

`ModuleOptimizer::load_record` builds the loaded state on `Device::default()` and
moves it at the next step. In a `cuda,wgpu` build, resuming on the CPU then failed
on a machine without CUDA. `src/adamw.rs` wraps AdamW so that the loaded moments
stay on the host until that move. Any other optimizer that is restored needs the
same treatment.

import re
def rd(p): return open(p).read()
def wr(p,s): open(p,'w').write(s)
def rep(s,a,b):
    if a not in s: print('MISS',a[:80])
    return s.replace(a,b)
s=rd('diffusion_trainer.rs')
s=rep(s,'use burn::backend::{Autodiff, NdArray};\n','')
s=rep(s,'use burn::module::{AutodiffModule, Module, Param};','use burn::module::{Module, Param};')
s=rep(s,'use burn::optim::{AdamWConfig, GradientsParams, Optimizer};','use burn::optim::{AdamWConfig, GradientsParams};')
s=rep(s,'use burn::tensor::{DType, Distribution, Element, ElementConversion, Tensor};','use burn::tensor::{DType, Distribution, Tensor};')
s=re.sub(r'use burn_store::\{[^}]*TensorSnapshot,?\s*\};','''use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{
    FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter,
    SafetensorsStore, bridge,
};''',s)
s=rep(s,'use std::rc::Rc;\n','')
s=rep(s,'#[cfg(feature = "wgpu")]\nuse burn::backend::Wgpu;\n\n#[cfg(feature = "cuda")]\nuse burn::backend::{Cuda, cuda::CudaDevice};\n\n','')
s=rep(s,'use crate::quant::{QuantBackend, quant_value','use crate::quant::{quant_value')
a=s.index('        match config.compute.backend {\n            BackendKind::Ndarray =>'); b=s.index('/// The one-time dataset encode: load the frozen encoders')
s=s[:a]+'''        let device = crate::compute::resolve_device(&config.compute)?;
        dispatch_checkpointing(config, device.autodiff(), sink)
    }
}

'''+s[b:]
s=re.sub(r'encode_phase(::<NdArray>)?\(config, Default::default\(\), sink\)','encode_phase(config, crate::compute::cpu_device(), sink)',s)
s=re.sub(r'run_diffusion(::<Autodiff(<B>)?>)?\(config, device, sink\)','run_diffusion(config, device, sink)',s)
s=re.sub(r'\nwhere\n    AB::InnerBackend: QuantBackend,\n',' ',s)
s=s.replace('.init::<AB, LoraAdapters>()','.init()')
s=s.replace('<Mmdit as AutodiffModule>::from_inner(inner).no_grad()','inner.no_grad()')
wr('diffusion_trainer.rs',s)
s=rd('burn_trainer.rs')
a=s.index('        // Runtime dispatch over the config-selected backend. The ndarray arm is'); b=s.index('/// Run one training job on the given backend')
s=s[:a]+'''        if config.compute.backend == BackendKind::Candle {
            anyhow::bail!("the candle backend was removed in burn 0.22; use ndarray or wgpu");
        }
        if config.compute.backend == BackendKind::Ndarray && config.compute.device != 0 {
            sink(TrainEvent::Warning {
                message: format!(
                    "ndarray (CPU) backend ignores device index {}; running on CPU",
                    config.compute.device
                ),
            });
        }
        if config.compute.backend != BackendKind::Wgpu {
            require_f32(config)?;
        }
        let device = crate::compute::resolve_device(&config.compute)?.autodiff();
        if config.compute.grad_checkpointing {
            sink(TrainEvent::Warning {
                message: "activation checkpointing enabled (BalancedCheckpointing): \\
                          lower memory, slower steps, identical numerics"
                    .into(),
            });
            run_training(config, device.gradient_checkpointing(), sink)
        } else {
            run_training(config, device, sink)
        }
    }
}

/// Reject `precision: f16` on backends that don't wire it. Only wgpu carries a
/// verified f16 path.
fn require_f32(config: &TrainConfig) -> Result<()> {
    if config.compute.precision != Precision::F32 {
        anyhow::bail!(
            "compute.precision = f16 is only supported on the wgpu backend \\
             (selected backend: {:?}); set compute.precision to f32 or \\
             switch compute.backend to wgpu",
            config.compute.backend
        );
    }
    Ok(())
}

'''+s[b:]
s=re.sub(r'#\[cfg\(feature = "\w+"\)\]\nuse burn::backend::[^;]+;\n','',s)
s=rep(s,'use burn::backend::Autodiff;\nuse burn::backend::ndarray::{NdArray, NdArrayDevice};\nuse burn::module::AutodiffModule;\n','use burn::module::Module;\n')
s=rep(s,'use burn::optim::{AdamWConfig, GradientsParams, Optimizer};','use burn::optim::{AdamWConfig, GradientsParams};')
s=s.replace('.init::<B, LoraMlp>()','.init()')
wr('burn_trainer.rs',s)
s=rd('block_ckpt.rs')
s=rep(s,'use burn::backend::Autodiff;\nuse burn::module::{AutodiffModule, Module, Param};','use burn::module::Module;')
s=rep(s,'use burn::tensor::Device;\n','')
s=rep(s,'use crate::quant::QuantBackend;\n','')
a=s.index('/// Re-mark every adapter param as a tracked leaf'); b=s.index('/// One block-checkpointed training step')
s=s[:a]+s[b:]
s=rep(s,'''where
    AB: AutodiffBackend + QuantBackend,
    AB::InnerBackend: QuantBackend,
{
    type G = Autodiff;

''','{\n')
s=rep(s,'crate::mmdit::LastLayer::from_inner(mmdit_inner.last.clone()).no_grad()','mmdit_inner.last.clone().no_grad()')
s=rep(s,'crate::mmdit::SingleStreamBlock::from_inner(mmdit_inner.blocks[i].clone()).no_grad()','mmdit_inner.blocks[i].clone().no_grad()')
s=re.sub(r'track_adapters\(LoraAdapters::from_inner\(per_block\[i\]\.clone\(\)\)\)','per_block[i].clone().train()',s)
wr('block_ckpt.rs',s)
# resume optimizer state
s=rd('resume.rs')
s=rep(s,'use burn::optim::adaptor::OptimizerAdaptor;\nuse burn::optim::record::AdaptorRecord;\nuse burn::optim::{AdamW, AdamWState, AdaptiveMomentumState, Optimizer};','use burn::optim::ModuleOptimizer;')
s=rep(s,'pub type LoraOptimizer = OptimizerAdaptor<AdamW, LoraAdapters, AB>;','pub type LoraOptimizer = ModuleOptimizer;')
wr('resume.rs',s)

import re
def rd(p): return open(p).read()
def wr(p,s): open(p,'w').write(s)
def rep(s,a,b):
    if a not in s: print('MISS',a[:80])
    return s.replace(a,b)
s=rd('bench.rs'); s=re.sub(r'use burn::tensor::Device;\n','use burn::backend::ExecutionError;\nuse burn::tensor::Device;\n',s,1); wr('bench.rs',s)
for f in ['block_ckpt.rs','burn_trainer.rs','diffusion_trainer.rs','sample.rs','bench.rs']:
    s=rd(f)
    s=s.replace('.into_scalar().elem::<f32>()','.into_scalar::<f32>()').replace('.into_scalar().elem()','.into_scalar()')
    s=s.replace('ElementConversion, ','')
    wr(f,s)
s=rd('quant.rs')
s=rep(s,'''        let node = x.node();
        let out = B::quant_matmul_t(x.primitive, wq.clone());''','''        let (x, node) = x.into_parts();
        let out = B::quant_matmul_t(x, wq.clone());''')
wr('quant.rs',s)
s=rd('qwen_vae.rs')
s=rep(s,'''                [2 * h, 2 * w],
                InterpolateOptions::new(InterpolateMode::Nearest),''','''                InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([2 * h, 2 * w]),''')
wr('qwen_vae.rs',s)
s=rd('training_adapter.rs')
s=rep(s,'let name = snap.full_path();','let name = snap.name.clone();')
s=re.sub(r'let data = snap\s*\.to_data\(\)','let data = burn_store::bridge::into_data(snap)',s)
wr('training_adapter.rs',s)
s=rd('diffusion_trainer.rs')
s=rep(s,'''    filter: Option<&str>,
    what: &str,
) -> Result<M> {''','''    filter: Option<&str>,
    what: &str,
    device: &Device,
) -> Result<M> {''')
s=rep(s,'''    remap: &[(&str, &str)],
    what: &str,
) -> Result<M> {''','''    remap: &[(&str, &str)],
    what: &str,
    device: &Device,
) -> Result<M> {''')
s=rep(s,'''    path: &Path,
    what: &str,
) -> Result<Qwen3VlEncoder> {''','''    path: &Path,
    what: &str,
    device: &Device,
) -> Result<Qwen3VlEncoder> {''')
s=rep(s,'                        "VAE",\n','                        "VAE",\n                        &device,\n')
s=rep(s,'                        "text encoder",\n','                        "text encoder",\n                        &device,\n')
s=rep(s,'let init = Mmdit::init(mmdit_cfg, &Device::default());','let init = Mmdit::init(mmdit_cfg, &base_device);')
s=rep(s,'load_fp8_module(init, &denoiser, &Mmdit::key_remap(), "MMDiT")?','load_fp8_module(init, &denoiser, &Mmdit::key_remap(), "MMDiT", &base_device)?')
s=rep(s,'load_module(init, &denoiser, &Mmdit::key_remap(), true, None, "MMDiT")?','load_module(init, &denoiser, &Mmdit::key_remap(), true, None, "MMDiT", &base_device)?')
s=rep(s,'        .to_device(&device)\n        .no_grad()','        .no_grad()')
s=rep(s,'    let mut mmdit = if let Some(value)','    // The frozen base stays off the autodiff device: its params join the graph\n    // as constants.\n    let base_device = device.clone().without_autodiff();\n    let mut mmdit = if let Some(value)')
s=re.sub(r'Mmdit::init\(mmdit_cfg, &device\)\.into_quantized_chunked\(value, chunk_bytes, &device\)','Mmdit::init(mmdit_cfg, &base_device).into_quantized_chunked(value, chunk_bytes, &base_device)',s)
s=re.sub(r'(            chunk_bytes,\n)            &device,\n(            sink,)',r'\1            &base_device,\n\2',s)
wr('diffusion_trainer.rs',s)
# resume via burnpack
s=rd('resume.rs')
s=rep(s,'use burn::optim::ModuleOptimizer;','use burn::optim::{ModuleOptimizer, OptimizerRecord};')
s=rep(s,'use safetensors::tensor::Dtype;','use burn_store::burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer};\nuse safetensors::tensor::Dtype;')
s=rep(s,'    let records = optim.to_record();\n','''    // `OptimizerRecord`'s fields are private; its burnpack bytes are the public
    // way in, keyed `{param_id}.momentum.{field}`.
    let record = Reader::from_bytes(optim.into_bytes().map_err(|e| anyhow!("{e}"))?)
        .context("reading the optimizer record")?;
    let scalars = record.scalars().clone();
    let mut moments: HashMap<String, PackTensor> = record
        .into_tensors()
        .context("reading the optimizer record tensors")?
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
''')
a=s.index('            let Some(record) = records.get(&id) else {'); b=s.index('            // One scalar `time` for the whole file')
s=s[:a]+'''            let prefix = format!("{}.momentum", id.val());
            let Some(moment_1) = moments.remove(&format!("{prefix}.moment_1")) else {
                continue;
            };
            let moment_2 = moments
                .remove(&format!("{prefix}.moment_2"))
                .with_context(|| format!("optimizer state at {target}.{suffix} has no moment_2"))?;
            let step: usize = scalars
                .get(&format!("{prefix}.time"))
                .and_then(|s| usize::try_from(*s).ok())
                .with_context(|| format!("optimizer state at {target}.{suffix} has no time"))?;
            // amsgrad is off (`AdamWConfig::new()` defaults it false). Checked
            // rather than assumed: turning it on must fail here loudly.
            ensure!(
                !moments.contains_key(&format!("{prefix}.max_moment_2")),
                "optimizer state at {target}.{suffix} carries an AMSGrad \\
                 max_moment_2, which this sidecar does not serialize — \\
                 enabling amsgrad needs the format extended first"
            );
'''+s[b:]
s=s.replace('None => time = Some(momentum.time),','None => time = Some(step),').replace('t == momentum.time,','t == step,').replace('''                     bias correction cannot be recorded as one scalar",
                    momentum.time
''','''                     bias correction cannot be recorded as one scalar",
                    step
''')
s=rep(s,'to_owned_f32(momentum.moment_1)','pack_f32(moment_1)?').replace('to_owned_f32(momentum.moment_2)','pack_f32(moment_2)?')
s=rep(s,'-> Result<Tensor<2>> {','-> Result<TensorData> {')
s=rep(s,'Ok(Tensor::from_data(TensorData::new(vals, expected), device))','Ok(TensorData::new(vals, expected))')
a=s.index('    // Seeded from the optimizer\'s own (empty) record'); b=s.index('    let mut restored = 0usize;')
s=s[:a]+'    let mut tensors = Vec::with_capacity(set.deltas.len() * 4);\n    let mut scalars: Vec<(String, Scalar)> = Vec::new();\n'+s[b:]
s=re.sub(r'            record\.insert\(\s*id,.*?\);\n            restored \+= 1;','''            let id = id.val();
            for (field, data) in [("moment_1", m1), ("moment_2", m2)] {
                let name = format!("{id}.momentum.{field}");
                tensors.push(bridge::from_data(data, name, Some(id)));
            }
            scalars.push((format!("{id}.momentum.time"), Scalar::from(time)));
            scalars.push((format!("{id}.__rank"), Scalar::from(2usize)));
            restored += 1;''',s,flags=re.S)
s=rep(s,'    Ok((\n        optim.load_record(record),','''    let writer = scalars
        .into_iter()
        .fold(Writer::new(tensors), |w, (key, value)| w.with_scalar(&key, value));
    let record = OptimizerRecord::from_bytes(writer.into_bytes()?).map_err(|e| anyhow!("{e}"))?;
    Ok((
        optim.load_record(record),''')
s=rep(s,'use anyhow::{Context, Result, bail, ensure};','use anyhow::{Context, Result, anyhow, bail, ensure};')
s=rep(s,'use burn_store::burn_pack','use burn_store::bridge;\nuse burn_store::burn_pack')
s=rep(s,'/// Read a sidecar back into `optim`','''/// A burnpack moment as the row-major f32 matrix the sidecar stores.
fn pack_f32(tensor: PackTensor) -> Result<OwnedF32Tensor> {
    let data = bridge::into_data(tensor).map_err(|e| anyhow!("{e}"))?;
    Ok(OwnedF32Tensor::from_data(data))
}

/// Read a sidecar back into `optim`''')
s=rep(s,'use crate::export::{OwnedF32Tensor, to_owned_f32};','use crate::export::OwnedF32Tensor;')
wr('resume.rs',s)

//! On-box quantization validation (cuda feature) — the empirical proof behind
//! #96: that the ~12.8B Krea 2 base, quantized weight-only to int8 or int4,
//! actually fits a 24 GB GPU, and that the quantization is faithful on the REAL
//! weights (not just the tiny fixtures the offline tests bound).
//!
//! It loads a real Krea-2 denoiser (bf16 or scaled-fp8, auto-detected) at the
//! full `MmditConfig::krea2()` depth on cuda, quantized through the EXACT
//! trainer path ([`load_quant_module`]), then reports:
//!
//! 1. **Coverage** — how many base-linear sites quantized vs stayed full
//!    precision (every real site is block-aligned, so a nonzero "plain" count
//!    on the real model would be a bug, not a fixture quirk).
//! 2. **Resident VRAM** — read from `nvidia-smi` after the load. int8 ≈ 13–15 GB
//!    (12.8 GB int8 + ~1.6 GB f32 scales); int4 ≈ 8 GB (6.4 GB int4 + the same
//!    ~1.6 GB f32 scales) — the ~6 GB int4 saves is what unblocks a 24 GB step.
//! 3. **Load time** — wall time of the streamed load. It depends on whether the
//!    checkpoint is in the page cache, so compare runs in the same cache state.
//! 4. **Dequant error** — for a sample of sites, `max`/`mean` relative error of
//!    `dequantize(qN(W))` vs the checkpoint's own f32 `W`. int8 sits well under
//!    1% (bitsandbytes-int8 / Q8_0 regime); int4's 15 levels are coarser.
//!
//! Usage (on a Linux + NVIDIA host, after `cargo build --features cuda`);
//! `--quant` defaults to int8:
//!   cargo run --release -p loractl-core --features cuda --example quant_probe -- \
//!     /path/to/krea2_raw_fp8_scaled.safetensors [--quant int4]
//!
//! Not a numerics-golden target and never run in CI — it needs real multi-GB
//! weights and a 24 GB GPU. It is the manual gate before the #25 acceptance run.

fn main() -> anyhow::Result<()> {
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("build with --features cuda on a Linux+NVIDIA host");
    #[cfg(feature = "cuda")]
    run::main()
}

#[cfg(feature = "cuda")]
mod run {
    use anyhow::{Context, Result, anyhow, bail};
    use burn::tensor::Device;
    use loractl_core::TrainEvent;
    use loractl_core::bench::resident_vram_mib;
    use loractl_core::config::Quant;
    use loractl_core::diffusion_trainer::load_quant_module;
    use loractl_core::mmdit::{BaseLinear, Mmdit, MmditConfig};
    use loractl_core::quant::quant_value;
    use std::path::PathBuf;
    use std::str::FromStr;
    use std::time::Instant;

    /// `max` and `mean` relative error of `dequant(int8(w))` vs the f32 `w`,
    /// over the block-scale-normalized magnitude (guards against a
    /// near-zero-weight blowup).
    fn rel_error(quant_dequant: &[f32], reference: &[f32]) -> (f32, f32) {
        let denom = reference.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
        let mut max = 0f32;
        let mut sum = 0f32;
        for (q, r) in quant_dequant.iter().zip(reference) {
            let e = (q - r).abs() / denom;
            max = max.max(e);
            sum += e;
        }
        (max, sum / reference.len().max(1) as f32)
    }

    pub fn main() -> Result<()> {
        // Args: the denoiser path (first positional) and an optional
        // `--quant <int8|int4>` (default int8). `--quant none` is rejected —
        // the probe exists to measure a quantized load.
        let mut denoiser: Option<PathBuf> = None;
        let mut quant = Quant::Int8;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--quant" => {
                    let val = args.next().context("--quant needs a value (int8|int4)")?;
                    quant = Quant::from_str(&val).map_err(|e| anyhow::anyhow!(e))?;
                }
                _ => denoiser = Some(PathBuf::from(arg)),
            }
        }
        let denoiser = denoiser.context("arg 1: path to a real Krea-2 denoiser (.safetensors)")?;
        let value = match quant_value(quant) {
            Some(v) => v,
            None => bail!("--quant none is not a probe target; pass int8 or int4"),
        };
        let scheme_label = format!("int{}", value.size_bits());
        let device = Device::cuda(0);

        let base_vram = resident_vram_mib();
        println!(
            "loading {} as {scheme_label} at full krea2() depth...",
            denoiser.display()
        );

        // The exact trainer path: init on cuda, flip every aligned base linear
        // to a quantized placeholder, then stream the real weights in (one
        // transient f32 per site — never the full ~49 GB f32 model).
        let module = Mmdit::init(MmditConfig::krea2(), &device);
        let module = module.into_quantized(value, &device);
        let mut sink = |event: TrainEvent| {
            if let TrainEvent::Warning { message } = event {
                println!("  {message}");
            }
        };
        // Same default row-chunk threshold as `into_quantized` above, so the
        // skeleton and the streamed load agree on the chunk layout (#128).
        let chunk_bytes = u64::from(loractl_core::config::DEFAULT_DEQUANT_CHUNK_MIB) << 20;
        let started = Instant::now();
        let mut module = load_quant_module(
            module,
            &denoiser,
            &Mmdit::key_remap(),
            "MMDiT",
            value,
            chunk_bytes,
            None,
            &device,
            &mut sink,
        )?;
        // Uploads and quantize kernels are queued, so drain them before reading
        // the clock.
        device
            .sync()
            .map_err(|e| anyhow!("post-load sync: {e:?}"))?;
        println!("load time: {} ms", started.elapsed().as_millis());

        // Coverage.
        let sites = module.all_base_linears_mut();
        let quant_sites_count = sites
            .iter()
            .filter(|(_, b)| matches!(b, BaseLinear::Quant(_)))
            .count();
        let plain = sites.len() - quant_sites_count;
        println!(
            "coverage: {quant_sites_count} sites {scheme_label}, {plain} full-precision (of {})",
            sites.len()
        );

        // Resident VRAM, measured TWICE: right after the streaming load (which
        // leaves the transient f32 dequant pool pages cached — cubecl returns
        // fully-free pages only on an explicit cleanup), then after
        // `memory_cleanup` reclaims them. The reclaimed figure is the true
        // resident base the training loop sees (~1/8 of f32 for int4); the
        // difference is the streaming transients (identical for int8/int4, so
        // int4's win is the smaller reclaimed base, not smaller transients).
        let after_load = resident_vram_mib();
        device.memory_cleanup();
        device
            .sync()
            .map_err(|e| anyhow!("post-cleanup sync: {e:?}"))?;
        let after_reclaim = resident_vram_mib();
        let report = |label: &str, now: Option<u64>| match (base_vram, now) {
            (Some(before), Some(after)) => println!(
                "resident VRAM {label}: {after} MiB ({scheme_label} ≈ {} MiB above the {before} MiB baseline)",
                after.saturating_sub(before)
            ),
            (_, Some(after)) => println!("resident VRAM {label}: {after} MiB"),
            _ => println!("resident VRAM {label}: nvidia-smi unavailable"),
        };
        report("after load", after_load);
        report("after reclaim", after_reclaim);

        // Dequant fidelity on a spread of real sites: re-materialize each
        // sampled f32 weight from the checkpoint and compare to the quantized twin.
        // (Re-forcing a handful of tensors is cheap; the point is real-weight
        // error, which the tiny fixtures cannot show.)
        let mut snaps = if loractl_core::fp8::is_fp8_checkpoint(&denoiser)? {
            loractl_core::fp8::load_fp8_snapshots(&denoiser)?
        } else {
            // plain-safetensors snapshots aren't part of the public surface;
            // the real denoisers on the GPU host are all scaled-fp8 repacks, so
            // this arm is only reached by a bf16 snapshot — fall back to the
            // module's own store load for that case is out of scope here.
            anyhow::bail!(
                "dequant-error sampling supports scaled-fp8 checkpoints; got a plain checkpoint"
            )
        };
        let remapper = burn_store::KeyRemapper::from_patterns(Mmdit::key_remap().to_vec())
            .expect("valid remap");
        snaps = remapper.remap(snaps).0;
        let by_key: std::collections::HashMap<String, _> =
            snaps.into_iter().map(|s| (s.name.clone(), s)).collect();

        // Sample every ~40th quantized site for a spread across depth.
        let quant_sites: Vec<_> = sites
            .into_iter()
            .filter_map(|(p, b)| match b {
                BaseLinear::Quant(q) => Some((p, q)),
                BaseLinear::Plain(_) => None,
            })
            .collect();
        let step = (quant_sites.len() / 6).max(1);
        let mut worst = 0f32;
        println!("dequant error ({scheme_label} vs checkpoint f32), sampled:");
        for (path, q) in quant_sites.into_iter().step_by(step) {
            let key = format!("{path}.weight");
            let Some(snap) = by_key.get(&key) else {
                continue;
            };
            let ref_data =
                burn_store::bridge::to_data(snap).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let reference: Vec<f32> = ref_data.convert::<f32>().try_into_vec::<f32>().unwrap();
            // Dequantize the row chunks back into the full [d_out, d_in]
            // weight (#128) — diagnostics-only full-weight materialization.
            let dq: Vec<f32> = q
                .dequantized_weight()
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .unwrap();
            let (max, mean) = rel_error(&dq, &reference);
            worst = worst.max(max);
            println!("  {path:34} max {max:.4} mean {mean:.5}");
        }
        println!("worst sampled max-rel-error: {worst:.4}");

        Ok(())
    }
}

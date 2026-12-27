//! CPU-backend matmul probe: does `burn-flex` match `burn-ndarray`'s threaded
//! GEMM on the shape our dataset-encode phase is actually bound by?
//!
//! ## Why this exists
//!
//! The dataset encode runs on burn's ndarray backend, threaded through burn's
//! `rayon` feature (see the dependency's comment in `Cargo.toml`). burn 0.22
//! deprecates `burn-ndarray` in favour of `burn-flex`, and burn's maintainers
//! asked on [tracel-ai/burn#5332] whether flex matches the performance we are
//! getting from ndarray.
//!
//! This probe answers that question with the repo's own measurement primitives
//! rather than a stopwatch: the `RESULT`/`SANITY`/`MODEL` line schema, the
//! wall-sync timer, and the dead-graph guards (`loractl-bench`, #110).
//!
//! ## The shape
//!
//! `[1, seq, hidden] @ [1, hidden, hidden]`, defaulting to the
//! **seq 512 / hidden 2560** shape the numbers on burn#5332 were measured at
//! (2·512·2560·2560 = 6.71 GFLOP per matmul: 94.2 ms single-threaded vs 32.0 ms
//! threaded, on a 24-core x86_64 host). Keeping the default identical is the
//! point — it makes any number this probe prints directly comparable to the
//! ones already on the issue.
//!
//! ## The arms
//!
//! The backend and SIMD are Cargo features, so those arms are separate builds.
//! Threading is on in every build and is capped at run time with
//! `RAYON_NUM_THREADS=1 MATMUL_NUM_THREADS=1`.
//!
//! | build | backends | SIMD |
//! |---|---|---|
//! | (default) | NdArray | off¹ |
//! | `--features flex` | NdArray, Flex | off |
//! | `--features flex-simd` | NdArray, Flex | on, for both |
//!
//! ¹ ndarray's `simd` breaks `tests/grad_checkpointing.rs`'s bit-identical
//! replay assertion (Cargo.toml).
//!
//! `just flex-probe` runs the whole matrix and prints it as a table.
//!
//! ## What it checks besides speed
//!
//! A faster backend that computes something else is not a faster backend. When
//! both arms are compiled in, the probe compares flex's output against
//! ndarray's element-wise and prints a `PARITY` line; every arm is also run
//! through the `plausible()` dead-graph guard and the 2×-iters `SANITY` ratio,
//! so an elided or NaN-poisoned matmul is reported as such instead of as a very
//! fast one.
//!
//! On a small or contended host a `sanity=SUSPECT` verdict is often the harness
//! being right about the *host* rather than about the backend: the 2×-iters pass
//! runs with no warmup of its own, so a thread pool still spinning up during the
//! first pass makes the second look superlinearly cheap (a ratio below 2.0
//! rather than above). Raise `--iters` and re-run. If it stays SUSPECT, the
//! timing is not quotable — that is the whole point of the line.
//!
//! ## Observed baseline on burn 0.21 (popos, AMD Ryzen 9 3900X, 12c/24t, 2026-08-14)
//!
//! `just flex-probe --iters 20` at the default seq 512 / hidden 2560. Every arm
//! `sanity=ok` (1.94–2.05); `PARITY` identical across arms at `rel_to_scale
//! 6.3e-7`. Posted upstream on tracel-ai/burn#5332.
//!
//! | arm | ms | GFLOP/s |
//! |---|---|---|
//! | ndarray, 1 thread | 75.78 | 88.6 |
//! | ndarray, `multi-threads` | 32.27 | 207.9 |
//! | flex, scalar | 55.41 | 121.1 |
//! | flex + `rayon` | **11.09** | **604.9** |
//! | flex + `rayon` + `simd` | 11.14 | 602.4 |
//!
//! Two readings. **flex+rayon is ~2.9x faster than the threaded ndarray this
//! crate ships**, so the answer to burn's "match flex's performance" is that
//! flex wins outright — migration is now an optimization, not a hedge against
//! deprecation. And **`simd` does nothing on x86 here**: 11.09 vs 11.14 ms is
//! well inside the ~7% run-to-run spread the ndarray control showed
//! (31.9–34.1 ms across the five builds). burn-flex's `simd` forwards
//! `gemm/wasm-simd128-enable`, which is WASM-specific, so a pure GEMM on x86
//! plausibly has nothing to switch on — inference from the manifest, not
//! confirmed inside gemm.
//!
//! The ndarray arm reproducing the 32.0 ms from #5332 (32.27 here) is what makes
//! the rest of the table quotable: it is the known-good control.
//!
//! ## What it deliberately does NOT answer
//!
//! Whether we can *migrate* to flex. That needs two things this probe does not
//! do: the real encode phase on real Qwen weights (this is one matmul), and a
//! re-run of `tests/grad_checkpointing.rs` against a flex-backed trainer — the
//! bit-identity assertion that ndarray's SIMD already fails. Treat a good number
//! here as a green light to try those, not as a migration verdict.
//!
//! Usage:
//!   cargo run --release -p loractl-core --features flex-simd \
//!     --example cpu_backend_probe -- [--seq 512] [--hidden 2560] [--iters 10]
//!
//! [tracel-ai/burn#5332]: https://github.com/tracel-ai/burn/issues/5332

use anyhow::{Result, bail};
use burn::tensor::{Device, Tensor, TensorData};
use loractl_bench::{ModelLine, plausible};
use loractl_core::bench::BurnOpBench;

/// Deterministic pseudo-random values in [-1, 1] — identical on every backend
/// (no backend RNG involved), so every arm multiplies the identical matrices
/// and the `PARITY` comparison is a statement about the backends alone.
fn det_vals(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// One timed arm: the per-iteration `RESULT` line plus the materialized output
/// (for the cross-backend `PARITY` check and the dead-graph guard).
struct Arm {
    ms: f64,
    sanity: &'static str,
    x2_ratio: f64,
    out: Vec<f32>,
}

impl Arm {
    /// Say so, loudly, when the 2×-iters ratio lands outside `[SANITY_LOW,
    /// SANITY_HIGH]`. A `RESULT` line already carries `sanity=SUSPECT`, but the
    /// repo's rule is that such a timing must not be quoted at all — worth more
    /// than one token in a wide line nobody reads to the end of.
    fn warn_if_suspect(&self, label: &str) {
        if self.sanity != "ok" {
            println!(
                "WARNING {label} 2x-iters ratio {:.3} is out of band — work was elided or \
                 per-iteration cost is unstable; do NOT quote this timing",
                self.x2_ratio
            );
        }
    }
}

/// Time `[1, seq, hidden] @ [1, hidden, hidden]` on `device`.
///
/// The timed closure submits the matmul and nothing else — no readback, which
/// would fence inside the timed region. The output is materialized once,
/// afterwards, outside the measurement.
fn run_arm(
    label: &str,
    device: Device,
    seq: usize,
    hidden: usize,
    bench: BurnOpBench,
) -> Result<Arm> {
    let a = Tensor::<3>::from_data(
        TensorData::new(det_vals(seq * hidden, 0x5eed_1234), [1, seq, hidden]),
        &device,
    );
    let b = Tensor::<3>::from_data(
        TensorData::new(det_vals(hidden * hidden, 0x0b16_b00b), [1, hidden, hidden]),
        &device,
    );

    let result = bench.run(label, &device, || {
        let out = a.clone().matmul(b.clone());
        std::hint::black_box(&out);
    })?;

    let out = a
        .matmul(b)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("reading back {label}: {e:?}"))?;

    // 2·M·N·K for a dense matmul; the MODEL line below carries the terms.
    let flop = 2.0 * seq as f64 * hidden as f64 * hidden as f64;
    let (sanity, x2_ratio) = match result.sanity {
        Some(s) => (s.verdict(), s.ratio),
        None => ("none", f64::NAN),
    };
    let gflops = flop / (result.ms / 1e3) / 1e9;

    println!("{result} gflops={gflops:.2}");
    Ok(Arm {
        ms: result.ms,
        sanity,
        x2_ratio,
        out,
    })
}

/// Element-wise agreement between two arms' outputs: `(max_abs, ref_absmax,
/// rel_to_scale)`.
///
/// Reported, not asserted: the useful failure here is a *number*, since a
/// backend that disagrees in the 7th digit (a different reduction order) and one
/// that disagrees in the 1st (a broken kernel) need different responses.
///
/// The error is normalized against the reference's **magnitude scale**, not
/// per-element. Per-element relative error is the tempting metric and it is
/// useless here: the product of two zero-mean random matrices has entries
/// arbitrarily close to zero, so `|Δ| / |ref|` is dominated by whichever element
/// happened to land nearest zero and reports a huge number for outputs that
/// agree to a part in a million. (Measured: a run agreeing to `max_abs = 4.2e-5`
/// on entries of magnitude ~30 reported `max_rel = 2.0e-1` under that metric.)
#[cfg(feature = "flex")]
fn parity(reference: &[f32], other: &[f32]) -> (f64, f64, f64) {
    let mut max_abs = 0.0_f64;
    let mut ref_absmax = 0.0_f64;
    for (r, o) in reference.iter().zip(other) {
        max_abs = max_abs.max((*r as f64 - *o as f64).abs());
        ref_absmax = ref_absmax.max((*r as f64).abs());
    }
    let rel_to_scale = if ref_absmax > 0.0 {
        max_abs / ref_absmax
    } else {
        f64::NAN
    };
    (max_abs, ref_absmax, rel_to_scale)
}

/// `--flag value` parsing, matching the other probes in this directory.
fn arg_usize(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match args.iter().position(|a| a == flag) {
        Some(i) => match args.get(i + 1) {
            Some(v) => Ok(v.parse()?),
            None => bail!("{flag} needs a value"),
        },
        None => Ok(default),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seq = arg_usize(&args, "--seq", 512)?;
    let hidden = arg_usize(&args, "--hidden", 2560)?;
    let iters = arg_usize(&args, "--iters", 10)? as u32;
    let warmup = arg_usize(&args, "--warmup", 3)? as u32;
    let bench = BurnOpBench { iters, warmup };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "unset".into());
    // The two knobs the threaded arms respond to: burn-ndarray's `multi-threads`
    // pulls both `ndarray/rayon` and `matrixmultiply/threading`, and those read
    // different variables. Echo them so a reported number always carries the
    // thread configuration it was produced under.
    println!(
        "CONFIG seq={seq} hidden={hidden} iters={iters} warmup={warmup} \
         available_parallelism={threads} RAYON_NUM_THREADS={} MATMUL_NUM_THREADS={} \
         flex={} simd={}",
        env("RAYON_NUM_THREADS"),
        env("MATMUL_NUM_THREADS"),
        cfg!(feature = "flex"),
        cfg!(feature = "flex-simd"),
    );
    println!(
        "{}",
        ModelLine::new("cpu_matmul")
            .with("formula", "2*seq*hidden*hidden")
            .with("batch", 1)
            .with("seq", seq)
            .with("hidden", hidden)
            .with(
                "gflop_per_matmul",
                format!(
                    "{:.4}",
                    2.0 * seq as f64 * hidden as f64 * hidden as f64 / 1e9
                )
            )
            .with("dtype", "f32")
            .with(
                "excludes",
                "tensor-construction,host-readback,dataset-encode-overheads",
            )
    );

    let ndarray = run_arm(
        "ndarray_f32",
        loractl_core::cpu_device(),
        seq,
        hidden,
        bench,
    )?;
    if !plausible(&ndarray.out) {
        bail!("ndarray output failed the dead-graph guard (empty, non-finite, or all-zero)");
    }
    ndarray.warn_if_suspect("ndarray_f32");

    #[cfg(feature = "flex")]
    {
        let flex = run_arm("flex_f32", Device::flex(), seq, hidden, bench)?;
        if !plausible(&flex.out) {
            bail!("flex output failed the dead-graph guard (empty, non-finite, or all-zero)");
        }
        flex.warn_if_suspect("flex_f32");

        let (max_abs, ref_absmax, rel_to_scale) = parity(&ndarray.out, &flex.out);
        println!(
            "PARITY reference=ndarray_f32 other=flex_f32 max_abs={max_abs:.3e} \
             ref_absmax={ref_absmax:.3e} rel_to_scale={rel_to_scale:.3e}"
        );
        println!(
            "SPEEDUP flex_over_ndarray={:.3}x (ndarray {:.2} ms, flex {:.2} ms)",
            ndarray.ms / flex.ms,
            ndarray.ms,
            flex.ms
        );
    }
    #[cfg(not(feature = "flex"))]
    println!(
        "NOTE ndarray arm only ({:.2} ms) — rebuild with \
         --features flex[,flex-simd] for the comparison",
        ndarray.ms
    );

    Ok(())
}

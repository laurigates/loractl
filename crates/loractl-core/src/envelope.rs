//! The measured-fit envelope, and the pre-flight advisory that names it.
//!
//! Everything in this repo that says a Krea 2 step *fits* says it about one
//! point: **512px, int4 frozen base, block-level gradient checkpointing, on a
//! 24 GB RTX 4090** — 19.4 GB peak, zero panics, 3/3 steps, 196/196 sites
//! (ADR-0005 Addendum 3). Every other resolution is arithmetic. Until #179
//! nothing checked a config against that, so a `resolution: 1024` edit — one
//! line, no flag, no warning — bought a 3× trunk sequence and found out at
//! OOM time, minutes into an encode phase.
//!
//! This module is the check. It is **advisory, never fatal**: the hard
//! `bail!`s in [`DiffusionTrainer`](crate::DiffusionTrainer) are for illegal
//! *combinations*, and a large resolution is legal — it is merely unmeasured.
//! The output is a [`TrainEvent::Warning`](crate::TrainEvent::Warning), the
//! variant already documented as "a non-fatal issue worth surfacing to the
//! operator", so this adds nothing to the wire contract.
//!
//! Two rules the text obeys, both inherited from ADR-0005's withdrawal sweep
//! (`docs/adrs/0005-int4-training-vram-bound.md`, "Provenance and units"):
//!
//! 1. **No predicted peak.** The 19.4 GB figure carries two recorded, still
//!    open ambiguities — GB vs GiB (~7% at this magnitude) and total vs
//!    above-baseline. It is an anchor, not a budget, and subtracting a
//!    derived cost from it would restate an inference as a measurement.
//! 2. **What changes, and by how much — then go probe.** The advisory names
//!    the sequence at both resolutions and the retained block-input set at
//!    both, labels them derived, and hands over to `just step-probe`.
//!
//! Like the rest of `loractl-core`, this module renders nothing: it returns a
//! `String` and the caller decides whether anyone sees it.

use crate::config::{ModelVariant, Quant, TrainConfig};
use crate::mmdit::MmditConfig;

/// The only resolution the block-checkpointed int4 route has ever been
/// measured at: 512px on a 24 GB RTX 4090, 19.4 GB peak, **zero panics**,
/// 3/3 steps, 196/196 sites, ~4 GB headroom (ADR-0005 Addendum 3, from the
/// on-box run reported on #134/PR #135; the 300-step real run that closed
/// M14 is #25/PR #150, same route, same resolution). Read the addendum
/// before quoting the peak — its unit basis is explicitly unresolved.
pub const MEASURED_RESOLUTION: u32 = 512;

/// Peak device memory at [`MEASURED_RESOLUTION`], in GB as reported
/// (ADR-0005 Addendum 3). Quoted here only to say *which* run the envelope
/// is; the advisory never does arithmetic on it, because the addendum
/// records that neither the GB/GiB basis nor total-vs-above-baseline was
/// pinned.
pub const MEASURED_PEAK_GB: f64 = 19.4;

/// Bytes `checkpointed_step`'s capture phase retains at the peak: exactly
/// `layers × [batch, seq, features]` block-input residual streams, f32, all
/// co-resident because the reverse sweep drains them last-to-first
/// (`block_ckpt.rs:13-16`; the table is ADR-0008's, whose 384px and 512px
/// rows reproduce ADR-0005 Addendum 2's two measured anchors).
///
/// `batch` is a factor and not a constant on purpose: ADR-0008's figures are
/// batch-1 and it is explicit that they scale linearly, so dropping the term
/// would understate every non-default config by exactly the batch size.
fn retained_block_input_bytes(cfg: &MmditConfig, sequence_len: usize, batch: usize) -> u64 {
    (cfg.layers * sequence_len * cfg.features * 4 * batch) as u64
}

/// The pre-flight advisory for `config`, or `None` when it is inside the
/// measured envelope.
///
/// The size of the dataset does not matter: the step loop loads one batch at a
/// time, so the footprint is O(batch) (#175).
///
/// Returns **one** message or none — never a list, because the failure mode
/// this whole mechanism has to avoid is becoming a lint that fires on every
/// non-default config and gets tuned out.
pub fn preflight_advisory(config: &TrainConfig) -> Option<String> {
    // The envelope is a statement about the real 12.8B model on a 24 GB card.
    // `TinyKrea2` is the offline fixture — a 2-block toy whose whole point is
    // that it fits anywhere — so quoting 28 layers and 6144 features at it
    // would be a lie, and every offline test would carry a warning it cannot
    // act on.
    if !matches!(
        config.model.variant,
        ModelVariant::Krea2 | ModelVariant::Krea2Turbo
    ) {
        return None;
    }

    // The quant conjunct is not redundant. `quant: none` is not "inside the
    // envelope at any resolution" — it is outside it at *every* resolution,
    // and loudly so already (ADR-0005 Addendum 2: the unquantized step pinned
    // 67.9 GiB, int8's ~17.1 GB step OOMed). Warning about resolution there
    // would name the second-largest problem.
    if config.dataset.resolution > MEASURED_RESOLUTION && config.compute.quant != Quant::None {
        let (mmdit, _, vae, caption_tokens) = crate::krea2::variant_configs(config.model.variant);
        let compression = vae.spatial_compression();
        let batch = config.dataset.batch_size.max(1) as usize;
        let here = crate::mmdit::token_geometry(
            config.dataset.resolution,
            compression,
            mmdit.patch,
            caption_tokens,
        );
        let measured = crate::mmdit::token_geometry(
            MEASURED_RESOLUTION,
            compression,
            mmdit.patch,
            caption_tokens,
        );
        let here_gb = retained_block_input_bytes(&mmdit, here.sequence_len, batch) as f64 / 1e9;
        let measured_gb =
            retained_block_input_bytes(&mmdit, measured.sequence_len, batch) as f64 / 1e9;
        Some(format!(
            "dataset.resolution {} with compute.quant {} is outside the fit this repo has \
             measured. The one measured point is {MEASURED_RESOLUTION}px \
             ({MEASURED_PEAK_GB} GB peak, zero panics, 196/196 sites — ADR-0005 Addendum 3, \
             whose unit basis is unresolved, so it is an anchor and not a budget). At {}px the \
             trunk attends over {} tokens against {} at {MEASURED_RESOLUTION}px ({} image + {} \
             caption, padded to a multiple of {}), and the block inputs gradient checkpointing \
             retains grow from ~{measured_gb:.2} GB to ~{here_gb:.2} GB at batch {batch} \
             (derived from the capture contract, not measured — ADR-0008). Nothing at this size \
             has been measured: probe it first with `just step-probe <config> --steps 3`, and \
             read the result as zero-panic-or-not, never as a survived OOM storm.",
            config.dataset.resolution,
            // Lowercased so the advisory names the value the way a config
            // spells it (`quant: int4`), not the way `Debug` does.
            format!("{:?}", config.compute.quant).to_lowercase(),
            config.dataset.resolution,
            here.sequence_len,
            measured.sequence_len,
            here.image_tokens,
            caption_tokens,
            crate::mmdit::SEQUENCE_PAD,
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendKind, ComputeConfig, DatasetConfig, ModelConfig};
    use crate::mmdit::token_geometry;
    use figment::Figment;
    use figment::providers::{Format, Yaml};

    /// Krea 2's own geometry, spelled out so the table rows below read as the
    /// ADR's table and not as a call into the code they are checking.
    const KREA2_COMPRESSION: usize = 8;
    const KREA2_PATCH: usize = 2;
    const KREA2_CAPTION: usize = 512;

    #[test]
    fn token_geometry_reproduces_adr0008_table() {
        // docs/adrs/0008-host-offload-mechanism-and-scope.md, the resolution
        // table. 384px is the row with teeth: it is the ONLY one where the
        // 256-pad is not a no-op (1088 → 1280), so dropping the pad, or
        // dropping the fixed caption block, is invisible at 512/1024 and
        // fails here. All three rows are asserted for that reason.
        for (resolution, latent, image_tokens, sequence_len) in [
            (384, 48, 576, 1280),
            (512, 64, 1024, 1536),
            (1024, 128, 4096, 4608),
        ] {
            let g = token_geometry(resolution, KREA2_COMPRESSION, KREA2_PATCH, KREA2_CAPTION);
            assert_eq!(
                (g.latent, g.image_tokens, g.sequence_len),
                (latent, image_tokens, sequence_len),
                "{resolution}px"
            );
        }
    }

    #[test]
    fn token_geometry_is_the_derivation_the_bench_already_used() {
        // The extraction's contract with `StepWork::for_config`: image-only
        // (caption 0) must be exactly what the bench derived before, INCLUDING
        // the degenerate case it relies on to refuse a zero denominator. A
        // `max(1)` anywhere in the helper turns that refusal into a
        // fabricated `tok_s=`.
        assert_eq!(token_geometry(32, 8, 2, 0).image_tokens, 4);
        assert_eq!(token_geometry(8, 8, 2, 0).image_tokens, 0);
    }

    #[test]
    fn retained_block_inputs_reproduce_adr0008_bytes() {
        let cfg = MmditConfig::krea2();
        // ADR-0008: 28 × seq × 6144 × 4 B at batch 1 — 1.057 GB at 512px,
        // 3.171 GB at 1024px. Using `txtdim` (2560) instead of `features`
        // (6144), or dropping the ×4, misses both by more than 2×.
        let at = |seq, batch| retained_block_input_bytes(&cfg, seq, batch) as f64 / 1e9;
        assert!((at(1536, 1) - 1.057).abs() < 0.001, "{}", at(1536, 1));
        assert!((at(4608, 1) - 3.171).abs() < 0.001, "{}", at(4608, 1));
        // Batch is a factor, not a constant (ADR-0008 is explicit that its
        // figures are batch-1 and scale linearly). Without this row the term
        // could be dropped and every row above would still pass.
        assert!((at(1536, 2) - 2.114).abs() < 0.001, "{}", at(1536, 2));
    }

    /// A `krea2-comfyui.yaml`-shaped config: the real variant on the measured
    /// route, with `resolution` and `batch_size` as the variables.
    fn krea2_config(resolution: u32, quant: Quant) -> TrainConfig {
        TrainConfig {
            model: ModelConfig {
                base: "/path/to/comfyui/models".into(),
                variant: ModelVariant::Krea2,
                ..Default::default()
            },
            dataset: DatasetConfig {
                path: "/path/to/dataset".into(),
                resolution,
                batch_size: 1,
                ..Default::default()
            },
            compute: ComputeConfig {
                backend: BackendKind::Cuda,
                quant,
                grad_checkpointing: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn advisory_fires_for_1024px_int4() {
        // The acceptance criterion of #179, asserted as a string contract:
        // the derived sequence at this resolution, the measured point it is
        // being compared against, and the command that settles it.
        let message = preflight_advisory(&krea2_config(1024, Quant::Int4))
            .expect("1024px int4 is outside the measured envelope");
        assert!(message.contains("4608"), "{message}");
        assert!(message.contains("1536"), "{message}");
        assert!(message.contains("512px"), "{message}");
        assert!(message.contains("just step-probe"), "{message}");
        // Derived figures must be labelled as derived — ADR-0005 carries a
        // withdrawal sweep because inferred numbers were once stated as
        // measured.
        assert!(message.contains("derived"), "{message}");
        // And no predicted peak: the 19.4 GB anchor is quoted, never spent.
        assert!(!message.contains("will need"), "{message}");
    }

    #[test]
    fn no_advisory_at_the_measured_resolution() {
        // The false-positive gate at the boundary. `>` not `>=`: 512px IS the
        // measured point, so it is the one config that must never warn.
        assert!(preflight_advisory(&krea2_config(512, Quant::Int4)).is_none());
    }

    #[test]
    fn no_advisory_without_quant() {
        // `quant: none` is outside the envelope at every resolution and has
        // its own loud measured record (ADR-0005 Addendum 2); naming the
        // resolution there would name the second-largest problem.
        assert!(preflight_advisory(&krea2_config(1024, Quant::None)).is_none());
    }

    #[test]
    fn no_advisory_for_the_tiny_fixture_variant() {
        // What keeps the whole offline suite silent — and honest: 28 layers
        // and 6144 features are a lie about a 2-block, 64-feature fixture.
        let mut config = krea2_config(1024, Quant::Int4);
        config.model.variant = ModelVariant::TinyKrea2;
        assert!(preflight_advisory(&config).is_none());
    }

    /// The measured fit is Krea 2's, so no figure of it may be told to a
    /// MOSS-Image run.
    #[test]
    fn no_advisory_for_moss_image() {
        let mut config = krea2_config(1024, Quant::Int4);
        config.model.variant = ModelVariant::MossImage;
        assert!(preflight_advisory(&config).is_none());
    }

    #[test]
    fn no_advisory_for_any_shipped_example_config() {
        // Reads the real files rather than a copy, so raising a shipped
        // example's resolution fails HERE instead of shipping an example that
        // warns about itself.
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/examples");
        let mut checked = 0;
        for entry in std::fs::read_dir(dir).expect("config/examples exists") {
            let path = entry.expect("readable entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("yaml") {
                continue;
            }
            let config: TrainConfig = Figment::new()
                .merge(Yaml::file(&path))
                .extract()
                .unwrap_or_else(|e| panic!("{} parses into TrainConfig: {e}", path.display()));
            assert_eq!(
                preflight_advisory(&config),
                None,
                "{} advises",
                path.display()
            );
            checked += 1;
        }
        // The loop passes vacuously over an empty or renamed directory.
        assert!(checked >= 6, "only {checked} example configs were checked");
    }
}

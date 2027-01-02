//! A name-keyed set of LoRA adapters injected across a module tree — the
//! generalization at the heart of milestone 6 (#17).
//!
//! Where [`LoraLinear`](crate::lora::LoraLinear) adapts exactly one
//! [`Linear`](burn::nn::Linear), [`LoraAdapters`] holds a *dynamic set* of
//! [`LoraDelta`]s keyed by the module path of the layer each one adapts (e.g.
//! `transformer.h.0.attn.c_attn`). A forward pass through the base model, at
//! every injectable site, calls [`LoraAdapters::apply`] with that site's path:
//! if a delta is registered for it the scaled low-rank update is added to the
//! layer's output, otherwise the output passes through untouched. This is what
//! lets a single adapter set ride on top of an *unmodified* base whose LoRA
//! targets number in the dozens — a diffusion DiT — instead of hard-coding one
//! wrapped layer.
//!
//! ## Why a `Vec`, not a `HashMap`
//!
//! The deltas must be **trainable**, which means burn's autodiff, `AdamConfig`,
//! and `GradientsParams::from_grads` all have to *see* them as module children.
//! burn's `#[derive(Module)]` treats `Vec<T: Module>` as a first-class param
//! container (it visits each element by `ParamId`), but a `HashMap` is **not** a
//! `Module` — so the deltas live in a `Vec` and the parallel `targets: Vec<String>`
//! (a `#[module(skip)]` non-parameter) carries the path each `deltas[i]` adapts.
//! [`get`](LoraAdapters::get) is a linear scan over `targets`; the target count
//! is small (tens, not thousands) and each is hit once per forward, so the scan
//! is not worth a non-`Module` index.
//!
//! ## Invariant
//!
//! Like the rest of `loractl-core`, this module emits no output and imports no
//! CLI — it is pure `Module` + functions.

use crate::config::{LoraConfig, TargetSpec};
use crate::family::FamilyInfo;
use crate::lora::LoraDelta;
use anyhow::{Context, Result, bail};
use burn::module::Module;
use burn::tensor::{Device, Tensor};
use regex::Regex;

/// A dynamic, name-keyed set of LoRA deltas injected across a base module tree.
///
/// `deltas[i]` is the low-rank update for the layer at `targets[i]`. The two
/// vectors are kept in lockstep: `deltas` is a burn param container (trainable,
/// visible to autodiff and the optimizer) and `targets` is skipped metadata
/// (module paths, not tensors). Build one with [`build_adapters`] from a base
/// model's [injectable sites](crate::gpt2::Gpt2::injectable_sites), or by struct
/// literal in tests.
#[derive(Module, Debug)]
pub struct LoraAdapters {
    /// The low-rank updates, one per registered target, in registration order.
    /// A burn param container so every delta is trainable.
    pub deltas: Vec<LoraDelta>,
    /// The module path each `deltas[i]` adapts (e.g.
    /// `transformer.h.0.attn.c_attn`). Skipped: paths are metadata, not tensors.
    #[module(skip)]
    pub targets: Vec<String>,
}

impl LoraAdapters {
    /// The delta registered for `path`, or `None` if no adapter targets it.
    ///
    /// A linear scan over `targets` (see the [module docs](self) for why a
    /// `Vec`, not a map).
    pub fn get(&self, path: &str) -> Option<&LoraDelta> {
        self.targets
            .iter()
            .position(|t| t == path)
            .map(|i| &self.deltas[i])
    }

    /// Add this site's low-rank update to a base layer's output.
    ///
    /// `base_out` is the output the target `Linear` already produced from `x`;
    /// `x` is that same input. The result is `base_out` plus `delta.forward(x)`
    /// for every delta that targets `path`; with none it is `base_out` unchanged.
    /// [`build_adapters`] registers at most one per path, and the preview sampler
    /// adds a second ([`crate::image_sample`]). This is the single call every
    /// injection site makes.
    pub fn apply<const D: usize>(
        &self,
        path: &str,
        x: Tensor<D>,
        base_out: Tensor<D>,
    ) -> Tensor<D> {
        self.targets
            .iter()
            .zip(&self.deltas)
            .filter(|(target, _)| *target == path)
            .fold(base_out, |out, (_, delta)| out + delta.forward(x.clone()))
    }
}

/// One injectable `Linear` site in a base model: its module path and the
/// input/output widths a delta attached to it must match.
///
/// A base model advertises its sites (e.g. via
/// [`Gpt2::injectable_sites`](crate::gpt2::Gpt2::injectable_sites)) and
/// [`build_adapters`] sizes a [`LoraDelta`] to each matched site.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSite {
    /// The layer's module path, matched against config target patterns.
    pub path: String,
    /// Input width of the target `Linear` (`A`'s input width).
    pub d_in: usize,
    /// Output width of the target `Linear` (`B`'s output width).
    pub d_out: usize,
}

/// Each target spec with its pattern compiled, in config order. An invalid
/// pattern is an error naming its index and text.
fn compile_targets(cfg: &LoraConfig) -> Result<Vec<(Regex, &TargetSpec)>> {
    cfg.targets
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let re = Regex::new(&spec.pattern).with_context(|| {
                format!(
                    "lora.targets[{i}].pattern = {:?} is not a valid regex",
                    spec.pattern
                )
            })?;
            Ok((re, spec))
        })
        .collect()
}

/// Reject `cfg.targets` when a pattern is not a valid regex or when no pattern
/// matches any of `sites`. Needs only the site list, so it runs before a model
/// is loaded.
pub fn validate_targets(sites: &[LoraSite], cfg: &LoraConfig) -> Result<()> {
    let compiled = compile_targets(cfg)?;
    let matched = |site: &LoraSite| compiled.iter().any(|(re, _)| re.is_match(&site.path));
    if !sites.iter().any(matched) {
        bail!(
            "no injectable site matched lora.targets — the model advertises {} sites with \
             paths like {}",
            sites.len(),
            sites.first().map_or("(none)", |s| s.path.as_str())
        );
    }
    Ok(())
}

/// A warning for when `cfg.targets` match sites of `family`'s denoiser and none
/// of them is in its blocks, where nearly all of its weights are.
pub(crate) fn missed_blocks_warning(
    family: &FamilyInfo,
    sites: &[LoraSite],
    cfg: &LoraConfig,
) -> Result<Option<String>> {
    let compiled = compile_targets(cfg)?;
    let matched: Vec<&LoraSite> = sites
        .iter()
        .filter(|site| compiled.iter().any(|(re, _)| re.is_match(&site.path)))
        .collect();
    let blocks = Regex::new(family.block_targets)?;
    let Some(first) = matched.first() else {
        return Ok(None);
    };
    if matched.iter().any(|site| blocks.is_match(&site.path)) {
        return Ok(None);
    }
    Ok(Some(format!(
        "lora.targets match {} of {}'s {} injectable sites and none in its blocks, so the blocks \
         will not train (the first match is {}); the pattern for every block is '{}'",
        matched.len(),
        family.name,
        sites.len(),
        first.path,
        family.block_targets
    )))
}

/// Build the adapter set for a base model from its injectable `sites` and the
/// run's [`LoraConfig`].
///
/// Each site whose `path` matches at least one `cfg.targets` pattern gets a
/// [`LoraDelta`] sized to that site, using the matching
/// [`TargetSpec`](crate::config::TargetSpec)'s per-target `rank`/`alpha` override
/// where present and the global `cfg.rank`/`cfg.alpha` otherwise. Sites matching
/// no pattern get no adapter. Registration order follows `sites`, so the
/// resulting `deltas`/`targets` are aligned with the model's site enumeration.
///
/// Errors if a target pattern is not a valid regex. [`validate_targets`] makes
/// the same check without a device, and also rejects a set that matches no site.
pub fn build_adapters(
    sites: &[LoraSite],
    cfg: &LoraConfig,
    device: &Device,
) -> Result<LoraAdapters> {
    let compiled = compile_targets(cfg)?;

    let mut deltas = Vec::new();
    let mut targets = Vec::new();
    for site in sites {
        if let Some((_, spec)) = compiled.iter().find(|(re, _)| re.is_match(&site.path)) {
            let rank = spec.rank.unwrap_or(cfg.rank) as usize;
            let alpha = spec.alpha.unwrap_or(cfg.alpha) as f64;
            let dropout = cfg.dropout as f64;
            deltas.push(LoraDelta::new(
                site.d_in, site.d_out, rank, alpha, dropout, device,
            ));
            targets.push(site.path.clone());
        }
    }
    Ok(LoraAdapters { deltas, targets })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LoraConfig, TargetSpec};
    use crate::cpu_device;

    #[test]
    fn per_target_rank_and_alpha_overrides_win_over_globals() {
        // Every existing call passes `TargetSpec { rank: None, alpha: None }`, so
        // `spec.rank.unwrap_or(cfg.rank)` / `spec.alpha.unwrap_or(cfg.alpha)` are
        // never exercised with `Some`. A bug ignoring the overrides (always using
        // the globals) would pass. Pin both the override and the fallthrough.
        let device = cpu_device();
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            targets: vec![
                TargetSpec {
                    pattern: "foo".into(),
                    rank: Some(16),
                    alpha: Some(64.0),
                },
                TargetSpec {
                    pattern: "bar".into(),
                    rank: None,
                    alpha: None,
                },
            ],
        };
        let sites = vec![
            LoraSite {
                path: "foo".into(),
                d_in: 10,
                d_out: 20,
            },
            LoraSite {
                path: "bar".into(),
                d_in: 10,
                d_out: 20,
            },
        ];

        let set = build_adapters(&sites, &cfg, &device).unwrap();
        assert_eq!(set.deltas.len(), 2);
        assert_eq!(set.targets, vec!["foo".to_string(), "bar".to_string()]);

        // foo: override rank 16 / alpha 64 → A is [d_in, 16], scaling 64/16 = 4.
        assert_eq!(set.deltas[0].lora_a.weight.dims(), [10, 16]);
        assert_eq!(set.deltas[0].lora_b.weight.dims(), [16, 20]);
        assert_eq!(set.deltas[0].scaling, 64.0 / 16.0);

        // bar: no override → global rank 4 / alpha 8 → A is [d_in, 4], scaling 2.
        assert_eq!(set.deltas[1].lora_a.weight.dims(), [10, 4]);
        assert_eq!(set.deltas[1].scaling, 8.0 / 4.0);
    }

    fn config(pattern: &str) -> LoraConfig {
        LoraConfig {
            targets: vec![TargetSpec {
                pattern: pattern.into(),
                rank: None,
                alpha: None,
            }],
            ..LoraConfig::default()
        }
    }

    /// An invalid pattern is an error from both entry points, not a panic, and
    /// a pattern that matches nothing is refused with an example path.
    #[test]
    fn bad_target_patterns_are_errors() {
        let sites = [LoraSite {
            path: "blocks.0.attn.wq".into(),
            d_in: 4,
            d_out: 4,
        }];
        validate_targets(&sites, &config(r"blocks\.")).unwrap();

        let invalid = config("blocks.(");
        for err in [
            validate_targets(&sites, &invalid).unwrap_err(),
            build_adapters(&sites, &invalid, &cpu_device()).unwrap_err(),
        ] {
            let msg = format!("{err:#}");
            assert!(msg.contains("lora.targets[0].pattern"), "{msg}");
            assert!(msg.contains("blocks.("), "{msg}");
        }

        let err = validate_targets(&sites, &config("nothing")).unwrap_err();
        assert!(err.to_string().contains("blocks.0.attn.wq"), "{err}");
    }
}

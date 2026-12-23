//! Per-tag caption dropout (#220): which tags a cached caption variant drops,
//! and which variant a step trains on.
//!
//! Every distinct tag subset is a distinct conditioning tensor (60 MiB on Krea
//! 2), so subsets cannot be drawn freely per step. Each caption gets
//! [`caption_tag_dropout_variants`] subsets, encoded once by
//! [`crate::dataset::prepare_dataset`], and training cycles through them.
//!
//! [`caption_tag_dropout_variants`]: crate::config::DatasetConfig::caption_tag_dropout_variants

use crate::config::DatasetConfig;
use crate::dataset::{CaptionDropout, ConditioningChoice, ConditioningPolicy, fnv1a64, splitmix64};
use crate::metadata::caption_tags;
use anyhow::Result;

/// Keeps these draws unrelated to every other use of splitmix64 in the crate.
const TAG_DROPOUT_DOMAIN: u64 = 0x7461_675f_6472_6f70; // "tag_drop"

/// Uniform in `[0, 1)`, a pure function of `(stem, variant, tag)`.
///
/// The stem is part of the key so images do not all drop the same tag position
/// together. The run seed is not: runs that differ only in seed or learning
/// rate then share one cache.
fn tag_uniform(stem: &str, variant: u32, tag: usize) -> f64 {
    let h = splitmix64(TAG_DROPOUT_DOMAIN ^ fnv1a64(stem));
    let h = splitmix64(h ^ u64::from(variant));
    let h = splitmix64(h ^ tag as u64);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Whether `caption` has a tag that dropout may remove.
pub(crate) fn has_droppable_tags(caption: &str, keep: u32) -> bool {
    caption_tags(caption).len() > keep as usize
}

/// The text of variant `variant` of `caption`: its comma-separated tags with
/// each one after the first `keep` dropped with probability `rate`,
/// independently. `None` when nothing was dropped, so the caller keeps the
/// caption (and its cache entry) as written. `Some("")` when everything was.
///
/// Does not depend on the number of variants, so raising it encodes only the
/// new ones.
pub fn tag_variant(
    caption: &str,
    stem: &str,
    variant: u32,
    rate: f32,
    keep: u32,
) -> Option<String> {
    let tags = caption_tags(caption);
    let kept: Vec<&str> = tags
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < keep as usize || tag_uniform(stem, variant, i) >= f64::from(rate))
        .map(|(_, tag)| *tag)
        .collect();
    (kept.len() < tags.len()).then(|| kept.join(", "))
}

/// Which cached variant each step trains on: one per epoch, in turn.
///
/// Cycling rather than drawing visits every variant of an image equally often.
/// With at least as many variants as epochs, each visit gets its own subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TagDropout {
    variants: u32,
    batches_per_epoch: u64,
}

impl TagDropout {
    fn variant(&self, step: u64) -> u32 {
        (((step.max(1) - 1) / self.batches_per_epoch) % u64::from(self.variants)) as u32
    }
}

/// The caption dropout a run applies: whole captions (#219), tags (#220), or
/// both. Whole-caption dropout is decided first and wins, as in kohya.
///
/// A pure function of `(seed, global step, row)`, so a resumed run reproduces
/// the original's choices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptionPolicy {
    whole: Option<CaptionDropout>,
    tags: Option<TagDropout>,
}

impl CaptionPolicy {
    /// The policy for a run, or `None` when both rates are `0.0`: the caller
    /// then uses [`load_batch`](crate::dataset::PreparedDataset::load_batch)
    /// and nothing is drawn. `batches_per_epoch` is the number of batch plans.
    pub fn from_config(
        config: &DatasetConfig,
        seed: u64,
        batches_per_epoch: usize,
    ) -> Result<Option<Self>> {
        let policy = Self {
            whole: CaptionDropout::from_config(config, seed)?,
            tags: (config.caption_tag_dropout_rate > 0.0).then_some(TagDropout {
                variants: config.caption_tag_dropout_variants,
                batches_per_epoch: batches_per_epoch.max(1) as u64,
            }),
        };
        Ok((policy.whole.is_some() || policy.tags.is_some()).then_some(policy))
    }

    /// The whole-caption half, when its rate is above zero.
    pub fn whole_caption(&self) -> Option<&CaptionDropout> {
        self.whole.as_ref()
    }
}

impl ConditioningPolicy for CaptionPolicy {
    fn choose(&self, step: u64, row: usize) -> ConditioningChoice {
        let whole = self
            .whole
            .map_or(ConditioningChoice::Cached, |w| w.choose(step, row));
        match (whole, &self.tags) {
            (ConditioningChoice::Cached, Some(tags)) => {
                ConditioningChoice::Variant(tags.variant(step))
            }
            (choice, _) => choice,
        }
    }
}

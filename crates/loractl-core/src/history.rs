//! Which runs trained an adapter, and on what data (#296).
//!
//! The rest of the `__metadata__` header ([`crate::metadata`]) is built from
//! the current config and dataset, so after a resume it describes the last run
//! as if it had trained every step. This module adds a list with one
//! [`RunRecord`] per run: a resume copies its source's list and appends its own
//! entry.
//!
//! Both keys carry the `ss_loractl_` prefix because no other tool reads them.
//! The header travels with every shared LoRA, so an entry holds a dataset
//! *hash* and an image count, never a caption, an image name or a path.

use crate::metadata::LoraMetadata;
use serde::{Deserialize, Serialize};

/// `__metadata__` key of the run history: a JSON list of [`RunRecord`]s, oldest
/// first.
pub const RUN_HISTORY_KEY: &str = "ss_loractl_run_history";

/// `__metadata__` key of the dataset hash of the last run that trained a step
/// ([`PreparedDataset::content_hash`](crate::dataset::PreparedDataset::content_hash)).
/// The same value as in that run's [`RunRecord`].
pub const DATASET_HASH_KEY: &str = "ss_loractl_dataset_hash";

/// One run that contributed steps to an adapter.
///
/// Absent fields are unknown. An entry with [`Self::unrecorded`] set stands for
/// steps whose run left no history: an older loractl, `metadata.embed: false`,
/// or another tool.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// The first global step this run trained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_step: Option<u64>,
    /// The last global step this run had trained when the file was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_step: Option<u64>,
    /// Set when nothing but the step range (if that) is known.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unrecorded: bool,
    /// Unix seconds when the run started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    /// The hash of the images and captions it trained on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_hash: Option<String>,
    /// How many images that dataset had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<usize>,
    /// The peak learning rate (`optim.lr`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f64>,
    /// The file name, never the path, of the adapter it resumed from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed_from: Option<String>,
}

/// The history in a header, or `None` when it has none that parses.
pub fn read_history(meta: &LoraMetadata) -> Option<Vec<RunRecord>> {
    serde_json::from_str(meta.get(RUN_HISTORY_KEY)?).ok()
}

/// The history a run resuming from a file with this header starts from.
///
/// A source without a usable history gets one unrecorded entry, so the steps it
/// brings are not credited to the run that resumes it. A history that ends at
/// another step than the header's `ss_steps` was not written with these
/// weights, and counts as unusable.
pub(crate) fn inherited_history(meta: &LoraMetadata) -> Vec<RunRecord> {
    let steps = meta.get("ss_steps").and_then(|s| s.parse::<u64>().ok());
    if let Some(history) = read_history(meta)
        && let Some(last) = history.last()
        && last.last_step == steps
    {
        return history;
    }
    if steps == Some(0) {
        return Vec::new();
    }
    vec![RunRecord {
        first_step: steps.map(|_| 1),
        last_step: steps,
        unrecorded: true,
        ..Default::default()
    }]
}

/// `inherited` plus `run`, for a file written after `steps_done` steps.
///
/// A run that has trained no step adds no entry: running a finished config
/// again did not contribute to the weights.
pub(crate) fn history_at(
    inherited: &[RunRecord],
    run: &RunRecord,
    steps_done: u64,
) -> Vec<RunRecord> {
    let mut history = inherited.to_vec();
    if run.first_step.is_some_and(|first| first <= steps_done) {
        history.push(RunRecord {
            last_step: Some(steps_done),
            ..run.clone()
        });
    }
    history
}

/// The sentence a resume adds to its warning when `run` trains on a different
/// dataset than the last run in `inherited`, or `None` when they match or the
/// earlier one was not recorded.
///
/// A warning, never a refusal: extending a dataset between runs is supported.
pub(crate) fn dataset_change_note(inherited: &[RunRecord], run: &RunRecord) -> Option<String> {
    let last = inherited.last()?;
    let (before, now) = (last.dataset_hash.as_ref()?, run.dataset_hash.as_ref()?);
    if before == now {
        return None;
    }
    let count = |images: Option<usize>| match images {
        Some(1) => "1 image".to_string(),
        Some(n) => format!("{n} images"),
        None => "an unknown number of images".to_string(),
    };
    Some(format!(
        "The dataset has CHANGED since the source was trained: images or captions \
         differ ({} then, {} now). The remaining steps use the current ones.",
        count(last.images),
        count(run.images),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(pairs: &[(&str, &str)]) -> LoraMetadata {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn run(first: u64, last: Option<u64>, hash: &str) -> RunRecord {
        RunRecord {
            first_step: Some(first),
            last_step: last,
            dataset_hash: Some(hash.into()),
            images: Some(3),
            ..Default::default()
        }
    }

    #[test]
    fn a_source_without_a_usable_history_is_marked_unrecorded() {
        let unrecorded = |steps: Option<u64>| {
            vec![RunRecord {
                first_step: steps.map(|_| 1),
                last_step: steps,
                unrecorded: true,
                ..Default::default()
            }]
        };
        assert_eq!(inherited_history(&header(&[])), unrecorded(None));
        assert_eq!(
            inherited_history(&header(&[("ss_steps", "500")])),
            unrecorded(Some(500))
        );
        for unusable in [
            "not json",
            "[]",
            r#"[{"first_step":1,"last_step":400}]"#,
            r#"[{"first_step":"one"}]"#,
        ] {
            assert_eq!(
                inherited_history(&header(&[("ss_steps", "500"), (RUN_HISTORY_KEY, unusable)])),
                unrecorded(Some(500)),
                "{unusable}"
            );
        }
        assert!(inherited_history(&header(&[("ss_steps", "0")])).is_empty());

        // The control: a list that matches the step count is taken as it is.
        assert_eq!(
            inherited_history(&header(&[
                ("ss_steps", "500"),
                (RUN_HISTORY_KEY, r#"[{"first_step":1,"last_step":500}]"#),
            ])),
            vec![RunRecord {
                first_step: Some(1),
                last_step: Some(500),
                ..Default::default()
            }]
        );
    }

    #[test]
    fn a_run_adds_its_entry_only_once_it_has_trained_a_step() {
        let earlier = vec![run(1, Some(500), "a")];
        let current = run(501, None, "b");
        assert_eq!(history_at(&earlier, &current, 500), earlier);
        assert_eq!(
            history_at(&earlier, &current, 700),
            vec![run(1, Some(500), "a"), run(501, Some(700), "b")]
        );
    }

    #[test]
    fn a_changed_dataset_is_noted_and_an_unknown_one_is_not() {
        let earlier = [run(1, Some(500), "a")];
        let mut grown = run(501, None, "b");
        grown.images = Some(4);
        let note = dataset_change_note(&earlier, &grown).expect("the hash differs");
        assert!(note.contains("3 images then, 4 images now"), "{note}");
        assert_eq!(dataset_change_note(&earlier, &run(501, None, "a")), None);

        let unrecorded = inherited_history(&header(&[("ss_steps", "500")]));
        assert_eq!(dataset_change_note(&unrecorded, &grown), None);
    }
}

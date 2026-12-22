//! A read-only report on a dataset's captions: files the scan would skip or
//! train without a caption, captions missing the trigger, and phrases almost
//! every caption shares.
//!
//! The shared phrases matter because a caption can only separate an attribute
//! from the subject if some captions lack it. An attribute named in nearly
//! every caption always co-occurs with the trigger, so training has little to
//! tell the two apart by.

use crate::dataset::{is_dataset_image, read_caption};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Image formats a user may expect to be trained on, but the scan skips.
const SKIPPED_EXTENSIONS: [&str; 10] = [
    "webp", "bmp", "gif", "tif", "tiff", "avif", "heic", "heif", "jxl", "jfif",
];

/// Words that say nothing on their own; a shared phrase neither starts nor
/// ends with one.
const STOP_WORDS: [&str; 24] = [
    "a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "or", "by", "for", "from", "is",
    "are", "her", "his", "their", "its", "she", "he", "they", "it",
];

/// The longest shared phrase reported, in words.
const MAX_PHRASE_WORDS: usize = 5;

/// The share of captions a phrase must appear in to be reported.
const SHARED_FRACTION: f64 = 0.8;

/// Below this many captions, "nearly every caption" means nothing.
const MIN_CAPTIONS_FOR_SHARED: usize = 4;

/// What [`check_captions`] found. Paths are sorted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionReport {
    /// Images training would read.
    pub images: usize,
    /// Images whose caption is non-empty.
    pub captioned: usize,
    /// Images with no caption file.
    pub missing: Vec<PathBuf>,
    /// Images whose caption file is empty.
    pub empty: Vec<PathBuf>,
    /// Images with a caption that contains none of the trigger words. Empty
    /// when no trigger words were given.
    pub without_trigger: Vec<PathBuf>,
    /// Images in a format training skips.
    pub skipped: Vec<PathBuf>,
    /// `.txt` files with no image of the same stem.
    pub orphaned: Vec<PathBuf>,
    /// Phrases most captions share, with the number of captions containing
    /// each; most frequent first. Trigger words are excluded.
    pub shared: Vec<(String, usize)>,
}

/// Inspect the captions in dataset folder `dir`. Only reads.
pub fn check_captions(dir: &Path, trigger_words: &[String]) -> Result<CaptionReport> {
    let mut images = Vec::new();
    let mut skipped = Vec::new();
    let mut texts = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading dataset directory {}", dir.display()))?
    {
        let path = entry?.path();
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        if is_dataset_image(&path) {
            images.push(path);
        } else if extension
            .as_deref()
            .is_some_and(|e| SKIPPED_EXTENSIONS.contains(&e))
        {
            skipped.push(path);
        } else if extension.as_deref() == Some("txt") {
            texts.push(path);
        }
    }
    if images.is_empty() && skipped.is_empty() {
        bail!("no images found in {}", dir.display());
    }
    images.sort();
    skipped.sort();
    texts.sort();

    let stems: BTreeSet<PathBuf> = images
        .iter()
        .chain(&skipped)
        .map(|p| p.with_extension(""))
        .collect();
    let orphaned = texts
        .into_iter()
        .filter(|p| !stems.contains(&p.with_extension("")))
        .collect();

    let triggers: Vec<Vec<String>> = trigger_words
        .iter()
        .map(|t| words(t))
        .filter(|t| !t.is_empty())
        .collect();
    let mut missing = Vec::new();
    let mut empty = Vec::new();
    let mut without_trigger = Vec::new();
    let mut captions = Vec::new();
    for image in &images {
        match read_caption(image)? {
            None => missing.push(image.clone()),
            Some(caption) if caption.is_empty() => empty.push(image.clone()),
            Some(caption) => {
                let all = words(&caption);
                if !triggers.is_empty() && !triggers.iter().any(|t| contains(&all, t)) {
                    without_trigger.push(image.clone());
                }
                captions.push(caption);
            }
        }
    }

    Ok(CaptionReport {
        images: images.len(),
        captioned: captions.len(),
        missing,
        empty,
        without_trigger,
        skipped,
        orphaned,
        shared: shared_phrases(&captions, &triggers),
    })
}

/// Lowercased words, split on everything but letters, digits, `-`, `_` and `'`.
fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '_' | '\'')))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// `caption` on one line, prefixed with `trigger` unless it already contains it.
pub fn with_trigger(caption: &str, trigger: Option<&str>) -> String {
    let caption = caption.split_whitespace().collect::<Vec<_>>().join(" ");
    match trigger.map(str::trim) {
        Some(trigger) if !contains(&words(&caption), &words(trigger)) => {
            format!("{trigger}, {caption}")
        }
        _ => caption,
    }
}

fn contains(haystack: &[String], needle: &[String]) -> bool {
    needle.is_empty() || haystack.windows(needle.len()).any(|w| w == needle)
}

/// Every reportable phrase in one caption. Phrases do not cross punctuation or
/// a trigger.
fn phrases(caption: &str, triggers: &[Vec<String>]) -> BTreeSet<Vec<String>> {
    let is_stop = |w: &String| STOP_WORDS.contains(&w.as_str());
    let mut out = BTreeSet::new();
    for clause in caption.split([',', '.', ';', ':', '!', '?', '(', ')', '\n']) {
        let clause = words(clause);
        let mut in_trigger = vec![false; clause.len()];
        for trigger in triggers {
            for start in 0..clause.len() {
                if clause[start..].starts_with(trigger) {
                    in_trigger[start..start + trigger.len()].fill(true);
                }
            }
        }
        for start in 0..clause.len() {
            for end in start + 1..=clause.len().min(start + MAX_PHRASE_WORDS) {
                if in_trigger[end - 1] {
                    break;
                }
                if !is_stop(&clause[start]) && !is_stop(&clause[end - 1]) {
                    out.insert(clause[start..end].to_vec());
                }
            }
        }
    }
    out
}

/// Phrases in at least [`SHARED_FRACTION`] of `captions`. A phrase is dropped
/// when a longer one containing it is just as frequent.
fn shared_phrases(captions: &[String], triggers: &[Vec<String>]) -> Vec<(String, usize)> {
    if captions.len() < MIN_CAPTIONS_FOR_SHARED {
        return Vec::new();
    }
    let mut counts: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    for caption in captions {
        for phrase in phrases(caption, triggers) {
            *counts.entry(phrase).or_default() += 1;
        }
    }
    let threshold = (captions.len() as f64 * SHARED_FRACTION).ceil() as usize;
    counts.retain(|_, count| *count >= threshold);
    let mut shared: Vec<(String, usize)> = counts
        .iter()
        .filter(|(phrase, count)| {
            !counts.iter().any(|(longer, n)| {
                longer.len() > phrase.len() && n == *count && contains(longer, phrase)
            })
        })
        .map(|(phrase, count)| (phrase.join(" "), *count))
        .collect();
    shared.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    shared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared(captions: &[&str], trigger: &str) -> Vec<(String, usize)> {
        let captions: Vec<String> = captions.iter().map(|c| c.to_string()).collect();
        shared_phrases(&captions, &[words(trigger)])
    }

    #[test]
    fn a_phrase_in_nearly_every_caption_is_reported_once_at_full_length() {
        let found = shared(
            &[
                "sks woman with tight braids, outdoors",
                "sks woman, tight braids, in a kitchen",
                "sks woman with Tight Braids at a desk",
                "sks woman with her hair in tight braids",
                "sks woman with loose hair",
            ],
            "sks woman",
        );
        assert_eq!(found, vec![("tight braids".to_string(), 4)]);
    }

    #[test]
    fn the_trigger_is_added_only_when_the_caption_lacks_it() {
        let add = |caption| with_trigger(caption, Some("sks woman"));
        assert_eq!(
            add(" tight braids,\n outdoors\n"),
            "sks woman, tight braids, outdoors"
        );
        assert_eq!(add("A photo of SKS woman."), "A photo of SKS woman.");
        assert_eq!(add("sks womanly"), "sks woman, sks womanly");
        assert_eq!(with_trigger("a dog", None), "a dog");
        assert_eq!(with_trigger("a dog", Some(" ")), "a dog");
    }

    #[test]
    fn a_shorter_phrase_is_kept_when_it_is_more_frequent() {
        let found = shared(
            &[
                "red hat",
                "red hat",
                "red hat",
                "red hat",
                "a hat on a shelf",
            ],
            "sks",
        );
        assert_eq!(
            found,
            vec![("hat".to_string(), 5), ("red hat".to_string(), 4)]
        );
    }

    #[test]
    fn a_repeat_within_one_caption_counts_once_and_few_captions_report_nothing() {
        assert_eq!(
            shared(&["hat, hat, hat, hat", "dog", "cat", "bird"], "sks"),
            vec![]
        );
        assert_eq!(shared(&["hat", "hat", "hat"], "sks"), vec![]);
    }
}

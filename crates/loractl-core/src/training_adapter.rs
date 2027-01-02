//! Optional **merge-at-load** of an external LoRA *training adapter* into the
//! frozen base weights — the Krea-2-Turbo assistant-LoRA seam (#83).
//!
//! ## What this is
//!
//! Krea-2-Turbo is a distilled (few-step) model. ai-toolkit's only
//! distillation-aware way to *train* on turbo is an "assistant" LoRA
//! (`ostris/krea2_turbo_training_adapter`): it is merged into the transformer at
//! strength `+1.0` **before** training — nudging the distilled weights back
//! toward a raw-like state so the objective is well-behaved — and inverted at
//! `-1.0` only for preview sampling to restore true turbo weights
//! (`krea2.py::load_training_adapter`).
//!
//! loractl merges once, at load. A preview image cancels the merge with
//! `TrainingAdapter::into_inverse` while it is being sampled
//! ([`crate::image_sample`]). For each targeted site the frozen base weight `W`
//! is updated in place:
//!
//! ```text
//! W += (alpha / rank) · B · A
//! ```
//!
//! where `A` (`lora_down` / `lora_A`) is `[rank, d_in]` and `B` (`lora_up` /
//! `lora_B`) is `[d_out, rank]` on disk (PyTorch/diffusers `[out, in]`
//! convention). burn's `Linear.weight` is `[d_in, d_out]`, so the delta is
//! folded in that layout as `(alpha/rank) · Aᵀ · Bᵀ` (identically
//! `((B·A)ᵀ)` — see the transpose note on [`merge_delta`]).
//!
//! ## Interop semantics (document this, it is load-bearing)
//!
//! A LoRA trained here is trained against **turbo + assistant adapter**, but is
//! deployed on **plain turbo** (ComfyUI / Krea-2-Turbo) — exactly as in
//! ai-toolkit, which inverts the assistant merge before it ever exports. The
//! merge changes only the *training-time* frozen base; the trained low-rank
//! delta this crate writes is unaffected in its keys or layout, so the exported
//! adapter drops onto stock turbo unchanged.
//!
//! ## Quantized bases
//!
//! With `compute.quant` there is no stored f32 weight to add to, and merging
//! into a dequantized one would round twice. So
//! [`load_quant_module`](crate::diffusion_trainer::load_quant_module) takes the
//! adapter and folds each delta into the f32 weight it holds for a moment, just
//! before quantizing it. The result is what quantizing a pre-merged checkpoint
//! gives.

use crate::adapters::LoraAdapters;
use crate::event::TrainEvent;
use crate::family::Denoiser;
use crate::fp8::WeightFile;
use crate::lora::LoraDelta;
use crate::mmdit::{BaseLinear, Mmdit};
use anyhow::{Context, Result, bail};
use burn::module::Param;
use burn::nn::{DropoutConfig, Linear};
use burn::tensor::Device;
use burn::tensor::{DType, Tensor};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The four on-disk factor-key suffixes we accept, mapping to `(is_up, suffix)`.
/// diffusers/PEFT names factors `lora_A`/`lora_B`; kohya-ss names them
/// `lora_down`/`lora_up`. Both store `down = A [rank, d_in]` and
/// `up = B [d_out, rank]`, so the two conventions differ only in spelling.
const DOWN_SUFFIXES: [&str; 2] = [".lora_A.weight", ".lora_down.weight"];
const UP_SUFFIXES: [&str; 2] = [".lora_B.weight", ".lora_up.weight"];

/// One targeted site's low-rank factors, already lifted into **burn** layout
/// (`a: [d_in, rank]`, `b: [rank, d_out]`) and its effective `scaling`
/// (`alpha / rank`).
struct MergeSite {
    /// The base-linear module path this delta folds into (e.g.
    /// `blocks.0.attn.wq`), after stripping any `diffusion_model.` prefix.
    path: String,
    a: Tensor<2>,
    b: Tensor<2>,
    scaling: f64,
}

/// A parsed external LoRA training adapter: per-site low-rank factors ready to
/// fold into a frozen base with [`merge_training_adapter`].
pub struct TrainingAdapter {
    sites: Vec<MergeSite>,
    /// Whether the scaling for **every** site was determined from the file
    /// (a per-site `.alpha` scalar, or the `__metadata__` `ss_network_alpha`/
    /// `ss_network_dim` a kohya/ai-toolkit adapter carries). `false` means at
    /// least one site fell back to unit scaling (`alpha = rank`) — surfaced as
    /// a warning at merge time, since a silent `alpha != rank` would merge at
    /// the wrong strength.
    scaling_known: bool,
}

/// The frozen-base weight delta for one site, in burn `Linear` `[d_in, d_out]`
/// layout: `scaling · (A · B)` with `A: [d_in, rank]`, `B: [rank, d_out]`.
///
/// This equals `scaling · (B_disk · A_disk)ᵀ` where `A_disk = Aᵀ` `[rank, d_in]`
/// and `B_disk = Bᵀ` `[d_out, rank]` are the on-disk factors — i.e. the standard
/// PyTorch weight delta `(alpha/rank)·B·A` (`[d_out, d_in]`) transposed into
/// burn's `[d_in, d_out]` weight layout. Public so the golden test can pin the
/// math directly against the Python reference.
pub fn merge_delta(a: Tensor<2>, b: Tensor<2>, scaling: f64) -> Tensor<2> {
    a.matmul(b).mul_scalar(scaling)
}

impl TrainingAdapter {
    /// Parse a LoRA `.safetensors` (diffusers/PEFT `lora_A`/`lora_B` or kohya
    /// `lora_down`/`lora_up`, optionally `diffusion_model.`-prefixed) into
    /// per-site burn-layout factors.
    ///
    /// Rank is auto-detected from each `down` factor's leading dim; when a
    /// per-site `.alpha` scalar is present its `alpha/rank` is used, otherwise
    /// `scaling = 1.0` (the ai-toolkit assistant-merge default: the factors are
    /// merged at unit strength, i.e. `alpha = rank`).
    pub fn from_file(path: &Path, device: &Device) -> Result<Self> {
        // Global fallback scaling from the safetensors `__metadata__`
        // (`ss_network_alpha`/`ss_network_dim`, the kohya/ai-toolkit convention
        // the real Krea-2-Turbo assistant adapter uses) — applied to any site
        // that lacks a per-site `.alpha` scalar.
        let meta_scaling = metadata_scaling(path)?;

        // fp8-aware, though a LoRA adapter is virtually always bf16/f16/f32;
        // `to_data().convert_dtype(F32)` normalizes whatever it is.
        let snapshots = if crate::fp8::is_fp8_checkpoint(path)? {
            crate::fp8::load_fp8_snapshots_of(path, WeightFile::TrainingAdapter)
                .with_context(|| format!("loading training adapter (fp8) {}", path.display()))?
        } else {
            crate::fp8::load_plain_snapshots(path, WeightFile::TrainingAdapter)
                .with_context(|| format!("loading training adapter {}", path.display()))?
        };

        // name -> f32 [r, c] factor matrix, materialized once; and the separate
        // `.alpha` scalars (any rank), read straight to f32.
        let mut tensors: BTreeMap<String, Tensor<2>> = BTreeMap::new();
        let mut alphas: BTreeMap<String, f32> = BTreeMap::new();
        for snap in snapshots {
            let name = snap.name.clone();
            // DoRA (weight-decomposed LoRA) carries per-site magnitude vectors
            // alongside `lora_A`/`lora_B`; folding only the low-rank part is a
            // silent *partial* merge. Refuse rather than drop it (this design is
            // fail-loud everywhere else).
            if name.contains("dora") || name.contains("magnitude") {
                bail!(
                    "training adapter {}: key {name} looks like DoRA (weight-decomposed LoRA); \
                     only plain LoRA merge is supported — a partial merge would be silently wrong",
                    path.display()
                );
            }
            let data = burn_store::bridge::into_data(snap)
                .map_err(|e| {
                    anyhow::anyhow!("forcing tensor {name} from {}: {e:?}", path.display())
                })?
                .convert_dtype(DType::F32);
            if name.ends_with(".alpha") {
                if let Ok(v) = data.try_into_vec::<f32>()
                    && let Some(first) = v.first()
                {
                    alphas.insert(name, *first);
                }
                continue;
            }
            if data.shape().len() != 2 {
                // Non-matrix, non-alpha tensors (e.g. a bias) are not part of the
                // merge — ignore them.
                continue;
            }
            tensors.insert(name, Tensor::from_data(data, device));
        }

        // Collect the down/up pairs keyed by site prefix.
        let mut sites: Vec<MergeSite> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut scaling_known = true;
        // Deterministic order: BTreeMap iteration is sorted, and we key sites by
        // the down factor.
        for (name, prefix, down) in tensors
            .iter()
            .filter_map(|(n, t)| down_prefix(n).map(|p| (n, p, t)))
        {
            // `prefix` is the site key WITH any `diffusion_model.` prefix.
            let up = up_for_prefix(&tensors, &prefix).ok_or_else(|| {
                anyhow::anyhow!(
                    "training adapter {}: site {prefix} has a down factor but no matching up \
                     (lora_B/lora_up) factor",
                    path.display()
                )
            })?;

            let down_dims = down.dims();
            let up_dims = up.dims();
            let rank = down_dims[0];
            if up_dims[1] != rank {
                bail!(
                    "training adapter {}: site {prefix} rank mismatch — down is {down_dims:?} \
                     (rank {rank}) but up is {up_dims:?} (rank {})",
                    path.display(),
                    up_dims[1]
                );
            }

            // Disk `down [rank, d_in]` -> burn `A [d_in, rank]`;
            // disk `up [d_out, rank]` -> burn `B [rank, d_out]`.
            let a = down.clone().transpose();
            let b = up.clone().transpose();

            // Per-site `.alpha` wins; else the file's global metadata alpha/dim;
            // else unit scaling (and flag it so merge warns).
            let scaling = match alphas.get(&format!("{prefix}.alpha")) {
                Some(alpha) => *alpha as f64 / rank as f64,
                None => match meta_scaling {
                    Some(s) => s,
                    None => {
                        scaling_known = false;
                        1.0
                    }
                },
            };

            // Strip `diffusion_model.`, then apply the MMDiT's own checkpoint
            // remap (the `nn.Sequential` index renames, `.mod.lin`) so the site
            // matches the module paths `all_base_linears_mut` advertises.
            let site = remap_site_path(strip_prefix(&prefix));
            // Two key groups for one linear (say, with and without the
            // `diffusion_model.` prefix) would leave only one of them merged.
            if !seen.insert(site.clone()) {
                bail!(
                    "training adapter {}: more than one pair of factors targets site {site} \
                     (the second is {name}) — which one to merge is ambiguous",
                    path.display()
                );
            }
            sites.push(MergeSite {
                path: site,
                a,
                b,
                scaling,
            });
        }

        if sites.is_empty() {
            bail!(
                "training adapter {} contains no LoRA factor pairs (looked for \
                 *.lora_A/.lora_down + *.lora_B/.lora_up)",
                path.display()
            );
        }

        Ok(Self {
            sites,
            scaling_known,
        })
    }

    /// The deltas that cancel a merge of this adapter: the same factors with the
    /// scaling negated, for a forward to add at each site.
    ///
    /// A LoRA trained on Turbo with the adapter merged in is used on plain
    /// Turbo, so a preview has to run without the adapter. Taking it out of the
    /// weights instead would re-quantize an int8/int4 base for every preview.
    pub(crate) fn into_inverse(self) -> LoraAdapters {
        let factor = |weight: Tensor<2>| Linear {
            weight: Param::from_tensor(weight).set_require_grad(false),
            bias: None,
        };
        let (targets, deltas) = self
            .sites
            .into_iter()
            .map(|site| {
                let delta = LoraDelta {
                    lora_a: factor(site.a),
                    lora_b: factor(site.b),
                    scaling: -site.scaling,
                    dropout: DropoutConfig::new(0.0).init(),
                };
                (site.path, delta)
            })
            .unzip();
        LoraAdapters { deltas, targets }
    }

    /// Number of parsed sites (targets present in the file).
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Whether the adapter has no sites (always `false` post-parse — kept for
    /// clippy's `len_without_is_empty`).
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
}

/// A parsed adapter being folded into a base, one site at a time.
///
/// Both merge routes drive this: [`merge_training_adapter`] over a loaded
/// full-precision base, and
/// [`load_quant_module`](crate::diffusion_trainer::load_quant_module), which
/// folds each delta into the weight just before quantizing it. A site leaves the
/// map when its delta is taken, so its factors are freed as the merge proceeds.
pub struct AdapterMerge {
    path: PathBuf,
    pending: BTreeMap<String, MergeSite>,
    site_count: usize,
}

impl AdapterMerge {
    /// Parse the adapter at `path`, with its factors on `device`.
    ///
    /// Warns when the file carries no scaling: an adapter trained with
    /// `alpha != rank` would then merge at the wrong strength, a quality
    /// regression nothing else would show.
    pub fn open(path: &Path, device: &Device, sink: &mut dyn FnMut(TrainEvent)) -> Result<Self> {
        let adapter = TrainingAdapter::from_file(path, device)?;
        if !adapter.scaling_known {
            sink(TrainEvent::Warning {
                message: format!(
                    "training adapter {}: no `.alpha` scalar and no `ss_network_alpha`/\
                     `ss_network_dim` metadata — some site(s) merged at unit scaling (alpha = \
                     rank). If this adapter was trained with alpha != rank, its strength is wrong.",
                    path.display()
                ),
            });
        }
        let site_count = adapter.sites.len();
        Ok(Self {
            path: path.to_path_buf(),
            pending: adapter
                .sites
                .into_iter()
                .map(|s| (s.path.clone(), s))
                .collect(),
            site_count,
        })
    }

    /// Fail if the adapter names a site that is not among `sites`.
    ///
    /// Called before the first weight is touched: an unmatched LoRA key must
    /// never be a silent no-op (`.claude/rules/testing.md`), and quantizing the
    /// real base first would delay the error by the whole load.
    pub(crate) fn check_sites<'a>(&self, sites: impl Iterator<Item = &'a str>) -> Result<()> {
        let known: BTreeSet<&str> = sites.collect();
        let unmatched: Vec<&String> = self
            .pending
            .keys()
            .filter(|site| !known.contains(site.as_str()))
            .collect();
        if !unmatched.is_empty() {
            bail!(
                "training adapter {} names sites the MMDiT has no base linear for: {:?} — the \
                 model's base linears are blocks.<i>.{{attn.<wq|wk|wv|gate|wo>,\
                 mlp.<gate|up|down>}}, txtfusion.<layerwise|refiner>_blocks.<i>.*, and \
                 tmlp/tproj/txtmlp",
                self.path.display(),
                unmatched
            );
        }
        Ok(())
    }

    /// The delta for `site` in burn's `[d_in, d_out]` layout, or `None` when the
    /// adapter does not target it. `dims` is the base weight's `[d_in, d_out]`.
    pub(crate) fn take_delta(&mut self, site: &str, dims: [usize; 2]) -> Result<Option<Tensor<2>>> {
        let Some(factors) = self.pending.remove(site) else {
            return Ok(None);
        };
        let [d_in, d_out] = dims;
        let a_dims = factors.a.dims();
        let b_dims = factors.b.dims();
        if a_dims[0] != d_in || b_dims[1] != d_out {
            bail!(
                "training adapter {}: site {site} shape mismatch — base weight is \
                 [{d_in}, {d_out}] but adapter factors give A {a_dims:?} · B {b_dims:?}",
                self.path.display()
            );
        }
        Ok(Some(merge_delta(factors.a, factors.b, factors.scaling)))
    }

    /// Fold the delta for `site`, if there is one, into a full-precision linear.
    pub(crate) fn fold_into(&mut self, site: &str, linear: &mut Linear) -> Result<()> {
        let weight = linear.weight.val();
        if let Some(delta) = self.take_delta(site, weight.dims())? {
            // `Param::from_tensor` always rebuilds the param with
            // `require_grad = true`, whatever the tensor's own flag, so the base
            // has to be frozen again here.
            linear.weight = Param::from_tensor(weight + delta).set_require_grad(false);
        }
        Ok(())
    }

    /// Report the merge. Returns the number of sites merged; a site that was
    /// never taken is an error.
    pub(crate) fn finish(self, sink: &mut dyn FnMut(TrainEvent)) -> Result<usize> {
        if !self.pending.is_empty() {
            bail!(
                "training adapter {}: sites were not merged: {:?}",
                self.path.display(),
                self.pending.keys().collect::<Vec<_>>()
            );
        }
        sink(TrainEvent::Warning {
            message: format!(
                "training adapter: merged {0}/{0} assistant-LoRA site(s) into the frozen base \
                 from {1}",
                self.site_count,
                self.path.display()
            ),
        });
        Ok(self.site_count)
    }
}

/// Merge an external training adapter at `path` into `denoiser`'s frozen base,
/// folding `(alpha/rank)·B·A` into each targeted full-precision site.
///
/// Matches over **every** base linear in the trunk, the text-fusion blocks, and
/// the time/text projections ([`Denoiser::all_base_linears_mut`]) — not only the
/// LoRA-injectable subset — so a broad assistant adapter (which may target
/// `attn.gate`, the fusion blocks, or the `t*`/`txt*` projections) folds in
/// fully rather than blocking the run. Every site the adapter names must still
/// resolve to one of those base linears with matching shapes; a stray or
/// misshaped key is a hard error. So is a site that is already quantized
/// (`BaseLinear::Quant`): that base takes its adapter while it loads. Returns
/// the number of sites merged and emits a summary [`TrainEvent::Warning`].
///
/// The file's keys are read as Krea 2's ([`TrainingAdapter::from_file`]).
pub fn merge_training_adapter<D: Denoiser>(
    denoiser: &mut D,
    path: &Path,
    device: &Device,
    sink: &mut dyn FnMut(TrainEvent),
) -> Result<usize> {
    let mut merge = AdapterMerge::open(path, device, sink)?;
    let bases = denoiser.all_base_linears_mut();
    merge.check_sites(bases.iter().map(|(site, _)| site.as_str()))?;
    for (site, base) in bases {
        match base {
            BaseLinear::Plain(linear) => merge.fold_into(&site, linear)?,
            BaseLinear::Quant(_) if merge.pending.contains_key(&site) => bail!(
                "training adapter {}: site {site} is already quantized — pass the adapter to \
                 load_quant_module, which merges before it quantizes",
                path.display()
            ),
            BaseLinear::Quant(_) => {}
        }
    }
    merge.finish(sink)
}

/// If `name` is a down-factor key (`*.lora_A.weight` / `*.lora_down.weight`),
/// return its site prefix (the key with the suffix removed); else `None`.
fn down_prefix(name: &str) -> Option<String> {
    DOWN_SUFFIXES
        .iter()
        .find_map(|s| name.strip_suffix(s).map(str::to_string))
}

/// Find the up factor paired with a down-factor `prefix`, trying both spellings.
fn up_for_prefix(tensors: &BTreeMap<String, Tensor<2>>, prefix: &str) -> Option<Tensor<2>> {
    UP_SUFFIXES
        .iter()
        .find_map(|s| tensors.get(&format!("{prefix}{s}")).cloned())
}

/// The global merge scaling from a kohya/ai-toolkit `.safetensors`'s
/// `__metadata__` — `ss_network_alpha / ss_network_dim` (or the bare
/// `network_alpha`/`network_dim`) → `alpha / dim`. `None` when the header
/// carries no metadata, the keys are absent, or a value is not a plain scalar
/// (kohya can store a per-block alpha list; those aren't a single global
/// scaling and fall through to the per-site/unit path). Header-only read.
fn metadata_scaling(path: &Path) -> Result<Option<f64>> {
    use std::io::Read;
    // Bounded read: the 8-byte little-endian header length, then only the
    // header JSON span — never the (potentially hundreds of MB) tensor payload
    // that `from_file`'s snapshot loader reads separately. Best-effort: any read
    // hiccup just means "no metadata" (the snapshot loader raises the clear
    // error if the file is genuinely malformed).
    let Ok(mut file) = std::fs::File::open(path) else {
        return Ok(None);
    };
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return Ok(None);
    }
    let header_len = u64::from_le_bytes(len_buf);
    // Sanity cap: safetensors headers are small even for thousands of tensors;
    // a corrupt length must not trigger a huge allocation.
    if header_len == 0 || header_len > 100 * 1024 * 1024 {
        return Ok(None);
    }
    // Parse the header JSON directly rather than `SafeTensors::read_metadata`,
    // which validates every tensor offset against the buffer and so requires
    // the whole file — the header alone carries `__metadata__` (string→string).
    let mut hdr = vec![0u8; header_len as usize];
    if file.read_exact(&mut hdr).is_err() {
        return Ok(None);
    }
    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&hdr) else {
        return Ok(None);
    };
    let Some(meta) = json.get("__metadata__") else {
        return Ok(None);
    };
    let get = |a: &str, b: &str| -> Option<f64> {
        meta.get(a)
            .or_else(|| meta.get(b))
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
    };
    match (
        get("ss_network_alpha", "network_alpha"),
        get("ss_network_dim", "network_dim"),
    ) {
        (Some(alpha), Some(dim)) if dim > 0.0 => Ok(Some(alpha / dim)),
        _ => Ok(None),
    }
}

/// Map a checkpoint-form site path (e.g. `tmlp.0`, `blocks.0.attn.wq`) to the
/// burn module path [`Mmdit::all_base_linears_mut`] advertises, by applying the
/// MMDiT's own [`key_remap`](Mmdit::key_remap) rules. The rules are anchored on
/// the trailing `.weight`/`.bias`/`.scale` segment, so a bare site path is
/// keyed with `.weight`, remapped, then un-keyed. Trunk/fusion sites pass
/// through unchanged; only the `nn.Sequential`-indexed projections (`tmlp.0` →
/// `tmlp.fc1`, `tproj.1` → `tproj.fc`, `txtmlp.1`/`.3` → `txtmlp.fc1`/`fc2`) are
/// rewritten.
fn remap_site_path(site: &str) -> String {
    let mut keyed = format!("{site}.weight");
    for (pat, rep) in Mmdit::key_remap() {
        // key_remap patterns are fixed literals — a compile failure here is a
        // bug in key_remap, not user input.
        let re = Regex::new(pat).expect("Mmdit::key_remap has valid patterns");
        keyed = re.replace(&keyed, rep).into_owned();
    }
    keyed.strip_suffix(".weight").unwrap_or(&keyed).to_string()
}

/// Strip a leading `diffusion_model.` (the ComfyUI/ostris convention) so the
/// remaining key is a bare MMDiT module path.
fn strip_prefix(prefix: &str) -> &str {
    prefix.strip_prefix("diffusion_model.").unwrap_or(prefix)
}

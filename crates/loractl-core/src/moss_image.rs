//! MOSS-Image for the diffusion trainer: the single-stream DiT, the streamed
//! Qwen3.5 text encoder and the FLUX.2 VAE, wired up as a `ModelFamily`.
//!
//! The models themselves are in [`crate::moss_dit`], [`crate::moss_cond`] and
//! [`crate::flux2_vae`]. The choices made here are in ADR-0016.
//!
//! ## Files
//!
//! `model.base` is a download of `OpenMOSS-Team/MOSS-Image-Base` (or `-SFT`):
//!
//! ```text
//! <base>/transformer/                              the DiT, sharded
//! <base>/text_encoder/                             Qwen3.5-9B, sharded
//! <base>/tokenizer/tokenizer.json
//! <base>/vae/diffusion_pytorch_model.safetensors   the FLUX.2 VAE
//! ```
//!
//! The `model.{denoiser,text_encoder,vae}` overrides take the single files of a
//! ComfyUI models folder instead, in bf16 or scaled fp8. ComfyUI's int8 files
//! are refused like any integer checkpoint.

use crate::adapters::LoraSite;
use crate::config::{FlowConfig, ModelConfig, ModelVariant, ShiftMode};
use crate::dataset::CaptionLength;
use crate::diffusion_trainer::{text_encoder_path, tokenizer_path, vae_path};
use crate::export::ExportFormat;
use crate::family::{EncodeRun, EncodedCaption, Encoders, FamilyInfo, ModelFamily, PreviewDecoder};
use crate::flux2_vae::{Flux2Vae, Flux2VaeConfig};
use crate::moss_cond::{
    MAX_TOKENS, MossConditioner, MossTokenIds, MossTokenizer, StreamedTrunk,
    moss_encoder_fingerprint,
};
use crate::moss_dit::{DEFAULT_TARGETS, MossDit, MossDitConfig};
use crate::qwen35::Qwen35Config;
use anyhow::{Context, Result, bail};
use burn::module::Module;
use burn::tensor::{Device, Int, Tensor};
use std::path::{Path, PathBuf};

/// The VAE's part of the cache fingerprint: FLUX.2 latents, packed 2×2,
/// normalised by the checkpoint's batch-norm statistics, encoded in f32.
const VAE_FINGERPRINT: &str = "flux2vae-p2x2-bn-enc32";

/// Logit-normal(1.09, 0.95) without a shift: how MOSS-Image was trained in its
/// last stage, according to its technical report, and KohakuMossTrainer's
/// default. Both also cut off the noisy end and draw 1% of the timesteps
/// uniformly, which [`FlowConfig`] cannot express.
fn flow() -> FlowConfig {
    FlowConfig {
        logit_mean: 1.09,
        logit_std: 0.95,
        shift: 1.0,
        shift_mode: ShiftMode::Constant,
        ..FlowConfig::default()
    }
}

/// The MOSS-Image family, for one of its variants.
pub(crate) struct MossImage {
    real: bool,
    dit: MossDitConfig,
    trunk: Qwen35Config,
    vae: Flux2VaeConfig,
}

impl MossImage {
    pub(crate) fn new(variant: ModelVariant) -> Self {
        let real = variant == ModelVariant::MossImage;
        let (dit, trunk, vae) = if real {
            (
                MossDitConfig::moss_image(),
                Qwen35Config::qwen35_9b(),
                Flux2VaeConfig::flux2(),
            )
        } else {
            (
                MossDitConfig::tiny_bundle(),
                Qwen35Config::tiny(),
                Flux2VaeConfig::tiny(),
            )
        };
        Self {
            real,
            dit,
            trunk,
            vae,
        }
    }
}

/// The denoiser of a MOSS-Image variant, `None` for another family's. The
/// counterpart of [`MmditConfig::for_variant`](crate::mmdit::MmditConfig::for_variant).
pub(crate) fn dit_config(variant: ModelVariant) -> Option<(MossDitConfig, Flux2VaeConfig)> {
    matches!(
        variant,
        ModelVariant::MossImage | ModelVariant::TinyMossImage
    )
    .then(|| {
        let family = MossImage::new(variant);
        (family.dit, family.vae)
    })
}

impl ModelFamily for MossImage {
    type Denoiser = MossDit;
    type Encoders = MossEncoders;

    fn info(&self) -> FamilyInfo {
        FamilyInfo {
            name: "MOSS-Image",
            denoiser_label: "MOSS-Image DiT",
            denoiser_file: "transformer",
            text_encoder_file: "text_encoder",
            vae_file: "vae/diffusion_pytorch_model.safetensors",
            tokenizer_file: "tokenizer/tokenizer.json",
            fingerprint: format!(
                "{}-{VAE_FINGERPRINT}",
                moss_encoder_fingerprint(&self.trunk)
            ),
            caption_length: CaptionLength::UpTo(MAX_TOKENS),
            caption_bytes: None,
            // ai-toolkit writes this name, and ComfyUI calls the model so.
            base_model_version: if self.real {
                "moss_image"
            } else {
                "tiny-moss-image"
            },
            export_format: ExportFormat::MossImage,
            block_targets: DEFAULT_TARGETS,
            flow: flow(),
            preview_images: false,
            training_adapter: false,
            f16_overflow: Some("its token values reach about 62,000 and f16 ends at 65,504"),
        }
    }

    fn injectable_sites(&self) -> Vec<LoraSite> {
        self.dit.injectable_sites()
    }

    fn init_denoiser(&self, device: &Device) -> MossDit {
        MossDit::init(self.dit.clone(), device)
    }

    fn encoders(&self, model: &ModelConfig, device: &Device) -> MossEncoders {
        MossEncoders {
            model: model.clone(),
            device: device.clone(),
            real: self.real,
            trunk_config: self.trunk.clone(),
            vae_config: self.vae.clone(),
            vae: None,
            conditioner: None,
        }
    }

    fn load_preview_decoder(
        &self,
        _path: &Path,
        _device: &Device,
    ) -> Result<Box<dyn PreviewDecoder>> {
        bail!("the FLUX.2 VAE's decoder is not implemented, so MOSS-Image has no preview images")
    }
}

/// MOSS-Image's encoders, each `None` until its first use.
pub(crate) struct MossEncoders {
    model: ModelConfig,
    device: Device,
    real: bool,
    trunk_config: Qwen35Config,
    vae_config: Flux2VaeConfig,
    vae: Option<Flux2Vae>,
    conditioner: Option<MossConditioner>,
}

impl MossEncoders {
    fn open_conditioner(&self, run: &EncodeRun<'_>) -> Result<MossConditioner> {
        let base = Path::new(&self.model.base);
        // Before the text encoder, because this may have to download a file.
        let tokenizer = if self.real {
            let path = resolve_tokenizer(&self.model, base, crate::hf::fetch_moss_tokenizer)?;
            MossTokenizer::from_file(&path, MossTokenIds::QWEN35_9B)?
        } else {
            MossTokenizer::from_file(&tokenizer_path(&self.model, base), TINY_TOKEN_IDS)?
        };
        let path = text_encoder_path(&self.model, base);
        run.loading("text encoder", &path);
        let trunk = StreamedTrunk::open(&path, self.trunk_config.clone())?;
        Ok(MossConditioner::new(trunk, tokenizer))
    }
}

/// The ids in the test fixture's tokenizer, `tests/fixtures/tiny-qwen35`.
const TINY_TOKEN_IDS: MossTokenIds = MossTokenIds {
    endoftext: 300,
    im_start: 301,
    im_end: 302,
    think: 303,
};

/// The tokenizer file of a real run: `model.tokenizer`, else the one under
/// `base`, else `fetch`'s. All three have to be MOSS-Image's own file. Another
/// Qwen3.5 tokenizer has the same vocabulary and splits some scripts
/// differently, so it would pass every check but this one.
fn resolve_tokenizer(
    model: &ModelConfig,
    base: &Path,
    fetch: impl FnOnce() -> Result<PathBuf>,
) -> Result<PathBuf> {
    let path = tokenizer_path(model, base);
    if path.exists() {
        crate::hf::check_moss_tokenizer(&path)?;
        return Ok(path);
    }
    if model.tokenizer.is_some() {
        bail!(
            "model.tokenizer points at {} but no file is there",
            path.display()
        );
    }
    fetch().with_context(|| {
        format!(
            "model.tokenizer is not set, {} does not exist, and fetching MOSS-Image's tokenizer \
             failed; download tokenizer/tokenizer.json of OpenMOSS-Team/MOSS-Image-Base and set \
             model.tokenizer to it",
            path.display()
        )
    })
}

impl Encoders for MossEncoders {
    /// Every call reads the whole text encoder (18 GB in bf16) once, and keeps
    /// the hidden states of its captions in memory: 16 KB a token. 64 captions
    /// of the longest kind, 4096 tokens, take 4.3 GB, and 64 of 200 tokens take
    /// 0.2 GB. Attention over one caption at a time adds up to 2.2 GB. At 200
    /// tokens each the reading is already the smaller part of a call: one token
    /// costs about 18 GFLOP, so a CPU that does 500 GFLOP/s needs 8 minutes for
    /// the 12,800. It is also what a stopped run loses.
    const CAPTIONS_AT_ONCE: usize = 64;

    fn encode_image(&mut self, image: Tensor<4>, run: &EncodeRun<'_>) -> Result<Tensor<4>> {
        if self.vae.is_none() {
            let path = vae_path(&self.model, Path::new(&self.model.base));
            run.loading("VAE", &path);
            let vae = Flux2Vae::load(&path, self.vae_config.clone(), &self.device)?;
            self.vae = Some(vae.no_grad());
        }
        let vae = self.vae.as_ref().expect("just loaded");
        Ok(vae.encode(image))
    }

    fn encode_captions(
        &mut self,
        captions: &[&str],
        run: &EncodeRun<'_>,
    ) -> Result<Vec<EncodedCaption>> {
        if self.conditioner.is_none() {
            self.conditioner = Some(self.open_conditioner(run)?);
        }
        let conditioner = self.conditioner.as_ref().expect("just opened");
        let what = match captions.len() {
            1 => "1 caption".to_string(),
            n => format!("{n} captions"),
        };
        let encoded = conditioner.encode_captions(captions, &self.device, &mut |done, total| {
            run.progress(
                format!("text encoder layers over {what}"),
                done as u64,
                total as u64,
            )
        })?;
        Ok(encoded
            .into_iter()
            .map(|states| {
                let [batch, tokens, _] = states.dims();
                let mask = Tensor::<2, Int>::ones([batch, tokens], &self.device);
                (states.unsqueeze_dim(2), mask)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests;

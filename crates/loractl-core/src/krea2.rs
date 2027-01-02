//! Krea 2 for the diffusion trainer: the MMDiT, the Qwen3-VL text encoder and
//! the Qwen-Image VAE, wired up as a `ModelFamily`.
//!
//! The models themselves are in [`crate::mmdit`], [`crate::qwen3vl`] and
//! [`crate::qwen_vae`].

use crate::adapters::LoraSite;
use crate::config::{FlowConfig, ModelConfig, ModelVariant};
use crate::dataset::CaptionLength;
use crate::diffusion_trainer::{
    encoder_fingerprint, load_fp8_encoder, load_module, text_encoder_path, tokenizer_path, vae_path,
};
use crate::export::ExportFormat;
use crate::family::{EncodeRun, EncodedCaption, Encoders, FamilyInfo, ModelFamily, PreviewDecoder};
use crate::fp8::WeightFile;
use crate::mmdit::{Mmdit, MmditConfig};
use crate::qwen_vae::{QwenVae, QwenVaeConfig};
use crate::qwen3vl::{Qwen3VlConditioner, Qwen3VlConfig, Qwen3VlEncoder};
use anyhow::{Context, Result, bail};
use burn::module::Module;
use burn::tensor::{Device, Tensor};
use std::path::{Path, PathBuf};

/// The per-variant architecture bundle: (MMDiT, encoder, VAE, caption budget).
///
/// The MMDiT arm delegates to [`MmditConfig::for_variant`] — the one home of
/// the variant → denoiser-architecture mapping (Turbo is architecturally
/// identical to Krea2; the variants differ only in the default denoiser
/// filename).
///
/// # Panics
/// For a variant of another family.
pub(crate) fn variant_configs(
    variant: ModelVariant,
) -> (MmditConfig, Qwen3VlConfig, QwenVaeConfig, usize) {
    let mmdit = MmditConfig::for_variant(variant)
        .unwrap_or_else(|| panic!("{variant:?} is not a Krea 2 variant"));
    match variant {
        ModelVariant::Krea2 | ModelVariant::Krea2Turbo => (
            mmdit,
            Qwen3VlConfig::krea2_4b(),
            QwenVaeConfig::qwen_image(),
            512,
        ),
        _ => (mmdit, Qwen3VlConfig::tiny(), QwenVaeConfig::tiny(), 16),
    }
}

/// The Krea 2 family, for one of its variants.
pub(crate) struct Krea2 {
    variant: ModelVariant,
    mmdit: MmditConfig,
    encoder: Qwen3VlConfig,
    vae: QwenVaeConfig,
    max_length: usize,
}

impl Krea2 {
    pub(crate) fn new(variant: ModelVariant) -> Self {
        let (mmdit, encoder, vae, max_length) = variant_configs(variant);
        Self {
            variant,
            mmdit,
            encoder,
            vae,
            max_length,
        }
    }
}

impl ModelFamily for Krea2 {
    type Denoiser = Mmdit;
    type Encoders = Krea2Encoders;

    fn info(&self) -> FamilyInfo {
        let (denoiser_file, base_model_version) = match self.variant {
            ModelVariant::Krea2 => ("raw.safetensors", "krea-2-raw"),
            ModelVariant::Krea2Turbo => ("turbo.safetensors", "krea-2-turbo"),
            _ => ("raw.safetensors", "tiny-krea2"),
        };
        let states = self.encoder.select_layers.len() * self.encoder.hidden_size;
        FamilyInfo {
            name: "Krea 2",
            denoiser_label: "MMDiT",
            denoiser_file,
            text_encoder_file: "text_encoder/model.safetensors",
            vae_file: "vae/diffusion_pytorch_model.safetensors",
            tokenizer_file: "tokenizer/tokenizer.json",
            fingerprint: encoder_fingerprint(self.variant, self.max_length),
            caption_length: CaptionLength::Fixed(self.max_length),
            caption_bytes: Some(self.max_length * states * size_of::<f32>()),
            base_model_version,
            export_format: ExportFormat::Krea2Diffusers,
            block_targets: r"blocks\.",
            flow: FlowConfig::default(),
            preview_images: true,
            training_adapter: true,
            f16_overflow: None,
        }
    }

    fn injectable_sites(&self) -> Vec<LoraSite> {
        self.mmdit.injectable_sites()
    }

    fn init_denoiser(&self, device: &Device) -> Mmdit {
        Mmdit::init(self.mmdit.clone(), device)
    }

    fn encoders(&self, model: &ModelConfig, device: &Device) -> Krea2Encoders {
        Krea2Encoders {
            model: model.clone(),
            device: device.clone(),
            encoder_config: self.encoder.clone(),
            vae_config: self.vae.clone(),
            max_length: self.max_length,
            tokenizer: None,
            vae: None,
            conditioner: None,
        }
    }

    fn load_preview_decoder(
        &self,
        path: &Path,
        device: &Device,
    ) -> Result<Box<dyn PreviewDecoder>> {
        Ok(Box::new(load_vae(path, self.vae.clone(), device)?))
    }
}

/// Krea 2's encoders, each `None` until its first use.
pub(crate) struct Krea2Encoders {
    model: ModelConfig,
    device: Device,
    encoder_config: Qwen3VlConfig,
    vae_config: QwenVaeConfig,
    max_length: usize,
    tokenizer: Option<PathBuf>,
    vae: Option<QwenVae>,
    conditioner: Option<Qwen3VlConditioner>,
}

impl Krea2Encoders {
    /// The tokenizer, which only captions need but the first encode of either
    /// kind resolves, before any multi-GB checkpoint is read (#200). A ComfyUI
    /// layout ships none, so resolving means a fetch from a gated repo, and a
    /// missing credential should not surface after a text encoder load that
    /// takes minutes.
    fn tokenizer(&mut self) -> Result<PathBuf> {
        if let Some(path) = &self.tokenizer {
            return Ok(path.clone());
        }
        let path = resolve_tokenizer(&self.model, Path::new(&self.model.base))?;
        Ok(self.tokenizer.insert(path).clone())
    }

    fn load_conditioner(&mut self, run: &EncodeRun<'_>) -> Result<Qwen3VlConditioner> {
        let tokenizer = self.tokenizer()?;
        let device = &self.device;
        // A ComfyUI fp8 text encoder (F8_E4M3 text weights) is
        // auto-detected from the file header and goes through the fp8
        // snapshot loader; a bf16/f32 file takes the burn-store path.
        // Both rename the keys and drop the vision tower.
        let path = text_encoder_path(&self.model, Path::new(&self.model.base));
        run.loading("text encoder", &path);
        let init = Qwen3VlEncoder::init(self.encoder_config.clone(), device);
        let encoder = if crate::fp8::is_fp8_checkpoint(&path)? {
            load_fp8_encoder(init, &path, "text encoder", device)?
        } else {
            load_module(
                init,
                &path,
                &Qwen3VlEncoder::key_remap(),
                true,
                Some(Qwen3VlEncoder::load_filter()),
                WeightFile::TextEncoder,
                device,
            )?
        }
        .no_grad();
        Qwen3VlConditioner::new(encoder, &tokenizer, self.max_length)
    }
}

impl Encoders for Krea2Encoders {
    const CAPTIONS_AT_ONCE: usize = 1;

    fn encode_image(&mut self, image: Tensor<4>, run: &EncodeRun<'_>) -> Result<Tensor<4>> {
        if self.vae.is_none() {
            self.tokenizer()?;
            let path = vae_path(&self.model, Path::new(&self.model.base));
            run.loading("VAE", &path);
            self.vae = Some(load_vae(&path, self.vae_config.clone(), &self.device)?);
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
            self.conditioner = Some(self.load_conditioner(run)?);
        }
        let conditioner = self.conditioner.as_ref().expect("just loaded");
        captions
            .iter()
            .map(|caption| conditioner.encode_caption_packed(caption, &self.device))
            .collect()
    }
}

impl PreviewDecoder for QwenVae {
    fn latent_shape(&self, height: usize, width: usize) -> [usize; 3] {
        let cell = self.config.spatial_compression();
        [self.config.z_dim, height / cell, width / cell]
    }

    fn decode(&self, latent: Tensor<4>) -> Tensor<4> {
        QwenVae::decode(self, latent)
    }
}

/// Header-only probe: is `path` a **ComfyUI-native (Qwen/WAN) keyed** VAE
/// rather than a diffusers `AutoencoderKLQwenImage` one? The two name the same
/// weights under different schemes (see [`QwenVae::native_key_remap`]); this
/// picks the remap without a config flag, mirroring the fp8-vs-bf16 header
/// auto-detect ([`crate::fp8::is_fp8_checkpoint`]).
///
/// The discriminators are tokens the diffusers scheme *never* emits: a mid
/// block keyed `.middle.` (diffusers uses `.mid_block.`) or a bare top-level
/// `conv1.weight` (diffusers uses `quant_conv.weight`). Only the header key
/// names are read — no tensor data is materialized.
fn vae_is_native_keyed(path: &Path) -> Result<bool> {
    use memmap2::Mmap;
    use safetensors::SafeTensors;
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: same contract as burn-store's own mmap-backed loader and
    // `fp8::is_fp8_checkpoint` — the mapping is undefined only if the file is
    // truncated/mutated while mapped, which checkpoint files are not.
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
    Ok(st
        .names()
        .into_iter()
        .any(|name| name.contains(".middle.") || name == "conv1.weight"))
}

/// Resolve the tokenizer to a concrete on-disk `tokenizer.json`, fetching the
/// model-invariant Qwen3-VL tokenizer when a ComfyUI layout ships none.
///
/// - An explicit `model.tokenizer` override **must exist** — a user who named
///   a path gets a clear error if it's wrong, never a surprise download.
/// - The `base/tokenizer/tokenizer.json` snapshot-dir file is used when
///   present (back-compat, no network).
/// - Otherwise (the ComfyUI case: no override, no base-dir file) the pinned
///   Qwen3-VL tokenizer is fetched once and cached (see [`crate::hf`]). That
///   repo is **gated** (#200): the fetch needs `HF_TOKEN` (or a saved HF
///   login) from an account that accepted its terms, so a cold-cache run on a
///   fresh box can fail here — which is why it is called on the
///   first cache miss, *before* it loads any checkpoint.
fn resolve_tokenizer(model: &ModelConfig, base: &Path) -> Result<PathBuf> {
    let path = tokenizer_path(model, base);
    if path.exists() {
        return Ok(path);
    }
    if model.tokenizer.is_some() {
        bail!(
            "model.tokenizer points at {} but no file is there",
            path.display()
        );
    }
    crate::hf::fetch_qwen3vl_tokenizer().context(
        "no tokenizer found (no model.tokenizer override, no tokenizer/tokenizer.json under \
         base) and fetching the Qwen3-VL tokenizer failed",
    )
}

/// Load the VAE at `path`.
///
/// A ComfyUI-native (Qwen/WAN) keyed VAE names the same weights under a
/// different *scheme* than the diffusers file this port mirrors, auto-detected
/// from the header (like the fp8-vs-bf16 dispatch) so no config flag is needed.
/// Native keys take `native_key_remap`, which reproduces diffusers'
/// `convert_wan_vae_to_diffusers` then flattens `resample.1`; diffusers keys
/// take `key_remap`.
fn load_vae(path: &Path, config: QwenVaeConfig, device: &Device) -> Result<QwenVae> {
    let remap: Vec<(&str, &str)> = if vae_is_native_keyed(path)? {
        QwenVae::native_key_remap()
    } else {
        QwenVae::key_remap().to_vec()
    };
    Ok(load_module(
        QwenVae::init(config, device),
        path,
        &remap,
        false,
        None,
        WeightFile::Vae,
        device,
    )?
    .no_grad())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The VAE key-scheme auto-detect: the diffusers-keyed tiny fixture reads as
    /// diffusers, the re-keyed ComfyUI-native fixture reads as native — so
    /// `encode_phase` picks `native_key_remap` vs `key_remap` without a flag.
    #[test]
    fn vae_native_scheme_is_autodetected_from_the_header() {
        assert!(
            !vae_is_native_keyed(Path::new(
                "tests/fixtures/tiny-qwen-vae/diffusion_pytorch_model.safetensors"
            ))
            .expect("probe diffusers fixture"),
            "the diffusers-keyed fixture must NOT be detected as native"
        );
        assert!(
            vae_is_native_keyed(Path::new(
                "tests/fixtures/tiny-qwen-vae-native/qwen_image_vae.safetensors"
            ))
            .expect("probe native fixture"),
            "the ComfyUI-native-keyed fixture must be detected as native"
        );
    }
}

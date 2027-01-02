use super::*;
use crate::adamw::lora_adamw;
use crate::adapters::{LoraAdapters, build_adapters};
use crate::block_ckpt::checkpointed_step;
use crate::config::{LoraConfig, TargetSpec};
use crate::cpu_device;
use crate::diffusion_trainer::load_denoiser;
use crate::family::{Denoiser, DenoiserInputs};
use crate::flow::{interpolate, velocity_target};
use crate::mmdit::patchify;
use burn::module::Param;
use burn::optim::GradientsParams;
use burn::tensor::TensorData;
use safetensors::SafeTensors;
use std::collections::HashMap;

const BUNDLE: &str = "tests/fixtures/tiny-moss-image";

/// A LoRA run PyTorch made with the official model class
/// (`reference/moss_image_train_reference.py`).
struct Golden {
    tensors: HashMap<String, TensorData>,
    meta: HashMap<String, serde_json::Value>,
}

impl Golden {
    fn load() -> Self {
        let bytes = std::fs::read(format!("{BUNDLE}/golden.safetensors")).unwrap();
        let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
        let meta = header.metadata().as_ref().unwrap().iter();
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let tensors = file.tensors().into_iter().map(|(name, view)| {
            assert_eq!(view.dtype(), safetensors::Dtype::F32);
            let values: Vec<f32> = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, TensorData::new(values, view.shape().to_vec()))
        });
        Self {
            tensors: tensors.collect(),
            meta: meta
                .filter_map(|(k, v)| Some((k.clone(), serde_json::from_str(v).ok()?)))
                .collect(),
        }
    }

    fn get<const D: usize>(&self, name: &str, device: &Device) -> Tensor<D> {
        Tensor::from_data(self.tensors[name].clone(), device)
    }

    fn values(&self, name: &str) -> Vec<f32> {
        self.tensors[name].clone().try_into_vec().unwrap()
    }

    fn number(&self, name: &str) -> f64 {
        self.meta[name].as_f64().unwrap()
    }

    /// PyTorch keeps `up` as `[out, rank]`, burn a linear as `[in, out]`.
    fn factor(&self, when: &str, site: &str, which: &str, device: &Device) -> Tensor<2> {
        self.get::<2>(&format!("{when}.{site}.{which}"), device)
            .transpose()
    }
}

fn max_difference(a: Tensor<2>, b: Tensor<2>) -> f32 {
    (a - b).abs().max().into_scalar()
}

/// The trainer's own pieces, in its order, take the same four AdamW steps as
/// PyTorch does with the official model.
fn steps_match_pytorch(checkpointing: bool) {
    let golden = Golden::load();
    let plain = cpu_device();
    let device = plain.clone().autodiff();
    let config = MossImage::new(ModelVariant::TinyMossImage).dit;
    let sites = config.injectable_sites();

    let init = MossDit::init(config, &plain);
    let path = Path::new(BUNDLE).join("transformer");
    let model = load_denoiser(init, &path, "DiT", &plain).unwrap().no_grad();
    let tracked = model.clone().train();

    let lora = LoraConfig {
        rank: golden.number("rank") as u32,
        alpha: golden.number("alpha") as f32,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: DEFAULT_TARGETS.into(),
            rank: None,
            alpha: None,
        }],
    };
    let mut set = build_adapters(&sites, &lora, &device).unwrap();
    assert_eq!(set.deltas.len(), 3 * 6);
    for (delta, target) in set.deltas.iter_mut().zip(&set.targets) {
        let load = |which| {
            let values = golden.factor("init", target, which, &plain);
            Param::from_tensor(Tensor::from_inner(values)).set_require_grad(true)
        };
        delta.lora_a.weight = load("down");
        delta.lora_b.weight = load("up");
    }

    let adamw = &golden.meta["adamw"];
    let (lr, decay) = (&adamw["lr"], &adamw["weight_decay"]);
    let mut optim = lora_adamw(decay.as_f64().unwrap() as f32);
    let text_lengths: Vec<usize> =
        serde_json::from_value(golden.meta["text_lens"].clone()).unwrap();
    let longest = *text_lengths.iter().max().unwrap();
    let mask: Vec<i64> = text_lengths
        .iter()
        .flat_map(|&n| (0..longest).map(move |i| i64::from(i < n)))
        .collect();

    let latent = golden.get::<4>("latent", &device);
    let [b, z, h, w] = latent.dims();
    let flat = [b, z * h * w];
    let losses = golden.values("loss");
    assert_eq!(losses.len(), 4);
    for (step, want) in losses.iter().enumerate() {
        let t = golden
            .get::<2>("sigma", &device)
            .narrow(0, step, 1)
            .reshape([b]);
        let noise = golden
            .get::<5>("noise", &device)
            .narrow(0, step, 1)
            .reshape(flat);
        let x0 = latent.clone().reshape(flat);
        let noisy = interpolate(x0.clone(), noise.clone(), t.clone()).reshape([b, z, h, w]);
        let target = patchify(velocity_target(x0, noise).reshape([b, z, h, w]), 1);
        let inputs = DenoiserInputs {
            image: patchify(noisy, 1),
            grid: [h, w],
            t,
            text: golden.get::<3>("context", &device).unsqueeze_dim(2),
            text_mask: Tensor::from_data(TensorData::new(mask.clone(), [b, longest]), &device),
            text_lengths: text_lengths.clone(),
        };
        let (loss, grads) = if checkpointing {
            checkpointed_step(&model, &set, inputs.inner(), target.inner(), 1.0).unwrap()
        } else {
            let diff = tracked.velocity(inputs, &set) - target;
            let loss = diff.clone().mul(diff).mean();
            let value: f32 = loss.clone().into_scalar();
            (value, GradientsParams::from_grads(loss.backward(), &set))
        };
        assert!(
            (loss - want).abs() < 2e-5,
            "step {}: loss {loss}, PyTorch has {want}",
            step + 1
        );
        set = optim.step(lr.as_f64().unwrap(), set, grads);
        assert_factors(&golden, &format!("step{}", step + 1), &set);
    }
}

/// Every factor is PyTorch's after `when`. After the last step none is the one
/// it started as; in the first one `down` has no gradient yet, because `up` is
/// zero.
fn assert_factors(golden: &Golden, when: &str, set: &LoraAdapters) {
    let device = cpu_device();
    for (delta, site) in set.deltas.iter().zip(&set.targets) {
        for (which, weight) in [("down", &delta.lora_a.weight), ("up", &delta.lora_b.weight)] {
            let got = weight.val().inner();
            let want = golden.factor(when, site, which, &device);
            let off = max_difference(got.clone(), want);
            assert!(off < 5e-5, "{when}: {site} {which} is off by {off}");
            if when == "step4" {
                let moved = max_difference(got, golden.factor("init", site, which, &device));
                assert!(moved > 1e-3, "{site} {which} did not train");
            }
        }
    }
}

#[test]
fn training_steps_match_pytorch() {
    steps_match_pytorch(false);
}

#[test]
fn checkpointed_training_steps_match_pytorch() {
    steps_match_pytorch(true);
}

#[test]
fn the_fingerprint_names_both_encoders() {
    let info = FamilyInfo::of(ModelVariant::MossImage);
    assert_eq!(
        info.fingerprint,
        "moss-h4096-l32-enc32-v1-flux2vae-p2x2-bn-enc32"
    );
    let tiny = FamilyInfo::of(ModelVariant::TinyMossImage).fingerprint;
    assert_ne!(tiny, info.fingerprint);
}

/// A scratch folder, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let name = format!("loractl-moss-image-{tag}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn never() -> Result<PathBuf> {
    panic!("fetched although a tokenizer was given")
}

#[test]
fn the_tokenizer_is_fetched_only_when_none_is_given() {
    let dir = Scratch::new("fetch");
    let model = ModelConfig::default();
    let fetched = resolve_tokenizer(&model, &dir.0, || Ok("cached.json".into())).unwrap();
    assert_eq!(fetched, Path::new("cached.json"));

    let err = resolve_tokenizer(&model, &dir.0, || bail!("no network")).unwrap_err();
    let text = format!("{err:#}");
    for part in [
        "model.tokenizer",
        "OpenMOSS-Team/MOSS-Image-Base",
        "no network",
    ] {
        assert!(text.contains(part), "{text}");
    }

    let named = ModelConfig {
        tokenizer: Some("missing.json".into()),
        ..model
    };
    let err = resolve_tokenizer(&named, &dir.0, never).unwrap_err();
    assert!(err.to_string().contains("no file is there"), "{err}");
}

/// Another tokenizer is refused wherever it comes from.
#[test]
fn only_moss_images_own_tokenizer_is_accepted() {
    let dir = Scratch::new("hash");
    let other = "tests/fixtures/tiny-qwen35/tokenizer/tokenizer.json";
    std::fs::copy(other, dir.0.join("tokenizer/tokenizer.json")).unwrap();
    let in_base = ModelConfig::default();
    let named = ModelConfig {
        tokenizer: Some(Path::new(other).canonicalize().unwrap()),
        ..ModelConfig::default()
    };
    for model in [in_base, named] {
        let err = resolve_tokenizer(&model, &dir.0, never).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("is not MOSS-Image's tokenizer"), "{text}");
        assert!(text.contains("06b9509352d2af50"), "{text}");
    }
}

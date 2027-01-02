//! Offline encode parity: the burn FLUX.2 VAE against diffusers 0.44.0 on
//! identical weights (#238).
//!
//! `just flux2-vae-reference` builds a seeded `AutoencoderKLFlux2` at
//! [`Flux2VaeConfig::tiny`]'s size and saves its weights under both key layouts,
//! with the activations of its `encode` and of `Flux2Pipeline`'s packing and
//! normalisation. The same script proves the BFL file's names by loading renamed
//! weights strictly into Black Forest Labs' own class, whose `encode` has to
//! agree.

mod common;
use burn::tensor::{Tensor, TensorData};
use common::{assert_stage, cosine};
use loractl_core::cpu_device;
use loractl_core::flux2_vae::{Flux2Vae, Flux2VaeConfig};
use safetensors::{Dtype, SafeTensors, serialize_to_file, tensor::TensorView};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DIFFUSERS: &str = "tests/fixtures/tiny-flux2-vae/diffusers.safetensors";
const BFL: &str = "tests/fixtures/tiny-flux2-vae/bfl.safetensors";
const GOLDEN: &[u8] = include_bytes!("fixtures/tiny-flux2-vae/golden.safetensors");

/// Peak absolute error allowed per stage, as in the Qwen-Image VAE parity test.
const TOL: f32 = 1e-4;

fn golden(name: &str) -> (Vec<f32>, Vec<usize>) {
    let file = SafeTensors::deserialize(GOLDEN).unwrap();
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), Dtype::F32);
    let values = view.data().as_chunks::<4>().0;
    (
        values.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        view.shape().to_vec(),
    )
}

fn input() -> Tensor<4> {
    let (values, shape) = golden("input");
    Tensor::from_data(TensorData::new(values, shape), &cpu_device())
}

fn load(path: impl AsRef<Path>) -> anyhow::Result<Flux2Vae> {
    Flux2Vae::load(path.as_ref(), Flux2VaeConfig::tiny(), &cpu_device())
}

fn values(t: Tensor<4>) -> Vec<f32> {
    t.into_data().try_into_vec::<f32>().unwrap()
}

fn assert_golden(name: &str, got: Tensor<4>) {
    let (want, shape) = golden(name);
    assert_eq!(got.dims().to_vec(), shape, "{name}: shape");
    assert_stage(name, &values(got), &want, TOL);
}

fn assert_encode_parity(path: &str) {
    let trace = load(path).unwrap().encode_trace(input());
    assert_golden("after_conv_in", trace.after_conv_in);
    assert_golden("after_down", trace.after_down);
    assert_golden("after_mid", trace.after_mid);
    assert_golden("moments", trace.moments);
    assert_golden("latent_mode", trace.latent_mode);
    assert_golden("packed", trace.packed);
    let cos = cosine(&values(trace.latent.clone()), &golden("latent").0);
    assert!(cos > 0.999_999, "latent cosine {cos}");
    assert_golden("latent", trace.latent);
}

#[test]
fn a_diffusers_keyed_file_encodes_like_diffusers() {
    assert_encode_parity(DIFFUSERS);
}

#[test]
fn a_bfl_keyed_file_encodes_like_diffusers() {
    assert_encode_parity(BFL);
}

#[test]
#[should_panic(expected = "multiples of 16, got 32x40")]
fn a_side_that_is_not_a_multiple_of_16_is_refused() {
    let images = input().narrow(3, 0, 40);
    load(DIFFUSERS).unwrap().encode(images);
}

/// A copy of a fixture, changed by `edit`, in a file of its own.
struct Edited(PathBuf);

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

impl Edited {
    fn new(source: &str, tag: &str, edit: impl FnOnce(&mut Tensors)) -> Self {
        let bytes = std::fs::read(source).unwrap();
        let mut tensors: Tensors = SafeTensors::deserialize(&bytes)
            .unwrap()
            .iter()
            .map(|(name, v)| {
                let tensor = (v.dtype(), v.shape().to_vec(), v.data().to_vec());
                (name.to_string(), tensor)
            })
            .collect();
        edit(&mut tensors);
        let path = std::env::temp_dir().join(format!(
            "loractl-flux2-vae-{tag}-{}.safetensors",
            std::process::id()
        ));
        let views = tensors.iter().map(|(name, (dtype, shape, data))| {
            (name, TensorView::new(*dtype, shape.clone(), data).unwrap())
        });
        serialize_to_file(views, None, &path).unwrap();
        Self(path)
    }

    fn refusal(&self) -> String {
        format!("{:#}", load(&self.0).expect_err("the file is refused"))
    }
}

impl Drop for Edited {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn a_file_without_a_quant_conv_is_refused_in_either_layout() {
    for (source, key, tag) in [
        (DIFFUSERS, "quant_conv", "no-quant-diffusers"),
        (BFL, "encoder.quant_conv", "no-quant-bfl"),
    ] {
        let edited = Edited::new(source, tag, |t| {
            t.remove(&format!("{key}.weight")).unwrap();
            t.remove(&format!("{key}.bias")).unwrap();
        });
        let err = edited.refusal();
        assert!(err.contains("has no quant_conv"), "{err}");
    }
}

/// ComfyUI moves the quant convs to the top level of a BFL file it loads, and
/// saves them there.
#[test]
fn a_bfl_file_with_a_top_level_quant_conv_is_the_same_vae() {
    let edited = Edited::new(BFL, "top-level-quant", |t| {
        for part in ["weight", "bias"] {
            let tensor = t.remove(&format!("encoder.quant_conv.{part}")).unwrap();
            t.insert(format!("quant_conv.{part}"), tensor);
        }
    });
    let latent = |vae: Flux2Vae| values(vae.encode(input()));
    assert_eq!(latent(load(&edited.0).unwrap()), latent(load(BFL).unwrap()));
}

#[test]
fn two_quant_convs_in_one_file_are_refused() {
    let edited = Edited::new(BFL, "two-quants", |t| {
        let tensor = t["encoder.quant_conv.weight"].clone();
        t.insert("quant_conv.weight".into(), tensor);
    });
    let err = edited.refusal();
    assert!(err.contains("are both the encoder's quant_conv"), "{err}");
}

#[test]
fn a_missing_encoder_tensor_is_refused_by_name() {
    for (source, key, path) in [
        (DIFFUSERS, "bn.running_var", "bn.running_var"),
        (
            DIFFUSERS,
            "encoder.mid_block.resnets.1.norm2.bias",
            "encoder.mid_block.resnets.1.norm2.beta",
        ),
        (
            BFL,
            "encoder.down.1.downsample.conv.weight",
            "encoder.down_blocks.1.downsample.weight",
        ),
    ] {
        let edited = Edited::new(source, &format!("missing-{path}"), |t| {
            t.remove(key).unwrap();
        });
        let err = edited.refusal();
        assert!(err.contains("are missing") && err.contains(path), "{err}");
    }
}

#[test]
fn an_unexpected_tensor_is_refused_by_the_name_in_the_file() {
    for (source, key) in [
        (DIFFUSERS, "encoder.down_blocks.0.attentions.0.to_q.weight"),
        (BFL, "encoder.down.0.attn.0.q.weight"),
        (BFL, "encoder.down.4.block.0.conv1.weight"),
    ] {
        let edited = Edited::new(source, &format!("extra-{key}"), |t| {
            t.insert(key.into(), (Dtype::F32, vec![1], vec![0; 4]));
        });
        let err = edited.refusal();
        assert!(err.contains("no place") && err.contains(key), "{err}");
    }
}

#[test]
fn a_file_that_is_not_a_flux2_vae_or_mixes_layouts_is_refused() {
    let err = load("tests/fixtures/tiny-qwen-vae-native/qwen_image_vae.safetensors").unwrap_err();
    assert!(format!("{err:#}").contains("not a FLUX.2 VAE"), "{err:#}");

    let edited = Edited::new(BFL, "mixed", |t| {
        let tensor = t["encoder.conv_in.bias"].clone();
        t.insert("encoder.mid_block.resnets.0.conv1.bias".into(), tensor);
    });
    let err = edited.refusal();
    assert!(err.contains("mixes two key layouts"), "{err}");
}

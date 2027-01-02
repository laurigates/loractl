//! Opt-in encode parity on the **real** FLUX.2 VAE files (#238).
//!
//! Gated behind the `flux2-vae-real` feature AND `#[ignore]`. The files are not
//! checked in:
//!
//! ```sh
//! just flux2-vae-real-reference   # downloads both files, writes the golden
//! just test-flux2-vae-real        # runs THIS test
//! ```
//!
//! `flux2-vae_small` has diffusers keys and `flux2-vae` has BFL keys. Loading
//! the second proves that it carries a quant conv, since [`Flux2Vae::load`]
//! refuses a file without one; equal latents prove it is the same conv.
#![cfg(feature = "flux2-vae-real")]

mod common;
use burn::tensor::{Tensor, TensorData};
use common::{cosine, max_abs_diff};
use loractl_core::cpu_device;
use loractl_core::flux2_vae::{Flux2Vae, Flux2VaeConfig};
use safetensors::SafeTensors;
use std::path::Path;

const DIR: &str = "tests/fixtures/flux2-vae-real";

#[test]
#[ignore = "opt-in: needs the real FLUX.2 VAE files from `just flux2-vae-real-reference` (network + torch)"]
fn real_flux2_vae_files_encode_like_diffusers() {
    let dir = Path::new(DIR);
    let bytes = std::fs::read(dir.join("golden.safetensors")).unwrap_or_else(|e| {
        panic!("no golden in {DIR} ({e}); run `just flux2-vae-real-reference` first")
    });
    let golden = SafeTensors::deserialize(&bytes).unwrap();
    let values = |name: &str| -> (Vec<f32>, Vec<usize>) {
        let view = golden.tensor(name).unwrap();
        let data = view.data().as_chunks::<4>().0;
        (
            data.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            view.shape().to_vec(),
        )
    };
    let device = cpu_device();
    let (input, shape) = values("input");
    let input = Tensor::<4>::from_data(TensorData::new(input, shape), &device);
    let (want, want_shape) = values("latent");

    let encode = |file: &str| {
        let vae = Flux2Vae::load(&dir.join(file), Flux2VaeConfig::flux2(), &device).unwrap();
        let latent = vae.encode(input.clone());
        assert_eq!(latent.dims().to_vec(), want_shape);
        latent.into_data().try_into_vec::<f32>().unwrap()
    };
    let diffusers = encode("diffusers.safetensors");
    let (diff, cos) = (max_abs_diff(&diffusers, &want), cosine(&diffusers, &want));
    eprintln!("real encode: max|Δ| = {diff:e}, cosine = {cos:.8}");
    assert!(diff <= 5e-3, "max|Δ| = {diff:e} exceeds 5e-3");
    assert!(cos > 0.9999, "cosine {cos} must exceed 0.9999");

    assert_eq!(
        encode("bfl.safetensors"),
        diffusers,
        "the two files hold the same encoder"
    );
}

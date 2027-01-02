//! MOSS-Image denoiser parity and training-path tests (#236).
//!
//! The golden comes from the official `MOSSImageTransformer` (tiny config,
//! random weights, two captions of 5 and 3 tokens), which the reference script
//! also compares with ComfyUI's port. Regenerate with `just moss-dit-reference`.
//!
//! The released weights are covered by an opt-in test, since they need a
//! download: `just moss-dit-real-reference <denoiser>`, then
//! `just test-moss-dit-real`.

mod common;

use burn::module::{Module, Param};
use burn::optim::GradientsParams;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_store::bridge;
use burn_store::burn_pack::Tensor as PackTensor;
use common::{assert_stage, cosine, max_abs_diff};
use loractl_core::adapters::{LoraAdapters, build_adapters};
use loractl_core::block_ckpt::checkpointed_step;
use loractl_core::config::{LoraConfig, TargetSpec};
use loractl_core::cpu_device;
use loractl_core::diffusion_trainer::load_quant_module;
use loractl_core::family::DenoiserInputs;
use loractl_core::mmdit::{BaseLinear, patchify};
use loractl_core::moss_dit::{
    DEFAULT_TARGETS, MossDit, MossDitConfig, MossText, adapt_checkpoint, moss_rope_tables, situ,
};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: &str = "tests/fixtures/tiny-moss-dit/model.safetensors";
const GOLDEN: &str = "tests/fixtures/tiny-moss-dit/golden.safetensors";
const TEXT_LENS: [usize; 2] = [5, 3];
/// The trainer's initial loss scale.
const S: f32 = 16384.0;

/// The golden's tensors, all f32.
struct Golden(BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Golden {
    fn open() -> Self {
        Self::read(GOLDEN)
    }

    fn read(path: &str) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let tensors = file.tensors().into_iter().map(|(name, t)| {
            assert_eq!(t.dtype(), Dtype::F32, "{name}");
            let values = t.data().as_chunks::<4>().0.iter();
            let values = values.map(|b| f32::from_le_bytes(*b));
            (name, (t.shape().to_vec(), values.collect()))
        });
        Self(tensors.collect())
    }

    fn values(&self, name: &str) -> &[f32] {
        &self.0.get(name).unwrap_or_else(|| panic!("no {name}")).1
    }

    fn tensor<const D: usize>(&self, name: &str, device: &Device) -> Tensor<D> {
        let (shape, values) = &self.0[name];
        Tensor::from_data(TensorData::new(values.clone(), shape.clone()), device)
    }

    /// The batch: latent, captions and sigmas.
    fn inputs(&self, device: &Device) -> (Tensor<4>, MossText, Vec<f32>) {
        let text = MossText::new(self.tensor("context", device), TEXT_LENS.to_vec()).unwrap();
        (
            self.tensor("latent", device),
            text,
            self.values("sigma").to_vec(),
        )
    }
}

fn flat<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec().unwrap()
}

fn load(device: &Device) -> MossDit {
    MossDit::load(MossDitConfig::tiny(), Path::new(MODEL), device)
        .expect("the fixture loads")
        .no_grad()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("loractl-moss-{tag}-{}-{n}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A checkpoint in memory: dtype, shape and bytes by key.
type Checkpoint = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn read_checkpoint() -> Checkpoint {
    let bytes = std::fs::read(MODEL).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let entry = |t: TensorView| (t.dtype(), t.shape().to_vec(), t.data().to_vec());
    let tensors = file.tensors().into_iter();
    tensors.map(|(name, t)| (name, entry(t))).collect()
}

/// The layout of ComfyUI's repack: each block's q, k and v rows in one tensor.
fn fuse(mut checkpoint: Checkpoint) -> Checkpoint {
    for i in 0..MossDitConfig::tiny().layers {
        let parts = ["q", "k", "v"].map(|p| {
            checkpoint
                .remove(&format!("layers.{i}.proj.{p}.weight"))
                .unwrap()
        });
        let (dtype, shape, _) = parts[0].clone();
        let rows = parts.into_iter().flat_map(|p| p.2).collect();
        checkpoint.insert(
            format!("layers.{i}.proj.qkv.weight"),
            (dtype, vec![3 * shape[0], shape[1]], rows),
        );
    }
    checkpoint
}

fn write_checkpoint(path: &Path, checkpoint: &Checkpoint) {
    let views = checkpoint.iter().map(|(name, (dtype, shape, bytes))| {
        (name, TensorView::new(*dtype, shape.clone(), bytes).unwrap())
    });
    serialize_to_file(views, None, path).unwrap();
}

/// Load `checkpoint` and return the error's whole chain.
fn load_error(checkpoint: &Checkpoint) -> String {
    let dir = TempDir::new("error");
    let path = dir.0.join("model.safetensors");
    write_checkpoint(&path, checkpoint);
    let result = MossDit::load(MossDitConfig::tiny(), &path, &cpu_device());
    format!("{:#}", result.expect_err("the load fails"))
}

/// Every adapter of the golden, at its sites.
fn golden_adapters(g: &Golden, device: &Device) -> LoraAdapters {
    let mut set = adapters(".*", 2, 3.0, device);
    for (delta, site) in set.deltas.iter_mut().zip(&set.targets) {
        // burn stores a linear's weight as `[d_in, d_out]`.
        let factor = |name: &str| {
            let t: Tensor<2> = g.tensor(&format!("lora.{site}.{name}"), device);
            Param::from_tensor(t.transpose())
        };
        let shapes = (delta.lora_a.weight.dims(), delta.lora_b.weight.dims());
        delta.lora_a.weight = factor("down");
        delta.lora_b.weight = factor("up");
        let loaded = (delta.lora_a.weight.dims(), delta.lora_b.weight.dims());
        assert_eq!(shapes, loaded, "{site}");
    }
    set
}

fn adapters(pattern: &str, rank: u32, alpha: f32, device: &Device) -> LoraAdapters {
    let config = LoraConfig {
        rank,
        alpha,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: pattern.into(),
            rank: None,
            alpha: None,
        }],
    };
    build_adapters(&MossDitConfig::tiny().injectable_sites(), &config, device).unwrap()
}

/// The released shapes, and the fixture's config against the script's.
#[test]
fn configs_match_upstream() {
    let bytes = std::fs::read(GOLDEN).unwrap();
    let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
    let meta = header.metadata().clone().unwrap();
    let want: BTreeMap<String, f64> = serde_json::from_str(&meta["config"]).unwrap();
    let c = MossDitConfig::tiny();
    for (name, got) in [
        ("dim", c.dim),
        ("ffn_dim", c.ffn_dim),
        ("num_heads", c.heads),
        ("num_layers", c.layers),
        ("text_dim", c.text_dim),
        ("freq_dim", c.freq_dim),
        ("latent_channels", c.latent_channels),
    ] {
        assert_eq!(want.get(name), Some(&(got as f64)), "{name} in {want:?}");
    }
    let lens: Vec<usize> = serde_json::from_str(&meta["text_lens"]).unwrap();
    assert_eq!(lens, TEXT_LENS);

    let real = MossDitConfig::moss_image();
    assert_eq!(real.head_dim(), 128);
    assert_eq!(real.injectable_sites().len(), 42 * 6 + 11);
    assert_eq!(MossDitConfig::moss_image_truncated(42), real);
}

#[test]
fn situ_matches_upstream() {
    let (g, device) = (Golden::open(), cpu_device());
    let got = situ::<1>(
        g.tensor("situ.hidden", &device),
        g.tensor("situ.gate", &device),
    );
    assert_stage("situ", &flat(got), g.values("situ.out"), 1e-5);
}

/// Upstream's table is `[sin | cos]` per sample at its own length.
#[test]
fn rope_matches_upstream() {
    let (g, device) = (Golden::open(), cpu_device());
    let config = MossDitConfig::tiny();
    let rope = moss_rope_tables(&config, [3, 4], &TEXT_LENS, 5, &device);
    for (i, n) in TEXT_LENS.into_iter().enumerate() {
        let row = |t: &Tensor<3>| t.clone().narrow(0, i, 1).narrow(1, 0, 12 + n);
        let got = Tensor::cat(vec![row(&rope.sin), row(&rope.cos)], 2);
        assert_stage(
            &format!("rope.{i}"),
            &flat(got),
            g.values(&format!("rope.{i}")),
            1e-6,
        );
    }
}

/// The batch of unequal captions, stage by stage, against the official forward,
/// which runs each sample at its true length.
#[test]
fn staged_forward_matches_upstream() {
    let (g, device) = (Golden::open(), cpu_device());
    let (latent, text, sigma) = g.inputs(&device);
    let trace = load(&device).forward_trace(latent, &text, &sigma);

    assert_stage("time", &flat(trace.time), g.values("time"), 1e-5);
    let modulation = flat(trace.shared.modulation.clone());
    assert_stage("modulation", &modulation, g.values("modulation"), 1e-5);
    for (i, n) in TEXT_LENS.into_iter().enumerate() {
        let row = |t: &Tensor<3>, len: usize| flat(t.clone().narrow(0, i, 1).narrow(1, 0, len));
        for (stage, t, len, tol) in [
            ("image", &trace.image, 12, 1e-5),
            ("text", &trace.text, n, 1e-4),
            ("layer0", &trace.blocks[0], 12 + n, 1e-4),
            ("layer_last", &trace.blocks[2], 12 + n, 2e-4),
        ] {
            let name = format!("{stage}.{i}");
            assert_stage(&name, &row(t, len), g.values(&name), tol);
        }
    }
    let output = flat(trace.output);
    assert_stage("output", &output, g.values("output"), 1e-4);
    assert!(cosine(&output, g.values("output")) > 0.999_999);
}

/// A row's prediction is the one it gets alone, whatever its padding holds.
#[test]
fn a_batch_of_unequal_captions_equals_each_sample_alone() {
    let (g, device) = (Golden::open(), cpu_device());
    let model = load(&device);
    let (latent, _, sigma) = g.inputs(&device);
    let context: Tensor<3> = g.tensor("context", &device);

    // Large values in the padding, and two steps that are padding in both rows.
    let mut values = flat(Tensor::cat(vec![context.clone(), context.clone()], 1).narrow(1, 0, 7));
    for (row, n) in TEXT_LENS.into_iter().enumerate() {
        values[(row * 7 + n) * 40..(row + 1) * 7 * 40].fill(50.0);
    }
    let padded = Tensor::from_data(TensorData::new(values, [2, 7, 40]), &device);
    let text = MossText::new(padded, TEXT_LENS.to_vec()).unwrap();
    assert_eq!(text.embeds().dims(), [2, 5, 40], "common padding is cut");
    let together = model.forward(latent.clone(), &text, &sigma);

    for (i, n) in TEXT_LENS.into_iter().enumerate() {
        let own = context.clone().narrow(0, i, 1).narrow(1, 0, n);
        let alone = model.forward(
            latent.clone().narrow(0, i, 1),
            &MossText::new(own, vec![n]).unwrap(),
            &sigma[i..=i],
        );
        let row = flat(together.clone().narrow(0, i, 1));
        assert_stage(&format!("sample {i}"), &row, &flat(alone), 2e-5);
    }

    // The caption length matters: one more token changes the prediction.
    let longer = MossText::new(context, vec![5, 4]).unwrap();
    let other = flat(model.forward(latent, &longer, &sigma).narrow(0, 1, 1));
    assert!(max_abs_diff(&other, &flat(together.narrow(0, 1, 1))) > 1e-3);
}

#[test]
fn caption_lengths_are_checked() {
    let device = cpu_device();
    for lens in [vec![3], vec![3, 0], vec![3, 5]] {
        let embeds = Tensor::<3>::zeros([2, 4, 40], &device);
        assert!(MossText::new(embeds, lens.clone()).is_err(), "{lens:?}");
    }
}

/// The gradient of every site's two factors, against PyTorch autograd of the
/// official model.
#[test]
fn lora_gradients_match_upstream() {
    let g = Golden::open();
    let device = cpu_device().autodiff();
    let model = load(&cpu_device());
    let set = golden_adapters(&g, &device);
    let (latent, text, sigma) = g.inputs(&device);

    let output = model.forward_with_adapters(latent, &text, &sigma, &set);
    assert_stage(
        "output",
        &flat(output.clone()),
        g.values("lora.output"),
        2e-4,
    );
    let diff = output - g.tensor("target", &device);
    let loss = diff.clone().mul(diff).mean();
    assert_stage("loss", &flat(loss.clone()), g.values("lora.loss"), 1e-4);
    let grads = GradientsParams::from_grads(loss.backward(), &set);

    assert_eq!(set.deltas.len(), 3 * 6 + 11);
    for (delta, site) in set.deltas.iter().zip(&set.targets) {
        for (name, id) in [
            ("down", delta.lora_a.weight.id),
            ("up", delta.lora_b.weight.id),
        ] {
            let what = format!("{site}.{name}");
            let got = grads.get::<2>(id).unwrap_or_else(|| panic!("no {what}"));
            let got = flat(got.transpose());
            let want = g.values(&format!("lora.{site}.{name}_grad"));
            let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.0, "{what}: the golden gradient is zero");
            let relative = max_abs_diff(&got, want) / peak;
            assert!(relative < 2e-3, "{what}: relative error {relative:e}");
            assert!(cosine(&got, want) > 0.999_99, "{what}");
        }
    }
}

#[test]
fn fresh_adapters_do_not_change_the_output() {
    let (g, device) = (Golden::open(), cpu_device());
    let model = load(&device);
    let (latent, text, sigma) = g.inputs(&device);
    let set = adapters(".*", 4, 4.0, &device);
    assert_eq!(
        flat(model.forward(latent.clone(), &text, &sigma)),
        flat(model.forward_with_adapters(latent, &text, &sigma, &set))
    );
}

/// The block-wise backward gives the loss and the gradients of the plain one,
/// bit for bit, for every factor.
fn assert_checkpointed_equals_monolithic(model: &MossDit, pattern: &str, sites: usize) {
    let g = Golden::open();
    let (plain, device) = (cpu_device(), cpu_device().autodiff());
    let mut set = golden_adapters(&g, &device);
    let keep = adapters(pattern, 1, 1.0, &plain).targets;
    let kept = set.targets.iter().map(|t| keep.contains(t));
    let kept: Vec<bool> = kept.collect();
    let mut flags = kept.iter();
    set.deltas.retain(|_| *flags.next().unwrap());
    let mut flags = kept.iter();
    set.targets.retain(|_| *flags.next().unwrap());
    assert_eq!(set.deltas.len(), sites);

    let (latent, text, sigma) = g.inputs(&device);
    let output = model.forward_with_adapters(latent, &text, &sigma, &set);
    // In token order, so that the mean adds up in the same order.
    let diff = patchify(output - g.tensor("target", &device), 1);
    let loss = diff.clone().mul(diff).mean();
    let want_loss = flat(loss.clone())[0];
    let want = GradientsParams::from_grads((loss * S).backward(), &set);

    let (latent, _, sigma) = g.inputs(&plain);
    let [_, _, h, w] = latent.dims();
    let mask: Vec<i32> = TEXT_LENS
        .iter()
        .flat_map(|&n| (0..5).map(move |i| i32::from(i < n)))
        .collect();
    let inputs = DenoiserInputs {
        image: patchify(latent, 1),
        grid: [h, w],
        t: Tensor::from_data(TensorData::new(sigma, [2]), &plain),
        text: g.tensor::<3>("context", &plain).unsqueeze_dim(2),
        text_mask: Tensor::from_data(TensorData::new(mask, [2, 5]), &plain),
        text_lengths: TEXT_LENS.to_vec(),
    };
    let target = patchify(g.tensor("target", &plain), 1);
    let (loss, got) = checkpointed_step(model, &set, inputs, target, S).expect("the loss reads");
    assert_eq!(loss, want_loss);
    assert_eq!(got.len(), 2 * sites);
    for (delta, site) in set.deltas.iter().zip(&set.targets) {
        for id in [delta.lora_a.weight.id, delta.lora_b.weight.id] {
            let read = |from: &GradientsParams| {
                flat(
                    from.get::<2>(id)
                        .unwrap_or_else(|| panic!("none at {site}")),
                )
            };
            let (got, want) = (read(&got), read(&want));
            assert!(want.iter().any(|v| *v != 0.0), "{site}: zero gradient");
            assert_eq!(got, want, "{site}");
        }
    }
}

#[test]
fn checkpointed_gradients_equal_the_monolithic_ones() {
    let model = load(&cpu_device());
    assert_checkpointed_equals_monolithic(&model, ".*", 29);
    assert_checkpointed_equals_monolithic(&model, DEFAULT_TARGETS, 18);
    // Only the last part of the sweep.
    assert_checkpointed_equals_monolithic(&model, r"^text_embedder\.", 11);
}

#[test]
fn checkpointed_gradients_equal_the_monolithic_ones_on_a_quantized_base() {
    let device = cpu_device();
    let model = load(&device).into_quantized(QuantValue::Q8S, &device);
    assert_checkpointed_equals_monolithic(&model.no_grad(), ".*", 29);
}

/// The sites, the module's handles to them and the checkpoint's shapes agree.
#[test]
fn sites_name_the_modules_linears() {
    let config = MossDitConfig::tiny();
    let sites = config.injectable_sites();
    let checkpoint = read_checkpoint();
    for site in &sites {
        let shape = &checkpoint[&format!("{}.weight", site.path)].1;
        assert_eq!(shape, &[site.d_out, site.d_in], "{}", site.path);
    }
    let mut model = MossDit::init(config, &cpu_device());
    let paths: Vec<String> = model.base_linears_mut().into_iter().map(|s| s.0).collect();
    let want: Vec<String> = sites.iter().map(|s| s.path.clone()).collect();
    assert_eq!(paths, want);

    let chosen = adapters(DEFAULT_TARGETS, 1, 1.0, &cpu_device()).targets;
    let quantized = model.all_base_linears_mut().into_iter().map(|s| s.0);
    assert_eq!(chosen, quantized.collect::<Vec<_>>());
    assert_eq!(chosen.len(), 18);
}

/// ComfyUI's fused file gives the same model as the official one.
#[test]
fn a_fused_checkpoint_loads_like_the_separate_one() {
    let (g, device) = (Golden::open(), cpu_device());
    let dir = TempDir::new("fused");
    let path = dir.0.join("fused.safetensors");
    let mut fused = fuse(read_checkpoint());
    assert!(!fused.contains_key("layers.0.proj.q.weight"));
    // A buffer of a wrong size: it must be ignored, not loaded.
    fused.insert("rope.bands".into(), (Dtype::F32, vec![1], vec![0; 4]));
    write_checkpoint(&path, &fused);

    let model = MossDit::load(MossDitConfig::tiny(), &path, &device).unwrap();
    let (latent, text, sigma) = g.inputs(&device);
    assert_eq!(
        flat(model.forward(latent.clone(), &text, &sigma)),
        flat(load(&device).forward(latent, &text, &sigma))
    );
}

/// A scaled-fp8 file whose q, k and v are fused, loaded in full precision and
/// quantized, against the same bytes in separate tensors.
#[test]
fn a_fused_scaled_fp8_checkpoint_loads_like_the_separate_one() {
    let (g, device) = (Golden::open(), cpu_device());
    let dir = TempDir::new("fp8");
    let mut separate = read_checkpoint();
    let sites = MossDitConfig::tiny().injectable_sites();
    let blocks = sites.iter().filter(|s| s.path.starts_with("layers."));
    for (i, site) in blocks.enumerate() {
        let (dtype, _, bytes) = separate.get_mut(&format!("{}.weight", site.path)).unwrap();
        // Every finite positive and negative fp8 value.
        *bytes = (0..site.d_in * site.d_out)
            .map(|k| ((k * 31 + i * 7) % 127) as u8 | if k % 3 == 0 { 0x80 } else { 0 })
            .collect();
        *dtype = Dtype::F8_E4M3;
    }
    let mut fused = fuse(separate.clone());
    for checkpoint in [&mut separate, &mut fused] {
        let scaled: Vec<String> = checkpoint
            .iter()
            .filter(|(_, (dtype, ..))| *dtype == Dtype::F8_E4M3)
            .map(|(name, _)| name.clone())
            .collect();
        for name in scaled {
            let scale = 1e-3f32.to_le_bytes().to_vec();
            checkpoint.insert(format!("{name}_scale"), (Dtype::F32, vec![], scale));
        }
    }
    let (latent, text, sigma) = g.inputs(&device);
    let run = |name: &str, checkpoint: &Checkpoint| {
        let path = dir.0.join(name);
        write_checkpoint(&path, checkpoint);
        let plain = MossDit::load(MossDitConfig::tiny(), &path, &device).unwrap();
        let skeleton =
            MossDit::init(MossDitConfig::tiny(), &device).into_quantized(QuantValue::Q8S, &device);
        let quantized = load_quant_module(
            skeleton,
            &path,
            &MossDit::key_remap(),
            "MOSS-Image",
            QuantValue::Q8S,
            0,
            None,
            &device,
            &mut |_| {},
        )
        .unwrap();
        [plain, quantized].map(|model| flat(model.forward(latent.clone(), &text, &sigma)))
    };
    let (separate, fused) = (run("separate", &separate), run("fused", &fused));
    assert!(separate[0].iter().all(|v| v.is_finite()));
    assert_eq!(separate, fused);
    assert!(cosine(&fused[0], &fused[1]) > 0.999);
}

#[test]
fn a_wrong_checkpoint_is_refused() {
    let good = read_checkpoint();

    let mut both = fuse(good.clone());
    let q = good["layers.1.proj.q.weight"].clone();
    both.insert("layers.1.proj.q.weight".into(), q);
    let error = load_error(&both);
    assert!(
        error.contains("has both layers.1.proj.qkv.weight"),
        "{error}"
    );

    let mut uneven = fuse(good.clone());
    let qkv = uneven.get_mut("layers.0.proj.qkv.weight").unwrap();
    qkv.1[0] -= 1;
    qkv.2.truncate(qkv.1[0] * qkv.1[1] * 2);
    let error = load_error(&uneven);
    assert!(error.contains("does not split into q, k and v"), "{error}");

    let mut missing = good.clone();
    missing.remove("layers.2.proj.v.weight");
    let error = load_error(&missing);
    assert!(error.contains("is missing parameters"), "{error}");
    assert!(error.contains("layers.2.proj.v"), "{error}");

    let mut extra = good;
    let weight = extra["layers.0.proj.o.weight"].clone();
    extra.insert("layers.3.proj.o.weight".into(), weight);
    let error = load_error(&extra);
    assert!(
        error.contains("tensors the model does not consume"),
        "{error}"
    );
}

/// Splitting reads nothing, and reading one part reads the fused tensor once.
#[test]
fn a_fused_weight_is_split_lazily() {
    let reads = Arc::new(AtomicUsize::new(0));
    let counter = reads.clone();
    let fused: PackTensor = bridge::deferred(
        "layers.0.proj.qkv.weight".into(),
        DType::F32,
        vec![6, 2].into(),
        None,
        move || {
            counter.fetch_add(1, Ordering::Relaxed);
            let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
            Ok(TensorData::new(values, [6, 2]))
        },
    );
    let parts = adapt_checkpoint(vec![fused]).unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    for (i, (part, name)) in parts.into_iter().zip(["q", "k", "v"]).enumerate() {
        assert_eq!(part.name, format!("layers.0.proj.{name}.weight"));
        let data = bridge::into_data(part).unwrap();
        assert_eq!(data.shape().to_vec(), [2, 2]);
        let want: Vec<f32> = (0..4).map(|v| (4 * i + v) as f32).collect();
        assert_eq!(data.try_into_vec::<f32>().unwrap(), want);
        assert_eq!(reads.load(Ordering::Relaxed), i + 1);
    }
}

/// Every base linear of the blocks, read back from its stored precision.
fn stored_weights(model: &mut MossDit) -> Vec<(String, usize, Vec<f32>)> {
    let sites = model.all_base_linears_mut().into_iter();
    sites
        .map(|(site, base)| {
            let BaseLinear::Quant(q) = base else {
                panic!("{site} is not quantized");
            };
            let chunks = q.weight.iter().map(|w| flat(w.val().dequantize()));
            let chunks: Vec<Vec<f32>> = chunks.collect();
            (site, chunks.len(), chunks.concat())
        })
        .collect()
}

/// The streaming loader, for both layouts, gives what quantizing the loaded
/// model gives.
#[test]
fn both_layouts_load_quantized() {
    let (g, device) = (Golden::open(), cpu_device());
    let dir = TempDir::new("quant");
    let fused = dir.0.join("fused.safetensors");
    write_checkpoint(&fused, &fuse(read_checkpoint()));
    let (latent, text, sigma) = g.inputs(&device);

    for (value, chunk_bytes) in [
        (QuantValue::Q8S, 0),
        (QuantValue::Q4S, 0),
        (QuantValue::Q4S, 4096),
    ] {
        let mut want = load(&device).into_quantized_chunked(value, chunk_bytes, &device);
        let want_output = flat(want.forward(latent.clone(), &text, &sigma));
        let want = stored_weights(&mut want);
        assert_eq!(want.len(), 18);
        assert_eq!(want.iter().any(|w| w.1 > 1), chunk_bytes > 0);
        for path in [Path::new(MODEL), &fused] {
            let skeleton = MossDit::init(MossDitConfig::tiny(), &device).into_quantized_chunked(
                value,
                chunk_bytes,
                &device,
            );
            let mut model = load_quant_module(
                skeleton,
                path,
                &MossDit::key_remap(),
                "MOSS-Image",
                value,
                chunk_bytes,
                None,
                &device,
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(stored_weights(&mut model), want, "{value:?} {path:?}");
            let output = flat(model.forward(latent.clone(), &text, &sigma));
            assert_eq!(output, want_output, "{value:?} {path:?}");
        }
        let similarity = cosine(&want_output, g.values("output"));
        let floor = if value == QuantValue::Q8S { 0.999 } else { 0.9 };
        assert!(similarity > floor, "{value:?}: cosine {similarity}");
    }
}

/// The first blocks of a released checkpoint at their real widths.
#[test]
#[ignore = "needs released weights: `just moss-dit-real-reference <denoiser>`"]
fn the_real_weights_match_upstream() {
    let dir = Path::new("tests/fixtures/moss-dit-real");
    let path = dir.join("golden.safetensors");
    let g = Golden::read(path.to_str().unwrap());
    let bytes = std::fs::read(&path).unwrap();
    let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
    let meta = header.metadata().clone().unwrap();
    let layers = meta["layers"].parse().unwrap();
    let lens: Vec<usize> = serde_json::from_str(&meta["text_lens"]).unwrap();

    let device = cpu_device();
    let config = MossDitConfig::moss_image_truncated(layers);
    let model = MossDit::load(config, &dir.join("model.safetensors"), &device).unwrap();
    let text = MossText::new(g.tensor("context", &device), lens).unwrap();
    let output = model.forward(g.tensor("latent", &device), &text, g.values("sigma"));
    let (got, want) = (flat(output), g.values("output"));
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert_stage("output", &got, want, 1e-3 * peak);
    assert!(cosine(&got, want) > 0.999_99);
}

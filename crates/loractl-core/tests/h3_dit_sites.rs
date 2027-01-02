//! Pins what the MiniMax H3 denoiser's config alone says about the model
//! (#204): the LoRA site enumeration, the parameter count, the key and shape
//! contract of the original-layout checkpoint, and the quantized form.
//!
//! Nothing here builds the real model. [`H3DitConfig::injectable_sites`],
//! [`H3DitConfig::native_tensors`] and [`H3DitConfig::param_count`] are shape
//! arithmetic, so the 33B configuration is checked without allocating it.

mod common;
use burn::tensor::quantization::QuantValue;
use burn::tensor::{Device, Tensor, TensorData};
use common::cosine;
use loractl_core::cpu_device;
use loractl_core::h3_dit::{AdaLn, H3Dit, H3DitConfig, H3Layout, H3Modality};
use loractl_core::mmdit::BaseLinear;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// `mmdit`'s quantized-forward bounds (`tests/quant_mmdit.rs`): max deviation
/// over the plain output's peak, and the cosine floor.
const REL_TOL_INT8: f32 = 5.0e-2;
const REL_TOL_INT4: f32 = 5.0e-1;
const COS_MIN_INT8: f64 = 0.999;
const COS_MIN_INT4: f64 = 0.99;

fn site_tuples(sites: Vec<loractl_core::LoraSite>) -> Vec<(String, usize, usize)> {
    sites
        .into_iter()
        .map(|s| (s.path, s.d_in, s.d_out))
        .collect()
}

#[test]
fn minimax_h3_advertises_the_four_token_path_linears_of_each_block() {
    let cfg = H3DitConfig::minimax_h3();
    let sites = site_tuples(cfg.injectable_sites());
    assert_eq!(sites.len(), 200, "4 sites in each of 50 blocks");
    assert_eq!(
        sites[..4],
        [
            ("blocks.0.attn.qkv_proj".to_string(), 5376, 21504),
            ("blocks.0.attn.out_proj".to_string(), 7168, 5376),
            ("blocks.0.mlp.fc1".to_string(), 5376, 28672),
            ("blocks.0.mlp.fc2".to_string(), 14336, 5376),
        ]
    );
    assert_eq!(sites[199].0, "blocks.49.mlp.fc2");
    // The block-checkpointed step hands gradients only to `blocks.{i}.` paths,
    // and no open trainer adapts the AdaLN projection.
    for (path, _, _) in &sites {
        assert!(path.starts_with("blocks."), "{path}");
        assert!(!path.contains("adaln"), "{path}");
    }
    // The pruned form has the same sites.
    assert_eq!(
        sites,
        site_tuples(H3DitConfig::minimax_h3_pruned().injectable_sites())
    );
}

#[test]
fn tiny_sites_are_named_after_the_native_checkpoint_keys() {
    let names: Vec<String> = H3DitConfig::tiny()
        .injectable_sites()
        .into_iter()
        .map(|s| s.path)
        .collect();
    assert_eq!(
        names,
        [
            "blocks.0.attn.qkv_proj",
            "blocks.0.attn.out_proj",
            "blocks.0.mlp.fc1",
            "blocks.0.mlp.fc2",
            "blocks.1.attn.qkv_proj",
            "blocks.1.attn.out_proj",
            "blocks.1.mlp.fc1",
            "blocks.1.mlp.fc2",
        ]
    );
    // Every site is a Linear weight of the checkpoint, with its dims.
    let tensors: BTreeMap<String, Vec<usize>> =
        H3DitConfig::tiny().native_tensors().into_iter().collect();
    for site in H3DitConfig::tiny().injectable_sites() {
        assert_eq!(
            tensors[&format!("{}.weight", site.path)],
            [site.d_out, site.d_in],
            "{}",
            site.path
        );
    }
}

#[test]
fn model_sites_and_base_linear_handles_follow_the_config() {
    let device = cpu_device();
    let cfg = H3DitConfig::tiny();
    let mut model = H3Dit::init(cfg.clone(), &device);
    let from_config = site_tuples(cfg.injectable_sites());
    assert_eq!(site_tuples(model.injectable_sites()), from_config);

    let handles: Vec<String> = model
        .base_linears_mut()
        .into_iter()
        .map(|(path, _)| path)
        .collect();
    let paths: Vec<String> = from_config.into_iter().map(|(path, _, _)| path).collect();
    assert_eq!(handles, paths, "same paths, same order");
}

#[test]
fn truncated_config_keeps_the_real_widths() {
    let cfg = H3DitConfig::minimax_h3_truncated(2);
    assert_eq!(cfg.num_layers, 2);
    assert_eq!(
        cfg,
        H3DitConfig {
            num_layers: 2,
            ..H3DitConfig::minimax_h3()
        }
    );
    assert_eq!(cfg.injectable_sites().len(), 8);
}

#[test]
fn minimax_h3_counts_33_122_992_896_parameters() {
    let cfg = H3DitConfig::minimax_h3();
    // The Hugging Face API's `safetensors.total` for MiniMaxAI/MiniMax-H3's
    // transformer, and what the index's `total_size` implies.
    assert_eq!(cfg.param_count(), 33_122_992_896);
    // 535 keys in the original layout: the 534 parameters and `rope.inv_freq`.
    assert_eq!(cfg.native_tensors().len(), 535);

    // The pruned form drops the timestep MLP and folds 51 projections from
    // 2688 to 8 inputs.
    let folded_away = 15_835_008 + (50 * 96_768 + 10_752) * (2688 - 8) - 1025 * 8;
    assert_eq!(
        H3DitConfig::minimax_h3_pruned().param_count(),
        33_122_992_896 - folded_away
    );
}

/// The values no tensor shape shows, from `transformer/config.json` of
/// `MiniMaxAI/MiniMax-H3`.
#[test]
fn minimax_h3_has_the_released_epsilons_and_rope_base() {
    for cfg in [H3DitConfig::minimax_h3(), H3DitConfig::minimax_h3_pruned()] {
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.qk_norm_eps, 1e-5);
        assert_eq!(cfg.final_norm_eps, 1e-5);
        assert_eq!(cfg.rope_theta, 10000.0);
    }
}

/// The safetensors header of the pruned checkpoint on the GPU host
/// (`minimax_h3_fl2va_pruned_int8_convrot.safetensors`), as
/// `(key pattern, count, shape)` with `{}` for the block index. Names and
/// shapes only, read from the header on 2027-01-01.
const ON_HOST_PRUNED: &[(&str, usize, &[usize])] = &[
    ("adaln_t_table", 1, &[1025, 8]),
    ("audio_patch_proj.bias", 1, &[5376]),
    ("audio_patch_proj.weight", 1, &[5376, 32]),
    ("blocks.{}.adaln_proj.linear.bias", 50, &[96768]),
    ("blocks.{}.adaln_proj.linear.weight", 50, &[96768, 8]),
    ("blocks.{}.attn.k_norm.weight", 50, &[128]),
    ("blocks.{}.attn.out_proj.comfy_quant", 50, &[72]),
    ("blocks.{}.attn.out_proj.weight", 50, &[5376, 7168]),
    ("blocks.{}.attn.out_proj.weight_scale", 50, &[5376, 1]),
    ("blocks.{}.attn.q_norm.weight", 50, &[128]),
    ("blocks.{}.attn.qkv_proj.comfy_quant", 50, &[72]),
    ("blocks.{}.attn.qkv_proj.weight", 50, &[21504, 5376]),
    ("blocks.{}.attn.qkv_proj.weight_scale", 50, &[21504, 1]),
    ("blocks.{}.mlp.fc1.comfy_quant", 50, &[72]),
    ("blocks.{}.mlp.fc1.weight", 50, &[28672, 5376]),
    ("blocks.{}.mlp.fc1.weight_scale", 50, &[28672, 1]),
    ("blocks.{}.mlp.fc2.comfy_quant", 50, &[72]),
    ("blocks.{}.mlp.fc2.weight", 50, &[5376, 14336]),
    ("blocks.{}.mlp.fc2.weight_scale", 50, &[5376, 1]),
    ("blocks.{}.norm1.weight", 50, &[5376]),
    ("blocks.{}.norm2.weight", 50, &[5376]),
    ("condition_proj.bias", 1, &[5376]),
    ("condition_proj.weight", 1, &[5376, 5120]),
    ("final_layer.adaln_proj.linear.bias", 1, &[10752]),
    ("final_layer.adaln_proj.linear.weight", 1, &[10752, 8]),
    ("final_layer.audio_out.bias", 1, &[32]),
    ("final_layer.audio_out.weight", 1, &[32, 5376]),
    ("final_layer.norm.weight", 1, &[5376]),
    ("final_layer.video_out.bias", 1, &[96]),
    ("final_layer.video_out.weight", 1, &[96, 5376]),
    ("rope.inv_freq", 1, &[16]),
    ("token_refiner.blocks.{}.attn.k_norm.weight", 2, &[128]),
    (
        "token_refiner.blocks.{}.attn.out_proj.weight",
        2,
        &[5376, 7168],
    ),
    ("token_refiner.blocks.{}.attn.q_norm.weight", 2, &[128]),
    (
        "token_refiner.blocks.{}.attn.qkv_proj.weight",
        2,
        &[21504, 5376],
    ),
    ("token_refiner.blocks.{}.mlp.fc1.weight", 2, &[28672, 5376]),
    ("token_refiner.blocks.{}.mlp.fc2.weight", 2, &[5376, 14336]),
    ("token_refiner.blocks.{}.norm1.weight", 2, &[5376]),
    ("token_refiner.blocks.{}.norm2.weight", 2, &[5376]),
    ("token_refiner.final_norm.weight", 1, &[5376]),
    ("video_patch_proj.bias", 1, &[5376]),
    ("video_patch_proj.weight", 1, &[5376, 96]),
];

#[test]
fn pruned_minimax_h3_expects_the_on_host_checkpoints_keys_and_shapes() {
    let mut on_host: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (pattern, count, shape) in ON_HOST_PRUNED {
        for i in 0..*count {
            on_host.insert(pattern.replace("{}", &i.to_string()), shape.to_vec());
        }
    }
    assert_eq!(on_host.len(), 932, "the file's tensor count");

    // The file stores each of the 200 block Linears as an int8 weight with a
    // `weight_scale` and a `comfy_quant` marker. Those two sidecars belong to
    // that storage format, which this module does not read.
    let sidecar = |key: &str| key.ends_with(".weight_scale") || key.ends_with(".comfy_quant");
    assert_eq!(on_host.keys().filter(|k| sidecar(k)).count(), 400);
    on_host.retain(|key, _| !sidecar(key));

    let cfg = H3DitConfig::minimax_h3_pruned();
    assert_eq!(
        cfg.adaln,
        AdaLn::Pruned {
            grid: 1025,
            rank: 8
        }
    );
    let expected: BTreeMap<String, Vec<usize>> = cfg.native_tensors().into_iter().collect();
    assert_eq!(expected.len(), 532);
    assert_eq!(expected, on_host);
}

// --- the quantized form --------------------------------------------------------

/// A deterministic packed sequence for `cfg`: two text rows, three video rows,
/// two audio rows, two timesteps.
fn inputs(cfg: &H3DitConfig, device: &Device) -> (Tensor<3>, Tensor<3>, Tensor<3>, H3Layout) {
    let ramp = |shape: [usize; 3], phase: f32| {
        let n: usize = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 0.137 + phase).sin() * 0.5)
            .collect();
        Tensor::<1>::from_data(TensorData::new(values, [n]), device).reshape(shape)
    };
    let tags = [
        H3Modality::Text,
        H3Modality::Text,
        H3Modality::Audio,
        H3Modality::Audio,
        H3Modality::Video,
        H3Modality::Video,
        H3Modality::Video,
    ];
    let layout = H3Layout {
        timesteps: vec![0.25, 0.8],
        timestep_indices: vec![0, 0, 1, 1, 0, 0, 0],
        token_tags: tags.to_vec(),
        position_ids: (0..tags.len())
            .map(|i| [i as f32, (i % 3) as f32 * 7.5, (i % 2) as f32 * -3.25])
            .collect(),
        video_indices: vec![4, 5, 6],
        audio_indices: vec![2, 3],
        text_indices: vec![0, 1],
    };
    (
        ramp([1, 3, cfg.video_patch_dim()], 0.1),
        ramp([1, 2, cfg.audio_in_channels], 0.4),
        ramp([1, 2, cfg.text_dim], 0.7),
        layout,
    )
}

fn flatten(t: Tensor<3>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// The CPU device's random stream belongs to the process, so a test that draws
/// weights holds this for its whole run.
static WEIGHT_DRAWS: Mutex<()> = Mutex::new(());

/// A randomly initialized tiny model that has the same weights on every run,
/// as long as the guard is held until they are drawn (at first use).
fn seeded_model(device: &Device) -> (MutexGuard<'static, ()>, H3Dit) {
    let guard = WEIGHT_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    device.seed(204);
    (guard, H3Dit::init(H3DitConfig::tiny(), device))
}

fn quantized_forward_matches_plain(value: QuantValue, rel_tol: f32, cos_min: f64) {
    let device = cpu_device();
    let cfg = H3DitConfig::tiny();
    let (_draws, plain) = seeded_model(&device);

    let (video, audio, text, layout) = inputs(&cfg, &device);
    // The plain forward comes first: it draws the lazily initialized weights,
    // so the clone below quantizes the same draw.
    let (plain_video, plain_audio) =
        plain.forward(video.clone(), audio.clone(), text.clone(), &layout);
    let quant = plain.clone().into_quantized(value, &device);
    let (quant_video, quant_audio) = quant.forward(video, audio, text, &layout);
    for (name, plain, quant) in [
        ("video", flatten(plain_video), flatten(quant_video)),
        ("audio", flatten(plain_audio), flatten(quant_audio)),
    ] {
        let peak = plain.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak > 0.0, "degenerate plain {name} output");
        let max_abs = common::max_abs_diff(&plain, &quant);
        let rel = max_abs / peak;
        let cos = cosine(&plain, &quant);
        eprintln!("{name} quant vs plain ({value:?}): max|Δ|/peak = {rel:e}, cos = {cos:.6}");
        assert!(max_abs > 0.0, "{name}: did quantization run?");
        assert!(rel <= rel_tol, "{name} drifts {rel:e} ({value:?})");
        assert!(cos >= cos_min, "{name} cosine {cos:.6} ({value:?})");
    }
}

#[test]
fn quantized_forward_matches_plain_within_int8_tolerance() {
    quantized_forward_matches_plain(QuantValue::Q8S, REL_TOL_INT8, COS_MIN_INT8);
}

#[test]
fn quantized_forward_matches_plain_within_int4_tolerance() {
    quantized_forward_matches_plain(QuantValue::Q4S, REL_TOL_INT4, COS_MIN_INT4);
}

/// `into_quantized` swaps every block-aligned base linear, and
/// `all_base_linears_mut` names each one: a quantized site missing from that
/// list would keep placeholder weights under a streaming quantized load.
#[test]
fn every_base_linear_is_quantized_and_enumerated() {
    let device = cpu_device();
    let cfg = H3DitConfig::tiny();
    let (_draws, model) = seeded_model(&device);
    let mut model = model.into_quantized(QuantValue::Q8S, &device);

    let all = model.all_base_linears_mut();
    let quantized = |base: &BaseLinear| matches!(base, BaseLinear::Quant(_));
    assert!(all.iter().all(|(_, base)| quantized(base)));
    let paths: Vec<String> = all.into_iter().map(|(path, _)| path).collect();
    let block = |prefix: &str| {
        ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"].map(|n| format!("{prefix}.{n}"))
    };
    let expected: Vec<String> = [
        block("blocks.0"),
        block("blocks.1"),
        block("token_refiner.blocks.0"),
    ]
    .concat();
    assert_eq!(paths, expected);

    // The injectable subset is a prefix of it, in the same order.
    let injectable: Vec<String> = cfg.injectable_sites().into_iter().map(|s| s.path).collect();
    assert_eq!(paths[..injectable.len()], injectable);
}

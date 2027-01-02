//! The Qwen3.5 hybrid text trunk against transformers (#236).
//!
//! `just qwen35-reference` builds a seeded `Qwen3_5Model` of transformers
//! 5.27.1 and records its activations: every stage of one linear-attention
//! and one full-attention layer over 7 tokens, and every layer's output over
//! 7 and over 150 tokens. 150 tokens span three of the 64-token chunks
//! upstream's delta rule works in; the recurrence here has no chunks.

mod common;
#[path = "common/qwen35.rs"]
mod fixture;

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use common::{assert_stage, cosine, max_abs_diff};
use fixture::{Tensors, bits, flatten, golden, resident, row};
use loractl_core::cpu_device;
use loractl_core::qwen35::{DeltaInputs, LayerKind, Qwen35Config, SequenceTables};
use safetensors::SafeTensors;

/// For one stage of one layer.
const STAGE_TOL: f32 = 2e-5;
/// For the residual stream, which reaches 13 here and carries every earlier
/// layer's rounding. Upstream's own f32 run is 5.4e-5 from its f64 run on this
/// fixture.
const STREAM_TOL: f32 = 1e-4;

fn ids(prefix: &str) -> Vec<i64> {
    let bytes = std::fs::read("tests/fixtures/qwen35_tiny_golden.safetensors").unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let view = st.tensor(&format!("{prefix}.ids")).unwrap();
    let (values, _) = view.data().as_chunks::<8>();
    values.iter().map(|b| i64::from_le_bytes(*b)).collect()
}

fn tensor(golden: &Tensors, name: &str, device: &Device) -> Tensor<3> {
    let (shape, values) = &golden[name];
    let shape: [usize; 3] = shape.clone().try_into().unwrap();
    Tensor::from_data(TensorData::new(values.clone(), shape), device)
}

// ---- The architecture ----

#[test]
fn the_9b_config_is_the_published_one() {
    let config = Qwen35Config::qwen35_9b();
    let kinds: Vec<LayerKind> = (0..config.num_hidden_layers)
        .map(|i| config.layer_kind(i))
        .collect();
    let block = [
        LayerKind::Linear,
        LayerKind::Linear,
        LayerKind::Linear,
        LayerKind::Full,
    ];
    assert_eq!(kinds, block.repeat(8), "24 linear and 8 full layers");
    assert_eq!(config.rotary_dim(), 64, "2 x sum(mrope_section)");

    let params = |kind| -> usize {
        let tensors = config.layer_tensors(kind);
        tensors
            .iter()
            .map(|(_, s)| s.iter().product::<usize>())
            .sum()
    };
    // Counted on `Qwen3_5TextModel(Qwen3_5TextConfig())`.
    let (linear, full) = (params(LayerKind::Linear), params(LayerKind::Full));
    assert_eq!(linear, 218_407_104);
    assert_eq!(full, 209_723_904);
    let rest = (config.vocab_size + 1) * config.hidden_size;
    assert_eq!(24 * linear + 8 * full + rest, 7_936_684_544);
}

/// The fixture's own `config.json`, so the tiny trunk cannot drift from it.
#[test]
fn the_tiny_config_is_the_fixtures() {
    let text = std::fs::read_to_string(format!("{}/config.json", fixture::ENCODER)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let text = &json["text_config"];
    let n = |key: &str| text[key].as_u64().unwrap() as usize;
    let rope = &text["rope_parameters"];
    let config = Qwen35Config::tiny();
    assert_eq!(
        config,
        Qwen35Config {
            vocab_size: n("vocab_size"),
            hidden_size: n("hidden_size"),
            intermediate_size: n("intermediate_size"),
            num_hidden_layers: n("num_hidden_layers"),
            full_attention_interval: config.full_attention_interval,
            num_attention_heads: n("num_attention_heads"),
            num_key_value_heads: n("num_key_value_heads"),
            head_dim: n("head_dim"),
            partial_rotary_factor: rope["partial_rotary_factor"].as_f64().unwrap(),
            rope_theta: rope["rope_theta"].as_f64().unwrap(),
            linear_num_key_heads: n("linear_num_key_heads"),
            linear_num_value_heads: n("linear_num_value_heads"),
            linear_key_head_dim: n("linear_key_head_dim"),
            linear_value_head_dim: n("linear_value_head_dim"),
            linear_conv_kernel_dim: n("linear_conv_kernel_dim"),
            rms_norm_eps: text["rms_norm_eps"].as_f64().unwrap(),
        }
    );
    for (i, kind) in text["layer_types"].as_array().unwrap().iter().enumerate() {
        let want = match kind.as_str().unwrap() {
            "linear_attention" => LayerKind::Linear,
            "full_attention" => LayerKind::Full,
            other => panic!("{other}"),
        };
        assert_eq!(config.layer_kind(i), want, "layer {i}");
    }
}

/// `layer_tensors` names what the module tree holds.
#[test]
fn the_tensor_table_counts_the_module_trees_parameters() {
    let config = Qwen35Config::tiny();
    let layers: usize = (0..config.num_hidden_layers)
        .flat_map(|i| config.layer_tensors(config.layer_kind(i)))
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    let rest = (config.vocab_size + 1) * config.hidden_size;
    assert_eq!(resident().num_params(), layers + rest);
}

// ---- Parity ----

#[test]
fn every_stage_of_both_layer_kinds_matches_transformers() {
    let golden = golden();
    let device = cpu_device();
    let trunk = resident();
    let ids = ids("short");
    let stage = |name: &str, got: Vec<f32>| {
        assert_stage(name, &got, &golden[&format!("short.{name}")].1, STAGE_TOL);
    };

    let x = trunk.embed_tokens.forward(row(&ids));
    stage("embed", flatten(x.clone()));
    let tables = SequenceTables::new(ids.len(), &trunk.config, &device);
    stage("rope_cos", flatten(tables.cos.clone()));
    stage("rope_sin", flatten(tables.sin.clone()));

    // Layer 0, linear attention.
    let layer = &trunk.layers[0];
    let normed = layer.input_layernorm.forward(x.clone());
    stage("linear.input_norm", flatten(normed.clone()));
    let mixer = layer.linear_attn.as_ref().unwrap();
    let inputs = mixer.delta_inputs(normed.clone());
    stage("linear.qkv", inputs.qkv.clone());
    stage("linear.beta", inputs.beta.clone());
    stage("linear.log_decay", inputs.log_decay.clone());
    let values = mixer.delta_rule(&inputs);
    stage("linear.delta_rule", values.clone());
    let gate = burn::tensor::activation::silu(mixer.in_proj_z.forward(normed.clone()));
    let scaled = mixer.normalize(values, &device).reshape(gate.dims()) * gate;
    stage("linear.gated_norm", flatten(scaled));
    let mixed = mixer.forward(normed);
    stage("linear.mixer", flatten(mixed.clone()));
    let normed = layer.post_attention_layernorm.forward(x.clone() + mixed);
    stage("linear.post_norm", flatten(normed.clone()));
    stage("linear.mlp", flatten(layer.mlp.forward(normed)));

    // Layer 3, full attention, on upstream's own input.
    let layer = &trunk.layers[3];
    let x = tensor(&golden, "short.layer2", &device);
    let normed = layer.input_layernorm.forward(x);
    stage("full.input_norm", flatten(normed.clone()));
    let mixer = layer.self_attn.as_ref().unwrap();
    stage(
        "full.q_norm",
        flatten(mixer.queries_and_gate(normed.clone()).0),
    );
    stage("full.k_norm", flatten(mixer.keys(normed.clone())));
    stage("full.mixer", flatten(mixer.forward(normed, &tables)));
}

#[test]
fn every_layers_output_matches_transformers_at_7_and_at_150_tokens() {
    let golden = golden();
    let trunk = resident();
    for prefix in ["short", "long"] {
        let ids = ids(prefix);
        assert_eq!(ids.len(), if prefix == "short" { 7 } else { 150 });
        let want = |name: &str| &golden[&format!("{prefix}.{name}")].1;
        let tables = SequenceTables::new(ids.len(), &trunk.config, &cpu_device());
        let mut x = trunk.embed_tokens.forward(row(&ids));
        for (i, layer) in trunk.layers.iter().enumerate() {
            x = layer.forward(x, &tables);
            let name = format!("layer{i}");
            assert_stage(
                &format!("{prefix}.{name}"),
                &flatten(x.clone()),
                want(&name),
                STREAM_TOL,
            );
        }
        let last = trunk.forward(row(&ids));
        assert_eq!(last.dims(), [1, ids.len(), trunk.config.hidden_size]);
        let last = flatten(last);
        assert_stage(
            &format!("{prefix}.last_hidden_state"),
            &last,
            want("last_hidden_state"),
            STREAM_TOL,
        );
        assert!(cosine(&last, want("last_hidden_state")) > 0.999_999);
        // The output is normed: the last layer's own output is not it.
        assert!(max_abs_diff(&flatten(x), want("last_hidden_state")) > 0.1);
    }
}

/// The fixture's recurrence remembers: a token 100 positions back still moves
/// the delta rule's output, so the long golden does test the state.
#[test]
fn the_long_golden_reaches_past_a_chunk() {
    let trunk = resident();
    let mixer = trunk.layers[0].linear_attn.as_ref().unwrap();
    let x = trunk.embed_tokens.forward(row(&ids("long")));
    let inputs = mixer.delta_inputs(trunk.layers[0].input_layernorm.forward(x));
    let whole = mixer.delta_rule(&inputs);
    let (conv, heads) = (inputs.qkv.len() / 150, inputs.beta.len() / 150);
    let from = 50;
    let recent = mixer.delta_rule(&DeltaInputs {
        len: 150 - from,
        qkv: inputs.qkv[from * conv..].to_vec(),
        beta: inputs.beta[from * heads..].to_vec(),
        log_decay: inputs.log_decay[from * heads..].to_vec(),
    });
    let last = whole.len() / 150;
    let gap = max_abs_diff(&whole[149 * last..], &recent[recent.len() - last..]);
    assert!(
        gap > 100.0 * STAGE_TOL,
        "forgetting 50 tokens moves the last by {gap:e}"
    );
}

/// Nothing a token produces depends on what follows it, down to a sequence
/// shorter than the convolution's kernel.
#[test]
fn a_prefix_encodes_like_the_start_of_the_whole() {
    let trunk = resident();
    let ids = ids("long");
    let whole = flatten(trunk.forward(row(&ids)));
    for len in [1, 3, 64, 65] {
        let prefix = flatten(trunk.forward(row(&ids[..len])));
        assert_stage(
            &format!("prefix {len}"),
            &prefix,
            &whole[..prefix.len()],
            STREAM_TOL,
        );
    }
    let again = flatten(trunk.forward(row(&ids)));
    assert_eq!(bits(&whole), bits(&again), "the host threads do not race");
}

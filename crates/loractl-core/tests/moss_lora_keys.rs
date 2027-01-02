//! What ComfyUI does with a MOSS-Image LoRA exported here (#236).
//!
//! The golden is the key map of ComfyUI's own `model_lora_keys_unet` at a pinned
//! commit, over the 42-layer model with a fused `proj.qkv` (the Comfy-Org
//! repack), with separate q/k/v, and as the official custom node loads it.
//! Regenerate with `just moss-lora-keys-reference`.

use burn::module::Param;
use burn::tensor::{Tensor, TensorData};
use loractl_core::adapters::{LoraAdapters, build_adapters};
use loractl_core::config::{LoraConfig, TargetSpec};
use loractl_core::cpu_device;
use loractl_core::export::{ExportFormat, export_adapters, import_adapters};
use loractl_core::moss_dit::MossDitConfig;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// A weight, the first row of the slice, its rows, and the columns.
type Target = (String, usize, usize, usize);

#[derive(Deserialize)]
struct Golden {
    layers: usize,
    suffixes: [String; 3],
    fused: HashMap<String, Target>,
    split: HashMap<String, Target>,
    custom_node: HashMap<String, Target>,
}

impl Golden {
    fn bases(&self) -> [(&str, &HashMap<String, Target>); 3] {
        [
            ("fused", &self.fused),
            ("split", &self.split),
            ("custom node", &self.custom_node),
        ]
    }
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("golden/moss_lora_keys.json")).unwrap()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let name = format!("loractl-moss-keys-{tag}-{}", std::process::id());
        Self(std::env::temp_dir().join(name))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn adapters(config: &MossDitConfig) -> LoraAdapters {
    let lora = LoraConfig {
        rank: 2,
        alpha: 5.0,
        dropout: 0.0,
        targets: vec![TargetSpec {
            pattern: ".*".into(),
            rank: None,
            alpha: None,
        }],
    };
    build_adapters(&config.injectable_sites(), &lora, &cpu_device()).unwrap()
}

/// Every tensor of a full-size export with its shape.
fn exported(format: ExportFormat, path: &Path) -> BTreeMap<String, Vec<usize>> {
    let set = adapters(&MossDitConfig::moss_image());
    assert_eq!(set.deltas.len(), 263);
    export_adapters(&set, format, None, path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let tensors = file.tensors().into_iter();
    tensors.map(|(k, t)| (k, t.shape().to_vec())).collect()
}

/// Every exported tensor is read, on every base, and each delta has the shape
/// of what it is added to.
#[test]
fn comfyui_applies_every_exported_tensor() {
    let g = golden();
    let config = MossDitConfig::moss_image();
    assert_eq!(g.layers, config.layers);
    let dir = TempDir::new("accept");
    let tensors = exported(ExportFormat::MossImage, &dir.0.join("lora.safetensors"));
    assert_eq!(tensors.len(), 263 * 3);
    let [down, up, alpha] = &g.suffixes;

    for (base, map) in g.bases() {
        let mut covered: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
        let mut read = 0;
        for (key, (weight, first, rows, columns)) in map {
            let Some(shape) = tensors.get(&format!("{key}{down}")) else {
                continue;
            };
            assert_eq!(shape, &[2, *columns], "{base}: {key}{down}");
            let shape = &tensors[&format!("{key}{up}")];
            assert_eq!(shape, &[*rows, 2], "{base}: {key}{up}");
            assert!(tensors.contains_key(&format!("{key}{alpha}")), "{key}");
            read += 3;
            covered.entry(weight).or_default().push((*first, *rows));
        }
        assert_eq!(read, tensors.len(), "{base}: some tensors are not read");

        // No two sites patch the same rows.
        for (weight, mut slices) in covered {
            slices.sort_unstable();
            let mut next = 0;
            for (first, rows) in slices {
                assert_eq!(first, next, "{base}: {weight}");
                next = first + rows;
            }
        }
    }
}

/// On the fused base q, k and v patch the first, second and third part of the
/// rows, which is how the loader splits that weight.
#[test]
fn q_k_and_v_patch_their_own_rows_of_the_fused_weight() {
    let g = golden();
    for layer in [0, 41] {
        for (i, part) in ["q", "k", "v"].into_iter().enumerate() {
            let key = format!("diffusion_model.layers.{layer}.proj.{part}");
            let weight = format!("diffusion_model.layers.{layer}.proj.qkv.weight");
            assert_eq!(g.fused[&key], (weight, i * 3072, 3072, 3072));
            let weight = format!("{key}.weight");
            assert_eq!(g.split[&key], (weight, 0, 3072, 3072));
        }
    }
}

/// The names of the other formats are not read, and neither are the two
/// tempting simpler ones.
#[test]
fn other_names_are_not_accepted() {
    let g = golden();
    let dir = TempDir::new("reject");
    let down = &g.suffixes[0];
    for format in [ExportFormat::KohyaSs, ExportFormat::Krea2Diffusers] {
        let tensors = exported(format, &dir.0.join("other.safetensors"));
        let accepted = |map: &HashMap<String, Target>| {
            let sites = tensors.keys().filter_map(|k| k.strip_suffix(down.as_str()));
            sites.filter(|site| map.contains_key(*site)).count()
        };
        match format {
            // Module paths without the prefix: the native model knows them, the
            // custom node does not.
            ExportFormat::Krea2Diffusers => assert_eq!(accepted(&g.custom_node), 0),
            _ => {
                for (base, map) in g.bases() {
                    assert_eq!(accepted(map), 0, "{base}");
                }
            }
        }
    }
    // A LoRA on the fused projection would not load on a separate base.
    let fused_site = "diffusion_model.layers.0.proj.qkv";
    assert!(g.fused.contains_key(fused_site));
    assert!(!g.split.contains_key(fused_site));
}

/// An export is read back exactly, for resuming.
#[test]
fn an_export_is_imported_again() {
    let config = MossDitConfig::tiny();
    let mut set = adapters(&config);
    for (i, delta) in set.deltas.iter_mut().enumerate() {
        for (j, weight) in [&mut delta.lora_a.weight, &mut delta.lora_b.weight]
            .into_iter()
            .enumerate()
        {
            let [rows, columns] = weight.dims();
            let values = (0..rows * columns).map(|v| (v + 100 * i + j) as f32 * 0.01);
            let data = TensorData::new(values.collect::<Vec<_>>(), [rows, columns]);
            *weight = Param::from_tensor(Tensor::from_data(data, &cpu_device()));
        }
    }
    let dir = TempDir::new("import");
    let path = dir.0.join("lora.safetensors");
    export_adapters(&set, ExportFormat::MossImage, None, &path).unwrap();

    let mut back = adapters(&config);
    let count = import_adapters(&mut back, ExportFormat::MossImage, &path).unwrap();
    assert_eq!(count, 29);
    for ((got, want), site) in back.deltas.iter().zip(&set.deltas).zip(&set.targets) {
        for (got, want) in [
            (&got.lora_a.weight, &want.lora_a.weight),
            (&got.lora_b.weight, &want.lora_b.weight),
        ] {
            assert_eq!(got.val().into_data(), want.val().into_data(), "{site}");
        }
    }
}

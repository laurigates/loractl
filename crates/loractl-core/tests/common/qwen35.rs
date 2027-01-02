//! The tiny Qwen3.5 fixture (`just qwen35-reference`), for the tests of the
//! trunk and of the MOSS-Image conditioner.
#![allow(dead_code)] // each test binary uses its own part

use burn::module::Module;
use burn::tensor::{Int, Tensor, TensorData};
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter};
use loractl_core::cpu_device;
use loractl_core::fp8::load_fp8_snapshots;
use loractl_core::qwen35::{Qwen35Config, Qwen35Trunk};
use safetensors::{Dtype, SafeTensors};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The sharded folder, in MOSS-Image-Base's `text_encoder/` layout.
pub const ENCODER: &str = "tests/fixtures/tiny-qwen35/text_encoder";

/// Named f32 tensors with their shapes.
pub type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Every f32 tensor of a safetensors file.
pub fn read_f32(path: &Path) -> Tensors {
    let bytes = std::fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    st.iter()
        .filter(|(_, view)| view.dtype() == Dtype::F32)
        .map(|(name, view)| {
            let values = view.data().as_chunks::<4>().0.iter();
            let values = values.map(|b| f32::from_le_bytes(*b)).collect();
            (name.to_string(), (view.shape().to_vec(), values))
        })
        .collect()
}

/// The fixture's shard files.
pub fn shards() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(ENCODER)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    files.sort();
    assert_eq!(files.len(), 2, "the fixture is sharded");
    files
}

/// The fixture's whole checkpoint.
pub fn checkpoint() -> Tensors {
    shards().iter().flat_map(|file| read_f32(file)).collect()
}

/// The staged activations of `qwen35_tiny_golden.safetensors`.
pub fn golden() -> Tensors {
    read_f32(Path::new("tests/fixtures/qwen35_tiny_golden.safetensors"))
}

/// The resident trunk with the fixture's weights.
pub fn resident() -> Qwen35Trunk {
    let mut snapshots = Vec::new();
    for file in shards() {
        for mut snapshot in load_fp8_snapshots(&file).unwrap() {
            if let Some(name) = snapshot.name.strip_prefix("language_model.") {
                snapshot.name = name.to_string();
                snapshots.push(snapshot);
            }
        }
    }
    let mut trunk = Qwen35Trunk::init(Qwen35Config::tiny(), &cpu_device());
    let result = trunk.apply(snapshots, None, Some(Box::new(PyTorchToBurnAdapter)), true);
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(result.missing.is_empty(), "{:?}", result.missing);
    assert!(result.unused.is_empty(), "{:?}", result.unused);
    trunk.no_grad()
}

/// One row of token ids as `[1, len]`.
pub fn row(ids: &[i64]) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &cpu_device())
}

pub fn flatten<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A directory of this process, removed on drop.
pub struct TempDir(pub PathBuf);

static SEQ: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    pub fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "loractl-qwen35-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

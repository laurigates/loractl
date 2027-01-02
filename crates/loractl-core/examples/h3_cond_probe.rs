//! The MiniMax H3 conditioner on its real weights (#204): does the streamed
//! 32B encode run on a host that cannot hold the model, and how long does it
//! take?
//!
//! It opens `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` through
//! [`StreamedTrunk::open`], the loader a training run would use, encodes a few
//! fixed captions in f32 on the CPU, and prints the time and memory of each.
//! ADR-0015 chose this encode over a projected 4B one; its peak memory and
//! throughput on the real file were not measured.
//!
//! Each caption is its own pass through all 50 layers, so its time is its own.
//! The empty caption is one token, so its time is close to the cost of loading
//! the layers, and what a longer caption takes above it is that caption's
//! forward. A dataset encode makes one pass for all captions together: it loads
//! the layers once and adds every caption's forward. The first pass may also read
//! the file from disk where later ones find it in the page cache.
//!
//! ## What it does not show
//!
//! - **That the conditioning is right.** Nothing is compared with a reference on
//!   the real weights; that needs a ComfyUI run on the same file.
//!   `tests/h3_cond_parity.rs` has the parity on tiny weights.
//! - **The GPU.** The conditioner runs on the CPU, where the encode phase does.
//!
//! ## Output
//!
//! - `H3_COND_LOAD`: the tensors of the file by what the encode does with them,
//!   from the header. `read` is the embedding and the tapped layers, `sidecars`
//!   their quantization scales and markers, `convrot_layers` the int8 ConvRot
//!   weights among `read`, `unused` the vision tower, later layers, final norm
//!   and head. `unexpected` tensors are none of these: a bias in a tapped layer,
//!   for example, which the encode would ignore.
//! - A progress line every ten layers.
//! - `H3_COND_CASE`, one per caption: its tokens, the shape of the tapped hidden
//!   state, whether every value is finite, its statistics, `wall_ms`, and the peak
//!   memory during the pass.
//! - `H3_COND_PROBE_SUMMARY`: layers run and ConvRot weights dequantized over all
//!   passes, seconds per layer, the totals and `status`. It is `INVALID`, with a
//!   non-zero exit, when the tokenizer or the file did not load, a tensor was
//!   unexpected, a pass ran another number of layers than the tap, or an output
//!   had the wrong shape, a non-finite value or only one value. A `problem:` line
//!   names each cause. A log without a summary line is a run that crashed or was
//!   killed.
//!
//! `peak_anon_mib` is the memory the process allocated, and the figure that has
//! to fit in RAM. `peak_rss_mib` adds the pages of the mapped file it touched,
//! which the kernel can take back, and may approach the size of the file.
//!
//! ## Usage
//!
//! ```text
//! just h3-cond-probe <text_encoder.safetensors> [--caption TEXT]...
//!     [--tokenizer tokenizer.json]
//! ```
//!
//! `--caption` is repeatable and replaces the fixed captions. Without
//! `--tokenizer` the pinned 7 MB tokenizer is taken from `$HF_HOME/loractl/`, or
//! fetched into it; either way its checksum is verified.

use anyhow::{Context, Result, bail, ensure};
use loractl_core::cpu_device;
use loractl_core::h3_cond::{H3Conditioner, H3TokenIds, H3Tokenizer, StreamedTrunk};
use loractl_core::hf::{fetch_h3_tokenizer, verify_h3_tokenizer};
use loractl_core::qwen3vl::{Qwen3VlConfig, Qwen3VlEncoder};
use regex::Regex;
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::time::Instant;

#[path = "common/h3_probe.rs"]
mod h3_probe;
use h3_probe::{Memory, MemoryWatch, Stats, dims, sample, tensor_dtypes};

/// Text to video prompts as H3 takes them: a long description, spoken dialogue
/// in `<d>` tags, and the empty caption.
const CAPTIONS: [&str; 3] = [
    "A red fox crosses a snow-covered meadow at dawn. The camera follows from the side at walking \
     pace while mist drifts between the birches behind it. The fox stops, lifts its head, and its \
     breath hangs in the cold air. Low golden light catches the fur along its back, and loose \
     snow falls from a branch in the foreground. Shallow depth of field, muted blues and warm \
     highlights, quiet ambient wind, no music.",
    "A woman in a yellow raincoat leans over the counter of a small bakery and says: \
     <d>Is the rye bread still warm?</d> The baker smiles and nods.",
    "",
];

#[derive(Debug, PartialEq)]
struct Args {
    text_encoder: PathBuf,
    captions: Vec<String>,
    /// `None` takes the pinned copy.
    tokenizer: Option<PathBuf>,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut text_encoder = None;
    let mut captions = Vec::new();
    let mut tokenizer = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--caption" => captions.push(value()?),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
            flag if flag.starts_with("--") => {
                bail!("unknown flag {flag} (expected --caption, --tokenizer)")
            }
            _ if text_encoder.is_some() => {
                bail!("one text encoder per run, got a second one: {arg:?}")
            }
            _ => text_encoder = Some(PathBuf::from(arg)),
        }
    }
    if captions.is_empty() {
        captions = CAPTIONS.map(String::from).to_vec();
    }
    Ok(Args {
        text_encoder: text_encoder.context("arg 1: the text encoder's .safetensors file")?,
        captions,
        tokenizer,
    })
}

/// The tokenizer file of a real run, verified.
fn pinned_tokenizer(given: Option<PathBuf>) -> Result<PathBuf> {
    match given {
        Some(path) => verify_h3_tokenizer(&path).map(|()| path),
        None => fetch_h3_tokenizer(),
    }
}

/// The tensors of a file by what [`StreamedTrunk`] does with them.
#[derive(Debug, Default, PartialEq)]
struct Census {
    read: usize,
    convrot_layers: usize,
    sidecars: usize,
    unused: usize,
    unexpected: Vec<String>,
}

impl Census {
    fn of(dtypes: &BTreeMap<String, String>, config: &Qwen3VlConfig) -> Self {
        let renames = Qwen3VlEncoder::key_remap()
            .map(|(pattern, to)| (Regex::new(pattern).expect("a valid rename"), to));
        let weights: Vec<&str> = config
            .layer_tensors()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let mut census = Self::default();
        for (file_name, dtype) in dtypes {
            let name = renames.iter().fold(file_name.clone(), |name, (from, to)| {
                from.replace(&name, *to).into_owned()
            });
            let in_layer = name
                .strip_prefix("language_model.layers.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(index, rest)| Some((index.parse::<usize>().ok()?, rest)));
            match in_layer {
                Some((index, _)) if index >= config.num_layers() => census.unused += 1,
                Some((_, tensor)) if weights.contains(&tensor) => {
                    census.read += 1;
                    // The loader refuses an int8 weight that is not ConvRot.
                    census.convrot_layers += usize::from(dtype == "I8");
                }
                Some((_, tensor)) if is_sidecar(tensor, &weights) => census.sidecars += 1,
                None if name == "language_model.embed_tokens.weight" => census.read += 1,
                None if name.starts_with("visual.")
                    || name == "language_model.norm.weight"
                    || name == "lm_head.weight" =>
                {
                    census.unused += 1;
                }
                _ => census.unexpected.push(file_name.clone()),
            }
        }
        census
    }
}

/// Whether `tensor` describes how one of `weights` is quantized.
fn is_sidecar(tensor: &str, weights: &[&str]) -> bool {
    weights.iter().any(|weight| {
        let site = weight.trim_end_matches("weight");
        tensor
            .strip_prefix(site)
            .is_some_and(|kind| matches!(kind, "weight_scale" | "comfy_quant" | "input_scale"))
    })
}

/// One caption.
struct CaseLine {
    case: usize,
    tokens: usize,
    shape: [usize; 3],
    stats: Stats,
    layers: usize,
    wall_ms: f64,
    memory: Memory,
}

impl fmt::Display for CaseLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "H3_COND_CASE caption={} tokens={} output={} finite={} mean={:.6} std={:.6} \
             abs_max={:.6} layers={} wall_ms={:.1} {}",
            self.case,
            self.tokens,
            dims(&self.shape),
            self.stats.finite,
            self.stats.mean,
            self.stats.std,
            self.stats.abs_max,
            self.layers,
            self.wall_ms,
            self.memory,
        )
    }
}

/// The whole run.
#[derive(Default)]
struct Report {
    captions: usize,
    captions_done: usize,
    layers: usize,
    convrot_dequantized: usize,
    encode_s: f64,
    memory: Memory,
    problems: Vec<String>,
}

impl Report {
    fn is_valid(&self) -> bool {
        self.problems.is_empty() && self.captions_done == self.captions
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s_per_layer = match self.layers {
            0 => "unavailable".to_string(),
            layers => format!("{:.3}", self.encode_s / layers as f64),
        };
        write!(
            f,
            "H3_COND_PROBE_SUMMARY captions={}/{} layers_read={} convrot_dequantized={} \
             encode_s={:.1} s_per_layer={s_per_layer} {} problems={} status={}",
            self.captions_done,
            self.captions,
            self.layers,
            self.convrot_dequantized,
            self.encode_s,
            self.memory,
            self.problems.len(),
            if self.is_valid() { "ok" } else { "INVALID" },
        )
    }
}

/// The model a run expects its file to be.
struct Model {
    config: Qwen3VlConfig,
    ids: H3TokenIds,
}

/// Run the probe, sending every line but the summary to `emit`. `tokenizer` gives
/// the tokenizer file. A failure ends the run and is one of the report's
/// problems.
fn run(
    args: &Args,
    model: &Model,
    tokenizer: impl FnOnce() -> Result<PathBuf>,
    emit: &mut dyn FnMut(String),
) -> Report {
    let watch = MemoryWatch::start(false);
    let mut report = Report {
        captions: args.captions.len(),
        ..Report::default()
    };
    if let Err(error) = measure(args, model, tokenizer, &watch, &mut report, emit) {
        report.problems.push(format!("{error:#}"));
    }
    for problem in &report.problems {
        emit(format!("problem: {problem}"));
    }
    report.memory = watch.overall();
    report
}

fn measure(
    args: &Args,
    model: &Model,
    tokenizer: impl FnOnce() -> Result<PathBuf>,
    watch: &MemoryWatch,
    report: &mut Report,
    emit: &mut dyn FnMut(String),
) -> Result<()> {
    // First: a tokenizer that cannot be had should not cost an encode.
    let tokenizer = H3Tokenizer::from_file(&tokenizer()?, model.ids)?;
    let config = &model.config;
    let tap = config.num_layers();
    let census = Census::of(&tensor_dtypes(&args.text_encoder)?, config);
    let trunk = StreamedTrunk::open(&args.text_encoder, config.clone())?;
    emit(format!(
        "H3_COND_LOAD tap={tap} read={} convrot_layers={} sidecars={} unused={} unexpected={}",
        census.read,
        census.convrot_layers,
        census.sidecars,
        census.unused,
        census.unexpected.len(),
    ));
    if !census.unexpected.is_empty() {
        report.problems.push(format!(
            "{} tensor(s) belong to no known part of this text encoder: {}",
            census.unexpected.len(),
            sample(&census.unexpected)
        ));
    }

    let conditioner = H3Conditioner::new(trunk, tokenizer);
    for (case, caption) in args.captions.iter().enumerate() {
        let tokens = conditioner.tokenizer().encode(caption)?.len();
        watch.lap();
        let mut layers = 0;
        let started = Instant::now();
        let mut states =
            conditioner.encode_captions(&[caption], &cpu_device(), &mut |done, total| {
                layers += 1;
                if done % 10 == 0 {
                    let elapsed = started.elapsed().as_secs_f64();
                    emit(format!(
                        "  caption {case}: layer {done}/{total}, {elapsed:.1} s"
                    ));
                }
                Ok(())
            })?;
        let state = states.pop().context("one caption gives one state")?;
        let shape = state.dims();
        let values = state
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("reading the state of caption {case}: {e:?}"))?;
        let elapsed = started.elapsed().as_secs_f64();

        let line = CaseLine {
            case,
            tokens,
            shape,
            stats: Stats::of(&values),
            layers,
            wall_ms: elapsed * 1e3,
            memory: watch.lap(),
        };
        emit(line.to_string());
        let expected = [1, tokens, config.hidden_size];
        if let Some(problem) = line.stats.problem(&shape, &expected) {
            report.problems.push(format!("caption {case}: {problem}"));
        }
        if layers != tap {
            report
                .problems
                .push(format!("caption {case} ran {layers} layers, not {tap}"));
        }
        report.layers += layers;
        report.encode_s += elapsed;
        report.convrot_dequantized += census.convrot_layers;
        report.captions_done += 1;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = parse_args(std::env::args().skip(1))?;
    println!(
        "{}, {} CPU threads",
        args.text_encoder.display(),
        std::thread::available_parallelism().map_or(0, |n| n.get())
    );
    for (case, caption) in args.captions.iter().enumerate() {
        println!("caption {case}: {caption:?}");
    }
    let model = Model {
        config: Qwen3VlConfig::h3_32b(),
        ids: H3TokenIds::QWEN3VL_32B,
    };
    let tokenizer = || pinned_tokenizer(args.tokenizer.clone());
    let report = run(&args, &model, tokenizer, &mut |line| println!("{line}"));
    println!("{report}");
    ensure!(report.is_valid(), "the run is not a measurement, see above");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};
    use std::path::Path;

    const ENCODER: &str = "tiny-h3-cond/text_encoder/model.safetensors";
    /// Four int8 ConvRot layers and a vision tower, in ComfyUI's layout.
    const CONVROT: &str = "tiny-convrot/text_encoder.safetensors";
    const TOKENIZER: &str = "tiny-h3-cond/tokenizer/tokenizer.json";

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn args(line: &[&str]) -> Result<Args> {
        parse_args(line.iter().map(|arg| arg.to_string()))
    }

    /// The model of [`ENCODER`] and [`TOKENIZER`].
    fn tiny() -> Model {
        let golden = std::fs::read_to_string(fixture("h3_cond_tiny_golden.json")).unwrap();
        let golden: serde_json::Value = serde_json::from_str(&golden).unwrap();
        let id = |key: &str| golden[key].as_u64().unwrap() as u32;
        Model {
            config: Qwen3VlConfig::tiny_h3(),
            ids: H3TokenIds {
                endoftext: id("endoftext_id"),
                first_added: id("first_added_id"),
            },
        }
    }

    fn probe(encoder: &Path, captions: &[&str], model: &Model) -> (Vec<String>, Report) {
        let args = Args {
            text_encoder: encoder.to_path_buf(),
            captions: captions.iter().map(|c| c.to_string()).collect(),
            tokenizer: None,
        };
        let mut lines = Vec::new();
        let report = run(&args, model, || Ok(fixture(TOKENIZER)), &mut |line| {
            lines.push(line)
        });
        (lines, report)
    }

    /// `key=value` of a line.
    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("no {key}= in {line}"))
    }

    struct TempFile(PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// [`ENCODER`] with `data` passed through `edit`, which may drop a tensor, and
    /// a tensor of one zero added for each of `extra`.
    fn edited(
        name: &str,
        extra: &[&str],
        edit: impl Fn(&str, &[u8]) -> Option<Vec<u8>>,
    ) -> TempFile {
        let bytes = std::fs::read(fixture(ENCODER)).unwrap();
        let source = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut tensors: Vec<_> = source
            .iter()
            .filter_map(|(name, view)| {
                let data = edit(name, view.data())?;
                Some((name.to_string(), view.dtype(), view.shape().to_vec(), data))
            })
            .collect();
        for name in extra {
            tensors.push((name.to_string(), Dtype::F32, vec![1], vec![0; 4]));
        }
        let views = tensors.iter().map(|(name, dtype, shape, data)| {
            let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
            (name.as_str(), view)
        });
        let file = format!("loractl-h3-cond-probe-{}-{name}", std::process::id());
        let path = std::env::temp_dir().join(file);
        safetensors::serialize_to_file(views, None, &path).unwrap();
        TempFile(path)
    }

    #[test]
    fn arguments() {
        let defaults = Args {
            text_encoder: "te.safetensors".into(),
            captions: CAPTIONS.map(String::from).to_vec(),
            tokenizer: None,
        };
        assert_eq!(args(&["te.safetensors"]).unwrap(), defaults);
        let all = Args {
            text_encoder: "te.safetensors".into(),
            captions: vec!["a fox".into(), String::new()],
            tokenizer: Some("t.json".into()),
        };
        let line = [
            "--caption",
            "a fox",
            "te.safetensors",
            "--caption",
            "",
            "--tokenizer",
            "t.json",
        ];
        assert_eq!(args(&line).unwrap(), all);
        for bad in [
            &[][..],
            &["a", "b"],
            &["a", "--caption"],
            &["a", "--tokenizer"],
            &["a", "--backend", "cuda"],
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn the_fixed_captions_cover_dialogue_and_the_empty_one() {
        assert!(
            CAPTIONS
                .iter()
                .any(|c| c.contains("<d>") && c.contains("</d>"))
        );
        assert!(CAPTIONS.contains(&""));
    }

    #[test]
    fn the_probe_runs_end_to_end_on_the_tiny_encoder() {
        let (lines, report) = probe(&fixture(ENCODER), &CAPTIONS, &tiny());
        assert!(report.is_valid(), "{report}\n{lines:#?}");
        assert_eq!(lines.len(), 1 + CAPTIONS.len(), "{lines:#?}");

        // The embedding and 3 layers of 11 tensors, none of them quantized.
        let load = &lines[0];
        assert!(load.starts_with("H3_COND_LOAD tap=3 read=34 "), "{load}");
        assert_eq!(field(load, "convrot_layers"), "0");
        assert_eq!(field(load, "sidecars"), "0");
        assert_ne!(field(load, "unused"), "0");
        assert_eq!(field(load, "unexpected"), "0");

        for (case, line) in lines[1..].iter().enumerate() {
            assert!(
                line.starts_with(&format!("H3_COND_CASE caption={case} ")),
                "{line}"
            );
            let tokens = field(line, "tokens");
            assert_eq!(field(line, "output"), format!("1x{tokens}x32"));
            assert_eq!(field(line, "finite"), "true");
            assert_eq!(field(line, "layers"), "3");
            assert!(field(line, "wall_ms").parse::<f64>().unwrap() > 0.0);
            assert!(field(line, "abs_max").parse::<f64>().unwrap() > 0.0);
            assert_ne!(field(line, "peak_rss_mib"), "unavailable");
        }
        assert_eq!(field(&lines[3], "tokens"), "1", "the empty caption");

        let summary = report.to_string();
        assert!(
            summary.starts_with("H3_COND_PROBE_SUMMARY captions=3/3 layers_read=9 "),
            "{summary}"
        );
        assert_eq!(field(&summary, "convrot_dequantized"), "0");
        assert!(summary.ends_with("problems=0 status=ok"), "{summary}");
    }

    /// The host's file format: int8 ConvRot projections with their sidecars.
    /// This fixture's vocabulary is smaller than the tokenizer's, so the caption
    /// is one whose ids fit.
    #[test]
    fn the_probe_runs_end_to_end_on_a_convrot_encoder() {
        let model = Model {
            config: Qwen3VlConfig {
                vocab_size: 93,
                ..Qwen3VlConfig::tiny_h3()
            },
            ..tiny()
        };
        let (lines, report) = probe(&fixture(CONVROT), &["a"], &model);
        assert!(report.is_valid(), "{report}\n{lines:#?}");
        let load = &lines[0];
        assert_eq!(field(load, "read"), "34");
        // Seven projections in each of the three tapped layers, each with a
        // scale and a marker.
        assert_eq!(field(load, "convrot_layers"), "21");
        assert_eq!(field(load, "sidecars"), "42");
        assert_eq!(field(load, "unexpected"), "0");
        let summary = report.to_string();
        assert_eq!(field(&summary, "convrot_dequantized"), "21");
    }

    #[test]
    fn the_census_of_the_real_layout() {
        let config = Qwen3VlConfig::h3_32b();
        let mut dtypes = BTreeMap::new();
        let mut add = |name: String, dtype: &str| dtypes.insert(name, dtype.to_string());
        add("model.embed_tokens.weight".into(), "BF16");
        add("visual.merger.norm.weight".into(), "BF16");
        for layer in 0..51 {
            for (tensor, _) in config.layer_tensors() {
                let name = format!("model.layers.{layer}.{tensor}");
                if let Some(site) = name.strip_suffix("_proj.weight") {
                    add(format!("{site}_proj.weight_scale"), "F32");
                    add(format!("{site}_proj.comfy_quant"), "U8");
                    add(name, "I8");
                } else {
                    add(name, "BF16");
                }
            }
        }
        let mut expected = Census {
            read: 1 + 50 * 11,
            convrot_layers: 350,
            sidecars: 700,
            // The vision tensor and layer 50.
            unused: 1 + 11 + 14,
            unexpected: vec![],
        };
        assert_eq!(Census::of(&dtypes, &config), expected);

        for stray in [
            "model.layers.3.self_attn.q_proj.bias",
            "model.layers.3.self_attn.rotary.comfy_quant",
            "projector.weight",
        ] {
            dtypes.insert(stray.to_string(), "BF16".to_string());
            expected.unexpected.push(stray.to_string());
        }
        assert_eq!(Census::of(&dtypes, &config), expected);
    }

    /// Every way a run is not a measurement ends in `status=INVALID` and says
    /// why.
    #[test]
    fn invalid_runs() {
        const NORM: &str = "model.language_model.layers.2.input_layernorm.weight";
        let nan = edited("nan", &[], |name, data| {
            let mut data = data.to_vec();
            if name == NORM {
                data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            Some(data)
        });
        let pruned = edited("pruned", &[], |name, data| {
            (name != NORM).then(|| data.to_vec())
        });
        let dead = edited("dead", &[], |_, data| Some(vec![0; data.len()]));
        let bias = "model.language_model.layers.0.self_attn.q_proj.bias";
        let stranger = edited("stranger", &[bias], |_, data| Some(data.to_vec()));
        let missing = PathBuf::from("/nonexistent/te.safetensors");
        for (encoder, captions, needle) in [
            (&nan.0, "1/1", "non-finite"),
            (&dead.0, "1/1", "every output value is 0"),
            (&stranger.0, "1/1", bias),
            (&pruned.0, "0/1", "layers.2.input_layernorm.weight"),
            (&missing, "0/1", "/nonexistent"),
        ] {
            let (lines, report) = probe(encoder, &["a fox"], &tiny());
            assert!(!report.is_valid(), "{needle}: {lines:#?}");
            let problem = lines.last().unwrap();
            assert!(
                problem.starts_with("problem: ") && problem.contains(needle),
                "{needle}: {lines:#?}"
            );
            let summary = report.to_string();
            assert_eq!(field(&summary, "captions"), captions, "{summary}");
            assert!(summary.ends_with("problems=1 status=INVALID"), "{summary}");
        }
    }

    /// A real run accepts only the pinned tokenizer, and nothing is encoded
    /// without one.
    #[test]
    fn another_tokenizer_ends_the_run_before_the_encode() {
        let encoder = fixture(ENCODER);
        let other = fixture(TOKENIZER);
        let args = args(&[encoder.to_str().unwrap()]).unwrap();
        let mut lines = Vec::new();
        let report = run(&args, &tiny(), || pinned_tokenizer(Some(other)), &mut |l| {
            lines.push(l)
        });
        assert!(!report.is_valid());
        assert_eq!(lines.len(), 1, "{lines:#?}");
        assert!(lines[0].contains("not the pinned tokenizer"), "{lines:#?}");
    }
}

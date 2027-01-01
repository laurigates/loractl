# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch==2.*",
#     "diffusers @ git+https://github.com/huggingface/diffusers@f53d552036a0d1bd5570782a39cd40cfabf112bc",
#     "safetensors",
#     "numpy",
# ]
# ///
"""MiniMax H3 video VAE encode reference for loractl (issue #204, stage 3).

The authoritative architecture source is diffusers' `AutoencoderKLMiniMaxH3`
(`autoencoder_kl_minimax_h3.py`, Apache-2.0, copyright The MiniMax and
HuggingFace Teams) at the commit pinned in the dependency block above. The class
is not in a released wheel, so the dependency is the git commit itself.

What this script does:

1. Builds a REAL `AutoencoderKLMiniMaxH3` at a tiny fixed config with seeded
   random weights, rounded through float16 so the committed float16 file holds
   them exactly.
2. Re-keys the whole state dict into the ORIGINAL MiniMax namespace, the one
   the single-file checkpoint loractl reads uses (`encoder.down.N.block.N.*`,
   `nin_shortcut`, `downsample.conv`, fused `decoder...attn.to_qkv`, ...), and
   proves the re-keying by converting it back with the pinned upstream converter
   (`scripts/convert_minimax_h3_to_diffusers.py`, fetched at the same commit and
   checked against a SHA-256) and comparing every tensor with the model's.
3. Saves that file in float16 with the `latents_mean` / `latents_std` tensors
   the real file carries. The decoder and `post_quant_conv` are in it on
   purpose: loractl ports the encoder only, and its loader has to ignore them.
4. Encodes five seeded inputs through the real class and dumps staged
   activations captured by forward hooks, once per encoder pass (a pass is one
   clip, or one tile of a clip).

Inputs are `uint8` pixels from a SplitMix64 counter, so the Rust test rebuilds
them from `(seed, shape)` instead of reading them from the golden. Stages larger
than `STAGE_CAP` values are stored as a strided sample plus the sum of absolute
values over the whole tensor; final moments are stored in full.

Emitted (to --out):
  tiny-h3-vae/minimax_h3_video_vae_fp16.safetensors
  h3_vae_tiny_golden.json

Needs network once: uv fetches diffusers at the pinned commit, and the script
fetches the converter. The Rust tests run offline on the committed outputs.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
import urllib.request

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from safetensors.torch import load_file, save_file

DIFFUSERS_COMMIT = "f53d552036a0d1bd5570782a39cd40cfabf112bc"
CONVERTER_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/"
    f"{DIFFUSERS_COMMIT}/scripts/convert_minimax_h3_to_diffusers.py"
)
CONVERTER_SHA256 = "86f61f62934d1eccf2a76ec57b6d072e2c23767c6e49d96aa1cf24d40422b42c"

# Fixed tiny architecture. Duplicated in `H3VaeConfig::tiny()`; the parity test
# compares the two field by field.
#
# - Six levels with the released stride pattern, so the `(1, 2, 2)` and
#   `(2, 2, 2)` downsamplers and the two levels without one are all built.
# - Every level has its own width, and `2 * latent_channels` (10) equals none of
#   them, so a width read from the wrong level or field changes a shape.
# - `clip_length` and `token_drop` are the released values: `17n + 5` frames
#   give `5n + 2` latent frames.
# - The latent statistics are exact in float16, as the file stores them.
TINY = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=5,
    block_out_channels=(4, 6, 8, 12, 14, 16),
    layers_per_block=2,
    spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
    temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
    norm_num_groups=2,
    norm_eps=1e-6,
    spatial_padding_mode="reflect",
    decoder_num_layers=2,
    decoder_num_attention_heads=2,
    decoder_attention_head_dim=8,
    decoder_num_register_tokens=2,
    decoder_ffn_mult=2,
    decoder_rope_theta=100.0,
    decoder_rope_dim_ratio=0.75,
    decoder_norm_eps=1e-5,
    clip_length=17,
    token_drop=3,
    latents_mean=(0.125, -0.25, 0.375, -0.5, 0.0625),
    latents_std=(1.5, 0.75, 1.25, 2.0, 0.875),
)

# name, input seed, frames, height, width, tiling (None = the class default,
# 256 px tiles, which is a single tile at these sizes).
CASES = [
    ("still", 1, 1, 32, 32, None),
    ("short", 2, 5, 32, 32, None),
    ("off_grid", 3, 20, 32, 32, None),
    ("exact", 4, 22, 32, 32, None),
    # 2 x 3 tiles of 64 px. Height overlap 32 px (2 latents); width overlaps
    # widen to 48 and 32 px (3 and 2 latents), which add up to more than the
    # 4-latent tile, so the middle column is blended on both sides.
    ("tiled", 5, 1, 96, 112, (64, 64, 32, 32)),
]

# Frame counts whose latent length is read off a real encode.
FRAME_COUNTS = [1, 2, 3, 5, 6, 16, 17, 18, 20, 22, 23, 34, 35, 39, 40]
# Frame sizes whose tile layout is read off the class at its default geometry.
TILE_LENGTHS = [256, 272, 320, 384, 448, 464, 512, 576, 640, 704, 768, 832, 1024, 1280, 1344]

STAGE_CAP = 128
MASK64 = (1 << 64) - 1


def splitmix_u8(seed: int, count: int) -> np.ndarray:
    """`count` bytes: the top byte of SplitMix64's output for counters 0..count."""
    with np.errstate(over="ignore"):
        z = np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = z + np.uint64((seed * 0xD1B54A32D192ED03) & MASK64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(56)).astype(np.uint8)


def pixels_u8(seed: int, frames: int, height: int, width: int) -> torch.Tensor:
    """`[1, 3, frames, height, width]` uint8, row-major from the byte stream."""
    flat = splitmix_u8(seed, 3 * frames * height * width)
    return torch.from_numpy(flat.reshape(1, 3, frames, height, width).copy())


def short_floats(values: torch.Tensor) -> list:
    """Floats whose JSON text is the shortest decimal that reads back as the same f32."""
    return [float(str(v)) for v in values.detach().to(torch.float32).flatten().numpy()]


def stage(tensor: torch.Tensor, cap: int | None = STAGE_CAP) -> dict:
    flat = tensor.detach().to(torch.float32).flatten()
    count = flat.numel()
    stride = 1
    if cap is not None and count > cap:
        stride = -(-count // cap)
        # Coprime with the element count, so the sample walks every residue of
        # every axis instead of one lattice of them.
        while math.gcd(stride, count) != 1:
            stride += 1
    return {
        "shape": list(tensor.shape),
        "stride": stride,
        "values": short_floats(flat[::stride]),
        "abs_sum": float(flat.double().abs().sum()),
    }


def function_source(path: str, name: str) -> str:
    source = open(path).read()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise KeyError(f"{name} not found in {path}")


def property_literal(path: str, class_name: str, name: str):
    """The literal a `return <literal>` property of `class_name` returns."""
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    returns = [n for n in ast.walk(item) if isinstance(n, ast.Return)]
                    assert len(returns) == 1, f"{class_name}.{name} has {len(returns)} returns"
                    return ast.literal_eval(returns[0].value)
    raise KeyError(f"{class_name}.{name} not found in {path}")


def pipeline_functions() -> dict:
    """The pipeline's own pure helpers, lifted from the installed diffusers source.

    Importing `diffusers.modular_pipelines.minimax_h3` needs transformers with
    the Qwen3-VL classes, which the video VAE does not. These four are pure
    functions of their arguments, so they are extracted and executed as written.
    """
    root = os.path.dirname(importlib.util.find_spec("diffusers").origin)
    package = os.path.join(root, "modular_pipelines", "minimax_h3")
    namespace = {"torch": torch}
    exec(function_source(os.path.join(package, "encoders.py"), "encode_vae_condition"), namespace)
    for name in ("align_num_frames", "video_latent_num_frames"):
        exec(function_source(os.path.join(package, "modular_pipeline.py"), name), namespace)
    for name in ("pixel_mean", "pixel_std"):
        namespace[name] = property_literal(
            os.path.join(package, "modular_pipeline.py"), "MiniMaxH3ModularPipeline", name
        )
    return namespace


def load_converter(directory: str):
    """The upstream original -> diffusers converter, at the pinned commit."""
    with urllib.request.urlopen(CONVERTER_URL) as response:
        source = response.read()
    digest = hashlib.sha256(source).hexdigest()
    if digest != CONVERTER_SHA256:
        raise RuntimeError(f"converter at {CONVERTER_URL} hashes to {digest}, expected {CONVERTER_SHA256}")
    path = os.path.join(directory, "convert_minimax_h3_to_diffusers.py")
    with open(path, "wb") as f:
        f.write(source)
    spec = importlib.util.spec_from_file_location("convert_minimax_h3_to_diffusers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_layout(vae: AutoencoderKLMiniMaxH3, converter) -> dict:
    """The model's state dict under the original MiniMax key names.

    The converter's own key plan gives, for each original key, the diffusers
    key(s) it becomes; this inverts it. Only two decoder tensors change besides
    their name: the fused QKV is interleaved per head, and the gated FFN's first
    projection stores its halves in the other order.
    """
    config = {key: list(value) if isinstance(value, tuple) else value for key, value in TINY.items()}
    state = vae.state_dict()
    heads = config["decoder_num_attention_heads"]
    head_dim = config["decoder_attention_head_dim"]

    original = {}
    for source_key, targets in converter.get_video_vae_key_plan(config).items():
        if not targets:
            # `decoder.mask_token`: in the released file, dropped by the converter.
            original[source_key] = torch.zeros(1, 1, heads * head_dim)
        elif len(targets) == 3:
            query, key, value = (state[target] for target in targets)
            per_head = [part.reshape(heads, head_dim, *part.shape[1:]) for part in (query, key, value)]
            original[source_key] = torch.cat(per_head, dim=1).reshape(3 * heads * head_dim, *query.shape[1:])
        elif ".ff.w1." in source_key:
            up, gate = state[targets[0]].chunk(2, dim=0)
            original[source_key] = torch.cat([gate, up], dim=0)
        else:
            original[source_key] = state[targets[0]]

    # The proof: the pinned converter turns this back into exactly the model.
    converted = {}
    for source_key, tensor in original.items():
        for target_key, target in converter.convert_video_vae_key(source_key, tensor, config):
            assert target_key not in converted, target_key
            converted[target_key] = target
    assert set(converted) == set(state), sorted(set(converted) ^ set(state))
    for key, tensor in state.items():
        assert torch.equal(converted[key], tensor), key
    return original


def build_model() -> AutoencoderKLMiniMaxH3:
    vae = AutoencoderKLMiniMaxH3(**TINY).eval()
    with torch.no_grad():
        # GroupNorm starts at weight 1, bias 0, which would hide a port that
        # drops or swaps the affine terms.
        for name, parameter in vae.encoder.named_parameters():
            if ".norm" in f".{name}" and name.endswith("weight"):
                parameter.uniform_(0.5, 1.5)
            elif ".norm" in f".{name}" and name.endswith("bias"):
                parameter.uniform_(-0.2, 0.2)
        for parameter in vae.parameters():
            parameter.copy_(parameter.to(torch.float16).to(torch.float32))
    return vae


def encode_case(vae, pixels: torch.Tensor, pipeline: dict, tiling) -> dict:
    """Encode one input with stage hooks; one entry of `passes` per encoder call."""
    if tiling is None:
        vae.enable_tiling(256, 256, 64, 64)
    else:
        vae.enable_tiling(*tiling)

    mean = torch.tensor(pipeline["pixel_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipeline["pixel_std"]).view(1, -1, 1, 1, 1)
    # The pipeline's expression, term for term (`encode_vae_condition`).
    normalized = (pixels.to(torch.float32).div(255.0) - mean) / std

    passes: list[dict] = []

    def on_conv_in(_module, _inputs, output):
        passes.append({"conv_in": stage(output), "down": []})

    def on_down(_module, _inputs, output):
        passes[-1]["down"].append(stage(output))

    def on(name):
        def hook(_module, _inputs, output):
            passes[-1][name] = stage(output)

        return hook

    handles = [vae.encoder.conv_in.register_forward_hook(on_conv_in)]
    handles += [block.register_forward_hook(on_down) for block in vae.encoder.down_blocks]
    handles += [
        vae.encoder.norm_out.register_forward_hook(on("norm_out")),
        vae.encoder.conv_out.register_forward_hook(on("conv_out")),
        vae.quant_conv.register_forward_hook(on("moments")),
    ]
    try:
        with torch.no_grad():
            posterior = vae.encode(normalized).latent_dist
    finally:
        for handle in handles:
            handle.remove()

    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    moments = posterior.parameters
    mode = posterior.mode()
    assert torch.equal(mode, moments[:, : mode.shape[1]])

    # What the released pipeline does with the same pixels: sample under seed
    # 42, round through float16, normalize. Its input to the VAE must be the
    # tensor encoded above, and its output must follow from its own sample.
    seen = {}
    encode = vae.encode

    def spy(x, return_dict=True):
        seen["input"] = x
        seen["posterior"] = encode(x, return_dict=False)[0]
        return (seen["posterior"],)

    vae.encode = spy
    try:
        with torch.no_grad():
            pipeline_latents = pipeline["encode_vae_condition"](
                vae, pixels, pipeline["pixel_mean"], pipeline["pixel_std"]
            )
    finally:
        del vae.encode
    assert torch.equal(seen["input"], normalized)
    assert torch.equal(seen["posterior"].parameters, moments)
    sample = seen["posterior"].sample(generator=torch.Generator().manual_seed(42))
    sample = sample.to(torch.float16).float()
    assert torch.equal((sample - latents_mean) / latents_std, pipeline_latents)

    return {
        "input": stage(normalized),
        "input_u8_sum": int(pixels.to(torch.int64).sum()),
        "passes": passes,
        "moments": stage(moments, cap=None),
        "mode": stage(mode, cap=None),
        "latent_norm": stage((mode - latents_mean) / latents_std, cap=None),
        "pipeline_sample": stage(sample, cap=None),
        "pipeline_latents": stage(pipeline_latents, cap=None),
    }


def frame_table(vae, pipeline: dict) -> list:
    """`[frames, latent frames of a real encode, frames the pipeline snaps to]`."""
    clip, kept = vae.config.clip_length, vae.tokens_chunk_size
    vae.enable_tiling(256, 256, 64, 64)
    rows = []
    for frames in FRAME_COUNTS:
        x = torch.zeros(1, 3, frames, 32, 32)
        with torch.no_grad():
            latent_frames = vae.encode(x).latent_dist.parameters.shape[2]
        aligned = pipeline["align_num_frames"](frames, clip, kept)
        if aligned == frames:
            assert pipeline["video_latent_num_frames"](frames, clip, kept) == latent_frames
        rows.append([frames, latent_frames, aligned])
    return rows


def tile_table(vae) -> list:
    """`[length, starts, tile lengths, overlaps]` at the released tile geometry."""
    rows = []
    for length in TILE_LENGTHS:
        starts, lengths, overlaps = vae._split_tiles(length, 256, 64)
        rows.append([length, starts, lengths, overlaps])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="crates/loractl-core/tests/fixtures")
    args = parser.parse_args()
    torch.manual_seed(204)  # issue #204

    vae = build_model()
    with tempfile.TemporaryDirectory() as directory:
        original = original_layout(vae, load_converter(directory))

    tensors = {key: value.to(torch.float16).contiguous() for key, value in original.items()}
    tensors["latents_mean"] = torch.tensor(TINY["latents_mean"], dtype=torch.float16)
    tensors["latents_std"] = torch.tensor(TINY["latents_std"], dtype=torch.float16)
    for key, value in original.items():
        assert torch.equal(tensors[key].to(torch.float32), value), key
    for name in ("latents_mean", "latents_std"):
        assert tensors[name].tolist() == list(TINY[name]), name

    save_dir = os.path.join(args.out, "tiny-h3-vae")
    os.makedirs(save_dir, exist_ok=True)
    weights_path = os.path.join(save_dir, "minimax_h3_video_vae_fp16.safetensors")
    save_file(tensors, weights_path, metadata={"format": "pt"})
    keys = sorted(load_file(weights_path).keys())

    pipeline = pipeline_functions()
    cases = {}
    for name, seed, frames, height, width, tiling in CASES:
        case = encode_case(vae, pixels_u8(seed, frames, height, width), pipeline, tiling)
        case.update(
            seed=seed,
            frames=frames,
            height=height,
            width=width,
            tiling=None if tiling is None else list(tiling),
        )
        cases[name] = case

    golden = {
        "config": {key: list(value) if isinstance(value, tuple) else value for key, value in TINY.items()},
        "pixel_mean": list(pipeline["pixel_mean"]),
        "pixel_std": list(pipeline["pixel_std"]),
        "safetensors_keys": keys,
        "encode_keys": [key for key in keys if key.startswith(("encoder.", "quant_conv."))],
        "cases": cases,
        "frame_table": frame_table(vae, pipeline),
        "tile_table": tile_table(vae),
        "diffusers_commit": DIFFUSERS_COMMIT,
        "provenance": {
            "torch": torch.__version__,
            "diffusers": __import__("diffusers").__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    golden_path = os.path.join(args.out, "h3_vae_tiny_golden.json")
    with open(golden_path, "w") as f:
        json.dump(golden, f)
    print(f"{weights_path}: {len(keys)} tensors, {os.path.getsize(weights_path)} bytes", file=sys.stderr)
    print(f"{golden_path}: {os.path.getsize(golden_path)} bytes", file=sys.stderr)
    for name, case in cases.items():
        peak = max(abs(v) for v in case["moments"]["values"])
        print(f"  {name}: moments {case['moments']['shape']}, peak |value| {peak:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()

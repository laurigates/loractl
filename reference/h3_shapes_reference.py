#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "torch==2.*",
#   "numpy",
#   "safetensors",
#   "diffusers @ git+https://github.com/huggingface/diffusers.git@f53d552036a0d1bd5570782a39cd40cfabf112bc",
# ]
# ///
"""Generate the MiniMax H3 shape golden (#204, Gate 1) without any weights.

`tests/quant_footprint.rs` and `examples/quant_footprint.rs` need the name and
shape of every H3 denoiser tensor: packed quantized storage depends on shape
only. Both come from pinned, Apache-2.0 upstream code: diffusers' H3 classes at
`DIFFUSERS_COMMIT`, built at the published config on torch's `meta` device,
which allocates no storage. No weight file, and no header of one, is read.

Three published totals are asserted before anything is written, so an upstream
change fails here instead of emitting a different golden:

- the transformer's parameter count (`safetensors.total`, Hugging Face API for
  `MiniMaxAI/MiniMax-H3`);
- the transformer's bytes (`metadata.total_size` of
  `transformer/diffusion_pytorch_model.safetensors.index.json`): the modules in
  `FLOAT32_MODULES` at 4 bytes, the rest at 2;
- the VAE's bytes (the same field of the index under `vae/`), all at 4.

The layout is the diffusers one (`transformer_blocks.N.attn.to_q`, ...). The
original layout fuses q, k and v and renames the rest; the consumers derive it.

Usage: just h3-shapes-reference
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel

# Keep equal to the commit in the dependency block above. It is the commit
# MiniMax-H3's own `requirements.txt` pins.
DIFFUSERS_COMMIT = "f53d552036a0d1bd5570782a39cd40cfabf112bc"

# Both configs: github.com/MiniMax-AI/MiniMax-H3 at this commit.
MINIMAX_COMMIT = "199b7d0e1fd95e7b3eafa8c15eca692534142427"

# transformer/config.json
TRANSFORMER_CONFIG = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
    "final_norm_eps": 1e-05,
}

# vae/config.json, without `latents_mean` and `latents_std`: they are
# normalisation constants and set no shape.
VAE_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 24,
    "block_out_channels": [128, 256, 256, 512, 512, 1024],
    "layers_per_block": 2,
    "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
    "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
    "norm_num_groups": 32,
    "norm_eps": 1e-06,
    "spatial_padding_mode": "reflect",
    "decoder_num_layers": 36,
    "decoder_num_attention_heads": 32,
    "decoder_attention_head_dim": 64,
    "decoder_num_register_tokens": 4,
    "decoder_ffn_mult": 4,
    "decoder_rope_theta": 100.0,
    "decoder_rope_dim_ratio": 0.75,
    "decoder_norm_eps": 1e-05,
    "clip_length": 17,
    "token_drop": 3,
}

# The transformer modules published in float32; the rest is bfloat16.
FLOAT32_MODULES = ["proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out"]

PUBLISHED_TRANSFORMER_PARAMS = 33_122_992_896
PUBLISHED_TRANSFORMER_BYTES = 66_280_430_080
PUBLISHED_VAE_BYTES = 10_415_475_936


def parameters(cls, config: dict) -> list[tuple[str, list[int], int]]:
    with torch.device("meta"):
        model = cls(**config)
    return [(name, list(p.shape), p.numel()) for name, p in model.named_parameters()]


def top_module(name: str) -> str:
    return name.split(".")[0]


def check(what: str, got: int, published: int) -> None:
    if got != published:
        raise SystemExit(f"{what}: enumerated {got:,}, published {published:,}")


def render(golden: dict, tensors: list[tuple[str, list[int], int]]) -> str:
    """JSON with one tensor per line: small, and a diff names the tensor."""
    rows = ",\n".join("  " + json.dumps([name, shape]) for name, shape, _ in tensors)
    head = json.dumps(golden, indent=1)
    return f'{head[:-2]},\n "tensors": [\n{rows}\n ]\n}}\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="directory for h3_shapes.json")
    args = parser.parse_args()

    dit = parameters(MiniMaxH3Transformer3DModel, TRANSFORMER_CONFIG)
    vae = parameters(AutoencoderKLMiniMaxH3, VAE_CONFIG)

    missing = set(FLOAT32_MODULES) - {top_module(name) for name, _, _ in dit}
    if missing:
        raise SystemExit(f"float32 modules absent from the transformer: {sorted(missing)}")

    dit_params = sum(n for _, _, n in dit)
    dit_bytes = sum(n * (4 if top_module(name) in FLOAT32_MODULES else 2) for name, _, n in dit)
    vae_params = sum(n for _, _, n in vae)
    check("transformer parameters", dit_params, PUBLISHED_TRANSFORMER_PARAMS)
    check("transformer bytes", dit_bytes, PUBLISHED_TRANSFORMER_BYTES)
    check("VAE bytes", vae_params * 4, PUBLISHED_VAE_BYTES)

    vae_modules = Counter()
    for name, _, n in vae:
        vae_modules[top_module(name)] += n

    golden = {
        "generator": "just h3-shapes-reference",
        "diffusers_commit": DIFFUSERS_COMMIT,
        "minimax_h3_commit": MINIMAX_COMMIT,
        "transformer_config": TRANSFORMER_CONFIG,
        "vae_config": VAE_CONFIG,
        "transformer_params": dit_params,
        "transformer_bytes": dit_bytes,
        "transformer_float32_modules": FLOAT32_MODULES,
        "vae_params": vae_params,
        "vae_bytes": vae_params * 4,
        "vae_params_by_module": dict(vae_modules),
    }
    path = args.out / "h3_shapes.json"
    path.write_text(render(golden, dit))
    print(f"{path}: {len(dit)} transformer tensors, {dit_params:,} parameters")


if __name__ == "__main__":
    main()

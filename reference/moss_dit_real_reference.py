# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "einops==0.8.1", "safetensors", "numpy"]
# ///
"""Real-weight MOSS-Image denoiser golden, truncated in depth (issue #236).

Takes a released single-file denoiser, such as the one in
`Comfy-Org/MOSS-Image`, with a fused `proj.qkv` or separate q/k/v. Keeps the
first `--layers` blocks at the real widths, runs the official
`MOSSImageTransformer` on them in f32, and writes, under `--out`:

  moss-dit-real/model.safetensors   the kept tensors, as stored in the file
  moss-dit-real/golden.safetensors  latent, context, sigma and output

Both are large, so they are not committed. bf16, f16 and f32 files only: a
quantized one has no exact reference.

Usage: just moss-dit-real-reference <denoiser.safetensors>
"""

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from moss_upstream import official_model, operations

FLOATS = {torch.float16, torch.bfloat16, torch.float32}
TEXT_LENS = (7, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("denoiser", type=Path)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/fixtures")
    args = parser.parse_args()

    kept = {}
    with safe_open(args.denoiser, framework="pt") as f:
        for key in f.keys():
            layer = re.match(r"layers\.(\d+)\.", key)
            if key == "rope.bands" or (layer and int(layer[1]) >= args.layers):
                continue
            kept[key] = f.get_tensor(key)
            if kept[key].dtype not in FLOATS:
                raise SystemExit(f"{key} is {kept[key].dtype}: not a float checkpoint")

    state = {}
    for key, value in kept.items():
        if key.endswith(".proj.qkv.weight"):
            for part, rows in zip("qkv", value.chunk(3, 0)):
                state[key.replace(".qkv.", f".{part}.")] = rows.float()
        else:
            state[key] = value.float()

    with torch.device("meta"):
        model = official_model().MOSSImageTransformer(
            num_layers=args.layers, operations=operations()
        )
    state["rope.bands"] = model.rope._default_bands("cpu")
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()

    gen = torch.Generator().manual_seed(42)
    latent = torch.randn(2, 128, 4, 6, generator=gen)
    context = torch.randn(2, max(TEXT_LENS), 4096, generator=gen)
    mask = torch.zeros(2, max(TEXT_LENS), dtype=torch.long)
    for i, n in enumerate(TEXT_LENS):
        mask[i, :n] = 1
    sigma = torch.tensor([0.3, 0.85])
    with torch.no_grad():
        output = model(latent, sigma * 1000, context, attention_mask=mask)

    dest = args.out / "moss-dit-real"
    dest.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in kept.items()}, dest / "model.safetensors")
    save_file(
        {"latent": latent, "context": context, "sigma": sigma, "output": output.contiguous()},
        dest / "golden.safetensors",
        metadata={"layers": str(args.layers), "text_lens": json.dumps(TEXT_LENS)},
    )
    print(f"wrote {dest}: {args.layers} layers, |output| <= {output.abs().max():.3f}")


if __name__ == "__main__":
    main()

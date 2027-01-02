# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.*", "comfy-kitchen==0.2.44", "packaging", "safetensors", "numpy"]
# ///
"""ComfyUI int8 ConvRot fixtures for loractl (issue #204).

ComfyUI's `*_int8_convrot` repacks store each quantized Linear `X` as
`X.weight` (I8 `[d_out, d_in]`), `X.weight_scale` (F32 `[d_out, 1]`) and
`X.comfy_quant` (U8, the UTF-8 JSON
`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": G}`).
The quantizer and the dequantizer are comfy-kitchen's (Apache-2.0,
https://github.com/Comfy-Org/comfy-kitchen), pinned above to the version this
was read and run at. This script calls them and writes what the Rust reader
(`src/convrot.rs`) is tested against:

1. `tiny-convrot/cases.safetensors` + `convrot_golden.json` — seeded random
   weights quantized by `TensorWiseINT8Layout` at group sizes 4, 16 and 256,
   including inputs several groups wide and an all-zero row, stored in the
   on-disk layout above. The golden holds the float weights and what
   comfy-kitchen's own `dequantize` returns for the stored tensors.
2. `tiny-convrot/denoiser.safetensors` — the committed tiny-krea2 MMDiT
   (`tiny-krea2/raw.safetensors`) with the projections a real repack
   quantizes stored as ConvRot layers, group size 16.
3. `tiny-convrot/text_encoder.safetensors` — the committed tiny-krea2 text
   encoder under ComfyUI's `model.*` names with its projections stored as
   ConvRot layers, group size 4 (its `o_proj` is 36 wide).

comfy-kitchen refuses an input width that is not a multiple of the group size
and a group size that is not a power of 4; both are asserted here.

The `py3-none-any` wheel imports `packaging` without declaring it. Run on
CPU: its `eager` backend is the only one available off CUDA.
"""

import argparse
import json
import os
import re

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
from safetensors.torch import load_file, save_file

LAYOUT = "TensorWiseINT8Layout"

# name, [d_out, d_in], group size.
CASES = [
    ("g4", [5, 12], 4),
    ("g16", [3, 48], 16),
    ("g256", [2, 256], 256),
    ("g256_wide", [3, 768], 256),
]
ZERO_ROW = ("g4", 2)

DENOISER_GROUP = 16
ENCODER_GROUP = 4

# The key set a real repack quantizes: every 2-D attn/mlp projection in the
# trunk and both text-fusion groups (the same set `fp8_reference.py` uses).
DENOISER_RE = re.compile(
    r"^(?:blocks|txtfusion\.(?:layerwise_blocks|refiner_blocks))\.\d+"
    r"\.(?:attn\.(?:wq|wk|wv|gate|wo)|mlp\.(?:gate|up|down))\.weight$"
)
ENCODER_RE = re.compile(
    r"^model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.weight$"
)


def marker(group_size: int) -> torch.Tensor:
    """The `comfy_quant` tensor as ComfyUI's `comfy/ops.py` writes it."""
    conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size}
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def quantize(weight: torch.Tensor, group_size: int) -> QuantizedTensor:
    return QuantizedTensor.from_float(
        weight, LAYOUT, per_channel=True, convrot=True, convrot_groupsize=group_size
    )


def layer(site: str, weight: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    """The three tensors of one quantized Linear, under their on-disk names."""
    tensors = quantize(weight, group_size).state_dict(f"{site}.weight")
    assert set(tensors) == {f"{site}.weight", f"{site}.weight_scale"}, sorted(tensors)
    assert tensors[f"{site}.weight"].dtype == torch.int8
    assert tensors[f"{site}.weight_scale"].dtype == torch.float32
    assert tuple(tensors[f"{site}.weight_scale"].shape) == (weight.shape[0], 1)
    tensors[f"{site}.comfy_quant"] = marker(group_size)
    return tensors


def dequantize(stored: dict[str, torch.Tensor], site: str, group_size: int) -> torch.Tensor:
    """comfy-kitchen's dequantize over tensors read back from the file."""
    qdata = stored[f"{site}.weight"]
    params = TensorWiseINT8Layout.Params(
        scale=stored[f"{site}.weight_scale"],
        orig_dtype=torch.float32,
        orig_shape=tuple(qdata.shape),
        convrot=True,
        convrot_groupsize=group_size,
    )
    return TensorWiseINT8Layout.dequantize(qdata, params)


def requantized(
    source: dict[str, torch.Tensor], pattern: re.Pattern, group_size: int
) -> tuple[dict[str, torch.Tensor], int]:
    out: dict[str, torch.Tensor] = {}
    layers = 0
    for name, tensor in source.items():
        if pattern.match(name):
            out.update(layer(name.removesuffix(".weight"), tensor.float(), group_size))
            layers += 1
        else:
            out[name] = tensor
    return out, layers


def refusal(d_in: int, group_size: int) -> str:
    try:
        quantize(torch.zeros(2, d_in), group_size)
    except ValueError as err:
        return str(err)
    raise AssertionError(f"comfy-kitchen accepted d_in={d_in}, group_size={group_size}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="the tests/fixtures directory")
    args = parser.parse_args()
    out_dir = os.path.join(args.out, "tiny-convrot")
    os.makedirs(out_dir, exist_ok=True)

    assert len(marker(256)) == 72, "the real repacks' marker is 72 bytes"

    torch.manual_seed(204)
    weights = {}
    tensors: dict[str, torch.Tensor] = {}
    for name, shape, group_size in CASES:
        weight = torch.randn(shape)
        if name == ZERO_ROW[0]:
            weight[ZERO_ROW[1]] = 0.0
        weights[name] = weight
        tensors.update(layer(name, weight, group_size))
    cases_path = os.path.join(out_dir, "cases.safetensors")
    save_file(tensors, cases_path)

    stored = load_file(cases_path)
    cases = []
    for name, shape, group_size in CASES:
        cases.append(
            {
                "name": name,
                "shape": shape,
                "group_size": group_size,
                "weight": weights[name].flatten().tolist(),
                "dequantized": dequantize(stored, name, group_size).flatten().tolist(),
            }
        )

    denoiser, denoiser_layers = requantized(
        load_file(os.path.join(args.out, "tiny-krea2", "raw.safetensors")),
        DENOISER_RE,
        DENOISER_GROUP,
    )
    save_file(denoiser, os.path.join(out_dir, "denoiser.safetensors"))

    encoder_source = load_file(
        os.path.join(args.out, "tiny-krea2", "text_encoder", "model.safetensors")
    )
    encoder, encoder_layers = requantized(
        {k.replace("language_model.", "model.", 1): v for k, v in encoder_source.items()},
        ENCODER_RE,
        ENCODER_GROUP,
    )
    save_file(encoder, os.path.join(out_dir, "text_encoder.safetensors"))

    golden = {
        "comfy_kitchen": "0.2.44",
        "cases": cases,
        "denoiser": {"group_size": DENOISER_GROUP, "layers": denoiser_layers},
        "text_encoder": {"group_size": ENCODER_GROUP, "layers": encoder_layers},
        "refused": {
            "width_not_a_multiple": refusal(10, 4),
            "group_not_a_power_of_4": refusal(64, 8),
        },
    }
    with open(os.path.join(args.out, "convrot_golden.json"), "w") as f:
        json.dump(golden, f)
        f.write("\n")


if __name__ == "__main__":
    main()

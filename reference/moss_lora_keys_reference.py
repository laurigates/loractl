# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "einops==0.8.1", "numpy"]
# ///
"""Generate the LoRA key map ComfyUI builds for MOSS-Image (issue #236).

This is the consumer contract of `ExportFormat::MossImage`. The pinned
`comfy/lora.py` is executed: its real `model_lora_keys_unet` (the function with
the `MOSSImage` branch) runs over the state dict of the full 42-layer model, for
three bases:

- `fused`:       ComfyUI's model with `proj.qkv`, as in the Comfy-Org repack
- `split`:       ComfyUI's model with separate q/k/v
- `custom_node`: the official `comfyui/moss-image` node's model. Its class is not
                 `comfy.model_base.MOSSImage`, so only the generic rules apply

Each accepted key maps to the weight it patches and the slice of it, as
`[weight, first row, rows, columns]`.

The real `load_lora` and `LoRAAdapter.load` then read a file with each key and
the kohya suffixes. The script fails unless every tensor is consumed and every
`.alpha` reaches its adapter.

Stubbed: `comfy.model_base`, whose classes are empty and only serve the
`isinstance` checks, `comfy.model_management`, and the base classes of
`LoRAAdapter`. The models are built on the meta device.

Usage: just moss-lora-keys-reference
"""

import argparse
import json
import logging
import types
from pathlib import Path

import torch

from moss_upstream import (
    COMFY,
    comfy_model,
    extract,
    fetch,
    module,
    official_model,
    operations,
    run_source,
)

LAYERS = 42
DOWN, UP, ALPHA = ".lora_down.weight", ".lora_up.weight", ".alpha"


class ModelBase(types.ModuleType):
    """`comfy.model_base`: any class asked for exists, and is empty."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (), {})
        setattr(self, name, cls)
        return cls


def load_comfy_lora():
    """The pinned `model_lora_keys_unet`, `load_lora` and `LoRAAdapter`."""
    base = type("Base", (), {})
    adapter = run_source(
        "moss_comfy_lora_adapter",
        extract(fetch(COMFY + "comfy/weight_adapter/lora.py"), "LoRAAdapter"),
        WeightAdapterBase=base,
        Optional=__import__("typing").Optional,
        torch=torch,
    )
    utils = run_source(
        "comfy.utils", extract(fetch(COMFY + "comfy/utils.py"), "unet_to_diffusers")
    )
    model_base = ModelBase("comfy.model_base")
    comfy = types.SimpleNamespace(utils=utils, model_base=model_base)
    lora = run_source(
        "moss_comfy_lora",
        extract(
            fetch(COMFY + "comfy/lora.py"), "bias_key", "load_lora", "model_lora_keys_unet"
        ),
        comfy=comfy,
        weight_adapter=types.SimpleNamespace(adapters=[adapter.LoRAAdapter]),
        logging=logging,
        torch=torch,
    )
    return lora, model_base


def wrap(transformer, cls):
    """A model of class `cls` whose state dict is `transformer`'s, prefixed as
    `BaseModel` does by holding it as `diffusion_model`."""
    out = cls()
    state = {f"diffusion_model.{k}": v for k, v in transformer.state_dict().items()}
    out.state_dict = lambda: state
    out.model_config = types.SimpleNamespace(unet_config={"image_model": "moss_image"})
    return out


def key_map(lora, model):
    """`{key: [weight, first row, rows, columns]}` for every 2-D weight."""
    state = model.state_dict()
    out = {}
    for key, to in lora.model_lora_keys_unet(model, {}).items():
        name, offset = to if isinstance(to, tuple) else (to, None)
        shape = list(state[name].shape)
        if len(shape) != 2:
            continue
        if offset is None:
            first, rows = 0, shape[0]
        else:
            dim, first, rows = offset
            if dim != 0:
                raise SystemExit(f"FAIL: {key} slices dimension {dim}, not rows")
        out[key] = [name, first, rows, shape[1]]
    return out


def check_suffixes(lora, model, keys):
    """Every key, with each suffix, is read by ComfyUI's loader."""
    full_map = lora.model_lora_keys_unet(model, {})
    for key in keys:
        file = {
            key + DOWN: torch.zeros(1, 1),
            key + UP: torch.zeros(1, 1),
            key + ALPHA: torch.tensor([7.0]),
        }
        loaded = lora.load_lora(file, {key: full_map[key]}, log_missing=False)
        (adapter,) = loaded.values()
        if adapter.weights[2] != 7.0 or not set(file) <= adapter.loaded_keys | {key + ALPHA}:
            raise SystemExit(f"FAIL: ComfyUI does not read all of {sorted(file)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/golden")
    args = parser.parse_args()

    port, official = comfy_model(), official_model()
    lora, model_base = load_comfy_lora()
    node_class = type("CustomNodeMOSSImage", (), {})
    with torch.device("meta"):
        models = {
            "fused": wrap(
                port.MOSSImage(num_layers=LAYERS, fused_qkv=True, operations=operations()),
                model_base.MOSSImage,
            ),
            "split": wrap(
                port.MOSSImage(num_layers=LAYERS, fused_qkv=False, operations=operations()),
                model_base.MOSSImage,
            ),
            "custom_node": wrap(
                official.MOSSImageTransformer(num_layers=LAYERS, operations=operations()),
                node_class,
            ),
        }
    # The two unfused classes have to agree on every name and shape.
    shapes = [
        {k: tuple(v.shape) for k, v in models[m].state_dict().items() if "rope." not in k}
        for m in ("split", "custom_node")
    ]
    if shapes[0] != shapes[1]:
        raise SystemExit("FAIL: ComfyUI's model and the official one differ in shape")

    golden = {
        "_comment": "Generated by reference/moss_lora_keys_reference.py. Do not edit.",
        "comfyui": COMFY.rstrip("/").rsplit("/", 1)[1],
        "layers": LAYERS,
        "suffixes": [DOWN, UP, ALPHA],
    }
    for name, model in models.items():
        golden[name] = key_map(lora, model)
        check_suffixes(lora, model, golden[name])
        print(f"{name}: {len(golden[name])} keys")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "moss_lora_keys.json"
    dest.write_text(json.dumps(golden, separators=(",", ":")).replace("],", "],\n") + "\n")
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

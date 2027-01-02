#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generate the golden set of LoRA keys ComfyUI's MiniMax H3 loader accepts.

This is the **consumer contract** for `export_adapters(.., MinimaxH3, ..)`. An
unmatched LoRA key loads without an error and does nothing, so the exported
names are checked against ComfyUI's own key map, not against a copy of it.

Both halves of that map come from ComfyUI at a PINNED COMMIT, run without torch:

1. The model's state-dict keys and shapes. The H3 module classes are extracted
   from `comfy/ldm/minimax/model.py` with `ast` and constructed on stub
   layers that only record shapes, at the released `config.json`. The key set
   must equal the released checkpoint's own index, or the script fails.
2. The accepted LoRA keys. `model_lora_keys_unet` from `comfy/lora.py` is
   executed on that state dict, for a model that is a `MiniMaxH3`.

The script also asserts the source lines the export relies on, so an upstream
change names the line that moved. The row order of the two fused weights is
only visible in such lines: a key map and a shape cannot show it.

No model weights are downloaded: the two MiniMax files are JSON.

Usage: just h3-lora-keys-reference
"""

import argparse
import ast
import json
import math
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

# Bump deliberately, and re-read the MiniMaxH3 branch of
# `comfy/lora.py::model_lora_keys_unet` when you do.
COMFY_COMMIT = "507b58302b1a4c466d64be50aca5173c88c30da6"
COMFY_RAW = "https://raw.githubusercontent.com/comfyanonymous/ComfyUI/{commit}/{path}"
H3_COMMIT = "199b7d0e1fd95e7b3eafa8c15eca692534142427"
H3_RAW = "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/{commit}/{path}"

PREFIX = "diffusion_model."
MODEL_CLASSES = [
    "TimeEmbedder",
    "Attention",
    "MLP",
    "AdalnProj",
    "RefinerBlock",
    "TokenRefiner",
    "DiTBlock",
    "FinalLayer",
    "MiniMaxH3Model",
]

# The form loractl exports: registered for every model by the generic loop.
GENERIC_LINE = 'key_map["{}".format(k[:-len(".weight")])] = k'
# The H3 branch adds the bare native path and nothing else.
H3_TEST = "isinstance(model, comfy.model_base.MiniMaxH3)"
H3_LINES = [
    'if k.startswith("diffusion_model.") and k.endswith(".weight"):',
    'key_lora = k[len("diffusion_model."):-len(".weight")]',
    "key_map[key_lora] = k",
]
# Rows of `qkv_proj` are [q; k; v], rows of `mlp.fc1` are [gate; value].
QKV_LINE = "q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)"
FC1_LINE = 'comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")'
SWIGLU_LINES = [
    "gate, up = x.chunk(2, dim=-1)",
    "torch.nn.functional.silu(gate).mul_(up)",
]
# The name the MLP passes has to reach that function.
SWIGLU_MAP_LINE = '"swiglu": _swiglu_eager,'


def fetch(template: str, commit: str, path: str) -> str:
    with urllib.request.urlopen(template.format(commit=commit, path=path)) as r:
        return r.read().decode("utf-8")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL: {message}")


def extract(source: str, name: str) -> str:
    """The source of a top-level function or class, via AST (no import)."""
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(source, node)
    raise SystemExit(f"FAIL: {name} not found in the pinned ComfyUI source")


def require_lines(block: str, lines: list[str], where: str, consequence: str) -> None:
    missing = [line for line in lines if line not in block]
    require(
        not missing,
        f"{where} no longer contains:\n  " + "\n  ".join(missing) + f"\n{consequence}",
    )


def assert_aliases(key_map_src: str) -> None:
    """The generic loop and the H3 branch still register what we rely on."""
    body = ast.parse(key_map_src).body[0].body
    loop = next((n for n in body if isinstance(n, ast.For)), None)
    require(loop is not None, "model_lora_keys_unet has no generic loop")
    require_lines(
        ast.get_source_segment(key_map_src, loop),
        [GENERIC_LINE],
        "the generic loop of model_lora_keys_unet",
        "loractl exports `diffusion_model.<path>`; if that alias is gone, "
        "export.rs must switch to a surviving form.",
    )
    branch = next(
        (n for n in body if isinstance(n, ast.If) and ast.unparse(n.test) == H3_TEST),
        None,
    )
    require(
        branch is not None,
        "the MiniMaxH3 branch is gone from model_lora_keys_unet; re-read comfy/lora.py",
    )
    require_lines(
        ast.get_source_segment(key_map_src, branch),
        H3_LINES,
        "the MiniMaxH3 branch of model_lora_keys_unet",
        "re-read comfy/lora.py before regenerating.",
    )


def assert_row_order(model_src: str, ops_src: str) -> None:
    """The consumer still splits the fused weights in the order we train in."""
    consequence = (
        "the row order of a fused weight may have changed; a LoRA trained in the "
        "old order would load without an error and apply a wrong delta."
    )
    for block, lines, where in [
        (extract(model_src, "Attention"), [QKV_LINE], "minimax Attention"),
        (extract(model_src, "MLP"), [FC1_LINE], "minimax MLP"),
        (extract(ops_src, "_swiglu_eager"), SWIGLU_LINES, "_swiglu_eager"),
        (ops_src, [SWIGLU_MAP_LINE], "comfy/ops.py INPUT_ACT_EAGER"),
    ]:
        require_lines(block, lines, where, consequence)


# --- Stub layers: just enough of torch.nn to construct the model ------------


class Shape(tuple):
    """A tensor that is only its shape."""

    @property
    def shape(self):
        return tuple(self)


class Module:
    def __init__(self):
        self._entries = {}

    def __setattr__(self, name, value):
        if isinstance(value, (Module, Shape)):
            self._entries[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name, value):
        setattr(self, name, value)

    def state_dict(self, prefix=""):
        out = {}
        for name, value in self._entries.items():
            if isinstance(value, Module):
                out.update(value.state_dict(f"{prefix}{name}."))
            else:
                out[prefix + name] = value
        return out


class ModuleList(Module):
    def __init__(self, modules):
        super().__init__()
        for i, module in enumerate(modules):
            setattr(self, str(i), module)


class Linear(Module):
    def __init__(self, d_in, d_out, bias=True, dtype=None, device=None):
        super().__init__()
        self.weight = Shape((d_out, d_in))
        if bias:
            self.bias = Shape((d_out,))


class RMSNorm(Module):
    def __init__(self, dim, eps=None, dtype=None, device=None):
        super().__init__()
        self.weight = Shape((dim,))


def native_state_dict(model_src: str, config: dict) -> dict:
    """ComfyUI's H3 state dict, `{native key: shape}`, for a config."""
    ns = {
        "nn": SimpleNamespace(Module=Module, ModuleList=ModuleList),
        "torch": SimpleNamespace(
            float32="float32", empty=lambda *shape, dtype=None: Shape(shape)
        ),
        "ComfyAttention": Module,
    }
    for name in MODEL_CLASSES:
        exec(extract(model_src, name), ns)  # noqa: S102
    operations = SimpleNamespace(Linear=Linear, RMSNorm=RMSNorm)
    return ns["MiniMaxH3Model"](operations=operations, **config).state_dict()


class ModelBase:
    """`comfy.model_base`: one distinct dummy class per name."""

    def __init__(self):
        self._classes = {}

    def __getattr__(self, name):
        return self._classes.setdefault(name, type(name, (), {}))


def lora_key_map(key_map_src: str, utils_src: str, state_dict: dict) -> dict:
    """ComfyUI's `{LoRA key: weight}` map for an H3 model with these weights."""
    utils: dict = {}
    exec(extract(utils_src, "unet_to_diffusers"), utils)  # noqa: S102
    model_base = ModelBase()
    comfy = SimpleNamespace(
        utils=SimpleNamespace(unet_to_diffusers=utils["unet_to_diffusers"]),
        model_base=model_base,
    )
    ns = {"comfy": comfy}
    exec(key_map_src, ns)  # noqa: S102

    model = model_base.MiniMaxH3()
    model.state_dict = lambda: state_dict
    model.model_config = SimpleNamespace(unet_config={"image_model": "minimax_h3"})
    return ns["model_lora_keys_unet"](model, {})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="tests/golden dir")
    args = ap.parse_args()

    model_src = fetch(COMFY_RAW, COMFY_COMMIT, "comfy/ldm/minimax/model.py")
    ops_src = fetch(COMFY_RAW, COMFY_COMMIT, "comfy/ops.py")
    utils_src = fetch(COMFY_RAW, COMFY_COMMIT, "comfy/utils.py")
    key_map_src = extract(
        fetch(COMFY_RAW, COMFY_COMMIT, "comfy/lora.py"), "model_lora_keys_unet"
    )
    config = json.loads(fetch(H3_RAW, H3_COMMIT, "FL2VA/transformer/config.json"))
    index = json.loads(
        fetch(H3_RAW, H3_COMMIT, "FL2VA/transformer/model.safetensors.index.json")
    )

    assert_aliases(key_map_src)
    assert_row_order(model_src, ops_src)

    native = native_state_dict(model_src, config)
    differing = set(native) ^ set(index["weight_map"])
    require(
        not differing,
        f"ComfyUI's H3 module tree and the released checkpoint disagree on "
        f"{len(differing)} keys, e.g. {sorted(differing)[:5]}",
    )
    # 33,122,992,896 parameters plus the rotary buffer.
    total = sum(math.prod(shape) for shape in native.values())
    require(
        total == 33_122_992_896 + config["rope_inv_freq_len"],
        f"the stub model has {total} elements, not the released count",
    )

    key_map = lora_key_map(
        key_map_src, utils_src, {PREFIX + k: shape for k, shape in native.items()}
    )
    for key in native:
        if key.endswith(".weight"):
            stem = PREFIX + key.removesuffix(".weight")
            require(
                key_map.get(stem) == PREFIX + key,
                f"{stem} maps to {key_map.get(stem)!r}, not to its own weight",
            )

    golden = {
        "_comment": (
            "LoRA site keys ComfyUI's MiniMax H3 loader accepts, and the [out, in] "
            "shape of each weight they can patch. Generated from the pinned ComfyUI "
            "source by reference/h3_lora_keys_reference.py; do not hand-edit. "
            "Regenerate: just h3-lora-keys-reference"
        ),
        "comfyui_commit": COMFY_COMMIT,
        "minimax_h3_commit": H3_COMMIT,
        "num_layers": config["num_layers"],
        "accepted_keys": sorted(key_map),
        "weight_shapes": {
            PREFIX + key.removesuffix(".weight"): list(shape)
            for key, shape in sorted(native.items())
            if key.endswith(".weight") and len(shape) == 2
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "h3_lora_keys.json"
    dest.write_text(json.dumps(golden, indent=1) + "\n")
    print(
        f"wrote {dest} ({len(key_map)} accepted keys, "
        f"{len(golden['weight_shapes'])} weight shapes, {len(native)} state-dict keys)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

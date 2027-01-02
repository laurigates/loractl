"""Pinned upstream sources for the MOSS-Image reference scripts.

`moss_dit_reference.py`, `moss_lora_keys_reference.py` and
`moss_flow_reference.py` run code of the official MOSS-Image repository, of
ComfyUI and of two trainers. None of it is a pip package, so each file is
downloaded from GitHub at a pinned commit and checked against a sha256 before
it is executed.

`official_model` and `comfy_model` import the two denoiser classes. Both files
import `comfy`, so the `comfy` package is replaced by stubs, which are:

- `optimized_attention`: torch's `scaled_dot_product_attention`.
- `comfy.model_management.in_training = True`, which makes ComfyUI's port take
  its differentiable path. The other one calls `comfy_kitchen` kernels.
- `comfy.ops.linear_input_act(linear, x, "situ")`: the port's own `situ` of the
  two halves, then `linear`.
- `comfy.model_prefetch`: does nothing. `comfy.patcher_extension`: calls the
  model. `comfy.quant_ops`, `comfy.utils`, `comfy.ldm.modules.torus`: empty,
  since no code that runs here reads them.
- The `operations` classes: `torch.nn.Linear` and `torch.nn.RMSNorm`.

ComfyUI's RoPE and timestep embedding are NOT stubbed: they are the pinned
`rope` and `timestep_embedding` functions.
"""

import ast
import hashlib
import math
import sys
import types
import urllib.request

MOSS = (
    "https://raw.githubusercontent.com/OpenMOSS/MOSS-Image/"
    "a8b4ca1e2b4b6e863fb9ba054addf084fa5a4484/"
)
COMFY = (
    "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/"
    "756a14f758682361d57a5332f837080b1624df5f/"
)
DIFFSYNTH = (
    "https://raw.githubusercontent.com/modelscope/DiffSynth-Studio/"
    "6bca5727541b64d80af11476bd028b6a172892a4/"
)
KOHAKU = (
    "https://raw.githubusercontent.com/KohakuBlueleaf/KohakuMossTrainer/"
    "78416a26f947ea075feb1c4d48db5f069d515c02/"
)

SHA256 = {
    MOSS + "comfyui/moss-image/model.py": "4713649cddae2da1ee8ab75504ff24796451e67fac72f5b7f928e27bac90c96c",
    COMFY + "comfy/ldm/moss_image/model.py": "95bd605a960147b269215cc8800994caeb01e8b5d2cc217448866e647e8ca6f5",
    COMFY + "comfy/ldm/flux/math.py": "142d86d8e87792eaf06606ef86665874ce2476d155db678f2b0ee994549b4354",
    COMFY + "comfy/ldm/flux/layers.py": "6e6ffdbce09294ce7fda0e96fa935107c3fe68df46851c16a45d920293c11260",
    COMFY + "comfy/lora.py": "3a95eae86dd00f473f20d737dcf1a1788bbb2779675a3dea1419e06985df050e",
    COMFY + "comfy/utils.py": "6c17bb4e39d072a3c61e1dedea7070c463e8952047263ed1c2bbc08577e6a44d",
    COMFY + "comfy/weight_adapter/lora.py": "e506062b4eb189be4c36f88270e0fd4dcce038c79a98f7163604ed6b44efe4b5",
    COMFY + "comfy/supported_models.py": "a83d6afaea2ed31671de79a808daa3a2396040b7d5cb172a67bf547b7e5588e9",
    COMFY + "comfy/model_sampling.py": "ecf398c5ecd4a0cc6464c812ec903751681b23ad0ae561f6f2cbb551c1a654be",
    DIFFSYNTH + "diffsynth/diffusion/flow_match.py": "46f1a1903abf77b442af0cc557faee07c8b584e046ff6c828d137c666c239f1e",
    KOHAKU + "src/kohakumoss/diffusion/timestep/moss.py": "0d39fdabc196a4c364bbc4c16fe3beb0b5c1e70f0d83aed7e448b534db294864",
    KOHAKU + "src/kohakumoss/diffusion/timestep/shift.py": "61d20d5a924d68c1a35481be13e4a329e9e38a688e711f068af9b920daace3c0",
    KOHAKU + "src/kohakumoss/diffusion/objective/flow.py": "bf7fefef422e8e958a8c193c7097b193b8fcf4da744e5aa0ef72fe20ded4a25f",
}


def fetch(url):
    """The text of a pinned file. Fails if its content is not the pinned one."""
    with urllib.request.urlopen(url) as r:
        body = r.read()
    got = hashlib.sha256(body).hexdigest()
    if got != SHA256[url]:
        raise SystemExit(f"FAIL: {url} has sha256 {got}, expected {SHA256[url]}")
    return body.decode("utf-8")


def extract(source, *names):
    """The source of the named top-level functions and classes, joined."""
    found = {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"FAIL: {missing} not found in the pinned source")
    return "\n\n".join(found[n] for n in names)


def module(name, **attrs):
    """Register a module named `name` holding `attrs`, and its parents."""
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent:
        if parent not in sys.modules:
            module(parent)
        setattr(sys.modules[parent], child, mod)
    return mod


def run_source(name, source, **attrs):
    """Execute `source` as the module `name`."""
    mod = module(name, **attrs)
    exec(compile(source, name, "exec"), mod.__dict__)
    return mod


def _stub_comfy():
    import torch

    def attention(q, k, v, heads, mask=None, skip_reshape=False, **_):
        if not skip_reshape:
            q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).flatten(2)

    module(
        "comfy.ldm.modules.attention",
        optimized_attention=attention,
        AttentionTensorContainer=lambda t: t,
        ComfyAttention=lambda: None,
    )
    module("comfy.ldm.modules.torus")
    module("comfy.model_management", in_training=True, supports_fp64=lambda _: True)
    module(
        "comfy.model_prefetch",
        make_prefetch_queue=lambda *a: None,
        prefetch_queue_pop=lambda *a, **k: None,
        malloc_graph_begin=lambda *a: None,
        malloc_graph_end=lambda *a: None,
    )

    class Executor:
        @classmethod
        def new_class_executor(cls, fn, *_):
            out = cls()
            out.execute = fn
            return out

    module(
        "comfy.patcher_extension",
        WrapperExecutor=Executor,
        WrappersMP=types.SimpleNamespace(DIFFUSION_MODEL=None),
        get_all_wrappers=lambda *a: [],
    )
    module("comfy.quant_ops")
    module("comfy.utils")
    module("comfy.ops")

    from einops import rearrange

    run_source(
        "comfy.ldm.flux.math",
        extract(fetch(COMFY + "comfy/ldm/flux/math.py"), "rope"),
        torch=torch,
        Tensor=torch.Tensor,
        rearrange=rearrange,
        comfy=sys.modules["comfy"],
    )
    run_source(
        "comfy.ldm.flux.layers",
        extract(fetch(COMFY + "comfy/ldm/flux/layers.py"), "timestep_embedding"),
        torch=torch,
        Tensor=torch.Tensor,
        math=math,
    )


def operations():
    """What both classes take as `operations`."""
    import torch

    return types.SimpleNamespace(Linear=torch.nn.Linear, RMSNorm=torch.nn.RMSNorm)


def official_model():
    """The official `comfyui/moss-image/model.py`, as a module."""
    if "comfy" not in sys.modules:
        _stub_comfy()
    return run_source("moss_official", fetch(MOSS + "comfyui/moss-image/model.py"))


def comfy_model():
    """ComfyUI's own `comfy/ldm/moss_image/model.py`, as a module."""
    if "comfy" not in sys.modules:
        _stub_comfy()
    mod = run_source(
        "comfy.ldm.moss_image.model", fetch(COMFY + "comfy/ldm/moss_image/model.py")
    )

    def linear_input_act(linear, x, act):
        if act != "situ":
            raise NotImplementedError(act)
        return linear(mod.situ(*x.chunk(2, -1)))

    sys.modules["comfy.ops"].linear_input_act = linear_input_act
    return mod

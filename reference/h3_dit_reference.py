# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.*",
#   "numpy",
#   "safetensors",
#   "diffusers @ git+https://github.com/huggingface/diffusers@f53d552036a0d1bd5570782a39cd40cfabf112bc",
#   "comfy-kitchen==0.2.44",
#   "packaging",
# ]
# ///
"""MiniMax H3 denoiser PyTorch reference for the loractl forward-parity fixtures (#204).

The denoiser class ships in diffusers (`MiniMaxH3Transformer3DModel`, Apache-2.0),
in an unreleased version, so the dependency above is pinned to the commit. The
layout converter is a repository script and not part of the package; it is
downloaded at the same commit. Network is needed only to regenerate: the
fixtures are checked in and the Rust tests run offline.

Three fixtures come out of one seeded tiny model:

1. `tiny-h3-dit/model.safetensors` + `h3_dit_tiny_golden.json`: the FULL AdaLN
   form. The model is the real diffusers class; the saved state dict is
   re-keyed into the ORIGINAL (native) layout that `h3_dit.rs` holds in memory:
   fused `attn.qkv_proj` with rows `[q_all; k_all; v_all]`, fused `mlp.fc1`
   with rows `[gate; value]`, native names, plus the `rope.inv_freq` buffer.
   The re-keying is checked by converting it back with the upstream converter
   and comparing with the diffusers state dict, tensor for tensor.
2. `tiny-h3-dit-pruned/model.safetensors` + `h3_dit_pruned_golden.json`: the
   PRUNED form the Comfy-Org single-file checkpoints use. The timestep MLP is
   replaced by `adaln_t_table [G, k]` and every AdaLN projection is folded to
   `[out, k]`. The fold is derived here from the tiny full model; its golden
   comes from the same diffusers model with only the modulation swapped for
   the folded tensors.
3. `tiny-h3-dit-convrot/model.safetensors` + `tiny-h3-dit-convrot/golden.json`:
   the pruned tensors of (2) stored the way the ComfyUI
   `*_pruned_int8_convrot` single-file checkpoint stores them. The four
   token-path Linears of each block are int8 ConvRot layers (`X.weight` I8,
   `X.weight_scale` F32 `[d_out, 1]`, `X.comfy_quant` U8), quantized by
   comfy-kitchen (Apache-2.0) at the version pinned above; the token refiner,
   the norms and `condition_proj` are bfloat16; the folded AdaLN projections
   are float16; the curve table, the patch projections, the output heads and
   `rope.inv_freq` are float32. The group size is 16 where the real file uses
   256, because the tiny Linears are 32, 96 and 160 wide. The
   `py3-none-any` comfy-kitchen wheel imports `packaging` without declaring
   it, and only its `eager` backend runs off CUDA.

The fold (mean-centred truncated SVD of the time-embedding curve):

    C[g]  = silu(time_embedder(sinusoid(g / (G - 1))))     g = 0..G-1
    m     = mean_g C[g]
    U S Vh = svd(C - m)
    table = U[:, :k] * S[:k]            [G, k]
    basis = Vh[:k]                      [k, T]
    W'    = W @ basis^T                 [out, k]
    b'    = b + W @ m                   [out]

and at run time `c(t) = lerp(table[i0], table[i0 + 1], pos - i0)` with
`pos = clamp(t, 0, 1) * (G - 1)`, `i0 = min(floor(pos), G - 2)`; the modulation
is `W' c + b'` with no SiLU.
"""

import argparse
import copy
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import tempfile
import urllib.request

import numpy as np
import torch

DIFFUSERS_COMMIT = "f53d552036a0d1bd5570782a39cd40cfabf112bc"
CONVERTER_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/"
    f"{DIFFUSERS_COMMIT}/scripts/convert_minimax_h3_to_diffusers.py"
)

SEED = 204  # the issue number

# Tiny architecture. Duplicated in the Rust `H3DitConfig::tiny()`.
#
# Deliberately NON-DEGENERATE, so a port that reads the wrong config field
# fails the always-run fixture: hidden (32) != heads * head_dim (96),
# hidden / heads (16) != head_dim (48), ffn (160) is neither 2 * hidden nor the
# inner width, text_dim (56), time_embed_dim (40) and time_embed_hidden_dim
# (112) are distinct from every other width, the refiner depth (1) differs from
# the block depth (2), the rotary width 6 * rope_freq_dim (36) leaves 12 head
# channels unrotated, and the three epsilons differ. The input width of each
# block Linear (32, 96, 160) is a multiple of 32, so all four quantize.
TINY = dict(
    num_attention_heads=2,
    attention_head_dim=48,
    hidden_size=32,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=160,
    in_channels=4,
    audio_in_channels=6,
    patch_size=[1, 2, 2],
    text_dim=56,
    freq_dim=24,
    time_embed_hidden_dim=112,
    time_embed_dim=40,
    rope_freq_dim=6,
    rope_theta=10000.0,
    norm_eps=1e-5,
    qk_norm_eps=1e-3,
    final_norm_eps=1e-2,
)

# The pruned fixture's curve grid and rank (`H3DitConfig::tiny_pruned()`). The
# released pruned checkpoints use 1025 and 8.
PRUNED_GRID = 33
PRUNED_RANK = 4

MODALITIES = 3  # 0 video, 1 text, 2 audio

# The int8 ConvRot fixture: the Linears a ComfyUI repack quantizes, and the
# rotation group size. The released repack uses 256; the tiny input widths (32,
# 96, 160) are multiples of 16.
CONVROT_SITES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
CONVROT_GROUP = 16
COMFY_KITCHEN = "0.2.44"


def build_model():
    """The real diffusers class at the tiny config, with every parameter seeded."""
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3Transformer3DModel,
    )

    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 1 and "norm" in name:
                # RMSNorm gains initialise to exactly one, which would hide a
                # swapped or missing gain.
                param.copy_(1.0 + 0.25 * torch.randn(param.shape, generator=gen))
            elif name.startswith("time_embedder.") and param.ndim == 2:
                # A larger timestep MLP so the modulation depends visibly on
                # the timestep and the curve the fold samples is not flat.
                param.copy_(param * 4.0)
            elif name.endswith("adaln_proj.linear.weight") or name == "norm_out.linear.weight":
                param.copy_(param * 2.0)
    return model


def to_native(sd, inv_freq):
    """Re-key a diffusers-layout state dict into the original (native) layout."""
    ffn = TINY["ffn_dim"]
    out = {}
    used = set()

    def take(key):
        used.add(key)
        return sd[key]

    rename = {
        "video_patch_proj": "proj_in",
        "audio_patch_proj": "audio_proj_in",
        "condition_proj": "context_embedder",
        "time_embedder.proj_in": "time_embedder.linear_1",
        "time_embedder.proj_out": "time_embedder.linear_2",
        "final_layer.adaln_proj.linear": "norm_out.linear",
        "final_layer.video_out": "proj_out",
        "final_layer.audio_out": "audio_proj_out",
    }
    for native, diffusers in rename.items():
        out[f"{native}.weight"] = take(f"{diffusers}.weight")
        out[f"{native}.bias"] = take(f"{diffusers}.bias")
    out["final_layer.norm.weight"] = take("norm_out.norm.weight")
    out["token_refiner.final_norm.weight"] = take("token_refiner.final_norm.weight")
    out["rope.inv_freq"] = inv_freq

    def block(native, diffusers, adaln):
        out[f"{native}.norm1.weight"] = take(f"{diffusers}.norm1.weight")
        out[f"{native}.norm2.weight"] = take(f"{diffusers}.norm2.weight")
        # Fused QKV, rows [q_all; k_all; v_all].
        out[f"{native}.attn.qkv_proj.weight"] = torch.cat(
            [take(f"{diffusers}.attn.to_{p}.weight") for p in "qkv"], dim=0
        )
        out[f"{native}.attn.q_norm.weight"] = take(f"{diffusers}.attn.norm_q.weight")
        out[f"{native}.attn.k_norm.weight"] = take(f"{diffusers}.attn.norm_k.weight")
        out[f"{native}.attn.out_proj.weight"] = take(f"{diffusers}.attn.to_out.0.weight")
        # diffusers' SwiGLU reads [value; gate]; the native fc1 is [gate; value].
        proj = take(f"{diffusers}.ff.net.0.proj.weight")
        out[f"{native}.mlp.fc1.weight"] = torch.cat([proj[ffn:], proj[:ffn]], dim=0)
        out[f"{native}.mlp.fc2.weight"] = take(f"{diffusers}.ff.net.2.weight")
        if adaln:
            for leaf in ("weight", "bias"):
                out[f"{native}.adaln_proj.linear.{leaf}"] = take(
                    f"{diffusers}.adaln_proj.linear.{leaf}"
                )

    for i in range(TINY["num_layers"]):
        block(f"blocks.{i}", f"transformer_blocks.{i}", True)
    for i in range(TINY["num_refiner_layers"]):
        block(f"token_refiner.blocks.{i}", f"token_refiner.refiner_blocks.{i}", False)

    unused = sorted(set(sd) - used)
    assert not unused, f"diffusers keys with no native home: {unused}"
    return {k: v.contiguous() for k, v in out.items()}


def fetch_converter(tmp):
    """Import the upstream layout converter at the pinned commit."""
    path = os.path.join(tmp, "convert_minimax_h3_to_diffusers.py")
    with urllib.request.urlopen(CONVERTER_URL) as r:
        body = r.read()
    with open(path, "wb") as f:
        f.write(body)
    spec = importlib.util.spec_from_file_location("h3_converter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_round_trip(native, sd):
    """Prove `to_native` with the upstream converter.

    `convert_transformer_key` takes the reference model's state-dict layout,
    which is the layout produced here (contiguous `[q_all; k_all; v_all]`), and
    returns the diffusers key/tensor pairs. Converting every native tensor must
    reproduce the diffusers state dict exactly, and the native key set and
    shapes must be the ones the converter plans for this config.
    """
    with tempfile.TemporaryDirectory() as tmp:
        conv = fetch_converter(tmp)
    back = {}
    for key, tensor in native.items():
        for out_key, out_tensor in conv.convert_transformer_key(key, tensor, TINY):
            assert out_key not in back, f"{out_key} produced twice"
            back[out_key] = out_tensor
    assert set(back) == set(sd), (
        f"round trip keys differ: {sorted(set(back) ^ set(sd))}"
    )
    for key, tensor in sd.items():
        assert torch.equal(back[key], tensor), f"round trip changed {key}"

    plan = conv.get_transformer_key_plan(TINY)
    assert set(plan) == set(native), f"key plan differs: {sorted(set(plan) ^ set(native))}"
    for key, targets in plan.items():
        planned = sorted(tuple(shape) for _, shape in targets)
        produced = sorted(
            tuple(t.shape) for _, t in conv.convert_transformer_key(key, native[key], TINY)
        )
        assert planned == produced, f"{key}: planned {planned}, produced {produced}"
    print(f"round trip through the upstream converter: {len(native)} native keys ok", file=sys.stderr)


def build_inputs():
    """One packed sequence: `[text | keyframe condition | target audio | target video]`.

    Exercises all three modality tags (and one text row tagged as video, as a
    keyframe's vision block inside the text stream is), three distinct
    timesteps in one sequence, a non-contiguous video index set, and fractional
    and negative rotary positions.
    """
    gen = torch.Generator().manual_seed(SEED + 1)
    text_len, frames, audio_len = 5, 2, 4
    latent_h, latent_w = 4, 6
    _, ph, pw = TINY["patch_size"]
    grid_h, grid_w = latent_h // ph, latent_w // pw
    per_frame = grid_h * grid_w

    # The release's spatial grid: 32 * ((1 - r) / 2 + i * r / n), r = side / sqrt(area).
    area = (latent_h * latent_w) ** 0.5
    ratio_h, ratio_w = latent_h / area, latent_w / area
    hs = [32.0 * ((1.0 - ratio_h) / 2.0 + i * ratio_h / grid_h) for i in range(grid_h)]
    ws = [32.0 * ((1.0 - ratio_w) / 2.0 + j * ratio_w / grid_w) for j in range(grid_w)]
    frame_grid = [(h, w) for h in hs for w in ws]

    t0 = float(text_len)
    pos, tags, t_index = [], [], []
    video_idx, audio_idx, text_idx = [], [], []
    timesteps = [0.35, 0.62, 0.999]  # target video + text, target audio, condition rows

    def push(position, tag, t, index_list):
        index_list.append(len(pos))
        pos.append(position)
        tags.append(tag)
        t_index.append(t)

    for i in range(text_len):
        push((float(i), 0.0, 0.0), 0 if i == 2 else 1, 0, text_idx)
    for h, w in frame_grid:  # first-frame keyframe condition rows
        push((t0, h, w), 0, 2, video_idx)
    for channel in range(2):  # stereo, channel-major
        w = ws[0] if channel == 0 else ws[-1]
        for m in range(audio_len):
            push((t0 + m, 0.0, w), 2, 1, audio_idx)
    for k in range(frames):
        for h, w in frame_grid:
            push((t0 + k * 5.0 / 3.0, h, w), 0, 0, video_idx)

    patch_dim = TINY["in_channels"] * ph * pw
    video = torch.rand(1, len(video_idx), patch_dim, generator=gen) * 2 - 1
    audio = torch.rand(1, len(audio_idx), TINY["audio_in_channels"], generator=gen) * 2 - 1
    text = torch.randn(1, len(text_idx), TINY["text_dim"], generator=gen)
    assert len({len(video_idx), len(audio_idx), len(text_idx)}) == 3
    assert per_frame * (frames + 1) == len(video_idx)
    return dict(
        video=video,
        audio=audio,
        text=text,
        timesteps=torch.tensor(timesteps, dtype=torch.float32),
        timestep_indices=torch.tensor(t_index),
        token_tags=torch.tensor(tags),
        # Built in float64 like the release, handed over in float32 as the model reads it.
        position_ids=torch.tensor(pos, dtype=torch.float64).to(torch.float32),
        video_indices=torch.tensor(video_idx),
        audio_indices=torch.tensor(audio_idx),
        text_indices=torch.tensor(text_idx),
    )


def staged_forward(model, inp):
    """The real forward, with the stages captured by hooks on the real modules."""
    stages = {}

    def grab(name):
        def hook(_m, _i, out):
            stages[name] = out.detach().clone()

        return hook

    def grab_input(name):
        def hook(_m, args):
            stages[name] = args[0].detach().clone()

        return hook

    block0 = model.transformer_blocks[0]
    handles = [
        model.token_refiner.register_forward_hook(grab("after_refiner")),
        block0.register_forward_pre_hook(grab_input("after_scatter")),
        model.time_embedder.register_forward_hook(grab("temb")),
        block0.register_forward_hook(grab("after_block0")),
        model.norm_out.register_forward_hook(grab("after_norm_out")),
    ]
    try:
        with torch.no_grad():
            video_out, audio_out = model(
                hidden_states=inp["video"],
                audio_hidden_states=inp["audio"],
                encoder_hidden_states=inp["text"],
                timestep=inp["timesteps"],
                timestep_indices=inp["timestep_indices"],
                token_tags=inp["token_tags"],
                position_ids=inp["position_ids"],
                video_indices=inp["video_indices"],
                audio_indices=inp["audio_indices"],
                text_indices=inp["text_indices"],
                return_dict=False,
            )
    finally:
        for h in handles:
            h.remove()
    stages["video_out"] = video_out
    stages["audio_out"] = audio_out
    return stages


def modulations(model, inp):
    """Every AdaLN projection's output for the fixture timesteps, concatenated."""
    out = []
    handles = [
        block.adaln_proj.linear.register_forward_hook(lambda _m, _i, o: out.append(o.detach().flatten()))
        for block in model.transformer_blocks
    ]
    handles.append(
        model.norm_out.linear.register_forward_hook(lambda _m, _i, o: out.append(o.detach().flatten()))
    )
    try:
        staged_forward(model, inp)
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out)


class CurveTable(torch.nn.Module):
    """The pruned form's stand-in for the timestep MLP: interpolate the table."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        # The model reads `time_embedder.linear_1.weight.dtype` to cast its input.
        self.linear_1 = torch.nn.Linear(1, 1).to(table.dtype)

    def forward(self, t):
        rows = self.table.shape[0]
        pos = t.to(torch.float32).clamp(0.0, 1.0) * (rows - 1)
        i0 = pos.floor().long().clamp(max=rows - 2)
        return torch.lerp(self.table[i0], self.table[i0 + 1], (pos - i0).unsqueeze(1))


class FoldedModulation(torch.nn.Module):
    """A block's AdaLN projection on curve coordinates: no SiLU."""

    def __init__(self, weight, bias, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.linear.weight.copy_(weight)
            self.linear.bias.copy_(bias)

    def forward(self, coords):
        return self.linear(coords).view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class FoldedNormOut(torch.nn.Module):
    """The final layer's modulated norm on curve coordinates: no SiLU."""

    def __init__(self, norm, weight, bias):
        super().__init__()
        self.norm = norm
        self.linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.linear.weight.copy_(weight)
            self.linear.bias.copy_(bias)

    def forward(self, hidden_states, coords, timestep_indices):
        shift, scale = self.linear(coords).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


def fold(model, native):
    """Derive the pruned-form tensors from the full model. Returns (native_pruned, stats)."""
    grid = torch.linspace(0.0, 1.0, PRUNED_GRID, dtype=torch.float64).to(torch.float32)
    with torch.no_grad():
        curve = torch.nn.functional.silu(model.time_embedder(model.time_proj(grid))).double()
    mean = curve.mean(dim=0)
    u, s, vh = torch.linalg.svd(curve - mean, full_matrices=False)
    k = PRUNED_RANK
    table = u[:, :k] * s[:k]
    basis = vh[:k]
    residual = curve - mean - table @ basis

    pruned = {key: t for key, t in native.items() if not key.startswith("time_embedder.")}
    pruned["adaln_t_table"] = table.float().contiguous()
    for key in [key for key in native if key.endswith("adaln_proj.linear.weight")]:
        bias_key = key.removesuffix("weight") + "bias"
        weight = native[key].double()
        pruned[key] = (weight @ basis.T).float().contiguous()
        pruned[bias_key] = (native[bias_key].double() + weight @ mean).float().contiguous()
    stats = dict(
        grid=PRUNED_GRID,
        rank=k,
        singular_values=[float(x) for x in s[: k + 4]],
        retained_energy=float((s[:k] ** 2).sum() / (s**2).sum()),
        curve_relative_rms_residual=float(residual.norm() / curve.norm()),
    )
    return pruned, stats


def pruned_model(model, pruned):
    """The same diffusers model with only the modulation replaced by the folded tensors."""
    m = copy.deepcopy(model)
    m.time_proj = torch.nn.Identity()
    m.time_embedder = CurveTable(pruned["adaln_t_table"])
    hidden = TINY["hidden_size"]
    for i, block in enumerate(m.transformer_blocks):
        block.adaln_proj = FoldedModulation(
            pruned[f"blocks.{i}.adaln_proj.linear.weight"],
            pruned[f"blocks.{i}.adaln_proj.linear.bias"],
            hidden,
        )
    m.norm_out = FoldedNormOut(
        m.norm_out.norm,
        pruned["final_layer.adaln_proj.linear.weight"],
        pruned["final_layer.adaln_proj.linear.bias"],
    )
    return m.eval()


def on_host_dtype(key):
    """The dtype the on-host pruned checkpoint stores a float tensor in."""
    if ".adaln_proj.linear." in key:
        return torch.float16
    norm = key.endswith(("norm.weight", "norm1.weight", "norm2.weight"))
    if norm or key.startswith(("token_refiner.", "condition_proj.")):
        return torch.bfloat16
    return torch.float32


def to_on_host(pruned):
    """The pruned state in the layout of the ComfyUI int8 ConvRot checkpoint.

    Returns the tensors and the facts the Rust test checks the file against.
    """
    from comfy_kitchen.tensor import QuantizedTensor

    marker = json.dumps(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP}
    ).encode("utf-8")
    quantized = {
        f"blocks.{i}.{site}.weight" for i in range(TINY["num_layers"]) for site in CONVROT_SITES
    }
    out = {}
    for key, tensor in pruned.items():
        if key not in quantized:
            out[key] = tensor.to(on_host_dtype(key)).contiguous()
            continue
        site = key.removesuffix(".weight")
        layer = QuantizedTensor.from_float(
            tensor.float(),
            "TensorWiseINT8Layout",
            per_channel=True,
            convrot=True,
            convrot_groupsize=CONVROT_GROUP,
        ).state_dict(key)
        assert set(layer) == {key, f"{key}_scale"}, sorted(layer)
        assert layer[key].dtype == torch.int8 and layer[key].shape == tensor.shape
        assert layer[f"{key}_scale"].dtype == torch.float32
        assert tuple(layer[f"{key}_scale"].shape) == (tensor.shape[0], 1)
        out.update(layer)
        out[f"{site}.comfy_quant"] = torch.tensor(list(marker), dtype=torch.uint8)
    assert len(quantized & set(pruned)) == len(quantized), "a quantized site is not in the model"

    dtypes = {}
    for tensor in out.values():
        name = str(tensor.dtype).removeprefix("torch.")
        dtypes[name] = dtypes.get(name, 0) + 1
    facts = {
        "comfy_kitchen": COMFY_KITCHEN,
        "group_size": CONVROT_GROUP,
        "layers": len(quantized),
        "tensors": len(out),
        "dtypes": dict(sorted(dtypes.items())),
    }
    return out, facts


def floats(tensor):
    """Row-major values as the shortest decimals that round-trip in float32."""
    return [float(str(x)) for x in np.asarray(tensor.detach().float(), dtype=np.float32).ravel()]


def dump(path, tensors, extra):
    golden = dict(extra)
    for name, tensor in tensors.items():
        golden[name] = floats(tensor)
        golden[f"{name}_shape"] = list(tensor.shape)
    with open(path, "w") as f:
        json.dump(golden, f)
    print(f"golden written to {path} ({os.path.getsize(path)} bytes)", file=sys.stderr)


def save(out_dir, name, state):
    from safetensors.torch import save_file

    save_dir = os.path.join(out_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "model.safetensors")
    save_file(state, path)
    print(f"{name}: {len(state)} tensors, {os.path.getsize(path)} bytes", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="crates/loractl-core/tests/fixtures")
    args = parser.parse_args()
    torch.manual_seed(SEED)

    import diffusers

    provenance = {
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }

    model = build_model()
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    native = to_native(sd, model.rope.inv_freq.detach().clone())
    check_round_trip(native, sd)
    save(args.out, "tiny-h3-dit", native)

    inp = build_inputs()
    full = staged_forward(model, inp)
    layout = {
        "timesteps": floats(inp["timesteps"]),
        "timestep_indices": inp["timestep_indices"].tolist(),
        "token_tags": inp["token_tags"].tolist(),
        "video_indices": inp["video_indices"].tolist(),
        "audio_indices": inp["audio_indices"].tolist(),
        "text_indices": inp["text_indices"].tolist(),
    }
    dump(
        os.path.join(args.out, "h3_dit_tiny_golden.json"),
        {
            "video": inp["video"],
            "audio": inp["audio"],
            "text": inp["text"],
            "position_ids": inp["position_ids"],
            "rope_inv_freq": model.rope.inv_freq,
            **full,
        },
        {
            "config": TINY,
            **layout,
            "diffusers_commit": DIFFUSERS_COMMIT,
            "safetensors_keys": sorted(native),
            "provenance": provenance,
        },
    )

    pruned, stats = fold(model, native)
    save(args.out, "tiny-h3-dit-pruned", pruned)

    installed = importlib.metadata.version("comfy-kitchen")
    assert installed == COMFY_KITCHEN, installed
    on_host, facts = to_on_host(pruned)
    save(args.out, "tiny-h3-dit-convrot", on_host)
    with open(os.path.join(args.out, "tiny-h3-dit-convrot", "golden.json"), "w") as f:
        json.dump(facts, f)
        f.write("\n")
    print(f"on-host layout: {facts}", file=sys.stderr)
    folded = pruned_model(model, pruned)
    stages = staged_forward(folded, inp)
    stats["modulation_max_abs_diff"] = float(
        (modulations(model, inp) - modulations(folded, inp)).abs().max()
    )
    stats["output_max_abs_diff"] = float(
        max(
            (full["video_out"] - stages["video_out"]).abs().max(),
            (full["audio_out"] - stages["audio_out"]).abs().max(),
        )
    )
    print(f"fold: {stats}", file=sys.stderr)
    dump(
        os.path.join(args.out, "h3_dit_pruned_golden.json"),
        {
            # `temb` is what the AdaLN projections consume: the interpolated curve coordinates.
            name: stages[name]
            for name in ("temb", "after_block0", "after_norm_out", "video_out", "audio_out")
        },
        {
            "fold": stats,
            "diffusers_commit": DIFFUSERS_COMMIT,
            "safetensors_keys": sorted(pruned),
            "provenance": provenance,
        },
    )


if __name__ == "__main__":
    main()

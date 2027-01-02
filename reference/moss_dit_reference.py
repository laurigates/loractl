# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "einops==0.8.1", "safetensors", "numpy"]
# ///
"""MOSS-Image denoiser reference for loractl (issue #236).

Builds the OFFICIAL `MOSSImageTransformer` at a tiny config with seeded random
weights and writes, under `--out`:

  tiny-moss-dit/model.safetensors   its state dict, bf16 like the release, with
                                    separate q/k/v and the `rope.bands` buffer
  tiny-moss-dit/golden.safetensors  inputs, staged activations of both samples,
                                    and LoRA factors with their gradients

Every number in the golden is computed in f32 from the bf16-rounded weights.

ComfyUI's port runs on the same weights, once with separate q/k/v and once with
`proj.qkv = cat(q, k, v)`, and has to agree with the official output. That pins
the row order of the fused layout. See `moss_upstream.py` for what is stubbed.

Usage: just moss-dit-reference
"""

import argparse
import json
import platform
from pathlib import Path

import torch
from safetensors.torch import save_file

from moss_upstream import comfy_model, official_model, operations

# Must match MossDitConfig::tiny(). The widths differ from each other, so that
# one derived from the wrong field fails. 64, 96 and 192 are multiples of the
# 32-wide quantization block; text_dim and freq_dim are not.
TINY = dict(
    dim=64,
    ffn_dim=96,
    num_heads=2,
    num_layers=3,
    text_dim=40,
    freq_dim=16,
    latent_channels=12,
    rope_base=10000.0,
)
GRID = (3, 4)  # an odd and an even side: the centred coordinates differ in kind
TEXT_LENS = (5, 3)
SIGMAS = (0.3, 0.85)
RANK, ALPHA = 2, 3.0


def build(module):
    torch.manual_seed(236)
    model = module.MOSSImageTransformer(**TINY, operations=operations())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)  # all-ones weights would hide a swapped norm
            elif "ffn_up" in name or "ffn_gate" in name:
                p.mul_(8.0)  # into the range where SiTU saturates
        model.rope.bands.copy_(model.rope._default_bands("cpu"))
        for p in [*model.parameters(), *model.buffers()]:
            p.copy_(p.to(torch.bfloat16).float())
    return model.eval()


def staged(model, latent, t, context, mask):
    """The output, and each sample's activations. The official forward runs the
    samples one after the other, so a hook sees sample 0, then sample 1."""
    seen = {}

    def grab(name):
        def hook(_module, _inputs, out):
            seen.setdefault(name, []).append(out.detach().clone())

        return hook

    handles = [
        model.time_embedding.register_forward_hook(grab("time")),
        model.shared_block_modulation.register_forward_hook(grab("modulation")),
        model.video_embedder.register_forward_hook(grab("image")),
        model.text_embedder.register_forward_hook(grab("text")),
        model.layers[0].register_forward_hook(grab("layer0")),
        model.layers[-1].register_forward_hook(grab("layer_last")),
    ]
    with torch.no_grad():
        out = model(latent, t, context, attention_mask=mask)
    for h in handles:
        h.remove()
    stages = {"time": seen.pop("time")[0], "modulation": seen.pop("modulation")[0]}
    for name, parts in seen.items():
        for i, part in enumerate(parts):
            stages[f"{name}.{i}"] = part
    return out, stages


def check_comfy_port(official, latent, sigma, context, want):
    """ComfyUI's port, both layouts, one sample at a time (it has no text mask)."""
    module = comfy_model()
    kwargs = {k: v for k, v in TINY.items() if k not in ("freq_dim", "rope_base")}
    if TINY["freq_dim"] != 256:
        # The port hard-codes freq_dim 256.
        real = module.timestep_embedding
        module.timestep_embedding = lambda t, _dim: real(t, TINY["freq_dim"])
    split = {k: v for k, v in official.state_dict().items() if k != "rope.bands"}
    fused = dict(split)
    for i in range(TINY["num_layers"]):
        rows = [fused.pop(f"layers.{i}.proj.{p}.weight") for p in "qkv"]
        fused[f"layers.{i}.proj.qkv.weight"] = torch.cat(rows, 0)
    for state, is_fused in ((split, False), (fused, True)):
        port = module.MOSSImage(**kwargs, fused_qkv=is_fused, operations=operations())
        if TINY["freq_dim"] != 256:
            port.time_embedding[0] = torch.nn.Linear(TINY["freq_dim"], TINY["dim"])
        port.load_state_dict(state, strict=True)
        for i, n in enumerate(TEXT_LENS):
            with torch.no_grad():
                got = port(latent[i : i + 1], sigma[i : i + 1], context[i : i + 1, :n])
            diff = (got - want[i : i + 1]).abs().max().item()
            print(f"ComfyUI port, fused_qkv={is_fused}, sample {i}: max|d| = {diff:.2e}")
            if not diff < 2e-5:
                raise SystemExit("FAIL: ComfyUI's port disagrees with the official model")


def site_names():
    """Every injectable site, in MossDitConfig::injectable_sites order."""
    names = [
        f"layers.{i}.proj.{p}"
        for i in range(TINY["num_layers"])
        for p in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    ]
    names.append("text_embedder.proj")
    names += [
        f"text_embedder.blocks.{i}.{p}"
        for i in range(2)
        for p in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down")
    ]
    return names


def lora_gradients(model, latent, t, context, mask, target):
    """Autograd gradients of a LoRA on every site, attached by forward hooks."""
    gen = torch.Generator().manual_seed(7)
    modules = dict(model.named_modules())
    factors, handles = {}, []
    for name in site_names():
        linear = modules[name]
        down = torch.randn(RANK, linear.in_features, generator=gen) * 0.1
        up = torch.randn(linear.out_features, RANK, generator=gen) * 0.1
        factors[name] = (down.requires_grad_(), up.requires_grad_())

        def hook(_module, inputs, out, f=factors[name]):
            return out + ALPHA / RANK * (inputs[0] @ f[0].T @ f[1].T)

        handles.append(linear.register_forward_hook(hook))
    out = model(latent, t, context, attention_mask=mask)
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()
    for h in handles:
        h.remove()
    tensors = {"lora.output": out.detach(), "lora.loss": loss.detach().reshape(1)}
    for name, (down, up) in factors.items():
        tensors[f"lora.{name}.down"] = down.detach()
        tensors[f"lora.{name}.up"] = up.detach()
        tensors[f"lora.{name}.down_grad"] = down.grad
        tensors[f"lora.{name}.up_grad"] = up.grad
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/fixtures")
    args = parser.parse_args()

    module = official_model()
    model = build(module)
    model.requires_grad_(False)

    gen = torch.Generator().manual_seed(42)
    batch, steps = len(TEXT_LENS), max(TEXT_LENS)
    latent = torch.randn(batch, TINY["latent_channels"], *GRID, generator=gen)
    context = torch.randn(batch, steps, TINY["text_dim"], generator=gen)
    target = torch.randn(latent.shape, generator=gen)
    mask = torch.zeros(batch, steps, dtype=torch.long)
    for i, n in enumerate(TEXT_LENS):
        mask[i, :n] = 1
    sigma = torch.tensor(SIGMAS)
    t = sigma * 1000

    output, stages = staged(model, latent, t, context, mask)
    check_comfy_port(model, latent, sigma, context, output)

    # SiTU alone, over inputs far into both caps.
    grid = torch.tensor([-300.0, -40.0, -6.0, -0.7, 0.0, 0.3, 5.0, 33.0, 200.0])
    hidden, gate = (g.flatten() for g in torch.meshgrid(grid, grid, indexing="ij"))
    half = TINY["freq_dim"] // 2
    freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = t.double()[:, None] * freq

    tensors = {
        "latent": latent,
        "context": context,
        "sigma": sigma,
        "target": target,
        "output": output,
        "sinusoid": torch.cat((phase.cos(), phase.sin()), -1).float(),
        "rope.0": model.rope(*GRID, TEXT_LENS[0], "cpu")[0],
        "rope.1": model.rope(*GRID, TEXT_LENS[1], "cpu")[0],
        "situ.hidden": hidden,
        "situ.gate": gate,
        "situ.out": module._situ(hidden, gate),
        **stages,
        **lora_gradients(model, latent, t, context, mask, target),
    }
    meta = {
        "config": json.dumps(TINY),
        "text_lens": json.dumps(TEXT_LENS),
        "lora_alpha": json.dumps(ALPHA),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }
    dest = args.out / "tiny-moss-dit"
    dest.mkdir(parents=True, exist_ok=True)
    weights = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(weights, dest / "model.safetensors")
    save_file(
        {k: v.contiguous().clone() for k, v in tensors.items()},
        dest / "golden.safetensors",
        metadata=meta,
    )
    for f in sorted(dest.iterdir()):
        print(f"wrote {f} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "einops==0.8.1", "safetensors", "numpy"]
# ///
"""The tiny MOSS-Image bundle and a whole-step training reference (issue #236).

Builds the OFFICIAL `MOSSImageTransformer` with seeded random weights, at the
widths of the tiny FLUX.2 VAE (`tiny-flux2-vae`, 16 packed channels) and the
tiny Qwen3.5 text encoder (`tiny-qwen35`, 32 wide), and writes under `--out`:

  tiny-moss-image/transformer/   its state dict the way the official repo ships
                                 it: bf16, in shards with an index
  tiny-moss-image/golden.safetensors
                                 a LoRA trained by PyTorch: the inputs of every
                                 step, its loss, and the factors before the first
                                 and after every step

The step is the trainer's: `x_t = (1 - s) * x0 + s * noise`, MSE against
`noise - x0` over the whole batch, AdamW on the factors only. Timesteps and noise
are drawn here and stored, so nothing in the comparison is random. The captions
of a batch have unequal lengths. Every number is computed in f32 from the
bf16-rounded weights.

See `moss_upstream.py` for where the class comes from and what is stubbed.

Usage: just moss-image-train-reference
"""

import argparse
import json
import platform
from pathlib import Path

import torch
from safetensors.torch import save_file

import moss_dit_reference as dit
from moss_upstream import official_model

# Must match MossDitConfig::tiny_bundle().
TINY = {**dit.TINY, "text_dim": 32, "latent_channels": 16}
GRID = (2, 3)  # the latent of a 48x32 image
TEXT_LENS = (5, 3)
RANK, ALPHA = 4, 8.0
STEPS = 4
# burn's AdamW defaults, which the trainer keeps, with torch's own update rule.
ADAMW = dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-5, weight_decay=0.01)


def block_sites():
    """MossDitConfig::injectable_sites, those DEFAULT_TARGETS selects."""
    return [name for name in dit.site_names() if name.startswith("layers.")]


def attach(model, gen):
    """A LoRA on every block projection: `down` random, `up` zero."""
    modules = dict(model.named_modules())
    factors = {}
    for name in block_sites():
        linear = modules[name]
        down = torch.randn(RANK, linear.in_features, generator=gen) * 0.1
        up = torch.zeros(linear.out_features, RANK)
        factors[name] = (down.requires_grad_(), up.requires_grad_())

        def hook(_module, inputs, out, f=factors[name]):
            return out + ALPHA / RANK * (inputs[0] @ f[0].T @ f[1].T)

        linear.register_forward_hook(hook)
    return factors


def train(model):
    gen = torch.Generator().manual_seed(16)
    factors = attach(model, gen)
    flat = [f for pair in factors.values() for f in pair]
    optimizer = torch.optim.AdamW(flat, **ADAMW)

    batch, longest = len(TEXT_LENS), max(TEXT_LENS)
    latent = torch.randn(batch, TINY["latent_channels"], *GRID, generator=gen)
    context = torch.randn(batch, longest, TINY["text_dim"], generator=gen)
    mask = torch.zeros(batch, longest, dtype=torch.long)
    for i, n in enumerate(TEXT_LENS):
        mask[i, :n] = 1
        context[i, n:] = 0  # how the trainer pads
    sigma = torch.rand(STEPS, batch, generator=gen) * 0.8 + 0.1
    noise = torch.randn(STEPS, *latent.shape, generator=gen)

    tensors = {"latent": latent, "context": context, "sigma": sigma, "noise": noise}

    def record(when):
        for name, (down, up) in factors.items():
            tensors[f"{when}.{name}.down"] = down.detach().clone()
            tensors[f"{when}.{name}.up"] = up.detach().clone()

    record("init")
    losses = []
    for step in range(STEPS):
        s = sigma[step].reshape(-1, 1, 1, 1)
        noisy = (1 - s) * latent + s * noise[step]
        out = model(noisy, sigma[step] * 1000, context, attention_mask=mask)
        loss = torch.nn.functional.mse_loss(out, noise[step] - latent)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        record(f"step{step + 1}")
    print("losses:", losses)
    tensors["loss"] = torch.tensor(losses)
    return tensors


def save_sharded(state, folder):
    """Two shards and an index, named as diffusers names them."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = "diffusion_pytorch_model"
    names = sorted(state)
    parts = [names[: len(names) // 2], names[len(names) // 2 :]]
    weight_map = {}
    for i, part in enumerate(parts, 1):
        file = f"{stem}-{i:05d}-of-{len(parts):05d}.safetensors"
        save_file({n: state[n] for n in part}, folder / file)
        weight_map.update(dict.fromkeys(part, file))
    size = sum(t.numel() * t.element_size() for t in state.values())
    index = {"metadata": {"total_size": size}, "weight_map": weight_map}
    path = folder / f"{stem}.safetensors.index.json"
    path.write_text(json.dumps(index, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/fixtures")
    args = parser.parse_args()

    dit.TINY = TINY  # what dit.build and dit.site_names read
    model = dit.build(official_model())
    model.requires_grad_(False)
    dest = args.out / "tiny-moss-image"
    state = {
        k: v.to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()
    }
    save_sharded(state, dest / "transformer")
    meta = {
        "config": json.dumps(TINY),
        "text_lens": json.dumps(TEXT_LENS),
        "rank": json.dumps(RANK),
        "alpha": json.dumps(ALPHA),
        "adamw": json.dumps(ADAMW),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }
    tensors = {k: v.contiguous().clone() for k, v in train(model).items()}
    save_file(tensors, dest / "golden.safetensors", metadata=meta)
    for f in sorted(dest.rglob("*")):
        if f.is_file():
            print(f"wrote {f} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

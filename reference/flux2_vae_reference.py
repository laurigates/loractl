# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.16.0",
#   "diffusers==0.44.0",
#   "transformers==5.27.1",
#   "einops==0.8.1",
#   "safetensors",
#   "numpy",
# ]
# ///
"""FLUX.2 VAE encode reference for loractl (issue #238).

Two upstream implementations define this encoder, and both run here:

- diffusers `AutoencoderKLFlux2`. Its `encode` stops at the 32-channel posterior;
  the 2x2 packing and the batch-norm latent normalisation are in `Flux2Pipeline`
  (`_patchify_latents`, `_encode_vae_image`).
- Black Forest Labs' `AutoEncoder`, fetched at a pinned commit and checked
  against a sha256. Its `encode` does all of it. It keeps `quant_conv` INSIDE the
  encoder (`encoder.quant_conv.*`) where diffusers has it at the top level.

Default (tiny) mode builds a seeded `AutoencoderKLFlux2` at a tiny config and
writes:

  tiny-flux2-vae/diffusers.safetensors  its weights, diffusers keys
  tiny-flux2-vae/bfl.safetensors        the same weights, BFL keys
  tiny-flux2-vae/golden.safetensors     the input and the staged activations
  flux2_vae_keys.json                   every key and shape of both real-size
                                        models (built on the meta device)

BFL hardcodes 32 norm groups, so its class cannot hold the tiny weights. The
renaming is proven instead on a 32-group model: the renamed weights must load
strictly into BFL's class, and its `encode` must equal the diffusers pipeline's.

--real mode downloads Comfy-Org/MOSS-Image's two VAE files, loads each strictly
into the upstream class of its layout, requires the encoders to be identical, and
writes the golden for `just test-flux2-vae-real`. Its output is gitignored.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import types
import urllib.request
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from safetensors.torch import load_file, save_file

BFL_COMMIT = "50fe5162777813d869182b139e83b10743caef15"
BFL_URL = (
    "https://raw.githubusercontent.com/black-forest-labs/flux2/"
    f"{BFL_COMMIT}/src/flux2/autoencoder.py"
)
BFL_SHA256 = "bb578f78d097a88f6e7e8aa01032c10f55659729b85203ae2d5852a7889ac96a"

# Must match Flux2VaeConfig::tiny(). Four stages like the real model, with and
# without a conv_shortcut. The decoder is as small as it can be: it is in the
# files only so that the loader has decoder tensors to ignore.
TINY_CFG = dict(
    block_out_channels=(8, 16, 16, 16),
    decoder_block_out_channels=(4, 4, 4, 4),
    layers_per_block=2,
    latent_channels=4,
    norm_num_groups=4,
)
# Not square, so a height/width swap cannot pass.
TINY_IMAGE = (2, 3, 32, 48)
REAL_IMAGE = (1, 3, 64, 96)

REAL_REPO = "Comfy-Org/MOSS-Image"
REAL_DIFFUSERS = "vae/flux2-vae_small.safetensors"
REAL_BFL = "vae/flux2-vae.safetensors"
SMALL_DECODER = (96, 192, 384, 384)


def bfl_module() -> types.ModuleType:
    with urllib.request.urlopen(BFL_URL) as r:
        source = r.read()
    digest = hashlib.sha256(source).hexdigest()
    if digest != BFL_SHA256:
        raise SystemExit(f"FAIL: {BFL_URL} has sha256 {digest}, expected {BFL_SHA256}")
    module = types.ModuleType("bfl_autoencoder")
    sys.modules[module.__name__] = module  # @dataclass looks its module up here
    exec(compile(source, BFL_URL, "exec"), module.__dict__)
    return module


def to_bfl(state: dict, stages: int = 4) -> dict:
    """Rename diffusers keys to BFL's. Strict loading into BFL's class proves it."""
    rules = [
        (r"^quant_conv\.", "encoder.quant_conv."),
        (r"^post_quant_conv\.", "decoder.post_quant_conv."),
        (r"down_blocks\.(\d+)\.resnets\.", r"down.\1.block."),
        (r"down_blocks\.(\d+)\.downsamplers\.0\.", r"down.\1.downsample."),
        (r"mid_block\.resnets\.0\.", "mid.block_1."),
        (r"mid_block\.resnets\.1\.", "mid.block_2."),
        (r"mid_block\.attentions\.0\.group_norm\.", "mid.attn_1.norm."),
        (r"mid_block\.attentions\.0\.to_([qkv])\.", r"mid.attn_1.\1."),
        (r"mid_block\.attentions\.0\.to_out\.0\.", "mid.attn_1.proj_out."),
        (r"conv_shortcut", "nin_shortcut"),
        (r"conv_norm_out", "norm_out"),
    ]
    out = {}
    for key, tensor in state.items():
        name = key
        for pattern, replacement in rules:
            name = re.sub(pattern, replacement, name)
        # The decoder's stages count from the finest in BFL, the coarsest in diffusers.
        name = re.sub(
            r"up_blocks\.(\d+)\.(resnets|upsamplers\.0)\.",
            lambda m: f"up.{stages - 1 - int(m[1])}."
            + ("block." if m[2] == "resnets" else "upsample."),
            name,
        )
        if ".attn_1." in name and name.endswith(".weight") and tensor.ndim == 2:
            tensor = tensor[:, :, None, None]
        out[name] = tensor.contiguous()
    return out


@torch.no_grad()
def staged_encode(vae: AutoencoderKLFlux2, x: torch.Tensor) -> dict:
    """diffusers' encode, then the packing and normalisation of Flux2Pipeline."""
    stages = {"input": x}

    def grab(name):
        def hook(_module, inputs, output):
            if name == "after_mid":
                stages["after_down"] = inputs[0].clone()
            stages[name] = output.clone()

        return hook

    handles = [
        vae.encoder.conv_in.register_forward_hook(grab("after_conv_in")),
        vae.encoder.mid_block.register_forward_hook(grab("after_mid")),
    ]
    try:
        posterior = vae.encode(x).latent_dist
    finally:
        for handle in handles:
            handle.remove()
    stages["moments"] = posterior.parameters
    stages["latent_mode"] = posterior.mode()
    stages["packed"] = Flux2Pipeline._patchify_latents(stages["latent_mode"])
    # The pipeline's own method, which repeats the steps above and normalises.
    pipe = types.SimpleNamespace(
        vae=vae, _patchify_latents=Flux2Pipeline._patchify_latents
    )
    stages["latent"] = Flux2Pipeline._encode_vae_image(pipe, x, generator=None)
    return {k: v.contiguous().clone() for k, v in stages.items()}


def seed_statistics(vae: AutoencoderKLFlux2) -> None:
    """Distinct per-channel statistics, with variances small enough for the
    batch-norm epsilon (1e-4) to matter."""
    n = vae.bn.running_mean.numel()
    vae.bn.running_mean.copy_(torch.randn(n))
    vae.bn.running_var.copy_(10 ** (torch.rand(n) * 3.0 - 2.5))


def prove_renaming(bfl: types.ModuleType) -> None:
    """BFL's class, strictly loaded with renamed diffusers weights, encodes the same."""
    vae = AutoencoderKLFlux2(
        block_out_channels=(32, 64, 64, 64), latent_channels=4, layers_per_block=2
    ).eval()
    seed_statistics(vae)
    ae = bfl.AutoEncoder(bfl.AutoEncoderParams(ch=32, ch_mult=[1, 2, 2, 2], z_channels=4))
    ae.load_state_dict(to_bfl(vae.state_dict()), strict=True)
    x = torch.rand(TINY_IMAGE) * 2.0 - 1.0
    want = staged_encode(vae, x)["latent"]
    with torch.no_grad():
        got = ae.eval().encode(x)
    diff = (got - want).abs().max().item()
    print(f"BFL encode vs diffusers: max|d| = {diff:e}", file=sys.stderr)
    if got.shape != want.shape or diff > 1e-4:
        raise SystemExit("FAIL: BFL's encode differs from the diffusers pipeline's")


def key_contract(bfl: types.ModuleType) -> dict:
    with torch.device("meta"):
        models = {
            "diffusers": AutoencoderKLFlux2(),
            "bfl": bfl.AutoEncoder(bfl.AutoEncoderParams()),
        }
    return {
        name: {k: list(t.shape) for k, t in model.state_dict().items()}
        for name, model in models.items()
    }


def tiny(out: Path) -> None:
    bfl = bfl_module()
    torch.manual_seed(238)
    prove_renaming(bfl)

    vae = AutoencoderKLFlux2(**TINY_CFG).eval()
    seed_statistics(vae)
    directory = out / "tiny-flux2-vae"
    directory.mkdir(parents=True, exist_ok=True)
    save_file(vae.state_dict(), directory / "diffusers.safetensors")
    save_file(to_bfl(vae.state_dict()), directory / "bfl.safetensors")
    x = torch.rand(TINY_IMAGE) * 2.0 - 1.0
    save_file(staged_encode(vae, x), directory / "golden.safetensors")

    contract = {"diffusers_version": "0.44.0", "bfl_commit": BFL_COMMIT}
    contract |= key_contract(bfl)
    (out / "flux2_vae_keys.json").write_text(json.dumps(contract) + "\n")


def real(out: Path) -> None:
    from huggingface_hub import hf_hub_download

    bfl = bfl_module()
    directory = out / "flux2-vae-real"
    directory.mkdir(parents=True, exist_ok=True)
    states = {}
    for layout, name in (("diffusers", REAL_DIFFUSERS), ("bfl", REAL_BFL)):
        path = directory / f"{layout}.safetensors"
        shutil.copyfile(hf_hub_download(REAL_REPO, name), path)
        states[layout] = load_file(path)
        quant = [k for k in states[layout] if "quant_conv" in k]
        print(f"{name}: quant convs {quant}", file=sys.stderr)

    # Strict: a file without its encoder's quant_conv fails here.
    vae = AutoencoderKLFlux2(decoder_block_out_channels=SMALL_DECODER).eval()
    vae.load_state_dict(states["diffusers"], strict=True)
    ae = bfl.AutoEncoder(bfl.AutoEncoderParams()).eval()
    ae.load_state_dict(states["bfl"], strict=True)

    for key, want in to_bfl(states["diffusers"]).items():
        if key.startswith(("encoder.", "bn.running_")) and not torch.equal(
            want, states["bfl"][key]
        ):
            raise SystemExit(f"FAIL: {key} differs between the two files")

    torch.manual_seed(238)
    x = torch.rand(REAL_IMAGE) * 2.0 - 1.0
    save_file(staged_encode(vae, x), directory / "golden.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/fixtures")
    parser.add_argument(
        "--real", action="store_true", help="use the real VAE files (downloads them)"
    )
    args = parser.parse_args()
    (real if args.real else tiny)(args.out)


if __name__ == "__main__":
    main()

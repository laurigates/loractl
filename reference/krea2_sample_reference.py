# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.*", "einops", "safetensors", "numpy", "pillow"]
# ///
"""Krea 2 sampler golden for loractl's in-training previews (issue #221).

Runs the OFFICIAL `sampling.py::sample` from `krea-ai/krea-2`, at the commit
`mmdit_reference.py` pins, over the checked-in `tiny-mmdit` weights: the
schedule, the Euler loop, the guidance mix and the unpatchify are the
reference's own code. Two stand-ins replace what other goldens cover: the text
encoder hands back fixed conditioning, and the VAE only declares its geometry.

Two cases, the two ways Krea runs the model: Raw (guidance on, `mu` from the
image size) and Turbo (guidance off, `mu` pinned to 1.15). The image is not
square, so a height/width mix-up changes the result.

Run `mmdit_reference.py` first if the weights are to be regenerated.
"""

import argparse
import json
import os
import platform
import sys
import tempfile
import urllib.request

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch  # noqa: E402

from mmdit_reference import KREA2_COMMIT, KREA2_RAW, TINY, fetch_krea2  # noqa: E402

WIDTH, HEIGHT = 128, 64  # latent 8 x 16 -> 4 x 8 image tokens
STEPS = 4
TXTLEN = 6
CASES = {
    "raw": dict(guidance=3.5, mu=None),
    "turbo": dict(guidance=0.0, mu=1.15),
}


class Vae:
    """The Qwen-Image VAE's geometry at the tiny channel count."""

    compression = 8
    channels = TINY["channels"]

    def decode(self, latent):
        return torch.zeros(latent.shape[0], 3, HEIGHT, WIDTH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="crates/loractl-core/tests")
    args = parser.parse_args()
    torch.manual_seed(221)

    with tempfile.TemporaryDirectory() as tmp:
        mmdit = fetch_krea2(tmp)
        import sampling  # noqa: PLC0415  (fetch_krea2 put it on sys.path)
        from safetensors.torch import load_file  # noqa: PLC0415

        model = mmdit.SingleStreamDiT(mmdit.SingleMMDiTConfig(**TINY)).eval()
        weights = os.path.join(args.out, "fixtures/tiny-mmdit/model.safetensors")
        model.load_state_dict(load_file(weights), strict=True)

        def conditioning(live):
            mask = torch.arange(TXTLEN)[None] < live
            return torch.randn(1, TXTLEN, TINY["txtlayers"], TINY["txtdim"]), mask

        prompt, negative = conditioning(5), conditioning(2)

        # `sample` casts the latent to bf16 on its way into the decoder, so the
        # f32 one is taken where it is unpatchified. The noise is taken where it
        # is patchified.
        seen = {}
        rearrange = sampling.rearrange

        def spy(x, pattern, **axes):
            out = rearrange(x, pattern, **axes)
            if pattern.startswith("b c (h ph)"):
                seen["noise"] = x
            elif pattern.startswith("b (h w)"):
                seen["latent"] = out
            return out

        sampling.rearrange = spy

        cases = {}
        for name, case in CASES.items():
            sampling.sample(
                model,
                Vae(),
                lambda texts: negative if texts == [""] else prompt,
                ["a prompt"],
                device="cpu",
                dtype=torch.float32,
                width=WIDTH,
                height=HEIGHT,
                steps=STEPS,
                seed=7,
                **case,
            )
            image_tokens = (HEIGHT // 16) * (WIDTH // 16)
            cases[name] = {
                "guidance": case["guidance"],
                "timesteps": sampling.timesteps(
                    image_tokens, STEPS, 256, 6400, mu=case["mu"]
                ),
                "latent": seen["latent"].flatten().tolist(),
            }

    golden = {
        "krea2_commit": KREA2_COMMIT,
        "source": f"{KREA2_RAW}/sampling.py",
        "steps": STEPS,
        "noise": seen["noise"].flatten().tolist(),
        "noise_shape": list(seen["noise"].shape),
        "prompt": prompt[0].flatten().tolist(),
        "prompt_mask": prompt[1].float().flatten().tolist(),
        "negative": negative[0].flatten().tolist(),
        "negative_mask": negative[1].float().flatten().tolist(),
        "context_shape": list(prompt[0].shape),
        "cases": cases,
        "provenance": {
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    path = os.path.join(args.out, "golden/krea2_sample.json")
    with open(path, "w") as f:
        json.dump(golden, f)
    print(f"golden written to {path}", file=sys.stderr)


if __name__ == "__main__":
    main()

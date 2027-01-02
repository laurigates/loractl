# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "einops==0.8.1", "numpy", "scipy"]
# ///
"""Generate the flow conventions golden of MOSS-Image (issue #236).

Executes the pinned sources that define them and writes
`tests/golden/moss_flow.json`:

- ComfyUI: `ModelSamplingDiscreteFlow` with the `sampling_settings` of its
  `MOSSImage` config, whose `multiplier` is 1, and the port's
  `timestep_embedding`, whose `time_factor` is 1000. Together they have to give
  the official sinusoid at `1000 * sigma`. `CONST` gives the noising and the sign
  of the prediction.
- DiffSynth-Studio's `FlowMatchScheduler("MOSS-Image")` and KohakuMossTrainer's
  `noise_latents` have to give the same noisy latent and the same target.
- The timestep distributions: KohakuMossTrainer's sampler, which implements the
  technical report's, as quantiles of sigma.

Usage: just moss-flow-reference
"""

import argparse
import ast
import json
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import torch
from scipy.stats import norm

from moss_upstream import COMFY, DIFFSYNTH, KOHAKU, comfy_model, extract, fetch, run_source

SIGMAS = [0.001, 0.02, 0.3, 0.5, 0.95, 1.0]
PROBABILITIES = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def moss_sampling_settings():
    """The `sampling_settings` literal of ComfyUI's `MOSSImage` config."""
    source = fetch(COMFY + "comfy/supported_models.py")
    body = ast.parse(extract(source, "MOSSImage")).body[0].body
    for node in body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "sampling_settings":
            return ast.literal_eval(node.value)
    raise SystemExit("FAIL: MOSSImage has no sampling_settings")


def close(what, a, b, tol=1e-6):
    diff = (a - b).abs().max().item()
    print(f"{what}: max|d| = {diff:.1e}")
    if not diff <= tol:
        raise SystemExit(f"FAIL: {what} disagree")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default="crates/loractl-core/tests/golden")
    args = parser.parse_args()
    sigma = torch.tensor(SIGMAS)

    # The model's timestep input.
    embed = comfy_model().timestep_embedding
    sampling = run_source(
        "moss_comfy_sampling",
        extract(
            fetch(COMFY + "comfy/model_sampling.py"),
            "time_snr_shift",
            "reshape_sigma",
            "ModelSamplingDiscreteFlow",
            "CONST",
        ),
        torch=torch,
    )
    settings = moss_sampling_settings()
    flow = sampling.ModelSamplingDiscreteFlow(
        types.SimpleNamespace(sampling_settings=settings)
    )
    half = 128
    freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = (sigma * 1000).double()[:, None] * freq
    official = torch.cat((phase.cos(), phase.sin()), -1).float()
    close("sinusoids, ComfyUI in f32 and official in f64", embed(flow.timestep(sigma), 256), official, 1e-3)

    # The noising and the target.
    gen = torch.Generator().manual_seed(1)
    x0 = torch.randn(len(SIGMAS), 5, generator=gen)
    eps = torch.randn(len(SIGMAS), 5, generator=gen)
    const = sampling.CONST()
    noisy = const.noise_scaling(sigma, eps, x0)
    target = eps - x0
    close("ComfyUI's denoised latent and the data", const.calculate_denoised(sigma, target, noisy), x0)

    kohaku_flow = run_source(
        "moss_kohaku_flow",
        extract(fetch(KOHAKU + "src/kohakumoss/diffusion/objective/flow.py"), "noise_latents"),
        Tensor=torch.Tensor,
        SeqInfo=None,
    )
    rows = types.SimpleNamespace(seg_img=torch.arange(len(SIGMAS)))
    z, v = kohaku_flow.noise_latents(x0, eps, sigma, rows)
    close("KohakuMossTrainer's noisy latent", z, noisy)
    close("KohakuMossTrainer's target", v, target)

    scheduler_class = run_source(
        "moss_diffsynth_flow",
        extract(fetch(DIFFSYNTH + "diffsynth/diffusion/flow_match.py"), "FlowMatchScheduler"),
        torch=torch,
        math=__import__("math"),
        Literal=typing.Literal,
    ).FlowMatchScheduler
    scheduler = scheduler_class("MOSS-Image")
    scheduler.set_timesteps(1000, training=True)
    close("DiffSynth's training sigmas and 1, 0.999, ..", scheduler.sigmas, torch.arange(1000, 0, -1) / 1000)
    for i, s in enumerate(SIGMAS):
        t = torch.tensor([s * 1000])
        close(f"DiffSynth's noisy latent at {s}", scheduler.add_noise(x0[i], eps[i], t), noisy[i])
        close(f"DiffSynth's target at {s}", scheduler.training_target(x0[i], eps[i], t), target[i])

    # The timestep distributions.
    shift = run_source(
        "moss_kohaku_shift",
        extract(fetch(KOHAKU + "src/kohakumoss/diffusion/timestep/shift.py"), "shift_sigma", "shift_table"),
        torch=torch,
        Tensor=torch.Tensor,
    )
    source = fetch(KOHAKU + "src/kohakumoss/diffusion/timestep/moss.py")
    sampler = run_source(
        "moss_kohaku_timestep",
        # `extract` returns a class without its decorator.
        extract(source, "_cdf_sf", "moss_pmf") + "\n\n@dataclass(frozen=True)\n" + extract(source, "_Stage", "_stage"),
        torch=torch,
        Tensor=torch.Tensor,
        math=__import__("math"),
        dataclass=dataclass,
        shift_table=shift.shift_table,
    )
    report = next(
        ast.literal_eval(n.value)
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and n.targets[0].id == "TECH_REPORT_STAGE3"
    )

    def quantiles(uniform_mix, **kw):
        stage = sampler._stage(1000, uniform_mix, **kw)
        index = torch.searchsorted(stage.cdf, torch.tensor(PROBABILITIES))
        return stage.sigma[index].tolist()

    distributions = []
    for start, kw in report:
        plain = {**kw, "cutoff": None, "p_full": 0.0}
        distributions.append(
            {
                "from_step": start,
                "mu": kw["mu"],
                "std": kw["s"],
                "shift": kw["shift"],
                # The logit-normal alone, which crate::flow can express.
                "logit_normal": quantiles(0.0, **plain),
                # As trained: with the cutoff, the 1% uniform and the mass at 1.
                "as_trained": quantiles(0.01, **kw),
            }
        )

    golden = {
        "_comment": "Generated by reference/moss_flow_reference.py. Do not edit.",
        "comfyui_sampling_settings": settings,
        "sigma": sigma.tolist(),
        "sinusoid": official.flatten().tolist(),
        "x0": x0.flatten().tolist(),
        "eps": eps.flatten().tolist(),
        "noisy": noisy.flatten().tolist(),
        "target": target.flatten().tolist(),
        "normal_quantiles": norm.ppf(PROBABILITIES).tolist(),
        "distributions": distributions,
    }
    dest = args.out / "moss_flow.json"
    dest.write_text(json.dumps(golden, indent=1) + "\n")
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")
    for d in distributions:
        print({k: ([round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in d.items()})


if __name__ == "__main__":
    main()

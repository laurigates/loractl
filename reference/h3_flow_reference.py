# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.*",
#   "numpy",
#   "diffusers @ git+https://github.com/huggingface/diffusers@f53d552036a0d1bd5570782a39cd40cfabf112bc",
# ]
# ///
"""MiniMax H3 flow-convention reference for `tests/h3_flow_reference.rs` (#204).

Drives the real `MiniMaxH3Scheduler` (diffusers, Apache-2.0). The class is not
in a released wheel, so the dependency above is the git commit itself. Every
H3 number in the golden is an output of that class; nothing is re-derived here:

- `grids`: `set_timesteps(N)` at the video and audio shifts. Two extra grids
  use a huge shift, where neighbouring sigmas round to the same float32 and
  `unique_consecutive` drops them. N = 50 at shift 12 collapses nothing, so
  without them a port that skips the collapse would pass.
- `noise`: `scale_noise` on a batch whose items sit at different times.
- `trajectories`: every `step()` of a 9-point schedule per shift, on a seeded
  start and seeded model outputs.

`uniform_base` is not an H3 quantity: it is torch's normal CDF, for the
uniform base draw the Rust module derives from a standard-normal one.

Network is needed only to regenerate; the golden is checked in.

Usage: just h3-flow-reference
"""

import importlib.metadata
import json
import platform

import torch
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
POINTS = [2, 3, 9, 28, 50]
COLLAPSING = [(50, 1e6), (50, 1e12)]
STEP_POINTS = 9
SHAPE = (2, 6)
U = [-2.5, -1.0, -0.3, 0.0, 0.4, 1.0, 2.0, 3.0]


def grid(points: int, shift: float) -> dict:
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(points)
    return {
        "points": points,
        "shift": shift,
        "sigmas": scheduler.sigmas.tolist(),
        "timesteps": scheduler.timesteps.tolist(),
    }


def noised(generator: torch.Generator) -> dict:
    x0 = torch.randn(4, 3, generator=generator)
    eps = torch.randn(4, 3, generator=generator)
    time = torch.tensor([1.0, 0.7, 0.2, 0.0])
    x = MiniMaxH3Scheduler().scale_noise(x0, time, eps)
    return {
        "x0": x0.flatten().tolist(),
        "eps": eps.flatten().tolist(),
        "time": time.tolist(),
        "x": x.flatten().tolist(),
    }


def trajectory(shift: float, generator: torch.Generator) -> dict:
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(STEP_POINTS)
    start = torch.randn(SHAPE, generator=generator)
    sample, steps = start, []
    for timestep in scheduler.timesteps:
        output = torch.randn(SHAPE, generator=generator)
        sample = scheduler.step(output, timestep, sample).prev_sample
        steps.append(
            {
                "model_output": output.flatten().tolist(),
                "prev_sample": sample.flatten().tolist(),
            }
        )
    return {
        "points": STEP_POINTS,
        "shift": shift,
        "start": start.flatten().tolist(),
        "steps": steps,
    }


def main() -> None:
    generator = torch.Generator().manual_seed(204)
    collapsed = [grid(points, shift) for points, shift in COLLAPSING]
    for case in collapsed:
        assert len(case["sigmas"]) < case["points"], f"nothing collapsed at {case['shift']}"

    golden = {
        "provenance": {
            "diffusers": json.loads(
                importlib.metadata.distribution("diffusers").read_text("direct_url.json")
            )["vcs_info"]["commit_id"],
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "note": "regenerate with `just h3-flow-reference`",
        },
        "default_shift": MiniMaxH3Scheduler().shift,
        "grids": [
            grid(points, shift)
            for shift in (VIDEO_SHIFT, AUDIO_SHIFT)
            for points in POINTS
        ]
        + collapsed,
        "noise": noised(generator),
        "trajectories": [trajectory(s, generator) for s in (VIDEO_SHIFT, AUDIO_SHIFT)],
        "uniform_base": {
            "u": U,
            "base": torch.special.ndtr(torch.tensor(U, dtype=torch.float64)).tolist(),
        },
    }
    print(json.dumps(golden, indent=2))


if __name__ == "__main__":
    main()

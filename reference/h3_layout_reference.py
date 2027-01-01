# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.*",
#   "numpy",
#   "transformers",
#   "pillow",
#   "diffusers @ git+https://github.com/huggingface/diffusers@f53d552036a0d1bd5570782a39cd40cfabf112bc",
# ]
# ///
"""MiniMax H3 packed-sequence layout reference for `tests/h3_layout_reference.rs` (#204).

Runs the layout code of diffusers' H3 modular pipeline (Apache-2.0), which is
not in a released wheel, so the dependency above is the git commit itself.
Every number in the golden is an output of that code:

- `cases`: `MiniMaxH3PrepareLayoutStep.build_packed_sequence`, and for three
  timestep pairs `MiniMaxH3SetTimestepsStep.build_row_timesteps`. Both are
  static methods and are called directly, because the block around them refuses
  anything shorter than 5 seconds.
- `audio_latents`: `audio_latent_num_frames` for every clip length up to 362
  frames, and for a single frame.
- `patchify`: `patchify_video_latents`.

Two checks tie the direct calls to the pipeline. The case `block` is also built
by running the real layout block on a bare pipeline object, and the patchified
rows are unpacked again by the pipeline's own unpack block.

`loractl_own` marks layouts the upstream layout functions are never asked for:
no audio rows (the pipeline always packs them), or a single frame (it snaps 1
frame up to 5). The numbers still come from the upstream functions, given those
inputs. Clips under 5 seconds are not marked: the pipeline refuses them by
duration, after snapping, but they go through the same functions unchanged.

Row ranges and run lengths replace the index, tag and timestep-index tensors;
the script asserts that each tensor has that form before shortening it.

Network is needed only to regenerate; the golden is checked in.

Usage: just h3-layout-reference
"""

import importlib.metadata
import itertools
import json
import platform

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MiniMaxH3ModularPipeline,
    audio_latent_num_frames,
    video_latent_num_frames,
)
from diffusers.modular_pipelines.modular_pipeline import PipelineState

# name, text rows, pixel frames, latent height, latent width, audio rows present
CASES = [
    ("still", 3, 1, 4, 4, False),
    ("still_with_audio", 5, 1, 4, 6, True),
    ("clip", 7, 22, 4, 6, True),
    ("clip_without_audio", 7, 22, 4, 6, False),
    ("portrait", 1, 5, 10, 6, True),
    ("block", 9, 124, 2, 2, True),
    ("worked_example", 17, 39, 32, 32, True),
]

# (video, audio). Video has the lower time in training; the reversed pair pins
# the sort, and the equal pair pins the collapse to one value.
TIMESTEPS = [(0.1, 0.3), (0.7, 0.2), (0.5, 0.5)]


def row_range(indices: torch.Tensor) -> list[int]:
    start = int(indices[0]) if len(indices) else 0
    assert torch.equal(indices, torch.arange(start, start + len(indices)))
    return [start, start + len(indices)]


def run_lengths(values: torch.Tensor) -> list[list[int]]:
    return [[value, len(list(run))] for value, run in itertools.groupby(values.tolist())]


def latent_frames(pipe: MiniMaxH3ModularPipeline, frames: int) -> int:
    # The VAE encodes a single image to one latent frame; the pipeline's helper
    # covers clips only.
    if frames == 1:
        return 1
    return video_latent_num_frames(frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)


def text_tags(pipe: MiniMaxH3ModularPipeline, rows: int) -> torch.Tensor:
    return torch.full((rows,), pipe.text_tag, dtype=torch.long)


def build(pipe: MiniMaxH3ModularPipeline, text: int, frames: int, h: int, w: int, audio: bool) -> tuple:
    return MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags(pipe, text),
        latent_frames(pipe, frames),
        h,
        w,
        audio_latent_num_frames(frames) if audio else 0,
        pipe.patch_size,
        pipe.audio_channels,
        pipe.audio_tag,
        pipe.video_tag,
    )


def row_timesteps(pipe: MiniMaxH3ModularPipeline, layout: tuple, video_t: float, audio_t: float) -> dict:
    _, _, video, audio, text, condition_video, condition_audio = layout
    values, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        video,
        audio,
        condition_video,
        condition_audio,
        text.numel(),
        video_t,
        audio_t,
        max(video_t, pipe.keyframe_noise_aug),
        1.0,
    )
    return {
        "video": video_t,
        "audio": audio_t,
        "timesteps": values.tolist(),
        "indices": run_lengths(indices),
    }


def case(pipe: MiniMaxH3ModularPipeline, name: str, text: int, frames: int, h: int, w: int, audio: bool) -> dict:
    layout = build(pipe, text, frames, h, w, audio)
    positions, tags, video_rows, audio_rows, text_rows, condition_video, condition_audio = layout
    assert (condition_video, condition_audio) == (0, 0)
    return {
        "name": name,
        "loractl_own": not audio or frames == 1,
        "text_len": text,
        "latent": [latent_frames(pipe, frames), h, w],
        "audio": audio,
        "sequence_len": positions.shape[0],
        "text_rows": row_range(text_rows),
        "audio_rows": row_range(audio_rows),
        "video_rows": row_range(video_rows),
        "tags": run_lengths(tags),
        "row_timesteps": [row_timesteps(pipe, layout, *pair) for pair in TIMESTEPS],
        "positions": positions.tolist(),
    }


def check_against_block(pipe: MiniMaxH3ModularPipeline) -> None:
    """The direct call and the pipeline's own block build the same layout."""
    _, text, frames, h, w, _ = next(c for c in CASES if c[0] == "block")
    state = PipelineState()
    ratio = pipe.vae_spatial_compression_ratio
    for key, value in {
        "text_token_tags": text_tags(pipe, text),
        "height": h * ratio,
        "width": w * ratio,
        "num_frames": frames,
        "keyframe_anchors": (),
    }.items():
        state.set(key, value)
    _, state = MiniMaxH3PrepareLayoutStep()(pipe, state)
    fields = ["position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"]
    for field, direct in zip(fields, build(pipe, text, frames, h, w, True)):
        assert torch.equal(state.get(field), direct), field


def patchify_case(pipe: MiniMaxH3ModularPipeline) -> dict:
    shape = [pipe.vae_latent_channels, 2, 4, 6]
    latents = torch.arange(torch.tensor(shape).prod(), dtype=torch.float32).reshape(1, *shape)
    rows = patchify_video_latents(latents, pipe.patch_size)

    state = PipelineState()
    for key, value in {
        "latents": rows,
        "audio_latents": torch.zeros(2, pipe.audio_latent_channels),
        "num_latent_frames": shape[1],
        "latent_height": shape[2],
        "latent_width": shape[3],
        "num_audio_latents": 1,
    }.items():
        state.set(key, value)
    _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
    assert torch.equal(state.get("latents"), latents)

    # The input is `arange`, so a row lists the flat latent indices it took.
    return {"latent": shape, "rows": [[int(v) for v in row] for row in rows.tolist()]}


def main() -> None:
    pipe = MiniMaxH3ModularPipeline()
    check_against_block(pipe)
    clip_frames = [1, *range(5, 363, 17)]
    golden = {
        "provenance": {
            "diffusers": importlib.metadata.version("diffusers"),
            "diffusers_commit": json.loads(
                importlib.metadata.distribution("diffusers").read_text("direct_url.json")
            )["vcs_info"]["commit_id"],
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "audio_latents": [[latent_frames(pipe, f), audio_latent_num_frames(f)] for f in clip_frames],
        "patchify": patchify_case(pipe),
        "cases": [case(pipe, *c) for c in CASES],
    }
    print(json.dumps(golden, separators=(",", ":")).replace('{"name"', '\n{"name"'))


if __name__ == "__main__":
    main()

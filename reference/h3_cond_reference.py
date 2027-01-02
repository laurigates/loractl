# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.*", "transformers>=4.57", "tokenizers", "safetensors", "numpy"]
# ///
"""MiniMax H3 caption-conditioner reference for loractl (issue #204).

H3 conditions on ONE hidden state of its Qwen3-VL-32B text decoder:
`hidden_states[50]`, the output of the 50th decoder layer, before the final
norm. The caption is tokenized verbatim (`add_special_tokens=False`): no chat
template, no padding, no truncation, one sequence per forward, an all-ones
attention mask. Read from diffusers at commit
f53d552036a0d1bd5570782a39cd40cfabf112bc,
`src/diffusers/modular_pipelines/minimax_h3/encoders.py`
(`get_qwen3vl_prompt_embeds`, `MiniMaxH3TextEncoderStep.__call__`) and
`modular_pipeline.py` (`text_encoder_layer`). `hidden_states` below is that
call.

H3's tokenizer is the Qwen3-VL-32B `tokenizer.json` plus SEVEN special tokens
that exist only in `tokenizer_config.json` (`additional_special_tokens`), so
they get the ids after the last one in `tokenizer.json`: 151669..151675 on
the real file. The tiny tokenizer here is built the same way: a byte-level
BPE `tokenizer.json` with the real file's normalizer and pre-tokenizer and
without the seven, and a `tokenizer_config.json` that names them.

Tiny mode (default) writes:

1. `tiny-h3-cond/tokenizer/{tokenizer.json,tokenizer_config.json}`.
2. `tiny-h3-cond/text_encoder/model.safetensors` — a real
   `Qwen3VLForConditionalGeneration` at the tiny config, in the key layout of
   H3's `text_encoder/` (`model.language_model.*`, `model.visual.*`,
   `lm_head.weight`). It has one decoder layer more than the tap.
3. `h3_cond_tiny_golden.json` — per caption, the token ids and
   `hidden_states[TINY_TAP]`.

`--real-tokenizer DIR` instead reads a local copy of MiniMax-H3's `tokenizer/`
directory and writes `tiny-h3-cond/real_tokenizer_ids.json`: the ids
transformers gives the same captions. Nothing is downloaded in either mode.

An empty caption tokenizes to no tokens, which diffusers does not guard.
loractl encodes it as one `<|endoftext|>` row, which is what ComfyUI
substitutes; the goldens record that.
"""

import argparse
import hashlib
import json
import os
import platform
import sys

import torch
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer
from transformers import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3vl_reference import TINY_TEXT, TINY_VISION  # noqa: E402

DIFFUSERS_COMMIT = "f53d552036a0d1bd5570782a39cd40cfabf112bc"

# The seven tokens of MiniMax-H3's `tokenizer/tokenizer_config.json`, in the
# order of its `additional_special_tokens`. Duplicated in `src/h3_cond.rs`.
H3_TOKENS = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
]
REAL_FIRST_ADDED_ID = 151669
REAL_ENDOFTEXT_ID = 151643
EMPTY_TOKEN = "<|endoftext|>"

# The real `tokenizer.json`'s pre-tokenizer split, verbatim.
QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Special tokens the tiny `tokenizer.json` itself carries, as the real one
# carries 26.
TINY_BASE_SPECIALS = [EMPTY_TOKEN, "<|im_start|>", "<|im_end|>"]
TINY_BPE_VOCAB = 300
TINY_CORPUS = [
    "a red fox runs across a green field under a blue sky",
    "a man says hello there and waves at the camera",
    "the camera pans over gold sand while a woman sings la la la",
    "a photo of a fox in the snow, the wind is loud",
]

# hidden_states[3] of a 4-layer trunk: not the last state, and not normed.
TINY_TAP = 3

CAPTIONS = [
    "a red fox runs across a green field",
    "A man says <d>hello there</d> and waves.",
    "<|caption_start|>a fox<|caption_end|><|lyrics_start|>la la<|lyrics_end|><|cutoff|>",
    "",
]


def build_tiny_tokenizer(out_dir: str) -> None:
    """Write the tiny tokenizer directory: `tokenizer.json` without the seven
    tokens, and a `tokenizer_config.json` that adds them."""
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=TINY_BPE_VOCAB,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
        show_progress=False,
    )
    tok.train_from_iterator(TINY_CORPUS, trainer)
    tok.add_special_tokens(TINY_BASE_SPECIALS)
    for token in H3_TOKENS:
        assert tok.token_to_id(token) is None, f"{token} must not be in tokenizer.json"

    os.makedirs(out_dir, exist_ok=True)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    config = {
        "add_prefix_space": False,
        "additional_special_tokens": TINY_BASE_SPECIALS[1:] + H3_TOKENS,
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "errors": "replace",
        "model_max_length": 262144,
        "pad_token": EMPTY_TOKEN,
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
    }
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def added_ids(tokenizer) -> dict[str, int]:
    return {token: tokenizer.convert_tokens_to_ids(token) for token in H3_TOKENS}


def tokenize(tokenizer, caption: str) -> list[int]:
    """`MiniMaxH3TextEncoderStep.__call__`'s tokenization, then loractl's
    encoding of the empty caption."""
    ids = tokenizer(caption, add_special_tokens=False)["input_ids"]
    if caption == "":
        assert ids == [], "the empty caption is expected to tokenize to nothing"
        return [tokenizer.convert_tokens_to_ids(EMPTY_TOKEN)]
    assert ids, f"{caption!r} tokenized to nothing"
    return ids


def hidden_states(model, token_ids: list[int]):
    """`get_qwen3vl_prompt_embeds` without vision inputs: every hidden state
    of the text-only forward."""
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        out = model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            output_hidden_states=True,
        )
    return out.hidden_states


def provenance() -> dict:
    return {
        "diffusers_commit": DIFFUSERS_COMMIT,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "tokenizers": __import__("tokenizers").__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def real_tokenizer_mode(args) -> None:
    path = os.path.join(args.real_tokenizer, "tokenizer.json")
    with open(path, "rb") as f:
        raw = f.read()
    tokenizer = AutoTokenizer.from_pretrained(args.real_tokenizer)
    ids = added_ids(tokenizer)
    assert list(ids.values()) == list(range(REAL_FIRST_ADDED_ID, REAL_FIRST_ADDED_ID + 7)), ids
    assert tokenizer.convert_tokens_to_ids(EMPTY_TOKEN) == REAL_ENDOFTEXT_ID

    out = os.path.join(args.out, "tiny-h3-cond", "real_tokenizer_ids.json")
    with open(out, "w") as f:
        json.dump(
            {
                "file_sha256": hashlib.sha256(raw).hexdigest(),
                "file_len": len(raw),
                "first_added_id": REAL_FIRST_ADDED_ID,
                "endoftext_id": REAL_ENDOFTEXT_ID,
                "added_token_ids": ids,
                "captions": [
                    {"text": caption, "ids": tokenize(tokenizer, caption)} for caption in CAPTIONS
                ],
                "provenance": provenance(),
            },
            f,
            indent=1,
        )
        f.write("\n")
    print(f"real token ids written to {out}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="the tests/fixtures directory")
    parser.add_argument(
        "--real-tokenizer",
        help="a local copy of MiniMax-H3's tokenizer/ directory; writes its token ids only",
    )
    args = parser.parse_args()
    if args.real_tokenizer:
        real_tokenizer_mode(args)
        return

    torch.manual_seed(204)
    fixture = os.path.join(args.out, "tiny-h3-cond")
    tokenizer_dir = os.path.join(fixture, "tokenizer")
    build_tiny_tokenizer(tokenizer_dir)

    bare = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    first_added = bare.get_vocab_size(with_added_tokens=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    ids = added_ids(tokenizer)
    assert list(ids.values()) == list(range(first_added, first_added + 7)), ids
    endoftext = tokenizer.convert_tokens_to_ids(EMPTY_TOKEN)
    # What a tokenizer loaded from tokenizer.json alone makes of a dialogue tag.
    unregistered = bare.encode("<d>", add_special_tokens=False).ids
    assert len(unregistered) > 1, unregistered

    text = dict(TINY_TEXT, vocab_size=first_added + 7, tie_word_embeddings=False)
    config = Qwen3VLConfig(
        text_config=Qwen3VLTextConfig(**text),
        vision_config=Qwen3VLVisionConfig(**TINY_VISION),
    )
    model = Qwen3VLForConditionalGeneration(config).eval()
    assert TINY_TAP < text["num_hidden_layers"], "the tap must not be the last layer"

    encoder_dir = os.path.join(fixture, "text_encoder")
    os.makedirs(encoder_dir, exist_ok=True)
    model.save_pretrained(encoder_dir, safe_serialization=True)
    os.remove(os.path.join(encoder_dir, "generation_config.json"))

    from safetensors import safe_open

    with safe_open(os.path.join(encoder_dir, "model.safetensors"), framework="pt") as f:
        keys = sorted(f.keys())
    last = text["num_hidden_layers"] - 1
    for needed in (
        "model.language_model.embed_tokens.weight",
        f"model.language_model.layers.{last}.mlp.down_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ):
        assert needed in keys, f"{needed} missing from the fixture"
    assert any(k.startswith("model.visual.") for k in keys)

    captions = []
    for caption in CAPTIONS:
        token_ids = tokenize(tokenizer, caption)
        hidden = hidden_states(model, token_ids)
        assert len(hidden) == text["num_hidden_layers"] + 1
        tap = hidden[TINY_TAP]
        # The tap is neither the last state nor a normed one.
        assert not torch.allclose(tap, hidden[-1], atol=1e-3)
        assert not torch.allclose(tap, model.model.language_model.norm(tap), atol=1e-3)
        captions.append(
            {
                "text": caption,
                "ids": token_ids,
                "tap": tap.flatten().tolist(),
                "tap_shape": list(tap.shape),
            }
        )
    for token in H3_TOKENS:
        assert any(ids[token] in c["ids"] for c in captions), f"no caption uses {token}"

    golden = os.path.join(args.out, "h3_cond_tiny_golden.json")
    with open(golden, "w") as f:
        json.dump(
            {
                "tap_layer": TINY_TAP,
                "num_hidden_states": text["num_hidden_layers"] + 1,
                "vocab_size": text["vocab_size"],
                "first_added_id": first_added,
                "endoftext_id": endoftext,
                "added_token_ids": ids,
                "unregistered_d_ids": unregistered,
                "captions": captions,
                "safetensors_keys": keys,
                "provenance": provenance(),
            },
            f,
        )
        f.write("\n")
    print(f"tiny H3 conditioner saved to {fixture} ({len(keys)} tensors)", file=sys.stderr)


if __name__ == "__main__":
    main()

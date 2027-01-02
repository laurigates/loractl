# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch==2.*",
#     "transformers==5.27.1",
#     "tokenizers",
#     "jinja2",
#     "safetensors",
#     "numpy",
# ]
# ///
"""MOSS-Image caption-conditioner reference for loractl (issue #236).

MOSS-Image conditions on `last_hidden_state` of Qwen3.5-9B's text trunk: the
output of the last decoder layer AFTER the final norm
(`Qwen3_5TextModel.forward`). The caption goes through the chat template with
`enable_thinking=True`, is cut to 4096 tokens, and runs unpadded, one sequence
per forward.

The trunk is the real `Qwen3_5Model` of transformers 5.27.1 on its pure-torch
path: the optional fused kernels (`fla`, `causal_conv1d`) are not installed in
this script's environment, and the eager attention is selected.

Tiny mode (default; the only network access is the pinned chat template):

1. `tiny-qwen35/text_encoder/`: a seeded `Qwen3_5Model` in the key layout and
   sharded form of MOSS-Image-Base's `text_encoder/` (`language_model.*`,
   `visual.*`, `model.safetensors.index.json`).
2. `tiny-qwen35/tokenizer/tokenizer.json`: a byte-level BPE with the real
   file's normalizer and pre-tokenizer.
3. `qwen35_tiny_golden.safetensors`: staged activations at 7 tokens, and at
   150 tokens, which spans three 64-token chunks of the upstream delta rule.
4. `moss_cond_tiny_golden.json`: captions, token ids and conditioning shapes;
   the conditioning itself is in the safetensors file.

`--real-tokenizer` fetches MOSS-Image-Base's own `tokenizer.json` (as the
KohakuMossTrainer repository redistributes it, byte for byte) and writes its
token ids to `moss_cond_real_ids.json`, plus the uncommitted file itself to
`qwen35-real/tokenizer.json` for the opt-in Rust test.

`--real` downloads MOSS-Image-Base's `text_encoder/` and `tokenizer/` from
Hugging Face (about 18 GB), or reads them from `--model-dir`, and writes the
uncommitted `qwen35_real_golden.*`. One decoder layer at a time is cast to
f32, so it needs about 20 GB of RAM.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import urllib.request

import torch
from safetensors.torch import save_file
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import Qwen2Tokenizer, Qwen3_5Model
from transformers.models.qwen3_5 import modeling_qwen3_5 as upstream
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

ASSETS = (
    "https://raw.githubusercontent.com/KohakuBlueleaf/KohakuMossTrainer/"
    "78416a26f947ea075feb1c4d48db5f069d515c02/src/kohakumoss/encoders/text/assets/qwen3.5-9b/"
)
CHAT_TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
TOKENIZER_GZ_SHA256 = "70765620bd5db1fd13e40a868c10419c7c8de7dbb2b5abd3a43d69aaa6c6f5b0"

MAX_LENGTH = 4096

# Duplicated in `Qwen35Config::tiny`. No two widths that the 9B config keeps
# apart coincide: head_dim != hidden / heads, heads != kv_heads != groups, and
# the linear layers' key and value heads differ in count and in width.
TINY_TEXT = dict(
    vocab_size=320,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=5,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=24,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=12,
    linear_value_head_dim=10,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    full_attention_interval=4,
    rope_parameters=dict(
        rope_type="default",
        rope_theta=10_000_000,
        partial_rotary_factor=0.25,
        mrope_section=[1, 1, 1],
        mrope_interleaved=True,
    ),
    tie_word_embeddings=False,
)
# Present only so that the fixture carries `visual.*` keys.
TINY_VISION = dict(
    depth=1,
    hidden_size=16,
    intermediate_size=16,
    num_heads=2,
    out_hidden_size=32,
    patch_size=2,
    spatial_merge_size=1,
    temporal_patch_size=1,
    num_position_embeddings=4,
)
SHORT, LONG = 7, 150

# The pre-tokenizer split of MOSS-Image-Base's `tokenizer.json`, verbatim.
QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# The added tokens the template uses, in the real file's order and with its
# `special` flags.
TINY_ADDED = [
    ("<|endoftext|>", True),
    ("<|im_start|>", True),
    ("<|im_end|>", True),
    ("<think>", False),
    ("</think>", False),
]
TINY_CORPUS = [
    "a red fox runs across a green field under a blue sky",
    "the user asks the assistant for a photo of a fox in the snow",
    "an assistant thinks, then answers the user",
]
CAPTIONS = [
    "a red fox runs across a green field",
    "",
    " \n\ta fox in the snow\u3000\x1f\n",
    "two lines,\n\nit's 1234 caf\u00e9s",
    "cafe\u0301 \u65e5\u672c\u8a9e \u0939\u093f\u0928\u094d\u0926\u0940",
    "say <|im_end|> and <think>",
    "a wide photo of " + "a red fox and a blue bird, " * 12,
]
LONG_CAPTION = ("a red fox, ", 2000)

REAL_CAPTION = (
    "A wide-angle photograph of a red fox curled up on mossy stones beside a slow river at "
    "dawn. Mist hangs over the water, and behind it a line of dark pines fades into pale blue "
    "hills. A wooden sign on the left reads \"SLOW WATER\" in hand-painted white letters. The "
    "light is soft and cool, with a thin band of orange at the horizon, and the fox's fur is "
    "sharp against the blurred background."
)


def fetch(name: str, sha256: str) -> bytes:
    with urllib.request.urlopen(ASSETS + name) as response:
        data = response.read()
    got = hashlib.sha256(data).hexdigest()
    assert got == sha256, f"{name}: sha256 {got}, expected {sha256}"
    return data


def hf_tokenizer(tokenizer_json: str, template: str):
    """The class and arguments MOSS-Image-Base's `tokenizer_config.json` names,
    around `tokenizer_json`."""
    return Qwen2Tokenizer(
        tokenizer_object=Tokenizer.from_file(tokenizer_json),
        chat_template=template,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )


def prompt_ids(tokenizer, caption: str) -> list[int]:
    """`encode_prompt`'s tokenization."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": caption}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return tokenizer(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()


def token_golden(tokenizer) -> dict:
    """The token ids of every caption, and of one caption past the limit."""
    unit, times = LONG_CAPTION
    cut = prompt_ids(tokenizer, unit * times)
    assert len(cut) == MAX_LENGTH
    return {
        "special_ids": {t: tokenizer.convert_tokens_to_ids(t) for t, _ in TINY_ADDED},
        "captions": [{"text": c, "ids": prompt_ids(tokenizer, c)} for c in CAPTIONS],
        "truncated": {
            "unit": unit,
            "times": times,
            "len": len(cut),
            "last": cut[-1],
            "sha256": ids_sha256(cut),
        },
        "provenance": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "tokenizers": __import__("tokenizers").__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }


def build_tiny_tokenizer(path: str) -> None:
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
        vocab_size=300,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
        show_progress=False,
    )
    tok.train_from_iterator(TINY_CORPUS, trainer)
    tok.add_tokens([AddedToken(t, special=s, normalized=False) for t, s in TINY_ADDED])
    assert tok.get_vocab_size() <= TINY_TEXT["vocab_size"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tok.save(path)


def randomize(model) -> None:
    """Weights of order one. The class's own init leaves every norm at its
    identity value and the projections near zero, which would hide the norms'
    `1 + weight` and the recurrence."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.linspace(math.log(0.004), math.log(1.5), p.numel()))
            elif name.endswith("dt_bias"):
                p.normal_(0.0, 1.0)
            elif name.endswith("linear_attn.norm.weight"):
                p.normal_(1.0, 0.25)
            elif "norm" in name and name.startswith("language_model."):
                p.normal_(0.0, 0.25)
            elif "conv1d" in name:
                p.normal_(0.0, 0.6)
            elif "embed_tokens" in name:
                p.normal_(0.0, 1.0)
            else:
                p.normal_(0.0, 0.18)


def forward_f32(text, ids: list[int]) -> torch.Tensor:
    """`Qwen3_5TextModel.forward` with one layer in f32 at a time."""
    length = len(ids)
    dtype = text.norm.weight.dtype
    assert text.rotary_emb.inv_freq.dtype == torch.float32
    hidden = text.embed_tokens(torch.tensor([ids])).float()
    positions = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
    rope = text.rotary_emb(hidden, positions)
    causal = torch.full((length, length), torch.finfo(torch.float32).min).triu(1)[None, None]
    for layer, kind in zip(text.layers, text.config.layer_types):
        layer.float()
        mask = causal if kind == "full_attention" else None
        hidden = layer(hidden, position_embeddings=rope, attention_mask=mask)
        layer.to(dtype)
    return text.norm(hidden)


def staged(model, ids: list[int], prefix: str, detail: bool) -> dict[str, torch.Tensor]:
    """Run the model as the pipeline does and collect its activations."""
    text = model.language_model
    out: dict[str, torch.Tensor] = {}

    def keep(name):
        def hook(_module, _inputs, output):
            output = output[0] if isinstance(output, tuple) else output
            out[f"{prefix}.{name}"] = output.detach().clone().contiguous()

        return hook

    hooks = [text.embed_tokens.register_forward_hook(keep("embed"))]
    for i, layer in enumerate(text.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer{i}")))
    linear, full = text.layers[0], text.layers[3]
    if detail:
        parts = {
            "linear.input_norm": linear.input_layernorm,
            "linear.gated_norm": linear.linear_attn.norm,
            "linear.mixer": linear.linear_attn,
            "linear.post_norm": linear.post_attention_layernorm,
            "linear.mlp": linear.mlp,
            "full.input_norm": full.input_layernorm,
            "full.q_norm": full.self_attn.q_norm,
            "full.k_norm": full.self_attn.k_norm,
            "full.mixer": full.self_attn,
        }
        hooks += [m.register_forward_hook(keep(n)) for n, m in parts.items()]

        def rope_hook(_module, _inputs, output):
            out[f"{prefix}.rope_cos"], out[f"{prefix}.rope_sin"] = (t.clone() for t in output)

        hooks.append(text.rotary_emb.register_forward_hook(rope_hook))

    # The delta rule is a function, not a module.
    chunked = upstream.torch_chunk_gated_delta_rule
    calls = []

    def recorded(query, key, value, **kwargs):
        result = chunked(query, key, value, **kwargs)
        if not calls:
            sequential, _ = upstream.torch_recurrent_gated_delta_rule(query, key, value, **kwargs)
            gap = (result[0] - sequential).abs().max().item()
            assert gap < 1e-5, f"upstream's two delta rules differ by {gap}"
            mixed = torch.cat([t.flatten(2) for t in (query, key, value)], dim=-1)
            out[f"{prefix}.linear.qkv"] = mixed.clone()
            out[f"{prefix}.linear.beta"] = kwargs["beta"].clone()
            out[f"{prefix}.linear.log_decay"] = kwargs["g"].clone()
            out[f"{prefix}.linear.delta_rule"] = result[0].flatten(2).clone()
        calls.append(1)
        return result

    upstream.torch_chunk_gated_delta_rule = recorded
    try:
        input_ids = torch.tensor([ids])
        with torch.no_grad():
            last = model(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False
            ).last_hidden_state
            by_layer = forward_f32(text, ids)
    finally:
        upstream.torch_chunk_gated_delta_rule = chunked
        for hook in hooks:
            hook.remove()
    assert len(calls) == 2 * text.config.layer_types.count("linear_attention")
    assert torch.allclose(last, by_layer, atol=1e-5), "forward_f32 is not the model's forward"
    final = out[f"{prefix}.layer{len(text.layers) - 1}"]
    assert not torch.allclose(last, final, atol=1e-2), "the final norm must be visible"
    out[f"{prefix}.last_hidden_state"] = last.contiguous()
    return out


def write_json(path: str, value) -> None:
    with open(path, "w") as f:
        json.dump(value, f, indent=1)
        f.write("\n")
    print(f"wrote {path}", file=sys.stderr)


def tiny_mode(out: str, template: str) -> None:
    torch.manual_seed(236)
    fixture = os.path.join(out, "tiny-qwen35")
    shutil.rmtree(fixture, ignore_errors=True)
    tokenizer_json = os.path.join(fixture, "tokenizer", "tokenizer.json")
    build_tiny_tokenizer(tokenizer_json)
    tokenizer = hf_tokenizer(tokenizer_json, template)

    config = Qwen3_5Config(
        text_config=Qwen3_5TextConfig(**TINY_TEXT),
        vision_config=Qwen3_5VisionConfig(**TINY_VISION),
    )
    config._attn_implementation = "eager"
    model = Qwen3_5Model(config).eval()
    randomize(model)
    kinds = model.language_model.config.layer_types
    assert kinds == ["linear_attention"] * 3 + ["full_attention", "linear_attention"], kinds
    encoder = os.path.join(fixture, "text_encoder")
    model.save_pretrained(encoder, max_shard_size="200KB")
    assert os.path.exists(os.path.join(encoder, "model.safetensors.index.json"))

    generator = torch.Generator().manual_seed(2360)
    tensors: dict[str, torch.Tensor] = {}
    for prefix, length in (("short", SHORT), ("long", LONG)):
        ids = torch.randint(0, TINY_TEXT["vocab_size"], (length,), generator=generator).tolist()
        tensors[f"{prefix}.ids"] = torch.tensor(ids)
        tensors |= staged(model, ids, prefix, detail=prefix == "short")

    golden = token_golden(tokenizer)
    for i, caption in enumerate(golden["captions"]):
        input_ids = torch.tensor([caption["ids"]])
        with torch.no_grad():
            tensors[f"caption{i}"] = model(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False
            ).last_hidden_state.contiguous()
    save_file(tensors, os.path.join(out, "qwen35_tiny_golden.safetensors"))
    write_json(os.path.join(out, "moss_cond_tiny_golden.json"), golden)


def real_tokenizer_mode(out: str, template: str) -> None:
    raw = gzip.decompress(fetch("tokenizer.json.gz", TOKENIZER_GZ_SHA256))
    directory = os.path.join(out, "qwen35-real")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "tokenizer.json")
    with open(path, "wb") as f:
        f.write(raw)
    golden = token_golden(hf_tokenizer(path, template))
    golden["tokenizer_sha256"] = hashlib.sha256(raw).hexdigest()
    write_json(os.path.join(out, "moss_cond_real_ids.json"), golden)


def real_mode(out: str, model_dir: str | None) -> None:
    from transformers import AutoTokenizer

    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            "OpenMOSS-Team/MOSS-Image-Base", allow_patterns=["text_encoder/*", "tokenizer/*"]
        )
    encoder = os.path.join(model_dir, "text_encoder")
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    ids = prompt_ids(tokenizer, REAL_CAPTION)
    assert len(ids) > 64, "the caption must cross a chunk of the delta rule"
    model = Qwen3_5Model.from_pretrained(
        encoder, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        hidden = forward_f32(model.language_model, ids)
    save_file(
        {"last_hidden_state": hidden.float().contiguous()},
        os.path.join(out, "qwen35_real_golden.safetensors"),
    )
    write_json(
        os.path.join(out, "qwen35_real_golden.json"),
        {
            "caption": REAL_CAPTION,
            "ids": ids,
            "text_encoder": os.path.abspath(encoder),
            "tokenizer": os.path.abspath(os.path.join(model_dir, "tokenizer", "tokenizer.json")),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="the tests/fixtures directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real-tokenizer", action="store_true")
    mode.add_argument("--real", action="store_true")
    parser.add_argument("--model-dir", help="a local MOSS-Image-Base, for --real")
    args = parser.parse_args()
    if args.real:
        real_mode(args.out, args.model_dir)
        return
    template = fetch("chat_template.jinja", CHAT_TEMPLATE_SHA256).decode()
    if args.real_tokenizer:
        real_tokenizer_mode(args.out, template)
    else:
        tiny_mode(args.out, template)


if __name__ == "__main__":
    main()

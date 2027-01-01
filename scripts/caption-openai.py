#!/usr/bin/env python3
"""Print a training caption for one image, for `loractl captions draft --with`.

Usage: caption-openai.py IMAGE

Sends the image to an OpenAI-compatible chat server (Ollama, llama.cpp,
LM Studio, vLLM, or a hosted API). Standard library only.

  CAPTION_MODEL    vision model name (required)
  CAPTION_API_URL  base URL, default http://localhost:11434/v1 (Ollama)
  CAPTION_API_KEY  bearer token, if the server needs one
  CAPTION_PROMPT   replaces the default prompt, which suits photos of a person
"""

import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request

# Traits the caption names stay separate from the subject; traits it omits are
# learned as part of the trigger. So it names what varies and omits identity.
PROMPT = """\
Caption this photo of a person for training an image model.
Describe, as short comma-separated phrases on one line: hairstyle, clothing,
accessories, pose, expression, framing, setting and lighting.
Do not describe the face, body, age or ethnicity, and do not name the person.
Describe only what is visible. Reply with the caption alone."""


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    model = os.environ.get("CAPTION_MODEL")
    if not model:
        sys.exit("caption-openai.py: set CAPTION_MODEL to a vision model")
    path = sys.argv[1]
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        image = base64.b64encode(f.read()).decode()

    content = [
        {"type": "text", "text": os.environ.get("CAPTION_PROMPT", PROMPT)},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image}"}},
    ]
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("CAPTION_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    url = os.environ.get("CAPTION_API_URL", "http://localhost:11434/v1").rstrip("/")
    request = urllib.request.Request(
        f"{url}/chat/completions", json.dumps(body).encode(), headers
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            choice = json.load(response)["choices"][0]
    except urllib.error.HTTPError as e:
        # The body says why. One line, so loractl's summary shows all of it.
        reason = " ".join(e.read().decode(errors="replace").split())
        sys.exit(f"caption-openai.py: HTTP {e.code} from {e.url}: {reason}")

    message = choice["message"]
    finish = choice.get("finish_reason")
    if refusal := message.get("refusal"):
        sys.exit(f"caption-openai.py: the model refused: {refusal}")
    if finish in ("content_filter", "length"):
        sys.exit(f"caption-openai.py: incomplete reply (finish_reason: {finish})")
    if not message.get("content"):
        sys.exit("caption-openai.py: the reply has no text")
    print(message["content"])


if __name__ == "__main__":
    main()

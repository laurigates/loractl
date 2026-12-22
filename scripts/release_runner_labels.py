#!/usr/bin/env python3
"""Print, as a JSON array, every runner label a tagged release needs (#282).

Sources: `[dist.github-custom-runners]` in dist-workspace.toml, plus the literal
`runs-on:` values in the release workflows. Fails if a dist target has no
explicit runner, because dist would then pick a default that nothing here sees.
"""

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ("release.yml", "publish-homebrew.yml")
RUNS_ON = re.compile(r"^\s*runs-on:\s*[\"']?([A-Za-z0-9._-]+)[\"']?\s*(?:#.*)?$", re.M)


def labels(dist: dict, workflows: list[str]) -> list[str]:
    runners = dist.get("github-custom-runners", {})
    missing = [t for t in dist["targets"] if t not in runners]
    if missing:
        raise ValueError(
            f"no runner in [dist.github-custom-runners] for: {', '.join(missing)}"
        )
    pinned = {r["runner"] if isinstance(r, dict) else r for r in runners.values()}
    literal = {label for text in workflows for label in RUNS_ON.findall(text)}
    return sorted(pinned | literal)


def main() -> int:
    dist = tomllib.loads((ROOT / "dist-workspace.toml").read_text())["dist"]
    texts = [(ROOT / ".github/workflows" / name).read_text() for name in WORKFLOWS]
    try:
        print(json.dumps(labels(dist, texts)))
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

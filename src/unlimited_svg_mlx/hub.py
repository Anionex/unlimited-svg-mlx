"""Fetch a native Unlimited-SVG checkpoint from the selected public hub."""

import json
import os
import subprocess
import sys
from pathlib import Path


def fetch_weights(precision="bf16", source="huggingface"):
    """Fetch only the selected native checkpoint, at its published revision."""
    if precision not in {"bf16", "q8"}:
        raise ValueError("precision must be 'bf16' or 'q8'")
    pins = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    entry = pins[precision][source] if source in {"huggingface", "modelscope"} else None
    if entry is None:
        raise ValueError("source must be 'huggingface' or 'modelscope'")
    repo, revision = entry["repo"], entry["revision"]
    if source == "huggingface":
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, revision=revision))
    # The SDK can create multiple HTTP sessions. Isolate its proxy-free
    # environment so an embedding application keeps its own network settings.
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(no_proxy="*", NO_PROXY="*")
    child = subprocess.run(
        [sys.executable, "-m", "unlimited_svg_mlx._modelscope", repo, revision],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return Path(child.stdout.strip().splitlines()[-1])

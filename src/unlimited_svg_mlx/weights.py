"""Immutable upstream source and reusable MLX affine Q8 checkpoints."""

import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_vlm.models.switch_layers import SwitchLinear

REPO = "baidu/Unlimited-SVG"
REVISION = "b75458ab68df9088cbb3ad64db7ea59ac6d062d6"
SHARD = "model-00001-of-000001.safetensors"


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


def quantize(model):
    def eligible(path, layer):
        # Keep positional embeddings in BF16. The encoder uses their dtype
        # to select the dtype of its activations.
        projection = isinstance(layer, (nn.Linear, SwitchLinear))
        embedding = path == "language_model.model.embed_tokens"
        return (projection or embedding) and layer.weight.shape[-1] % 64 == 0

    nn.quantize(model, bits=8, group_size=64, mode="affine", class_predicate=eligible)


def load_official(model, source):
    weights = model.sanitize(mx.load(str(source / SHARD)))
    weights = model.vision_model.sanitize(weights)
    weights = model.language_model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)


def load_weights(model, source, precision):
    config = json.loads((source / "config.json").read_text())
    native = config.get("unlimited_svg_mlx")
    if native is None:
        load_official(model, source)
        if precision == "q8":
            quantize(model)
        return
    if native.get("format_version") != 1 or native.get("precision") != precision:
        raise ValueError(f"Expected a native {precision} checkpoint, got {native!r}")
    if precision == "q8":
        quantize(model)
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid checkpoint shard name: {shard!r}")
        tensors = mx.load(str(source / shard))
        if any(index.get(key) != shard for key in tensors):
            raise ValueError(f"Unexpected tensors in {shard}")
        weights.update(tensors)
    if weights.keys() != index.keys():
        raise ValueError("Checkpoint tensors do not match the shard index")
    model.load_weights(list(weights.items()), strict=True)

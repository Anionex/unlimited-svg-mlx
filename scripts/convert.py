"""Convert the official Unlimited-SVG checkpoint into native sharded MLX weights."""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm.models.deepseekocr import Model, ModelConfig

from unlimited_svg_mlx.weights import REVISION, load_official, quantize


def convert(source, destination, precision):
    config = json.loads((source / "config.json").read_text())
    model = Model(ModelConfig.from_dict(config))
    load_official(model, source)
    if precision == "q8":
        quantize(model)
        config["quantization"] = {"bits": 8, "group_size": 64, "mode": "affine"}
    destination.mkdir(parents=True, exist_ok=False)
    weights = sorted(tree_flatten(model.parameters()))
    shards = [{}]
    size = total = 0
    for key, tensor in weights:
        if shards[-1] and size + tensor.nbytes > 600_000_000:
            shards.append({})
            size = 0
        shards[-1][key] = tensor
        size += tensor.nbytes
        total += tensor.nbytes
    index = {}
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(destination / name), shard, metadata={"format": "mlx"})
        index.update(dict.fromkeys(shard, name))
    config["unlimited_svg_mlx"] = {
        "format_version": 1,
        "precision": precision,
        "source_revision": REVISION,
    }
    config.pop("auto_map", None)
    for name, data in [
        (
            "model.safetensors.index.json",
            {"metadata": {"total_size": total}, "weight_map": index},
        ),
        ("config.json", config),
    ]:
        (destination / name).write_text(json.dumps(data, indent=2) + "\n")
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "LICENSE",
    ):
        shutil.copyfile(source / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="directory containing the original Baidu weights"
    )
    parser.add_argument("destination", type=Path, help="new output directory")
    parser.add_argument("--precision", choices=("bf16", "q8"), required=True)
    args = parser.parse_args()
    convert(args.source, args.destination, args.precision)

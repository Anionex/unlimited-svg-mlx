"""Run one engine in its own environment and emit per-image JSON measurements."""

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import mlx.core as mx
from PIL import Image, ImageOps


def load_engine(args):
    if args.engine == "anionex":
        from unlimited_svg_mlx import UnlimitedSVG
        from unlimited_svg_mlx.model import prepare_image

        model = UnlimitedSVG(
            args.precision, args.model_dir, screened_head=not args.full_head
        )

        def stream(path):
            model.cached_key = None
            with Image.open(path) as image:
                canvas = prepare_image(image)
            yield from model._tokens(canvas, 0, args.limit, None)

        return model.tokenizer, stream
    if args.engine == "fish2lab":
        from unlimited_svg_mlx import load_model, stream_generate

        model, proc = load_model(
            args.model_dir, quantize_bits=8 if args.precision == "q8" else None
        )

        def stream(path):
            for chunk in stream_generate(model, proc, path, max_tokens=args.limit):
                yield chunk.token_id

        return proc.tokenizer, stream

    if args.engine == "dennny123":
        from mlx_vlm import load, stream_generate

        sys.path.insert(0, str(args.model_dir.resolve()))
        import infer_mlx  # applies the recipe's chunked SAM attention

        model, proc = load(str(args.model_dir))

        def stream(path):
            with tempfile.TemporaryDirectory() as temporary:
                prepared = Path(temporary) / "input.png"
                with Image.open(path) as source:
                    ImageOps.pad(
                        infer_mlx.flatten_alpha(ImageOps.exif_transpose(source)),
                        (2048, 2048),
                        method=Image.Resampling.BICUBIC,
                        color=(127, 127, 127),
                    ).save(prepared)
                count = 0
                for chunk in stream_generate(
                    model,
                    proc,
                    "<image> SVG:",
                    image=[str(prepared)],
                    image_size=2048,
                    base_size=2048,
                    cropping=False,
                    inference_mode=False,
                    max_tokens=args.limit,
                    temperature=0,
                ):
                    if chunk.generation_tokens > count:
                        count = chunk.generation_tokens
                        yield int(chunk.token)

        return proc.tokenizer, stream

    script = args.model_dir / "unlimited_svg_mlx.py"
    spec = importlib.util.spec_from_file_location("xylo_engine", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, proc = module.load_model(str(args.model_dir))

    def stream(path):
        ids = module.generate(model, proc, module.prepare_image(path), args.limit)
        count = 0
        for token in ids:
            count += 1
            yield token
        if count < args.limit:
            # This recipe consumes EOS internally. Include it in token accounting.
            yield module.EOS

    return proc.tokenizer, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "engine", choices=("anionex", "fish2lab", "xylolabs", "dennny123")
    )
    parser.add_argument("precision", choices=("bf16", "q8"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--full-head", action="store_true")
    parser.add_argument(
        "--save-dir", type=Path, help="write the first measured SVG for each image"
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.limit < 1:
        parser.error("--rounds and --limit must be positive")
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    with redirect_stdout(sys.stderr):
        tokenizer, stream = load_engine(args)
    for repeat in range(args.rounds + 1):
        for image in args.images:
            start = perf_counter()
            tokens = []
            first = start
            for token in stream(image):
                if not tokens:
                    first = perf_counter()
                tokens.append(token)
            mx.synchronize()
            end = perf_counter()
            raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            try:
                valid = ET.fromstring(raw).tag in {
                    "svg",
                    "{http://www.w3.org/2000/svg}svg",
                }
            except ET.ParseError:
                valid = False
            if args.save_dir and repeat == 1:
                suffix = ".svg" if valid else ".txt"
                (args.save_dir / (image.name + suffix)).write_text(
                    raw, encoding="utf-8"
                )
            print(
                json.dumps(
                    dict(
                        engine=args.engine,
                        precision=args.precision,
                        round=repeat,
                        image=image.name,
                        tokens=len(tokens),
                        ttft=first - start,
                        total=end - start,
                        tps=(len(tokens) - 1) / (end - first),
                        valid=valid,
                        hash=hashlib.sha256(raw.encode()).hexdigest()[:12],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()

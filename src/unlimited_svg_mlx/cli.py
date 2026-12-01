import argparse
from pathlib import Path
from xml.etree.ElementTree import ParseError

from .hub import fetch_weights


def main():
    parser = argparse.ArgumentParser(description="Run Unlimited-SVG on Apple Silicon")
    commands = parser.add_subparsers(dest="command", required=True)
    web = commands.add_parser("web", help="open the local image-to-SVG web interface")
    web.add_argument("--port", type=int, default=7860)
    fetch = commands.add_parser("fetch", help="download the selected MLX checkpoint")
    generate = commands.add_parser("generate", help="vectorize an image")
    generate.add_argument("image", type=Path)
    generate.add_argument("-o", "--output", type=Path, required=True)
    batch = commands.add_parser("batch", help="vectorize several images together")
    batch.add_argument("images", type=Path, nargs="+")
    batch.add_argument("--batch-size", type=int, default=4)
    batch.add_argument("--output-dir", type=Path, help="directory for individual SVGs")
    for command in (fetch, generate, batch):
        command.add_argument("--precision", choices=["bf16", "q8"], default="bf16")
        command.add_argument(
            "--source", choices=["huggingface", "modelscope"], default="huggingface"
        )
    for command in (generate, batch):
        command.add_argument(
            "--model-dir",
            type=Path,
            help="use a local native or official checkpoint directory",
        )
        command.add_argument(
            "--full-head",
            action="store_true",
            help="use standard MLX vocabulary projection for greedy decoding",
        )
        command.add_argument("--temperature", type=float, default=0)
        command.add_argument("--max-tokens", type=int, default=30000)
        command.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "web":
        from .web import serve

        serve(args.port)
        return
    if args.command == "fetch":
        print(fetch_weights(args.precision, args.source))
        return
    images = args.images if args.command == "batch" else [args.image]
    for image in images:
        if not image.is_file():
            parser.error(f"Input image does not exist: {image}")
    if args.command == "generate" and args.image.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    if args.command == "batch" and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    from .model import UnlimitedSVG

    model = None
    try:
        model = UnlimitedSVG(
            args.precision,
            args.model_dir,
            source=args.source,
            archive_dir=getattr(args, "output_dir", None),
            screened_head=not args.full_head,
        )
        options = dict(
            temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed
        )
        if args.command == "batch":
            incomplete = False
            for start in range(0, len(images), args.batch_size):
                group = images[start : start + args.batch_size]
                paths = model.generate_batch(group, **options)
                for image, path in zip(group, paths):
                    print(f"{image}\t{path}", flush=True)
                    incomplete |= path.name.endswith(".partial.svg")
            if incomplete:
                parser.exit(1, "Some images produced partial SVGs.\n")
        else:
            svg = model.generate(args.image, **options)
            args.output.write_text(svg, encoding="utf-8")
            print(args.output)
    except KeyboardInterrupt:
        paths = (
            []
            if model is None
            else (getattr(model, "last_saved_paths", []) or [model.last_saved_path])
        )
        for path in paths:
            if path:
                print(path, flush=True)
        parser.exit(130, "Stopped.\n")
    except (ValueError, OSError, ParseError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

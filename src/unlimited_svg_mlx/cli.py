import argparse
from pathlib import Path
from xml.etree.ElementTree import ParseError

from .model import UnlimitedSVG
from .weights import fetch_weights


def main():
    parser = argparse.ArgumentParser(description="Run Unlimited-SVG on Apple Silicon")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download the selected MLX checkpoint")
    generate = commands.add_parser("generate", help="vectorize an image")
    generate.add_argument("image", type=Path)
    generate.add_argument("-o", "--output", type=Path, required=True)
    generate.add_argument(
        "--model-dir",
        type=Path,
        help="use a local native or official checkpoint directory",
    )
    for command in (fetch, generate):
        command.add_argument("--precision", choices=["bf16", "q8"], default="bf16")
        command.add_argument(
            "--source", choices=["huggingface", "modelscope"], default="huggingface"
        )
    generate.add_argument("--temperature", type=float, default=0)
    generate.add_argument("--max-tokens", type=int, default=30000)
    generate.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "fetch":
        print(fetch_weights(args.precision, args.source))
        return
    if not args.image.is_file():
        parser.error(f"Input image does not exist: {args.image}")
    if args.image.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    try:
        model = UnlimitedSVG(args.precision, args.model_dir, source=args.source)
        svg = model.generate(
            args.image,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        args.output.write_text(svg, encoding="utf-8")
    except KeyboardInterrupt:
        if "model" in locals() and model.last_saved_path:
            parser.exit(130, f"Stopped. Partial SVG saved to {model.last_saved_path}\n")
        parser.exit(130, "Stopped.\n")
    except (ValueError, OSError, ParseError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(args.output)

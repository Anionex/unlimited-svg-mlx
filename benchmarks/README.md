# Apple M5 Pro benchmarks

December 1, 2026. One Apple M5 Pro with a 16-core GPU and 48 GB unified memory, macOS 26.6, Python 3.12 and MLX/MLX Metal 0.32.5. The four inputs are a shape icon, a flowchart, a line chart and a mountain badge.

| Weights | Engine | Four-image time ↓ | Decode tokens/s ↑ | First token ↓ | Tokens per pass | Valid SVG | Mean SSIM ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | anionex | 12.86 s | 192.0 | 0.96 s | 1,735 | 16/16 | 0.914 |
| BF16 | fish2lab | 14.87 s | 165.1 | 1.06 s | 1,751 | 16/16 | 0.913 |
| BF16 | xylolabs | 16.75 s | 149.6 | 1.32 s | 1,720 | 16/16 | 0.911 |
| Q8 | anionex | 10.10 s | 278.4 | 0.99 s | 1,711 | 16/16 | 0.913 |
| Q8 | dennny123 | 10.40 s | 266.0 | 0.97 s | 1,738 | 16/16 | 0.911 |
| Q8 | fish2lab | 10.66 s | 266.6 | 1.05 s | 1,723 | 16/16 | 0.913 |
| Q8 | xylolabs | 12.60 s | 229.6 | 1.28 s | 1,718 | 16/16 | 0.914 |

## Timing and quality

Each engine runs in a separate process with its model resident. All runs use one image at a time, greedy decoding, a 4,096-token cap and a fresh 2048-square image encoding. The timer uses a monotonic clock. Each process does one warm-up pass and two measured passes over the four inputs. The entire experiment runs twice in reverse engine order. The GPU runs one benchmark engine at a time. ModelScope weight transfers were active in the background.

Four-image time is the median of four sums of input-to-EOS wall time. This includes image preparation, vision encoding, language prefill and decoding. Model loading, downloading, archiving and final rendering are outside the timer. Decode rate is the median across the 16 measured images, from the first token to EOS. Different implementations can emit different token counts. Valid SVG counts complete parses with an SVG root. SSIM averages one output per input against the gray-padded model input at 512 × 512, with transparent output composited over white. Higher visual similarity and well-formed XML measure different properties.

[All timings, token counts and output hashes](m5-pro.jsonl) · [Test images](inputs) · [Runner](run.py)

## Output-head check

The cross-engine measurements used [the screened-head runtime](https://github.com/Anionex/unlimited-svg-mlx/tree/e6edaa35c616a895bdb1d7e281efd6de8ad3c64f). After normalization moved to Metal, we ran all four inputs again with both the screened and standard MLX heads. All eight image/precision pairs produced byte-identical SVGs across the two heads and matched their earlier benchmark hashes.

| Weights | Screened decode | Standard decode | Screened four-image time | Standard four-image time |
|---|---:|---:|---:|---:|
| BF16 | 189.4 tok/s | 165.6 tok/s | 12.95 s | 14.24 s |
| Q8 | 279.7 tok/s | 264.1 tok/s | 10.02 s | 10.36 s |

The retest used one warm-up pass, then two measured screened passes and one measured standard pass. Use `--full-head` in the runner to reproduce the standard projection. [Retest timings and output hashes](head-comparison.jsonl)

## Reproduce

Install each runtime in a separate environment. Anionex and fish2lab both import as `unlimited_svg_mlx`. The runner accepts a local checkpoint directory. Run from the repository root with the relevant environment's Python.

```sh
python benchmarks/run.py anionex q8 --model-dir /path/to/native-q8 \
  --rounds 2 --images benchmarks/inputs/{shapes,flowchart,line-chart,sample}.png
```

Use `fish2lab` with its original Baidu checkpoint, or `xylolabs` and `dennny123` with their own downloaded checkpoints and published inference scripts. Use `--save-dir results` to retain the first measured output for each image. Record two runs in opposite engine order. Model initialization and upstream informational messages go to standard error.

## Sampled photograph

A separate smoke test used the 512 × 512 NASA astronaut image included in `skimage.data`, temperature 0.6, seed 42 and a 30,000-token limit. Q8 produced a valid 38,386-byte SVG in 86.2 seconds. BF16 emitted a mismatched closing tag after 101.0 seconds. The runtime preserved the raw text and a viewable partial SVG. Photo sampling uses the full vocabulary and is outside the four-image greedy speed ranking.

## Implementations

- [Anionex runtime](https://github.com/Anionex/unlimited-svg-mlx), native BF16 and group-64 affine Q8. The Q8 checkpoint quantizes eligible vision and language projections and the language embedding.
- [fish2lab, revision 8ceba5d](https://github.com/fish2lab/unlimited-svg-mlx/tree/8ceba5d35b772b0eaecd58437d3d7849acbfcd3d). Its default on-the-fly Q8 configuration quantizes the language projections and keeps the encoder and embedding in floating point.
- Xylolabs' published [BF16 recipe](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-bf16/tree/97dd4bfabe8df0b6cb57dadcf38d955a9641a5e5) and [8-bit recipe](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-8bit/tree/9f5b1ea04817fbb005de698eafcb755f7a2b2c31) both run their vision encoder and projector in FP32.
- [dennny123's 8-bit recipe](https://huggingface.co/dennny123/Unlimited-SVG-mlx-8bit/tree/943c534e25cb869bb7d755e813a2fa996ecdcc78) runs `mlx_vlm.stream_generate` with its published chunked SAM attention patch.

The benchmark covers these Apple Silicon MLX runtimes. Other published execution paths include [Baidu's transformers and vLLM examples](https://github.com/baidu/Unlimited-SVG) and [a patched llama.cpp GGUF implementation](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF). They were outside this timed comparison. The [ComfyUI port](https://github.com/Nynxz/ComfyUI-UnlimitedSVG#performance-rtx-5090-20482048-bf16) reports about 150 tokens/s including prefill on an RTX 5090. The [dennny123 model card](https://huggingface.co/dennny123/Unlimited-SVG-mlx-8bit) reports about 125 tokens/s on a 16 GB M4 Mac mini. Each uses a different device and timing protocol.

The mountain badge comes from [Baidu's MIT-licensed demo](https://huggingface.co/spaces/baidu/Unlimited-SVG/blob/703ad9d00f5ba491d8c1c41fb69d76d6eac06d51/web/static/sample.png). The other three images were drawn for this benchmark.

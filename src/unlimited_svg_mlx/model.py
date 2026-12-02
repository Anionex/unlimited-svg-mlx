"""Baidu Unlimited-SVG BF16, single-image native Metal inference."""

import hashlib
import json
import math
import platform
import re
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import mlx.core as mx
import numpy as np
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.deepseekocr import Model, ModelConfig, sam
from mlx_vlm.models.deepseekocr.language import DeepseekV2MoE
from mlx_vlm.sample_utils import make_sampler
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from .archive import GenerationArchive, default_archive_dir
from .head import GreedyHead
from .hub import fetch_weights
from .weights import load_weights

CONTEXT = 32768


@mx.compile
def normalize_pixels(pixels):
    return ((pixels.astype(mx.float32) / 255.0 - 0.5) * 2.0).astype(mx.bfloat16)


class GlobalAttention(sam.Attention):
    """Bound temporary relative-position masks while attending to every key."""

    def __call__(self, x):
        batch, height, width, channels = x.shape
        length = height * width
        heads = self.num_heads
        q, k, v = (
            self.qkv(x).reshape(batch, length, 3, heads, -1).transpose(2, 0, 3, 1, 4)
        )
        rh, rw = sam.add_decomposed_rel_pos(
            q.reshape(batch * heads, length, -1),
            self.rel_pos_h,
            self.rel_pos_w,
            (height, width),
            (height, width),
        )
        outputs = []
        for start in range(0, length, 1024):
            end = min(length, start + 1024)
            bias = (rh[:, start:end] + rw[:, start:end]).reshape(
                batch, heads, end - start, length
            )
            out = mx.fast.scaled_dot_product_attention(
                q[:, :, start:end], k, v, scale=self.scale, mask=bias
            )
            mx.eval(out)
            outputs.append(out)
        return self.proj(
            mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3).reshape(x.shape)
        )


class OfficialMoE(DeepseekV2MoE):
    """Official router and expert reduction use float32, then restore BF16."""

    def __call__(self, x):
        scores = mx.softmax(
            x.astype(mx.float32) @ self.gate.weight.T, axis=-1, precise=True
        )
        indices = mx.argpartition(-scores, kth=self.num_experts_per_tok - 1, axis=-1)[
            ..., : self.num_experts_per_tok
        ]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        routed = (
            (self.switch_mlp(x, indices) * weights[..., None])
            .sum(axis=-2)
            .astype(x.dtype)
        )
        return routed + self.shared_experts(x)


class UnlimitedSVG:
    """A resident MLX model for sequential local image-to-SVG inference."""

    def __init__(
        self,
        precision="bf16",
        model_dir=None,
        *,
        source="huggingface",
        archive_dir=None,
        screened_head=True,
    ):
        if (
            platform.system() != "Darwin"
            or platform.machine() != "arm64"
            or not mx.metal.is_available()
        ):
            raise RuntimeError(
                "Unlimited-SVG MLX requires an Apple Silicon Mac with Metal."
            )
        if precision not in {"bf16", "q8"}:
            raise ValueError("precision must be 'bf16' or 'q8'")
        model_dir = (
            Path(model_dir).expanduser()
            if model_dir is not None
            else fetch_weights(precision, source)
        )
        config = ModelConfig.from_dict(
            json.loads((model_dir / "config.json").read_text())
        )
        config.vision_config.layer_norm_eps = 1e-5
        self.model = Model(config)
        load_weights(self.model, model_dir, precision)
        self.model.eval()
        self.greedy_head = (
            GreedyHead(self.model.language_model.lm_head, precision == "q8")
            if screened_head
            else None
        )
        for block in self.model.sam_model.blocks:
            if block.window_size == 0:
                block.attn.__class__ = GlobalAttention
        for layer in self.model.layers:
            if isinstance(layer.mlp, DeepseekV2MoE):
                layer.mlp.__class__ = OfficialMoE
                layer.mlp.gate.weight = layer.mlp.gate.weight.astype(mx.float32)
        mx.eval(self.model.parameters())
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        assert self.tokenizer.token_to_id("<image>") == 128815
        suffix = self.tokenizer.encode(" SVG:", add_special_tokens=False).ids
        self.ids = [0] + [128815] * (32 * 33 + 1) + suffix
        self.input_ids = mx.array([self.ids])
        self.eos = self.tokenizer.token_to_id("<｜end▁of▁sentence｜>")
        assert self.eos == 1
        self.archive_dir = (
            default_archive_dir() if archive_dir is None else Path(archive_dir)
        )
        self.last_saved_path = None
        self.cached_key = self.cached_embeds = None
        mx.clear_cache()

    def _embed(self, canvas):
        pixels = np.asarray(canvas)
        key = hashlib.sha256(pixels).digest()
        if self.cached_key == key:
            return self.cached_embeds
        image = normalize_pixels(mx.array(pixels))[None]
        model = self.model
        sam_features = model.sam_model(image)
        clip_features = model.vision_model(image, sam_features)
        features = model.projector(
            mx.concatenate(
                [clip_features[:, 1:], sam_features.reshape(1, 1024, -1)], axis=-1
            )
        )
        rows = mx.concatenate(
            [
                features.reshape(32, 32, -1),
                mx.broadcast_to(model.image_newline, (32, 1, 1280)),
            ],
            axis=1,
        )
        embed_tokens = model.language_model.model.embed_tokens
        embeddings = mx.concatenate(
            [
                embed_tokens(self.input_ids[:, :1]),
                rows.reshape(1, 1056, -1),
                model.view_separator.reshape(1, 1, -1),
                embed_tokens(self.input_ids[:, 1058:]),
            ],
            axis=1,
        )
        mx.eval(embeddings)
        self.cached_key, self.cached_embeds = key, embeddings
        mx.clear_cache()
        return embeddings

    def _decode(self, embeddings, temperature, max_tokens, seed):
        lm = self.model.language_model
        cache = [KVCache() for _ in self.model.layers]
        for layer_cache in cache:
            layer_cache.step = 1024
        sampler = make_sampler(temp=temperature)
        if seed is not None:
            mx.random.seed(seed % 2**32)

        def sample(hidden):
            if (
                temperature == 0
                and hidden.shape[0] == 1
                and self.greedy_head is not None
            ):
                return self.greedy_head(hidden[:, -1])
            logits = lm.lm_head(hidden[:, -1])
            if temperature == 0:
                return mx.argmax(logits, axis=-1)
            logits = logits.astype(mx.float32)
            return sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True))

        batch = embeddings.shape[0]
        active = list(range(batch))
        input_ids = mx.broadcast_to(self.input_ids, (batch, len(self.ids)))
        token = sample(lm.model(input_ids, inputs_embeds=embeddings, cache=cache))
        for step in range(max_tokens):
            if step + 1 < max_tokens:
                following = sample(lm.model(token[:, None], cache=cache))
                mx.async_eval(following)
            values = token.tolist()
            yield active, values
            if step + 1 == max_tokens:
                return
            if self.eos in values:
                keep = [i for i, value in enumerate(values) if value != self.eos]
                if not keep:
                    return
                active = [active[i] for i in keep]
                rows = mx.array(keep)
                for layer_cache in cache:
                    layer_cache.keys = layer_cache.keys[rows]
                    layer_cache.values = layer_cache.values[rows]
                following = following[rows]
            token = following

    def _tokens(self, canvas, temperature, max_tokens, seed):
        for _, (value,) in self._decode(
            self._embed(canvas), temperature, max_tokens, seed
        ):
            yield value

    def _validate(self, temperature, max_tokens):
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not isinstance(max_tokens, int) or not 1 <= max_tokens <= CONTEXT - len(
            self.ids
        ):
            raise ValueError(
                f"max_tokens must be between 1 and {CONTEXT - len(self.ids)}"
            )

    def _result(self, ids):
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
        if match is None:
            raise ValueError(f"Incomplete SVG after {len(ids)} tokens.")
        svg = match.group()
        if ET.fromstring(svg).tag not in {"svg", "{http://www.w3.org/2000/svg}svg"}:
            raise ValueError("The model did not return an SVG root.")
        return svg

    def generate(
        self, image, *, temperature=0.0, max_tokens=30000, seed=None, progress=None
    ):
        """Return and archive one SVG. Accept a Pillow image or a path.

        If supplied, progress receives a dictionary of real token counts, timing
        and the decoded prefix at most about five times per second (plus the
        first and final update). Raising KeyboardInterrupt saves the prefix.
        """
        self._validate(temperature, max_tokens)
        canvas = load_canvas(image)
        archive = GenerationArchive(self.archive_dir)
        self.last_saved_path = None
        ids = []
        started = time.perf_counter() if progress is not None else None
        first = last = None
        last_count = 0

        def report(now):
            nonlocal last, last_count
            elapsed = now - first if first is not None else 0.0
            progress({
                "tokens": len(ids),
                "max_tokens": max_tokens,
                "elapsed": now - started,
                "ttft": first - started if first is not None else None,
                "tokens_per_second": (len(ids) - 1) / elapsed if elapsed > 0 else 0.0,
                "text": self.tokenizer.decode(ids, skip_special_tokens=False),
            })
            last, last_count = now, len(ids)

        try:
            for token in self._tokens(canvas, temperature, max_tokens, seed):
                if token == self.eos:
                    break
                ids.append(token)
                if progress is not None:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    if last is None or now - last >= 0.2:
                        report(now)
            if progress is not None and len(ids) != last_count:
                report(time.perf_counter())
            svg = self._result(ids)
        except KeyboardInterrupt:
            self.last_saved_path = archive.partial(
                self.tokenizer.decode(ids, skip_special_tokens=False)
            )
            raise
        except (ValueError, ET.ParseError) as exc:
            self.last_saved_path = archive.partial(
                self.tokenizer.decode(ids, skip_special_tokens=False)
            )
            raise ValueError(
                f"{exc} Partial generation saved to {self.last_saved_path}"
            ) from exc
        self.last_saved_path = archive.write(".svg", svg)
        return svg

    def generate_batch(self, images, *, temperature=0.0, max_tokens=30000, seed=None):
        """Decode a batch together and return one archived path per input, in order.

        An unfinished image gets a recoverable partial SVG. On KeyboardInterrupt,
        inspect last_saved_paths for completed and interrupted images.
        """
        self._validate(temperature, max_tokens)
        images = list(images)
        self.last_saved_paths = [None] * len(images)
        if not images:
            return []
        archives = [GenerationArchive(self.archive_dir) for _ in images]
        buffers = [[] for _ in images]

        def finish(row):
            try:
                svg = self._result(buffers[row])
            except (ValueError, ET.ParseError):
                raw = self.tokenizer.decode(buffers[row], skip_special_tokens=False)
                return archives[row].partial(raw)
            return archives[row].write(".svg", svg)

        try:
            embeddings = mx.concatenate(
                [self._embed(load_canvas(im)) for im in images], axis=0
            )
            for active, values in self._decode(
                embeddings, temperature, max_tokens, seed
            ):
                for row, value in zip(active, values):
                    if value == self.eos:
                        self.last_saved_paths[row] = finish(row)
                    else:
                        buffers[row].append(value)
            for row, path in enumerate(self.last_saved_paths):
                if path is None:
                    self.last_saved_paths[row] = finish(row)
        except KeyboardInterrupt:
            for row, path in enumerate(self.last_saved_paths):
                if path is None:
                    raw = self.tokenizer.decode(buffers[row], skip_special_tokens=False)
                    self.last_saved_paths[row] = archives[row].partial(raw)
            raise
        return list(self.last_saved_paths)


def load_canvas(image):
    if isinstance(image, Image.Image):
        return prepare_image(image)
    with Image.open(image) as source:
        return prepare_image(source)


def prepare_image(image):
    rgb = ImageOps.exif_transpose(image)
    if rgb.mode != "RGB":
        rgba = rgb.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    width, height = rgb.size
    scale = 2048 / max(width, height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    fitted = rgb if size == rgb.size else rgb.resize(size, Image.Resampling.BICUBIC)
    if size == (2048, 2048):
        return fitted
    canvas = Image.new("RGB", (2048, 2048), (127, 127, 127))
    canvas.paste(fitted, (round((2048 - size[0]) / 2), round((2048 - size[1]) / 2)))
    return canvas

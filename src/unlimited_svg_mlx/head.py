"""Greedy vocabulary projection for a single 1280-dimensional decoder state.

Use a Q4 dot product and a per-row residual norm to screen the vocabulary.
Rescore surviving rows with BF16 weights or the original affine Q8 weights.
Sampling and batched generation use the full MLX projection.
"""

import mlx.core as mx

_BF16_WEIGHT = "float(weights[row * 1280 + i])"
_Q8_WEIGHT = """
    float((weights[row * 320 + i / 4] >> (8 * (i % 4))) & 255)
    * float(scales[row * 20 + i / 64]) + float(biases[row * 20 + i / 64])
"""


def _kernels(quantized):
    weight = _Q8_WEIGHT if quantized else _BF16_WEIGHT
    names = ["weights", "scales", "biases"] if quantized else ["weights"]
    suffix = "q8" if quantized else "bf16"
    score = f"""
        float accum = 0;
        for (uint i = lane; i < 1280; i += 32) {{
            float weight = {weight};
            accum = fma(weight, float(hidden[i]), accum);
        }}
        float logit = float(bfloat(simd_sum(accum)));
    """
    threshold = mx.fast.metal_kernel(
        name="unlimited_svg_threshold_" + suffix,
        input_names=["hidden", "index", *names],
        output_names=["result"],
        source="uint lane = thread_position_in_grid.x, row = index[0];"
        + score
        + "if (lane == 0) result[0] = logit;",
    )
    rescore = mx.fast.metal_kernel(
        name="unlimited_svg_rescore_" + suffix,
        input_names=["hidden", "upper", "threshold", *names],
        output_names=["result"],
        source="""
            uint id = thread_position_in_grid.x, lane = id % 32;
            bool candidate = upper[id] >= threshold[0];
            float value = -INFINITY;
            // Each SIMD group handles 32 vocabulary rows. Its lanes cooperate
            // on each candidate row and skip the weight reads for all others.
            for (uint next = simd_min(candidate ? lane : 32u); next < 32;
                      next = simd_min(candidate ? lane : 32u)) {
                uint row = id - lane + next;
        """
        + score
        + """
                if (lane == next) {
                    value = logit;
                    candidate = false;
                }
            }
            result[id] = value;
        """,
    )
    return threshold, rescore


class GreedyHead:
    def __init__(self, head, quantized):
        self.vocab_size = head.weight.shape[0]
        if self.vocab_size % 256:
            raise ValueError("The vocabulary must be a multiple of 256")
        self.original = [head.weight]
        if quantized:
            self.original.extend([head.scales, head.biases])
            weights = mx.dequantize(
                *self.original, bits=8, group_size=64, dtype=mx.float32
            )
        else:
            weights = head.weight.astype(mx.float32)
        # Pack from the actual loaded weights, including Q8's rounding.
        self.group_size = 32 if quantized else 64
        packed, scales, biases = mx.quantize(
            weights.astype(mx.bfloat16), bits=4, group_size=self.group_size
        )
        proxy = mx.dequantize(
            packed, scales, biases, bits=4, group_size=self.group_size, dtype=mx.float32
        )
        self.packed = packed, scales, biases
        # Cauchy-Schwarz bounds the score error by ||w - q|| * ||h||.
        # Add margin for the affine kernel's BF16 operations and FP32 reductions.
        self.errors = mx.linalg.norm(weights - proxy, axis=-1) + 0.03 * (
            mx.linalg.norm(weights, axis=-1) + mx.linalg.norm(proxy, axis=-1)
        )
        mx.eval(self.packed, self.errors)
        self.threshold, self.rescore = _kernels(quantized)

    def __call__(self, hidden):
        h = hidden.reshape(1280)
        proxy = (
            mx.quantized_matmul(
                h[None],
                *self.packed,
                bits=4,
                group_size=self.group_size,
                transpose=True,
            )
            .reshape(-1)
            .astype(mx.float32)
        )
        winner = mx.argmax(proxy).reshape(1)
        upper = (
            proxy
            + mx.linalg.norm(h.astype(mx.float32)) * self.errors
            + 0.01 * mx.abs(proxy)
            + 0.01
        )
        threshold = self.threshold(
            inputs=[h, winner, *self.original],
            output_shapes=[(1,)],
            output_dtypes=[mx.float32],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
        )[0]
        scores = self.rescore(
            inputs=[h, upper, threshold, *self.original],
            output_shapes=[(self.vocab_size,)],
            output_dtypes=[mx.float32],
            grid=(self.vocab_size, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]
        return mx.argmax(scores).reshape(1)

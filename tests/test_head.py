import unittest

import mlx.core as mx
import mlx.nn as nn

from unlimited_svg_mlx.head import GreedyHead


class VocabularyProjectionTest(unittest.TestCase):
    def test_screening_matches_exhaustive_rescore(self):
        mx.random.seed(606)
        linear = nn.Linear(1280, 2048, bias=False)
        linear.weight = linear.weight.astype(mx.bfloat16)
        inputs = [mx.zeros((1, 1280), dtype=mx.bfloat16)]
        inputs.extend(
            mx.random.normal((1, 1280)).astype(mx.bfloat16) for _ in range(10)
        )
        for quantized in (False, True):
            head = linear.to_quantized(group_size=64, bits=8) if quantized else linear
            screened = GreedyHead(head, quantized)
            for h in inputs:
                actual = screened(h).item()
                vocab = screened.vocab_size
                full = screened.rescore(
                    inputs=[
                        h.reshape(-1),
                        mx.ones((vocab,)),
                        mx.zeros((1,)),
                        *screened.original,
                    ],
                    output_shapes=[(vocab,)],
                    output_dtypes=[mx.float32],
                    grid=(vocab, 1, 1),
                    threadgroup=(256, 1, 1),
                )[0]
                self.assertEqual(actual, mx.argmax(full).item())

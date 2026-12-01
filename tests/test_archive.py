import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from unlimited_svg_mlx.model import UnlimitedSVG


class Decoder:
    def __init__(self, parts):
        self.parts = parts

    def decode(self, ids, **kwargs):
        return "".join(self.parts[i] for i in ids)


class GenerationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = UnlimitedSVG.__new__(UnlimitedSVG)
        self.model.archive_dir = Path(self.temp.name)
        self.model.eos = 99
        self.model.ids = []
        self.model.tokenizer = Decoder(
            ['<svg xmlns="http://www.w3.org/2000/svg">', "<g/>", "</svg>"]
        )
        self.image = Image.new("RGB", (2, 2))

    def test_each_completion_has_its_own_file(self):
        self.model._tokens = lambda *args: iter([0, 1, 2, 99])
        paths = []
        for _ in range(2):
            full = self.model.generate(self.image)
            paths.append(self.model.last_saved_path)
            self.assertEqual(paths[-1].read_text(), full)
        self.assertNotEqual(*paths)

    def test_interrupted_before_and_after_first_token(self):
        for ids in [[], [0, 1]]:

            def interrupted(*args):
                yield from ids
                raise KeyboardInterrupt

            self.model._tokens = interrupted
            with self.assertRaises(KeyboardInterrupt):
                self.model.generate(self.image)
            path = self.model.last_saved_path
            self.assertEqual(path.suffixes, [".partial", ".svg"])
            self.assertEqual(
                path.with_suffix(".txt").read_text(), self.model.tokenizer.decode(ids)
            )
            self.assertEqual(
                ET.parse(path).getroot().tag, "{http://www.w3.org/2000/svg}svg"
            )

    def test_token_limit(self):
        self.model._tokens = lambda *args: iter([0])
        with self.assertRaisesRegex(ValueError, "Partial generation saved"):
            self.model.generate(self.image, max_tokens=1)
        self.assertEqual(
            self.model.last_saved_path.with_suffix(".txt").read_text(),
            self.model.tokenizer.decode([0]),
        )

    def test_finished_batch_rows_keep_their_input_order(self):
        import mlx.core as mx

        self.model._embed = lambda image: mx.zeros((1, 1, 1))
        self.model._decode = lambda *args: iter(
            [([0, 1], [0, 0]), ([0, 1], [2, 1]), ([0, 1], [99, 2]), ([1], [99])]
        )
        paths = self.model.generate_batch([self.image, self.image])
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(ET.parse(paths[0]).getroot()), 0)
        self.assertEqual(len(ET.parse(paths[1]).getroot()), 1)

    def test_interrupt_retains_completed_and_partial_batch_rows(self):
        import mlx.core as mx

        self.model._embed = lambda image: mx.zeros((1, 1, 1))

        def interrupt(*args):
            yield [0, 1], [0, 0]
            yield [0, 1], [2, 1]
            yield [0, 1], [99, 1]
            raise KeyboardInterrupt

        self.model._decode = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.model.generate_batch([self.image, self.image])
        full, partial = self.model.last_saved_paths
        self.assertEqual(full.suffixes, [".svg"])
        self.assertEqual(partial.suffixes, [".partial", ".svg"])
        self.assertEqual(
            partial.with_suffix(".txt").read_text(),
            self.model.tokenizer.decode([0, 1, 1]),
        )

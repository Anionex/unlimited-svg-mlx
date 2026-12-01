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

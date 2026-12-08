import io
import json
import threading
import unittest
from http.client import HTTPConnection
from xml.etree import ElementTree as ET

from PIL import Image

from unlimited_svg_mlx.web import LocalServer, parse_options, preview_svg


class FakeModel:
    created = 0

    def __init__(self, **config):
        FakeModel.created += 1
        self.last_saved_path = None

    def generate(self, image, *, progress, **options):
        assert image.size == (8, 8)
        assert options["max_tokens"] == 25
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'
        progress(dict(tokens=1, max_tokens=25, elapsed=0.2, ttft=0.2,
                      tokens_per_second=0.0, text=svg[:-6]))
        progress(dict(tokens=8, max_tokens=25, elapsed=0.5, ttft=0.2,
                      tokens_per_second=23.3, text=svg))
        return svg


class WebTest(unittest.TestCase):
    def test_options(self):
        default_model, default_options = parse_options("")
        self.assertEqual(default_model["precision"], "q8")
        self.assertEqual(default_options["temperature"], 0)
        self.assertEqual(default_options["seed"], 42)
        self.assertIsNone(parse_options("seed=")[1]["seed"])
        model, options = parse_options(
            "precision=bf16&source=modelscope&temperature=0.5&max_tokens=25"
            "&seed=7&model_dir=%2Ftmp%2Fcheckpoint&screened_head=false"
        )
        self.assertEqual(model["model_dir"], "/tmp/checkpoint")
        self.assertEqual(model["precision"], "bf16")
        self.assertEqual(model["source"], "modelscope")
        self.assertFalse(model["screened_head"])
        self.assertEqual(options, dict(temperature=0.5, max_tokens=25, seed=7))
        for invalid in ("temperature=nan", "max_tokens=0", "source=bad"):
            with self.assertRaises(ValueError):
                parse_options(invalid)

    def test_partial_preview_is_xml(self):
        self.assertIsNone(preview_svg("no vector yet"))
        svg = preview_svg('<svg viewBox="0 0 8 8"><path d="M0 0"/>')
        self.assertEqual(ET.fromstring(svg).tag, "{http://www.w3.org/2000/svg}svg")

    def test_homepage_loads_during_generation(self):
        started = threading.Event()
        finish = threading.Event()

        class WaitingModel(FakeModel):
            def generate(self, *args, **kwargs):
                started.set()
                if not finish.wait(10):
                    raise RuntimeError("Timed out waiting for the second tab")
                return super().generate(*args, **kwargs)

        with LocalServer(("127.0.0.1", 0), WaitingModel) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            port = server.server_port
            generation = HTTPConnection("127.0.0.1", port, timeout=5)
            tab = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                image = io.BytesIO()
                Image.new("RGB", (8, 8)).save(image, format="PNG")
                generation.request("POST", "/generate?max_tokens=25", image.getvalue(),
                                   {"Origin": f"http://127.0.0.1:{port}",
                                    "Content-Type": "application/octet-stream"})
                self.assertTrue(started.wait(5))
                tab.request("GET", "/")
                page = tab.getresponse()
                self.assertEqual(page.status, 200)
                self.assertIn(b"Generate SVG", page.read())
                finish.set()
                events = generation.getresponse().read().splitlines()
                self.assertEqual(json.loads(events[-1])["type"], "complete")
            finally:
                finish.set()
                tab.close()
                generation.close()
                server.shutdown()
                thread.join()

    def test_http_stream_and_model_reuse(self):
        FakeModel.created = 0
        with LocalServer(("127.0.0.1", 0), FakeModel) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_port
                origin = f"http://127.0.0.1:{port}"
                image = io.BytesIO()
                Image.new("RGB", (8, 8), "white").save(image, format="PNG")
                for _ in range(2):
                    conn = HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("POST", "/generate?max_tokens=25", image.getvalue(),
                                 {"Origin": origin, "Content-Type": "application/octet-stream"})
                    response = conn.getresponse()
                    self.assertEqual(response.status, 200)
                    events = [json.loads(line) for line in response.read().splitlines()]
                    conn.close()
                    self.assertEqual([e["type"] for e in events],
                                     ["status", "status", "progress", "progress", "complete"])
                    self.assertEqual(events[3]["tokens"], 8)
                    self.assertEqual(events[3]["tokens_per_second"], 23.3)
                    self.assertTrue(events[-1]["svg"].endswith("</svg>"))
                self.assertEqual(FakeModel.created, 1)
                conn = HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"Generate SVG", response.read())
                conn.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()

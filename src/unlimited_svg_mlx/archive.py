"""Save complete generations and recover a viewable SVG from an interrupted prefix."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from xml.etree import ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"


class GenerationArchive:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.key = uuid4().hex

    def write(self, suffix, text):
        path = self.directory / (self.key + suffix)
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.directory, delete=False
        ) as temp:
            try:
                temp.write(text)
                temp.flush()
                os.fsync(temp.fileno())
                temp.close()
                os.replace(temp.name, path)
            finally:
                Path(temp.name).unlink(missing_ok=True)
        return path

    def partial(self, text):
        self.write(".partial.txt", text)
        parser = ET.XMLPullParser(events=("start",))
        root = None
        start = text.find("<svg")
        if start >= 0:
            try:
                parser.feed(text[start:])
                root = next(parser.read_events(), (None, None))[1]
            except ET.ParseError:
                pass
        if root is None or root.tag not in {"svg", f"{{{SVG_NS}}}svg"}:
            root = ET.Element("svg", {"viewBox": "0 0 2048 2048"})
        if root.tag == "svg":
            root.set("xmlns", SVG_NS)
        return self.write(".partial.svg", ET.tostring(root, encoding="unicode"))


def default_archive_dir():
    data = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return data / "unlimited-svg-mlx" / "generations"

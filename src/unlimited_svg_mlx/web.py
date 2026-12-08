"""A loopback-only, dependency-light browser interface for Unlimited-SVG."""

import gc
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

MAX_UPLOAD = 32 * 1024 * 1024
MAX_PIXELS = 64_000_000
SVG_NS = "http://www.w3.org/2000/svg"


def preview_svg(text):
    """Render the parsed prefix without writing an archive on every update."""
    start = text.find("<svg")
    if start < 0:
        return None
    parser = ET.XMLPullParser(events=("start",))
    try:
        parser.feed(text[start:])
        root = next(parser.read_events(), (None, None))[1]
    except ET.ParseError:
        return None
    if root is None or root.tag not in {"svg", f"{{{SVG_NS}}}svg"}:
        return None
    if root.tag == "svg":
        root.set("xmlns", SVG_NS)
    return ET.tostring(root, encoding="unicode")


def parse_options(query):
    args = parse_qs(query, keep_blank_values=True)

    def get(key, default):
        return args.get(key, [default])[-1]

    precision = get("precision", "q8")
    source = get("source", "huggingface")
    if precision not in {"bf16", "q8"}:
        raise ValueError("Invalid precision.")
    if source not in {"huggingface", "modelscope"}:
        raise ValueError("Invalid checkpoint source.")
    model_dir = get("model_dir", "").strip() or None
    head = get("screened_head", "true")
    if head not in {"true", "false"}:
        raise ValueError("Invalid vocabulary head setting.")
    temperature = float(get("temperature", "0"))
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("Temperature must be between 0 and 2.")
    max_tokens = int(get("max_tokens", "30000"))
    if not 1 <= max_tokens <= 32768:
        raise ValueError("Token budget must be between 1 and 32768.")
    seed_text = get("seed", "42").strip()
    seed = int(seed_text) if seed_text else None
    model = dict(
        precision=precision,
        source=source,
        model_dir=model_dir,
        screened_head=head == "true",
    )
    generation = dict(
        temperature=temperature, max_tokens=max_tokens, seed=seed
    )
    return model, generation


class ModelSession:
    """Hold one resident model on the inference worker."""

    def __init__(self, factory=None):
        self.factory = factory
        self.model = None
        self.config = None

    def get(self, config):
        if self.model is not None and self.config == config:
            return self.model
        self.model = None
        self.config = None
        gc.collect()
        if self.factory is None:
            from .model import UnlimitedSVG

            self.factory = UnlimitedSVG
        model = self.factory(**config)
        self.model, self.config = model, dict(config)
        return model


class LocalServer(ThreadingHTTPServer):
    def __init__(self, address, factory=None):
        self.session = ModelSession(factory)
        self.stopping = Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        super().__init__(address, Handler)

    def server_close(self):
        self.stopping.set()
        super().server_close()
        self.worker.shutdown(wait=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def _host_allowed(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }

    def _plain(self, status, message):
        data = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_allowed():
            self._plain(403, "This interface is only available on localhost.")
            return
        if urlsplit(self.path).path != "/":
            self._plain(404, "Not found.")
            return
        data = Path(__file__).with_name("web.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; img-src blob: data:; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/generate":
            self._plain(404, "Not found.")
            return
        host = self.headers.get("Host", "")
        if not self._host_allowed() or self.headers.get("Origin") != f"http://{host}":
            self._plain(403, "Only same-origin localhost requests are accepted.")
            return
        if self.headers.get("Content-Type") != "application/octet-stream":
            self._plain(415, "Expected an image upload.")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_UPLOAD:
                raise ValueError("Choose an image smaller than 32 MB.")
            config, options = parse_options(url.query)
        except ValueError as exc:
            self._plain(400, str(exc))
            return
        self.server.worker.submit(self._handle_upload, size, config, options).result()

    def _handle_upload(self, size, config, options):
        if self.server.stopping.is_set():
            return
        try:
            from PIL import Image

            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Incomplete image upload.")
            with Image.open(io.BytesIO(data)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Image exceeds 64 million pixels.")
                source.load()
                image = source.copy()
        except (ValueError, OSError, OverflowError) as exc:
            self._plain(400, str(exc))
            return
        except Exception as exc:
            self._plain(400, f"Cannot open image: {exc}")
            return

        with image:
            self._generate(image, config, options)

    def _generate(self, image, config, options):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def emit(kind, **data):
            if self.server.stopping.is_set():
                raise KeyboardInterrupt
            payload = json.dumps({"type": kind, **data}, ensure_ascii=False)
            try:
                self.wfile.write((payload + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                raise KeyboardInterrupt from None

        started = time.perf_counter()
        try:
            cached = (
                self.server.session.model is not None
                and self.server.session.config == config
            )
            emit("status", stage="loading", cached=cached)
            model = self.server.session.get(config)
            emit("status", stage="encoding", load_seconds=time.perf_counter() - started)

            def progress(data):
                emit("progress", **data, preview=preview_svg(data["text"]))

            svg = model.generate(image, **options, progress=progress)
            emit(
                "complete",
                svg=svg,
                archive=str(model.last_saved_path) if model.last_saved_path else None,
                total_seconds=time.perf_counter() - started,
            )
        except KeyboardInterrupt:
            # A disconnected browser stops at the next streamed update. The
            # model's generate() archives the partial prefix before unwinding.
            return
        except Exception as exc:
            try:
                emit("error", message=str(exc))
            except KeyboardInterrupt:
                return


def serve(port=7860):
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    with LocalServer(("127.0.0.1", port)) as server:
        print(f"Unlimited-SVG Web UI: http://127.0.0.1:{server.server_port}", flush=True)
        print("Press Ctrl-C to stop the server.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    serve()

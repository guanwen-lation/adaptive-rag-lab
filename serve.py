"""Serve the offline lessons and a local-only inference API, never the working directory."""
import argparse
import json
import mimetypes
import webbrowser
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from baseline import ROOT
from answer import Demo

PUBLIC = {"index.html", "site.css", "app.js", "data.js", "defense.pptx",
          "routing.js", "v2.js", "v2.css"}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, value, mime="application/json; charset=utf-8"):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.partition("?")[0]
        name = "index.html" if path == "/" else path.removeprefix("/")
        if name not in PUBLIC or not (ROOT / "docs" / name).is_file():
            return self.send(404, {"error": "Not found"})
        mime = "text/javascript" if name.endswith(".js") else mimetypes.guess_type(name)[0]
        self.send(200, (ROOT / "docs" / name).read_bytes(), mime or "application/octet-stream")

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.path != "/ask" or self.headers.get("Host") != host or self.headers.get("Origin") != "http://"+host:
            return self.send(403, {"error": "Local page only"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4096 or self.headers.get_content_type() != "application/json":
                raise ValueError("Invalid request")
            request = json.loads(self.rfile.read(n))
            if not isinstance(request, dict) or not isinstance(request.get("q"), str):
                raise ValueError("Missing question")
            result = self.server.demo.ask(request["q"].strip(), request.get("depth"))
        except (ValueError, TypeError) as exc:
            return self.send(400, {"error": str(exc)})
        self.send(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        local = HTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        if not args.open:
            raise
        # 允许重复双击启动器。仅复用返回相同首页的本地服务。
        url = f"http://127.0.0.1:{args.port}/"
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                matches = response.read(65536) == (ROOT / "docs/index.html").read_bytes()
        except OSError:
            matches = False
        if matches:
            webbrowser.open(url)
            raise SystemExit(0)
        local = HTTPServer(("127.0.0.1", 0), Handler)
    with local as server:
        server.demo = Demo()
        url = f"http://127.0.0.1:{server.server_port}/"
        print("Ready", url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

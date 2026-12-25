"""
server.py -- tiny local HTTP server for reviewing a bracket-cleaner
report with live, dialog-free saves.

Serves the scanned folder (or, for a recursive scan, the folder that was
pointed at -- the recursion root) as static files: the report HTML,
thumbnails, and the top-level index page when there is one. The report's
own embedded JavaScript (see core.REPORT_SCRIPT) detects it's being
served over http:// rather than opened as a local file, and then uses
two small endpoints this server adds on top of plain static serving:

    GET  /__decisions__?rel=<folder, relative to the server root>
        Returns that folder's current _bracket_decisions.json exactly
        as it stands on disk right now -- not the scan-time snapshot
        baked into the report's HTML -- so reloading the page always
        shows the true current state.

    POST /__save__?rel=<folder, relative to the server root>
        Body is the updated decisions JSON; written straight to that
        folder's _bracket_decisions.json, no save dialog involved --
        it's this process writing to a path it already knows, not
        browser JavaScript asking the OS to pick one.

Only ever binds to 127.0.0.1 (never reachable from the network), and
only serves files under its own root, whatever a request's "rel" or
static path claims (checked by _safe_resolve below).
"""

from __future__ import annotations

import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import core


def _safe_resolve(root: Path, rel: str) -> Path:
    """Resolve rel (already percent-decoded, '/'-separated, as given by
    the report's own JS) against root. Raises ValueError if the result
    would land outside root -- defends against a crafted "rel" like
    "../../etc" even though this server only listens on localhost."""
    rel = rel.lstrip("/")
    candidate = (root / rel).resolve() if rel else root.resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"path escapes server root: {rel!r}")
    return candidate


def make_handler(root: Path):
    root = root.resolve()

    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, core.THUMB_EXT: "image/jpeg"}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def log_message(self, fmt, *args):
            pass  # quiet -- this is a short-lived local review server

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/__decisions__":
                self._handle_get_decisions(parsed)
                return
            super().do_GET()

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/__save__":
                self._handle_save(parsed)
                return
            # The custom header keeps other web pages from calling this.
            if parsed.path == "/__keep_suggested__" and self.headers.get("X-Bracket-Cleaner"):
                undo = parse_qs(parsed.query).get("undo", ["0"])[0] == "1"
                try:
                    folders = core.discover_decision_folders(root, True)
                    sets, changed = core.keep_suggested(folders, undo)
                except Exception as e:
                    self._json_response(400, {"error": str(e)})
                    return
                self._json_response(200, {"sets": sets, "folders": changed})
                return
            self.send_error(404)

        def _json_response(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_get_decisions(self, parsed):
            rel = parse_qs(parsed.query).get("rel", [""])[0]
            try:
                folder = _safe_resolve(root, rel)
                text = json.dumps(core.json_safe(json.loads(
                    (folder / core.DECISIONS_JSON_NAME).read_text(encoding="utf-8"))))
            except Exception as e:
                self._json_response(404, {"error": str(e)})
                return
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_save(self, parsed):
            rel = parse_qs(parsed.query).get("rel", [""])[0]
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length)
            try:
                folder = _safe_resolve(root, rel)
                decisions_path = folder / core.DECISIONS_JSON_NAME
                # Must already be in the folder with a decisions file --
                # never create a new one from a stray/crafted request.
                if not decisions_path.exists():
                    raise ValueError(f"no {core.DECISIONS_JSON_NAME} in {folder}")
                parsed_json = json.loads(body)
                decisions_path.write_text(json.dumps(parsed_json, indent=2), encoding="utf-8")
            except Exception as e:
                self._json_response(400, {"ok": False, "error": str(e)})
                return
            self._json_response(200, {
                "ok": True,
                "path": str(decisions_path),
                "bytes": len(body),
            })

    return Handler


def start_server(root: Path, preferred_port: int = 0):
    """Start the review server rooted at `root` in a background daemon
    thread. Returns (server, port); call server.shutdown() to stop it."""
    handler = make_handler(root)
    server = ThreadingHTTPServer(("127.0.0.1", preferred_port), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port

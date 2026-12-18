# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
"""Read-only launcher. The browser keeps the user's video locally."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tools.check_public_tree import archive

from .paths import ROOT

ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.css": ("web/app.css", "text/css; charset=utf-8"),
    "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
    "/copy.json": ("web/copy.json", "application/json; charset=utf-8"),
    "/mannequin.fbx": ("assets/mannequin/mannequin.fbx", "application/octet-stream"),
    "/LICENSE": ("LICENSE", "text/plain; charset=utf-8"),
    "/NOTICE": ("NOTICE", "text/plain; charset=utf-8"),
    "/THIRD_PARTY_NOTICES.md": ("THIRD_PARTY_NOTICES.md", "text/plain; charset=utf-8"),
    "/LICENSES/GPL-3.0-or-later.txt": ("LICENSES/GPL-3.0-or-later.txt", "text/plain; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if hosts != [self.server.address] or (origins and origins != ["http://" + self.server.address]):
            self.send_error(403)
            return
        if self.path == "/status.json":
            body = self.server.status
            mime = "application/json; charset=utf-8"
        elif self.path == "/source.zip":
            try:
                body = archive()
            except (OSError, TypeError, ValueError):
                self.send_error(409, "Rebuild the reviewed source manifest before serving this version")
                return
            mime = "application/zip"
        elif self.path in ASSETS:
            name, mime = ASSETS[self.path]
            body = (ROOT / name).read_bytes()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        if self.path == "/source.zip":
            self.send_header("Content-Disposition", 'attachment; filename="video-to-animation.zip"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)


def create_server(status):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.address = f"127.0.0.1:{server.server_port}"
    server.status = json.dumps(status, allow_nan=False).encode()
    return server


def start(status, launch=True):
    with create_server(status) as server:
        url = "http://" + server.address + "/"
        print(f"{url}   Ctrl+C 로 종료", flush=True)
        if launch:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

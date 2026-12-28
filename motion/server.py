# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Loopback launcher and a narrow upload, job and download API."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import socket
import threading
import time
from urllib.parse import unquote
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tools.check_public_tree import archive

from . import names
from .paths import ROOT, say
from .sessions import Sessions, fields
from .transfer import MIB, Problem, left, length_of

# How long a refused request is still read, so that its sender gets the answer (see drop_body).
REFUSED_SECONDS = 60    # the largest file the screen sends, 512 MiB, at 9 MiB/s: a slow drive or a busy PC
FOREIGN_SECONDS = 1     # sent by the page of another site
SILENT_SECONDS = 2      # nothing more arrives

EXAMPLE = "/example.mp4"
ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/mark.svg": ("web/mark.svg", "image/svg+xml"),
    "/holes.svg": ("web/holes.svg", "image/svg+xml"),
    "/app.css": ("web/app.css", "text/css; charset=utf-8"),
    **{"/" + name: ("web/" + name, "text/javascript; charset=utf-8")
       for name in ("app.js", "draw.js", "film.js", "follow.js", "intake.js", "opening.js", "part.mjs", "player.js",
                    "range.js", "stage.mjs", "steps.mjs", "times.mjs", "waiting.js")},
    # The pictures of the first screen and the example. The source ZIP leaves them out, and the screen does without.
    "/film-source.webp": ("docs/media/film-source.webp", "image/webp"),
    "/film-mannequin.webp": ("docs/media/film-mannequin.webp", "image/webp"),
    EXAMPLE: ("docs/media/tricking.mp4", "video/mp4"),
    **{f"/locales/{lang}.json": (f"web/locales/{lang}.json", "application/json; charset=utf-8")
       for lang in ("ko", "en", "ja", "zh-Hant")},
    "/copy.json": ("web/copy.json", "application/json; charset=utf-8"),
    "/mannequin.fbx": ("assets/mannequin/mannequin.fbx", "application/octet-stream"),
    "/CREDITS.md": ("CREDITS.md", "text/plain; charset=utf-8"),
    "/LICENSE": ("LICENSE", "text/plain; charset=utf-8"),
    "/NOTICE": ("NOTICE", "text/plain; charset=utf-8"),
    "/THIRD_PARTY_NOTICES.md": ("THIRD_PARTY_NOTICES.md", "text/plain; charset=utf-8"),
    "/LICENSES/GPL-3.0-or-later.txt": ("LICENSES/GPL-3.0-or-later.txt", "text/plain; charset=utf-8"),
    "/LICENSES/Apache-2.0.txt": ("LICENSES/Apache-2.0.txt", "text/plain; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    timeout = 12

    def log_message(self, *args):
        pass

    def check_client(self, write=False):
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if (self.client_address[0] != "127.0.0.1" or hosts != [self.server.address]
                or ((origins or write) and origins != ["http://" + self.server.address])
                or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin")
                or (write and self.headers.get_all("X-VTA-Request", []) != ["1"])):
            raise Problem("origin", 403)

    def json_body(self, length, deadline):
        if length > MIB:
            raise Problem("too_large", 413)
        if self.headers.get_content_type() != "application/json":
            raise Problem("type", 415)
        raw = bytearray()
        while len(raw) < length:
            self.connection.settimeout(min(12, left(deadline)))
            chunk = self.rfile.read1(length - len(raw))
            if not chunk:
                raise Problem("incomplete")
            raw.extend(chunk)
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=lambda _: None)
        except (ValueError, RecursionError):
            raise Problem("json") from None
        if not isinstance(obj, dict):
            raise Problem("json")
        return obj

    def do_POST(self):
        self.dispatch(True)

    def do_GET(self):
        self.dispatch(False)

    def dispatch(self, write):
        self.close_connection = True
        try:
            if write and self.path == "/":
                return self.send_error(501)
            self.check_client(write)
            if write:
                return self.post()
            return self.get()
        except Problem as exc:
            code, status = exc.code, exc.status
        except TimeoutError:
            code, status = "timeout", 408
        except (ConnectionError, BrokenPipeError):
            return
        except (OSError, KeyError, TypeError, ValueError):
            code, status = "storage", 500
        try:
            self.json_response({"error": code}, status)
            if write:
                self.drop_body(FOREIGN_SECONDS if code == "origin" else REFUSED_SECONDS)
        except OSError:
            pass

    def drop_body(self, seconds):
        """Read and drop what the client still sends. It looks for the answer only after that.

        Closing with unread data resets the connection, and the answer is lost with it.
        """
        self.connection.shutdown(socket.SHUT_WR)
        end, block = time.monotonic() + seconds, bytearray(256 * 1024)
        while (wait := end - time.monotonic()) > 0 and not self.server.sessions.stop.is_set():
            self.connection.settimeout(min(SILENT_SECONDS, wait))
            if not self.connection.recv_into(block):
                break

    def post(self):
        service = self.server.sessions
        deadline = time.monotonic() + service.limits.transfer_timeout
        size = length_of(self.headers)
        if self.headers.get_all("Content-Encoding") or self.headers.get_all("Expect"):
            raise Problem("encoding", 415)
        if self.path == "/api/uploads":
            if self.headers.get_content_type() != "application/octet-stream":
                raise Problem("type", 415)
            # A copy from this PC has no total limit, however slow the disk. It only ends
            # when nothing arrives for a while.
            self.connection.settimeout(12)
            name = names.clean(unquote(self.headers.get("X-VTA-Name", ""), errors="replace"))
            return self.json_response(service.ingest(reader=self.rfile, length=size, deadline=math.inf, name=name), 201)
        data = self.json_body(size, deadline)
        if self.path == "/api/memory":
            from .doctor import gpu_info, hardware_checks
            fields(data, ())
            gpu = gpu_info()
            if not gpu:
                raise Problem("gpu", 503)
            checks = hardware_checks(gpu, 0)
            return self.json_response({"gpu": gpu, "checks": {k: checks[k] for k in ("vram", "free_vram") if k in checks}})
        if self.path == "/api/links":
            fields(data, ("url",))
            return self.json_response(service.ingest(url=data["url"]), 201)
        if self.path == "/api/jobs":
            return self.json_response(service.create(data), 202)
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})/(select|cancel|resume|retry|range|delete|preview|render|find)", self.path)
        if not match:
            raise Problem("missing", 404)
        if match[2] == "preview":
            body = service.preview(match[1], data)
            self.start_body(200, "video/mp4", len(body))
            self.wfile.write(body)
            return
        if match[2] == "find":
            return self.json_response(service.find(match[1], data))
        return self.json_response(service.action(*match.groups(), data))

    def get(self):
        if self.path == "/api/jobs":
            return self.json_response({"jobs": self.server.sessions.recent()})
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(film)|/files/([a-z0-9-]+))?", self.path)
        if match:
            job_id, film, name = match.groups()
            if film:
                return self.json_response(self.server.sessions.film(job_id))
            if not name:
                return self.json_response(self.server.sessions.view(job_id))
            with self.server.sessions.download(job_id, name) as (stream, size, mime, filename):
                self.start_body(200, mime, size, filename)
                shutil.copyfileobj(stream, self.wfile, 256 * 1024)
            return
        if self.path.startswith("/api/"):
            raise Problem("missing", 404)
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
            try:
                body = (ROOT / name).read_bytes()
            except FileNotFoundError:
                raise Problem("missing", 404) from None
        else:
            self.send_error(404)
            return
        self.start_body(200, mime, len(body), "video-to-animation.zip" if self.path == "/source.zip" else None)
        self.wfile.write(body)

    def json_response(self, data, status=200):
        body = json.dumps(data, allow_nan=False).encode()
        self.start_body(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def start_body(self, status, mime, length, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        if filename:
            self.send_header("Content-Disposition", names.header(filename))
        self.send_header("Content-Length", str(length))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'")
        self.end_headers()


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 64         # a request may wait for its turn. A refused one looks like an app that has stopped
    sessions = cleaner = None

    def __init__(self, status, **options):
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server_port}"
        self.next_cleanup = time.monotonic() + 30
        self.capacity = threading.BoundedSemaphore(12)
        try:
            # The screen says before a video is chosen when this PC cannot convert.
            self.status = json.dumps({**status, "available": options.get("backend") is not None,
                                      "example": (ROOT / ASSETS[EXAMPLE][0]).is_file()}, allow_nan=False).encode()
            self.sessions = Sessions(**options)
        except BaseException:
            self.server_close()
            raise

    def process_request(self, request, client_address):
        if not self.capacity.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.capacity.release()

    def service_actions(self):
        # Not in this thread, which takes the next request: the disk can hang for many seconds.
        if time.monotonic() >= self.next_cleanup and not (self.cleaner and self.cleaner.is_alive()):
            self.next_cleanup = time.monotonic() + 30
            self.cleaner = threading.Thread(target=self.sessions.clean, daemon=True)
            self.cleaner.start()

    def server_close(self):
        if self.sessions:
            self.sessions.halt()          # first: closing waits for every open request
        super().server_close()
        if self.cleaner:
            self.cleaner.join()
        if self.sessions:
            self.sessions.close()
            self.sessions = None


def create_server(status, **options):
    return LocalServer(status, **options)


def local_backend(status, experimental=False):
    from .backends.local import LocalBackend

    # Free space is not listed. It can change while the server runs, so every
    # job measures it for its own frame count and the screen shows the result.
    required = ["ui", "track", "body", *(("chip", "macos") if status.get("os") == "macos" else ("gpu", "driver")),
                "ram", "models", "access", "ffmpeg", "ffprobe", "blender"]
    # The legacy flag is accepted for existing launch scripts. Both VRAM
    # values are recommendations. Actual allocation varies by model and shot.
    checks = status.get("checks", {})
    if not status.get("gpu") or not all(checks.get(k) is True for k in required):
        return None
    return LocalBackend()


def leave(number, frame):
    """The terminal of the program was closed, or it was told to end: the same as Ctrl+C."""
    signal.signal(number, signal.SIG_IGN)         # the shell sends it once more, which must not cut the closing short
    raise KeyboardInterrupt


def start(status, launch=True, experimental=False):
    if os.name != "nt":
        for number in (signal.SIGHUP, signal.SIGTERM):
            if signal.getsignal(number) is signal.SIG_DFL:                    # not under nohup
                signal.signal(number, leave)
    backend = local_backend(status, experimental)
    with create_server(status, backend=backend) as server:
        url = "http://" + server.address + "/"
        server.sessions.announce(url)
        try:
            print(f"{url}   " + say("Ctrl+C 로 종료", "Press Ctrl+C to stop"), flush=True)
            if launch:
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass

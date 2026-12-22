# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Bounded, credential-free HTTPS transfers and raw request streams."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import http.client
import ipaddress
import queue
import re
import socket
import ssl
import threading
import time
from urllib.parse import urljoin, urlsplit

from .paths import remaining

MIB = 1024 ** 2
BLOCK = 256 * 1024


@dataclass(frozen=True)
class Limits:
    source_bytes: int = 512 * MIB
    source_seconds: int = 300
    reserve: int = 512 * MIB
    transfer_timeout: int = 120
    probe_timeout: int = 45
    clip_timeout: int = 300
    expiry: int = 3600
    redirects: int = 3
    requests_per_minute: int = 12


class Problem(Exception):
    """Safe codes only. Never serialize URLs, file paths or child output."""
    def __init__(self, code, status=400):
        super().__init__(code)
        self.code = code
        self.status = status


def left(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise Problem("timeout", 408)
    return seconds


def reserve(path, required, limits):
    if remaining(path) < required + limits.reserve:
        raise Problem("disk", 507)


def transfer(reader, path, length, limits, deadline, stop):
    if length is not None and length < 1:
        raise Problem("empty")
    if length is not None and length > limits.source_bytes:
        raise Problem("too_large", 413)
    reserve(path.parent, length or BLOCK, limits)
    count = 0
    with path.open("xb") as out:
        while length is None or count < length:
            if stop.is_set():
                raise Problem("closing", 503)
            left(deadline)
            size = min(BLOCK, length - count if length is not None else limits.source_bytes + 1 - count)
            part = reader.read1(size)
            left(deadline)
            if not part:
                break
            count += len(part)
            if count > limits.source_bytes:
                raise Problem("too_large", 413)
            reserve(path.parent, len(part), limits)
            out.write(part)
    if not count or (length is not None and count != length):
        raise Problem("incomplete")
    return count


def target(url):
    if (not isinstance(url, str) or not url or len(url) > 4096 or not url.isascii()
            or re.search(r"[\x00-\x20\x7f\\#]", url)):
        raise Problem("url")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or not host or "@" in parsed.netloc or "%" in parsed.netloc
                or parsed.port not in (None, 443) or parsed.netloc.endswith(":")):
            raise Problem("url")
    except ValueError:
        raise Problem("url") from None
    # Only fully qualified DNS names or canonical, global IP literals.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (len(host) > 253 or len(labels) < 2 or labels[-1].isdigit()
                or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", name) for name in labels)
                or labels[-1] in {"internal", "local", "localhost", "lan", "localdomain", "home", "arpa"}):
            raise Problem("url")
    else:
        public_address(host)
    path = parsed.path or "/"
    if re.search(r"\.(m3u8?|mpd|pls|xspf|ffconcat|asx)(?:$|/)", path, re.I):
        raise Problem("playlist")
    return host, path + ("?" + parsed.query if parsed.query else "")


def public_address(value):
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        raise Problem("address") from None
    if (not address.is_global or address.is_multicast or address.is_unspecified or address.is_reserved
            or address.is_loopback or address.is_link_local or address.is_private or "%" in value
            or value == "168.63.129.16"):
        raise Problem("address")
    if address.version == 4 and (address in ipaddress.ip_network("192.0.0.0/24")
                                 or address in ipaddress.ip_network("192.88.99.0/24")):
        raise Problem("address")
    if address.version == 6:
        if (address.ipv4_mapped or address.sixtofour or address.teredo or address.is_site_local
                or address not in ipaddress.ip_network("2000::/3")
                or address in ipaddress.ip_network("2001::/23")
                or address in ipaddress.ip_network("3fff::/20")):
            raise Problem("address")
    return address


_DNS_SLOTS = threading.BoundedSemaphore(2)


def resolve(host, deadline):
    # getaddrinfo has no portable timeout. Bound both outstanding calls and user wait.
    if not _DNS_SLOTS.acquire(blocking=False):
        raise Problem("busy", 429)
    answers = queue.Queue(maxsize=1)

    def lookup():
        try:
            answers.put(socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM))
        except (OSError, ValueError):
            answers.put([])
        finally:
            _DNS_SLOTS.release()

    threading.Thread(target=lookup, daemon=True).start()
    try:
        records = answers.get(timeout=min(10, left(deadline)))
    except queue.Empty:
        left(deadline)
        raise Problem("connect", 502) from None
    if not records:
        raise Problem("connect", 502)
    for family, _, _, _, addr in records:
        if family not in (socket.AF_INET, socket.AF_INET6) or addr[1] != 443:
            raise Problem("address")
        public_address(addr[0])
    return records[0][0], records[0][4]


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, endpoint, deadline):
        super().__init__(host, 443, timeout=min(10, left(deadline)), context=ssl.create_default_context())
        self.endpoint = endpoint
        self.deadline = deadline

    def connect(self):
        # Connect to the exact checked sockaddr. Retain the DNS name for SNI and certificate checks.
        family, addr = self.endpoint
        expected = public_address(addr[0])
        connection = socket.socket(family, socket.SOCK_STREAM)
        try:
            connection.settimeout(min(10, left(self.deadline)))
            connection.connect(addr)
            if public_address(connection.getpeername()[0]) != expected:
                raise Problem("address")
            connection.settimeout(min(10, left(self.deadline)))
            connection = self._context.wrap_socket(connection, server_hostname=self.host)
            if public_address(connection.getpeername()[0]) != expected:
                raise Problem("address")
            self.sock = connection
        except BaseException:
            connection.close()
            raise


def interrupt(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def length_of(headers, *, required=True):
    values = headers.get_all("Content-Length", [])
    encoding = headers.get_all("Transfer-Encoding", [])
    if encoding and (required or values or [v.lower() for v in encoding] != ["chunked"]):
        raise Problem("framing")
    if not values:
        if required:
            raise Problem("length", 411)
        return None
    if len(values) != 1 or not re.fullmatch(r"[0-9]{1,18}", values[0]):
        raise Problem("framing")
    return int(values[0])


class Downloader:
    def __init__(self, limits):
        self.limits = limits
        self.requests = deque()
        self.lock = threading.Lock()

    def take_slot(self):
        with self.lock:
            now = time.monotonic()
            while self.requests and self.requests[0] < now - 60:
                self.requests.popleft()
            if len(self.requests) >= self.limits.requests_per_minute:
                raise Problem("rate", 429)
            self.requests.append(now)

    def fetch(self, url, path, stop):
        deadline = time.monotonic() + self.limits.transfer_timeout
        try:
            for hop in range(self.limits.redirects + 1):
                host, resource = target(url)
                self.take_slot()
                connection = PinnedHTTPS(host, resolve(host, deadline), deadline)
                timer = None
                try:
                    try:
                        connection.connect()
                        # Covers slow response headers as well as trickled body bytes.
                        timer = threading.Timer(left(deadline), interrupt, args=(connection.sock,))
                        timer.daemon = True
                        timer.start()
                        connection.request("GET", resource, headers={
                            "Accept": "video/*, application/octet-stream", "Accept-Encoding": "identity",
                            "Connection": "close"})
                        answer = connection.getresponse()
                    except (http.client.HTTPException, OSError):
                        left(deadline)          # the whole time running out stays "timeout"
                        raise Problem("connect", 502) from None
                    with answer as response:
                        if response.status in (301, 302, 303, 307, 308):
                            locations = response.headers.get_all("Location", [])
                            if (hop == self.limits.redirects or len(locations) != 1 or not locations[0]
                                    or re.search(r"[\x00-\x20\x7f\\]", locations[0])):
                                raise Problem("redirect")
                            url = urljoin(url, locations[0])
                            continue
                        if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
                            raise Problem("network", 502)
                        if response.headers.get_content_type() in ("application/dash+xml", "application/vnd.apple.mpegurl",
                                                                    "application/x-mpegurl", "audio/mpegurl"):
                            raise Problem("playlist")
                        if response.headers.get_content_type() in ("text/html", "application/xhtml+xml"):
                            raise Problem("page", 415)          # a video site's page, not the video file
                        return transfer(response, path, length_of(response.headers, required=False),
                                        self.limits, deadline, stop)
                finally:
                    if timer:
                        timer.cancel()
                    connection.close()
        except TimeoutError:
            raise Problem("timeout", 408) from None
        except (http.client.HTTPException, OSError, ValueError):
            left(deadline)
            raise Problem("network", 502) from None

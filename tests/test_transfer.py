# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""No Internet access, login, credentials or external servers."""
from email.message import Message
import http.client
import io
import socket
import ssl
import threading
import time

import pytest
from motion import transfer as tx


def test_strict_dns_check(monkeypatch):
    address = "93.184.216.34"
    public = (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))
    local = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [public, local])
    with pytest.raises(tx.Problem, match="address"):
        tx.resolve("video.example.org", time.monotonic() + 2)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [public])
    assert tx.resolve("video.example.org", time.monotonic() + 2) == (socket.AF_INET, (address, 443))


@pytest.mark.parametrize("ip", ["127.0.0.1", "10." + "1.2.3", "192." + "168.4.5", "172." + "16.1.1",
                                "100." + "72.0.1", "169." + "254.169.254", "168.63.129.16", "0.0.0.0",
                                "224.0.0.1", "::1", "::ffff:127.0.0.1", "fc" + "00::1",
                                "fe" + "80::1", "2002:7f00:1::", "64:ff9b::7f00:1", "2001:db8::1"])
def test_nonpublic_endpoints(ip):
    with pytest.raises(tx.Problem):
        tx.public_address(ip)


@pytest.mark.parametrize("url", [
    "http://example.org/video", "https://user" + "@example.org/clip", "https://localhost/clip",
    "https://metadata.google.internal/clip", "https://[::1]/clip", "https://example.org:80/clip",
    "https://example.org/bad\nheader", "https://example.org/video#secret", "https://127.1/video",
    "https://example.org/a.m3u8?x", "https://example.org/list.mpd", "file:clip", "concat:a|b", "data:text/plain,x",
])
def test_non_video_targets(url):
    with pytest.raises(tx.Problem):
        tx.target(url)


def test_tls_connect_pins_peer_and_name(monkeypatch):
    original = ("93.184.216.34", 443)
    events = []
    peers = [original, original]

    class Socket:
        def settimeout(self, value):
            assert 0 < value <= 10

        def connect(self, addr):
            assert addr == original
            events.append("connect")

        def getpeername(self):
            return peers.pop(0)

        def close(self):
            events.append("close")

    class Context:
        def wrap_socket(self, sock, server_hostname):
            events.append(server_hostname)
            return sock

    client = tx.PinnedHTTPS("clips.example.org", (socket.AF_INET, original), time.monotonic() + 20)
    client._context = Context()
    monkeypatch.setattr(socket, "socket", lambda *a: Socket())
    client.connect()
    client.close()
    assert events == ["connect", "clips.example.org", "close"]
    for wrong in [("127.0.0.1", 443), ("93.184.216.35", 443)]:
        peers[:] = [wrong]
        with pytest.raises(tx.Problem, match="address"):
            client.connect()
        peers[:] = [original, wrong]
        with pytest.raises(tx.Problem, match="address"):
            client.connect()


class Response(io.BytesIO):
    def __init__(self, data=b"", location=None, length=None):
        super().__init__(data)
        self.headers = Message()
        self.status = 200 if location is None else 302
        if location is not None:
            self.headers["Location"] = location
        if length is not None:
            self.headers["Content-Length"] = str(length)

    def getheader(self, name, default):
        return self.headers.get(name, default)


@pytest.fixture
def https(monkeypatch):
    responses, calls = [], []

    class Endpoint:
        sock = None

        def __init__(self, host, address, deadline):
            assert host == address

        def connect(self):
            pass

        def request(self, method, resource, headers):
            assert method == "GET" and set(headers) == {"Accept", "Accept-Encoding", "Connection"}

        def getresponse(self):
            return responses.pop(0)

        def close(self):
            pass

    def resolve(host, deadline):
        calls.append(host)
        if host == "bad.example.org":
            raise tx.Problem("address")
        return host

    monkeypatch.setattr(tx, "PinnedHTTPS", Endpoint)
    monkeypatch.setattr(tx, "resolve", resolve)
    return responses, calls


def test_direct_link_and_redirect_revalidation(https, tmp_path):
    responses, calls = https
    responses.extend([Response(location="/other"), Response(location="https://cdn.example.org/clip"),
                      Response(b"clip", length=4)])
    url = "https://films.example.org/video"
    item = tmp_path / "example"
    assert tx.Downloader(tx.Limits()).fetch(url, item, threading.Event()) == 4
    assert item.read_bytes() == b"clip"
    assert calls == ["films.example.org", "films.example.org", "cdn.example.org"]


@pytest.mark.parametrize("redirect", ["https://bad.example.org", "https://127.0.0.1/", "file:other",
                                      "//account" + "@example.org/video", "http://example.org/"])
def test_disallowed_redirect(https, tmp_path, redirect):
    responses, _ = https
    responses.append(Response(location=redirect))
    with pytest.raises(tx.Problem):
        tx.Downloader(tx.Limits()).fetch("https://example.org/video", tmp_path / "ignored", threading.Event())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["size", "long", "short", "loop", "rate", "type", "duplicate"])
def test_limits(https, tmp_path, case):
    responses, _ = https
    limits = tx.Limits(source_bytes=3, redirects=1, requests_per_minute=1 if case == "rate" else 5)
    response = Response(b"clip" if case == "long" else b"x")
    responses.append(response)
    if case in ("rate", "loop"):
        responses[:] = [Response(location="/again") for _ in range(2)]
    elif case == "size":
        response.headers["Content-Length"] = "4"
    elif case == "short":
        response.headers["Content-Length"] = "2"
    elif case == "duplicate":
        response.headers["Content-Length"] = "1"
        response.headers["Content-Length"] = "1"
    elif case == "type":
        response.headers["Content-Type"] = "application/dash+xml"
    with pytest.raises(tx.Problem):
        tx.Downloader(limits).fetch("https://example.org/clip", tmp_path / "part", threading.Event())


def test_a_web_page_address_is_named_as_such(https, tmp_path):
    responses, _ = https
    response = Response(b"<!doctype html>")
    response.headers["Content-Type"] = "text/html; charset=utf-8"
    responses.append(response)
    with pytest.raises(tx.Problem) as caught:
        tx.Downloader(tx.Limits()).fetch("https://example.org/watch", tmp_path / "part", threading.Event())
    assert caught.value.code == "page" and not list(tmp_path.iterdir())


def test_timeout_and_disk(tmp_path, monkeypatch):
    dest = tmp_path / "empty"
    with pytest.raises(tx.Problem, match="timeout"):
        tx.transfer(io.BytesIO(b"x"), dest, 1, tx.Limits(), time.monotonic() - 1, threading.Event())
    monkeypatch.setattr(tx, "remaining", lambda path: 0)
    with pytest.raises(tx.Problem, match="disk"):
        tx.transfer(io.BytesIO(b"x"), tmp_path / "missing", 1, tx.Limits(), time.monotonic() + 1, threading.Event())


@pytest.mark.parametrize("where", ["name", "connect", "certificate", "reply"])
def test_a_site_that_cannot_be_reached_is_named_as_such(monkeypatch, tmp_path, where):
    failure = {"name": socket.gaierror, "connect": TimeoutError, "certificate": ssl.SSLCertVerificationError,
               "reply": http.client.RemoteDisconnected}[where]

    def fail(*args, **kwargs):
        raise failure("no")

    class Endpoint:
        sock = None

        def __init__(self, host, address, deadline):
            pass

        connect = fail if where in ("connect", "certificate") else lambda self: None
        getresponse = fail if where == "reply" else lambda self: None

        def request(self, *args, **kwargs):
            pass

        def close(self):
            pass

    if where == "name":
        monkeypatch.setattr(socket, "getaddrinfo", fail)
    else:
        monkeypatch.setattr(tx, "resolve", lambda host, deadline: host)
        monkeypatch.setattr(tx, "PinnedHTTPS", Endpoint)
    with pytest.raises(tx.Problem) as caught:
        tx.Downloader(tx.Limits()).fetch("https://films.example.org/video", tmp_path / "part", threading.Event())
    assert caught.value.code == "connect" and not list(tmp_path.iterdir())


def test_a_site_that_answers_with_an_error_was_reached(https, tmp_path):
    responses, _ = https
    response = Response(b"no")
    response.status = 404
    responses.append(response)
    with pytest.raises(tx.Problem) as caught:
        tx.Downloader(tx.Limits()).fetch("https://example.org/gone", tmp_path / "part", threading.Event())
    assert caught.value.code == "network"

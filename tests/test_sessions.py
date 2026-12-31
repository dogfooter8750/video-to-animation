# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Run the real HTTP, FFmpeg and queue path with deterministic test output."""
from contextlib import closing, contextmanager, suppress
import errno
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import threading
import time

import pytest

from motion import paths, scenes, server, sessions, steps, transfer, web_media
from motion.models import atomic_json, digest
from motion.tool_paths import find_media_tool
from motion.web_media import interval, inspect_video

PICK = {"frame": 0, "point": [.5, .35], "exclude": [[.9, .8]]}


class FakeBackend:
    def __init__(self, expected=PICK):
        self.expected = expected
        self.hold = threading.Event()
        self.entered = threading.Event()
        self.error = False
        self.calls = []

    def process(self, stage, folder, run, selection, progress, cancel):
        if self.expected is not None:
            assert selection == self.expected
        self.calls.append(stage)
        progress(1, 2)
        self.entered.set()
        while self.hold.is_set():
            if cancel.wait(.02):
                return
        if self.error:
            raise RuntimeError("private diagnostic")
        if stage == "convert":
            shutil.copyfile(paths.ROOT / "assets/mannequin/mannequin.fbx", folder / "motion.fbx")
            shutil.copyfile(folder / "motion.fbx", folder / "inplace.fbx")
            shutil.copyfile(folder / "clip.mp4", folder / "compare.mp4")
            (folder / "terms.txt").write_bytes(b"Test data only")
            (folder / "contacts.json").write_bytes(b"[]")
            atomic_json(folder / "draft.json", {"engine": {"commercial_ok": True, "license_snapshot": "terms.txt"}})
            atomic_json(folder / "verified.json", {
                "run": run, "ok": True, "clip": digest(folder / "clip.mp4"),
                "terms": digest(folder / "terms.txt"), "draft": digest(folder / "draft.json"),
                "files": {key: digest(folder / name) for key, (name, _) in sessions.OUTPUTS.items() if key != "face"},
            })
        progress(2, 2)


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    try:
        command = find_media_tool("ffmpeg")
        find_media_tool("ffprobe")
    except FileNotFoundError:
        pytest.skip("FFmpeg is needed for integration tests")
    p = tmp_path_factory.mktemp("media") / "short.mp4"
    subprocess.run([command, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=1",
                    "-c:v", "libx264", str(p)], env=paths.child_env(), check=True, timeout=20)
    return p.read_bytes()


def ogg(tmp_path_factory, *streams):
    try:
        command = find_media_tool("ffmpeg")
        find_media_tool("ffprobe")
    except FileNotFoundError:
        pytest.skip("FFmpeg is needed for integration tests")
    known = subprocess.run([command, "-hide_banner", "-encoders"], env=paths.child_env(), capture_output=True, timeout=20).stdout
    if missing := [s for s in streams if s in ("libtheora", "libvorbis") and s.encode() not in known]:
        pytest.skip(f"this FFmpeg cannot write {missing[0]}")          # the one from Homebrew
    p = tmp_path_factory.mktemp("ogg") / "short.ogv"
    subprocess.run([command, "-nostdin", "-v", "error", *streams, str(p)],
                   env=paths.child_env(), check=True, timeout=20)
    return p.read_bytes()


@contextmanager
def running(tmp_path, backend=None, **options):
    with server.create_server({}, root=tmp_path / "data", backend=backend, **options) as app:
        thread = threading.Thread(target=app.serve_forever, args=(.03,), daemon=True)
        thread.start()
        try:
            yield Client(app)
        finally:
            app.shutdown()
            thread.join(timeout=3)


PATIENCE = 30       # seconds: on a PC that is busy with something else, cutting a clip alone can take ten


class Client:
    def __init__(self, app):
        self.app = app

    def call(self, path, data=None, status=200, **extra):
        headers = {"Origin": "http://" + self.app.address, "X-VTA-Request": "1"}
        if isinstance(data, bytes):
            headers["Content-Type"] = "application/octet-stream"
        elif data is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(data).encode()
        conn = http.client.HTTPConnection(self.app.address, timeout=PATIENCE)
        try:
            conn.request("GET" if data is None else "POST", "/api/" + path, data, headers | extra)
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == status, (resp.status, raw[:100])
            if resp.headers.get("Content-Disposition") or resp.headers.get_content_type() == "video/mp4":
                return raw
            return json.loads(raw)
        finally:
            conn.close()

    def wait(self, key, state):
        end = time.monotonic() + PATIENCE
        while time.monotonic() < end:
            data = self.call("jobs/" + key)
            if data["state"] == state:
                return data
            time.sleep(.025)
        pytest.fail(str(data))

    def create(self, movie):
        upload = self.call("uploads", movie, 201, **{"Content-Disposition": 'attachment; filename="../../other.x"'})
        assert "path" not in upload and "sha256" not in upload and upload["width"] == 192
        body = {"upload": upload["upload"], "start": .1, "end": .9}
        assert self.call("jobs", body | {"path": "other"}, 400)["error"] == "fields"
        self.call("jobs", body | {"end": 25}, 422)
        key = self.call("jobs", body, 202)["id"]
        assert key != upload["upload"]
        self.call("jobs", body, 404)
        data = self.wait(key, "needs_user")
        assert data["frames"] == 24 and data["fps"] == 30
        return key


def test_upload_to_download(tmp_path, movie):
    """The files of a finished conversion can be saved at once. Every other check stays."""
    fake = FakeBackend()
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        prefix = "jobs/" + key + "/"
        root = api.app.sessions.jobs / key
        assert not (tmp_path / "other.x").exists()
        assert api.call("jobs")["jobs"][0]["id"] == key
        assert api.call("jobs/" + key)["files"] == []
        for path in ("motion", "inplace", "contacts", "compare"):
            api.call(prefix + "files/" + path, status=403)
        assert api.call(prefix + "files/clip") == (root / "clip.mp4").read_bytes()       # their own video, already cut
        for bad in ({"frame": 24}, {"point": [2, 1]}, {"point": [True, .3]}, {"exclude": [[-.01, .7]]}):
            api.call(prefix + "select", PICK | bad, 400)
        api.call(prefix + "select", PICK)
        assert set(api.wait(key, "done")["files"]) == {"motion", "inplace", "contacts", "compare"}
        assert api.call(prefix + "files/motion") == (root / "motion.fbx").read_bytes()
        assert api.call(prefix + "files/inplace") == (root / "inplace.fbx").read_bytes()
        assert api.call(prefix + "files/contacts") == b"[]"
        assert api.call(prefix + "files/compare") == (root / "compare.mp4").read_bytes()
        assert api.call(prefix + "files/clip") == (root / "clip.mp4").read_bytes()
        for path in ("../source.bin", "draft.json", "session.json", "%2e%2e/clip.mp4", "motion?path=x"):
            api.call(prefix + "files/" + path, status=404)
        assert fake.calls == ["track", "convert"]
        for name in ("clip.mp4", "clip.json", "draft.json", "terms.txt", "verified.json", "motion.fbx"):
            path = root / name
            previous = path.read_bytes()
            path.write_bytes(b"invalid")
            api.call(prefix + "files/motion", status=403)
            if name in ("clip.mp4", "clip.json"):
                api.call(prefix + "files/clip", status=403)
            path.write_bytes(previous)
        assert api.call(prefix + "files/motion").startswith(b"Kaydara")
        # A new conversion takes the files back until it is finished.
        fake.entered.clear()
        fake.hold.set()
        api.call(prefix + "select", PICK)
        assert fake.entered.wait(PATIENCE) and api.call("jobs/" + key)["files"] == []
        for path in ("motion", "inplace", "contacts", "compare"):
            api.call(prefix + "files/" + path, status=403)
        fake.hold.clear()
        assert "motion" in api.wait(key, "done")["files"]


def test_nothing_is_confirmed_before_saving(tmp_path, movie):
    """Older versions asked where the video came from. That address now answers as any unknown one does."""
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        route = "jobs/" + key + "/"
        for body in ({"kind": "self_shot", "confirmed": True}, {"confirmed": False}):
            assert api.call(route + "rights", body, 404) == api.call(route + "unknown", body, 404) == {"error": "missing"}
        api.call(route + "select", PICK)
        view = api.wait(key, "done")
        assert view["files"] and not {"confirmed", "kind"} & view.keys()
        assert not (api.app.sessions.jobs / key / "rights.json").exists()


@pytest.mark.parametrize("old", [b'{"kind": "self_shot", "confirmed": true}', b'{"kind": "other", "confirmed": false}',
                                 b"not JSON"])
def test_a_job_of_an_older_version_opens_and_saves(tmp_path, movie, old):
    """Its folder still holds the answer to that question. It is not read, and it is not deleted either."""
    backend = Busy()
    with running(tmp_path, backend) as api:
        key = long_job(api, three_seconds(tmp_path, movie))
        file = api.app.sessions.jobs / key / "rights.json"
        file.write_bytes(old)
        api.call(f"jobs/{key}/select", PICK)
        files = api.wait(key, "done")["files"]
        assert set(files) == sessions.OUTPUTS.keys() - {"face"}
    with running(tmp_path, backend) as api:                     # opened again later
        view = api.call("jobs/" + key)
        assert (view["state"], view["files"]) == ("done", files) and not {"confirmed", "kind"} & view.keys()
        for name in files:
            assert api.call(f"jobs/{key}/files/{name}")
        api.call(f"jobs/{key}/select", TRIAL)
        assert set(api.wait(key, "done")["files"]) == set(files)
        api.call(f"jobs/{key}/range", {"start": 0, "end": 1})
        assert api.wait(key, "needs_user")["files"] == [] and file.read_bytes() == old


def test_engine_terms_are_required_even_with_matching_hashes(tmp_path, movie):
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        prefix = "jobs/" + key + "/"
        api.call(prefix + "select", PICK)
        assert api.wait(key, "done")["files"]
        root = api.app.sessions.jobs / key
        draft = sessions.read(root, "draft.json")
        report = sessions.read(root, "verified.json")
        draft["engine"]["commercial_ok"] = False
        atomic_json(root / "draft.json", draft)
        report["draft"] = digest(root / "draft.json")
        atomic_json(root / "verified.json", report)
        assert api.call("jobs/" + key)["files"] == []
        for name in sessions.OUTPUTS:
            api.call(prefix + "files/" + name, status=403)


def test_concurrent_queue_cancel_and_reselect(tmp_path, movie):
    mock = FakeBackend()
    mock.hold.set()
    with running(tmp_path, mock) as api:
        first, second = api.create(movie), api.create(movie)
        a, b = "jobs/" + first + "/", "jobs/" + second + "/"
        api.call(a + "select", PICK)
        assert mock.entered.wait(5)
        api.call(a + "select", PICK, 409)
        assert api.call(b + "select", PICK)["state"] == "queued"
        assert api.call(b + "cancel", {})["state"] == "canceled"
        assert mock.calls == ["track"]
        api.call(a + "cancel", {})
        api.wait(first, "canceled")
        mock.hold.clear()
        mock.error = True
        api.call(a + "resume", {})
        assert api.wait(first, "failed")["error"] == "processing"
        mock.error = False
        api.call(a + "select", PICK)
        api.wait(first, "done")
        api.call(b + "resume", {})
        api.wait(second, "done")
        assert mock.calls[-4:] == ["track", "convert", "track", "convert"]


def test_recover_on_relaunch(tmp_path, movie):
    mock = FakeBackend()
    mock.hold.set()
    with running(tmp_path, mock) as api:
        key = api.create(movie)
        api.call("jobs/" + key + "/select", PICK)
        assert mock.entered.wait(5)
        with pytest.raises(OSError):
            sessions.Sessions(root=tmp_path / "data")
    mock.hold.clear()
    with running(tmp_path, mock) as api:
        api.wait(key, "interrupted")
        api.call("jobs/" + key + "/resume", {})
        api.wait(key, "done")
        path = api.app.sessions.jobs / key
        doc = sessions.read(path, "session.json")
        atomic_json(path / "session.json", doc | {"state": "running"})
    with running(tmp_path, mock) as api:
        assert api.wait(key, "interrupted")["error"] == "restart"


def test_dispatch_cancel_then_immediate_resume(tmp_path, movie, monkeypatch):
    claimed, release = threading.Event(), threading.Event()
    with running(tmp_path) as api:
        service = api.app.sessions
        work = service._run

        def pause(*args):
            claimed.set()
            assert release.wait(5)
            return work(*args)

        monkeypatch.setattr(service, "_run", pause)
        upload = api.call("uploads", movie, 201)["upload"]
        key = api.call("jobs", {"upload": upload, "start": 0, "end": 1}, 202)["id"]
        try:
            assert claimed.wait(5)
            assert api.call("jobs/" + key + "/cancel", {})["state"] == "canceling"
            api.call("jobs/" + key + "/resume", {}, 409)
        finally:
            release.set()
        api.wait(key, "canceled")
        api.call("jobs/" + key + "/resume", {})
        api.wait(key, "needs_user")
        assert key not in service.active


@pytest.mark.parametrize("name", ["motion", "clip"])
def test_a_conversion_started_during_the_file_check_stops_the_download(tmp_path, movie, monkeypatch, name):
    """Hashing a large file takes a while, and other requests go on meanwhile."""
    fake = FakeBackend()
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        route = "jobs/" + key + "/"
        api.call(route + "select", PICK)
        api.wait(key, "done")
        before = api.call(route + "files/" + name)
        service, digest_file, starts = api.app.sessions, sessions.hashlib.file_digest, []

        def start_again(stream, method):
            result = digest_file(stream, method)
            if not starts and os.path.splitext(os.path.basename(stream.name))[0] == name:
                starts.append(service.action(key, "select", PICK)["state"])
            return result

        fake.hold.set()
        monkeypatch.setattr(sessions.hashlib, "file_digest", start_again)
        assert api.call(route + "files/" + name, status=403)["error"] == "unavailable" and starts == ["queued"]
        fake.hold.clear()
        api.wait(key, "done")
        assert api.call(route + "files/" + name) == before


def test_a_new_video_that_is_still_being_read_becomes_a_job(tmp_path, movie, monkeypatch):
    refused, move, rename = [], os.replace, Path.rename

    def busy(real):
        def once(src, dst, *args):
            if Path(src).parent.name == "incoming" and len(refused) < 3:
                refused.append(src)
                raise PermissionError
            return real(src, dst, *args)
        return once

    monkeypatch.setattr(os, "replace", busy(move))
    monkeypatch.setattr(Path, "rename", busy(rename))
    with running(tmp_path) as api:
        api.create(movie)
    assert len(refused) == 3


def test_links_go_through_identical_intake(tmp_path, movie, monkeypatch):
    def fake_download(self, url, path, stop):
        assert url.endswith("/test")
        return path.write_bytes(movie)

    monkeypatch.setattr(transfer.Downloader, "fetch", fake_download)
    with running(tmp_path) as api:
        info = api.call("links", {"url": "https://example.org/test"}, 201)
        assert info["seconds"] == 1
        doc = api.call("jobs", {"upload": info["upload"], "start": 0, "end": 1}, 202)
        assert api.wait(doc["id"], "needs_user")["available"] is False
        api.call("jobs/" + doc["id"] + "/select", PICK, 503)
        assert not any(b"example.org" in p.read_bytes() for p in api.app.sessions.jobs.rglob("*.json"))


def test_request_boundary_and_partial_cleanup(tmp_path):
    with running(tmp_path, limits=transfer.Limits(source_bytes=50)) as api:
        assert api.app.server_address[0] == "127.0.0.1"
        for bad in ({"Host": "other"}, {"Origin": "null"}, {"Origin": "https://example.org"},
                    {"X-VTA-Request": ""}, {"Sec-Fetch-Site": "cross-site"}):
            api.call("uploads", b"bad", 403, **bad)
        api.call("uploads", b"x" * 64, 413)
        api.call("uploads", b"", 400)
        api.call("uploads", b"plain text", 415)
        api.call("uploads", b"#EXTM3U\nfile:other", 415)
        api.call("uploads", b"1234ftypgarbage", 422)
        api.call("uploads", b"x", 415, **{"Content-Type": "video/mp4"})
        api.call("jobs", {"upload": "../outside", "start": 0, "end": 1}, 404)
        api.call("jobs", {"video": "ignored"}, 400)
        api.call("links", {"url": "file:other"}, 400)
        for framing, status in [("", 411), ("Transfer-Encoding: chunked\r\n", 400),
                                ("Content-Length: 1\r\nContent-Length: 2\r\n", 400), ("Content-Length: 5\r\n", 400)]:
            with socket.create_connection(api.app.server_address, timeout=4) as peer:
                msg = (f"POST /api/uploads HTTP/1.1\r\nHost: {api.app.address}\r\nOrigin: http://{api.app.address}\r\n"
                       "X-VTA-Request: 1\r\nContent-Type: application/octet-stream\r\n" + framing + "\r\nx")
                peer.sendall(msg.encode())
                peer.shutdown(socket.SHUT_WR)
                assert f" {status} ".encode() in peer.recv(512)
        assert not list(api.app.sessions.uploads.iterdir())


@pytest.mark.parametrize("case,status,error", [("disk", 507, "disk"), ("disk while copying", 507, "disk"),
                                               ("large", 413, "too_large"), ("busy", 429, "busy")])
def test_refusal_reaches_a_client_that_is_still_sending(tmp_path, monkeypatch, case, status, error):
    # A browser looks for the answer after it has sent the whole file. The server used to close before that.
    def file():
        for _ in range(4):
            yield bytes(transfer.MIB)
            time.sleep(.1)

    room = iter([paths.GIB] * 3)
    if case.startswith("disk"):
        monkeypatch.setattr(transfer, "remaining", lambda _: next(room, 0) if "copying" in case else 0)
    limits = transfer.Limits(source_bytes=transfer.MIB) if case == "large" else transfer.Limits()
    with running(tmp_path, limits=limits) as api:
        if case == "busy":
            api.app.sessions.receiving.update(["one", "two"])
        conn = http.client.HTTPConnection(api.app.address, timeout=8)
        with closing(conn):
            conn.request("POST", "/api/uploads", file(), {
                "Origin": "http://" + api.app.address, "X-VTA-Request": "1", "Content-Type": "application/octet-stream",
                "Content-Length": str(4 * transfer.MIB)})
            answer = conn.getresponse()
            assert (answer.status, json.loads(answer.read())) == (status, {"error": error})
        api.app.sessions.receiving.difference_update(["one", "two"])
        assert not api.app.sessions.receiving and not list(api.app.sessions.uploads.iterdir())


@pytest.mark.parametrize("case", ["keeps sending", "says nothing", "other site"])
def test_refused_client_cannot_hold_the_server(tmp_path, monkeypatch, case):
    short = {"keeps sending": "REFUSED_SECONDS", "says nothing": "SILENT_SECONDS", "other site": "FOREIGN_SECONDS"}[case]
    for name in ("REFUSED_SECONDS", "SILENT_SECONDS", "FOREIGN_SECONDS"):
        monkeypatch.setattr(server, name, .3 if name == short else 60)
    monkeypatch.setattr(transfer, "remaining", lambda _: 0)
    with running(tmp_path) as api, socket.create_connection(api.app.server_address, timeout=4) as peer:
        origin = "https://example.org" if case == "other site" else "http://" + api.app.address
        peer.sendall((f"POST /api/uploads HTTP/1.1\r\nHost: {api.app.address}\r\nOrigin: {origin}\r\n"
                      "X-VTA-Request: 1\r\nContent-Type: application/octet-stream\r\n"
                      f"Content-Length: {400 * transfer.MIB}\r\n\r\n").encode())
        assert (b" 403 " if case == "other site" else b" 507 ") in peer.recv(512)
        end = time.monotonic() + 8
        while api.app.capacity._value < 12 and time.monotonic() < end:     # its place among the 12 connections
            if case != "says nothing":
                with suppress(OSError):
                    peer.sendall(bytes(4096))
            time.sleep(.01)
        assert api.app.capacity._value == 12


def test_expiry_and_orphans(tmp_path, movie):
    with running(tmp_path, limits=transfer.Limits(expiry=0)) as api:
        key = api.call("uploads", movie, 201)["upload"]
        api.call("jobs", {"upload": key, "start": 0, "end": .5}, 410)
        api.call("uploads", movie, 201)
        api.app.sessions.clean()
        assert not list(api.app.sessions.uploads.iterdir())
        orphan = api.app.sessions.uploads / ("a" * 32)
        orphan.mkdir()
        (orphan / "stream.part").write_bytes(b"part")
    with running(tmp_path):
        assert not orphan.exists()


def test_a_scan_cut_off_with_the_program_leaves_no_copy(tmp_path, movie, monkeypatch):
    """Its small video can be watched like the original, so the next start has to take that away as well."""
    incoming, kept, media = tmp_path / "data/incoming", tmp_path / "kept", scenes.media

    def seen(*args):
        media(*args)
        shutil.copytree(incoming, kept)           # what is there when the program is closed at this moment

    monkeypatch.setattr(scenes, "media", seen)
    with running(tmp_path) as api:
        api.call("uploads", movie, 201)
    upload, = kept.iterdir()
    assert {path.name for path in upload.glob("scene-*/*")} == {"frames.gray", "strip.jpg", "overview.mp4"}
    (upload / "strip.part").write_bytes(b"part")  # the pictures are made after a scan that ran out of time
    shutil.rmtree(incoming)
    kept.rename(incoming)
    with running(tmp_path):
        assert not list(incoming.iterdir())


@pytest.mark.parametrize("state", ["done", "failed"])
def test_a_full_disk_at_the_end_does_not_lock_the_job(tmp_path, movie, monkeypatch, state):
    """How it ended cannot be written down. The job then read as running until the next start, and nobody could delete
    it to make room."""
    fake, full, write = FakeBackend(), [True], sessions.atomic_json
    fake.error = state == "failed"

    def atomic(path, data):
        if full and data.get("state") == state:
            raise OSError(errno.ENOSPC, "No space left on device")
        write(path, data)

    monkeypatch.setattr(sessions, "atomic_json", atomic)
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        route = "jobs/" + key + "/"
        api.call(route + "select", PICK)
        data = api.wait(key, state)
        assert data["error"] == ("processing" if fake.error else None) and bool(data["files"]) != fake.error
        assert api.call("jobs")["jobs"][0]["state"] == state
        if fake.error:
            full.clear()
            fake.error = False
            api.call(route + "resume", {})
            assert api.wait(key, "done")["files"]
        api.call(route + "delete", {"confirm": True})
        assert api.call("jobs") == {"jobs": []}


def test_a_disk_that_hangs_does_not_stop_the_answers(tmp_path):
    """Windows tidied the disk during a conversion, and a small answer took 17 seconds. When it is time to look for old
    uploads meanwhile, that must not keep the thread that takes the next request."""
    with running(tmp_path) as api:
        with api.app.sessions.lock:                    # held by a request that waits for the disk
            api.app.next_cleanup = 0
            time.sleep(.3)
            conn = http.client.HTTPConnection(api.app.address, timeout=5)
            conn.request("GET", "/status.json")
            assert conn.getresponse().status == 200
            conn.close()
        assert api.call("jobs") == {"jobs": []}


def test_requests_wait_for_their_turn(tmp_path):
    """A refused request looks like an app that has stopped. Nobody takes these yet, as while the PC hangs."""
    peers = []
    with server.create_server({}, root=tmp_path / "data") as app:
        try:
            for _ in range(20):
                peers.append(socket.create_connection(app.server_address, timeout=5))
        finally:
            for peer in peers:
                peer.close()
    assert len(peers) == 20


@pytest.mark.parametrize("frames,timestamp,expected", [
    (90, 3_000_000, 3.0), (90, 2_966_667, 3.0),
    (89, 2_966_667, 2.966667), (90, 2_900_000, 2.9),
])
def test_decoded_duration_accounts_for_last_frame(monkeypatch, frames, timestamp, expected):
    monkeypatch.setattr(web_media, "probe", lambda *args: {"seconds": 3.0, "fps": 30})
    monkeypatch.setattr(web_media, "source_args", lambda *args: [])
    monkeypatch.setattr(web_media, "media", lambda *args: f"frame={frames}\nout_time_us={timestamp}")
    assert inspect_video(None, transfer.Limits(), threading.Event())["seconds"] == expected


def test_actual_video_limit_and_frame_budget(tmp_path, movie):
    path = tmp_path / "movie"
    path.write_bytes(movie)
    with pytest.raises(transfer.Problem, match="duration"):
        inspect_video(path, transfer.Limits(source_seconds=.5), threading.Event())
    for rate, span in ((30, 20), (60, 10), (120, 10)):
        meta = {"seconds": 30, "fps": rate, "rate": str(rate)}
        assert interval(meta, 0, span)["end"] == span
        with pytest.raises(transfer.Problem):
            interval(meta, 0, span + .1)


def test_memory_refresh_returns_new_value_without_restarting(tmp_path, monkeypatch):
    from motion import doctor
    values = iter([2379, 4112])
    monkeypatch.setattr(doctor, "system", lambda: "windows")           # a Mac has no memory of its own for graphics
    monkeypatch.setattr(doctor, "gpu_info", lambda: {"vram": 6144, "capability": 7.5, "free": next(values)})
    with running(tmp_path) as api:
        api.call("memory", {"command": "invalid"}, 400)
        low = api.call("memory", {})
        assert low["gpu"]["free"] == 2379
        assert low["checks"] == {"vram": True, "free_vram": False}
        assert api.call("memory", {})["checks"]["free_vram"] is True
        monkeypatch.setattr(doctor, "gpu_info", lambda: {})
        api.call("memory", {}, 503)


def test_short_trial_preserves_picked_frame_and_original_range(tmp_path, movie):
    # Reuse the one-second file three times, without decoding and encoding it again.
    short = tmp_path / "one.mp4"
    short.write_bytes(movie)
    path = tmp_path / "full.mp4"
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-stream_loop", "2",
                    "-i", str(short), "-c:v", "copy", str(path)],
                   env=paths.child_env(), check=True, timeout=20)
    fake = FakeBackend(PICK | {"frame": 58})
    with running(tmp_path, fake) as api:
        upload = api.call("uploads", path.read_bytes(), 201)
        span = {"start": 0, "end": 3}
        key = api.call("jobs", {"upload": upload["upload"], **span}, 202)["id"]
        api.wait(key, "needs_user")
        route = "jobs/" + key + "/"
        api.call(route + "select", PICK | {"trial": 1}, 400)
        api.call(route + "select", PICK | {"trial": True, "frame": 88})
        data = api.wait(key, "done")
        assert data["frames"] == 60 and data["range"] == {"start": 1, "end": 3}
        assert data["trial"] == span and data["picked"] == {"frame": 58, "points": [PICK["point"]]}
        api.call(route + "range", data["trial"])
        full = api.wait(key, "needs_user")
        assert full["frames"] == 90 and full["trial"] is None and full["picked"] is None
        assert fake.calls == ["track", "convert"]


def with_shares(fake, shares):
    """What the real program writes into its report when it has read the hands."""
    process = fake.process

    def wrapped(stage, folder, run, selection, progress, cancel):
        process(stage, folder, run, selection, progress, cancel)
        if stage == "convert" and (selection.get("fingers") or shares != [.8, .25]):
            atomic_json(folder / "verified.json", sessions.read(folder, "verified.json") | {"fingers": shares})
    fake.process = wrapped
    return fake


def test_fingers_are_a_field_of_the_selection_only_when_they_are_on(tmp_path, movie):
    fake = with_shares(FakeBackend(expected=None), [.8, .25])
    given, process = [], fake.process
    fake.process = lambda stage, folder, run, selection, *rest: (
        given.append(selection), process(stage, folder, run, selection, *rest))
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        route = f"jobs/{key}/"
        for wrong in (1, 0, "true", None, []):
            assert api.call(route + "select", PICK | {"fingers": wrong}, 400)["error"] == "fields"
        picked = {"frame": 0, "points": [PICK["point"]]}
        view = api.call("jobs/" + key)
        assert view["picked"] is None and view["fingers"] is None and view["state"] == "needs_user" and given == []
        for fingers, selection, shares in ((True, PICK | {"fingers": True}, [.8, .25]), (False, PICK, None),
                                           (True, PICK | {"fingers": True}, [.8, .25])):
            given.clear()
            api.call(route + "select", PICK | {"fingers": fingers})
            done = api.wait(key, "done")
            assert given == [selection] * 2 == [sessions.read(api.app.sessions.jobs / key, "session.json")["selection"]] * 2
            assert done["picked"] == picked | ({"fingers": True} if fingers else {}) and done["fingers"] == shares
            assert [s["key"] for s in done["progress"]["steps"]].count("hands") == fingers
        given.clear()
        api.call(route + "select", PICK)                     # nothing said about them is the same as off
        assert api.wait(key, "done")["fingers"] is None and given == [PICK] * 2


def with_face(fake, face):
    """A program that reads a face into `face` of the frames, and leaves its file only when it did, as the real one."""
    process = fake.process

    def wrapped(stage, folder, run, selection, progress, cancel):
        process(stage, folder, run, selection, progress, cancel)
        if stage == "convert":
            report = sessions.read(folder, "verified.json")
            (folder / "face.csv").unlink(missing_ok=True)
            if selection.get("fingers"):
                report["face"] = face
                if face:
                    (folder / "face.csv").write_bytes(b"Timecode\n")
                    report["files"]["face"] = digest(folder / "face.csv")
            atomic_json(folder / "verified.json", report)
    fake.process = wrapped
    return fake


def test_a_face_is_a_file_and_a_share_of_the_result(tmp_path, movie):
    with running(tmp_path, with_face(FakeBackend(expected=None), .661)) as api:
        key = api.create(movie)
        route, root = f"jobs/{key}/", api.app.sessions.jobs / key
        assert api.call("jobs/" + key)["face"] is None
        api.call(route + "select", PICK | {"fingers": True})
        on = api.wait(key, "done")
        assert on["face"] == .661 and set(on["files"]) == set(sessions.OUTPUTS)
        assert [s["key"] for s in on["progress"]["steps"]][-4:-1] == ["smooth", "face", "export"]
        assert api.call(route + "files/face") == b"Timecode\n"
        conn = http.client.HTTPConnection(api.app.address, timeout=PATIENCE)
        try:
            conn.request("GET", f"/api/{route}files/face", headers={"Origin": "http://" + api.app.address, "X-VTA-Request": "1"})
            reply = conn.getresponse()
            assert reply.getheader("Content-Type").startswith("text/csv") and "face.csv" in reply.getheader("Content-Disposition")
        finally:
            conn.close()
        stopped = sessions.read(root, "session.json") | {"stage": "preview"}      # while the preview was drawn
        assert sessions.verified_export(root, stopped)
        (root / "face.csv").write_bytes(b"changed")
        assert not sessions.verified_export(root, stopped)
        view = api.call("jobs/" + key)
        assert "face" not in view["files"]
        api.call(route + "files/face", status=403)
        api.call(route + "select", PICK)                     # off again: nothing of it is shown or given out
        off = api.wait(key, "done")
        assert off["face"] is None and off["fingers"] is None and set(off["files"]) == sessions.OUTPUTS.keys() - {"face"}
        assert "face" not in [s["key"] for s in off["progress"]["steps"]] and not (root / "face.csv").exists()
        api.call(route + "files/face", status=403)


def test_a_result_whose_face_does_not_match_its_record_is_no_result(tmp_path, movie):
    fake = with_face(FakeBackend(expected=None), .5)
    process = fake.process

    def spoiled(stage, folder, *rest):
        process(stage, folder, *rest)
        if stage == "convert":
            (folder / "face.csv").write_bytes(b"of another conversion")
    fake.process = spoiled
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK | {"fingers": True})
        failed = api.wait(key, "failed")
        assert failed["files"] == [] and failed["face"] is None


@pytest.mark.parametrize("face,shown", [(0, 0), (1, 1), (True, None), (1.5, None), (-.1, None), ("1", None), ([.5], None)])
def test_a_strange_share_of_the_face_is_not_shown(tmp_path, movie, face, shown):
    with running(tmp_path, with_face(FakeBackend(expected=None), face)) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK | {"fingers": True})
        done = api.wait(key, "done")
        assert done["face"] == shown and type(done["face"]) is type(shown) and ("face" in done["files"]) == bool(face)


def test_a_stopped_job_goes_on_with_its_fingers(tmp_path, movie):
    fake = FakeBackend(PICK | {"fingers": True})             # it refuses any other selection
    fake.hold.set()
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK | {"fingers": True})
        assert fake.entered.wait(5)
        api.call(f"jobs/{key}/cancel", {})
        assert api.wait(key, "canceled")["picked"]["fingers"] is True
        fake.hold.clear()
        fake.error = True
        api.call(f"jobs/{key}/resume", {})
        api.wait(key, "failed")
        fake.error = False
        api.call(f"jobs/{key}/resume", {})
        assert api.wait(key, "done")["picked"]["fingers"] is True


def test_a_short_trial_has_fingers_too(tmp_path, movie):
    pick = PICK | {"frame": 58, "fingers": True}
    with running(tmp_path, FakeBackend(pick)) as api:
        key = long_job(api, three_seconds(tmp_path, movie))
        api.call(f"jobs/{key}/select", pick | {"trial": True, "frame": 88})
        data = api.wait(key, "done")
        assert data["frames"] == 60 and data["picked"] == {"frame": 58, "points": [PICK["point"]], "fingers": True}


@pytest.mark.parametrize("shares", [[.5], [.5, .5, .5], [.5, 1.5], [-.1, .5], [True, .5], [None, .5], ["1", "1"], {"L": 1}, .5])
def test_a_strange_share_of_read_hands_is_not_shown(tmp_path, movie, shares):
    with running(tmp_path, with_shares(FakeBackend(expected=None), shares)) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK | {"fingers": True})
        done = api.wait(key, "done")
        assert done["fingers"] is None and set(done["files"]) == sessions.OUTPUTS.keys() - {"face"}


def test_the_page_is_told_what_fingers_cost_before_they_are_on(tmp_path, movie):
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        assert api.call("jobs/" + key)["estimate"] is None                                # nothing is known about this PC
        steps.speed_file().parent.mkdir(parents=True, exist_ok=True)
        atomic_json(steps.speed_file(), {"schema": steps.SPEED, "runs": [
            {"people": 1, "steps": {"pose": {"still": 1, "each": 1.25}}}]})
        view = api.call("jobs/" + key)
        assert view["estimate"]["hands"] == [round(1 + 2.6 * 24 + 2 + .12 * 24)] * 2 and set(view["rate"]) == set(view["estimate"])


def test_ogg_theora_upload_is_cut_like_other_videos(tmp_path, tmp_path_factory):
    # Keyframes only: FFmpeg 8's own decoder rejects some inter frames of its libtheora encoder.
    data = ogg(tmp_path_factory, "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=1",
               "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libtheora", "-g", "1", "-c:a", "libvorbis")
    assert data.startswith(b"OggS")
    with running(tmp_path) as api:
        api.create(data)


def test_ogg_without_a_usable_video_track_is_refused(tmp_path, tmp_path_factory):
    sound = ogg(tmp_path_factory, "-f", "lavfi", "-i", "sine=d=1", "-c:a", "libvorbis")
    with running(tmp_path) as api:
        assert api.call("uploads", sound, 422)["error"] == "video"
        assert api.call("uploads", b"OggS" + b"x" * 60, 422)["error"] == "video"


def test_format_guidance_names_ogv():
    for name in ("ko", "en", "ja", "zh-Hant"):
        words = json.loads((paths.ROOT / f"web/locales/{name}.json").read_text(encoding="utf-8"))
        assert "OGV" in words["limit"] and "OGV" in words["format"], name
    assert ".ogv" in (paths.ROOT / "web/index.html").read_text(encoding="utf-8")
    assert "OGV" in (paths.ROOT / "README.md").read_text(encoding="utf-8")


def test_the_screen_is_told_whether_this_pc_can_convert(tmp_path):
    for backend, expected in ((None, False), (FakeBackend(), True)):
        with server.create_server({"checks": {}}, root=tmp_path / str(expected), backend=backend) as app:
            assert json.loads(app.status)["available"] is expected


REASONS = ("dimensions", "codec", "fps", "still", "page")


@pytest.mark.parametrize("name,source,code", [
    ("wide.mp4", ["color=s=4352x256:r=10:d=0.3"], "dimensions"),
    ("prores.mov", ["testsrc2=s=64x64:r=10:d=0.5", "-c:v", "prores_ks"], "codec"),
    ("fast.mp4", ["testsrc2=s=64x64:r=300:d=0.5"], "fps"),
    ("one.mp4", ["testsrc2=s=64x64:r=30:d=1", "-frames:v", "1"], "still"),
])
def test_intake_names_what_is_wrong(tmp_path, movie, name, source, code):
    path = tmp_path / name
    codec = [] if "-c:v" in source else ["-c:v", "libx264"]
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i", *source, *codec,
                    str(path)], env=paths.child_env(), check=True, timeout=20)
    with pytest.raises(transfer.Problem) as caught:
        inspect_video(path, transfer.Limits(), threading.Event())
    assert caught.value.code == code


def test_each_intake_reason_has_its_own_message():
    script = (paths.ROOT / "web/app.js").read_text(encoding="utf-8")
    for code in REASONS:
        assert f'{code}:"{code}"' in script, code
    for language in ("ko", "en", "ja", "zh-Hant"):
        words = json.loads((paths.ROOT / f"web/locales/{language}.json").read_text(encoding="utf-8"))
        texts = [words.get(code) for code in (*REASONS, "format", "limits")]
        assert all(texts) and len(set(texts)) == len(texts), language


def test_a_slow_copy_from_this_pc_is_not_cut_off(tmp_path, movie):
    # The total limit is for downloads. A copy on this PC only fails when nothing arrives for a while.
    with running(tmp_path, limits=transfer.Limits(transfer_timeout=1)) as api:
        conn = http.client.HTTPConnection(api.app.address, timeout=10)
        try:
            conn.putrequest("POST", "/api/uploads", skip_accept_encoding=True)
            for name, value in (("Origin", "http://" + api.app.address), ("X-VTA-Request", "1"),
                                ("Content-Type", "application/octet-stream"), ("Content-Length", str(len(movie)))):
                conn.putheader(name, value)
            conn.endheaders()
            conn.send(movie[:100])
            time.sleep(1.5)
            conn.send(movie[100:])
            assert conn.getresponse().status == 201
        finally:
            conn.close()


@pytest.mark.parametrize("reset", [False, True])
def test_an_upload_broken_off_midway_leaves_nothing_behind(tmp_path, movie, reset):
    # The cancel button closes the connection in the middle of a copy.
    with running(tmp_path) as api:
        conn = http.client.HTTPConnection(api.app.address, timeout=10)
        try:
            conn.putrequest("POST", "/api/uploads", skip_accept_encoding=True)
            for name, value in (("Origin", "http://" + api.app.address), ("X-VTA-Request", "1"),
                                ("Content-Type", "application/octet-stream"), ("Content-Length", str(len(movie)))):
                conn.putheader(name, value)
            conn.endheaders()
            conn.send(movie[:100])
            uploads = api.app.sessions.uploads
            end = time.monotonic() + 8
            while not list(uploads.glob("*/stream.part")) and time.monotonic() < end:
                time.sleep(.02)
            assert list(uploads.glob("*/stream.part"))
            if reset:
                # Close with a reset instead of a polite end, as a browser that aborts may do.
                size = "HH" if os.name == "nt" else "ii"
                conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(size, 1, 0))
        finally:
            conn.close()
        end = time.monotonic() + 8
        while (list(uploads.iterdir()) or api.app.sessions.receiving) and time.monotonic() < end:
            time.sleep(.02)
        assert not list(uploads.iterdir()) and not api.app.sessions.receiving
        # Its place among the two uploads at a time is free again.
        api.call("uploads", movie, 201)


def test_the_check_gets_time_in_proportion_to_the_video(monkeypatch):
    limits = []
    monkeypatch.setattr(web_media, "probe", lambda *args: {"seconds": 300.0, "fps": 30})
    monkeypatch.setattr(web_media, "source_args", lambda *args: [])
    monkeypatch.setattr(web_media, "media", lambda name, args, deadline, cancel:
                        limits.append(deadline - time.monotonic()) or "frame=9000\nout_time_us=300000000")
    inspect_video(None, transfer.Limits(), threading.Event())
    assert limits[0] > 1000


def test_the_failure_log_carries_no_paths(tmp_path, movie):
    fake = FakeBackend()
    fake.error = True
    with running(tmp_path, backend=fake) as api:
        key = api.create(movie)
        api.call("jobs/" + key + "/select", PICK)
        api.wait(key, "failed")
        folder = api.app.sessions.jobs / key
        stage = {"error": "processing", "failure": "RuntimeError", "trace": [["body.py", "run", 10]], "hands_read": 31,
                 "face_read": 20, "note": str(folder)}
        atomic_json(folder / "timings.json", {"run": "x", "stages": {"body": stage}})
        atomic_json(folder / "people/p2/timings.json", {"run": "x", "stages": {"track": {"error": "memory"}}})
        raw = api.call("jobs/" + key + "/files/log")
        log = json.loads(raw)
        assert (log["state"], log["stage"], log["error"]) == ("failed", "track", "processing")
        assert log["stages"]["body"] == {k: v for k, v in stage.items() if k != "note"}
        assert log["stages"]["p2/track"] == {"error": "memory"}
        text = raw.decode("utf-8")
        assert tmp_path.name not in text and key not in text and log["version"] and "gpu" in log


def test_recent_jobs_come_with_a_small_picture(tmp_path, movie):
    with running(tmp_path, backend=FakeBackend()) as api:
        def picture(key):
            conn = http.client.HTTPConnection(api.app.address, timeout=8)
            try:
                conn.request("GET", f"/api/jobs/{key}/files/thumb", headers={"Origin": "http://" + api.app.address})
                response = conn.getresponse()
                return response.status, response.headers.get_content_type(), response.read()
            finally:
                conn.close()

        key = api.create(movie)
        assert api.call("jobs")["jobs"][0]["thumb"] is True
        status, mime, body = picture(key)
        assert (status, mime) == (200, "image/jpeg") and body[:2] == b"\xff\xd8" and len(body) < 20000
        assert picture(key)[2] == body and len(list((api.app.sessions.jobs / key).glob("thumb-*.jpg"))) == 1
        api.call("jobs/" + key + "/delete", {"confirm": True})
        assert picture(key)[0] == 404


@pytest.mark.parametrize("preview", ["rendered", "sticks"])
def test_a_finished_job_has_a_small_picture_of_the_mannequin(tmp_path, movie, preview):
    """The right half of its comparison video. A preview of stick figures has no mannequin on it."""
    ffmpeg = [find_media_tool("ffmpeg"), "-nostdin", "-v", "error"]
    run = dict(env=paths.child_env(), check=True, timeout=20, stdout=subprocess.PIPE)

    class Beside(FakeBackend):
        right = "white"

        def process(self, stage, folder, *rest):
            super().process(stage, folder, *rest)
            if stage == "convert":
                subprocess.run([*ffmpeg, "-y", "-f", "lavfi", "-i", "color=black:s=192x108:r=30:d=0.1", "-f", "lavfi", "-i",
                                f"color={self.right}:s=192x108:r=30:d=0.1", "-filter_complex", "hstack", "-c:v", "libx264",
                                str(folder / "compare.mp4")], **run)
                shutil.copyfile(folder / "compare.mp4", folder / "sticks.mp4")
                report = sessions.read(folder, "verified.json")
                report["files"]["compare"], report["preview"] = digest(folder / "compare.mp4"), preview
                atomic_json(folder / "verified.json", report)

    backend = Beside()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        route, root = f"jobs/{key}/files/mannequin", api.app.sessions.jobs / key

        def listed():
            return api.call("jobs")["jobs"][0]["mannequin"]

        def picture():
            """Its size and how bright it is."""
            (tmp_path / "small.jpg").write_bytes(api.app.sessions.picture(key, "mannequin"))
            grey = subprocess.run([*ffmpeg, "-i", str(tmp_path / "small.jpg"), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                                  **run).stdout
            return len(grey), min(grey), max(grey)

        def convert():
            api.call(f"jobs/{key}/select", PICK)
            assert api.wait(key, "done")["files"]

        assert listed() is False
        api.call(route, status=404)
        convert()
        if preview == "sticks":
            assert listed() is False
            api.call(route, status=404)
            return
        assert listed() is True
        size, darkest, _ = picture()
        assert size == 160 * 90 and darkest > 200
        (first,) = root.glob("mannequin-*.jpg")
        made = first.stat().st_mtime_ns
        assert picture()[0] == size and first.stat().st_mtime_ns == made       # made once
        backend.right = "black"
        convert()
        assert picture()[2] < 50                                               # the next result has its own
        (second,) = root.glob("mannequin-*.jpg")
        assert second.name != first.name
        second.unlink()
        (root / "compare.mp4").write_bytes(b"something else")
        assert api.call(route, status=403) == {"error": "unverified"}


class Busy(FakeBackend):
    """Also answers the find button, which may be pressed for another job while this backend converts."""

    def __init__(self):
        super().__init__(expected=None)

    def process(self, stage, folder, run, selection, progress, cancel):
        if stage == "find":
            atomic_json(folder / "find.json", {"frame": selection["frame"], "clip": digest(folder / "clip.mp4"),
                                               "people": []})
            return
        super().process(stage, folder, run, selection, progress, cancel)


def three_seconds(tmp_path, movie):
    (tmp_path / "one.mp4").write_bytes(movie)
    path = tmp_path / "full.mp4"
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-stream_loop", "2",
                    "-i", str(tmp_path / "one.mp4"), "-c:v", "copy", str(path)],
                   env=paths.child_env(), check=True, timeout=20)
    return path.read_bytes()


def long_job(api, data):
    upload = api.call("uploads", data, 201)
    key = api.call("jobs", {"upload": upload["upload"], "start": 0, "end": 3}, 202)["id"]
    api.wait(key, "needs_user")
    return key


def hold_one(api, backend, movie):
    backend.hold.set()
    key = api.create(movie)
    api.call(f"jobs/{key}/select", PICK)
    assert backend.entered.wait(5)
    return key


def waiting_for_the_gpu(api, key):
    end = time.monotonic() + PATIENCE
    while time.monotonic() < end:
        data = api.call("jobs/" + key)
        if (data["state"], data["stage"]) == ("queued", "track"):
            return data
        time.sleep(.025)
    pytest.fail(str(data))


TRIAL = PICK | {"trial": True, "frame": 58}


def test_the_next_video_is_prepared_while_one_converts(tmp_path, movie):
    backend = Busy()
    with running(tmp_path, backend) as api:
        first = hold_one(api, backend, movie)
        second = api.create(movie)                        # waits for needs_user
        assert api.call("jobs/" + first)["state"] == "running"
        assert api.call(f"jobs/{second}/find", {"frame": 0}) == {"frame": 0, "people": []}
        assert api.call(f"jobs/{second}/preview", {"view": "clip"})[4:8] == b"ftyp"
        api.call(f"jobs/{second}/select", PICK)
        assert api.call("jobs/" + second)["state"] == "queued"          # one conversion at a time, as before
        backend.hold.clear()
        api.wait(first, "done")
        api.wait(second, "done")
        assert backend.calls == ["track", "convert", "track", "convert"]


def test_a_trial_waiting_its_turn_is_canceled_at_once_and_resumes(tmp_path, movie):
    backend = Busy()
    with running(tmp_path, backend) as api:
        first = hold_one(api, backend, movie)
        key = long_job(api, three_seconds(tmp_path, movie))
        api.call(f"jobs/{key}/select", TRIAL)
        assert waiting_for_the_gpu(api, key)["frames"] == 60              # cut without waiting for the conversion
        api.call(f"jobs/{key}/cancel", {})
        assert api.call("jobs/" + key)["state"] == "canceled"
        assert backend.calls == ["track"]
        backend.hold.clear()
        api.wait(first, "done")
        api.call(f"jobs/{key}/resume", {})
        api.wait(key, "done")
        assert backend.calls == ["track", "convert", "track", "convert"]    # the canceled turn ran nothing


@pytest.mark.parametrize("moment", ["while it is cut", "while it waits"])
def test_closing_around_the_handover_does_not_hang_and_leaves_it_interrupted(tmp_path, movie, monkeypatch, moment):
    cutting, release = threading.Event(), threading.Event()
    cut = sessions.prepare

    def slow(root, span, limits, cancel, **keep):
        clip = cut(root, span, limits, cancel, **keep)
        if moment == "while it is cut" and span["end"] - span["start"] == 2:
            cutting.set()
            assert release.wait(5)
        return clip

    monkeypatch.setattr(sessions, "prepare", slow)
    backend = Busy()
    with running(tmp_path, backend) as api:
        hold_one(api, backend, movie)
        key = long_job(api, three_seconds(tmp_path, movie))
        api.call(f"jobs/{key}/select", TRIAL)
        if moment == "while it waits":
            waiting_for_the_gpu(api, key)
        else:
            assert cutting.wait(5)
            threading.Timer(.3, release.set).start()           # the cut ends while the program is closing
    with running(tmp_path, Busy()) as api:
        api.wait(key, "interrupted")
        api.call(f"jobs/{key}/resume", {})
        api.wait(key, "done")


def test_a_conversion_without_a_person_at_the_click_is_marked(tmp_path, movie):
    fake = FakeBackend()                                     # it checks that the backend's selection stays as it was
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        route = "jobs/" + key + "/"
        for bad in ([0], [2], [1, 1], [True], "1", {"1": 1}):
            api.call(route + "select", PICK | {"unfound": bad}, 400)
        api.call(route + "select", PICK | {"unfound": [1]})
        assert api.wait(key, "done")["unfound"] == [1]
        api.call(route + "select", PICK)
        assert api.wait(key, "done")["unfound"] == []
        api.call(route + "select", PICK | {"unfound": [1]})
        api.wait(key, "done")
        api.call(route + "range", {"start": .1, "end": .9})
        assert api.wait(key, "needs_user")["unfound"] == []


def test_a_search_left_behind_ends_before_the_clip_is_cut_again(tmp_path, movie):
    """The page waits twenty seconds for a search and then starts. The two second test replaces the clip the search reads."""
    looking, told = threading.Event(), []

    class Slow(Busy):
        def process(self, stage, folder, run, selection, progress, cancel):
            if stage != "find":
                return super().process(stage, folder, run, selection, progress, cancel)
            with (folder / "clip.mp4").open("rb"):
                looking.set()
                told.append(cancel.wait(6))
                time.sleep(.3)                                    # ending the search's own process takes a moment

    with running(tmp_path, Slow()) as api:
        key = long_job(api, three_seconds(tmp_path, movie))
        search = threading.Thread(target=api.call, args=(f"jobs/{key}/find", {"frame": 0}, 404))
        search.start()
        try:
            assert looking.wait(5)
            api.call(f"jobs/{key}/select", TRIAL)
            assert api.wait(key, "done")["frames"] == 60
        finally:
            search.join()
        assert told == [True] and not api.app.sessions.finding


def test_closing_ends_a_search(tmp_path, movie):
    """A search keeps its request open, and closing waits for every open request."""
    looking, told = threading.Event(), []

    class Slow(Busy):
        def process(self, stage, folder, run, selection, progress, cancel):
            looking.set()
            told.append(cancel.wait(6))

    with running(tmp_path, Slow()) as api:
        key = api.create(movie)
        search = threading.Thread(target=api.call, args=(f"jobs/{key}/find", {"frame": 0}, 404))
        search.start()
        assert looking.wait(5)
    search.join()
    assert told == [True]


@pytest.mark.parametrize("name,codecs", [
    ("long-sound.mkv", ["-c:v", "libx264", "-c:a", "aac"]),
    ("streamed.mkv", ["-c:v", "libx264", "-c:a", "aac"]),
    ("long-sound.webm", ["-c:v", "libvpx", "-c:a", "libopus"]),
    ("long-sound.mp4", ["-c:v", "libx264", "-c:a", "aac"]),
])
def test_sound_that_outlasts_the_picture_does_not_count(tmp_path, movie, name, codecs):
    path, tool = tmp_path / name, [find_media_tool("ffmpeg"), "-nostdin", "-v", "error"]
    run = dict(env=paths.child_env(), check=True, timeout=30, stdout=subprocess.PIPE)
    subprocess.run([*tool, "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=1", "-f", "lavfi", "-i", "sine=d=3",
                    *codecs, str(path)], **run)
    if name == "streamed.mkv":        # copied through a pipe, the file keeps its length and the picture loses its label
        path.write_bytes(subprocess.run([*tool, "-i", str(path), "-c", "copy", "-f", "matroska", "pipe:1"], **run).stdout)
    assert inspect_video(path, transfer.Limits(), threading.Event())["seconds"] == pytest.approx(1, abs=.05)
    # The five minute limit is about the picture too: three seconds of sound do not count against two.
    assert inspect_video(path, transfer.Limits(source_seconds=2), threading.Event())["seconds"] == pytest.approx(1, abs=.05)
    with pytest.raises(transfer.Problem, match="duration"):
        inspect_video(path, transfer.Limits(source_seconds=.5), threading.Event())
    with running(tmp_path) as api:
        api.create(path.read_bytes())                        # a range is cut from it like from any other video


@pytest.fixture(scope="module")
def brighter(tmp_path_factory, movie):
    """Two seconds that get brighter by three steps a frame, so that its brightness tells which frame one is."""
    path = tmp_path_factory.mktemp("brighter") / "brighter.mp4"
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=s=192x108:r=30:d=2,format=gray,geq=20+3*N", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   env=paths.child_env(), check=True, timeout=20)
    return path


def after_sound(picture, path, delay, sound="aac"):
    """The picture, copied into a file whose sound starts `delay` seconds earlier."""
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-itsoffset", str(delay), "-i", str(picture),
                    "-f", "lavfi", "-i", f"sine=d={delay + 2}", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", sound,
                    str(path)], env=paths.child_env(), check=True, timeout=20)
    return path


@pytest.mark.parametrize("name,delay", [("late.mp4", .3), ("late.mp4", 1.1), ("late.mov", .6), ("late.mov", 3),
                                        ("late.mkv", .3), ("late.mkv", 1.1)])
def test_a_picture_that_starts_after_the_sound_keeps_its_time(tmp_path, brighter, name, delay):
    path = after_sound(brighter, tmp_path / name, delay)
    meta = inspect_video(path, transfer.Limits(), threading.Event())
    begins = meta["begins"]
    assert begins == pytest.approx(delay, abs=.03) and meta["seconds"] == pytest.approx(delay + 2, abs=.05)
    path.rename(tmp_path / "source.bin")
    atomic_json(tmp_path / "upload.json", meta)
    for start, end in ((0, meta["seconds"]), (delay / 2, delay + 1), (delay + .5, delay + 1.5)):
        clip = web_media.prepare(tmp_path, {"start": start, "end": end}, transfer.Limits(), threading.Event())
        grey = subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(tmp_path / "clip.mp4"),
                               "-vf", "scale=1:1:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                              env=paths.child_env(), check=True, timeout=20, stdout=subprocess.PIPE).stdout
        assert len(grey) == clip["frames"] == web_media.frame_count(end - start, 30)
        for n, value in enumerate(grey):                     # the first frame stands still until the picture starts
            wanted = min(59, max(0, (start - begins) * 30 + n))
            assert (value - 20) / 3 == pytest.approx(wanted, abs=1.4), (start, n)


@pytest.mark.parametrize("cut,starts", [("null", []), ("negate=enable='gte(t,1)'", [1.1, 2.1])])
def test_ranges_are_offered_from_the_start_of_a_late_picture(tmp_path, movie, cut, starts):
    """Without a cut the page takes the first five seconds from `begins`."""
    picture = tmp_path / "picture.mp4"
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=s=192x108:r=30:d=2,{cut}", "-c:v", "libx264", str(picture)],
                   env=paths.child_env(), check=True, timeout=20)
    with running(tmp_path) as api:
        upload = api.call("uploads", after_sound(picture, tmp_path / "late.mp4", 1.1).read_bytes(), 201)
    assert upload["begins"] == pytest.approx(1.1, abs=.04) and upload["seconds"] == pytest.approx(3.1, abs=.04)
    assert [scene["start"] for scene in upload["scenes"]] == pytest.approx(starts, abs=.04)


def test_an_ogg_counts_its_time_from_the_picture(tmp_path, tmp_path_factory):
    on_time = tmp_path / "on-time.ogv"
    on_time.write_bytes(ogg(tmp_path_factory, "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=1", "-c:v", "libtheora", "-g", "1"))
    path = after_sound(on_time, tmp_path / "late.ogv", .6, "libvorbis")
    meta = inspect_video(path, transfer.Limits(), threading.Event())
    assert meta["seconds"] == pytest.approx(1, abs=.05) and "begins" not in meta


@pytest.mark.parametrize("picture,file,begins", [
    ("1.300000", "0.016009", 1.283991), ("3.000000", "3.000000", 0), (None, "0.000000", 0), ("N/A", "0.000000", 0),
    ("0.048000", "0.000000", 0),         # what an encoder puts in front of the sound
])
def test_when_a_picture_counts_as_late(picture, file, begins):
    assert web_media.late({} if picture is None else {"start_time": picture}, {"start_time": file}) == begins


@pytest.mark.parametrize("case", ["it says so", "it says nothing", "no sound", "it cannot be read from there"])
def test_a_picture_that_is_too_long_is_not_decoded(tmp_path, movie, monkeypatch, case):
    """Going through five minutes of a long recording only to refuse it takes a minute or more."""
    (tmp_path / "one.mp4").write_bytes(movie)
    path, tool, media = tmp_path / "recording.mkv", [find_media_tool("ffmpeg"), "-nostdin", "-v", "error"], web_media.media
    run = dict(env=paths.child_env(), check=True, timeout=20, stdout=subprocess.PIPE)
    sound = [] if case == "no sound" else ["-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac"]
    subprocess.run([*tool, "-i", str(tmp_path / "one.mp4"), *sound, "-c:v", "copy", str(path)], **run)
    if case != "it says so":        # copied through a pipe, the file keeps its length and the picture loses its label
        path.write_bytes(subprocess.run([*tool, "-i", str(path), "-c", "copy", "-f", "matroska", "pipe:1"], **run).stdout)
    used = []

    def watched(name, args, *more):
        used.append(name)
        if case == "it cannot be read from there" and "-read_intervals" in args:
            raise transfer.Problem("video", 422)
        return media(name, args, *more)

    monkeypatch.setattr(web_media, "media", watched)
    with pytest.raises(transfer.Problem, match="duration"):
        inspect_video(path, transfer.Limits(source_seconds=.5), threading.Event())
    assert ("ffmpeg" in used) == (case == "it cannot be read from there")


def test_an_unreachable_address_has_its_own_message():
    assert 'connect:"connect"' in (paths.ROOT / "web/app.js").read_text(encoding="utf-8")
    for language in ("ko", "en", "ja", "zh-Hant"):
        words = json.loads((paths.ROOT / f"web/locales/{language}.json").read_text(encoding="utf-8"))
        assert words.get("connect") and words["connect"] != words["direct"], language

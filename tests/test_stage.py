# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Public UI contract, including frame-level recovery and the no-backend path."""
import json
import re
import threading

import pytest

from motion import paths, sessions
from motion.models import atomic_json
from test_sessions import FakeBackend, PICK, RIGHTS, movie, running


@pytest.fixture(autouse=True)
def disk(monkeypatch):
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


def test_screen_copy_and_substitutions():
    web = paths.ROOT / "web"
    diagnostics = json.loads((web / "copy.json").read_text(encoding="utf-8"))
    locales = {lang: json.loads((web / f"locales/{lang}.json").read_text(encoding="utf-8"))
               for lang in ("ko", "en", "ja", "zh-Hant")}
    html = (web / "index.html").read_text(encoding="utf-8")
    attrs = set(re.findall('data-(?:t|label)="([^"]+)"', html))
    assert len(attrs) > 50
    for code, text in locales.items():
        assert attrs <= text.keys() | diagnostics[code].keys()
        assert text.keys() == locales["ko"].keys()
        assert not text.keys() & diagnostics[code].keys()
        for key, line in text.items():
            assert line.strip() and "—" not in line and "**" not in line
            assert sorted(re.findall(r"{\w+}", line)) == sorted(re.findall(r"{\w+}", locales["ko"][key]))
            assert not re.search(r"[a-z]+_[a-z]+", line)
            if code != "ko":
                assert not re.search("[가-힣]", line)


def test_preview_is_a_separate_bounded_proxy(tmp_path, movie):
    with running(tmp_path) as api:
        key = api.create(movie)
        root = api.app.sessions.jobs / key
        route = f"jobs/{key}/"
        data = api.call(route + "preview", {"view": "clip"})
        assert data[4:8] == b"ftyp" and data != movie and data != (root / "clip.mp4").read_bytes()
        assert len(data) <= 12 * 1024**2 and not list(root.glob("preview-*"))
        api.call(route + "files/clip", status=403)
        api.call(route + "preview", {"view": "../source.bin"}, 404)
        api.call(route + "preview", {"view": "compare"}, 409)
        api.call(route + "preview", {"view": "clip", "path": "source.bin"}, 400)
        api.call(route + "preview", {"view": "clip"}, 403, Origin="null")
        (root / "clip.mp4").write_bytes(b"changed")
        api.call(route + "preview", {"view": "clip"}, 403)


def test_recut_invalidates_selection_and_export(tmp_path, movie):
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        route = f"jobs/{key}/"
        api.call(route + "select", PICK)
        api.wait(key, "done")
        assert api.call(route + "preview", {"view": "compare"})[4:8] == b"ftyp"
        api.call(route + "files/compare", status=403)
        assert api.call(route + "rights", RIGHTS)["files"]
        api.call(route + "range", {"start": 0, "end": 100}, 422)
        api.call(route + "range", {"start": 0, "end": .5})
        second = api.wait(key, "needs_user")
        assert second["frames"] == 15 and second["seconds"] == 1 and second["source_fps"] == 30
        assert not second["files"] and not second["confirmed"] and not second["views"]
        assert "selection" not in api.app.sessions.get(key)
        api.call(route + "rights", RIGHTS)
        api.call(route + "files/motion", status=403)
        api.call(route + "preview", {"view": "compare"}, 409)


def test_review_problem_frame_and_quality_warning(tmp_path, movie):
    class Occlusion(FakeBackend):
        def process(self, stage, folder, run, selection, progress, cancel):
            if not self.calls:
                self.calls.append(stage)
                raise sessions.TrackingIssue("occluded", 5)
            super().process(stage, folder, run, selection, progress, cancel)
            if stage == "convert":
                progress(1, 2, "verify")
                data = sessions.read(folder, "verified.json")
                data["warning"] = {"kind": "cut", "frame": 3, "details": "local"}
                atomic_json(folder / "verified.json", data)

    with running(tmp_path, Occlusion()) as api:
        key = api.create(movie)
        path = "jobs/" + key + "/select"
        api.call(path, PICK)
        assert api.wait(key, "failed")["issue"] == {"kind": "occluded", "frame": 5}
        api.call(path, PICK)
        result = api.wait(key, "done")
        assert result["issue"] == {"kind": "cut", "frame": 3}
        assert result["phase"] == "verify" and result["views"] == ["compare"]


@pytest.mark.parametrize("reason,frame", [("cut", -1), ("lost", True), ("cut", 24), ("untrusted", 1), ([], 2)])
def test_invalid_warning_is_not_displayed(reason, frame):
    assert sessions.issue(reason, frame, 24) is None


def test_reselect_after_interruption(tmp_path, movie):
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        root = api.app.sessions.jobs / key
        saved = sessions.read(root, "session.json")
        atomic_json(root / "session.json", saved | {"state": "running", "stage": "track"})
    with running(tmp_path, FakeBackend()) as api:
        api.wait(key, "interrupted")
        api.call(f"jobs/{key}/select", PICK)
        assert api.wait(key, "done")["views"] == ["compare"]


def test_delete_requires_confirmation_and_an_idle_job(tmp_path, movie):
    fake = FakeBackend()
    fake.hold.set()
    with running(tmp_path, fake) as api:
        first, other = api.create(movie), api.create(movie)
        route = f"jobs/{first}/"
        delete = route + "delete"
        body = {"confirm": True}
        api.call(delete, {}, 400)
        api.call(delete, {"confirm":1}, 400)
        api.call(delete, body | {"path":other}, 400)
        api.call(delete, body, 403, **{"X-VTA-Request": ""})
        api.call(route + "select", PICK)
        assert fake.entered.wait(3)
        api.call(delete, body, 409)
        api.call(route + "range", {"start":0,"end":.5}, 409)
        api.call(route + "cancel", {})
        api.wait(first, "canceled")
        assert api.call(delete, body) == {"deleted":True}
        api.call(delete, body, 404)
        assert not (api.app.sessions.jobs / first).exists()
        assert [j["id"] for j in api.call("jobs")["jobs"]] == [other]


def test_no_preview_during_replacement(tmp_path, movie, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def wait(*args):
        started.set()
        assert release.wait(5)
        return b"proxy"

    monkeypatch.setattr(sessions, "preview_video", wait)
    with running(tmp_path) as api:
        key = api.create(movie)
        route = "jobs/" + key + "/"
        th = threading.Thread(target=api.app.sessions.preview, args=(key, {"view":"clip"}))
        th.start()
        try:
            assert started.wait(5)
            api.call(route + "delete", {"confirm":True}, 409)
            api.call(route + "range", {"start":0,"end":.4}, 409)
            api.call(route + "preview", {"view":"clip"}, 409)
        finally:
            release.set()
            th.join(5)
        assert not th.is_alive()


def test_render_failure_cancel_and_restart_preserve_outputs(tmp_path, movie):
    backend = FakeBackend()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        route = f"jobs/{key}/"
        root = api.app.sessions.jobs / key
        api.call(route + "render", {}, 409)
        api.call(route + "select", PICK)
        api.wait(key, "done")
        api.call(route + "render", {}, 409)
        api.call(route + "render", {"path": "other"}, 400)
        report = sessions.read(root, "verified.json")
        report.update(preview="sticks", warnings=[
            {"code": "contact_doubt", "range": [3, 19], "detail": "private"},
            {"code": "ik_unreachable", "range": [23, 24]},
            {"code": "camera_unreliable", "range": [7, 6]}, None,
            {"code": "local", "range": [4, 5]}])
        (root / "compare.mp4").replace(root / "sticks.mp4")
        atomic_json(root / "verified.json", report)
        row = api.call(route + "rights", RIGHTS)
        assert row["warnings"] == [{"kind": "contact", "start": 3, "end": 19},
                                   {"kind": "pose", "start": 4, "end": 5}]
        assert api.call(route + "files/compare") == (root / "sticks.mp4").read_bytes()
        assert api.call(route + "preview", {"view": "compare"})[4:8] == b"ftyp"
        before = api.call(route + "files/motion")
        backend.error = True
        api.call(route + "render", {})
        assert api.wait(key, "done")["preview"] == "sticks"
        assert backend.calls == ["track", "convert", "preview"]
        assert api.call(route + "files/motion") == before
        backend.error = False
        backend.entered.clear()
        backend.hold.set()
        api.call(route + "render", {})
        assert backend.entered.wait(3)
        api.call(route + "render", {}, 409)
        api.call(route + "cancel", {})
        assert api.wait(key, "done")["preview"] == "sticks"
        assert api.call(route + "files/motion") == before
        record = sessions.read(root, "session.json")
        assert record["run"] == report["run"]
        atomic_json(root / "session.json", record | {"state": "running", "stage": "convert", "phase": "preview"})
    with running(tmp_path, FakeBackend()) as api:
        assert api.wait(key, "done")["preview"] == "sticks"
        assert api.call(route + "files/motion") == before

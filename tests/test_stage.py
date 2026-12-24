# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Public UI contract, including frame-level recovery and the no-backend path."""
from fractions import Fraction
import json
import re
import shutil
import subprocess
import threading

from pathlib import Path

import pytest

from motion import paths, sessions, web_media
from motion.models import atomic_json
from motion.tool_paths import find_media_tool
from motion.transfer import Limits, Problem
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


def test_one_word_names_a_frame_and_scene_means_a_cut():
    words = {lang: json.loads((paths.ROOT / f"web/locales/{lang}.json").read_text(encoding="utf-8"))
             for lang in ("ko", "ja", "zh-Hant")}
    cuts = {"cut", "personCut", "scenes", "sceneNumber"}    # these are about the shot changing
    for key, line in words["ko"].items():
        assert "프레임" not in line, key
        assert key in cuts or "장면" not in line, key
    for key, line in words["ja"].items():
        assert key in cuts or "場面" not in line, key
    for key, line in words["zh-Hant"].items():
        assert not re.search("(?<!影)格(?!式)", line), key
    for key in ("peopleFrame", "findNone"):
        assert "畫面" not in words["zh-Hant"][key], key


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
        assert second["source_rate"] == "30"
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


# Source frames of the short clip, then the frames each range must produce:
# the whole short clip, the longest range both limits allow (its end in
# seconds first), a range starting between source frames, and a single frame.
CUTS = {
    "30": (97, 97, 20, 600, 83, 1),
    "60": (97, 97, 10, 600, 165, 1),
    "30000/1001": (97, 97, 20, 599, 82, 1),
    "60000/1001": (97, 97, 10.01, 600, 165, 1),
    "24000/1001": (97, 97, 20, 480, 66, 1),
    "25": (97, 97, 20, 500, 69, 1),
    "120": (121, 61, 10, 600, 165, 1),
}


def source(root, rate, args):
    root.mkdir()
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=s=64x36:r={rate}:d=31", *args, "-c:v", "libx264", "-preset", "ultrafast",
                    "-f", "mp4", str(root / "source.bin")], env=paths.child_env(), check=True, timeout=60)
    meta = web_media.inspect_video(root / "source.bin", Limits(), threading.Event())
    atomic_json(root / "upload.json", meta)
    return meta


def screen(call, cases):
    """Ask the browser module for the same numbers the server and FFmpeg use."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to compare the browser rule")
    script = (f"import * as part from {json.dumps((paths.ROOT / 'web/part.mjs').as_uri())};"
              "import {readFileSync} from 'node:fs';"
              "const cases = JSON.parse(readFileSync(0, 'utf8'));"
              f"console.log(JSON.stringify(cases.map(args => part.{call}(...args))))")
    out = subprocess.run([node, "--input-type=module", "-e", script], input=json.dumps(cases).encode(),
                         capture_output=True, check=True, timeout=30)
    return json.loads(out.stdout)


@pytest.mark.parametrize("rate", CUTS)
def test_screen_server_and_clip_count_the_same_frames(tmp_path, movie, rate):
    short, whole, longest, at_limit, between, single = CUTS[rate]
    short_meta = source(tmp_path / "short", rate, ["-frames:v", str(short)])
    long_meta = source(tmp_path / "long", rate, [])
    step = 1 / min(60, Fraction(rate))
    cuts = [("short", 0, short_meta["seconds"], whole), ("long", 0, longest, at_limit),
            ("long", 1.5, 4.25, between), ("long", 2, float(2 + step), single)]
    shown = screen("framesIn", [[{"source_rate": rate}, start, end] for _, start, end, _ in cuts])
    for (name, start, end, frames), count in zip(cuts, shown):
        assert count == frames, (name, start, end, count)
        # At 60 fps this small pattern shows most frames twice. The count of a halved clip is in test_repeats.py.
        clip = web_media.prepare(tmp_path / name, {"start": start, "end": end}, Limits(), threading.Event(), False)
        assert clip["frames"] == frames == web_media.read(tmp_path / name, "clip.json")["frames"], (name, start, end)


@pytest.mark.parametrize("rate,start,end,ok", [
    ("30", 0, 20, True), ("30", 10.01, 30.01, True), ("30", 0, 20.001, False),
    ("60", 0, 10, True), ("60", 0, 10 + 1 / 60, False), ("60", 2, 2 + .4 / 60, False),
    ("30000/1001", 0, 20, True), ("30000/1001", 0, 20.02, False),
    ("60000/1001", 0, 10.01, True), ("60000/1001", 0, 10.03, False),
    ("25", 0, 20.02, False), ("25", 3, 3, False), ("25", 0, 31.01, False),
])
def test_frame_and_duration_limits_agree(rate, start, end, ok):
    meta = {"seconds": 31.0, "rate": rate, "fps": float(Fraction(rate))}
    if ok:
        assert web_media.interval(meta, start, end) == {"start": start, "end": end}
    else:
        with pytest.raises(Problem, match="range"):
            web_media.interval(meta, start, end)


@pytest.mark.parametrize("rate", [*CUTS, "24", "50", "240", "12", "1"])
def test_the_longest_part_on_the_screen_is_the_longest_the_server_takes(rate):
    meta = {"seconds": 31.0, "rate": rate, "fps": float(Fraction(rate))}
    longest = screen("longest", [[{"source_rate": rate}]])[0]
    assert web_media.interval(meta, 0, longest)["end"] == longest
    with pytest.raises(Problem, match="range"):
        web_media.interval(meta, 0, longest + float(1 / web_media.clip_rate(rate)))


@pytest.mark.parametrize("rate", [*CUTS, "24", "50", "240", "12", "1"])
def test_every_part_the_handles_reach_is_taken_by_the_server(rate):
    def record(seconds):
        return {"seconds": seconds, "rate": rate, "source_rate": rate, "fps": float(Fraction(rate))}

    cases = [[record(seconds), start, start + length, moved]
             for seconds in (1.1, 2.301, 9.983333, 20.02, 31.0, 299.966667)
             for start in (-.4, 0, .013, seconds * .31, seconds * .77, seconds - .1, seconds + 2)
             for length in (-3, 0, .11, 1.234, 9.99, 10.02, 20, 20.01, 45) for moved in "lr"]
    parts = screen("pulled", cases)
    counts = screen("framesIn", [[case[0], part["start"], part["end"]] for case, part in zip(cases, parts)])
    for (meta, *asked), part, count in zip(cases, parts, counts):
        start, end = part["start"], part["end"]
        assert web_media.interval(meta, start, end) == {"start": start, "end": end}, (asked, part)
        assert count == web_media.frame_count(end - start, web_media.clip_rate(rate)), (asked, part)


def test_space_is_measured_for_the_prepared_frames_without_a_restart(tmp_path, movie, monkeypatch):
    free = [30 * paths.GIB]
    monkeypatch.setattr(sessions, "remaining", lambda _: free[0])
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        route = f"jobs/{key}/"
        space = api.call("jobs/" + key)["space"]
        assert space["need"] == space["temp_need"] + paths.job_bytes(0) == paths.job_bytes(24)
        assert space["free"] == space["temp_free"] == free[0] and space["max_frames"] == 600
        free[0] = paths.job_bytes(10)
        assert api.call("jobs/" + key)["space"]["max_frames"] == 10
        api.call(route + "select", PICK)
        failed = api.wait(key, "failed")
        assert failed["error"] == "disk" and failed["space"]["free"] == free[0]
        free[0] = 0
        assert api.call("jobs/" + key)["space"]["max_frames"] == 0
        free[0] = paths.job_bytes(24)
        api.call(route + "resume", {})
        assert api.wait(key, "done")["space"]["max_frames"] == 24


def test_a_full_temporary_folder_is_reported(tmp_path, movie, monkeypatch):
    monkeypatch.setattr(sessions, "remaining",
                        lambda folder: 0 if Path(folder) == Path(sessions.tempfile.gettempdir()) else 30 * paths.GIB)
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        space = api.call("jobs/" + key)["space"]
        assert space["temp_free"] == 0 and space["max_frames"] == 0
        api.call(f"jobs/{key}/select", PICK)
        assert api.wait(key, "failed")["error"] == "disk"

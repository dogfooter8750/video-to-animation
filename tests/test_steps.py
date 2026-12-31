# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What the page is told while a conversion runs. No network, model or GPU."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from motion import models, paths, sessions, shapes, steps
from motion.backends import body, counting, local, pipeline, preview, tracking
from motion.io import read_json, write_json
from motion.jobs import Job
from motion.m2 import kp2d
from test_group_sessions import GROUP, FakeGroup
from test_sessions import PICK, FakeBackend, movie, running  # noqa: F401  (movie is a fixture)


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


# ---- the worker says what it is doing ---------------------------------------------------------------------------
class Said(list):
    """The words of a worker step, as they go into progress.json."""

    def __call__(self, done, total, phase=None, **details):
        json.dumps(details, allow_nan=False)
        self.append({"done": done, "total": total, "phase": phase, **details})

    def counts(self, step):
        return [tuple(e.get("count") or (e["done"], e["total"])) for e in self if e.get("step") == step]

    def order(self):
        found = []
        for event in self:
            if event.get("step") and event["step"] not in found[-1:]:
                found.append(event["step"])
        return found


def small_job(tmp_path, n=6, size=(48, 40)):
    job = Job.create("motion", root=tmp_path / "pipeline")
    job.path("clip.mp4").write_bytes(b"clip")
    sha = models.digest(job.path("clip.mp4"))
    write_json(job.path("clip.json"), {"schema": "clip/1", "clip_sha256": sha, "clip_file": "clip.mp4", "frames": n,
                                       "fps": {"num": 30, "den": 1}, "width": size[0], "height": size[1]})
    (tmp_path / "clip.mp4").write_bytes(b"clip")
    write_json(tmp_path / "clip.json", {"sha256": sha, "width": size[0], "height": size[1], "frames": n, "rate": "30"})
    return job


def test_every_program_names_its_step_before_it_has_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "gpu_info", lambda: {"free": 3500})
    said, started = Said(), []

    def execute(request, *args):
        started.append((request["stage"], said.order()[-1:]))
        return {}

    monkeypatch.setattr(local, "execute", execute)
    for stage in ("track", "convert", "preview", "people", "stage"):
        local.LocalBackend().process(stage, tmp_path, "run", {}, lambda *a, **k: said(*a, **k), threading.Event())
    assert started == [("prompt", ["look"]), ("track", ["open_track"]), ("keypoints", ["joints"]),
                       ("body", ["open_body"]), ("finish", ["smooth"]), ("preview", ["preview"]),
                       ("gprompt", ["people_look"]), ("gtrack", ["people_open"]), ("gscene", ["people_crop"]),
                       ("gstage", ["stage"])]
    assert set(local.OPENING.values()) <= steps.KINDS.keys()


def test_the_last_word_of_a_worker_is_not_lost(tmp_path, monkeypatch):
    # The program writes its last count and ends before the server looks again.
    code = ("import json,sys,pathlib; r=json.load(sys.stdin); c=pathlib.Path(r['control'])\n"
            "(c/'progress.json').write_text(json.dumps({'done':6,'total':6,'phase':None,'pid':1,'step':'joints'}))\n"
            "(c/'result.json').write_text('{\"frames\": 6}')")
    popen = local.subprocess.Popen
    monkeypatch.setattr(local.subprocess, "Popen", lambda args, **kw: popen([sys.executable, "-B", "-c", code], **kw))
    monkeypatch.setattr(local, "ROOT", tmp_path)
    said = Said()
    result = local.execute({"stage": "keypoints", "folder": str(tmp_path)}, said, threading.Event(), 30)
    assert result == {"frames": 6} and said.counts("joints") == [(6, 6)]


def test_looking_for_the_clicked_person_counts_every_frame(tmp_path, monkeypatch):
    job, said = small_job(tmp_path), Said()
    monkeypatch.setattr(pipeline, "iter_frames", lambda job: (np.zeros((40, 48, 3), np.uint8) for _ in range(6)))
    monkeypatch.setattr(pipeline, "check_file", lambda name: None)
    monkeypatch.setattr(pipeline.person_prompt, "find_person", lambda image, click: None)
    pipeline.prompt(job, {"folder": str(tmp_path), "selection": PICK}, said)
    assert said.counts("look") == [(i, 6) for i in range(1, 7)]


def test_the_two_dimensional_joints_are_counted_and_a_kept_result_is_marked(tmp_path, monkeypatch):
    job, said = small_job(tmp_path), Said()

    places = [None if i == 2 else [[i + p, 2 * p, 0, 1, 1] for p in range(33)] for i in range(6)]      # nobody on the third

    def compute(job, runner=None, progress=None, seen=None):
        for i in range(6):
            seen(i, places[i])
            progress(i + 1, 6)
        return {"detected": [True] * 6, "crop": {"used_track_boxes": False},
                "sets": {"mp33": {"frames": [{"i": i, "lm": lm} for i, lm in enumerate(places)]}}}

    monkeypatch.setattr(pipeline, "check_file", lambda name: None)
    monkeypatch.setattr(kp2d, "sha256_file", lambda path: "same")
    monkeypatch.setattr(kp2d, "model_path", lambda name: name)
    monkeypatch.setattr(kp2d, "mediapipe_version", lambda: "1")
    monkeypatch.setattr(kp2d, "compute_kp2d", compute)
    clip = read_json(job.path("clip.json"))
    masks = np.zeros((6, clip["height"], clip["width"]), bool)
    for i in range(6):
        masks[i, 5:15, 4 + i:12 + i] = True                    # one step to the right on every frame
    job.path("m1").mkdir()
    job.path("m1/masks.npz").write_bytes(tracking.pack_masks(masks))
    pipeline.keypoints(job, {"folder": str(tmp_path)}, said)
    assert said.counts("joints") == [(i, 6) for i in range(1, 7)] and not any("reused" in e for e in said)
    assert [e["film"] for e in said] == [1, 2, 3, 4, 5, 6] and said[2]["now"] == {"frame": 2, "people": [None]}
    width, height = clip["width"], clip["height"]
    assert [min(x for x, _ in said[i]["now"]["people"][0]["outline"]) * width for i in (0, 1, 5)] == pytest.approx([4.5, 5.5, 9.5], abs=.01)
    points = said[4]["now"]["people"][0]["marks"]              # the nose, then the 16 of COCO, then toes and heels
    assert [round(x * width) - 4 for x, _ in points] == [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
                                                         31, 31, 29, 32, 32, 30]
    assert round(points[-1][1] * height) == 60
    film, last = tmp_path / shapes.FILE, said[-1]["now"]
    first = film.read_text(encoding="utf-8")
    said.clear()
    film.unlink()                                              # an older version has kept none
    pipeline.keypoints(job, {"folder": str(tmp_path)}, said)
    assert said == [{"done": 6, "total": 6, "phase": None, "step": "joints", "reused": True, "film": 6, "now": last}]
    assert film.read_text(encoding="utf-8") == first


class Predictor:
    """Goes through the frames the way SAM 2 does and sees the same box in each."""

    def __init__(self, n, height=40, width=48):
        self.n, self.mask = n, np.zeros((height, width), bool)
        self.mask[8:32, 12:30] = True

    def reset_state(self, state):
        pass

    def add_new_mask(self, state, **kw):
        pass

    def propagate_in_video(self, state, start_frame_idx=0, max_frame_num_to_track=None, reverse=False):
        far = self.n if max_frame_num_to_track is None else max_frame_num_to_track
        order = (range(start_frame_idx, max(start_frame_idx - far, 0) - 1, -1) if reverse else
                 range(start_frame_idx, min(start_frame_idx + far, self.n - 1) + 1))
        for i in order:
            yield i, [1], Logits(self.mask)


class Logits:
    def __init__(self, mask):
        self.mask = mask

    def __getitem__(self, _):
        return self

    def __gt__(self, _):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.mask


@pytest.mark.parametrize("picked,total", [(0, 9), (8, 9), (3, 10)])
def test_the_second_look_counts_on_through_both_directions(monkeypatch, picked, total):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        from_numpy=lambda a: SimpleNamespace(to=lambda device: a if device == "mps" else pytest.fail(device))))
    n, counts = 9, []
    masks = np.stack([Predictor(n).mask] * n)
    ious = tracking.roundtrip(Predictor(n), {}, masks, masks.any(axis=(1, 2)), picked, "mps",
                              lambda done, whole, *_: counts.append((done, whole)))
    assert counts == [(i, total) for i in range(1, total + 1)]
    assert [v for v in ious if v is not None] == [1.0] * (n - (1 if picked in (0, 8) else 2))


def test_the_body_step_is_opening_until_its_first_frame_is_done(tmp_path, monkeypatch):
    n = 45
    job, said = small_job(tmp_path, n), Said()
    write_json(job.path("m1/track.json"), {"clip": models.digest(job.path("clip.mp4")), "selection": {}, "lost": [],
                                           "masks_sha256": "same", "frames": [{"box": None}] * 3 + [{"box": [1, 1, 9, 9]}] * 42})
    job.path("m1/masks.npz").write_bytes(b"masks")
    digest = models.digest
    monkeypatch.setattr(body.models, "digest", lambda p: "same" if p.name == "masks.npz" else digest(p))
    monkeypatch.setattr(body, "checked_sources", lambda *a: None)
    monkeypatch.setattr(body, "check_file", lambda name: None)
    monkeypatch.setattr(body, "unpack_masks", lambda blob: np.ones((n, 40, 48), bool))
    monkeypatch.setattr(body, "iter_frames", lambda job: (np.zeros((40, 48, 3), np.uint8) for _ in range(n)))
    loaded, devices = [], set()

    def load_model(torch, dtype, device):
        loaded.append(len(said))
        devices.add(device)
        return "model", 0

    def infer_frame(bundle, torch, rgb, box, mask, K, device):
        devices.add(device)
        return {k: np.zeros(s, np.float32) for k, s in body.SHAPES.items()}

    monkeypatch.setattr(body, "load_model", load_model)
    monkeypatch.setattr(body, "infer_frame", infer_frame)
    request = {"folder": str(tmp_path), "selection": {}}
    body.run(job, request, said, None, "fp32", "mps")
    assert devices == {"mps"}
    assert loaded == [0]                                       # the frames without a person did not end the loading
    assert said.counts("pose") == [(i, n) for i in range(4, n + 1)] and not any("reused" in e for e in said)
    # Gone on after a stop: the first twenty frames are read back, then the model loads again.
    job.path("m2/parts/00020.npz").unlink()
    said.clear(), loaded.clear()
    body.run(job, request, said, None, "fp32", "mps")
    assert loaded == [0] and said.counts("pose")[0] == (21, n) and all(e["reused"] for e in said)
    # And with everything there no model is needed at all.
    said.clear(), loaded.clear()
    body.run(job, request, said, None, "fp32", "mps")
    assert not loaded and said.counts("pose") == [(n, n)] and said[0]["reused"]


def test_pictures_drawn_by_blender_are_counted_from_outside(tmp_path):
    seen = []
    (tmp_path / "render-a" / "match").mkdir(parents=True)
    with counting(tmp_path, "render-*/*/*.png", 4, seen.append, every=.02):
        for i in range(6):                                     # more than expected is never shown
            (tmp_path / "render-a" / "match" / f"{i}.png").write_bytes(b"")
            time.sleep(.06)
    assert seen == sorted(set(seen)) and seen[-1] == 4 and len(seen) >= 3


def test_finishing_never_says_zero_of_all_frames(tmp_path, monkeypatch):
    job, said, n = small_job(tmp_path), Said(), 6
    report = {"run": "now", "files": {}}

    def render(job, root, control, *, retry):
        for i in range(n):
            for view in ("match", "side"):
                folder = tmp_path / "render-x" / view
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{i}.png").write_bytes(b"")
        time.sleep(.7)                                         # then the videos
        return "missing"

    monkeypatch.setattr(preview, "make_previews", render)
    request = {"folder": str(tmp_path), "control": str(tmp_path), "run": "now", "selection": {}}
    pipeline.publish_preview(job, request, said, report, n)
    assert said.counts("preview")[0] == (0, 0) and said.counts("preview")[-2:] == [(12, 12), (12, 12)]
    assert all(e["done"] <= e["total"] <= n for e in said)     # what older pages read stays within the clip
    said.clear()
    monkeypatch.setattr(pipeline, "draft", lambda job: {})
    monkeypatch.setattr(pipeline, "solve", lambda job: None)
    monkeypatch.setattr(pipeline.export, "bake", lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here")))
    with pytest.raises(ValueError, match="stop here"):
        pipeline.finish(job, request, said)
    assert [(e["done"], e["total"], e["phase"], e["step"]) for e in said] == [
        (0, 0, "smooth", "smooth"), (0, 0, "verify", "export")]


# ---- the rows of one conversion ----------------------------------------------------------------------------------
def test_steps_follow_each_other_and_an_unneeded_one_is_left_out():
    rows = steps.plan(10)
    say = lambda key, now, *count: steps.note(rows, key, now, done=count[0] if count else 0, total=count[1] if count else 0)
    say("look", 100)
    say("look", 101, 4, 10)
    say("open_track", 103)                                     # the count of `look` was written over before it was read
    say("follow", 110, 1, 10)
    say("follow", 119, 10, 10)
    say("joints", 121)                                         # no second look this time
    shown = steps.show({"state": "running", "steps": rows, "began": 100, "known": False}, 125)
    state = {s["key"]: s["state"] for s in shown["steps"]}
    assert state["look"] == state["open_track"] == state["follow"] == "done" and state["recheck"] == "skipped"
    assert state["joints"] == "running" and state["pose"] == "waiting" and shown["step"] == "joints"
    look, follow = shown["steps"][0], shown["steps"][2]
    assert look == {"key": "look", "state": "done", "seconds": 3, "done": 10, "total": 10}
    assert follow["seconds"] == 11 and shown["elapsed"] == 25
    joints = next(s for s in shown["steps"] if s["key"] == "joints")
    assert joints == {"key": "joints", "state": "running", "seconds": 4, "expected": 11}      # 10 seconds and .1 a frame
    assert "expected" in shown["steps"][-1] and "seconds" not in shown["steps"][-1]
    before = json.dumps(rows)
    say("look", 130, 10, 10)                                   # a late word about a finished step
    say("dance", 131, 1, 2)                                    # or about one this version does not know
    assert json.dumps(rows) == before


def test_a_stopped_conversion_stays_where_it_was():
    rows = steps.plan(100)
    steps.note(rows, "look", 0, done=100, total=100)
    steps.note(rows, "open_track", 5)
    steps.note(rows, "follow", 50, done=1, total=100)
    steps.note(rows, "follow", 90, done=40, total=100)
    running = steps.show({"state": "running", "steps": rows, "began": 0}, 91)
    # A server that was killed wrote nothing more. A later one shows the job as it was, not the time since.
    cut = steps.show({"state": "interrupted", "steps": rows, "began": 0}, 9999)
    assert cut["elapsed"] == 90 and cut["percent"] == running["percent"] and cut["remaining"] is None
    steps.finish(rows, 92, ok=False)
    shown = steps.show({"state": "canceled", "steps": rows, "began": 0, "ended": 92}, 9999)
    assert shown["percent"] == running["percent"] and shown["elapsed"] == 92 and shown["step"] is None
    assert [s["state"] for s in shown["steps"][:4]] == ["done", "done", "stopped", "waiting"]
    assert shown["steps"][2]["done"] == 40


def stopped(at, frames=100, known=()):
    """The rows of a conversion that was stopped in the middle of the step `at`, each step before it taking 100 seconds."""
    rows = steps.plan(frames, known)
    for i, key in enumerate(steps.ONE):
        if key != "recheck":
            steps.note(rows, key, 100 * i)
            steps.note(rows, key, 100 * i + 50, done=frames // 2, total=frames)
        if key == at:
            steps.finish(rows, 100 * i + 60, ok=False)
            return rows


def shown_at(rows, now, began=5000):
    return steps.show({"state": "running", "steps": rows, "began": began, "known": True}, now)


def test_a_job_that_goes_on_starts_with_what_was_finished():
    old = stopped("pose")
    before = steps.percent(old, 0)
    rows = steps.plan(100, before=old)
    shown = shown_at(rows, 5000)
    state = {s["key"]: s for s in shown["steps"]}
    assert before - 10 < shown["percent"] < before and shown["elapsed"] == 0        # less the poses themselves
    assert [state[key]["state"] for key in steps.ONE] == ["done"] * 3 + ["skipped"] + ["done"] * 2 + ["waiting"] * 4
    assert state["follow"] == {"key": "follow", "state": "done", "seconds": 200, "done": 100, "total": 100}
    # The model is opened once more, and that takes its time. The tracking and the joints are only read.
    usual = {row["key"]: row["expected"] for row in rows}
    assert shown["remaining"] == pytest.approx(sum(usual[k] for k in (
        "look", "open_body", "pose", "smooth", "export", "preview")), abs=1)
    seen = [shown["percent"]]
    for now, key, done, reused in ((5000, "look", 0, False), (5004, "look", 100, False), (5005, "open_track", 0, False),
                                   (5012, "follow", 100, True), (5015, "joints", 100, True), (5017, "open_body", 0, False),
                                   (5100, "pose", 41, True), (5160, "pose", 100, True), (5161, "smooth", 0, False)):
        steps.note(rows, key, now, done=done, total=100 if done else 0, reused=reused)
        shown = shown_at(rows, now)
        assert shown["step"] == key
        seen.append(shown["percent"])
    assert seen == sorted(seen) and seen[-1] > before
    state = {s["key"]: s for s in shown["steps"]}
    assert state["look"]["seconds"] == 5 and state["open_body"]["seconds"] == 83     # done again
    assert state["follow"]["seconds"] == 200 and state["recheck"]["state"] == "skipped"
    steps.finish(rows, 5200, ok=True)
    assert steps.measured(rows, 1) is None                                           # not what a whole conversion takes


@pytest.mark.parametrize("at,again", [
    # Of the tracking and of the poses nothing is kept before their program has ended.
    ("follow", ("look", "open_track", "follow", "recheck", "joints", "open_body", "pose", "smooth", "export", "preview")),
    ("joints", ("look", "joints", "open_body", "pose", "smooth", "export", "preview")),
    ("export", ("look", "smooth", "export", "preview"))])
def test_the_time_left_of_a_job_that_goes_on_is_for_what_runs_again(at, again):
    rows = steps.plan(100, before=stopped(at))
    left = sum(row["expected"] * row["chance"] for row in rows if row["key"] in again)
    assert steps.remaining(rows, 5000, True) == pytest.approx(left, abs=1)


def test_the_hands_and_the_face_are_steps_of_their_own_only_with_fingers():
    at = steps.ONE.index("pose") + 1
    with_hands = [*steps.ONE[:at], "hands", "smooth", "face", "export", "preview"]
    plain, rows = steps.plan(100), steps.plan(100, hands=50)
    assert [row["key"] for row in plain] == list(steps.ONE) and [row["key"] for row in rows] == with_hands
    kind, hands, face = steps.KINDS["hands"], rows[at], rows[at + 2]
    assert hands["expected"] == kind.still + kind.each * 50                          # the frames read, not all of them
    assert face["expected"] == 2 + .06 * 2 * 100                                     # every frame, read and solved
    assert [row["expected"] for row in rows if row not in (hands, face)] == [row["expected"] for row in plain]
    everyone = [(row["key"], row.get("person")) for row in steps.plan(100, people=[1, 3], count=3, hands=50)]
    assert everyone == [*((key, None) for key in steps.BEFORE), *((key, n) for n in (1, 3) for key in with_hands[:-1]),
                        *((key, None) for key in steps.AFTER)]
    # A clip above 40 frames a second has every second one read, also when their number is odd.
    assert [len(steps.hand_frames(n, fps)) for n, fps in ((7, 30), (7, 40), (7, 40.1), (7, 60), (8, 60), (1, 60))] == [
        7, 7, 4, 4, 4, 1]


def test_a_job_that_stopped_while_the_hands_were_read_goes_on_with_them():
    old = steps.plan(100, hands=50)
    for i, key in enumerate(("look", "open_track", "follow", "joints", "open_body", "pose")):
        steps.note(old, key, 100 * i, done=100, total=100)
    steps.note(old, "hands", 600)
    steps.note(old, "hands", 650, done=20, total=50)
    steps.finish(old, 660, ok=False)
    rows = steps.plan(100, before=old, hands=50)
    shown = shown_at(rows, 5000)
    # The poses are on the disk. The model is opened once more, for the hands alone.
    assert {s["key"]: s["state"] for s in shown["steps"]} == {
        **dict.fromkeys(("look", "open_track", "follow", "joints", "open_body", "pose"), "done"), "recheck": "skipped",
        **dict.fromkeys(("hands", "smooth", "face", "export", "preview"), "waiting")}
    assert steps.remaining(rows, 5000, True) == pytest.approx(
        sum(row["expected"] for row in rows if row["key"] in ("look", "open_body", "hands", "smooth", "face", "export", "preview")),
        abs=1)
    seen = [shown["percent"]]
    for now, key, done, reused in ((5000, "look", 0, False), (5004, "look", 100, False), (5012, "follow", 100, True),
                                   (5015, "joints", 100, True), (5016, "open_body", 0, False), (5017, "pose", 100, True),
                                   (5018, "hands", 0, False), (5060, "hands", 20, True), (5120, "hands", 50, False),
                                   (5121, "smooth", 0, False)):
        steps.note(rows, key, now, done=done, total=(50 if key == "hands" else 100) if done else 0, reused=reused)
        shown = shown_at(rows, now)
        assert shown["step"] == key
        seen.append(shown["percent"])
    assert seen == sorted(seen) and seen[-1] > steps.percent(old, 660)
    # Stopped once more after that, the hands are on the disk as well.
    steps.finish(rows, 5125, ok=False)
    again = {row["key"]: row for row in steps.plan(100, before=rows, hands=50)}
    assert again["hands"]["stored"] and again["pose"]["stored"] and "stored" not in again["smooth"]


def test_stopping_twice_loses_nothing_that_was_finished():
    first = steps.plan(100, before=stopped("smooth"))
    steps.note(first, "look", 5000)
    steps.finish(first, 5003, ok=False)                                              # at once
    second = steps.plan(100, before=json.loads(json.dumps(first)))
    assert steps.percent(second, 6000) == steps.percent(first, 5003) > 50
    assert [s["state"] for s in shown_at(second, 6000, 6000)["steps"]] == (
        ["done"] * 3 + ["skipped"] + ["done"] * 3 + ["waiting"] * 3)


# ---- two real conversions, played again ---------------------------------------------------------------------------
# Seconds from the records and file times of two conversions on one PC with a GTX 1660 SUPER (2026-12-24): 378 frames of
# 1280x720 in the morning, 69 of 1080x1920 in the afternoon while other programs kept it busy. `head` is before the
# first counted frame and `tail` after the last. Only the split of the tracking program is worked out: five calm runs
# gave 1.1 s a frame both ways, and the rest of its time was loading.
A_FRAME = 1.1
POSES = {378: (35, 72, 112, 151.6, 193.4, 222.4, 247.8, 272.6, 297.6, 322.6, 347.8, 372.6, 397.6, 422.7, 446.7, 470.3,
               493.9, 510.3, 531.7),
         69: (23.7, 48.8, 73.6, 84.8)}


def real(n, look, tracking, saving, joints, opening, smooth, export, drawing):
    """`(step, seconds, head, tail, frames counted)` in order."""
    follow = n * A_FRAME
    return [("look", *look, n), ("open_track", tracking - 2 * follow - saving, 0, 0, 0), ("follow", follow, 0, 0, n),
            ("recheck", follow + saving, A_FRAME, saving, n), ("joints", *joints, n), ("open_body", opening, 0, 0, 0),
            ("pose", POSES[n][-1] + 1, 0, 1, n), ("smooth", smooth, 0, 0, 0), ("export", export, 0, 0, 0),
            ("preview", *drawing, 2 * n)]


LONG = real(378, (7.3, 1.7, .5), 1133.9, 22, (38.1, 3, .5), 157, 34.6, 12.7, (60.2, 3, 6))
SHORT = real(69, (103.7, 40, 8), 548.9, 34, (46.2, 30, 5), 286, 29.7, 15.5, (21.5, 5, 4))


def with_hands(record, seconds):
    """The same conversion with fingers. Its video has 60 frames a second, so half of the frames are read."""
    at = next(i for i, part in enumerate(record) if part[0] == "pose") + 1
    count = len(steps.hand_frames(record[0][4], 60))
    face = ("face", 2 + .12 * record[0][4], 2, 0, 2 * record[0][4])
    return [*record[:at], ("hands", count * seconds, seconds, 0, count), record[at], face, *record[at + 1:]]


def words(record):
    """Every word of the worker as `(second, step, done, total)`, and how long it all took."""
    now, found = 0, []
    for key, seconds, head, tail, frames in record:
        found.append((now, key, 0, 0))
        times = np.linspace(head, seconds - tail, frames)
        if key == "pose":                                      # these times are known for every twenty frames
            times = np.interp(range(1, frames + 1), [0, *range(20, frames, 20), frames], [0, *POSES[frames]])
        found += [(now + float(t), key, i + 1, frames) for i, t in enumerate(times)]
        now += seconds
    return found, now


def play(record, known=()):
    """The conversion again, looked at once a second."""
    said, end = words(record)
    frames = record[0][4]
    hands = sum(part[4] for part in record if part[0] == "hands")
    doc = {"state": "running", "steps": steps.plan(frames, known, hands=hands), "began": 0, "known": bool(known)}
    seen = []
    for now in range(int(end) + 1):
        while said and said[0][0] <= now:
            at, key, done, total = said.pop(0)
            steps.note(doc["steps"], key, at, done=done, total=total)
        seen.append((now, steps.show(doc, now)))
    for at, key, done, total in said:
        steps.note(doc["steps"], key, at, done=done, total=total)
    steps.finish(doc["steps"], end, ok=True)
    return seen, end, doc


@pytest.mark.parametrize("record", [LONG, SHORT], ids=["378 frames", "69 frames"])
@pytest.mark.parametrize("known", [False, True], ids=["first on this PC", "after another"])
def test_a_real_conversion_always_moves_and_never_goes_back(record, known):
    other = play(SHORT if record is LONG else LONG)[2]
    seen, end, doc = play(record, [steps.measured(other["steps"], 1)] if known else ())
    assert seen[-1][1]["percent"] >= 90
    still = 0
    for (_, before), (now, after) in zip(seen, seen[1:]):
        assert before["percent"] <= after["percent"] <= 99
        running = [next(s for s in shown["steps"] if s["key"] == shown["step"]) for shown in (before, after)]
        still = still + 1 if (before["percent"], running[0]) == (after["percent"], running[1]) else 0
        assert still < 5, now
        assert now - 1 <= after["elapsed"] <= now
    assert steps.show({**doc, "state": "done", "ended": end, "took": end}, 0)["percent"] == 100


@pytest.mark.parametrize("known", ["nothing", "without fingers", "with fingers"])
def test_a_conversion_with_fingers_never_goes_back_either(known):
    other = {"nothing": None, "without fingers": LONG, "with fingers": with_hands(LONG, 2.6)}[known]
    record = with_hands(SHORT, 2.8)
    seen, end, doc = play(record, [steps.measured(play(other)[2]["steps"], 1)] if other else ())
    assert all(before["percent"] <= after["percent"] <= 99 for (_, before), (_, after) in zip(seen, seen[1:]))
    hands = [shown for _, shown in seen if shown["step"] == "hands"]
    assert len(hands) > 90 and hands[-1]["percent"] > hands[0]["percent"] + 5
    row = next(s for s in hands[-1]["steps"] if s["key"] == "hands")
    assert row["total"] == 35 and row["done"] >= 34
    if other:                                                  # also from a record of a time before there were fingers
        assert hands[0]["remaining"] == pytest.approx(35 * 2.8 + sum(r[1] for r in record[-4:]), rel=.35)


def test_time_left_is_right_within_a_third_after_half_way():
    """This PC knows the long conversion only. The short one is played, and the time left is compared once a minute."""
    known = [steps.measured(play(LONG)[2]["steps"], 1)]
    seen, end, _ = play(SHORT, known)
    fifth = next(now for now, shown in seen if any(s["key"] == "follow" and s.get("done", 0) >= 5 for s in shown["steps"]))
    table = [(now, shown["remaining"], round(end - now)) for now, shown in seen if now >= fifth and not now % 60]
    print(*(f"{now // 60:3} min: {left:4} s shown, {true:4} s left, {left / true - 1:+.0%}" for now, left, true in table), sep="\n")
    assert len(table) >= 10
    for now, left, true in table:
        assert abs(left / true - 1) <= .35, (now, left, true)
    # Nor does it leap about. The first step took ten times as long as on the run before, and the others did not.
    shown = [(now, s["remaining"]) for now, s in seen if s["remaining"] is not None]
    assert max(abs(b - a) for (_, a), (now, b) in zip(shown, shown[1:]) if end - now > 60) <= .1 * end


def test_no_time_is_given_while_a_step_takes_far_longer_than_ever():
    """Windows tidied the disk during a conversion, and opening the second model took 377 seconds instead of 110. For
    five minutes the page said that about two were left."""
    calm = real(69, (4.7, 1.9, .9), 410, 10.7, (10.6, 3.2, .3), 110, 11.6, 10.4, (13.7, 3, 2))
    held = real(69, (4.2, 1.9, .9), 292.5, 17.3, (32.5, 23, .3), 377, 10, 6, (13.7, 3, 2))
    seen, end, _ = play(held, [steps.measured(play(calm)[2]["steps"], 1)])
    left = {}
    for now, shown in seen:
        step = next(s for s in shown["steps"] if s["key"] == shown["step"])
        left.setdefault(step["key"], []).append((step["seconds"], shown["remaining"]))
    # At about twice the usual time the step has run over by more than all that is left. Then the number says nothing.
    opening = left.pop("open_body")
    assert all(value is not None for seconds, value in opening if seconds < 200)
    assert all(value is None for seconds, value in opening if seconds > 260)
    assert all(value is not None for rows in left.values() for _, value in rows)
    assert left["pose"][0][1] == pytest.approx(118, abs=20)


def test_time_left_is_not_guessed_before_anything_was_timed():
    seen, _, _ = play(SHORT)
    first = next(now for now, shown in seen if shown["remaining"] is not None)
    shown = seen[first][1]
    follow = next(s for s in shown["steps"] if s["key"] == "follow")
    assert shown["step"] == "follow" and follow["done"] >= 5 and follow["seconds"] >= 10
    assert all(shown["remaining"] is not None for now, shown in seen[first:])


# ---- what this PC remembers --------------------------------------------------------------------------------------
def test_this_pc_keeps_its_last_ten_speeds_and_nothing_about_the_video(tmp_path):
    done = play(SHORT)[2]
    for _ in range(12):
        steps.remember(done["steps"], 1)
    text = steps.speed_file().read_text(encoding="utf-8")
    kept = json.loads(text)["runs"]
    assert steps.speed_file() == tmp_path / "home" / "speed.json" and len(kept) == 10 == len(steps.runs())
    assert set(kept[0]) == {"people", "steps"} and set(kept[0]["steps"]) == set(steps.ONE)
    assert all(set(step) == {"still", "each"} for step in kept[0]["steps"].values())
    assert kept[0]["steps"]["pose"]["each"] == pytest.approx(84.8 / 69, rel=.05)
    for broken in ("", "[]", '{"runs": [{"steps": {"pose": {"still": -1, "each": 1}}}]}', '{"runs": [{"steps": {"x": 1}}]}'):
        steps.speed_file().write_text(broken, encoding="utf-8")
        assert steps.runs() == []


def test_what_an_older_version_remembered_is_not_used():
    """It counted the time the PC slept as well. After a night of that it said hours where minutes were right."""
    done = play(SHORT)[2]
    steps.remember(done["steps"], 1)
    told = json.loads(steps.speed_file().read_text(encoding="utf-8"))
    assert len(steps.runs()) == 1
    steps.speed_file().write_text(json.dumps(told | {"schema": "speed/1"}), encoding="utf-8")
    assert steps.runs() == []
    steps.remember(done["steps"], 1)                           # and the next conversion takes its place
    assert json.loads(steps.speed_file().read_text(encoding="utf-8")) == told


def test_a_conversion_that_read_back_old_work_says_nothing_about_speed():
    done = play(SHORT)[2]
    done["steps"][6]["reused"] = True
    steps.remember(done["steps"], 1)
    assert not steps.speed_file().exists()


def test_the_estimate_spans_the_recent_conversions():
    assert steps.estimate(120, []) is None
    slow, quick = (steps.measured(play(r)[2]["steps"], 1) for r in (SHORT, LONG))
    alone = steps.estimate(69, [slow])
    assert alone["one"][0] == alone["one"][1] == pytest.approx(words(SHORT)[1], rel=.05)
    both = steps.estimate(120, [slow, quick])
    assert both["one"][0] < both["one"][1] and both["person"][1] < both["one"][1]
    calm = {"people": 1, "steps": {k: v for k, v in quick["steps"].items() if k != "recheck"}}
    assert steps.estimate(120, [quick, calm])["one"][0] < steps.estimate(120, [quick])["one"][0] - 100
    # One conversion that ran beside something heavy does not stretch the estimates after it.
    heavy = {"people": 1, "steps": {k: {"still": 9 * v["still"], "each": 9 * v["each"]} for k, v in quick["steps"].items()}}
    assert steps.estimate(120, [quick] * 4 + [heavy]) == steps.estimate(120, [quick])


def test_the_time_for_the_fingers_comes_on_top_and_changes_no_other():
    old, new = (steps.measured(play(r)[2]["steps"], 1) for r in (LONG, with_hands(LONG, 3)))
    assert "hands" not in old["steps"] and new["steps"]["hands"]["each"] == pytest.approx(3, rel=.02)
    assert {k: v for k, v in new["steps"].items() if k not in ("hands", "face")} == old["steps"]
    before, after = steps.estimate(300, [old], 150), steps.estimate(300, [new], 150)
    assert all(before[k] == after[k] for k in ("one", "person"))
    # This PC has not drawn several people yet. How long that takes is guessed from the steps that are like it, and the face
    # is one more of those: a second or two in ten minutes.
    assert before.keys() == after.keys() and before["group"] == pytest.approx(after["group"], rel=.005)
    assert after["hands"] == [pytest.approx(450 + 2 + .12 * 150, rel=.02)] * 2         # the face is in it
    # A record without them still says how fast this PC is with a model.
    fast = {**old, "steps": {k: {"still": v["still"], "each": v["each"] / 2} for k, v in old["steps"].items()}}
    assert steps.estimate(300, [fast], 150)["hands"][0] == pytest.approx((before["hands"][0] + 20) / 2, abs=2)     # not the face, 20 s
    assert before["hands"][0] == pytest.approx(150 * 2.72, rel=.2)
    assert steps.estimate(300, [new])["hands"] == [round(v) for v in steps.rate([new])["hands"]["fixed"]]
    # Both kinds of record stand in the same file, one beside the other.
    for record in (with_hands(LONG, 3), LONG):
        steps.remember(play(record)[2]["steps"], 1)
    assert ["hands" in run["steps"] for run in steps.runs()] == [True, False]


def test_the_page_can_work_out_the_time_for_any_range():
    """While a range is dragged the page has no clip yet, only the number of frames."""
    assert steps.rate([]) is None
    known = [steps.measured(play(r)[2]["steps"], 1) for r in (SHORT, LONG)]
    rate = steps.rate(known)
    json.dumps(rate)
    for frames in (1, 69, 378, 600):
        told = steps.estimate(frames, known)
        for name in ("one", "group", "person"):
            assert told[name] == [round(a + b * frames) for a, b in zip(rate[name]["fixed"], rate[name]["frame"])]
            assert 0 < told[name][0] <= told[name][1]
        assert steps.estimate(frames, known, frames)["hands"] == [
            round(a + b * frames) for a, b in zip(rate["hands"]["fixed"], rate["hands"]["frame"])]
    # Three people were followed at 1.58 s a frame where one takes 1.1 s, and five at 2.29 s.
    calm = {"people": 1, "steps": {key: {"still": 0, "each": 1.1 if key == "follow" else 0} for key in steps.ONE}}
    group = {"people": 3, "steps": {key: {"still": 0, "each": 1.1 if key == "people_follow" else 0}
                                    for key in (*steps.BEFORE, *steps.AFTER)}}
    rate = steps.rate([calm, group])
    for people, each in ((3, 1.58), (5, 2.09)):
        assert rate["group"]["frame"][1] + people * (rate["person"]["frame"][1] - 1.1) == pytest.approx(each, abs=.03)


# ---- through the server ------------------------------------------------------------------------------------------
class Talking(FakeBackend):
    """Says the steps the way the real programs do."""

    def process(self, stage, folder, run, selection, progress, cancel):
        n = 24
        if stage == "track":
            progress(0, 0, step="look")
            progress(n, n, step="look")
            progress(0, 0, step="open_track")
            for i in range(1, n + 1):
                progress(i, n, step="follow")
            progress(n, n, step="recheck", count=[25, 25])
        elif stage == "preview":
            progress(0, 0, step="preview")
        super().process(stage, folder, run, selection, progress, cancel)
        if stage == "convert":
            progress(0, 0, step="open_body")
            progress(n, n, step="pose")
            progress(0, 0, "smooth", step="smooth")
            progress(0, 0, "verify", step="export")
            progress(n, n, "preview", step="preview", count=[48, 48])


def test_the_page_can_follow_a_job_from_its_turn_to_its_end(tmp_path, movie):
    backend = Talking()
    backend.hold.set()
    with running(tmp_path, backend) as api:
        first, second = api.create(movie), api.create(movie)
        assert api.call("jobs/" + first)["progress"] is None              # nothing to follow yet
        api.call(f"jobs/{first}/select", PICK)
        api.call(f"jobs/{second}/select", PICK)
        assert backend.entered.wait(5)
        view = api.call("jobs/" + first)
        assert view["state"] == "running" and view["progress"]["step"] == "recheck"
        assert 0 < view["progress"]["percent"] < 99 and view["progress"]["remaining"] is None
        by = {s["key"]: s for s in view["progress"]["steps"]}
        assert (by["follow"]["done"], by["recheck"]["done"], by["recheck"]["total"]) == (24, 25, 25)
        assert api.call("jobs/" + second)["progress"] is None             # its clock has not started
        time.sleep(1.2)
        freed = time.monotonic()
        backend.hold.clear()
        done = api.wait(first, "done")["progress"]
        assert done["percent"] == 100 and done["remaining"] == 0 and done["step"] is None and done["elapsed"] >= 1
        assert {s["state"] for s in done["steps"]} == {"done", "skipped"}
        took = api.wait(second, "done")["progress"]["elapsed"]
        assert took <= round(time.monotonic() - freed)                    # and the wait in the queue is not in it


def test_a_job_that_stops_goes_on_with_its_count(tmp_path, movie):
    backend = Talking()
    backend.hold.set()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5)
        api.call(f"jobs/{key}/cancel", {})
        stopped = api.wait(key, "canceled")["progress"]
        assert 0 < stopped["percent"] < 99 and stopped["remaining"] is None and stopped["step"] is None
        backend.entered.clear()
        assert api.call(f"jobs/{key}/resume", {})["progress"] is None                # it waits for its turn
        assert backend.entered.wait(5)
        on = api.call("jobs/" + key)["progress"]
        assert stopped["percent"] - 15 < on["percent"] <= stopped["percent"] and on["elapsed"] <= 5
        backend.hold.clear()
        assert api.wait(key, "done")["progress"]["percent"] == 100
        assert steps.runs() == []
        # Drawing the preview again keeps what the conversion took.
        root = api.app.sessions.jobs / key
        doc = sessions.read(root, "session.json")
        models.atomic_json(root / "session.json", doc | {"took": 700.4})
        models.atomic_json(root / "verified.json", sessions.read(root, "verified.json") | {"preview": "missing"})
        backend.entered.clear()
        backend.hold.set()
        api.call(f"jobs/{key}/render", {})
        assert backend.entered.wait(5)
        again = api.call("jobs/" + key)["progress"]
        assert again["elapsed"] <= 5 and len(again["steps"]) == 10
        backend.hold.clear()
        end = time.monotonic() + 5
        while (after := api.call("jobs/" + key))["state"] != "done" and time.monotonic() < end:
            time.sleep(.02)
        assert after["progress"]["elapsed"] == 700 and after["progress"]["percent"] == 100


def test_only_a_finished_conversion_is_remembered(tmp_path, movie):
    backend = Talking()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        backend.error = True
        api.call(f"jobs/{key}/select", PICK)
        api.wait(key, "failed")
        assert steps.runs() == []
        backend.error = False
        api.call(f"jobs/{key}/select", PICK)
        api.wait(key, "done")
        kept = steps.runs()
        assert len(kept) == 1 and "follow" in kept[0]["steps"]
        api.call(f"jobs/{key}/delete", {"confirm": True})
        assert steps.runs() == kept                                       # the speed of this PC outlives the job
        assert api.call("uploads", movie, 201)["rate"] == steps.rate(kept)
        view = api.call("jobs/" + api.create(movie))
        assert view["rate"] == steps.rate(kept) and view["estimate"] == steps.estimate(24, kept, 24)


class TalkingGroup(FakeGroup):
    def do_people(self, folder, run, selection, progress, cancel, who):
        progress(0, 0, "people", step="people_look")
        progress(0, 0, step="people_open")
        progress(24, 24, "people", step="people_follow")
        progress(24, 24, "people", step="people_crop", count=[48, 48])
        super().do_people(folder, run, selection, progress, cancel, who)

    def do_track(self, folder, run, selection, progress, cancel, who):
        for step in ("look", "open_track", "follow"):
            progress(0, 0, step=step)

    def do_convert(self, folder, run, selection, progress, cancel, who):
        for step in ("joints", "open_body"):
            progress(0, 0, step=step)
        progress(24, 24, step="pose")
        super().do_convert(folder, run, selection, progress, cancel, who)
        progress(0, 0, "smooth", step="smooth")
        progress(0, 0, "verify", step="export")

    def do_stage(self, folder, run, selection, progress, cancel, who):
        progress(0, 0, "stage", step="stage")
        progress(0, 0, "export", step="stage_export")
        super().do_stage(folder, run, selection, progress, cancel, who)
        progress(24, 24, "export", step="stage_preview", count=[48, 48])


def test_several_people_are_counted_one_after_another(tmp_path, movie):
    fake = TalkingGroup()
    fake.fail[1] = RuntimeError("private diagnostic")
    gate = threading.Event()
    fake.hold = (2, gate)
    with running(tmp_path, fake) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", GROUP)
        assert fake.entered.wait(8)
        shown = api.call("jobs/" + key)["progress"]
        rows = shown["steps"]
        assert [s["key"] for s in rows] == [*steps.BEFORE, *steps.PERSON * 3, *steps.AFTER]
        assert [s.get("person") for s in rows] == [None] * 4 + [n for n in (1, 2, 3) for _ in steps.PERSON] + [None] * 3
        one = {s["key"]: s["state"] for s in rows if s.get("person") == 1}
        assert one["pose"] == "stopped" and one["smooth"] == one["export"] == "skipped"      # person 1 failed on the way
        two = {s["key"]: s["state"] for s in rows if s.get("person") == 2}
        assert two["pose"] == "running" and two["recheck"] == "skipped" and two["smooth"] == "waiting"
        assert {s["state"] for s in rows if s.get("person") == 3} == {"waiting"}
        gate.set()
        done = api.wait(key, "done")["progress"]
        assert done["percent"] == 100 and {s["state"] for s in done["steps"]} <= {"done", "skipped", "stopped"}
        # Converting the failed person again goes on from there: the others stay finished.
        fake.fail.clear()
        gate.clear()
        fake.hold = (1, gate)
        fake.entered.clear()
        api.call(f"jobs/{key}/retry", {})
        assert fake.entered.wait(8)
        shown = api.call("jobs/" + key)["progress"]
        assert [(s["key"], s.get("person")) for s in shown["steps"]] == [(s["key"], s.get("person")) for s in rows]
        assert {s["state"] for s in shown["steps"] if s.get("person") in (2, 3)} == {"done", "skipped"}
        assert {s["state"] for s in shown["steps"] if s["key"] in steps.BEFORE} == {"done"}
        assert {s["state"] for s in shown["steps"] if s["key"] in steps.AFTER} == {"waiting"}      # one more on the stage
        assert shown["percent"] > 90
        gate.set()
        assert api.wait(key, "done")["progress"]["percent"] == 100


def test_a_person_who_is_lost_early_frees_the_rest_of_their_share():
    rows = steps.plan(100, people=[1, 2], count=2)
    for key in steps.BEFORE:
        steps.note(rows, key, 10)
    steps.note(rows, "look", 20, person=1)
    before = steps.percent(rows, 21)
    steps.drop(rows, 1, 22)
    after = steps.percent(rows, 22)
    steps.note(rows, "look", 22, person=2)
    assert after >= before + 25 and after == steps.percent(rows, 22)

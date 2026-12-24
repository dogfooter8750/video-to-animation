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

from motion import models, paths, sessions, steps
from motion.backends import body, counting, local, pipeline, preview, tracking
from motion.io import write_json
from motion.jobs import Job
from motion.m2 import kp2d
from test_group_sessions import GROUP, FakeGroup
from test_sessions import PICK, RIGHTS, FakeBackend, movie, running  # noqa: F401  (movie is a fixture)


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

    def compute(job, runner=None, progress=None):
        for i in range(6):
            progress(i + 1, 6)
        return {"detected": [True] * 6, "crop": {"used_track_boxes": False}}

    monkeypatch.setattr(pipeline, "check_file", lambda name: None)
    monkeypatch.setattr(kp2d, "sha256_file", lambda path: "same")
    monkeypatch.setattr(kp2d, "model_path", lambda name: name)
    monkeypatch.setattr(kp2d, "mediapipe_version", lambda: "1")
    monkeypatch.setattr(kp2d, "compute_kp2d", compute)
    pipeline.keypoints(job, {}, said)
    assert said.counts("joints") == [(i, 6) for i in range(1, 7)] and not any("reused" in e for e in said)
    said.clear()
    pipeline.keypoints(job, {}, said)
    assert said == [{"done": 6, "total": 6, "phase": None, "step": "joints", "reused": True}]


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
        from_numpy=lambda a: SimpleNamespace(to=lambda device: a)))
    n, counts = 9, []
    masks = np.stack([Predictor(n).mask] * n)
    ious = tracking.roundtrip(Predictor(n), {}, masks, masks.any(axis=(1, 2)), picked, "cuda",
                              lambda done, whole: counts.append((done, whole)))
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
    loaded = []
    monkeypatch.setattr(body, "load_model", lambda torch, dtype: loaded.append(len(said)) or ("model", 0))
    monkeypatch.setattr(body, "infer_frame", lambda *a: {k: np.zeros(s, np.float32) for k, s in body.SHAPES.items()})
    request = {"folder": str(tmp_path), "selection": {}}
    body.run(job, request, said, None, "fp32")
    assert loaded == [0]                                       # the frames without a person did not end the loading
    assert said.counts("pose") == [(i, n) for i in range(4, n + 1)] and not any("reused" in e for e in said)
    # Gone on after a stop: the first twenty frames are read back, then the model loads again.
    job.path("m2/parts/00020.npz").unlink()
    said.clear(), loaded.clear()
    body.run(job, request, said, None, "fp32")
    assert loaded == [0] and said.counts("pose")[0] == (21, n) and all(e["reused"] for e in said)
    # And with everything there no model is needed at all.
    said.clear(), loaded.clear()
    body.run(job, request, said, None, "fp32")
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
    rows = steps.plan()
    say = lambda key, now, *count: steps.note(rows, key, now, done=count[0] if count else 0, total=count[1] if count else 0)
    say("look", 100)
    say("look", 101, 4, 10)
    say("open_track", 103)                                     # the count of `look` was written over before it was read
    say("follow", 110, 1, 10)
    say("follow", 119, 10, 10)
    say("joints", 121)                                         # no second look this time
    shown = steps.show({"state": "running", "steps": rows, "began": 100}, 125)
    state = {s["key"]: s["state"] for s in shown["steps"]}
    assert state["look"] == state["open_track"] == state["follow"] == "done" and state["recheck"] == "skipped"
    assert state["joints"] == "running" and state["pose"] == "waiting" and shown["step"] == "joints"
    look, follow = shown["steps"][0], shown["steps"][2]
    assert look == {"key": "look", "state": "done", "seconds": 3, "done": 10, "total": 10}
    assert follow["seconds"] == 11 and shown["elapsed"] == 25 and shown["steps"][-1] == {"key": "preview", "state": "waiting"}
    before = json.dumps(rows)
    say("look", 130, 10, 10)                                   # a late word about a finished step
    say("dance", 131, 1, 2)                                    # or about one this version does not know
    assert json.dumps(rows) == before


def test_a_stopped_conversion_stays_where_it_was():
    rows = steps.plan()
    steps.note(rows, "look", 0, done=100, total=100)
    steps.note(rows, "open_track", 5)
    steps.note(rows, "follow", 50, done=1, total=100)
    steps.note(rows, "follow", 90, done=40, total=100)
    # A server that was killed wrote nothing more. A later one shows the job as it was, not the time since.
    cut = steps.show({"state": "interrupted", "steps": rows, "began": 0}, 9999)
    assert cut["elapsed"] == 90 and cut["step"] is None and cut["steps"][2]["state"] == "stopped"
    steps.finish(rows, 92, ok=False)
    shown = steps.show({"state": "canceled", "steps": rows, "began": 0, "ended": 92}, 9999)
    assert shown["elapsed"] == 92 and shown["step"] is None
    assert [s["state"] for s in shown["steps"][:4]] == ["done", "done", "stopped", "waiting"]
    assert shown["steps"][2]["done"] == 40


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
        by = {s["key"]: s for s in view["progress"]["steps"]}
        assert (by["follow"]["done"], by["recheck"]["done"], by["recheck"]["total"]) == (24, 25, 25)
        assert api.call("jobs/" + second)["progress"] is None             # its clock has not started
        time.sleep(1.2)
        backend.hold.clear()
        done = api.wait(first, "done")["progress"]
        assert done["step"] is None and done["elapsed"] >= 1
        assert {s["state"] for s in done["steps"]} == {"done", "skipped"}
        assert api.wait(second, "done")["progress"]["elapsed"] <= 1       # and the wait in the queue is not in it


def test_a_job_that_stops_and_starts_again_begins_a_new_count(tmp_path, movie):
    backend = Talking()
    backend.hold.set()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5)
        api.call(f"jobs/{key}/cancel", {})
        stopped = api.wait(key, "canceled")["progress"]
        assert stopped["step"] is None and stopped["steps"][3]["state"] == "stopped"
        backend.hold.clear()
        assert api.call(f"jobs/{key}/resume", {})["progress"] is None
        assert {s["state"] for s in api.wait(key, "done")["progress"]["steps"]} == {"done", "skipped"}
        root = api.app.sessions.jobs / key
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
        assert after["progress"]["steps"][-1]["state"] == "done"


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
        api.call(f"jobs/{key}/rights", RIGHTS)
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
        assert {s["state"] for s in done["steps"]} <= {"done", "skipped", "stopped"}
        # Converting the failed person again is a run of its own: that person and the stage.
        fake.fail.clear()
        api.call(f"jobs/{key}/retry", {})
        again = api.wait(key, "done")["progress"]["steps"]
        assert [(s["key"], s.get("person")) for s in again] == [
            *((k, 1) for k in steps.PERSON), *((k, None) for k in steps.AFTER)]

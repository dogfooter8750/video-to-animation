# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A job with several people: one at a time, one failure at a time, one stage at the end."""
import io
import shutil
import threading
import time
import zipfile

import pytest

from motion import paths, sessions
from motion.group import MAX_PEOPLE, layout
from motion.models import atomic_json, digest
from motion.paths import group_job_bytes
from test_sessions import PATIENCE, long_job, movie, running, three_seconds  # noqa: F401  (movie is a fixture)

POINTS = [[.2, .4], [.5, .4], [.8, .4]]
GROUP = {"frame": 0, "points": POINTS}


@pytest.fixture(autouse=True)
def disk(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


class FakeGroup:
    """Writes what the real worker steps write, so the job logic is tested without a GPU."""

    def __init__(self):
        self.calls = []
        self.fail = {}                  # person number -> exception for the convert step
        self.lost = set()               # people the people step cannot crop
        self.running = 0
        self.overlap = False
        self.hold = None                # (person number, Event): block that person's convert
        self.entered = threading.Event()
        self.selections = []
        self.looked = []
        self.found = [{"box": [.1, .1, .3, .9], "point": [.2, .4], "score": .9}]

    def number(self, folder):
        return int(folder.name[1:]) if folder.name.startswith("p") and folder.name[1:].isdigit() else 0

    def process(self, stage, folder, run, selection, progress, cancel):
        who = self.number(folder)
        self.calls.append((stage, who))
        if stage in ("track", "convert"):
            self.selections.append((who, dict(selection)))
        if self.running:
            self.overlap = True
        self.running += 1
        try:
            getattr(self, "do_" + stage)(folder, run, selection, progress, cancel, who)
        finally:
            self.running -= 1

    def do_find(self, folder, run, selection, progress, cancel, who):
        self.looked.append(dict(selection))
        atomic_json(folder / "find.json", {"frame": selection["frame"], "clip": digest(folder / "clip.mp4"),
                                           "people": self.found})

    def do_people(self, folder, run, selection, progress, cancel, who):
        group = folder / "group"
        group.mkdir(exist_ok=True)
        progress(1, 2, "people")
        people = {}
        for k in range(len(selection["points"])):
            if k + 1 in self.lost:
                people[str(k + 1)] = {"state": "failed", "error": "lost", "frame": selection["frame"]}
                continue
            child = layout.person_dir(folder, k)
            child.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / "clip.mp4", child / "clip.mp4")
            atomic_json(child / "clip.json", {"sha256": digest(child / "clip.mp4"), "width": 192, "height": 108,
                                              "frames": 24, "rate": "30", "fps": 30.0, "seconds": .8})
            people[str(k + 1)] = {"state": "ok", "click": [.5, .5], "width": 192, "height": 108}
        atomic_json(group / "scene.json", {"anchor": 0, "people": people, "stage": {}})
        atomic_json(group / "track.json", {"warnings": [{"kind": "cross", "person": 1, "start": 3, "end": 8},
                                                         {"kind": "swap", "person": 2, "start": 9, "end": 12},
                                                         {"kind": "other", "person": 2, "start": 0, "end": 1}]})
        progress(2, 2, "people")

    def do_track(self, folder, run, selection, progress, cancel, who):
        progress(1, 2)

    def do_convert(self, folder, run, selection, progress, cancel, who):
        if self.hold and self.hold[0] == who:
            self.entered.set()
            while not self.hold[1].is_set():
                if cancel.wait(.02):
                    return
        progress(1, 2)
        if who in self.fail:
            raise self.fail[who]
        runs = folder / "pipeline" / run
        for name in ("m1/mask/00000.png", "m2/raw-sam3dbody.npz", "m2/parts/a.bin", "m5/motion.fbx", "m1/masks.npz"):
            (runs / name).parent.mkdir(parents=True, exist_ok=True)
            (runs / name).write_bytes(b"x" * 64)
        (runs / "m3").mkdir(parents=True, exist_ok=True)
        (runs / "m3" / "refined.json").write_bytes(b"{}")
        (runs / "m3" / "refined.npz").write_bytes(b"npz")
        (runs / "m3" / "notes.txt").write_bytes(b"gone")
        shutil.copyfile(paths.ROOT / "assets/mannequin/mannequin.fbx", folder / "motion.fbx")
        (folder / "inplace.fbx").write_bytes((folder / "motion.fbx").read_bytes() + bytes([who]))
        (folder / "contacts.json").write_bytes(b"[]")
        (folder / "terms.txt").write_bytes(b"Test data only")
        (folder / "scratch.bin").write_bytes(b"y" * 32)
        atomic_json(folder / "draft.json", {"engine": {"commercial_ok": True, "license_snapshot": "terms.txt"}})
        atomic_json(folder / "verified.json", {
            "run": run, "ok": True, "clip": digest(folder / "clip.mp4"), "terms": digest(folder / "terms.txt"),
            "draft": digest(folder / "draft.json"), "preview": "missing",
            "files": {"motion": digest(folder / "motion.fbx"), "inplace": digest(folder / "inplace.fbx"),
                      "contacts": digest(folder / "contacts.json")}})
        progress(2, 2)

    def do_stage(self, folder, run, selection, progress, cancel, who):
        progress(1, 2, "stage")
        shutil.copyfile(paths.ROOT / "assets/mannequin/mannequin.fbx", folder / "stage.fbx")
        shutil.copyfile(folder / "clip.mp4", folder / "compare.mp4")
        atomic_json(folder / "group" / "stage.json", {
            "preview": "rendered", "verify": {"max_head_err_m": 1e-5, "bone_len_dev_m": 0, "key_count": 24},
            "people": {"1": {"filled": [[4, 6]]}, "2": {"filled": []}}})
        self.stage_people = selection["done"]
        progress(2, 2, "export")


def start(api, movie):
    key = api.create(movie)
    return key, "jobs/" + key + "/", api.app.sessions.jobs / key


def test_people_are_converted_one_after_another_and_published_with_one_stage(tmp_path, movie):
    fake = FakeGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        view = api.call(prefix + "select", GROUP)
        assert view["group"]["count"] == 3 and view["group"]["points"] == POINTS and view["group"]["frame"] == 0
        done = api.wait(key, "done")
        assert fake.calls == [("people", 0), ("track", 1), ("convert", 1), ("track", 2), ("convert", 2),
                              ("track", 3), ("convert", 3), ("stage", 0)]
        assert not fake.overlap and fake.stage_people == [0, 1, 2]
        group = done["group"]
        assert group["step"] == "done" and group["current"] is None and group["failed"] == []
        assert [p["state"] for p in group["people"]] == ["done"] * 3
        assert all(sorted(p["files"]) == ["contacts", "inplace", "motion"] for p in group["people"])
        # swap and crossing doubts from numbering, a stretch filled in by the stage step, nothing unknown
        kinds = sorted((w["kind"], w["person"], w["start"], w["end"]) for w in group["warnings"])
        assert kinds == [("cross", 1, 3, 8), ("filled", 1, 4, 6), ("swap", 2, 9, 12)]
        names = set(done["files"])
        assert names == {"stage", "all", "compare"} | {f"p{n}-{k}" for n in (1, 2, 3) for k in ("motion", "inplace", "contacts")}
        assert done["views"] == ["compare"]
        for n in (1, 2, 3):
            body = api.call(prefix + f"files/p{n}-inplace")
            assert body == (layout.person_dir(root, n - 1) / "inplace.fbx").read_bytes()
        assert api.call(prefix + "files/stage").startswith(b"Kaydara")
        with zipfile.ZipFile(io.BytesIO(api.call(prefix + "files/all"))) as bundle:
            assert sorted(bundle.namelist()) == sorted(["stage.fbx"] + [f"p{n}-{f}" for n in (1, 2, 3)
                                                                          for f in ("motion.fbx", "inplace.fbx", "contacts.json")])
            assert bundle.read("p2-inplace.fbx") == (layout.person_dir(root, 1) / "inplace.fbx").read_bytes()
        # each finished person's selection is the ordinary single person one, on their own crop
        for who, selection in fake.selections:
            assert selection == {"frame": 0, "point": [.5, .5], "exclude": [], "preview": False}


def test_a_finished_person_keeps_only_the_files_that_matter(tmp_path, movie):
    with running(tmp_path, FakeGroup()) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        api.wait(key, "done")
        child = layout.person_dir(root, 0)
        assert sorted(p.name for p in child.iterdir()) == sorted(
            ["clip.mp4", "clip.json", "motion.fbx", "inplace.fbx", "contacts.json", "verified.json", "draft.json",
             "terms.txt", "pipeline"])
        run = layout.run_dir(child)
        assert sorted(p.name for p in run.iterdir()) == ["m3"]
        assert sorted(p.name for p in (run / "m3").iterdir()) == ["refined.json", "refined.npz"]


def test_one_person_failing_is_reported_at_once_and_the_others_go_on(tmp_path, movie):
    fake = FakeGroup()
    fake.fail[2] = sessions.TrackingIssue("occluded", 7)
    gate = threading.Event()
    fake.hold = (3, gate)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        assert fake.entered.wait(8)
        middle = api.call("jobs/" + key)                     # person 3 is converting; person 2 failed a moment ago
        assert middle["state"] == "running" and middle["group"]["current"] == 3
        assert [(p["state"], p["error"], p["frame"]) for p in middle["group"]["people"]] == [
            ("done", None, None), ("failed", "occluded", 7), ("running", None, None)]
        assert middle["group"]["failed"] == [2]
        gate.set()
        done = api.wait(key, "done")
        assert fake.stage_people == [0, 2]
        assert done["group"]["failed"] == [2] and done["group"]["retryable"] == [2]
        assert set(done["files"]) == {"stage", "all", "compare"} | {f"p{n}-{k}" for n in (1, 3) for k in ("motion", "inplace", "contacts")}
        api.call(prefix + "files/p2-motion", status=403)
        with zipfile.ZipFile(io.BytesIO(api.call(prefix + "files/all"))) as bundle:
            assert not any(name.startswith("p2-") for name in bundle.namelist())


def test_retry_converts_only_the_failed_people_and_makes_a_new_stage(tmp_path, movie):
    fake = FakeGroup()
    fake.fail[2] = RuntimeError("private diagnostic")
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        first = api.wait(key, "done")
        assert first["group"]["people"][1]["error"] == "processing" and "private diagnostic" not in str(first)
        fake.fail.clear()
        fake.calls.clear()
        api.call(prefix + "retry", {})
        second = api.wait(key, "done")
        assert fake.calls == [("track", 2), ("convert", 2), ("stage", 0)] and fake.stage_people == [0, 1, 2]
        assert second["group"]["failed"] == [] and len(second["files"]) == 3 + 9
        api.call(prefix + "retry", {}, 409)                  # nothing left to retry


def test_a_person_who_cannot_be_cropped_is_reported_and_cannot_be_retried(tmp_path, movie):
    fake = FakeGroup()
    fake.lost.add(2)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        done = api.wait(key, "done")
        assert done["group"]["people"][1]["state"] == "failed" and done["group"]["people"][1]["error"] == "lost"
        assert done["group"]["failed"] == [2] and done["group"]["retryable"] == []
        assert ("convert", 2) not in fake.calls and fake.stage_people == [0, 2]
        api.call(prefix + "retry", {}, 409)


def test_a_click_on_nobody_is_said_for_that_person_only(tmp_path, movie):
    class Clicks(FakeGroup):
        def do_people(self, folder, run, selection, progress, cancel, who):
            super().do_people(folder, run, selection, progress, cancel, who)
            atomic_json(folder / "group" / "prompts.json",               # a person was found at the first click only
                        {"frame": 0, "people": [{"box": [0, 0, 1, 1]}, {"box": None}, {"box": None}]})

    fake = Clicks()
    fake.lost.add(3)                                                    # never cropped
    fake.fail[2] = sessions.TrackingIssue("occluded", 7)                # cropped, then lost
    fake.fail[1] = sessions.TrackingIssue("nobody", 4)                  # found at the click, not again in the crop
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        failed = api.wait(key, "failed")
        assert [p["error"] for p in failed["group"]["people"]] == ["lost", "nobody", "nobody"]


def test_when_everyone_fails_the_job_fails_with_the_first_reason(tmp_path, movie):
    fake = FakeGroup()
    for n in (1, 2, 3):
        fake.fail[n] = sessions.TrackingIssue("lost", 4)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        failed = api.wait(key, "failed")
        assert failed["error"] == "lost" and failed["group"]["failed"] == [1, 2, 3]
        assert ("stage", 0) not in fake.calls and failed["files"] == []


@pytest.mark.parametrize("step", ["convert", "people"])
def test_starting_again_after_everyone_failed_tries_them_again(tmp_path, movie, step):
    fake = FakeGroup()
    if step == "convert":
        fake.fail = {n: sessions.TrackingIssue("lost", 4) for n in (1, 2, 3)}
    else:
        fake.lost = {1, 2, 3}
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        api.wait(key, "failed")
        fake.fail, fake.lost = {}, set()
        fake.calls.clear()
        api.call(prefix + "resume", {})
        done = api.wait(key, "done")
        assert done["group"]["failed"] == []
        assert ("convert", 1) in fake.calls and ("convert", 3) in fake.calls and ("stage", 0) in fake.calls
        assert (("people", 0) in fake.calls) == (step == "people")    # finished numbering is reused


class FingerGroup(FakeGroup):
    """Person 1 has the left hand read more than the right one, and so on."""

    def do_convert(self, folder, run, selection, progress, cancel, who):
        super().do_convert(folder, run, selection, progress, cancel, who)
        if selection.get("fingers"):
            for name in layout.KEEP_RUN[2:]:
                (folder / "pipeline" / run / name).write_bytes(b"hands")
            atomic_json(folder / "verified.json", sessions.read(folder, "verified.json") | {"fingers": [.1 * who, .9]})


def test_everyone_in_a_group_gets_fingers_and_a_share_of_their_own(tmp_path, movie):
    fake = FingerGroup()
    fake.fail[2] = RuntimeError("private diagnostic")
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        for wrong in (1, "yes", None):
            assert api.call(prefix + "select", GROUP | {"fingers": wrong}, 400)["error"] == "fields"
        api.call(prefix + "select", GROUP | {"fingers": True})
        first = api.wait(key, "done")
        assert first["picked"] == GROUP | {"fingers": True} and first["fingers"] is None
        assert [p["fingers"] for p in first["group"]["people"]] == [[.1, .9], None, [pytest.approx(.3), .9]]
        assert [s["key"] for s in first["progress"]["steps"]].count("hands") == 3
        assert {k for _, s in fake.selections for k in s} == {"frame", "point", "exclude", "preview", "fingers"}
        kept = layout.run_dir(layout.person_dir(root, 0)) / "m3"
        assert sorted(p.name for p in kept.iterdir()) == [
            "face.json", "face.npz", "fingers.json", "fingers.npz", "refined.json", "refined.npz"]
        # The person who failed is converted again, with fingers as well.
        fake.fail.clear()
        fake.selections.clear()
        api.call(prefix + "retry", {})
        second = api.wait(key, "done")
        assert [(who, s["fingers"]) for who, s in fake.selections] == [(2, True)] * 2
        assert [p["fingers"][0] for p in second["group"]["people"]] == pytest.approx([.1, .2, .3])
        assert sessions.read(root, "verified.json")["group"]["fingers"]["2"] == [.2, .9]
        # A report that was damaged says nothing about the hands, and the files stay.
        report = sessions.read(root, "verified.json")
        report["group"]["fingers"] = {"1": [2, .5], "3": [.3, .9]}
        atomic_json(root / "verified.json", report)
        view = api.call("jobs/" + key)
        assert [p["fingers"] for p in view["group"]["people"]] == [None, None, [.3, .9]] and view["files"] == second["files"]
        # And without fingers there is no word about them.
        fake.selections.clear()
        api.call(prefix + "select", GROUP | {"fingers": False})
        third = api.wait(key, "done")
        assert third["picked"] == GROUP and [p["fingers"] for p in third["group"]["people"]] == [None] * 3
        assert not any("fingers" in s for _, s in fake.selections)
        assert "fingers" not in sessions.read(root, "verified.json")["group"]
        assert "hands" not in [s["key"] for s in third["progress"]["steps"]]


class FaceGroup(FingerGroup):
    """Person 1 has a face, nothing was read of person 2's, and person 3's folder has an old file nobody vouches for."""

    def do_convert(self, folder, run, selection, progress, cancel, who):
        super().do_convert(folder, run, selection, progress, cancel, who)
        if selection.get("fingers"):
            report = sessions.read(folder, "verified.json")
            if who != 2:
                (folder / "face.csv").write_bytes(b"face of %d\n" % who)
            if who == 1:
                report["files"]["face"] = digest(folder / "face.csv")
            atomic_json(folder / "verified.json", report | {"face": [.75, 0, 0][who - 1]})
        else:
            (folder / "face.csv").unlink(missing_ok=True)


def test_a_face_belongs_to_the_person_it_was_read_from(tmp_path, movie):
    fake = FaceGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP | {"fingers": True})
        done = api.wait(key, "done")
        people = done["group"]["people"]
        assert done["face"] is None and [p["face"] for p in people] == [.75, 0, 0]
        assert [sorted(p["files"]) for p in people] == [["contacts", "face", "inplace", "motion"]] + [["contacts", "inplace", "motion"]] * 2
        assert [name for name in done["files"] if name.endswith("face")] == ["p1-face"]
        steps = [s["key"] for s in done["progress"]["steps"]]
        assert steps.count("face") == 3 and steps.index("face") == steps.index("export") - 1
        assert api.call(prefix + "files/p1-face") == b"face of 1\n"
        for name in ("p2-face", "p3-face", "face"):
            api.call(prefix + "files/" + name, status=403)
        with zipfile.ZipFile(io.BytesIO(api.call(prefix + "files/all"))) as packed:
            assert [name for name in packed.namelist() if "face" in name] == ["p1-face.csv"]
            assert packed.read("p1-face.csv") == b"face of 1\n"
        path = layout.person_dir(root, 0) / "face.csv"
        assert path.exists()                                          # kept when the intermediates went
        path.write_bytes(b"changed")
        api.call(prefix + "files/p1-face", status=403)
        path.write_bytes(b"face of 1\n")
        report = sessions.read(root, "verified.json")
        atomic_json(root / "verified.json", report | {"group": report["group"] | {"face": {"1": 2, "2": True, "3": .5}}})
        view = api.call("jobs/" + key)
        assert [p["face"] for p in view["group"]["people"]] == [None, None, .5] and view["files"] == done["files"]
        # Without fingers nothing of it is left.
        api.call(prefix + "select", GROUP)
        off = api.wait(key, "done")
        assert [p["face"] for p in off["group"]["people"]] == [None] * 3 and not [n for n in off["files"] if "face" in n]
        assert "face" not in [s["key"] for s in off["progress"]["steps"]] and "face" not in sessions.read(root, "verified.json")["group"]
        assert not list(root.rglob("face.csv"))
        api.call(prefix + "files/p1-face", status=403)
        # And one person alone starts without what the group left.
        api.call(prefix + "select", GROUP | {"fingers": True})
        api.wait(key, "done")
        (root / "face.csv").write_bytes(b"old")
        api.call(prefix + "select", {"frame": 0, "points": POINTS[:2]})
        api.wait(key, "done")
        assert not list(root.rglob("face.csv"))


def test_canceled_job_resumes_without_redoing_finished_people(tmp_path, movie):
    fake = FakeGroup()
    gate = threading.Event()
    fake.hold = (2, gate)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        assert fake.entered.wait(8)
        api.call(prefix + "cancel", {})
        api.wait(key, "canceled")
        states = [p["state"] for p in api.call("jobs/" + key)["group"]["people"]]
        assert states == ["done", "running", "waiting"]
        fake.hold = None
        fake.calls.clear()
        api.call(prefix + "resume", {})
        api.wait(key, "done")
        assert fake.calls == [("track", 2), ("convert", 2), ("track", 3), ("convert", 3), ("stage", 0)]


def test_a_new_selection_starts_over_and_a_single_person_selection_leaves_the_group(tmp_path, movie):
    fake = FakeGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        api.wait(key, "done")
        old = layout.person_dir(root, 2)
        assert old.is_dir()
        api.call(prefix + "select", {"frame": 0, "points": POINTS[:2]})
        api.wait(key, "done")
        assert not old.exists()
        assert api.call("jobs/" + key)["group"]["count"] == 2
        # one person afterwards: the people folders, the stage file and the ZIP go, and the job reads as a one person job
        api.call(prefix + "select", {"frame": 0, "point": [.5, .5]})
        api.wait(key, "done")
        for name in ("people", "group", "stage.fbx", "all.zip"):
            assert not (root / name).exists(), name
        view = api.call("jobs/" + key)
        assert view["group"] is None and set(view["files"]) == {"motion", "inplace", "contacts"}
        # several people again: the one person result is not left behind
        api.call(prefix + "select", GROUP)
        api.wait(key, "done")
        assert not (root / "motion.fbx").exists() and not (root / "contacts.json").exists()
        assert "p1-motion" in api.call("jobs/" + key)["files"]


def test_a_refused_pick_of_one_person_costs_no_files(tmp_path, movie, monkeypatch):
    """Picking one person deletes the result of several. It was gone as well when the pick was then refused."""
    one, asked, go_on, make = {"frame": 0, "point": [.5, .5]}, threading.Event(), threading.Event(), sessions.preview_video

    def slow(*args):
        asked.set()
        assert go_on.wait(PATIENCE)
        return make(*args)

    monkeypatch.setattr(sessions, "preview_video", slow)
    with running(tmp_path, FakeGroup()) as api:
        key = long_job(api, three_seconds(tmp_path, movie))
        prefix = "jobs/" + key + "/"
        api.call(prefix + "select", GROUP)
        done = api.wait(key, "done")
        assert {"stage", "all", "p1-motion"} <= set(done["files"])
        watching = threading.Thread(target=api.call, args=(prefix + "preview", {"view": "compare"}))
        watching.start()
        try:
            assert asked.wait(PATIENCE)
            for refused, status in ((one | {"trial": True}, 409), (one, 409), (one | {"point": [.5, 2]}, 400)):
                api.call(prefix + "select", refused, status)
                assert api.call("jobs/" + key) == done
        finally:
            go_on.set()
            watching.join(PATIENCE)
    with running(tmp_path) as api:                # and where nothing can be converted
        api.call(prefix + "select", one, 503)
        assert api.call("jobs/" + key)["files"] == done["files"]


def test_picked_points_are_checked(tmp_path, movie):
    with running(tmp_path, FakeGroup()) as api:
        key, prefix, root = start(api, movie)
        for bad in ({"frame": 0, "points": [[.5, .5]]},                             # one person is the ordinary request
                    {"frame": 0, "points": [[.1 * i + .05, .5] for i in range(MAX_PEOPLE + 1)]},
                    {"frame": 0, "points": [[.5, .5], [.51, .51]]},                   # the same person clicked twice
                    {"frame": 0, "points": [[.5, .5], [2, .5]]},
                    {"frame": 0, "points": [[.5, .5], [True, .5]]},
                    {"frame": 24, "points": POINTS},
                    {"frame": 0, "points": POINTS, "exclude": []},
                    {"frame": 0, "points": POINTS, "trial": True},
                    {"frame": 0, "points": "all"}):
            api.call(prefix + "select", bad, 400)
        nine = {"frame": 0, "points": [[.1 * i + .05, .5] for i in range(MAX_PEOPLE)]}
        api.call(prefix + "select", nine)
        assert api.wait(key, "done")["group"]["count"] == MAX_PEOPLE


def test_the_find_button_suggests_people_without_changing_the_job(tmp_path, movie):
    fake = FakeGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        before = api.call("jobs/" + key)
        found = api.call(prefix + "find", {"frame": 3})
        assert found == {"frame": 3, "people": fake.found}
        assert fake.calls == [("find", 0)] and api.call("jobs/" + key) == before
        api.call(prefix + "find", {"frame": 99}, 400)
        api.call(prefix + "find", {"frame": 3, "extra": 1}, 400)
        fake.found = [{"box": [0, 0, 2, 1], "point": [.5, .5], "score": .5}]
        api.call(prefix + "find", {"frame": 3}, 403)


def test_a_search_at_clicked_spots_tells_the_finder_where(tmp_path, movie):
    fake = FakeGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "find", {"frame": 3, "points": [[.2, .4], [.7, .5]]})
        assert fake.looked == [{"frame": 3, "points": [[.2, .4], [.7, .5]]}]
        for bad in ([], [[.2]], [[2, 0]], "a", [[.1, .1]] * (MAX_PEOPLE + 1)):
            api.call(prefix + "find", {"frame": 3, "points": bad}, 400)


def test_find_needs_the_local_backend(tmp_path, movie):
    with running(tmp_path, None) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "find", {"frame": 0}, 503)
        api.call(prefix + "select", GROUP, 503)


def test_the_space_a_group_needs_grows_by_what_each_person_keeps(tmp_path, movie, monkeypatch):
    with running(tmp_path, FakeGroup()) as api:
        key, prefix, root = start(api, movie)
        space = api.call("jobs/" + key)["space"]
        assert group_job_bytes(24, 5) == space["need"] + 4 * space["per_person"]
        monkeypatch.setattr(sessions, "remaining", lambda _: group_job_bytes(24, 2) + 1)
        api.call(prefix + "select", GROUP)
        failed = api.wait(key, "failed")
        assert failed["error"] == "disk" and failed["group"]["current"] is None


def test_a_job_that_is_still_running_cannot_be_reselected_or_deleted(tmp_path, movie):
    fake = FakeGroup()
    gate = threading.Event()
    fake.hold = (1, gate)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        assert fake.entered.wait(8)
        api.call(prefix + "select", GROUP, 409)
        api.call(prefix + "delete", {"confirm": True}, 409)
        gate.set()
        api.wait(key, "done")


def test_downloads_wait_for_the_conversion_and_reject_changed_files(tmp_path, movie):
    fake, gate = FakeGroup(), threading.Event()
    fake.hold = (2, gate)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        assert fake.entered.wait(PATIENCE)
        view = api.call("jobs/" + key)
        assert view["files"] == [] and all(p["files"] == [] for p in view["group"]["people"])
        for name in ("all", "stage", "p1-motion"):               # person 1 is ready, the others are not
            api.call(prefix + "files/" + name, status=403)
        gate.set()
        done = api.wait(key, "done")
        assert {"all", "stage", "p1-motion"} <= set(done["files"]) and not {"confirmed", "kind"} & done.keys()
        assert api.call(prefix + "files/stage").startswith(b"Kaydara")
        assert zipfile.is_zipfile(io.BytesIO(api.call(prefix + "files/all")))
        assert api.call(prefix + "files/p1-motion").startswith(b"Kaydara")
        path = layout.person_dir(root, 0) / "motion.fbx"
        previous = path.read_bytes()
        path.write_bytes(b"changed")
        api.call(prefix + "files/p1-motion", status=403)
        assert "p1-motion" not in api.call("jobs/" + key)["files"]
        path.write_bytes(previous)
        zipped = root / "all.zip"
        zipped.write_bytes(b"changed")
        api.call(prefix + "files/all", status=403)
        for name in ("p0-motion", "p10-motion", "p1-draft"):
            api.call(prefix + "files/" + name, status=403)                  # a name that is not a person's file
        for name in ("P1-motion", "p1-motion.fbx"):
            api.call(prefix + "files/" + name, status=404)


def test_the_people_nobody_was_found_at_are_kept_for_the_result(tmp_path, movie):
    fake = FakeGroup()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        for bad in ([4], [2, 2], [0]):
            api.call(prefix + "select", GROUP | {"unfound": bad}, 400)
        api.call(prefix + "select", GROUP | {"unfound": [3, 2]})
        view = api.wait(key, "done")
        assert view["unfound"] == [2, 3] and view["picked"] == GROUP
        assert all("unfound" not in selection for _, selection in fake.selections)


def test_a_person_followed_for_a_while_is_lost_not_missing(tmp_path, movie):
    class Clicks(FakeGroup):
        def do_people(self, folder, run, selection, progress, cancel, who):
            super().do_people(folder, run, selection, progress, cancel, who)
            atomic_json(folder / "group" / "prompts.json",               # no one was found at any click
                        {"frame": 0, "people": [{"box": None}, {"box": None}, {"box": None}]})

    fake = Clicks()
    fake.fail[1] = sessions.TrackingIssue("occluded", 20)                # followed for 20 frames
    fake.fail[2] = sessions.TrackingIssue("lost", 20, 2)                 # gone at once, the longest gap later
    fake.fail[3] = sessions.TrackingIssue("lost", 4)
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        api.call(prefix + "select", GROUP)
        failed = api.wait(key, "failed")
        assert [p["error"] for p in failed["group"]["people"]] == ["occluded", "nobody", "nobody"]


def test_a_search_still_looking_does_not_hold_up_the_start(tmp_path, movie):
    gate = threading.Event()

    class Slow(FakeGroup):
        def do_find(self, folder, run, selection, progress, cancel, who):
            gate.wait(8)
            super().do_find(folder, run, selection, progress, cancel, who)

    fake = Slow()
    with running(tmp_path, fake) as api:
        key, prefix, root = start(api, movie)
        look = threading.Thread(target=api.call, args=(prefix + "find", {"frame": 0}))
        look.start()
        end = time.monotonic() + 8
        while ("find", 0) not in fake.calls and time.monotonic() < end:
            time.sleep(.02)
        try:
            api.call(prefix + "select", GROUP)          # the page stops waiting after twenty seconds and starts
        finally:
            gate.set()
            look.join()
        api.wait(key, "done")

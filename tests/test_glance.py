# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The outlines and joints the page draws while a conversion runs. No network, model or GPU."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from motion import paths, sessions, shapes
from motion.backends import people, sam2_frames, tracking
from motion.backends.glance import Glance, joints, marks, outline
from motion.group import layout
from motion.io import read_json, write_json
from motion.rig import KP70
from test_group_sessions import GROUP, FakeGroup
from test_sessions import PICK, FakeBackend, movie, running  # noqa: F401  (movie is a fixture)
from test_steps import Predictor, Said, small_job


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


def person(height=1920, width=1080, x=400, y=500):
    mask = np.zeros((height, width), np.uint8)
    cv2.ellipse(mask, (x, y), (130, 330), 12, 0, 360, 1, -1)
    return mask.astype(bool)


def film(folder, kind):
    """{frame: [points of each person, or None]}"""
    return {frame: found for k, frame, found in shapes.read(folder) if k == kind}


def test_an_outline_goes_around_the_largest_piece():
    mask = person()
    mask[1500:1540, 900:940] = True                            # something else that was taken for the person
    points = np.asarray(outline(mask))
    assert len(points) == 64 and (0 <= points).all() and (points <= 1).all()
    drawn = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(drawn, [np.rint(points * (1080, 1920) - .5).astype(np.int32)], 1)
    alone = person()
    assert (drawn.astype(bool) & alone).sum() / (drawn.astype(bool) | alone).sum() > .95
    assert outline(np.zeros((1920, 1080), bool)) is None
    assert 1 <= len(outline(np.eye(40, dtype=bool))) <= 64     # a picture smaller than the grid is not thinned out


def test_joints_are_the_body_and_the_feet_in_shares_of_the_picture():
    kp70 = np.stack([np.arange(70), np.arange(70) * 2], axis=1).astype(np.float32)
    points = np.asarray(joints(kp70, 100, 200))
    order = ["nose", "", "", "ear_L", "ear_R", "", "", "", "", "wrist_L", "wrist_R", "", "", "", "", "", "",
             "bigtoe_L", "smalltoe_L", "heel_L", "bigtoe_R", "smalltoe_R", "heel_R"]
    assert points.shape == (len(order), 2)
    for name, point in zip(order, points):
        if name:
            assert np.allclose(point, [(KP70[name] + .5) / 100, (2 * KP70[name] + .5) / 200])


def test_forty_places_of_the_clip_are_kept_for_a_page_that_opens_later(tmp_path):
    n = 100
    write_json(tmp_path / "clip.json", {"width": 1080, "height": 1920})
    seen, counts = Glance(tmp_path, n, "outline"), []
    for i in (*range(50, n), *range(49, -1, -1)):              # from the picked frame to the end, then to the start
        shape = None if i == 0 else outline(person(x=300 + i))
        told = seen(i, [shape])
        json.dumps(told, allow_nan=False)
        assert told["now"]["frame"] == i and told["now"]["people"] == ([None] if i == 0 else told["now"]["people"])
        counts.append(told["film"])
    assert counts == sorted(counts) and counts[-1] == 40 and counts[0] <= 1
    outlines = film(tmp_path, "outline")
    assert sorted(outlines) == shapes.places(n) and outlines.pop(0) == [None]      # nobody was there on the first
    assert all(len(found[0]) == 64 for found in outlines.values())
    # The joints in the picture and the poses are worked out by other programs afterwards. The outlines stay.
    seen = Glance(tmp_path, n, "marks")
    for i in range(n):
        told = seen(i, [marks(np.full((33, 5), 100.), 1080, 1920)])
    assert told["film"] == 40 and len(told["now"]["people"][0]["marks"]) == 23
    seen = Glance(tmp_path, n, "joints")
    pose = np.full((70, 2), 100.)
    for i in range(n):
        told = seen(i, [joints(pose, 1080, 1920)])
    assert told["film"] == 40 and {len(film(tmp_path, kind)) for kind in ("outline", "marks", "joints")} == {40}
    assert sorted(film(tmp_path, "joints")) == shapes.places(n)
    # The outline goes along with a pose, so that the page can light the person. It is on the film already.
    seen.see(3, [joints(pose, 1080, 1920)], outline(person()))
    assert sorted(seen.told()["now"]["people"][0]) == ["joints", "outline"] and seen.told()["film"] == 40
    seen.see(4, [None], outline(person()))
    assert seen.told()["now"] == {"frame": 4, "people": [None]}
    # A program can be ended in the middle of a line.
    with (tmp_path / shapes.FILE).open("a") as f:
        f.write('["joints", 99, [[0.1, 0.')
    assert len(film(tmp_path, "joints")) == 40
    # Following again starts over.
    Glance(tmp_path, n, "outline")
    assert film(tmp_path, "outline") == {} == film(tmp_path, "joints")


def test_the_places_are_spread_over_the_whole_clip():
    assert shapes.places(0) == [] and shapes.places(1) == [0] and shapes.places(7) == list(range(7))
    for n in range(40, 601):
        places = shapes.places(n)
        assert len(set(places)) == 40 and places == sorted(places) and (places[0], places[-1]) == (0, n - 1)
        assert max(np.diff(places)) - min(np.diff(places)) <= 1


def test_one_person_of_several_is_shown_in_the_whole_picture(tmp_path):
    folder = layout.person_dir(tmp_path, 1)
    folder.mkdir(parents=True)
    place = {"origins": [[.5, .25], [.6, .25]], "size": [.2, .5]}
    write_json(folder / "clip.json", {"width": 400, "height": 600, "place": place})
    corner = np.zeros((70, 2)) - .5
    told = Glance(folder, 2, "marks")(1, [marks(np.zeros((33, 5)), 400, 600)])
    assert told["now"]["people"][0]["marks"][0] == [.6, .25] and told["film"] == 1
    told = Glance(folder, 2, "joints")(1, [joints(corner, 400, 600)])
    assert told["now"]["people"][0]["joints"][0] == [.6, .25] and told["film"] == 1
    seen = Glance(folder, 2, "joints")
    seen.see(0, [joints(corner + (200, 300), 400, 600)], np.zeros((1, 2)))
    told = seen.told()["now"]["people"][0]
    assert told["joints"][0] == [.6, .5] and told["outline"] == [[.5, .25]]
    # Their outlines were kept when everyone was followed together, so following one of them again adds none.
    told = Glance(folder, 2, "outline")(0, [outline(person())])
    assert told["now"]["people"][0]["outline"] and "film" not in told and film(folder, "outline") == {}
    assert sorted(film(folder, "joints")) == [0, 1] and list(film(folder, "marks")) == [1]
    Glance(folder, 2, "marks")                                 # this person starts over
    assert film(folder, "marks") == {} == film(folder, "joints")
    # A clip that was cut before this was known cannot be placed. Nothing is better than something in the wrong place.
    write_json(folder / "clip.json", {"width": 400, "height": 600})
    assert Glance(folder, 2, "joints")(0, [joints(corner, 400, 600)]) == {}


class Picked(Predictor):
    def add_new_points_or_box(self, state, **kw):
        pass


@pytest.fixture
def no_model(monkeypatch):
    """The tracking program with a stand-in for SAM 2 that sees one box in every frame."""
    built = []
    monkeypatch.setitem(sys.modules, "sam2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(
        build_sam2_video_predictor=lambda *a, **k: built[-1]))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sam2_frames, "init_state", lambda *a, **k: {})
    for module in (tracking, people):
        monkeypatch.setattr(module, "checked_sources", lambda *a: None)
        monkeypatch.setattr(module, "check_file", lambda name: None)
    torch = SimpleNamespace(float32="fp32", inference_mode=nullcontext, device=str, autocast=lambda *a, **k: nullcontext(),
                            from_numpy=lambda a: a)
    monkeypatch.setitem(sys.modules, "torch", torch)        # these tests run where PyTorch is not installed
    return built, torch


def test_following_shows_the_outline_of_every_frame(tmp_path, monkeypatch, no_model):
    built, torch = no_model
    n = 90
    job, said = small_job(tmp_path, n), Said()
    write_json(job.path("m1/prompt.json"), {"frame": 20, "points": [[20, 20]], "labels": [1], "box": [12, 8, 29, 31]})
    monkeypatch.setattr(tracking, "iter_frames", lambda job: (np.zeros((40, 48, 3), np.uint8) for _ in range(n)))
    built.append(Picked(n))
    request = {"folder": str(tmp_path), "control": str(tmp_path), "selection": PICK}
    assert tracking.run(job, request, said, torch, "fp32", "cuda")["reused"] == 0
    follow = [e for e in said if e["step"] == "follow"]
    assert [e["now"]["frame"] for e in follow] == [*range(20, n), *range(20, -1, -1)]
    x, y = np.asarray(follow[0]["now"]["people"][0]["outline"]).T
    assert [x.min(), x.max(), y.min(), y.max()] == pytest.approx([12.5 / 48, 29.5 / 48, 8.5 / 40, 31.5 / 40], abs=1e-3)
    assert follow[-1]["film"] == 40
    outlines = film(tmp_path, "outline")
    # Going on after a stop reads the masks back, and an older version has kept no shapes.
    said.clear()
    (tmp_path / shapes.FILE).unlink()
    assert tracking.run(job, request, said, torch, "fp32", "cuda")["reused"] == n
    assert said[0]["film"] == 40 and said[0]["reused"] and film(tmp_path, "outline") == outlines


class Both:
    """What SAM 2 returns for two people: `masks[row, 0] > 0`."""

    def __init__(self, masks):
        self.masks = masks

    def __getitem__(self, at):
        return np.where(self.masks[at[0]], 1., -1.).view(Shown)


class Shown(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def test_following_several_people_shows_each_of_them(tmp_path, monkeypatch, no_model):
    built, torch = no_model
    n, (h, w) = 60, (120, 160)

    class Two(Picked):
        def propagate_in_video(self, state, start_frame_idx=0, reverse=False):
            for i in range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n):
                masks = np.zeros((2, h, w), bool)
                masks[0, 20:100, 10 + i:40 + i] = True
                if i < 30:                                     # the second one walks out of the picture
                    masks[1, 30:110, 120:150] = True
                yield i, [1, 2], Both(masks)

    built.append(Two(n))
    write_json(tmp_path / "clip.json", {"width": w, "height": h, "frames": n, "rate": "30", "sha256": "0" * 64})
    write_json(layout.group_dir(tmp_path) / "prompts.json", {"frame": 5, "people": [
        {"points": [[20, 50]], "labels": [1], "box": [10, 20, 40, 100]}, {"points": [[130, 50]], "labels": [1], "box": [120, 30, 150, 110]}]})
    monkeypatch.setattr(people.video, "frames", lambda *a: (np.full((h, w, 3), i, np.uint8) for i in range(n)))
    said = Said()
    people.track({"folder": str(tmp_path), "control": str(tmp_path)}, said, torch, "fp32", "cuda")
    assert {e["step"] for e in said} == {"people_follow"} and said[-1]["film"] == 40
    at = {e["now"]["frame"]: e["now"]["people"] for e in said}
    assert len(at) == n and at[10][0]["outline"] and at[10][1]["outline"] and at[45][1] is None
    outlines = film(tmp_path, "outline")
    assert len(outlines) == 40 and all(first and bool(second) == (i < 30) for i, (first, second) in outlines.items())


# ---- through the server ------------------------------------------------------------------------------------------
LINE = [[.1, .2], [.3, .4], [.2, .5]]


class Showing(FakeBackend):
    def process(self, stage, folder, run, selection, progress, cancel):
        for kind, step in {"track": [("outline", "follow")], "convert": [("marks", "joints"), ("joints", "pose")]}.get(stage, ()):
            shapes.add(folder, kind, 0, [LINE])
            shapes.add(folder, kind, 23, [None])
            progress(9, 24, step=step, now={"frame": 8, "people": [{kind: LINE}]}, film=2)
        super().process(stage, folder, run, selection, progress, cancel)


def test_the_page_gets_the_frame_being_worked_on_and_the_film(tmp_path, movie):
    backend = Showing()
    backend.expected = None
    backend.hold.set()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        clip = {"frames": list(range(24))}
        assert api.call(f"jobs/{key}/film") == clip | {"people": [{"n": 1, "outline": {}, "marks": {}, "joints": {}}]}
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5)
        shown = api.call("jobs/" + key)["progress"]
        assert shown["now"] == {"frame": 8, "people": [{"n": 1, "outline": LINE}]}
        assert shown["film"] == {"followed": 2, "marked": 0, "posed": 0}
        assert api.call(f"jobs/{key}/film") == clip | {"people": [{"n": 1, "outline": {"0": LINE}, "marks": {}, "joints": {}}]}
        root = api.app.sessions.jobs / key
        assert "outline" not in (root / "session.json").read_text(encoding="utf-8")     # only kept in memory
        backend.hold.clear()
        done = api.wait(key, "done")["progress"]
        assert done["now"] is None and done["film"] == {"followed": 2, "marked": 2, "posed": 2} and not api.app.sessions.showing
        film = api.call(f"jobs/{key}/film")
        assert film["people"] == [{"n": 1, "outline": {"0": LINE}, "marks": {"0": LINE}, "joints": {"0": LINE}}]
        assert b"film" not in api.call(f"jobs/{key}/files/log")
        # Another person is another film.
        backend.entered.clear()
        backend.hold.set()
        api.call(f"jobs/{key}/select", PICK | {"point": [.2, .2]})
        assert backend.entered.wait(5)
        assert api.call("jobs/" + key)["progress"]["film"] == {"followed": 2, "marked": 0, "posed": 0}
        assert api.call(f"jobs/{key}/film")["people"][0]["joints"] == {}
        backend.hold.clear()
        api.wait(key, "done")
        api.call(f"jobs/{key}/range", {"start": .1, "end": .5})
        assert not (root / shapes.FILE).exists()
        api.call("jobs/" + "0" * 32 + "/film", status=404)


@pytest.mark.parametrize("now", ["text", {"people": 3}, {"people": [3]}, {"frame": None, "people": [None]}])
def test_a_strange_word_about_the_frame_never_stops_a_conversion(tmp_path, movie, now):
    class Odd(FakeBackend):
        def process(self, stage, folder, run, selection, progress, cancel):
            progress(1, 24, step="follow", now=now, film="all")
            super().process(stage, folder, run, selection, progress, cancel)

    with running(tmp_path, Odd()) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        assert api.wait(key, "done")["progress"]["film"] == {"followed": 0, "marked": 0, "posed": 0}


def test_warnings_about_one_person_are_joined_and_two_people_stay_apart(tmp_path, movie):
    class Crossing(FakeGroup):
        def do_people(self, folder, *rest):
            super().do_people(folder, *rest)
            track = read_json(layout.group_dir(folder) / "track.json")
            track["warnings"] = [{"kind": "cross", "person": p, "start": a, "end": b} for p, a, b in (
                (1, 2, 5), (2, 2, 5), (1, 7, 9), (1, 14, 16))]
            write_json(layout.group_dir(folder) / "track.json", track)

    with running(tmp_path, Crossing()) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", GROUP)
        rows = [w for w in api.wait(key, "done")["group"]["warnings"] if w["kind"] == "cross"]
        assert rows == [{"kind": "cross", "person": p, "start": a, "end": b} for p, a, b in ((1, 2, 9), (1, 14, 16), (2, 2, 5))]


class ShowingGroup(FakeGroup):
    def do_people(self, folder, run, selection, progress, cancel, who):
        shapes.add(folder, "outline", 0, [LINE, None, None])
        shapes.add(folder, "outline", 23, [None, None, LINE])
        progress(24, 24, "people", step="people_follow", now={"frame": 0, "people": [{"outline": LINE}, None, {"outline": LINE}]},
                 film=2)
        super().do_people(folder, run, selection, progress, cancel, who)

    def do_convert(self, folder, run, selection, progress, cancel, who):
        shapes.add(folder, "marks", 0, [LINE])
        progress(1, 24, step="joints", film=1)
        shapes.add(folder, "joints", 0, [LINE])
        progress(1, 24, step="pose", now={"frame": 0, "people": [{"joints": LINE}]}, film=2)
        super().do_convert(folder, run, selection, progress, cancel, who)


def test_the_film_of_several_people_has_each_of_them(tmp_path, movie):
    fake = ShowingGroup()
    seen = []
    with running(tmp_path, fake) as api:
        service = api.app.sessions
        report, showing = service.report_step, service.showing

        def report_step(doc, *args, **kwargs):
            report(doc, *args, **kwargs)
            if doc["id"] in showing:
                seen.append(showing[doc["id"]])

        service.report_step = report_step
        key = api.create(movie)
        api.call(f"jobs/{key}/select", GROUP)
        done = api.wait(key, "done")
        assert done["progress"]["film"] == {"followed": 2, "marked": 3, "posed": 6}
        assert ("people_follow", {"frame": 0, "people": [{"n": 1, "outline": LINE}, {"n": 3, "outline": LINE}]}) in seen
        assert ("pose", {"frame": 0, "people": [{"n": 3, "joints": LINE}]}) in seen
        film = api.call(f"jobs/{key}/film")
        assert [sorted(p["outline"]) for p in film["people"]] == [["0"], [], ["23"]]
        assert [p["n"] for p in film["people"]] == [1, 2, 3] and all(p["joints"] == {"0": LINE} for p in film["people"])
        api.call(f"jobs/{key}/select", PICK | {"frame": 0})
        assert not (service.jobs / key / "people").exists()

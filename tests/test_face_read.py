# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Finding the face in the clip, and the way of its values into the files of a job. The face is made up (`made_up_face.py`)
and so is the face model."""
from types import SimpleNamespace

import numpy as np
import pytest

from made_up_face import ARRAYS, Person
from motion import models, paths
from motion.backends import people, pipeline, worker
from motion.backends.glance import Glance
from motion.io import read_json, read_npz, write_json, write_npz
from motion.m2 import face as reader
from motion.m3 import face, face_fit
from motion.m5 import export, face_csv, mapping
from test_fingers import RIG, Shot, solved_job
from test_steps import Said, small_job

WIDTH, HEIGHT = 320, 240


def pictures(n):
    """Blue tells the column, green the row and red is full, so that a pixel tells where it was."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    image[..., 0], image[..., 1] = np.arange(WIDTH) * 255 / (WIDTH - 1), np.arange(HEIGHT)[:, None] * 255 / (HEIGHT - 1)
    return [image] * n


class Found:
    """A face model that finds the face of `person`, and keeps the pictures it was given. `second`: the frames in which it
    needs the larger square."""

    def __init__(self, monkeypatch, person, pictures=None, second=()):
        self.person, self.given, self.open, self.second = person, [], 0, second
        monkeypatch.setattr(reader, "Finder", lambda: self)
        monkeypatch.setattr(reader, "iter_frames", lambda job: iter(pictures or globals()["pictures"](person.n)))
        self.middle, self.side, _ = reader.head_window(person.kp2d, person.kp3d, person.valid)

    def __enter__(self):
        self.open += 1
        self.frames = iter(np.flatnonzero(self.person.valid))
        return self

    def __exit__(self, *exc):
        self.open -= 1

    def __call__(self, picture):
        self.given.append(picture)
        first, found = len(picture) == reader.CROP, self.person.found
        self.at = i = next(self.frames) if first else self.at
        if not found["read"][i] or first and i in self.second:
            return None
        side = self.side[i] * len(picture) / reader.CROP
        corner = [*(self.middle[i] - side / 2), 0]
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = found["rot"][i] * 1.07, (1, 2, -40)     # the size of the face is in it as well
        return (found["points"][i] - corner) / side, matrix


def shot(n=24, **moves):
    return Person(n, size=(WIDTH, HEIGHT), **moves)


def body_of(job, person):
    write_npz(job.path("m2", "raw-sam3dbody.npz"), kp70_2d=person.kp2d, kp70_c=person.kp3d, valid=person.valid)


# ---- reading ---------------------------------------------------------------------------------------------------------
def test_the_face_is_looked_for_in_a_square_around_the_head(tmp_path, monkeypatch):
    person, job = shot(3), small_job(tmp_path, 3, (WIDTH, HEIGHT))
    body_of(job, person)
    model = Found(monkeypatch, person)
    middle, side, scale = reader.head_window(person.kp2d, person.kp3d, person.valid)
    assert np.allclose(scale, person.K[0, 0] / person.kp3d[:, :5, 2].mean(1)) and np.allclose(side, .34 * scale)
    assert np.allclose(middle, person.kp2d[:, :5].mean(1))
    reader.read(job)
    assert model.open == 0 and len(model.given) == 3
    for picture in model.given:
        assert picture.shape == (256, 256, 3) and picture.dtype == np.uint8 and picture[..., 2].min() == 255
        for u, v in ((8, 8), (128, 128), (247, 20)):
            x, y = middle[0] - side[0] / 2 + np.array([u, v]) * side[0] / 256
            assert abs(picture[v, u, 0] - x * 255 / (WIDTH - 1)) < 2 and abs(picture[v, u, 1] - y * 255 / (HEIGHT - 1)) < 2


def test_what_was_found_goes_back_to_the_clip(tmp_path, monkeypatch):
    person, job = shot(6, yaw=np.linspace(-30, 30, 6)), small_job(tmp_path, 6, (WIDTH, HEIGHT))
    person.valid[1] = False                                   # nobody there
    person.kp3d[1] = person.kp2d[1] = 0
    person.lose(slice(3, 4))                                  # somebody, but no face
    person.lose(slice(1, 2))
    body_of(job, person)
    model, heard = Found(monkeypatch, person), []
    reader.read(job, lambda i, points: heard.append((i, points)))
    raw = read_npz(job.path(reader.RAW))
    assert set(raw) == {"read", "points", "rot", "box"} and len(model.given) == 6      # and a second look at the one without
    assert raw["read"].tolist() == [True, False, True, False, True, True]
    for name in ("points", "rot", "box"):
        assert raw[name].dtype == np.float32 and np.allclose(raw[name], person.found[name], atol=2e-3)
    assert [i for i, _ in heard] == list(range(6)) and [points is not None for _, points in heard] == raw["read"].tolist()
    assert np.allclose(heard[4][1], raw["points"][4], atol=1e-3)


def test_a_face_that_is_missed_is_looked_for_in_a_larger_square(tmp_path, monkeypatch):
    person, job = shot(4, yaw=np.linspace(-30, 30, 4)), small_job(tmp_path, 4, (WIDTH, HEIGHT))
    body_of(job, person)
    model, heard = Found(monkeypatch, person, second=(1, 2)), []
    reader.read(job, lambda i, points: heard.append(points is not None))
    raw = read_npz(job.path(reader.RAW))
    assert [len(picture) for picture in model.given] == [256, 256, 358, 256, 358, 256] and raw["read"].all() and heard == [True] * 4
    for name in ("points", "rot", "box"):
        assert np.allclose(raw[name], person.found[name], atol=2e-3)
    first, wider = (picture.astype(int) for picture in model.given[1:3])                # as fine as the first, with more around
    assert abs(wider[51:307, 51:307] - first)[..., :2].max() <= 2


def test_a_head_that_leaves_the_picture_is_cut_with_black(tmp_path, monkeypatch):
    person, job = shot(2), small_job(tmp_path, 2, (WIDTH, HEIGHT))
    person.kp2d -= (WIDTH / 2, HEIGHT / 2)                    # the middle of the head is the corner of the picture
    body = person.kp3d
    body[..., 0] -= WIDTH / 2 / person.K[0, 0] * body[..., 2]
    body[..., 1] -= HEIGHT / 2 / person.K[0, 0] * body[..., 2]
    body_of(job, person)
    model = Found(monkeypatch, person)
    assert np.linalg.norm(model.middle, axis=1).max() < 15
    reader.read(job)
    x, y = np.round(128 - model.middle[0] * 256 / model.side[0]).astype(int)      # where the picture begins in the square
    assert not model.given[0][: y - 3].any() and not model.given[0][:, : x - 3].any()
    assert model.given[0][y + 3:, x + 3:, 2].min() == 255


def test_the_face_model_reads_one_picture_at_a_time_and_is_closed(tmp_path, monkeypatch):
    path, made = tmp_path / "face_landmarker.task", []
    path.write_bytes(b"model")
    monkeypatch.setattr(reader, "model_path", lambda name: path if name == "face_landmarker.task" else None)
    mediapipe = pytest.importorskip("mediapipe")
    from mediapipe.tasks.python import vision
    # the real one loads the graphics libraries of the system
    monkeypatch.setattr(mediapipe, "Image", lambda image_format, data: SimpleNamespace(format=image_format, data=data))

    class Model:
        def __init__(self, options):
            self.options, self.closed, self.answers = options, False, [None, 1]
            made.append(self)

        def detect(self, image):
            self.pixel = image.format == mediapipe.ImageFormat.SRGB and image.data[0, 0].tolist()
            if self.answers.pop(0) is None:
                return SimpleNamespace(face_landmarks=[], facial_transformation_matrixes=[])
            return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=.1, y=.2, z=-.3)] * 478],
                                   facial_transformation_matrixes=[np.eye(4)])

        def close(self):
            self.closed = True

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", Model)
    with reader.Finder() as finder:
        picture = np.tile(np.uint8([10, 20, 30]), (256, 256, 1))
        assert finder(picture) is None
        points, matrix = finder(picture)
    options = made[0].options
    assert made[0].closed and made[0].pixel == [30, 20, 10] and points.shape == (478, 3) and matrix.shape == (4, 4)
    assert points[0].tolist() == [.1, .2, -.3] and options.num_faces == 1 and options.output_facial_transformation_matrixes
    assert options.running_mode == vision.RunningMode.IMAGE and options.base_options.model_asset_buffer == b"model"


def test_the_lines_of_the_page_are_of_the_character_s_sides():
    assert [len(line) for line in reader.LINES] == [16, 16, 5, 5, 20, 20]
    for line, (upper, lower, inner, outer, _) in zip(reader.LINES, (face_fit.EYE["Left"], face_fit.EYE["Right"])):
        assert {*upper, *lower, inner, outer} <= set(line) and line[0] == outer
    for line, side in zip(reader.LINES[2:], ("Left", "Right")):
        assert {i for part in face_fit.EYEBROW[side][:3] for i in part} == set(line)
    assert {i for gap in face_fit.GAPS for i in gap} <= set(reader.LINES[5])
    x = shot(1).found["points"][0][:, 0]                      # someone who faces the camera has the left eye on the right
    eyes, brows = (([x[list(line)].mean() for line in lines]) for lines in (reader.LINES[:2], reader.LINES[2:4]))
    assert eyes[0] > WIDTH / 2 > eyes[1] and brows[0] > WIDTH / 2 > brows[1]


def test_a_person_of_several_shows_the_face_in_the_whole_picture(tmp_path):
    write_json(tmp_path / "clip.json", {"width": 400, "height": 600, "place": {"origins": [[.5, .25], [.6, .25]], "size": [.2, .5]}})
    glance = Glance(tmp_path, 2, "joints")
    line = np.array([[0, 0], [.5, 1]])
    shown = [[.6, .25], [.7, .75]]
    assert glance.face(1, [line] * 6, np.zeros((1, 2))) == {
        "now": {"frame": 1, "people": [{"face": [shown] * 6, "outline": [[.6, .25]]}]}}
    assert glance.face(0, None) == {"now": {"frame": 0, "people": [{"face": None}]}}
    folder = tmp_path / "people" / "p1"
    folder.mkdir(parents=True)
    write_json(folder / "clip.json", {"width": 400, "height": 600})              # cut before its place was kept
    assert Glance(folder, 2, "joints").face(1, [line] * 6) == {}


# ---- the first step --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model,arrays,missing", [("ready", "ready", False), ("missing", "ready", True), ("ready", "damaged", True)])
@pytest.mark.parametrize("on", [False, True])
def test_a_job_with_fingers_asks_for_the_face_first(tmp_path, monkeypatch, on, model, arrays, missing):
    looked = []
    monkeypatch.setattr(models, "face_state", lambda: arrays)
    monkeypatch.setattr(worker, "check_file", lambda name: looked.append(name) or model == "ready" or stop())

    def stop():
        raise models.PreparationError("damaged")

    class Asked(Exception):
        pass

    def ask(*a, **k):
        raise Asked

    pick = {"frame": 0} | ({"fingers": True} if on else {})
    job = small_job(tmp_path, 2)
    clip = read_json(tmp_path / "clip.json")
    images = [np.zeros((clip["height"], clip["width"], 3), np.uint8)] * 2
    for module in (pipeline, people):
        monkeypatch.setattr(module, "check_file", lambda name: None)
        monkeypatch.setattr(module, "detect_cuts_info", lambda images: list(images) and [])
        monkeypatch.setattr(module.person_prompt, "find_person", ask)
    monkeypatch.setattr(pipeline, "iter_frames", lambda job: iter(images))
    monkeypatch.setattr(people.video, "frames", lambda *a: iter(images))
    monkeypatch.setattr(people.kp2d, "MediaPipeRunner", ask)
    for run in (lambda: pipeline.prompt(job, {"folder": str(tmp_path), "selection": pick | {"point": [.5, .5], "exclude": []}}, Said()),
                lambda: people.prompts({"folder": str(tmp_path), "selection": pick | {"points": [[.2, .5], [.8, .5]]}}, Said())):
        looked.clear()
        with pytest.raises(models.PreparationError if on and missing else Asked):
            run()
        assert looked == (["mediapipe/face_landmarker.task"] if on else [])


# ---- the last step ---------------------------------------------------------------------------------------------------
class Finish:
    """A job whose body and hands are read, and everything after them but Blender and the solver of the body."""

    def __init__(self, tmp_path, monkeypatch, person):
        self.root, self.person, self.said, self.baked = tmp_path, person, Said(), []
        body = Shot(person.n)
        body.raw["kp70_2d"], body.raw["kp70_c"] = person.kp2d, person.kp3d
        self.job = job = solved_job(tmp_path, body)
        write_json(job.path("m1/track.json"), {"lost": []})
        for name in ("terms.txt", "draft.json", "motion.fbx"):
            job.path("m2", name).write_bytes(b"{}")
        clip = read_json(job.path("clip.json"))
        write_json(job.path("m5", "verify.json"), {"items": [{
            "ok": True, "frames": person.n, "key_count": person.n, "fps": clip["fps"], "max_head_err_m": 0.}] * 2})
        write_json(tmp_path / "mhr_face.json", {"schema": "mhr-face/1"} | {k: v.tolist() for k, v in ARRAYS.items()})

        def bake(job, name):
            self.said.append({"done": 0, "total": 0, "step": "baked"})
            self.baked.append(export.load_face(job.path("m3"), person.n))
            return {"files": {"verify": job.path("m5/verify.json"), "root": job.path("m2/motion.fbx"),
                              "inplace": job.path("m2/motion.fbx")}}

        monkeypatch.setattr(face, "face_file", lambda: tmp_path / "mhr_face.json")
        monkeypatch.setattr(mapping, "load_rig", lambda: RIG)
        monkeypatch.setattr(pipeline, "draft", lambda job: {})
        monkeypatch.setattr(pipeline, "solve", lambda job: SimpleNamespace(meta={"issues": []}))
        monkeypatch.setattr(pipeline.export, "bake", bake)
        monkeypatch.setattr(pipeline.export, "checked_sidecars", lambda *a: [])
        self.model = Found(monkeypatch, person)

    def run(self, on):
        self.said.clear(), self.baked.clear(), self.model.given.clear()
        info = pipeline.finish(self.job, {"folder": str(self.root), "run": "r", "selection": {"preview": False} | (
            {"fingers": True} if on else {})}, self.said)
        return info, read_json(self.root / "verified.json")

    def left(self):
        found = [*(self.job.path(name) for name in (*face.FILES, reader.RAW)), self.root / "face.csv"]
        return [path.name for path in found if path.exists()]


def test_the_face_goes_into_the_files_only_with_fingers(tmp_path, monkeypatch):
    person = shot(jaw=np.linspace(0, 1, 24))
    person.lose(slice(18, 24))
    made = Finish(tmp_path, monkeypatch, person)
    before = made.run(False)
    assert made.left() == [] and made.baked == [None] and not made.model.given and made.said.order() == ["smooth", "export", "baked"]
    assert "face" not in before[1] and set(before[1]["files"]) == {"motion", "inplace", "contacts"} and "face_read" not in before[0]
    for _ in range(2):
        info, report = made.run(True)
        assert made.left() == ["face.json", "face.npz", "raw-face.npz", "face.csv"]
        assert made.said.order() == ["smooth", "face", "export", "baked"]
        assert report["face"] == round(16 / 24, 3) and info["face_read"] == 16 and len(report["fingers"]) == 2
        data, values = (tmp_path / "face.csv").read_bytes(), export.load_face(made.job.path("m3"), 24)["value"]
        assert data == face_csv.text(values, 30, 1).encode() and b"\r" not in data and data.count(b"\n") >= 25
        assert report["files"]["face"] == models.digest(tmp_path / "face.csv") and set(report["files"]) == {
            "motion", "inplace", "contacts", "face"}
        assert np.array_equal(made.baked[0]["value"], values) and values[:, face.AT["jawOpen"]].max() > .3
        assert "m3/face.npz" in report["preview_inputs"]
        after = made.run(False)
        assert made.left() == [] and after[1] == before[1] and set(after[0]) == set(before[0])


def test_no_face_at_all_leaves_a_share_of_zero(tmp_path, monkeypatch):
    person = shot(jaw=1.)
    made = Finish(tmp_path, monkeypatch, person)
    made.run(True)
    assert "face.csv" in made.left()
    person.lose(slice(0, 24))
    info, report = made.run(True)
    assert made.left() == ["raw-face.npz"] and made.baked == [None]            # the old values are gone
    assert report["face"] == 0 and info["face_read"] == 0 and "face" not in report["files"]


def test_the_page_follows_the_face(tmp_path, monkeypatch):
    person = shot()
    person.lose(slice(5, 6))
    made = Finish(tmp_path, monkeypatch, person)
    made.run(True)
    counts = made.said.counts("face")
    assert counts == sorted(counts) and counts[0] == (0, 48) and counts[-1] == (48, 48) and len({*counts}) > 30
    shown = [event["now"] for event in made.said if event.get("step") == "face" and "now" in event]
    assert [now["frame"] for now in shown] == list(range(24))                  # one half reads, the other half solves
    assert [event["count"][0] for event in made.said if "now" in event] == list(range(1, 25))
    for i, now in enumerate(shown):
        (someone,), points = now["people"], person.found["points"][i]
        assert set(someone) == {"face", "outline"} and len(someone["outline"]) > 3
        if i == 5:
            assert someone["face"] is None
            continue
        for line, drawn in zip(reader.LINES, someone["face"], strict=True):
            assert np.allclose(drawn, points[list(line), :2] / (WIDTH, HEIGHT), atol=1e-4)


def test_the_whole_way_from_the_picture_to_the_file(tmp_path, monkeypatch):
    """What `m2/face.py` wrote is what `m3/face.py` solves: the same values as from the points themselves."""
    person = shot(closeL=1. * (np.arange(24) > 11))
    made = Finish(tmp_path, monkeypatch, person)
    made.run(True)
    lids = export.load_face(made.job.path("m3"), 24)["value"][:, [face.AT["eyeBlinkLeft"], face.AT["eyeBlinkRight"]]]
    assert lids[16:, 0].min() > .8 and lids[:8, 0].max() < .1 and lids[:, 1].max() < .1


def test_the_paths_of_the_face():
    assert paths.face_file() == paths.model_root() / "mhr_face.json" and paths.face_file().parent == paths.rig_file().parent

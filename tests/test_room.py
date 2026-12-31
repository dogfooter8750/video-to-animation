# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The sunlit studio behind the people in the previews: where it goes, its files, and what happens without them."""
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from motion import paths

HOME = paths.ROOT / "assets" / "room"
AHEAD = np.array([[0.0, 1.0, -0.1]])


@pytest.fixture
def room():
    """The script itself, without Blender and without a trace in `sys.modules`."""
    module, file = ModuleType("room"), paths.ROOT / "blender" / "room.py"
    module.__file__ = str(file)
    exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), module.__dict__)
    return module


def fits(room, points, looks):
    """Places the room, checks that everyone has space in it and returns the turn, the scale and where the people are in it."""
    turn, scale, shift = room.place(points, looks)
    assert np.isfinite([turn, scale, *shift]).all() and scale >= 1
    axes = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    inside = (np.asarray(points, float).reshape(-1, 2) - shift) @ axes
    size = {k: v * scale for k, v in room.SIZE.items()}
    assert (size["width"] / 2 - np.abs(inside[:, 0])).min() > 1.5
    assert (size["back"] - inside[:, 1]).min() > 1.6 and (inside[:, 1] - size["front"]).min() > 1.5
    assert (size["back"] - size["curve"] - inside[:, 1]).min() > 0                       # on the flat part of the floor
    return turn, scale, inside


def around(degrees, pitch=0.0):
    a, b = np.radians(np.atleast_1d(degrees).astype(float)), np.radians(pitch)
    return np.stack([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.full(a.shape, np.sin(b))], axis=1)


def test_someone_who_stands_still(room):
    for points in ([[0, 0]], [[3.0, -7.0]], np.full((90, 2), 2.5)):
        turn, scale, inside = fits(room, points, AHEAD)
        assert turn == 0 and scale == 1 and np.allclose(inside, 0)


@pytest.mark.parametrize("way", [(1, 0), (0, 1), (0.6, -0.8)])
def test_a_run_of_8_metres_makes_the_room_larger(room, way):
    points = np.linspace(0, 8, 120)[:, None] * way + (1, 2)
    assert 1 < fits(room, points, AHEAD)[1] <= room.USUAL
    # It grows with the run and is not cut off at the usual size.
    sizes = [fits(room, points * k, AHEAD)[1] for k in (1, 2, 4, 8)]
    assert sizes == sorted(sizes) and sizes[-1] > room.USUAL
    # Every step of the way is only as large as it has to be.
    assert np.abs(np.diff([fits(room, points[:n], AHEAD)[1] for n in range(1, 121)])).max() < 0.03


def test_five_people(room):
    rng = np.random.default_rng(3)
    spots = np.array([[-2, 2], [-1, 3.2], [0, 2.2], [1.1, 3], [2.1, 2.4]])
    points = (spots[:, None] + rng.normal(0, 0.15, (5, 60, 2))).reshape(-1, 2)
    assert fits(room, points, AHEAD)[1] < 1.2


@pytest.mark.parametrize("degrees", [0, 45, 90, 179, -120])
def test_the_wall_is_where_the_camera_looks(room, degrees):
    points = np.random.default_rng(1).normal(0, 0.5, (50, 2)) + (4, -2)
    turn, _, _ = fits(room, points, around(degrees, -12))
    assert np.allclose(np.exp(1j * turn), np.exp(1j * np.radians(degrees)))


def test_a_camera_from_behind(room):
    turn, _, _ = fits(room, [[0, 0], [1, 0.5]], [[0, -1, 0]])
    assert np.isclose(abs(turn), np.pi)


def test_a_camera_that_turns_60_degrees(room):
    turn, _, _ = fits(room, [[0, 0]], around(np.linspace(20, 80, 90)))
    assert np.isclose(np.degrees(turn), 50)


def test_a_camera_from_above_or_below(room):
    rng = np.random.default_rng(5)
    for pitch in (-90, 90):                                                              # only the noise says where it looks
        turns = {fits(room, [[0, 0]], around(0, pitch) + rng.normal(0, 1e-4, (40, 3)))[0] for _ in range(20)}
        assert turns == {0.0}
    turn, _, _ = fits(room, [[0, 0]], around(np.full(40, 70), -80) + rng.normal(0, 1e-3, (40, 3)))
    assert abs(np.degrees(turn) - 70) < 2                                                # that much of a direction is enough


def test_a_camera_that_goes_all_the_way_around(room):
    rng = np.random.default_rng(6)
    for _ in range(20):
        looks = around(30 + np.linspace(0, 360, 200, endpoint=False), -10) + rng.normal(0, 1e-3, (200, 3))
        assert abs(np.degrees(fits(room, [[0, 0]], looks)[0]) - 30) < 1                  # where it looked first


def test_places_and_looks_that_say_nothing(room):
    for looks in (np.zeros((0, 3)), np.zeros((4, 3)), np.full((4, 3), np.nan)):
        assert fits(room, [[1, 1]], looks)[0] == 0
    turn, scale, shift = room.place(np.zeros((0, 2)), AHEAD)
    assert (turn, scale) == (0, 1) and np.allclose(shift, 0)
    assert np.isfinite(room.place([[0, 0], [np.nan, 1]], AHEAD)[2]).all()


def test_the_faces_look_into_the_room(room):
    face = {"corner": (-4, -5, 0), "right": (8, 0, 0), "up": (0, 7.4, 4.6), "curve": 1.0}
    for scale in (1, 2):
        verts, normals, uv, quads = room.sheet(face, scale)
        assert len(verts) == len(normals) == len(uv) and uv.min() == 0 and uv.max() == 1
        assert np.allclose(verts.min(0), np.array((-4, -5, 0)) * scale) and np.allclose(verts.max(0), np.array((4, 2.4, 4.6)) * scale)
        for quad in quads:
            a, b, c, _ = verts[list(quad)]
            assert np.cross(b - a, c - a) @ normals[quad[0]] > 0
            assert (np.array((0, -1, 2)) * scale - a) @ normals[quad[0]] > 0


def test_without_its_files_the_preview_is_as_before(room, tmp_path, monkeypatch):
    monkeypatch.setattr(room, "FOLDER", tmp_path)
    assert room.load() is None
    objects = {"Floor": "floor", "Grid": "grid"}
    bpy = SimpleNamespace(context=SimpleNamespace(scene=SimpleNamespace(objects=objects)))
    studio, plain = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "studio", studio)
    suns, shown = room.furnish(plain, [[0, 0]], AHEAD)
    plain.assert_called_once_with()
    studio.setup.assert_called_once_with(1)                                              # the light still comes from the right
    studio.spare.assert_called_once_with(suns, "floor", "grid")
    assert suns is studio.setup.return_value and shown is None

    (tmp_path / "room.json").write_text('{"schema": "room/1"}', encoding="utf-8", newline="\n")
    monkeypatch.setattr(room, "build", lambda spec, points, looks, suns: spec)
    assert room.furnish(plain, [[0, 0]], AHEAD)[1] == {"schema": "room/1"}
    studio.setup.assert_called_with(-1)
    assert plain.call_count == studio.spare.call_count == 1
    (tmp_path / "room.json").write_text('{"schema": "room/2"}', encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="unknown room"):
        room.load()


def segments(data):
    """The kinds of the parts of a JPEG in front of the picture, with their contents."""
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    at = 2
    while data[at + 1] != 0xDA:
        size = int.from_bytes(data[at + 2:at + 4], "big")
        yield data[at + 1], data[at + 4:at + 2 + size]
        at += 2 + size


@pytest.mark.skipif(not (HOME / "room.json").is_file(), reason="tools/make_room.py has not been run")
def test_the_files_of_the_room(room):
    text = (HOME / "room.json").read_bytes()
    spec = json.loads(text)
    assert b"\r" not in text and room.load() == spec
    assert set(spec) == {"schema", "size", "base", "sun", "window", "faces", "outside", "backdrop"}
    assert spec["size"] == room.SIZE
    assert set(spec["sun"]) == {"way", "strength", "rgb", "width"} and np.isclose(np.linalg.norm(spec["sun"]["way"]), 1, atol=1e-4)
    assert spec["sun"]["way"][0] > 0 > spec["sun"]["way"][2]                             # from the left and from above
    assert set(spec["window"]) == {"y", "z", "bars", "leaves", "leaves_out"} and spec["window"]["bars"] and spec["window"]["leaves"]
    assert set(spec["faces"]) == {"sweep", "left", "right", "front", "ceiling"}
    for rgb in (spec["base"], spec["outside"], spec["backdrop"]):
        assert len(rgb) == 3 and 0 < min(rgb) and max(rgb) < 1
    pictures = {face["image"] for face in spec["faces"].values()}
    assert {p.name for p in HOME.iterdir()} == {"room.json", "REUSE.toml", *pictures}
    assert sum((HOME / name).stat().st_size for name in pictures) < 2_500_000
    for name, face in spec["faces"].items():
        assert set(face) == {"image", "corner", "right", "up", "gain"} | ({"curve"} if name == "sweep" else set())
        assert 0 < face["gain"] < 4
        parts = dict(segments((HOME / face["image"]).read_bytes()))
        assert not [kind for kind in parts if 0xE1 <= kind <= 0xEF]                      # no EXIF, no profile
        assert parts[0xFE].startswith(b"SPDX-" + b"License-Identifier: AGPL") and b"Blender" not in parts[0xFE]
        high, wide = (int.from_bytes(next(v for k, v in parts.items() if k in (0xC0, 0xC2))[k:k + 2], "big") for k in (1, 3))
        assert wide == 2048 if name == "sweep" else max(wide, high) < 1024

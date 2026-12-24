# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A video of 30 fps that was stored as 60. Every second frame of it costs its time and shows nothing new."""
import random
import subprocess
import threading

import numpy as np
import pytest

from motion import paths, sessions, transfer, web_media
from motion.models import atomic_json
from motion.tool_paths import find_media_tool
from test_sessions import PICK, FakeBackend, running


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


def ffmpeg(*args):
    return subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", *map(str, args)], env=paths.child_env(),
                          check=True, timeout=20, stdout=subprocess.PIPE).stdout


def small(*source):
    """Every frame of a video as a row of 48 x 48 grey values."""
    data = ffmpeg(*source, "-vf", "scale=48:48:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    return np.frombuffer(data, np.uint8).reshape(-1, 48 * 48).astype(np.int16)


def pictures(steps):
    """Pictures that differ from the one before by so many steps of grey."""
    rng, level = random.Random(1), [128] * 400
    rows = [bytes(level)]
    for step in steps:
        level = [v + step if v < 128 else v - step if v > 128 else v + rng.choice((-1, 1)) * step for v in level]
        rows.append(bytes(level))
    return rows


@pytest.mark.parametrize("steps,wanted", [
    ([0, 9] * 30, True), ([9, 0] * 30, True),                  # either of the two can come first
    ([0, 9] * 15 + [9, 0] * 15, True),                         # it changes with a cut
    ([0, 9] * 14 + [4, 9] + [0, 9] * 15, True),                # one key frame that looks new
    ([0, 9] * 12 + [0, 0] * 18, True),                         # then the person stands still
    ([0, 9, 0, 0, 9] * 12, True), ([0, 0, 9] * 20, True),      # 24 and 20 fps stored as 60
    ([9] * 60, False), ([3, 9] * 30, False), ([0] * 60, False),
    ([0, 9] * 25 + [9, 9] * 5, False),                         # some of it is really 60 fps
    ([0, 9] * 9 + [0, 0] * 21, False), ([0, 9] * 9, False), ([], False)])
def test_only_a_clear_case_counts(steps, wanted):
    assert web_media.repeats(pictures(steps)) is wanted


@pytest.fixture(scope="module")
def movies(tmp_path_factory):
    """Three seconds: new frames only, and every picture twice. MKV rounds the time of a frame to a thousandth."""
    folder = tmp_path_factory.mktemp("rates")
    for name, chain in (("new.mp4", "testsrc2=s=192x108:r=60:d=3"), ("twice.mp4", "testsrc2=s=192x108:r=30:d=3,fps=60"),
                        ("drawn.mp4", "testsrc2=s=192x108:r=12:d=3,fps=24")):
        ffmpeg("-f", "lavfi", "-i", chain, "-c:v", "libx264", "-crf", 20, folder / name)
    ffmpeg("-i", folder / "twice.mp4", "-c", "copy", folder / "twice.mkv")
    return folder


@pytest.mark.parametrize("name,span,frames,fps", [
    ("new.mp4", (0, 1), 60, 60), ("twice.mp4", (0, 1), 30, 30), ("twice.mp4", (1 / 60, 1.5), 45, 30),
    ("twice.mkv", (0, 2.5), 75, 30), ("twice.mkv", (1 / 60, 2.5), 75, 30),
    ("twice.mp4", (0, .2), 12, 60),                            # too short to be sure
    ("drawn.mp4", (0, 3), 72, 24)])                            # 12 fps would be too few
def test_a_clip_of_repeated_frames_has_half_the_rate(tmp_path, movies, name, span, frames, fps):
    (tmp_path / "source.bin").write_bytes((movies / name).read_bytes())
    atomic_json(tmp_path / "upload.json",
                web_media.inspect_video(tmp_path / "source.bin", transfer.Limits(), threading.Event()))
    clip = web_media.prepare(tmp_path, {"start": span[0], "end": span[1]}, transfer.Limits(), threading.Event())
    halved = fps == 30
    assert (clip["frames"], clip["fps"], clip.get("halved", False)) == (frames, pytest.approx(fps, abs=.01), halved)
    assert clip["seconds"] == pytest.approx(span[1] - span[0], abs=.02)
    assert sorted(p.name for p in tmp_path.glob("*.*")) == ["clip.json", "clip.mp4", "source.bin", "upload.json"]
    if halved:                                                 # every picture of the 30 fps it was made from, once
        cut, drawn = small("-i", tmp_path / "clip.mp4"), small("-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=3")
        assert [int(np.abs(drawn - row).mean(axis=1).argmin()) for row in cut] == list(range(frames))


def test_the_answer_says_so_and_a_test_of_two_seconds_keeps_the_rate(tmp_path, movies, monkeypatch):
    asked, prepare = [], web_media.prepare

    def watched(root, span, limits, cancel, **keep):
        asked.append(keep)
        return prepare(root, span, limits, cancel, **keep)

    monkeypatch.setattr(sessions, "prepare", watched)
    pick = PICK | {"frame": 50}
    with running(tmp_path, FakeBackend(expected=pick | {"frame": 30})) as api:
        upload = api.call("uploads", (movies / "twice.mp4").read_bytes(), 201)["upload"]
        key = api.call("jobs", {"upload": upload, "start": 0, "end": 3}, 202)["id"]
        ready = api.wait(key, "needs_user")
        assert ready["halved"] is True and (ready["frames"], ready["fps"], ready["source_fps"]) == (90, 30, 60)
        api.call(f"jobs/{key}/select", pick | {"trial": True})
        done = api.wait(key, "done")
        assert asked == [{}, {"halve": True}] and done["halved"] is True
        assert (done["frames"], done["fps"], done["range"]) == (60, 30, {"start": pytest.approx(20 / 30), "end": pytest.approx(80 / 30)})
        api.call(f"jobs/{key}/range", {"start": 0, "end": .2})
        assert api.wait(key, "needs_user")["halved"] is False

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What the page shows of the whole video, to choose a range on: pictures along the time line and a small video."""
import http.client
import math
import subprocess
import threading
import time

import cv2
import numpy as np
import pytest

from motion import paths, scenes, sessions, transfer, web_media
from motion.tool_paths import find_media_tool
from test_sessions import after_sound, brighter, movie, running  # noqa: F401  (movie and brighter are fixtures)

LIMITS = transfer.Limits()


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


def ffmpeg(*args):
    return subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", *map(str, args)], env=paths.child_env(),
                          check=True, timeout=20, stdout=subprocess.PIPE).stdout


def fetch(api, key, name):
    conn = http.client.HTTPConnection(api.app.address, timeout=30)
    try:
        conn.request("GET", f"/api/jobs/{key}/files/{name}", headers={"Origin": "http://" + api.app.address})
        response = conn.getresponse()
        return response.status, response.headers.get_content_type(), response.read()
    finally:
        conn.close()


def brightness(data, shape):
    """The mean of every picture in a strip."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    rows, (columns, height, width) = math.ceil(shape["count"] / shape["columns"]), (shape[k] for k in ("columns", "height", "width"))
    assert image.shape == (rows * height, columns * width)
    return image.reshape(rows, height, columns, width).mean(axis=(1, 3)).ravel()[:shape["count"]]


@pytest.mark.parametrize("seconds,size,shape", [
    (2.3, (1080, 1920), (40, 90, 160)), (60, (1920, 1080), (40, 160, 90)), (61, (1280, 720), (41, 160, 90)),
    (292, (720, 720), (195, 160, 160)), (300, (4096, 2), (200, 160, 2))])
def test_a_long_video_has_more_pictures(seconds, size, shape):
    found = web_media.strip_shape({"seconds": seconds, "width": size[0], "height": size[1]})
    assert found == {"count": shape[0], "columns": 20, "width": shape[1], "height": shape[2]}


def test_one_key_frame_is_enough_and_the_last_row_ends_in_black(tmp_path, brighter):
    meta = {"seconds": 61.5, "rate": "30", "width": 192, "height": 108}       # as if the last frame stood still for a minute
    web_media.strip(brighter, tmp_path / "strip.jpg", meta, LIMITS, threading.Event())
    full = {"count": 60, "columns": 20, "width": 160, "height": 90}
    found = brightness((tmp_path / "strip.jpg").read_bytes(), full)
    assert web_media.strip_shape(meta) == full | {"count": 41}
    assert found[:41] == pytest.approx([20] * 41, abs=1) and max(found[41:]) < 1


@pytest.mark.parametrize("delay,short", [(0, 60), (1.1, 60), (1.1, 0)])
def test_the_pictures_and_the_small_video_are_on_the_clock_of_the_file(tmp_path, brighter, monkeypatch, delay, short):
    """A picture that starts late stands still until then, as in the clip and in a player."""
    path = after_sound(brighter, tmp_path / "late.mp4", delay) if delay else brighter
    monkeypatch.setattr(scenes, "SHORT", short)

    def frame(seconds):
        return min(59, max(0, (seconds - delay) * 30))

    with running(tmp_path) as api:
        key = api.create(path.read_bytes())
        job = api.call("jobs/" + key)
        shape, seconds = job["strip"], job["seconds"]
        assert shape == {"count": 40, "columns": 20, "width": 160, "height": 90}
        root = api.app.sessions.jobs / key
        assert (root / "strip.jpg").is_file()                                 # there when the page opens
        assert job["overview"] is (root / "overview.mp4").is_file() is bool(short)
        status, mime, strip = fetch(api, key, "strip")                        # no rights yet: it is their own video
        assert (status, mime) == (200, "image/jpeg")
        for k, value in enumerate(brightness(strip, shape)):
            assert (value - 20) / 3 == pytest.approx(frame((k + .5) * seconds / 40), abs=2), k
        status, mime, small = fetch(api, key, "overview")
        assert (status, mime) == (200, "video/mp4") and api.call("jobs/" + key)["overview"] is True
        api.wait(key, "needs_user")
        api.call(f"jobs/{key}/range", {"start": .5, "end": 1.5})
        assert api.call("jobs/" + key)["overview"] is True and fetch(api, key, "overview")[2] == small
    path = tmp_path / "small.mp4"
    path.write_bytes(small)
    meta = web_media.probe(path, time.monotonic() + 20, threading.Event(), LIMITS, count=True)
    assert (meta["width"], meta["height"], meta["rate"]) == (192, 108, "30")
    assert meta["seconds"] == pytest.approx(seconds, abs=.07) and meta["frames"] == pytest.approx(seconds * 30, abs=2)
    for n, value in enumerate(ffmpeg("-i", path, "-vf", "scale=1:1:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-")):
        assert (value - 20) / 3 == pytest.approx(frame(n / 30), abs=2), n
    streams = subprocess.run([find_media_tool("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type:packet=flags",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True, timeout=20).stdout.split()
    assert streams.count("video") == 1 and "audio" not in streams
    keys = [i for i, flags in enumerate(line for line in streams if line != "video") if flags.startswith("K")]
    assert max(np.diff(keys)) <= 6                                            # the picture follows a handle that is dragged


@pytest.mark.parametrize("size,rate,wanted", [("1280x720", 60, (640, 360, "30")), ("406x720", 25, (360, 638, "25"))])
def test_the_small_video_is_360_pixels_on_the_short_side_and_at_most_30_fps(tmp_path, size, rate, wanted):
    source, path = tmp_path / "source.mp4", tmp_path / "overview.mp4"
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d=0.4", "-c:v", "libx264", "-preset", "ultrafast", source)
    meta = web_media.probe(source, time.monotonic() + 20, threading.Event(), LIMITS)
    web_media.overview(source, path, meta, LIMITS, threading.Event())
    found = web_media.probe(path, time.monotonic() + 20, threading.Event(), LIMITS)
    assert (found["width"], found["height"], found["rate"]) == wanted and not path.with_suffix(".part").exists()


@pytest.mark.parametrize("scan", [None, "timeout"])
def test_a_scan_that_cannot_finish_still_leaves_pictures(tmp_path, brighter, monkeypatch, scan):
    """Going through five minutes can take longer than the scan may. Key frames alone take a second."""
    def late(*args):
        raise transfer.Problem("timeout", 408)

    monkeypatch.setattr(sessions, "scan", scan and late)
    path = tmp_path / "keys.mp4"
    ffmpeg("-i", brighter, "-c:v", "libx264", "-g", 15, "-sc_threshold", 0, path)
    with running(tmp_path) as api:
        key = api.create(path.read_bytes())
        job, strip = api.call("jobs/" + key), api.app.sessions.jobs / key / "strip.jpg"
        assert job["scenes"] == [] and strip.is_file()
        for k, value in enumerate(brightness(strip.read_bytes(), job["strip"])):
            assert (value - 20) / 3 == pytest.approx((k + .5) * .05 // .5 * 15, abs=2), k       # up to the end
        # A job from before this was made has a video and no pictures.
        old = strip.read_bytes()
        strip.unlink()
        assert fetch(api, key, "strip")[2] == old and strip.is_file()


def test_two_pages_get_the_same_small_video(tmp_path, movie, monkeypatch):
    made, going = [], threading.Event()
    make = web_media.overview

    def slow(*args):
        made.append(args)
        assert going.wait(8)
        make(*args)

    monkeypatch.setattr(sessions, "overview", slow)
    monkeypatch.setattr(scenes, "SHORT", 0)
    with running(tmp_path) as api:
        key, answers = api.create(movie), []
        pages = [threading.Thread(target=lambda: answers.append(fetch(api, key, "overview"))) for _ in range(2)]
        for page in pages:
            page.start()
        time.sleep(.2)
        going.set()
        for page in pages:
            page.join(10)
    assert len(made) == 1 and answers[0] == answers[1] and answers[0][0] == 200


@pytest.mark.parametrize("how", ["delete", "stop"])
def test_a_job_can_go_while_its_small_video_is_made(tmp_path, movie, monkeypatch, how):
    started = threading.Event()

    def slow(source, path, meta, limits, cancel):
        with source.open("rb"):                                               # Windows deletes no file that is open
            started.set()
            assert cancel.wait(8)
            time.sleep(.2)
        raise transfer.Problem("cancelled", 409)

    monkeypatch.setattr(sessions, "overview", slow)
    monkeypatch.setattr(scenes, "SHORT", 0)
    with running(tmp_path) as api:
        key, answers = api.create(movie), []
        api.wait(key, "needs_user")
        pages = [threading.Thread(target=lambda: answers.append(fetch(api, key, "overview")[0])) for _ in range(2)]
        for page in pages:
            page.start()
        assert started.wait(5)
        time.sleep(.1)
        if how == "delete":
            assert api.call(f"jobs/{key}/delete", {"confirm": True}) == {"deleted": True}
            assert not (api.app.sessions.jobs / key).exists()
        else:
            api.app.sessions.halt()
        for page in pages:
            page.join(5)
        assert sorted(answers) == [404, 409] and not api.app.sessions.surveying

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Bounded local scan for suggested ranges. The user can still edit the times."""
from fractions import Fraction
import math
from pathlib import Path
import mmap
import tempfile
import time

import cv2
import numpy as np

from .transfer import Problem, left
from .web_media import OVERVIEW, STRIP, media, overview_args, source_args, strip_args

# Seconds. The scan has the same time for a video of any length, and more work in it would cost a longer one its scenes.
# The small video of that is made when the page asks for it.
SHORT = 60


def scene_changes(images):
    """One-frame changes that persist on both sides of a quiet neighbourhood.

    Compare a broad change against the upper quartile, not the median. A
    30 Hz shot stored at 60 Hz can have a zero median even during a kick.
    """
    diffs, area, persist, contrast = [], [], [], []
    previous = older = None
    for frame in images:
        contrast.append(cv2.meanStdDev(frame)[1][0, 0])
        if previous is not None:
            delta = cv2.absdiff(previous, frame)
            diffs.append(float(delta.mean()) / 255)
            area.append(float((delta > 35).mean()))
            if older is not None:
                persist.append(float(cv2.absdiff(older, frame).mean()) / 255)
        older, previous = previous, frame
    d = np.asarray(diffs)
    cuts = []
    for k in np.flatnonzero((d >= .026) & (np.asarray(area) >= .045)):
        if k < 2 or k+2 >= len(d):
            continue
        # A title fading through a blank frame is not another action shot.
        if d[k] < .12 and min(contrast[k], contrast[k+1]) < 3:
            continue
        local = np.r_[d[max(0, k-8):k], d[k+1:k+9]]
        if (d[k] >= 3.5 * np.percentile(local, 75)
                and min(persist[k-1], persist[k]) > .6 * d[k]):
            cuts.append(int(k) + 1)
    return d, cuts


def first_person(frames, bounds, fps, deadline, cancel):
    """Skip leading shots only on positive evidence of a later person."""
    from .m2.kp2d import MediaPipeRunner
    from .jobs import JobError
    try:
        with MediaPipeRunner(with_hands=False, num_poses=1, min_pose_conf=.38) as detector:
            def visible(i):
                if cancel.is_set():
                    raise Problem("cancelled", 409)
                left(deadline)
                image = cv2.resize(frames[i], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                return detector.pose(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)) is not None

            stride = max(1, round(.35 * fps))
            for start, stop in list(zip(bounds, bounds[1:]))[:8]:
                if visible(start) or visible(min(stop-1, start+stride)):
                    return start
                # A fade or a person entering an empty shot need not produce
                # a cut. Require two detections before trimming inside a shot.
                if start == 0:
                    for i in range(2*stride, min(stop-stride, round(5*fps)), stride):
                        if visible(i) and visible(i+stride):
                            return i
                if visible((start+stop)//2):
                    return start
    except (JobError, ImportError, RuntimeError, OSError, ValueError):
        # People can still upload and select a range before installing models.
        pass
    return 0


def ranges(cuts, first, seconds, fps):
    starts = [first/fps, *[i/fps for i in cuts if first < i and i/fps < seconds], seconds]
    scenes = []
    for a, b in zip(starts, starts[1:]):
        # A full scene is offered, split at the frame or duration limit.
        while b-a >= 1/fps - 1e-8:
            end = min(b, a+20, a+600/fps)
            scenes.append({"start": a, "end": end})
            a = end
    return scenes


def scan(path, meta, limits, cancel):
    """Decode a small grey stream using the same restricted demuxer as upload.

    What the page shows of the whole video is made on the way, beside it."""
    deadline = time.monotonic() + limits.probe_timeout
    rate = min(Fraction(60), Fraction(meta["rate"]))
    fps = float(rate)
    width, height = meta["width"], meta["height"]
    scale = 128 / max(width, height)
    w, h = max(2, round(width * scale)), max(2, round(height * scale))
    maximum = min(round(fps * (meta["seconds"] + 1)), 60 * (limits.source_seconds + 1))
    with tempfile.TemporaryDirectory(dir=path.parent, prefix="scene-") as tmp:
        output, strip, small = (Path(tmp) / name for name in ("frames.gray", STRIP, OVERVIEW))
        media("ffmpeg", ["-nostdin", *source_args(path), "-map", "0:V:0", "-an", "-sn", "-dn",
                         "-vf", f"fps={rate},scale={w}:{h}:flags=area", "-frames:v", str(maximum),
                         "-threads", "1", "-pix_fmt", "gray", "-f", "rawvideo", str(output), *strip_args(meta, strip),
                         *(overview_args(meta, small) if meta["seconds"] <= SHORT else [])], deadline, cancel)
        for made in (strip, small):
            if made.is_file():
                made.replace(path.with_name(made.name))
        count = output.stat().st_size // (w*h)
        if count < 5:
            return []
        with output.open("rb") as stream:
            def frames():
                for _ in range(count):
                    left(deadline)
                    if cancel.is_set():
                        raise Problem("cancelled", 409)
                    yield np.frombuffer(stream.read(w*h), np.uint8).reshape(h, w)
            _, cuts = scene_changes(frames())
        with output.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            first = first_person(np.ndarray((count, h, w), np.uint8, data), [0, *cuts, count], fps, deadline, cancel)
    if not cuts and not first and meta["seconds"] <= min(20, 600/fps):
        return []
    # Nor does a suggested range start with the still picture that fills the time before a late one.
    first = max(first, math.ceil(meta.get("begins", 0) * fps - .01))
    return ranges(cuts, first, meta["seconds"], fps)

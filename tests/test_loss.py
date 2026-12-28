# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A tracking that can no longer succeed stops at once; short gaps still recover. No GPU."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from motion.backends import FrameIssue, quality, tracking
from motion.io import write_json
from motion.jobs import Job

N, W, H, FPS = 201, 480, 270, 30


def person(kind="full"):
    mask = np.zeros((H, W), bool)
    if kind == "full":
        mask[70:190, 200:240] = True          # 4800 px, away from every border
    elif kind == "small":
        mask[70:100, 200:230] = True          # 900 px: still a person, but a sudden shrink
    elif kind == "pieces":
        for x in (40, 200, 360):
            mask[70:110, x:x + 30] = True
    return mask


def feed(frames, *, prompt=0, scores=None):
    """Give the watch the frames in propagation order. Returns (issue, last frame fed)."""
    watch = tracking.LossWatch(N, W, H, FPS, prompt)
    order = list(range(prompt, N)) + list(range(prompt - 1, -1, -1))
    for i in order:
        try:
            watch(i, frames[i], (scores or {}).get(i, 1.0))
        except FrameIssue as issue:
            return issue, i
    return None, None


def clip(**gaps):
    frames = [person() for _ in range(N)]
    for kind, (start, end) in gaps.items():
        for i in range(start, end + 1):
            frames[i] = person(kind) if kind != "empty" else np.zeros((H, W), bool)
    return frames


def full_check(frames, *, prompt=0, scores=None):
    stats = tracking.frame_stats(np.stack(frames), [(scores or {}).get(i, 1.0) for i in range(N)], None)
    lost = quality.analyze({"prompt_frame": prompt, "width": W, "height": H, "frames": stats},
                           [None] * N, FPS)["lost"]
    tracking.check_loss(lost, N, FPS, prompt)


@pytest.mark.parametrize("frames,scores", [
    (clip(empty=(106, 140)), None),                        # the mask is gone
    (clip(), {i: -2.0 for i in range(106, 141)}),          # the tracker says the object is not there
    (clip(pieces=(106, 140)), None),                       # the mask breaks into pieces
])
def test_stops_on_the_frame_that_makes_the_gap_too_long(frames, scores):
    issue, last = feed(frames, scores=scores)
    # 7 frames at 30 fps is the first length over 0.2 s.
    assert (issue.reason, issue.frame, last) == ("occluded", 106, 112)
    with pytest.raises(FrameIssue):
        full_check(frames, scores=scores)


def test_short_gap_that_recovers_is_not_a_failure():
    frames = clip(empty=(106, 111))                        # 6 frames = 0.2 s
    assert feed(frames) == (None, None)
    full_check(frames)


def test_size_rules_wait_until_the_window_around_the_frame_is_complete():
    frames = clip(small=(106, 113))
    issue, last = feed(frames)
    # The seventh frame is 112 and the size rules compare it with half a second on each side.
    assert (issue.reason, issue.frame, last) == ("occluded", 106, 127)
    with pytest.raises(FrameIssue):
        full_check(frames)


def test_gap_on_the_clicked_frame_asks_to_pick_the_person_again():
    frames = clip(empty=(110, 140))
    issue, last = feed(frames, prompt=110)
    # Frames before the clicked one are still unknown, so the watch waits until they are tracked.
    assert issue.reason == "lost" and 110 <= issue.frame <= 140


def test_backward_pass_reports_where_the_gap_begins():
    frames = clip(empty=(40, 60))
    issue, last = feed(frames, prompt=100)
    # Three frames before the gap prove that it does not reach further back.
    assert (issue.reason, issue.frame, last) == ("occluded", 40, 37)


def test_never_stops_a_clip_the_full_check_accepts():
    rng = np.random.default_rng(0)
    stopped = 0
    for _ in range(60):
        frames = clip()
        for _ in range(int(rng.integers(1, 6))):
            start, length = int(rng.integers(0, N - 12)), int(rng.integers(1, 12))
            kind = ("empty", "small", "pieces")[int(rng.integers(0, 3))]
            for i in range(start, start + length):
                frames[i] = person(kind) if kind != "empty" else np.zeros((H, W), bool)
        prompt = int(rng.integers(0, N))
        issue, _ = feed(frames, prompt=prompt)
        if issue:
            stopped += 1
            with pytest.raises(FrameIssue):
                full_check(frames, prompt=prompt)
    assert stopped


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


def test_propagation_is_not_consumed_past_the_decision():
    frames, produced = clip(empty=(106, 140)), []

    class Predictor:
        def propagate_in_video(self, state):
            for i in range(N):
                produced.append(i)
                state["output_dict"]["non_cond_frame_outputs"][i] = {"object_score_logits": np.array([[5.0]])}
                yield i, [1], Logits(frames[i])

    state = {"output_dict": {"non_cond_frame_outputs": {}}}
    masks, seen = np.zeros((N, H, W), bool), np.zeros(N, bool)
    with pytest.raises(FrameIssue):
        tracking._propagate(Predictor(), state, masks, seen, watch=tracking.LossWatch(N, W, H, FPS, 0))
    assert produced[-1] == 112


def test_a_decided_loss_skips_the_round_trip(tmp_path, monkeypatch):
    frames, calls = clip(empty=(106, 140)), []
    job = Job.create("test", root=tmp_path)
    write_json(job.path("m1/prompt.json"), {"frame": 0, "points": [[1, 1]], "labels": [1], "box": None})
    write_json(tmp_path / "clip.json", {})

    def segment(predictor, folder, masks, prompt, advance, watch=None):
        calls.append("watched" if isinstance(watch, tracking.LossWatch) else "unwatched")
        masks[:] = np.stack(frames)
        return {}, [1.0] * N

    monkeypatch.setitem(sys.modules, "sam2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(
        build_sam2_video_predictor=lambda *a, **k: SimpleNamespace(reset_state=lambda state: None)))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(tracking, "checked_sources", lambda *a: None)
    monkeypatch.setattr(tracking, "check_file", lambda name: None)
    monkeypatch.setattr(tracking, "cached_tracking", lambda *a, **k: None)
    monkeypatch.setattr(tracking, "read_clip", lambda job: {"fps": {"num": FPS, "den": 1}, "frames": N,
                                                            "width": W, "height": H})
    monkeypatch.setattr(tracking, "iter_frames", lambda job: (np.zeros((H, W, 3), np.uint8) for _ in range(N)))
    monkeypatch.setattr(tracking, "segment", segment)
    monkeypatch.setattr(tracking, "roundtrip", lambda *a: calls.append("round trip") or [None] * N)
    torch = SimpleNamespace(float32="fp32", inference_mode=nullcontext, device=str,
                            autocast=lambda *a, **k: nullcontext())
    with pytest.raises(FrameIssue) as raised:
        tracking.run(job, {"selection": {}, "folder": str(tmp_path), "control": str(tmp_path)}, lambda *a: None, torch, "fp32",
                     "cuda")
    assert raised.value.reason == "occluded" and calls == ["watched"]


@pytest.mark.parametrize("gaps,picked,expected", [
    ([(5, 200)], 0, ("lost", 102, 5)),                   # gone soon after the click; the frame offered is mid-gap
    ([(106, 140)], 0, ("occluded", 106, 106)),           # followed for a long while first
    ([(106, 140)], 200, ("occluded", 106, 60)),          # followed backwards from the click
    ([(2, 3), (106, 140)], 0, ("occluded", 106, 106)),   # a gap short enough to fill in does not count
    ([(0, 44)], 0, ("lost", 22, 0)),                     # the picked frame itself has no one
])
def test_a_lost_track_says_how_far_from_the_click_it_was_lost(gaps, picked, expected):
    lost = [{"start": a, "end": b} for a, b in gaps]
    with pytest.raises(FrameIssue) as failed:
        tracking.check_loss(lost, N, FPS, picked)
    assert (failed.value.reason, failed.value.frame, failed.value.near) == expected

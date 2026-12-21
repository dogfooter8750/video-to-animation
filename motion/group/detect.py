# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Suggest the people in one frame with the MediaPipe pose model this tool already pins (CPU).

The model finds a single person well when that person fills the window it looks at and misses people in a wide shot.
`PoseFinder.scan` therefore slides windows of three sizes over the frame. It is only a suggestion for the "find people"
button: someone it misses (hidden, small, blurred) can always be added by clicking on them.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIDES = (1.0, .62, .42)            # scan window sizes as a share of the frame height
BODY = list(range(11, 29))          # MediaPipe landmarks from the shoulders to the feet
FEET = (27, 28, 29, 30, 31, 32)
MIN_BODY_SCORE = .25


@dataclass
class Cand:
    """One detected person. Coordinates are pixels of the whole frame."""
    box: np.ndarray        # x0, y0, x1, y1
    score: float           # mean visibility of the body landmarks
    pts: np.ndarray        # [17,3] COCO order, x, y, visibility

    @property
    def point(self):
        """A spot on the torso, between the shoulders and the hips, that a person prompt can start from."""
        body = self.pts[[5, 6, 11, 12]]
        ok = body[:, 2] >= .2
        if ok.sum() >= 2:
            return body[ok, :2].mean(0)
        return np.array([(self.box[0] + self.box[2]) / 2, self.box[1] + .38 * (self.box[3] - self.box[1])])


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


def contained(a, b):
    """Share of the smaller box that lies inside the other one."""
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.


def dedupe(cands, overlap=.5, inside=.85):
    """Keep the better of two detections of the same person."""
    kept = []
    for c in sorted(cands, key=lambda c: -c.score):
        if all(iou(c.box, k.box) <= overlap and contained(c.box, k.box) <= inside for k in kept):
            kept.append(c)
    return kept


def candidate(image, lm, vis):
    """Turn the 33 landmarks of one pose into a `Cand`. `lm` is [33,2] pixels, `vis` is [33]."""
    from ..m2.kp2d import MP_OF_COCO

    xy = lm[:, :2]
    coco = np.stack([xy[list(MP_OF_COCO), 0], xy[list(MP_OF_COCO), 1], vis[list(MP_OF_COCO)]], axis=1)
    shoulders = xy[[11, 12]].mean(0)
    head = min(xy[[0, 2, 5, 7, 8], 1].min(), xy[0, 1])
    top = head - .35 * max(8., float(shoulders[1] - xy[0, 1]))
    feet = max(float(xy[list(FEET), 1].max()), float(xy[[27, 28], 1].max()))
    x0, x1 = float(xy[[0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28], 0].min()), float(xy[[0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32], 0].max())
    box = np.array([x0, top, x1, feet], dtype=np.float64)
    score = float(np.clip(vis[BODY].mean(), 0, 1))
    return Cand(box=box, score=score, pts=coco)


class PoseFinder:
    """MediaPipe Pose Landmarker (heavy) on windows of a frame. Not thread safe; one finder per worker."""

    def __init__(self, num_poses=3, runner=None):
        from ..m2.kp2d import MediaPipeRunner

        self.runner = runner or MediaPipeRunner(with_hands=False, num_poses=num_poses)

    def close(self):
        self.runner.close()

    def window(self, image, x0, y0, side):
        """People found in the square window (x0, y0, side). Pixels outside the frame are black."""
        from ..m2.kp2d import crop_image

        if side < 16:
            return []
        crop, k = crop_image(image, x0, y0, side)
        out = crop.shape[0]
        result = self.runner.pose_lm.detect(self.runner._image(crop))
        cands = []
        for person in result.pose_landmarks or []:
            lm = np.array([[p.x * out / k + x0, p.y * out / k + y0] for p in person])
            vis = np.array([p.visibility if p.visibility is not None else 0. for p in person])
            c = candidate(image, lm, vis)
            if c.score >= MIN_BODY_SCORE and c.box[3] - c.box[1] >= 24:
                cands.append(c)
        return cands

    def whole(self, image):
        h, w = image.shape[:2]
        side = float(max(w, h))
        return self.window(image, (w - side) / 2, (h - side) / 2, side)

    def scan(self, image):
        """Everyone that can be found in a frame, using windows of several sizes."""
        h, w = image.shape[:2]
        found = self.whole(image)
        for share in SIDES:
            side = h * share
            step = side / 2
            xs = np.arange(0, max(1., w - side) + step, step)
            ys = np.arange(0, max(1., h - side) + step, step) if share < 1 else [0.]
            for y in ys:
                for x in xs:
                    found += self.window(image, min(float(x), max(0., w - side)), min(float(y), max(0., h - side)), side)
        return dedupe(found)

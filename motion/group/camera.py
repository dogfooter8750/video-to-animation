# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Camera motion from the background: similarity transforms between neighbouring frames, chained to frame 0."""
from __future__ import annotations

import cv2
import numpy as np

MARGIN = 40          # pixels kept clear around every person's box
FEATURES = 800
MIN_POINTS = 9


def person_mask(shape, boxes, margin=MARGIN):
    """255 on the background, 0 inside every person's (grown) box."""
    mask = np.full(shape, 255, np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(mask, (int(x0 - margin), int(y0 - margin)), (int(x1 + margin), int(y1 + margin)), 0, -1)
    return mask


def step(prev, gray, prev_mask, mask):
    """3x3 matrix taking pixels of this frame to the previous frame, and how many points agreed."""
    pts = cv2.goodFeaturesToTrack(gray, FEATURES, .005, 8, mask=cv2.bitwise_and(mask, prev_mask))
    if pts is None or len(pts) < MIN_POINTS:
        return np.eye(3), 0
    there, ok1, _ = cv2.calcOpticalFlowPyrLK(gray, prev, pts, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(prev, gray, there, None, winSize=(21, 21), maxLevel=3)
    ok = (ok1[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(back - pts, axis=2)[:, 0] < .7)
    if ok.sum() < MIN_POINTS:
        return np.eye(3), 0
    matrix, inliers = cv2.estimateAffinePartial2D(pts[ok], there[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if matrix is None:
        return np.eye(3), 0
    return np.vstack([matrix, [0, 0, 1]]), int(inliers.sum())


class Follower:
    """Feed frames in order with each person's boxes; `S[i]` maps frame i to frame 0."""

    def __init__(self):
        self.prev = None
        self.S = [np.eye(3)]
        self.points = [0]

    def add(self, image, boxes):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = person_mask(gray.shape, boxes)
        if self.prev is not None:
            matrix, count = step(self.prev[0], gray, self.prev[1], mask)
            self.S.append(self.S[-1] @ matrix)
            self.points.append(count)
        self.prev = (gray, mask)

    def result(self):
        return np.array(self.S), np.array(self.points)

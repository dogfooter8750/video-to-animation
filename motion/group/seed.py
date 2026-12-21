# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Which of SAM 2's three candidate masks is the whole person (numpy only, so the tests can call it).

A click on a torso gives three nested candidates: the torso, the torso with part of the legs, and the whole body.
SAM 2's own confidence is highest for the torso and can be tiny for the whole body when the person is blurred or half
hidden, so the single person path takes the largest one that is still confident. For a dancer who is not found by
the pose detector that cuts off the legs, and the legs are what the stage needs. Here the largest candidate wins when
it still contains the best one, holds the click, holds no other picked person, stays one person shaped and is not
absurdly larger than the best. (A click on a T-shirt under an open jacket has a confident candidate that is only the
shirt, and the whole body is about ten times its area.)
"""
from __future__ import annotations

import numpy as np

MAX_SHARE = 0.25        # a candidate larger than this share of the frame is the background or a crowd
GROWTH = 14.0           # the whole body is at most this many times the area of the confident candidate
NESTED = 0.9            # share of the best candidate that has to lie inside the larger one
WIDEST = 1.0            # a candidate wider than it is tall is a group or a wall, not one person


def whole_person(masks, ious, points, labels):
    """`masks[3, H, W]` booleans, `ious[3]` SAM 2's confidence, `points` pixels `(x, y)` with `labels` (1 = this person,
    0 = another picked person). The first point is the click. Returns the index of the candidate to use."""
    masks = np.asarray(masks).astype(bool)
    best = int(np.argmax(np.asarray(ious, dtype=np.float64).reshape(-1)))
    height, width = masks.shape[1:]
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    inside = [(min(max(int(round(float(x))), 0), width - 1), min(max(int(round(float(y))), 0), height - 1))
              for x, y in points]
    click = inside[0]
    others = [p for p, label in zip(inside, labels) if label == 0]
    core = masks[best]
    core_area = max(1, int(areas[best]))
    chosen = best
    for i, mask in enumerate(masks):
        if i == best or areas[i] <= areas[chosen]:
            continue
        if not mask[click[1], click[0]] or any(mask[y, x] for x, y in others):
            continue
        if areas[i] > GROWTH * core_area or areas[i] > MAX_SHARE * width * height:
            continue
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if (cols[-1] - cols[0] + 1) > WIDEST * (rows[-1] - rows[0] + 1):
            continue
        if (mask & core).sum() < NESTED * core_area:
            continue
        chosen = i
    return chosen

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Where the people are in the frame being worked on, small enough to send along with every frame.

A wrong person is followed for minutes before the result shows it. Drawn over the clip meanwhile, it shows at once.
The same shapes are kept at some places of the clip (shapes.py), so that a page opened later sees what has been done.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import shapes
from ..io import read_json
from ..m2.kp2d import MP_OF_COCO
from ..rig import COCO17_FROM_KP70, KP70

POINTS = 64              # corners of an outline
WIDE = 320               # the mask is thinned out to about this many pixels before its outline is drawn
#: Sent in this order: the 17 of COCO (nose, eyes, ears, then left and right shoulders, elbows, wrists, hips, knees,
#: ankles), then the left big toe, small toe and heel, and the same of the right foot.
JOINTS = (*COCO17_FROM_KP70, *(KP70[part + side] for side in "LR" for part in ("bigtoe_", "smalltoe_", "heel_")))
#: The same places among the 33 points of MediaPipe, which has a single point for the toes of a foot.
MARKS = (*MP_OF_COCO, 31, 31, 29, 32, 32, 30)


def outline(mask):
    """The largest piece of a mask as at most POINTS corners, in shares of the width and height. None when it is empty."""
    height, width = mask.shape
    step = max(1, max(height, width) // WIDE)
    small = mask[step // 2::step, step // 2::step].astype(np.uint8)
    pieces = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not pieces:
        return None
    edge = max(pieces, key=len)[:, 0]
    if len(edge) > POINTS:
        edge = edge[np.linspace(0, len(edge), POINTS, endpoint=False).astype(int)]
    return (edge * step + step // 2 + .5) / (width, height)


def joints(kp70, width, height):
    """Body and feet of one pose in shares of the width and height. They can lie outside the picture."""
    return (np.asarray(kp70, np.float64)[list(JOINTS)] + .5) / (width, height)


def marks(points, width, height):
    """The same places as `joints`, found in the picture before the pose is worked out."""
    return np.asarray(points, np.float64)[list(MARKS), :2] / (width, height)


class Glance:
    """What the page is shown of one step: `kind` is "outline" while people are followed, "marks" while their joints are
    looked for in the picture and "joints" for their poses.

    A clip cut around one of several people has `place` in its record, which leads back to the whole picture."""

    def __init__(self, folder, n, kind):
        folder = Path(folder)
        place = read_json(folder / "clip.json").get("place")
        cut = folder.parent.name == "people"
        self.kind, self.last = kind, None
        self.shown = place is not None or not cut      # a person cut out by an older version cannot be placed
        self.origins = place and np.asarray(place["origins"], np.float64)
        self.size = place and np.asarray(place["size"], np.float64)
        # Everyone was followed together before the clips were cut, and that film is the one to keep.
        self.film = folder if self.shown and not (cut and kind == "outline") else None
        self.places, self.passed = shapes.places(n), set()
        if self.film and kind == ("marks" if cut else "outline"):        # the first of the kinds that are kept there
            (folder / shapes.FILE).write_bytes(b"")

    def whole(self, frame, points):
        if points is None:
            return None
        if self.origins is not None:
            points = self.origins[frame] + np.asarray(points) * self.size
        return [[round(float(x), 4), round(float(y), 4)] for x, y in points]

    def see(self, frame, found, outline=None):
        """One entry of `found` for each person: the points from `outline`, `marks` or `joints`, or None.

        `outline`: that of the only person, for a frame that shows something else as well."""
        if not self.shown:
            return
        frame, found = int(frame), [self.whole(frame, points) for points in found]
        around = {} if outline is None else {"outline": self.whole(frame, outline)}
        self.last = {"frame": frame, "people": [points and {self.kind: points, **around} for points in found]}
        if self.film and frame in self.places and frame not in self.passed:
            self.passed.add(frame)
            shapes.add(self.film, self.kind, frame, found)

    def hands(self, frame, found, outline=None):
        """What goes along with the progress of a frame whose hands were read: the 21 points of the left and of the right
        hand as `[x, y]` in shares of the width and height, or None. The film has no place for them."""
        if not self.shown:
            return {}
        around = {} if outline is None else {"outline": self.whole(frame, outline)}
        return {"now": {"frame": int(frame), "people": [{"hands": [self.whole(frame, p) for p in found], **around}]}}

    def face(self, frame, found, outline=None):
        """The same for a frame whose face was read: the six lines of `m2.face.LINES`, or None."""
        if not self.shown:
            return {}
        around = {} if outline is None else {"outline": self.whole(frame, outline)}
        lines = found and [self.whole(frame, line) for line in found]
        return {"now": {"frame": int(frame), "people": [{"face": lines, **around}]}}

    def __call__(self, frame, found):
        """The same, and what goes along with the progress of this frame."""
        self.see(frame, found)
        return self.told()

    def told(self):
        return {**({"now": self.last} if self.last else {}), **({"film": len(self.passed)} if self.film else {})}

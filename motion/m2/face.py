# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Find the face of the person in every frame: `m2/raw-face.npz`.

The body model says where the head is. The square around it, at 256 px, goes to the face model of MediaPipe, whose 478
points and direction of the face are kept. A face that is missed there, mostly one that is turned away, is often found in a
larger square. Which of them to believe and what the face does is for `motion/m3/face.py`.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..io import read_npz, write_npz
from ..m0_input import iter_frames
from .kp2d import FACE_MODEL, model_path

RAW = "m2/raw-face.npz"
HEAD_M = .34            # side of the square around the head that is handed to the face model
CROP = 256              # and its pixels
WIDER = 1.4             # the square of the second look, where the first one finds nothing
# What the page draws, as points of MediaPipe: left eye, right eye, left eyebrow, right eyebrow, outer and inner lips.
# Left and right are the character's. The eyes and the lips are closed lines.
LINES = ((263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
         (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
         (300, 293, 334, 296, 336), (70, 63, 105, 66, 107),
         (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),
         (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191))


class Finder:
    """The face model on one picture at a time (IMAGE mode)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.model = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path(FACE_MODEL).read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, output_facial_transformation_matrixes=True,
            min_face_detection_confidence=.3, min_face_presence_confidence=.3))

    def __call__(self, bgr):
        """The points [478,3] in shares of the picture and the 4x4 matrix of the face, or None."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        found = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not found.face_landmarks:
            return None
        return np.array([(p.x, p.y, p.z) for p in found.face_landmarks[0]]), found.facial_transformation_matrixes[0]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.model.close()


def head_window(kp2d, kp3d, valid):
    """Middle [N,2] and side [N] in pixels of the square around the head, from the nose, eyes and ears of the body model
    (points 0-4), and the pixels of a meter there [N]."""
    body = kp3d[valid]
    # the focal length they were projected with
    f = np.polyfit((body[..., 0] / body[..., 2]).ravel(), kp2d[valid][..., 0].ravel(), 1)[0]
    depth = kp3d[:, :5, 2].mean(1)
    scale = np.where(valid, f / np.where(valid, depth, 1), 0)
    return kp2d[:, :5].mean(1), scale * HEAD_M, scale


def read(job, seen=lambda i, points: None):
    """Every frame of the clip, one at a time. `seen(i, points)` hears of each: [478,3] in pixels of the clip, or None.

    Writes `read` [N], `points` [N,478,3] (z in pixels as well, 0 at the head), `rot` [N,3,3] of the face in the camera
    (y up, z towards it) and `box` [N,4]."""
    body = read_npz(job.path("m2/raw-sam3dbody.npz"))
    valid = body["valid"]
    n = len(valid)
    middle, side, _ = head_window(body["kp70_2d"], body["kp70_c"], valid)
    out = {"read": np.zeros(n, bool), "points": np.zeros((n, 478, 3), np.float32),
           "rot": np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), "box": np.zeros((n, 4), np.float32)}
    with Finder() as finder:
        for i, image in enumerate(iter_frames(job)):
            points = None
            for px in (CROP, round(CROP * WIDER)) if valid[i] else ():
                k = CROP / side[i]
                corner = middle[i] - px / k / 2
                crop = cv2.warpAffine(image, np.float32([[k, 0, -corner[0] * k], [0, k, -corner[1] * k]]), (px, px),
                                      flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
                found = finder(crop)
                if found is not None:
                    points = found[0] * px / k
                    points[:, :2] += corner
                    r = found[1][:3, :3]
                    out["points"][i], out["box"][i] = points, (*points[:, :2].min(0), *points[:, :2].max(0))
                    out["rot"][i] = r / np.linalg.norm(r, axis=0)
                    out["read"][i] = True
                    break
            seen(i, points)
    write_npz(job.path(RAW), **out)

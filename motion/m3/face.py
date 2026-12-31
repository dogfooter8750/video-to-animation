# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What was read of the face (`motion/m2/face.py`), turned into the 52 face values of a performance: `m3/face.json` and
`m3/face.npz`, which the mannequin with fingers is baked with (`export.load_face`).

This says which frames to believe and what the face does where there are none. What the points of a frame say is in
`face_fit.py`. Left and right are the character's. Camera axes are OpenCV's: x right, y down, z away from the camera, meters.
"""
from __future__ import annotations

import numpy as np

from .. import models
from ..core import camera
from ..io import read_json, read_npz, sha256_file, write_json, write_npz
from ..m0_input import read_clip
from ..m2.face import LINES, RAW, head_window
from ..m5.face_csv import SHAPES
from ..paths import face_file
from . import face_fit
from .fingers import runs
from .smooth import smooth_adaptive

FILES = ("m3/face.json", "m3/face.npz")
AT = {name: i for i, name in enumerate(SHAPES)}
SMALL_PX = 28           # a face lower than this in the clip tells nothing
SIDE = 70               # degrees away from the camera
AWAY = 45               # degrees between the face and the head of the body model: 10 to 30 in a face that is right
OFF_M = .06             # between the middle of the face and the middle of the head
COVER_M = .02           # an arm or a hand this close to an eye, an eyebrow or the lips, and in front of the nose
EDGE_S, SHORT_S = .08, .1       # next to a gap, and a piece too short to believe
LEAST = 5               # frames. With fewer there is no performance
GAP_S, FADE_S = .5, .25         # bridged, and beyond that how long the face takes to relax and to come back
FAR = 30, 55            # degrees over which the far half of the face is replaced by the near half
QUICK = ("eyeBlink", "eyeLook", "jaw", "mouthClose", "mouthFunnel", "mouthPucker", "tongueOut")   # speech and eyes


def covered(kp2d, kp3d, points, scale):
    """Whether an upper arm, forearm or hand passes in front of an eye, an eyebrow or the lips. One next to the face, under
    the chin or behind the head does no harm. `points` [N,478,3] in pixels."""
    features = points[:, sorted({i for line in LINES for i in line}), :2]
    depth = np.minimum(kp3d[:, 0, 2], kp3d[:, :5, 2].mean(1) - .02)        # the nose, or the head of a face seen from the side
    near = np.full(len(kp2d), np.inf)

    def look(uv, xyz, thick):
        gap = np.linalg.norm(uv[:, :, None] - features[:, None], axis=3).min(2) / np.maximum(scale, 1e-6)[:, None] - thick
        gap = np.where(xyz[..., 2] < depth[:, None], gap, np.inf)
        np.minimum(near, gap.min(1), out=near)

    for shoulder, elbow, wrist, hand in ((5, 7, 62, range(42, 63)), (6, 8, 41, range(21, 42))):
        for a, b, t, thick in ((shoulder, elbow, np.linspace(.35, 1, 14), .06), (elbow, wrist, np.linspace(0, 1, 20), .05)):
            along = lambda p: p[:, [a]] + (p[:, [b]] - p[:, [a]]) * t[None, :, None]
            look(along(kp2d), along(kp3d), thick)
        look(kp2d[:, list(hand)], kp3d[:, list(hand)], .015)
    return near < COVER_M


def trust(read, rot, box, points, kp2d, kp3d, middle, scale, fps):
    """The frames whose face is believed. `rot` [N,3,3] is the face in the camera with y up and z towards it, `box` [N,4]
    and `points` [N,478,3] in pixels."""
    ok = read.copy()
    ahead = kp3d[:, 0] - kp3d[:, 3:5].mean(1)                    # from between the ears to the nose
    ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9) * [1, -1, -1]
    face = rot[:, :, 2]
    ok &= np.degrees(np.arccos(np.clip((ahead * face).sum(1), -1, 1))) <= AWAY
    ok &= np.abs(turn(rot)) < SIDE
    ok &= box[:, 3] - box[:, 1] >= SMALL_PX
    ok &= np.linalg.norm((box[:, :2] + box[:, 2:]) / 2 - middle, axis=1) <= OFF_M * scale
    ok &= ~covered(kp2d, kp3d, points, scale)
    edge = max(1, round(EDGE_S * fps))                 # the last frames before the face is covered are often wrong already
    for a, b in runs(ok):
        if a:
            ok[a:a + edge] = False
        if b < len(ok) - 1:
            ok[b - edge + 1:b + 1] = False
    for a, b in runs(ok):
        if b - a + 1 < max(3, round(SHORT_S * fps)):
            ok[a:b + 1] = False
    return ok


def turn(rot):
    """Degrees the face is turned away from the camera, positive towards the character's left."""
    return np.degrees(np.arctan2(rot[:, 0, 2], rot[:, 2, 2]))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def near_side(value, yaw):
    """A half that points away from the camera follows the half that is seen. A look to the side is `In` for one eye and
    `Out` for the other."""
    out = value.copy()
    w = smoothstep((np.abs(yaw) - FAR[0]) / (FAR[1] - FAR[0]))
    for name, left in AT.items():
        if not name.endswith("Left") or name in ("jawLeft", "mouthLeft"):
            continue
        right = AT[name[:-4] + "Right"]
        swap = {"eyeLookInLeft": "eyeLookOut", "eyeLookOutLeft": "eyeLookIn"}.get(name, name[:-4])
        out[:, left] = np.where(yaw > 0, (1 - w) * value[:, left] + w * value[:, AT[swap + "Right"]], value[:, left])
        out[:, right] = np.where(yaw > 0, value[:, right], (1 - w) * value[:, right] + w * value[:, AT[swap + "Left"]])
    return out


def solve(face, found, kp2d, kp3d, valid, K, fps, tick=lambda share: None):
    """`face`: a `face_fit.Face`, `found`: m2/raw-face.npz, `K`: the camera the body model was given, `tick`: hears how much
    is done, 0 to 1. -> [N,52] for a character, and the frames that were read, which stay as they are except for the shaking."""
    n = len(valid)
    middle, _, scale = head_window(kp2d, kp3d, valid)
    rot, points = found["rot"].astype(float), found["points"].astype(float)
    ok = trust(found["read"], rot, found["box"].astype(float), points, kp2d, kp3d, middle, scale, fps)
    if ok.sum() < LEAST:
        return np.zeros((n, 52)), np.zeros(n, bool)
    yaw = turn(rot)
    points[~found["read"]] = points[np.flatnonzero(ok)[0]]      # any face, so that nothing is divided by zero
    v = near_side(face_fit.values(face, points, K, rot, ok, yaw, tick), yaw)
    seen, out = np.flatnonzero(ok), np.empty_like(v)
    for i in range(52):
        out[:, i] = np.interp(np.arange(n), seen, v[seen, i])
    for a, b in runs(~ok):                                       # nothing was seen for longer: relax, and come back
        if b - a + 1 <= GAP_S * fps:
            continue
        t, f = np.arange(a, b + 1), FADE_S * fps
        leave = 1 - smoothstep((t - a + 1) / f) if a else np.zeros(len(t))
        back = 1 - smoothstep((b + 1 - t) / f) if b < n - 1 else np.zeros(len(t))
        out[a:b + 1] = leave[:, None] * (v[a - 1] if a else 0) + back[:, None] * (v[b + 1] if b < n - 1 else 0)
    # the smoother works on rotations: a value is an angle
    q = np.stack([np.cos(out / 2), np.sin(out / 2), 0 * out, 0 * out], -1)
    weight, done = np.where(ok, 1., .3), np.empty_like(out)
    quick = np.array([k.startswith(QUICK) for k in SHAPES])
    for part, windows in ((quick, (.08, .12, .2)), (~quick, (.2, .32, .48))):
        r = smooth_adaptive(q[:, part], weight, fps, {"flip_c": 0., "windows_s": windows})[0]
        done[:, part] = 2 * np.arctan2(r[..., 1], r[..., 0])
    done[:, AT["tongueOut"]] = 0                                 # the points do not know the tongue
    jaw, lips = AT["jawOpen"], AT["mouthClose"]                  # lips close only as far as the jaw is open, or they cross
    done[:, lips] = np.minimum(done[:, lips], done[:, jaw])
    for left, right, *_ in face_fit.SIDEWAYS:                    # never both, also where the smoother lets one fade into the other
        pair = [AT[left], AT[right]]
        done[:, pair] -= done[:, pair].min(1, keepdims=True)
    return np.clip(done, 0, 1), ok


def write(job, tick=lambda share: None):
    """Solve and write both files, or neither when no frame is believed. Returns the share of the frames that were read."""
    clip, body = read_clip(job), read_npz(job.path("m2/raw-sam3dbody.npz"))
    face = face_fit.Face(read_json(face_file(), "mhr-face/1"), read_json(models.FACE_TABLE, "face-map/1"))
    value, ok = solve(face, read_npz(job.path(RAW)), body["kp70_2d"], body["kp70_c"], body["valid"],
                      camera.default_K(clip["width"], clip["height"]), clip["fps"]["num"] / clip["fps"]["den"], tick)
    for name in FILES:                    # never the old record beside new values
        job.path(name).unlink(missing_ok=True)
    if not ok.any():
        return 0
    write_npz(job.path("m3/face.npz"), value=value, ok=ok)
    read = round(float(ok.mean()), 3)
    write_json(job.path("m3/face.json"), {
        "schema": "face/1", "frames": len(ok), "shapes": list(SHAPES),
        "refined_sha256": sha256_file(job.path("m3/refined.npz")), "read": read,
        "unread": [list(run) for run in runs(~ok)]})
    return read


def remove(job):
    for name in (*FILES, RAW):
        job.path(name).unlink(missing_ok=True)

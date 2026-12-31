# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The ponytail of the mannequin. It hangs, swings with the head and slides over the back; nothing of it is read from the clip.

Five bones follow the head (`tail` of the target). The first two joints are fixed to it. The others are points on rods of
constant length, moved 240 times a second by gravity, their own momentum, the drag of the air and a pull back to the way the
hair was tied, and pushed out of the round rods that stand for the neck, the shoulders and the back.
"""
from __future__ import annotations

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk

STIFF = np.array([1., .55, .08, .025, .014])          # the pull of each bone back to its place, in one step
DRAG = 2.6                                            # 1/s
STEP = 1 / 240
SETTLE_S = 1.2                                        # before the first frame, in its pose
THICK = .02                                           # metres, half the width of the hair
#: What the hair slides over: bone, the two ends in the rest pose, radius
BODY = (("Neck", (0, .012, 1.47), (0, .006, 1.56), .062), ("Head", (0, .022, 1.62), (0, .022, 1.665), .080),
        ("Spine2", (-.105, -.004, 1.375), (.105, -.004, 1.375), .082),
        ("Spine2", (-.085, -.018, 1.28), (.085, -.018, 1.28), .080),
        ("Spine1", (-.070, -.018, 1.17), (.070, -.018, 1.17), .076),
        ("LeftShoulder", (.05, .006, 1.435), (.155, .004, 1.405), .050),
        ("RightShoulder", (-.05, .006, 1.435), (-.155, .004, 1.405), .050))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _onto(a, b):
    """The shortest turn that brings the unit vector `a` onto `b`."""
    x, y, z = np.cross(a, b)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + K + K @ K / max(1 + float(a @ b), 1e-3)


def _outside(x, rods):
    for a, b, radius in rods:
        along = b - a
        d = x - (a + along * np.clip((x - a) @ along / max(along @ along, 1e-9), 0, 1))
        far, n = radius + THICK, np.linalg.norm(d)
        if n < far:
            x = x + d / max(n, 1e-6) * (far - n)
    return x


def sway(rot_w, root_w, fps: float) -> np.ndarray:
    """Local rotations `[N,5,4]` of the ponytail for a body with the world rotations `rot_w[N,26,4]` and the path `root_w[N,3]`."""
    T = sk.load_target()
    full, n = sk.with_tail(T), len(rot_w)
    heads, turned = sk.fk_heads(T, rot_w, root_w), R.mat_from_quat(rot_w) @ np.swapaxes(T.rest_R, 1, 2)

    def carried(bone, points):                        # points of the rest pose that move with a bone -> [N,...,3]
        i = T.i(bone)
        return np.einsum("nij,...j->n...i", turned[:, i], np.asarray(points, float) - T.rest_head[i]) + heads[:, i].reshape(n, *(1,) * (np.ndim(points) - 1), 3)

    head = turned[:, T.i("Head")]
    rest = full.rest_head[T.n:]
    rest = np.vstack([rest, rest[-1] + full.rest_R[-1][:, 1] * full.length[-1]])            # five joints and the end
    way, length = _unit(np.diff(rest, axis=0)), np.linalg.norm(np.diff(rest, axis=0), axis=1)
    held = carried("Head", rest)
    rods = [(carried(bone, a), carried(bone, b), radius) for bone, a, b, radius in BODY]

    many = max(1, round(1 / fps / STEP))              # steps in one frame
    h = 1 / fps / many
    keep, fall = np.exp(-DRAG * h), np.array([0, 0, -9.8]) * h * h
    pull = 1 - (1 - np.minimum(STIFF, .999)) ** (h / STEP)
    now = held[0].copy()
    old = now.copy()
    out = np.empty((n, 5, 3, 3))

    def step(tied, M, body):
        nonlocal now, old
        new = now + (now - old) * keep + fall
        new[:2] = tied
        near = M                                      # how the bone above has turned
        for i in range(1, 5):
            want = near @ way[i]
            d = _unit(new[i + 1] - new[i])
            new[i + 1] = new[i] + _unit(d + (want - d) * pull[i]) * length[i]
            for _ in range(2):
                new[i + 1] = new[i] + _unit(_outside(new[i + 1], body) - new[i]) * length[i]
            near = _onto(want, _unit(new[i + 1] - new[i])) @ near
        old, now = now, new

    first = [(a[0], b[0], radius) for a, b, radius in rods]
    for _ in range(int(SETTLE_S / h)):
        step(held[0, :2], head[0], first)
    for f in range(n):
        e = max(f - 1, 0)
        for s in range(many):
            t = (s + 1) / many
            u, _, v = np.linalg.svd(head[e] + (head[f] - head[e]) * t)
            step(held[e, :2] + (held[f, :2] - held[e, :2]) * t, u @ v,
                 [(a[e] + (a[f] - a[e]) * t, b[e] + (b[f] - b[e]) * t, radius) for a, b, radius in rods])
        near = head[f]
        for i in range(5):
            near = out[f, i] = _onto(near @ way[i], _unit(now[i + 1] - now[i])) @ near
    world = np.concatenate([rot_w, R.quat_from_mat(out @ full.rest_R[T.n:])], axis=1)
    return sk.local_from_world(full, world, hemi=True)[:, T.n:]

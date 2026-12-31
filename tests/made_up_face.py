# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A face made of formulas for the tests: the 478 points on an ellipsoid, simple movements under the names in
`mappings/face.json`, and a person who carries it in front of a camera. Nothing of it was taken from a person or a model.

Centimeters, x to the character's left, y up, z to the front, as in `motion/m3/face_fit.py`."""
import json

import numpy as np

from motion import models
from motion.core import camera
from motion.m2.face import LINES
from motion.m3.face_fit import EYE, EYEBROW, FLIP, LEAN, Face

TABLE = json.loads(models.FACE_TABLE.read_text(encoding="utf-8"))
NAMES = TABLE["movements"]
RADII = np.array([7., 9.5, 7.])
MOUTH, LID = np.array([0, -4.2]), .54                 # the middle of the mouth, and half of the height of an open eye


def on_head(xy):
    """Points of the front, lifted onto the ellipsoid."""
    xy = np.asarray(xy, float)
    return np.c_[xy, RADII[2] * np.sqrt(np.clip(1 - ((xy / RADII[:2]) ** 2).sum(-1), 0, 1))]


def resting():
    k = np.arange(478)
    r, a = .95 * np.sqrt((k + .5) / 478), k * np.pi * (3 - np.sqrt(5))
    xy = np.c_[r * np.cos(a), r * np.sin(a)] * RADII[:2]
    left_eye, right_eye, left_brow, right_brow, outer, inner = map(list, LINES)
    for eye, brow, iris, side in ((left_eye, left_brow, range(473, 478), 1), (right_eye, right_brow, range(468, 473), -1)):
        t = -np.arange(16) * np.pi / 8                # from the temple along the lower lid to the nose and back
        xy[eye] = np.c_[side * (3 + 1.5 * np.cos(t)), 2 + LID * np.sin(t)]
        t = np.linspace(0, np.pi, 5)
        xy[brow] = np.c_[side * (3 + 1.9 * np.cos(t)), 3.8 + .4 * np.sin(t)]
        xy[iris] = np.c_[side * 3 + np.array([0, .3, 0, -.3, 0]), 2 + np.array([0, 0, .3, 0, -.3])]
    t = np.pi + np.arange(20) * np.pi / 10            # from the right corner along the lower lip to the left and back
    xy[outer] = MOUTH + np.c_[2.5 * np.cos(t), .9 * np.sin(t)]
    xy[inner] = MOUTH + np.c_[2.1 * np.cos(t), .03 * np.sin(t)]
    for point, place in {10: (0, 9), 152: (0, -9), 234: (-6.9, 0), 454: (6.9, 0), 168: (0, 2.4), 2: (0, -1.6)}.items():
        xy[point] = place
    return on_head(xy)


REST = resting()
X, Y, _ = REST.T
SIZE = (np.linalg.norm(REST[33] - REST[263]) + np.linalg.norm(REST[168] - REST[2])) / 2       # as in `face_fit.Head`
LIPS = np.isin(np.arange(478), LINES[4] + LINES[5])
LOWER = LIPS & (Y < MOUTH[1])
BELOW = ~LIPS & (Y < -5.5)                            # the chin
CHEEKS = ~LIPS & (Y < 0) & (Y > -5.5) & (abs(X) > 2.5)


def movement(name):
    """What moves, and where to. It only has to be what the name says."""
    out = np.zeros((478, 3))
    corner = np.clip(abs(X) / 2.3, 0, 1) ** 2 * LIPS
    if name in ("jaw", "jawLeft", "jawRight", "thrust"):
        part = np.where(LOWER, 1 - .75 * corner, 1. * BELOW)
        return part[:, None] * {"jaw": (0, -2.6, -.8), "jawLeft": (1.2, 0, 0), "jawRight": (-1.2, 0, 0), "thrust": (0, 0, 1)}[name]
    if name in ("mouthLeft", "mouthRight"):
        return LIPS[:, None] * np.array([1.2 if name == "mouthLeft" else -1.2, 0, 0])
    if name in ("chinB", "chinT"):
        return np.where(BELOW, 1, .4 * LOWER * (name == "chinT"))[:, None] * (0, .7, .2)
    end = name[-2:] if name[-2] in "LR" and name[-1] in "BT" else name[-1]
    kind, left, half = name[:-len(end)], end[0] == "L", end[1:]
    mine, out_ = X > .01 if left else X < -.01, 1 if left else -1
    line, eye, brow = LINES[0 if left else 1], EYE["Left" if left else "Right"], LINES[2 if left else 3]
    if kind in ("close", "wide", "down"):             # the upper lid comes down to the lower one, or goes up
        for up, low in zip(line[9:], line[7:0:-1]):
            out[up, 1] = {"close": -1, "wide": .3, "down": -.2}[kind] * (Y[up] - Y[low])
    elif kind == "tightLid":
        out[list(line[1:8]), 1] = .25
    if kind in ("down", "up", "lookLeft", "lookRight"):
        out[eye[4]:eye[4] + 5] = {"down": (0, -.5, 0), "up": (0, .5, 0), "lookLeft": (.6, 0, 0), "lookRight": (-.6, 0, 0)}[kind]
    if kind in ("browLower", "inner", "outer"):
        share = {"browLower": np.ones(5), "inner": np.linspace(0, 1, 5), "outer": np.linspace(1, 0, 5)}[kind]
        out[list(brow), 1] = share * (-.8 if kind == "browLower" else 1)
    corners, whole = (mine * corner)[:, None], (mine * LIPS)[:, None]
    skin, lip = (mine * CHEEKS)[:, None], (mine * (LOWER if half == "B" else LIPS & ~LOWER))[:, None]
    out += {"smile": corners * (.9 * out_, 1.2, -.4) + skin * (0, .4, .1), "frown": corners * (0, -1.1, 0),
            "stretch": corners * (1.1 * out_, -.3, -.3), "dimple": corners * (.4 * out_, 0, -.7),
            "puck": corners * (-1.2 * out_, 0, .5) + whole * (0, 0, .5), "tight": corners * (-.5 * out_, 0, 0),
            "fun": lip * (0, -.4 if half == "B" else .4, .7), "roll": lip * (0, .4 if half == "B" else -.4, -.5),
            "tow": lip * (0, .3 if half == "B" else -.3, 0), "press": whole * (0, 0, -.4),
            "lower": (mine * LOWER)[:, None] * (0, -.7, 0), "upper": (mine * LIPS * ~LOWER)[:, None] * (0, .7, 0),
            "puff": skin * (.8 * out_, 0, .8), "suck": skin * (-.5 * out_, 0, -.5), "cheek": skin * (0, .9, .2)}.get(kind, 0)
    if kind in ("naso", "sneer", "nosThin", "nosWide"):
        nose = mine & ~LIPS & (abs(X) < 2.2) & (Y < 1) & (Y > -3)
        out += nose[:, None] * {"naso": (0, .3, 0), "sneer": (0, .6, 0), "nosThin": (-.2 * out_, 0, 0), "nosWide": (.2 * out_, 0, 0)}[kind]
    return out


def arrays():
    """What `build_face.face_arrays` gives for the real one."""
    x, y, z = (REST / RADII).T
    waves = [f(k * a) for k in (1, 2) for a in (x, y) for f in (np.sin, np.cos)][:7]
    form = [wave[:, None] * axis * .4 for wave in waves for axis in np.eye(3)][:20]
    normal = REST / RADII ** 2
    return {"rest": REST, "move": np.array([movement(name) for name in NAMES]), "form": np.array(form),
            "normal": normal / np.linalg.norm(normal, axis=1, keepdims=True)}


ARRAYS = arrays()
FACE = Face(ARRAYS, TABLE)


def turned(yaw, pitch):
    """Rotations [N,3,3] of a face, y up and z towards the camera: degrees to the character's left, and down."""
    a, b = np.radians(np.broadcast_arrays(yaw, pitch))
    o, i = 0 * a, 1 + 0 * a
    left = np.stack([np.cos(a), o, np.sin(a), o, i, o, -np.sin(a), o, np.cos(a)], -1).reshape(-1, 3, 3)
    return left @ np.stack([i, o, o, o, np.cos(b), -np.sin(b), o, np.sin(b), np.cos(b)], -1).reshape(-1, 3, 3)


class Person:
    """`n` frames of someone a meter away, whose body and face the two models saw as they are. `moves`: how far a movement
    went, one number or one for each frame."""

    def __init__(self, n=40, yaw=0., pitch=0., size=(640, 480), fps=30, **moves):
        self.n, self.fps, self.K = n, fps, camera.default_K(*size)
        self.valid, self.moves = np.ones(n, bool), np.zeros((n, 72))
        for name, far in moves.items():
            self.moves[:, NAMES.index(name)] = far
        rot = turned(np.broadcast_to(yaw, n), np.broadcast_to(pitch, n))
        head = np.array([0, 0, 100.])                                      # in the camera, y down
        shape = REST + np.tensordot(self.moves, ARRAYS["move"], 1)
        # MediaPipe sees the eyebrows a little lower when the head tips back, and higher when it tips forward
        back = -np.broadcast_to(pitch, n) / 10
        for *parts, _ in EYEBROW.values():
            for part, lean in zip(parts, LEAN):
                shape[:, part[0], 1] -= SIZE * (np.maximum(back, 0) * lean[0] + np.minimum(back, 0) * lean[1])
            shape[:, parts[1][1], 1] = shape[:, [parts[0][0], parts[1][0]], 1].mean(1) + REST[parts[1][1], 1] - REST[
                [parts[0][0], parts[1][0]], 1].mean()
        at = FLIP * np.einsum("tij,tlj->tli", rot, shape) + head
        flat = self.seen(at)
        points = np.concatenate([flat, (at[..., 2:] - head[2]) * self.K[0, 0] / head[2]], 2)
        body = np.tile([0, 0, 0.], (n, 70, 1))
        joints = np.array([(0, -1, 8), (1.5, 2, 6), (-1.5, 2, 6), (7, 0, 0), (-7, 0, 0)], float)       # nose, eyes, ears
        body[:, :5] = FLIP * np.einsum("tij,kj->tki", rot, joints) + head
        body[:, 5:] = (0, 50, 105)                                         # all the rest is far below
        for k, x in ((5, 18), (6, -18), (7, 25), (8, -25), (62, 25), (41, -25)):
            body[:, k] = (x, 25 if k < 7 else 55, 105)
        self.kp3d, self.kp2d = body / 100, self.seen(body)
        self.found = {"read": np.ones(n, bool), "points": points.astype(np.float32), "rot": rot.astype(np.float32),
                      "box": np.concatenate([flat.min(1), flat.max(1)], 1).astype(np.float32)}

    def seen(self, xyz):
        return self.K[0, 0] * xyz[..., :2] / xyz[..., 2:] + self.K[:2, 2]

    def cover(self, at):
        """The right hand passes in front of the face."""
        self.kp3d[at, 21:42] = (0, 0, .8)
        self.kp2d[at] = self.seen(self.kp3d[at])

    def lose(self, at):
        """The face model finds nothing, as `motion/m2/face.py` writes it."""
        for name, none in (("read", False), ("points", 0), ("rot", np.eye(3)), ("box", 0)):
            self.found[name][at] = none

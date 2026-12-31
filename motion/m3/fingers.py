# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What the hand decoder read (`motion/backends/fingers.py`), turned into the rotations of the mannequin's two hands and
thirty finger bones: `m3/fingers.json` and `m3/fingers.npz`. (`hands.py` beside this is about hands that hold a sword.)

The body is not touched. A hand that was not read (small, hidden, blurred, or read as something it cannot have turned
into) is joined from both sides when the gap is short, and otherwise goes over to the rough hand that the body decoder saw.
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import steps
from ..core import rot as R, skeleton as sk
from ..io import read_npz, sha256_file, write_json, write_npz
from ..m0_input import read_clip
from ..m5 import mapping
from .smooth import smooth_adaptive

FILES = ("m3/fingers.json", "m3/fingers.npz")
A, F = mapping.A, mapping.F
MIRROR = np.diag([1., -1., -1.])      # a left hand is read in the mirrored picture, as a right one
# bone, letter in the rig, wrist joint of MHR (its 22 finger joints follow), wrist among the 70 points
SIDES = (("Left", "l", 78, 62), ("Right", "r", 42, 41))
SCALE = .8                            # the hand decoder sees the box of the body decoder cut this much tighter
SIZE, CUT, FAR = 64 * SCALE, .5 / SCALE, .25 / SCALE   # px, half the crop, share of the box: all in the tighter box
TURN = 80.                            # degrees between the wrist of the body and that of the hand
INSIDE, GROW = .7, .03                # share of the 21 points on the person, whose mask is grown by this share of its height
HAND, FINGER = (12., 1000.), (6., 480.)   # two readings can follow each other up to this many degrees + degrees a second
GAP_S, BREAK = .35, 3.                # over a gap up to this long. Two that cannot follow each other cost this many frames
RUN_S, RUN = .16, 3                   # a run of readings shorter than this (s and frames) is dropped
RAMP_S = .2                           # to the rough hand and back
FILLED = .3                           # weight of a frame that was not read


def degrees(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0, 1)))


def runs(mask):
    edge = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1)]


def unit(v):
    return v / np.linalg.norm(v)


def basis(x, y):
    x = unit(x)
    y = unit(y - np.dot(y, x) * x)
    return np.stack([x, y, np.cross(x, y)], 1)


class Link:
    """Constant turns from the joints of MHR to the bones of the mannequin, one for each hand (`Qh`) and finger bone (`Q`)."""

    def __init__(self, rig=None):
        rig = rig or mapping.load_rig()
        self.T = T = sk.load_target("mannequin56")
        body = sk.load_target("mannequin26")
        self.body = mapping.build_mapping(rig, body)
        at = {name: i for i, name in enumerate(rig.names)}
        place = rig.rest_pos_m @ A.T
        self.hand, self.fore, self.bones, self.joint, self.Q, self.Qh, self.fix = [], [], [], [], [], [], []
        for side, k, wrist, _ in SIDES:
            h = T.idx[side + "Hand"]
            head = lambda name: T.rest_head[T.idx[side + "Hand" + name]]
            joint = lambda name: at[f"{k}_{name}"]
            assert joint("wrist") == wrist
            # The palm of MHR laid on that of the mannequin: along the middle finger, across from the little to the index one.
            palm = (basis(place[joint("middle1")] - place[wrist], place[joint("index1")] - place[joint("pinky1")])
                    @ basis(head("Middle1") - T.rest_head[h], head("Index1") - head("Pinky1")).T)
            Qh = (A @ rig.rest_rot[wrist]).T @ palm @ T.rest_R[h]
            self.hand.append(h)
            self.fore.append(T.idx[side + "ForeArm"])
            self.Qh.append(Qh)
            self.fix.append(self.body.Q[h].T @ Qh)      # the hand of the body solver, with the palm turned the right way
            bones, joints, turns = [], [], []
            for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                chain = [joint(f"{finger.lower()}{i}") for i in (1, 2, 3)] + [joint(f"{finger.lower()}_null")]
                for i in range(3):
                    b = T.idx[f"{side}Hand{finger}{i + 1}"]
                    aim = R.shortest_arc(palm @ T.rest_R[b][:, 1], unit(place[chain[i + 1]] - place[chain[i]])) @ palm
                    bones.append(b)
                    joints.append(chain[i] - wrist - 1)
                    turns.append((A @ rig.rest_rot[chain[i]]).T @ aim @ T.rest_R[b])
            self.bones.append(bones)
            self.joint.append(joints)
            self.Q.append(np.stack(turns))

    def fingers(self, joints, s):
        """Finger joints seen from the wrist `[N,22,3,3]` -> local rotations of the 15 finger bones of a side `[N,15,4]`."""
        T, n = self.T, len(joints)
        world = {self.hand[s]: np.broadcast_to(self.Qh[s], (n, 3, 3))}
        out = []
        for b, j, turn in zip(self.bones[s], self.joint[s], self.Q[s]):
            world[b] = joints[:, j] @ turn
            out.append(T.rest_rel[b].T @ (np.swapaxes(world[T.parent[b]], -1, -2) @ world[b]))
        return R.quat_from_mat(np.stack(out, 1))


def on_person(points, mask):
    """Share of the points that lie on the person or within GROW of the person's height from them."""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return 0.
    r = max(1, round(GROW * int(rows[-1] - rows[0] + 1)))
    p, (h, w) = np.round(points).astype(int), mask.shape
    p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
    if not len(p):
        return 0.
    (x0, y0), (x1, y1) = np.maximum(p.min(0) - r, 0), p.max(0) + r + 1      # nothing further away can matter
    away = cv2.distanceTransform((~mask[y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(np.mean(away[p[:, 1] - y0, p[:, 0] - x0] <= r))


def chain(ok, hand, fore, fingers, fps):
    """Keep the most readings that can follow each other. A wrong one costs two jumps, there and back, so it is left out.

    `hand [N,4]` in the world, `fore [N,4]` the same seen from the forearm (one of them is calm when the arm swings),
    `fingers [N,15,4]`. Returns the kept frames and the number of the run each belongs to (-1 for none)."""
    at, n = np.flatnonzero(ok), len(ok)
    keep, part = np.zeros(n, bool), np.full(n, -1)
    if not len(at):
        return keep, part
    reach = max(1, round(GAP_S * fps))
    best, before, joined = np.zeros(len(at)), np.full(len(at), -1), np.zeros(len(at), bool)
    top = -1
    for k, i in enumerate(at):
        best[k] = 1
        if top >= 0 and best[top] - BREAK > 0:
            best[k], before[k] = 1 + best[top] - BREAK, top
        near = np.arange(np.searchsorted(at, i - reach), k)
        if len(near):
            j, dt = at[near], (i - at[near]) / fps
            turn = np.minimum(degrees(hand[j], hand[i]), degrees(fore[j], fore[i])) / (HAND[0] + HAND[1] * dt)
            bend = degrees(fingers[j], fingers[i]).mean(-1) / (FINGER[0] + FINGER[1] * dt)
            speed = np.maximum(turn, bend)
            score = np.where(speed <= 1, best[near] + 1 - .2 * speed, -np.inf)
            m = int(np.argmax(score))
            if score[m] > best[k]:
                best[k], before[k], joined[k] = score[m], near[m], True
        if top < 0 or best[k] > best[top]:
            top = k
    k, number = top, 0
    while k >= 0:
        keep[at[k]], part[at[k]] = True, number
        number += not joined[k]
        k = before[k]
    return keep, part


def fill(q, rough, ok, fps):
    """`q [N,B,4]` with the frames that were not read joined from both sides, or taken from `rough` when that is too far."""
    q, n = R.hemisphere(q.copy()), len(q)
    ramp = max(1, round(RAMP_S * fps))
    one = np.array([1., 0, 0, 0])
    for a, b in runs(~ok):
        if a > 0 and b < n - 1 and b - a + 1 <= round(GAP_S * fps):
            for i in range(a, b + 1):
                q[i] = R.slerp(q[a - 1], q[b + 1], (i - a + 1) / (b - a + 2))
            continue
        # What the last reading differs from the rough hand by fades out, and that of the next one fades in.
        left = R.quat_mul(R.quat_inv(rough[a - 1]), q[a - 1]) if a else None
        right = R.quat_mul(R.quat_inv(rough[b + 1]), q[b + 1]) if b < n - 1 else None
        for i in range(a, b + 1):
            value = rough[i]
            for off, far in ((left, i - a + 1), (right, b + 1 - i)):
                if off is None or far > ramp:
                    continue
                k = far / (ramp + 1)
                off = np.where(off[..., :1] < 0, -off, off)
                value = R.quat_mul(value, R.slerp(np.broadcast_to(one, off.shape), off, 1 - k * k * (3 - 2 * k)))
            q[i] = value
    return R.hemisphere(q)


def between(q, n):
    """Values of every second frame -> of all `n`: the others lie on a cubic through their neighbours."""
    q = R.hemisphere(q)
    if len(q) < 2:
        return np.repeat(q, n, 0)
    p = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1], 3 * q[-1:] - 2 * q[-2:-1]])
    out = np.empty((n, *q.shape[1:]))
    out[::2] = q
    i = np.arange(n // 2)
    out[1::2] = R.quat_normalize(9 * (p[i + 1] + p[i + 2]) - p[i] - p[i + 3])
    return out


def solve(raw, hands, refined, masks, fps, link=None):
    """`raw`: m2/raw-sam3dbody.npz, `hands`: m2/raw-hands.npz, `refined`: m3/refined.npz, `masks`: `(frame, mask [H,W])` one
    after another for `steps.hand_frames`, as from `tracking.masks_at`: unpacked all at once they can take gigabytes.
    -> `hand_local [N,2,4]`, `finger_local [N,30,4]`, `ok [N,2]`"""
    link = link or Link()
    T, n = link.T, len(refined["rot_w"])
    frames = steps.hand_frames(n, fps)
    t, rate = np.array(frames), fps / frames.step
    turn_w = refined["T_wc"][:, :3, :3].astype(float)
    body = R.mat_from_quat(refined["rot_w"].astype(float))
    joints = raw["joint_rot_c"].astype(float)
    valid = np.flatnonzero(raw["valid"])
    near = valid[np.abs(valid[None] - t[:, None]).argmin(1)]          # the body decoder has nothing for a lost frame
    inside = np.array([[on_person(points, mask) for points in hands["kp"][i]] for i, mask in masks])
    out = {"hand_local": np.empty((n, 2, 4)), "finger_local": np.empty((n, 30, 4)), "ok": np.zeros((n, 2), bool)}
    for s, (_, _, wrist, point) in enumerate(SIDES):
        read = hands["read"][t, s] & raw["valid"][t]
        seen = np.where(read[:, None, None, None], hands["rot"][t, s].astype(float), np.eye(3))
        hand_c = F @ (MIRROR @ seen[:, 0] if s == 0 else seen[:, 0])
        wrist_c = joints[near, wrist]
        hand = R.quat_from_mat(turn_w[t] @ hand_c @ link.Qh[s])
        fingers = link.fingers(np.swapaxes(seen[:, :1], -1, -2) @ seen[:, 1:], s)
        rough_hand = R.quat_from_mat(body[t, link.hand[s]] @ link.fix[s])
        rough_fingers = link.fingers(np.swapaxes(wrist_c[:, None], -1, -2) @ joints[near, wrist + 1:wrist + 23], s)
        fore = R.quat_from_mat(np.swapaxes(body[t, link.fore[s]], -1, -2) @ R.mat_from_quat(hand))

        size, points = hands["size"][t, s].astype(float), hands["kp"][t, s].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.linalg.norm(points[:, 20] - raw["kp70_2d"][t, point], axis=-1) / size
        apart = degrees(R.quat_from_mat(wrist_c), R.quat_from_mat(hand_c))
        ok = (read & (size > SIZE) & (hands["cut"][t, s] < CUT) & (far < FAR) & (apart < TURN)
              & (inside[:, s] > INSIDE))
        ok, part = chain(ok, hand, fore, fingers, rate)
        for number in range(part.max() + 1):
            if (part == number).sum() < max(RUN, round(RUN_S * rate)):
                ok[part == number] = False

        gain = np.where(ok, 1., FILLED)
        hand = smooth_adaptive(fill(hand[:, None], rough_hand[:, None], ok, rate), gain, rate)[0]
        fingers = smooth_adaptive(fill(fingers, rough_fingers, ok, rate), gain, rate)[0]
        if frames.step == 2:
            hand, fingers = between(hand, n), between(fingers, n)
            out["ok"][::2, s] = ok
            out["ok"][1::2, s] = ok[:n // 2] & np.append(ok[1:], ok[-1])[:n // 2]
        else:
            out["ok"][:, s] = ok
        local = T.rest_rel[link.hand[s]].T @ (np.swapaxes(body[:, link.fore[s]], -1, -2) @ R.mat_from_quat(hand[:, 0]))
        out["hand_local"][:, s] = R.hemisphere(R.quat_from_mat(local))
        out["finger_local"][:, 15 * s:15 * s + 15] = R.hemisphere(R.quat_normalize(fingers))
    return out


def write(job, masks):
    """Solve and write both files. `masks` as for `solve`. Returns the share of the frames each hand was read in."""
    clip = read_clip(job)
    found = solve(read_npz(job.path("m2/raw-sam3dbody.npz")), read_npz(job.path("m2/raw-hands.npz")),
                  read_npz(job.path("m3/refined.npz")), masks, clip["fps"]["num"] / clip["fps"]["den"])
    ok = found["ok"]
    remove(job)                           # never the old record beside new rotations
    write_npz(job.path("m3/fingers.npz"), **found)
    read = [round(float(share), 3) for share in ok.mean(0)]
    write_json(job.path("m3/fingers.json"), {
        "schema": "fingers/1", "frames": len(ok), "bones": list(sk.load_target("mannequin56").bones[26:]),
        "refined_sha256": sha256_file(job.path("m3/refined.npz")), "read": read,
        "unread": {side: [list(run) for run in runs(~ok[:, s])] for s, side in enumerate("LR")}})
    return read


def remove(job):
    """Fingers and the face that belongs to them (`export.load_face`): only the mannequin with fingers has one."""
    for name in (*FILES, "m3/face.json", "m3/face.npz"):
        job.path(name).unlink(missing_ok=True)

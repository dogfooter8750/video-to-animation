# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Put each person's separately converted motion back on one stage.

Each person was converted from their own crop, so the body motion (joint rotations, height) is that person's own and the
place and facing on the stage come from where they stood in the original video:

- facing: the converted world looks at the person from the crop's camera. On the stage the camera looks at them from the
  original camera position, so the body is turned about the vertical axis by the difference of the two viewing azimuths.
- place: the floor point of the feet in the original frame, smoothed, then nudged so every planted foot stays still.
- hidden: frames where the person is mostly behind someone and the conversion is doubtful are replaced by a blend of the
  nearest good frames (and listed as "filled").
"""
from __future__ import annotations

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk
from .util import fill, gauss, spans

FOOT_MIN_SEG = 3
HIDDEN = .25          # share of a person's box covered by someone nearer
CONFIDENCE = .6
JUMP_DEG = 22.


def rz(delta):
    c, s = np.cos(delta), np.sin(delta)
    m = np.zeros(np.shape(delta) + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1], m[..., 2, 2] = c, -s, s, c, 1
    return m


def slerp_fill(rot_w, root_z, bad):
    """Replace `bad` frames by a blend of the nearest good ones. Returns the new rotations, heights and the filled mask."""
    rot_w, root_z = rot_w.copy(), root_z.copy()
    filled = np.zeros(len(bad), bool)
    good = np.flatnonzero(~bad)
    if not len(good):
        return rot_w, root_z, filled
    for a, b in spans(bad):
        lo, hi = good[good < a], good[good > b]
        if len(lo) and len(hi):
            i0, i1 = lo[-1], hi[0]
            for t in range(a, b + 1):
                w = (t - i0) / (i1 - i0)
                rot_w[t] = R.slerp(rot_w[i0], rot_w[i1], w)
                root_z[t] = (1 - w) * root_z[i0] + w * root_z[i1]
        else:
            ref = lo[-1] if len(lo) else hi[0]
            rot_w[a:b + 1], root_z[a:b + 1] = rot_w[ref], root_z[ref]
        filled[a:b + 1] = True
    return rot_w, root_z, filled


def lock_feet(path, offset, planted):
    """Keep every planted foot still. `path` [N,2] hip floor points, `offset` [N,2,2] foot minus hip, `planted` [N,2]."""
    n = len(path)
    pending = [[] for _ in range(n)]
    for foot in range(2):
        for a, b in spans(planted[:, foot] > 0):
            if b - a + 1 < FOOT_MIN_SEG:
                continue
            target = np.median(path[a:b + 1] + offset[a:b + 1, foot], axis=0)
            for t in range(a, b + 1):
                pending[t].append(target - (path[t] + offset[t, foot]))
    delta = np.full((n, 2), np.nan)
    for t in range(n):
        if pending[t]:
            delta[t] = np.mean(pending[t], axis=0)
    ok = ~np.isnan(delta).any(axis=1)
    return path + (fill(delta, ok) if ok.any() else 0.)


def foot_slide(path, offset, planted):
    """`(planted frames, frames where a planted foot is more than 1 cm from its segment's median, worst distance in m)`."""
    total = moved = 0
    worst = 0.
    for foot in range(2):
        for a, b in spans(planted[:, foot] > 0):
            if b - a + 1 < FOOT_MIN_SEG:
                continue
            pos = path[a:b + 1] + offset[a:b + 1, foot]
            d = np.linalg.norm(pos - np.median(pos, axis=0), axis=1)
            total += b - a + 1
            moved += int((d > .01).sum())
            worst = max(worst, float(d.max()))
    return total, moved, worst


def covered(box, seen, k):
    """Share of person k's box that lies behind a nearer person (lower foot line) in each frame. Unseen frames count as 1."""
    n, p = seen.shape
    out = np.ones(n)
    for t in np.flatnonzero(seen[:, k]):
        x0, y0, x1, y1 = box[t, k]
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        worst = 0.
        for j in range(p):
            if j == k or not seen[t, j] or box[t, j, 3] <= y1:
                continue
            ix = max(0., min(x1, box[t, j, 2]) - max(x0, box[t, j, 0]))
            iy = max(0., min(y1, box[t, j, 3]) - max(y0, box[t, j, 1]))
            worst = max(worst, ix * iy / area)
        out[t] = worst
    return out


def pose_jump(T, rot_w, k=3):
    """How many degrees a frame's pose differs from the blend of the frames k before and after (driven bones, mean)."""
    n = len(rot_w)
    idx = np.flatnonzero(T.driven)
    out = np.zeros(n)
    for t in range(k, n - k):
        mid = R.slerp(rot_w[t - k][idx], rot_w[t + k][idx], .5)
        dot = np.abs((mid * rot_w[t][idx]).sum(-1)).clip(0, 1)
        out[t] = float(np.degrees(2 * np.arccos(dot)).mean())
    return out


def place(T, refined, base, seen, hidden, extra=None):
    """One person on the stage.

    `refined` holds rot_w[N,26,4], root_w[N,3], T_wc[N,4,4], planted[N,2], conf[N]; `base` [N,2] is the floor point of the
    feet; `seen` and `hidden` are per frame. Returns arrays of the stage motion and a report.
    """
    n = len(base)
    rot_w = np.asarray(refined["rot_w"], dtype=np.float64)[:n]
    root_w = np.asarray(refined["root_w"], dtype=np.float64)[:n]
    planted = np.asarray(refined["planted"])[:n]
    conf = np.asarray(refined["conf"], dtype=np.float64)[:n]
    Twc = np.asarray(refined["T_wc"], dtype=np.float64)[:n]
    jump = pose_jump(T, rot_w)
    bad = (hidden >= HIDDEN) & ((conf < CONFIDENCE) | (jump > JUMP_DEG))
    bad |= ~seen
    for a, b in extra or []:
        bad[a:b + 1] = True
    rot_f, z_f, filled = slerp_fill(rot_w, root_w[:, 2], bad)
    view_tool = np.unwrap(np.arctan2(Twc[:, 1, 2], Twc[:, 0, 2]))
    view_stage = np.unwrap(np.arctan2(base[:, 1], base[:, 0]))
    delta = gauss(view_stage - view_tool, 2.0)
    Rz = rz(delta)
    rot_s = R.quat_from_mat(np.einsum("nij,nbjk->nbik", Rz, R.mat_from_quat(rot_f)))
    heads = sk.fk_heads(T, rot_f, np.c_[np.zeros((n, 2)), z_f])
    sole = sk.sole_points(T, rot_f, heads)
    foot = .5 * (sole["heel"] + sole["ball"])
    offset = np.einsum("nij,nfj->nfi", Rz, foot)[..., :2]
    low = np.minimum(sole["heel"][..., 2], sole["ball"][..., 2])
    path = lock_feet(base, offset, planted)
    lift = np.maximum(0., -low.min(axis=1))
    root = np.c_[path, z_f + lift]
    total, moved, worst = foot_slide(path, offset, planted)
    before = foot_slide(base, offset, planted)
    report = {"filled": spans(filled), "filled_frames": int(filled.sum()), "hidden_frames": int((hidden >= HIDDEN).sum()),
              "unseen_frames": int((~seen).sum()), "planted_frames": total, "slid_over_1cm": moved,
              "slid_over_1cm_before": before[1], "worst_slide_m": round(worst, 4),
              "turn_deg": [round(float(np.degrees(delta.min())), 1), round(float(np.degrees(delta.max())), 1)],
              "pose_jump_p95_deg": round(float(np.percentile(jump, 95)), 1)}
    return {"q_local": sk.local_from_world(T, rot_s, hemi=True), "hips_loc": sk.hips_channel(T, root), "root": root,
            "rot_w": rot_s, "filled": filled}, report


def floor_path(pos, seen, sigma=5.):
    """Smoothed floor point of one person's feet, with unseen frames bridged."""
    if not seen.any():
        return np.zeros_like(pos)
    return gauss(fill(pos, seen), sigma)

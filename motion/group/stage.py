# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Where on the floor everyone stands.

A fixed pinhole camera and one level floor. The focal length is an assumption (about a 70 degree wide view) because a
video does not say. The horizon and the camera height come from the people themselves: a person of the same height
looks `k * (foot_y - horizon_y)` pixels tall at floor line `foot_y`, so a line fitted through everyone's height
against their foot line gives both. Without enough spread in depth that fit is impossible, and a fixed guess
(camera 1.4 m up, level) is used and reported as `fallback`.
"""
from __future__ import annotations

import numpy as np

FOCAL_PER_WIDTH = .714        # 70 degree horizontal view
FALLBACK_HEIGHT = 1.4         # metres
MIN_SPREAD = .035             # of the frame height: how far apart the foot lines must be to fit a horizon
STANDING = (.9, 1.1)          # share of a person's median height that still counts as standing
NARROW = .6                   # width / height of a person who stands with arms down


def to_ref(S, points):
    """Pixels of frame i → frame 0 (`S` is [3,3] or [N,3,3], `points` [...,2] with matching leading axes)."""
    pts = np.asarray(points, dtype=np.float64)
    one = np.ones(pts.shape[:-1] + (1,))
    v = np.einsum("...ij,...j->...i", np.asarray(S), np.concatenate([pts, one], axis=-1))
    return v[..., :2] / v[..., 2:3]


ODD_ONE = .25         # a person predicted this badly (share of their height) by the others' line is left out of the fit (a bad mask)


def _line(x, y):
    """Least squares line `y = k x + c` with two rounds of dropping far points. `(k, c, kept mask)` or None."""
    A = np.c_[x, np.ones(len(x))]
    keep = np.ones(len(x), bool)
    coef = None
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        resid = y - A @ coef
        spread = resid[keep].std()
        keep = np.abs(resid) < max(2 * spread, 1.)
        if keep.sum() < 8:
            return None
    return float(coef[0]), float(coef[1]), keep


def fit_horizon(S, box, foot, seen, frame_height):
    """`(k, horizon_y, frames_used)` or None when the people stand at one depth.

    A person whose mask covers only part of the body looks short at a far floor line and drags the line with it, so with at
    least three people each one is left out in turn and an odd one out, whom the others' line predicts far worse than
    anybody else, is dropped before the line is fitted again."""
    n, p = seen.shape
    xs, ys, who = [], [], []
    for k in range(p):
        ok = seen[:, k]
        if ok.sum() < 5:
            continue
        top = to_ref(S[ok], np.stack([foot[ok, k, 0], box[ok, k, 1]], axis=1))[:, 1]
        floor = to_ref(S[ok], foot[ok, k])[:, 1]
        tall = floor - top
        width = (box[ok, k, 2] - box[ok, k, 0])
        height = (box[ok, k, 3] - box[ok, k, 1])
        keep = (tall > STANDING[0] * np.median(tall)) & (tall < STANDING[1] * np.median(tall)) & (width < NARROW * height)
        xs.append(floor[keep])
        ys.append(tall[keep])
        who.append(np.full(int(keep.sum()), k))
    if not xs:
        return None
    x, y, who = np.concatenate(xs), np.concatenate(ys), np.concatenate(who)

    def fit(mask):
        if mask.sum() < 12 or np.ptp(x[mask]) < MIN_SPREAD * frame_height:
            return None
        got = _line(x[mask], y[mask])
        if got is None or got[0] <= 1e-3:
            return None
        return got

    mask = np.ones(len(x), bool)
    first = fit(mask)
    people = sorted(set(who.tolist()))
    if first is not None and len(people) >= 3:
        # Leave one person out and ask how well the others' line predicts that person's height. The odd one out is
        # predicted far worse than anybody else (a line fitted through it follows it, so its own residual says nothing).
        miss = {}
        for w in people:
            rest = fit(who != w)
            if rest is not None:
                k, c, _ = rest
                guess = float(np.median(k * x[who == w] + c))
                miss[w] = abs(float(np.median(y[who == w])) - guess) / max(guess, 1.)
        ranked = sorted(miss.items(), key=lambda item: -item[1])
        if len(ranked) >= 2 and ranked[0][1] > ODD_ONE and ranked[0][1] > 1.5 * ranked[1][1]:
            mask = who != ranked[0][0]
            first = fit(mask)
    if first is None:
        return None
    k, c, kept = first
    return k, float(-c / k), int(kept.sum())


def pixel_to_floor(uv, f, cx, cy, height, pitch):
    """Pixels → (X right, Y away from the camera) in metres, camera at (0, 0, height) tilted up by `pitch`."""
    u = (uv[..., 0] - cx) / f
    v = (uv[..., 1] - cy) / f
    rz = np.sin(pitch) - v * np.cos(pitch)
    rz = np.minimum(rz, -1e-3)               # a point on or above the horizon is pinned just below it
    t = -height / rz
    return np.stack([t * u, t * (np.cos(pitch) + v * np.sin(pitch))], -1)


def floor_to_pixel(xy, f, cx, cy, height, pitch, z=0.):
    X, Y = xy[..., 0], xy[..., 1]
    dz = z - height
    up = -np.sin(pitch) * Y + np.cos(pitch) * dz
    forward = np.cos(pitch) * Y + np.sin(pitch) * dz
    return np.stack([cx + f * X / forward, cy - f * up / forward], -1)


def geometry(S, box, foot, seen, width, height, top_m):
    """Camera facts for the stage: focal length, horizon, camera height and tilt."""
    f = FOCAL_PER_WIDTH * width
    cx, cy = width / 2, height / 2
    fit = fit_horizon(S, box, foot, seen, height)
    if fit is None:
        hc, pitch, horizon, used, fallback = FALLBACK_HEIGHT, 0., cy, 0, True
    else:
        k, horizon, used = fit
        hc, pitch, fallback = top_m / k, float(np.arctan((horizon - cy) / f)), False
        # A wild fit (camera under the floor or in the sky) is worse than the guess.
        if not .3 < hc < 12 or abs(np.degrees(pitch)) > 60:
            hc, pitch, horizon, used, fallback = FALLBACK_HEIGHT, 0., cy, 0, True
    return {"f": float(f), "cx": cx, "cy": cy, "width": width, "height": height, "eye": float(hc),
            "pitch_deg": float(np.degrees(pitch)), "horizon": float(horizon), "fit_frames": used, "fallback": fallback}


def positions(S, foot, info):
    """`[N,P,2]` floor points of every person's feet."""
    uv = to_ref(S[:, None], foot)
    return pixel_to_floor(uv, info["f"], info["cx"], info["cy"], info["eye"], np.radians(info["pitch_deg"]))

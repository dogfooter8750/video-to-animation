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


def fit_horizon(S, box, foot, seen, frame_height):
    """`(k, horizon_y, frames_used)` or None when the people stand at one depth."""
    n, p = seen.shape
    xs, ys = [], []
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
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) < 12 or np.ptp(x) < MIN_SPREAD * frame_height:
        return None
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
    k = float(coef[0])
    if k <= 1e-3:
        return None
    return k, float(-coef[1] / k), int(keep.sum())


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

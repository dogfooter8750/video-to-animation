# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
"""Guard discontinuities that survive the global left/right assignment."""
import numpy as np

from ..core import rot as R, skeleton as sk
from . import smooth, footik


def jumps(T, pose, fps):
    """Only flag a fast step when it also stands out from its neighbours."""
    feet = sk.fk_heads(T, pose, np.zeros((len(pose), 3)))[:, [T.i("LeftFoot"), T.i("RightFoot")]]
    same = np.linalg.norm(np.diff(feet, axis=0), axis=-1).mean(axis=1)
    cross = np.linalg.norm(feet[1:, ::-1] - feet[:-1], axis=-1).mean(axis=1)
    turn = np.degrees(np.linalg.norm(smooth.step_vectors(pose[:, 0]), axis=-1))
    for k in np.flatnonzero((turn > max(70, 2200 / fps)) | ((same > max(.25, 12 / fps)) & (cross < .45 * same))):
        neighbours = np.r_[turn[max(0, k-4):k], turn[k+1:k+5]]
        if len(neighbours) < 2 or turn[k] > 3 * np.median(neighbours) or cross[k] < .45 * same[k]:
            yield int(k) + 1


def repair(T, local, valid, locked, fps):
    """Compare short, two-sided bridges against the unmodified path.

    Work in local rotations so the legs stay attached to the turning hips.
    Score angular changes at both joins and foot acceleration, not total
    rotation. Never interpolate across a deliberate edit or missing sample.
    """
    pose = sk.world_from_local(T, local)
    repaired = []
    for i in list(jumps(T, pose, fps)):
        best = None
        for w in range(2, max(3, round(fps * .1)) + 1):
            a, b = i - w, i + w - 1
            if a < 2 or b + 2 >= len(local) or not np.all(valid[a:b+1]) or np.any(locked[a:b+1]):
                continue
            block = local[a-2:b+3].copy()
            def score(x):
                rot = sk.world_from_local(T, x)
                v = smooth.step_vectors(rot[:, 0])
                foot = sk.fk_heads(T, rot, np.zeros((len(x), 3)))[:, [T.i("LeftFoot"), T.i("RightFoot")]]
                accel = np.linalg.norm(np.diff(foot, n=2, axis=0), axis=-1)
                return np.linalg.norm(np.diff(v, axis=0), axis=-1).max() + accel.max()

            prior = score(block)
            t = np.arange(1, b-a)[:, None] / (b-a)
            block[3:-3] = R.slerp(local[a], local[b], t)
            cost = score(block)
            if cost < .65 * prior and (best is None or cost < best[0]):
                best = cost, a, b, block[3:-3]
        if best is not None:
            _, a, b, path = best
            local[a+1:b] = path
            repaired.append([a+1, b-1])
    return R.hemisphere(local), repaired


def settle(T, pose, root, fps, valid, locks):
    """Symmetric short-window damping on slow paths, before floor projection.

    Estimate speed across four frames. A duplicated source frame or a
    one-frame reversal alone must not open the high-speed pass band.
    """
    if len(pose) < 5:
        return pose, root
    q = R.hemisphere(pose)
    heads = sk.fk_heads(T, q, root)
    limbs = [T.i(side + name) for side in ("Left", "Right") for name in ("Hand", "ToeBase")]
    speed = np.linalg.norm(heads[4:, limbs] - heads[:-4, limbs], axis=-1).max(axis=1) * fps / 4
    spin = np.degrees(np.linalg.norm(R.quat_log(R.quat_mul(R.quat_inv(q[:-4, 0]), q[4:, 0])), axis=-1)) * fps / 4
    strength = np.clip(1 - np.maximum(speed / 4.0, spin / 400), 0, 1)
    strength *= np.lib.stride_tricks.sliding_window_view(valid, 5).all(axis=1)
    weight = np.broadcast_to(strength[:, None], (len(strength), T.n)).copy()
    # Preserve an IK lock. Upper body world orientations can still settle.
    for k, side in enumerate(("Left", "Right")):
        for name in ("UpLeg", "Leg", "Foot", "ToeBase"):
            weight[locks[2:-2, k], T.i(side + name)] = 0
    weight[locks[2:-2].any(axis=1), 0] = 0
    for _ in range(2):
        avg = R.slerp(q[:-2], q[2:], .5)
        q[2:-2] = R.slerp(q[2:-2], avg[1:-1], weight * .54)
    root = root.copy()
    root[2:-2] += .26 * weight[:, :1] * (root[1:-3] + root[3:-1] - 2 * root[2:-2])
    return R.hemisphere(footik.rebuild_undriven(T, q)), root

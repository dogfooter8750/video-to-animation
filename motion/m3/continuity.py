# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Guard discontinuities that survive the global left/right assignment."""
import numpy as np

from ..core import rot as R, skeleton as sk
from . import smooth, footik
from .temporal_contacts import smooth_track


UPPER = ("Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "RightShoulder",
         "LeftArm", "LeftForeArm", "RightArm", "RightForeArm", "LeftHand", "RightHand")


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


def _standing(T, h, q, locks, axis, fps):
    """Detect noisy depth during sustained double support without a pivot or fast swing."""
    if len(q) < max(9, fps) or not np.all(locks[1:-1]):
        return False
    feet = [T.i(s + "Foot") for s in ("Left", "Right")]
    if np.linalg.norm(np.ptp(h[:, feet], axis=0), axis=-1).max() > .05:
        return False
    if np.linalg.norm(np.ptp(h[:, 0], axis=0)) > .20 or np.ptp(h[:, 0, 2]) > .06:
        return False
    if np.min(axis @ axis[0]) < .99:
        return False
    # Use sustained speed. A few frames of depth error can have a very
    # high peak even when the hands trace a slow arc in the image.
    span = max(2, round(.20 * fps))
    hands = h[:, [T.i("LeftHand"), T.i("RightHand")]]
    speed = np.linalg.norm(hands[span:] - hands[:-span], axis=-1) * fps / span
    turn = R.quat_log(R.quat_mul(R.quat_inv(q[:-span, 0]), q[span:, 0]))
    # A clean reach towards the camera should keep its depth. Require
    # repeated high acceleration along the viewing direction.
    acc = np.diff(hands, n=2, axis=0)
    depth = np.sum(acc * axis[1:-1, None], axis=-1)
    return (speed.max() < 2.5 and np.linalg.norm(turn, axis=-1).max() < np.radians(30)
            and np.mean(np.abs(depth)) * fps**2 > 3.)


def _matching_ends(q, image_joints):
    """Use circular padding only when both ends show the same standing pose."""
    if image_joints is None or np.min(np.sum(q[0] * q[-1], axis=-1)) < .9:
        return False
    ends = image_joints[[0, -1]]
    height = np.ptp(ends[:, :, 1], axis=1).min()
    distance = np.linalg.norm(ends[1] - ends[0], axis=-1)
    return height > 0 and distance.mean() < .02 * height and distance.max() < .04 * height


def _steady_pose(T, q, root, views, fps, image_joints):
    """Smooth uncertain depth over more time than observable in-plane turns."""
    # Use world quaternions in one hemisphere. Project the difference
    # between scales onto the optical axis in the world tangent space.
    # Rotations about that axis preserve the observed hand arc.
    axis = views[:, :3, 2]
    padding = "wrap" if _matching_ends(q, image_joints) else "reflect"
    # In a fixed view a small drift in solved floor height would otherwise
    # move the whole preview at the seam even with perfectly steady feet.
    height = views[:, 2, 3]
    if (padding == "wrap" and np.ptp(height) < .05 and height.min() > 0
            and np.allclose(views[:, :3, :3], views[0, :3, :3], atol=1e-6)
            and np.allclose(views[:, :2, 3], views[0, :2, 3], atol=1e-6)):
        views = views.copy()
        views[:, 2, 3] = smooth_track(height, .35 * fps, padding=padding)
    broad = R.quat_normalize(smooth_track(q, .35 * fps, padding=padding))
    short = R.quat_normalize(smooth_track(q, .10 * fps, padding=padding))
    delta = R.quat_log(R.quat_mul(short, R.quat_inv(broad)))
    plane = (delta * axis[:, None]).sum(axis=-1, keepdims=True) * axis[:, None]
    upper = [T.i(n) for n in UPPER]
    broad[:, upper] = R.quat_mul(R.quat_exp(plane[:, upper]), broad[:, upper])
    root = smooth_track(root, .35 * fps, padding=padding)
    sole = sk.sole_points(T, broad, sk.fk_heads(T, broad, root))
    root[:, 2] -= np.minimum.reduce([v[:, :, 2] for v in sole.values()]).min(axis=1)
    return broad, root, views


def _upper_pose(T, h, q, fps):
    """Reduce small arm reversals while keeping rapid limb travel intact."""
    tips = [T.i(s + name) for s in ("Left", "Right") for name in ("Hand", "ToeBase")]
    speed = np.linalg.norm(h[4:, tips] - h[:-4, tips], axis=-1).max(axis=1) * fps / 4
    radius = max(.5, fps / 36)
    weight = smooth_track(np.pad(np.clip((7 - speed) / 4, 0, 1), 2, mode="edge"), radius)
    upper = [T.i(n) for n in UPPER]
    original = q[:, upper]
    filtered = R.quat_normalize(smooth_track(original, radius, padding="reflect"))
    q[:, upper] = R.slerp(original, filtered, weight[:, None])


def _move_ankle(T, q, h, side, offsets, *, require_reach=False):
    """Apply a translation to the shoe with a rigid two-bone leg and the current knee pole."""
    from ..core import ik

    selected = np.flatnonzero(np.linalg.norm(offsets, axis=1) > 1e-8)
    if not len(selected):
        return
    thigh, shin, foot, _ = footik._leg_ids(T, side)
    hip, knee, ankle = (h[selected, bone] for bone in (thigh, shin, foot))
    a, b = T.length[thigh], T.length[shin]
    end, shortfall = ik.clamp_target(hip, ankle + offsets[selected], a, b)
    if require_reach:
        # A clamped free step could change the support height.
        keep = shortfall < 1e-6
        selected, hip, knee, end = selected[keep], hip[keep], knee[keep], end[keep]
        if not len(selected):
            return
    bend, _ = ik.two_bone_ik(hip, end, a, b, knee - hip)
    for bone, direction in ((thigh, (bend - hip) / a), (shin, (end - bend) / b)):
        mat = R.mat_from_quat(q[selected, bone])
        q[selected, bone] = R.quat_from_mat(footik._swing(mat, direction))


def _ease_locks(T, q, root, locks, contacts, valid, fps):
    """Join the same material point across a lock boundary on a grounded foot."""
    joins = []
    for side, key in enumerate(("L", "R")):
        for row in contacts.get(key, []):
            if row["kind"] != "planted" or not row.get("locked", True):
                continue
            for fixed, direction in ((row["start"], -1), (row["end"], 1)):
                free = fixed + direction
                if (0 <= free < len(q) and valid[free] and valid[fixed]
                        and locks[fixed, side] and not locks[free, side]):
                    joins.append((side, fixed, free, row["point"]))
    if not joins:
        return
    width = max(2, round(fps / 15))
    taper = .5 + .5 * np.cos(np.pi * np.arange(width) / width)
    # Keep a small margin below 5 mm for rounding after export.
    limit = .00475
    for iteration in range(4):
        h = sk.fk_heads(T, q, root)
        sole = sk.sole_points(T, q, h)
        sole["mid"] = .5 * (sole["heel"] + sole["ball"])
        offsets = np.zeros((len(q), 2, 3))
        weights = np.zeros((len(q), 2))
        for side, fixed, free, point in joins:
            path = sole[point][:, side]
            delta = path[fixed] - path[free]
            distance = np.linalg.norm(delta)
            # A large stride or a take-off may be real. Do not pin it.
            if distance <= limit + 1e-6 or distance > .08:
                continue
            if not iteration:
                # Keep the vertical separation if already within tolerance.
                z = np.clip(delta[2], -limit, limit)
                xy = np.sqrt(max(0., limit**2 - z**2))
                correction = delta.copy()
                correction[:2] *= 1 - min(1., xy / max(np.linalg.norm(delta[:2]), 1e-9))
                correction[2] -= z
                share = np.clip(distance / .030, .4, .6)
            else:
                # At full extension the moving leg may not reach its target.
                # Take the remaining distance on the supported side.
                correction = delta * (1 - limit / distance)
                share = 1.
            for first, other, scale in ((free, fixed, 1 - share), (fixed, free, -share)):
                if not scale:
                    continue
                for step, strength in enumerate(taper):
                    j = first + (first - other) * step
                    if not 0 <= j < len(q) or not valid[j] or locks[j, side] != locks[first, side]:
                        break
                    if strength > weights[j, side]:
                        offsets[j, side] = strength * scale * correction
                        weights[j, side] = strength
        if not weights.any():
            break
        for side in range(2):
            _move_ankle(T, q, h, side, offsets[:, side])


def _ease_steps(T, q, h, locks):
    """Spread sharp speed changes on free foot arcs, keeping both sides of each join fixed."""
    for side, name in enumerate(("LeftToeBase", "RightToeBase")):
        free = ~np.lib.stride_tricks.sliding_window_view(locks[:, side], 3).any(axis=1)[1:-1]
        if not free.any():
            continue
        base = h[:, T.i(name)]
        path = base.copy()
        near_floor = base[2:-2, 2] < .20
        # Relax the second differences. Weight the largest impulses most
        # heavily so that a tightened join cannot move a jolt one frame on.
        # The five-sample stencil leaves constant velocity unchanged.
        for _ in range(96):
            accel = np.diff(path, n=2, axis=0)
            size = np.linalg.norm(accel, axis=1)
            weight = .025 + .975 * (size / max(size.max(), .03)) ** 4
            change = np.diff(weight[:, None] * accel, n=2, axis=0)
            change[near_floor, 2] = 0
            path[2:-2] -= .02 * change * free[:, None]
        offsets = path - base
        offsets *= .05 / np.maximum(.05, np.linalg.norm(offsets, axis=1, keepdims=True))
        _move_ankle(T, q, h, side, offsets, require_reach=True)


def finish_motion(T, pose, root, views, valid, locks, contacts, fps, floor_limit, image_joints=None):
    """Final temporal pass on a solved, unedited clip, before preview and export."""
    from . import body_floor

    if len(pose) < 5:
        return pose, root, views
    q = R.hemisphere(np.array(pose, dtype=float, copy=True))
    h = sk.fk_heads(T, q, root)
    axis = views[:, :3, 2]
    old_root = root
    standing = valid.all() and _standing(T, h, q, locks, axis, fps)
    if standing:
        q, root, views = _steady_pose(T, q, root, views, fps, image_joints)
    _ease_locks(T, q, root, locks, contacts, valid, fps)
    if not standing:
        joined = sk.fk_heads(T, q, root)
        for start, stop in footik._runs(valid):
            if stop - start >= 4:
                span = slice(start, stop + 1)
                _upper_pose(T, h[span], q[span], fps)
                _ease_steps(T, q[span], joined[span], locks[span])
    q = R.hemisphere(footik.rebuild_undriven(T, q))
    # Temporal edits must not push the mesh through the physical floor.
    shapes = body_floor.geometry(T)
    before = body_floor.witnesses(shapes, h, R.mat_from_quat(pose))[..., 2].min(axis=1)
    after = body_floor.witnesses(shapes, sk.fk_heads(T, q, root), R.mat_from_quat(q))[..., 2].min(axis=1)
    reject = after < np.minimum(before, floor_limit) - 1e-6
    if reject.any():
        q[reject] = pose[reject]
        root = np.where(reject[:, None], old_root, root)
    return R.hemisphere(q), root, views

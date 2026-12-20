# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Contact constraints in the exported rig's world space (metres, Z up).

The unilateral constraint uses the mannequin's skin pieces. A reviewed contact
can additionally constrain one part's height, and a planted material point's XY.
Foot locks remain separate from body contacts and keep their original pivot.
"""

from __future__ import annotations

import numpy as np

from ..core import ik, rot as R, skeleton as sk
from . import footik, ground

DEFAULTS = {
    "enabled": True,
    "clearance_m": -0.018,
    "iterations": 36,
    "preserve_sole": True,
    "free_pose_m": 0.0098,
}
PARTS = {s[0]: [i] for i, s in enumerate(ground.SURFACE)}
PARTS["Shoulders"] = [ground.NAMES.index(s + "Arm.ball") for s in ("Left", "Right")]
for side in ("Left", "Right"):
    PARTS[side + "Sole"] = [ground.NAMES.index(side + "Foot"), ground.NAMES.index(side + "ToeBase")]
ROWS = ("rolling", "fixed")


def validate(rows, n):
    result = []
    for row in rows:
        part, mode = row["part"], row.get("mode", "fixed")
        a, b = row["start"], row["end"]
        if (
            part not in PARTS
            or mode not in ROWS
            or not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b < n)
        ):
            raise ValueError(f"Invalid body contact: {row!r}")
        item = dict(part=part, start=a, end=b, mode=mode)
        if row.get("temporal_fit"):
            item["temporal_fit"] = True
        if "release_end" in row:
            stop = row["release_end"]
            if (
                part not in ("LeftHand", "RightHand")
                or mode != "fixed"
                or type(stop) is not int
                or b < 1
                or not b + 2 <= stop < n - 1
            ):
                raise ValueError(f"Invalid hand release: {row!r}")
            item["release_end"] = stop
        if row.get("standing_finish"):
            if part not in ("LeftSole", "RightSole") or mode != "fixed" or b != n - 1:
                raise ValueError(f"A standing finish needs a planted sole through the last frame: {row!r}")
            item["standing_finish"] = True
        result.append(item)
    return result


def geometry(T):
    # The face, belt and stripe extend beyond the primary head/trunk primitives.
    shapes = []
    for name, bone, kind, data in ground.SURFACE:
        i = T.idx[bone]
        local = lambda p: ground._local(T, i, p)
        if kind == "pts":
            data = local(data)
        elif kind == "sph":
            data = local(data[0]), data[1]
        else:
            p0, p1, r0, r1 = data
            a, b = local(p0), local(p1)
            data = a, b, r0, r1, (b - a) / np.linalg.norm(b - a)
        shapes.append((name, i, kind, data))
    for name, bone, center, size in [
        ("buckle", "Hips", (0, -0.105, 0.985), (0.07, 0.02, 0.045)),
        ("backstripe", "Spine2", (0, 0.108, 1.33), (0.05, 0.012, 0.20)),
        ("backstripe1", "Spine1", (0, 0.098, 1.23), (0.05, 0.012, 0.12)),
    ]:
        corners = (
            np.asarray(center)
            + np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * size
        )
        shapes.append((name, T.idx[bone], "pts", ground._local(T, T.idx[bone], corners)))
    b = T.idx["Head"]
    a, end = ground._local(T, b, [[0, -0.095, 1.585], [0, -0.135, 1.585]])
    shapes.append(("nose", b, "cyl", (a, end, 0.022, 0.006, (end - a) / np.linalg.norm(end - a))))
    # The lower/front surface of the face can be outside the hair ellipsoid.
    shapes.append(
        (
            "face",
            b,
            "ell",
            (
                ground._local(T, b, [0, -0.005, 1.595]),
                T.rest_R[b].T @ np.diag([0.075, 0.095, 0.105]) @ T.rest_R[b],
            ),
        )
    )
    return shapes


def apply_mat(M, v):
    return np.einsum("...ij,...j->...i", M, v)


def witnesses(shapes, heads, mats):
    """Exact support point of each primitive in the downward direction."""
    n = len(heads)
    xyz = np.empty((n, len(shapes), 3))
    for i, (_, b, kind, data) in enumerate(shapes):
        mat = mats[:, b]
        up = mat[:, 2]
        if kind == "pts":
            loc = data[np.argmin(up @ data.T, axis=1)]
        elif kind == "sph":
            c, r = data
            loc = c - r * up
        elif kind == "ell":
            c, scales = data
            v = up @ scales
            loc = c - (v @ scales) / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        else:
            a, end, ra, re, axis = data
            rim = up - (up @ axis)[:, None] * axis
            mag = np.linalg.norm(rim, axis=1)
            use_a = up @ (a - end) <= (ra - re) * mag
            loc = (
                np.where(use_a[:, None], a, end)
                - (np.where(use_a, ra, re) / np.maximum(mag, 1e-12))[:, None] * rim
            )
        xyz[:, i] = heads[:, b] + apply_mat(mat, loc)
    return xyz


def sole_offset(T, side, foot, toe):
    """Lowest physical sole and ankle-sphere height relative to the ankle."""
    b, t = T.idx[side + "Foot"], T.idx[side + "ToeBase"]
    values = []
    for name, bone, mat in ((side + "Foot", b, foot), (side + "ToeBase", t, toe)):
        corners = ground.SURFACE[ground.NAMES.index(name)][3]
        z = (mat[:, 2] @ ground._local(T, bone, corners).T).min(axis=1)
        if bone == t:
            z += foot[:, 2] @ T.rest_off[t]
        values.append(z)
    return np.minimum(np.minimum(*values), -0.042)


def orient_feet(T, q, root, original_q, original_root, contacts, limit, body_rows=(), preserve_sole=True):
    """Keep the ankle when a little deroll suffices. Pin an existing lock in XYZ."""
    h = sk.fk_heads(T, q, root)
    orig_h = sk.fk_heads(T, original_q, original_root)
    base_sole = sk.sole_points(T, original_q, orig_h)
    for k, side in enumerate(("Left", "Right")):
        upper, shin, foot, toe = [T.idx[side + x] for x in ("UpLeg", "Leg", "Foot", "ToeBase")]
        m = R.mat_from_quat(q[:, [upper, shin, foot, toe]])
        ankle = h[:, foot].copy()
        foot_q, toe_q = q[:, foot].copy(), q[:, toe].copy()
        original_low = np.minimum.reduce([base_sole[key][:, k, 2] for key in ("heel", "ball", "toe")])
        # A foot already on the floor must retain its old metric point as
        # well as the outer mesh. A deeply intersecting foot uses the new bound.
        prior_limit = np.clip(original_low, limit, 0.0) if preserve_sole else np.full(len(q), limit)
        heel, ball, tip = [T.sole[side[0]][key][1] for key in ("heel", "ball", "toe")]

        def effective_offset(foot_m, toe_m):
            physical = sole_offset(T, side, foot_m, toe_m)
            points = np.minimum.reduce(
                [foot_m[:, 2] @ heel, foot_m[:, 2] @ ball, foot_m[:, 2] @ T.rest_off[toe] + toe_m[:, 2] @ tip]
            )
            return np.minimum(physical, points + limit - prior_limit)

        pivot, wanted = np.zeros_like(ankle), np.zeros_like(ankle)
        locked = np.zeros(len(q), bool)
        for row in contacts.get(side[0], []):
            if row["kind"] != "planted" or not row.get("locked", True):
                continue
            w = slice(row["start"], row["end"] + 1)
            point = row.get("point", "mid")
            pos = (
                (base_sole["heel"][:, k] + base_sole["ball"][:, k]) * 0.5
                if point == "mid"
                else base_sole[point][:, k]
            )
            pivot[w] = footik._point_local(T, k, point)
            wanted[w] = pos[w]
            locked[w] = True
        for row in body_rows:
            if row["part"] == side + "Sole":
                locked[row["start"] : row["end"] + 1] = False

        def anchored_z(foot_m, toe_m):
            relative = effective_offset(foot_m, toe_m)
            base_z = np.where(locked, wanted[:, 2] - np.sum(foot_m[:, 2] * pivot, axis=1), ankle[:, 2])
            return base_z + relative

        low = anchored_z(m[:, 2], m[:, 3])
        # Untwist around the foot's long bone first: this preserves both ankle and toe heads.
        axis = m[:, 2, :, 1]
        level_x = np.cross(axis, [0.0, 0.0, 1.0])
        level_x *= np.where(np.sum(level_x * m[:, 2, :, 0], axis=1) < 0, -1.0, 1.0)[:, None]
        level_x /= np.maximum(np.linalg.norm(level_x, axis=1, keepdims=True), 1e-10)
        derolled = np.stack((level_x, axis, np.cross(level_x, axis)), axis=2)
        derolled[np.linalg.norm(level_x, axis=1) < 0.5] = m[np.linalg.norm(level_x, axis=1) < 0.5, 2]
        # Next candidate is the bind sole aligned to the floor, retaining its yaw.
        orientation = m[:, 2] @ T.rest_R[foot].T
        forward = orientation[:, :, 1]
        yaw = np.arctan2(-forward[:, 0], forward[:, 1])
        flat = R.rot_from_axis_angle([0.0, 0.0, 1.0], yaw)
        for end_foot, end_toe in (
            (derolled, derolled @ np.swapaxes(m[:, 2], 1, 2) @ m[:, 3]),
            (flat @ T.rest_R[foot], flat @ T.rest_R[toe]),
        ):
            use = low < limit - 1e-7
            improve = anchored_z(end_foot, end_toe) > low + 1e-5
            use &= improve
            if not use.any():
                continue
            # If a deeply translated unlocked ankle is itself underground, straighten
            # the leg with IK below; turning a lifted foot over would change its pose.
            use &= locked | (ankle[:, 2] >= 0.055)
            fq, tq = R.quat_from_mat(end_foot), R.quat_from_mat(end_toe)
            lo, hi = np.zeros(len(q)), np.ones(len(q))
            for _ in range(12):
                t = 0.5 * (lo + hi)
                candidate = anchored_z(
                    R.mat_from_quat(R.slerp(foot_q, fq, t)), R.mat_from_quat(R.slerp(toe_q, tq, t))
                )
                # A pinned sole point can sit exactly at the limit throughout
                # the search. Treat roundoff there as contact, or one bit can
                # discard half the rotation range. This margin (metres) is
                # 1,000 times smaller than the threshold for starting a turn.
                below = candidate < limit - 1e-10
                lo, hi = np.where(below, t, lo), np.where(below, hi, t)
            u = np.where(use, hi, 0.0)
            if not np.all(locked):
                # When an orientation cannot solve the collision, avoid a
                # full turn merely to gain a fraction of a millimetre.
                ends = anchored_z(end_foot, end_toe)
                u = np.where(locked | (ends >= limit - 1e-6), u, 0.0)
            foot_q, toe_q = R.slerp(foot_q, fq, u), R.slerp(toe_q, tq, u)
            low = anchored_z(R.mat_from_quat(foot_q), R.mat_from_quat(toe_q))
        fm, tm = R.mat_from_quat(foot_q), R.mat_from_quat(toe_q)
        # A planted heel can pivot in yaw without changing any surface height.
        # Choose the smallest such pivot which makes the ankle reachable.
        lever = apply_mat(fm, pivot)
        toward = wanted - h[:, upper]
        reach = ik.reach_limits(T.length[upper], T.length[shin])[1] - 1e-7
        too_far = locked & (np.linalg.norm(toward - lever, axis=1) > reach)
        if too_far.any():
            yaw = np.arctan2(
                lever[:, 0] * toward[:, 1] - lever[:, 1] * toward[:, 0],
                np.sum(lever[:, :2] * toward[:, :2], axis=1),
            )
            lo, hi = np.zeros(len(q)), np.ones(len(q))
            for _ in range(14):
                mid = (lo + hi) * 0.5
                rotated = R.quat_rotate(R.quat_from_axis_angle([0.0, 0.0, 1.0], mid * yaw), lever)
                outside = np.linalg.norm(toward - rotated, axis=1) > reach
                lo, hi = np.where(outside, mid, lo), np.where(outside, hi, mid)
            turn = R.quat_from_axis_angle([0.0, 0.0, 1.0], np.where(too_far, hi * yaw, 0.0))
            foot_q, toe_q = R.quat_mul(turn, foot_q), R.quat_mul(turn, toe_q)
            fm, tm = R.mat_from_quat(foot_q), R.mat_from_quat(toe_q)
        target = np.where(locked[:, None], wanted - apply_mat(fm, pivot), ankle)
        target[:, 2] += np.maximum(limit - (target[:, 2] + effective_offset(fm, tm)), 0.0)
        move = np.linalg.norm(target - ankle, axis=1) > 1e-7
        q[:, foot], q[:, toe] = foot_q, toe_q
        if move.any():
            S, E = h[move, upper], h[move, shin]
            aim = target[move]
            bend = E - S
            new_E, _ = ik.two_bone_ik(S, aim, T.length[upper], T.length[shin], bend)
            new_A, _ = ik.clamp_target(S, aim, T.length[upper], T.length[shin])
            # When both feet and the torso support the pose, a legacy
            # near-extension safety margin can displace a planted heel.
            # Use the exact triangle only inside its physical reach.
            if body_rows:
                double = np.zeros(len(q), bool)
                other = "R" if k == 0 else "L"
                for plant in contacts.get(other, []):
                    if plant["kind"] == "planted" and plant.get("locked", True):
                        double[plant["start"] : plant["end"] + 1] = True
                supporting = np.zeros(len(q), bool)
                for surface in body_rows:
                    supporting[surface["start"] : surface["end"] + 1] = True
                distance = np.linalg.norm(aim - S, axis=1)
                upper_len, lower_len = T.length[upper], T.length[shin]
                exact = (
                    (double & locked & supporting)[move]
                    & (distance > reach)
                    & (distance <= upper_len + lower_len)
                )
                if exact.any():
                    d = distance[exact, None]
                    direction = (aim[exact] - S[exact]) / d
                    pole = new_E[exact] - S[exact]
                    pole -= direction * np.sum(pole * direction, axis=1, keepdims=True)
                    pole /= np.maximum(np.linalg.norm(pole, axis=1, keepdims=True), 1e-12)
                    along = (upper_len**2 - lower_len**2 + d * d) / (2 * d)
                    new_E[exact] = (
                        S[exact]
                        + along * direction
                        + np.sqrt(np.maximum(0.0, upper_len**2 - along**2)) * pole
                    )
                    new_A[exact] = aim[exact]
            q[move, upper] = R.quat_from_mat(footik._swing(m[move, 0], new_E - S))
            q[move, shin] = R.quat_from_mat(footik._swing(m[move, 1], new_A - new_E))
    return q


def infer_contacts(height, present, kp2d, observed, fps):
    """Conservative proposals for a visible hand/knee near the observed support line."""
    if kp2d is None or len(height) < 2:
        return []
    uv = np.asarray(kp2d)
    finite = np.isfinite(uv).all(axis=-1)
    valid = finite & present[:, None]
    if observed is not None:
        valid[:, 5:17] &= np.asarray(observed, dtype=bool)
    bottom = np.max(np.where(valid[:, 5:17], uv[:, 5:17, 1], -np.inf), axis=1)
    torso = np.linalg.norm((uv[:, 5] + uv[:, 6] - uv[:, 11] - uv[:, 12]) * 0.5, axis=1)
    rows = []
    near = (bottom[:, None] - uv[:, :, 1] < np.maximum(5.0, 0.28 * torso)[:, None]) & valid
    candidates = {"Hips": near[:, 11] & near[:, 12], "Spine2": near[:, 5] & near[:, 6]}
    for side, shoulder, wrist, hip, knee, ankle in (("Left", 5, 9, 11, 13, 15), ("Right", 6, 10, 12, 14, 16)):
        candidates.update(
            {
                side + "Hand": near[:, wrist],
                side + "Leg.knee": near[:, knee],
                side + "Leg": near[:, knee] & near[:, ankle],
                side + "UpLeg": near[:, knee] & near[:, hip],
            }
        )
    for name, screen in candidates.items():
        z = height[:, PARTS[name][0]]
        mask = screen & (z < 0.10) & (np.abs(np.gradient(z)) * fps < 0.40)
        for a, b in footik._runs(mask):
            if b - a + 1 >= max(4, round(0.20 * fps)):
                rows.append(dict(part=name, start=int(a), end=int(b), mode="fixed"))
    return rows


def _minimise_free_pose(T, shapes, q, root, q0, r0, rows, contacts, limit, budget):
    """For an unsupported, intersecting shoe, minimize the largest joint change.

    The ordinary leg IK has two very different knee solutions near full
    extension. Fit small bone rotations together with up to 1 cm of root
    translation, accepting a candidate only after checking the actual skin.
    """
    h0 = sk.fk_heads(T, q0, r0)
    moved = np.linalg.norm(sk.fk_heads(T, q, root) - h0, axis=2).max(axis=1)
    free = moved > budget + 0.0001
    for row in rows:
        free[row["start"] : row["end"] + 1] = False
    for side in "LR":
        for row in contacts.get(side, []):
            if row["kind"] == "planted" and row.get("locked", True):
                free[row["start"] : row["end"] + 1] = False
    # For a shallow collision, the smallest vertical translation can be
    # sufficient on its own. It preserves all joint angles exactly.
    skin0 = witnesses(shapes, h0, R.mat_from_quat(q0))[:, :, 2].min(axis=1)
    guard = max(-0.0198, limit - 0.0017)
    lift = np.maximum(0.0, guard - skin0)
    direct = free & (lift <= budget) & (lift < moved)
    q[direct] = q0[direct]
    root[direct] = r0[direct]
    root[direct, 2] += lift[direct]
    free &= ~direct
    frames = np.flatnonzero(free)
    if not len(frames):
        return
    original, hips, initial = q0[frames], r0[frames], h0[frames]
    fit, pos = original.copy(), hips.copy()
    lower = [T.idx[s + b] for s in ("Left", "Right") for b in ("UpLeg", "Leg", "Foot", "ToeBase")]
    dims = 3 + 3 * len(lower)
    n = len(frames)
    basis = np.eye(3)

    def jacobian(bone, xyz, h):
        columns = np.zeros((n, 3, dims))
        columns[:, :, :3] = basis
        tip = xyz
        child = bone
        while child >= 0:
            if child in lower:
                j = 3 + 3 * lower.index(child)
                columns[:, :, j : j + 3] = np.cross(basis[None], (tip - h[:, child])[:, None]).transpose(
                    0, 2, 1
                )
            tip, child = h[:, child], T.parent[child]
        return columns

    oldsole = sk.sole_points(T, original, initial)
    floor = {k: np.clip(oldsole[k][:, :, 2], limit, 0.0) for k in oldsole}
    for _ in range(24):
        h = sk.fk_heads(T, fit, pos)
        mat = R.mat_from_quat(fit)
        skin = witnesses(shapes, h, mat)
        J, res = [], []

        def add(j, delta, weight):
            J.append(j * weight[:, None])
            res.append(delta * weight)

        for s, (_, bone, _, _) in enumerate(shapes):
            error = limit + 0.00015 - skin[:, s, 2]
            if (error > 0).any():
                add(jacobian(bone, skin[:, s], h)[:, 2], error, 15.0 * (error > 0))
        for k, side in enumerate("LR"):
            for key in ("heel", "ball", "toe"):
                bone, local = T.sole[side][key]
                point = h[:, bone] + apply_mat(mat[:, bone], local)
                error = floor[key][:, k] - point[:, 2]
                if (error > 0).any():
                    add(jacobian(bone, point, h)[:, 2], error, 15.0 * (error > 0))
        for bone in [0] + [
            T.idx[s + b] for s in ("Left", "Right") for b in ("Leg", "Foot", "ToeBase", "Toe_End")
        ]:
            step = h[:, bone] - initial[:, bone]
            j = jacobian(bone, h[:, bone], h)
            length = np.linalg.norm(step, axis=1)
            for axis in range(3):
                add(j[:, axis], -step[:, axis], np.full(n, 0.16))
            above = length > budget - 0.0003
            if above.any():
                direction = step / np.maximum(length[:, None], 1e-10)
                add(np.einsum("ni,nij->nj", direction, j), budget - 0.0003 - length, above * 3.0)
        A = np.stack(J, axis=1)
        At = A.transpose(0, 2, 1)
        normal = At @ A
        normal[:, np.arange(dims), np.arange(dims)] += 0.001
        delta = np.linalg.solve(normal, At @ np.stack(res, axis=1)[:, :, None])[:, :, 0]
        pos += np.clip(delta[:, :3], -0.01, 0.01)
        disp = pos - hips
        pos = hips + disp * np.minimum(
            1.0, budget / np.maximum(np.linalg.norm(disp, axis=1, keepdims=True), 1e-10)
        )
        angles = delta[:, 3:].reshape(n, len(lower), 3)
        angles *= np.minimum(1.0, 0.18 / np.maximum(np.linalg.norm(angles, axis=2, keepdims=True), 1e-10))
        fit[:, lower] = R.quat_mul(R.quat_exp(angles), fit[:, lower])
    fit = footik.rebuild_undriven(T, fit)
    h = sk.fk_heads(T, fit, pos)
    physical = witnesses(shapes, h, R.mat_from_quat(fit))[:, :, 2].min(axis=1)
    actual = sk.sole_points(T, fit, h)
    drift = np.maximum.reduce([(floor[k] - actual[k][:, :, 2]).max(axis=1) for k in floor])
    # Restore any sub-millimetre residual remaining after linearization.
    extra = np.maximum.reduce([np.zeros(n), drift, guard - physical])
    pos[:, 2] += extra
    h[:, :, 2] += extra[:, None]
    permitted = np.linalg.norm(pos - hips, axis=1) <= budget + 0.00001
    improved = np.linalg.norm(h - initial, axis=2).max(axis=1) < moved[frames] - 1e-5
    use = permitted & improved
    q[frames[use]] = fit[use]
    root[frames[use]] = pos[use]


def torso_from_observations(T, q, root, T_wc, direction_c, spans, fps):
    """Restore measured torso elevation, limited to 1 cm at every upper-body joint."""
    heads = sk.fk_heads(T, q, root)
    upper = [
        i
        for i, name in enumerate(T.bones)
        if name not in ("Hips", "Sword") and not any(label in name for label in ("Leg", "Foot", "Toe"))
    ]
    pivot = heads[:, T.idx["Spine"]]
    shoulders = heads[:, T.pair("Arm")].mean(axis=1)
    hips = heads[:, T.pair("UpLeg")].mean(axis=1)
    axis = shoulders - hips
    measured = apply_mat(T_wc[:, :3, :3], direction_c)
    angle = lambda v: np.arctan2(v[:, 2], np.linalg.norm(v[:, :2], axis=1))
    change = angle(measured) - angle(axis)
    reach = np.linalg.norm(heads[:, upper] - pivot[:, None], axis=-1).max(axis=1)
    # Include the tip of the hand/head beyond the last anatomical landmark.
    max_angle = 2 * np.arcsin(0.009 / (2 * np.maximum(reach + 0.13, 0.13)))
    mask = np.zeros(len(q))
    for a, b in spans:
        if not (0 <= a <= b < len(q)):
            raise ValueError("torso observation range outside clip")
        length = np.arange(b - a + 1)
        mask[a : b + 1] = np.minimum(1, np.minimum(length + 1, b - a + 1 - length) / max(1, 0.1 * fps))
    axis_rot = np.cross(axis, [0.0, 0.0, 1.0])
    amount = np.where(np.isfinite(change), np.clip(change, -max_angle, max_angle) * mask, 0)
    turn = R.quat_from_axis_angle(axis_rot, amount)
    result = q.copy()
    result[:, upper] = R.quat_mul(turn[:, None], q[:, upper])
    return result


def project(
    T,
    q,
    root,
    contacts,
    rows,
    *,
    kp2d=None,
    observed=None,
    valid=None,
    fps=30.0,
    params=None,
    pose_before_foot_ik=None,
    continuous=False,
    frame_caps=None,
):
    p = {**DEFAULTS, **(params or {})}
    q0, r0 = np.asarray(q, float), np.asarray(root, float)
    n = len(root)
    if not p["enabled"]:
        return q0, r0, []
    shapes = geometry(T)
    bones = np.array([s[1] for s in shapes])
    heads0 = sk.fk_heads(T, q0, r0)
    mats0 = R.mat_from_quat(q0)
    surface0 = witnesses(shapes, heads0, mats0)
    present = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    rows = (
        validate(rows, n)
        if rows is not None
        else infer_contacts(surface0[:, :, 2], present, kp2d, observed, fps)
    )
    if continuous:
        for row in rows:
            row["temporal_fit"] = True
    q, root = q0.copy(), r0.copy()
    limit = float(p["clearance_m"])
    # First resolve shoes without moving hips. This deals with sole corners
    # outside the legacy heel/ball/toe triangle, including a partly hidden shoe.
    orient_feet(T, q, root, q0, r0, contacts, limit, preserve_sole=p["preserve_sole"])
    h = sk.fk_heads(T, q, root)
    low = witnesses(shapes, h, R.mat_from_quat(q))[:, :, 2]
    active = low.min(axis=1) < limit - 0.0001
    for row in rows:
        active[row["start"] : row["end"] + 1] = True
    if active.any():
        _project_body(T, shapes, bones, q, root, q0, r0, rows, active, contacts, limit, p["iterations"])
        orient_feet(T, q, root, q0, r0, contacts, limit, rows, p["preserve_sole"])
        # A nearly straight leg or a vertex shared by several contacts can exhaust
        # the limb's reach. Translate only the remaining vertical violation.
        low = witnesses(shapes, sk.fk_heads(T, q, root), R.mat_from_quat(q))[:, :, 2].min(axis=1)
        root[:, 2] += np.maximum(limit - low, 0.0)
        _hold_seated_base(T, q, root, rows, shapes, fps)
    _minimise_free_pose(T, shapes, q, root, q0, r0, rows, contacts, limit, p["free_pose_m"])
    _release_hands(T, q, root, q0, r0, rows, fps, limit)
    locks = [
        r
        for side in ("L", "R")
        for r in contacts.get(side, [])
        if r["kind"] == "planted" and r.get("locked", True)
    ]
    for start, stop in release_windows(rows, locks):
        _fit_release_pose(T, q, root, shapes, limit, start, stop)
    finish = [r for r in rows if r.get("standing_finish")]
    if finish:
        start = finish[0]["start"]
        if {r["part"] for r in finish if r["start"] == start} != {"LeftSole", "RightSole"}:
            raise ValueError("The standing finish needs two matching planted sole intervals")
        _standing_finish(T, q, root, q0 if pose_before_foot_ik is None else pose_before_foot_ik, start)
        # Join the already-rising pose to the measured stance without moving
        # a previous support, a hand-release boundary, or either planted shoe.
        before = [r.get("release_end", r["end"]) for r in (*rows, *locks) if r["start"] < start]
        lead = max(1, start - round(0.20 * fps), *before)
        if start - lead >= 2:
            _fit_release_pose(T, q, root, shapes, limit, lead, start)
    if any(row.get("temporal_fit") for row in rows):
        _continuous_support(T, shapes, q, root, q0, r0, rows, contacts, fps)
        if frame_caps is not None:
            from .contact_quality import LANDMARKS, match_frame_envelope

            match_frame_envelope(
                q,
                root,
                lambda rotation, position: sk.fk_heads(T, rotation, position),
                [T.idx[b] for b in LANDMARKS],
                frame_caps,
            )
            for row in rows:
                row["match_frame_acceleration"] = True
    return R.hemisphere(footik.rebuild_undriven(T, q)), root, rows


def _continuous_support(T, shapes, q, root, reference, source_root, rows, contacts, fps):
    from .temporal_contacts import fit, smooth_track, support_envelope

    def evaluate(rot, pos):
        h, mat = sk.fk_heads(T, rot, pos), R.mat_from_quat(rot)
        return h, mat, witnesses(shapes, h, mat)

    n = len(root)
    frames = np.arange(n)
    support = []
    for row in rows:
        mask = (frames >= row["start"]) & (frames <= row["end"])
        support.append(
            (
                np.array(PARTS[row["part"]]),
                T.idx[row["bone"]],
                np.array(row["local"]),
                np.r_[row["anchor_xy"], 0.0],
                mask,
                row["mode"],
            )
        )
    h, mat, _ = evaluate(q, root)
    for k, side in enumerate(("Left", "Right")):
        for row in contacts.get(side[0], []):
            if row["kind"] != "planted" or not row.get("locked", True):
                continue
            mask = (frames >= row["start"]) & (frames <= row["end"])
            for r in rows:
                if r["part"] == side + "Sole":
                    mask &= (frames < r["start"]) | (frames > r["end"])
            if not mask.any():
                continue
            bone = T.idx[side + "Foot"]
            local = footik._point_local(T, k, row.get("point", "mid"))
            xyz = h[:, bone] + apply_mat(mat[:, bone], local)
            support.append(([], bone, local, np.median(xyz[mask], axis=0), mask, "foot"))
    landmarks = [T.idx[b] for b in ("Hips", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot")]
    legs = [
        (T.parent[T.idx[s + b]], T.idx[s + b], T.idx[s + c])
        for s in ("Left", "Right")
        for b, c in (("UpLeg", "Leg"), ("Leg", "Foot"))
    ]
    arguments = (
        q,
        root,
        T.parent,
        evaluate,
        np.array([s[1] for s in shapes]),
        support,
        2,
        landmarks,
        legs,
        reference,
        fps,
    )
    finish = any(r.get("standing_finish") for r in rows)
    fit(*arguments, preserve_finish=finish)
    h, mat, skin = evaluate(q, root)
    needs_polish = False
    for group, bone, local, anchor, mask, mode in support:
        if len(group) and np.abs(skin[mask][:, group, 2].min(axis=1)).max() > 0.018:
            needs_polish = True
        if mode == "fixed":
            point = h[mask, bone] + apply_mat(mat[mask, bone], local)
            if np.linalg.norm(point[:, None, :2] - point[None, :, :2], axis=2).max() > 0.018:
                needs_polish = True
    if needs_polish:
        fit(*arguments, preserve_finish=finish, contact_weight=90.0, iterations=10)

    # Small free-limb corrections such as a shoe roll can reorder the two
    # samples straddling P95. Preserve the pre-contact acceleration budget.
    def p95(positions):
        return np.percentile(np.linalg.norm(np.diff(positions[:, landmarks], n=2, axis=0), axis=2), 95)

    if len(root) >= 3 and p95(sk.fk_heads(T, q, root)) > p95(sk.fk_heads(T, reference, source_root)):
        planted = np.zeros(n, bool)
        for _, _, _, _, mask, mode in support:
            if mode != "foot":
                planted |= mask
        amplitude = 0.015 * (1 - support_envelope(planted, max(4, round(0.20 * fps))))
        signed = R.hemisphere(q)
        q[:] = R.quat_normalize(signed + amplitude[:, None, None] * (smooth_track(signed, 0.9) - signed))
        root += amplitude[:, None] * (smooth_track(root, 0.9) - root)
    # Correct finite-iteration sole residuals with a broad, one-sided height curve.
    # Every frame receives at least its own clearance without an isolated root key.
    skin = evaluate(q, root)[2]
    low = skin[:, :, 2].min(axis=1)
    required = np.maximum(-0.016 - low, 0.0)
    distance = frames[:, None] - frames
    lift = np.max(required[None, :] * np.exp(-0.5 * (distance / max(1.0, 0.065 * fps)) ** 2), axis=1)
    for group, _, _, _, mask, _ in support:
        if len(group):
            high = skin[mask][:, group, 2].min(axis=1)
            lift[mask] = np.minimum(lift[mask], np.maximum(0.018 - high, -0.018 - low[mask]))
    root[:, 2] += np.maximum(lift, 0.0)


def _standing_finish(T, q, root, observed_pose, start):
    """Keep both soles planted and recover the observed knee extension while the hips rise."""
    tail = slice(start, None)
    measured = sk.fk_heads(T, observed_pose[tail], np.zeros_like(root[tail]))
    held = sk.fk_heads(T, q[tail], root[tail])
    hips, ankles = list(T.pair("UpLeg")), list(T.pair("Foot"))
    reach = np.linalg.norm(measured[:, hips] - measured[:, ankles], axis=2)
    # With each ankle fixed, each measured reach constrains the pelvis to a sphere.
    # Take the minimum-length correction for the two constraints together.
    centers = held[:, ankles] - (held[:, hips] - root[tail, None])
    pos = root[tail].copy()
    for _ in range(12):
        leg = pos[:, None] - centers
        distance = np.linalg.norm(leg, axis=2)
        jac = leg / np.maximum(distance[:, :, None], 1e-9)
        weights = np.linalg.solve(
            jac @ jac.transpose(0, 2, 1) + 0.001 * np.eye(2), (reach - distance)[:, :, None]
        )
        step = (jac.transpose(0, 2, 1) @ weights)[:, :, 0]
        pos += step * np.minimum(1.0, 0.06 / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9))
    delta = pos - root[tail]
    root[tail] = pos
    mats = R.mat_from_quat(q[tail])
    for side in ("Left", "Right"):
        hip, knee, ankle = [T.idx[side + name] for name in ("UpLeg", "Leg", "Foot")]
        base, target = held[:, hip] + delta, held[:, ankle]
        pole = measured[:, knee] - measured[:, hip]
        bend, _ = ik.two_bone_ik(base, target, T.length[hip], T.length[knee], pole)
        q[tail, hip] = R.quat_from_mat(footik._swing(mats[:, hip], bend - base))
        q[tail, knee] = R.quat_from_mat(footik._swing(mats[:, knee], target - bend))


def release_windows(rows, locks=()):
    """Use only free frames after a reviewed hand support. Both boundary poses stay pinned."""
    requests = {}
    for row in rows:
        if "release_end" in row:
            start, stop = row["end"], row["release_end"]
            requests[start] = min(stop, requests.get(start, stop))
    for start, stop in sorted(requests.items()):
        supports = [r["start"] for r in (*rows, *locks) if r["end"] > start and r["start"] < stop]
        stop = min([stop, *supports])
        if stop >= start + 2:
            yield start, stop


def fit_release_curve(values, start, stop):
    """Fit free samples to their track with a squared second-difference penalty.

    The two fixed samples at each seam supply its measured incoming/outgoing velocity.
    """
    block = np.asarray(values[start - 1 : stop + 2], float)
    differences = np.diff(np.eye(len(block)), n=2, axis=0)
    differences[[0, -1]] *= 1.5
    normal = np.eye(len(block)) + 24.0 * differences.T @ differences
    free = np.arange(2, len(block) - 2)
    fixed = [0, 1, len(block) - 2, len(block) - 1]
    samples = block.reshape(len(block), -1)
    rhs = samples[free] - normal[np.ix_(free, fixed)] @ samples[fixed]
    return np.linalg.solve(normal[np.ix_(free, free)], rhs).reshape((-1, *block.shape[1:]))


def _fit_release_pose(T, q, root, shapes, limit, start, stop):
    # Releasing a support also releases its pelvis/shoulder correction. An arm alone
    # cannot reach a smooth wrist target if its shoulder jumps on the first free frame.
    free = slice(start + 1, stop)
    targets = fit_release_curve(sk.fk_heads(T, q, root), start, stop)
    root[free] = targets[:, 0]
    q[free] = R.quat_normalize(fit_release_curve(R.hemisphere(q), start, stop))
    mats = R.mat_from_quat(q[free])
    heads = sk.fk_heads(T, q[free], root[free])
    for side in ("Left", "Right"):
        for chain in (("Arm", "ForeArm", "Hand"), ("UpLeg", "Leg", "Foot")):
            upper, lower, tip = [T.idx[side + name] for name in chain]
            if chain[-1] == "Hand":
                corners = shapes[PARTS[side + "Hand"][0]][3]
                offset = (mats[:, tip, 2] @ corners.T).min(axis=1)
            else:
                offset = sole_offset(T, side, mats[:, tip], mats[:, T.idx[side + "ToeBase"]])
            aim = targets[:, tip].copy()
            aim[:, 2] = np.maximum(aim[:, 2], limit + 0.003 - offset)
            base = heads[:, upper]
            bend, _ = ik.two_bone_ik(base, aim, T.length[upper], T.length[lower], targets[:, lower] - base)
            end, _ = ik.clamp_target(base, aim, T.length[upper], T.length[lower])
            q[free, upper] = R.quat_from_mat(footik._swing(mats[:, upper], bend - base))
            q[free, lower] = R.quat_from_mat(footik._swing(mats[:, lower], end - bend))
    skin = witnesses(shapes, sk.fk_heads(T, q[free], root[free]), R.mat_from_quat(q[free]))
    root[free, 2] += np.maximum(limit - skin[:, :, 2].min(axis=1), 0.0)


def _release_hands(T, q, root, q0, r0, rows, fps, limit):
    """Ease an abrupt return to an observed hand track after both palms lift."""
    endings = {row["end"] for row in rows if row["part"] == "LeftHand"} & {
        row["end"] for row in rows if row["part"] == "RightHand"
    }
    for end in endings:
        stop = min(len(root) - 1, end + max(3, round(0.20 * fps)))
        if stop - end < 3 or any(row["start"] <= stop and row["end"] > end for row in rows):
            continue
        hands = T.pair("Hand")
        before = sk.fk_heads(T, q0[end : end + 2], r0[end : end + 2])[:, hands]
        held = sk.fk_heads(T, q[end : end + 1], root[end : end + 1])[0, hands]
        excess = np.linalg.norm(before[1] - held, axis=1) - np.linalg.norm(before[1] - before[0], axis=1)
        if excess.max() < 0.22:
            continue
        frame = np.arange(end + 1, stop)
        u = (frame - end) / (stop - end)
        heads = sk.fk_heads(T, q, root)
        mats = R.mat_from_quat(q[frame])
        for k, side in enumerate(("Left", "Right")):
            arm, fore, hand = [T.idx[side + s] for s in ("Arm", "ForeArm", "Hand")]
            shoulder, elbow = heads[frame, arm], heads[frame, fore]
            target = (1 - u[:, None]) * held[k] + u[:, None] * heads[stop, hand]
            hand_q = R.slerp(q[end, hand], q[stop, hand], u)
            surface = geometry(T)[PARTS[side + "Hand"][0]]
            finger = surface[3]
            if surface[2] == "pts":
                tip = (R.mat_from_quat(hand_q)[:, 2] @ finger.T).min(axis=1)
                target[:, 2] = np.maximum(target[:, 2], limit - tip)
            joint, _ = ik.two_bone_ik(shoulder, target, T.length[arm], T.length[fore], elbow - shoulder)
            wrist, _ = ik.clamp_target(shoulder, target, T.length[arm], T.length[fore])
            q[frame, arm] = R.quat_from_mat(footik._swing(mats[:, arm], joint - shoulder))
            q[frame, fore] = R.quat_from_mat(footik._swing(mats[:, fore], wrist - joint))
            q[frame, hand] = hand_q


def _hold_seated_base(T, q, root, rows, shapes, fps):
    """Three simultaneous stationary supports define a resting lower-body pose.

    Select one reachable pose from the solved interval. This keeps its planted
    feet and thighs together when the monocular estimate alternates knee bends.
    """
    lower = [T.idx["Hips"]] + [
        T.idx[s + b] for s in ("Left", "Right") for b in ("UpLeg", "Leg", "Foot", "ToeBase")
    ]
    for row in rows:
        if row["part"] != "Hips" or row["mode"] != "fixed":
            continue
        a, b = row["start"], row["end"]
        parts = {r["part"] for r in rows if r["mode"] == "fixed" and r["start"] <= a and b <= r["end"]}
        if not {"LeftUpLeg", "RightUpLeg"} <= parts or b - a + 1 < 0.4 * fps:
            continue
        fr = slice(a, b + 1)
        h = sk.fk_heads(T, q[fr], root[fr])
        pts = witnesses(shapes, h, R.mat_from_quat(q[fr]))
        err = np.max([np.abs(pts[:, PARTS[k], 2].min(axis=1)) for k in parts], axis=0)
        ankle = h[:, T.pair("Foot")]
        shape_error = np.linalg.norm(ankle - np.median(ankle, axis=0), axis=2).sum(axis=1)
        key = a + int(np.argmin(shape_error + 8 * err))
        root[fr] = root[key]
        q[a : b + 1, lower] = q[key, lower]


def stationary_tail(root, start, end):
    # A monocular camera pan can look like several metres of root travel
    # while the same skin points rest on the ground up to the end of the take.
    return (
        end == len(root) - 1 and np.linalg.norm(np.median(root[start:, :2], axis=0) - root[start, :2]) > 0.30
    )


def _project_body(T, shapes, bones, q, root, q0, r0, rows, active, contacts, limit, iterations):
    frames = np.flatnonzero(active)
    n = len(frames)
    qref, rref = q[frames].copy(), root[frames].copy()
    rot, pos = qref.copy(), rref.copy()
    H0 = sk.fk_heads(T, q0, r0)
    M0 = R.mat_from_quat(q0)
    start = witnesses(shapes, H0, M0)
    supports = []
    for row in rows:
        a, b = row["start"], row["end"]
        group = np.asarray(PARTS[row["part"]])
        pick = group[np.argmin(start[a : b + 1, group, 2].min(axis=0))]
        bone = bones[pick]
        world = start[a : b + 1, pick] - H0[a : b + 1, bone]
        loc = np.median(apply_mat(M0[a : b + 1, bone].transpose(0, 2, 1), world), axis=0)
        pin = np.median(H0[a : b + 1, bone] + apply_mat(M0[a : b + 1, bone], loc), axis=0)
        if row["mode"] == "fixed" and stationary_tail(r0, a, b):
            pin = H0[a, bone] + M0[a, bone] @ loc
        row.update(bone=T.bones[bone], local=loc.tolist(), anchor_xy=pin[:2].tolist())
        supports.append((group, bone, loc, pin, (frames >= a) & (frames <= b), row["mode"]))
    # Both hands form one support base. Translate all concurrent anchors by
    # the same amount to meet the incoming palm without changing their reach.
    hand_rows = [i for i, row in enumerate(rows) if row["mode"] == "fixed" and row["part"].endswith("Hand")]
    for i in sorted(hand_rows, key=lambda j: rows[j]["start"]):
        first = rows[i]
        paired = [
            j
            for j in hand_rows
            if rows[j]["part"] != first["part"] and first["start"] <= rows[j]["start"] <= first["end"]
        ]
        if not paired:
            continue
        a = first["start"]
        b = max(first["end"], max(rows[j]["end"] for j in paired))
        _, bone, loc, pin, _, _ = supports[i]
        shift = (H0[a, bone] + M0[a, bone] @ loc - pin)[:2].copy()
        for j, row in enumerate(rows):
            if row["start"] >= a and row["end"] <= b:
                supports[j][3][:2] += shift
                row["anchor_xy"] = supports[j][3][:2].tolist()
        break
    foot_targets = []
    sole = sk.sole_points(T, q0, H0)
    for k, side in enumerate("LR"):
        for row in contacts.get(side, []):
            if row["kind"] != "planted" or not row.get("locked", True):
                continue
            a, b = row["start"], row["end"]
            mask = (frames >= a) & (frames <= b)
            for body in rows:
                if body["part"] == ("Left" if k == 0 else "Right") + "Sole":
                    mask &= (frames < body["start"]) | (frames > body["end"])
            if not mask.any():
                continue
            name = row.get("point", "mid")
            xyz = 0.5 * (sole["heel"][:, k] + sole["ball"][:, k]) if name == "mid" else sole[name][:, k]
            foot_targets.append(
                (T.pair("Foot")[k], footik._point_local(T, k, name), np.median(xyz[a : b + 1], axis=0), mask)
            )

    count = 3 + 3 * T.n
    # Independent world rotations preserve the orientation of an untouched descendant.
    # The derivative of an ancestor rotation is just its outgoing bone offset.
    parents = {}
    for bone in range(T.n):
        path = []
        child = bone
        while T.parent[child] >= 0:
            parent = T.parent[child]
            path.append((parent, child))
            child = parent
        parents[bone] = path
    reg = np.full(count, 0.019)
    reg[:3] = [0.065, 0.065, 0.021]
    reg[3:6] = 0.040
    axes = np.eye(3)
    for step in range(iterations):
        H = sk.fk_heads(T, rot, pos)
        M = R.mat_from_quat(rot)
        surf = witnesses(shapes, H, M)
        J, residual = [], []

        def add(bone, xyz, axis, error, weight):
            if not np.any(weight):
                return
            row = np.zeros((n, count))
            row[:, axis] = 1.0
            for parent, child in parents[bone]:
                j = 3 + 3 * parent
                row[:, j : j + 3] = np.cross(H[:, child] - H[:, parent], axes[axis])
            j = 3 + 3 * bone
            row[:, j : j + 3] = np.cross(xyz - H[:, bone], axes[axis])
            J.append(row * weight[:, None])
            residual.append(np.clip(error, -0.20, 0.20) * weight)

        for j, bone in enumerate(bones):
            z = surf[:, j, 2]
            add(bone, surf[:, j], 2, limit - z, (z < limit) * 1.5)
        for group, bone, loc, pin, mask, mode in supports:
            chosen = group[np.argmin(surf[:, group, 2], axis=1)]
            for j in group:
                add(bones[j], surf[:, j], 2, -surf[:, j, 2], mask * (chosen == j) * 2.0)
            if mode == "fixed":
                xyz = H[:, bone] + apply_mat(M[:, bone], loc)
                for axis in (0, 1):
                    add(bone, xyz, axis, pin[axis] - xyz[:, axis], mask * 1.7)
        for bone, loc, pin, mask in foot_targets:
            xyz = H[:, bone] + apply_mat(M[:, bone], loc)
            for axis in range(3):
                add(bone, xyz, axis, pin[axis] - xyz[:, axis], mask * 2.5)
        if not J:
            break
        jac = np.stack(J, axis=1)
        err = np.stack(residual, axis=1)
        jt = jac.transpose(0, 2, 1)
        normal = jt @ jac
        diag = np.arange(count)
        normal[:, diag, diag] += reg**2 + 0.0005
        prior = np.concatenate(
            [rref - pos, R.quat_log(R.quat_mul(qref, R.quat_inv(rot))).reshape(n, -1)], axis=1
        )
        rhs = (jt @ err[:, :, None])[:, :, 0] + reg**2 * prior
        delta = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        pos += np.clip(delta[:, :3], -0.065, 0.065)
        angles = delta[:, 3:].reshape(n, T.n, 3)
        angles *= np.minimum(1.0, 0.24 / np.maximum(np.linalg.norm(angles, axis=2, keepdims=True), 1e-9))
        rot = R.quat_normalize(R.quat_mul(R.quat_exp(angles), rot))
        if np.max(np.abs(delta)) < 2e-5:
            break
    q[frames], root[frames] = rot, pos

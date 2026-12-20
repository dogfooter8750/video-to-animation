# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Fit one continuous rigid skeleton to a track and its reviewed material contacts."""

import numpy as np

from ..core import rot as R


def smooth_track(values, radius, *, padding="edge"):
    half = max(1, int(np.ceil(3 * radius)))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / radius) ** 2)
    padded = np.pad(values, [(half, half)] + [(0, 0)] * (values.ndim - 1), mode=padding)
    return sum(w * padded[i : i + len(values)] for i, w in enumerate(kernel / kernel.sum()))


def support_envelope(mask, frames):
    """Cubic lead-in and release, with full support on every annotated exposure."""
    on = np.flatnonzero(mask)
    if not len(on):
        return np.zeros(len(mask))
    distance = np.min(np.abs(np.arange(len(mask))[:, None] - on), axis=1)
    u = np.clip(1.0 - distance / frames, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def cross_matrix(v):
    """Map a world-axis rotation increment to displacement of the offset v."""
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, z, -y, -z, zero, x, y, -x, zero), -1).reshape((*v.shape[:-1], 3, 3))


def solve_banded(diagonal, adjacent, skip, rhs):
    """Eliminate two neighbouring frame blocks. The matrix is symmetric positive definite."""
    n, width = rhs.shape
    for i in range(n):
        blocks = [rhs[i, :, None]]
        if i + 1 < n:
            blocks.append(adjacent[i])
        if i + 2 < n:
            blocks.append(skip[i])
        result = np.linalg.solve(diagonal[i], np.concatenate(blocks, axis=1))
        rhs[i] = result[:, 0]
        if i + 1 < n:
            left = adjacent[i].T.copy()
            adjacent[i] = result[:, 1 : 1 + width]
            diagonal[i + 1] -= left @ adjacent[i]
            rhs[i + 1] -= left @ rhs[i]
        if i + 2 < n:
            far = skip[i].T.copy()
            skip[i] = result[:, 1 + width :]
            adjacent[i + 1] -= left @ skip[i]
            diagonal[i + 2] -= far @ skip[i]
            rhs[i + 2] -= far @ rhs[i]
    for i in range(n - 2, -1, -1):
        rhs[i] -= adjacent[i] @ rhs[i + 1]
        if i + 2 < n:
            rhs[i] -= skip[i] @ rhs[i + 2]
    return rhs


def fit(
    q,
    root,
    parents,
    evaluate,
    pieces,
    supports,
    up,
    landmarks,
    legs,
    twist_reference,
    fps,
    clearance=-0.010,
    iterations=14,
    preserve_finish=False,
    contact_weight=35.0,
    knee_targets=(),
):
    """Simultaneously fit all frames. Supports use deformed surface heights and fixed material XY.

    evaluate(q, root) returns world joints, rotations and the lowest point of every skin piece.
    The acceleration term couples five blocks in the normal equations, including both sides of
    contact boundaries. Parent-relative axial corrections cost more than ordinary limb swings.
    """
    n, count = q.shape[:2]
    if n < 3:
        return
    dim = 3 * (count + 1)
    frames = np.arange(n)
    axes = [k for k in range(3) if k != up]
    initial_q, initial_r = q.copy(), root.copy()
    source_h, _, source_surface = evaluate(q, root)
    reviewed = np.zeros(n, bool)
    for _, _, _, _, mask, mode in supports:
        if mode != "foot":
            reviewed |= mask
    for _, _, _, _, weights in knee_targets:
        reviewed |= weights > 0
    reviewed |= source_surface[:, :, up].min(axis=1) < -0.020
    influence = support_envelope(reviewed, max(6, round(0.40 * fps)))
    fidelity = 1 + 60 * (1 - influence) ** 3
    if preserve_finish:
        fidelity[-2:] = np.maximum(fidelity[-2:], 8.0)
    radius = max(0.8, fps * 0.055)
    target = source_h + influence[:, None, None] * (smooth_track(source_h, radius) - source_h)
    signed_q = R.hemisphere(initial_q)
    target_q = R.quat_normalize(
        signed_q + influence[:, None, None] * (smooth_track(signed_q, radius) - signed_q)
    )
    change_weights = np.r_[[3.0] * 3, [0.26] * (dim - 3)]
    change_normal = np.diag(change_weights**2)
    pose_weights = np.full(dim, 0.13)
    pose_weights[:3] = 0.42
    pose_weights[3:6] = 0.24
    twist_pairs = []
    for parent, bone, child in legs:
        relative = R.quat_mul(R.quat_inv(twist_reference[:, parent]), twist_reference[:, bone])
        twist_pairs.append((parent, bone, child, relative))

    for iteration in range(iterations):
        h, mat, surface = evaluate(q, root)
        jac = np.zeros((n, count, 3, dim))
        jac[:, 0, :, :3] = np.eye(3)
        for bone in range(1, count):
            parent = parents[bone]
            jac[:, bone] = jac[:, parent]
            base = 3 + 3 * parent
            jac[:, bone, :, base : base + 3] = cross_matrix(h[:, bone] - h[:, parent])
        jr, errors = [], []

        def point_constraint(bone, point, axis, error, weight):
            if not np.any(weight):
                return
            bone = np.broadcast_to(bone, (n,))
            j = jac[frames, bone, axis].copy()
            columns = 3 + bone[:, None] * 3 + np.arange(3)
            j[frames[:, None], columns] += cross_matrix(point - h[frames, bone])[:, axis]
            jr.append(j * weight[:, None])
            errors.append(error * weight)

        for g, bone in enumerate(pieces):
            z = surface[:, g, up]
            point_constraint(bone, surface[:, g], up, clearance - z, 22.0 * (z < clearance))
        for group, bone, local, anchor, mask, mode in supports:
            # A light approach term starts outside the full-strength contact interval.
            lead = support_envelope(mask, max(3, round(fps * 0.20)))
            weight = contact_weight * mask + 0.65 * (lead - mask.astype(float))
            if len(group):
                chosen = group[surface[:, group, up].argmin(axis=1)]
                point = surface[frames, chosen]
                point_constraint(pieces[chosen], point, up, -point[:, up], weight)
            if mode in ("fixed", "foot"):
                point = h[:, bone] + np.einsum("nij,j->ni", mat[:, bone], local)
                for axis in range(3) if mode == "foot" else axes:
                    point_constraint(bone, point, axis, anchor[axis] - point[:, axis], weight)
        for parent, bone, child, ref_local in twist_pairs:
            axis = h[:, child] - h[:, bone]
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
            desired = R.quat_mul(q[:, parent], ref_local)
            world_error = R.quat_log(R.quat_mul(desired, R.quat_inv(q[:, bone])))
            j = np.zeros((n, dim))
            j[:, 3 + 3 * bone : 6 + 3 * bone] = axis
            j[:, 3 + 3 * parent : 6 + 3 * parent] = -axis
            jr.append(2.5 * j)
            errors.append(2.5 * np.sum(world_error * axis, axis=1))
        for hip, knee, ankle, target_angle, weight in knee_targets:
            thigh = h[:, hip] - h[:, knee]
            shin = h[:, ankle] - h[:, knee]
            thigh /= np.maximum(np.linalg.norm(thigh, axis=1, keepdims=True), 1e-9)
            shin /= np.maximum(np.linalg.norm(shin, axis=1, keepdims=True), 1e-9)
            normal = np.cross(thigh, shin)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            bend = np.arccos(np.clip(np.sum(thigh * shin, axis=1), -1.0, 1.0))
            j = np.zeros((n, dim))
            j[:, 3 + 3 * hip : 6 + 3 * hip] = -normal
            j[:, 3 + 3 * knee : 6 + 3 * knee] = normal
            jr.append(j * weight[:, None])
            errors.append((target_angle - bend) * weight)
        contact = np.stack(jr, axis=1)
        positions = jac.reshape(n, -1, dim)
        markers = jac[:, landmarks].reshape(n, -1, dim)
        smoothness = (4.8 * (fps / 25.0) ** 2) ** 2
        pose_prior = np.concatenate(
            (initial_r - root, R.quat_log(R.quat_mul(target_q, R.quat_inv(q))).reshape(n, -1)), axis=1
        )
        angle_velocity = R.quat_log(R.quat_mul(q[1:], R.quat_inv(q[:-1])))
        rate_error = np.concatenate(
            (3.0 * np.diff(root, n=2, axis=0), 0.26 * np.diff(angle_velocity, axis=0).reshape(n - 2, -1)),
            axis=1,
        )
        ct, pt, mt = (a.transpose(0, 2, 1) for a in (contact, positions, markers))
        normal = (
            ct @ contact
            + pt @ positions
            + fidelity[:, None, None] ** 2 * np.diag(pose_weights**2)
            + 0.055**2 * np.eye(dim)
        )
        rhs = (ct @ np.stack(errors, axis=1)[:, :, None] + pt @ (target - h).reshape(n, -1, 1))[:, :, 0]
        rhs += pose_prior * pose_weights**2 * fidelity[:, None] ** 2
        diagonal_counts = np.zeros(n)
        adjacent_counts = np.zeros(n - 1)
        accel = (
            np.diff(h[:, landmarks], n=2, axis=0)
            - (1 - influence[1:-1, None, None]) * np.diff(source_h[:, landmarks], n=2, axis=0)
        ).reshape(n - 2, -1, 1)
        original_velocity = R.quat_log(R.quat_mul(initial_q[1:], R.quat_inv(initial_q[:-1])))
        rate_error -= (1 - influence[1:-1, None]) * np.concatenate(
            (
                3.0 * np.diff(initial_r, n=2, axis=0),
                0.26 * np.diff(original_velocity, axis=0).reshape(n - 2, -1),
            ),
            axis=1,
        )
        for j, coeff in enumerate((1.0, -2.0, 1.0)):
            here = slice(j, j + n - 2)
            diagonal_counts[here] += coeff**2
            rhs[here] -= coeff * (smoothness * (mt[here] @ accel)[:, :, 0] + rate_error * change_weights)
        adjacent_counts[:-1] -= 2.0
        adjacent_counts[1:] -= 2.0
        normal += diagonal_counts[:, None, None] * (smoothness * (mt @ markers) + change_normal)
        adjacent = adjacent_counts[:, None, None] * (smoothness * (mt[:-1] @ markers[1:]) + change_normal)
        skip = smoothness * (mt[:-2] @ markers[2:]) + change_normal
        step = solve_banded(normal, adjacent, skip, rhs)
        angles = step[:, 3:].reshape(n, count, 3)
        # Use one trust step per frame so translation and rotation remain compatible.
        ratio = np.minimum(1.0, 0.24 / np.maximum(np.linalg.norm(angles, axis=-1).max(axis=1), 1e-8))
        ratio = np.minimum(ratio, 0.09 / np.maximum(np.linalg.norm(step[:, :3], axis=1), 1e-8))
        root += step[:, :3] * ratio[:, None]
        q[:] = R.quat_normalize(R.quat_mul(R.quat_exp(angles * ratio[:, None, None]), q))
        if iteration >= 4 and np.max(np.abs(step)) < 5e-4:
            break

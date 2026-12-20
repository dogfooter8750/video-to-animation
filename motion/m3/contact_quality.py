# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Native-frame continuity measurements for reviewed contact clips, in centimetres."""

import numpy as np
from ..core import rot


LANDMARKS = ("Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")


def acceleration(track):
    track = np.asarray(track, dtype=float)
    if (
        track.ndim != 3
        or track.shape[1:] != (len(LANDMARKS), 3)
        or len(track) < 3
        or not np.isfinite(track).all()
    ):
        raise ValueError("Expected a finite native-frame track for six world-space joints")
    return 100 * np.linalg.norm(np.diff(track, n=2, axis=0), axis=2)


def compare(previous, candidate):
    if len(candidate) < len(previous):
        raise ValueError("The candidate ends before the reviewed reference")
    old, new = acceleration(previous), acceleration(candidate)
    shared = new[: len(old)]
    p95 = lambda a: float(np.percentile(a, 95))
    return dict(
        previousP95=p95(old),
        sharedP95=p95(shared),
        fullP95=p95(new),
        previousByJoint=np.percentile(old, 95, axis=0).tolist(),
        fullByJoint=np.percentile(new, 95, axis=0).tolist(),
        previousFrames=old.tolist(),
        candidateFrames=new.tolist(),
    )


def assert_no_regression(result):
    # Allow only roundoff from serializing the native Unity single-precision pose.
    for key in ("sharedP95", "fullP95"):
        if result[key] > result["previousP95"] + 0.0001:
            raise ValueError(
                f"Contact acceleration regressed: {key} {result[key]:.2f}, reference {result['previousP95']:.2f}"
            )


def match_frame_envelope(q, root, heads, landmarks, reference_max_cm):
    """Remove isolated excess acceleration using the adjacent native poses on SO(3).

    Only offending centers move. The reference supplies magnitudes, never poses,
    and an extended tail has no artificial cap after the original ends.
    """
    reference = np.asarray(reference_max_cm, dtype=float)
    if (
        reference.ndim != 1
        or len(reference) > len(root) - 2
        or not np.isfinite(reference).all()
        or np.any(reference < 0)
    ):
        raise ValueError("Invalid native-frame acceleration reference")
    budget = np.full(len(root) - 2, np.inf)
    budget[: len(reference)] = 0.96 * reference
    for _ in range(90):
        measured = acceleration(heads(q, root)[:, landmarks]).max(axis=1)
        if np.all(measured <= budget + 0.001):
            break
        weight = np.clip(0.72 * (1 - budget / np.maximum(measured, 0.0001)), 0, 0.5)
        center = rot.quat_inv(q[1:-1])
        midpoint = 0.5 * (
            rot.quat_log(rot.quat_mul(q[:-2], center)) + rot.quat_log(rot.quat_mul(q[2:], center))
        )
        q[1:-1] = rot.quat_normalize(rot.quat_mul(rot.quat_exp(weight[:, None, None] * midpoint), q[1:-1]))
        root[1:-1] += 0.5 * weight[:, None] * np.diff(root, n=2, axis=0)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A locked heel must not turn a tiny trajectory error into a large foot roll."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from motion.core import rot, skeleton
from motion.m3 import body_floor, contacts, footik, trajectory


def _heel_lock():
    target = skeleton.load_target()
    n = 160
    q, root = skeleton.rest_pose(target, (n,))
    foot, toe = target.i("RightFoot"), target.i("RightToeBase")
    # Raise the toes and roll the shoe onto one edge. The heel stays on the floor.
    tilt = rot.quat_mul(rot.quat_from_axis_angle([1, 0, 0], -.25),
                        rot.quat_from_axis_angle([0, 1, 0], .53))
    q[:, [foot, toe]] = rot.quat_mul(tilt, q[:, [foot, toe]])
    root[:, 2] -= .05
    root[:, 0] += .02 * np.sin(.1 * np.arange(n))
    mask = np.zeros((n, 2), bool)
    mask[:, 1] = True
    rows = {"L": [], "R": [dict(start=0, end=n - 1, kind="planted", point="heel")]}
    pins = contacts.Contacts(mask, mask, rows, [])
    heel = skeleton.sole_points(target, q, skeleton.fk_heads(target, q, root))["heel"]
    ray = root + [0, 3, 0]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    root, _, _ = trajectory.solve_root(root, ray, heel - root[:, None], pins, [], np.ones(n), 60, 1)
    pose, root, _ = footik.lock_feet(target, q, root, pins)
    limit = body_floor.DEFAULTS["clearance_m"]
    q = body_floor.orient_feet(target, pose.copy(), root, pose, root, rows, limit)
    heads = skeleton.fk_heads(target, q, root)
    # Check the minimum correction even on BLAS builds with identical solve results.
    low = heads[:, foot, 2] + body_floor.sole_offset(
        target, "Right", rot.mat_from_quat(q[:, foot]), rot.mat_from_quat(q[:, toe]))
    np.testing.assert_allclose(low, limit, atol=1e-5, rtol=0)
    np.testing.assert_allclose(skeleton.sole_points(target, q, heads)["heel"][:, 1, 2], 0, atol=1e-9)
    return np.concatenate((heads, q), axis=-1)


def test_heel_lock_across_blas_threads(tmp_path):
    # BLAS reads its environment when NumPy loads. Start a fresh interpreter for each setting.
    here = Path(__file__).resolve()
    results = []
    for count in ("1", "2", "4", "8", "12"):
        env = dict(os.environ, PYTHONPATH=str(here.parents[1]), OPENBLAS_NUM_THREADS=count,
                   OMP_NUM_THREADS=count, MKL_NUM_THREADS=count)
        output = tmp_path / f"pose-{count}.npy"
        subprocess.run([sys.executable, "-B", str(here), str(output)], env=env, check=True)
        results.append(np.load(output, allow_pickle=False))
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], atol=1e-8, rtol=0)


if __name__ == "__main__":
    np.save(sys.argv[1], _heel_lock())

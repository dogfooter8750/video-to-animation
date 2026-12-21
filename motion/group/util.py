# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Small numpy-only helpers. The interface environment ships numpy and OpenCV but not SciPy."""
from __future__ import annotations

import numpy as np


def gauss(x, sigma, axis=0):
    """Gaussian smoothing along one axis, repeating the edge values."""
    x = np.asarray(x, dtype=np.float64)
    if sigma <= 0 or x.shape[axis] < 2:
        return x.copy()
    radius = max(1, int(np.ceil(4 * sigma)))
    t = np.arange(-radius, radius + 1)
    k = np.exp(-.5 * (t / sigma) ** 2)
    k /= k.sum()
    moved = np.moveaxis(x, axis, 0)
    pad = np.concatenate([np.repeat(moved[:1], radius, 0), moved, np.repeat(moved[-1:], radius, 0)], 0)
    out = np.zeros_like(moved)
    for i, w in enumerate(k):
        out += w * pad[i:i + len(moved)]
    return np.moveaxis(out, 0, axis)


def _windows(x, size):
    size = max(1, int(size) | 1)
    r = size // 2
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    return np.stack([pad[i:i + len(x)] for i in range(size)], 0)


def median(x, size):
    x = np.asarray(x, dtype=np.float64)
    return np.median(_windows(x, size), axis=0) if len(x) else x.copy()


def running_max(x, size):
    x = np.asarray(x, dtype=np.float64)
    return _windows(x, size).max(axis=0) if len(x) else x.copy()


def spans(mask):
    """Inclusive [start, end] pairs of the true runs of a boolean vector."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(a), int(b - 1)] for a, b in edges.reshape(-1, 2)]


def fill(values, ok):
    """Linear interpolation of a [n] or [n,k] array over the frames where `ok` is false."""
    values = np.asarray(values, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    n = len(values)
    idx = np.arange(n)
    if not ok.any():
        return np.zeros_like(values)
    if values.ndim == 1:
        return np.interp(idx, idx[ok], values[ok])
    return np.stack([np.interp(idx, idx[ok], values[ok, k]) for k in range(values.shape[1])], axis=1)

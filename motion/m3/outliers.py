# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""튀는 프레임 (T14). 엔진 기술 설계 5.1절 ③.

뼈마다 로컬 회전 `q_i` 의 잔차 `r_i = ang(q_i, slerp(q_{i−1}, q_{i+1}, 0.5))` 가 **`max(0.6 rad, 4·1.4826·MAD(r))` 보다 크고 앞뒤가 서로 맞을 때**
(`ang(q_{i−1}, q_{i+1}) < 1.2 rad`) 그 뼈의 그 프레임을 '튐'으로 표시한다 — 앞뒤가 서로 맞을 때만이라 진짜 빠른 동작을 지우지 않는다.
`Hips` 위치는 `‖root(i) − (root(i−1) + root(i+1))/2‖ > 0.25 m` 이고 앞뒤 차가 0.25 m 미만이면 튐.
뼈의 40% 이상이 튄 프레임, `q_mask < 0.3` 인 프레임, `valid = false` 프레임은 프레임 전체를 비운다. 비운 값은 앞뒤 유효 값으로
구면 보간(회전) · 선형 보간(위치)한다. 0.2초를 넘는 빈 구간은 채우되 `issues: outlier_span`(심각도 3), 맨 앞 · 맨 끝은 가장 가까운 값을 유지한다.

앞뒤 프레임은 **값이 있는 가장 가까운 프레임**이다(빠진 프레임을 건너뛴다 — 프레임 간격이 다르면 보간 비율 `t` 를 간격으로 낸다).
"""
from __future__ import annotations

import numpy as np

from ..core import rot as R

DEFAULTS = {
    "r_floor": 0.6,            # rad — 잔차 문턱의 바닥값
    "mad_k": 4.0,              # × 1.4826 × MAD
    "pair_max": 1.2,           # rad — 앞뒤가 서로 맞는다고 보는 상한
    "root_jump_m": 0.25,       # m
    "frame_bone_frac": 0.40,   # 이 비율 이상의 뼈가 튄 프레임은 통째로 비운다
    "q_mask_min": 0.30,
    "long_gap_s": 0.20,        # 이 초를 넘는 빈 구간은 outlier_span
}


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


def _qang(a, b) -> np.ndarray:
    """두 쿼터니언 사이 회전각(rad, 0..π). 부호 무관."""
    d = R.quat_mul(R.quat_inv(a), b)
    s = np.linalg.norm(d[..., 1:], axis=-1)
    return 2.0 * np.arctan2(s, np.abs(d[..., 0]))


def _neighbors(valid):
    """값이 있는 프레임 `v` 의 앞 · 뒤 이웃. 돌려주는 값 `(frames, prev, next)` — 양쪽 이웃이 다 있는 프레임만."""
    v = np.flatnonzero(valid)
    if len(v) < 3:
        return v[:0], v[:0], v[:0]
    return v[1:-1], v[:-2], v[2:]


def mark_outliers(q_local, root_c, valid, q_mask, fps, params=None, with_root: bool = False, driven=None):
    """튀는 뼈 · 프레임 표시 `bad[N,26]`(참 = 비운다). `with_root=True` 면 `(bad, root_bad[N])` — 위치만 튀었거나 통째로 비운 프레임.

    `q_local[N,26,4]` 는 로컬 회전(`Hips` 칸은 카메라 좌표의 `rest_Rᵀ·Rw`), `root_c[N,3]`, `valid[N]`, `q_mask[N]`. 움직이지 않는 뼈(`bad` 의 해당 열)는
    프레임 전체를 비울 때만 참이다. `driven[26]`(움직이는 뼈 표시, 기본 전부)는 '뼈의 40%' 를 셀 때의 분모다.
    """
    p = _params(params)
    q = np.asarray(q_local, dtype=np.float64)
    root = np.asarray(root_c, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    q_mask = np.ones(len(valid)) if q_mask is None else np.asarray(q_mask, dtype=np.float64)
    n, nb = q.shape[0], q.shape[1]
    bad = np.zeros((n, nb), dtype=bool)
    root_bad = np.zeros(n, dtype=bool)
    fr, pv, nx = _neighbors(valid)
    if len(fr):
        t = ((fr - pv) / (nx - pv).astype(np.float64))[:, None]                  # [M,1] — 간격이 다르면 비율이 다르다
        mid = R.slerp(q[pv], q[nx], t)                                           # [M,nb,4]
        r = _qang(q[fr], mid)                                                    # [M,nb]
        pair_ok = _qang(q[pv], q[nx]) < p["pair_max"]                            # [M,nb]
        med = np.median(r, axis=0)
        mad = np.median(np.abs(r - med), axis=0)
        thr = np.maximum(p["r_floor"], p["mad_k"] * 1.4826 * mad)                # [nb]
        hit = (r > thr) & pair_ok
        bad[fr] = hit
        # Hips 위치
        lerp = root[pv] + (root[nx] - root[pv]) * t
        dev = np.linalg.norm(root[fr] - lerp, axis=-1)
        span = np.linalg.norm(root[nx] - root[pv], axis=-1)
        root_bad[fr] = (dev > p["root_jump_m"]) & (span < p["root_jump_m"])
    # 움직이는 뼈 비율로 프레임 전체를 비운다(움직이지 않는 뼈는 세지 않는다 — 늘 로컬 회전 0 이라 항상 거짓)
    drv = np.ones(nb, bool) if driven is None else np.asarray(driven, dtype=bool)
    frac = bad[:, drv].sum(axis=1) / max(1, int(drv.sum()))
    frame_blank = (~valid) | (q_mask < p["q_mask_min"]) | (frac >= p["frame_bone_frac"])
    bad[frame_blank] = True
    root_bad |= frame_blank
    return (bad, root_bad) if with_root else bad


def _runs(mask):
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def fill_gaps(q_local, root_c, bad, fps, root_bad=None, params=None):
    """튀거나 빠진 값을 앞뒤 유효 값으로 채운다: 회전 = 구면 보간(뼈마다 따로), 위치 = 선형 보간. 맨 앞 · 맨 끝은 가장 가까운 값을 유지한다.

    돌려주는 값 `(q, root, spans)`. `spans` = 프레임 전체가 빈 구간마다 `{start, end, seconds, long, edge}`(`long` = 0.2초 초과 → `outlier_span`,
    `edge` = 클립 맨 앞 · 맨 끝에 닿아 보간이 아니라 유지로 채움). 모든 뼈가 비어 있는 프레임이 하나도 없으면 빈 목록.
    """
    p = _params(params)
    q = np.array(q_local, dtype=np.float64, copy=True)
    root = np.array(root_c, dtype=np.float64, copy=True)
    bad = np.asarray(bad, dtype=bool)
    n, nb = q.shape[0], q.shape[1]
    # 회전
    for b in range(nb):
        for a, z in _runs(bad[:, b]):
            lo, hi = a - 1, z + 1
            if lo < 0 and hi >= n:
                continue                                  # 이 뼈는 전부 비었다(값이 없다) — 그대로 둔다
            if lo < 0:
                q[a:z + 1, b] = q[hi, b]
            elif hi >= n:
                q[a:z + 1, b] = q[lo, b]
            else:
                t = (np.arange(a, z + 1) - lo) / float(hi - lo)
                q[a:z + 1, b] = R.slerp(np.broadcast_to(q[lo, b], (len(t), 4)), np.broadcast_to(q[hi, b], (len(t), 4)), t)
    q = R.hemisphere(R.quat_normalize(q))
    # 위치
    rb = bad.all(axis=1) if root_bad is None else np.asarray(root_bad, dtype=bool)
    good = np.flatnonzero(~rb)
    if 0 < len(good) < n:
        for c in range(3):
            root[:, c] = np.interp(np.arange(n), good, root[good, c])
    # 빈 구간 기록(프레임 전체)
    spans = []
    for a, z in _runs(bad.all(axis=1)):
        sec = (z - a + 1) / float(fps)
        spans.append({"start": int(a), "end": int(z), "seconds": float(sec), "long": bool(sec > p["long_gap_s"] + 1e-9),
                      "edge": bool(a == 0 or z == n - 1)})
    return q, root, spans

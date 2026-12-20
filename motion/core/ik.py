# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""두 뼈 해석 IK (T03). 엔진 기술 설계 5.7절 — 의 계산을 numpy 로 옮겼다(Blender 의존 없이).

엉덩이 관절 `S`(또는 어깨), 목표 `T`(발목 · 손목), 뼈 길이 `L1`(위) · `L2`(아래)에서 무릎(팔꿈치) 위치 `E` 를 푼다.

    u = (T − S)/‖T − S‖, 거리 d 를 [|L1 − L2|·1.05, (L1 + L2)·0.9995] 로 자르고
    a = (L1² − L2² + d²)/(2d),  h = sqrt(L1² − a²),  E = S + u·a + pole·h

`pole` 은 무릎이 튀어나올 쪽 방향(길이 · `u` 성분은 무시한다 — 안에서 `u` 에 수직인 단위 벡터로 정리한다).
모든 인자는 앞쪽 차원으로 벡터화돼 있다.
"""
from __future__ import annotations

import numpy as np

REACH_MAX = 0.9995  # 완전히 펴지 않는다(무릎 방향이 불안정해지는 것을 막는다)
REACH_MIN = 1.05


def reach_limits(L1, L2):
    """`(dmin, dmax)` — 목표까지 거리가 가질 수 있는 범위."""
    L1 = np.asarray(L1, dtype=np.float64)
    L2 = np.asarray(L2, dtype=np.float64)
    return np.abs(L1 - L2) * REACH_MIN, (L1 + L2) * REACH_MAX


def _unit(v, fallback):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = n > 1e-9
    return np.where(ok, v / np.where(ok, n, 1.0), fallback), ok[..., 0]


def clamp_target(S, T, L1, L2):
    """목표를 닿는 범위로 자른다. `(T_clamped, shortfall)` — `shortfall` = 모자란 길이(m, 닿으면 0). 5.7절 '닿지 않음' 보정에 쓴다."""
    S = np.asarray(S, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    dmin, dmax = reach_limits(L1, L2)
    v = T - S
    d0 = np.linalg.norm(v, axis=-1)
    u, _ = _unit(v, np.array([0.0, 0.0, -1.0]))
    d = np.clip(d0, dmin, dmax)
    return S + u * d[..., None], np.maximum(d0 - dmax, 0.0)


def two_bone_ik(S, T, L1, L2, pole):
    """무릎(팔꿈치) 위치와 닿음 여부를 돌려준다: `(E[...,3], reached[...])`.

    `reached` 는 목표가 최대 거리(`(L1+L2)·0.9995`) 안에 있었는가(`False` = 모자라서 잘랐다). 너무 가까워서 자른 것은 `True` 로 둔다.
    잘린 목표 자리는 `clamp_target` 이 준다. 결과는 늘 `‖E − S‖ = L1`, `‖T_clamped − E‖ = L2`.
    """
    S = np.asarray(S, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    pole = np.asarray(pole, dtype=np.float64)
    L1 = np.asarray(L1, dtype=np.float64)
    L2 = np.asarray(L2, dtype=np.float64)
    dmin, dmax = reach_limits(L1, L2)
    v = T - S
    d0 = np.linalg.norm(v, axis=-1)
    u, _ = _unit(v, np.array([0.0, 0.0, -1.0]))
    reached = d0 <= dmax
    d = np.clip(d0, np.maximum(dmin, 1e-6), dmax)
    a = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
    h = np.sqrt(np.maximum(L1 * L1 - a * a, 0.0))
    # 무릎 방향: pole 에서 u 성분을 빼고 정규화. 거의 평행이면 u 에 수직인 아무 방향.
    pp = pole - u * np.sum(pole * u, axis=-1, keepdims=True)
    least = np.eye(3)[np.argmin(np.abs(u), axis=-1)]
    alt = np.cross(u, least)
    alt = alt / np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-12)
    pn = np.linalg.norm(pp, axis=-1, keepdims=True)
    pdir = np.where(pn > 1e-6, pp / np.maximum(pn, 1e-12), alt)
    E = S + u * a[..., None] + pdir * h[..., None]
    return E, reached

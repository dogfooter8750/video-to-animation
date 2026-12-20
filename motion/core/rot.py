# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""회전 수학 (T02). 엔진 기술 설계 1.2절.

- 쿼터니언은 단위 `[w, x, y, z]` (Blender `mathutils` 순서). MHR · roma 의 `[x, y, z, w]` 는 어댑터에서 바꾼다.
- 행렬은 열벡터 기준: `v_world = R @ v_local`. 뼈의 세계 회전 `Rw[b]` 의 열 = 그 뼈 로컬 X · Y · Z 축.
- 모든 함수는 앞쪽 차원(`...`)에 대해 벡터화돼 있다(프레임 N · 뼈 26 을 한 번에).
- 각도 단위는 rad. 순수 numpy.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _f(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


# ---------------------------------------------------------------------------
# 쿼터니언
# ---------------------------------------------------------------------------
def quat_identity(shape=()) -> np.ndarray:
    """`shape` 모양(마지막 4 칸 제외)의 단위 회전."""
    q = np.zeros(tuple(shape) + (4,))
    q[..., 0] = 1.0
    return q


def quat_normalize(q) -> np.ndarray:
    q = _f(q)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, _EPS)


def quat_mul(a, b) -> np.ndarray:
    """해밀턴 곱 `a ⊗ b` — 회전 행렬로 `R(a)·R(b)`(b 를 먼저 돌리고 a 를 돌린다)."""
    a, b = _f(a), _f(b)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_inv(q) -> np.ndarray:
    """역원(켤레 ÷ 크기²). 단위 쿼터니언이면 켤레와 같다."""
    q = _f(q)
    n2 = np.sum(q * q, axis=-1, keepdims=True)
    conj = q * np.array([1.0, -1.0, -1.0, -1.0])
    return conj / np.maximum(n2, _EPS)


def quat_from_axis_angle(axis, angle) -> np.ndarray:
    """단위 축 `axis[...,3]` 과 각 `angle[...]`(rad)."""
    axis = _f(axis)
    angle = _f(angle)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = axis / np.maximum(n, _EPS)
    half = 0.5 * angle[..., None]
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def quat_rotate(q, v) -> np.ndarray:
    """쿼터니언 `q[...,4]` 로 벡터 `v[...,3]` 를 돌린다."""
    q = quat_normalize(q)
    v = _f(v)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def mat_from_quat(q) -> np.ndarray:
    """`[...,4]` → `[...,3,3]`. 크기가 1 이 아니어도 정규화해 쓴다."""
    q = _f(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n2 = w * w + x * x + y * y + z * z
    s = 2.0 / np.maximum(n2, _EPS)
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1.0 - (yy + zz)
    R[..., 0, 1] = xy - wz
    R[..., 0, 2] = xz + wy
    R[..., 1, 0] = xy + wz
    R[..., 1, 1] = 1.0 - (xx + zz)
    R[..., 1, 2] = yz - wx
    R[..., 2, 0] = xz - wy
    R[..., 2, 1] = yz + wx
    R[..., 2, 2] = 1.0 - (xx + yy)
    return R


def quat_from_mat(R) -> np.ndarray:
    """`[...,3,3]` → `[...,4]`, `w >= 0`. 대각 성분이 가장 큰 갈래로 풀어 수치가 안정하다(π 근처 포함)."""
    R = _f(R)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t = np.stack(
        [
            1.0 + m00 + m11 + m22,  # 4 w²
            1.0 + m00 - m11 - m22,  # 4 x²
            1.0 - m00 + m11 - m22,  # 4 y²
            1.0 - m00 - m11 + m22,  # 4 z²
        ],
        axis=-1,
    )
    cand = np.stack(
        [
            np.stack([t[..., 0], m21 - m12, m02 - m20, m10 - m01], axis=-1),
            np.stack([m21 - m12, t[..., 1], m01 + m10, m02 + m20], axis=-1),
            np.stack([m02 - m20, m01 + m10, t[..., 2], m12 + m21], axis=-1),
            np.stack([m10 - m01, m02 + m20, m12 + m21, t[..., 3]], axis=-1),
        ],
        axis=-2,
    )  # [..., 4(갈래), 4]
    pick = np.argmax(t, axis=-1)
    q = np.take_along_axis(cand, pick[..., None, None], axis=-2)[..., 0, :]
    tmax = np.take_along_axis(t, pick[..., None], axis=-1)
    q = q / (2.0 * np.sqrt(np.maximum(tmax, _EPS)))
    q = quat_normalize(q)
    return np.where(q[..., :1] < 0, -q, q)


def quat_log(q) -> np.ndarray:
    """단위 쿼터니언 → 회전 벡터(rad, 크기 = 각, 방향 = 축). 가장 짧은 호(각 ∈ [0, π])로 낸다."""
    q = quat_normalize(q)
    q = np.where(q[..., :1] < 0, -q, q)
    w = q[..., 0]
    v = q[..., 1:]
    sn = np.linalg.norm(v, axis=-1)
    safe = np.maximum(sn, 1e-300)
    scale = np.where(sn > 1e-10, 2.0 * np.arctan2(sn, w) / safe, 2.0 / np.maximum(w, _EPS))
    return v * scale[..., None]


def quat_exp(rv) -> np.ndarray:
    """회전 벡터(rad) → 단위 쿼터니언. `quat_log` 의 역."""
    rv = _f(rv)
    ang = np.linalg.norm(rv, axis=-1)
    half = 0.5 * ang
    small = ang < 1e-8
    k = np.where(small, 0.5 - ang * ang / 48.0, np.sin(half) / np.maximum(ang, 1e-300))
    return np.concatenate([np.cos(half)[..., None], rv * k[..., None]], axis=-1)


def slerp(a, b, t) -> np.ndarray:
    """구면 보간. 가까운 반구로 가고(`a·b < 0` 이면 b 의 부호를 뒤집음), 아주 가까우면 lerp 로 대신한다.

    `t` 는 스칼라이거나 `a`·`b` 의 앞쪽 차원과 맞는 배열이다.
    """
    a = quat_normalize(a)
    b = quat_normalize(b)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    t = _f(t)
    if t.ndim:
        t = t[..., None]
    # 4 벡터 사이 각 φ = 2·atan2(|b−a|, |b+a|) — 모든 각에서 정밀하다
    phi = 2.0 * np.arctan2(np.linalg.norm(b - a, axis=-1, keepdims=True), np.linalg.norm(b + a, axis=-1, keepdims=True))
    s = np.sin(phi)
    near = s < 1e-8
    s_safe = np.where(near, 1.0, s)
    wa = np.where(near, 1.0 - t, np.sin((1.0 - t) * phi) / s_safe)
    wb = np.where(near, t, np.sin(t * phi) / s_safe)
    return quat_normalize(wa * a + wb * b)


def hemisphere(q) -> np.ndarray:
    """프레임(0 번 축)을 따라 `q_i · q_{i-1} >= 0` 이 되게 부호를 맞춘다(1.2절). `[N,...,4]` 모두 가능.

    같은 회전을 다른 부호로 읽는 것뿐이라 회전 값은 바뀌지 않는다. 첫 프레임의 부호는 그대로 둔다.
    """
    q = _f(q)
    if q.shape[0] < 2:
        return q.copy()
    d = np.sum(q[1:] * q[:-1], axis=-1)
    s = np.where(d < 0, -1.0, 1.0)
    sign = np.concatenate([np.ones_like(s[:1]), np.cumprod(s, axis=0)], axis=0)
    return q * sign[..., None]


# ---------------------------------------------------------------------------
# 행렬
# ---------------------------------------------------------------------------
def rot_from_axis_angle(axis, angle) -> np.ndarray:
    return mat_from_quat(quat_from_axis_angle(axis, angle))


def ang(Ra, Rb) -> np.ndarray:
    """두 회전 행렬 사이 각(rad, 0..π) = `acos((trace(AᵀB) − 1)/2)`.

    같은 값을 `atan2` 로 구해 0 과 π 근처에서도 정밀하다(`acos` 는 작은 각에서 1e-8 rad 가 무뎌진다).
    """
    Ra, Rb = _f(Ra), _f(Rb)
    R = np.einsum("...ji,...jk->...ik", Ra, Rb)
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0)
    vx = R[..., 2, 1] - R[..., 1, 2]
    vy = R[..., 0, 2] - R[..., 2, 0]
    vz = R[..., 1, 0] - R[..., 0, 1]
    s = 0.5 * np.sqrt(vx * vx + vy * vy + vz * vz)
    return np.arctan2(s, c)


def shortest_arc(u, v) -> np.ndarray:
    """단위 벡터 `u` 를 `v` 로 옮기는 최단 호 회전 행렬 `R`(`R @ u = v`). 입력은 안에서 정규화한다.

    `u = v` 면 단위 행렬. 정반대면 `u` 에 수직인 한 축으로 π 만큼 돈다.
    """
    u = _f(u)
    v = _f(v)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), _EPS)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)
    u, v = np.broadcast_arrays(u, v)
    c = np.sum(u * v, axis=-1)
    w = np.cross(u, v)
    K = np.zeros(u.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -w[..., 2], w[..., 1]
    K[..., 1, 0], K[..., 1, 2] = w[..., 2], -w[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -w[..., 1], w[..., 0]
    eye = np.broadcast_to(np.eye(3), K.shape)
    k = (1.0 / np.maximum(1.0 + c, 1e-12))[..., None, None]
    R = eye + K + (K @ K) * k
    # 정반대(c ≈ −1): u 에 수직인 축 a 로 π — R = 2 a aᵀ − I
    anti = c < -1.0 + 1e-9
    if np.any(anti):
        pick = np.argmin(np.abs(u), axis=-1)
        e = np.eye(3)[pick]
        a = np.cross(u, e)
        a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), _EPS)
        Rpi = 2.0 * a[..., :, None] * a[..., None, :] - eye
        R = np.where(anti[..., None, None], Rpi, R)
    return R

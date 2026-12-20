# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""T02 회전 수학 시험: 무작위 왕복 · 알려진 값 · 부호 연속."""
import numpy as np
import pytest

from motion.core import rot

RNG = np.random.default_rng(20261210)


def random_quats(n, rng=RNG):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def random_mats(n, rng=RNG):
    return rot.mat_from_quat(random_quats(n, rng))


# --- 왕복 ------------------------------------------------------------------
def test_quat_mat_roundtrip_random():
    q = random_quats(2000)
    R = rot.mat_from_quat(q)
    q2 = rot.quat_from_mat(R)
    # 같은 회전(부호는 w>=0 으로 정해진다)
    same = np.minimum(np.linalg.norm(q - q2, axis=-1), np.linalg.norm(q + q2, axis=-1))
    assert same.max() < 1e-12
    assert np.all(q2[:, 0] >= 0)
    # 행렬 → 쿼터니언 → 행렬
    R2 = rot.mat_from_quat(rot.quat_from_mat(R))
    assert np.abs(R - R2).max() < 1e-12
    # 직교 행렬 · 행렬식 +1
    assert np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)).max() < 1e-12
    assert np.abs(np.linalg.det(R) - 1.0).max() < 1e-12


@pytest.mark.parametrize("angle_deg", [0.0, 1e-6, 90.0, 179.0, 179.999, 180.0])
@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, -3)])
def test_quat_from_mat_special_angles(angle_deg, axis):
    """π 근처 · 0 근처 · 축 정렬 회전에서도 행렬 왕복이 정확하다(트레이스 분기 시험)."""
    q = rot.quat_from_axis_angle(np.array(axis, float), np.radians(angle_deg))
    R = rot.mat_from_quat(q)
    R2 = rot.mat_from_quat(rot.quat_from_mat(R))
    assert np.abs(R - R2).max() < 1e-12


def test_known_values_z90():
    q = rot.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    s = np.sqrt(0.5)
    assert np.allclose(q, [s, 0, 0, s])
    R = rot.mat_from_quat(q)
    assert np.allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    assert np.allclose(rot.quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-15)
    # 행렬에서 되돌려도 같다
    assert np.allclose(rot.quat_from_mat(R), q, atol=1e-15)


def test_known_values_identity_and_pi():
    assert np.allclose(rot.mat_from_quat([1, 0, 0, 0]), np.eye(3))
    assert np.allclose(rot.quat_from_mat(np.eye(3)), [1, 0, 0, 0])
    Rx = np.diag([1.0, -1.0, -1.0])  # x 축으로 180°
    assert np.allclose(np.abs(rot.quat_from_mat(Rx)), [0, 1, 0, 0])
    Rz = np.diag([-1.0, -1.0, 1.0])
    assert np.allclose(np.abs(rot.quat_from_mat(Rz)), [0, 0, 0, 1])


def test_quat_mul_matches_matrix_product():
    a, b = random_quats(500), random_quats(500)
    lhs = rot.mat_from_quat(rot.quat_mul(a, b))
    rhs = rot.mat_from_quat(a) @ rot.mat_from_quat(b)
    assert np.abs(lhs - rhs).max() < 1e-12
    # 크기 보존
    assert np.abs(np.linalg.norm(rot.quat_mul(a, b), axis=-1) - 1).max() < 1e-12


def test_quat_inv():
    q = random_quats(300)
    p = rot.quat_mul(q, rot.quat_inv(q))
    assert np.abs(p - np.array([1, 0, 0, 0])).max() < 1e-12
    # 크기가 1 이 아니어도 역원(켤레 ÷ 크기²)
    q2 = 3.0 * q
    p2 = rot.quat_mul(q2, rot.quat_inv(q2))
    assert np.abs(p2 - np.array([1, 0, 0, 0])).max() < 1e-12


def test_broadcast_shapes():
    q = random_quats(5 * 26).reshape(5, 26, 4)
    assert rot.mat_from_quat(q).shape == (5, 26, 3, 3)
    assert rot.quat_from_mat(rot.mat_from_quat(q)).shape == (5, 26, 4)
    assert rot.quat_mul(q, q[0]).shape == (5, 26, 4)
    assert rot.quat_log(q).shape == (5, 26, 3)
    assert rot.slerp(q[0], q[1], 0.3).shape == (26, 4)
    assert rot.ang(rot.mat_from_quat(q), rot.mat_from_quat(q[0])).shape == (5, 26)


# --- log / exp --------------------------------------------------------------
def test_log_exp_roundtrip():
    rv = RNG.normal(size=(3000, 3))
    rv = rv / np.linalg.norm(rv, axis=-1, keepdims=True) * RNG.uniform(0, np.pi * 0.999, size=(3000, 1))
    q = rot.quat_exp(rv)
    assert np.abs(np.linalg.norm(q, axis=-1) - 1).max() < 1e-12
    assert np.abs(rot.quat_log(q) - rv).max() < 1e-10


def test_log_known_and_signs():
    q = rot.quat_from_axis_angle([0, 1, 0], 0.7)
    assert np.allclose(rot.quat_log(q), [0, 0.7, 0], atol=1e-14)
    # q 와 −q 는 같은 회전 → 같은 회전 벡터(각 ∈ [0, π])
    assert np.allclose(rot.quat_log(-q), [0, 0.7, 0], atol=1e-14)
    # 5.5 rad 회전은 짧은 쪽(−0.783…)으로 읽는다
    q = rot.quat_from_axis_angle([0, 0, 1], 5.5)
    assert np.allclose(rot.quat_log(q), [0, 0, 5.5 - 2 * np.pi], atol=1e-12)
    # 0 회전
    assert np.allclose(rot.quat_log([1, 0, 0, 0]), 0)
    assert np.allclose(rot.quat_exp([0, 0, 0]), [1, 0, 0, 0])


def test_exp_tiny_angles_are_accurate():
    rv = np.array([[1e-9, 0, 0], [0, 3e-12, 0], [1e-7, 1e-7, 0]])
    q = rot.quat_exp(rv)
    assert np.abs(np.linalg.norm(q, axis=-1) - 1).max() < 1e-15
    assert np.abs(rot.quat_log(q) - rv).max() < 1e-20 + 1e-15


# --- slerp -------------------------------------------------------------------
def test_slerp_endpoints_and_midpoint():
    a, b = random_quats(300), random_quats(300)
    assert np.abs(np.abs(np.sum(rot.slerp(a, b, 0.0) * a, axis=-1)) - 1).max() < 1e-12
    assert np.abs(np.abs(np.sum(rot.slerp(a, b, 1.0) * b, axis=-1)) - 1).max() < 1e-12
    mid = rot.slerp(a, b, 0.5)
    Ra, Rb, Rm = (rot.mat_from_quat(x) for x in (a, b, mid))
    d_total = rot.ang(Ra, Rb)
    assert np.abs(rot.ang(Ra, Rm) - 0.5 * d_total).max() < 1e-9
    assert np.abs(rot.ang(Rm, Rb) - 0.5 * d_total).max() < 1e-9


def test_slerp_constant_speed_and_shortest_path():
    a, b = random_quats(100), random_quats(100)
    d_total = rot.ang(rot.mat_from_quat(a), rot.mat_from_quat(b))
    for t in (0.1, 0.25, 0.8):
        x = rot.slerp(a, b, t)
        assert np.abs(rot.ang(rot.mat_from_quat(a), rot.mat_from_quat(x)) - t * d_total).max() < 1e-9
    # b 의 부호를 뒤집어도(같은 회전) 같은 결과
    x1 = rot.mat_from_quat(rot.slerp(a, b, 0.37))
    x2 = rot.mat_from_quat(rot.slerp(a, -b, 0.37))
    assert np.abs(x1 - x2).max() < 1e-12
    # 알려진 값: z 0° → 90° 의 가운데 = 45°
    qa = rot.quat_from_axis_angle([0, 0, 1], 0.0)
    qb = rot.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(rot.slerp(qa, qb, 0.5), rot.quat_from_axis_angle([0, 0, 1], np.pi / 4), atol=1e-14)


def test_slerp_degenerate_same_rotation():
    q = random_quats(50)
    out = rot.slerp(q, q, 0.4)
    assert np.abs(rot.ang(rot.mat_from_quat(out), rot.mat_from_quat(q))).max() < 1e-7
    nearly = rot.quat_normalize(q + 1e-12)
    out = rot.slerp(q, nearly, 0.5)
    assert np.all(np.isfinite(out))
    assert np.abs(np.linalg.norm(out, axis=-1) - 1).max() < 1e-12


def test_slerp_array_t():
    a, b = random_quats(10), random_quats(10)
    t = np.linspace(0, 1, 10)
    out = rot.slerp(a, b, t)
    for i in range(10):
        assert np.allclose(out[i], rot.slerp(a[i], b[i], t[i]), atol=1e-14)


# --- ang ---------------------------------------------------------------------
def test_ang_known_values():
    I = np.eye(3)
    assert abs(rot.ang(I, I)) < 1e-15
    R90 = rot.rot_from_axis_angle([0, 0, 1], np.pi / 2)
    assert abs(rot.ang(I, R90) - np.pi / 2) < 1e-14
    assert abs(rot.ang(R90, I) - np.pi / 2) < 1e-14  # 대칭
    R180 = rot.rot_from_axis_angle([1, 1, 0], np.pi)
    assert abs(rot.ang(I, R180) - np.pi) < 1e-7
    # 작은 각이 acos 처럼 뭉개지지 않는다
    tiny = rot.rot_from_axis_angle([0, 1, 0], 1e-7)
    assert abs(rot.ang(I, tiny) - 1e-7) < 1e-14


def test_ang_is_metric():
    A, B, C = random_mats(200), random_mats(200), random_mats(200)
    assert np.abs(rot.ang(A, B) - rot.ang(B, A)).max() < 1e-12
    assert np.all(rot.ang(A, C) <= rot.ang(A, B) + rot.ang(B, C) + 1e-9)
    # 같이 돌려도 불변(왼쪽 곱 · 오른쪽 곱 불변 중 왼쪽)
    Q = random_mats(1)[0]
    assert np.abs(rot.ang(Q @ A, Q @ B) - rot.ang(A, B)).max() < 1e-10


def test_ang_matches_log_norm():
    a, b = random_quats(300), random_quats(300)
    rv = rot.quat_log(rot.quat_mul(rot.quat_inv(a), b))
    assert np.abs(np.linalg.norm(rv, axis=-1) - rot.ang(rot.mat_from_quat(a), rot.mat_from_quat(b))).max() < 1e-9


# --- shortest_arc ----------------------------------------------------------
def unit(n, rng=RNG):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_shortest_arc_maps_u_to_v_and_is_minimal():
    u, v = unit(1000), unit(1000)
    R = rot.shortest_arc(u, v)
    assert np.abs(np.einsum("nij,nj->ni", R, u) - v).max() < 1e-12
    assert np.abs(np.linalg.det(R) - 1).max() < 1e-12
    assert np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)).max() < 1e-12
    # 최단 호: 회전 각 = u, v 사이 각
    expect = np.arccos(np.clip(np.sum(u * v, axis=-1), -1, 1))
    assert np.abs(rot.ang(np.broadcast_to(np.eye(3), R.shape), R) - expect).max() < 1e-7


def test_shortest_arc_edge_cases():
    u = unit(50)
    assert np.allclose(rot.shortest_arc(u, u), np.eye(3), atol=1e-12)  # 같은 방향
    R = rot.shortest_arc(u, -u)  # 정반대
    assert np.abs(np.einsum("nij,nj->ni", R, u) + u).max() < 1e-9
    assert np.abs(np.linalg.det(R) - 1).max() < 1e-9
    for axis in np.eye(3):  # 축 정렬 정반대
        R = rot.shortest_arc(axis, -axis)
        assert np.allclose(R @ axis, -axis, atol=1e-12)
        assert abs(np.linalg.det(R) - 1) < 1e-12
    # 정규화되지 않은 입력
    assert np.allclose(rot.shortest_arc([0, 0, 5.0], [3.0, 0, 0]) @ [0, 0, 1.0], [1.0, 0, 0], atol=1e-12)
    # 거의 같은 방향
    v = rot.quat_rotate(rot.quat_exp([1e-9, 0, 0]), u[0])
    Rn = rot.shortest_arc(u[0], v)
    assert np.allclose(Rn @ u[0], v, atol=1e-12)


# --- hemisphere ----------------------------------------------------------------
def test_hemisphere_makes_sign_continuous():
    # 작은 걸음으로 이어지는 회전 열에 무작위로 부호를 뒤집어 놓고 되돌린다
    n = 200
    q = np.empty((n, 4))
    q[0] = random_quats(1)[0]
    for i in range(1, n):
        step = rot.quat_exp(RNG.normal(size=3) * 0.05)
        q[i] = rot.quat_mul(q[i - 1], step)
    flip = np.where(RNG.random(n) < 0.5, -1.0, 1.0)
    noisy = q * flip[:, None]
    fixed = rot.hemisphere(noisy)
    dots = np.sum(fixed[1:] * fixed[:-1], axis=-1)
    assert np.all(dots >= 0)
    assert np.all(dots > 0.99)  # 걸음이 작으니 거의 1
    # 회전은 그대로(부호만 다름)
    assert np.abs(np.abs(np.sum(fixed * q, axis=-1)) - 1).max() < 1e-12
    # 첫 프레임 부호 유지, 한 번 더 해도 같다
    assert np.allclose(fixed[0], noisy[0])
    assert np.allclose(rot.hemisphere(fixed), fixed)


def test_hemisphere_shapes_and_edge_cases():
    q = random_quats(20 * 26).reshape(20, 26, 4)
    out = rot.hemisphere(q)
    assert out.shape == q.shape
    # 뼈마다 따로 연속(프레임 축 = 0)
    assert np.all(np.sum(out[1:] * out[:-1], axis=-1) >= 0)
    # 프레임이 하나뿐이거나 비어 있어도 된다
    assert rot.hemisphere(q[:1]).shape == (1, 26, 4)
    assert rot.hemisphere(np.zeros((0, 4))).shape == (0, 4)
    # 입력을 바꾸지 않는다
    before = q.copy()
    rot.hemisphere(q)
    assert np.array_equal(before, q)


def test_hemisphere_fixes_wrap_around_pi():
    """회전 각이 π 를 넘는 구간에서 w 가 음수로 넘어가는 흔한 경우."""
    angles = np.linspace(0, 2 * np.pi, 80)
    q = rot.quat_from_axis_angle(np.tile([0, 0, 1.0], (80, 1)), angles)
    jumpy = rot.quat_from_mat(rot.mat_from_quat(q))  # w >= 0 로 정규화 → 부호가 튄다
    assert np.any(np.sum(jumpy[1:] * jumpy[:-1], axis=-1) < 0)
    fixed = rot.hemisphere(jumpy)
    assert np.all(np.sum(fixed[1:] * fixed[:-1], axis=-1) > 0)

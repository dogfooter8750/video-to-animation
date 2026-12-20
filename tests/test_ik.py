# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""T03 두 뼈 IK 시험: 뼈 길이 불변 · 닿으면 목표에 닿음 · 못 닿으면 reached=False · 무릎 방향."""
import numpy as np
import pytest

from motion.core import ik
from motion.core import skeleton as sk

RNG = np.random.default_rng(77)
L1, L2 = 0.43, 0.42  # 마네킹 넓적다리 · 정강이


def unit(n):
    v = RNG.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_reachable_targets_hit_exactly_with_fixed_bone_lengths():
    n = 2000
    S = RNG.normal(size=(n, 3))
    dmin, dmax = ik.reach_limits(L1, L2)
    d = RNG.uniform(dmin + 1e-3, dmax - 1e-3, size=n)
    T = S + unit(n) * d[:, None]
    E, reached = ik.two_bone_ik(S, T, L1, L2, unit(n))
    assert reached.all()
    assert np.abs(np.linalg.norm(E - S, axis=-1) - L1).max() < 1e-12
    assert np.abs(np.linalg.norm(T - E, axis=-1) - L2).max() < 1e-12


def test_knee_bends_toward_pole():
    S = np.array([0.0, 0.0, 0.93])
    T = np.array([0.0, 0.0, 0.50])  # 발목이 엉덩이 바로 아래
    for pole in ([0, -1, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0.7]):
        pole = np.array(pole, float)
        E, reached = ik.two_bone_ik(S, T, L1, L2, pole)
        assert reached
        out = E - (S + (T - S) / np.linalg.norm(T - S) * ((L1**2 - L2**2 + 0.43**2) / (2 * 0.43)))
        # 무릎이 u 축에서 벗어난 방향 = pole 의 u 수직 성분 방향
        pp = pole - np.array([0, 0, -1.0]) * (pole @ np.array([0, 0, -1.0]))
        assert out @ pp > 0 and np.allclose(out / np.linalg.norm(out), pp / np.linalg.norm(pp), atol=1e-9)
    # pole 의 u 방향 성분과 크기는 결과에 영향이 없다
    E1, _ = ik.two_bone_ik(S, T, L1, L2, [0, -1, 0])
    E2, _ = ik.two_bone_ik(S, T, L1, L2, [0, -5, 3.0])
    assert np.allclose(E1, E2, atol=1e-12)


def test_unreachable_target_is_flagged_and_clamped():
    S = np.zeros(3)
    T = np.array([0.0, 0.0, -1.2])  # 다리 길이 0.85 보다 멀다
    E, reached = ik.two_bone_ik(S, T, L1, L2, [0, -1, 0])
    assert not reached
    Tc, short = ik.clamp_target(S, T, L1, L2)
    dmax = (L1 + L2) * 0.9995
    assert abs(np.linalg.norm(Tc - S) - dmax) < 1e-12 and abs(short - (1.2 - dmax)) < 1e-12
    assert abs(np.linalg.norm(E - S) - L1) < 1e-12 and abs(np.linalg.norm(Tc - E) - L2) < 1e-12
    assert np.allclose(Tc, [0, 0, -dmax])
    # 닿는 목표는 그대로이고 모자란 길이 0
    T2 = np.array([0.0, 0.0, -0.6])
    Tc2, short2 = ik.clamp_target(S, T2, L1, L2)
    assert np.allclose(Tc2, T2) and short2 == 0.0


def test_too_close_is_clamped_but_counts_as_reached():
    S = np.zeros(3)
    dmin, _ = ik.reach_limits(L1, L2)
    T = np.array([0.0, 0.0, -1e-4])  # 거의 같은 자리
    E, reached = ik.two_bone_ik(S, T, L1, L2, [0, -1, 0])
    assert reached
    assert abs(np.linalg.norm(E - S) - L1) < 1e-12
    Tc, short = ik.clamp_target(S, T, L1, L2)
    assert abs(np.linalg.norm(Tc - S) - dmin) < 1e-12 and short == 0.0
    assert abs(np.linalg.norm(Tc - E) - L2) < 1e-9


def test_degenerate_inputs_stay_finite():
    S = np.array([0.1, 0.2, 0.3])
    # 목표 = 시작점
    E, _ = ik.two_bone_ik(S, S.copy(), L1, L2, [0, -1, 0])
    assert np.all(np.isfinite(E)) and abs(np.linalg.norm(E - S) - L1) < 1e-9
    # pole 이 0 · u 와 평행
    T = S + [0, 0, -0.7]
    for pole in ([0, 0, 0], [0, 0, 1], [0, 0, -3]):
        E, _ = ik.two_bone_ik(S, T, L1, L2, pole)
        assert np.all(np.isfinite(E))
        assert abs(np.linalg.norm(E - S) - L1) < 1e-12 and abs(np.linalg.norm(T - E) - L2) < 1e-12


def test_vectorised_matches_scalar_calls_and_broadcasts_lengths():
    n = 40
    S, pole = RNG.normal(size=(n, 3)), unit(n)
    T = S + unit(n) * 0.6
    E, reached = ik.two_bone_ik(S, T, L1, L2, pole)
    for i in range(n):
        Ei, ri = ik.two_bone_ik(S[i], T[i], L1, L2, pole[i])
        assert np.allclose(E[i], Ei, atol=1e-14) and bool(reached[i]) == bool(ri)
    # 프레임 · 좌우 두 다리: S[N,2,3]
    S2 = RNG.normal(size=(5, 2, 3))
    T2 = S2 + unit(10).reshape(5, 2, 3) * 0.7
    E2, r2 = ik.two_bone_ik(S2, T2, L1, L2, unit(10).reshape(5, 2, 3))
    assert E2.shape == (5, 2, 3) and r2.shape == (5, 2) and r2.all()
    # 위팔 · 아래팔이 다른 길이(팔)
    T3 = S + unit(n) * 0.4  # 팔 길이 합 0.54 안
    E3, r3 = ik.two_bone_ik(S, T3, 0.28, 0.26, pole)
    assert r3.all()
    assert np.abs(np.linalg.norm(E3 - S, axis=-1) - 0.28).max() < 1e-12
    assert np.abs(np.linalg.norm(T3 - E3, axis=-1) - 0.26).max() < 1e-12


def test_mannequin_leg_ik_reproduces_a_posed_leg():
    """마네킹 다리를 자세 잡은 FK 의 엉덩이 · 발목을 IK 에 넣으면 같은 무릎이 나온다(무릎 방향 pole 을 FK 에서 얻을 때)."""
    T = sk.load_target()
    from motion.core import rot as R
    q = np.broadcast_to(R.quat_identity((T.n,)), (30, T.n, 4)).copy()
    q[:, T.i("LeftUpLeg")] = R.quat_exp(RNG.normal(size=(30, 3)) * [0.5, 0.1, 0.1] + [-0.9, 0, 0])  # 앞으로 들어 올림
    q[:, T.i("LeftLeg")] = R.quat_from_axis_angle(np.tile([1.0, 0, 0], (30, 1)), RNG.uniform(0.3, 1.6, 30))  # 무릎 굽힘
    rot_w = sk.world_from_local(T, q)
    heads = sk.fk_heads(T, rot_w, T.rest_head[0])
    hip, knee, ankle = (heads[:, T.i(n)] for n in ("LeftUpLeg", "LeftLeg", "LeftFoot"))
    u = (ankle - hip) / np.linalg.norm(ankle - hip, axis=-1, keepdims=True)
    pole = (knee - hip) - u * np.sum((knee - hip) * u, axis=-1, keepdims=True)  # 5.7절: FK 무릎의 u 수직 성분
    E, reached = ik.two_bone_ik(hip, ankle, L1, L2, pole)
    assert reached.all()
    assert np.abs(E - knee).max() < 1e-9

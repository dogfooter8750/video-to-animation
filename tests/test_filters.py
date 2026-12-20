# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""T05 필터 시험: 계단 · 정현 입력의 지연 0 · 이력 구간 · pchip 넘침 없음 · 독립 구현과 같은 값."""
import numpy as np
import pytest

from motion.core import filters as F
from motion.core import rot as R

RNG = np.random.default_rng(55)


# --- One-Euro ---------------------------------------------------------------------------
def reference_one_euro(values, fps, cutoff, beta):
    """의 식 그대로(시험용 기준)."""
    result = np.empty_like(values)
    result[0] = values[0]
    velocity = np.zeros_like(values[0])
    derivative_alpha = 1 / (1 + fps / (2 * np.pi))
    for i in range(1, len(values)):
        velocity += derivative_alpha * ((values[i] - values[i - 1]) * fps - velocity)
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
        alpha = 1 / (1 + fps / (2 * np.pi * (cutoff + beta * speed)))
        result[i] = result[i - 1] + alpha * (values[i] - result[i - 1])
    return result


def test_one_euro_vec_equals_reference_formula():
    x = np.cumsum(RNG.normal(size=(300, 5, 3)) * 0.02, axis=0) + RNG.normal(size=(300, 5, 3)) * 0.01
    for fps, cutoff, beta in [(30.0, 2.7, 4.0), (25.0, 3.0, 1.0), (60.0, 5.0, 0.0)]:
        assert np.allclose(F.one_euro_vec(x, fps, cutoff, beta), reference_one_euro(x, fps, cutoff, beta), atol=1e-13, rtol=0)


def test_one_euro_vec_shapes_and_scalar_series():
    x = RNG.normal(size=(50,))
    y = F.one_euro_vec(x, 30.0, 3.0, 1.0)
    assert y.shape == (50,) and y[0] == x[0]
    x3 = RNG.normal(size=(50, 22, 3))
    assert F.one_euro_vec(x3, 30.0, 3.0, 1.0).shape == (50, 22, 3)
    assert F.one_euro_vec(np.zeros((0, 3)), 30.0, 3.0, 1.0).shape == (0, 3)
    # 상수는 그대로
    c = np.tile([1.0, 2.0, 3.0], (40, 1))
    assert np.allclose(F.one_euro_vec(c, 30.0, 3.0, 1.0), c)


def test_bidir_has_zero_phase_delay_on_sine_while_forward_lags():
    fps, f = 30.0, 1.0
    t = np.arange(300) / fps
    x = np.sin(2 * np.pi * f * t)
    inner = slice(60, 240)  # 양 끝 과도 구간을 뺀 여섯 주기
    t_in = t[inner]

    def fit(y):
        """`y ≈ A·sin(ωt − φ)` 로 맞춰 `(φ[rad, 양수 = 늦음], A)`."""
        w = 2 * np.pi * f
        M = np.stack([np.sin(w * t_in), np.cos(w * t_in)], axis=1)
        a, b = np.linalg.lstsq(M, y[inner], rcond=None)[0]
        return np.arctan2(-b, a), np.hypot(a, b)

    fwd = F.one_euro_vec(x, fps, 3.0, 1.0)
    both = F.bidir(F.one_euro_vec, x, fps, 3.0, 1.0)
    lag_f, amp_f = fit(fwd)
    lag_b, amp_b = fit(both)
    assert np.degrees(lag_f) > 3.0  # 한 방향 필터는 늦는다(시험이 지연을 잡아내는지)
    assert abs(np.degrees(lag_b)) < 0.3  # 두 방향 평균은 지연 0
    assert 0.85 < amp_b < 1.0001  # 진폭은 거의 보존


def test_bidir_step_is_exactly_symmetric_around_the_edge():
    n, k = 200, 100
    x = (np.arange(n) >= k).astype(float)
    y = F.bidir(F.one_euro_vec, x, 30.0, 3.0, 0.0)  # beta 0 = 고정 차단(지연이 가장 잘 드러남)
    assert np.abs(y + y[::-1] - 1.0).max() < 1e-12  # 계단 가운데에 대한 점대칭 = 지연 0
    assert y[k - 1] < 0.5 < y[k]
    assert np.all(np.diff(y) >= -1e-12)  # 단조
    fwd = F.one_euro_vec(x, 30.0, 3.0, 0.0)
    assert np.argmax(fwd > 0.5) > k  # 한 방향은 계단을 늦게 넘는다
    # 벡터(3축)에서도 같다
    x3 = np.stack([x, 2 * x, -x], axis=-1)
    y3 = F.bidir(F.one_euro_vec, x3, 30.0, 3.0, 0.0)
    assert np.allclose(y3[:, 1], 2 * y, atol=1e-12) and np.allclose(y3[:, 2], -y, atol=1e-12)


def test_one_euro_beta_speeds_up_fast_motion():
    fps = 30.0
    x = np.concatenate([np.zeros(30), np.linspace(0, 3, 15), np.full(30, 3.0)])  # 빠른 이동
    slow = F.one_euro_vec(x, fps, 1.0, 0.0)
    fast = F.one_euro_vec(x, fps, 1.0, 5.0)
    assert np.abs(fast - x).max() < np.abs(slow - x).max()  # beta 가 크면 빠를 때 덜 눌러 더 잘 따라간다
    # 정지 구간의 잡음은 두 경우 모두 줄인다
    noise = RNG.normal(size=200) * 0.05
    assert np.std(F.one_euro_vec(noise, fps, 1.0, 5.0)) < 0.7 * np.std(noise)


# --- 쿼터니언 One-Euro ---------------------------------------------------------------------
def test_one_euro_quat_matches_scalar_reference_for_single_axis_rotation():
    """z 축 회전만이면 5.2절 식을 스칼라로 풀어 쓴 기준과 같다."""
    fps, fc_min, beta, fc_d = 30.0, 3.0, 1.0, 1.0
    theta = np.cumsum(RNG.normal(size=200) * 0.05) + RNG.normal(size=200) * 0.02
    g = RNG.uniform(0.3, 1.0, size=200)
    q = R.quat_from_axis_angle(np.tile([0, 0, 1.0], (200, 1)), theta)
    out = F.one_euro_quat(q, fps, fc_min, beta, gain=g, fc_d=fc_d)
    # 기준
    y = theta[0]
    w = 0.0
    ref = [y]
    a_d = 1 / (1 + fps / (2 * np.pi * fc_d))
    for i in range(1, 200):
        d = theta[i] - y
        d = (d + np.pi) % (2 * np.pi) - np.pi
        w += a_d * (d * fps - w)
        a = 1 / (1 + fps / (2 * np.pi * (fc_min + beta * abs(w)))) * g[i]
        y = y + a * d
        ref.append(y)
    got = 2 * np.arctan2(out[:, 3], out[:, 0])
    assert np.abs(((got - np.array(ref)) + np.pi) % (2 * np.pi) - np.pi).max() < 1e-9
    assert np.abs(np.linalg.norm(out, axis=-1) - 1).max() < 1e-12


def test_one_euro_quat_basic_properties():
    q = R.quat_normalize(RNG.normal(size=(60, 26, 4)))
    q0 = np.broadcast_to(q[0], q.shape)
    assert np.allclose(F.one_euro_quat(q0, 30.0, 3.0, 1.0), q0, atol=1e-12)  # 상수는 그대로
    out = F.one_euro_quat(q, 30.0, 3.0, 1.0)
    assert out.shape == q.shape and np.allclose(out[0], q[0])
    # 뼈마다 따로 돈 것과 같다
    for b in (0, 7, 25):
        assert np.allclose(F.one_euro_quat(q[:, b], 30.0, 3.0, 1.0), out[:, b], atol=1e-12)
    # gain = 0 이면 첫 값에서 움직이지 않는다
    stuck = F.one_euro_quat(q, 30.0, 3.0, 1.0, gain=np.zeros(60))
    assert np.allclose(stuck, np.broadcast_to(q[0], q.shape), atol=1e-12)
    # 빈 입력
    assert F.one_euro_quat(np.zeros((0, 4)), 30.0, 3.0, 1.0).shape == (0, 4)


def test_one_euro_quat_is_blind_to_sign_flips():
    base = R.quat_exp(np.cumsum(RNG.normal(size=(120, 3)) * 0.04, axis=0))
    flips = np.where(RNG.random(120) < 0.5, -1.0, 1.0)[:, None]
    a = F.one_euro_quat(base, 30.0, 3.0, 1.0)
    b = F.one_euro_quat(base * flips, 30.0, 3.0, 1.0)
    # 같은 회전 열(부호만 다름) → 결과 회전도 같다
    assert np.abs(R.ang(R.mat_from_quat(a), R.mat_from_quat(b))).max() < 1e-9


def test_gain_lower_means_smoother():
    noise = R.quat_exp(RNG.normal(size=(300, 3)) * 0.1)  # 0 근처 잡음
    full = F.one_euro_quat(noise, 30.0, 3.0, 0.0, gain=np.ones(300))
    low = F.one_euro_quat(noise, 30.0, 3.0, 0.0, gain=np.full(300, 0.3))
    jit = lambda q: np.mean(np.linalg.norm(R.quat_log(R.quat_mul(R.quat_inv(q[:-1]), q[1:])), axis=-1))  # noqa: E731
    assert jit(low) < 0.6 * jit(full) < jit(noise)


def test_bidir_quat_denoises_with_zero_lag():
    fps = 30.0
    t = np.arange(240) / fps
    axis = np.array([0.3, 0.5, 0.8])
    truth = R.quat_from_axis_angle(np.tile(axis, (240, 1)), 1.0 * t)  # 1 rad/s 로 일정하게 돎
    noisy = R.quat_mul(truth, R.quat_exp(RNG.normal(size=(240, 3)) * np.radians(4)))
    fwd = F.one_euro_quat(noisy, fps, 3.0, 1.0)
    both = F.bidir(F.one_euro_quat, noisy, fps, 3.0, 1.0, quat=True)
    err = lambda q: R.ang(R.mat_from_quat(q), R.mat_from_quat(truth))[30:210]  # noqa: E731
    assert err(both).mean() < 0.6 * err(noisy).mean()  # 잡음을 줄인다
    assert err(both).mean() < err(fwd).mean()  # 한 방향보다 낫다(지연이 없으니)
    # 같은 동작의 오차가 한쪽으로 치우치지 않는다: 진행 방향 성분의 평균 편향 ≈ 0
    rv = R.quat_log(R.quat_mul(R.quat_inv(truth), both))[30:210]
    rv_f = R.quat_log(R.quat_mul(R.quat_inv(truth), fwd))[30:210]
    bias_b = abs(rv.mean(axis=0) @ axis / np.linalg.norm(axis))
    bias_f = abs(rv_f.mean(axis=0) @ axis / np.linalg.norm(axis))
    assert bias_b < 0.01 and bias_f > 2 * bias_b


def test_bidir_reverses_per_frame_gain_keyword():
    q = R.quat_exp(np.cumsum(RNG.normal(size=(80, 3)) * 0.05, axis=0))
    g = np.linspace(0.3, 1.0, 80)
    a = F.bidir(F.one_euro_quat, q, 30.0, 3.0, 1.0, gain=g, quat=True)
    fwd = F.one_euro_quat(q, 30.0, 3.0, 1.0, gain=g)
    bwd = F.one_euro_quat(q[::-1], 30.0, 3.0, 1.0, gain=g[::-1])[::-1]
    assert np.allclose(a, R.slerp(fwd, bwd, 0.5), atol=1e-12)
    # gain 을 뒤집지 않으면(잘못된 구현) 결과가 다르다 — 시험이 구분하는지
    wrong = R.slerp(fwd, F.one_euro_quat(q[::-1], 30.0, 3.0, 1.0, gain=g)[::-1], 0.5)
    assert not np.allclose(a, wrong, atol=1e-6)


# --- median3 ---------------------------------------------------------------------------------------
def test_median3():
    x = np.array([0, 0, 9, 0, 0, 1, 2, 3, 100, 4, 5], float)
    y = F.median3(x)
    assert np.array_equal(y, [0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 5])  # 튄 값 제거, 처음 · 끝은 자기 이웃 값
    mono = np.arange(10.0)
    assert np.array_equal(F.median3(mono), mono)  # 단조 열은 그대로
    v = np.stack([x, 2 * x], axis=-1)
    assert np.array_equal(F.median3(v)[:, 1], 2 * y)  # 성분별
    assert np.array_equal(F.median3(np.array([1.0, 5.0])), [1.0, 5.0])
    assert F.median3(np.zeros((0,))).shape == (0,)
    # 입력을 바꾸지 않는다
    z = x.copy()
    F.median3(z)
    assert np.array_equal(z, x)


# --- pchip -------------------------------------------------------------------------------------------
def reference_pchip_eval(ts, vs, modes, t):
    """의 식 그대로(스칼라, 시험용 기준)."""
    n = len(ts)
    if n == 1 or t <= ts[0]:
        return vs[0]
    if t >= ts[-1]:
        return vs[-1]
    i = 0
    while i < n - 2 and t >= ts[i + 1]:
        i += 1
    t0, t1 = ts[i], ts[i + 1]
    v0, v1 = vs[i], vs[i + 1]
    mode = modes[i]
    u = (t - t0) / (t1 - t0)
    if mode == "CONSTANT":
        return v0
    if mode == "LINEAR":
        return v0 + (v1 - v0) * u

    def slope(k):
        if k == 0 or k == n - 1:
            return 0.0
        d0 = (vs[k] - vs[k - 1]) / (ts[k] - ts[k - 1])
        d1 = (vs[k + 1] - vs[k]) / (ts[k + 1] - ts[k])
        if d0 * d1 <= 0:
            return 0.0
        m = (vs[k + 1] - vs[k - 1]) / (ts[k + 1] - ts[k - 1])
        lim = 3.0 * min(abs(d0), abs(d1))
        return max(-lim, min(lim, m))

    m0 = slope(i) * (t1 - t0)
    m1 = slope(i + 1) * (t1 - t0)
    if i > 0 and modes[i - 1] in ("LINEAR",):
        m0 = (v1 - v0)
    if i + 1 < n - 1 and modes[i + 1] in ("LINEAR",):
        m1 = (v1 - v0)
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    return h00 * v0 + h10 * m0 + h01 * v1 + h11 * m1


def random_keys(k, rng=RNG):
    ts = np.cumsum(rng.uniform(1.0, 6.0, size=k))
    return ts, rng.normal(size=k)


def test_pchip_equals_reference_formula_for_all_modes():
    for trial in range(60):
        k = int(RNG.integers(2, 9))
        ts, vs = random_keys(k)
        modes = list(RNG.choice(["BEZIER", "LINEAR", "CONSTANT"], size=k))
        t = np.concatenate([np.linspace(ts[0] - 3, ts[-1] + 3, 120), ts])  # 키 시각도 포함
        got = F.pchip_eval(ts, vs, modes, t)
        want = np.array([reference_pchip_eval(list(ts), list(vs), modes, float(tt)) for tt in t])
        assert np.allclose(got, want, atol=1e-12, rtol=0), (trial, modes)


def test_pchip_never_overshoots_and_hits_keys():
    for _ in range(80):
        k = int(RNG.integers(3, 10))
        ts, vs = random_keys(k)
        t = np.linspace(ts[0], ts[-1], 600)
        y = F.pchip_eval(ts, vs, None, t)
        # 키에서 정확히 그 값
        assert np.allclose(F.pchip_eval(ts, vs, None, ts), vs, atol=1e-12)
        # 구간 안 값은 양 끝 키 값 사이(넘침 없음)
        idx = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, k - 2)
        lo = np.minimum(vs[idx], vs[idx + 1]) - 1e-12
        hi = np.maximum(vs[idx], vs[idx + 1]) + 1e-12
        assert np.all((y >= lo) & (y <= hi))
    # 계단 꼴 키(3차 스플라인은 넘치는 대표 예)
    ts = np.arange(5.0)
    vs = np.array([0, 0, 1, 1, 1], float)
    y = F.pchip_eval(ts, vs, None, np.linspace(0, 4, 400))
    assert y.min() >= -1e-12 and y.max() <= 1 + 1e-12
    # 단조 키는 단조 곡선
    vs = np.array([0, 1, 2.5, 2.6, 7.0])
    y = F.pchip_eval(np.arange(5.0), vs, None, np.linspace(0, 4, 400))
    assert np.all(np.diff(y) >= -1e-12)


def test_pchip_vector_values_scalar_t_and_edges():
    ts = np.array([0.0, 10.0, 25.0, 40.0])
    vs = RNG.normal(size=(4, 3))
    t = np.linspace(-5, 45, 51)
    got = F.pchip_eval(ts, vs, None, t)
    assert got.shape == (51, 3)
    for c in range(3):  # 성분별로 스칼라 결과와 같다
        assert np.allclose(got[:, c], F.pchip_eval(ts, vs[:, c], None, t), atol=1e-14)
    assert F.pchip_eval(ts, vs, None, 12.5).shape == (3,)
    assert np.allclose(F.pchip_eval(ts, vs, None, -100), vs[0]) and np.allclose(F.pchip_eval(ts, vs, None, 99), vs[-1])
    assert np.allclose(F.pchip_eval([5.0], [[1.0, 2.0]], None, 7.0), [1.0, 2.0])  # 키 하나
    with pytest.raises(ValueError):
        F.pchip_eval([0, 1, 1], [0, 1, 2], None, 0.5)  # 시각이 증가하지 않음
    with pytest.raises(ValueError):
        F.pchip_eval([0, 1], [0, 1], ["LINEAR"], 0.5)  # modes 길이
    # 모드: LINEAR 는 직선, CONSTANT 는 왼쪽 키 값 유지
    assert abs(F.pchip_eval([0, 10], [0, 5], ["LINEAR", "LINEAR"], 4.0) - 2.0) < 1e-12
    assert F.pchip_eval([0, 10, 20], [1, 5, 2], ["CONSTANT", "BEZIER", "BEZIER"], 9.9) == 1.0


# --- schmitt -------------------------------------------------------------------------------------------------
def test_schmitt_hysteresis_keeps_state_inside_the_band():
    # 닿음: h < 0.05 켜짐, h > 0.09 꺼짐(낮을수록 켜짐)
    h = np.array([0.2, 0.2, 0.04, 0.06, 0.04, 0.07, 0.04, 0.2, 0.2])
    assert F.schmitt(h, 0.05, 0.09, 0.0, 0.0, 25.0) == [(2, 6)]  # 0.06 · 0.07 은 띠 안이라 떨지 않는다
    simple = F.mask_to_intervals(h < 0.05)  # 문턱 하나였다면 세 조각
    assert simple == [(2, 2), (4, 4), (6, 6)]
    # 높을수록 켜짐(켜짐 > 꺼짐)
    v = np.array([0.0, 0.6, 0.4, 0.55, 0.45, 0.2, 0.0])
    assert F.schmitt(v, 0.5, 0.3, 0.0, 0.0, 25.0) == [(1, 4)]
    # 띠 경계값(같음)은 앞 상태 유지
    assert F.schmitt([0.2, 0.05, 0.09, 0.2], 0.05, 0.09, 0.0, 0.0, 25.0) == []
    assert F.schmitt([0.04, 0.09, 0.09, 0.2], 0.05, 0.09, 0.0, 0.0, 25.0) == [(0, 2)]


def test_schmitt_min_length_and_gap_rules_at_25fps():
    fps = 25.0  # 0.08 초 = 2프레임
    def mk(pattern):  # '1' 켜짐 '0' 꺼짐 → 낮을수록 켜짐 신호
        return np.array([0.0 if c == "1" else 0.2 for c in pattern])
    # 1프레임(0.04 초)짜리는 지우고 2프레임(0.08 초)짜리는 남긴다("보다 짧은" 만 지운다)
    assert F.schmitt(mk("0001000110000"), 0.05, 0.09, 0.08, 0.0, fps) == [(7, 8)]
    # 끊김: 1프레임(0.04)은 잇고 2프레임(0.08)은 잇지 않는다
    assert F.schmitt(mk("0111011100"), 0.05, 0.09, 0.0, 0.08, fps) == [(1, 7)]
    assert F.schmitt(mk("01110011100"), 0.05, 0.09, 0.0, 0.08, fps) == [(1, 3), (6, 8)]
    # 차례: 이어 붙인 뒤에 짧은 것을 지운다 — 1프레임짜리 둘이 1프레임 틈으로 이어져 3프레임(0.12 초)이 되면 남는다
    assert F.schmitt(mk("0010100"), 0.05, 0.09, 0.08, 0.08, fps) == [(2, 4)]
    # 가장자리: 처음부터 켜짐 · 끝까지 켜짐
    assert F.schmitt(mk("1100011"), 0.05, 0.09, 0.0, 0.0, fps) == [(0, 1), (5, 6)]
    assert F.schmitt(mk("1111"), 0.05, 0.09, 0.0, 0.0, fps) == [(0, 3)]
    assert F.schmitt(mk("0000"), 0.05, 0.09, 0.0, 0.0, fps) == []
    assert F.schmitt(np.zeros(0), 0.05, 0.09, 0.0, 0.0, fps) == []


def test_schmitt_nan_keeps_previous_state():
    h = np.array([0.2, 0.04, np.nan, np.nan, 0.04, 0.2, np.nan, 0.2])
    assert F.schmitt(h, 0.05, 0.09, 0.0, 0.0, 25.0) == [(1, 4)]


def test_schmitt_is_fps_independent_in_seconds():
    """같은 시간 길이의 켜짐 · 끊김은 25 · 30 · 60 fps 에서 같은 구간을 낸다."""
    def signal(fps):
        t = np.arange(int(3.0 * fps)) / fps
        on = ((t >= 0.2) & (t < 0.7)) | ((t >= 0.74) & (t < 1.04)) | ((t >= 1.5) & (t < 1.54)) | ((t >= 2.0) & (t < 2.5))
        return np.where(on, 0.0, 0.2)
    res = {}
    for fps in (25.0, 30.0, 60.0):
        res[fps] = [(a / fps, (b + 1) / fps) for a, b in F.schmitt(signal(fps), 0.05, 0.09, 0.08, 0.08, fps)]
        assert len(res[fps]) == 2, (fps, res[fps])  # 틈 0.04 초는 이어지고, 0.04 초 깜빡임은 지워지고, 마지막은 남는다
        assert abs(res[fps][0][0] - 0.2) <= 1.0 / fps and abs(res[fps][0][1] - 1.04) <= 1.0 / fps
        assert abs(res[fps][1][0] - 2.0) <= 1.0 / fps and abs(res[fps][1][1] - 2.5) <= 1.0 / fps


def test_interval_mask_roundtrip():
    m = RNG.random(200) < 0.4
    assert np.array_equal(F.intervals_to_mask(F.mask_to_intervals(m), 200), m)
    assert F.mask_to_intervals([]) == [] and F.mask_to_intervals([False, False]) == []
    assert F.mask_to_intervals([True, True]) == [(0, 1)]

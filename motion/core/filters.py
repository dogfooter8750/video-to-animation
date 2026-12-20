# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""필터 (T05). 엔진 기술 설계 5.2 · 5.5 · 7.2절.

- `one_euro_vec` — 를 옮긴 위치(벡터)용 One-Euro. 속도(미분)는 날것 값의 차로 잰다.
- `one_euro_quat` — 5.2절 회전용. 앞 프레임 **필터 결과**에서 지금 값까지의 회전 벡터 `d = log(y[i−1]⁻¹ ⊗ q[i])` 로 각속도를 잰다.
- `bidir` — 앞 · 뒤 두 방향으로 돌려 평균(위상 지연 0).
- `median3` — 3프레임 중앙값(가장자리는 같은 값을 되풀이해 채운다).
- `pchip_eval` — 을 옮긴 키 보간(넘침 없는 3차, 구간 모드 `BEZIER` · `LINEAR` · `CONSTANT`).
- `schmitt` — 켜짐 · 꺼짐 문턱이 다른(이력) 구간 찾기(5.5절 닿음 · 고정).
모두 순수 numpy. 시간 단위의 인자는 초 · Hz, 프레임 수는 `fps` 로 계산한다(1.4절).
"""
from __future__ import annotations

import numpy as np

from . import rot as R


# ---------------------------------------------------------------------------
# One-Euro
# ---------------------------------------------------------------------------
def _alpha(fc, fps):
    """`alpha(fc) = 1 / (1 + fps / (2π·fc))` — 차단 주파수 `fc`(Hz)의 지수 평활 계수."""
    return 1.0 / (1.0 + fps / (2.0 * np.pi * fc))


def _frame_gain(gain, shape):
    """프레임별 가중 `gain[N]`(또는 `[N,...]`)을 `shape = x.shape[:-1]` 에 맞게 늘린다. 없으면 None."""
    if gain is None:
        return None
    g = np.asarray(gain, dtype=np.float64)
    if g.ndim == 1:
        g = g.reshape((g.shape[0],) + (1,) * (len(shape) - 1))
    return np.broadcast_to(g, shape)


def one_euro_vec(x, fps, fc_min, beta, fc_d=1.0, gain=None):
    """벡터 열 `x[N,...,D]`(또는 스칼라 열 `x[N]`)의 One-Euro 평활. 앞에서 뒤로 한 방향.

    차단 주파수 `fc = fc_min + beta·‖속도‖`(Hz, 속도는 단위/초) — 느릴 때 강하게 · 빠를 때 약하게.
    `gain[N]` 이 있으면 평활 계수에 곱한다(믿음이 낮은 프레임을 더 세게 누를 때 0.3 ~ 1, 5.2절).
    `one_euro`(`fc_d = 1 Hz`)와 같은 식이다.
    """
    x = np.asarray(x, dtype=np.float64)
    scalar = x.ndim == 1
    if scalar:
        x = x[:, None]
    n = x.shape[0]
    y = np.empty_like(x)
    if n == 0:
        return y[:, 0] if scalar else y
    g = _frame_gain(gain, x.shape[:-1])
    y[0] = x[0]
    v = np.zeros_like(x[0])
    a_d = _alpha(fc_d, fps)
    for i in range(1, n):
        v = v + a_d * ((x[i] - x[i - 1]) * fps - v)
        speed = np.linalg.norm(v, axis=-1, keepdims=True)
        a = _alpha(fc_min + beta * speed, fps)
        if g is not None:
            a = a * g[i][..., None]
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y[:, 0] if scalar else y


def one_euro_quat(q, fps, fc_min, beta, gain=None, fc_d=1.0):
    """쿼터니언 열 `q[N,...,4]` 의 One-Euro 평활(5.2절 식), 앞에서 뒤로 한 방향.

        y[0] = q[0];  w_hat = 0
        d      = log(y[i−1]⁻¹ ⊗ q[i])                  # 회전 벡터(rad)
        w_hat += alpha(fc_d)·(d·fps − w_hat)
        a      = alpha(fc_min + beta·‖w_hat‖)·gain[i]
        y[i]   = y[i−1] ⊗ exp(a·d)
    """
    q = np.asarray(q, dtype=np.float64)
    n = q.shape[0]
    y = np.empty_like(q)
    if n == 0:
        return y
    g = _frame_gain(gain, q.shape[:-1])
    y[0] = q[0]
    w_hat = np.zeros(q.shape[1:-1] + (3,))
    a_d = _alpha(fc_d, fps)
    for i in range(1, n):
        d = R.quat_log(R.quat_mul(R.quat_inv(y[i - 1]), q[i]))
        w_hat = w_hat + a_d * (d * fps - w_hat)
        a = _alpha(fc_min + beta * np.linalg.norm(w_hat, axis=-1, keepdims=True), fps)
        if g is not None:
            a = a * g[i][..., None]
        y[i] = R.quat_normalize(R.quat_mul(y[i - 1], R.quat_exp(a * d)))
    return y


def bidir(fn, x, *args, quat: bool = False, per_frame=("gain",), **kwargs):
    """`fn(x, *args, **kwargs)` 를 앞 · 뒤 두 방향으로 돌려 평균한다(위상 지연 0).

    값(벡터)은 산술 평균, `quat=True` 면 구면 평균(`slerp(앞, 뒤, 0.5)`). 뒤 방향은 열을 뒤집어 돌린 뒤 다시 뒤집는다.
    `per_frame` 에 든 이름의 키워드 인자(기본 `gain`)는 프레임마다 있는 배열이라 뒤 방향에서 함께 뒤집는다 — 키워드로 넘길 것.
    """
    x = np.asarray(x, dtype=np.float64)
    fwd = fn(x, *args, **kwargs)
    kw_rev = {k: (np.asarray(v)[::-1] if k in per_frame and v is not None else v) for k, v in kwargs.items()}
    bwd = fn(x[::-1], *args, **kw_rev)[::-1]
    return R.slerp(fwd, bwd, 0.5) if quat else 0.5 * (fwd + bwd)


def median3(x):
    """0 번 축(프레임)을 따라 3프레임 중앙값. 처음 · 끝은 자기 값을 되풀이해 채운다(그 자리의 값은 그대로 유지된다)."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < 3:
        return x.copy()
    prev = np.concatenate([x[:1], x[:-1]], axis=0)
    nxt = np.concatenate([x[1:], x[-1:]], axis=0)
    return np.median(np.stack([prev, x, nxt], axis=0), axis=0)


# ---------------------------------------------------------------------------
# 키 보간
# ---------------------------------------------------------------------------
def _key_slopes(ts, vs):
    """키마다 접선(단위 시간당). 양 끝 · 극값은 0, 아니면 양옆을 잇는 기울기를 `3·min(|d0|,|d1|)` 로 자른다(넘침 방지)."""
    K = len(ts)
    m = np.zeros_like(vs)
    if K < 3:
        return m
    dt0 = (ts[1:-1] - ts[:-2]).reshape((-1,) + (1,) * (vs.ndim - 1))
    dt1 = (ts[2:] - ts[1:-1]).reshape((-1,) + (1,) * (vs.ndim - 1))
    d0 = (vs[1:-1] - vs[:-2]) / dt0
    d1 = (vs[2:] - vs[1:-1]) / dt1
    mid = (vs[2:] - vs[:-2]) / (dt0 + dt1)
    lim = 3.0 * np.minimum(np.abs(d0), np.abs(d1))
    s = np.clip(mid, -lim, lim)
    m[1:-1] = np.where(d0 * d1 <= 0, 0.0, s)
    return m


def pchip_eval(ts, vs, modes, t):
    """키 시각 `ts[K]`(증가), 값 `vs[K,...]`, 구간 보간 `modes[K]`(왼쪽 키 기준: `BEZIER` 기본 · `LINEAR` · `CONSTANT`)에서 시각 `t` 의 값.

    `t` 는 스칼라 또는 배열 `[M]` → 결과 `[...]` 또는 `[M,...]`. 키 밖은 처음 · 끝 값을 유지한다.
    `BEZIER` 구간은 넘침 없는 3차 에르미트(구간 안 값이 두 키 값 사이를 벗어나지 않는다). 이웃 구간이 `LINEAR` 면 그쪽 끝의 접선을
    구간 기울기로 둔다. 과 같은 식(벡터 값 · 배열 `t` 로 넓힘).
    """
    ts = np.asarray(ts, dtype=np.float64)
    vs = np.asarray(vs, dtype=np.float64)
    K = len(ts)
    if K == 0:
        raise ValueError("키가 없다")
    if np.any(np.diff(ts) <= 0):
        raise ValueError("ts 는 증가해야 한다")
    modes = ["BEZIER"] * K if modes is None else list(modes)
    if len(modes) != K:
        raise ValueError("modes 길이가 키 수와 다르다")
    t_arr = np.asarray(t, dtype=np.float64)
    scalar_t = t_arr.ndim == 0
    t_arr = np.atleast_1d(t_arr)
    out = np.empty((len(t_arr),) + vs.shape[1:])
    if K == 1:
        out[:] = vs[0]
        return out[0] if scalar_t else out
    slope = _key_slopes(ts, vs)
    for j, tv in enumerate(t_arr):
        if tv <= ts[0]:
            out[j] = vs[0]
            continue
        if tv >= ts[-1]:
            out[j] = vs[-1]
            continue
        i = int(np.searchsorted(ts, tv, side="right") - 1)
        i = min(i, K - 2)
        h = ts[i + 1] - ts[i]
        u = (tv - ts[i]) / h
        v0, v1 = vs[i], vs[i + 1]
        mode = modes[i]
        if mode == "CONSTANT":
            out[j] = v0
            continue
        if mode == "LINEAR":
            out[j] = v0 + (v1 - v0) * u
            continue
        m0 = slope[i] * h
        m1 = slope[i + 1] * h
        if i > 0 and modes[i - 1] == "LINEAR":
            m0 = v1 - v0
        if i + 1 < K - 1 and modes[i + 1] == "LINEAR":
            m1 = v1 - v0
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        out[j] = h00 * v0 + h10 * m0 + h01 * v1 + h11 * m1
    return out[0] if scalar_t else out


# ---------------------------------------------------------------------------
# 이력(슈미트) 구간
# ---------------------------------------------------------------------------
def mask_to_intervals(mask):
    """불 열 → `[(start, end), …]` (양 끝 포함, 프레임 번호)."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    pad = np.concatenate([[False], m, [False]])
    edge = np.flatnonzero(pad[1:] != pad[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edge[::2], edge[1::2])]


def intervals_to_mask(intervals, n):
    m = np.zeros(n, dtype=bool)
    for a, b in intervals:
        m[a:b + 1] = True
    return m


def schmitt(x, on, off, min_len_s, merge_gap_s, fps):
    """이력 문턱으로 켜진 구간을 찾는다. 돌려주는 값: `[(start, end), …]` (프레임 번호, 양 끝 포함).

    - `on < off`(낮을수록 켜짐 — 닿음 `h`): `x < on` 이면 켜지고 `x > off` 이면 꺼진다.
    - `on > off`(높을수록 켜짐): `x > on` 이면 켜지고 `x < off` 이면 꺼진다.
    두 문턱 사이(경계 포함)에서는 앞 상태를 유지한다 — 문턱 근처에서 떨지 않는다. 처음 상태는 첫 프레임이 켜짐 조건이면 켜짐, 아니면 꺼짐.
    NaN 은 어느 조건도 만족하지 않아 앞 상태가 이어진다.
    그 뒤 **차례대로**: (1) `merge_gap_s` 보다 짧은 끊김(꺼진 구간)을 이어 붙이고 (2) `min_len_s` 보다 짧은 켜진 구간을 지운다.
    ('보다 짧은' = 프레임 수/fps < 문턱. 25 fps 에서 0.08 초는 2프레임이라 2프레임짜리는 남는다.) 클립 끝에 닿은 구간도 같은 규칙이다.
    """
    x = np.asarray(x, dtype=np.float64)
    low_is_on = on < off
    state = False
    mask = np.zeros(len(x), dtype=bool)
    for i, v in enumerate(x):
        if low_is_on:
            turn_on, turn_off = v < on, v > off
        else:
            turn_on, turn_off = v > on, v < off
        if i == 0:
            state = bool(turn_on)
        elif state and turn_off:
            state = False
        elif (not state) and turn_on:
            state = True
        mask[i] = state
    eps = 1e-9
    intervals = mask_to_intervals(mask)
    merged: list[list[int]] = []
    for a, b in intervals:
        if merged and (a - merged[-1][1] - 1) / fps < merge_gap_s - eps:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if (b - a + 1) / fps >= min_len_s - eps]

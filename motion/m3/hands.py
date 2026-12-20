# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""시간 풀이 (아) 손 · 무기 — 몸에 적용하는 쪽 (T21). 엔진 기술 설계 5.8절 ④ 적용 · ⑤ 두 손 쥠.

`blade.py` 가 칼 방향(`dir_w`, `conf`)을 구하고, 이 파일이 그것을 오른 손목 회전에 싣고(`apply_sword`) 두 손 쥠 구간의 왼팔을 칼자루 뒤쪽에 맞춘다(`two_hand`).

- 표준 골격 · 좌표는 1 · 2절을 따른다. 모든 회전은 뼈 **세계 회전** 쿼터니언 `rot_w[N, 26, 4]`(`[w, x, y, z]`), 위치는 `heads[N, 26, 3]`(FK 머리).
- 칼끝 방향 = 오른손 로컬 `+Z`, 쥔 점 = 손목 + `Rw·grip.local`(대상 리그 계약 `grip`). 왼손 쥔 점은 좌우 거울(`x` 부호만 반대).
- `two_hand` 가 바꾸는 뼈는 `LeftArm` · `LeftForeArm` · `LeftHand` 뿐이다(이웃 뼈 · `Hips` 는 그대로).
  호출하는 쪽이 FK 머리(`heads`)를 같은 `rot_w` · 뿌리에서 다시 만들어 넘긴다.
"""
from __future__ import annotations

import numpy as np

from ..core import ik
from ..core import rot as R
from ..core import skeleton as sk
from ..core.filters import schmitt

TWO_HAND_ON_M = 0.20          # 왼 손목 ~ 오른손 쥔 점 거리가 이보다 가까우면 켠다(5.8절 ⑤)
TWO_HAND_OFF_M = 0.30         # 이보다 멀면 끈다(이력)
TWO_HAND_MIN_S = 0.20         # 이보다 짧은 구간은 지운다
# R1.9 두 손 쥠의 왼 팔꿈치 방향: FK 팔꿈치 쪽과 '아래 + 바깥' 사전을 섞고(ELBOW_MIX = FK 의 몫), FK 쪽 성분이 ELBOW_MIN_M 보다 짧으면 사전만 쓴다.
# 앞 프레임과 반대쪽이면 앞 프레임을 잇고, 이어진 프레임끼리 ±ELBOW_SMOOTH 프레임 삼각 창으로 고른다(프레임마다 따로 정하면 팔꿈치가 뒤집힌다)
ELBOW_MIX = 0.5
ELBOW_MIN_M = 0.03
ELBOW_SMOOTH = 2
SCREEN_ON_FRAC = 0.12         # 엔진 손이 무효인 프레임: 두 손목 화소 거리 < 0.12 H 면 가까운 것으로(= 켜는 문턱과 같은 값에 대응)
RAMP_FRAMES = 2               # 구간 가장자리 가중 — 안쪽 2프레임이 1/3 · 2/3(`m5.export.grip_weights` 와 같다)
# 개정 4 두 손 쥠의 놓는 법(`place="nearest"`): 왼손을 자루 축 위에서 지금 손목에 가장 가까운 자리에 놓는다. 자루 위 자리는 오른손 쥔 점에서 뒤로
# `hilt_back × HILT_RANGE` 안으로 자른다(두 손이 겹치지 않게 · 자루 끝을 넘지 않게). 그 자리까지의 거리 ρ 로 '쥐고 있는가'를 이력으로 가른다: ρ < NEAR 에서 쥐기 시작해
# ρ > FAR 까지 쥔 것으로 본다(프레임마다 따로 가르면 왼팔이 자루와 제자리 사이를 오간다). 쥐지 않은 프레임(아직 손이 자루에 안 온 구간)은 끌어오지 않는다.
# 쥔 프레임에서도 손목은 자루에서 DEAD 떨어진 자리까지만 끌어온다 — 손목에서 쥔 점까지의 치수 · 왼손 틀 가정이 그만큼은 틀린다(이미 제자리인 손을 밀지 않는다).

HILT_RANGE = (0.5, 1.75)
TWO_HAND_NEAR_M = 0.10
TWO_HAND_FAR_M = 0.25
TWO_HAND_DEAD_M = 0.05
FLIP_XY = np.diag([-1.0, -1.0, 1.0])   # 개정 2 까지의 왼손 틀(오른손 틀의 X · Y 뒤집기 — 5단계). 이 골격에서는 틀렸다 — `left_grip_frame`. 견주는 데만 쓴다


def grip_local(Tg, side: str = "R") -> np.ndarray:
    """손목 기준 쥔 점(손 로컬). 계약 `grip.local` 은 오른손 값이고 왼손은 `x` 부호만 반대(거울)."""
    g = np.asarray(Tg.grip["local"], dtype=np.float64)
    return g.copy() if side == "R" else np.array([-g[0], g[1], g[2]])


LEFT_FRAME = np.eye(3)                  # 두 손 쥠의 왼손 틀 = 오른손 틀 × 이것(개정 3: 그대로). "fk" 를 주면 엔진이 본 왼손을 자루 방향에 맞춘다(재 본 후보 — 설계 문서 R3.6)


def left_grip_frame(Rh_R, Rh_L_fk=None) -> np.ndarray:
    """두 손 쥠의 왼손 세계 틀 `[3, 3]`(개정 3) = **오른손 세계 틀 그대로**.

    마네킹의 왼손 틀은 오른손 틀의 거울에서 로컬 X 만 뒤집은 것이다(쉼 자세: 두 손 다 로컬 +Z 가 엄지 쪽, 손바닥은 오른손 −X · 왼손 +X).
    그래서 두 손이 한 자루를 쥐면(두 엄지가 칼끝 쪽 · 두 손바닥이 자루를 사이에 두고 마주 본다) 왼손의 세계 틀이 오른손의 세계 틀과 같다.
    """
    if isinstance(LEFT_FRAME, str):                              # "fk": 엔진이 본 왼손을 가장 조금 돌려 로컬 Z 를 자루 방향에 맞춘다
        return R.shortest_arc(Rh_L_fk[:, 2], Rh_R[:, 2]) @ Rh_L_fk
    return Rh_R @ np.asarray(LEFT_FRAME, dtype=np.float64)


def right_hand_frame(Tg, rot_w) -> np.ndarray:
    """오른손 세계 회전 행렬 `[N, 3, 3]`."""
    return R.mat_from_quat(np.asarray(rot_w, dtype=np.float64)[..., Tg.i("RightHand"), :])


def wrist_dir(Tg, rot_w) -> np.ndarray:
    """지금 오른 손목 회전이 뜻하는 칼끝 방향(`Rw[RightHand]·(0,0,1)`) `[N, 3]`."""
    return right_hand_frame(Tg, rot_w)[..., :, 2]


def grip_point(Tg, rot_w, heads, side: str = "R") -> np.ndarray:
    """쥔 점의 위치 `[N, 3]` = 손 머리 + `Rw[손]·grip.local`."""
    h = Tg.i("RightHand" if side == "R" else "LeftHand")
    Rm = R.mat_from_quat(np.asarray(rot_w, dtype=np.float64)[..., h, :])
    return np.asarray(heads)[..., h, :] + np.einsum("...ij,j->...i", Rm, grip_local(Tg, side))


# ---------------------------------------------------------------------------
# ④ 적용
# ---------------------------------------------------------------------------
def apply_sword(Tg, rot_w, dir_w, conf) -> np.ndarray:
    """오른 손목 회전에 칼 방향을 싣는다: `R_new = Rot(d_wrist → d) · Rw[RightHand]`(최단 호 회전 — 칼끝 축 둘레의 비틀림(날 방향)은 그대로).

    `dir_w[N, 3]`: 칼끝 방향(세계 · 단위), `conf[N]`: 믿음. `conf ≤ 0` 이거나 `dir_w` 가 유한하지 않은 프레임은 바꾸지 않는다(칼이 없는 클립 ·
    `weapon = none` 은 `conf = 0` 으로 들어와 그대로 나간다). `Sword` 뼈는 손을 따라 `Rw[Sword] = Rw[RightHand]·rest_rel[Sword]` 로 다시 놓는다.
    새 쿼터니언의 부호는 원래 값과 같은 쪽으로 맞춘다. 입력은 건드리지 않는다.
    """
    rot_w = np.asarray(rot_w, dtype=np.float64)
    dir_w = np.asarray(dir_w, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    out = rot_w.copy()
    ih, isw = Tg.i("RightHand"), Tg.i("Sword")
    gate = np.isfinite(dir_w).all(axis=-1) & (conf > 0.0)
    if not gate.any():
        return out
    Rh = R.mat_from_quat(rot_w[gate, ih])
    d_cur = Rh[:, :, 2]
    d_new = dir_w[gate] / np.maximum(np.linalg.norm(dir_w[gate], axis=-1, keepdims=True), 1e-12)
    Rn = R.shortest_arc(d_cur, d_new) @ Rh
    qh = R.quat_from_mat(Rn)
    qh = np.where(np.sum(qh * rot_w[gate, ih], axis=-1, keepdims=True) < 0, -qh, qh)
    out[gate, ih] = qh
    qs = R.quat_from_mat(Rn @ Tg.rest_rel[isw])
    qs = np.where(np.sum(qs * rot_w[gate, isw], axis=-1, keepdims=True) < 0, -qs, qs)
    out[gate, isw] = qs
    return out


# ---------------------------------------------------------------------------
# ⑤ 두 손 쥠
# ---------------------------------------------------------------------------
def elbow_poles(frames, S, E_fk, W_t, out_dir, mix: float = ELBOW_MIX, min_m: float = ELBOW_MIN_M, smooth: int = ELBOW_SMOOTH) -> np.ndarray:
    """두 손 쥠 프레임들의 왼 팔꿈치 방향 `[M,3]`(단위 벡터 — 어깨 → 손목 선에 수직). `frames[M]` 프레임 번호(오름차순), `S[N,3]` 어깨 · `E_fk[N,3]` FK 팔꿈치 ·
    `W_t[M,3]` 손목 목표 · `out_dir[N,3]` 몸 바깥 쪽(오른 어깨 → 왼 어깨).

    `p` = FK 팔꿈치의 수직 성분, `f` = 사전 `(아래 + 0.5·바깥)` 의 수직 성분. `‖p‖ < min_m` 이면 `f̂`, 아니면 `mix·p̂ + (1 − mix)·f̂`. 이어진 프레임에서 앞 프레임과
    내적이 음수면 앞 프레임의 것을 쓰고, 이어진 프레임끼리 ±`smooth` 프레임 삼각 창으로 평균한다."""
    frames = np.asarray(frames, dtype=np.int64)
    M = len(frames)
    out = np.zeros((M, 3))
    if M == 0:
        return out
    S, E_fk, out_dir = np.asarray(S, dtype=np.float64), np.asarray(E_fk, dtype=np.float64), np.asarray(out_dir, dtype=np.float64)
    prev = None
    for j, f in enumerate(frames):
        u = W_t[j] - S[f]
        u = u / max(np.linalg.norm(u), 1e-12)
        p_ = (E_fk[f] - S[f]) - u * float((E_fk[f] - S[f]) @ u)
        o = out_dir[f] / max(np.linalg.norm(out_dir[f]), 1e-12)
        prior = np.array([0.0, 0.0, -1.0]) + 0.5 * o
        f_ = prior - u * float(prior @ u)
        fn, pn = np.linalg.norm(f_), np.linalg.norm(p_)
        f_hat = f_ / fn if fn > 1e-9 else np.zeros(3)
        v = f_hat if pn < min_m else mix * (p_ / pn) + (1.0 - mix) * f_hat
        vn = np.linalg.norm(v)
        v = v / vn if vn > 1e-9 else (prev if prev is not None else np.array([0.0, 0.0, -1.0]))
        if prev is not None and j > 0 and frames[j] - frames[j - 1] == 1 and float(v @ prev) < 0.0:
            v = prev
        out[j] = v
        prev = v
    if smooth > 0 and M > 1:
        sm = out.copy()
        for j in range(M):
            acc = np.zeros(3)
            for k in range(-smooth, smooth + 1):
                i = j + k
                if 0 <= i < M and abs(int(frames[i]) - int(frames[j])) == abs(k):
                    acc += (smooth + 1 - abs(k)) * out[i]
            nrm = np.linalg.norm(acc)
            sm[j] = acc / nrm if nrm > 1e-9 else out[j]
        out = sm
    return out
def screen_distance(K, T_wc, heads, Tg) -> np.ndarray:
    """엔진 손이 무효인 프레임의 대용 거리: 두 손목(왼 · 오른 `*Hand` 머리)의 화소 거리 `[N]`(px). `T_wc[N, 4, 4]`(카메라 → 세계), `heads` 는 세계 좌표."""
    from ..core import camera as cam
    Xc = cam.apply_T(cam.invert_T(np.asarray(T_wc, dtype=np.float64))[:, None], np.asarray(heads, dtype=np.float64))
    uv = cam.project(K, Xc)
    return np.linalg.norm(uv[:, Tg.i("LeftHand")] - uv[:, Tg.i("RightHand")], axis=-1)


def ramp_weights(n: int, intervals, ramp: int = RAMP_FRAMES) -> np.ndarray:
    """구간(양 끝 포함) 안에서 가장자리 `ramp` 프레임이 `1/(ramp+1)`, `2/(ramp+1)`… → 1 이 되는 가중 `[n]`."""
    w = np.zeros(n)
    for s, e in intervals:
        for i in range(max(int(s), 0), min(int(e), n - 1) + 1):
            w[i] = max(w[i], min(1.0, (i - s + 1) / (ramp + 1), (e - i + 1) / (ramp + 1)))
    return w


def two_hand_distance(Tg, rot_w, heads, hand_valid=None, screen=None) -> np.ndarray:
    """프레임별 '두 손이 얼마나 가까운가'(m): 왼 손목 ~ 오른손 쥔 점. 엔진 손이 무효인 프레임은 `screen`(`{"dist_px": [N], "box_h": [N]｜스칼라}`)이 있으면
    화소 거리를 같은 눈금으로 바꿔 쓴다(`0.12 H` 가 켜는 문턱 `0.20 m` 에 대응 — 꺼는 문턱 `0.30 m` ↔ `0.18 H`)."""
    heads = np.asarray(heads, dtype=np.float64)
    d3 = np.linalg.norm(heads[:, Tg.i("LeftHand")] - grip_point(Tg, rot_w, heads, "R"), axis=-1)
    if screen is None or hand_valid is None:
        return d3
    hv = np.asarray(hand_valid, dtype=bool)
    ok = hv.all(axis=-1) if hv.ndim == 2 else hv
    box_h = np.broadcast_to(np.asarray(screen["box_h"], dtype=np.float64), d3.shape)
    eq = np.asarray(screen["dist_px"], dtype=np.float64) / np.maximum(SCREEN_ON_FRAC * box_h, 1e-9) * TWO_HAND_ON_M
    return np.where(ok | ~np.isfinite(eq), d3, eq)


def two_hand_weight(Tg, rot_w, heads, hand_valid, fps: float, screen=None, on: float = TWO_HAND_ON_M, off: float = TWO_HAND_OFF_M,
                    min_len_s: float = TWO_HAND_MIN_S):
    """두 손 쥠 구간과 가중. 돌려주는 값 `(weight[N], intervals[(start, end)], dist[N])`.

    켜짐 `dist < on` · 꺼짐 `dist > off`(이력), `min_len_s` 보다 짧은 구간은 지운다(5.8절 ⑤). 가중은 구간 안에서 가장자리 2프레임이 1/3 · 2/3.
    """
    dist = two_hand_distance(Tg, rot_w, heads, hand_valid, screen)
    n = len(dist)
    ivals = schmitt(dist, on, off, min_len_s, 0.0, fps)
    return ramp_weights(n, ivals), [(int(a), int(b)) for a, b in ivals], dist


def hilt_span(Tg) -> tuple:
    """왼손 쥔 점이 놓일 수 있는 자루 위 구간 `(가까운 끝, 먼 끝)`(m, 오른손 쥔 점에서 뒤로). 계약에 `grip.hilt_range` 가 있으면 그 값, 없으면 `hilt_back × HILT_RANGE`."""
    hr = Tg.grip.get("hilt_range")
    if hr is not None:
        return float(hr[0]), float(hr[1])
    hb = float(Tg.grip["hilt_back"])
    return HILT_RANGE[0] * hb, HILT_RANGE[1] * hb


def two_hand(Tg, rot_w, heads, hand_valid, fps: float, screen=None, info: dict | None = None, on: float = TWO_HAND_ON_M,
             off: float = TWO_HAND_OFF_M, min_len_s: float = TWO_HAND_MIN_S, force=None, place: str = "fixed",
             near: float = TWO_HAND_NEAR_M, far: float = TWO_HAND_FAR_M, dead: float = TWO_HAND_DEAD_M):
    """두 손 쥠(5.8절 ⑤): `(rot_w, weight[N])`.

    켜진 구간에서 왼손 쥔 점 목표 `G_L = G_R − hilt_back·d`(`d` = 지금 오른손의 칼끝 방향), 왼손 회전 = 오른손 세계 틀 그대로(개정 3 — `left_grip_frame`),
    왼팔은 두 뼈 해석 IK. 구간 가장자리는 `weight`(2프레임)로 손목 위치 · 손 회전을 섞는다.
    팔꿈치 방향(R1.9): 프레임마다 FK 팔꿈치 쪽만 보면 그 성분이 작은 프레임에서 팔꿈치가 뒤집힌다. 그래서
    FK 팔꿈치 쪽과 '아래 + 몸 바깥' 사전을 섞고(`elbow_poles`), 앞 프레임과 반대쪽이면 앞 프레임을 잇고, 이어진 프레임끼리 짧은 창으로 고른다.
    `rot_w` 는 `apply_sword` 를 거친 뒤의 값을 넣는다(`d` 가 최종 칼 방향이 되도록), `heads` 는 그 `rot_w` 와 같은 FK 머리.
    `info` 딕셔너리를 주면 `intervals` · `dist` · `unreached`(손목이 닿지 못한 프레임)를 채운다. 입력은 건드리지 않는다.
    `force[N]`(R1.9, bool): 에이전트가 두 손 쥠을 **켠** 프레임. 스스로 찾은 구간과 합쳐(이어 붙은 것은 한 구간으로) 건다 — 켠 구간을 조각마다 따로 부르면
    조각 경계마다 가장자리 섞임(2프레임)이 들어가 왼팔 · 왼손이 FK 쪽으로 갔다 온다.
    `place`(개정 4): 왼손을 자루의 어디에 놓나. `"fixed"` = 오른손 쥔 점에서 뒤로 `hilt_back`(옛 법) · `"nearest"` = **자루 축 위에서 지금 손목에 가장 가까운 자리**
    (`hilt_span` 안으로 자른다). `"nearest"` 에서는 그 자리까지의 거리 ρ 로 쥐고 있는가를 이력으로 가른다(`ρ < near` 에서 쥐기 시작 · `ρ > far` 에서 놓음 · `min_len_s` 보다
    짧은 구간은 지운다) — 쥐지 않은 프레임은 걸지 않는다(아직 손이 자루에 안 왔다). 쥔 프레임의 손목은 자루에서 `dead` 떨어진 자리까지만 끌어온다(`ρ ≤ dead` 면 그대로).
    돌려주는 `weight` 는 실제로 건 가중이다(`"nearest"` 에서 쥐지 않은 프레임은 0, 쥔 구간의 가장자리 2프레임은 1/3 · 2/3). `info` 에 `s`(자루 위 자리 m) ·
    `rho_m`(자루 위 자리까지의 거리) · `pull_m`(손목을 끌어온 거리) · `held`(쥔 구간) · `released`(켰지만 쥐지 않은 것으로 본 프레임)를 더한다.
    """
    rot_w = np.asarray(rot_w, dtype=np.float64)
    heads = np.asarray(heads, dtype=np.float64)
    weight, ivals, dist = two_hand_weight(Tg, rot_w, heads, hand_valid, fps, screen, on, off, min_len_s)
    if force is not None:
        from ..core.filters import mask_to_intervals
        m = np.asarray(force, dtype=bool).copy()
        for a_, b_ in ivals:
            m[int(a_):int(b_) + 1] = True
        ivals = [(int(a_), int(b_)) for a_, b_ in mask_to_intervals(m)]
        weight = ramp_weights(len(m), ivals)
    out = rot_w.copy()
    iA, iF, iH = Tg.i("LeftArm"), Tg.i("LeftForeArm"), Tg.i("LeftHand")
    rh = Tg.i("RightHand")
    L1, L2 = float(Tg.length[iA]), float(Tg.length[iF])
    hilt_back = float(Tg.grip["hilt_back"])
    gR, gL = grip_local(Tg, "R"), grip_local(Tg, "L")
    unreached = []
    if place not in ("fixed", "nearest"):
        raise ValueError(f"place 는 'fixed'｜'nearest' 다: {place!r}")
    s_lo, s_hi = hilt_span(Tg)
    n_all = len(weight)
    s_at, rho_at, pull, released, held = np.full(n_all, np.nan), np.full(n_all, np.nan), np.full(n_all, np.nan), [], []
    weight = np.array(weight, dtype=np.float64, copy=True)
    frames = np.flatnonzero(weight > 0.0)
    # 1) 프레임마다 손목 목표
    tgt, RhL, axis_pt = {}, {}, {}
    for f in frames:
        Rm = R.mat_from_quat(rot_w[f])
        Rh_R = Rm[rh]
        G_R = heads[f, rh] + Rh_R @ gR
        RhL[f] = left_grip_frame(Rh_R, Rm[iH])
        if place == "nearest":
            W0 = G_R - RhL[f] @ gL                                            # 왼손 쥔 점이 오른손 쥔 점에 겹칠 때의 손목 자리(자루 축 위의 한 점)
            s = float(np.clip((W0 - heads[f, iH]) @ Rh_R[:, 2], s_lo, s_hi))   # 지금 손목에 가장 가까운 자루 위 자리 — 오른손 쥔 점에서 뒤로 s
            axis_pt[f] = W0 - s * Rh_R[:, 2]
            s_at[f], rho_at[f] = s, float(np.linalg.norm(axis_pt[f] - heads[f, iH]))
        else:
            axis_pt[f] = G_R - hilt_back * Rh_R[:, 2] - RhL[f] @ gL
            s_at[f] = hilt_back
    if place == "nearest":
        # 쥐고 있는가: 자루 위 자리까지의 거리 ρ 의 이력(켠 프레임 밖은 멀다고 본다). 쥔 구간에만 건다 — 가장자리 가중도 쥔 구간에서 다시 낸다
        held = [(int(a_), int(b_)) for a_, b_ in schmitt(np.where(np.isfinite(rho_at), rho_at, np.inf), float(near), float(far), min_len_s, 0.0, fps)]
        w_held = ramp_weights(n_all, held)
        released = [int(f) for f in frames if w_held[f] <= 0.0]
        weight = np.minimum(weight, w_held)
        frames = np.flatnonzero(weight > 0.0)
    for f in frames:
        w = float(weight[f])
        W_fk = heads[f, iH]
        if place == "nearest":
            d_ax = R.mat_from_quat(rot_w[f])[rh][:, 2]
            v = W_fk - axis_pt[f]
            v_perp = v - float(v @ d_ax) * d_ax                                # 자루 축에 수직인 몫만 남긴다(축 방향은 자루 구간 안의 자리 s 로 맞춘다)
            n_perp = float(np.linalg.norm(v_perp))
            W_goal = axis_pt[f] + v_perp * min(1.0, float(dead) / max(n_perp, 1e-12))   # 자루에서 dead 떨어진 자리까지만 — 그 안이면 손목은 그대로
            pull[f] = float(np.linalg.norm(W_goal - W_fk))
        else:
            W_goal = axis_pt[f]
        tgt[f] = (1.0 - w) * W_fk + w * W_goal
    # 2) 팔꿈치 방향: 섞기 → 앞 프레임 잇기 → 짧은 창으로 고르기
    poles = elbow_poles(frames, heads[:, iA], heads[:, iF], np.array([tgt[f] for f in frames]) if len(frames) else np.zeros((0, 3)),
                        heads[:, Tg.i("LeftArm")] - heads[:, Tg.i("RightArm")])
    for j, f in enumerate(frames):
        w = float(weight[f])
        Rm = R.mat_from_quat(rot_w[f])
        S, E_fk, W_fk = heads[f, iA], heads[f, iF], heads[f, iH]
        Rh_L = RhL[f]
        W_t = tgt[f]
        E, reached = ik.two_bone_ik(S, W_t, L1, L2, poles[j])
        Tc, _ = ik.clamp_target(S, W_t, L1, L2)
        if not bool(reached):
            unreached.append(int(f))
        # 위팔: FK 방향 → IK 방향 최단 호. 아래팔: 위팔의 회전을 이어받은 뒤 최단 호
        dA = R.shortest_arc((E_fk - S) / L1, (E - S) / L1)
        RA = dA @ Rm[iA]
        RF0 = dA @ Rm[iF]
        dF = R.shortest_arc(RF0[:, 1], (Tc - E) / max(np.linalg.norm(Tc - E), 1e-12))
        RF = dF @ RF0
        qH = R.slerp(R.quat_from_mat(Rm[iH]), R.quat_from_mat(Rh_L), w)
        for b, q in ((iA, R.quat_from_mat(RA)), (iF, R.quat_from_mat(RF)), (iH, qH)):
            out[f, b] = q if float(q @ rot_w[f, b]) >= 0 else -q
    if info is not None:
        info.update({"intervals": ivals, "dist": dist, "unreached": unreached, "place": place, "s": s_at, "rho_m": rho_at, "pull_m": pull, "held": held, "released": released})
    return out, weight


# ---------------------------------------------------------------------------
# AI 다듬기 고침(R1.9): 한 프레임의 팔을 손 목표에 보낸다
# ---------------------------------------------------------------------------
def reach(Tg, rot_w_f, root_f, side: str, pos_w, what: str = "grip", pole_hint=None) -> dict:
    """[M4 가 부른다 — 손 화소(쥔 점 · 손목 · 왼손 자리)의 키 프레임 목표] 한 프레임의 팔(위팔 · 아래팔)을 두 뼈 IK 로 풀어 손을 세계 자리 `pos_w` 에 보낸다.

    받는 값: `side` = `"L"｜"R"` · `what` = `"grip"`(쥔 점 — 손바닥 안 칼자루 자리, `grip_point`)｜`"wrist"`(손목 = `*Hand` 뼈의 머리) · `pos_w[3]` 세계 자리.
    `pole_hint[3]`(없어도 된다) = 팔꿈치가 향할 쪽(세계 벡터). 안 주면 지금 FK 의 팔꿈치 쪽을 잇는다. 앞 키의 결과(`elbow_dir`)를 다음 키에 주면 키 사이에서
    팔꿈치가 반대쪽으로 넘어가지 않는다.
    내는 값 `dict`(입력은 건드리지 않는다)
      - `rot_w`: `{"<Left｜Right>Arm": q, "…ForeArm": q, "…Hand": q}` — 손의 세계 회전은 그대로다(값은 입력과 같다).
      - `placed`: 손(쥔 점 또는 손목)이 실제로 간 자리. `short_m`: 닿지 못해 모자란 거리(m). 닿지 못하면 어깨에서 목표 쪽으로 팔 길이만큼.
      - `elbow_dir`: 풀린 팔꿈치 방향(어깨 → 손 선에 수직인 단위 벡터, 세계)."""
    if side not in ("L", "R"):
        raise ValueError(f"side 는 L · R 중 하나: {side}")
    if what not in ("grip", "wrist"):
        raise ValueError(f"what 은 grip · wrist 중 하나: {what}")
    nm = "Left" if side == "L" else "Right"
    iA, iF, iH = Tg.i(nm + "Arm"), Tg.i(nm + "ForeArm"), Tg.i(nm + "Hand")
    rot = np.array(rot_w_f, dtype=np.float64, copy=True)
    heads = sk.fk_heads(Tg, rot[None], np.asarray(root_f, dtype=np.float64)[None])[0]
    Rm = R.mat_from_quat(rot)
    target = np.asarray(pos_w, dtype=np.float64)
    off = Rm[iH] @ grip_local(Tg, side) if what == "grip" else np.zeros(3)
    S, E_fk = heads[iA], heads[iF]
    L1, L2 = float(Tg.length[iA]), float(Tg.length[iF])
    W_t = target - off
    pole = np.asarray(pole_hint, dtype=np.float64) if pole_hint is not None else E_fk - S
    E, _reached = ik.two_bone_ik(S, W_t, L1, L2, pole)
    Wc, _short = ik.clamp_target(S, W_t, L1, L2)
    dA = R.shortest_arc((E_fk - S) / L1, (E - S) / L1)
    RA = dA @ Rm[iA]
    RF0 = dA @ Rm[iF]
    RF = R.shortest_arc(RF0[:, 1], (Wc - E) / max(np.linalg.norm(Wc - E), 1e-12)) @ RF0
    placed = Wc + off
    gap = float(np.linalg.norm(target - placed))
    u = (Wc - S) / max(np.linalg.norm(Wc - S), 1e-12)
    ed = (E - S) - u * float((E - S) @ u)
    ed = ed / max(np.linalg.norm(ed), 1e-12)
    out = {}
    for b_, q in ((iA, R.quat_from_mat(RA)), (iF, R.quat_from_mat(RF)), (iH, rot[iH])):
        out[Tg.bones[b_]] = q if float(q @ rot[b_]) >= 0 else -q
    return {"rot_w": out, "placed": [float(x) for x in (target if gap <= 1e-6 else placed)], "short_m": 0.0 if gap <= 1e-6 else gap,
            "elbow_dir": [float(x) for x in ed]}

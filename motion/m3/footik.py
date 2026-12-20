# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""발 고정 IK · 무릎 방향 (T20). 엔진 기술 설계 5.7절.

`Hips` 경로가 풀린 뒤 발마다 · 프레임마다:

| 상태 | 발목 목표 |
|---|---|
| 고정 구간 | 접점 목표 `P*` = 구간 안 `(r_i + o_{f,i})` 의 성분별 중앙값(z = 0). 발목 목표 `A*_i = P* − Rw[Foot](i)·(접점의 발 로컬 위치)` |
| 끄는 발(닿음만) | FK 발목에서 z 만 고쳐 접점 높이를 0 으로 |
| 그 밖 | IK 없음. 다만 발바닥 최저점이 z < −0.01 이면 z 를 0 으로 올린다(바닥 뚫음 방지) |

- **두 뼈 IK**(넓적다리 · 정강이, 해석 풀이): `core/ik.py two_bone_ik`. **무릎 방향** `knee_pole`: IK 전 FK 무릎의 `u` 에 수직인 성분 `p`(길이 < 0.02 m 면 발 앞 방향의 수직 성분)
  와 발 앞 방향 수직 성분을 `0.7·p̂ + 0.3·(발 앞 방향 수직 성분)` 으로 섞는다. 구간에서는 `knee_poles`(개정 2): 앞 프레임 것을 물려받지 않고, `‖p‖` 2 ~ 6 cm 는
  이어지게 섞고, 발 앞 방향이 이웃의 믿을 만한 무릎 쪽과 반대면 그쪽으로 뒤집는다 — 입력이 조금 달라지면 무릎도 조금만 달라진다.
- 구간 가장자리: 고정 구간 **바깥** 2프레임에 걸쳐 가중을 0 → 1 로 올린다(smoothstep). 구간 안은 1. 가중은 목표(`A_t = A_fk + ω·(A* − A_fk)`)와 두 뼈의 회전 섞기에 모두 쓴다.
- 발 회전은 IK 뒤에도 세계 회전을 유지한다. **발 눕히기**: 닿음이고 `|뒤꿈치 z − 발볼 z| < 0.03 m` 이면 발의 세계 회전을 `Rz(yaw)·rest_R[Foot]` 쪽으로 가중만큼 구면 보간
  (`yaw = atan2(fwd.x, −fwd.y)`). `ToeBase` 도 같은 식. 경계는 0.02 ~ 0.03 m 사이에서 가중이 1 → 0 으로 부드럽게 꺼진다(문턱에서 튀지 않게).
- **닿지 않음**: `d` 가 한계에 걸린 프레임의 모자란 길이 `e_i` 를 모아 `Hips` 를 `u` 방향으로 `e_i` 만큼 옮기는 보정을 가우시안(σ = 0.1초)으로 퍼뜨려 더하고 IK 를 한 번 더(최대 2회).
  그래도 남으면 `ik_unreachable`(심각도 2)와 프레임 목록을 남긴다.
"""
from __future__ import annotations

import numpy as np

from ..core import ik as IK
from ..core import rot as R
from ..core import skeleton as sk

DEFAULTS = {
    "ramp_frames": 2,            # 고정 구간 바깥으로 가중이 줄어드는 프레임 수
    "pole_min_m": 0.02,          # 이보다 짧으면 발 앞 방향을 쓴다
    "pole_full_m": 0.06,         # 개정 2: 이보다 길면 FK 무릎 쪽을 온전히 믿는다(그 사이는 이어지게 섞는다)
    "pole_fill_s": 0.5,          # 개정 2: '이웃의 무릎 쪽'을 보는 창(±초, 같은 이어진 구간 안 · 삼각 가중). 이보다 짧게 튄 FK 무릎 · 발 방향은 이웃 쪽으로 뒤집는다
    "pole_mix": 0.7,             # p̂ 의 몫(나머지는 발 앞 방향)
    "raise_below_m": -0.01,      # 이보다 낮은 발바닥 최저점은 z = 0 으로 올린다
    "flat_full_m": 0.02, "flat_zero_m": 0.03,   # |뒤꿈치 z − 발볼 z| 가 이 값 아래면 완전히, 위면 눕히지 않는다
    "unreach_sigma_s": 0.10, "unreach_rounds": 2, "unreach_tol_m": 1e-4,
    "flatten": True,
    # 개정 1: 고정 구간에서 접점이 아닌 발바닥 점이 접점보다 `pen_tol_m` 넘게 낮으면 발 · 발가락 회전을 필요한 만큼만 눕힌다(이분법) ·
    # 닿지 못할 때 뿌리를 옮기는 방향("ray" = 카메라 광선 방향만 — 화면 자리를 지킨다, "target" = 본문대로 목표 쪽)
    "no_penetration": True, "pen_tol_m": 0.005, "shift": "ray", "ray_min_cos": 0.3,
    # R1.9: "shift" = "none" 이면 뿌리를 옮기지 않는다 — 닿지 않는 못 박는 자리는 구간의 모든 프레임에서 닿는 가장 가까운 바닥 자리로 **당긴다**(다시 풀기가 쓴다).
    # clamp_margin_m = 닿는 한계 안쪽으로 두는 여유 · clamp_iters = 당기기 되풀이 상한
    "clamp_margin_m": 0.0005, "clamp_iters": 400,
    # 개정 2 `contact_from_pixel`: 화소의 세로 차이를 깊이로 믿는 몫 w = 1 / (1 + (px_sigma_h_m / (px_sigma_z_m · tan θ))²). θ = 그 화소를 보는 광선이 바닥과 이루는 각
    # px_sigma_h_m = 그 자리의 바닥 높이 · 발바닥 높이를 모르는 크기, px_sigma_z_m = 엔진이 준 발의 깊이가 틀릴 수 있는 크기
    "px_sigma_h_m": 0.03, "px_sigma_z_m": 0.15,
    "anchor": "aux",             # 풀이 묶기가 못 박는 자리를 엔진 발 점에서 구할지("aux") FK 접점에서 구할지("fk")
    "aux_ball": "clamp",         # 개정 4: 엔진의 '발볼' 점(새끼발가락 끝)을 뒤꿈치에서 표준 골격의 뒤꿈치 → 발볼 거리 안으로 당긴다("raw" = 당기지 않는다 — 개정 3 까지)
    "fps": 25.0,                 # 가우스 퍼뜨림의 σ(초 → 프레임)에 쓴다 — `solve` 가 클립 fps 를 넣는다
}


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _runs(mask):
    from ..core import filters as F
    return F.mask_to_intervals(mask)


def ramp_weights(mask, ramp: int = 2):
    """불 열 `mask[N]` → `(ω[N], which[N])`: 켜진 구간 안은 1, 바깥 `ramp` 프레임은 `smoothstep(1 − d/(ramp + 1))`(d = 구간까지 거리 1..ramp).
    `which` = 그 프레임이 따르는 구간 번호(없으면 −1). 두 구간의 가장자리가 겹치면 가중이 큰 쪽."""
    n = len(mask)
    w = np.zeros(n)
    which = np.full(n, -1, dtype=np.int64)
    for j, (a, b) in enumerate(_runs(mask)):
        w[a:b + 1] = 1.0
        which[a:b + 1] = j
        for d in range(1, ramp + 1):
            val = float(smoothstep(1.0 - d / (ramp + 1.0)))
            for i in (a - d, b + d):
                if 0 <= i < n and val > w[i]:
                    w[i] = val
                    which[i] = j
    return w, which


def rebuild_undriven(T: sk.Target, rot_w) -> np.ndarray:
    """움직이지 않는 뼈(`HeadTop_End` · `*Toe_End` · `Sword`)의 세계 회전을 부모를 따라 다시 세운다(`rot_w[...,26,4]`)."""
    Rm = R.mat_from_quat(rot_w)
    for c in range(T.n):
        if not T.driven[c]:
            Rm[..., c, :, :] = Rm[..., T.parent[c], :, :] @ T.rest_rel[c]
    return R.quat_from_mat(Rm)


# ---------------------------------------------------------------------------
# 무릎 방향
# ---------------------------------------------------------------------------
def _unit(v, fallback=None):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = n > 1e-9
    out = np.where(ok, v / np.where(ok, n, 1.0), 0.0 if fallback is None else fallback)
    return out, ok[..., 0]


def knee_pole(S, E_fk, target, foot_fwd, prev=None, params=None) -> np.ndarray:
    """무릎이 튀어나올 방향(단위 벡터). `S` 엉덩이 관절, `E_fk` IK 전 FK 무릎, `target` IK 발목 목표, `foot_fwd` 발 앞 방향(발볼 − 뒤꿈치).

    `p` = FK 무릎의 `u` 에 수직인 성분, `f` = 발 앞 방향의 `u` 에 수직인 성분. 믿음 `c = smoothstep((‖p‖ − 0.02) / (0.06 − 0.02))` 로
    `unit(c·0.7·p̂ + (1 − c·0.7)·f̂)` — `‖p‖ < 0.02 m` 면 `f̂`, `0.06 m` 위면 `0.7·p̂ + 0.3·f̂`, 그 사이는 이어진다(개정 2: 문턱에서 튀지 않게).
    `prev` 를 주면 그것과 내적이 음수일 때 `prev` 를 쓴다(한 프레임 도우미용 — **구간에는 쓰지 않는다**: `knee_poles`). 인자는 `[..., 3]` 로 벡터화돼 있다.
    """
    p_ = _params(params)
    S, E_fk, target, foot_fwd = (np.asarray(x, dtype=np.float64) for x in (S, E_fk, target, foot_fwd))
    u, _ = _unit(target - S, np.array([0.0, 0.0, -1.0]))
    p = (E_fk - S) - u * np.sum((E_fk - S) * u, axis=-1, keepdims=True)
    f = foot_fwd - u * np.sum(foot_fwd * u, axis=-1, keepdims=True)
    p_hat, _ = _unit(p)
    f_hat, f_ok = _unit(f)
    a, b = float(p_["pole_min_m"]), max(float(p_["pole_full_m"]), float(p_["pole_min_m"]) + 1e-9)
    c = smoothstep((np.linalg.norm(p, axis=-1, keepdims=True) - a) / (b - a)) * p_["pole_mix"]
    pole, ok = _unit(c * p_hat + (1.0 - c) * f_hat)
    if prev is not None:
        prev = np.asarray(prev, dtype=np.float64)
        flip = (np.sum(pole * prev, axis=-1) < 0.0) | ~ok
        pole = np.where(flip[..., None], prev, pole)
    return pole


def knee_poles(S, E_fk, target, foot_fwd, frames=None, params=None) -> np.ndarray:
    """한 다리의 무릎 방향 `[M,3]` — 입력에 **이어지는** 함수(개정 2). `frames[M]` = 각 줄의 프레임 번호(안 주면 0 ~ M−1, 이어진 구간을 가르는 데 쓴다).

    프레임마다 `knee_pole` 과 같은 식(`c·0.7·p̂ + (1 − c·0.7)·g`)이되:
      - `g` = 발 앞 방향 `f̂`. 다만 이웃(같은 이어진 구간 · ±`pole_fill_s` 초 · 삼각 창)의 믿을 만한 FK 무릎 쪽 `q̂ = unit(Σ c_j·w_j·p̂_j)` 와 반대쪽이면
        `q̂` 에 대해 뒤집는다(`g = f̂ − 2·min(0, f̂·q̂)·q̂` — `f̂·q̂ = 0` 에서 이어진다). 곧게 편 다리(`c = 0`)의 발 방향이 이웃의 무릎 쪽과 반대일 때 무릎이 뒤로 넘어가지 않는다.
      - FK 무릎 쪽 `p̂` 도 같은 `q̂` 와 반대쪽이면 그쪽으로 뒤집는다 — 창보다 짧게 튄 초안의 무릎(한 프레임 튐 · 클립 끝의 몇 프레임짜리 깊이 거울)이 무릎을 넘기지 않는다.
        이웃이 함께 돌면(프레임 사이 수 도 ~ 10°) 아무 일도 없다. 기억은 창(±0.5초)뿐이라 오래 걸려 있지 않는다.
      - **앞 프레임 것을 물려받지 않는다.** 개정 전의 '앞 프레임의 pole 과 내적이 음수면 앞 것을 쓴다'는 떨어진 프레임 사이에서도 이어졌고, 한 번 걸리면 FK 무릎이 계속 돌아가도
        풀리지 않았다. FK 무릎이 믿을 만하면(`‖p‖ ≥ 6 cm`) 그 프레임의 것을 그대로 쓴다: 풀이 전 자세가 이어져 있으면 무릎 방향도 이어진다.
    """
    p_ = _params(params)
    S, E_fk, target, foot_fwd = (np.atleast_2d(np.asarray(x, dtype=np.float64)) for x in (S, E_fk, target, foot_fwd))
    m = len(S)
    fr = np.arange(m, dtype=np.int64) if frames is None else np.asarray(frames, dtype=np.int64)
    u, _ = _unit(target - S, np.array([0.0, 0.0, -1.0]))

    def perp(v):
        return v - u * np.sum(v * u, axis=-1, keepdims=True)

    pv, fv = perp(E_fk - S), perp(foot_fwd)
    p_hat, _ = _unit(pv)
    f_hat, f_ok = _unit(fv)
    a, b = float(p_["pole_min_m"]), max(float(p_["pole_full_m"]), float(p_["pole_min_m"]) + 1e-9)
    c = smoothstep((np.linalg.norm(pv, axis=-1) - a) / (b - a))
    W = max(int(round(float(p_["pole_fill_s"]) * float(p_["fps"]))), 1)
    run = np.concatenate([[0], np.cumsum(np.diff(fr) != 1)]) if m else np.zeros(0, dtype=np.int64)
    q = np.zeros((m, 3))
    for i in range(m):
        lo, hi = int(np.searchsorted(fr, fr[i] - W)), int(np.searchsorted(fr, fr[i] + W, side="right"))
        j = np.arange(lo, hi)
        j = j[run[j] == run[i]]
        wgt = c[j] * (1.0 - np.abs(fr[j] - fr[i]) / (W + 1.0))
        q[i] = (wgt[:, None] * p_hat[j]).sum(axis=0)
    q_hat, q_ok = _unit(perp(q))
    dq = np.sum(f_hat * q_hat, axis=-1)
    g = np.where((q_ok & f_ok)[:, None], f_hat - 2.0 * np.minimum(dq, 0.0)[:, None] * q_hat, np.where(f_ok[:, None], f_hat, q_hat))
    dp = np.sum(p_hat * q_hat, axis=-1)                               # 한두 프레임만 이웃과 반대쪽으로 튄 FK 무릎(잡음)은 이웃 쪽으로 뒤집는다 — 기억은 ±W 프레임뿐이다
    p_use = np.where(q_ok[:, None], p_hat - 2.0 * np.minimum(dp, 0.0)[:, None] * q_hat, p_hat)
    w_p = (c * p_["pole_mix"])[:, None]
    pole, ok = _unit(w_p * p_use + (1.0 - w_p) * g)
    if (~ok).any():                                                   # 무릎도 발도 축 위에 있다: 이웃 쪽, 그것도 없으면 축에 수직인 아무 방향
        any_perp, any_ok = _unit(perp(np.tile(np.array([1.0, 0.0, 0.0]), (m, 1))))
        any_perp = np.where(any_ok[:, None], any_perp, _unit(perp(np.tile(np.array([0.0, 1.0, 0.0]), (m, 1))))[0])
        pole = np.where(ok[:, None], pole, np.where(q_ok[:, None], q_hat, any_perp))
    return pole


# ---------------------------------------------------------------------------
# 한 번의 IK 패스
# ---------------------------------------------------------------------------
def _leg_ids(T, k):
    nm = "Left" if k == 0 else "Right"
    return T.idx[nm + "UpLeg"], T.idx[nm + "Leg"], T.idx[nm + "Foot"], T.idx[nm + "ToeBase"]


def _point_local(T, k, point):
    side = "L" if k == 0 else "R"
    h = T.sole[side]["heel"][1]
    b = T.sole[side]["ball"][1]
    return {"heel": h, "ball": b, "mid": 0.5 * (h + b)}[point]


def _swing(R_old, y_new):
    """뼈 세계 회전 `R_old[...,3,3]` 의 로컬 Y 를 `y_new` 로 돌리는 최단 호 회전을 곱한 새 회전(비틀림은 가장 적게 바뀐다)."""
    y_old = R_old[..., :, 1]
    return R.shortest_arc(y_old, y_new) @ R_old


def _anchors(T, contacts, planted, k, heads, Rm, root):
    """발 `k` 의 고정 구간(`planted` 불 열의 켜진 구간 차례대로)마다 `{a, b, P, loc, point}` — `P` = 접점 위치의 성분별 중앙값(z = 0), `loc` = 접점의 발 로컬 위치."""
    nm = "Left" if k == 0 else "Right"
    foot = T.idx[nm + "Foot"]
    rows = {(r["start"], r["end"]): r for r in contacts.intervals["LR"[k]] if r["kind"] == "planted"}
    out = []
    for a, b in _runs(planted[:, k]):
        point = rows.get((a, b), {}).get("point", "mid")
        loc = _point_local(T, k, point)
        pos = heads[a:b + 1, foot] + np.einsum("nij,j->ni", Rm[a:b + 1, foot], loc)
        P = np.median(pos, axis=0)
        P[2] = 0.0
        out.append({"a": int(a), "b": int(b), "P": P, "loc": loc, "point": point})
    return out


def _toe_head_local(T, foot, toe):
    """발 뼈 로컬 좌표에서 본 발가락 뼈 머리(쉼 자세)."""
    return T.rest_R[foot].T @ (T.rest_head[toe] - T.rest_head[foot])


def _pen_below_contact(T, k, Rf, Rt, loc):
    """접점(`loc`, 발 로컬)보다 가장 낮은 발바닥 점이 얼마나 아래인가(m, 양수 = 아래). `Rf` · `Rt` = 발 · 발가락 세계 회전 `[M,3,3]`."""
    up, leg, foot, toe = _leg_ids(T, k)
    side = "L" if k == 0 else "R"
    heel = np.einsum("nij,j->ni", Rf, T.sole[side]["heel"][1])[:, 2]
    ball = np.einsum("nij,j->ni", Rf, T.sole[side]["ball"][1])[:, 2]
    tip = np.einsum("nij,j->ni", Rf, _toe_head_local(T, foot, toe))[:, 2] + np.einsum("nij,j->ni", Rt, T.sole[side]["toe"][1])[:, 2]
    c = np.einsum("nij,j->ni", Rf, loc)[:, 2]
    return c - np.minimum(np.minimum(heel, ball), tip)


def project_reach(P0, centers, dmax: float, z: float = 0.0, iters: int = 400, tol: float = 2e-5):
    """바닥(높이 `z`)의 점 `P0` 를, 프레임마다의 '닿는 공'(중심 `centers[M,3]` · 반지름 `dmax`)이 바닥을 자른 원판 **모두**의 안으로 옮긴다: `(P[3], viol[M])`.

    가장 많이 어긴 원판에 되풀이해 사영한다(원판의 교집합은 볼록하다 — 비어 있지 않으면 그 안의, `P0` 에 가까운 점으로 모인다). `viol` = 끝난 뒤 프레임마다
    원판 밖으로 나간 거리(m, 0 이하 = 닿는다). 교집합이 비었거나(구간 동안 엉덩이가 너무 멀리 간다) 엉덩이가 바닥에서 다리 길이보다 높은 프레임은 끝까지 양수다."""
    C = np.asarray(centers, dtype=np.float64)
    P = np.array([float(P0[0]), float(P0[1]), float(z)])
    rho = np.sqrt(np.maximum(float(dmax) ** 2 - (C[:, 2] - z) ** 2, 0.0))
    c = C[:, :2]
    for _ in range(int(iters)):
        dv = P[:2] - c
        dist = np.linalg.norm(dv, axis=1)
        viol = dist - rho
        i = int(np.argmax(viol))
        if viol[i] <= tol:
            break
        if dist[i] < 1e-12:
            break
        P[:2] = c[i] + dv[i] * (max(rho[i] - 0.5 * tol, 0.0) / dist[i])
    viol = np.linalg.norm(P[:2] - c, axis=1) - rho
    return P, viol


def lock_feet(Tg: sk.Target, rot_w, root_w, contacts, params=None, anchor_pos=None, cam_center=None, clamp=None, keep_z=None, release_z=None):
    """고정 구간의 발 접점을 못 박고(5.7절) 뚫음 · 뜸을 고친다. `(rot_w, root_w, log)` 를 돌려준다(입력은 바꾸지 않는다).

    `contacts` = `Contacts`(`grounded` · `planted` · `intervals`). 구간마다 접점 이름(`heel` · `ball` · `mid`)을 `intervals` 에서 읽는다.
    `params["fps"]` = 클립 fps(가우스 퍼뜨림의 σ 를 프레임으로 바꾼다).
    `release_z[N,2]`는 버린 구간 첫 프레임들에 물려줄 발목 높이 보정(m, 나머지는 NaN)이다.
    개정 1: `anchor_pos = {"L": [[x,y,z]…], "R": …}`(고정 구간 차례)을 주면 그 점에 못 박는다(엔진 발 점에서 구한 자리 — 안 주면 FK 접점의 중앙값).
    `cam_center[N,3]` 을 주면 닿지 못할 때 뿌리를 **카메라 광선 방향으로만** 옮긴다(화면 자리를 지킨다).
    R1.9: `params["shift"] = "none"` 이면 뿌리를 **옮기지 않는다.** 못 박는 자리를 구간의 모든 프레임에서 다리가 닿는 가장 가까운 바닥 자리로 당기고(`project_reach`)
    `log["clamped"]` 에 구간마다 `{foot, start, end, point, asked, pinned, short_m, worst_frame, viol_frames}` 를 남긴다(`viol_frames` = 한 자리로는 끝내 못 닿는 프레임).
    `clamp = {"L": [bool…], "R": […]}`(고정 구간 차례)를 주면 참인 구간만 당긴다 — 거짓인 구간의 자리는 준 그대로다(둘레로만 넣은 이웃 구간).
    `keep_z = {"L": [bool…], "R": […]}`(개정 4, 고정 구간 차례): 참인 구간은 `anchor_pos` 의 **높이(z)도 그대로** 못 박는다 — 에이전트가 화소로 준 자리를
    '깊이는 지금 그대로 · 화면 자리만'으로 읽었을 때(`contact_from_pixel` 의 `ray_z_at_depth`) 접점이 바닥(z = 0)에서 떨어져 있을 수 있다. 안 주면 늘 z = 0.
    `log`: `contact_pos`(`{"L": [[x,y,z]…], "R": …}` 고정 구간마다 못 박은 점, `intervals` 의 고정 구간과 같은 차례) · `lock_mm`(고정 구간별 접점 이동) ·
    `unreachable`(끝내 못 닿은 프레임 `[{foot, frames}]`) · `flat_frames` · `root_shift_max_m` · `rounds`.
    """
    p = _params(params)
    T = Tg
    rot0 = np.array(rot_w, dtype=np.float64, copy=True)
    root0 = np.asarray(root_w, dtype=np.float64)
    root = root0.copy()
    n = rot0.shape[0]
    grounded = np.asarray(contacts.grounded, dtype=bool)
    planted = np.asarray(contacts.planted, dtype=bool)
    log = {"contact_pos": {"L": [], "R": []}, "lock_mm": [], "unreachable": [], "flat_frames": {"L": 0, "R": 0}, "root_shift_max_m": 0.0, "rounds": 0,
           "pen_fixed_frames": {"L": 0, "R": 0}, "slide_pulled_frames": {"L": 0, "R": 0}}
    heads0 = sk.fk_heads(T, rot0, root)
    sole0 = sk.sole_points(T, rot0, heads0)

    # ---- 발 눕히기(발 회전) ----------------------------------------------------------------------
    rot_f = rot0.copy()
    if p["flatten"]:
        for k in range(2):
            up, leg, foot, toe = _leg_ids(T, k)
            w_g, _ = ramp_weights(grounded[:, k], p["ramp_frames"])
            dz = np.abs(sole0["heel"][:, k, 2] - sole0["ball"][:, k, 2])
            flat = 1.0 - smoothstep((dz - p["flat_full_m"]) / max(p["flat_zero_m"] - p["flat_full_m"], 1e-9))
            wf = w_g * flat
            sel = np.flatnonzero(wf > 1e-6)
            if not len(sel):
                continue
            fwd = sole0["ball"][:, k, :2] - sole0["heel"][:, k, :2]
            fwd = fwd / np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
            yaw = np.arctan2(fwd[:, 0], -fwd[:, 1])
            c, s = np.cos(yaw), np.sin(yaw)
            Rz = np.zeros((n, 3, 3))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
            for b in (foot, toe):
                rot_f[sel, b] = R.slerp(rot0[sel, b], R.quat_from_mat(Rz[sel] @ T.rest_R[b]), wf[sel])
            log["flat_frames"]["LR"[k]] = int((wf > 0.5).sum())
        rot_f = rebuild_undriven(T, rot_f)
    Rm_f = R.mat_from_quat(rot_f)

    # ---- 고정 접점 P*(처음 root 로 정한다 — 이 점은 세계에 못 박힌다) ----------------------------------
    heads_f = sk.fk_heads(T, rot_f, root)
    anchors = [_anchors(T, contacts, planted, k, heads_f, Rm_f, root) for k in range(2)]
    if anchor_pos is not None:
        for k in range(2):
            given = anchor_pos.get("LR"[k], [])
            for j, an in enumerate(anchors[k]):
                if j < len(given) and given[j] is not None and np.isfinite(np.asarray(given[j], dtype=np.float64)).all():
                    kz = keep_z is not None and j < len(keep_z.get("LR"[k], [])) and bool(keep_z["LR"[k]][j]) and len(given[j]) > 2
                    an["P"] = np.array([float(given[j][0]), float(given[j][1]), float(given[j][2]) if kz else 0.0])
    for k in range(2):
        log["contact_pos"]["LR"[k]] = [[float(x) for x in a["P"]] for a in anchors[k]]
    ramps = [ramp_weights(planted[:, k], p["ramp_frames"]) for k in range(2)]

    # ---- 개정 1: 고정 구간에서 접점이 아닌 발바닥 점이 땅 아래로 가지 않게 발 회전을 필요한 만큼만 눕힌다 ---------
    if p["no_penetration"]:
        for k in range(2):
            up, leg, foot, toe = _leg_ids(T, k)
            w_p, which = ramps[k]
            for j, an in enumerate(anchors[k]):
                fr = np.flatnonzero((which == j) & (w_p > 0))
                if not len(fr):
                    continue
                Rf0, Rt0 = Rm_f[fr, foot], Rm_f[fr, toe]
                pen = _pen_below_contact(T, k, Rf0, Rt0, an["loc"])
                todo = pen > p["pen_tol_m"]
                if not todo.any():
                    continue
                fr = fr[todo]
                fwd = sole0["ball"][fr, k, :2] - sole0["heel"][fr, k, :2]
                fwd = fwd / np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
                yaw = np.arctan2(fwd[:, 0], -fwd[:, 1])
                c_, s_ = np.cos(yaw), np.sin(yaw)
                Rz = np.zeros((len(fr), 3, 3))
                Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c_, -s_, s_, c_, 1.0
                qf0, qt0 = rot_f[fr, foot], rot_f[fr, toe]
                qf1, qt1 = R.quat_from_mat(Rz @ T.rest_R[foot]), R.quat_from_mat(Rz @ T.rest_R[toe])
                lo, hi = np.zeros(len(fr)), np.ones(len(fr))
                for _ in range(12):                                   # 이분법: 뚫지 않게 되는 가장 작은 섞음 비
                    mid = 0.5 * (lo + hi)
                    pm = _pen_below_contact(T, k, R.mat_from_quat(R.slerp(qf0, qf1, mid)), R.mat_from_quat(R.slerp(qt0, qt1, mid)), an["loc"])
                    ok_ = pm <= p["pen_tol_m"]
                    hi = np.where(ok_, mid, hi)
                    lo = np.where(ok_, lo, mid)
                rot_f[fr, foot] = R.slerp(qf0, qf1, hi)
                rot_f[fr, toe] = R.slerp(qt0, qt1, hi)
                log["pen_fixed_frames"]["LR"[k]] += int(len(fr))
        rot_f = rebuild_undriven(T, rot_f)
        Rm_f = R.mat_from_quat(rot_f)

    # ---- R1.9: 뿌리를 옮기지 않는 길 — 못 박는 자리를 닿는 곳으로 당긴다 --------------------------------------------
    no_shift = p["shift"] == "none"
    if no_shift:
        log["clamped"] = []
        for k in range(2):
            up, leg, foot, toe = _leg_ids(T, k)
            dmax = float(IK.reach_limits(float(T.length[up]), float(T.length[leg]))[1]) - float(p["clamp_margin_m"])
            for j_an, an in enumerate(anchors[k]):
                if clamp is not None and not (j_an < len(clamp.get("LR"[k], [])) and clamp["LR"[k]][j_an]):
                    continue
                fr = np.arange(an["a"], an["b"] + 1)
                C = heads_f[fr, up] + np.einsum("nij,j->ni", Rm_f[fr, foot], an["loc"])       # 접점이 P 일 때 발목 = P − R·loc → ‖P − (엉덩이 + R·loc)‖ ≤ dmax
                asked = an["P"].copy()
                v0 = np.linalg.norm(asked[:2] - C[:, :2], axis=1) - np.sqrt(np.maximum(dmax ** 2 - (C[:, 2] - asked[2]) ** 2, 0.0))
                P, viol = project_reach(asked, C, dmax, z=float(asked[2]), iters=p["clamp_iters"])
                an["P"] = P
                log["clamped"].append({"foot": "LR"[k], "start": int(an["a"]), "end": int(an["b"]), "point": an["point"], "asked": [float(x) for x in asked],
                                       "pinned": [float(x) for x in P], "short_m": float(np.linalg.norm(P - asked)), "worst_frame": int(fr[int(np.argmax(v0))]),
                                       "viol_frames": [int(x) for x in fr[viol > 1e-4]]})
        for k in range(2):
            log["contact_pos"]["LR"[k]] = [[float(x) for x in a["P"]] for a in anchors[k]]

    def targets(heads_now, sole_now):
        """프레임 · 발마다 `(A_t, ω, mode)`. mode: 0 손대지 않음 · 1 고정(+ 가장자리) · 2 끄는 발 / 뚫음 방지(z 만)."""
        out = []
        for k in range(2):
            up, leg, foot, toe = _leg_ids(T, k)
            A_fk = heads_now[:, foot]
            A_t = A_fk.copy()
            omega = np.zeros(n)
            mode = np.zeros(n, dtype=np.int64)
            zmin = np.minimum(np.minimum(sole_now["heel"][:, k, 2], sole_now["ball"][:, k, 2]), sole_now["toe"][:, k, 2])
            sel = (grounded[:, k] & ~planted[:, k]) | ((~grounded[:, k]) & (zmin < p["raise_below_m"]))
            A_t[sel, 2] -= zmin[sel]
            if release_z is not None:
                bridge = np.isfinite(release_z[:, k]) & ~grounded[:, k]
                dz = release_z[bridge, k]
                # 경계의 보정을 물려준 뒤에도 밑창이 문턱 아래면 바닥까지 올린다.
                low = zmin[bridge] + dz < p["raise_below_m"]
                A_t[bridge, 2] = A_fk[bridge, 2] + np.where(low, -zmin[bridge], dz)
                sel |= bridge
            if no_shift and sel.any():
                # R1.9: 뿌리를 옮기지 않는 길 — 다리가 모자라 바닥에 닿지 못하는 끄는 발은 그 높이에서 엉덩이 쪽으로 당겨 바닥에 놓는다(못 박는 자리를 당기는 것과 같은 뜻)
                S_ = heads_now[:, up]
                dmax_ = float(IK.reach_limits(float(T.length[up]), float(T.length[leg]))[1]) - float(p["clamp_margin_m"])
                v_ = A_t[:, :2] - S_[:, :2]
                dh_ = np.linalg.norm(v_, axis=1)
                rho2_ = dmax_ ** 2 - (A_t[:, 2] - S_[:, 2]) ** 2
                far_ = sel & (dh_ ** 2 > rho2_) & (rho2_ > 0.0)
                if far_.any():
                    A_t[far_, :2] = S_[far_, :2] + v_[far_] * (np.sqrt(rho2_[far_]) / np.maximum(dh_[far_], 1e-12))[:, None]
                    log["slide_pulled_frames"]["LR"[k]] = int(far_.sum())
            omega[sel] = 1.0
            mode[sel] = 2
            w_p, which = ramps[k]
            for j, an in enumerate(anchors[k]):
                fr = np.flatnonzero((which == j) & (w_p > 0))
                if not len(fr):
                    continue
                A_star = an["P"] - np.einsum("nij,j->ni", Rm_f[fr, foot], an["loc"])
                # A sliding contact controls height only. Keep the horizontal
                # release ramp, otherwise the whole anchor offset disappears
                # the instant a planted foot starts pivoting.
                slide = (mode[fr] == 2) & grounded[fr, k] & ~planted[fr, k]
                moving = fr[slide]
                A_t[moving, :2] += w_p[moving, None] * (A_star[slide, :2] - A_t[moving, :2])
                win = w_p[fr] >= omega[fr]                       # 끄는 발(가중 1)이 가장자리 가중보다 앞선다
                fr, A_star = fr[win], A_star[win]
                A_t[fr] = A_fk[fr] + w_p[fr, None] * (A_star - A_fk[fr])
                omega[fr] = w_p[fr]
                mode[fr] = 1
            out.append((A_t, omega, mode))
        return out

    # ---- IK 되풀이(닿지 못한 만큼 Hips 를 옮기고 다시) ----------------------------------------------
    rot = rot_f.copy()
    short_frames = [np.zeros(n, bool), np.zeros(n, bool)]
    sigma_f = max(p["unreach_sigma_s"] * float(p["fps"]), 1e-3)
    rounds = 0
    for rounds in range(1, p["unreach_rounds"] + 2):
        heads_now = sk.fk_heads(T, rot_f, root)
        sole_now = sk.sole_points(T, rot_f, heads_now)
        tg = targets(heads_now, sole_now)
        rot = rot_f.copy()
        shifts = np.zeros((n, 3))
        short_amt = np.zeros(n)
        short_frames = [np.zeros(n, bool), np.zeros(n, bool)]
        for k in range(2):
            up, leg, foot, toe = _leg_ids(T, k)
            A_t, omega, mode = tg[k]
            act = np.flatnonzero(omega > 1e-6)
            if not len(act):
                continue
            S, E_fk = heads_now[act, up], heads_now[act, leg]
            foot_fwd = sole_now["ball"][act, k] - sole_now["heel"][act, k]
            L1, L2 = float(T.length[up]), float(T.length[leg])
            pole = knee_poles(S, E_fk, A_t[act], foot_fwd, act, p)         # 개정 2: 앞 프레임 것을 물려받지 않는다(입력에 이어지는 함수)
            E, _reached = IK.two_bone_ik(S, A_t[act], L1, L2, pole)
            Tc, shortfall = IK.clamp_target(S, A_t[act], L1, L2)
            u_dir, _ = _unit(A_t[act] - S)
            Ru, Rl = R.mat_from_quat(rot_f[act, up]), R.mat_from_quat(rot_f[act, leg])
            Ru_new = _swing(Ru, (E - S) / L1)
            Rl_new = _swing(Rl, (Tc - E) / L2)
            w = omega[act]
            rot[act, up] = R.slerp(rot_f[act, up], R.quat_from_mat(Ru_new), w)
            rot[act, leg] = R.slerp(rot_f[act, leg], R.quat_from_mat(Rl_new), w)
            bad = shortfall > p["unreach_tol_m"]
            amt = np.where(bad, shortfall, 0.0) * w
            move_dir = u_dir
            if cam_center is not None and p["shift"] == "ray":
                # 뿌리를 광선 방향으로만 옮긴다: 광선 ρ 로 δ 옮기면 엉덩이 – 목표 거리가 δ·(ρ·u) 줄어든다. ρ 가 u 와 거의 수직이면(코사인 < ray_min_cos) 옮기지 않는다
                rho_ = root[act] - np.asarray(cam_center, dtype=np.float64)[act]
                rho_ = rho_ / np.maximum(np.linalg.norm(rho_, axis=1, keepdims=True), 1e-12)
                cos_ = np.einsum("ij,ij->i", rho_, u_dir)
                usable = np.abs(cos_) >= p["ray_min_cos"]
                move_dir = rho_ * np.sign(cos_)[:, None]
                amt = np.where(usable, amt / np.maximum(np.abs(cos_), p["ray_min_cos"]), 0.0)
            for j in np.flatnonzero(amt > short_amt[act]):
                short_amt[act[j]] = amt[j]
                shifts[act[j]] = move_dir[j] * amt[j]
            short_frames[k][act[bad]] = True
        rot = rebuild_undriven(T, rot)
        if no_shift or short_amt.max() <= p["unreach_tol_m"] or rounds > p["unreach_rounds"]:
            break
        # 가우스 퍼뜨림(봉우리를 줄이지 않는 윤곽): 프레임마다 `e_j·exp(−(i−j)²/2σ²)` 가 가장 큰 j 의 방향
        spread = np.zeros((n, 3))
        best = np.zeros(n)
        for j in np.flatnonzero(short_amt > p["unreach_tol_m"]):
            reach = int(3 * sigma_f) + 1
            ii = np.arange(max(0, j - reach), min(n, j + reach + 1))
            val = short_amt[j] * np.exp(-0.5 * ((ii - j) / sigma_f) ** 2)
            upd = val > best[ii]
            best[ii[upd]] = val[upd]
            direction = shifts[j] / max(np.linalg.norm(shifts[j]), 1e-12)
            spread[ii[upd]] = direction * val[upd, None]
        root = root + spread
    log["rounds"] = rounds
    log["root_shift_max_m"] = float(np.linalg.norm(root - root0, axis=1).max())
    for k in range(2):
        fr = np.flatnonzero(short_frames[k])
        if len(fr):
            log["unreachable"].append({"foot": "LR"[k], "frames": [int(x) for x in fr]})
    log["lock_mm"] = lock_report(T, rot, root, contacts)
    return rot, root, log


def lock_report(T, rot_w, root_w, contacts) -> list:
    """고정 구간마다 접점 이동 `{foot, start, end, point, path_mm, max_step_mm, drift_mm}`(경로 길이 · 가장 큰 한 걸음 · 중앙값에서 가장 먼 거리)."""
    heads = sk.fk_heads(T, rot_w, root_w)
    sole = sk.sole_points(T, rot_w, heads)
    out = []
    for k, f in enumerate("LR"):
        for r in contacts.intervals[f]:
            if r["kind"] != "planted":
                continue
            a, b = r["start"], r["end"]
            P = 0.5 * (sole["heel"][a:b + 1, k] + sole["ball"][a:b + 1, k]) if r["point"] == "mid" else sole[r["point"]][a:b + 1, k]
            steps = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1000 if b > a else np.zeros(1)
            drift = np.linalg.norm(P - np.median(P, axis=0), axis=1).max() * 1000
            out.append({"foot": f, "start": int(a), "end": int(b), "point": r["point"], "path_mm": float(steps.sum()),
                        "max_step_mm": float(steps.max()) if len(steps) else 0.0, "drift_mm": float(drift)})
    return out


# ---------------------------------------------------------------------------
# AI 다듬기 고침(R1.9): 한 프레임에서 발의 접점을 바닥의 한 자리에 놓는다 — 뿌리는 움직이지 않는다
# ---------------------------------------------------------------------------
CONTACT_POINTS = ("ball", "heel", "mid")


def contact_from_pixel(K, T_wc_f, px, now_w, params=None, reach=None, floor_z: float = 0.0) -> dict:
    """에이전트가 **화소로 준 접점 자리**(그 접점이 바닥에 닿은 곳) → 바닥(`z = 0`) 위의 자리. 얕은 각에서 터지지 않는다(개정 2).

    화소의 광선이 바닥과 만나는 점 `F` 는 보는 각 `θ` 가 얕으면 흔들린다: 화소 세로 1 px 나 바닥 높이 1 cm 가 깊이를 `1/tan θ` 배로 옮긴다
    . 그래서 `F` 를 그대로 믿는 것은 **다리가 닿을 때뿐**이고, 닿지 않으면 그 세로 차이를 '발이 더 깊이 있다'가
    아니라 '그 자리의 바닥 · 발바닥 높이가 조금 다르다'로 읽어 **지금 접점의 깊이**(엔진이 준 발의 깊이) 쪽으로 물린다.

        g   = 광선의 바닥 위 방향(단위 · 카메라에서 멀어지는 쪽), C = 카메라 중심의 바닥 위 자리
        λ_F = F 의 g 좌표, λ_Q = 지금 접점 `now_w` 의 g 좌표,  P(w) = C + (λ_Q + w·(λ_F − λ_Q))·g   (z = 0)
        w_prior = 1 / (1 + (σ_h / (σ_z · tan θ))²)        # 화소의 세로 차이를 깊이로 믿는 몫. σ_h 0.03 m · σ_z 0.15 m — θ 8.6° 에서 0.36, 30° 에서 0.89, 45° 에서 0.96
        w_reach = P(w) 에 다리가 닿는 가장 큰 w ∈ [0, 1]   # `reach(P)` 를 준 때만(이분법). `F` 에 닿으면 1
        w       = max(w_prior, w_reach)                   # 닿는 한 화소 그대로, 닿지 않으면 보는 각이 허락하는 만큼만 깊이를 옮긴다(나머지는 부르는 쪽이 당긴다)

    옆 자리(화소의 가로)는 늘 그대로 따른다 — `pos` 는 광선의 바닥 자취 위에 있다. 세로 차이는 `1 − w` 만큼 남는다(`px_left`).
    광선이 바닥을 향하지 않으면(지평선 위의 화소) `w = 0`: 지금 깊이에서 옆으로만 옮긴다.

    받는 값: `K[3,3]`, `T_wc_f[4,4]`(그 프레임의 카메라 → 세계), `px = (u, v)`, `now_w[3]` = 그 프레임 지금 자세의 그 접점(세계),
    `reach` = `P[3] → bool`(그 자리에 다리가 닿는가 — `reach_test` 가 만든다. 안 주면 `w = w_prior`),
    `floor_z` = **그림 속 발이 닿는 높이**(세계 z, m). 마네킹의 다리가 사람보다 길면 경로 풀이 뒤 그림 속 발(엔진 발 점)은 마네킹이 선 바닥(z = 0)보다 몇 cm 위에 있다 —
    광선은 그 높이의 평면과 만나게 하고(`F`), 자리는 곧게 내려 `z = 0` 에 둔다. 얕은 각에서는 이 3 cm 가 깊이 20 cm 다. `reconstrain` 이 엔진 발 점에서 재서 넣는다.
    돌려주는 값: `{"pos": [x, y, 0], "ray_floor": [x, y, 0]｜None, "at_depth": [x, y, 0], "w", "w_prior", "w_reach"｜None, "angle_deg",
    "depth_asked_m"(= λ_F − λ_Q), "depth_used_m", "px_pinned": [u, v], "px_left", "ray_z_at_depth"}`.
    `ray_z_at_depth`(개정 4) = **지금 접점의 깊이에서 그 화소의 광선이 지나는 높이**(세계 z). `[at_depth.x, at_depth.y, ray_z_at_depth]` 는 광선 위의 점이라 화면에서
    화소와 겹친다 — 깊이를 옮기지 않고 화면 자리만 맞출 때의 접점 자리다(`reconstrain` 의 `depth: "keep"`). 바닥과의 차가 그 자리의 '바닥 높이 잔차'다.
    """
    p_ = _params(params)
    K = np.asarray(K, dtype=np.float64)
    T_wc_f = np.asarray(T_wc_f, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64).reshape(2)
    now = np.asarray(now_w, dtype=np.float64).reshape(3)
    c = T_wc_f[:3, 3]
    r_c = np.array([(px[0] - K[0, 2]) / K[0, 0], (px[1] - K[1, 2]) / K[1, 1], 1.0])
    r_w = T_wc_f[:3, :3] @ r_c
    hor = float(np.linalg.norm(r_w[:2]))
    if hor < 1e-9:                                                    # 곧게 내려다본다: 광선 아래가 곧 그 자리
        F = [float(c[0]), float(c[1]), 0.0]
        return {"pos": F, "ray_floor": list(F), "at_depth": list(F), "w": 1.0, "w_prior": 1.0, "w_reach": None, "angle_deg": 90.0, "depth_asked_m": 0.0, "depth_used_m": 0.0,
                "px_pinned": [float(px[0]), float(px[1])], "px_left": 0.0, "ray_z_at_depth": float(now[2])}
    g = r_w[:2] / hor
    lam_q = float((now[:2] - c[:2]) @ g)
    tan_t = float(-r_w[2] / hor)

    def at(lam):
        return np.array([c[0] + lam * g[0], c[1] + lam * g[1], 0.0])

    lam_f, w_prior, w_reach = None, 0.0, None
    if tan_t > 1e-6 and c[2] - float(floor_z) > 0.0:
        lam_f = float((c[2] - float(floor_z)) / tan_t)
        w_prior = float(1.0 / (1.0 + (float(p_["px_sigma_h_m"]) / (float(p_["px_sigma_z_m"]) * tan_t)) ** 2))
        if reach is not None:
            if reach(at(lam_f)):
                w_reach = 1.0
            elif not reach(at(lam_q)):
                w_reach = 0.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if reach(at(lam_q + mid * (lam_f - lam_q))) else (lo, mid)
                w_reach = float(lo)
    w = max(w_prior, w_reach or 0.0)
    lam = lam_q if lam_f is None else lam_q + w * (lam_f - lam_q)
    pos = at(lam)
    Xc = T_wc_f[:3, :3].T @ (pos - c)
    pin = [float(K[0, 0] * Xc[0] / Xc[2] + K[0, 2]), float(K[1, 1] * Xc[1] / Xc[2] + K[1, 2])] if Xc[2] > 1e-6 else [float("nan"), float("nan")]
    return {"pos": [float(pos[0]), float(pos[1]), 0.0], "ray_floor": None if lam_f is None else [float(x) for x in at(lam_f)], "at_depth": [float(x) for x in at(lam_q)],
            "w": float(w), "w_prior": float(w_prior), "w_reach": w_reach, "angle_deg": float(np.degrees(np.arctan(max(tan_t, 0.0)))),
            "depth_asked_m": 0.0 if lam_f is None else float(lam_f - lam_q), "depth_used_m": float(lam - lam_q), "px_pinned": pin,
            "px_left": float(np.hypot(pin[0] - px[0], pin[1] - px[1])), "ray_z_at_depth": float(c[2] - lam_q * tan_t)}


def reach_test(T: sk.Target, rot_w_f, root_f, side: str, point: str, params=None):
    """`contact_from_pixel` 에 줄 `reach`: 그 프레임의 자세(뿌리 · 발 회전 그대로)에서 접점 `point` 를 바닥 자리 `P` 에 놓을 때 다리가 닿는가 — `lock_feet` 의 닿는 원판과 같은 식."""
    p_ = _params(params)
    k = "LR".index(side)
    up, leg, foot, _toe = _leg_ids(T, k)
    rot_w_f = np.asarray(rot_w_f, dtype=np.float64)
    heads = sk.fk_heads(T, rot_w_f[None], np.asarray(root_f, dtype=np.float64)[None])[0]
    S = heads[up]
    off = R.mat_from_quat(rot_w_f[foot]) @ _point_local(T, k, point)
    dmax = float(IK.reach_limits(float(T.length[up]), float(T.length[leg]))[1]) - float(p_["clamp_margin_m"])

    def reach(P) -> bool:
        return bool(np.linalg.norm(np.asarray(P, dtype=np.float64) - off - S) <= dmax)

    return reach


def place_contact(T: sk.Target, rot_w_f, root_f, side: str, point: str, pos_w, keep_foot: bool = True) -> dict:
    """[M4 가 부른다 — 못 박지 않는 발(`sliding` 의 `px`)의 키 프레임 목표] 한 프레임의 다리를 두 뼈 IK 로 풀어 발의 접점 `point` 를 세계 자리 `pos_w` 에 놓는다.

    받는 값: `rot_w_f[26,4]` · `root_f[3]`(그 프레임의 뼈 세계 회전 · 뿌리 — 바꾸지 않는다) · `side` = `"L"｜"R"` · `point` = `"ball"｜"heel"｜"mid"`(발볼 · 뒤꿈치 ·
    둘의 가운데 — 접지 구간의 `point` 와 같은 뜻) · `pos_w[3]` = **그 접점이 놓일 자리**(바닥에 닿은 점이면 z = 0. 발목 자리가 아니다).
    `keep_foot` = 발 · 발가락의 세계 회전을 그대로 둔다(참). 뒤꿈치를 든 발은 발 회전이 그 들림을 담고 있으므로 접점(발볼)만 바닥에 온다.
    내는 값 `dict`(입력은 건드리지 않는다)
      - `rot_w`: `{"<Left｜Right>UpLeg": q, "…Leg": q, "…Foot": q, "…ToeBase": q}` — 그 다리 네 뼈의 새 세계 회전(`[w,x,y,z]`).
      - `placed`: 접점이 실제로 놓인 자리 `[x,y,z]`. 닿으면 `pos_w` 와 같다.
      - `short_m`: 닿지 못해 모자란 거리(m, 닿으면 0.0). **닿지 못하면 뿌리를 옮기지 않고** 같은 높이에서 엉덩이 쪽으로 당긴 자리(닿는 가장 가까운 곳 — 바닥의
        접점은 바닥에 남는다)에 놓는다.
      - `toward`: 놓인 자리 → 목표의 단위 벡터 `[dx,dy,dz]`(닿으면 `[0,0,0]`).
    무릎 방향은 지금 다리의 무릎 쪽을 잇는다(5.7절 `knee_pole`)."""
    if side not in ("L", "R"):
        raise ValueError(f"side 는 L · R 중 하나: {side}")
    if point not in CONTACT_POINTS:
        raise ValueError(f"point 는 {CONTACT_POINTS} 중 하나: {point}")
    k = 0 if side == "L" else 1
    up, leg, foot, toe = _leg_ids(T, k)
    rot = np.array(rot_w_f, dtype=np.float64, copy=True)
    root = np.asarray(root_f, dtype=np.float64)
    target = np.asarray(pos_w, dtype=np.float64)
    heads = sk.fk_heads(T, rot[None], root[None])[0]
    sole = sk.sole_points(T, rot[None], heads[None])
    Rm = R.mat_from_quat(rot)
    loc = _point_local(T, k, point)
    S, E_fk = heads[up], heads[leg]
    L1, L2 = float(T.length[up]), float(T.length[leg])
    foot_fwd = sole["ball"][0, k] - sole["heel"][0, k]
    Rf, Rt = Rm[foot].copy(), Rm[toe].copy()
    rel_f, rel_t = Rm[leg].T @ Rm[foot], Rm[foot].T @ Rm[toe]
    Ru_new, Rl_new, Tc = Rm[up], Rm[leg], heads[foot]
    for _ in range(1 if keep_foot else 4):                # 발이 정강이를 따라 돌게 두면(keep_foot = False) 접점 자리가 발 회전에 달려 몇 번 되풀이한다
        A_star = target - Rf @ loc
        if float(IK.clamp_target(S, A_star, L1, L2)[1]) > 1e-9:
            # 닿지 않는다 → 같은 높이에서 엉덩이 쪽으로 당긴 자리(바닥의 접점은 바닥에 남는다). 그 높이에도 못 닿으면(엉덩이가 너무 높다) 엉덩이 → 목표 선 위로 당긴다
            dmax = float(IK.reach_limits(L1, L2)[1]) - float(DEFAULTS["clamp_margin_m"])
            P_, viol_ = project_reach(target, (S + Rf @ loc)[None], dmax, z=float(target[2]), iters=4)
            if viol_[0] <= 1e-4:
                A_star = P_ - Rf @ loc
        pole = knee_pole(S, E_fk, A_star, foot_fwd, None, None)
        E, _reached = IK.two_bone_ik(S, A_star, L1, L2, pole)
        Tc, _short = IK.clamp_target(S, A_star, L1, L2)
        Ru_new = _swing(Rm[up], (E - S) / L1)
        Rl_new = _swing(Rm[leg], (Tc - E) / L2)
        if not keep_foot:
            Rf = Rl_new @ rel_f
            Rt = Rf @ rel_t
    placed = Tc + Rf @ loc
    gap = target - placed
    short = float(np.linalg.norm(gap))
    reached = short <= 1e-6
    nm = "Left" if k == 0 else "Right"
    out = {}
    for b_, M_ in ((up, Ru_new), (leg, Rl_new), (foot, Rf), (toe, Rt)):
        q = R.quat_from_mat(M_)
        out[T.bones[b_]] = q if float(q @ rot[b_]) >= 0 else -q
    return {"rot_w": out, "placed": [float(x) for x in (target if reached else placed)], "short_m": 0.0 if reached else short,
            "toward": [0.0, 0.0, 0.0] if reached else [float(x) for x in gap / short]}

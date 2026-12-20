# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""세계 이동 경로 (T19). 엔진 기술 설계 5.6절.

**선형 가중 최소제곱 한 번**으로 `Hips` 의 세계 위치 `r_i`(i = 0..N−1)와 공중 구간마다의 중력 `g_s` 를 푼다. `dt = 1/fps`.

| # | 항 | 잔차(σ 로 나눈 뒤 제곱해 더한다) | σ(출발값) |
|---|---|---|---|
| 1 | 자료 | `ρ_iᵀ(r_i − p̂_i)/σ_∥`, `e1ᵀ(r_i − p̂_i)/σ_⊥`, `e2ᵀ(r_i − p̂_i)/σ_⊥` 에 `sqrt(w[i])` | `σ_∥ = 0.15`, `σ_⊥ = 0.03` m |
| 2 | 닿음 높이 | 닿음 프레임마다 `(r_i.z + o_{f,i}.z)/σ_h` | 0.01 m |
| 3 | 고정 | 고정 구간 안 이웃 프레임마다 `((r_i + o_{f,i}) − (r_{i−1} + o_{f,i−1}))/σ_p` | 0.005 m |
| 4 | 매끄러움 | 안쪽 프레임마다 `(r_{i+1} − 2r_i + r_{i−1})/σ_a` (포물선 모드에서는 공중 제외) | `8·dt²` m |
| 5 | 포물선 | 공중 구간 안쪽 프레임마다 xy: `Δ²r_xy/σ_b`, z: `(Δ²r_z + g_s·dt²)/σ_b` | `0.3·dt²` m |
| 6 | 중력 사전값 | `(g_s − 9.81·k)/σ_g`, 풀린 뒤 `g_s ≥ 2` 로 자름 | 3 m/s² |

1 ~ 3번 항에 후버 가중(`δ = 2.5`)을 걸어 4회 되풀이한다. 기본값은 공중에서도 4번을 쓰고 중력은 풀린 높이에서 기록한다. `air_model="parabola"`에서만 5 · 6번을 쓴다.
진단: 고정 구간마다 '풀기 전 접점 이동 RMS'(`lock_residual_cm`), 프레임마다 `depth_adjust = |ρ_iᵀ(r_i − p̂_i)|`(95번째 백분위가 0.25 m 를 넘으면 `depth_adjust_large`).
카메라 이동 실험 모드(`--camera-translation contact`)는 이 판에 넣지 않았다(첫 판 합격 기준 밖).
"""
from __future__ import annotations

import numpy as np

from ..core import filters as F

DEFAULTS = {
    "sigma_par": 0.15, "sigma_perp": 0.03,
    "sigma_h": 0.01, "sigma_p": 0.005,
    "sigma_a_dt2": 8.0, "sigma_b_dt2": 0.3,
    "air_model": "smooth",
    "ray_sigma_min": 0.01,
    "sigma_g": 3.0, "g0": 9.81, "g_min": 2.0,
    "huber_delta": 2.5, "huber_iters": 4,
    "depth_adjust_warn_m": 0.25,
    # 개정 1(2D 재투영 자료 항): 재투영 σ 의 하한(px) · 깊이 눈금을 다시 잡는 바깥 되풀이 · 깊이 고정 σ 하한(m) · 2D 가 없는 프레임의 엔진 위치 σ(m)
    "sigma_px_min": 1.0, "reproj_outer": 3, "lock_sigma_min": 0.005, "fallback_sigma": 0.5,
    "data": "reproj",           # "reproj" = 엔진 2D 재투영(개정 1, 2D 가 있을 때) · "engine3d" = 본문 5.6절의 엔진 3D 위치
}


class TrajectoryError(Exception):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


class _Rows:
    """희소한 행 묶음(열 번호 · 계수 · 오른쪽 값 · 기본 가중 · 후버를 걸지)을 모은다."""

    def __init__(self):
        self.blocks = []          # [(name, cols[R,m], vals[R,m], rhs[R], wt[R], robust)]

    def add(self, name, cols, vals, rhs, wt, robust=False):
        if len(rhs) == 0:
            return
        cols = np.asarray(cols, dtype=np.int64).reshape(len(rhs), -1)
        vals = np.asarray(vals, dtype=np.float64).reshape(len(rhs), -1)
        rhs = np.asarray(rhs, dtype=np.float64)
        wt = np.asarray(wt, dtype=np.float64)
        if len(rhs):
            self.blocks.append((name, cols, vals, rhs, wt, robust))


def _perp_axes(rho):
    """`ρ` 에 수직인 두 단위 축(`[N,3]` 두 개). `e1` 은 수평에 가깝게(`ρ × ẑ`), `e2 = ρ × e1`."""
    z = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(rho, z)
    bad = np.linalg.norm(e1, axis=1) < 1e-6
    if bad.any():
        e1[bad] = np.cross(rho[bad], np.array([1.0, 0.0, 0.0]))
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(rho, e1)
    return e1, e2


def _runs(mask):
    return F.mask_to_intervals(mask)


def _dynamics_rows(rows: "_Rows", n: int, air, fps, p, g_fixed) -> None:
    """기본은 공중을 포함한 모든 안쪽 프레임에 매끄러움, 옛 모드는 공중에서 포물선."""
    if p["air_model"] == "smooth":
        air = ()
    dt = 1.0 / fps
    nx = 3 * n
    in_air = np.zeros(n, dtype=bool)
    for seg in air:
        in_air[seg["takeoff"] + 1:seg["land"]] = True
    centers = np.arange(1, n - 1)
    sm = centers[~in_air[centers]]
    sig_a = p["sigma_a_dt2"] * dt * dt
    for c in range(3):
        cols = np.stack([3 * (sm + 1) + c, 3 * sm + c, 3 * (sm - 1) + c], axis=1)
        rows.add("smooth", cols, np.tile([1.0, -2.0, 1.0], (len(sm), 1)), np.zeros(len(sm)), np.full(len(sm), 1.0 / sig_a ** 2))
    sig_b = p["sigma_b_dt2"] * dt * dt
    for s, seg in enumerate(air):
        ci = np.arange(seg["takeoff"] + 1, seg["land"])
        ci = ci[(ci >= 1) & (ci <= n - 2)]
        if not len(ci):
            continue
        for c in range(2):
            cols = np.stack([3 * (ci + 1) + c, 3 * ci + c, 3 * (ci - 1) + c], axis=1)
            rows.add("parabola", cols, np.tile([1.0, -2.0, 1.0], (len(ci), 1)), np.zeros(len(ci)), np.full(len(ci), 1.0 / sig_b ** 2))
        cols = np.stack([3 * (ci + 1) + 2, 3 * ci + 2, 3 * (ci - 1) + 2], axis=1)
        if g_fixed.get(s) is None:
            cols = np.concatenate([cols, np.full((len(ci), 1), nx + s)], axis=1)
            vals = np.concatenate([np.tile([1.0, -2.0, 1.0], (len(ci), 1)), np.full((len(ci), 1), dt * dt)], axis=1)
            rhs = np.zeros(len(ci))
        else:
            vals = np.tile([1.0, -2.0, 1.0], (len(ci), 1))
            rhs = np.full(len(ci), -g_fixed[s] * dt * dt)
        rows.add("parabola", cols, vals, rhs, np.full(len(ci), 1.0 / sig_b ** 2))


def build_rows(p_hat, rho, offsets, grounded, planted, air, w, fps, p, g_fixed) -> tuple[_Rows, int]:
    """모든 항의 행을 만든다. 돌려주는 값 `(rows, n_unknown)`. `g_fixed[s]` 가 숫자면 그 구간의 `g_s` 는 상수로 둔다(미지수가 아니다)."""
    n = p_hat.shape[0]
    dt = 1.0 / fps
    S = len(air) if p["air_model"] == "parabola" else 0
    nx = 3 * n
    rows = _Rows()
    # 1 자료 ---------------------------------------------------------------
    use = np.flatnonzero(w > 0)
    e1, e2 = _perp_axes(rho)
    for dirs, sig in ((rho, p["sigma_par"]), (e1, p["sigma_perp"]), (e2, p["sigma_perp"])):
        cols = 3 * use[:, None] + np.arange(3)[None, :]
        d = dirs[use]
        rows.add("data", cols, d, np.einsum("ij,ij->i", d, p_hat[use]), w[use] / sig ** 2, robust=True)
    # 2 닿음 높이 / 3 고정 --------------------------------------------------
    for k in range(2):
        gi = np.flatnonzero(grounded[:, k])
        rows.add("height", (3 * gi + 2)[:, None], np.ones((len(gi), 1)), -offsets[gi, k, 2], np.full(len(gi), 1.0 / p["sigma_h"] ** 2), robust=True)
        for a, b in _runs(planted[:, k]):
            if b <= a:
                continue
            i = np.arange(a + 1, b + 1)
            for c in range(3):
                cols = np.stack([3 * i + c, 3 * (i - 1) + c], axis=1)
                vals = np.tile([1.0, -1.0], (len(i), 1))
                rhs = -(offsets[i, k, c] - offsets[i - 1, k, c])
                rows.add("lock", cols, vals, rhs, np.full(len(i), 1.0 / p["sigma_p"] ** 2), robust=True)
    _dynamics_rows(rows, n, air, fps, p, g_fixed)
    return rows, nx + S


def _gravity_rows(rows: _Rows, air, nx, p, k, g_fixed):
    free = [s for s in range(len(air)) if g_fixed.get(s) is None]
    if free:
        rows.add("gravity", np.array(free)[:, None] + nx, np.ones((len(free), 1)), np.full(len(free), p["g0"] * k),
                 np.full(len(free), 1.0 / p["sigma_g"] ** 2))


def _gravity_from_height(root, air, fps, fallback):
    """공중 구간 안쪽의 평균 수직 가속도. 경로를 푼 뒤 기록에만 쓴다."""
    gravity = np.full(len(air), fallback, dtype=np.float64)
    for s, seg in enumerate(air):
        z = root[max(0, seg["takeoff"]):seg["land"] + 1, 2]
        if len(z) >= 3:
            gravity[s] = np.clip(-np.diff(z, n=2).mean() * fps ** 2, 0., 50.)
    return gravity


def _huber(res_norm, delta):
    a = np.abs(res_norm)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))


def _solve(rows: _Rows, m, p, x0=None):
    """후버 가중 되풀이(`huber_iters` 회) 정규방정식 풀이."""
    x = x0
    for it in range(p["huber_iters"]):
        A = np.zeros((m, m))
        b = np.zeros(m)
        for name, cols, vals, rhs, wt, robust in rows.blocks:
            wr = wt
            if robust and x is not None:
                res = np.einsum("rj,rj->r", vals, x[cols]) - rhs
                wr = wt * _huber(res * np.sqrt(wt), p["huber_delta"])
            nn = cols.shape[1]
            for a_ in range(nn):
                for b_ in range(nn):
                    np.add.at(A, (cols[:, a_], cols[:, b_]), wr * vals[:, a_] * vals[:, b_])
                np.add.at(b, cols[:, a_], wr * vals[:, a_] * rhs)
        A[np.diag_indices(m)] += 1e-12
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError as e:
            raise TrajectoryError("singular", f"이동 경로의 정규방정식이 특이하다 — 값이 있는 프레임이 없다?({e})") from None
        if not np.isfinite(x).all():
            raise TrajectoryError("singular", "풀이에 NaN 이 섞였다")
    return x


# ---------------------------------------------------------------------------
# 개정 1 (2026-12-10): 자료 항을 '엔진 2D 재투영'으로, 발 고정을 '깊이 방향만'으로
# ---------------------------------------------------------------------------
def noise_sigma(x) -> float:
    """프레임마다 독립인 잡음의 σ 를 자료에서 어림한다: 2차 차분의 MAD ÷ √6 (흰 잡음 ε 의 2차 차분 분산 = 6σ²). `x[N]` 또는 `[N,D]`(성분을 한데 모은다)."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < 5:
        return 0.0
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    d2 = d2.reshape(-1)
    d2 = d2[np.isfinite(d2)]
    if not len(d2):
        return 0.0
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))


def _solve_depth_bands(diagonal, adjacent, second, rhs):
    """대칭 5대각 정규방정식을 두 이웃 행에만 소거한다. 인자는 이번 풀이의 작업 배열."""
    n = len(rhs)
    for i in range(n - 1):
        factor = adjacent[i] / diagonal[i]
        diagonal[i + 1] -= factor * adjacent[i]
        rhs[i + 1] -= factor * rhs[i]
        if i + 2 < n:
            factor2 = second / diagonal[i]
            diagonal[i + 2] -= factor2 * second
            adjacent[i + 1] -= factor * second
            rhs[i + 2] -= factor2 * rhs[i]
    rhs[-1] /= diagonal[-1]
    rhs[-2] = (rhs[-2] - adjacent[-1] * rhs[-1]) / diagonal[-2]
    for i in range(n - 3, -1, -1):
        rhs[i] = (rhs[i] - adjacent[i] * rhs[i + 1] - second * rhs[i + 2]) / diagonal[i]
    return rhs


def smooth_along_ray(p_hat, cam_center, w, fps, params=None):
    """카메라에서 뿌리까지의 거리만 후버 자료 항과 2차 차분으로 고른다."""
    p = _params(params)
    root = np.asarray(p_hat, dtype=np.float64)
    center = np.asarray(cam_center, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    v = root - center
    depth = np.linalg.norm(v, axis=1)
    ok = w > 0
    sigma = max(noise_sigma(depth[ok]), p["ray_sigma_min"])
    info = {"sigma_depth_m": float(sigma), "depth_change_p95_m": 0.0}
    n = len(depth)
    if n < 3 or not ok.any():
        return root.copy(), info

    # 두 번째 차분의 DᵀD. 주대각 · 바로 옆 대각 · 두 칸 옆 대각만 저장한다.
    strength = 1.0 / (p["sigma_a_dt2"] / fps ** 2) ** 2
    diagonal = np.zeros(n)
    diagonal[:-2] += strength
    diagonal[1:-1] += 4 * strength
    diagonal[2:] += strength
    adjacent = np.full(n - 1, -4 * strength)
    adjacent[[0, -1]] = -2 * strength
    x = depth.copy()
    if ok.sum() == 1:
        x.fill(depth[ok][0])
    else:
        for _ in range(p["huber_iters"]):
            weight = w * _huber((x - depth) / sigma, p["huber_delta"]) / sigma ** 2
            x = _solve_depth_bands(diagonal + weight + 1e-12, adjacent.copy(), strength, weight * depth)
    info["depth_change_p95_m"] = float(np.percentile(np.abs(x - depth)[ok], 95))
    ray = v / np.maximum(depth, 1e-9)[:, None]
    return center + ray * x[:, None], info


def _reproj_blocks(obs, r, wf):
    """재투영 행의 재료: `(fi, gu[M,3], gv[M,3], bu[M], bv[M], z[M], wj[M])`. 행 `gu·r_i = bu` 의 잔차 ÷ `z` = 화소 오차."""
    wj = np.asarray(obs["w"], dtype=np.float64) * (np.asarray(wf)[:, None] > 0)
    fi, ji = np.nonzero(wj > 0)
    f, cx, cy = float(obs["f"]), float(obs["cx"]), float(obs["cy"])
    Rcw = np.asarray(obs["R_cw"], dtype=np.float64)[fi]
    u = np.asarray(obs["uv"], dtype=np.float64)[fi, ji, 0] - cx
    v = np.asarray(obs["uv"], dtype=np.float64)[fi, ji, 1] - cy
    gu = f * Rcw[:, 0, :] - u[:, None] * Rcw[:, 2, :]
    gv = f * Rcw[:, 1, :] - v[:, None] * Rcw[:, 2, :]
    q = np.asarray(obs["off"], dtype=np.float64)[fi, ji] - np.asarray(obs["c"], dtype=np.float64)[fi]      # o − c
    z = np.einsum("mj,mj->m", Rcw[:, 2, :], r[fi] + q)
    z = np.maximum(z, 0.3)
    return fi, gu, gv, -np.einsum("mj,mj->m", gu, q), -np.einsum("mj,mj->m", gv, q), z, wj[fi, ji]


def fit_frames_2d(obs, r0, wf, iters: int = 3):
    """프레임마다 따로(시간 항 없이) 뿌리를 2D 에 맞춘다: `(p_tilde[N,3], resid_px[M], fi[M], ok[N])`. 2D 가 없는 프레임은 `r0` 그대로(`ok = False`)."""
    r = np.array(r0, dtype=np.float64, copy=True)
    n = r.shape[0]
    ok = np.zeros(n, dtype=bool)
    resid = np.zeros(0)
    fi = np.zeros(0, dtype=np.int64)
    for _ in range(iters):
        fi, gu, gv, bu, bv, z, wj = _reproj_blocks(obs, r, wf)
        if not len(fi):
            return r, resid, fi, ok
        s = wj / (z * z)
        A = np.zeros((n, 3, 3))
        b = np.zeros((n, 3))
        np.add.at(A, fi, s[:, None, None] * (gu[:, :, None] * gu[:, None, :] + gv[:, :, None] * gv[:, None, :]))
        np.add.at(b, fi, s[:, None] * (gu * bu[:, None] + gv * bv[:, None]))
        cnt = np.bincount(fi, minlength=n)
        ok = cnt >= 3
        A[ok] += 1e-9 * np.eye(3)
        r[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    fi, gu, gv, bu, bv, z, wj = _reproj_blocks(obs, r, wf)
    resid = np.concatenate([(np.einsum("mj,mj->m", gu, r[fi]) - bu) / z, (np.einsum("mj,mj->m", gv, r[fi]) - bv) / z])
    return r, resid, np.concatenate([fi, fi]), ok


def solve_root(p_hat, rho, offsets, contacts, air, w, fps, k, params=None, obs2d=None, lock_off=None):
    """`Hips` 세계 위치 경로를 푼다. `(root_w[N,3], g[S], diag)`.

    - `p_hat[N,3]` 엔진의 프레임별 위치(세계), `rho[N,3]` 카메라 → `Hips` 단위 벡터, `offsets[N,2,3]` `Hips` 머리에서 묶을 접점까지(`contact_offsets`)
    - `contacts` = `Contacts`(`grounded` · `planted` 불 열), `air` = `[{takeoff, land}]`, `w[N]` 프레임 가중(0 이면 자료 항에서 뺀다), `k` = 6.2절 크기 비
    - `obs2d`(개정 1): 주면 자료 항이 **엔진 2D 재투영**이 된다 — `{uv[N,J,2], off[N,J,3](Hips → 관절, 세계), w[N,J], R_cw[N,3,3], c[N,3], f, cx, cy}`.
      이때 닿음 높이 항은 쓰지 않고(다리 IK 가 맡는다) 발 고정 항은 **광선(깊이) 방향 성분만** 건다. `lock_off[N,2,3]` 을 주면 고정 항의 접점 벡터로 그것을 쓴다
      (엔진이 직접 낸 발 점 — `Hips` 기준). 값을 안 주면(`obs2d=None`) 본문 5.6절의 옛 식 그대로다.
    """
    if obs2d is not None:
        return _solve_root_2d(p_hat, rho, offsets if lock_off is None else lock_off, contacts, air, w, fps, k, params, obs2d)
    p = _params(params)
    p_hat = np.asarray(p_hat, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = p_hat.shape[0]
    if n < 3:
        raise TrajectoryError("too_short", f"프레임이 {n}개뿐이다")
    if not (w > 0).any():
        raise TrajectoryError("singular", "값이 있는 프레임이 하나도 없다")
    grounded = np.asarray(contacts.grounded, dtype=bool)
    planted = np.asarray(contacts.planted, dtype=bool)
    air = [dict(a) for a in air]
    gravity_air = air if p["air_model"] == "parabola" else []
    S = len(gravity_air)
    g_fixed = {}
    for _ in range(2):
        rows, m = build_rows(p_hat, rho, offsets, grounded, planted, gravity_air, w, fps, p, g_fixed)
        if S:
            _gravity_rows(rows, gravity_air, 3 * n, p, k, g_fixed)
        # 고정할 g 는 열이 없으니 미지수 개수에서 뺀다(열 번호는 그대로 두고 사용하지 않는 열에 아주 약한 닻을 단다)
        x = _solve(rows, m, p)
        if not S:
            break
        g = np.array([g_fixed[s] if g_fixed.get(s) is not None else x[3 * n + s] for s in range(S)], dtype=np.float64)
        low = [s for s in range(S) if g_fixed.get(s) is None and g[s] < p["g_min"]]
        if not low:
            break
        for s in low:
            g_fixed[s] = p["g_min"]
    r = x[:3 * n].reshape(n, 3)
    if not S:
        g = _gravity_from_height(r, air, fps, p["g0"] * k)
    diag = _diagnose(r, p_hat, rho, offsets, planted, gravity_air, g, w, fps, p)
    diag["air_model"] = p["air_model"]
    return r, g, diag


def _diagnose(r, p_hat, rho, offsets, planted, air, g, w, fps, p) -> dict:
    n = r.shape[0]
    depth_adj = np.abs(np.einsum("ij,ij->i", rho, r - p_hat))
    seg_before, seg_after = [], []
    for kk, foot in enumerate(("L", "R")):
        for a, b in _runs(planted[:, kk]):
            P0 = p_hat[a:b + 1] + offsets[a:b + 1, kk]
            P1 = r[a:b + 1] + offsets[a:b + 1, kk]
            rms0 = float(np.sqrt(np.mean(np.sum((P0 - P0.mean(axis=0)) ** 2, axis=1)))) * 100
            rms1 = float(np.sqrt(np.mean(np.sum((P1 - P1.mean(axis=0)) ** 2, axis=1)))) * 100
            seg_before.append({"foot": foot, "start": int(a), "end": int(b), "rms_cm": rms0})
            seg_after.append({"foot": foot, "start": int(a), "end": int(b), "rms_cm": rms1})
    p95 = float(np.percentile(depth_adj[w > 0], 95)) if (w > 0).any() else 0.0
    return {
        "depth_adjust": depth_adj, "depth_adjust_p95_m": p95, "depth_adjust_large": bool(p95 > p["depth_adjust_warn_m"]),
        "lock_residual_before": seg_before, "lock_residual_after": seg_after,
        "lock_residual_cm": float(np.median([s["rms_cm"] for s in seg_before])) if seg_before else None,
        "lock_residual_after_cm": float(np.median([s["rms_cm"] for s in seg_after])) if seg_after else None,
        "g": [float(x) for x in g], "n_unknown": int(3 * n + len(air)),
    }


def _solve_root_2d(p_hat, rho, offsets, contacts, air, w, fps, k, params, obs):
    """개정 1 의 경로 풀이. 항: ① 엔진 2D 재투영(화소 오차 ÷ `σ_px`, 후버) ② 깊이 방향 발 고정 ③ 매끄러움 ④ 포물선 ⑤ 중력 사전값.

    `σ_px` 와 깊이 고정 `σ` 는 **자료에서 어림한다**: 프레임마다 따로 맞춘 2D 잔차의 MAD, 고정 구간 안 접점 벡터의 깊이 성분 잡음(`noise_sigma`).
    닿음 높이 항 · 옆 방향 고정 항은 없다 — 뿌리를 화면에서 떼어 내는 제약은 다리 IK 가 맡는다.
    """
    p = _params(params)
    p_hat = np.asarray(p_hat, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = p_hat.shape[0]
    if n < 3:
        raise TrajectoryError("too_short", f"프레임이 {n}개뿐이다")
    if not (w > 0).any():
        raise TrajectoryError("singular", "값이 있는 프레임이 하나도 없다")
    planted = np.asarray(contacts.planted, dtype=bool)
    air = [dict(a) for a in air]
    gravity_air = air if p["air_model"] == "parabola" else []
    S = len(gravity_air)
    cen = np.asarray(obs["c"], dtype=np.float64)
    # 0) 프레임마다 따로 맞춘 뿌리 → 재투영 σ(px)
    p_tilde, resid, _fi, ok = fit_frames_2d(obs, p_hat, w)
    sigma_px = max(float(1.4826 * np.median(np.abs(resid))) if len(resid) else 0.0, p["sigma_px_min"])
    rho_t = p_tilde - cen
    rho_t = rho_t / np.maximum(np.linalg.norm(rho_t, axis=1, keepdims=True), 1e-12)
    # 깊이 고정 σ: 고정 구간 안에서 접점 벡터의 깊이 성분이 프레임마다 얼마나 흔들리나(길이 가중 평균)
    num = den = 0.0
    for kk in range(2):
        for a, b in _runs(planted[:, kk]):
            if b - a + 1 >= 5:
                od = np.einsum("ij,ij->i", offsets[a:b + 1, kk], rho_t[a:b + 1])
                num += noise_sigma(od) * (b - a + 1)
                den += (b - a + 1)
    sigma_od = num / den if den > 0 else 0.0
    sigma_lock = max(np.sqrt(2.0) * sigma_od, p["lock_sigma_min"])
    miss = np.flatnonzero((w > 0) & ~ok)
    r = np.where(ok[:, None], p_tilde, p_hat)
    g_fixed: dict = {}
    g = np.zeros(S)
    for _outer in range(max(1, int(p["reproj_outer"]))):
        for _ in range(2):
            rows = _Rows()
            fi, gu, gv, bu, bv, z, wj = _reproj_blocks(obs, r, w)
            cols = 3 * fi[:, None] + np.arange(3)[None, :]
            wt = w[fi] * wj / (sigma_px * z) ** 2
            rows.add("reproj", cols, gu, bu, wt, robust=True)
            rows.add("reproj", cols, gv, bv, wt, robust=True)
            for c_ in range(3):                                   # 2D 가 없는 프레임만 엔진 위치에 약하게 붙든다
                rows.add("data", (3 * miss + c_)[:, None], np.ones((len(miss), 1)), p_hat[miss, c_], w[miss] / p["fallback_sigma"] ** 2, robust=True)
            for kk in range(2):
                for a, b in _runs(planted[:, kk]):
                    if b <= a:
                        continue
                    i = np.arange(a + 1, b + 1)
                    rb = rho_t[i] + rho_t[i - 1]
                    rb = rb / np.maximum(np.linalg.norm(rb, axis=1, keepdims=True), 1e-12)
                    cols = np.concatenate([3 * i[:, None] + np.arange(3)[None, :], 3 * (i - 1)[:, None] + np.arange(3)[None, :]], axis=1)
                    vals = np.concatenate([rb, -rb], axis=1)
                    rhs = -np.einsum("ij,ij->i", rb, offsets[i, kk] - offsets[i - 1, kk])
                    rows.add("lock", cols, vals, rhs, np.full(len(i), 1.0 / sigma_lock ** 2), robust=True)
            _dynamics_rows(rows, n, gravity_air, fps, p, g_fixed)
            if S:
                _gravity_rows(rows, gravity_air, 3 * n, p, k, g_fixed)
            x = _solve(rows, 3 * n + S, p)
            if not S:
                break
            g = np.array([g_fixed[s] if g_fixed.get(s) is not None else x[3 * n + s] for s in range(S)], dtype=np.float64)
            low = [s for s in range(S) if g_fixed.get(s) is None and g[s] < p["g_min"]]
            if not low:
                break
            for s in low:
                g_fixed[s] = p["g_min"]
        r = x[:3 * n].reshape(n, 3)
    if not S:
        g = _gravity_from_height(r, air, fps, p["g0"] * k)
    diag = _diagnose(r, np.where(ok[:, None], p_tilde, p_hat), rho_t, offsets, planted, gravity_air, g, w, fps, p)
    diag["air_model"] = p["air_model"]
    bias = np.einsum("ij,ij->i", p_tilde - p_hat, rho_t)[ok & (w > 0)]
    diag.update({"mode": "reproj", "sigma_px": float(sigma_px), "sigma_lock_m": float(sigma_lock), "frames_2d": int(ok.sum()),
                 "engine_depth_bias_m": float(np.median(bias)) if len(bias) else 0.0, "p_tilde": p_tilde})
    return r, g, diag

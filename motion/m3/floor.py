# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""바닥 · 위 방향 (T17). 엔진 기술 설계 5.4절.

출력: 0번 카메라 좌표(`y` 아래)의 바닥 평면 `y = a·x + b·z + c`, 위쪽 단위 법선 `n = normalize(a, −1, b)`, 평면 위 높이는 `n·X − d`
(`camera.py` 와 같은 약속: 카메라 중심이 바닥 위 `h` 에 있으면 `d = −h`).

맞춤(5.4절 3번): 미지수 `(a, b, c)`, 잔차 `e_k = y_k − (a·x_k + b·z_k + c)`. 사전값 `a0 = 0`(카메라가 옆으로 기울지 않았다), `b0 = u0.z/(−u0.y)`,
벌점 `1.35·a` · `1.25·(b − b0)`, 한계 `|a| ≤ 0.2` · `|b − b0| ≤ 0.5`. 가우스-뉴턴 10회, 매회 가중을 다시 계산: 점이 평면 **위**(공중, `e_k < 0`)면
`1/(1 + (e_k/0.03)²)`, 아래면 1 — 발은 바닥 아래로 못 가므로 아래쪽 껍질에 맞춘다. (의 꼴 · 벌점 값. scipy 의
`soft_l1` 대신 위 가중을 쓴다.)
퇴화(4번): 후보 점을 평면에 눕혔을 때 작은 쪽 주성분의 표준편차가 문턱 미만이면 `n = u0` 로 고정하고 `c` 만 푼다. 문턱(개정 2) = `clip(3 × max(평면 근처 잔차의
표준편차, 발 점의 깊이 잡음), 0.06, 0.15)`.
0.15 m 보다 좁은 퍼짐에서 맞춘 법선이 사전값과 6° 넘게 다르면 믿지 않는다(`weak_fit_far_from_prior`).
후보 점이 10개 미만이면 `n = u0`, 높이는 '가장 낮은 발바닥 점의 5번째 백분위가 z = 0' 이 되게 정한다(`degenerate = true`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULTS = {
    "iters": 10,
    "pen_a": 1.35,
    "pen_b": 1.25,
    "a_max": 0.2,
    "b_span": 0.5,
    "air_scale": 0.03,         # m — 평면 위 점의 가중 폭
    "min_points": 10,
    "degenerate_std": 0.15,    # m — 작은 쪽 주성분 표준편차 문턱(상한 — 이보다 넓게 퍼지면 늘 맞춘다)
    # 개정 2: 문턱을 자료의 잡음에 맞춘다 — `clip(noise_mult × max(평면 근처 잔차의 표준편차, pos_noise_m), std_min, degenerate_std)`. 잡음이 작은 엔진은 접점이 좁게 퍼져도 기울기를 맞춘다.
    # 그렇게 좁은 퍼짐(< degenerate_std)에서 맞춘 법선이 사전값과 `max_dev_deg` 넘게 다르면 믿지 않는다(다리가 화면 밖인 클립의 지어낸 발 점 등)
    "degenerate_noise_mult": 3.0, "degenerate_std_min": 0.06, "degenerate_max_dev_deg": 6.0,
    "force_prior": False,      # 개정 2(2부): 참이면 법선은 사전값, 높이만 푼다(발이 화면에 안 보여 준 점이 엔진이 지어낸 발일 때 — 풀이 묶기가 넣는다)
    "pos_noise_m": 0.0,        # 부르는 쪽이 넣는다: 발 점의 수평(깊이) 자리 잡음(엔진 뿌리 깊이의 프레임 사이 떨림). 이 잡음이 만든 퍼짐을 진짜 퍼짐으로 보지 않는다
    "low_percentile": 5.0,
    "up_body_max_dev_deg": 45.0, "body_low_m": 0.10, "body_low_frac": 0.5,
}


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


@dataclass
class Floor:
    n: np.ndarray                 # [3] 위쪽 단위 법선(0번 카메라 좌표)
    d: float                      # n·X = d  (카메라 중심 높이 = −d)
    a: float
    b: float
    c: float
    pitch_deg: float              # 카메라가 아래로 숙인 각(+아래)
    roll_deg: float               # 옆으로 기운 각(+ 화면 시계 반대 아님 — atan2(n.x, −n.y))
    cam_height_m: float
    rmse_m: float                 # 쓴 점의 평면까지 부호 있는 거리의 RMS
    degenerate: bool
    n_points: int
    info: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        """`refined.json` 의 `floor` 칸(2.5절)."""
        return {"n_c0": [float(x) for x in self.n], "d": float(self.d), "pitch_deg": float(self.pitch_deg), "roll_deg": float(self.roll_deg),
                "cam_height_m": float(self.cam_height_m), "rmse_m": float(self.rmse_m), "degenerate": bool(self.degenerate)}

    def height(self, X) -> np.ndarray:
        """점(0번 카메라 좌표)의 바닥 위 높이(m)."""
        return np.asarray(X, dtype=np.float64) @ self.n - self.d


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def angles_from_normal(n):
    """위쪽 법선 `n`(카메라 좌표)의 카메라 숙임 · 기울기(°). 숙임 = 아래를 볼 때 +, 기울기 = `atan2(n.x, −n.y)`."""
    n = _unit(n)
    pitch = float(np.degrees(np.arctan2(-n[2], np.hypot(n[0], n[1]))))
    roll = float(np.degrees(np.arctan2(n[0], -n[1])))
    return pitch, roll


def plane_coeffs(n, d):
    """위쪽 법선 · `d` → `(a, b, c)` (`y = a·x + b·z + c`). `n·X = d` ⇒ `a = −n.x/n.y`, `b = −n.z/n.y`, `c = d/n.y`. 법선이 카메라 y 축과 수직이면 `ValueError`."""
    n = _unit(n)
    if abs(n[1]) < 1e-9:
        raise ValueError("바닥 법선이 카메라 y 축과 수직이다")
    return float(-n[0] / n[1]), float(-n[2] / n[1]), float(d / n[1])


def _make(n, d, pts, degenerate, info) -> Floor:
    n = _unit(n)
    a, b, c = plane_coeffs(n, d)
    pitch, roll = angles_from_normal(n)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    rmse = float(np.sqrt(np.mean((pts @ n - d) ** 2))) if len(pts) else float("nan")
    return Floor(n=n, d=float(d), a=a, b=b, c=c, pitch_deg=pitch, roll_deg=roll, cam_height_m=float(-d), rmse_m=rmse,
                 degenerate=bool(degenerate), n_points=int(len(pts)), info=info)


def _normal_from_ab(a, b):
    return _unit(np.array([a, -1.0, b]))


def _solve_c(x, y, z, a, b, w_scale, iters, c0=None):
    """`a` · `b` 를 고정하고 `c` 만 푼다(아래쪽 껍질 가중을 되풀이)."""
    r = y - a * x - b * z
    c = float(np.min(r) if c0 is None else c0)
    for _ in range(iters):
        e = r - c
        w = np.where(e < 0, 1.0 / (1.0 + (e / w_scale) ** 2), 1.0)
        c = float(np.sum(w * r) / np.sum(w))
    return c


def _pca_small_std(pts, n) -> float:
    """점을 법선 `n` 에 수직인 평면에 눕혔을 때 작은 쪽 주성분의 표준편차."""
    n = _unit(n)
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 = _unit(e1)
    e2 = np.cross(n, e1)
    uv = np.stack([pts @ e1, pts @ e2], axis=1)
    uv = uv - uv.mean(axis=0)
    cov = uv.T @ uv / max(1, len(uv))
    return float(np.sqrt(max(np.linalg.eigvalsh(cov)[0], 0.0)))


def fit_floor(points_c0, u0, params=None) -> Floor:
    """바닥 맞춤. `points_c0[K,3]` = 후보 점(0번 카메라 좌표, `y` 아래), `u0[3]` = 위 방향 사전값(위쪽 단위 벡터, `y` 성분 < 0)."""
    p = _params(params)
    pts = np.asarray(points_c0, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    u0 = _unit(u0)
    if u0[1] > -1e-3:
        raise ValueError("위 방향 사전값의 y 성분이 위쪽(< 0)이어야 한다")
    K = len(pts)
    if K < p["min_points"]:
        # 점이 모자라다: n = u0, 높이는 가장 낮은 점의 5번째 백분위가 바닥
        if K == 0:
            return _make(u0, -1.0, pts, True, {"reason": "no_points", "iterations": 0})
        s = pts @ u0                                              # 위쪽 좌표(클수록 높다)
        d = float(np.percentile(s, p["low_percentile"]))
        return _make(u0, d, pts, True, {"reason": "few_points", "iterations": 0})
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    s0 = -u0[1]
    a_u, b0 = u0[0] / s0, u0[2] / s0                              # u0 를 y 성분이 −1 이 되게 늘린 평면의 기울기
    a0 = 0.0
    A = np.stack([x, z, np.ones(K)], axis=1)
    P = np.diag([p["pen_a"] ** 2, p["pen_b"] ** 2, 0.0])
    theta0 = np.array([a0, b0, 0.0])
    theta = np.array([a0, b0, float(np.min(y - b0 * z))])
    for _ in range(p["iters"]):
        e = y - A @ theta
        w = np.where(e < 0, 1.0 / (1.0 + (e / p["air_scale"]) ** 2), 1.0)
        M = A.T @ (A * w[:, None]) + P
        rhs = A.T @ (w * y) + P @ theta0
        theta = np.linalg.solve(M, rhs)
        a_c = float(np.clip(theta[0], -p["a_max"], p["a_max"]))
        b_c = float(np.clip(theta[1], b0 - p["b_span"], b0 + p["b_span"]))
        if a_c != theta[0] or b_c != theta[1]:
            c_c = _solve_c(x, y, z, a_c, b_c, p["air_scale"], 3, c0=theta[2])
            theta = np.array([a_c, b_c, c_c])
    a, b, c = (float(v) for v in theta)
    n_fit = _normal_from_ab(a, b)
    small = _pca_small_std(pts, n_fit)
    e_fit = y - (a * x + b * z + c)                                # 양수 = 평면 아래. 평면 근처(공중 점을 뺀 아래쪽 껍질)의 잔차 퍼짐 = 발 점의 높이 잡음
    near = e_fit[e_fit > -p["air_scale"]]
    resid = float(np.std(near)) if len(near) >= 3 else float("inf")
    noise = max(resid, float(p["pos_noise_m"]))                   # 높이 잡음과 수평(깊이) 잡음 가운데 큰 쪽 — 깊이 잡음이 큰 엔진은 한 줄로 걸어도 점이 옆으로 퍼져 보인다
    thr = float(np.clip(p["degenerate_noise_mult"] * noise, min(p["degenerate_std_min"], p["degenerate_std"]), p["degenerate_std"]))
    dev = float(np.degrees(np.arccos(np.clip(float(n_fit @ u0), -1.0, 1.0))))
    info = {"iterations": p["iters"], "small_std_m": small, "fit_ab": [a, b], "resid_std_m": resid, "pos_noise_m": float(p["pos_noise_m"]), "threshold_m": thr, "fit_dev_deg": dev}
    weak = small < p["degenerate_std"] and dev > p["degenerate_max_dev_deg"]
    if small < thr or weak or p["force_prior"]:
        # 제자리 동작(또는 좁은 퍼짐에서 사전값과 크게 다른 맞춤): 법선은 사전값, 높이만 푼다
        a2, b2 = a_u, b0
        c2 = _solve_c(x, y, z, a2, b2, p["air_scale"], p["iters"])
        n = _normal_from_ab(a2, b2)
        d = float(c2 * n[1])                                      # n·X = d ⇒ d = n.y·c
        info["reason"] = "unobserved_feet" if p["force_prior"] else ("degenerate" if small < thr else "weak_fit_far_from_prior")
        return _make(n, d, pts, True, info)
    n = n_fit
    d = float(c * n[1])
    info["reason"] = "fit"
    return _make(n, d, pts, False, info)


# ---------------------------------------------------------------------------
# 입력 만들기
# ---------------------------------------------------------------------------
def up_prior_from_heads(T, heads_c0, frames=None, max_dev_deg=None, info=None) -> np.ndarray:
    """위 방향 사전값 `u0 = normalize(0.5·(0,−1,0) + 0.5·u_body)`(5.4절 2번). `u_body` = 프레임별 몸통 위 벡터(엉덩이 가운데 → 어깨 가운데)의 성분별 중앙값을 정규화한 것.

    `heads_c0[N,26,3]` = 0번 카메라 좌표의 FK 뼈 머리 위치. 엉덩이 가운데 = `*UpLeg` 머리의 가운데, 어깨 가운데 = `*Arm` 머리의 가운데.
    """
    H = np.asarray(heads_c0, dtype=np.float64)
    if frames is not None:
        H = H[np.asarray(frames, dtype=bool)]
    hip = 0.5 * (H[:, T.idx["LeftUpLeg"]] + H[:, T.idx["RightUpLeg"]])
    sho = 0.5 * (H[:, T.idx["LeftArm"]] + H[:, T.idx["RightArm"]])
    v = sho - hip
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    median = np.median(v, axis=0)
    u_body = median / max(np.linalg.norm(median), 1e-9)
    camera_up = np.array([0.0, -1.0, 0.0])
    dev = float(np.degrees(np.arccos(np.clip(u_body @ camera_up, -1.0, 1.0))))
    use_camera = dev > (DEFAULTS["up_body_max_dev_deg"] if max_dev_deg is None else max_dev_deg)
    if info is not None:
        info.update(up_from="camera" if use_camera else "body_mix", up_body_dev_deg=dev)
    return camera_up if use_camera else _unit(0.5 * camera_up + 0.5 * u_body)


def lowest_points(sole_c0, up, frames=None):
    """프레임마다 두 발의 발바닥 점(뒤꿈치 · 발볼 · 발끝) 가운데 `up` 방향으로 가장 낮은 점 하나. `sole_c0` = `{heel, ball, toe: [N,2,3]}`.

    돌려주는 값 `(points[K,3], frames[K])`. `frames`(불 `[N]`)가 있으면 그 프레임만.
    """
    pts = np.stack([sole_c0["heel"], sole_c0["ball"], sole_c0["toe"]], axis=1)       # [N,3,2,3]
    N = pts.shape[0]
    pts = pts.reshape(N, 6, 3)
    return lowest_body_points(pts, up, frames)


def lowest_body_points(heads_c0, up, frames=None):
    """선택한 프레임마다 위 방향 높이가 가장 낮은 뼈 머리와 그 프레임 번호."""
    pts = np.asarray(heads_c0, dtype=np.float64)
    idx = np.arange(len(pts)) if frames is None else np.flatnonzero(frames)
    lowest = np.argmin(pts[idx] @ np.asarray(up, dtype=np.float64), axis=1)
    return pts[idx, lowest], idx

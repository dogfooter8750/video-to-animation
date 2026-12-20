# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""카메라 (T04). 엔진 기술 설계 1.1절 · 5.4절.

좌표계
  - 화소 `P`: u 오른쪽 · v 아래, 화소 가운데가 정수(OpenCV).
  - 카메라 `C`: +X 오른쪽 · +Y 아래 · +Z 앞(광축), m.
  - 세계 `W`: +Z 위(바닥 z = 0) · +Y = 0번 프레임 카메라가 보는 쪽을 바닥에 눕힌 방향 · +X = 0번 프레임 화면 오른쪽.
  - `T_wc` = 카메라 → 세계 4×4: `X_w = R_wc · X_c + t_wc` (`t_wc` = 세계에서의 카메라 중심).
투영: `u = fx·X/Z + cx`, `v = fy·Y/Z + cy`.

바닥 평면: 단위 법선 `n`(위쪽)과 `d` 로 `n · X = d`. 카메라 중심(원점)이 바닥 위 `h` 에 있으면 `d = −h`. 점의 바닥 위 높이 = `n·X − d`.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def make_K(f, cx, cy, fy=None) -> np.ndarray:
    """내부 행렬 3×3. `fy` 를 안 주면 `fx = fy = f`(1.1절 첫 판)."""
    fy = f if fy is None else fy
    return np.array([[f, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def default_focal(width: int, height: int) -> float:
    """초점 기본값 `f = sqrt(W² + H²)` px(주 엔진의 기본값과 같다, 1.1절)."""
    return float(np.hypot(width, height))


def default_K(width: int, height: int, f=None) -> np.ndarray:
    return make_K(default_focal(width, height) if f is None else f, width / 2.0, height / 2.0)


PHONE_DIAG_FOV_DEG = 73.0      # `preset_phone`: 폰 기본 카메라의 대각 화각 어림(4.2절 '초점')
DIAG_35MM = 43.267             # 35 mm 필름 대각선(mm) — 35 mm 환산 초점거리의 기준


def focal_from_options(focal: dict | None, width: int, height: int) -> tuple[float, str]:
    """작업 옵션의 `focal`(`{mode, value?, unit?}`)에서 초점 `(f px, focal_mode)` 를 만든다(4.2절 '초점').

    - `diag`(기본): `f = sqrt(W² + H²)`
    - `preset_phone`: 대각 화각 73° 로 가정한 `f = diag / (2·tan(36.5°))`
    - `user`: `value` 와 `unit` — `px`(기본) · `hfov_deg`(수평 화각, `f = (W/2)/tan(h/2)`) · `mm35`(35 mm 환산, `f = mm·diag/43.267`)
    """
    mode = (focal or {}).get("mode", "diag")
    diag = float(np.hypot(width, height))
    if mode == "diag":
        return diag, "diag"
    if mode == "preset_phone":
        return diag / (2.0 * np.tan(np.radians(PHONE_DIAG_FOV_DEG / 2.0))), "preset_phone"
    if mode == "user":
        value = (focal or {}).get("value")
        unit = (focal or {}).get("unit", "px")
        if value is None or not float(value) > 0:
            raise ValueError("focal.mode = user 에는 0 보다 큰 focal.value 가 필요하다")
        v = float(value)
        if unit == "px":
            return v, "user"
        if unit == "hfov_deg":
            if not 1.0 <= v <= 179.0:
                raise ValueError(f"수평 화각은 1 ~ 179° 여야 한다: {v}")
            return (width / 2.0) / float(np.tan(np.radians(v / 2.0))), "user"
        if unit == "mm35":
            return v * diag / DIAG_35MM, "user"
        raise ValueError(f"focal.unit 은 px · hfov_deg · mm35 중 하나: {unit}")
    raise ValueError(f"focal.mode 는 diag · user · preset_phone 중 하나: {mode}")


def project(K, Xc) -> np.ndarray:
    """카메라 좌표 `[..., 3]` → 화소 `[..., 2]`. 카메라 뒤쪽(`Z ≤ 0`)은 투영할 수 없어 NaN."""
    K = np.asarray(K, dtype=np.float64)
    Xc = np.asarray(Xc, dtype=np.float64)
    z = Xc[..., 2]
    ok = z > _EPS
    zs = np.where(ok, z, 1.0)
    u = K[0, 0] * Xc[..., 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[..., 1] / zs + K[1, 2]
    out = np.stack([u, v], axis=-1)
    return np.where(ok[..., None], out, np.nan)


def ray(K, uv) -> np.ndarray:
    """화소 `[..., 2]` → 카메라 좌표의 단위 광선 `[..., 3]`(Z > 0)."""
    K = np.asarray(K, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    x = (uv[..., 0] - K[0, 2]) / K[0, 0]
    y = (uv[..., 1] - K[1, 2]) / K[1, 1]
    r = np.stack([x, y, np.ones_like(x)], axis=-1)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def unproject(K, uv, depth) -> np.ndarray:
    """화소 `[..., 2]` 와 깊이(카메라 Z, m) `[...]` → 카메라 좌표 `[..., 3]`."""
    K = np.asarray(K, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    x = (uv[..., 0] - K[0, 2]) / K[0, 0] * depth
    y = (uv[..., 1] - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, np.broadcast_to(depth, x.shape)], axis=-1)


# ---------------------------------------------------------------------------
# 4×4 변환
# ---------------------------------------------------------------------------
def make_T(R, t) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def invert_T(T) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Ri = np.swapaxes(R, -1, -2)
    return make_T(Ri, -np.einsum("...ij,...j->...i", Ri, t))


def apply_T(T, X) -> np.ndarray:
    """점 `[..., 3]` 에 `T` 를 적용한다. `T` 가 `[N,4,4]` 이고 `X` 가 `[N,...,3]` 이면 프레임별로(앞 차원이 맞아야 한다)."""
    T = np.asarray(T, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    return np.einsum("...ij,...j->...i", T[..., :3, :3], X) + T[..., :3, 3]


def camera_center(T_wc) -> np.ndarray:
    return np.asarray(T_wc, dtype=np.float64)[..., :3, 3]


# ---------------------------------------------------------------------------
# 세계 좌표 만들기 (1.1절)
# ---------------------------------------------------------------------------
def world_from_floor(n_c0, d, hips_c0) -> np.ndarray:
    """0번 프레임 카메라 좌표의 바닥(`n_c0` 위쪽 단위 법선, `d`)과 `Hips` 위치로 세계 `W` 를 세운다. 돌려주는 값은 `T_wc0`(카메라 → 세계).

    `up = n`, `right = normalize(X_C − (X_C·n)·n)`(카메라 +X 를 바닥에 눕힘), `forward = up × right`.
    행이 `[right; forward; up]` 인 행렬이 카메라 좌표 → 세계 회전 `R_wc` 다(설계 문서의 'R_cw 의 행 = …' 과 같은 행렬 —
    `T_wc` 가 카메라 → 세계라는 정의를 따라 이 행렬을 `R_wc` 로 쓴다). 원점은 `Hips` 를 바닥(`n·X = d`)에 내린 점.
    카메라가 바닥을 정면으로 내려다봐 `n ∥ X_C` 가 되는 퇴화에서는 카메라 +Y 를 대신 눕힌다.
    """
    n = np.asarray(n_c0, dtype=np.float64)
    n = n / np.linalg.norm(n)
    hips = np.asarray(hips_c0, dtype=np.float64)
    xc = np.array([1.0, 0.0, 0.0])
    right = xc - (xc @ n) * n
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0]) - n[1] * n
    right = right / np.linalg.norm(right)
    forward = np.cross(n, right)
    R_wc = np.stack([right, forward, n], axis=0)
    p_floor = hips - (n @ hips - d) * n
    return make_T(R_wc, -R_wc @ p_floor)


def floor_height(n, d, X) -> np.ndarray:
    """카메라 좌표 점의 바닥 위 높이(m) `n·X − d`."""
    return np.asarray(X, dtype=np.float64) @ np.asarray(n, dtype=np.float64) - d


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------
def blender_camera(T_wc, K, W, H, sensor_width: float = 36.0) -> dict:
    """Blender 카메라 물체 값. Blender 카메라는 −Z 를 보고 +Y 가 위라서 회전은 `R_wc · diag(1, −1, −1)`.

    `lens = sensor_width · fx / W`(`sensor_fit = HORIZONTAL`), `shift_x = (W/2 − cx)/W`, `shift_y = (cy − H/2)/W`.
    돌려주는 값: `{matrix[4,4], lens, shift_x, shift_y, sensor_width, sensor_fit, width, height}`.
    """
    T = np.asarray(T_wc, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    M = T.copy()
    M[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return {
        "matrix": M,
        "lens": float(sensor_width * K[0, 0] / W),
        "shift_x": float((W / 2.0 - K[0, 2]) / W),
        "shift_y": float((K[1, 2] - H / 2.0) / W),
        "sensor_width": float(sensor_width),
        "sensor_fit": "HORIZONTAL",
        "width": int(W),
        "height": int(H),
    }


# ---------------------------------------------------------------------------
# 화소 → 세계
# ---------------------------------------------------------------------------
def floor_pt(K, T_wc, uv) -> np.ndarray:
    """화소의 광선이 세계 바닥(z = 0)과 만나는 점 `Xw[..., 3]`. 광선이 바닥을 향하지 않으면 NaN."""
    T = np.asarray(T_wc, dtype=np.float64)
    r_c = ray(K, uv)
    r_w = np.einsum("...ij,...j->...i", T[..., :3, :3], r_c)
    c = T[..., :3, 3]
    dz = r_w[..., 2]
    hit = dz < -_EPS
    s = np.where(hit, -c[..., 2] / np.where(hit, dz, -1.0), np.nan)
    hit = hit & (s > 0)
    X = c + r_w * s[..., None]
    return np.where(hit[..., None], X, np.nan)


def at_depth(K, T_wc, uv, depth) -> np.ndarray:
    """화소의 광선 위에서 카메라 깊이(Z, m)가 `depth` 인 점의 세계 좌표 `[..., 3]`."""
    return apply_T(T_wc, unproject(K, uv, depth))

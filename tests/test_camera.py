# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""합성 카메라 투영과 역변환."""
import numpy as np
import pytest

from motion.core import camera as cam
from motion.core import rot as R

RNG = np.random.default_rng(404)


def random_T(n=None, height=(0.5, 2.0)):
    """무작위 카메라 자세(카메라 → 세계): 대체로 +Y 쪽을 보고 약간 기울어진 것."""
    def one():
        R0 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # 정면 · 수평
        tilt = R.mat_from_quat(R.quat_exp(RNG.normal(size=3) * [0.15, 0.1, 0.2]))
        t = np.array([RNG.normal(), RNG.normal(), RNG.uniform(*height)])
        return cam.make_T(tilt @ R0, t)
    return one() if n is None else np.stack([one() for _ in range(n)])


# --- K · 투영 ---------------------------------------------------------------------
def test_make_K_and_default_focal():
    K = cam.make_K(1390.0, 540.0, 960.0)
    assert np.array_equal(K, [[1390, 0, 540], [0, 1390, 960], [0, 0, 1]])
    assert cam.make_K(1000, 10, 20, fy=900)[1, 1] == 900
    assert abs(cam.default_focal(1080, 1920) - np.hypot(1080, 1920)) < 1e-12  # 2202.9…
    Kd = cam.default_K(1080, 1920)
    assert Kd[0, 2] == 540 and Kd[1, 2] == 960 and abs(Kd[0, 0] - 2202.9) < 0.1


def test_project_ray_roundtrip():
    K = cam.make_K(1100.0, 640.0, 360.0, fy=1090.0)  # fx != fy, 주점도 가운데가 아니어도 된다
    X = np.stack([RNG.uniform(-2, 2, 500), RNG.uniform(-2, 2, 500), RNG.uniform(0.5, 9, 500)], axis=-1)
    uv = cam.project(K, X)
    assert uv.shape == (500, 2)
    # 광선 × 깊이 = 원래 점
    r = cam.ray(K, uv)
    assert np.abs(np.linalg.norm(r, axis=-1) - 1).max() < 1e-12 and np.all(r[:, 2] > 0)
    assert np.abs(r * (X[:, 2] / r[:, 2])[:, None] - X).max() < 1e-9
    assert np.abs(cam.unproject(K, uv, X[:, 2]) - X).max() < 1e-9
    # 공식
    assert np.allclose(uv[:, 0], 1100 * X[:, 0] / X[:, 2] + 640)
    assert np.allclose(uv[:, 1], 1090 * X[:, 1] / X[:, 2] + 360)


def test_project_known_values_and_behind_camera():
    K = cam.make_K(1000.0, 500.0, 400.0)
    assert np.allclose(cam.project(K, [0, 0, 5]), [500, 400])  # 광축 = 주점
    assert np.allclose(cam.project(K, [1, 2, 4]), [750, 900])
    assert np.allclose(cam.ray(K, [500, 400]), [0, 0, 1])
    behind = cam.project(K, [[0, 0, -1], [0, 0, 0], [1, 1, 2]])
    assert np.isnan(behind[0]).all() and np.isnan(behind[1]).all() and np.isfinite(behind[2]).all()


# --- 4×4 ----------------------------------------------------------------------------------
def test_invert_and_apply_T():
    T = random_T(5)
    X = RNG.normal(size=(5, 7, 3))
    Tinv = cam.invert_T(T)
    for i in range(5):
        Y = cam.apply_T(T[i], X[i])
        assert np.abs(cam.apply_T(Tinv[i], Y) - X[i]).max() < 1e-12
    assert np.abs(T @ Tinv - np.eye(4)).max() < 1e-12
    assert np.allclose(cam.camera_center(T), T[:, :3, 3])


# --- 세계 좌표 만들기 -----------------------------------------------------------------------------
def test_world_from_floor_axes_and_origin():
    for _ in range(50):
        # 카메라가 앞쪽 아래로 기울어 바닥을 보고 있는 흔한 경우
        pitch, roll = RNG.uniform(-0.5, 0.5), RNG.uniform(-0.15, 0.15)
        up_c = R.mat_from_quat(R.quat_exp([pitch, 0, roll])) @ np.array([0, -1.0, 0])  # 카메라 좌표의 위쪽
        up_c = up_c / np.linalg.norm(up_c)
        h = RNG.uniform(0.8, 2.0)
        d = -h
        r = np.array([RNG.uniform(-0.5, 0.5), RNG.uniform(-0.1, 0.4), RNG.uniform(2.0, 6.0)])
        ground = r - (up_c @ r - d) * up_c  # 앞쪽 바닥 위의 한 점
        hips = ground + up_c * RNG.uniform(0.8, 1.1)  # 그 위 0.8 ~ 1.1 m 에 Hips
        T = cam.world_from_floor(up_c, d, hips)
        Rw = T[:3, :3]
        assert np.abs(Rw @ Rw.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(Rw) - 1) < 1e-12
        # 바닥 법선 → 세계 +Z
        assert np.allclose(Rw @ up_c, [0, 0, 1], atol=1e-12)
        # 카메라 +X(오른쪽)를 바닥에 눕힌 것 → 세계 +X, 카메라가 보는 방향 → 세계 +Y 쪽
        assert abs((Rw @ [1.0, 0, 0])[1]) < 1e-12 and (Rw @ [1.0, 0, 0])[0] > 0
        assert (Rw @ [0.0, 0, 1])[1] > 0
        # 바닥 평면 위의 점은 z = 0, 카메라 높이 = −d
        p = RNG.normal(size=(20, 3))
        p = p - (p @ up_c - d)[:, None] * up_c
        assert np.abs(cam.apply_T(T, p)[:, 2]).max() < 1e-12
        assert abs(cam.camera_center(T)[2] - h) < 1e-12
        # Hips 를 바닥에 내린 점이 원점
        hips_w = cam.apply_T(T, hips)
        assert abs(hips_w[0]) < 1e-12 and abs(hips_w[1]) < 1e-12
        assert abs(hips_w[2] - cam.floor_height(up_c, d, hips)) < 1e-12 and hips_w[2] > 0


def test_world_from_floor_degenerate_looking_down():
    T = cam.world_from_floor([1, 0, 0], -1.5, [0.2, 0.0, 3.0])  # 법선이 카메라 +X 와 평행(말도 안 되는 자세) — 오류 없이 직교 행렬
    assert np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max() < 1e-12


# --- Blender 카메라 -------------------------------------------------------------------------------
def test_blender_camera_values():
    W, H = 1080, 1920
    K = cam.make_K(1390.0, 540.0, 960.0)
    T = cam.make_T([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, 0, 1.11])
    b = cam.blender_camera(T, K, W, H)
    assert abs(b["lens"] - 36.0 * 1390.0 / 1080.0) < 1e-12 and b["shift_x"] == 0.0 and b["shift_y"] == 0.0
    M = b["matrix"]
    # Blender 카메라 축: X 오른쪽 · Y 위 · −Z 가 보는 방향
    assert np.allclose(M[:3, 0], [1, 0, 0]) and np.allclose(M[:3, 1], [0, 0, 1]) and np.allclose(-M[:3, 2], [0, 1, 0])
    assert np.allclose(M[:3, 3], [0, 0, 1.11])
    assert abs(np.linalg.det(M[:3, :3]) - 1) < 1e-12
    # 주점이 가운데에서 벗어나면 shift
    b2 = cam.blender_camera(T, cam.make_K(1000.0, 600.0, 900.0), 1080, 1920)
    assert abs(b2["shift_x"] - (540 - 600) / 1080) < 1e-15 and abs(b2["shift_y"] - (900 - 960) / 1080) < 1e-15
    assert b["sensor_fit"] == "HORIZONTAL"


def test_blender_camera_reproduces_pinhole_projection():
    """Blender 모델(카메라 −Z · +Y 위, 센서 · shift)로 투영해도 우리 K 투영과 같은 화소가 나온다."""
    W, H = 1280, 720
    K = cam.make_K(1100.0, 650.0, 350.0, fy=1100.0)
    for _ in range(5):
        T = random_T()
        b = cam.blender_camera(T, K, W, H, sensor_width=36.0)
        Xw = cam.at_depth(K, T, np.stack([RNG.uniform(0, W, 200), RNG.uniform(0, H, 200)], axis=-1), RNG.uniform(1, 8, 200))
        # 우리 쪽
        Xc = cam.apply_T(cam.invert_T(T), Xw)
        uv_ours = cam.project(K, Xc)
        # Blender 쪽: 카메라 물체 좌표 → 정규화 → 센서 · shift
        Xb = cam.apply_T(cam.invert_T(b["matrix"]), Xw)
        f_px = b["lens"] * W / b["sensor_width"]
        u = W / 2 - b["shift_x"] * W + f_px * Xb[:, 0] / -Xb[:, 2]
        v = H / 2 + b["shift_y"] * W - f_px * Xb[:, 1] / -Xb[:, 2]
        assert np.abs(np.stack([u, v], axis=-1) - uv_ours).max() < 1e-8


# --- 화소 → 세계: floor_pt · at_depth ----------------------------------------------------------------
def test_floor_pt_at_depth_roundtrip_random_cameras():
    K = cam.make_K(1300.0, 600.0, 500.0)
    for _ in range(20):
        T = random_T()
        uv = np.stack([RNG.uniform(0, 1200, 100), RNG.uniform(0, 1000, 100)], axis=-1)
        Xf = cam.floor_pt(K, T, uv)
        ok = np.isfinite(Xf).all(axis=-1)
        assert np.abs(Xf[ok][:, 2]).max() < 1e-9  # 바닥 위
        uv_back = cam.project(K, cam.apply_T(cam.invert_T(T), Xf[ok]))
        assert np.abs(uv_back - uv[ok]).max() < 1e-6
        D = RNG.uniform(1, 9, 100)
        Xd = cam.at_depth(K, T, uv, D)
        Xc = cam.apply_T(cam.invert_T(T), Xd)
        assert np.abs(Xc[:, 2] - D).max() < 1e-9
        assert np.abs(cam.project(K, Xc) - uv).max() < 1e-6
    # 수평선 위쪽 화소는 바닥에 닿지 않는다
    T = cam.make_T([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, 0, 1.11])
    K = cam.make_K(1390.0, 540.0, 960.0)
    assert np.isnan(cam.floor_pt(K, T, [540, 900])).all() and np.isnan(cam.floor_pt(K, T, [540, 960])).all()

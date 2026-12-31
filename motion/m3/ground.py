# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""표준 마네킹의 조각별 표면과 프레임별 땅 높이(m)."""
from __future__ import annotations

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk
from . import contacts as C
from .trajectory import _solve_depth_bands

DEFAULTS = {"enabled": True, "tau_s": 0.25, "hold": 1.0, "base_weight": 0.02,
            "pen_weight": 10.0, "air_weight": 1.0, "land_s": 0.15, "len_ref_s": 0.5,
            "min_anchor_s": 0.2, "iters": 12, "uneven_m": 0.25}

# 몸을 이루는 조각의 쉼 자세 치수. 관절은 assets/mannequin/bones.txt 의 자리다. 모든 조각은 뼈 하나에 붙는다.
SURFACE = []  # (조각 이름, 뼈, 종류, 쉼 자세의 세계 좌표 치수)


def _box(name, bone, center, size):
    c, s = np.asarray(center, float), np.asarray(size, float) / 2
    corners = np.array([[c[0] + sx * s[0], c[1] + sy * s[1], c[2] + sz * s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    SURFACE.append((name, bone, "pts", corners))


def _sphere(name, bone, center, r):
    SURFACE.append((name, bone, "sph", (np.asarray(center, float), float(r))))


def _cyl(name, bone, p0, p1, r0, r1):
    SURFACE.append((name, bone, "cyl", (np.asarray(p0, float), np.asarray(p1, float), float(r0), float(r1))))


def _ell(name, bone, center, radii, n=14):
    c, rr = np.asarray(center, float), np.asarray(radii, float)
    pts = []
    for i in range(n + 1):
        th = np.pi * i / n
        for j in range(2 * n):
            ph = np.pi * j / n
            pts.append(c + rr * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
    SURFACE.append((name, bone, "pts", np.array(pts)))


for side, s in (("Left", 1), ("Right", -1)):
    def P(p):
        return (p[0] * s, p[1], p[2])
    _cyl(side + "Shoulder", side + "Shoulder", P((0.04, 0, 1.41)), P((0.145, 0, 1.41)), 0.035, 0.04)
    _sphere(side + "Arm.ball", side + "Arm", P((0.165, 0, 1.41)), 0.052)
    _cyl(side + "Arm", side + "Arm", P((0.165, 0, 1.41)), P((0.445, 0, 1.41)), 0.048, 0.040)
    _sphere(side + "ForeArm.ball", side + "ForeArm", P((0.445, 0, 1.41)), 0.041)
    _cyl(side + "ForeArm", side + "ForeArm", P((0.445, 0, 1.41)), P((0.705, 0, 1.41)), 0.040, 0.031)
    _box(side + "Hand", side + "Hand", P((0.76, 0, 1.40)), (0.11, 0.09, 0.055))
    _sphere(side + "UpLeg.ball", side + "UpLeg", P((0.09, 0, 0.93)), 0.075)
    _cyl(side + "UpLeg", side + "UpLeg", P((0.09, 0, 0.93)), P((0.09, 0, 0.50)), 0.075, 0.055)
    _sphere(side + "Leg.knee", side + "Leg", P((0.09, 0, 0.50)), 0.056)
    _cyl(side + "Leg", side + "Leg", P((0.09, 0, 0.50)), P((0.09, 0, 0.08)), 0.055, 0.040)
    _sphere(side + "Leg.ankle", side + "Leg", P((0.09, 0, 0.08)), 0.042)
    _box(side + "Foot", side + "Foot", P((0.09, -0.04, 0.045)), (0.095, 0.18, 0.09))
    _box(side + "ToeBase", side + "ToeBase", P((0.09, -0.17, 0.02)), (0.095, 0.08, 0.04))
_box("Hips", "Hips", (0, 0, 0.955), (0.31, 0.20, 0.17))
_box("Spine", "Spine", (0, 0, 1.11), (0.27, 0.18, 0.12))
_box("Spine1", "Spine1", (0, 0, 1.23), (0.29, 0.19, 0.12))
_box("Spine2", "Spine2", (0, 0, 1.36), (0.34, 0.21, 0.17))
_cyl("Neck", "Neck", (0, 0, 1.42), (0, 0, 1.56), 0.05, 0.045)
_ell("Head", "Head", (0, 0.014, 1.607), (0.081, 0.097, 0.108))

NAMES = [p[0] for p in SURFACE]
FEET = [i for i, nm in enumerate(NAMES) if nm.endswith("Foot") or nm.endswith("ToeBase")]
BODY = [i for i in range(len(NAMES)) if i not in FEET]


def _local(T, b, p):
    return (np.asarray(p, float) - T.rest_head[b]) @ T.rest_R[b]              # rest_R^T (p − head) — 행 벡터 꼴


def surface_low(T, rot_w, root_w):
    """조각마다 가장 낮은 z `[N,P]`."""
    rot_w, root_w = np.asarray(rot_w, float), np.asarray(root_w, float)
    H = sk.fk_heads(T, rot_w, root_w)
    Rm = R.mat_from_quat(rot_w)
    out = np.zeros((len(root_w), len(SURFACE)))
    for i, (_nm, bone, kind, dat) in enumerate(SURFACE):
        b = T.idx[bone]
        Rb, hb = Rm[:, b], H[:, b]
        if kind == "pts":
            loc = _local(T, b, dat)                                            # [K,3]
            out[:, i] = (hb[:, None, 2] + np.einsum("nj,kj->nk", Rb[:, 2, :], loc)).min(axis=1)
        elif kind == "sph":
            c, r = dat
            out[:, i] = hb[:, 2] + Rb[:, 2, :] @ _local(T, b, c) - r
        else:
            p0, p1, r0, r1 = dat
            l0, l1 = _local(T, b, p0), _local(T, b, p1)
            ax = (l1 - l0) / np.linalg.norm(l1 - l0)
            az = Rb[:, 2, :] @ ax                                              # 축의 세계 z 성분
            rim = np.sqrt(np.maximum(1.0 - az * az, 0.0))
            z0 = hb[:, 2] + Rb[:, 2, :] @ l0 - r0 * rim
            z1 = hb[:, 2] + Rb[:, 2, :] @ l1 - r1 * rim
            out[:, i] = np.minimum(z0, z1)
    return out

# 정강이와 발목은 발 IK가 발과 함께 올린다.
TRACK = [i for i in BODY if NAMES[i] not in ("LeftLeg", "RightLeg", "LeftLeg.ankle", "RightLeg.ankle")]


def ground_track(T, rot_w, root_w, contacts, fps, params=None, *, valid=None):
    """고정 접점은 양쪽으로, 몸 표면은 뚫을 때만 건 땅 높이 줄과 진단 값."""
    p = {**DEFAULTS, **(params or {})}
    n = len(root_w)
    g = np.zeros(n)
    info = dict(applied=False, base_m=0.0, min_m=0.0, max_m=0.0,
                planted_frames=0, pen_frames=0, air_held=0)
    if not p["enabled"] or n == 0:
        return g, info

    sole = sk.sole_points(T, rot_w, sk.fk_heads(T, rot_w, root_w))
    zp = np.full((n, 2), np.nan)
    wp = np.zeros((n, 2))
    for k, side in enumerate("LR"):
        foot = {name: xyz[:, k] for name, xyz in sole.items()}
        for row in contacts.intervals[side]:
            a, b = row["start"], row["end"] + 1
            seconds = (b - a) / fps
            if row["kind"] == "planted" and seconds >= p["min_anchor_s"] - 1e-9:
                zp[a:b, k] = C.point_track(foot, row["point"])[a:b, 2]
                wp[a:b, k] = np.clip(seconds / p["len_ref_s"], 0.2, 4.0)
    zb = surface_low(T, rot_w, root_w)[:, TRACK].min(axis=1)
    if valid is not None:
        missing = ~np.asarray(valid, dtype=bool)
        zp[missing], wp[missing], zb[missing] = np.nan, 0.0, np.inf

    planted = np.flatnonzero(np.isfinite(zp).any(axis=1))
    foot_weight = wp.sum(axis=1)
    foot_sum = (np.nan_to_num(zp) * wp).sum(axis=1)
    if planted.size:
        info["planted_frames"] = int(planted.size)
        info["base_m"] = float(np.nanmedian(zp))
        g = np.interp(np.arange(n), planted, foot_sum[planted] / foot_weight[planted])
    elif not (zb < 0).any():
        return g, info
    info["pen_frames"] = int(np.sum(zb < g - 0.01))
    g = np.minimum(g, zb)

    # λ D2ᵀD2 + μ D1ᵀD1의 세 대각. 짧은 클립에도 같은 식을 적용한다.
    lam, mu = (p["tau_s"] * fps) ** 4, p["hold"]
    diagonal = foot_weight + p["base_weight"]
    diagonal[:-1] += mu
    diagonal[1:] += mu
    diagonal[:-2] += lam
    diagonal[1:-1] += 4 * lam
    diagonal[2:] += lam
    adjacent = np.full(n - 1, -mu, dtype=float)
    adjacent[:-1] -= 2 * lam
    adjacent[1:] -= 2 * lam
    rhs = foot_sum + p["base_weight"] * info["base_m"]
    body = np.where(np.isfinite(zb), zb, 0.0)

    def solve_height(height, diag, target):
        for _ in range(p["iters"]):
            weight = p["pen_weight"] * (zb < height)
            den, num = diag + weight, target + weight * body
            height = _solve_depth_bands(den, adjacent.copy(), lam, num) if n > 1 else num / den
        return height

    g = solve_height(g, diagonal, rhs)
    landing = max(1, round(p["land_s"] * fps))
    air_weight, air_height = np.zeros(n), np.zeros(n)
    for air in contacts.air:
        start, end = air["takeoff"], air["land"]
        last = end if air.get("open_end") else end - landing
        if last > start:
            frames = slice(start + 1, last + 1)
            air_weight[frames] = p["air_weight"]
            air_height[frames] = g[end if air.get("open_start") else start]
            info["air_held"] += 1
    if info["air_held"]:
        g = solve_height(g, diagonal + air_weight, rhs + air_weight * air_height)
    info.update(applied=bool(g.any()), min_m=float(g.min()), max_m=float(g.max()))
    return g, info

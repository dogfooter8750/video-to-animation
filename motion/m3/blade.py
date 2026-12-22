# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""시간 풀이 (아) 손 · 무기 — 칼 방향 구하기 (T21). 엔진 기술 설계 5.8절 ① ~ ④.

곧은 무기 하나(오른손 기준 — 두 손 쥠 포함)의 방향을 그림 · 손 · 손목에서 모아 한 줄로 합친다. 활 · 쌍검은 이번 범위가 아니다.
`weapon` 값(`auto｜none｜straight`)의 자리는 그대로 둔다(`sword_directions(weapon=…)`) — 무기 종류를 늘릴 때 이 값이 갈래가 된다.

  ① 손목 방향의 재료  `d_hand` = normalize(index_mcp_R − pinky_mcp_R)(엔진 손 · `hand_valid` 가 거짓이면 믿음 0), `d_wrist` = 지금 손목이 뜻하는 칼끝 방향
  ② 칼 선분 검출      `line_candidates`(LSD + Canny · HoughLinesP + 거르기 · 점수) → `link_candidates`(앞뒤 2프레임 이음)
                      · 더함 1 `blur_axis`(고정 카메라에서 흐린 칼의 주축 — 방향만) · 더함 2 칼 길이 `L`(끝점들의 95번째 백분위, 0.3 ~ 2.2 m)
  ③ 3D 로 올리기      `lift_tip`(끝점 광선 ∩ 쥔 점 둘레 구면 → 두 해) · 방향만이면 광선 평면에 `d_hand` 를 눕힘 · `choose_branch`(두 상태 비터비)
  ④ 합치기            `d = normalize(w_b·d_blade + 0.3·hand_valid·d_hand + 0.1·d_wrist)`, `w_b` = 끝점 1.0 / 방향만 0.6 / 없음 0,
                      근거 없는 프레임은 앞뒤 근거 사이 구면 보간(간격 0.4초까지), 그 뒤 단위 벡터 One-Euro(fc_min 6 Hz · beta 2)를 앞뒤로

순수 함수 층: `sword_core`(2D 관측 · 카메라 좌표의 쥔 점 · `d_hand` · `d_wrist` 를 배열로 받는다 — 합성 시험이 그림 없이 이쪽으로 넣는다) ·
`blade_observations`(그림 → 끝점 · 방향 관측) · `sword_directions(job, draft, cam)`(둘을 잇고 세계 좌표로 올린다).
적용(`apply_sword`)과 두 손 쥠(`two_hand`)은 `hands.py`.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core import camera as cam_mod
from ..core import rot as R
from ..core import skeleton as sk
from ..core.filters import bidir, mask_to_intervals, one_euro_vec
from ..io import read_image
from . import hands as H

DEFAULTS = {
    # ② 선분 검출(`blade.py` `line_candidates` 의 값 — 상자 높이 H 기준)
    "win_frac": 0.63, "near_max": 0.19, "far_min": 0.20, "far_max": 0.63, "cross_max": 0.042, "len_min": 0.13,
    "outside_min": 0.59, "temporal_diff": 17.0, "temporal_min": 0.46,
    "canny_lo": 34, "canny_hi": 100, "hough_thresh": 24, "hough_len": 0.12, "hough_gap": 0.035,
    "score_d0": 0.9, "score_cross": 2.7, "score_temporal": 0.27, "per_frame": 6, "max_window_px": 1024,
    # 이음
    "link_cos": 0.87, "link_dist_frac": 0.115, "link_votes": 2, "link_window": 2,
    # 더함 1 · 2
    "blur_diff": 17.0, "blur_min_frac": 0.002,
    # 고유값의 비가 작은 원형 얼룩은 제외한다.
    "blur_min_elong": 3.0,
    # `len_pct`: 명세는 90 이었으나 투영 길이는 베기 중 짧아 보여 칼 길이를 과소 추정(0.73 ~ 0.76 vs 0.805)한다95(99 는 잡음으로 길이가 부풀고 최대 오차가 커진다)
    "len_pct": 95.0, "len_lo": 0.3, "len_hi": 2.2, "len_min_cands": 5,
    # ③ ④
    "unary_hand": 1.0, "unary_wrist": 0.3,
    "w_tip": 1.0, "w_dir": 0.6, "w_hand": 0.3, "w_wrist": 0.1, "interp_s": 0.4,
    "fc_min": 6.0, "beta": 2.0, "low_conf": 0.4, "low_conf_s": 0.3, "present_frac": 0.15,
    # 개정 1: 그림 근거(끝점 · 방향)는 엔진 손 축과 `agree_deg` 안으로 맞을 때만 온전한 믿음을 받는다. 손 근거가 없거나 어긋나면 믿음을 `uncorr_cap`
    # (< low_conf)으로 누른다 — 끝점 하나로는 '가까운 해 · 먼 해'를 가를 근거가 손목 사전뿐이고, 닻(쥔 점)이 틀리면 끝점도 엉뚱한 선에서 온다.
    "corroborate": True, "agree_deg": 45.0, "uncorr_cap": 0.35,
    # R1.9: 맞장구는 `agree_min_s` 초 이상 이어질 때만 친다(그보다 짧은 끊김은 잇는다). 한두 프레임짜리 맞장구는 우연일 수 있고(두 해 가운데 손 축에 가까운 쪽을 고른
    # 뒤라 45° 안에 들 확률이 높다), 그런 토막은 손목에 싣지도 않으므로 믿음 칸에 1.00 이 남으면 렌더와 어긋난다
    "agree_min_s": 0.2,
}

AUX_DEFAULT = ["heel_L", "bigtoe_L", "smalltoe_L", "heel_R", "bigtoe_R", "smalltoe_R", "wrist_L", "wrist_R", "index_mcp_L", "pinky_mcp_L",
               "index_mcp_R", "pinky_mcp_R", "middle_tip_L", "middle_tip_R", "nose", "ear_L", "ear_R"]
WEAPONS = ("auto", "none", "straight")


def _merge(params: dict | None) -> dict:
    p = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"알 수 없는 칼 방향 값: {sorted(unknown)}")
        p.update(params)
    return p


def _unit(v, eps: float = 1e-12):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _angle(a, b):
    return np.arccos(np.clip(np.sum(np.asarray(a) * np.asarray(b), axis=-1), -1.0, 1.0))


def slerp_dir(a, b, t):
    """단위 벡터 사이 구면 보간(`t` 스칼라 또는 `[..]`)."""
    a, b = _unit(a), _unit(b)
    th = _angle(a, b)[..., None]
    t = np.asarray(t, dtype=np.float64)
    t = t[..., None] if t.ndim else t
    s = np.sin(th)
    near = s < 1e-9
    wa = np.where(near, 1.0 - t, np.sin((1.0 - t) * th) / np.where(near, 1.0, s))
    wb = np.where(near, t, np.sin(t * th) / np.where(near, 1.0, s))
    return _unit(wa * a + wb * b)


# ---------------------------------------------------------------------------
# ② 칼 선분 검출
# ---------------------------------------------------------------------------
def line_candidates(gray, mask, anchor_px, H_box, bg=None, params: dict | None = None, lsd=None) -> list:
    """한 프레임의 칼 후보 선분(점수 높은 순 최대 6개). 각 후보 `{anchor_px, base_px(닻 쪽 끝), tip_px(먼 끝), score}`.

    `gray`: 회색 그림 `uint8[h,w]` · `mask`: 사람 마스크(불 · 없으면 `None` — 그러면 '마스크 밖' 검사를 건너뛴다) · `anchor_px`: 닻 = 쥔 점의 화소
    (두 손 쥠 구간은 두 손목 화소의 가운데) · `H_box`: 사람 상자 높이(px) · `bg`: 배경(고정 카메라의 프레임 중앙값 그림 — 없으면 '배경과 다른가' 검사를 건너뜀).
    닻 둘레 `0.63 H` 창에서 LSD + Canny(34, 100) · `HoughLinesP` 로 선분을 모은 뒤: 가까운 끝이 닻에서 `0.19 H` 이내, 먼 끝이 `0.20 ~ 0.63 H`,
    닻에서 선까지 수직 거리 `0.042 H` 미만, 길이 `0.13 H` 이상, 선 위 표본 20개의 59% 이상이 마스크 밖, 배경이 있으면 17 단계 넘게 다른 표본이 46% 이상.
    점수 `d1 − 0.9·d0 − 2.7·cross + 0.27·temporal`.
    """
    p = _merge(params)
    h, w = gray.shape[:2]
    a = np.asarray(anchor_px, dtype=np.float64)
    if not np.isfinite(a).all() or not H_box > 0:
        return []
    ext = p["win_frac"] * H_box
    lo = np.floor(a - ext).astype(int).clip(0)
    hi = np.ceil(a + ext).astype(int).clip(0, [w, h])
    x0, y0 = lo
    x1, y1 = hi
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = np.ascontiguousarray(gray[y0:y1, x0:x1])
    s = min(1.0, p["max_window_px"] / max(crop.shape))
    work = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else crop
    lsd = lsd if lsd is not None else cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(work)[0]
    lines = [] if segs is None else [q.reshape(2, 2) for q in np.asarray(segs, dtype=np.float64).reshape(-1, 4)]      # OpenCV 4 는 [M,1,4], 5.1 은 [M,4]
    edges = cv2.Canny(work, p["canny_lo"], p["canny_hi"])
    hough = cv2.HoughLinesP(edges, 1.0, np.pi / 240, p["hough_thresh"], minLineLength=p["hough_len"] * H_box * s,
                            maxLineGap=p["hough_gap"] * H_box * s)
    if hough is not None:
        lines.extend(q.reshape(2, 2) for q in np.asarray(hough, dtype=np.float64).reshape(-1, 4))
    out = []
    grid = np.linspace(0.10, 0.96, 20)[:, None]
    for line in lines:
        pair = np.asarray(line, dtype=np.float64) / s + lo
        d = np.linalg.norm(pair - a, axis=1)
        order = np.argsort(d)
        start, tip = pair[order]
        d0, d1 = np.sort(d) / H_box
        u = _unit(tip - start)
        along = (start - a) @ u
        cross = np.linalg.norm((start - a) - along * u) / H_box
        if d0 > p["near_max"] or not (p["far_min"] < d1 < p["far_max"]) or cross > p["cross_max"] or (d1 - d0) < p["len_min"]:
            continue
        sample = np.rint(start + grid * (tip - start)).astype(int).clip([0, 0], [w - 1, h - 1])
        xs, ys = sample.T
        if mask is not None and np.mean(~np.asarray(mask, dtype=bool)[ys, xs]) < p["outside_min"]:
            continue
        temporal = 0.0
        if bg is not None:
            temporal = float(np.mean(np.abs(gray[ys, xs].astype(np.float64) - bg[ys, xs].astype(np.float64)) > p["temporal_diff"]))
            if temporal < p["temporal_min"]:
                continue
        score = d1 - p["score_d0"] * d0 - p["score_cross"] * cross + p["score_temporal"] * temporal
        out.append({"anchor_px": a.tolist(), "base_px": start.tolist(), "tip_px": tip.tolist(), "score": float(score)})
    out.sort(key=lambda c: -c["score"])
    return out[: p["per_frame"]]


def link_candidates(per_frame, width: float, params: dict | None = None) -> list:
    """앞뒤 2프레임 안의 이웃 프레임 중 **방향 코사인 > 0.87 · 끝점 거리 < 0.115 × 화면 너비** 인 후보가 있는 프레임이 2개 이상인 후보만 받아들인다
    (이웃 프레임마다 한 표). 프레임마다 `0.10 × 표 수 + 점수` 가 가장 큰 후보 하나. 돌려주는 값: 받아들인 후보들(`i` = 프레임 번호가 붙는다).

    `per_frame[i]` = `line_candidates` 의 결과(빈 목록 가능).
    """
    p = _merge(params)
    n = len(per_frame)
    thr_d = p["link_dist_frac"] * width
    accepted = []
    for i, current in enumerate(per_frame):
        neigh = list(per_frame[max(0, i - p["link_window"]):i]) + list(per_frame[i + 1:i + 1 + p["link_window"]])
        ranked = []
        for c in current:
            tip = np.asarray(c["tip_px"], dtype=np.float64)
            direction = _unit(tip - np.asarray(c["anchor_px"], dtype=np.float64))
            votes = 0
            for other in neigh:
                for o in other:
                    ot = np.asarray(o["tip_px"], dtype=np.float64)
                    if direction @ _unit(ot - np.asarray(o["anchor_px"], dtype=np.float64)) > p["link_cos"] and np.linalg.norm(ot - tip) < thr_d:
                        votes += 1
                        break
            if votes >= p["link_votes"]:
                ranked.append((0.10 * votes + c["score"], c))
        if ranked:
            best = dict(max(ranked, key=lambda r: r[0])[1])
            best["i"] = i
            accepted.append(best)
    return accepted


def blur_axis(diff, mask, anchor_px, H_box, params: dict | None = None):
    """더함 1 — 흐린 칼: 고정 카메라에서 `|프레임 − 배경| > 17` 이고 사람 마스크 밖인 화소를 닻 둘레 `0.63 H` 창에서 모아, 닻을 지나는 주축
    (닻 기준 2차 모멘트의 큰 고유벡터)을 2D 단위 방향으로 돌려준다(부호: 화소가 몰린 쪽 = 닻에서 멀어지는 쪽). 화소 수가 `0.002·H²` 미만이면 `None`.
    끝점은 없고 방향만 있다."""
    p = _merge(params)
    h, w = diff.shape[:2]
    a = np.asarray(anchor_px, dtype=np.float64)
    if not np.isfinite(a).all() or not H_box > 0:
        return None
    ext = p["win_frac"] * H_box
    lo = np.floor(a - ext).astype(int).clip(0)
    hi = np.ceil(a + ext).astype(int).clip(0, [w, h])
    x0, y0 = lo
    x1, y1 = hi
    if x1 <= x0 or y1 <= y0:
        return None
    sel = np.asarray(diff[y0:y1, x0:x1], dtype=np.float64) > p["blur_diff"]
    if mask is not None:
        sel &= ~np.asarray(mask, dtype=bool)[y0:y1, x0:x1]
    ys, xs = np.nonzero(sel)
    if len(xs) < p["blur_min_frac"] * H_box * H_box:
        return None
    rel = np.stack([xs + x0, ys + y0], axis=1) - a
    C = rel.T @ rel / len(rel)
    vals, vecs = np.linalg.eigh(C)
    if p["blur_min_elong"] > 1.0:                                          # 길쭉함은 얼룩 자신의 모양(무게중심 둘레 공분산)으로 잰다
        ev = np.linalg.eigvalsh(np.cov(rel.T))
        if ev[1] < p["blur_min_elong"] * max(ev[0], 1e-9):
            return None
    v = vecs[:, -1]
    if rel.mean(axis=0) @ v < 0:
        v = -v
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# ③ 3D 로 올리기
# ---------------------------------------------------------------------------
def lift_tip(G_c, ray, L):
    """끝점 광선 `ray`(카메라 좌표 · 단위 `ρ`)와 쥔 점 `G_c` 에서 칼 방향 두 해 `(d_near, d_far)`(단위).

    끝 `T = Z·ρ` 가 쥔 점에서 `L` 만큼 떨어진 점: `Z = G·ρ ± sqrt((G·ρ)² − ‖G‖² + L²)`, `d = normalize(Z·ρ − G)`. 작은 쪽(카메라 쪽) · 큰 쪽(반대쪽).
    근이 없으면(광선이 구에 안 닿음) 광선에서 `G` 에 가장 가까운 점(`Z = G·ρ`)을 두 해 모두로 돌려준다 — 부르는 쪽이 `tip_discriminant < 0` 으로 알 수 있다.
    """
    G = np.asarray(G_c, dtype=np.float64)
    r = _unit(ray)
    b = np.sum(G * r, axis=-1)
    disc = b * b - np.sum(G * G, axis=-1) + np.asarray(L, dtype=np.float64) ** 2
    s = np.sqrt(np.maximum(disc, 0.0))
    return _unit((b - s)[..., None] * r - G), _unit((b + s)[..., None] * r - G)


def tip_discriminant(G_c, ray, L):
    """`lift_tip` 의 근의 판별식 `(G·ρ)² − ‖G‖² + L²`(음수면 근이 없다)."""
    G = np.asarray(G_c, dtype=np.float64)
    r = _unit(ray)
    return np.sum(G * r, axis=-1) ** 2 - np.sum(G * G, axis=-1) + np.asarray(L, dtype=np.float64) ** 2


def plane_direction(K, anchor_px, dir2d, d_ref):
    """방향만 있을 때(더함 1): 닻 광선과 2D 방향이 만드는 평면(카메라 중심을 지남)에 `d_ref`(`d_hand`, 없으면 `d_wrist`)를 눕혀 정규화한다.
    `d_ref` 가 평면에 거의 수직이면 평면 안에서 2D 방향 쪽을 가리키는 벡터를 쓴다."""
    r0 = cam_mod.ray(K, np.asarray(anchor_px, dtype=np.float64))
    r1 = cam_mod.ray(K, np.asarray(anchor_px, dtype=np.float64) + 100.0 * np.asarray(dir2d, dtype=np.float64))
    n = np.cross(r0, r1)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return _unit(r1 - r0 * (r0 @ r1))
    n = n / nn
    d = np.asarray(d_ref, dtype=np.float64)
    q = d - n * (n @ d)
    if np.linalg.norm(q) < 1e-3:
        t = r1 - r0 * (r0 @ r1)
        return _unit(t)
    return q / np.linalg.norm(q)


def choose_branch(cands, d_hand, d_wrist, hand_w=None, params: dict | None = None, return_index: bool = False):
    """두 해 고르기 — 두 상태 비터비(5.8절 ③). `cands[i]` = `None` 또는 후보 방향 `[K,3]`(K = 1 또는 2).

    자리 비용 `ang(d_s, d_hand)·hand_w + 0.3·ang(d_s, d_wrist)`, 전이 비용 `ang(d_s(i), d_t(j)) / (1 + 사이에 낀 프레임 수)`(관측이 있는 프레임끼리만 이음).
    돌려주는 값: `dirs[N,3]`(고른 방향, 관측 없는 프레임은 NaN) — `return_index=True` 면 `(dirs, pick[N])`(고른 후보 번호, 관측 없으면 −1).
    `hand_w[N]` 는 손 항의 가중(없으면 `d_hand` 가 유한한 프레임 1).
    """
    p = _merge(params)
    n = len(cands)
    d_hand = np.asarray(d_hand, dtype=np.float64)
    d_wrist = np.asarray(d_wrist, dtype=np.float64)
    hw = np.isfinite(d_hand).all(axis=-1).astype(np.float64) if hand_w is None else np.asarray(hand_w, dtype=np.float64) * np.isfinite(d_hand).all(axis=-1)
    obs = [i for i, c in enumerate(cands) if c is not None and len(c)]
    dirs = np.full((n, 3), np.nan)
    pick = np.full(n, -1, dtype=np.int64)
    if not obs:
        return (dirs, pick) if return_index else dirs

    def unary(i):
        C = np.asarray(cands[i], dtype=np.float64).reshape(-1, 3)
        u = p["unary_wrist"] * (_angle(C, d_wrist[i]) if np.isfinite(d_wrist[i]).all() else 0.0)
        if hw[i] > 0:
            u = u + p["unary_hand"] * hw[i] * _angle(C, d_hand[i])
        return C, np.broadcast_to(u, (len(C),)).astype(np.float64)

    prevC, tot = unary(obs[0])
    back = []
    all_C = [prevC]
    for j in range(1, len(obs)):
        i, ip = obs[j], obs[j - 1]
        C, u = unary(i)
        trans = np.arccos(np.clip(prevC @ C.T, -1.0, 1.0)) / (1.0 + (i - ip - 1))
        cand_cost = tot[:, None] + trans                       # [Kp, K]
        arg = np.argmin(cand_cost, axis=0)
        tot = cand_cost[arg, np.arange(len(C))] + u
        back.append(arg)
        prevC = C
        all_C.append(C)
    s = int(np.argmin(tot))
    chosen = [s]
    for arg in reversed(back):
        s = int(arg[s])
        chosen.append(s)
    chosen.reverse()
    for k, i in enumerate(obs):
        dirs[i] = all_C[k][chosen[k]]
        pick[i] = chosen[k]
    return (dirs, pick) if return_index else dirs


# ---------------------------------------------------------------------------
# 순수 층: 2D 관측 + 카메라 좌표의 몸 → 칼 방향
# ---------------------------------------------------------------------------
def _fill_rows(x):
    """NaN 행을 가장 가까운 유한한 행으로 채운다(앞 → 뒤 → 모두 NaN 이면 그대로)."""
    x = np.array(x, dtype=np.float64)
    ok = np.isfinite(x).all(axis=-1)
    if ok.all() or not ok.any():
        return x
    idx = np.where(ok, np.arange(len(x)), -1)
    idx = np.maximum.accumulate(idx)
    first = int(np.flatnonzero(ok)[0])
    idx = np.where(idx < 0, first, idx)
    return x[idx]


def estimate_length(tip_px, anchor_px, depth, f, default: float, p: dict):
    """더함 2: 받아들인 끝점들의 `‖끝 − 닻‖·Z_닻/f` 의 95번째 백분위(`len_pct`, 쥔 점 → 끝, `[0.3, 2.2] m` 로 자름). 후보가 5개 미만이면 `default`.
    돌려주는 값 `(L, 끝점 수)`."""
    ok = np.isfinite(tip_px).all(axis=-1) & np.isfinite(anchor_px).all(axis=-1) & np.isfinite(depth) & (depth > 0)
    if ok.sum() < p["len_min_cands"]:
        return float(default), int(ok.sum())
    seg = np.linalg.norm(tip_px[ok] - anchor_px[ok], axis=-1) * depth[ok] / f
    return float(np.clip(np.percentile(seg, p["len_pct"]), p["len_lo"], p["len_hi"])), int(ok.sum())


def sword_core(K, fps: float, G_c, anchor_px, tip_px, dir2d, d_hand_c, hand_valid, d_wrist_c, valid=None, *, weapon: str = "auto",
               length_default: float = 0.805, params: dict | None = None) -> dict:
    """5.8절 ② 뒤쪽 ~ ④ 를 배열로. 모든 3D 값은 **그 프레임 카메라 좌표**(광선이 그 좌표에 있다).

    입력 `[N,…]`: `G_c`(오른손 쥔 점) · `anchor_px`(닻 화소 — 쥔 점의 화소, 두 손 쥠이면 두 손목 가운데) · `tip_px`(받아들인 끝점 화소, 없으면 NaN) ·
    `dir2d`(끝점이 없고 방향만 있을 때의 2D 단위 방향, 없으면 NaN) · `d_hand_c`(NaN 이면 손 근거 없음) · `hand_valid` · `d_wrist_c` · `valid`(엔진 결과가 있는 프레임).
    돌려주는 값 `dict`: `d_c[N,3]`(합친 칼 방향, 카메라 좌표) · `conf[N]` · `length` · `present` · `info`(`coverage` · `source_counts` · `issues` · …).
    `weapon`: `none` → 칼 근거를 쓰지 않는다(`d_c = d_wrist`, `conf = 0`) · `auto` → 끝점 근거가 전체 프레임의 15% 이상일 때만 `present` ·
    `straight` → 늘 `present`(곧은 무기가 있다고 알려 준 경우).
    """
    p = _merge(params)
    if weapon not in WEAPONS:
        raise ValueError(f"weapon 은 {WEAPONS} 중 하나: {weapon}")
    K = np.asarray(K, dtype=np.float64)
    f = float(K[0, 0])
    G_c = np.asarray(G_c, dtype=np.float64)
    n = len(G_c)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, dtype=bool)
    anchor_px = np.asarray(anchor_px, dtype=np.float64)
    tip_px = np.asarray(tip_px, dtype=np.float64)
    dir2d = np.asarray(dir2d, dtype=np.float64)
    d_wrist = _fill_rows(_unit(d_wrist_c))
    d_hand = _unit(np.asarray(d_hand_c, dtype=np.float64))
    hv = np.asarray(hand_valid, dtype=bool) & valid & np.isfinite(d_hand).all(axis=-1)
    d_hand = np.where(hv[:, None], d_hand, np.nan)
    info: dict = {"weapon": weapon, "issues": []}
    has_tip = valid & np.isfinite(tip_px).all(axis=-1) & np.isfinite(G_c).all(axis=-1) & np.isfinite(anchor_px).all(axis=-1)
    has_dir = valid & ~has_tip & np.isfinite(dir2d).all(axis=-1) & np.isfinite(anchor_px).all(axis=-1) & np.isfinite(G_c).all(axis=-1)
    tip_frames = int(has_tip.sum())
    present = {"none": False, "straight": True, "auto": n > 0 and tip_frames / n >= p["present_frac"]}[weapon]
    info.update({"present": bool(present), "tip_frames": tip_frames, "dir_frames": int(has_dir.sum()), "present_frac": p["present_frac"]})
    if not present:
        info.update({"length_m": float(length_default), "coverage": 0.0, "source_counts": {"tip": 0, "dir": 0, "interp": 0, "hand": 0, "wrist": n}})
        return {"d_c": d_wrist, "conf": np.zeros(n), "length": float(length_default), "present": False, "info": info}

    L, n_len = estimate_length(tip_px, anchor_px, G_c[:, 2], f, length_default, p)
    info["length_m"], info["length_n"] = L, n_len
    # ③ 후보 만들기
    cands: list = [None] * n
    wb = np.zeros(n)
    no_root = np.zeros(n, bool)
    for i in np.flatnonzero(has_tip):
        rho = cam_mod.ray(K, tip_px[i])
        if tip_discriminant(G_c[i], rho, L) < 0:
            dn, _ = lift_tip(G_c[i], rho, L)
            cands[i] = dn[None]
            wb[i] = 0.5 * p["w_tip"]
            no_root[i] = True
        else:
            cands[i] = np.stack(lift_tip(G_c[i], rho, L))
            wb[i] = p["w_tip"]
    for i in np.flatnonzero(has_dir):
        ref = d_hand[i] if hv[i] else d_wrist[i]
        cands[i] = plane_direction(K, anchor_px[i], dir2d[i], ref)[None]
        wb[i] = p["w_dir"]
    hand_w = hv.astype(np.float64)
    d_blade, pick = choose_branch(cands, d_hand, d_wrist, hand_w, p, return_index=True)
    info["no_root_frames"] = int(no_root.sum())
    ev = np.isfinite(d_blade).all(axis=-1)
    # 개정 1: 맞장구(손 축과 `agree_deg` 안)가 없는 그림 근거는 **믿음**만 누른다(`wc`). 방향을 섞는 가중(`wb`)은 그대로 — 그 프레임의 하나뿐인 근거라
    # 방향은 여전히 그것을 따르고, 못 믿는다는 표시만 한다. 닿지 않는 광선은 눌린 값의 절반. 보간 구간은 눌린 값을 물려받는다.
    cos_agree = np.cos(np.radians(p["agree_deg"]))
    agree_ev = ev & hv & (np.sum(np.where(ev[:, None], d_blade, 0.0) * np.where(hv[:, None], d_hand, 0.0), axis=-1) >= cos_agree)
    if p["corroborate"] and p.get("agree_min_s", 0.0) > 0 and agree_ev.any():
        k_min = max(2, int(round(p["agree_min_s"] * fps)))
        conflict = ev & hv & ~agree_ev                                   # 손 축이 있는데 어긋난 프레임 — 이것은 잇지 않는다
        runs = mask_to_intervals(agree_ev)
        merged = [list(runs[0])]
        for a_, b_ in runs[1:]:
            if a_ - merged[-1][1] - 1 < k_min and not conflict[merged[-1][1] + 1:a_].any():
                merged[-1][1] = b_
            else:
                merged.append([a_, b_])
        short = np.zeros(n, dtype=bool)
        for a_, b_ in merged:
            if b_ - a_ + 1 < k_min:
                short[a_:b_ + 1] = True
        info["agree_short_frames"] = int((agree_ev & short).sum())
        agree_ev = agree_ev & ~short
    wc = wb.copy()
    if p["corroborate"]:
        wc = np.where(ev & ~agree_ev, np.minimum(wb, p["uncorr_cap"] * np.where(no_root, 0.5, 1.0)), wb)
    # ④ 근거 없는 프레임: 앞뒤 근거 사이 구면 보간(간격 0.4초까지), 믿음은 거리만큼 줄인다
    gmax = max(1, int(round(p["interp_s"] * fps)))
    interp = np.zeros(n, bool)
    ev_idx = np.flatnonzero(ev)
    if len(ev_idx) >= 2:
        for a, b in zip(ev_idx[:-1], ev_idx[1:]):
            if b - a > 1 and (b - a) / fps <= p["interp_s"] + 1e-9:
                for i in range(a + 1, b):
                    t = (i - a) / (b - a)
                    d_blade[i] = slerp_dir(d_blade[a], d_blade[b], t)
                    near = min(i - a, b - i)
                    wb[i] = 0.5 * (wb[a] + wb[b]) * (1.0 - near / (gmax + 1))
                    wc[i] = 0.5 * (wc[a] + wc[b]) * (1.0 - near / (gmax + 1))
                    interp[i] = True
    use = ev | interp
    wb = np.where(use, wb, 0.0)
    wc = np.where(use, wc, 0.0)
    dh = np.where(hv[:, None], d_hand, 0.0)
    comb = np.where(use[:, None], d_blade, 0.0) * wb[:, None] + p["w_hand"] * dh + p["w_wrist"] * d_wrist
    bad = np.linalg.norm(comb, axis=-1) < 1e-9
    d = np.where(bad[:, None], d_wrist, comb / np.maximum(np.linalg.norm(comb, axis=-1, keepdims=True), 1e-12))
    d = _unit(bidir(one_euro_vec, d, fps, p["fc_min"], p["beta"]))
    if p["corroborate"]:
        # 손 근거의 덧셈은 그림 근거와 맞을 때(또는 그림 근거가 없을 때)만. 서로 어긋나면 어느 쪽도 못 믿는다.
        agree = hv & (np.sum(np.where(use[:, None], d_blade, 0.0) * np.where(hv[:, None], d_hand, 0.0), axis=-1) >= cos_agree)
        agree &= ~(ev & ~agree_ev)                                       # 짧아서 지운 맞장구 프레임에는 손 덧셈도 없다
        conf = np.clip(wc + p["w_hand"] * np.where(use, agree, hv), 0.0, 1.0)
        info["corroboration"] = {"agree": int(agree_ev.sum()), "no_hand": int((ev & ~hv).sum()), "conflict": int((ev & hv & ~agree_ev).sum()),
                                 "agree_deg": float(p["agree_deg"]), "uncorr_cap": float(p["uncorr_cap"])}
    else:
        conf = np.clip(wb + p["w_hand"] * hv, 0.0, 1.0)
    # 믿음이 낮게 이어지는 구간
    low = conf < p["low_conf"]
    for a, b in mask_to_intervals(low):
        if (b - a + 1) / fps >= p["low_conf_s"] - 1e-9:
            info["issues"].append({"code": "sword_low_conf", "range": [int(a), int(b)], "severity": 2,
                                   "detail": f"칼 믿음 < {p['low_conf']} 가 {(b - a + 1) / fps:.2f}초 이어짐"})
    src = {"tip": int(has_tip.sum()), "dir": int(has_dir.sum()), "interp": int(interp.sum())}
    src["hand"] = int((~use & hv).sum())
    src["wrist"] = int((~use & ~hv).sum())
    info.update({"coverage": float(ev.mean()), "source_counts": src, "branch_pick": pick.tolist()})
    return {"d_c": d, "conf": conf, "length": L, "present": True, "info": info}


# ---------------------------------------------------------------------------
# 그림 → 관측
# ---------------------------------------------------------------------------
def _job_masks(job):
    folder = job.path("m1", "mask")
    if not (folder / "00000.png").is_file():
        return None

    def at(i: int):
        m = read_image(folder / f"{i:05d}.png", cv2.IMREAD_GRAYSCALE)
        return None if m is None else (m > 127)

    return at


def background_median(job, max_frames: int = 48, scale: float = 0.25) -> np.ndarray:
    """고정 카메라의 배경 그림: 고른 프레임 최대 `max_frames` 장의 회색 그림의 프레임 중앙값(작게 줄여 구한 뒤 원래 크기로)."""
    from ..m0_input import iter_frames, read_clip
    clip = read_clip(job)
    n, w, h = clip["frames"], clip["width"], clip["height"]
    keep = set(np.unique(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int)).tolist())
    small = []
    for i, img in enumerate(iter_frames(job)):
        if i in keep:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small.append(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    med = np.median(np.stack(small), axis=0).astype(np.uint8)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


def blade_observations(job, anchor_px, box_h, *, static: bool, valid=None, params: dict | None = None) -> dict:
    """작업의 정본 클립에서 칼 관측을 모은다: `{tip_px[N,2], dir2d[N,2], info}`(없으면 NaN).

    프레임마다 `line_candidates` → `link_candidates`(받아들인 후보 = 끝점 관측). 고정 카메라(`static`)면 배경 중앙값 그림으로 '배경과 다른가'를 검사하고,
    받아들인 후보가 없는 프레임은 `blur_axis` 로 방향만 얻는다. 사람 마스크(`m1/mask`)가 없으면 그림 근거를 쓰지 않는다(`info.skipped = "no_mask"`).
    """
    from ..m0_input import iter_frames, read_clip
    p = _merge(params)
    clip = read_clip(job)
    n, W = int(clip["frames"]), int(clip["width"])
    tip = np.full((n, 2), np.nan)
    d2 = np.full((n, 2), np.nan)
    info = {"vision": True, "bg_used": bool(static)}
    mask_at = _job_masks(job)
    if mask_at is None:
        info.update({"vision": False, "skipped": "no_mask"})
        return {"tip_px": tip, "dir2d": d2, "info": info}
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, dtype=bool)
    bg = background_median(job) if static else None
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    per_frame, blur = [], [None] * n
    for i, img in enumerate(iter_frames(job)):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = mask_at(i)
        a = np.asarray(anchor_px[i], dtype=np.float64)
        if not valid[i] or not np.isfinite(a).all() or not box_h[i] > 0:
            per_frame.append([])
            continue
        per_frame.append(line_candidates(gray, mask, a, float(box_h[i]), bg, p, lsd))
        if bg is not None:
            blur[i] = blur_axis(cv2.absdiff(gray, bg), mask, a, float(box_h[i]), p)
    linked = link_candidates(per_frame, W, p)
    for c in linked:
        i = c["i"]
        tip[i] = c["tip_px"]
    for i in range(n):
        if not np.isfinite(tip[i]).all() and blur[i] is not None:
            d2[i] = blur[i]
    info.update({"frames_with_candidates": int(sum(bool(c) for c in per_frame)), "linked": len(linked), "blur_frames": int(np.isfinite(d2).all(axis=-1).sum())})
    return {"tip_px": tip, "dir2d": d2, "info": info}


# ---------------------------------------------------------------------------
# 작업 층
# ---------------------------------------------------------------------------
def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def hand_axis_c(kp3d_c, aux_names=None) -> np.ndarray:
    """엔진 손의 쥠 축(카메라 좌표): `normalize(index_mcp_R − pinky_mcp_R)` `[N,3]`(새끼 쪽 → 검지 쪽). 두 점이 겹치면(길이 < 1e-9) NaN."""
    names = list(aux_names) if aux_names is not None else AUX_DEFAULT
    kp = np.asarray(kp3d_c, dtype=np.float64)
    v = kp[:, names.index("index_mcp_R")] - kp[:, names.index("pinky_mcp_R")]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-12), np.nan)


def sword_directions(job, draft, cam, rot_w=None, root_w=None, *, Tg=None, weapon: str | None = None, box_h=None, params: dict | None = None,
                     info: dict | None = None, obs: dict | None = None, fps: float | None = None):
    """5.8절 ① ~ ④ — 칼 방향을 구해 `(dir_w[N,3], conf[N], length)` 로 돌려준다(세계 좌표 · 단위 · 믿음 0..1 · 쥔 점 → 끝 m).

    - `draft`: 2.4절 꼴(`kp3d_c` · `hand_valid[N,2]` · `valid` · `fps`, `rot_w` · `root_w` 를 안 주면 `rot_c` · `root_c` 도) — 딕셔너리 또는 속성을 가진 객체.
      **엔진 손 축(`kp3d_c`)은 (가)단계의 좌우 · 앞뒤 뒤집힘이 이미 고쳐진 값이어야 한다**(호출하는 쪽 몫 — `swap.fix_aux_points`).
    - `cam`: `{"T_wc": [N,4,4], "K": [3,3], "static": bool}`(카메라 → 세계 · 내부 행렬 · 고정 카메라인가).
    - `rot_w`, `root_w`: 지금의 (평활 · IK 를 거친) 몸. 안 주면 `draft` 의 `rot_c` · `root_c` 를 `T_wc` 로 세계로 올린 값.
    - `weapon`: `auto｜none｜straight`(안 주면 `job.options["weapon"]`). `box_h[N]`: 사람 상자 높이(px, 없으면 마스크에서 잼).
    - `info`(딕셔너리)를 주면 `present` · `length_m` · `coverage` · `source_counts` · `issues`(`refined.json` 의 `sword` · `issues` 칸) 와 닻을 정하려고 미리 어림한
      두 손 쥠 구간 `grip_pre` 를 채운다. **`refined.json` 의 `grip` 은 `hands.two_hand(…, info=)` 의 `intervals` 를 쓴다**(칼을 얹은 뒤의 몸으로 다시 잰 최종 값).
    - `obs`: 그림 관측(`{tip_px, dir2d}`)을 이미 갖고 있으면(시험) 그림을 다시 읽지 않는다. `fps`: 안 주면 `draft.fps`, 그것도 없으면 `clip.json` 의 값.
    """
    Tg = Tg or sk.load_target()
    T_wc = np.asarray(_get(cam, "T_wc"), dtype=np.float64)
    K = np.asarray(_get(cam, "K"), dtype=np.float64)
    static = bool(_get(cam, "static", False))
    L_fix = _get(draft, "sword_length_m", None)                 # R1.9: 에이전트가 정한 칼 길이(쥔 점 → 끝, m) — 주면 그림에서 어림하지 않는다
    if L_fix is not None and float(L_fix) > 0:
        params = dict(params or {}, len_lo=float(L_fix), len_hi=float(L_fix), len_min_cands=10 ** 9)
    n = len(T_wc)
    if fps is None:
        fps = _get(draft, "fps")
    if fps is None:
        from ..m0_input import read_clip
        c = read_clip(job)
        fps = c["fps"]["num"] / c["fps"]["den"]
    fps = float(fps)
    valid = np.asarray(_get(draft, "valid", np.ones(n, bool)), dtype=bool)
    hand_valid = np.asarray(_get(draft, "hand_valid", np.ones((n, 2), bool)), dtype=bool)
    if weapon is None:
        weapon = (job.options or {}).get("weapon", "auto") if job is not None else "auto"
    T_cw = cam_mod.invert_T(T_wc)
    if rot_w is None:
        Rc = R.mat_from_quat(np.asarray(_get(draft, "rot_c"), dtype=np.float64))
        rot_w = R.quat_from_mat(np.einsum("nij,nbjk->nbik", T_wc[:, :3, :3], Rc))
        root_w = cam_mod.apply_T(T_wc, np.asarray(_get(draft, "root_c"), dtype=np.float64))
    rot_w = np.asarray(rot_w, dtype=np.float64)
    heads = sk.fk_heads(Tg, rot_w, root_w)
    G_w = H.grip_point(Tg, rot_w, heads, "R")
    G_c = cam_mod.apply_T(T_cw, G_w)
    d_wrist_c = np.einsum("nij,nj->ni", T_cw[:, :3, :3], H.wrist_dir(Tg, rot_w))
    d_hand_c = hand_axis_c(_get(draft, "kp3d_c"), _get(draft, "aux_names"))
    hv = hand_valid[:, 1] if hand_valid.ndim == 2 else hand_valid
    # 닻: 쥔 점의 화소, 두 손 쥠 구간은 두 손목 화소의 가운데
    weight, ivals, _ = H.two_hand_weight(Tg, rot_w, heads, hand_valid, fps)
    anchor = cam_mod.project(K, G_c)
    wr = cam_mod.project(K, cam_mod.apply_T(T_cw[:, None], heads[:, [Tg.i("LeftHand"), Tg.i("RightHand")]]))
    two = weight > 0.5
    anchor = np.where(two[:, None], wr.mean(axis=1), anchor)
    if box_h is None:
        box_h = np.full(n, np.nan)
        masks = _job_masks(job) if job is not None else None
        if masks is not None:
            for i in range(n):
                m = masks(i)
                box_h[i] = _box_h(m)
        else:
            uv = cam_mod.project(K, cam_mod.apply_T(T_cw[:, None], heads))
            box_h = (np.nanmax(uv[..., 1], axis=1) - np.nanmin(uv[..., 1], axis=1)) * 1.1
    box_h = np.asarray(box_h, dtype=np.float64)
    if obs is None:
        if weapon == "none" or job is None:
            obs = {"tip_px": np.full((n, 2), np.nan), "dir2d": np.full((n, 2), np.nan), "info": {"vision": False}}
        else:
            obs = blade_observations(job, anchor, box_h, static=static, valid=valid, params=params)
    res = sword_core(K, fps, G_c, anchor, obs["tip_px"], obs["dir2d"], d_hand_c, hv, d_wrist_c, valid, weapon=weapon,
                     length_default=float(L_fix) if (L_fix is not None and float(L_fix) > 0) else float(Tg.grip.get("sword_length", 0.805)), params=params)
    dir_w = np.einsum("nij,nj->ni", T_wc[:, :3, :3], res["d_c"])
    out = dict(res["info"])
    out.update({"vision": obs.get("info", {}), "grip_pre": [{"start": a, "end": b} for a, b in ivals]})
    if info is not None:
        info.update(out)
    return dir_w, res["conf"], float(res["length"])


def _box_h(mask) -> float:
    if mask is None:
        return float("nan")
    rows = np.flatnonzero(np.asarray(mask, dtype=bool).any(axis=1))
    return float(rows[-1] - rows[0] + 1) if rows.size else float("nan")


# ---------------------------------------------------------------------------
# AI 다듬기 고침(R1.9): 화면에서 본 칼 방향 → 세계 방향
# ---------------------------------------------------------------------------
def dir_from_screen(K, T_wc_f, grip_w, through_px, toward_camera=None, tilt="keep", dir_now_w=None) -> np.ndarray:
    """[M4 가 부른다 — `sword.through_px`] 칼끝이 안 보여 **화면에서 본 방향만** 읽힐 때의 세계 칼 방향(단위 벡터 `[3]`, 쥔 점 → 칼끝).

    받는 값: `K[3,3]` · `T_wc_f[4,4]`(그 프레임 카메라 → 세계) · `grip_w[3]`(쥔 점, **손을 옮겼으면 옮긴 뒤의 자리**) · `through_px[2]` = 칼날 위의 아무 점의 화소
    (쥔 점에서 칼끝 쪽으로 — 쥔 점의 화소와 너무 가까우면(8 px 안) `ValueError`).
    칼은 카메라 중심 · 쥔 점 · `through_px` 의 광선이 만드는 평면 안에 있다. 그 안에서의 기울기(화면 밖으로 얼마나 나오나)는 그림 한 장으로 못 정하므로:
      - `tilt` = `"keep"`: 지금 방향 `dir_now_w` 의 기울기 크기를 그대로 쓴다(`dir_now_w` 가 없으면 0°).
        숫자(도, 0 ~ 85): 쥔 점의 광선에 수직인 면에서 그만큼 기운다.
      - `toward_camera` = `+1`(칼끝이 쥔 점보다 카메라에 가깝다)｜`-1`(멀다)｜`0`(화면과 나란 — 기울기 0)｜`None`(`"keep"` 일 때 지금 방향의 앞뒤를 그대로, 숫자면 `+1` 로 본다).
    식: `ρ_g` = 쥔 점 광선(카메라 좌표 단위 벡터), `e` = `through_px` 광선에서 `ρ_g` 성분을 뺀 단위 벡터, `τ` = 기울기 →
        `d_c = cos τ · e − s · sin τ · ρ_g` (`s` = `toward_camera`), 세계 방향 = `R_wc · d_c`."""
    K = np.asarray(K, dtype=np.float64)
    T_wc = np.asarray(T_wc_f, dtype=np.float64)
    R_wc = T_wc[:3, :3]
    g_c = R_wc.T @ (np.asarray(grip_w, dtype=np.float64) - T_wc[:3, 3])
    if g_c[2] <= 1e-6:
        raise ValueError("쥔 점이 카메라 뒤에 있다")
    g_px = cam_mod.project(K, g_c)
    t_px = np.asarray(through_px, dtype=np.float64)
    if np.linalg.norm(t_px - g_px) < 8.0:
        raise ValueError(f"through_px 가 쥔 점의 화소({g_px[0]:.0f}, {g_px[1]:.0f})와 8 px 안이다 — 칼날 위의 더 먼 점을 준다")
    rho_g = g_c / np.linalg.norm(g_c)
    rho_t = cam_mod.ray(K, t_px)
    e = rho_t - rho_g * float(rho_t @ rho_g)
    e = e / max(np.linalg.norm(e), 1e-12)
    now_tau, now_s = 0.0, 1.0
    if dir_now_w is not None:
        d_now = R_wc.T @ np.asarray(dir_now_w, dtype=np.float64)
        d_now = d_now / max(np.linalg.norm(d_now), 1e-12)
        toward = -float(d_now @ rho_g)                       # 양수 = 칼끝이 카메라 쪽
        now_tau, now_s = float(np.arcsin(np.clip(abs(toward), 0.0, 1.0))), (1.0 if toward >= 0 else -1.0)
    if isinstance(tilt, str):
        if tilt != "keep":
            raise ValueError(f'tilt 는 "keep" 또는 도(숫자): {tilt}')
        tau = now_tau
        s_ = now_s if toward_camera is None else float(np.sign(toward_camera))
    else:
        tau = np.radians(float(np.clip(abs(float(tilt)), 0.0, 85.0)))
        s_ = 1.0 if toward_camera is None else float(np.sign(toward_camera))
    if toward_camera is not None and float(toward_camera) == 0.0:
        tau, s_ = 0.0, 0.0
    tau = min(tau, np.radians(85.0))
    d_c = np.cos(tau) * e - s_ * np.sin(tau) * rho_g
    d_w = R_wc @ d_c
    return d_w / max(np.linalg.norm(d_w), 1e-12)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""시간 풀이 (다) 카메라 (T16). 엔진 기술 설계 5.3절.

카메라가 움직이는 영상에서 **회전만** 구한다(이동은 5.6절이 푼다). OpenCV · numpy 만 쓴다(COLMAP · 깊이 모델 없음).
출력 `R_0i` 는 '프레임 `i` 카메라 좌표 → 0번 프레임 카메라 좌표' 회전이다(`X_0 = R_0i · X_i`). 세계로는
`R_wc(i) = R_wc(0) · R_0i` 로 올린다(D1 의 `solve` 가 `T_wc` 를 만든다).

흐름(5.3절)
  ① `background_tracks`   배경 특징 추적: 사람 마스크(상자 높이의 8% 부풀림) · 화면 가장자리 4% · 화면에 붙은 그림(자막 · HUD · 워터마크)을
                          뺀 곳에서 `goodFeaturesToTrack` → 앞 · 뒤 `calcOpticalFlowPyrLK` → 되돌아온 오차 0.85 px 미만만.
  ② 고정 판정            쌍마다 구한 회전을 누적해, **쌍마다 회전 각의 중앙값 < 0.01°** 이고 **누적 회전 최댓값 `max_i ang(R_0i, I)` < 0.05° + 0.004° × √(쌍 수)** 이고
                          쌍마다 남은 특징 ≥ 40 이면 `static`(모든 `R_0i = I`).
  ③ `estimate_rotation`  회전만 있는 모델 `b_i ≈ R_rel · b_{i−1}`(`b = normalize(K⁻¹[u,v,1])`)을 RANSAC(표본 2쌍 → Kabsch, 200회,
                          인라이어 각 오차 < atan(1.5/f)) → 인라이어 전부로 다시 푼다. 인라이어 비율 ≥ 0.6 이면 받아들인다(`rotation`).
  ④ 실패하면             `estimate_essential`(RANSAC 1.0 px, `recoverPose`의 `R`; 인라이어 ≥ 30 · 비율 ≥ 0.5 → `essential`) →
                          그래도 실패한 쌍은 앞뒤 쌍의 회전을 구면 보간 → 실패 쌍이 전체의 30% 를 넘으면 `assumed_static`(`R_0i = I`)
                          + `issues: camera_unreliable`(심각도 3).
  컷: 컷 프레임에서 누적을 끊는다(그 쌍의 상대 회전 = 단위 행렬 — 새 장면의 첫 프레임이 앞 장면의 마지막 `R` 을 이어받고, 그 뒤 새 장면 안의
      움직임이 다시 쌓인다).

순수 함수 층: `solve_from_pairs`(2D 짝만 받는다 — 합성 시험이 이쪽으로 바로 넣는다) · `solve_from_frames`(그림 목록) · `solve_camera(job)`.
모든 문턱은 `DEFAULTS` 에 모아 두었고 `params` 로 덮어쓴다(로그에 적힌다).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from ..core import camera as cam
from ..core import rot as R
from ..io import read_image

DEFAULTS = {
    # ① 배경 특징 추적(의 값)
    "max_features": 600, "quality": 0.008, "min_distance": 12, "lk_win": 21, "lk_levels": 3, "fb_err_px": 0.85,
    "person_dilate": 0.08,       # 사람 마스크를 상자 높이의 8% 만큼 부풀려 뺀다
    "edge_frac": 0.04,           # 화면 가장자리 4% 를 뺀다
    "overlay_move_px": 1.0,      # 화면에 붙은 그림 찾기: 배경 중앙 이동이 이 값을 넘는 쌍에서
    "overlay_still_px": 0.2,     #   이동이 이 값 미만인 특징점의 자리를 모은다
    "overlay_radius_px": 12,     #   모은 자리를 가림에 더할 때의 반지름(= 특징 최소 간격. 8 은 글자 둘레의 LK 창에 걸려 되살아난다 — 시험)
    # ② 고정 판정: 쌍마다 회전 각의 중앙값 < static_pair_median_deg 이고 누적 최댓값 < static_deg + static_sqrt_deg × √(쌍 수)
    "static_deg": 0.05, "static_sqrt_deg": 0.004, "static_pair_median_deg": 0.01, "min_tracks": 40,
    # ③ 회전 모델 RANSAC
    "rot_iters": 200, "rot_thr_px": 1.5, "rot_accept": 0.6, "rot_seed": 0, "rot_refit": 2,
    # ④ 대체 길
    "ess_thr_px": 1.0, "ess_min_inliers": 30, "ess_min_ratio": 0.5,
    "fail_max": 0.30, "interp_max_run": 3,
}

MODES = ("static", "rotation", "essential", "assumed_static")


def _merge(params: dict | None) -> dict:
    p = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"알 수 없는 카메라 풀이 값: {sorted(unknown)}")
        p.update(params)
    return p


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# ---------------------------------------------------------------------------
# ① 배경 특징 추적
# ---------------------------------------------------------------------------
def person_box_height(mask) -> float:
    """사람 마스크(불 · 0/255)의 상자 높이(px). 비었으면 0."""
    if mask is None:
        return 0.0
    rows = np.flatnonzero(np.asarray(mask).astype(bool).any(axis=1))
    return float(rows[-1] - rows[0] + 1) if rows.size else 0.0


def allowed_region(shape, mask_a=None, ignore=None, dilate_frac: float = 0.08, edge_frac: float = 0.04,
                   box_h: float | None = None) -> np.ndarray:
    """특징을 뽑아도 되는 곳 `uint8[H,W]`(255 = 허용). 가장자리 `edge_frac` · 사람 마스크를 `dilate_frac × 상자 높이` 만큼 부풀린 곳 ·
    `ignore`(화면에 붙은 그림) 를 뺀다. `box_h` 를 안 주면 마스크에서 잰다."""
    h, w = shape[:2]
    allow = np.full((h, w), 255, np.uint8)
    ey, ex = int(round(edge_frac * h)), int(round(edge_frac * w))
    if ey > 0:
        allow[:ey] = 0
        allow[h - ey:] = 0
    if ex > 0:
        allow[:, :ex] = 0
        allow[:, w - ex:] = 0
    if mask_a is not None:
        m = np.asarray(mask_a).astype(bool)
        if m.any():
            bh = person_box_height(m) if box_h is None else float(box_h)
            r = max(1.0, dilate_frac * bh)
            # 거리 변환으로 부풀린다(큰 반지름의 타원 커널 팽창보다 훨씬 싸다)
            dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
            allow[dist <= r] = 0
    if ignore is not None:
        allow[np.asarray(ignore).astype(bool)] = 0
    return allow


def background_tracks(img_a, img_b, mask_a=None, ignore=None, params: dict | None = None):
    """이웃한 두 그림 사이의 배경 특징 짝 `(pa, pb)` — 각 `float32[M,2]` 화소(`a` → `b`).

    `mask_a`: 프레임 `a` 의 사람 마스크(불 · 0/255 · 없으면 `None`). `ignore`: 화면에 붙은 그림이 있는 곳(불). 값은 `DEFAULTS`.
    """
    p = _merge(params)
    ga, gb = _gray(img_a), _gray(img_b)
    allow = allowed_region(ga.shape, mask_a, ignore, p["person_dilate"], p["edge_frac"])
    pts = cv2.goodFeaturesToTrack(ga, int(p["max_features"]), float(p["quality"]), float(p["min_distance"]), mask=allow)
    empty = np.zeros((0, 2), np.float32)
    if pts is None or len(pts) == 0:
        return empty, empty.copy()
    win = (int(p["lk_win"]), int(p["lk_win"]))
    nxt, ok1, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=win, maxLevel=int(p["lk_levels"]))
    if nxt is None:
        return empty, empty.copy()
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, nxt, None, winSize=win, maxLevel=int(p["lk_levels"]))
    if back is None:
        return empty, empty.copy()
    good = (ok1[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(pts - back, axis=-1)[:, 0] < float(p["fb_err_px"]))
    return reject_edge_motion(pts[good, 0], nxt[good, 0], ga.shape)


def reject_edge_motion(pa, pb, shape):
    """Do not turn an animated caption into a camera pan.

    A dense band of letters can outvote the room and make the overlay pass
    erase the stationary background. Require independent, spread-out static
    tracks outside the moving band. Keep real pans and sparse shots intact.
    """
    shift = np.linalg.norm(pb - pa, axis=1)
    moving, still = shift > 1.0, shift < 0.35
    if moving.sum() >= 20 and still.sum() >= max(24, len(pa) * 0.2):
        for axis, extent in enumerate(shape[:2][::-1]):
            lo, hi = np.percentile(pa[moving, axis], [5, 95]) / extent
            if lo < 0.72 and hi > 0.28:
                continue
            outside = pa[:, axis] < extent * 0.70 if lo >= 0.72 else pa[:, axis] > extent * 0.30
            anchors = pa[still & outside]
            if (len(anchors) >= max(24, outside.sum() * 0.8)
                    and np.ptp(anchors[:, axis]) >= extent * 0.25):
                return pa[outside], pb[outside]
    return pa, pb


def find_screen_overlay(pairs: Sequence, shape, params: dict | None = None) -> np.ndarray | None:
    """첫 훑기의 짝들에서 '화면에 붙은 그림'(자막 · HUD · 워터마크)이 있는 곳 `bool[H,W]` — 없으면 `None`.

    배경 중앙 이동이 `overlay_move_px`(1 px)를 넘는 쌍에서, 이동이 `overlay_still_px`(0.2 px) 미만인 특징점의 자리를 모아 반지름
    `overlay_radius_px` 로 칠한다(카메라가 움직이는데 안 움직이는 점 = 화면에 붙은 점).
    """
    p = _merge(params)
    h, w = shape[:2]
    layer = np.zeros((h, w), np.uint8)
    any_pt = False
    for pr in pairs:
        if pr is None:
            continue
        pa, pb = pr
        if len(pa) < 20:
            continue
        mv = np.linalg.norm(np.asarray(pb, np.float64) - np.asarray(pa, np.float64), axis=-1)
        if np.median(mv) <= p["overlay_move_px"]:
            continue
        for x, y in np.asarray(pa)[mv < p["overlay_still_px"]]:
            cv2.circle(layer, (int(round(x)), int(round(y))), int(p["overlay_radius_px"]), 255, -1)
            any_pt = True
    return (layer > 0) if any_pt else None


# ---------------------------------------------------------------------------
# ③ 회전만 있는 모델
# ---------------------------------------------------------------------------
def bearings(K, uv) -> np.ndarray:
    """화소 `[M,2]` → 단위 방향 `b = normalize(K⁻¹ [u, v, 1])` `[M,3]`."""
    K = np.asarray(K, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    b = np.stack([x, y, np.ones_like(x)], axis=-1)
    return b / np.linalg.norm(b, axis=-1, keepdims=True)


def kabsch(P, Q, w=None) -> np.ndarray:
    """`R · P ≈ Q`(열벡터 · 행마다 한 점)를 만족하는 회전 `R`(행렬식 +1). `P`, `Q` 는 `[..., M, 3]`(앞 차원은 묶음)."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if w is not None:
        H = np.einsum("...mi,...m,...mj->...ij", P, np.asarray(w, dtype=np.float64), Q)
    else:
        H = np.einsum("...mi,...mj->...ij", P, Q)
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, -1, -2)
    d = np.sign(np.linalg.det(V @ np.swapaxes(U, -1, -2)))
    d = np.where(d == 0, 1.0, d)
    D = np.zeros(H.shape)
    D[..., 0, 0] = 1.0
    D[..., 1, 1] = 1.0
    D[..., 2, 2] = d
    return V @ D @ np.swapaxes(U, -1, -2)


def estimate_rotation(pa, pb, K, *, iters: int = 200, thr_px: float = 1.5, refit: int = 2, seed: int = 0,
                      return_mask: bool = False):
    """회전만 있는 모델 `b_b ≈ R · b_a` 를 RANSAC 으로 푼다. 돌려주는 값: `(R, inlier_ratio)`(`return_mask=True` 면 `(R, ratio, inlier_mask)`).

    `R` 은 '프레임 a 카메라 좌표 → 프레임 b 카메라 좌표'(`R_rel`). 표본 2쌍 → Kabsch, `iters` 회(씨앗 고정이라 같은 입력이면 같은 결과),
    각 오차 `< atan(thr_px / f)` 가 인라이어, 가장 많은 쪽(같으면 잔차 합이 작은 쪽)을 골라 인라이어 전부로 다시 푼다(`refit` 번 되풀이).
    점이 2개 미만이면 `(I, 0.0)`.
    """
    pa = np.asarray(pa, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(pb, dtype=np.float64).reshape(-1, 2)
    M = len(pa)
    eye = np.eye(3)
    if M < 2:
        out = (eye, 0.0)
        return (*out, np.zeros(M, bool)) if return_mask else out
    f = float(np.asarray(K)[0, 0])
    thr = 2.0 * np.sin(0.5 * np.arctan(thr_px / f))       # 단위 벡터 사이 현의 길이(각이 작아 각 ≈ 현)
    P, Q = bearings(K, pa), bearings(K, pb)
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, M, size=iters)
    i2 = (i1 + 1 + rng.integers(0, M - 1, size=iters)) % M     # i1 과 다른 점
    # 표본 두 점이 거의 같은 방향이면 회전이 정해지지 않는다 → 건너뛴다
    cross = np.linalg.norm(np.cross(P[i1], P[i2]), axis=-1)
    keep = cross > 1e-6
    if not keep.any():
        keep[:] = True
    i1, i2 = i1[keep], i2[keep]
    Rs = kabsch(np.stack([P[i1], P[i2]], axis=-2), np.stack([Q[i1], Q[i2]], axis=-2))          # [k,3,3]
    pred = np.einsum("kij,mj->kmi", Rs, P)
    err = np.linalg.norm(pred - Q[None], axis=-1)                                               # [k,M]
    inl = err < thr
    count = inl.sum(axis=1)
    resid = np.where(inl, err, 0.0).sum(axis=1)
    best = int(np.lexsort((resid, -count))[0])
    Rb = Rs[best]
    mask = inl[best]
    for _ in range(max(1, refit)):
        if mask.sum() < 2:
            break
        Rb = kabsch(P[mask], Q[mask])
        mask = np.linalg.norm(P @ Rb.T - Q, axis=-1) < thr
    ratio = float(mask.sum() / M)
    return (Rb, ratio, mask) if return_mask else (Rb, ratio)


def estimate_essential(pa, pb, K, *, thr_px: float = 1.0):
    """대체 길: `findEssentialMat`(RANSAC) + `recoverPose` 의 `R`. 돌려주는 값 `(R, n, inlier_ratio)` — `R` 은 `estimate_rotation` 과 같은 뜻
    (a → b), `n` = 이동 방향 단위 벡터(스케일은 모른다 — 버린다). 못 풀면 `(I, 0, 0.0)`."""
    pa = np.asarray(pa, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(pb, dtype=np.float64).reshape(-1, 2)
    eye, zero = np.eye(3), np.zeros(3)
    if len(pa) < 8:
        return eye, zero, 0.0
    Km = np.asarray(K, dtype=np.float64)
    E, mask = cv2.findEssentialMat(pa, pb, Km, method=cv2.RANSAC, prob=0.999, threshold=float(thr_px))
    if E is None or E.shape[0] < 3 or mask is None:
        return eye, zero, 0.0
    E = E[:3]
    n_in, Rr, t, _ = cv2.recoverPose(E, pa, pb, Km, mask=mask.copy())
    if not n_in:
        return eye, zero, 0.0
    t = np.asarray(t, dtype=np.float64).reshape(3)
    return np.asarray(Rr, dtype=np.float64), t / max(np.linalg.norm(t), 1e-12), float(n_in) / len(pa)


# ---------------------------------------------------------------------------
# 쌍 → 누적 회전
# ---------------------------------------------------------------------------
def _fill_failed(rel: list, failed: np.ndarray, cut_pair: np.ndarray) -> tuple[list, list]:
    """실패한 쌍의 상대 회전을 앞뒤 정상 쌍의 회전을 구면 보간해 채운다. 돌려주는 값: `(채운 목록, 실패 구간 [(a, b)])`.

    컷 쌍은 경계다(건너 보간하지 않는다). 한쪽만 있으면 그쪽 값을 그대로, 양쪽 다 없으면 단위 회전.
    """
    n = len(rel)
    out = list(rel)
    runs = []
    k = 0
    while k < n:
        if not failed[k]:
            k += 1
            continue
        a = k
        while k + 1 < n and failed[k + 1]:
            k += 1
        runs.append((a, k))
        k += 1
    for a, b in runs:
        p = a - 1 if a > 0 and not failed[a - 1] and not cut_pair[a - 1] else None
        q = b + 1 if b + 1 < n and not failed[b + 1] and not cut_pair[b + 1] else None
        for j in range(a, b + 1):
            if p is not None and q is not None:
                t = (j - p) / (q - p)
                out[j] = R.mat_from_quat(R.slerp(R.quat_from_mat(rel[p]), R.quat_from_mat(rel[q]), t))
            elif p is not None:
                out[j] = rel[p].copy()
            elif q is not None:
                out[j] = rel[q].copy()
            else:
                out[j] = np.eye(3)
    return out, runs


def accumulate(rel) -> np.ndarray:
    """쌍마다의 상대 회전(`R_rel[i]`: 프레임 i 카메라 → 프레임 i+1 카메라)에서 `R_0i`(프레임 i 카메라 → 0번 카메라) `[N,3,3]`. `R_0i = R_0,i−1 · R_relᵀ`."""
    n = len(rel) + 1
    out = np.empty((n, 3, 3))
    out[0] = np.eye(3)
    for i in range(1, n):
        out[i] = out[i - 1] @ np.asarray(rel[i - 1]).T
    return out


def solve_from_pairs(pairs: Sequence, K, fps: float, cuts: Iterable[int] = (), params: dict | None = None):
    """배경 짝 목록(`pairs[i] = (pa, pb)` — 프레임 `i` → `i+1`, 없으면 `None`)에서 `(R_0i[N,3,3], mode, log)` 를 낸다.

    `cuts` = 새 장면의 첫 프레임 번호들(그 앞 쌍은 건너뛰고 단위 회전). `mode` 는 `static｜rotation｜essential｜assumed_static`
    (`essential` = 한 쌍이라도 대체 길을 탔을 때). `log` 는 JSON 으로 쓸 수 있는 값만 담는다: `camera`(`{static, mode, fail_ratio}` — `refined.json`
    의 `camera` 칸에 그대로 합친다) · `issues` · 쌍별 `pairs`(트랙 수 · 인라이어 · 쓴 길) · `max_cum_deg` · `rot_deg` · `params`.
    """
    p = _merge(params)
    npairs = len(pairs)
    n = npairs + 1
    cut_set = {int(c) for c in cuts if 0 < int(c) < n}
    cut_pair = np.zeros(npairs, bool)
    for c in cut_set:
        cut_pair[c - 1] = True
    rel: list = [np.eye(3) for _ in range(npairs)]
    source = ["none"] * npairs                  # rotation | essential | failed | cut
    n_tracks = np.zeros(npairs, np.int64)
    n_inl = np.zeros(npairs, np.int64)
    ratios = np.zeros(npairs)
    failed = np.zeros(npairs, bool)
    for i, pr in enumerate(pairs):
        if cut_pair[i]:
            source[i] = "cut"
            continue
        if pr is None or len(pr[0]) < p["min_tracks"]:
            n_tracks[i] = 0 if pr is None else len(pr[0])
            source[i], failed[i] = "failed", True
            continue
        pa, pb = pr
        n_tracks[i] = len(pa)
        Rr, ratio = estimate_rotation(pa, pb, K, iters=p["rot_iters"], thr_px=p["rot_thr_px"], refit=p["rot_refit"], seed=p["rot_seed"] + i)
        if ratio >= p["rot_accept"]:
            rel[i], source[i], ratios[i] = Rr, "rotation", ratio
            n_inl[i] = int(round(ratio * len(pa)))
            continue
        Re, _, ratio_e = estimate_essential(pa, pb, K, thr_px=p["ess_thr_px"])
        n_e = int(round(ratio_e * len(pa)))
        if n_e >= p["ess_min_inliers"] and ratio_e >= p["ess_min_ratio"]:
            rel[i], source[i], ratios[i], n_inl[i] = Re, "essential", ratio_e, n_e
        else:
            source[i], failed[i], ratios[i] = "failed", True, max(ratio, ratio_e)
    judged = int((~cut_pair).sum())
    fail_ratio = float(failed.sum() / judged) if judged else 0.0
    issues: list = []
    log = {"n_frames": n, "n_pairs": npairs, "cuts": sorted(cut_set),
           "pairs": {"n_tracks": n_tracks.tolist(), "n_inliers": n_inl.tolist(), "ratio": [round(float(x), 4) for x in ratios], "source": source},
           "fail_pairs": [int(i) for i in np.flatnonzero(failed)], "fail_ratio": fail_ratio, "pair_median_deg": None, "static_limit_deg": None,
           "params": dict(p)}
    I3 = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()

    def finish(R0i, mode, static, extra=None):
        log["mode"] = mode
        log["camera"] = {"static": bool(static), "mode": mode, "fail_ratio": fail_ratio}
        log["issues"] = issues
        if extra:
            log.update(extra)
        return R0i, mode, log

    if n < 2:
        log["max_cum_deg"], log["rot_deg"] = 0.0, []
        return finish(I3, "static", True)
    if fail_ratio > p["fail_max"]:                                  # ④ 3
        issues.append({"code": "camera_unreliable", "range": [0, n - 1], "severity": 3,
                       "detail": f"카메라 회전을 못 구한 쌍이 {fail_ratio:.0%}(> {p['fail_max']:.0%}) — 카메라 움직임을 빼지 못함"})
        cum = accumulate([np.eye(3) if f else r for r, f in zip(rel, failed)])
        log["max_cum_deg"] = float(np.degrees(R.ang(cum, np.eye(3)).max()))
        log["rot_deg"] = []
        return finish(I3, "assumed_static", False)
    cum_raw = accumulate([np.eye(3) if f else r for r, f in zip(rel, failed)])   # ② 고정 판정은 실패 쌍을 보간하지 않은 값으로
    max_deg = float(np.degrees(R.ang(cum_raw, np.eye(3)).max()))
    log["max_cum_deg"] = max_deg
    enough = bool(np.all(n_tracks[~cut_pair] >= p["min_tracks"])) if judged else True
    rot_deg = np.degrees(R.ang(np.stack(rel), np.eye(3))) if npairs else np.zeros(0)
    log["rot_deg"] = [round(float(x), 5) for x in rot_deg]
    # 컷 쌍은 단위 회전을 넣은 자리일 뿐이라 중앙값 · 걸음 수에서 뺀다
    pair_med = float(np.median(rot_deg[~cut_pair])) if judged else 0.0
    limit = p["static_deg"] + p["static_sqrt_deg"] * float(np.sqrt(judged))
    log["pair_median_deg"], log["static_limit_deg"] = pair_med, limit
    if pair_med < p["static_pair_median_deg"] and max_deg < limit and enough and not failed.any():
        return finish(I3, "static", True)
    filled, runs = _fill_failed(rel, failed, cut_pair)
    for a, b in runs:
        if b - a + 1 > p["interp_max_run"]:
            issues.append({"code": "camera_unreliable", "range": [int(a), int(b + 1)], "severity": 2,
                           "detail": f"카메라 회전을 못 구한 쌍이 {b - a + 1}개 연속(> {p['interp_max_run']}) — 앞뒤 값으로 채움"})
    log["filled_runs"] = [[int(a), int(b)] for a, b in runs]
    mode = "essential" if "essential" in source else "rotation"
    return finish(accumulate(filled), mode, False)


# ---------------------------------------------------------------------------
# 그림 → 쌍 → 회전
# ---------------------------------------------------------------------------
def track_pairs(frames: Iterable, mask_fn: Callable[[int], np.ndarray | None] | None = None, ignore=None,
                cuts: Iterable[int] = (), params: dict | None = None) -> list:
    """프레임 열에서 이웃한 쌍마다 `background_tracks` 를 돌려 `[(pa, pb) | None, …]` 를 낸다. 컷 앞 쌍은 `None`."""
    cut_set = {int(c) for c in cuts}
    out: list = []
    prev = None
    for i, img in enumerate(frames):
        g = _gray(img)
        if prev is not None:
            if i in cut_set:
                out.append(None)
            else:
                out.append(background_tracks(prev, g, mask_fn(i - 1) if mask_fn else None, ignore, params))
        prev = g
    return out


def solve_from_frames(make_frames: Callable[[], Iterable], mask_fn, K, fps: float, cuts: Iterable[int] = (),
                      params: dict | None = None):
    """그림 목록 → `(R_0i, mode, log)`. `make_frames()` 는 프레임을 차례로 내주는 것을 돌려준다(화면에 붙은 그림이 있으면 두 번 부른다).

    1) 첫 훑기 → 2) 화면에 붙은 그림을 찾으면 그곳을 빼고 한 번 더 훑기(5.3절 ①) → 3) `solve_from_pairs`.
    """
    cuts = list(cuts)
    pairs = track_pairs(make_frames(), mask_fn, None, cuts, params)
    shape = None
    for img in make_frames():
        shape = _gray(img).shape
        break
    overlay = find_screen_overlay(pairs, shape, params) if shape is not None else None
    if overlay is not None:
        pairs = track_pairs(make_frames(), mask_fn, overlay, cuts, params)
    R0i, mode, log = solve_from_pairs(pairs, K, fps, cuts, params)
    log["overlay_px"] = int(overlay.sum()) if overlay is not None else 0
    return R0i, mode, log


def _job_mask_fn(job, n: int):
    """작업의 사람 마스크 PNG(`m1/mask/%05d.png`)를 프레임마다 읽는 함수. 없으면 `None`."""
    folder = job.path("m1", "mask")
    if not (folder / "00000.png").is_file():
        return None

    def mask_fn(i: int):
        m = read_image(folder / f"{i:05d}.png", cv2.IMREAD_GRAYSCALE)
        return None if m is None else (m > 127)

    return mask_fn


def job_camera_K(job, clip: dict | None = None) -> np.ndarray:
    """카메라 `K`: `m2/draft.json` 의 `camera` 가 있으면 그것, 없으면 작업 옵션의 초점."""
    from ..io import read_json
    p = job.path("m2", "draft.json")
    if p.is_file():
        c = read_json(p)["camera"]
        return cam.make_K(c["f"], c["cx"], c["cy"])
    from ..m0_input import read_clip
    clip = clip or read_clip(job)
    f, _ = cam.focal_from_options((job.options or {}).get("focal"), clip["width"], clip["height"])
    return cam.default_K(clip["width"], clip["height"], f)


def solve_camera(job, params: dict | None = None):
    """`(R_0i[N,3,3], mode, log)` — 작업의 정본 클립 · 사람 마스크 · 카메라 `K` 로 5.3절 전체를 돌린다(이 PC · OpenCV 만).

    - 사람 마스크가 없는 작업(M1 을 안 돌림)은 마스크 없이 돈다(사람 위의 특징은 RANSAC 이 이상점으로 버린다).
    - `clip.json` 의 `cuts` 는 컷 프레임으로 쓴다.
    """
    from ..m0_input import iter_frames, read_clip
    clip = read_clip(job)
    n, fps = int(clip["frames"]), clip["fps"]["num"] / clip["fps"]["den"]
    K = job_camera_K(job, clip)
    mask_fn = _job_mask_fn(job, n)
    R0i, mode, log = solve_from_frames(lambda: iter_frames(job), mask_fn, K, fps, clip.get("cuts") or [], params)
    log["mask_used"] = mask_fn is not None
    return R0i, mode, log

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""접지 판정 (T18). 엔진 기술 설계 5.5절.

임시 세계 좌표(`Hips` = 엔진의 프레임별 위치를 `W` 로 옮긴 값 `p̂_i`)에서 발 `f` 마다:

- 높이 `h_f(i)` = 발바닥 세 점(뒤꿈치 · 발볼 · 발끝) 가운데 최저 z. 3프레임 중앙값 필터.
- 옆 속도 `v_f(i) = ‖(I − ρ_i·ρ_iᵀ)·(P_f(i) − P_f(i−1))‖·fps`, `P_f` = 발볼 점, `ρ_i` = 카메라 → `Hips` 단위 벡터 —
  **깊이 방향 성분을 뺀 속도**다(한 장 추정의 깊이 떨림이 속도를 부풀리지 않게). 3프레임 중앙값 필터.

| 신호 | 켜짐 | 꺼짐 |
|---|---|---|
| 닿음 `grounded` | `h < 0.05 m` | `h > 0.09 m` |
| 고정 `planted` | 닿음이고 `v < 0.25 m/s` | 닿음이 꺼지거나 `v > 0.50 m/s` |

켜짐 · 꺼짐 문턱이 다른 것이 이력이다. 추가로 0.08초보다 짧은 고정 구간은 지우고 짧은 끊김은 잇는다(끊김 잇기가 먼저 — `core/filters.py schmitt` 와 같은 차례).
공중 구간 = 두 발 모두 닿음이 꺼진 채 0.12초 이상(`takeoff` = 마지막 닿음 프레임, `land` = 다음 첫 닿음 프레임).
고정 구간마다 접점 = 뒤꿈치 · 발볼 · 그 중점 가운데 **구간 안에서 이동 거리(경로 길이)가 가장 짧은 것**. 닿음인데 고정이 아닌 구간은 `sliding`(끄는 발).
M4 덧칠(`overrides`)은 그 구간이 판정을 덮어쓴다(`apply_overrides`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import filters as F

DEFAULTS = {
    "ground_on": 0.05, "ground_off": 0.09,      # m
    "plant_on": 0.25, "plant_off": 0.50,        # m/s
    "min_len_s": 0.08, "merge_gap_s": 0.08,     # 초
    "air_min_s": 0.12,                          # 초
    "slide_min_frames": 2,                      # 이보다 짧은 'sliding' 조각은 기록하지 않는다
    "median": True,
    # 개정 1(엔진 발 점 근거 `evidence` 를 줄 때): 기울기 창(초) · 잡음 배수 · 고정으로 볼 수 있는 최대 높이(m) · 접점을 가르는 뒤꿈치-발볼 높이 차(m)
    "slope_win_s": 0.12, "noise_gamma": 2.5, "plant_h_max": 0.20, "point_dz": 0.02,
    # 개정 1 후속: 발바닥이 평평할 때(뒤꿈치 · 발볼이 둘 다 낮을 때) 화면에서 분명히 덜 움직인 쪽을 접점(도는 축)으로 잡는다.
    # '분명히' = 두 점의 퍼짐(구간 중앙값에서의 거리의 RMS, m) 제곱의 차가 max(point_still_min², point_still_gamma·2√2·σ²/√프레임 수) 를 넘을 때
    # 그리고 덜 움직인 점의 퍼짐이 바깥 점의 point_still_ratio(절반) 아래일 때
    "point_still": True, "point_still_gamma": 2.5, "point_still_min": 0.01, "point_still_ratio": 0.5,
    "evidence": True,                           # 풀이 묶기가 엔진 발 점 근거를 만들어 넘길지(False 면 본문 5.5절 그대로)
}


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


FEET = ("L", "R")
POINTS = ("heel", "ball", "mid")


@dataclass
class Contacts:
    grounded: np.ndarray                  # [N,2] bool — 닿음(끄는 발 포함)
    planted: np.ndarray                   # [N,2] bool — 한 자리에 고정
    intervals: dict                       # {"L": [{start, end, kind, point}], "R": [...]}  (양 끝 포함, 시작 순)
    air: list                             # [{takeoff, land}]
    h: np.ndarray = field(default=None, repr=False)   # [N,2] 필터를 지난 높이(m)
    v: np.ndarray = field(default=None, repr=False)   # [N,2] 필터를 지난 옆 속도(m/s)
    overridden: list = field(default_factory=list)    # 덮어쓴 구간 `[{foot, start, end, kind}]`
    info: dict = field(default_factory=dict)          # 판정에 쓴 문턱 · 잡음(개정 1)

    def to_json(self) -> dict:
        """`refined.json` 의 `contacts` 칸(`pos` 는 `lock_feet` 가 채운다) · 공중은 `air`."""
        return {f: [dict(x) for x in self.intervals[f]] for f in FEET}


# ---------------------------------------------------------------------------
# 이력 · 구간 정리
# ---------------------------------------------------------------------------
def _hysteresis(turn_on, turn_off) -> np.ndarray:
    """상태 기계: 처음 상태는 첫 프레임이 켜짐 조건이면 켜짐. 켜진 채 `turn_off` 면 끄고, 꺼진 채 `turn_on` 이면 켠다."""
    n = len(turn_on)
    out = np.zeros(n, dtype=bool)
    state = False
    for i in range(n):
        if i == 0:
            state = bool(turn_on[0])
        elif state and turn_off[i]:
            state = False
        elif (not state) and turn_on[i]:
            state = True
        out[i] = state
    return out


def clean_mask(mask, fps, min_len_s, merge_gap_s) -> np.ndarray:
    """불 열의 끊김 잇기(`merge_gap_s` 보다 짧은 꺼짐을 메움) → 짧은 켜짐 지우기(`min_len_s` 보다 짧은 켜짐). `schmitt` 와 같은 차례 · 같은 비교."""
    eps = 1e-9
    iv = F.mask_to_intervals(mask)
    merged: list[list[int]] = []
    for a, b in iv:
        if merged and (a - merged[-1][1] - 1) / fps < merge_gap_s - eps:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    keep = [(a, b) for a, b in merged if (b - a + 1) / fps >= min_len_s - eps]
    return F.intervals_to_mask(keep, len(mask))


# ---------------------------------------------------------------------------
# 공중 · 접점
# ---------------------------------------------------------------------------
def air_segments(grounded, fps, min_s: float = 0.12) -> list:
    """두 발 모두 닿음이 꺼진 채 `min_s` 초 이상 이어진 구간 → `[{takeoff, land}]`.

    `takeoff` = 마지막 닿음 프레임, `land` = 다음 첫 닿음 프레임. 클립 첫(끝) 프레임부터 공중이면 `takeoff = 0`(`land = N−1`)으로 두고 `open_start`(`open_end`) 를 적는다.
    """
    g = np.asarray(grounded, dtype=bool)
    n = g.shape[0]
    both_off = ~g.any(axis=1) if g.ndim == 2 else ~g
    out = []
    for a, b in F.mask_to_intervals(both_off):
        if (b - a + 1) / fps < min_s - 1e-9:
            continue
        seg = {"takeoff": max(a - 1, 0), "land": min(b + 1, n - 1)}
        if a == 0:
            seg["open_start"] = True
        if b == n - 1:
            seg["open_end"] = True
        out.append(seg)
    return out


def point_track(sole_foot, name: str) -> np.ndarray:
    """한 발의 접점 후보 자취 `[N,3]` — `heel` · `ball` · `mid`(뒤꿈치와 발볼의 중점). `sole_foot` = `{heel, ball, toe: [N,3]}`."""
    if name == "mid":
        return 0.5 * (np.asarray(sole_foot["heel"]) + np.asarray(sole_foot["ball"]))
    return np.asarray(sole_foot[name])


def pick_contact_point(sole_foot, interval) -> str:
    """구간 `(a, b)`(양 끝 포함) 안에서 이동 거리(프레임 사이 걸음 길이의 합)가 가장 짧은 접점 이름. 같으면 `heel` · `ball` · `mid` 차례."""
    a, b = int(interval[0]), int(interval[1])
    best, best_len = "mid", np.inf
    for nm in ("heel", "ball", "mid"):
        tr = point_track(sole_foot, nm)[a:b + 1]
        length = float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum()) if b > a else 0.0
        if length < best_len - 1e-12:
            best, best_len = nm, length
    return best


def foot_sole(sole_w, k: int) -> dict:
    """`{heel, ball, toe: [N,2,3]}` 에서 발 `k`(0 = 왼, 1 = 오른)의 `{…: [N,3]}`."""
    return {nm: np.asarray(sole_w[nm])[:, k] for nm in ("heel", "ball", "toe")}


def _runs(mask):
    return F.mask_to_intervals(mask)


def pick_point_by_height(dz, interval, tol: float = 0.02) -> str:
    """개정 1 의 접점 고르기: 구간 안 `dz = 뒤꿈치 z − 발볼 z` 의 중앙값이 `+tol` 보다 크면 발볼(뒤꿈치가 들림), `−tol` 보다 작으면 뒤꿈치(발끝이 들림), 그 사이는 가운데.

    '이동 거리가 가장 짧은 점'(본문 5.5절)은 발 회전이 흔들리면 들려 있는 쪽을 골라, 못 박은 뒤 반대쪽 발바닥이 땅에 묻혔다."""
    a, b = int(interval[0]), int(interval[1])
    v = np.asarray(dz, dtype=np.float64)[a:b + 1]
    v = v[np.isfinite(v)]
    if not len(v):
        return "mid"
    m = float(np.median(v))
    return "ball" if m > tol else ("heel" if m < -tol else "mid")


def track_spread(x) -> float:
    """자취 `x[M,2]` 의 퍼짐: 구간 중앙값에서의 거리 제곱의 **중앙값 ÷ ln 2** 의 제곱근(값이 있는 프레임만). 2D 정규 잡음이면 RMS(√2·σ)와 같은 값이고,
    튀는 프레임 몇 개에 끌려가지 않는다(RMS 는 한두 프레임의 튐이 가만히 있는 점을 움직인 것처럼 보이게 했다). 도는 발의 바깥 점은 쓸고 간 호만큼 나온다."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x).all(axis=-1)]
    if len(x) < 2:
        return 0.0
    return float(np.sqrt(np.median(np.sum((x - np.median(x, axis=0)) ** 2, axis=-1)) / np.log(2.0)))


def pick_point_low_and_still(dz, heel_m, ball_m, interval, tol: float = 0.02, gamma: float = 2.5, min_m: float = 0.01, sigma=None,
                             ratio: float = 0.5) -> tuple[str, dict]:
    """개정 1 후속의 접점 고르기 — **낮은 점들 가운데 화면에서 가장 덜 움직인 점**. 돌려주는 값 `(접점, 잰 값)`.

    ① 후보 = 가장 낮은 점에서 `tol`(2 cm) 안에 든 점. 구간 안 `dz = 뒤꿈치 z − 발볼 z` 의 중앙값이 `+tol` 보다 크면 발볼뿐(뒤꿈치가 들림), `−tol` 보다 작으면 뒤꿈치뿐.
       들린 점은 덜 움직였더라도 후보가 아니다(개정 1 앞의 '들린 뒤꿈치가 뽑힘'으로 돌아가지 않는다).
    ② 둘 다 후보(발바닥이 평평)이면 구간 안 화면 자취의 퍼짐(`track_spread`, m — 엔진 발 점의 투영 × 깊이 ÷ f)을 견준다. 잡음은 두 점의 퍼짐에 똑같이
       얹히므로(제곱으로 2σ²) **퍼짐 제곱의 차** `s_h² − s_b²` 가 '한쪽이 더 움직인 몫'이다. 그 차가 `max(min_m², gamma·2√2·σ²/√프레임 수)` 를 넘으면 덜 움직인 점이
       도는 축이고, 안이면 가운데(`mid`). `σ` = 두 자취의 프레임 독립 잡음 중 큰 쪽(없으면 구간에서 잰다). 문턱의 둘째 항은 잡음만 있을 때 차의 표준편차(2√2·σ²/√N)의 배수다.
       덜 움직인 점은 바깥 점의 `ratio`(절반)도 안 움직였어야 한다 — 두 점이 다 끌리는 발은 축이 없으니 가운데다.
    제자리에서 도는 발을 가운데 점에 못 박으면 축이 발 길이의 절반만큼 호를 그리며 끌린다."""
    a, b = int(interval[0]), int(interval[1])
    v = np.asarray(dz, dtype=np.float64)[a:b + 1]
    v = v[np.isfinite(v)]
    info = {"by": "height"}
    if not len(v):
        return "mid", info
    m = float(np.median(v))
    if m > tol:
        return "ball", info
    if m < -tol:
        return "heel", info
    if heel_m is None or ball_m is None:
        return "mid", info
    H, B = np.asarray(heel_m, dtype=np.float64)[a:b + 1], np.asarray(ball_m, dtype=np.float64)[a:b + 1]
    if min(int(np.isfinite(H).all(axis=-1).sum()), int(np.isfinite(B).all(axis=-1).sum())) < 4:
        return "mid", info
    sh, sb = track_spread(H), track_spread(B)
    sg = max(_noise_px(H), _noise_px(B)) if sigma is None else float(sigma)
    nfr = max(1, min(int(np.isfinite(H).all(axis=-1).sum()), int(np.isfinite(B).all(axis=-1).sum())))
    thr2 = max(float(min_m) ** 2, float(gamma) * 2.0 * np.sqrt(2.0) * sg * sg / np.sqrt(nfr))
    diff = sh * sh - sb * sb
    info = {"by": "still", "heel_cm": round(sh * 100, 2), "ball_cm": round(sb * 100, 2), "extra_cm": round(float(np.sign(diff) * np.sqrt(abs(diff))) * 100, 2),
            "thr_cm": round(float(np.sqrt(thr2)) * 100, 2), "sigma_cm": round(sg * 100, 2)}
    # 덜 움직인 쪽이 '축'이려면 그 점이 바깥 점의 절반도 안 움직여야 한다(`ratio`). 둘 다 끌리는데 한쪽이 조금 덜한 것은 축이 아니다
    # (뒤꿈치 5.3 cm · 발볼 3.7 cm, 비 0.71)에서 발볼을 못 박으면 엔진 발 회전의 떨림이 발 길이만큼의 지렛대로 발목에 실려, 발목 이동이 걸음당 1.0 → 2.8 cm 로
    # 늘었다(독립 2D 의 발목은 걸음당 0.8 cm).
    still = min(sh, sb) <= float(ratio) * max(sh, sb)
    info["axis_still"] = bool(still)
    if still and diff > thr2:
        return "ball", info
    if still and diff < -thr2:
        return "heel", info
    return "mid", info


def intervals_from_masks(grounded, planted, sole_w, params=None, dz=None, tracks=None, info=None) -> dict:
    """닿음 · 고정 불 열에서 구간 목록을 만든다: 고정 구간 + 끄는 구간(`sliding`, 접점 `mid`).

    접점: `dz[N,2]`(뒤꿈치 z − 발볼 z)를 주면 높이로 고르고(`pick_point_by_height`, 개정 1), 안 주면 본문대로 이동 거리로 고른다(`pick_contact_point`).
    `tracks = {"heel": [N,2,2], "ball": [N,2,2], "sigma": [2]}`(엔진 발 점의 화면 자취를 m 로 바꾼 것 · 발마다의 자취 잡음)까지 주면 평평한 발에서 덜 움직인 점을
    고른다(`pick_point_low_and_still`, 개정 1 후속). `info`(리스트)를 주면 고정 구간마다 잰 값을 덧붙인다."""
    p = _params(params)
    out = {}
    for k, f in enumerate(FEET):
        foot = foot_sole(sole_w, k)
        rows = []
        for a, b in _runs(planted[:, k]):
            if dz is None:
                point = pick_contact_point(foot, (a, b))
            elif tracks is not None and p.get("point_still", True):
                point, why = pick_point_low_and_still(np.asarray(dz)[:, k], tracks["heel"][:, k], tracks["ball"][:, k], (a, b), p["point_dz"],
                                                      p["point_still_gamma"], p["point_still_min"], None if tracks.get("sigma") is None else tracks["sigma"][k],
                                                      p["point_still_ratio"])
                if info is not None:
                    info.append({"foot": f, "start": int(a), "end": int(b), "point": point, **why})
            else:
                point = pick_point_by_height(np.asarray(dz)[:, k], (a, b), p["point_dz"])
            rows.append({"start": int(a), "end": int(b), "kind": "planted", "point": point})
        for a, b in _runs(grounded[:, k] & ~planted[:, k]):
            if b - a + 1 >= p["slide_min_frames"]:
                rows.append({"start": int(a), "end": int(b), "kind": "sliding", "point": "mid"})
        rows.sort(key=lambda r: (r["start"], r["end"]))
        out[f] = rows
    return out


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------
def robust_slope(track, m: int) -> np.ndarray:
    """자취 `track[N,D]`(NaN = 값 없음)의 프레임마다 국소 기울기(±`m` 프레임 창 안 모든 쌍의 기울기의 성분별 중앙값 — Theil–Sen). 단위 = 값/프레임.

    창의 점 한두 개가 튀어도(엔진이 한두 프레임 다리 좌우를 바꿔 읽는 경우) 기울기가 버틴다. 쌍이 하나도 없으면 NaN."""
    x = np.asarray(track, dtype=np.float64)
    n, dim = x.shape
    pad = np.full((n + 2 * m, dim), np.nan)
    pad[m:m + n] = x
    idx = np.arange(n)[:, None] + np.arange(2 * m + 1)[None, :]
    win = pad[idx]                                                   # [N, 2m+1, D]
    ia, ib = np.triu_indices(2 * m + 1, k=1)
    sl = (win[:, ib] - win[:, ia]) / (ib - ia)[None, :, None]         # [N, P, D]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmedian(sl, axis=1)


def _noise_px(track) -> float:
    """자취의 프레임 독립 잡음 σ(2차 차분의 MAD ÷ √6, 값이 있는 세 프레임 묶음만)."""
    x = np.asarray(track, dtype=np.float64)
    if x.shape[0] < 5:
        return 0.0
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    d2 = d2[np.isfinite(d2).all(axis=-1)].reshape(-1)
    if len(d2) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))


def flight_edges(grounded, planted, boxes, fps):
    """Correct short contact tails on the edges of a detected jump.

    Only for a static view. Require both a large sustained rise in the
    silhouette and a gap from nearby support. Never release a planted foot.
    """
    clear = np.zeros(len(boxes))
    bottom = boxes[:, 3]
    height = boxes[:, 3] - boxes[:, 1]
    margin = max(2, round(.05 * fps))
    flank = max(4, round(.15 * fps))
    for a, b in F.mask_to_intervals(~grounded.any(axis=1)):
        if b-a+1 < fps * .12 or a < flank or b + flank >= len(boxes):
            continue
        for edge, step in ((a, -1), (b, 1)):
            support = edge + step * np.arange(margin, flank+1)
            scale = np.median(height[support])
            base = np.median(bottom[support])
            if not (scale > 0 and np.ptp(bottom[support]) < .045 * scale
                    and base - np.min(bottom[a:b+1]) > .10 * scale):
                continue
            for t in edge + step * np.arange(1, margin+1):
                rise = (base - bottom[t]) / scale
                if not (.015 < rise < 1) or planted[t].any():
                    break
                clear[t] = min(.04, rise)
    return clear


def _detect_from_evidence(sole_w, fps, p, ev) -> Contacts:
    """개정 1 의 접지 판정 — 엔진이 직접 낸 발 점(`evidence`)으로.

    `ev = {"uv": {이름: [N,2,2]}, "depth": [N,2], "f": f, "h": [N,2], "dz": [N,2]}`:
    `uv` = 발 점들의 (카메라 회전을 뺀) 화면 자리(뒤꿈치 · 발끝 · 있으면 발목, NaN = 값 없음), `depth` = 발까지의 깊이(m), `h` = 발 점의 바닥 위 높이(m),
    `dz` = 뒤꿈치 z − 발볼 z(접점 고르기).
    - 속도 = 자취마다 `robust_slope`(창 `slope_win_s`) → 자취들의 중앙값 → `× depth / f × fps`(m/s).
    - 문턱은 잡음에 맞춘다: `σ_v` = 자취 잡음(`_noise_px`)이 그 창의 기울기에 남기는 값. 켜짐 `max(plant_on, γ·σ_v)`, 꺼짐 `max(plant_off, 2 × 켜짐)`.
    - 고정 = 속도 이력 ∧ 높이 < `plant_h_max`(높이로는 거르기만 한다 — 가만히 있는 발은 바닥에 있다고 본다). 닿음 = 높이 이력 ∨ 고정.
    """
    n = np.asarray(ev["h"]).shape[0]
    f = float(ev["f"])
    depth = np.asarray(ev["depth"], dtype=np.float64)
    h_raw = np.asarray(ev["h"], dtype=np.float64)
    m = max(1, int(round(p["slope_win_s"] * fps)))
    nwin = 2 * m + 1
    slope_gain = np.sqrt(12.0 / (nwin * (nwin * nwin - 1.0)))         # 흰 잡음 σ 가 직선 맞춤 기울기에 남기는 비
    v = np.zeros((n, 2))
    sig_v = np.zeros(2)
    for k in range(2):
        sp, sg = [], []
        for nm, tr in ev["uv"].items():
            if tr is None:
                continue
            t = np.asarray(tr, dtype=np.float64)[:, k]
            if np.isfinite(t).all(axis=-1).sum() < nwin:
                continue
            sp.append(np.linalg.norm(robust_slope(t, m), axis=-1))
            sg.append(_noise_px(t) * slope_gain)
        zk = np.where(np.isfinite(depth[:, k]), depth[:, k], np.nanmedian(depth[:, k]) if np.isfinite(depth[:, k]).any() else 1.0)
        if sp:
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    vk = np.nanmedian(np.stack(sp), axis=0)
            vk = np.where(np.isfinite(vk), vk, np.inf)                # 값이 없으면 '움직임'
            v[:, k] = vk * zk / f * fps
            sig_v[k] = float(np.median(sg)) * float(np.median(zk)) / f * fps
        else:
            v[:, k] = np.inf
    h = np.where(np.isfinite(h_raw), h_raw, np.inf)
    hf = F.median3(np.where(np.isfinite(h), h, 1e3)) if p["median"] else h
    grounded = np.zeros((n, 2), dtype=bool)
    planted = np.zeros((n, 2), dtype=bool)
    thr = []
    for k in range(2):
        on = max(p["plant_on"], p["noise_gamma"] * sig_v[k])
        off = max(p["plant_off"], 2.0 * on)
        hk = hf[:, k]
        ok_h = np.isfinite(h_raw[:, k])
        sig_h = _noise_px(np.where(ok_h, h_raw[:, k], np.nan)[:, None])
        g_on = max(p["ground_on"], p["noise_gamma"] * sig_h)
        g_off = g_on + (p["ground_off"] - p["ground_on"])
        pl_raw = _hysteresis((v[:, k] < on) & (hk < p["plant_h_max"]), (v[:, k] > off) | (hk > p["plant_h_max"] + (p["ground_off"] - p["ground_on"])))
        pl = clean_mask(pl_raw, fps, p["min_len_s"], p["merge_gap_s"])
        g_raw = _hysteresis(hk < g_on, hk > g_off)
        g = clean_mask(g_raw | pl, fps, p["min_len_s"], p["merge_gap_s"])
        grounded[:, k] = g
        planted[:, k] = pl & g
        thr.append({"plant_on": float(on), "plant_off": float(off), "sigma_v": float(sig_v[k]), "ground_on": float(g_on), "sigma_h": float(sig_h)})
    if ev.get("boxes") is not None:
        ev["clearance"] = flight_edges(grounded, planted, ev["boxes"], fps)
        grounded[ev["clearance"] > 0] = False
    tracks, pts = None, []
    if ev.get("ball_uv") is not None:                                         # 개정 1 후속: 평평한 발의 접점은 화면에서 덜 움직인 쪽
        # 화소 → m 는 발마다 한 값(깊이의 중앙값 ÷ f)으로 바꾼다. 프레임마다의 깊이를 곱하면 깊이 잡음이 화면 자리(수백 px)에 곱해져 가만히 있는 점이 움직여 보인다
        dep = np.asarray(ev["depth"], dtype=np.float64)
        scale = np.array([float(np.nanmedian(dep[:, k])) if np.isfinite(dep[:, k]).any() else 1.0 for k in range(2)]) / float(ev["f"])
        hm, bm = np.asarray(ev["uv"]["heel"], dtype=np.float64) * scale[None, :, None], np.asarray(ev["ball_uv"], dtype=np.float64) * scale[None, :, None]
        tracks = {"heel": hm, "ball": bm, "sigma": [max(_noise_px(hm[:, k]), _noise_px(bm[:, k])) for k in range(2)]}
    ct = Contacts(grounded=grounded, planted=planted, intervals=intervals_from_masks(grounded, planted, sole_w, p, dz=ev.get("dz"), tracks=tracks, info=pts),
                  air=air_segments(grounded, fps, p["air_min_s"]), h=hf, v=v)
    ct.info = {"mode": "evidence", "window_frames": int(nwin), "thresholds": thr, "points": pts}
    return ct


def detect_contacts(sole_w, rho, fps, params=None, evidence=None) -> Contacts:
    """접지 판정. `sole_w = {heel, ball, toe: [N,2,3]}`(임시 세계 좌표), `rho[N,3]` = 카메라 → `Hips` 단위 벡터(세계 좌표).

    `evidence`(개정 1)를 주면 엔진이 직접 낸 발 점으로 판정한다(`_detect_from_evidence`). 안 주면 본문 5.5절(FK 발볼의 옆 속도) 그대로."""
    p = _params(params)
    if evidence is not None:
        return _detect_from_evidence(sole_w, fps, p, evidence)
    heel, ball, toe = (np.asarray(sole_w[k], dtype=np.float64) for k in ("heel", "ball", "toe"))
    n = heel.shape[0]
    rho = np.asarray(rho, dtype=np.float64)
    z = np.minimum(np.minimum(heel[..., 2], ball[..., 2]), toe[..., 2])            # [N,2]
    h = F.median3(z) if p["median"] else z
    step = np.zeros_like(ball)
    step[1:] = ball[1:] - ball[:-1]
    if n > 1:
        step[0] = step[1]
    along = np.einsum("nfj,nj->nf", step, rho)
    lateral = step - along[..., None] * rho[:, None, :]
    v = np.linalg.norm(lateral, axis=-1) * fps                                     # [N,2]
    if p["median"]:
        v = F.median3(v)
    grounded = np.zeros((n, 2), dtype=bool)
    planted = np.zeros((n, 2), dtype=bool)
    for k in range(2):
        g_raw = _hysteresis(h[:, k] < p["ground_on"], h[:, k] > p["ground_off"])
        g = clean_mask(g_raw, fps, p["min_len_s"], p["merge_gap_s"])
        # 고정: 켜짐 = 닿음 ∧ v < 0.25, 꺼짐 = 닿음이 꺼지거나 v > 0.50
        pl_raw = _hysteresis(g & (v[:, k] < p["plant_on"]), (~g) | (v[:, k] > p["plant_off"]))
        pl = clean_mask(pl_raw, fps, p["min_len_s"], p["merge_gap_s"]) & g
        grounded[:, k] = g
        planted[:, k] = pl
    return Contacts(grounded=grounded, planted=planted, intervals=intervals_from_masks(grounded, planted, sole_w, p),
                    air=air_segments(grounded, fps, p["air_min_s"]), h=h, v=v)


def apply_overrides(contacts: Contacts, overrides, sole_w, fps, params=None) -> Contacts:
    """M4 덧칠: `overrides` = `{"L": [{start, end, kind}], "R": […]}`(`kind` = `planted` · `sliding` · `none`). 그 구간이 판정을 덮어쓴다.

    `planted` 는 닿음 · 고정 모두 켜고, `sliding` 은 닿음만 켜고 고정은 끄고, `none` 은 둘 다 끈다. 접점 · 공중 구간은 다시 만든다.
    """
    p = _params(params)
    g = contacts.grounded.copy()
    pl = contacts.planted.copy()
    done = []
    n = g.shape[0]
    for k, f in enumerate(FEET):
        for ov in (overrides or {}).get(f, []):
            a, b = max(int(ov["start"]), 0), min(int(ov["end"]), n - 1)
            kind = ov.get("kind", "planted")
            if kind not in ("planted", "sliding", "none"):
                raise ValueError(f"override kind 는 planted · sliding · none 중 하나: {kind}")
            g[a:b + 1, k] = kind != "none"
            pl[a:b + 1, k] = kind == "planted"
            done.append({"foot": f, "start": a, "end": b, "kind": kind})
    return Contacts(grounded=g, planted=pl, intervals=intervals_from_masks(g, pl, sole_w, p), air=air_segments(g, fps, p["air_min_s"]),
                    h=contacts.h, v=contacts.v, overridden=done)


def contact_offsets(sole_w, root_w, contacts: Contacts) -> np.ndarray:
    """프레임 · 발마다 `Hips` 머리에서 '묶을 접점'까지의 벡터 `o_{f,i}`(`[N,2,3]`, 5.6절).

    고정 구간 = 그 구간의 접점(`heel` · `ball` · `mid`), 끄는 구간 · 그 밖의 닿음 = 그 프레임에서 가장 낮은 발바닥 점(발이 바닥에 놓이게),
    닿음이 아닌 프레임 = `mid`(쓰이지 않는다).
    """
    heel, ball, toe = (np.asarray(sole_w[k], dtype=np.float64) for k in ("heel", "ball", "toe"))
    root = np.asarray(root_w, dtype=np.float64)
    n = heel.shape[0]
    off = np.zeros((n, 2, 3))
    mid = 0.5 * (heel + ball)
    pts = np.stack([heel, ball, toe], axis=0)                                      # [3,N,2,3]
    low_k = np.argmin(pts[..., 2], axis=0)                                         # [N,2]
    for k, f in enumerate(FEET):
        pos = mid[:, k].copy()
        grounded_k = contacts.grounded[:, k]
        lowest = np.take_along_axis(pts[:, :, k, :], low_k[None, :, k, None], axis=0)[0]   # [N,3]
        pos[grounded_k] = lowest[grounded_k]
        for row in contacts.intervals[f]:
            if row["kind"] == "planted":
                a, b = row["start"], row["end"]
                pos[a:b + 1] = point_track(foot_sole(sole_w, k), row["point"])[a:b + 1]
        off[:, k] = pos - root
    return off


AUX_POINT = {"heel": "heel_{s}", "ball": "smalltoe_{s}", "toe": "bigtoe_{s}"}


def has_foot_points(aux_names) -> bool:
    """엔진 보조 점에 두 발의 뒤꿈치 · 엄지 · 새끼 발가락 점이 다 있나(없으면 풀이는 본문 식 — FK 밑창 점 — 으로 돈다)."""
    names = set(aux_names or [])
    return all(pat.format(s=s_) in names for pat in AUX_POINT.values() for s_ in FEET)


def aux_foot_points(aux, aux_names) -> dict:
    """보조 점 배열 `aux[N,K,3]` 에서 발 점을 `{heel, ball, toe: [N,2,3]}` 꼴로(0 = 왼발). `ball` = `smalltoe_*`, `toe` = `bigtoe_*`(2.4절 보조 점 차례의 뜻)."""
    names = list(aux_names)
    aux = np.asarray(aux, dtype=np.float64)
    return {nm: np.stack([aux[:, names.index(pat.format(s=s))] for s in FEET], axis=1) for nm, pat in AUX_POINT.items()}


def sole_ball_len(T) -> float:
    """표준 골격의 발바닥에서 뒤꿈치 접점 → 발볼 접점 거리(m, 쉼 자세). `aux_ball_points` 가 엔진의 '발볼' 점을 이 거리 안으로 당긴다."""
    (bh, lh), (bb, lb) = T.sole["L"]["heel"], T.sole["L"]["ball"]
    ph = np.asarray(T.rest_head[bh], dtype=np.float64) + np.asarray(T.rest_R[bh], dtype=np.float64) @ np.asarray(lh, dtype=np.float64)
    pb = np.asarray(T.rest_head[bb], dtype=np.float64) + np.asarray(T.rest_R[bb], dtype=np.float64) @ np.asarray(lb, dtype=np.float64)
    return float(np.linalg.norm(pb - ph))


def aux_ball_points(heel, ball, ball_len: float) -> np.ndarray:
    """엔진의 '발볼' 점을 **발볼 자리로** 당긴다(개정 4): 뒤꿈치에서 `ball_len`(표준 골격의 뒤꿈치 → 발볼 거리)보다 멀리 있으면 그 거리로, 방향은 그대로.

    주 엔진(SAM 3D Body)의 `smalltoe_*` 는 새끼발가락 **끝**이다 — 표준 골격의 발볼 접점(발볼 관절 아래)보다 발가락 길이만큼 앞에 있다. 그 점에 발볼을 못 박으면
    마네킹 발 전체가 발끝 쪽으로 밀린다. 뒤꿈치에서 `ball_len` 안에 있는 점은 그대로 둔다
    (합성 초안 · MediaPipe 판은 이미 발볼 자리다)."""
    heel, ball = np.asarray(heel, dtype=np.float64), np.asarray(ball, dtype=np.float64)
    v = ball - heel
    L = np.linalg.norm(v, axis=-1, keepdims=True)
    return heel + v * np.minimum(1.0, float(ball_len) / np.maximum(L, 1e-9))


def aux_contact_offsets(aux_rel_w, aux_names, contacts: Contacts, ball_len=None) -> np.ndarray:
    """`contact_offsets` 의 엔진 발 점 판: `Hips` 에서 엔진이 직접 낸 발 점까지의 벡터 `[N,2,3]`. 고정 구간은 그 구간의 접점, 그 밖은 뒤꿈치와 발볼의 가운데.
    `ball_len`(개정 4)을 주면 '발볼'은 `aux_ball_points` 로 당긴 점이다(`sole_ball_len(T)` 를 준다)."""
    pts = aux_foot_points(aux_rel_w, aux_names)
    if ball_len is not None:
        pts = dict(pts, ball=aux_ball_points(pts["heel"], pts["ball"], ball_len))
    mid = 0.5 * (pts["heel"] + pts["ball"])
    off = mid.copy()
    for k, f in enumerate(FEET):
        for row in contacts.intervals[f]:
            if row["kind"] == "planted":
                a, b = row["start"], row["end"]
                off[a:b + 1, k] = mid[a:b + 1, k] if row["point"] == "mid" else pts[row["point"]][a:b + 1, k]
    return off

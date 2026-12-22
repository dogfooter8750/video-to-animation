# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Mask continuity, color consistency and identity checks."""
from collections import Counter
from typing import Iterable

import cv2
import numpy as np


PARAMS = {
    "min_area_px": 400, "min_area_frac": 0.02,          # no_object: area < max(400, 0.02·A_med)
    "window_s": 0.5,                                    # Ā_i: i 를 뺀 ±0.5초 창의 넓이 중앙값
    "jump_lo": 0.5, "jump_hi": 1.8,                     # area_jump: area/Ā_i < 0.5 또는 > 1.8
    "frag2_min": 0.80,                                  # fragmented: (가장 큰 두 덩어리의 합) ÷ 마스크 넓이 < 0.80 — 출발값, A 영상으로 다시 잰다(`comp_ratio` 는 기록만)
    "border_ratio": 0.8,                                # border: 상자가 가장자리에 닿고 area/Ā_i < 0.8
    "rt_iou_min": 0.5,                                  # identity: rt_iou < 0.5
    "hist_max": 0.5, "move_frac": 0.35,                 # identity: hist_dist > 0.5 그리고 한 프레임 무게중심 이동 > 상자 대각선의 0.35
    "bridge_gap": 2,                                    # 걸린 프레임 사이 2프레임 이하면 잇는다
    "hist_alpha": 0.1,                                  # 색 분포 기준의 지수 평균 α
    "lost_short_s": 0.2,                                # 이하 = 건너뜀(심각도 1), 초과 = track_lost(심각도 3)
    "lost_too_much": 0.30,                              # 전체의 30% 초과 = 멈춤
    "lost_ends_ratio": 0.10, "lost_ends_s": 0.5,        # 놓침이 앞 · 뒤 끝에만 붙고 합쳐 전체의 10% 아래 그리고 0.5초 아래면 누른 프레임이 그 안이어도 묻지 않는다(알림으로만)
}


REASONS = ("no_object", "identity", "border", "fragmented", "area_jump")   # 같은 횟수일 때의 우선 순위(앞이 센 것)


BLINK_ONLY = {"area_jump", "fragmented"}


def _median(xs) -> float:
    return float(np.median(np.asarray(list(xs), dtype=np.float64))) if len(xs) else 0.0


def frame_flags(stats: list[dict], fps: float, frame_size=None, params: dict | None = None) -> list[list[str]]:
    """프레임마다 적용된 규칙을 나열한다. 영상 크기가 없으면 가장자리 검사를 건너뛴다."""
    p = {**PARAMS, **(params or {})}
    n = len(stats)
    areas = np.array([float(s.get("area") or 0) for s in stats], dtype=np.float64)
    scores = [s.get("obj_score") for s in stats]
    seen = [i for i in range(n) if scores[i] is not None and scores[i] > 0]
    if not seen and all(s is None for s in scores):          # 점수 칸이 아예 없으면 마스크가 있는 프레임으로 대신한다
        seen = [i for i in range(n) if areas[i] > 0]
    a_med = _median(areas[seen]) if seen else 0.0
    win = max(1, int(round(p["window_s"] * fps)))
    flags: list[list[str]] = [[] for _ in range(n)]
    prev_c = None
    for i, s in enumerate(stats):
        area = areas[i]
        f = flags[i]
        score = scores[i]
        if (score is not None and score <= 0) or area < max(p["min_area_px"], p["min_area_frac"] * a_med):
            f.append("no_object")
        centroid = s.get("centroid")
        if area > 0:
            lo, hi = max(0, i - win), min(n, i + win + 1)
            neigh = np.concatenate([areas[lo:i], areas[i + 1:hi]])
            a_bar = _median(neigh) if len(neigh) else a_med
            ratio = area / a_bar if a_bar > 0 else None
            if ratio is not None and (ratio < p["jump_lo"] or ratio > p["jump_hi"]):
                f.append("area_jump")
            c2 = s.get("comp2_ratio")                      # 없으면(옛 기록) 이 규칙을 건너뛴다
            if c2 is not None and c2 < p["frag2_min"]:
                f.append("fragmented")
            box = s.get("box")
            if frame_size is not None and box is not None and ratio is not None and ratio < p["border_ratio"]:
                w, h = frame_size
                if box[0] <= 0 or box[1] <= 0 or box[2] >= w - 1 or box[3] >= h - 1:
                    f.append("border")
            rt = s.get("rt_iou")
            hd = s.get("hist_dist")
            moved = False
            if centroid is not None and prev_c is not None and box is not None:
                diag = float(np.hypot(box[2] - box[0], box[3] - box[1]))
                moved = diag > 0 and float(np.hypot(centroid[0] - prev_c[0], centroid[1] - prev_c[1])) > p["move_frac"] * diag
            if (rt is not None and rt < p["rt_iou_min"]) or (hd is not None and hd > p["hist_max"] and moved):
                f.append("identity")
        prev_c = centroid if centroid is not None else None
    return flags


def _pick_reason(flag_lists: Iterable[list[str]]) -> str:
    cnt = Counter(r for fl in flag_lists for r in fl)
    return max(cnt, key=lambda r: (cnt[r], -REASONS.index(r)))


def lost_intervals(flags: list[list[str]], params: dict | None = None) -> list[dict]:
    """걸린 프레임을 놓친 구간 `[{start, end, reason}]`(양 끝 포함)으로 묶는다.

    ① 이어진 걸린 프레임을 한 줄기로 → ② `area_jump` · `fragmented` 만 걸린 1프레임 줄기는 깜빡임으로 보고 뺀다 → ③ 줄기 사이가 2프레임 이하면 잇는다.
    `reason` = 구간 안에서 가장 많이 걸린 규칙(같으면 `REASONS` 의 앞쪽).
    """
    p = {**PARAMS, **(params or {})}
    idx = [i for i, f in enumerate(flags) if f]
    runs: list[list[int]] = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    kept = [r for r in runs if not (r[0] == r[1] and set(flags[r[0]]) <= BLINK_ONLY)]
    merged: list[list[int]] = []
    for r in kept:
        if merged and r[0] - merged[-1][1] - 1 <= p["bridge_gap"]:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return [{"start": a, "end": b, "reason": _pick_reason(flags[a:b + 1])} for a, b in merged]


def lost_rules(stats: list[dict], fps: float, frame_size=None, params: dict | None = None) -> tuple[list[list[str]], list[dict]]:
    """Return per-frame flags and the merged intervals where tracking was lost."""
    flags = frame_flags(stats, fps, frame_size, params)
    return flags, lost_intervals(flags, params)


def lost_severity(interval: dict, fps: float, params: dict | None = None) -> int:
    """Interpolate gaps up to 0.2 s. Longer gaps need the user's attention."""
    p = {**PARAMS, **(params or {})}
    return 1 if (interval["end"] - interval["start"] + 1) / fps <= p["lost_short_s"] + 1e-9 else 3


def identity_signals(frames: list[dict], params: dict | None = None) -> list[dict]:
    """신원 신호가 걸린 구간 `[{start, end, kinds}]`(양 끝 포함, 이어진 프레임을 한 구간으로).

    신호 = 색 분포 거리 `hist_dist` > 문턱(`hist_max` = 0.5) 또는 객체 점수 `obj_score` ≤ 0. 값이 없는(`None`) 프레임은 신호가 아니다.
    추적을 놓치거나 이 신호가 있을 때 왕복 추적으로 다른 사람을 따라갔는지 확인한다.
    """
    p = {**PARAMS, **(params or {})}
    runs: list[dict] = []
    for i, f in enumerate(frames):
        kinds = []
        hd, sc = f.get("hist_dist"), f.get("obj_score")
        if hd is not None and hd > p["hist_max"]:
            kinds.append("hist_dist")
        if sc is not None and sc <= 0:
            kinds.append("obj_score")
        if not kinds:
            continue
        if runs and runs[-1]["end"] == i - 1:
            runs[-1]["end"] = i
            runs[-1]["kinds"] = sorted(set(runs[-1]["kinds"]) | set(kinds))
        else:
            runs.append({"start": i, "end": i, "kinds": sorted(kinds)})
    return runs


def lost_ends_only_short(lost: list[dict], n_frames: int, fps: float, params: dict | None = None) -> bool:
    """놓친 구간이 모두 클립의 **맨 앞(0 프레임) 또는 맨 뒤(마지막 프레임)에 붙어** 있고, 합쳐서 전체의 `lost_ends_ratio`(10%) 아래이며 `lost_ends_s`(0.5초) 아래면 참.
    사람이 가장자리에서 들어오거나 나가는 클립의 앞 · 뒤 몇 프레임을 놓친 것이라 다시 누르게 하지 않는다(그 구간 안을 눌렀어도). 가운데가 비었거나 합이 크면 거짓 — 지금처럼 묻는다."""
    p = {**PARAMS, **(params or {})}
    if not lost or n_frames <= 0:
        return False
    frames = sum(v["end"] - v["start"] + 1 for v in lost)
    if frames / n_frames >= p["lost_ends_ratio"] or frames / max(fps, 1e-9) >= p["lost_ends_s"]:
        return False
    return all(v["start"] <= 0 or v["end"] >= n_frames - 1 for v in lost)


def lost_summary(lost: list[dict], n_frames: int, fps: float, prompt_frame: int, params: dict | None = None) -> dict | None:
    """전체의 30% 초과, 또는 프롬프트 프레임이 놓친 구간에 들면 `needs_user: track_lost_too_much` 의 `data`. 아니면 `None`.
    예외: 놓침이 앞 · 뒤 끝에만 붙고 합쳐 짧으면(`lost_ends_only_short`) 묻지 않는다 — `track.json` 의 `lost`(`track_lost` 알림)로만 남는다.

    `suggest_frame` = 가장 긴 놓친 구간의 가운데(거기를 한 번 더 누르게).
    """
    p = {**PARAMS, **(params or {})}
    if not lost:
        return None
    frames = sum(v["end"] - v["start"] + 1 for v in lost)
    ratio = frames / max(1, n_frames)
    in_lost = any(v["start"] <= prompt_frame <= v["end"] for v in lost)
    if ratio <= p["lost_too_much"] and not in_lost:
        return None
    if lost_ends_only_short(lost, n_frames, fps, p):
        return None
    longest = max(lost, key=lambda v: v["end"] - v["start"])
    return {"lost_frames": frames, "lost_ratio": round(ratio, 4), "prompt_frame_in_lost": in_lost,
            "suggest_frame": (longest["start"] + longest["end"]) // 2, "lost": lost}


def mask_hist(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """마스크 안 HSV 8×8×4 히스토그램(합 1). 마스크가 비면 `None`."""
    m = mask.astype(np.uint8) if mask.dtype != np.uint8 else mask
    if not m.any():
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], (m > 0).astype(np.uint8), [8, 8, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    s = float(h.sum())
    return h / s if s > 0 else None


def bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def hist_dist_series(hists: list, prompt_frame: int, bad: list[bool], alpha: float | None = None) -> list:
    """프레임마다 기준 분포와의 바타차랴 거리. 기준 = **걸리지 않은 프레임**의 지수 평균(α = 0.1)이고, 프롬프트 프레임에서 앞으로 · 뒤로 퍼진다.

    `hists[i]` 가 `None`(마스크 빔)이면 `None`. `bad[i]` 인 프레임은 거리는 재되 기준을 갱신하지 않는다.
    """
    alpha = PARAMS["hist_alpha"] if alpha is None else alpha
    n = len(hists)
    out: list = [None] * n
    for order in (range(prompt_frame, n), range(prompt_frame - 1, -1, -1)):
        ref = hists[prompt_frame] if hists[prompt_frame] is not None else None
        for i in order:
            h = hists[i]
            if h is None:
                continue
            if ref is None:
                ref = h.copy()
            out[i] = round(bhattacharyya(h, ref), 4)
            if not bad[i]:
                ref = (1.0 - alpha) * ref + alpha * h
    return out


#: Rules that need no neighbouring frame, so a flag they raise during tracking already holds.
SETTLED_AT_ONCE = {"no_object", "fragmented"}


def settled_losses(stats: list, lo: int, hi: int, n_frames: int, fps: float, frame_size=None,
                   params: dict | None = None) -> list[dict]:
    """Lost intervals that are already certain while frames `lo`..`hi` of `n_frames` are tracked.

    Only flags the full check can never take back are counted. A missing object (no score, or under
    the absolute minimum area) and a broken up mask count at once. Area jumps and border cuts count
    where the window around the frame is complete. Colour and round trip identity checks come
    later and only add flags.
    """
    p = {**PARAMS, **(params or {}), "min_area_frac": 0.0}     # the median area is not known yet
    window = max(1, int(round(p["window_s"] * fps)))
    flags = frame_flags(stats[lo:hi + 1], fps, frame_size, p)
    for i in range(lo, hi + 1):
        if (lo and i - window < lo) or (hi < n_frames - 1 and i + window > hi):
            flags[i - lo] = [rule for rule in flags[i - lo] if rule in SETTLED_AT_ONCE]
    return [{**v, "start": v["start"] + lo, "end": v["end"] + lo} for v in lost_intervals(flags, p)]


def analyze(res: dict, hists: list, fps: float, params: dict | None = None) -> dict:
    """추적 결과(`res`)와 프레임별 색 분포로 `hist_dist` · `flags` · `lost` 를 채운다. 돌려주는 값 = `track.json` 에 들어갈 `frames` · `lost` · `prompt_frame`."""
    frames = [dict(s) for s in res["frames"]]
    size = (res["width"], res["height"])
    flags0, _ = lost_rules(frames, fps, size, params)          # 1차: 색 분포 없이 → 기준 갱신에서 뺄 프레임
    dist = hist_dist_series(hists, int(res["prompt_frame"]), [bool(f) for f in flags0])
    for s, d in zip(frames, dist):
        s["hist_dist"] = d
    flags, lost = lost_rules(frames, fps, size, params)
    for s, f in zip(frames, flags):
        s["flags"] = f
    return {"frames": frames, "lost": lost, "prompt_frame": int(res["prompt_frame"])}

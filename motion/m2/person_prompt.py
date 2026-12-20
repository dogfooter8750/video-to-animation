# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""누른 점을 품은 사람을 이 PC 의 MediaPipe 로 찾아, SAM 2 에 줄 점 여럿 + 상자를 만든다 (구현 13차 1.1절).

점 하나가 옷 한 조각만 칠하는 것을 누를 때 막는다. 사람의 관절이 몸 전체에 퍼져 있으므로 관절 몇 점을
'사람이다' 점으로, 관절 상자를 상자로 주면 SAM 2 가 한 조각이 아니라 사람 전체를 칠한다.

  find_person(img_bgr, click, runner)   누른 점을 품은 사람(여럿이면 몸통에 가장 가까운 사람) → `Person` 또는 `None`
  build_prompt(person, click, W, H)     `{points, labels, box, joints}` — 사용자가 누른 점은 늘 첫 점
  joints_prompt(kp2d, W, H, ...)        엔진 2D(COCO 17) 관절로 같은 것을 만든다(1.2절 — 스스로 다시 칠하기)

팔다리 끝(손목 · 발끝)의 점은 배경에 떨어지면 배경이 칠해져서 쓰지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kp2d import MP_OF_COCO, MediaPipeRunner, valid_box

VERSION = "person-prompt/1"
VIS_MIN = 0.5                 # 점으로 쓸 관절의 가시성
BOX_VIS_MIN = 0.3             # 상자를 만들 때 쓰는 관절의 가시성
BOX_MARGIN = 0.12             # 관절 상자를 키우는 비율(사람 높이 · 너비 각각)
#: 위쪽 여유(머리카락 · 모자 — 관절이 아니라 상자가 좁으면 잘린다) · 발목이 안 보일 때 아래 여유. **둘 다 `BOX_MARGIN` 과 같게 뒀다**(= 위 · 아래를 따로 늘리지 않는다):
TOP_ROOM = BOX_MARGIN
NO_ANKLE_EXTRA = BOX_MARGIN
CLICK_PAD = 0.08              # 누른 점이 사람 상자 안인지 볼 때 상자를 키우는 비율
EDGE_MARGIN = 0.01            # 화면 가장자리 1% 안의 관절은 점으로 안 쓴다
MIN_SEP = 0.07                # 점끼리 사람 높이의 7% 이상 떨어지게
NUM_POSES = 6                 # 이웃이 많은 영상에서 누른 사람을 놓치지 않게 넉넉히
#: 점으로 쓰는 몸 부분(MediaPipe 33점 번호): 머리(코) · 어깨 가운데 · 엉덩이 가운데 · 무릎 · 발목. 위치는 `_parts` 에서 만든다.
PARTS = ("head", "chest", "pelvis", "knee_l", "knee_r", "ankle_l", "ankle_r")


@dataclass
class Person:
    lm: np.ndarray        # [33,4] 화소 u, v, z, visibility
    box: list             # 믿을 만한 관절의 상자 [x0,y0,x1,y1](키우기 전)
    height: float
    torso_dist: float     # 누른 점에서 몸통 선분까지의 거리 ÷ 사람 높이


def _people(runner: MediaPipeRunner, img_bgr: np.ndarray) -> list[np.ndarray]:
    res = runner.pose_lm.detect(runner._image(img_bgr))
    H, W = img_bgr.shape[:2]
    out = []
    for person in res.pose_landmarks or []:
        a = np.zeros((33, 4))
        for j, p in enumerate(person):
            a[j] = (p.x * W, p.y * H, p.z * W, p.visibility if p.visibility is not None else 0.0)
        out.append(a)
    return out


def _bbox(lm: np.ndarray, vis_min: float = BOX_VIS_MIN):
    seen = lm[lm[:, 3] >= vis_min]
    if len(seen) < 4:
        return None
    return [float(seen[:, 0].min()), float(seen[:, 1].min()), float(seen[:, 0].max()), float(seen[:, 1].max())]


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-9 else float(np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def person_from_landmarks(lm: np.ndarray, click) -> Person | None:
    """33점 하나가 누른 점을 품은 사람이면 `Person`, 아니면 `None`. 품음 = 점이 관절 상자(`CLICK_PAD` 만큼 키움) 안."""
    bb = _bbox(lm)
    if bb is None:
        return None
    h = max(bb[3] - bb[1], 1.0)
    w = max(bb[2] - bb[0], 1.0)
    px, py = float(click[0]), float(click[1])
    if not (bb[0] - CLICK_PAD * w <= px <= bb[2] + CLICK_PAD * w and bb[1] - CLICK_PAD * h <= py <= bb[3] + CLICK_PAD * h):
        return None
    sh = lm[[11, 12]]
    hp = lm[[23, 24]]
    top = sh[sh[:, 3] >= BOX_VIS_MIN][:, :2].mean(axis=0) if (sh[:, 3] >= BOX_VIS_MIN).any() else sh[:, :2].mean(axis=0)
    bot = hp[hp[:, 3] >= BOX_VIS_MIN][:, :2].mean(axis=0) if (hp[:, 3] >= BOX_VIS_MIN).any() else hp[:, :2].mean(axis=0)
    d = _seg_dist(np.array([px, py]), top, bot) / h
    return Person(lm=lm, box=bb, height=h, torso_dist=float(d))


def find_person(img_bgr: np.ndarray, click, runner: MediaPipeRunner | None = None) -> Person | None:
    """누른 점 `click=(x, y)`(화소)를 품은 사람. 여럿이면 몸통 선분에 가장 가까운 사람. 못 찾으면 `None`(게임 캐릭터 · 가림 · 아주 작은 사람)."""
    own = runner is None
    runner = runner or MediaPipeRunner(with_hands=False, num_poses=NUM_POSES)
    try:
        found = [p for p in (person_from_landmarks(lm, click) for lm in _people(runner, img_bgr)) if p is not None]
    finally:
        if own:
            runner.close()
    if not found:
        return None
    return min(found, key=lambda p: p.torso_dist)


def _mid(lm: np.ndarray, a: int, b: int):
    pts = lm[[a, b]]
    ok = pts[:, 3] >= VIS_MIN
    if not ok.any():
        return None
    return pts[ok][:, :2].mean(axis=0), float(pts[ok][:, 3].min())


def _parts(lm: np.ndarray) -> dict:
    """점으로 쓸 몸 부분의 위치 `{이름: (x, y)}`(가시성이 모자란 것은 뺀다)."""
    out = {}
    if lm[0, 3] >= VIS_MIN:
        out["head"] = lm[0, :2]
    for name, (a, b) in {"chest": (11, 12), "pelvis": (23, 24)}.items():
        m = _mid(lm, a, b)
        if m is not None:
            out[name] = m[0]
    for name, j in (("knee_l", 25), ("knee_r", 26), ("ankle_l", 27), ("ankle_r", 28)):
        if lm[j, 3] >= VIS_MIN:
            out[name] = lm[j, :2]
    return out


def _inflate(box, W: int, H: int, ankles_seen: bool = True, margin: float = BOX_MARGIN) -> list:
    """관절 상자를 SAM 2 에 줄 상자로 키운다: 좌우 · 아래는 `margin`, 위는 `TOP_ROOM`(머리카락 · 모자), 발목이 안 보이면 아래를 `NO_ANKLE_EXTRA`. 화면 안으로 자른다."""
    x0, y0, x1, y1 = box
    mw, h = (x1 - x0) * margin, (y1 - y0)
    top = y0 - TOP_ROOM * h
    bottom = y1 + (margin if ankles_seen else NO_ANKLE_EXTRA) * h
    return [float(max(0.0, x0 - mw)), float(max(0.0, top)), float(min(W - 1.0, x1 + mw)), float(min(H - 1.0, bottom))]


def select_points(parts: dict, click, height: float, W: int, H: int, use: tuple = PARTS) -> list:
    """`parts` 가운데 `use` 에 든 것을 화면 안(가장자리 1% 밖)이고 앞 점들과 `MIN_SEP · height` 이상 떨어진 것만 차례로 고른다. 누른 점이 먼저다."""
    pts = [[float(click[0]), float(click[1])]]
    for name in use:
        p = parts.get(name)
        if p is None:
            continue
        x, y = float(p[0]), float(p[1])
        if not (EDGE_MARGIN * W <= x <= (1 - EDGE_MARGIN) * W and EDGE_MARGIN * H <= y <= (1 - EDGE_MARGIN) * H):
            continue
        if all(np.hypot(x - q[0], y - q[1]) >= MIN_SEP * height for q in pts):
            pts.append([x, y])
    return pts


def build_prompt(person: Person, click, W: int, H: int, use: tuple = PARTS, with_box: bool = True) -> dict:
    """사람 하나로 SAM 2 에 줄 `{points, labels, box}`. 사용자가 누른 점은 늘 첫 점이다."""
    pts = select_points(_parts(person.lm), click, person.height, W, H, use)
    ankles_seen = bool((person.lm[[27, 28], 3] >= VIS_MIN).any())
    return {"points": pts, "labels": [1] * len(pts), "box": _inflate(person.box, W, H, ankles_seen) if with_box else None}


# ---------------------------------------------------------------------------
# 엔진 관절로(1.2절 — 스스로 다시 칠하기)
# ---------------------------------------------------------------------------
#: COCO 17 번호: 코 0 · 어깨 5 6 · 엉덩이 11 12 · 무릎 13 14 · 발목 15 16 → 위 PARTS 와 같은 부분(엔진 2D 가 COCO 17 이라 손목 · 팔꿈치는 안 쓴다)
def joints_parts(kp2d: np.ndarray, W: int, H: int, conf=None) -> dict:
    """엔진 2D(`[17,2]` 또는 `[17,3]`)로 점으로 쓸 부분의 위치. 화면 밖 관절은 뺀다."""
    kp = np.asarray(kp2d, dtype=np.float64)[:, :2]
    ok = np.isfinite(kp).all(axis=1) & (kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)
    if conf is not None:
        ok &= np.asarray(conf, dtype=np.float64) >= VIS_MIN

    def mid(a, b):
        sel = [j for j in (a, b) if ok[j]]
        return kp[sel].mean(axis=0) if sel else None

    out = {}
    if ok[0]:
        out["head"] = kp[0]
    for name, (a, b) in {"chest": (5, 6), "pelvis": (11, 12)}.items():
        m = mid(a, b)
        if m is not None:
            out[name] = m
    for name, j in (("knee_l", 13), ("knee_r", 14), ("ankle_l", 15), ("ankle_r", 16)):
        if ok[j]:
            out[name] = kp[j]
    return out


def joints_prompt(kp2d: np.ndarray, W: int, H: int, click=None, use: tuple = PARTS, conf=None) -> dict | None:
    """엔진 관절로 만든 `{points, labels, box}`. 관절이 `MIN_POINTS` 개 아래면 `None`. `click` 이 있으면 첫 점으로 넣는다."""
    kp = np.asarray(kp2d, dtype=np.float64)[:, :2]
    ok = np.isfinite(kp).all(axis=1) & (kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)
    if conf is not None:
        ok &= np.asarray(conf, dtype=np.float64) >= VIS_MIN
    if ok.sum() < 6:
        return None
    seen = kp[ok]
    box = [float(seen[:, 0].min()), float(seen[:, 1].min()), float(seen[:, 0].max()), float(seen[:, 1].max())]
    height = max(box[3] - box[1], 1.0)
    parts = joints_parts(kp, W, H, conf)
    if click is None:
        first = next((n for n in ("chest", "pelvis", "head") if n in parts), None)
        if first is None:
            return None
        click = parts.pop(first)
    pts = select_points(parts, click, height, W, H, use)
    return {"points": pts, "labels": [1] * len(pts), "box": _inflate(box, W, H, bool(ok[[15, 16]].any()))}


__all__ = ["Person", "find_person", "build_prompt", "joints_prompt", "select_points", "person_from_landmarks", "VERSION", "valid_box", "MP_OF_COCO"]

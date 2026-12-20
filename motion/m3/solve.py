# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""풀이 묶기 (T22). 엔진 기술 설계 5절 전체 · 2.5절(`refined.json` + `refined.npz`) · `m3/solve-log.json`.

실행 차례(5절 첫머리): (가) 좌우 뒤바뀜 · 튀는 프레임 → (다) 카메라 → (나) 회전 평활 → (라) 바닥 1차 → (마) 접지 → (라) 바닥 2차 → (바) 이동 경로 →
(사) 발 고정 IK → (아) 손 · 무기 → 마무리.

두 입구
  - `solve(job)`                      전부 돈다(단계 `m3.solve`).
  - `reconstrain(job, base, overrides)` (마) ~ (아)만 다시 돈다 — M4 가 자세 · 접지 · 칼을 고친 뒤 부른다. 카메라 · 바닥 · 평활은 다시 하지 않는다.
  - `solve_clip(draft, …)`            작업 폴더 없이 배열만으로 같은 일을 한다(합성 동작 시험이 쓴다).

카메라(`camera_motion.solve_camera`)와 칼 · 두 손(`blade.sword_directions` · `hands.apply_sword` · `hands.two_hand`)은 D2 의 함수다. 없으면(`Hooks` 의 해당 자리가 `None`)
그 단계를 건너뛰고 `solve-log` 에 `skipped` 로 적는다(카메라가 건너뛰어지면 `assumed_static`, 칼은 `present = false`).

풀이기는 MediaPipe 값을 먹지 않는다. 한 군데만 예외로 **표시만** 한다: 고정 구간의 MediaPipe 발 점이 상자 높이의 4% 넘게 움직이면 `contact_doubt`(5.5절).
"""
from __future__ import annotations

import copy
from pathlib import Path
import importlib
import json
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import camera as cam
from ..core import filters as F
from ..core import rot as R
from ..core import skeleton as sk
from .. import mhr_table
from ..io import inputs_hash, read_json, read_npz, write_json, write_npz
from . import contacts as C
from . import continuity
from . import body_floor as BF
from . import floor as FL
from . import footik as FI
from . import ground as GR
from . import outliers as O
from . import smooth as SM
from . import swap as SW
from . import trajectory as TJ

SCHEMA = "refined/1"
STAGE = "m3.solve"
#: 개정 2(2부) `observed_points` 의 출발값
OBS_DEFAULTS = {"edge_px": 2.0, "band_frac": 0.03, "min_run": 3}


class SolveError(Exception):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
def default_params() -> dict:
    """모든 단계의 출발값 묶음(`refined.json` 의 `solver` 칸에 그대로 적힌다)."""
    return {
        "continuity": True,
        "temporal_finish": True,
        "swap": dict(SW.DEFAULTS),
        "outliers": dict(O.DEFAULTS),
        "smooth": SM.default_params(),
        "floor": dict(FL.DEFAULTS),
        "ground": dict(GR.DEFAULTS),
        "body_floor": dict(BF.DEFAULTS),
        "contacts": dict(C.DEFAULTS),
        "trajectory": dict(TJ.DEFAULTS),
        "footik": dict(FI.DEFAULTS),
        "frame_weight": {"floor": 0.2, "gain": 0.8, "w_floor_min": 0.5},
        # 평활 · 뿌리는 초안과, 발 고정은 접지 프레임의 경로와, 손은 발 고정 뒤의 화면 겹침과 견준다.
        "invariant": {"enabled": True, "mode": "steps", "noise_mult": 2.5, "noise_floor_cap": 0.05,
                      "tol": 1e-6, "tol_root": 0.02, "tol_pose": 0.02, "tol_ik": 0.03, "tol_hands": 0.02,
                      "intervals": True, "tol_leg": 0.10, "leg_min_frames": 3},
        # 개정 1: 칼 믿음이 sword_apply_min 보다 낮은 프레임은 손목에 싣지 않는다(= blade 의 low_conf). sword_apply_min_s 보다 짧은 끊김은 잇고 짧은 토막은 뺀다
        "hands": {"sword_apply_min": 0.4, "sword_apply_min_s": 0.2},
        # 개정 2(2부): 유효 프레임의 q_mask(엔진 2D 가 사람 칠 안에 든 몫) 중앙값이 이보다 낮으면 '엔진이 아니라 칠이 틀렸다'로 본다 — 칠을 믿지 않고 푼다(`mask_trust`)
        "mask": {"suspect_median": 0.5},
        # 개정 2(2부): 보이는가(`observed_points`) — 추적 상자가 화면 변에 닿았다고 보는 거리(px) · 그 변의 띠 너비(짧은 변의 몫) · 이보다 짧은 '보임' 토막은 안 보임으로 잇는다(프레임)
        "observed": dict(OBS_DEFAULTS),
    }


def merge_params(params=None) -> dict:
    p = default_params()
    for k, v in (params or {}).items():
        if k == "smooth":
            p["smooth"] = SM.merge_params(v)
        elif k in p and isinstance(v, dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


# ---------------------------------------------------------------------------
# 입력 · 출력 꾸러미
# ---------------------------------------------------------------------------
@dataclass
class DraftIn:
    """`draft`(2.4절)에서 풀이기가 읽는 것. 합성 `Draft` · 딕셔너리 · 작업 폴더에서 만든다."""
    n: int
    fps: float
    f: float
    cx: float
    cy: float
    rot_c: np.ndarray
    root_c: np.ndarray
    kp3d_c: np.ndarray
    q_mask: np.ndarray
    q_size: np.ndarray
    hand_valid: np.ndarray
    valid: np.ndarray
    aux_names: list
    k: float = 1.0
    engine: dict = field(default_factory=dict)
    focal_mode: str = "diag"
    kp2d_e: object = None                  # [N,17,2] 엔진이 낸 자기 2D(COCO 17, 화소). 개정 1: 경로 풀이의 자료 항 · 자기 점검에 쓴다(없으면 None)
    mask_suspect: bool = False             # 개정 2(2부): `draft.json` 의 `quality.mask_suspect`(추론 쪽이 '사람 칠이 조각이다'로 표시한 클립)

    @property
    def K(self) -> np.ndarray:
        return cam.make_K(self.f, self.cx, self.cy)

    def view(self, rot_c=None, root_c=None, kp3d_c=None) -> dict:
        """칼 · 손 함수에 건네는 읽기용 모양(`kp3d_c` 는 좌우 고침을 거친 값)."""
        return {"fps": self.fps, "rot_c": self.rot_c if rot_c is None else rot_c, "root_c": self.root_c if root_c is None else root_c,
                "kp3d_c": self.kp3d_c if kp3d_c is None else kp3d_c, "hand_valid": self.hand_valid, "valid": self.valid, "aux_names": self.aux_names}


def draft_in(obj, fps=None, k=None) -> DraftIn:
    """합성 `Draft` · 딕셔너리 · `DraftIn` 을 `DraftIn` 으로."""
    if isinstance(obj, DraftIn):
        return obj
    get = (lambda a, d=None: obj.get(a, d)) if isinstance(obj, dict) else (lambda a, d=None: getattr(obj, a, d))
    camera = get("camera")
    return DraftIn(
        n=int(np.asarray(get("rot_c")).shape[0]), fps=float(fps if fps is not None else get("fps")), f=float(camera["f"]), cx=float(camera["cx"]), cy=float(camera["cy"]),
        rot_c=np.asarray(get("rot_c"), dtype=np.float64), root_c=np.asarray(get("root_c"), dtype=np.float64),
        kp3d_c=np.asarray(get("kp3d_c"), dtype=np.float64), q_mask=np.asarray(get("q_mask"), dtype=np.float64),
        q_size=np.asarray(get("q_size"), dtype=np.float64), hand_valid=np.asarray(get("hand_valid"), dtype=bool),
        valid=np.asarray(get("valid"), dtype=bool), aux_names=list(get("aux_names")), k=float(1.0 if k is None else k),
        focal_mode=str(camera.get("focal_mode", "diag")),
        kp2d_e=None if get("kp2d_e") is None else np.asarray(get("kp2d_e"), dtype=np.float64),
        mask_suspect=bool(get("mask_suspect", False) or False))


def load_draft(job) -> DraftIn:
    """작업 폴더의 `m2/draft.json` · `draft.npz` · `clip.json`(fps)."""
    dj = read_json(job.path("m2", "draft.json"), schema="draft/1")
    dz = read_npz(job.path("m2", "draft.npz"))
    clip = read_json(job.path("clip.json"), schema="clip/1")
    c = dj["camera"]
    return DraftIn(
        n=int(dz["rot_c"].shape[0]), fps=clip["fps"]["num"] / clip["fps"]["den"], f=float(c["f"]), cx=float(c["cx"]), cy=float(c["cy"]),
        rot_c=dz["rot_c"].astype(np.float64), root_c=dz["root_c"].astype(np.float64), kp3d_c=dz["kp3d_c"].astype(np.float64),
        q_mask=dz["q_mask"].astype(np.float64), q_size=dz["q_size"].astype(np.float64), hand_valid=dz["hand_valid"].astype(bool),
        valid=dz["valid"].astype(bool), aux_names=list(dj["aux_names"]), k=float((dj.get("scale") or {}).get("k_median", 1.0)),
        engine=dj.get("engine", {}), focal_mode=c.get("focal_mode", "diag"),
        kp2d_e=dz["kp2d_e"].astype(np.float64) if "kp2d_e" in dz else None,
        mask_suspect=bool((dj.get("quality") or {}).get("mask_suspect", False)))


@dataclass
class Refined:
    """`refined.json` + `refined.npz` + `solve-log`(2.5절). `arrays` 에는 `rot_w` `root_w` `T_wc` `grounded` `planted` `sword_dir_w` `sword_conf` `two_hand` 와
    다시 제약을 걸 때 쓰는 `root_hat_w`(엔진의 프레임별 위치, 세계) · `conf`(프레임 가중)가 있다."""
    meta: dict
    arrays: dict
    log: dict = field(default_factory=dict)
    ran: bool = True                      # 단계가 실제로 돌았나(입력이 같아 건너뛰면 False)

    @property
    def rot_w(self): return self.arrays["rot_w"]
    @property
    def root_w(self): return self.arrays["root_w"]
    @property
    def T_wc(self): return self.arrays["T_wc"]
    @property
    def n(self) -> int: return int(self.arrays["rot_w"].shape[0])

    def save(self, folder) -> list:
        from pathlib import Path
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        write_npz(folder / "refined.npz", **self.arrays)
        write_json(folder / "refined.json", self.meta, indent=1)
        write_json(folder / "solve-log.json", self.log, indent=1)
        return [folder / "refined.json", folder / "refined.npz", folder / "solve-log.json"]


def load_refined(job) -> Refined:
    meta = read_json(job.path("m3", "refined.json"), schema=SCHEMA)
    arrays = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in read_npz(job.path("m3", "refined.npz")).items()}
    if "ground_z" not in arrays:
        arrays["ground_z"] = np.zeros(len(arrays["root_w"]))
    lp = job.path("m3", "solve-log.json")
    return Refined(meta=meta, arrays=arrays, log=read_json(lp) if lp.is_file() else {})


# ---------------------------------------------------------------------------
# D2 함수 연결
# ---------------------------------------------------------------------------
@dataclass
class Hooks:
    """D2 의 함수를 잇는 자리. `None` 이면 그 단계를 건너뛴다.

    - `camera(job) -> (R_0i[N,3,3], mode, log)`                       (T16 `camera_motion.solve_camera`)
    - `sword(draft_view, cam, rot_w, root_w, info) -> (dir_w, conf, length)`  (T21 `blade.sword_directions` 를 감싼 것 — `cam = {T_wc, K, static}`)
    - `apply_sword(Tg, rot_w, dir_w, conf) -> rot_w`                  (T21 `hands.apply_sword`)
    - `two_hand(Tg, rot_w, heads, hand_valid, fps, screen, info) -> (rot_w, weight)`  (T21 `hands.two_hand` — `screen` 은 아래)
    - `screen_distance(K, T_wc, heads, Tg) -> dist_px[N]`              (T21 `hands.screen_distance` — 두 손목의 화소 거리)

    `screen = {"dist_px": [N], "box_h": [N]}` 은 엔진 손이 무효인 프레임의 화면 거리 대용이다. **추적 결과(`m1/track.json`)가 있는 작업만** 넘긴다
    (`box_h` = 프레임별 사람 상자 높이, 상자가 없는 프레임은 NaN → 그 프레임은 3D 거리를 그대로 쓴다). 없으면 `screen = None`.
    """
    camera: object = None
    sword: object = None
    apply_sword: object = None
    two_hand: object = None
    screen_distance: object = None


def default_hooks(job=None) -> Hooks:
    """D2 의 모듈이 있으면 잇는다(없으면 그 자리는 `None`)."""
    hk = Hooks()
    try:
        cm = importlib.import_module("motion.m3.camera_motion")
        hk.camera = cm.solve_camera
    except Exception:
        pass
    try:
        bl = importlib.import_module("motion.m3.blade")
        hd = importlib.import_module("motion.m3.hands")

        def sword(draft_view, cam_, rot_w, root_w, info, _job=job):
            return bl.sword_directions(_job, draft_view, cam_, rot_w, root_w, Tg=sk.load_target(), info=info)

        def two_hand(Tg, rot_w, heads, hand_valid, fps, screen, info):
            return hd.two_hand(Tg, rot_w, heads, hand_valid, fps, screen=screen, info=info)

        hk.sword, hk.apply_sword, hk.two_hand, hk.screen_distance = sword, hd.apply_sword, two_hand, hd.screen_distance
    except Exception:
        pass
    return hk


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def frame_weight(d: DraftIn, p: dict, q_mask=None) -> np.ndarray:
    """`w[i] = valid · clip(0.2 + 0.8·q_mask·q_size, 0.2, 1)`(4.2절). `q_mask` 를 주면 초안의 것 대신 쓴다(칠이 의심스러운 클립은 1 — `mask_trust`)."""
    fw = p["frame_weight"]
    qm = d.q_mask if q_mask is None else np.asarray(q_mask, dtype=np.float64)
    return d.valid.astype(np.float64) * np.clip(fw["floor"] + fw["gain"] * qm * d.q_size, fw["floor"], 1.0)


def mask_trust(d: DraftIn, params=None, q_mask_min: float = 0.3) -> dict:
    """사람 칠을 믿을 수 있는가(개정 2 · 2부). **프레임 대부분이 한꺼번에 '칠 밖'이면 엔진이 아니라 칠이 틀린 것이다.**

    `q_mask[i]` = 그 프레임의 엔진 2D 가 사람 칠 안에 든 몫. 판정: `suspect = draft.mask_suspect 또는 median(q_mask[valid]) < suspect_median(0.5)`.
    의심스러우면 풀이는 `q_mask` 를 쓰는 판정(빈 프레임 · 프레임 가중)에서 그것을 1 로 본다 — 엔진을 버리지 않는다. 빈 프레임으로 남는 것은 엔진 결과가 없는 프레임
    (`valid = false`)과 뼈가 한꺼번에 튄 프레임, 그리고 **칠이 멀쩡한 클립에서** 몇 프레임만 칠 밖(`q_mask < 0.3`)인 것이다.
    돌려주는 값 `{suspect, reason(q_mask_median｜draft_flag｜None), q_mask_median, valid_frames, low_frames(q_mask < 0.3 인 유효 프레임 — 의심스럽지 않았다면 버렸을 것), q_mask(쓸 값 [N])}`.
    """
    pm = dict({"suspect_median": 0.5}, **(params or {}))
    q = np.asarray(d.q_mask, dtype=np.float64)
    v = np.asarray(d.valid, dtype=bool)
    med = float(np.median(q[v])) if v.any() else float("nan")
    low = int((q[v] < q_mask_min).sum()) if v.any() else 0
    reason = "draft_flag" if getattr(d, "mask_suspect", False) else ("q_mask_median" if (v.any() and med < float(pm["suspect_median"])) else None)
    return {"suspect": reason is not None, "reason": reason, "q_mask_median": med, "valid_frames": int(v.sum()), "low_frames": low,
            "q_mask": np.ones_like(q) if reason is not None else q}


def _close_short(ok, min_run: int):
    """보임 마스크 `ok[N]` 에서 양쪽이 안 보임인 짧은(`min_run` 프레임 미만) 보임 토막을 안 보임으로 잇는다 — 화면 가장자리에서 깜빡이는 관절."""
    ok = np.asarray(ok, dtype=bool).copy()
    n = len(ok)
    for a, b in F.mask_to_intervals(ok):
        if (b - a + 1) < min_run and a > 0 and b < n - 1:
            ok[a:b + 1] = False
    return ok


def observed_points(kp2d, size, foot_uv=None, box=None, valid=None, params=None) -> dict:
    """**보이는가**를 관절마다 · 프레임마다 정한다(개정 2 · 2부). 엔진은 화면 밖으로 잘린 팔다리를 지어낸다.

    안 보인다 = ① 엔진 2D 가 화면 밖이다  또는  ② 추적 상자가 화면의 그 변에 닿아 있고(`edge_px` 안) 엔진 2D 가 그 변에서 `band_frac × 짧은 변` 안의 띠에 있다
    (경계에 몰려 있는 관절).
    발: 발목이 안 보이거나 엔진 발 점 셋(뒤꿈치 · 엄지 · 새끼발가락)이 모두 화면 밖이면 안 보이는 발(발 점 하나만 걸친 발은 보이는 발이다).
    받는 값: `kp2d[N,17,2]`(COCO 17, 화소) · `size = (W, H)` · `foot_uv[N,2,3,2]`(왼 · 오른 발 점 셋의 화소 — 없으면 발목만 본다) · `box[N,4]`(추적 상자 `x0 y0 x1 y1`,
    NaN = 없음 — 없으면 ①만 본다). `valid` 가 거짓인 프레임(엔진 결과가 없어 이웃으로 채워진다)은 가장 가까운 유효 프레임의 판정을 따른다.
    돌려주는 값: `{"pt": bool[N,17], "foot": bool[N,2]}` — 참 = 보인다.
    """
    pp = dict(OBS_DEFAULTS, **(params or {}))
    kp = np.asarray(kp2d, dtype=np.float64)
    W, H = float(size[0]), float(size[1])
    with np.errstate(invalid="ignore"):
        x, y = kp[..., 0], kp[..., 1]
        off = (x < 0) | (x > W - 1) | (y < 0) | (y > H - 1)
        if box is not None:
            b = np.asarray(box, dtype=np.float64)
            e, band = float(pp["edge_px"]), float(pp["band_frac"]) * min(W, H)
            touch = np.stack([b[:, 0] <= e, b[:, 1] <= e, b[:, 2] >= W - 1 - e, b[:, 3] >= H - 1 - e], axis=1) & np.isfinite(b).all(axis=1)[:, None]   # 왼 · 위 · 오른 · 아래
            near = np.stack([x < band, y < band, x > W - 1 - band, y > H - 1 - band], axis=-1)                                                        # [N,17,4]
            off = off | (near & touch[:, None, :]).any(axis=-1)
        pt = ~off
        foot = pt[:, [15, 16]].copy()
        if foot_uv is not None:
            fu = np.asarray(foot_uv, dtype=np.float64)
            f_off = (fu[..., 0] < 0) | (fu[..., 0] > W - 1) | (fu[..., 1] < 0) | (fu[..., 1] > H - 1)                                                # [N,2,3]
            foot = foot & ~f_off.all(axis=-1)
    if valid is not None:
        # 엔진 결과가 없는 프레임은 이웃으로 채워진다 — 보임도 가장 가까운 유효 프레임의 것을 따른다(유효 프레임이 없으면 모두 보임)
        v = np.asarray(valid, dtype=bool)
        idx = np.flatnonzero(v)
        if len(idx) and not v.all():
            near_i = idx[np.argmin(np.abs(np.arange(len(v))[:, None] - idx[None, :]), axis=1)]
            pt, foot = pt[near_i], foot[near_i]
        elif not len(idx):
            pt[:], foot[:] = True, True
    m = int(pp["min_run"])
    for j in range(pt.shape[1]):
        pt[:, j] = _close_short(pt[:, j], m)
    for k in range(2):
        foot[:, k] = _close_short(foot[:, k], m) & pt[:, 15 + k]
    return {"pt": pt, "foot": foot}


_UNOBS_PARTS = (("footL", "foot", 0), ("footR", "foot", 1), ("kneeL", "pt", 13), ("kneeR", "pt", 14), ("elbowL", "pt", 7), ("elbowR", "pt", 8), ("wristL", "pt", 9), ("wristR", "pt", 10),
                ("shoulderL", "pt", 5), ("shoulderR", "pt", 6), ("hipL", "pt", 11), ("hipR", "pt", 12))


def unobserved_doc(seen: dict, valid) -> dict:
    """`refined.json` 의 `unobserved` 칸(개정 2 · 2부): 화면에 안 보여 엔진이 어림한 몫과 구간.

    `{"legs": 몫, "arms": 몫, "feet": {"L": 몫, "R": 몫}, "ranges": {"footL": [[a, b], …], "kneeL": …, "wristR": …}}` — 몫은 유효 프레임에서 잰다:
    `legs` = 무릎 · 발목 네 점 가운데 안 보이는 몫, `arms` = 팔꿈치 · 손목 네 점, `feet` = 그 발이 안 보이는 프레임의 몫. 다 보이면 몫은 0 · 구간은 빈 목록."""
    pt, foot = np.asarray(seen["pt"], dtype=bool), np.asarray(seen["foot"], dtype=bool)
    v = np.asarray(valid, dtype=bool)
    nv = max(int(v.sum()), 1)
    legs_ok = np.concatenate([pt[:, [13, 14]], foot], axis=1)
    doc = {"legs": float((~legs_ok[v]).mean()) if v.any() else 0.0, "arms": float((~pt[v][:, [7, 8, 9, 10]]).mean()) if v.any() else 0.0,
           "feet": {f_: float((~foot[v, k]).sum() / nv) for k, f_ in enumerate("LR")}, "ranges": {}}
    for name, kind, j in _UNOBS_PARTS:
        col = foot[:, j] if kind == "foot" else pt[:, j]
        runs = [[int(a), int(b)] for a, b in F.mask_to_intervals(~col)]
        if runs:
            doc["ranges"][name] = runs
    return doc


def _lowest_seen(sole0, u0, frames, foot_ok):
    """프레임마다 **보이는 발**의 발바닥 점(뒤꿈치 · 발볼 · 발끝) 가운데 가장 낮은 점 하나(바닥 1차의 후보). 보이는 발이 없는 프레임은 뺀다."""
    pts = np.stack([sole0["heel"], sole0["ball"], sole0["toe"]], axis=1)                 # [N,3,2,3]
    n = pts.shape[0]
    hgt = np.where(np.asarray(foot_ok, dtype=bool)[:, None, :], pts @ np.asarray(u0, dtype=np.float64), np.inf).reshape(n, 6)
    k = np.argmin(hgt, axis=1)
    sel = np.asarray(frames, dtype=bool) & np.asarray(foot_ok, dtype=bool).any(axis=1)
    return pts.reshape(n, 6, 3)[np.arange(n), k][sel]


def _drop_unobserved_contacts(ct: C.Contacts, foot_ok, fps, pc, valid=None) -> C.Contacts:
    """안 보이는 발에서는 접지를 판정하지 않는다(개정 2 · 2부): 그 (프레임 · 발)의 닿음 · 고정을 끄고 구간을 보이는 토막으로 자른다.
    공중 구간은 '보이는 발이 모두 떴을 때'만 — 안 보이는 발은 떴다고 보지 않는다(모른다)."""
    ok = np.asarray(foot_ok, dtype=bool)
    g2, pl2 = ct.grounded & ok, ct.planted & ok
    iv = {}
    for k, f_ in enumerate("LR"):
        rows = []
        for r_ in ct.intervals[f_]:
            a, b = int(r_["start"]), int(r_["end"])
            for s_, e_ in F.mask_to_intervals(ok[a:b + 1, k]):
                rows.append(dict(r_, start=a + int(s_), end=a + int(e_)))
        iv[f_] = rows
    known = ok if valid is None else ok & np.asarray(valid, dtype=bool)[:, None]             # 엔진 결과가 없는 프레임도 '떴다'의 근거가 아니다
    out = C.Contacts(grounded=g2, planted=pl2, intervals=iv, air=C.air_segments(g2 | ~known, fps, pc["air_min_s"]), h=ct.h, v=ct.v, overridden=ct.overridden)
    out.info = dict(getattr(ct, "info", None) or {})
    return out


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _world_from_cam0(R_wc0, t0, rot0, root0):
    """0번 카메라 좌표의 회전 · 위치를 세계로: `(rot_w, p_hat)`."""
    Rm = R.mat_from_quat(rot0)
    rot_w = R.quat_from_mat(np.einsum("ij,nbjk->nbik", R_wc0, Rm))
    return R.hemisphere(rot_w), root0 @ R_wc0.T + t0


def _camera_arrays(R_wc0, t0, R_0i):
    n = len(R_0i)
    T_wc = np.zeros((n, 4, 4))
    T_wc[:, :3, :3] = np.einsum("ij,njk->nik", R_wc0, R_0i)
    T_wc[:, :3, 3] = t0
    T_wc[:, 3, 3] = 1.0
    return T_wc


def _sole_c0(sole_w, R_wc0, t0):
    return {k: (v - t0) @ R_wc0 for k, v in sole_w.items()}               # R_wc0ᵀ (X − t0)


def _intervals_doc(ct: C.Contacts) -> dict:
    return {f: [dict(r) for r in ct.intervals[f]] for f in "LR"}


def contact_doubt(kp2d: dict, intervals: dict, box_h: float, frac: float = 0.04) -> list:
    """5.5절 채점용 의심 표시(**표시만**): 고정 구간 안 MediaPipe 발 점(발목 · 뒤꿈치 · 발끝)이 상자 높이의 `frac` 넘게 움직이면 `contact_doubt`(심각도 2)."""
    out = []
    try:
        frames = {int(fr["i"]): fr["lm"] for fr in kp2d["sets"]["mp33"]["frames"]}
    except (KeyError, TypeError):
        return out
    idx = {"L": (27, 29, 31), "R": (28, 30, 32)}
    for side in "LR":
        for row in intervals.get(side, []):
            if row.get("kind") != "planted":
                continue
            a, b = int(row["start"]), int(row["end"])
            worst = 0.0
            for j in idx[side]:
                pts = [frames[i][j][:2] for i in range(a, b + 1) if frames.get(i) is not None and frames[i][j][3] >= 0.5]
                if len(pts) >= 3:
                    pts = np.asarray(pts, dtype=np.float64)
                    worst = max(worst, float(np.linalg.norm(pts - np.median(pts, axis=0), axis=1).max()))
            if box_h > 0 and worst > frac * box_h:
                out.append({"code": "contact_doubt", "range": [a, b], "severity": 2, "foot": side, "groups": ["foot" + side],
                            "detail": f"{side} 발 고정 구간 안에서 MediaPipe 발 점이 {worst:.1f}px 움직임(상자 높이 {box_h:.0f}px 의 {worst / box_h:.1%})"})
    return out


COCO_LR = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
NAMES12 = ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot")


def fix_kp2d(kp2d, flip_frames, leg_frames, arm_frames):
    """엔진 2D 의 좌우 이름을 (가)단계의 고침과 맞춘다: 깊이 거울 프레임은 모든 좌우 짝, 다리 맞바뀜은 무릎 · 발목, 팔 맞바뀜은 팔꿈치 · 손목."""
    if kp2d is None:
        return None
    out = np.array(kp2d, dtype=np.float64, copy=True)

    def swap(frames, pairs):
        fr = np.asarray(sorted(set(int(x) for x in frames)), dtype=np.int64)
        if len(fr):
            for a, b in pairs:
                tmp = out[fr, a].copy()
                out[fr, a] = out[fr, b]
                out[fr, b] = tmp

    swap(flip_frames, COCO_LR)
    swap(leg_frames, ((13, 14), (15, 16)))
    swap(arm_frames, ((7, 8), (9, 10)))
    return out


def aux_relative(kp3d_c, root_c, valid):
    """보조 점의 `Hips` 기준 위치 `[N,K,3]`(카메라 좌표). 엔진 결과가 없는 프레임은 앞뒤 값으로 잇는다(성분별 선형)."""
    rel = np.asarray(kp3d_c, dtype=np.float64) - np.asarray(root_c, dtype=np.float64)[:, None, :]
    ok = np.asarray(valid, dtype=bool)
    if ok.all() or not ok.any():
        return rel
    idx = np.arange(len(ok))
    out = rel.copy()
    flat = out.reshape(len(ok), -1)
    for c in range(flat.shape[1]):
        flat[~ok, c] = np.interp(idx[~ok], idx[ok], flat[ok, c])
    return flat.reshape(rel.shape)


def _reproj_errors(T, K, rot_c, root_c, kp2d, valid):
    ids = [T.idx[x] for x in NAMES12]
    uv = cam.project(K, sk.fk_heads(T, rot_c, root_c)[:, ids])
    ref = np.asarray(kp2d, dtype=np.float64)[:, 5:17]
    torso = np.linalg.norm(0.5 * (ref[:, 0] + ref[:, 1]) - 0.5 * (ref[:, 6] + ref[:, 7]), axis=-1)
    ok = np.asarray(valid, dtype=bool) & (np.abs(ref).sum(axis=(1, 2)) > 0) & (torso > 2.0)
    return np.linalg.norm(uv - ref, axis=-1), torso, ok


def reproj_points(T, K, rot_c, root_c, kp2d, valid, point_mask=None):
    """프레임별 12점의 화면 거리 / 엔진 몸통 길이. 잴 수 없는 점은 NaN."""
    dist, torso, ok = _reproj_errors(T, K, rot_c, root_c, kp2d, valid)
    points = np.full(dist.shape, np.nan)
    points[ok] = dist[ok] / torso[ok, None]
    if point_mask is not None:
        points[~np.asarray(point_mask, dtype=bool)] = np.nan
    return points


def reproj_self(T, K, rot_c, root_c, kp2d, valid, point_mask=None) -> dict:
    """엔진 자기 2D 화면 거리의 프레임별 평균과 유효 프레임 평균."""
    dist, torso, ok = _reproj_errors(T, K, rot_c, root_c, kp2d, valid)
    per = np.full(len(dist), np.nan)
    if point_mask is None:
        per[ok] = dist[ok].mean(axis=1) / torso[ok]
    else:
        mask = np.asarray(point_mask, bool)
        ok &= mask.any(axis=1)
        # 예전 클립 자와 같이 투영할 수 없는 관절이 있으면 프레임 평균도 NaN이다.
        per[ok] = (dist[ok] * mask[ok]).sum(axis=1) / mask[ok].sum(axis=1) / torso[ok]
    return {"mean": float(np.nanmean(per)) if ok.any() else float("nan"), "per_frame": per, "frames": int(ok.sum())}


#: 덧칠한 묶음 이름 → 자(12점: 어깨 · 팔꿈치 · 손목 · 엉덩이 · 무릎 · 발목, 왼 오른 차례)에서 빼는 점
TOUCH_GROUPS = {"leg_L": (8, 10), "leg_R": (9, 11), "arm_L": (2, 4), "arm_R": (3, 5), "legs": (8, 9, 10, 11), "arms": (2, 3, 4, 5),
                "all": tuple(range(12)),
                # R1.9: 7.2절의 묶음 이름도 그대로 받는다(골반 · 척추는 온몸, 머리 · 접지는 12점에 없다)
                "root": tuple(range(12)), "spine": tuple(range(12)), "head": (), "contacts": (),
                "armL": (2, 4), "armR": (3, 5), "handL": (2, 4), "handR": (3, 5), "sword": (3, 5),
                "legL": (8, 10), "legR": (9, 11), "footL": (8, 10), "footR": (9, 11)}
#: '고칠 곳'이 말하는 묶음(7.2절 이름) — 코드로 정해지는 것. 발 · 다리는 `foot` 칸(또는 `detail` 의 첫 글자)에서 읽는다
ISSUE_ALL = ("depth_adjust_large", "outlier_span", "camera_unreliable", "floor_degenerate", "track_lost", "solve_worse_than_draft",
             "reconstrain_off_engine_2d", "reconstrain_base_without_intermediates", "mask_suspect", "no_ground_contact", "root_path_unreliable")


#: 개정 2: '고칠 곳'을 둘로 가른다 — 에이전트가 고칠 수 있는 것(`actionable: true`)과 알림. 멈춤 규칙의 '심각도 2 이상 없음'은 앞의 것만 센다.
ISSUE_ACTIONABLE = ("lr_ambiguous", "sword_low_conf", "contact_doubt", "ik_unreachable", "hand_invalid", "reproj_high", "silhouette_out")
ISSUE_NOTICE = ("depth_adjust_large", "outlier_span", "solve_worse_than_draft", "floor_degenerate", "camera_unreliable", "track_lost", "reconstrain_off_engine_2d",
                "foot_target_clamped", "reconstrain_base_without_intermediates", "mask_suspect", "limb_unobserved", "no_ground_contact", "root_path_unreliable",
                "ground_uneven", "foot_lock_skipped")


def issue_actionable(code) -> bool:
    """그 코드의 '고칠 곳'을 에이전트가 고칠 수 있는가(`ISSUE_ACTIONABLE`). 목록에 없는 코드는 알림으로 본다 — 멈춤 규칙을 막지 않는 쪽."""
    return str(code) in ISSUE_ACTIONABLE


def floor_warnings(T_wc, roots):
    """Check the solved reference view before either FBX or preview export."""
    hidden = (T_wc[:, 2, 3] <= 0) & (roots[:, 2] > 0)
    return [{"code": "floor_view", "range": [int(a), int(b)], "severity": 3,
             "detail": "Camera and hips are on opposite sides of the floor."}
            for a, b in F.mask_to_intervals(hidden)]


def finish_issues(issues: list) -> list:
    """'고칠 곳' 줄의 마무리(개정 2): 줄마다 `groups`(없으면 `issue_groups`) · `actionable`(`issue_actionable`)을 달고 이어 붙은 줄을 합친다(`merge_issues`)."""
    out = []
    for it in issues:
        it = dict(it)
        it.setdefault("groups", issue_groups(it))
        it["actionable"] = issue_actionable(it.get("code"))
        out.append(it)
    return merge_issues(out)


def merge_issues(issues: list) -> list:
    """이어 붙은(겹치거나 맞닿은) **같은 코드 · 같은 묶음**의 줄을 한 줄로 합친다(개정 2).

    '같다' = `range` · `detail` 을 뺀 나머지 칸이 모두 같다(코드 · 묶음 · 발 · 심각도 · '읽을 수 없음' 표시 · 후보 구간 …). 줄마다 다른 값을 싣는 것
    (`foot_target_clamped` 의 자리 · `lr_ambiguous` 의 후보)은 그래서 합쳐지지 않는다. 합친 줄: `range` = 합친 구간, `detail` = 조각들의 글(같으면 하나, 다르면 ` / ` 로 이음).
    자리는 조각 가운데 목록에서 가장 앞선 줄의 자리다(차례는 그대로). 덧칠이 구간 가운데를 갈라 생긴 조각(물려받은 것 + 다시 잰 것)이 다시 한 줄이 된다."""
    keys: dict = {}
    for i, it in enumerate(issues):
        k = json.dumps({a: b for a, b in it.items() if a not in ("range", "detail")}, sort_keys=True, ensure_ascii=False, default=str)
        keys.setdefault(k, []).append(i)
    repl, drop = {}, set()
    for idxs in keys.values():
        if len(idxs) < 2:
            continue
        idxs = sorted(idxs, key=lambda i: (int(issues[i]["range"][0]), int(issues[i]["range"][1])))
        runs, cur, end = [], [idxs[0]], int(issues[idxs[0]]["range"][1])
        for i in idxs[1:]:
            a, b = int(issues[i]["range"][0]), int(issues[i]["range"][1])
            if a <= end + 1:
                cur.append(i)
                end = max(end, b)
            else:
                runs.append(cur)
                cur, end = [i], b
        runs.append(cur)
        for run in runs:
            if len(run) < 2:
                continue
            details = []
            for i in run:
                dtl = str(issues[i].get("detail", ""))
                if dtl and dtl not in details:
                    details.append(dtl)
            merged = dict(issues[run[0]])
            merged["range"] = [min(int(issues[i]["range"][0]) for i in run), max(int(issues[i]["range"][1]) for i in run)]
            merged["detail"] = " / ".join(details)
            first = min(run)
            repl[first] = merged
            drop.update(i for i in run if i != first)
    return [repl.get(i, it) for i, it in enumerate(issues) if i not in drop]


def issue_groups(issue: dict) -> list:
    """'고칠 곳' 한 줄이 말하는 묶음 이름(7.2절): `sword` · `footL｜footR` · `legL｜legR` · `armL` · `all`. 이미 `groups` 가 있으면 그것."""
    if issue.get("groups"):
        return list(issue["groups"])
    code, det = issue.get("code"), str(issue.get("detail", ""))
    if code == "no_ground_contact":
        return []
    foot = issue.get("foot")
    if foot not in ("L", "R"):
        foot = "L" if det.startswith("L 발") else ("R" if det.startswith("R 발") else None)
    if code == "sword_low_conf":
        return ["sword"]
    if code in ("contact_doubt", "foot_target_clamped"):
        return ["foot" + foot] if foot else ["footL", "footR"]
    if code == "ik_unreachable":
        if foot:
            return ["leg" + foot]
        return ["armL"] if "왼팔" in det else ["legL", "legR"]
    if code == "lr_ambiguous" and issue.get("kind") == "limb_labels":
        return ["legL", "legR"] if issue.get("pair", "legs") == "legs" else ["armL", "armR"]
    return ["all"]


def _cut_issue(issue: dict, mask, min_len: int = 1) -> list:
    """`issue` 의 구간에서 `mask[N]` 이 참인 프레임을 뺀 나머지 조각들(각각 구간만 다른 사본, `min_len` 프레임보다 짧은 조각은 버린다)."""
    a, b = int(issue["range"][0]), int(issue["range"][1])
    m = np.asarray(mask, dtype=bool)
    a, b = max(0, a), min(len(m) - 1, b)
    if a > b or not m[a:b + 1].any():
        return [issue]
    out = []
    for s_, e_ in F.mask_to_intervals(~m[a:b + 1]):
        if e_ - s_ + 1 >= min_len:
            out.append(dict(issue, range=[int(a + s_), int(a + e_)]))
    return out


def mark_unreadable(issues: list, unreadable, n: int) -> list:
    """'읽을 수 없음'으로 표시된 구간 · 묶음에 걸린 '고칠 곳'에 `"unreadable": true` 를 단다(R1.9). `unreadable` = `[{"range": [a, b], "groups": [...]｜없음}]`.

    줄의 묶음(`issue_groups`)이 모두 그 표시의 묶음에 들 때만 건다(`groups` 가 없는 표시는 모든 묶음). 구간이 일부만 겹치면 겹친 조각만 떼어 단다 — 멈춤 규칙에서
    빼는 것은 M4 몫이다."""
    rows = []
    for u in unreadable or []:
        a, b = max(0, int(u["range"][0])), min(n - 1, int(u["range"][1]))
        if a <= b:
            rows.append((a, b, None if not u.get("groups") else set(u["groups"])))
    if not rows:
        return issues
    out = []
    for it in issues:
        gs = set(issue_groups(it))
        m = np.zeros(n, dtype=bool)
        for a, b, groups in rows:
            if groups is None or ("all" not in gs and gs <= groups):
                m[a:b + 1] = True
        a, b = max(0, int(it["range"][0])), min(n - 1, int(it["range"][1]))
        if a > b or not m[a:b + 1].any() or it.get("unreadable"):
            out.append(it)
            continue
        for s_, e_ in F.mask_to_intervals(m[a:b + 1]):
            out.append(dict(it, range=[int(a + s_), int(a + e_)], unreadable=True))
        for s_, e_ in F.mask_to_intervals(~m[a:b + 1]):
            out.append(dict(it, range=[int(a + s_), int(a + e_)]))
    return out


def touched_points(overrides, n: int) -> np.ndarray:
    """덧칠이 건드린 묶음 · 프레임 `[N,12]`(bool, 참 = 건드림). 다시 풀기의 불변 조건은 이 점들을 빼고 잰다.

    - `overrides["contacts"]` = `{"L": [{start, end, kind}], "R": […]}` → 그 발의 무릎 · 발목 점, 그 구간.
    - `overrides["touched"]` = `[{"range": [a, b], "groups": ["leg_L", "arm_R", "legs", "arms", "all"]}]` → 자세 · 칼을 고친 쪽이 스스로 알려 주는 자리
      (묶음 이름은 `TOUCH_GROUPS` — 7.2절의 `armL` · `handR` · `footL` · `sword` · `root` … 도 받는다). 모르는 이름은 `all` 로 본다(덜 재는 쪽이 안전하다)."""
    m = np.zeros((n, 12), dtype=bool)
    ov = overrides or {}
    for side, cols in (("L", TOUCH_GROUPS["leg_L"]), ("R", TOUCH_GROUPS["leg_R"])):
        for row in (ov.get("contacts") or {}).get(side, []) or []:
            a, b = max(0, int(row["start"])), min(n - 1, int(row["end"]))
            if a <= b:
                m[a:b + 1, list(cols)] = True
    for row in ov.get("touched") or []:
        a, b = max(0, int(row["range"][0])), min(n - 1, int(row["range"][1]))
        for g in row.get("groups") or ["all"]:
            if a <= b:
                m[a:b + 1, list(TOUCH_GROUPS.get(g, TOUCH_GROUPS["all"]))] = True
    return m


def contact_evidence(K, aux_c0, aux_names, kp2d, R_0i, R_wc0, t0w, valid) -> dict:
    """접지 판정의 근거(개정 1): 엔진이 직접 낸 발 점의 화면 자리 · 깊이 · 바닥 위 높이. `aux_c0[N,K,3]` = 0번 카메라 좌표의 보조 점(카메라 회전을 뺀 값)."""
    feet = C.aux_foot_points(aux_c0, aux_names)
    uv = {"heel": cam.project(K, feet["heel"]), "toe": cam.project(K, feet["toe"]), "ankle": None}
    if kp2d is not None:
        a2 = np.asarray(kp2d, dtype=np.float64)[:, [15, 16]]
        ok = (np.abs(a2).sum(axis=-1) > 0) & np.asarray(valid, dtype=bool)[:, None]
        rays = np.einsum("nij,nkj->nki", R_0i, cam.ray(K, a2))
        ank = cam.project(K, rays)
        uv["ankle"] = np.where(ok[..., None], ank, np.nan)
    fw = {k: v @ R_wc0.T + t0w for k, v in feet.items()}
    h = np.minimum(np.minimum(fw["heel"][..., 2], fw["ball"][..., 2]), fw["toe"][..., 2])
    # `ball_uv` 는 접점 고르기(개정 1 후속)만 쓴다 — 속도 판정의 자취 묶음(`uv`)에 넣으면 판정 구간이 달라진다
    return {"uv": uv, "depth": feet["heel"][..., 2], "f": float(K[0, 0]), "h": h, "dz": fw["heel"][..., 2] - fw["ball"][..., 2],
            "ball_uv": cam.project(K, feet["ball"])}


def _runs_to_issue_ranges(mask) -> list:
    return [(int(a), int(b)) for a, b in F.mask_to_intervals(np.asarray(mask, dtype=bool))]


# ---------------------------------------------------------------------------
# (마) ~ (아): 접지 → 경로 → 발 IK → 손 · 무기
# ---------------------------------------------------------------------------
def _reproj_obs(obs, root):
    """경로 풀이에 준 12점으로 잰 프레임별 겹침(화소 거리 가중 평균 ÷ 몸통 길이)."""
    uv, weight = obs["uv"], obs["w"]
    world = root[:, None, :] + obs["off"] - obs["c"][:, None, :]
    local = np.einsum("nij,nkj->nki", obs["R_cw"], world)
    pixels = obs["f"] * local[..., :2] / np.maximum(local[..., 2:], 0.05) + [obs["cx"], obs["cy"]]
    torso = np.linalg.norm(0.5 * (uv[:, 0] + uv[:, 1]) - 0.5 * (uv[:, 6] + uv[:, 7]), axis=1)
    total = weight.sum(axis=1)
    ok = (total > 0) & (torso > 2.0)
    per = np.full(len(root), np.nan)
    dist = np.linalg.norm(pixels[ok] - uv[ok], axis=-1)
    per[ok] = (dist * weight[ok]).sum(axis=1) / total[ok] / torso[ok]
    return per


def _finite_mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _release_heights(T, rot_w, locked_rot, locked_root, ct, skipped, ramp):
    """끄는 구간 끝에서 2 cm 넘게 튄 발목만, 버린 구간 쪽에서 높이를 잇는다."""
    if not skipped or ramp <= 0:
        return None
    ankles = [T.idx["LeftFoot"], T.idx["RightFoot"]]
    z = sk.fk_heads(T, locked_rot, locked_root)[:, ankles, 2]
    base = sk.fk_heads(T, rot_w, locked_root)[:, ankles, 2]
    release = np.full(z.shape, np.nan)
    for row in skipped:
        start, end = row["start"], row["end"]
        k = "LR".index(row["foot"])
        if start and ct.grounded[start - 1, k] and not ct.planted[start - 1, k] and abs(z[start, k] - z[start - 1, k]) >= .02:
            count = min(ramp, end - start + 1)
            weight = FI.smoothstep(1.0 - np.arange(count) / ramp)
            release[start:start + count, k] = (z[start - 1, k] - base[start - 1, k]) * weight
    return release if np.isfinite(release).any() else None


def _ik_inputs(ct, skipped, options):
    """고정 줄을 빼면 못 박는 자리와 같은 순서로 놓인 옵션들도 함께 거른다."""
    if not skipped:
        return ct, options
    grounded, planted = ct.grounded.copy(), ct.planted.copy()
    rows, indices = {}, {}
    for k, side in enumerate("LR"):
        rows[side], indices[side] = [], []
        j = 0
        for row in ct.intervals[side]:
            if row["kind"] == "planted":
                a, b = row["start"], row["end"]
                if (side, a, b) in skipped:
                    grounded[a:b + 1, k] = planted[a:b + 1, k] = False
                    j += 1
                    continue
                indices[side].append(j)
                j += 1
            rows[side].append(row)
    filtered = {name: {side: [values[side][i] for i in indices[side]] for side in "LR"}
                for name, values in options.items() if values is not None}
    return replace(ct, grounded=grounded, planted=planted, intervals=rows), filtered


def _lock_intervals(ctx, root_w, ct, fp, anchor_pos, center, invariant, *, inherited=None, clamp=None, keep_z=None):
    """매번 경로 자세에서 다시 걸고, 다리의 화면 오차가 가장 큰 고정 구간 하나만 뺀다."""
    T, rot_w = ctx["T"], ctx["rot_w"]
    inherited = inherited or {}
    rejected = {key for key, locked in inherited.items() if not locked}
    skipped = []
    options = dict(anchor_pos=anchor_pos, clamp=clamp, keep_z=keep_z)
    kept, args = _ik_inputs(ct, rejected, options)
    out = FI.lock_feet(T, rot_w, root_w, kept, fp, cam_center=center, **args)
    if invariant is not None and ctx.get("kp2d") is not None and ct.planted.any():
        def points(rot, root):
            rc, pc = _cam_pose(ctx["T_wc"], rot, root)
            return reproj_points(T, ctx["K"], rc, pc, ctx["kp2d"], ctx["valid"], ctx.get("obs12"))

        base = points(rot_w, root_w)
        ramp = fp["ramp_frames"]
        while kept.planted.any():
            diff = points(out[0], out[1]) - base
            worst, worst_delta = None, invariant["tol_leg"]
            for side in "LR":
                for row in kept.intervals[side]:
                    a, b = row["start"], row["end"]
                    if row["kind"] != "planted" or (side, a, b) in inherited:
                        continue
                    cells = diff[max(0, a - ramp):b + ramp + 1, _LEG_COLS[side]]
                    observed = cells[np.isfinite(cells)]
                    if observed.size >= invariant["leg_min_frames"] and (delta := float(observed.mean())) > worst_delta:
                        worst, worst_delta = (side, row), delta
            if worst is None:
                break
            side, row = worst
            a, b = row["start"], row["end"]
            skipped.append(dict(foot=side, start=a, end=b, point=row["point"], delta=worst_delta, tol=invariant["tol_leg"]))
            rejected.add((side, a, b))
            kept, args = _ik_inputs(ct, rejected, options)
            out = FI.lock_feet(T, rot_w, root_w, kept, fp, cam_center=center, **args)
    edges = [dict(foot=side, start=a, end=b) for side, a, b in rejected]
    release = _release_heights(T, rot_w, out[0], out[1], ct, edges, fp["ramp_frames"])
    if release is not None:
        out = FI.lock_feet(T, rot_w, root_w, kept, fp, cam_center=center, release_z=release, **args)
    rot, root, ik_log = out
    ik_log.update(skipped=skipped, accept_rounds=1 + len(skipped))
    return rot, root, ik_log, kept.planted


def _skipped_notice(row):
    side = row["foot"]
    return {"code": "foot_lock_skipped", "range": [row["start"], row["end"]], "severity": 1, "foot": side, "groups": ["leg" + side],
            "detail": f"{side} 발 고정을 이 구간에서 걸지 않았다 — 못 박으면 무릎 · 발목이 화면에서 벗어난다(다리 겹침 차 {row['delta']:.3f} > {row['tol']:.2f}). 발은 경로 단계 그대로다"}


def _constrain(ctx: dict, ct: C.Contacts, p: dict, hooks: Hooks, log: dict, issues: list, job=None) -> dict:
    """제약 단계. `ctx` = `T, fps, rot_w(평활까지), p_hat, T_wc, K, static, w, k, valid, hand_valid, d(DraftIn), kp3d_fixed`.

    돌려주는 값 `{rot_w, root_w, contacts, air, g, sword{…}, two_hand, sword_dir_w, sword_conf, grip, diag}`.
    """
    T, fps = ctx["T"], ctx["fps"]
    rot_w, p_hat, T_wc = ctx["rot_w"], ctx["p_hat"], ctx["T_wc"]
    n = rot_w.shape[0]
    c_center = T_wc[:, :3, 3]
    rho = _unit(p_hat - c_center)
    heads = sk.fk_heads(T, rot_w, p_hat)
    sole = sk.sole_points(T, rot_w, heads)
    off = C.contact_offsets(sole, p_hat, ct)
    # (바) 이동 경로
    t0 = time.perf_counter()
    obs2d, lock_off = None, None
    kp2 = ctx.get("kp2d")
    if kp2 is not None and p["trajectory"].get("data", "reproj") == "reproj":
        ids12 = [T.idx[x] for x in NAMES12]
        wj = ((np.abs(kp2[:, 5:17]).sum(axis=-1) > 0) & np.asarray(ctx["valid"], dtype=bool)[:, None]).astype(np.float64)
        if ctx.get("obs12") is not None:
            wj = wj * np.asarray(ctx["obs12"], dtype=np.float64)                             # 개정 2(2부): 안 보이는 관절의 엔진 2D 는 화면 자료 항에서 뺀다
        K_ = ctx["K"]
        obs2d = {"uv": kp2[:, 5:17], "off": heads[:, ids12] - p_hat[:, None, :], "w": wj, "R_cw": np.transpose(T_wc[:, :3, :3], (0, 2, 1)), "c": c_center,
                 "f": K_[0, 0], "cx": K_[0, 2], "cy": K_[1, 2]}
        if ctx.get("aux_rel_w") is not None:
            lock_off = C.aux_contact_offsets(ctx["aux_rel_w"], ctx["aux_names"], ct, ball_len=_ball_len(T, p))
    root_w, g, diag = TJ.solve_root(p_hat, rho, off, ct, ct.air, ctx["w"], fps, ctx["k"], p["trajectory"], obs2d=obs2d, lock_off=lock_off)
    root_ray, root_source, root_check = None, "solved", {}
    legacy = p["invariant"]["mode"] == "clip" and p["trajectory"]["air_model"] == "parabola"
    if obs2d is not None and not legacy:
        solved = _finite_mean(_reproj_obs(obs2d, root_w))
        engine = _finite_mean(_reproj_obs(obs2d, p_hat))
        root_ray, ray_info = TJ.smooth_along_ray(p_hat, c_center, ctx["w"], fps, p["trajectory"])
        root_check = {"solved": solved, "engine": engine, **ray_info}
        if not solved <= engine + p["invariant"]["tol_root"]:
            root_w, root_source = root_ray, "ray"
            diag["depth_adjust"] = np.abs(np.einsum("ij,ij->i", root_w - p_hat, rho))
            diag["depth_adjust_p95_m"] = ray_info["depth_change_p95_m"]
            diag["depth_adjust_large"] = diag["depth_adjust_p95_m"] > p["trajectory"]["depth_adjust_warn_m"]
    diag.update(root_source=root_source, root_check=root_check)
    gp = dict(p["ground"], enabled=p["ground"]["enabled"] and not legacy)
    gt, log["ground"] = GR.ground_track(T, rot_w, root_w, ct, fps, gp, valid=ctx["valid"])
    if log["ground"]["applied"]:
        # 뿌리와 카메라를 같은 만큼 옮겨 모든 프레임의 화면 투영을 보존한다.
        dz = gt[:, None] * np.array([0., 0., 1.])
        root_w = root_w - dz
        if root_ray is not None:
            root_ray = root_w if root_source == "ray" else root_ray - dz
        p_hat[:, 2] -= gt
        T_wc[:, 2, 3] -= gt
    else:
        gt = None
    air = [dict(a) for a in ct.air]
    for s, a in enumerate(air):
        a["g"] = float(g[s])
    log["trajectory"] = {k: v for k, v in diag.items() if k not in ("depth_adjust", "p_tilde")}
    log["trajectory"]["seconds"] = round(time.perf_counter() - t0, 3)
    if diag["depth_adjust_large"]:
        issues.append({"code": "depth_adjust_large", "range": [0, n - 1], "severity": 2,
                       "detail": f"깊이 방향 보정 95번째 백분위 {diag['depth_adjust_p95_m'] * 100:.0f} cm(> 25 cm) — 초점이 틀렸거나 접지 판정이 틀렸을 수 있다"})
    # (사) 발 고정 IK
    t0 = time.perf_counter()
    fp = dict(p["footik"])
    fp["fps"] = fps
    fp["ramp_frames"] = round(fp["ramp_frames"] * max(1, fps / 30))
    anchor_pos = None
    if lock_off is not None and p["footik"].get("anchor", "aux") == "aux":
        # 못 박는 자리 = 고정 구간 안 '풀린 뿌리 + 엔진 발 점'의 성분별 중앙값(z = 0). FK 접점(다리 회전 잡음을 탄다)보다 화면의 발 자리에 맞는다
        anchor_pos = {"L": [], "R": []}
        P_aux = root_w[:, None, :] + lock_off
        for kk, f_ in enumerate("LR"):
            for a_, b_ in F.mask_to_intervals(ct.planted[:, kk]):
                anchor_pos[f_].append([float(x) for x in np.median(P_aux[a_:b_ + 1, kk], axis=0)])
    inv = p["invariant"]
    check = inv if inv["enabled"] and inv["intervals"] and not legacy else None
    rot2, root2, ik_log, locked = _lock_intervals(ctx, root_w, ct, fp, anchor_pos, c_center if obs2d is not None else None, check)
    issues.extend(_skipped_notice(row) for row in ik_log["skipped"])
    stages = [("trajectory", rot_w, root_w), ("footik", R.hemisphere(rot2), root2)]        # 개정 1 5.9′: 물러설 자리(덜 손댄 것부터)
    log["footik"] = {k: v for k, v in ik_log.items()}
    log["footik"]["seconds"] = round(time.perf_counter() - t0, 3)
    for u in ik_log["unreachable"]:
        issues.append({"code": "ik_unreachable", "range": [int(min(u["frames"])), int(max(u["frames"]))], "severity": 2, "foot": u["foot"], "groups": ["leg" + u["foot"]],
                       "detail": f"{u['foot']} 발 IK 가 닿지 못한 프레임 {len(u['frames'])}개: {u['frames'][:12]}{'…' if len(u['frames']) > 12 else ''}"})
    # (아) 손 · 무기
    sword = {"present": False, "length_m": float(T.grip.get("sword_length", 0.805)), "coverage": 0.0, "source_counts": {}}
    dir_w = np.tile(R.mat_from_quat(rot2[:, T.idx["RightHand"]])[:, :, 2], (1, 1))
    conf = np.zeros(n)
    two = np.zeros(n)
    grip = []
    log["hands"] = {"sword": "skipped", "two_hand": "skipped", "screen": False}
    amin, m_apply = 0.0, np.zeros(n, dtype=bool)
    if hooks.sword is not None and hooks.apply_sword is not None:
        info: dict = {}
        cam_ = {"T_wc": T_wc, "K": ctx["K"], "static": ctx["static"]}
        dv = ctx["d"].view(kp3d_c=ctx["kp3d_fixed"])
        dir_w, conf, length = hooks.sword(dv, cam_, rot2, root2, info)
        # 개정 1: 믿음이 낮은 프레임은 손목에 싣지 않는다(엔진 손목을 그대로 둔다). 방향 · 믿음 값은 그대로 내보내 '고칠 곳'으로 보인다.
        amin = float(p.get("hands", {}).get("sword_apply_min", 0.0)) if isinstance(p, dict) else 0.0
        m_apply = sword_apply_mask(conf, amin, fps, float(p.get("hands", {}).get("sword_apply_min_s", 0.2)) if isinstance(p, dict) else 0.2)
        conf_apply = np.where(m_apply, np.maximum(np.asarray(conf, dtype=np.float64), 1e-3), 0.0)
        rot2 = hooks.apply_sword(T, rot2, dir_w, conf_apply)
        log["hands"]["sword_applied_frames"] = int(m_apply.sum())
        sword = {"present": bool(info.get("present", False)), "length_m": float(length), "coverage": float(info.get("coverage", 0.0)),
                 "source_counts": info.get("source_counts", {})}
        grip = [dict(x) for x in info.get("grip", [])]
        for iss in info.get("issues", []):
            issues.append(iss)
        log["hands"]["sword"] = {k: v for k, v in info.items() if k in ("present", "weapon", "tip_frames", "dir_frames", "coverage", "source_counts", "length_m", "length_n", "corroboration")}
    if hooks.two_hand is not None:
        heads2 = sk.fk_heads(T, rot2, root2)
        thi: dict = {}
        screen = None
        bh = ctx.get("box_h_frames")
        if bh is not None and hooks.screen_distance is not None:       # 추적 결과가 있는 작업만 — 엔진 손이 무효인 프레임의 화면 거리 대용
            screen = {"dist_px": np.asarray(hooks.screen_distance(ctx["K"], T_wc, heads2, T), dtype=np.float64), "box_h": np.asarray(bh, dtype=np.float64)}
        log["hands"]["screen"] = screen is not None
        rot_one = rot2
        rot2, two = hooks.two_hand(T, rot2, heads2, ctx["hand_valid"], fps, screen, thi)
        two = np.asarray(two, dtype=np.float64).copy()
        # 개정 1: 칼 믿음이 낮아 손목에 싣지 않은 구간은 두 손 쥠도 걸지 않는다 — 왼손 목표(`G_R − hilt_back·d`)가 칼 방향 `d` 에서 나오기 때문이다
        dropped = []
        if hooks.sword is not None and amin > 0.0:
            rot2 = np.array(rot2, dtype=np.float64)
            for a, b in F.mask_to_intervals(two > 0.0):
                if float(np.mean(m_apply[a:b + 1])) < 0.5:
                    rot2[a:b + 1] = rot_one[a:b + 1]
                    two[a:b + 1] = 0.0
                    dropped.append([int(a), int(b)])
        kept = [(int(a), int(b)) for a, b in thi.get("intervals", []) if not any(x <= a and b <= y for x, y in dropped)]
        unreached = [int(f_) for f_ in thi.get("unreached", []) if not any(x <= f_ <= y for x, y in dropped)]
        grip = [g_ for g_ in grip if not any(x <= g_["start"] and g_["end"] <= y for x, y in dropped)] or [{"start": a, "end": b} for a, b in kept]
        log["hands"]["two_hand"] = {"intervals": [[a, b] for a, b in kept], "unreached": unreached, "dropped_low_conf": dropped}
        if unreached:
            issues.append({"code": "ik_unreachable", "range": [int(min(unreached)), int(max(unreached))], "severity": 2,
                           "detail": f"왼팔이 두 손 쥠 목표에 닿지 못한 프레임 {len(unreached)}개"})
    rot2 = FI.rebuild_undriven(T, rot2) if hooks.sword is None and hooks.two_hand is None else rot2
    rot2 = R.hemisphere(rot2)
    stages.append(("hands", rot2, root2))
    return {"rot_w": rot2, "root_w": root2, "air": air, "g": g, "sword": sword, "grip": grip, "two_hand": np.asarray(two, dtype=np.float64),
            "sword_dir_w": np.asarray(dir_w, dtype=np.float64), "sword_conf": np.asarray(conf, dtype=np.float64), "diag": diag, "ik_log": ik_log,
            "stages": stages[::-1], "sword_applied": np.asarray(m_apply, dtype=bool), "root_ray": root_ray, "root_source": root_source, "ground": gt, "locked": locked}


def _contacts_doc(ct: C.Contacts, ik_log: dict) -> dict:
    doc = {}
    skipped = {(r["foot"], r["start"], r["end"]) for r in ik_log.get("skipped", [])}
    for f in "LR":
        pos = iter(ik_log["contact_pos"][f])
        rows = []
        for r in ct.intervals[f]:
            row = {"start": int(r["start"]), "end": int(r["end"]), "kind": r["kind"], "point": r["point"]}
            row["pos"] = None
            if r["kind"] == "planted":
                row["locked"] = (f, r["start"], r["end"]) not in skipped
                if row["locked"]:
                    row["pos"] = [float(x) for x in next(pos)]
            rows.append(row)
        doc[f] = rows
    return doc


def _constraint_check(T, fps, K, T_wc, d: DraftIn, rot_c_fixed, root_c_filled, rot_before, p_before, rot_after, root_after, p) -> dict:
    """5.9절 자기 점검(값만): 제약(사 · 아) 뒤의 엔진 투영 2D 대비 이동이 제약 전보다 얼마나 커졌나 — 유효 프레임 평균(px · 몸통 길이의 몫)."""
    names = ["LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"]
    ids = [T.idx[x] for x in names]
    T_cw = cam.invert_T(T_wc)

    def proj(rot_w, root_w):
        h = sk.fk_heads(T, rot_w, root_w)[:, ids]
        return cam.project(K, cam.apply_T(T_cw[:, None], h))

    ref = cam.project(K, sk.fk_heads(T, rot_c_fixed, root_c_filled)[:, ids])     # 엔진 자신의 투영(채점에 쓰지 않는다 — 이 점검에만)
    before, after = proj(rot_before, p_before), proj(rot_after, root_after)
    d0 = np.nanmean(np.linalg.norm(before - ref, axis=-1), axis=1)
    d1 = np.nanmean(np.linalg.norm(after - ref, axis=-1), axis=1)
    sho = 0.5 * (ref[:, 0] + ref[:, 1])
    hip = 0.5 * (ref[:, 6] + ref[:, 7])
    torso = np.linalg.norm(sho - hip, axis=-1)
    ok = np.asarray(d.valid, dtype=bool) & np.isfinite(d1 - d0) & (torso > 2.0)
    # 개정 3: '어긋난 프레임의 몫'(`bad_ratio` · `bad_frames` · `warn`)은 지웠다 — 제약이 늘 조금은 움직여 진짜 영상 여덟 건 모두 1.00 이었다(신호가 아니다).
    # 평균 이동(px)과 그것을 몸통 길이로 나눈 값만 남긴다(건을 가르는 것은 이 값이다: 6 ~ 111 px)
    return {"mean_shift_px": float(np.mean((d1 - d0)[ok])) if ok.any() else 0.0,
            "mean_shift_torso": float(np.mean(((d1 - d0) / np.maximum(torso, 2.0))[ok])) if ok.any() else 0.0}


def sword_apply_mask(conf, amin: float, fps: float, min_s: float = 0.2) -> np.ndarray:
    """칼 방향을 손목에 싣는 프레임(개정 1): 믿음 ≥ `amin` 인 프레임에서 `min_s` 초보다 짧은 끊김은 잇고(앞뒤가 실리는데 한두 프레임만 손 근거가 빠진 경우),
    그 뒤 `min_s` 초보다 짧은 토막은 뺀다(한두 프레임짜리 믿음은 손목을 한 번 튀게 할 뿐이다). `amin ≤ 0` 이면 믿음 > 0 인 프레임 전부(본문)."""
    c = np.asarray(conf, dtype=np.float64)
    if amin <= 0.0:
        return c > 0.0
    m = c >= amin
    k = max(1, int(round(min_s * fps)))
    for a, b in F.mask_to_intervals(~m):
        if a > 0 and b < len(m) - 1 and (b - a + 1) < k:
            m[a:b + 1] = True
    for a, b in F.mask_to_intervals(m):
        if (b - a + 1) < k:
            m[a:b + 1] = False
    return m


#: 화소로 준 발 자리의 깊이를 읽는 법(개정 4 — `overrides.contacts[].depth`)
PX_DEPTH_MODES = ("floor", "keep")

#: 다시 풀기의 불변 조건(개정 4): '안 건드린 점'의 엔진 2D 오차(몸통 길이의 몫)가 들어온 바탕의 같은 점들보다 이만큼 넘게 나빠지면 알린다 — 클립 평균 · 한 프레임
RECON_INV_TOL = {"mean": 0.002, "frame": 0.02}


def _reconstrain_invariant(T, K, T_wc, kp2d, valid, base, res, overrides, issues) -> dict:
    """다시 풀기(`reconstrain`)의 불변 조건 기록. 다시 푼 뒤의 값을 재되 **물러서지 않는다**. 처음 풀이의 초안 값 · 한도(`base.log.steps.invariant`)는 적어만 둔다.
    덧칠한 묶음 · 프레임(`touched_points`)을 뺀 점들의 값이 **들어온 바탕(`base` — 덧칠을 먹인 것)의 같은 점들보다** `RECON_INV_TOL` 넘게 나빠지면 `issues` 에
    `reconstrain_off_engine_2d`(심각도 2)를 올린다 — 이번 다시 풀기가 덧칠하지 않은 곳을 엔진 2D 에서 밀어냈다는 뜻이다(덧칠이 다른 팔다리 · 다른 프레임을 끌고 갔다).
    앞 차례의 고침이 바탕에 들어 있어 그 점들이 초안보다 나쁜 것은 이번 차례의 일이 아니다 — 올리지 않는다. 덧칠이 알리지 않고 옮긴 점은 `m6.metrics.untouched_motion` 이 본다."""
    inv0 = ((getattr(base, "log", None) or {}).get("steps") or {}).get("invariant") or {}
    if kp2d is None or not inv0.get("checked"):
        return {"checked": False, "reason": "no_engine_2d" if kp2d is None else "no_base_invariant", "stepped_back": False}
    n = len(T_wc)
    rc, pc = _cam_pose(T_wc, res["rot_w"], res["root_w"])
    touch = touched_points(overrides, n)
    full = reproj_self(T, K, rc, pc, kp2d, valid)
    rest = reproj_self(T, K, rc, pc, kp2d, valid, point_mask=~touch)
    # 개정 4(E3): 견줄 값은 **들어온 바탕의 같은 점들**이다(이번 다시 풀기가 그 점들을 더 나쁘게 했는가). 개정 3 까지는 처음 풀이의 초안 한도와 견줬다 —
    # 앞 차례의 고침(두 손 쥠의 왼팔 등)이 바탕에 들어 있는데 '안 건드린 점'으로 세어져, 칼만 고친 차례에 이 줄이 생겼다 사라졌다.
    ba = getattr(base, "arrays", None) or {}
    rb, pb = _cam_pose(T_wc, np.asarray(ba["rot_w"], dtype=np.float64), np.asarray(ba["root_w"], dtype=np.float64))
    rest0 = reproj_self(T, K, rb, pb, kp2d, valid, point_mask=~touch)
    limit = float(inv0["limit"])
    out = {"checked": True, "ruler": "engine_2d", "draft": float(inv0.get("draft", float("nan"))), "limit": limit, "base_refined": float(inv0.get("refined", float("nan"))),
           "refined": float(full["mean"]), "untouched": float(rest["mean"]) if rest["frames"] else None, "untouched_frames": int(rest["frames"]),
           "base_untouched": float(rest0["mean"]) if rest0["frames"] else None, "tol": dict(RECON_INV_TOL),
           "touched_points": int(touch.sum()), "touched_frames": int(touch.any(axis=1).sum()), "stepped_back": False, "over_limit": False}
    if rest["frames"] and rest0["frames"]:
        dper = rest["per_frame"] - rest0["per_frame"]                                        # 프레임마다 '안 건드린 점'의 평균이 바탕보다 얼마나 나빠졌나
        fin = np.isfinite(dper)
        worse = float(rest["mean"] - rest0["mean"])
        worst = int(np.nanargmax(np.where(fin, dper, -np.inf))) if fin.any() else 0
        out.update(worse=worse, worst_frame=worst, worst_frame_delta=float(dper[worst]) if fin.any() else 0.0)
        if worse > RECON_INV_TOL["mean"] or (fin.any() and float(dper[worst]) > RECON_INV_TOL["frame"]):
            bad = np.flatnonzero(fin & (dper > 0.5 * RECON_INV_TOL["frame"]))
            if not len(bad):
                bad = np.flatnonzero(fin & (dper > RECON_INV_TOL["mean"]))
            a, b = (int(bad[0]), int(bad[-1])) if len(bad) else (0, n - 1)
            out["over_limit"] = True
            issues.append({"code": "reconstrain_off_engine_2d", "range": [a, b], "severity": 2,
                           "detail": (f"다시 푼 뒤 덧칠하지 않은 묶음 · 프레임의 화면 겹침이 바탕보다 나빠졌다({rest['mean']:.4f} > 바탕의 같은 점 {rest0['mean']:.4f}, "
                                      f"엔진 자기 2D 기준 · 가장 나빠진 {worst}번 +{float(dper[worst]):.4f}) — 덧칠이 다른 곳을 끌고 갔는지 본다(물러서지 않았다)")})
    return out


def _cam_pose(T_wc, rot_w, root_w):
    """세계 좌표의 몸을 프레임마다 그 카메라 좌표로: `(rot_c, root_c)`."""
    T_cw = cam.invert_T(T_wc)
    rot_c = R.quat_from_mat(np.einsum("nij,nbjk->nbik", T_cw[:, :3, :3], R.mat_from_quat(rot_w)))
    return rot_c, cam.apply_T(T_cw, root_w)


def _invariant(T, K, T_wc, kp2d, valid, draft_c, stages, p, point_mask=None, grounded=None) -> dict:
    """엔진 자기 2D로 단계별 변화를 잰다. clip 모드는 모든 단계에 옛 클립 평균 한도를 쓴다.

    draft_c는 엔진 뿌리에서 잰 기준이고, stages의 draft는 실제로 내보낼 마지막 후보이다.
    """
    names = [s[0] for s in stages]
    if not p.get("enabled", True) or kp2d is None:
        return {"checked": False, "reason": "disabled" if kp2d is not None else "no_engine_2d", "used": names[0]}
    kp = np.asarray(kp2d, dtype=np.float64)
    base = reproj_self(T, K, draft_c[0], draft_c[1], kp, valid, point_mask)               # 개정 2(2부): `point_mask[N,12]` = 보이는 점만 잰다(안 보이는 관절의 엔진 2D 는 지어낸 값)
    ok = np.isfinite(base["per_frame"])
    if int(ok.sum()) < 5:
        return {"checked": False, "reason": "too_few_frames", "used": names[0]}
    ref = kp[:, 5:17]
    torso = float(np.median(np.linalg.norm(0.5 * (ref[ok, 0] + ref[ok, 1]) - 0.5 * (ref[ok, 6] + ref[ok, 7]), axis=-1)))
    sig = float(np.median([TJ.noise_sigma(ref[ok, j, a]) for j in range(12) for a in range(2)]))
    floor = float(p["noise_mult"]) * sig / max(torso, 2.0)
    scores, per = {}, {}
    for name, rot_w, root_w in stages:
        rc, pc = _cam_pose(T_wc, rot_w, root_w)
        s = reproj_self(T, K, rc, pc, kp, valid, point_mask)
        scores[name], per[name] = s["mean"], s["per_frame"]
    mode = p["mode"]
    steps = {}
    if mode == "clip":
        limit = max(base["mean"], floor) + float(p["tol"])
        used = next((name for name in names if scores[name] <= limit), names[-1])
    else:
        limit = max(base["mean"], min(floor, base["mean"] + p["noise_floor_cap"])) + p["tol_pose"]
        valid_trajectory = np.isfinite(per["trajectory"])
        contact = valid_trajectory if grounded is None else np.asarray(grounded, bool).any(axis=1) & valid_trajectory
        if contact.sum() < 5:
            contact = valid_trajectory

        def check(value, threshold):
            return {"value": float(value), "limit": float(threshold), "ok": bool(value <= threshold)}

        steps["pose"] = check(scores["trajectory"], limit)
        steps["footik"] = check(_finite_mean(per["footik"][contact]), _finite_mean(per["trajectory"][contact]) + p["tol_ik"])
        steps["hands"] = check(scores["hands"], scores["footik"] + p["tol_hands"])
        used = "hands"
        for step, fallback in (("pose", "draft"), ("footik", "trajectory"), ("hands", "footik")):
            if not steps[step]["ok"]:
                used = fallback
                break
    worse = int(np.sum(per[used][ok] > base["per_frame"][ok] + 0.02))
    return {"checked": True, "ruler": "engine_2d", "draft": float(base["mean"]), "limit": float(limit), "noise_floor": float(floor), "sigma_2d_px": sig,
            "torso_px": torso, "stages": {k_: float(v_) for k_, v_ in scores.items()}, "used": used, "refined": float(scores[used]), "frames": int(ok.sum()),
            "worse_frames": worse, "mode": mode, "steps": steps, "draft_ray": float(scores["draft"])}


# ---------------------------------------------------------------------------
# 본체
# ---------------------------------------------------------------------------
def solve_clip(draft, *, fps=None, k=None, R_0i=None, camera_mode: str = "static", camera_log=None, camera_issues=None, params=None, overrides=None,
               hooks: Hooks | None = None, kp2d=None, box_h: float | None = None, box_h_frames=None, job=None, version: int = 0, based_on: str = "",
               track_box=None, image_size=None, torso_observation=None) -> Refined:
    """작업 폴더 없이 배열만으로 5절 전체를 돈다. `R_0i[N,3,3]` = 프레임 `i` 카메라 → 0번 카메라 회전(없으면 단위 — `camera_mode` 가 `static`).

    `box_h` = 사람 상자 높이 중앙값(px, `contact_doubt` 용), `box_h_frames[N]` = 프레임별 상자 높이(px, 추적 결과가 있을 때만 — 두 손 쥠의 화면 거리 대용에 쓴다)."""
    p = merge_params(params)
    hooks = hooks or Hooks()
    T = sk.load_target()
    d = draft_in(draft, fps=fps, k=k)
    n, fps = d.n, d.fps
    if n < 5:
        raise SolveError("too_short", f"프레임이 {n}개뿐이다")
    if not d.valid.any():
        raise SolveError("no_valid_frames", "엔진 결과가 있는 프레임이 하나도 없다")
    K = d.K
    log: dict = {"schema": "solve-log/1", "n_frames": n, "fps": fps, "steps": {}}
    issues: list = []
    # 개정 2(2부): 사람 칠이 의심스러우면 칠에 기대는 판정(빈 프레임 · 프레임 가중)에서 q_mask 를 쓰지 않는다 — 엔진을 버리지 않는다
    mk = mask_trust(d, p.get("mask"), float(p["outliers"].get("q_mask_min", 0.3)))
    q_mask_use = mk.pop("q_mask")
    log["steps"]["mask"] = dict(mk)
    if mk["suspect"]:
        why = "추론 쪽이 '사람 칠이 조각'이라고 표시했다" if mk["reason"] == "draft_flag" else f"엔진 2D 가 칠 안에 든 몫의 중앙값 {mk['q_mask_median']:.2f} < {float(p['mask']['suspect_median']):.2f}"
        issues.append({"code": "mask_suspect", "range": [0, n - 1], "severity": 2,
                       "detail": f"사람 칠이 사람 전체를 덮지 못한 것으로 보인다({why}) — 칠을 믿지 않고 풀었다(칠 밖이라고 버렸을 프레임 {mk['low_frames']} / {mk['valid_frames']}개를 버리지 않음). "
                                 "실루엣 지표 · 칼 검출(사람 칠로 배경을 가름) · 카메라 추정(사람 칠로 사람을 뺌)은 이 클립에서 믿을 수 없다. 사람을 점 여러 개로 다시 누르면 낫는다"})
    t_all = time.perf_counter()
    R_0i = np.tile(np.eye(3), (n, 1, 1)) if R_0i is None else np.asarray(R_0i, dtype=np.float64)

    # ---- (가) 좌우 뒤바뀜 · 튀는 프레임 -------------------------------------------------------------
    t0 = time.perf_counter()
    locked = np.zeros(n, dtype=bool)                                                        # 개정 1 후속: 사람 · AI 가 손으로 뒤집기 · 맞바꿈을 건 구간(자동 판단을 잠근다)
    for a_, b_ in (overrides or {}).get("lr_locked", []) or []:
        locked[max(0, int(a_)):min(n - 1, int(b_)) + 1] = True
    rot_flip, fl = SW.fix_flips(d, T, p["swap"], locked=locked)
    heads_c = sk.fk_heads(T, rot_flip, d.root_c)
    rot_c, sl = SW.fix_limb_swaps(rot_flip, heads_c, T, valid=d.valid, params=p["swap"])
    # 보조 점은 ① 깊이 거울 → ② 다리 · 팔 맞바뀜 차례로 같은 프레임을 고친다(Σ_b 는 ①까지 고친 골반 회전)
    kp3d = SW.fix_aux_points(d.kp3d_c, d.root_c, rot_flip, d.aux_names, fl["flip_frames"], sl["legs"]["applied_frames"], sl["arms"]["applied_frames"])
    kp2d_fix = fix_kp2d(d.kp2d_e, fl["flip_frames"], sl["legs"]["applied_frames"], sl["arms"]["applied_frames"])
    # 개정 1 후속: 다리 좌우 이름 바뀜 — 0.2초 안에 갔다 돌아온 짧은 토막만 고치고(이름 맞바꿈 + 다시 겨누기), 짝 없는 걸음은 후보 구간 둘을 적어 올린다
    lab_log = {"segments": [], "events": [], "issues": 0, "thr": {}}
    if kp2d_fix is not None and p["swap"].get("limb_label", True):
        lab = SW.detect_limb_label_swaps(kp2d_fix, d.valid, fps, p["swap"], pair="legs", locked=locked)
        for joint, mask in lab["fix"].items():
            if mask.any():
                rot_c, kp3d, kp2d_fix = SW.relabel_limb(T, rot_c, kp3d, d.aux_names, kp2d_fix, mask, "legs", [joint])
        issues.extend(lab["issues"])
        lab_log = {"segments": lab["segments"], "events": lab["events"], "issues": len(lab["issues"]), "thr": lab["thr"]}
    # 개정 2(2부): 보이는가 — 화면 밖으로 잘린 팔다리(엔진이 지어낸 값)에는 바닥 · 접지 · 발 고정 · 화면 자료 항을 걸지 않는다
    size = tuple(image_size) if image_size is not None else (2.0 * d.cx, 2.0 * d.cy)
    seen = {"pt": np.ones((n, 17), dtype=bool), "foot": np.ones((n, 2), dtype=bool)}
    if kp2d_fix is not None:
        foot_uv = None
        if C.has_foot_points(d.aux_names):
            cols = [[list(d.aux_names).index(f"{nm_}_{s_}") for nm_ in ("heel", "bigtoe", "smalltoe")] for s_ in "LR"]
            Xf = kp3d[:, cols]                                                               # [N,2,3,3] 카메라 좌표
            with np.errstate(invalid="ignore", divide="ignore"):
                foot_uv = np.stack([K[0, 0] * Xf[..., 0] / Xf[..., 2] + K[0, 2], K[1, 1] * Xf[..., 1] / Xf[..., 2] + K[1, 2]], axis=-1)
        seen = observed_points(kp2d_fix, size, foot_uv, track_box, d.valid, p.get("observed"))
    obs12, foot_ok = seen["pt"][:, 5:17], seen["foot"]
    unob = unobserved_doc(seen, d.valid)
    log["steps"]["observed"] = {"size": [float(size[0]), float(size[1])], "track_box": track_box is not None, "legs": unob["legs"], "arms": unob["arms"], "feet": unob["feet"],
                                "unobserved_frames": {k_: int(sum(b_ - a_ + 1 for a_, b_ in v_)) for k_, v_ in unob["ranges"].items()}}
    for seg in fl["ambiguous"]:
        issues.append({"code": "lr_ambiguous", "range": [seg["start"], seg["end"]], "severity": 2,
                       "detail": f"앞뒤 뒤집힘을 연속성만으로 못 정한 구간(여유 {seg['margin']:.2f} rad < 0.15) — M4 가 그림을 보고 정한다"})
    log["steps"]["flips"] = {"flip_frames": fl["flip_frames"], "segments": fl["segments"], "ambiguous": fl["ambiguous"], "cost": fl["cost"],
                             "limb_labels": lab_log, "locked_frames": int(locked.sum()),
                             "limb_swaps": {kk: {"segments": sl[kk]["segments"], "rejected": sl[kk]["rejected"], "path_gain": sl[kk]["path_gain"]} for kk in ("legs", "arms")},
                             "seconds": round(time.perf_counter() - t0, 3)}
    t0 = time.perf_counter()
    q_local = sk.local_from_world(T, rot_c)
    bad, root_bad = O.mark_outliers(q_local, d.root_c, d.valid, q_mask_use, fps, p["outliers"], with_root=True, driven=T.driven)
    q_local, root_c, spans = O.fill_gaps(q_local, d.root_c, bad, fps, root_bad=root_bad, params=p["outliers"])
    if p["continuity"]:
        q_local, bridges = continuity.repair(T, q_local.copy(), d.valid, locked, fps)
        log["steps"]["repair"] = bridges
        for span in bridges:
            issues.append({"code": "turn_repaired", "range": span, "severity": 2,
                           "detail": "Check the interpolated turn against the source."})
    for s in spans:
        if s["long"]:
            where = "클립의 앞 끝" if s["start"] == 0 else "클립의 뒤 끝"
            issues.append({"code": "outlier_span", "range": [s["start"], s["end"]], "severity": 3,
                           "detail": (f"엔진 결과가 없는 {where} {s['seconds']:.2f}초 — 가장 가까운 프레임의 자세 · 자리 · 방위에 붙들었다" if s.get("edge") else
                                      f"튀거나 빠져 앞뒤 값으로 채운 구간 {s['seconds']:.2f}초(> 0.2초)")})
    filled_frames = int(bad.all(axis=1).sum())
    log["steps"]["outliers"] = {"bad_bone_frames": int(bad[:, T.driven].sum()), "blank_frames": filled_frames, "root_only_frames": int((root_bad & ~bad.all(axis=1)).sum()),
                                "spans": spans, "seconds": round(time.perf_counter() - t0, 3)}
    log["filled_frames"] = filled_frames
    rot_c_fixed = sk.world_from_local(T, q_local)
    aux_rel0 = np.einsum("nij,nkj->nki", R_0i, aux_relative(kp3d, root_c, d.valid & ~bad.all(axis=1)))     # 0번 카메라 좌표 방향의 Hips → 보조 점

    # ---- (다) 카메라: R_0i · 모드 --------------------------------------------------------------------
    static = camera_mode == "static"
    for iss in camera_issues or []:
        issues.append(iss)
    log["steps"]["camera"] = {"mode": camera_mode, **{kk: vv for kk, vv in (camera_log or {}).items() if kk in ("fail_ratio", "max_cum_deg", "mask_used", "fail_pairs", "cuts")}}

    # ---- (나) 회전 평활 ---------------------------------------------------------------------------------
    t0 = time.perf_counter()
    w = frame_weight(d, p, q_mask_use)
    Rh_c = np.einsum("ij,njk->nik", T.rest_R[0], R.mat_from_quat(q_local[:, 0]))          # 카메라 좌표 Hips 세계 회전
    hips_w0 = R.hemisphere(R.quat_from_mat(np.einsum("nij,njk->nik", R_0i, Rh_c)))
    gain = SM.frame_gain(w, p["smooth"]["gain_floor"])
    sm_info = {"method": p["smooth"].get("method", "one_euro")}
    rot0_raw = R.hemisphere(sk.world_from_local(T, q_local, hips_rot=hips_w0))              # 평활 전(뒤집힘 · 튐만 고친 초안) — 5.9′ 가 물러설 마지막 자리
    if p["smooth"]["enabled"] and p["smooth"].get("method", "one_euro") == "adaptive":
        # 개정 1: 뼈 세계 회전(0번 카메라 좌표)을 방향 · 비틀림으로 갈라 창을 스스로 고르는 국소 2차 맞춤
        rot0_s, sm_info = SM.smooth_adaptive(rot0_raw, gain, fps, p["smooth"], driven=T.driven)
        rot0_s = FI.rebuild_undriven(T, rot0_s)
        q_s = sk.local_from_world(T, rot0_s)
        hips_s = rot0_s[:, 0]
    else:
        q_s, hips_s = SM.smooth_rotations(q_local, hips_w0, gain, fps, p["smooth"], bone_names=T.bones)
    stats = SM.smoothing_stats(q_local, q_s, hips_w0, hips_s, fps, T.driven)
    stats.update({k_: v_ for k_, v_ in sm_info.items()})
    rot0 = sk.world_from_local(T, q_s, hips_rot=hips_s)                                     # 0번 카메라 좌표의 뼈 세계 회전
    root0 = np.einsum("nij,nj->ni", R_0i, root_c)                                           # 회전만 있는 카메라 — 위치는 카메라 중심 기준
    rot0 = R.hemisphere(rot0)
    log["steps"]["smooth"] = {**stats, "enabled": bool(p["smooth"]["enabled"]), "seconds": round(time.perf_counter() - t0, 3)}

    # ---- (라) 바닥 1차 ----------------------------------------------------------------------------------
    t0 = time.perf_counter()
    heads0 = sk.fk_heads(T, rot0, root0)
    use_ev = bool(p["contacts"].get("evidence", True)) and C.has_foot_points(d.aux_names)   # 엔진 발 점이 없는 초안은 본문 식(FK 밑창 점)으로
    aux_c0 = root0[:, None, :] + aux_rel0                                                  # 0번 카메라 좌표의 보조 점(엔진이 직접 낸 발 · 손 점)
    sole0 = C.aux_foot_points(aux_c0, d.aux_names) if use_ev else sk.sole_points(T, rot0, heads0)   # 바닥은 엔진 발 점으로 맞춘다(개정 1)
    good = w >= p["frame_weight"]["w_floor_min"]
    floor_info = {}
    floor_frames = good if good.sum() >= 3 else None
    u0 = FL.up_prior_from_heads(T, heads0, frames=floor_frames, max_dev_deg=p["floor"]["up_body_max_dev_deg"], info=floor_info)
    pts1, _ = FL.lowest_points(sole0, u0, frames=floor_frames)
    low_body, _ = FL.lowest_body_points(heads0, u0, frames=floor_frames)
    body_lower_frac = float(np.mean((low_body @ u0) < (pts1 @ u0) - p["floor"]["body_low_m"]))
    floor_from = "body" if body_lower_frac > p["floor"]["body_low_frac"] else "feet"
    if floor_from == "body":
        pts1 = low_body
    # 개정 2: 바닥의 퇴화 문턱을 엔진의 깊이 잡음에 맞춘다(뿌리 깊이의 프레임 사이 떨림 — 주 엔진 2 cm 대 · 보조 10 cm). 잡음이 만든 퍼짐을 진짜 퍼짐으로 보지 않는다
    p_floor = dict(p["floor"], pos_noise_m=max(float(p["floor"].get("pos_noise_m", 0.0)), float(TJ.noise_sigma(np.linalg.norm(root0[good], axis=1))) if good.sum() >= 5 else 0.0))
    floor1 = FL.fit_floor(pts1, u0, p_floor)
    if floor_from == "feet" and not foot_ok.all():
        # 개정 2(2부): 안 보이는 발은 바닥의 근거가 아니다. 보이는 발만으로 맞추고, 그것이 모자라면 기울기는 사전값 · 높이는 엔진이 어림한 발의 아래쪽 껍질 — 캐릭터가 땅 위에 선다
        pts_seen = _lowest_seen(sole0, u0, good, foot_ok)
        floor1 = FL.fit_floor(pts_seen, u0, p_floor) if len(pts_seen) >= p["floor"]["min_points"] else FL.fit_floor(pts1, u0, dict(p_floor, force_prior=True))

    def world_for(fl_: FL.Floor):
        T0 = cam.world_from_floor(fl_.n, fl_.d, root0[0])
        R_wc0, t0_ = T0[:3, :3], T0[:3, 3]
        rot_w, p_hat = _world_from_cam0(R_wc0, t0_, rot0, root0)
        return R_wc0, t0_, rot_w, p_hat, _camera_arrays(R_wc0, t0_, R_0i)

    R_wc0, t0w, rot_w, p_hat, T_wc = world_for(floor1)
    log["steps"]["floor1"] = {**floor1.to_json(), "n_points": floor1.n_points, "reason": floor1.info.get("reason"), "small_std_m": floor1.info.get("small_std_m"),
                              **floor_info, "floor_from": floor_from, "body_lower_frac": body_lower_frac,
                              **{k_: floor1.info.get(k_) for k_ in ("resid_std_m", "pos_noise_m", "threshold_m", "fit_dev_deg")}}

    # ---- (마) 접지 판정 → (라) 바닥 2차 ------------------------------------------------------------------
    t0c = time.perf_counter()
    heads_w = sk.fk_heads(T, rot_w, p_hat)
    sole_w = sk.sole_points(T, rot_w, heads_w)
    rho = _unit(p_hat - T_wc[:, :3, 3])
    ev = contact_evidence(K, aux_c0, d.aux_names, kp2d_fix, R_0i, R_wc0, t0w, d.valid) if use_ev else None
    if (ev is not None and static and track_box is not None and not (overrides or {}).get("contacts")):
        ev["boxes"] = np.asarray(track_box, float)
    ct = C.detect_contacts(sole_w, rho, fps, p["contacts"], evidence=ev)
    if overrides and overrides.get("contacts"):
        ct = C.apply_overrides(ct, overrides["contacts"], sole_w, fps, p["contacts"])
    if not foot_ok.all():
        ct = _drop_unobserved_contacts(ct, foot_ok, fps, p["contacts"], d.valid)             # 개정 2(2부): 안 보이는 발에서는 접지를 판정하지 않는다
    log["steps"]["contacts"] = {"mode": ct.info.get("mode", "fk"), "thresholds": ct.info.get("thresholds"), "points": ct.info.get("points"),
                                "grounded_frames": [int(ct.grounded[:, 0].sum()), int(ct.grounded[:, 1].sum())],
                                "planted_frames": [int(ct.planted[:, 0].sum()), int(ct.planted[:, 1].sum())],
                                "intervals": _intervals_doc(ct), "air": ct.air, "overridden": ct.overridden, "seconds": round(time.perf_counter() - t0c, 3)}
    off = C.aux_contact_offsets(aux_rel0 @ R_wc0.T, d.aux_names, ct, ball_len=_ball_len(T, p)) if use_ev else C.contact_offsets(sole_w, p_hat, ct)
    cpts_w = (p_hat[:, None, :] + off)[ct.grounded]                                       # 닿음 프레임의 접점(세계)
    cpts_c0 = (cpts_w - t0w) @ R_wc0
    floor2 = floor1
    if len(cpts_c0) >= p["floor"]["min_points"]:
        floor2 = FL.fit_floor(cpts_c0, u0, p_floor)
        R_wc0, t0w, rot_w, p_hat, T_wc = world_for(floor2)
    log["steps"]["floor2"] = {**floor2.to_json(), "n_points": floor2.n_points, "reason": floor2.info.get("reason"), "refit": floor2 is not floor1,
                              "small_std_m": floor2.info.get("small_std_m"), **{k_: floor2.info.get(k_) for k_ in ("resid_std_m", "pos_noise_m", "threshold_m", "fit_dev_deg")},
                              "seconds": round(time.perf_counter() - t0, 3)}
    if floor_from == "body":
        issues.append({"code": "no_ground_contact", "range": [0, n - 1], "severity": 1,
                       "detail": "발이 땅에 닿은 프레임이 없다(매달림 · 물구나무 등) — 위 방향은 카메라 기본값, 바닥 높이는 몸의 가장 낮은 점에 맞췄다. 실제 높이는 알 수 없다"})
    elif floor2.degenerate:
        why_floor = ("발이 화면에 보이지 않아 바닥 기울기는 사전값 · 높이는 엔진이 어림한 발의 아래쪽으로 잡았다" if floor2.info.get("reason") == "unobserved_feet" else
                     f"바닥 점이 한 자리에 모여(작은 주성분 σ {floor2.info.get('small_std_m', float('nan')):.2f} m) 바닥 기울기는 사전값 · 높이만 풀었다")
        issues.append({"code": "floor_degenerate", "range": [0, n - 1], "severity": 1, "detail": why_floor})

    # ---- (바) ~ (아) ------------------------------------------------------------------------------------
    ctx = {"T": T, "fps": fps, "rot_w": rot_w, "p_hat": p_hat, "T_wc": T_wc, "K": K, "static": static, "w": w, "k": d.k, "valid": d.valid,
           "hand_valid": d.hand_valid, "d": d, "kp3d_fixed": kp3d, "box_h_frames": box_h_frames, "kp2d": kp2d_fix,
           "aux_rel_w": (aux_rel0 @ R_wc0.T) if use_ev else None, "aux_names": d.aux_names, "obs12": None if obs12.all() else obs12}
    res = _constrain(ctx, ct, p, hooks, log["steps"], issues, job)
    prefer_in_place = res["root_source"] == "ray"
    if prefer_in_place:
        issues.append({"code": "root_path_unreliable", "range": [0, n - 1], "severity": 2,
                       "detail": "뿌리의 세계 경로를 믿을 수 없다(카메라가 사람을 따라 움직이는 영상으로 보인다) — 엔진의 위치를 시선 방향으로만 고르게 했다. 제자리 내보내기를 권한다"})
    floor_doc = dict(floor2.to_json(), up_from=floor_info["up_from"], floor_from=floor_from)
    if not foot_ok.all() and not ct.grounded.any():
        # 개정 2(2부): 보이는 발이 바닥에 닿은 프레임이 하나도 없는 클립 — 바닥의 높이를 '풀린 뒤의 (어림한) 발바닥이 닿는 높이'로 다시 잡는다.
        # 세계를 수직으로만 옮긴다(뿌리 · 카메라를 같은 만큼) — 화면 투영은 그대로다. 캐릭터가 땅 위에 선다(뜨거나 묻히지 않는다)
        hs_ = sk.fk_heads(T, res["rot_w"], res["root_w"])
        so_ = sk.sole_points(T, res["rot_w"], hs_)
        zlow = np.minimum(np.minimum(so_["heel"][..., 2], so_["ball"][..., 2]), so_["toe"][..., 2]).min(axis=1)
        vv = np.asarray(d.valid, dtype=bool) if np.asarray(d.valid, dtype=bool).any() else np.ones(n, dtype=bool)
        dz = float(min(np.percentile(zlow[vv], p["floor"]["low_percentile"]), zlow[vv].min() + 0.01))
        moved = set()
        for arr_ in [res["root_w"], p_hat, res["root_ray"]] + [st_[2] for st_ in res["stages"]]:
            if arr_ is not None and id(arr_) not in moved:
                arr_[:, 2] -= dz
                moved.add(id(arr_))
        T_wc[:, 2, 3] -= dz
        t0w = t0w - np.array([0.0, 0.0, dz])
        floor_doc = dict(floor_doc, d=float(floor_doc["d"]) + dz, cam_height_m=float(floor_doc["cam_height_m"]) - dz, height_from="unobserved_feet")
        log["steps"]["floor2"].update(reanchor_dz_m=dz, cam_height_m=floor_doc["cam_height_m"], d=floor_doc["d"])
    # 5.9′ 마무리(개정 1): 불변 조건 — 엔진 자기 2D 를 자로 '풀이 뒤 ≤ 초안'. 넘으면 손 · 무기 → 발 고정 → 경로 순으로 물러서고, 끝은 초안이다
    rot_w_raw, p_hat_raw = _world_from_cam0(R_wc0, t0w, rot0_raw, root0)
    gt = res["ground"]
    if res["root_ray"] is None and gt is not None:
        p_hat_raw[:, 2] -= gt
    draft_root = res["root_ray"] if res["root_ray"] is not None else p_hat_raw
    stages = list(res["stages"]) + [("draft", rot_w_raw, draft_root)]
    inv = _invariant(T, K, T_wc, kp2d_fix, d.valid & ~bad.all(axis=1), (rot_c_fixed, root_c), stages, p["invariant"],
                     point_mask=None if obs12.all() else obs12, grounded=ct.grounded)
    log["steps"]["invariant"] = inv
    ginfo = log["steps"]["ground"]
    if gt is not None and inv["used"] == "draft":
        # 땅 높이는 평활한 자세에서 쟀다. 초안을 고르면 세계의 높이 기준도 돌려놓는다.
        T_wc[:, 2, 3] += gt
        p_hat[:, 2] += gt
        draft_root[:, 2] += gt
        gt = None
        ginfo.update(applied=False, min_m=0.0, max_m=0.0)
    if gt is not None:
        support = ct.planted.any(axis=1) & np.asarray(d.valid, bool)
        span = float(np.ptp(gt[support])) if support.any() else 0.0
        if span > p["ground"]["uneven_m"]:
            issues.append({"code": "ground_uneven", "range": [0, n - 1], "severity": 1,
                           "detail": f"바닥이 평평하지 않다(비탈 · 단차로 보인다 — 땅 높이 범위 {span * 100:.0f} cm). 높이 기준을 프레임마다 다시 잡아 평평한 바닥 위의 동작으로 냈다"})
    floor_doc["ground_track"] = {key: ginfo[key] for key in ("applied", "base_m", "min_m", "max_m")}
    rot_final, root_final = res["rot_w"], res["root_w"]
    if inv.get("checked") and inv["used"] != stages[0][0]:
        _nm, rot_final, root_final = next(s_ for s_ in stages if s_[0] == inv["used"])
        res["rot_w"], res["root_w"] = rot_final, root_final
        res["two_hand"], res["grip"] = np.zeros(n), []                                       # 손 · 무기 단계를 뺐으니 두 손 쥠 표시도 뺀다(칼 방향 · 믿음은 잰 값이라 남긴다)
        draft_label = "초안 자세 + 광선 방향으로 고른 뿌리" if res["root_ray"] is not None else "초안 자세와 뿌리"
        kor = {"footik": "손 · 무기 단계를 뺀 값(발 고정까지)", "trajectory": "발 고정 · 손 · 무기를 뺀 값(평활 + 경로까지)", "draft": draft_label}[inv["used"]]
        if inv["mode"] == "steps":
            step_name = {"draft": "pose", "trajectory": "footik", "footik": "hands"}[inv["used"]]
            step = inv["steps"][step_name]
            reason = f"{step_name} 단계 {step['value']:.4f} > 한도 {step['limit']:.4f}"
        else:
            reason = f"{stages[0][0]} 단계 {inv['stages'][stages[0][0]]:.4f} > 한도 {inv['limit']:.4f}"
        msg = (f"화면 겹침이 받아들임 한도를 넘어({reason}, 엔진 자기 2D 기준) {kor}을 냈다 — "
               f"단계별 값 {', '.join(f'{k_} {v_:.4f}' for k_, v_ in inv['stages'].items())}")
        issues.append({"code": "solve_worse_than_draft", "range": [0, n - 1], "severity": 3, "detail": msg})
        log.setdefault("warnings", []).append("solve_worse_than_draft: " + msg)
    # 개정 3: 클립의 앞 · 뒤 끝에 엔진 결과가 없는 프레임 묶음 — 뿌리(자리 · 높이 · 방위)와 자세를 가장 가까운 유효 프레임의 것에 붙든다.
    # 초안의 값은 카메라 좌표에서 이미 그 프레임 것으로 채워져 있지만(`fill_gaps`), 그 구간의 카메라 회전 추정이 흔들리거나 자료 없는 경로 풀이가 운동 항만으로 이어 붙으면
    # 세계에서는 흘러간다. 가운데 낀 빈 구간은 그대로다(앞뒤 사이의 보간)
    held = []
    for s in spans:
        if s.get("edge"):
            a_, b_ = int(s["start"]), int(s["end"])
            src = b_ + 1 if a_ == 0 else a_ - 1
            if 0 <= src < n:
                if not held:
                    rot_final, root_final, rot_w = np.array(rot_final, copy=True), np.array(root_final, copy=True), np.array(rot_w, copy=True)
                rot_final[a_:b_ + 1], root_final[a_:b_ + 1] = rot_final[src], root_final[src]
                rot_w[a_:b_ + 1] = rot_w[src]                        # 다시 풀기가 물려받는 IK 앞 회전(`rot_w_pre`)도 같은 프레임 것으로
                held.append({"start": a_, "end": b_, "from": int(src)})
    if held:
        res["rot_w"], res["root_w"] = rot_final, root_final
    log["steps"]["outliers"]["edge_held"] = held
    body_rows = (overrides or {}).get("body_contacts")
    if p["continuity"] and p["smooth"]["enabled"] and not body_rows and not res["sword"]["present"]:
        rot_final, root_final = continuity.settle(T, rot_final, root_final, fps, d.valid & ~locked,
                                                 np.asarray(res["locked"], bool))
        res["rot_w"], res["root_w"] = rot_final, root_final
    if torso_observation is not None:
        directions, spans_torso = torso_observation
        rot_final = BF.torso_from_observations(T, rot_final, root_final, T_wc, directions, spans_torso, fps)
    if ev is not None and "clearance" in ev and not body_rows:
        clear = ev["clearance"]
        flying = (clear > 0) & d.valid & foot_ok.all(axis=1)
        if flying.any():
            sole = sk.sole_points(T, rot_final, sk.fk_heads(T, rot_final, root_final))
            low = np.minimum.reduce([sole[k][..., 2] for k in ("heel", "toe", "ball")]).min(axis=1)
            root_final = root_final.copy()
            root_final[flying, 2] += np.maximum(clear[flying] - low[flying], 0)
    # Persisted jobs always enforce the physical floor, including older
    # inputs that have no image keypoints to propose stationary body contacts.
    if job is not None or kp2d_fix is not None or body_rows is not None:
        root_before_contacts = root_final
        caps = None
        reference_file = _contact_reference(job) if job is not None else None
        if reference_file:
            from .contact_quality import LANDMARKS, acceleration

            with np.load(reference_file, allow_pickle=False) as source:
                h = sk.fk_heads(T, source["rot_w"], source["root_w"])
                caps = acceleration(h[:, [T.idx[name] for name in LANDMARKS]]).max(axis=1)
        rot_final, root_final, body_rows = BF.project(
            T,
            rot_final,
            root_final,
            _contacts_doc(ct, res["ik_log"]),
            body_rows,
            kp2d=kp2d_fix,
            observed=obs12,
            valid=d.valid,
            fps=fps,
            params=p["body_floor"],
            pose_before_foot_ik=rot_w,
            continuous=bool((overrides or {}).get("continuous_body_contacts")),
            frame_caps=caps,
        )
        pan = np.zeros(len(root_final), dtype=bool)
        for support in body_rows:
            if support["mode"] == "fixed" and BF.stationary_tail(
                root_before_contacts, support["start"], support["end"]
            ):
                pan[support["start"] : support["end"] + 1] = True
        if pan.any():
            # The stationary contact resolves the root/camera translation ambiguity.
            # Preserve the observed person position in the original camera.
            T_wc = T_wc.copy()
            if any(row.get("temporal_fit") for row in body_rows):
                from .temporal_contacts import support_envelope, smooth_track

                weight = support_envelope(pan, max(4, round(0.28 * fps)))
                correction = weight[:, None] * (root_final[:, :2] - root_before_contacts[:, :2])
                T_wc[:, :2, 3] += smooth_track(correction, max(1.0, 0.06 * fps))
            else:
                T_wc[pan, :2, 3] += root_final[pan, :2] - root_before_contacts[pan, :2]
        if (p["temporal_finish"] and p["continuity"] and p["smooth"]["enabled"] and p["body_floor"]["enabled"]
                and not body_rows and not res["sword"]["present"] and not np.any(res["two_hand"])
                and not locked.any() and torso_observation is None
                and not (overrides or {}).get("contacts") and not (overrides or {}).get("touched")):
            rot_final, root_final, T_wc = continuity.finish_motion(
                T, rot_final, root_final, T_wc, d.valid, np.asarray(res["locked"], bool),
                _contacts_doc(ct, res["ik_log"]), fps, p["body_floor"]["clearance_m"],
                image_joints=kp2d_fix[:, 5:17] if kp2d_fix is not None and obs12[[0, -1]].all() else None,
            )
        log["steps"]["body_floor"] = {"contacts": len(body_rows), "stationary_camera_frames": int(pan.sum())}
        res["rot_w"], res["root_w"] = rot_final, root_final
    # 본문 5.9절의 점검(엔진 3D 를 투영한 값에서 얼마나 움직였나)은 값만 남긴다. 제약이 늘 조금은 움직이므로 경고로 쓰지 않는다(본문 식은 71/80 이 경고였다)
    chk = _constraint_check(
        T, fps, K, T_wc, d, rot_c_fixed, root_c, rot_w, p_hat, rot_final, root_final, p.get("constraint_check")
    )
    log["steps"]["constraint_check"] = chk
    if kp2d is not None:
        bh = box_h if box_h else 0.0
        issues.extend(contact_doubt(kp2d, _intervals_doc(ct), bh))
    # 숫자 요약(m6 metrics 가 읽는다)
    tj = res["diag"]
    log["lock_residual_cm"] = tj.get("lock_residual_cm")
    log["lock_residual_after_cm"] = tj.get("lock_residual_after_cm")
    log["depth_adjust_cm"] = tj["depth_adjust_p95_m"] * 100.0
    log["seconds"] = round(time.perf_counter() - t_all, 3)
    # 개정 2(2부): 안 보이는 팔다리의 알림(에이전트가 고칠 수 없다 — actionable false). 발 · 손목마다 구간 하나씩
    for name_, f_, grp_, what_ in (("footL", "L", "legL", "왼 다리(발)"), ("footR", "R", "legR", "오른 다리(발)"), ("wristL", "L", "armL", "왼팔(손목)"), ("wristR", "R", "armR", "오른팔(손목)")):
        for a_, b_ in unob["ranges"].get(name_, []):
            if b_ - a_ + 1 >= int(p["observed"]["min_run"]):
                issues.append({"code": "limb_unobserved", "range": [int(a_), int(b_)], "severity": 1, "foot" if name_.startswith("foot") else "side": f_, "groups": [grp_],
                               "detail": f"{what_}이 화면에 보이지 않는다 — 엔진이 어림한 자세를 매끈하게만 했다(바닥 · 접지 · 발 고정 · 화면 맞춤을 걸지 않음)"})
    for i in continuity.jumps(T, rot_final, fps):
        issues.append({"code": "turn_jump", "range": [i-1, i], "severity": 3,
                       "detail": "Abrupt hip rotation or leg exchange."})
    issues.extend(floor_warnings(T_wc, root_final))
    issues = finish_issues(issues)                                                           # 개정 2: groups · actionable · 이어 붙은 줄 합치기
    issues.sort(key=lambda x: (-int(x["severity"]), x["range"][0]))
    cam_doc = {"f": d.f, "cx": d.cx, "cy": d.cy, "static": bool(static), "mode": camera_mode, "fail_ratio": float((camera_log or {}).get("fail_ratio", 0.0))}
    meta = {
        "schema": SCHEMA, "version": int(version), "based_on": based_on, "camera": cam_doc, "floor": floor_doc,
        "export_hint": {"in_place": prefer_in_place, "why": "root_path_unreliable"},
        "contacts": _contacts_doc(ct, res["ik_log"]), "air": res["air"], "sword": res["sword"], "grip": res["grip"],
        "body_contacts": body_rows or [],
        "solver": _jsonable(p), "issues": issues,
        "mask": {"suspect": bool(mk["suspect"]), "reason": mk["reason"], "q_mask_median": None if not np.isfinite(mk["q_mask_median"]) else float(mk["q_mask_median"])},
        "unobserved": unob,
    }
    arrays = {
        "rot_w": rot_final, "root_w": res["root_w"], "T_wc": T_wc, "grounded": ct.grounded.astype(np.uint8), "planted": ct.planted.astype(np.uint8),
        "sword_dir_w": res["sword_dir_w"], "sword_conf": res["sword_conf"], "two_hand": res["two_hand"],
        "root_hat_w": p_hat, "conf": w,
        "ground_z": gt if gt is not None else np.zeros(n),
        "locked": res["locked"].astype(np.uint8),
        "observed12": obs12.astype(np.uint8), "foot_observed": foot_ok.astype(np.uint8),     # 개정 2(2부): 보이는가(자의 12점 · 두 발)
    }
    if kp2d_fix is not None:                 # 다시 제약을 걸 때(`reconstrain`) 같은 자료 항을 쓰도록 남긴다
        arrays["kp2d_fix"] = kp2d_fix
    if ctx["aux_rel_w"] is not None:
        arrays["aux_rel_w"] = ctx["aux_rel_w"]
        arrays["aux_rel_w_ref"] = np.array(ctx["aux_rel_w"], copy=True)     # 지금의 못 박은 자리(`contacts[].pos`)를 낸 발 점 — 다시 풀기가 '발 목표가 바뀌었나'를 여기에 견준다
    # 개정 1 후속 2: 다시 풀기(`reconstrain`)가 물려받을 중간값. 제약 단계에 들어간 회전(IK 앞) · (가)단계가 고친 보조 점 · 칼을 손목에 실은 프레임
    arrays["rot_w_pre"] = np.array(rot_w, copy=True)
    arrays["kp3d_fix"] = np.array(kp3d, copy=True)
    used = inv.get("used", stages[0][0]) if inv.get("checked") else stages[0][0]
    arrays["sword_applied"] = (res["sword_applied"] if used == "hands" else np.zeros(n, dtype=bool)).astype(np.uint8)
    return Refined(meta=meta, arrays=arrays, log=_jsonable(log))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ---------------------------------------------------------------------------
# 작업 입구
# ---------------------------------------------------------------------------
def _contact_reference(job):
    name = (job.options or {}).get("continuity_reference_job")
    if not name:
        return None
    if not isinstance(name, str) or name in (".", "..", job.id) or Path(name).name != name:
        raise ValueError("Invalid continuity reference job")
    folder = job.dir.parent / name
    current, prior = read_json(job.path("clip.json")), read_json(folder / "clip.json")
    if (
        not current["source"].get("sha256")
        or current["source"]["sha256"] != prior["source"].get("sha256")
        or current["fps"] != prior["fps"]
        or current["range"]["start_s"] != prior["range"]["start_s"]
        or prior["range"]["end_s"] > current["range"]["end_s"]
    ):
        raise ValueError("Continuity reference is not a same-source native prefix")
    return folder / "m3/refined.npz"


def _stage_inputs(job, p: dict) -> str:
    paths = [job.path("m2", "draft.json"), job.path("m2", "draft.npz"), job.path("clip.json")]
    tj = job.path("m1", "track.json")
    if tj.is_file():
        paths.append(tj)
    options = job.options or {}
    raw = job.path("m2", "raw-sam3dbody.npz")
    if options.get("torso_observation_ranges") and raw.is_file():
        paths.append(raw)
    if options.get("continuous_body_contacts") or any(
        r.get("temporal_fit") for r in options.get("body_contacts") or ()
    ):
        # Optional contact fits are cached by the implementation as well as the annotations.
        paths.extend([Path(BF.__file__), Path(BF.__file__).with_name("temporal_contacts.py")])
    reference = _contact_reference(job)
    if reference:
        paths.extend([reference, Path(BF.__file__).with_name("contact_quality.py")])
    return inputs_hash(
        paths,
        {
            "solver": _jsonable(p),
            "weapon": options.get("weapon", "auto"),
            "camera": options.get("camera", "auto"),
            "body_contacts": options.get("body_contacts"),
            "torso_observation_ranges": options.get("torso_observation_ranges"),
        },
    )


def _box_height(job, n):
    tj = job.path("m1", "track.json")
    if not tj.is_file():
        return None
    try:
        rows = read_json(tj)["frames"]
        hs = [b[3] - b[1] for b in (r.get("box") for r in rows) if b]
        return float(np.median(hs)) if hs else None
    except Exception:
        return None


def _track_boxes(job, n):
    """`m1/track.json` 의 프레임별 사람 상자 `[N,4]`(`x0 y0 x1 y1`, 화소 — 상자가 없는 프레임은 NaN). 추적 결과가 없는 작업이면 `None`(개정 2 · 2부: 화면 변에 닿았는가)."""
    tj = job.path("m1", "track.json")
    if not tj.is_file():
        return None
    try:
        rows = read_json(tj)["frames"]
    except Exception:
        return None
    out = np.full((n, 4), np.nan)
    for r in rows:
        i, b = r.get("i"), r.get("box")
        if i is not None and b and len(b) == 4 and 0 <= int(i) < n:
            out[int(i)] = [float(x) for x in b]
    return out if np.isfinite(out).any() else None


def _image_size(job):
    """`clip.json` 의 `(width, height)`. 없으면 `None`(풀이는 주점의 두 배로 본다)."""
    try:
        c = read_json(job.path("clip.json"))
        return (float(c["width"]), float(c["height"])) if c.get("width") and c.get("height") else None
    except Exception:
        return None


def _box_heights(job, n):
    """`m1/track.json` 의 프레임별 사람 상자 높이(px) `[N]` — 상자가 없는 프레임은 NaN. 추적 결과가 없는 작업이면 `None`."""
    tj = job.path("m1", "track.json")
    if not tj.is_file():
        return None
    try:
        rows = read_json(tj)["frames"]
    except Exception:
        return None
    out = np.full(n, np.nan)
    for r in rows:
        i, b = r.get("i"), r.get("box")
        if i is not None and b and 0 <= int(i) < n:
            out[int(i)] = float(b[3]) - float(b[1])
    return out if np.isfinite(out).any() else None


def solve(job, params=None, hooks: Hooks | None = None, write: bool = True) -> Refined:
    """단계 `m3.solve`: `m2/draft.*` → `m3/refined.json` · `refined.npz` · `solve-log.json`. 입력(draft · 클립 · 트랙 · 옵션)이 같고 산출물이 있으면 건너뛴다.

    `hooks` 를 안 주면 D2 의 모듈이 있을 때 그것을 잇는다(`default_hooks`). 카메라 함수가 없으면 `assumed_static`.
    """
    p = merge_params(params)
    hk = hooks if hooks is not None else default_hooks(job)
    outs = [job.path("m3", "refined.json"), job.path("m3", "refined.npz"), job.path("m3", "solve-log.json")]
    inp = _stage_inputs(job, p)
    if not job.stage_begin(STAGE, inp):
        ref = load_refined(job)
        ref.ran = False
        return ref
    try:
        d = load_draft(job)
        camera_mode, camera_log, camera_issues, R_0i = "assumed_static", {"skipped": True}, [], None
        if hk.camera is not None:
            R_0i, camera_mode, camera_log = hk.camera(job)
            camera_issues = list(camera_log.get("issues", []))
        else:
            job.log(STAGE, "카메라 함수(`camera_motion.solve_camera`)가 없어 건너뜀 — assumed_static")
        kp2d = read_json(job.path("m2", "kp2d.json")) if job.path("m2", "kp2d.json").is_file() else None
        torso = None
        spans = (job.options or {}).get("torso_observation_ranges")
        raw = job.path("m2", "raw-sam3dbody.npz")
        if spans and raw.is_file():
            with np.load(raw, allow_pickle=False) as data:
                names, _ = mhr_table.load()
                j = data["joint_pos_c"]
                axis = j[:, [names.index(s+"_uparm") for s in "lr"]].mean(axis=1) - j[:, [names.index(s+"_upleg") for s in "lr"]].mean(axis=1)
                torso = axis, spans
        ref = solve_clip(d, params=p, R_0i=R_0i, camera_mode=camera_mode, camera_log=camera_log, camera_issues=camera_issues, hooks=hk, kp2d=kp2d,
                         overrides={k:job.options.get(k) for k in ("body_contacts","continuous_body_contacts")}, torso_observation=torso,
                         box_h=_box_height(job, d.n), box_h_frames=_box_heights(job, d.n), job=job, track_box=_track_boxes(job, d.n), image_size=_image_size(job))
        ref.log["hooks"] = {"camera": hk.camera is not None, "sword": hk.sword is not None, "two_hand": hk.two_hand is not None}
        if write:
            ref.save(job.path("m3"))
        job.log(STAGE, f"풀이 끝 — 프레임 {d.n} · 카메라 {camera_mode} · 접지 구간 {sum(len(v) for v in ref.meta['contacts'].values())} · 고칠 곳 {len(ref.meta['issues'])}")
        for w_ in ref.log.get("warnings", []):
            job.log(STAGE, w_, "WARN")
        job.stage_end(STAGE, outs, seconds_solver=ref.log.get("seconds"))
        return ref
    except Exception as e:
        job.stage_fail(STAGE, getattr(e, "code", "unexpected"), f"{type(e).__name__}: {e}")
        raise


LEG_BONES = {"L": ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"), "R": ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")}
#: 자(12점)의 열 가운데 다리 · 팔에 드는 것(`touched_points` 의 열)
_LEG_COLS = {"L": (8, 10), "R": (9, 11)}
_ARM_COLS = {"L": (2, 4), "R": (3, 5)}
FOOT_RAMP = 2          # 발 고정 IK 가 구간 가장자리를 섞는 프레임 수(`footik.ramp_weights`)


def _same_row(rows, row):
    """`rows` 가운데 `row` 와 시작 · 끝 · 종류가 같은 구간(없으면 `None`)."""
    for r in rows or []:
        if int(r["start"]) == int(row["start"]) and int(r["end"]) == int(row["end"]) and r.get("kind") == row.get("kind"):
            return r
    return None


def _overlap_row(rows, row):
    """`rows` 의 고정 구간 가운데 `row` 와 프레임이 가장 많이 겹치는 것(겹치는 것이 없으면 `None`). 구간이 줄거나 늘기만 한 고정 구간이 바탕의 접점 · 못 박은 자리를
    물려받는 데 쓴다 — 그 발은 있던 곳에 머문다."""
    best, most = None, 0
    for r in rows or []:
        if r.get("kind") != "planted":
            continue
        ov = min(int(r["end"]), int(row["end"])) - max(int(r["start"]), int(row["start"])) + 1
        if ov > most:
            best, most = r, ov
    return best


def _ball_len(T, p):
    """엔진의 '발볼' 점을 당길 거리(개정 4 — `contacts.aux_ball_points`). `solver.footik.aux_ball = "raw"` 면 당기지 않는다(개정 3 까지의 길: 새끼발가락 끝 그대로)."""
    return C.sole_ball_len(T) if p["footik"].get("aux_ball", "clamp") == "clamp" else None


def _contact_rows(raw, n: int) -> dict:
    """접지 덧칠을 다듬는다: 구간을 클립 안으로 자르고 `point` · `pos` · `key` 를 읽는다. 이어 붙은 두 고정 구간의 자리(`pos`)가 1 cm 넘게 다르면 앞 구간의 끝
    한 프레임을 끄는 발로 떼어 둘을 가른다(한 구간에 못 박는 자리는 하나다)."""
    out = {"L": [], "R": []}
    for f_ in "LR":
        rows = []
        for r in (raw or {}).get(f_, []) or []:
            a, b = max(0, int(r["start"])), min(n - 1, int(r["end"]))
            if a > b:
                continue
            row = {"start": a, "end": b, "kind": r.get("kind", "planted")}
            if r.get("point") is not None:
                if r["point"] not in FI.CONTACT_POINTS:
                    raise ValueError(f"contacts 의 point 는 {FI.CONTACT_POINTS} 중 하나: {r['point']}")
                row["point"] = r["point"]
            if r.get("pos") is not None and row["kind"] == "planted":
                row["pos"] = [float(r["pos"][0]), float(r["pos"][1])]
            if r.get("px") is not None and row["kind"] == "planted":             # 개정 2: 화소로 준 자리 — `reconstrain` 이 `footik.contact_from_pixel` 로 바꾼다
                row["px"] = [float(r["px"][0]), float(r["px"][1])]
                if r.get("depth") is not None:                                   # 개정 4: 화소의 깊이를 어떻게 읽나 — "floor"(바닥 위 자리, 지금까지의 길)｜"keep"(깊이는 지금 그대로 · 화면 자리만)
                    if r["depth"] not in PX_DEPTH_MODES:
                        raise ValueError(f"contacts 의 depth 는 {PX_DEPTH_MODES} 중 하나: {r['depth']}")
                    row["depth"] = r["depth"]
            if r.get("key") is not None:
                row["key"] = int(r["key"])
            rows.append(row)
        extra = []
        for x in rows:
            for y in rows:
                if x is y or x["kind"] != "planted" or y["kind"] != "planted" or "pos" not in x or "pos" not in y:
                    continue
                if x["start"] < y["start"] <= x["end"] + 1 and float(np.hypot(x["pos"][0] - y["pos"][0], x["pos"][1] - y["pos"][1])) > 0.01:
                    x["end"] = y["start"] - 2
                    extra.append({"start": y["start"] - 1, "end": y["start"] - 1, "kind": "sliding"})
        out[f_] = [r_ for r_ in rows if r_["start"] <= r_["end"]] + extra
    return out


def _explicit_row(rows, row):
    """접지 덧칠의 고정 줄 가운데 접점 · 자리를 적은 것으로서 `row` 와 가장 많이 겹치는 것(없으면 `None`)."""
    best, most = None, 0
    for r in rows or []:
        if r.get("kind") != "planted" or not ("pos" in r or "point" in r):
            continue
        ov = min(int(r["end"]), int(row["end"])) - max(int(r["start"]), int(row["start"])) + 1
        if ov > most:
            best, most = r, ov
    return best


def _pin_reaches(T, rot, root, foot: str, a: int, b: int, point: str, pos, footik_params, fps) -> bool:
    """접점 `point` 를 바닥 자리 `pos` 에 `[a, b]` 내내 못 박을 때 당기지 않고 닿는가 — 발 고정(`lock_feet`, 뿌리 고정 길)을 그 구간만으로 미리 돌려 본다(눕히기 · 접점 오프셋이 같은 계산)."""
    n = rot.shape[0]
    k = "LR".index(foot)
    pl, gr = np.zeros((n, 2), dtype=bool), np.zeros((n, 2), dtype=bool)
    pl[a:b + 1, k] = gr[a:b + 1, k] = True
    iv = {"L": [], "R": []}
    iv[foot] = [{"start": int(a), "end": int(b), "kind": "planted", "point": point}]
    fp = dict(footik_params)
    fp["fps"], fp["shift"] = fps, "none"
    anchors, clamp = {"L": [], "R": []}, {"L": [], "R": []}
    anchors[foot], clamp[foot] = [[float(pos[0]), float(pos[1]), 0.0]], [True]
    _rot, _root, lg = FI.lock_feet(T, rot, root, C.Contacts(grounded=gr, planted=pl, intervals=iv, air=[]), fp, anchor_pos=anchors, cam_center=None, clamp=clamp)
    return not any(c_["short_m"] > 1e-3 or c_.get("viol_frames") for c_ in lg.get("clamped", []))


def reconstrain(job, base: Refined, overrides=None, params=None, hooks: Hooks | None = None, write: bool = False) -> Refined:
    """M4 가 고친 뒤 부른다. **처음 풀이의 판정을 모두 물려받고, 덧칠이 건드린 묶음 · 프레임만 다시 계산한다**(R1.8 · R1.9).

    `base` = 덧칠을 먹인 바탕(`rot_w` · `root_w` 는 고친 그대로 믿는다 — **뿌리는 여기서 움직이지 않는다**). `overrides`:
      - `contacts` = `{"L": [{start, end, kind, point?, pos?, key?}], "R": …}` — 접지 덧칠(`planted`｜`sliding`｜`none`). `point`(`ball｜heel｜mid`)를 주면 그 접점을
        그대로 쓰고, `pos`(`planted` 만)는 **그 접점이 바닥에 닿은 자리**(세계 xy)다 — 구간 내내 거기에 못 박는다. `planted` + `ball｜heel` 은 그 점을 축으로 도는 발이다.
        `px`(`planted` 만, `pos` 대신)는 **그 접점의 화소**다(개정 2 — `footik.contact_from_pixel`). `depth`(개정 4)로 화소의 깊이를 읽는 법을 고른다:
        `"floor"`(기본) = 바닥 위 자리 — 다리가 닿으면 광선이 바닥과 만나는 곳, 아니면 보는 각이 허락하는 만큼만 깊이를 옮기고 나머지는 화소에서 벗어난다.
        `"keep"` = **깊이는 지금 접점 그대로 · 화면 자리만** — 접점이 화소의 광선 위에 놓인다(화면에서 화소와 겹친다). 바닥과의 높이 차는 그 자리의 잔차로 남고
        (`steps.feet.from_pixel[].lift_m` · `contacts[].pos[2]`), 그 높이는 뒤 차례의 다시 풀기가 물려받는다. 광선이 지금 깊이에서 바닥 아래를 지나면 바닥과 만나는 자리에 둔다.
      - `touched` = `[{"range": [a, b], "groups": […]}]` — 자세를 고친 묶음 · 프레임(`TOUCH_GROUPS` 의 이름).
      - `unreadable` = `[{"range": [a, b], "groups": […]｜없음}]` — 그 구간 · 묶음의 '고칠 곳'에 `unreadable` 표시를 단다.
      - `sword_length_m` — 칼 길이(쥔 점 → 끝).
    덧칠이 없으면 결과는 바탕과 같다. 덧칠이 있으면 달라지는 곳은
      - **발**: 접지가 바뀐 구간, 다리를 고친 프레임과 겹치는 고정 구간, 자리(`pos` · 옮긴 발 점)나 접점이 달라진 고정 구간의 그 다리(가장자리 2프레임 포함).
        고정이 풀린 프레임은 IK 앞 회전으로 되돌린다. 못 박는 자리 = ① 덧칠의 `pos` ② 겹치는 바탕 구간의 자리(발 점이 그대로일 때) ③ 구간 안 '뿌리 + 엔진 발 점'의 중앙값.
        **다리가 닿지 않으면 자리를 당긴다**: 구간의 모든 프레임에서 닿는 가장 가까운 바닥 자리 한 곳(`footik.project_reach`)에 못 박고 `foot_target_clamped`
        (심각도 1 — 모자란 cm · 방향 · 화소)를 올린다. 한 자리로는 끝내 닿지 못하는 프레임은 고정에서 풀어 끄는 발로 둔다(`released`).
      - **오른팔을 고친 프레임의 칼**: 칼 방향 · 믿음 · 싣기를 그 프레임만 다시 잰다(칼 훅에는 (가)단계가 고친 보조 점 `kp3d_fix` 를 준다).
    '고칠 곳'(`issues`)은 바탕의 것을 물려받고 덧칠이 건드린 묶음 · 프레임에 걸린 것만 다시 판정한다(줄마다 `groups`).
    중간값(`rot_w_pre` …)이 없는 옛 `refined` 도 같은 길로 돌되 `reconstrain_base_without_intermediates` 를 올린다.
    돌려주는 값 = 새 `Refined`(`version = base.version + 1`). 카메라 · 바닥 · 평활 · 경로는 `base` 의 것이다.
    """
    p = merge_params(params)
    hk = hooks if hooks is not None else default_hooks(job)
    T = sk.load_target()
    d = load_draft(job) if job is not None else None
    if d is None:
        raise SolveError("job_required", "reconstrain 은 작업 폴더의 draft 가 필요하다")
    fps, K = d.fps, d.K
    arrays = base.arrays
    n = d.n
    T_wc = np.asarray(arrays["T_wc"], dtype=np.float64)
    rot = R.hemisphere(np.array(arrays["rot_w"], dtype=np.float64, copy=True))
    root = np.array(arrays["root_w"], dtype=np.float64, copy=True)
    rot_in, root_in = rot.copy(), root.copy()
    rot_pre = None if arrays.get("rot_w_pre") is None else np.asarray(arrays["rot_w_pre"], dtype=np.float64)
    legacy = rot_pre is None
    log: dict = {"schema": "solve-log/1", "n_frames": n, "fps": fps, "steps": {}, "reconstrain": True}
    ov = overrides or {}
    ov_rows = _contact_rows(ov.get("contacts"), n)
    from_px, cut_from_base, unobserved_rows = [], [], []
    if any(ov_rows[f_] for f_ in "LR"):
        # 개정 2(2부): 안 보이는 발(화면 밖 — 엔진이 어림한 발)에 건 접지 줄은 받되 표시한다(`steps.feet.unobserved_rows`). 화면 밖 화소로 준 자리는 근거가 없다 — 쓰지 않는다
        size_px = (_image_size(job) if job is not None else None) or (2.0 * d.cx, 2.0 * d.cy)
        fo_base = None if arrays.get("foot_observed") is None else np.asarray(arrays["foot_observed"], dtype=bool)
        if fo_base is not None:
            for k_, f_ in enumerate("LR"):
                for r_ in ov_rows[f_]:
                    hid = ~fo_base[int(r_["start"]):int(r_["end"]) + 1, k_]
                    if hid.any():
                        unobserved_rows.append({"foot": f_, "range": [int(r_["start"]), int(r_["end"])], "kind": r_["kind"], "unobserved_frames": int(hid.sum())})
        # 개정 2: ① 화소로 준 고정 자리(`px`)를 바닥 자리로 — 보는 각에 맞춰 깊이를 믿는다(`footik.contact_from_pixel`)
        #         ② 자리를 준 고정 줄이 바탕의 고정 구간과 이어 붙었는데 그 접점의 자리가 1 cm 넘게 다르면 이음매 한 프레임을 끄는 발로 뗀다 — 한 구간에 못 박는 자리는 하나다
        sole_b = sk.sole_points(T, rot, sk.fk_heads(T, rot, root))
        base_rows = base.meta.get("contacts") or {}
        # 그림 속 발이 닿는 높이: 바탕의 고정 프레임에서 엔진 발 점(접점)의 세계 높이의 중앙값. 마네킹과 사람의 다리 길이가 달라 z = 0 과 몇 cm 다르다
        z_img = 0.0
        aux_b, names_b = arrays.get("aux_rel_w"), list(d.aux_names or [])
        pl_b = np.asarray(arrays["planted"], dtype=bool)
        if aux_b is not None and C.has_foot_points(names_b) and pl_b.any() and all(f2 in base_rows for f2 in "LR"):
            ct_b = C.Contacts(grounded=np.asarray(arrays["grounded"], dtype=bool), planted=pl_b,
                              intervals={f2: [{"start": int(b_["start"]), "end": int(b_["end"]), "kind": b_["kind"], "point": b_.get("point", "mid")} for b_ in base_rows[f2]] for f2 in "LR"}, air=[])
            z_all = (root[:, None, 2] + C.aux_contact_offsets(np.asarray(aux_b, dtype=np.float64), names_b, ct_b, ball_len=_ball_len(T, p))[..., 2])[pl_b]
            z_img = float(np.clip(np.median(z_all), -0.10, 0.10)) if len(z_all) else 0.0
        for k_, f_ in enumerate("LR"):
            extra = []
            for r_ in ov_rows[f_]:
                if r_["kind"] != "planted":
                    continue
                pt = r_.get("point", "mid")
                track = C.point_track(C.foot_sole(sole_b, k_), pt)
                if r_.get("px") is not None and r_.get("pos") is None:
                    r_["_source"] = "pixel"
                    key = int(np.clip(r_.get("key", r_["start"]), 0, n - 1))
                    if not (0.0 <= r_["px"][0] <= size_px[0] - 1.0 and 0.0 <= r_["px"][1] <= size_px[1] - 1.0):
                        # 화면 밖 화소: 그 발은 보이지 않는다 — 자리는 지금 자리 그대로 두고 적어만 둔다
                        r_["pos"], r_["key"] = [float(track[key][0]), float(track[key][1])], key
                        from_px.append({"foot": f_, "range": [int(r_["start"]), int(r_["end"])], "key": key, "point": pt, "px": [float(r_["px"][0]), float(r_["px"][1])],
                                        "mode": "offscreen_ignored", "pos": [float(track[key][0]), float(track[key][1]), 0.0]})
                        continue
                    cp = dict(FI.contact_from_pixel(K, T_wc[key], r_["px"], track[key], p["footik"]), floor_z_m=0.0, mode="pixel")
                    if r_.get("depth") == "keep":
                        # 개정 4: 깊이는 지금 접점 그대로 두고 화면 자리만 맞춘다 — 접점은 화소의 광선 위에 놓이고, 바닥(z = 0)과의 높이 차는 그 자리의 잔차로 남는다(`lift_m`).
                        # 풀이의 바닥이 화면에서 그림 속 바닥과 어긋난 클립(마네킹의 비율 · 카메라 가정)에서는 화소를 바닥 위 점으로 풀면 깊이를 크게 요구한다
                        zk = float(cp["ray_z_at_depth"])
                        if zk < 0.0 and cp["ray_floor"] is not None:
                            # 광선이 지금 깊이에서 바닥 아래를 지난다 — 발은 바닥을 뚫지 않는다: 광선이 바닥과 만나는 자리(지금보다 카메라 쪽)에 둔다. 화소에는 그대로 박힌다
                            cp = dict(cp, mode="keep_depth", pos=[float(cp["ray_floor"][0]), float(cp["ray_floor"][1]), 0.0], w=1.0, depth_used_m=cp["depth_asked_m"],
                                      px_pinned=[float(r_["px"][0]), float(r_["px"][1])], px_left=0.0, lift_m=0.0)
                            zk = 0.0
                        else:
                            zk = max(zk, 0.0)
                            cp = dict(cp, mode="keep_depth", pos=[float(cp["at_depth"][0]), float(cp["at_depth"][1]), zk], w=0.0, depth_used_m=0.0,
                                      px_pinned=[float(r_["px"][0]), float(r_["px"][1])], px_left=0.0, lift_m=zk)
                        r_["pos"], r_["z"], r_["key"] = [float(cp["pos"][0]), float(cp["pos"][1])], zk, key
                        from_px.append({"foot": f_, "range": [int(r_["start"]), int(r_["end"])], "key": key, "point": pt, "px": [float(r_["px"][0]), float(r_["px"][1])],
                                        **{k2: cp[k2] for k2 in ("mode", "pos", "ray_floor", "floor_z_m", "w", "w_prior", "angle_deg", "depth_asked_m", "depth_used_m", "px_pinned",
                                                                  "px_left", "lift_m")}})
                    elif cp["ray_floor"] is not None and _pin_reaches(T, rot, root, f_, int(r_["start"]), int(r_["end"]), pt, cp["ray_floor"], p["footik"], fps):
                        # ① 화소의 광선이 바닥(z = 0)과 만나는 자리에 구간 내내 다리가 닿는다 → 화소를 그대로 따른다(발 고정과 같은 계산으로 미리 해 본다)
                        cp = dict(cp, pos=list(cp["ray_floor"]), w=1.0, w_reach=1.0, depth_used_m=cp["depth_asked_m"], px_pinned=[float(r_["px"][0]), float(r_["px"][1])], px_left=0.0)
                    else:
                        # ② 닿지 않는다 → 화소의 세로 차이를 깊이로 다 믿지 않는다: 그림 속 발의 높이(z_img)에서 광선을 받고, 보는 각이 허락하는 몫만 깊이를 옮긴다(나머지는 당긴다)
                        cp = dict(FI.contact_from_pixel(K, T_wc[key], r_["px"], track[key], p["footik"], floor_z=z_img), floor_z_m=z_img, mode="depth_prior")
                    if cp["mode"] != "keep_depth":
                        r_["pos"], r_["key"] = [float(cp["pos"][0]), float(cp["pos"][1])], key
                        from_px.append({"foot": f_, "range": [int(r_["start"]), int(r_["end"])], "key": key, "point": pt, "px": [float(r_["px"][0]), float(r_["px"][1])],
                                        **{k2: cp[k2] for k2 in ("mode", "pos", "ray_floor", "floor_z_m", "w", "w_prior", "angle_deg", "depth_asked_m", "depth_used_m", "px_pinned",
                                                                  "px_left")}})
                if r_.get("pos") is None:
                    continue
                for edge in (r_["start"] - 1, r_["end"] + 1):
                    if not 0 <= edge < n or any(x_["start"] <= edge <= x_["end"] for x_ in ov_rows[f_]):
                        continue
                    old_ = next((b_ for b_ in base_rows.get(f_, []) if b_.get("kind") == "planted" and int(b_["start"]) <= edge <= int(b_["end"])), None)
                    if old_ is None:
                        continue
                    a0, b0 = int(old_["start"]), int(old_["end"])
                    was = np.median(track[a0:b0 + 1, :2], axis=0)                        # 바탕 구간에서 같은 접점이 있던 자리
                    if float(np.hypot(was[0] - r_["pos"][0], was[1] - r_["pos"][1])) > 0.01:
                        extra.append({"start": int(edge), "end": int(edge), "kind": "sliding"})
                        cut_from_base.append({"foot": f_, "frame": int(edge), "base": [a0, b0], "row": [int(r_["start"]), int(r_["end"])]})
            ov_rows[f_] = ov_rows[f_] + extra
    has_ct = any(ov_rows[f_] for f_ in "LR")
    touch = touched_points(dict(ov, contacts=ov_rows), n)                                    # 불변 조건에서 빼는 자리(접지 덧칠의 발 포함)
    posed = touched_points({"touched": ov.get("touched")}, n)                                # 자세를 고친 자리만 — 그 다리 · 팔은 고친 그대로 IK · 칼에 넣는다
    leg_touch = {f_: posed[:, list(_LEG_COLS[f_])].any(axis=1) for f_ in "LR"}
    arm_touch = {f_: posed[:, list(_ARM_COLS[f_])].any(axis=1) for f_ in "LR"}
    sword_touch = np.zeros(n, dtype=bool)                                                    # 에이전트가 칼을 정한 프레임
    for row in ov.get("touched") or []:
        if "sword" in (row.get("groups") or []):
            sword_touch[max(0, int(row["range"][0])):min(n - 1, int(row["range"][1])) + 1] = True
    ct_touch = {f_: np.zeros(n, dtype=bool) for f_ in "LR"}                                  # 에이전트가 접지를 정한 프레임
    for f_ in "LR":
        for r_ in ov_rows[f_]:
            ct_touch[f_][r_["start"]:r_["end"] + 1] = True
    # ---- 접지: 처음 풀이의 판정 + 덧칠 ---------------------------------------------------------------------
    g0, pl0 = np.asarray(arrays["grounded"], dtype=bool), np.asarray(arrays["planted"], dtype=bool)
    base_ct = base.meta.get("contacts") or {}
    inv = p["invariant"]
    if "intervals" not in ((params or {}).get("invariant") or {}):
        inv["intervals"] = base.meta.get("solver", {}).get("invariant", {}).get("intervals", inv["intervals"])
    check_intervals = inv["enabled"] and inv["intervals"] and not (inv["mode"] == "clip" and p["trajectory"]["air_model"] == "parabola")
    include_locked = check_intervals or any("locked" in row for rows in base_ct.values() for row in rows)
    sole_w = sk.sole_points(T, rot, sk.fk_heads(T, rot, root))
    if all(f_ in base_ct for f_ in "LR"):
        iv0 = {f_: [{"start": int(r_["start"]), "end": int(r_["end"]), "kind": r_["kind"], "point": r_.get("point", "mid")} for r_ in base_ct[f_]] for f_ in "LR"}
    else:
        iv0 = C.intervals_from_masks(g0, pl0, sole_w, p["contacts"])
    ct = C.Contacts(grounded=g0.copy(), planted=pl0.copy(), intervals={f_: [dict(r_) for r_ in iv0[f_]] for f_ in "LR"},
                    air=C.air_segments(g0, fps, p["contacts"]["air_min_s"]))
    if has_ct:
        ct = C.apply_overrides(ct, {f_: [{"start": r_["start"], "end": r_["end"], "kind": r_["kind"]} for r_ in ov_rows[f_]] for f_ in "LR"}, sole_w, fps, p["contacts"])
    dz = sole_w["heel"][..., 2] - sole_w["ball"][..., 2]

    def annotate(intervals):
        """구간마다 접점과 에이전트가 준 자리(`_ask`)를 단다: 덧칠의 `point` · `pos` → 겹치는 바탕 구간의 접점 → 높이로 고름."""
        for k, f_ in enumerate("LR"):
            for r_ in intervals[f_]:
                r_["_ask"] = None
                if r_["kind"] != "planted":
                    old = _same_row(iv0[f_], r_)
                    r_["point"] = old["point"] if old is not None else "mid"
                    continue
                ex = _explicit_row(ov_rows[f_], r_)
                old = _same_row(iv0[f_], r_) or _overlap_row(iv0[f_], r_)
                if ex is not None and ex.get("point") is not None:
                    r_["point"] = ex["point"]                                                # 에이전트가 준 접점 그대로(다시 고르지 않는다)
                elif old is not None:
                    r_["point"] = old["point"]
                else:
                    r_["point"] = C.pick_point_by_height(dz[:, k], (r_["start"], r_["end"]), p["contacts"]["point_dz"])
                if ex is not None and ex.get("pos") is not None:
                    r_["_ask"] = {"pos": [float(ex["pos"][0]), float(ex["pos"][1]), float(ex.get("z") or 0.0)], "key": ex.get("key"),
                                  "keep_z": ex.get("z") is not None, "source": ex.get("_source", "world")}

    annotate(ct.intervals)
    # ---- 발: 다시 계산할 프레임(다리마다) -------------------------------------------------------------------
    names = list(d.aux_names or [])
    aux = None if arrays.get("aux_rel_w") is None else np.asarray(arrays["aux_rel_w"], dtype=np.float64)
    aux_ref = None if arrays.get("aux_rel_w_ref") is None else np.asarray(arrays["aux_rel_w_ref"], dtype=np.float64)
    have_aux = aux is not None and C.has_foot_points(names)
    foot_cols = {f_: [names.index(f"{s_}_{f_}") for s_ in ("heel", "bigtoe", "smalltoe")] for f_ in "LR"} if have_aux else {}

    def aux_moved(f_, a_, b_) -> bool:
        if not have_aux or aux_ref is None or aux_ref.shape != aux.shape:
            return False
        return bool(np.abs(aux[a_:b_ + 1, foot_cols[f_]] - aux_ref[a_:b_ + 1, foot_cols[f_]]).max() > 1e-9)

    def grow(mask):
        out = mask.copy()
        for s_ in range(1, FOOT_RAMP + 1):
            out[s_:] |= mask[:-s_]
            out[:-s_] |= mask[s_:]
        return out

    def base_row_of(f_, r_):
        return _same_row(base_ct.get(f_), r_) or _overlap_row(base_ct.get(f_), r_)

    def direct_target(side, row):
        if row.get("_ask") is not None:
            return row["_ask"]["source"]
        if aux_moved(side, row["start"], row["end"]):
            return "aux_points"
        return None

    def inherited_lock(side, row):
        a, b = row["start"], row["end"]
        if check_intervals:
            if direct_target(side, row) is not None:
                return True  # 직접 준 자리의 판정은 아래 도달 검사와 당기기·분리가 맡는다.
            if ct_touch[side][a:b + 1].any() or leg_touch[side][a:b + 1].any():
                return None
        old = base_row_of(side, row)
        return old.get("locked") if old is not None else None

    def ask_moved(f_, r_) -> bool:
        ask = r_.get("_ask")
        if ask is None:
            return False
        br = base_row_of(f_, r_)
        if br is None or br.get("pos") is None:
            return True
        bz = float(br["pos"][2]) if len(br["pos"]) > 2 else 0.0
        return float(np.hypot(ask["pos"][0] - br["pos"][0], ask["pos"][1] - br["pos"][1])) > 5e-4 or abs(float(ask["pos"][2]) - bz) > 5e-4

    dirty = {}
    for k, f_ in enumerate("LR"):
        dm = ct.planted[:, k] != pl0[:, k]
        dm |= ct.grounded[:, k] != g0[:, k]
        for r_ in ct.intervals[f_]:
            if r_["kind"] != "planted":
                continue
            a_, b_ = int(r_["start"]), int(r_["end"])
            old = _same_row(iv0[f_], r_)
            if (old is None or old.get("point") != r_.get("point") or bool(leg_touch[f_][a_:b_ + 1].any()) or aux_moved(f_, a_, b_) or ask_moved(f_, r_)
                    or (check_intervals and inherited_lock(f_, r_) is None)):
                dm[a_:b_ + 1] = True
        for r_ in iv0[f_]:                                                                   # 사라졌거나 바뀐 옛 고정 구간
            if r_["kind"] == "planted" and _same_row(ct.intervals[f_], r_) is None:
                dm[int(r_["start"]):int(r_["end"]) + 1] = True
        # 고정이 아닌 프레임에서 다리를 고쳤으면 그 프레임도 다시 본다 — 끄는 발은 발바닥을 바닥에, 뜬 발은 바닥 아래로 내려간 것만 올린다(5.7′ 그대로)
        dm |= leg_touch[f_] & ~ct.planted[:, k]
        dirty[f_] = grow(dm) if dm.any() else dm
    asked_iv = {f_: [dict(r_) for r_ in ct.intervals[f_] if r_["kind"] == "planted" and dirty[f_][int(r_["start"]):int(r_["end"]) + 1].any()] for f_ in "LR"}
    info_feet = {"dirty_frames": {"L": 0, "R": 0}, "repinned": [], "released_frames": {"L": 0, "R": 0}, "clamp_released_frames": {"L": 0, "R": 0}, "clamped": [],
                 "root_moved_frames": 0, "rounds": 0}
    ik_pos = {"L": {}, "R": {}}                                                              # (시작, 끝) → 못 박은 자리
    released = {f_: np.zeros(n, dtype=bool) for f_ in "LR"}
    new_issues: list = []
    direct_targets = []
    if check_intervals:
        for side, rows in ct.intervals.items():
            for row in rows:
                if row["kind"] == "planted" and (source := direct_target(side, row)) is not None:
                    direct_targets.append({"foot": side, "start": int(row["start"]), "end": int(row["end"]), "source": source})
    lock_result, rechecked = {}, {(r["foot"], r["start"], r["end"]) for r in direct_targets}
    if dirty["L"].any() or dirty["R"].any():
        fp = dict(p["footik"])
        fp["fps"] = fps
        fp["shift"] = "none"                                                                 # R1.9: 다시 풀기는 뿌리를 옮기지 않는다 — 닿지 않으면 자리를 당긴다
        rot2, ik_log, sub_iv = rot_in, {"contact_pos": {"L": [], "R": []}, "clamped": [], "unreachable": []}, {"L": [], "R": []}
        for rnd in range(4):
            info_feet["rounds"] = rnd + 1
            work = rot_in.copy()
            for k, f_ in enumerate("LR"):
                if not dirty[f_].any():
                    continue
                bones = [T.idx[b_] for b_ in LEG_BONES[f_]]
                reset = dirty[f_] & ~leg_touch[f_]                                           # 고친 다리는 고친 그대로 IK 에 넣고, 나머지는 IK 앞으로 되돌린다
                if rot_pre is not None and reset.any():
                    fr = np.flatnonzero(reset)
                    work[np.ix_(fr, bones)] = rot_pre[np.ix_(fr, bones)]
            # 다시 계산할 프레임 둘레(가장자리 섞임이 닿는 거리)의 구간을 모두 넣는다 — 이웃한 고정 구간이 빠지면 두 구간 사이의 섞이는 프레임이 바탕과 달라진다.
            # 돌려 넣는 것은 `dirty` 프레임뿐이라 이웃 구간 자체는 바탕 그대로다
            near = {}
            for f_ in "LR":
                m_ = dirty[f_].copy()
                for _ in range(2):
                    m_ = grow(m_)
                near[f_] = m_
            sub_iv = {f_: [dict(r_) for r_ in ct.intervals[f_] if near[f_][int(r_["start"]):int(r_["end"]) + 1].any()] if dirty[f_].any() else [] for f_ in "LR"}
            sub_pl = np.zeros_like(ct.planted)
            sub_gr = np.zeros_like(ct.grounded)
            for k, f_ in enumerate("LR"):
                if dirty[f_].any():
                    sub_gr[:, k] = ct.grounded[:, k] & near[f_]                              # 짧아서 구간 목록에 없는 끄는 프레임도 닿음으로 둔다
                for r_ in sub_iv[f_]:
                    a_, b_ = int(r_["start"]), int(r_["end"])
                    sub_gr[a_:b_ + 1, k] = True
                    if r_["kind"] == "planted":
                        sub_pl[a_:b_ + 1, k] = True
            sub = C.Contacts(grounded=sub_gr, planted=sub_pl, intervals=sub_iv, air=[])
            lock_off = C.aux_contact_offsets(aux, names, sub, ball_len=_ball_len(T, p)) if have_aux else None
            anchors, clamp, keep_z = {"L": [], "R": []}, {"L": [], "R": []}, {"L": [], "R": []}
            for k, f_ in enumerate("LR"):
                for r_ in sub_iv[f_]:
                    if r_["kind"] != "planted":
                        continue
                    a_, b_ = int(r_["start"]), int(r_["end"])
                    br = base_row_of(f_, r_)
                    is_dirty = bool(dirty[f_][a_:b_ + 1].any())
                    kz = False
                    if r_.get("_ask") is not None:
                        anchors[f_].append(list(r_["_ask"]["pos"]))                           # 에이전트가 준 자리(그 접점이 바닥에 닿은 곳)
                        kz = bool(r_["_ask"].get("keep_z"))                                   # 개정 4: 화면 자리만 맞춘 자리는 높이도 그대로 박는다
                    elif br is not None and br.get("pos") is not None and br.get("point", "mid") == r_.get("point") and not aux_moved(f_, a_, b_):
                        anchors[f_].append([float(x) for x in br["pos"]])                    # 바탕의 자리 그대로(발은 있던 곳에 머문다 — 구간이 줄거나 늘기만 해도)
                        kz = len(br["pos"]) > 2 and abs(float(br["pos"][2])) > 1e-9            # 앞 차례에 높이를 그대로 박은 자리는 그 높이를 물려받는다
                    elif lock_off is not None:
                        anchors[f_].append([float(x) for x in np.median(root[a_:b_ + 1] + lock_off[a_:b_ + 1, k], axis=0)])
                    else:
                        anchors[f_].append(None)
                    clamp[f_].append(is_dirty)
                    keep_z[f_].append(kz)
            use_anchor = all(x is not None for f_ in "LR" for x in anchors[f_])
            inherited = {}
            for side in "LR":
                for row in sub_iv[side]:
                    if row["kind"] == "planted":
                        key = (side, row["start"], row["end"])
                        decision = inherited_lock(side, row)
                        if decision is not None:
                            inherited[key] = decision
                        elif check_intervals:
                            rechecked.add(key)
            frame_ctx = {"T": T, "rot_w": work, "K": K, "T_wc": T_wc, "kp2d": arrays.get("kp2d_fix", d.kp2d_e),
                         "valid": d.valid, "obs12": arrays.get("observed12")}
            rot2, _root2, ik_log, sub_locked = _lock_intervals(frame_ctx, root_in, sub, fp, anchors if use_anchor else None, None,
                                                               inv if check_intervals else None, inherited=inherited, clamp=clamp, keep_z=keep_z)
            again = False
            for row in ik_log.get("clamped", []):
                f_ = row["foot"]
                if row["viol_frames"] and dirty[f_][row["start"]:row["end"] + 1].any():      # 한 자리로는 못 닿는 프레임 → 고정에서 푼다(끄는 발)
                    fr = np.asarray(row["viol_frames"], dtype=np.int64)
                    ct.planted[fr, "LR".index(f_)] = False
                    released[f_][fr] = True
                    again = True
            if not again or rnd == 3:
                break
            ct = C.Contacts(grounded=ct.grounded, planted=ct.planted, intervals=C.intervals_from_masks(ct.grounded, ct.planted, sole_w, p["contacts"]),
                            air=ct.air, h=ct.h, v=ct.v, overridden=ct.overridden)
            annotate(ct.intervals)
            for f_ in "LR":
                if released[f_].any():
                    dirty[f_] |= grow(released[f_])
        for k, f_ in enumerate("LR"):
            fr = np.flatnonzero(dirty[f_])
            if len(fr):
                bones = [T.idx[b_] for b_ in LEG_BONES[f_]]
                rot[np.ix_(fr, bones)] = rot2[np.ix_(fr, bones)]
            pins = []
            for row in sub_iv[f_]:
                if row["kind"] == "planted":
                    key = (f_, row["start"], row["end"])
                    lock_result[key] = bool(sub_locked[row["start"], k])
                    if lock_result[key]:
                        pins.append(row)
            for r_, pos in zip(pins, ik_log["contact_pos"][f_], strict=True):
                if not dirty[f_][int(r_["start"]):int(r_["end"]) + 1].any():
                    continue                                                                 # 둘레로만 넣은 이웃 구간 — 바탕의 자리 그대로
                ik_pos[f_][(int(r_["start"]), int(r_["end"]))] = [float(x) for x in pos]
                info_feet["repinned"].append({"foot": f_, "start": int(r_["start"]), "end": int(r_["end"]), "point": r_.get("point")})
            info_feet["released_frames"][f_] = int((dirty[f_] & pl0[:, k] & ~ct.planted[:, k]).sum())      # 고정이었다가 풀린 프레임(덧칠 + 닿지 않아 푼 것)
            info_feet["clamp_released_frames"][f_] = int(released[f_].sum())                               # 그 가운데 한 자리로는 닿지 않아 푼 것
        info_feet["dirty_frames"] = {f_: int(dirty[f_].sum()) for f_ in "LR"}
        info_feet["slide_pulled_frames"] = dict(ik_log.get("slide_pulled_frames", {"L": 0, "R": 0}))     # 바닥에 닿지 못해 엉덩이 쪽으로 당겨 놓은 끄는 발 프레임
        info_feet["skipped"] = ik_log["skipped"]
        new_issues.extend(_skipped_notice(row) for row in ik_log["skipped"])
        # 당긴 자리를 알린다: 처음 달라고 한 고정 구간마다 한 줄
        T_cw = cam.invert_T(T_wc)
        final = {f_: [row for row in ik_log.get("clamped", [])if row["foot"] == f_] for f_ in "LR"}
        for f_ in "LR":
            for r0 in asked_iv[f_]:
                a0, b0 = int(r0["start"]), int(r0["end"])
                rows = [row for row in final[f_] if not (row["end"] < a0 or row["start"] > b0)]
                rel = [[int(a0 + s_), int(a0 + e_)] for s_, e_ in F.mask_to_intervals(released[f_][a0:b0 + 1])]
                if not rows and not rel:
                    continue
                key = (r0.get("_ask") or {}).get("key")
                best = max(rows, key=lambda x: (x["start"] <= (key if key is not None else -1) <= x["end"], x["end"] - x["start"])) if rows else None
                short = float(best["short_m"]) if best is not None else 0.0
                if short <= 1e-3 and not rel:
                    continue
                frame = int(key) if (key is not None and 0 <= int(key) < n) else (int(best["worst_frame"]) if best is not None else a0)
                px = lambda P_: [round(float(v_), 1) for v_ in cam.project(K, cam.apply_T(T_cw[frame], np.asarray(P_, dtype=np.float64)))]
                asked = [float(x) for x in best["asked"]] if best is not None else list((r0.get("_ask") or {}).get("pos") or [float("nan")] * 3)
                pinned = [float(x) for x in best["pinned"]] if best is not None else None
                tw = np.asarray(asked[:2]) - np.asarray(pinned[:2]) if pinned is not None else np.zeros(2)
                tw = tw / max(float(np.linalg.norm(tw)), 1e-12) if short > 1e-6 else np.zeros(2)
                row = {"code": "foot_target_clamped", "severity": 1, "range": [a0, b0], "foot": f_, "point": r0.get("point", "mid"), "groups": ["foot" + f_],
                       "short_cm": round(short * 100.0, 2), "toward": [round(float(tw[0]), 4), round(float(tw[1]), 4)], "asked": asked, "pinned": pinned, "frame": frame,
                       "asked_px": px(asked) if np.isfinite(asked).all() else None, "pinned_px": px(pinned) if pinned is not None else None, "released": rel,
                       "detail": (f"{f_} 발 {a0} ~ {b0} 의 못 박는 자리에 다리가 닿지 않아 {short * 100:.1f} cm 당겨 박았다(뿌리는 그대로 두었다)"
                                  + (f" · 한 자리로는 못 닿는 프레임 {rel} 은 끄는 발로 풀었다" if rel else "")
                                  + " — 목표를 pinned_px 쪽으로 옮기거나 hips 를 toward 쪽으로 옮긴다")}
                new_issues.append(row)
                info_feet["clamped"].append({k_: v_ for k_, v_ in row.items() if k_ not in ("code", "severity", "detail", "groups")})
        for u in ik_log.get("unreachable", []):
            fr = [int(x) for x in u["frames"] if dirty[u["foot"]][int(x)]]
            if fr:
                new_issues.append({"code": "ik_unreachable", "range": [min(fr), max(fr)], "severity": 2, "foot": u["foot"], "groups": ["leg" + u["foot"]],
                                   "detail": f"{u['foot']} 발 IK 가 닿지 못한 프레임 {len(fr)}개: {fr[:12]}{'…' if len(fr) > 12 else ''}"})
        rot = R.hemisphere(rot)
    info_feet["from_pixel"], info_feet["cut_from_base"] = from_px, cut_from_base             # 개정 2: 화소로 준 자리를 어떻게 읽었나 · 바탕 구간에서 떼어 낸 이음매
    info_feet["unobserved_rows"] = unobserved_rows                                           # 개정 2(2부): 안 보이는 발에 건 접지 줄(받되 표시)
    log["steps"]["feet"] = info_feet
    log["steps"]["footik"] = {"direct_targets": direct_targets, "skipped": info_feet.get("skipped", [])}
    # ---- 손 · 무기: 판정은 물려받고, 오른팔을 고친 프레임의 칼만 다시 잰다 ----------------------------------------
    sword_dir = np.array(arrays["sword_dir_w"], dtype=np.float64, copy=True)
    sword_conf = np.array(arrays["sword_conf"], dtype=np.float64, copy=True)
    two = np.array(arrays["two_hand"], dtype=np.float64, copy=True)
    applied = np.asarray(arrays["sword_applied"], dtype=bool).copy() if arrays.get("sword_applied") is not None else None
    sword_meta, grip = dict(base.meta.get("sword") or {}), base.meta.get("grip", [])
    L_fix = ov.get("sword_length_m")
    if L_fix is not None and float(L_fix) > 0:
        sword_meta.update({"length_m": float(L_fix), "length_fixed": True})                  # 에이전트가 정한 칼 길이 — 다음 차례도 이 값을 쓴다
    L_fix = float(sword_meta["length_m"]) if sword_meta.get("length_fixed") else None
    info_hands = {"sword_frames": 0, "two_hand": "inherited", "sword_length_fixed": L_fix}
    fr_arm = arm_touch["R"]
    if fr_arm.any() and hk.sword is not None and hk.apply_sword is not None:
        info: dict = {}
        cam_ = {"T_wc": T_wc, "K": K, "static": bool(base.meta["camera"].get("static", True))}
        kp3 = arrays.get("kp3d_fix")
        dv = d.view(kp3d_c=np.asarray(kp3, dtype=np.float64) if kp3 is not None else d.kp3d_c)
        if L_fix is not None:
            dv["sword_length_m"] = L_fix
        dir_new, conf_new, _len = hk.sword(dv, cam_, rot, root, info)
        amin = float(p.get("hands", {}).get("sword_apply_min", 0.0))
        m_new = sword_apply_mask(conf_new, amin, fps, float(p.get("hands", {}).get("sword_apply_min_s", 0.2)))
        sword_dir[fr_arm], sword_conf[fr_arm] = np.asarray(dir_new, dtype=np.float64)[fr_arm], np.asarray(conf_new, dtype=np.float64)[fr_arm]
        if applied is None:
            applied = np.zeros(n, dtype=bool)
        applied[fr_arm] = m_new[fr_arm]
        conf_apply = np.where(fr_arm & applied, np.maximum(sword_conf, 1e-3), 0.0)
        rot = R.hemisphere(hk.apply_sword(T, rot, sword_dir, conf_apply))
        info_hands["sword_frames"] = int(fr_arm.sum())
        for iss in info.get("issues", []):
            if iss.get("code") == "sword_low_conf":                                          # 다시 잰 프레임에 걸린 조각만
                new_issues.extend(_cut_issue(iss, ~fr_arm, max(1, int(round(0.3 * fps)))))
            else:
                new_issues.append(iss)
    log["steps"]["hands"] = info_hands
    # ---- 고칠 곳: 바탕의 것을 물려받고, 덧칠이 건드린 묶음 · 프레임에 걸린 것만 다시 판정한다 ----------------------------
    issues: list = []
    n_sword_min = max(1, int(round(0.3 * fps)))
    for it in base.meta.get("issues", []) or []:
        it = dict(it)
        it.setdefault("groups", issue_groups(it))
        code, gs = it.get("code"), it["groups"]
        foot = next((g_[-1] for g_ in gs if g_ in ("footL", "footR", "legL", "legR")), None) if len(gs) == 1 else None
        if code in ("reconstrain_off_engine_2d", "reconstrain_base_without_intermediates"):
            continue                                                                         # 차례마다 새로 판정한다
        if code == "sword_low_conf":
            issues.extend(_cut_issue(it, sword_touch | (fr_arm if info_hands["sword_frames"] else np.zeros(n, dtype=bool)), n_sword_min))
        elif code == "contact_doubt" and foot is not None:
            issues.extend(_cut_issue(it, ct_touch[foot], 3))                                 # 에이전트가 그 발의 접지를 정한 구간
        elif code == "foot_lock_skipped" and foot is not None:
            mask = ct_touch[foot].copy()
            for side, a, b in rechecked:
                if side == foot:
                    mask[a:b + 1] = True
            issues.extend(_cut_issue(it, mask))
        elif code == "ik_unreachable" and foot is not None:
            issues.extend(_cut_issue(it, dirty[foot], 1))
        elif code == "foot_target_clamped" and foot is not None:
            a_, b_ = max(0, int(it["range"][0])), min(n - 1, int(it["range"][1]))
            if not dirty[foot][a_:b_ + 1].any():
                issues.append(it)
        else:
            issues.append(it)
    issues.extend(new_issues)
    if legacy:
        issues.append({"code": "reconstrain_base_without_intermediates", "range": [0, n - 1], "severity": 1,
                       "detail": "이 풀이 결과에는 다시 풀기가 물려받을 중간값(rot_w_pre · kp3d_fix · sword_applied)이 없다(옛 판) — 고정이 풀린 발을 IK 앞으로 되돌리지 "
                                 "못하고 칼 훅은 고치기 전 보조 점을 본다. `m3.solve` 를 다시 돌리면 채워진다"})
    # ---- 산출 -----------------------------------------------------------------------------------------
    doc = {}
    locked = ct.planted.copy()
    for f_ in "LR":
        rows = []
        for r_ in ct.intervals[f_]:
            row = {"start": int(r_["start"]), "end": int(r_["end"]), "kind": r_["kind"], "point": r_.get("point", "mid"), "pos": None}
            if r_["kind"] == "planted":
                key = (row["start"], row["end"])
                old = base_row_of(f_, r_)
                row["pos"] = ik_pos[f_].get(key, old.get("pos") if old is not None else None)
                if include_locked:
                    row["locked"] = lock_result.get((f_, *key), old.get("locked", True) if old is not None else True)
                    if not row["locked"]:
                        row["pos"] = None
                        locked[row["start"]:row["end"] + 1, "LR".index(f_)] = False
            rows.append(row)
        doc[f_] = rows
    air_old = {(int(a_.get("takeoff", -1)), int(a_.get("land", -1))): a_ for a_ in base.meta.get("air", [])}
    if has_ct:
        air = [dict(a_, g=float(air_old.get((int(a_.get("takeoff", -1)), int(a_.get("land", -1))), {}).get("g", p["trajectory"]["g0"]))) for a_ in ct.air]
    else:
        air = [dict(a_) for a_ in base.meta.get("air", [])]
    res = {"rot_w": rot, "root_w": root}
    log["steps"]["invariant"] = _reconstrain_invariant(T, K, T_wc, arrays.get("kp2d_fix"), d.valid, base, res, dict(ov, contacts=ov_rows), issues)
    for it in issues:
        it.setdefault("groups", issue_groups(it))
    issues = finish_issues(mark_unreadable(issues, ov.get("unreadable"), n))                 # 개정 2: actionable · 이어 붙은 줄 합치기(물려받은 조각 + 다시 잰 조각)
    changed = np.abs(rot - rot_in).max(axis=(1, 2)) > 1e-9
    log["steps"]["reconstrain"] = {"mode": "inherit", "legacy_base": bool(legacy), "contacts_overridden": has_ct, "touched_points": int(touch.sum()),
                                   "frames_changed": int((changed | (np.abs(root - root_in).max(axis=1) > 1e-9)).sum())}
    issues.sort(key=lambda x: (-int(x["severity"]), x["range"][0]))
    meta = dict(base.meta)
    meta.update({"version": int(base.meta.get("version", 0)) + 1, "contacts": doc, "air": air, "sword": sword_meta if sword_meta else base.meta.get("sword"),
                 "grip": grip, "issues": issues})
    if "intervals" in ((params or {}).get("invariant") or {}):
        solver = dict(meta.get("solver") or {})
        solver["invariant"] = {**solver.get("invariant", {}), **{k: inv[k] for k in ("intervals", "tol_leg", "leg_min_frames")}}
        meta["solver"] = solver
    new_arrays = dict(arrays)
    if include_locked:
        new_arrays["locked"] = locked.astype(np.uint8)
    new_arrays.update({"rot_w": rot, "root_w": root, "grounded": ct.grounded.astype(np.uint8), "planted": ct.planted.astype(np.uint8),
                       "sword_dir_w": sword_dir, "sword_conf": sword_conf, "two_hand": two})
    if applied is not None:
        new_arrays["sword_applied"] = applied.astype(np.uint8)
    if have_aux:
        new_arrays["aux_rel_w_ref"] = np.array(aux, copy=True)                               # 지금의 못 박은 자리는 이 발 점에서 나왔다
    if rot_pre is not None and (leg_touch["L"].any() or leg_touch["R"].any()):
        # 에이전트가 고친 다리의 'IK 앞 회전'은 고친 그 자세다 — 다음 차례에 그 프레임을 다시 계산할 때 처음 풀이의 값으로 되돌아가지 않게 물려 준다
        pre_new = np.array(rot_pre, copy=True)
        for f_ in "LR":
            fr = np.flatnonzero(leg_touch[f_])
            if len(fr):
                bones = [T.idx[b_] for b_ in LEG_BONES[f_]]
                pre_new[np.ix_(fr, bones)] = rot_in[np.ix_(fr, bones)]
        new_arrays["rot_w_pre"] = pre_new
    base_log = getattr(base, "log", None) or {}
    for key in ("lock_residual_cm", "depth_adjust_cm"):
        if key in base_log:
            log[key] = base_log[key]
    out = Refined(meta=meta, arrays=new_arrays, log=_jsonable(log))
    if write:
        out.save(job.path("m3"))
    return out

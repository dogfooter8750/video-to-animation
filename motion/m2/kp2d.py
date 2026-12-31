# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""채점용 2D (T08). 엔진 기술 설계 2.3절 `kp2d.json` · 4.3절 · 8.2절 `m2.kp2d`.

MediaPipe Pose Landmarker(heavy) + Hand Landmarker 를 이 PC(GPU 없이)에서 프레임마다 돌려 COCO 17점 · MediaPipe 33점 · 손 21점을 낸다.
사람 선택과 관절 위치 확인에 쓰는 보조 측정값이다.

  coco17_from_mp33(lm)        33점(화소) → COCO 17 `[17,3]` = `[u, v, visibility]`
  MediaPipeRunner             한 프레임 추론(사람 자르기 · 손 자르기 · 화소 좌표로 되돌리기)
  compute_kp2d(job, …)        프레임 전부 돌려 `kp2d.json` 내용(dict)을 만든다
  run_kp2d(job)               단계 `m2.kp2d`: 위 + 바꿔치기 저장 + 겹침 영상 `m2/kp2d-overlay.mp4`

자르기(4.3절 1번): SAM 2 상자(`m1/track.json` 의 `frames[i].box`)를 25% 키운 정사각(한 변 최소 256 px)으로 자른다. 상자가 없으면
(M1 을 아직 안 돌린 작업 · 놓친 프레임) 화면 전체에 `num_poses = 1` 로 돌린다. 자른 창이 움직이므로 프레임마다 독립인 IMAGE 모드만 쓴다.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..io import inputs_hash, read_json, sha256_file, write_json
from ..jobs import Job, JobError
from ..m0_input import _tool, iter_frames, read_clip
from ..models import state
from ..paths import PINS, model_root, child_env

SCHEMA = "kp2d/1"
MODELS_DIR = model_root() / "mediapipe"
POSE_MODEL = "pose_landmarker_heavy.task"
HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"

TRACK_JSON = "m1/track.json"
KP2D_JSON = "m2/kp2d.json"
KP2D_OVERLAY = "m2/kp2d-overlay.mp4"

COCO17 = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
#: COCO 17 의 번호 → MediaPipe 33점 번호(2.3절: 코 0 · 눈 2/5 · 귀 7/8 · 어깨 11/12 · 팔꿈치 13/14 · 손목 15/16 · 엉덩이 23/24 · 무릎 25/26 · 발목 27/28)
MP_OF_COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
#: COCO 뼈대 선(겹침 그림)
COCO_EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (0, 1), (0, 2), (1, 3), (2, 4))
#: MediaPipe 몸 점 번호(손목 · 손가락 밑 점) — 손 자를 때
MP_WRIST = {"L": 15, "R": 16}
MP_HAND_PTS = {"L": (17, 19, 21), "R": (18, 20, 22)}   # 새끼 · 검지 · 엄지

CROP_MARGIN = 1.25          # 상자를 25% 키운다
CROP_MIN_SIDE = 256.0       # 한 변 최소 256 px
CROP_MAX_OUT = 640          # 자른 그림을 이보다 크게 넘기지 않는다(느려질 뿐 이득이 없다)
HAND_MIN_SIDE = 112.0
HAND_SIDE_K = 2.8           # 손목 ~ 손가락 밑 점 거리의 몇 배를 한 변으로 자르나
VIS_MIN_FOR_HAND = 0.3      # 손목 가시성이 이보다 낮으면 손을 찾지 않는다


# ---------------------------------------------------------------------------
# 번호 대응
# ---------------------------------------------------------------------------
def coco17_from_mp33(lm) -> np.ndarray:
    """MediaPipe 33점 → COCO 17 `[17,3]` = `[u, v, c]`. `lm` = `[33, ≥4]`(열: u, v, z, visibility, [presence])이고 `c` = `visibility`(열 3)."""
    a = np.asarray(lm, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 33 or a.shape[1] < 4:
        raise ValueError(f"33점 × (u, v, z, visibility …) 배열이어야 한다: {a.shape}")
    idx = list(MP_OF_COCO)
    return np.stack([a[idx, 0], a[idx, 1], a[idx, 3]], axis=1)


# ---------------------------------------------------------------------------
# 상자 · 자르기
# ---------------------------------------------------------------------------
def crop_window(box, margin: float = CROP_MARGIN, min_side: float = CROP_MIN_SIDE) -> tuple[float, float, float]:
    """상자 `[x0,y0,x1,y1]` → 자를 정사각 `(x0, y0, side)`(화소). 긴 변의 `margin` 배, 한 변 최소 `min_side`."""
    x0, y0, x1, y1 = (float(v) for v in box)
    side = max(max(x1 - x0, y1 - y0) * margin, min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def crop_image(img: np.ndarray, x0: float, y0: float, side: float, max_out: int = CROP_MAX_OUT) -> tuple[np.ndarray, float]:
    """정사각 `(x0, y0, side)` 를 잘라 `out × out` 으로(화면 밖은 검게). 돌려주는 값 = (그림, 배율 `k = out/side`)."""
    out = int(round(min(side, max_out)))
    out = max(out, 16)
    k = out / side
    M = np.array([[k, 0.0, -k * x0], [0.0, k, -k * y0]], dtype=np.float64)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)), k


def valid_box(box) -> bool:
    if box is None:
        return False
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return False
    return x1 - x0 >= 8 and y1 - y0 >= 8


def _bbox_iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ---------------------------------------------------------------------------
# 한 프레임 추론
# ---------------------------------------------------------------------------
@dataclass
class PoseResult:
    lm: np.ndarray          # [33,5] 화소 좌표 u, v, z(화소 단위로 곱함 — x 와 같은 눈금), visibility, presence
    world: np.ndarray       # [33,3] 세계 좌표(m, 엉덩이 가운데가 원점). 자른 창의 그림 축을 그대로 쓴다
    window: tuple           # (x0, y0, side) 실제로 돌린 창. 화면 전체면 (0, 0, max(W, H))
    box_iou: float          # 따라간 상자와의 겹침(상자가 없으면 1.0)


@dataclass
class HandResult:
    lm: np.ndarray          # [21,3] 화소 좌표 u, v, z(화소 단위)
    world: np.ndarray       # [21,3] 세계 좌표(m, 손 기하 중심이 원점)
    score: float            # 손 검출 점수(handedness 점수)


def model_path(name: str, models_dir=None) -> Path:
    p = Path(models_dir) / name if models_dir is not None else MODELS_DIR / name
    if state(p, PINS["files"]["mediapipe/" + name]) != "ready":
        raise JobError("model_missing", "모델을 준비하려면 models 명령을 실행해 주세요.")
    return p


def mediapipe_version() -> str:
    import mediapipe as mp
    return getattr(mp, "__version__", "unknown")


class MediaPipeRunner:
    """Pose Landmarker(heavy) + Hand Landmarker 를 IMAGE 모드로 든다. 스레드 안전하지 않다(작업 하나에 하나)."""

    def __init__(self, models_dir=None, with_hands: bool = True, num_poses: int = 3,
                 min_pose_conf: float = 0.5, min_hand_conf: float = 0.4):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self._vision = vision
        self.pose_path = model_path(POSE_MODEL, models_dir)
        self.hand_path = model_path(HAND_MODEL, models_dir) if with_hands else None
        self.pose_lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self.pose_path.read_bytes()), running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses, min_pose_detection_confidence=min_pose_conf, min_pose_presence_confidence=min_pose_conf,
            output_segmentation_masks=False))
        self.hand_lm = None
        if with_hands:
            self.hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=self.hand_path.read_bytes()), running_mode=vision.RunningMode.IMAGE,
                num_hands=1, min_hand_detection_confidence=min_hand_conf, min_hand_presence_confidence=min_hand_conf))

    def close(self) -> None:
        for m in (self.pose_lm, self.hand_lm):
            if m is not None:
                m.close()
        self.pose_lm = self.hand_lm = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def weights_sha256(self) -> dict:
        d = {"pose": sha256_file(self.pose_path)}
        if self.hand_path is not None:
            d["hand"] = sha256_file(self.hand_path)
        return d

    # --- 내부 ---
    def _image(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    # --- 몸 ---
    def pose(self, img_bgr: np.ndarray, box=None) -> PoseResult | None:
        """한 프레임의 사람 하나. `box` 가 있으면 그 둘레를 잘라 돌리고, 여러 명이 잡히면 상자와 가장 겹치는 사람을 고른다.
        못 잡으면 `None`. 좌표는 정본 프레임의 화소."""
        H, W = img_bgr.shape[:2]
        if valid_box(box):
            x0, y0, side = crop_window(box)
            crop, k = crop_image(img_bgr, x0, y0, side)
            res = self.pose_lm.detect(self._image(crop))
            ow = oh = crop.shape[0]
            sx = sy = 1.0 / k          # 자른 그림 화소 → 정본 화소
            ox, oy = x0, y0
            zs = side
            window = (x0, y0, side)
        else:
            res = self.pose_lm.detect(self._image(img_bgr))
            ow, oh = W, H
            sx = sy = 1.0
            ox = oy = 0.0
            zs = float(W)
            window = (0.0, 0.0, float(max(W, H)))
        if not res.pose_landmarks:
            return None
        best, best_iou = 0, -1.0
        pts_all = []
        for n, person in enumerate(res.pose_landmarks):
            a = np.array([[p.x * ow * sx + ox, p.y * oh * sy + oy] for p in person])
            vis = np.array([p.visibility if p.visibility is not None else 0.0 for p in person])
            seen = a[vis >= 0.3] if (vis >= 0.3).sum() >= 4 else a
            bb = (seen[:, 0].min(), seen[:, 1].min(), seen[:, 0].max(), seen[:, 1].max())
            pts_all.append((a, bb))
            if valid_box(box):
                iou = _bbox_iou(bb, [float(v) for v in box])
                if iou > best_iou:
                    best, best_iou = n, iou
        if not valid_box(box):
            best, best_iou = 0, 1.0
        person = res.pose_landmarks[best]
        world = res.pose_world_landmarks[best]
        lm = np.zeros((33, 5))
        for j, p in enumerate(person):
            lm[j] = (p.x * ow * sx + ox, p.y * oh * sy + oy, p.z * ow * sx,
                     p.visibility if p.visibility is not None else 0.0, p.presence if p.presence is not None else 0.0)
        wd = np.array([[p.x, p.y, p.z] for p in world], dtype=np.float64)
        return PoseResult(lm=lm, world=wd, window=window, box_iou=float(max(best_iou, 0.0)))

    # --- 손 ---
    def hand(self, img_bgr: np.ndarray, pose_lm: np.ndarray, side: str) -> HandResult | None:
        """몸 추정의 손목 둘레를 잘라 Hand Landmarker 를 돌린다(`side` = "L" 왼손 · "R" 오른손, 사람 기준). 못 찾으면 `None`."""
        if self.hand_lm is None:
            return None
        w = pose_lm[MP_WRIST[side]]
        if w[3] < VIS_MIN_FOR_HAND:
            return None
        pts = pose_lm[list(MP_HAND_PTS[side]), :2]
        fm = pts.mean(axis=0)
        ext = float(np.max(np.linalg.norm(pts - w[:2], axis=1)))
        cx, cy = w[0] + 1.2 * (fm[0] - w[0]), w[1] + 1.2 * (fm[1] - w[1])
        s = max(HAND_SIDE_K * ext, HAND_MIN_SIDE)
        x0, y0 = cx - s / 2, cy - s / 2
        crop, k = crop_image(img_bgr, x0, y0, s, max_out=320)
        res = self.hand_lm.detect(self._image(crop))
        if not res.hand_landmarks:
            return None
        out = crop.shape[0]
        hand = res.hand_landmarks[0]
        lm = np.array([[p.x * out / k + x0, p.y * out / k + y0, p.z * s] for p in hand])
        world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
        score = float(res.handedness[0][0].score) if res.handedness and res.handedness[0] else 0.0
        return HandResult(lm=lm, world=world, score=score)


# ---------------------------------------------------------------------------
# 작업 하나 전체
# ---------------------------------------------------------------------------
def read_track_boxes(job: Job, n: int) -> list:
    """`m1/track.json` 이 있으면 프레임마다 상자(없는 프레임은 `None`). 없으면 모두 `None`."""
    p = job.path(TRACK_JSON)
    if not p.is_file():
        return [None] * n
    doc = read_json(p)
    boxes = [None] * n
    for rec in doc.get("frames", []):
        i = rec.get("i")
        if isinstance(i, int) and 0 <= i < n and valid_box(rec.get("box")):
            boxes[i] = [float(v) for v in rec["box"]]
    return boxes


def _r(a, nd=3) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def compute_kp2d(job: Job, runner: MediaPipeRunner | None = None, progress=None, frames=None, boxes=None, seen=None) -> dict:
    """프레임마다 돌려 `kp2d.json` 내용(2.3절)을 만든다. `frames`(BGR 프레임 반복자)와 `boxes` 를 주면 그것을 쓴다(시험용).
    `seen(i, 33점 또는 None)` 은 프레임마다 찾은 것을 `progress` 보다 먼저 알려 준다(화면에 보이는 용도)."""
    clip = read_clip(job)
    n = clip["frames"]
    own = runner is None
    runner = runner or MediaPipeRunner()
    try:
        boxes = boxes if boxes is not None else read_track_boxes(job, n)
        coco_frames, mp_frames, hand_frames = [], [], {"L": [], "R": []}
        detected = []
        it = frames if frames is not None else iter_frames(job)
        for i, img in enumerate(it):
            pr = runner.pose(img, boxes[i] if i < len(boxes) else None)
            if pr is None:
                coco_frames.append({"i": i, "kp": [[0.0, 0.0, 0.0]] * 17})
                mp_frames.append({"i": i, "lm": None})
                for s in ("L", "R"):
                    hand_frames[s].append({"i": i, "lm": None, "score": 0.0})
                detected.append(False)
            else:
                coco_frames.append({"i": i, "kp": _r(coco17_from_mp33(pr.lm), 3)})
                mp_frames.append({"i": i, "lm": _r(pr.lm, 3)})
                for s in ("L", "R"):
                    hr = runner.hand(img, pr.lm, s)
                    hand_frames[s].append({"i": i, "lm": _r(hr.lm, 3) if hr else None, "score": round(hr.score, 4) if hr else 0.0})
                detected.append(True)
            if seen is not None:
                seen(i, None if pr is None else pr.lm)
            if progress is not None:
                progress(i + 1, n)
        if len(detected) != n:
            raise JobError("frame_count_mismatch", f"푼 프레임 {len(detected)} ≠ clip.json {n}")
        return {
            "schema": SCHEMA,
            "source": {"name": "mediapipe-pose-heavy", "version": f"mediapipe-{mediapipe_version()}", "license": "Apache-2.0"},
            "fps": clip["fps"]["num"] / clip["fps"]["den"], "width": clip["width"], "height": clip["height"],
            "sets": {
                "coco17": {"joints": list(COCO17), "frames": coco_frames},
                "mp33": {"frames": mp_frames},
                "hands": {"L": {"frames": hand_frames["L"]}, "R": {"frames": hand_frames["R"]}},
            },
            "detected": detected,
            "crop": {"used_track_boxes": any(b is not None for b in boxes), "margin": CROP_MARGIN, "min_side": CROP_MIN_SIDE},
        }
    finally:
        if own:
            runner.close()


def load_coco17(src) -> dict:
    """`kp2d.json`(`sets.coco17`)이든 일반 JSON(평평한 꼴)이든 같은 꼴로 읽는다.
    돌려주는 값: `{"joints": [...17], "kp": ndarray[N,17,3], "detected": ndarray[N] bool, "fps", "width", "height"}`."""
    d = read_json(src) if isinstance(src, (str, Path)) else src
    if "sets" in d:
        c = d["sets"]["coco17"]
        frames, joints = c["frames"], c["joints"]
        det = np.array(d.get("detected", [True] * len(frames)), dtype=bool)
    else:
        frames, joints = d["frames"], d["joints"]
        det = np.ones(len(frames), dtype=bool)
    order = sorted(range(len(frames)), key=lambda t: frames[t]["i"])
    kp = np.array([frames[t]["kp"] for t in order], dtype=np.float64)
    return {"joints": list(joints), "kp": kp, "detected": det[: len(kp)], "fps": d.get("fps"), "width": d.get("width"), "height": d.get("height")}


# ---------------------------------------------------------------------------
# 겹침 영상
# ---------------------------------------------------------------------------
def draw_coco(img: np.ndarray, kp: np.ndarray, conf_min: float = 0.3, scale: float = 1.0) -> np.ndarray:
    """COCO 17 뼈대를 그린다(왼쪽 주황 · 오른쪽 하늘 · 가운데 연두)."""
    col_l, col_r, col_c = (0, 140, 255), (255, 170, 0), (80, 220, 120)

    def color(a, b):
        left = {1, 3, 5, 7, 9, 11, 13, 15}
        right = {2, 4, 6, 8, 10, 12, 14, 16}
        if a in left and b in left:
            return col_l
        if a in right and b in right:
            return col_r
        return col_c

    th = max(2, int(round(3 * scale)))
    for a, b in COCO_EDGES:
        if kp[a, 2] >= conf_min and kp[b, 2] >= conf_min:
            cv2.line(img, (int(kp[a, 0] * scale), int(kp[a, 1] * scale)), (int(kp[b, 0] * scale), int(kp[b, 1] * scale)), color(a, b), th, cv2.LINE_AA)
    for j in range(17):
        if kp[j, 2] >= conf_min:
            cv2.circle(img, (int(kp[j, 0] * scale), int(kp[j, 1] * scale)), th + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def write_overlay(job: Job, kp2d: dict, out=None, long_side: int = 960) -> Path:
    """`m2/kp2d-overlay.mp4`: 정본 클립 위에 COCO 뼈대와 프레임 번호(긴 변을 `long_side` 로 줄인다)."""
    clip = read_clip(job)
    w, h = clip["width"], clip["height"]
    scale = min(1.0, long_side / max(w, h))
    ow, oh = int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2
    kp = load_coco17(kp2d)
    out = Path(out) if out is not None else job.path(KP2D_OVERLAY)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
           "-r", f"{clip['fps']['num']}/{clip['fps']['den']}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, env=child_env(), stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for i, img in enumerate(iter_frames(job)):
            small = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
            if i < len(kp["kp"]) and kp["detected"][i]:
                draw_coco(small, kp["kp"][i], scale=ow / w)
            cv2.putText(small, f"{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            proc.stdin.write(small.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise JobError("ffmpeg_failed", f"kp2d 겹침 영상: {err.strip()[-300:]}")
    except BaseException:
        proc.kill()
        raise
    return out


# ---------------------------------------------------------------------------
# 단계 `m2.kp2d`
# ---------------------------------------------------------------------------
def run_kp2d(job: Job, runner: MediaPipeRunner | None = None, overlay: bool = True, progress=None, seen=None) -> dict:
    """단계 `m2.kp2d`(8.2절). 입력(클립 · 있으면 `track.json` · 모델 해시 · 자르기 값)이 같고 산출물이 있으면 건너뛴다. 돌려주는 값 = `kp2d.json` 내용."""
    clip_path = job.path("clip.mp4")
    track = job.path(TRACK_JSON)
    paths = [clip_path] + ([track] if track.is_file() else [])
    opts = {"pose": sha256_file(model_path(POSE_MODEL)), "hand": sha256_file(model_path(HAND_MODEL)), "mediapipe": mediapipe_version(),
            "margin": CROP_MARGIN, "min_side": CROP_MIN_SIDE, "overlay": bool(overlay)}
    inp = inputs_hash(paths, opts)
    out_json = job.path(KP2D_JSON)
    outs = [out_json] + ([job.path(KP2D_OVERLAY)] if overlay else [])
    if not job.stage_begin("m2.kp2d", inp):
        return read_json(out_json)
    try:
        def prog(done, total):
            if done == total or done % 10 == 0:
                job.stage_progress("m2.kp2d", done, total)
            if progress is not None:
                progress(done, total)

        doc = compute_kp2d(job, runner=runner, progress=prog, seen=seen)
        write_json(out_json, doc)
        if overlay:
            write_overlay(job, doc)
        det = sum(1 for d in doc["detected"] if d)
        job.log("m2.kp2d", f"MediaPipe 2D {det}/{len(doc['detected'])} 프레임에서 사람을 잡았다(상자 {'사용' if doc['crop']['used_track_boxes'] else '없음 — 화면 전체'})")
        job.stage_end("m2.kp2d", outs, progress={"done": len(doc["detected"]), "total": len(doc["detected"])})
        return doc
    except JobError as e:
        job.stage_fail("m2.kp2d", e.code, e.message)
        raise
    except Exception as e:  # 예기치 못한 오류도 단계 기록에 남긴다
        job.stage_fail("m2.kp2d", "unexpected", f"{type(e).__name__}: {e}")
        raise

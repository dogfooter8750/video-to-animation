# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""In-process SAM 2 tracking for a single prepared, verified clip."""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .. import models
from ..io import inputs_hash, read_json, write_bytes_atomic, write_json
from ..m0_input import iter_frames, read_clip
from ..paths import PINS, VERSION, model_root
from . import FrameIssue, quality, sam2_frames
from .glance import Glance, outline
from .worker import checked_sources, check_file


OBJ_ID = 1
SCORE_KEY = "object_score_logits"


def pack_masks(masks) -> bytes:
    """`bool[N,H,W]` → `np.packbits`(프레임마다) 뒤 npz(zlib). 다음 단계에서 `unpack_masks`로 푼다."""

    n, h, w = masks.shape
    buf = io.BytesIO()
    np.savez_compressed(buf, bits=np.packbits(masks.reshape(n, -1), axis=1), shape=np.array([n, h, w], dtype=np.int32))
    return buf.getvalue()


def unpack_masks(blob: bytes):
    """`pack_masks` 의 반대. `bool[N,H,W]`."""

    with np.load(io.BytesIO(blob)) as z:
        n, h, w = (int(v) for v in z["shape"])
        return np.unpackbits(z["bits"], axis=1, count=h * w).reshape(n, h, w).astype(bool)


def masks_at(path, frames):
    """`(frame, mask)` for a few frames of `pack_masks`, without unpacking the rest."""
    with np.load(path) as z:
        _, h, w = (int(v) for v in z["shape"])
        bits = z["bits"]
    for i in frames:
        yield i, np.unpackbits(bits[i], count=h * w).reshape(h, w).astype(bool)


def iou(a, b) -> float | None:

    u = int(np.logical_or(a, b).sum())
    if u == 0:
        return None
    return float(np.logical_and(a, b).sum()) / u


def frame_stats(masks, scores, rt_iou) -> list[dict]:
    """Record inclusive pixel boxes, mask geometry, object scores and round-trip IoU."""

    n, h, w = masks.shape
    xs_axis = np.arange(w, dtype=np.float64)
    ys_axis = np.arange(h, dtype=np.float64)
    out = []
    for i in range(n):
        m = masks[i]
        colsum = m.sum(axis=0, dtype=np.int64)
        rowsum = m.sum(axis=1, dtype=np.int64)
        area = int(colsum.sum())
        rec: dict = {"i": i, "area": area, "obj_score": None if scores[i] is None else round(float(scores[i]), 4),
                     "rt_iou": None if rt_iou is None or rt_iou[i] is None else round(float(rt_iou[i]), 4)}
        if area:
            xs = np.flatnonzero(colsum)
            ys = np.flatnonzero(rowsum)
            rec["box"] = [int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])]
            rec["centroid"] = [round(float((colsum * xs_axis).sum() / area), 2), round(float((rowsum * ys_axis).sum() / area), 2)]
            ncomp, _, cc, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            comp_areas = np.sort(cc[1:, cv2.CC_STAT_AREA])[::-1] if ncomp > 1 else np.zeros(0, dtype=np.int64)
            rec["comp_ratio"] = round(int(comp_areas[:1].sum()) / area, 4)      # 가장 큰 덩어리 ÷ 넓이(옛 `fragmented` 값 — 기록으로 남긴다)
            rec["comp2_ratio"] = round(int(comp_areas[:2].sum()) / area, 4)     # 가장 큰 두 덩어리의 합 ÷ 넓이(`fragmented` 판정에 쓰는 값). 덩어리가 하나면 1.0
        else:
            rec["box"] = None
            rec["centroid"] = None
            rec["comp_ratio"] = 0.0
            rec["comp2_ratio"] = 0.0
        out.append(rec)
    return out


def _score(out) -> float | None:
    """The object score logit of one frame output, or `None` when it cannot be read."""
    v = out.get(SCORE_KEY) if isinstance(out, dict) else None
    if v is None:
        return None
    try:
        x = v.reshape(-1)[0] if hasattr(v, "reshape") else v      # 텐서 [1,1] · numpy · 스칼라
        if hasattr(x, "float"):                                    # bfloat16 텐서는 float 으로 바꿔야 .item() 이 안전하다
            x = x.float()
        return float(x.item() if hasattr(x, "item") else x)
    except Exception:  # noqa: BLE001 — 읽을 수 없는 값은 None 으로 둔다
        return None


def frame_score(state: dict, i: int) -> float | None:
    """`read_object_scores` for one frame, cheap enough to call while tracking."""
    for holder in (state.get("output_dict") or {}, (state.get("output_dict_per_obj") or {}).get(0) or {}):
        for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
            score = _score((holder.get(key) or {}).get(i))
            if score is not None:
                return score
    return None


def read_object_scores(state: dict, n: int) -> tuple[list, dict]:
    """프레임별 `object_score_logits`(로짓). 읽은 곳을 센 `source` 도 돌려준다. 칸이 없는 프레임은 `None`.

    1순위: 통합 출력 `output_dict["cond_frame_outputs" | "non_cond_frame_outputs"][i]`, 2순위: 객체별 `output_dict_per_obj[0]`.
    """
    scores: list = [None] * n
    source = {"output_dict.cond": 0, "output_dict.non_cond": 0, "per_obj.cond": 0, "per_obj.non_cond": 0}

    def grab(container, label):
        for key, tag in (("cond_frame_outputs", "cond"), ("non_cond_frame_outputs", "non_cond")):
            for i, out in (container.get(key) or {}).items():
                if not (0 <= int(i) < n) or scores[int(i)] is not None:
                    continue
                score = _score(out)
                if score is not None:
                    scores[int(i)] = score
                    source[f"{label}.{tag}"] += 1

    grab(state.get("output_dict") or {}, "output_dict")
    if any(s is None for s in scores):
        grab((state.get("output_dict_per_obj") or {}).get(0) or {}, "per_obj")
    return scores, source


def loss_distance(lost, fps: float, frame: int):
    """Frames from the picked frame to the nearest lost stretch. A gap short enough to fill in counts only when the
    picked frame is inside it."""
    found = [v for v in lost if quality.lost_severity(v, fps) > 1 or v["start"] <= frame <= v["end"]] or lost
    return min((max(v["start"] - frame, frame - v["end"], 0) for v in found), default=None)


def check_loss(lost, n: int, fps: float, frame: int) -> None:
    """Stop the run for lost intervals it cannot repair."""
    failure = quality.lost_summary(lost, n, fps, frame)
    if failure:
        raise FrameIssue("lost", failure["suggest_frame"], loss_distance(lost, fps, frame))
    for segment_info in lost:
        if quality.lost_severity(segment_info, fps) > 1:
            raise FrameIssue("occluded", segment_info["start"], loss_distance(lost, fps, frame))


class LossWatch:
    """Raise during propagation as soon as the finished tracking can no longer succeed.

    It only raises for an interval that is already too long to fill in, so a short gap that
    recovers goes on as before.
    """

    def __init__(self, n: int, width: int, height: int, fps: float, frame: int):
        self.n, self.size, self.fps, self.frame = n, (width, height), fps, frame
        self.stats: list = [None] * n
        self.lo = self.hi = None

    def __call__(self, i: int, mask, score) -> None:
        self.stats[i] = {**frame_stats(mask[None], [score], None)[0], "i": i}
        self.lo = i if self.lo is None else min(self.lo, i)
        self.hi = i if self.hi is None else max(self.hi, i)
        lost = quality.settled_losses(self.stats, self.lo, self.hi, self.n, self.fps, self.size)
        # Report a gap once its first frame is certain: while frames before it are unknown it may still grow back.
        gap = quality.PARAMS["bridge_gap"]
        if any(quality.lost_severity(v, self.fps) > 1 and (not self.lo or v["start"] - self.lo > gap) for v in lost):
            check_loss(lost, self.n, self.fps, self.frame)


def _propagate(predictor, state, masks, seen, advance=None, watch=None, **kw) -> int:
    """`propagate_in_video` 를 돌려 `masks[frame]` 을 채운다(로짓 > 0). 채운 프레임 수."""
    k = 0
    for fi, _ids, vm in predictor.propagate_in_video(state, **kw):
        masks[fi] = (vm[0, 0] > 0.0).cpu().numpy()
        seen[fi] = True
        if advance:
            advance(int(seen.sum()), len(seen), fi, masks[fi])
        if watch:
            watch(fi, masks[fi], frame_score(state, fi))
        k += 1
    return k


def roundtrip(predictor, state, masks, valid, f0: int, device, advance=None) -> list:
    """마지막 유효 마스크에서 시작해 선택한 프레임까지 거꾸로 추적한다. 첫 유효 마스크에서도 선택한 프레임까지 앞으로 추적한다.

    `rt[i]` = 처음 추적의 마스크와 다시 추적한 마스크의 IoU. 심은 프레임 자신은 `None`(IoU 1 이 뻔하다).
    `advance(done, total, frame, mask)` 은 두 번을 더한 장 수를 받는다(심은 프레임도 센다).
    """
    import torch

    n, h, w = masks.shape
    rt: list = [None] * n
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return rt
    first, last = int(idx[0]), int(idx[-1])
    total = (last - f0 + 1 if last > f0 else 0) + (f0 - first + 1 if first < f0 else 0)
    passed = 0

    def replant(frame: int, **prop):
        nonlocal passed
        predictor.reset_state(state)
        predictor.add_new_mask(state, frame_idx=frame, obj_id=OBJ_ID, mask=torch.from_numpy(masks[frame]).to(device))
        again = np.zeros((n, h, w), dtype=bool)
        seen = np.zeros(n, dtype=bool)
        count = advance and (lambda done, _, *now: advance(passed + done, total, *now))
        passed += _propagate(predictor, state, again, seen, count, start_frame_idx=frame, **prop)
        for i in np.flatnonzero(seen):
            if i != frame and rt[int(i)] is None:
                rt[int(i)] = iou(masks[int(i)], again[int(i)])

    if last > f0:
        replant(last, max_frame_num_to_track=last - f0, reverse=True)
    if first < f0:
        replant(first, max_frame_num_to_track=f0 - first)
    return rt


MM_MAX_SHARE = 0.40


MM_MIN_IOU_RATIO = 0.6


def choose_candidate(masks, ious, point, w: int, h: int, cfg: dict | None = None) -> tuple[dict, int | None]:
    """후보 셋(`masks[3,H,W]` 불 · `ious[3]` 예측 IoU)에서 큰 쪽을 고른다 — 순수한 부분(시험이 가짜 후보로 부른다). 돌려주는 값 `(info, 고른 번호 또는 None)`.
    규칙: 누른 점을 품고 · 화면의 `max_share` 이하이고 · 예측 IoU 가 최고의 `min_iou_ratio` 배 이상인 후보 가운데 **가장 넓은 것**. 그것이 기본(예측 IoU 최대)과 같거나 후보가 없으면 `None`(기본 길)."""

    cfg = dict(cfg or {})
    max_share = float(cfg.get("mm_max_share", MM_MAX_SHARE))
    min_ratio = float(cfg.get("mm_min_iou_ratio", MM_MIN_IOU_RATIO))
    masks = np.asarray(masks).astype(bool)
    ious = np.asarray(ious, dtype=np.float64).reshape(-1)
    areas = masks.reshape(len(masks), -1).sum(axis=1).astype(np.float64)
    shares = areas / float(h * w)
    px, py = int(round(float(point[0]))), int(round(float(point[1])))
    px, py = min(max(px, 0), w - 1), min(max(py, 0), h - 1)
    contains = np.array([bool(m[py, px]) for m in masks])
    best = int(np.argmax(ious))
    ok = contains & (shares <= max_share) & (ious >= min_ratio * float(ious[best]))
    info = {"areas": [int(a) for a in areas], "shares": [round(float(x), 4) for x in shares], "ious": [round(float(x), 4) for x in ious], "default": best,
            "contains": [bool(x) for x in contains], "max_share": max_share, "min_iou_ratio": min_ratio}
    if not ok.any():
        return {**info, "used": False, "chosen": None, "reason": "no_candidate_passes"}, None
    chosen = int(np.argmax(np.where(ok, areas, -1.0)))
    if chosen == best:
        return {**info, "used": False, "chosen": chosen, "reason": "default_is_largest"}, None       # 기본 길이 이미 가장 큰 후보를 골랐다 — 그대로
    return {**info, "used": True, "chosen": chosen, "reason": "larger_candidate"}, chosen


def pick_candidate(predictor, frames_dir: Path, frame: int, point, w: int, h: int, cfg: dict | None = None):
    """`frame` 에서 `point` 한 점으로 후보 셋을 내 큰 쪽을 고른다(`choose_candidate`). 돌려주는 값 `(info, mask)` — `mask` 는 `bool[h, w]`(고르지 못하면 `None` = 기본 길로).
    이미지 예측기가 영상 예측기(`SAM2Base`)를 그대로 쓴다(모델을 한 번 더 올리지 않는다)."""
    from PIL import Image
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    img = np.array(Image.open(frames_dir / f"{int(frame):05d}.jpg").convert("RGB"))
    ip = SAM2ImagePredictor(predictor)
    ip.set_image(img)
    pt = np.asarray([[float(point[0]), float(point[1])]], dtype=np.float32)
    masks, ious, _logits = ip.predict(point_coords=pt, point_labels=np.asarray([1], dtype=np.int32), multimask_output=True)
    masks = np.asarray(masks).astype(bool)
    info, chosen = choose_candidate(masks, ious, point, w, h, cfg)
    return info, (None if chosen is None else masks[chosen])


def segment(predictor, folder, masks, prompt, advance, watch=None):
    import torch

    n, h, w = masks.shape
    frame = prompt["frame"]
    state = sam2_frames.init_state(predictor, folder)
    try:
        candidate = None
        if len(prompt["points"]) == 1 and prompt["box"] is None:
            _, candidate = pick_candidate(predictor, folder, frame, prompt["points"][0], w, h)
        if candidate is None:
            predictor.add_new_points_or_box(
                state, frame_idx=frame, obj_id=OBJ_ID, points=np.array(prompt["points"], np.float32),
                labels=np.array(prompt["labels"], np.int32), box=prompt["box"])
        else:
            predictor.add_new_mask(state, frame_idx=frame, obj_id=OBJ_ID, mask=torch.from_numpy(candidate))
        seen = np.zeros(n, dtype=bool)
        _propagate(predictor, state, masks, seen, advance, watch, start_frame_idx=frame)
        if frame > 0:
            _propagate(predictor, state, masks, seen, advance, watch, start_frame_idx=frame, reverse=True)
        if not seen.all():
            unseen = np.flatnonzero(~seen)
            raise FrameIssue("lost", int(unseen[0]), int(np.abs(unseen - frame).min()))
        scores, _ = read_object_scores(state, n)
        return state, scores
    except BaseException:
        predictor.reset_state(state)
        raise


def save_camera_masks(job, masks):
    # The camera solver reads frames lazily. Regenerate these from verified
    # packed masks on resume too, including after an interrupted decode.
    folder = job.path("m1/mask")
    folder.mkdir(exist_ok=True)
    for i, mask in enumerate(masks):
        ok, packed = cv2.imencode(".png", mask.astype(np.uint8) * 255)
        if not ok:
            raise ValueError("mask")
        write_bytes_atomic(folder / f"{i:05d}.png", packed.tobytes())


def followed(selection):
    """The part of a selection that tracking depends on. With or without fingers it is the same person."""
    return {k: v for k, v in selection.items() if k != "fingers"}


def cached_tracking(job, selection, dtype, version=VERSION):
    stage = "m1.track"
    key = inputs_hash([job.path("clip.mp4"), job.path("m1/prompt.json")],
                      {"selection": followed(selection), "precision": str(dtype), "model": version, "revision": 1})
    if job.stage_begin(stage, key):
        return None
    track, masks = job.path("m1/track.json"), job.path("m1/masks.npz")
    if job.stage(stage).get("sha256") == models.digest(track):
        result = read_json(track)
        if models.digest(masks) == result["masks_sha256"]:
            save_camera_masks(job, unpack_masks(masks.read_bytes()))
            return result
    job.stage_fail(stage, "damaged")
    job.stage_begin(stage, key)
    return None


def run(job, request, progress, torch, dtype, device):
    checked_sources("sam2")
    checkpoint = "sam2/sam2.1_hiera_large.pt"
    check_file(checkpoint)
    n = read_clip(job)["frames"]
    glance = Glance(request["folder"], n, "outline")
    cached = cached_tracking(job, request["selection"], dtype)
    if cached is not None:
        for i, mask in masks_at(job.path("m1/masks.npz"), glance.places):
            glance.see(i, [outline(mask)])
        progress(n, n, step="follow", reused=True, **glance.told())
        return {"frames": n, "roundtrip": cached["verify"], "lost": cached["lost"], "reused": n}
    sys.path.insert(0, str(models.source_dir("sam2")))
    from sam2.build_sam import build_sam2_video_predictor

    clip = read_clip(job)
    fps = clip["fps"]["num"] / clip["fps"]["den"]
    w, h = clip["width"], clip["height"]
    prompt = read_json(job.path("m1/prompt.json"))
    frame = prompt["frame"]
    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",
                                           str(model_root() / checkpoint), device=device)
    masks = np.zeros((n, h, w), dtype=bool)

    def follow(done, total, i, mask):
        progress(done, total, step="follow", **glance(i, [outline(mask)]))

    def recheck(done, total, i, mask):                # the picked frame is counted twice when it is in the middle
        progress(min(done, n), min(total, n), step="recheck", count=[done, total], **glance(i, [outline(mask)]))

    with tempfile.TemporaryDirectory(dir=request["control"], prefix="frames-") as tmp:
        folder = Path(tmp)
        for i, image in enumerate(iter_frames(job)):
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError("decode")
            data.tofile(folder / f"{i:05d}.jpg")
        with torch.inference_mode(), torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
            state, scores = segment(predictor, folder, masks, prompt, follow, LossWatch(n, w, h, fps, frame))
            hists = [quality.mask_hist(image, mask) for image, mask in zip(iter_frames(job), masks)]
            result = {"prompt_frame": frame, "width": w, "height": h, "frames": frame_stats(masks, scores, None)}
            analysis = quality.analyze(result, hists, fps)
            check_loss(analysis["lost"], n, fps, frame)     # the round trip only adds identity flags
            verify = bool(analysis["lost"] or quality.identity_signals(analysis["frames"]))
            if verify:
                valid = masks.any(axis=(1, 2)) & np.array([s is None or s > 0 for s in scores])
                ious = roundtrip(predictor, state, masks, valid, frame, torch.device(device), recheck)
                result["frames"] = frame_stats(masks, scores, ious)
                analysis = quality.analyze(result, hists, fps)
            predictor.reset_state(state)

    lost = analysis["lost"]
    check_loss(lost, n, fps, frame)
    mask_path = job.path("m1/masks.npz")
    write_bytes_atomic(mask_path, pack_masks(masks))
    save_camera_masks(job, masks)
    report = {**analysis, "schema": "track/1", "prompt": prompt, "verify": verify,
              "clip": clip["clip_sha256"], "selection": followed(request["selection"]),
              "engine": PINS["sources"]["sam2"]["commit"], "precision": str(dtype),
              "masks_sha256": models.digest(mask_path)}
    track_path = job.path("m1/track.json")
    write_json(track_path, report)
    job.stage_end("m1.track", [track_path, mask_path], sha256=models.digest(track_path))
    return {"frames": n, "roundtrip": verify, "lost": lost, "reused": 0}

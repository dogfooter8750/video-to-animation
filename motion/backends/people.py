# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Worker steps for a clip with several people.

Order: `gprompt` (CPU: one SAM 2 prompt per picked person), `gtrack` (GPU: SAM 2 follows all of them together, so every
person has one number from the first frame to the last), `gscene` (CPU: per person crops, the camera's own motion
and the floor), then the ordinary single person steps run once per person, and `gstage` (CPU + Blender) puts everyone
back on one stage. `find` only suggests people on one frame for the "find people" button.
"""
from __future__ import annotations

from fractions import Fraction
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .. import models
from ..core import rot as R
from ..core import skeleton as sk
from ..group import MAX_PEOPLE, PALETTE, camera, compose, crops, layout, seed, stage, tracks, video
from ..group.detect import PoseFinder
from ..io import read_image, read_json, read_npz, write_json
from ..m0_input import detect_cuts_info
from ..m2 import kp2d, person_prompt
from ..m5 import export, tail
from ..m5.face_csv import SHAPES
from ..paths import PINS, model_root
from . import FrameIssue, counting, sam2_frames
from .glance import Glance, outline
from .worker import check_face, check_file, checked_sources

PREVIEW_LONG_SIDE = 960
TOP_HEIGHT_M = 1.7           # the mannequin: the height the horizon fit assumes for everyone
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM_FILE = "sam2/sam2.1_hiera_large.pt"
#: Frames times people above which SAM 2 keeps its working memory on the CPU (the GPU is shared with a 6 GB card).
OFFLOAD_ABOVE = 1200


def web_clip(root):
    info = read_json(root / "clip.json")
    return info, int(info["width"]), int(info["height"]), int(info["frames"])


def find(request, progress):
    """People on one frame, as boxes and a click point each (normalised), best first."""
    root = Path(request["folder"])
    info, w, h, n = web_clip(root)
    frame = int(request["selection"]["frame"])
    spots = request["selection"].get("points")      # the clicks, when the screen only asks whether someone is there
    check_file("mediapipe/" + kp2d.POSE_MODEL)
    image = video.frame_at(root / "clip.mp4", w, h, frame)
    finder = PoseFinder(num_poses=3)
    try:
        found = finder.at(image, [(x * (w - 1), y * (h - 1)) for x, y in spots]) if spots else finder.scan(image)
    finally:
        finder.close()
    found.sort(key=lambda c: -c.score)
    people = []
    for c in found[:2 * MAX_PEOPLE]:
        x0, y0, x1, y1 = (float(v) for v in c.box)
        people.append({"box": [round(max(0., x0 / w), 4), round(max(0., y0 / h), 4),
                               round(min(1., x1 / w), 4), round(min(1., y1 / h), 4)],
                       "point": [round(float(np.clip(c.point[0] / (w - 1), 0, 1)), 4),
                                 round(float(np.clip(c.point[1] / (h - 1), 0, 1)), 4)],
                       "score": round(c.score, 3)})
    people.sort(key=lambda p: p["box"][0])
    write_json(root / "find.json", {"frame": frame, "clip": info["sha256"], "people": people})
    return {"found": len(people)}


def prompts(request, progress):
    root = Path(request["folder"])
    info, w, h, n = web_clip(root)
    selection = request["selection"]
    frame, points = int(selection["frame"]), selection["points"]
    chosen, seen = [], []

    def images():
        for i, image in enumerate(video.frames(root / "clip.mp4", w, h, n)):
            if i == frame:
                chosen.append(image)
            progress(i + 1, n, "people", step="people_look")
            yield image

    cuts = detect_cuts_info(images())
    if cuts:
        raise FrameIssue("cut", cuts[0]["frame"])
    check_file("mediapipe/" + kp2d.POSE_MODEL)
    if selection.get("fingers"):
        check_face()
    clicks = [[x * (w - 1), y * (h - 1)] for x, y in points]
    runner = kp2d.MediaPipeRunner(with_hands=False, num_poses=person_prompt.NUM_POSES)
    try:
        rows = []
        for k, click in enumerate(clicks):
            person = person_prompt.find_person(chosen[0], click, runner)
            data = (person_prompt.build_prompt(person, click, w, h) if person is not None
                    else {"points": [click], "labels": [1], "box": None})
            for j, other in enumerate(clicks):
                if j != k:     # the other picked people are "not this one"
                    data["points"].append(other)
                    data["labels"].append(0)
            rows.append({k_: data[k_] for k_ in ("points", "labels", "box")})
    finally:
        runner.close()
    layout.group_dir(root).mkdir(parents=True, exist_ok=True)
    write_json(layout.group_dir(root) / "prompts.json", {"frame": frame, "people": rows})
    return {"people": len(rows)}


class ImagePicker:
    """SAM 2's image predictor on the first frame, sharing the video predictor's weights."""

    def __init__(self, predictor, path):
        from PIL import Image
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor(predictor)
        self.predictor.set_image(np.array(Image.open(path).convert("RGB")))

    def mask(self, points, labels, w, h):
        masks, ious, _ = self.predictor.predict(point_coords=np.asarray(points, np.float32),
                                                point_labels=np.asarray(labels, np.int32), multimask_output=True)
        masks = np.asarray(masks).astype(bool)
        return masks[seed.whole_person(masks, ious, points, labels)]


def track(request, progress, torch, dtype, device):
    """SAM 2 on every person at once. Writes the facts, the compressed masks and the doubtful stretches."""
    root = Path(request["folder"])
    info, w, h, n = web_clip(root)
    plan = read_json(layout.group_dir(root) / "prompts.json")
    frame, people = plan["frame"], plan["people"]
    count = len(people)
    checked_sources("sam2")
    check_file(SAM_FILE)
    sys.path.insert(0, str(models.source_dir("sam2")))
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(SAM_CONFIG, str(model_root() / SAM_FILE), device=device,
                                           hydra_overrides_extra=["++model.non_overlap_masks=true"])
    facts, store = tracks.Facts.empty(n, count), tracks.MaskStore(n, count, h, w)
    minimum = max(200, int(tracks.MIN_AREA_SHARE * w * h))
    done = np.zeros(n, dtype=bool)
    glance = Glance(root, n, "outline")
    with tempfile.TemporaryDirectory(dir=request["control"], prefix="frames-") as tmp:
        folder = Path(tmp)
        for i, image in enumerate(video.frames(root / "clip.mp4", w, h, n)):
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError("decode")
            data.tofile(folder / f"{i:05d}.jpg")
        with torch.inference_mode(), torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
            # Not on a Mac: it has one memory for both, and SAM 2 does not wait for a copy that Metal has yet to make.
            state = sam2_frames.init_state(predictor, folder,
                                           offload_state_to_cpu=device == "cuda" and n * count > OFFLOAD_ABOVE)
            try:
                picker = None
                for k, row in enumerate(people, start=1):
                    if row["box"] is None:
                        # No pose was found for this person: let SAM 2 propose masks for the click (the other picked
                        # people are "not this one") and take the largest sensible one, like the single person path.
                        picker = picker or ImagePicker(predictor, folder / f"{frame:05d}.jpg")
                        mask = picker.mask(row["points"], row["labels"], w, h)
                        predictor.add_new_mask(state, frame_idx=frame, obj_id=k, mask=torch.from_numpy(mask))
                        continue
                    predictor.add_new_points_or_box(
                        state, frame_idx=frame, obj_id=k, points=np.array(row["points"], np.float32),
                        labels=np.array(row["labels"], np.int32), box=row["box"])

                def sweep(**kw):
                    for fi, ids, masks in predictor.propagate_in_video(state, start_frame_idx=frame, **kw):
                        image, shapes = read_image(folder / f"{fi:05d}.jpg"), [None] * count
                        for row, oid in enumerate(ids):
                            mask = (masks[row, 0] > 0.0).cpu().numpy()
                            if tracks.record(facts, int(oid) - 1, fi, image, mask, minimum):
                                store.put(int(oid) - 1, fi, mask)
                                shapes[int(oid) - 1] = outline(mask)
                        done[fi] = True
                        progress(int(done.sum()), n, "people", step="people_follow", **glance(fi, shapes))

                sweep()
                if frame > 0:
                    sweep(reverse=True)
            finally:
                predictor.reset_state(state)
    if not done.all():
        raise FrameIssue("lost", int(np.flatnonzero(~done)[0]))
    out = layout.group_dir(root)
    facts.save(out / "tracks.npz")
    store.save(out / "masks.npz")
    rows = tracks.audit(facts)
    write_json(out / "track.json", {
        "schema": "group-track/1", "clip": info["sha256"], "frames": n, "people": count, "frame": frame,
        "seen": [round(float(facts.seen[:, k].mean()), 4) for k in range(count)],
        "warnings": rows, "engine": PINS["sources"]["sam2"]["commit"], "precision": str(dtype)})
    return {"people": count, "warnings": len(rows)}


def scene(request, progress):
    """Per person crops, the camera's motion and the floor."""
    root = Path(request["folder"])
    info, w, h, n = web_clip(root)
    out = layout.group_dir(root)
    facts, store = tracks.Facts.load(out / "tracks.npz"), tracks.MaskStore.load(out / "masks.npz")
    plan = read_json(out / "prompts.json")
    anchor, count = plan["frame"], facts.people
    ok = [k for k in range(count) if facts.seen[anchor, k]]
    follower = camera.Follower()

    def advance(done, before):                        # the clip is read twice: for the camera, then for the people
        progress(done, n, "people", step="people_crop", count=[before + done, 2 * n])

    for i, image in enumerate(video.frames(root / "clip.mp4", w, h, n)):
        follower.add(image, [facts.box[i, k] for k in range(count) if facts.seen[i, k]])
        advance(i + 1, 0)
    S, points = follower.result()
    np.savez_compressed(out / "camera.npz", S=S, points=points)
    top = TOP_HEIGHT_M
    geometry = stage.geometry(S, facts.box, facts.foot, facts.seen, w, h, top)
    pos = stage.positions(S, facts.foot, geometry)
    np.savez_compressed(out / "stage.npz", pos=pos.astype(np.float32))
    targets = {}
    for k in ok:
        layout.person_dir(root, k).mkdir(parents=True, exist_ok=True)
        targets[k] = layout.person_dir(root, k) / "clip.mp4"
    specs = crops.build(root / "clip.mp4", info, facts, store, ok, targets, anchor,
                        advance=lambda done, _: advance(done, n))
    result = {}
    for k in range(count):
        if k not in specs or specs[k]["click"] is None:
            result[str(k + 1)] = {"state": "failed", "error": "lost", "frame": anchor}
            continue
        spec = dict(specs[k])
        place = spec.pop("place")
        folder = layout.person_dir(root, k)
        seconds = n / float(Fraction(info["rate"]))
        write_json(folder / "clip.json", {
            "width": spec["width"], "height": spec["height"], "seconds": seconds, "fps": float(Fraction(info["rate"])),
            "rate": info["rate"], "sha256": models.digest(folder / "clip.mp4"), "frames": n,
            "range": {"start": 0.0, "end": seconds}, "source_hash": info["sha256"], "place": place})
        result[str(k + 1)] = {"state": "ok", **spec}
    write_json(out / "scene.json", {"anchor": anchor, "people": result, "stage": geometry})
    return {"people": len(ok), "fallback": geometry["fallback"]}


def camera_matrix(info):
    th = np.radians(info["pitch_deg"])
    m = np.eye(4)
    m[:3, 0] = (1, 0, 0)
    m[:3, 1] = (0, -np.sin(th), np.cos(th))
    m[:3, 2] = (0, -np.cos(th), -np.sin(th))
    m[:3, 3] = (0, 0, info["eye"])
    return m


def preview_size(w, h):
    k = min(1., PREVIEW_LONG_SIDE / max(w, h))
    return int(round(w * k / 2) * 2), int(round(h * k / 2) * 2)


def stage_step(request, progress):
    """Compose, bake one FBX with everyone, check it and draw the preview."""
    root = Path(request["folder"])
    info, w, h, n = web_clip(root)
    out = layout.group_dir(root)
    done = [int(k) for k in request["selection"]["done"]]
    facts = tracks.Facts.load(out / "tracks.npz")
    pos = np.load(out / "stage.npz")["pos"].astype(np.float64)
    S = np.load(out / "camera.npz")["S"].astype(np.float64)
    geometry = read_json(out / "scene.json")["stage"]
    T = sk.load_target("mannequin26")
    progress(0, 0, "stage", step="stage")             # frames cannot be counted here
    placed, fingers, faces, report = [], [], [], {}
    for k in done:
        folder = layout.person_dir(root, k)
        run = layout.run_dir(folder)
        refined = read_npz(run / "m3" / "refined.npz")
        seen = facts.seen[:, k]
        ground = compose.ground_view(S, facts.box[:, k], facts.foot[:, k], seen)
        hidden = compose.covered(facts.box, facts.seen, k)
        hops = compose.find_hops(ground[0], ground[1], seen & (hidden < compose.HIDDEN),
                                 round(compose.HOP_SECONDS * float(Fraction(info["rate"]))))
        base = compose.floor_path(pos[:, k], seen, skip=compose.hop_mask(hops, n) if hops else None)
        contacts = folder / "contacts.json"
        lift = geometry if compose.LIFT_HOPS else None
        got, rep = compose.place(T, refined, base, seen, hidden, ground=ground, hops=hops, stage=lift,
                                 contacts=compose.foot_intervals(read_json(contacts)) if contacts.exists() else None)
        placed.append(got)
        fingers.append(export.load_fingers(run / "m3", len(refined["rot_w"])))
        faces.append(None if fingers[-1] is None else export.load_face(run / "m3", len(refined["rot_w"])))
        report[str(k + 1)] = rep
    q_local = [p["q_local"] for p in placed]
    swings = [tail.sway(sk.world_from_local(T, q), sk.root_from_channel(T, p["hips_loc"]), float(Fraction(info["rate"])))
              for q, p in zip(q_local, placed)]
    if any(f is not None for f in fingers):           # one stage has one skeleton: the others get resting fingers
        T = sk.load_target("mannequin56")
        q_local = [export.add_fingers(q, f) for q, f in zip(q_local, fingers)]
    q_local = np.stack([export.add_followers(T, q, swing)[1] for q, swing in zip(q_local, swings)]).astype(np.float32)
    T = sk.whole(T)
    hips = np.stack([p["hips_loc"] for p in placed]).astype(np.float32)
    heads = []
    for p in range(len(placed)):
        rot_chk = sk.world_from_local(T, R.quat_normalize(q_local[p].astype(np.float64)))
        root_chk = sk.root_from_channel(T, hips[p].astype(np.float64))
        heads.append(sk.fk_heads(T, rot_chk, root_chk).astype(np.float32))
    heads = np.stack(heads)
    arrays, shapes = {"q_local": q_local, "hips_loc": hips, "heads": heads}, {}
    if any(f is not None for f in faces):             # the others keep a neutral face
        arrays["face"] = np.stack([np.zeros((n, len(SHAPES)), np.float32) if f is None else f["value"] for f in faces])
        shapes = {"shapes": list(SHAPES), "face_tol": export.FACE_TOL}
    np.savez_compressed(out / "stage-bake.npz", **arrays)
    people = [{"name": f"Person{k + 1}", "rgb": list(PALETTE[k % len(PALETTE)])} for k in done]
    rate = Fraction(info["rate"])
    fps = {"num": rate.numerator, "den": rate.denominator}
    spec = {"schema": "stagein/1", "blend": (export.TOOL_DIR / T.blend).as_posix(), "npz": (out / "stage-bake.npz").as_posix(),
            "fps": fps, "frames": n, "bones": list(T.bones), "driven": [bool(d) for d in T.driven],
            "parent": [int(p) for p in T.parent], "rest_heads": T.rest_head.tolist(), "fbx_args": T.fbx_args,
            "check_tol_m": 1e-5, "tol_m": export.ROUNDTRIP_TOL_M, "people": people, "fbx": (root / "stage.fbx").as_posix(), **shapes}
    script = export.BLENDER_DIR / "stage.py"

    def blender(mode, **extra):
        path = out / f"stage-{mode}.json"
        result = out / f"stage-{mode}-result.json"
        write_json(path, {**spec, "mode": mode, **extra})
        export.run_blender(script, ["--input", path, "--result", result], timeout=3000.)
        return read_json(result)["item"]

    progress(0, 0, "export", step="stage_export")
    baked = blender("bake")
    checked = blender("verify")
    if not checked.get("ok"):
        raise ValueError("verify")
    preview = "missing"
    size = preview_size(w, h)
    frames_dir = out / "render"

    def drawn(count):                                 # every frame is drawn, then put beside the clip
        progress(count // 2, n, "export", step="stage_preview", count=[count, 2 * n])

    progress(0, 0, "export", step="stage_preview")
    try:
        extent = np.concatenate([p["root"][:, :2] for p in placed]) if placed else np.zeros((1, 2))
        with counting(frames_dir, "*.png", n, drawn):
            blender("render", size=list(size),
                    camera={"sensor_width": 36.0, "lens": float(geometry["f"] * 36.0 / w),
                            "shift_x": 0.0, "shift_y": 0.0, "matrix": camera_matrix(geometry).tolist()},
                    floor={"half_x": float(max(np.abs(extent[:, 0]).max() + 6, 8)), "y0": 0.0,
                           "y1": float(extent[:, 1].max() + 14), "step": 1.0},
                    frame_list=list(range(n)), out_dir=frames_dir.as_posix())
        writer = video.Writer(root / "compare.mp4", (size[0] * 2, size[1]), rate, crf=20)
        try:
            for i, image in enumerate(video.frames(root / "clip.mp4", w, h, n)):
                picture = read_image(frames_dir / f"{i:05d}.png")
                if picture is None:
                    raise ValueError("render")
                writer.write(np.hstack([cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                                        cv2.resize(picture, size, interpolation=cv2.INTER_AREA)]))
                drawn(n + i + 1)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        preview = "rendered"
    except Exception:
        (root / "compare.mp4").unlink(missing_ok=True)
        raise
    finally:
        if frames_dir.is_dir():
            shutil.rmtree(frames_dir)
    write_json(out / "stage.json", {"schema": "group-stage/1", "people": report, "preview": preview, "bake": baked,
                                    "verify": {k: checked[k] for k in ("max_head_err_m", "bone_len_dev_m", "key_count")}})
    return {"people": len(placed), "preview": preview, "error_mm": round(checked["max_head_err_m"] * 1000, 6)}


STEPS = {"find": find, "gprompt": prompts, "gscene": scene, "gstage": stage_step}

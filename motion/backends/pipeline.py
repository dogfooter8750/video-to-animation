# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""CPU steps use the web clip's exact frame order for the entire pipeline."""
from fractions import Fraction
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from .. import models, steps
from ..core import camera, skeleton
from ..io import read_json, write_json, read_npz, write_npz, write_bytes_atomic
from ..m0_input import detect_cuts_info, iter_frames, read_clip
from ..m2 import face as face_reader, kp2d, person_prompt
from ..m2.engine import export_gate
from ..m3 import face, fingers
from ..m3.solve import solve
from ..m5 import export, face_csv, mapping
from ..paths import PINS, model_root
from . import FrameIssue, counting
from .glance import Glance, marks, outline
from .tracking import masks_at, unpack_masks
from .worker import check_face, check_file


def prompt(job, request, progress):
    root = Path(request["folder"])
    source = read_json(root / "clip.json")
    rate = Fraction(source["rate"])
    w, h, n = source["width"], source["height"], source["frames"]
    selection = request["selection"]
    index = selection["frame"]
    source_file = root / "clip.mp4"
    target = job.path("clip.mp4")
    if not target.exists() or models.digest(target) != source["sha256"]:
        shutil.copyfile(source_file, target)
    if models.digest(target) != source["sha256"]:
        raise ValueError("clip")
    clip = {"schema": "clip/1", "clip_sha256": source["sha256"], "clip_file": "clip.mp4",
            "fps": {"num": rate.numerator, "den": rate.denominator}, "height": h, "width": w,
            "frames": n, "cuts": [], "weapon": "none"}
    write_json(job.path("clip.json"), clip)
    chosen = []

    def images():
        for i, image in enumerate(iter_frames(job)):
            if i == index:
                chosen.append(image)
            progress(i + 1, n, step="look")
            yield image

    cuts = detect_cuts_info(images())
    if cuts:
        raise FrameIssue("cut", cuts[0]["frame"])
    check_file("mediapipe/" + kp2d.POSE_MODEL)
    if selection.get("fingers"):
        check_face()

    def pixel(point):
        return [point[0] * (w - 1), point[1] * (h - 1)]

    click = pixel(selection["point"])
    person = person_prompt.find_person(chosen[0], click)
    data = (person_prompt.build_prompt(person, click, w, h) if person is not None
            else {"points": [click], "labels": [1], "box": None})
    for excluded in selection["exclude"]:
        data["points"].append(pixel(excluded))
        data["labels"].append(0)
    write_json(job.path("m1/prompt.json"), {"frame": index, **data})
    return {"frames": n, "expanded": person is not None, "points": len(data["points"])}


def keypoints(job, request, progress):
    for name in (kp2d.POSE_MODEL, kp2d.HAND_MODEL):
        check_file("mediapipe/" + name)
    clip, counted = read_clip(job), []
    n = clip["frames"]
    glance = Glance(request["folder"], n, "marks")
    followed = masks_at(job.path("m1/masks.npz"), range(n))       # one after another, as the frames are

    def seen(i, points):
        glance.see(i, [None if points is None else marks(points, clip["width"], clip["height"])], outline(next(followed)[1]))

    def advance(done, total):
        counted.append(done)
        progress(done, total, step="joints", **glance.told())

    found = kp2d.run_kp2d(job, overlay=False, progress=advance, seen=seen)
    if not counted:                                   # read back from an earlier run
        followed = masks_at(job.path("m1/masks.npz"), glance.places)
        for i in glance.places:
            seen(i, found["sets"]["mp33"]["frames"][i]["lm"])
        progress(n, n, step="joints", reused=True, **glance.told())
    return {"frames": n}


MASK_GROW = 0.03
BODY12 = list(range(5, 17))  # COCO shoulders through ankles.


def _q_mask(kp2d_e, valid, masks) -> np.ndarray:
    """Fraction of visible projected body joints within 3% of the mask's height.

    Ignore off-screen joints. With no visible joints, leave a non-empty mask
    unpenalized. An empty mask always scores zero.
    """
    n = len(kp2d_e)
    q = np.zeros(n)
    for i in range(n):
        if not valid[i]:
            continue
        m = (np.asarray(masks[i]) > 0).astype(np.uint8)
        if m.sum() == 0:
            continue
        ys, xs = np.nonzero(m)
        h = ys.max() - ys.min() + 1
        r = max(1, int(round(MASK_GROW * h)))
        md = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        pts = np.round(kp2d_e[i, BODY12]).astype(int)
        H, W = m.shape
        inside = [md[y, x] > 0 for x, y in pts if 0 <= x < W and 0 <= y < H]       # 화면 안 관절만
        q[i] = float(np.mean(inside)) if inside else 1.0
    return q


def draft(job):
    clip = read_clip(job)
    data = read_npz(job.path("m2/raw-sam3dbody.npz"))
    target = skeleton.load_target("mannequin26")
    rig = mapping.load_rig()
    link = mapping.build_mapping(rig, target)
    rot, root, kp, scales = mapping.apply_mapping(data, link, target)
    stats = mapping.scale_stats(scales, data["valid"])
    valid = stats["ok"]
    if not valid.any():
        raise FrameIssue("lost", 0)
    kp2d_e = np.where(valid[:, None, None], data["kp70_2d"][:, mapping.COCO17_IDX], 0.0)
    masks = unpack_masks(job.path("m1/masks.npz").read_bytes())
    mask_scores = _q_mask(kp2d_e, valid, masks)
    write_npz(job.path("m2/draft.npz"), rot_c=rot, root_c=root, kp3d_c=kp, kp2d_e=kp2d_e,
              q_mask=mask_scores, q_size=stats["q_size"], valid=valid,
              hand_valid=np.zeros((len(valid), 2), dtype=bool))
    w, h = clip["width"], clip["height"]
    terms = models.BODY + "/LICENSE"
    check_file(terms)
    write_bytes_atomic(job.path("m2/terms.txt"), (model_root() / terms).read_bytes())
    document = {
        "schema": "draft/1", "skeleton": "mannequin26/1",
        "engine": {"name": "sam3dbody", "license": "SAM License", "commercial_ok": True,
                  "license_snapshot": "terms.txt", "code_commit": PINS["sources"]["sam-3d-body"]["commit"],
                  "weights_sha256": PINS["files"][models.BODY + "/model.ckpt"]["sha256"]},
        "camera": {"f": camera.default_focal(w, h), "cx": w/2, "cy": h/2, "focal_mode": "diag"},
        "scale": {"k_median": stats["k_median"], "k_spread": stats["k_spread"], "method": "leg"},
        "aux_names": list(mapping.AUX_NAMES),
        "quality": {"valid_ratio": float(valid.mean()), "q_mask_mean": float(mask_scores[valid].mean()),
                   "mask_used": True, "inference_type": "body"},
        "mapping": {"file": mapping.SPEC_FILE, "confirmed": bool(link.confirmed), "rig_sha256": link.rig_digest}}
    write_json(job.path("m2/draft.json"), document)
    if not export_gate(document, job.path("m2"))[0]:
        raise ValueError("terms")
    return document["quality"]


def preview_inputs(job):
    extra = [p for p in ("m3/fingers.json", "m3/fingers.npz", "m3/face.json", "m3/face.npz") if job.path(p).is_file()]
    return {p: models.digest(job.path(p)) for p in ("clip.json", "m3/refined.json", "m3/refined.npz", *extra)}


def publish_preview(job, request, progress, report, n, *, retry=False):
    from .preview import make_previews

    root, control = Path(request["folder"]), Path(request["control"])
    pictures = 2 * n                                  # Blender draws two views and says nothing meanwhile

    def drawn(count):
        progress(count // 2, n, "preview", step="preview", count=[count, pictures])

    progress(0, 0, "preview", step="preview")
    start = time.monotonic()
    with counting(control, "render-*/*/*.png", pictures, drawn):
        mode = make_previews(job, root, request["control"], retry=retry)
    if retry and mode != "rendered":
        raise ValueError("render")
    report["preview"] = mode
    if mode == "rendered":
        report["side"] = models.digest(root / "side.mp4")
    if mode != "missing":
        name = "sticks.mp4" if mode == "sticks" else "compare.mp4"
        report["files"]["compare"] = models.digest(root / name)
    models.atomic_json(root / "verified.json", report)
    drawn(pictures)
    return {"preview": mode, "preview_s": round(time.monotonic() - start, 3),
            "compare": mode != "missing", "side": mode == "rendered"}


def retry_preview(job, request, progress):
    root = Path(request["folder"])
    report = read_json(root / "verified.json")
    clip = read_clip(job)
    if (report["run"] != request["run"] or report["preview"] not in ("sticks", "missing")
            or report["preview_inputs"] != preview_inputs(job)
            or not report["clip"] == clip["clip_sha256"] == models.digest(job.path("clip.mp4"))):
        raise ValueError("stale preview")
    return publish_preview(job, request, progress, report, clip["frames"], retry=True)


def read_face(job, request, progress):
    """Read the face and solve it. Returns the share of the frames that were read."""
    clip = read_clip(job)
    n, size = clip["frames"], (clip["width"], clip["height"])
    glance = Glance(request["folder"], n, "joints")
    followed = masks_at(job.path("m1/masks.npz"), range(n))       # one after another, as the frames are

    def tell(done, **seen):                           # every frame is read, and then solved
        progress(n, n, "smooth", step="face", count=[done, 2 * n], **seen)

    def seen(i, points):
        lines = None if points is None else [points[list(line), :2] / size for line in face_reader.LINES]
        tell(i + 1, **glance.face(i, lines, outline(next(followed)[1])))

    tell(0)
    face_reader.read(job, seen)
    share = face.write(job, lambda done: tell(n + round(done * n)))
    tell(2 * n)
    return share


def finish(job, request, progress):
    root = Path(request["folder"])
    clip = read_clip(job)
    n = clip["frames"]
    progress(0, 0, "smooth", step="smooth")           # frames cannot be counted here
    start = time.monotonic()
    info = draft(job)
    refined = solve(job)
    shares = seen = None
    wanted = bool(request["selection"].get("fingers"))
    if wanted:
        frames = steps.hand_frames(n, clip["fps"]["num"] / clip["fps"]["den"])
        shares = fingers.write(job, masks_at(job.path("m1/masks.npz"), frames))
    else:
        fingers.remove(job)
    info["solve_s"] = round(time.monotonic() - start, 3)
    if wanted:                                        # after the fingers, which take an old face away with them
        seen = read_face(job, request, progress)
    else:
        face.remove(job)
    progress(0, 0, "verify", step="export")
    start = time.monotonic()
    baked = export.bake(job, name="motion")
    files = baked["files"]
    check = read_json(files["verify"])
    errors = [float(v["max_head_err_m"]) for v in check["items"]
              if v["ok"] and v["frames"] == v["key_count"] == n and v["fps"] == clip["fps"]]
    if len(errors) != 2 or not all(0 <= e <= export.ROUNDTRIP_TOL_M for e in errors):
        raise ValueError("verify")
    info.update(bake_s=round(time.monotonic() - start, 3),
                error_mm=[round(e * 1000, 6) for e in errors], frames=n)
    contacts = export.checked_sidecars(files, clip, "motion")
    for src, name in ((files["root"], "motion.fbx"), (files["inplace"], "inplace.fbx"),
                      (job.path("m2/terms.txt"), "terms.txt"), (job.path("m2/draft.json"), "draft.json")):
        write_bytes_atomic(root / name, src.read_bytes())
    write_json(root / "contacts.json", contacts)
    hashes = {"motion": models.digest(root / "motion.fbx"), "inplace": models.digest(root / "inplace.fbx"),
              "contacts": models.digest(root / "contacts.json")}
    values = export.load_face(job.path("m3"), n)
    if values:
        fps = clip["fps"]
        write_bytes_atomic(root / "face.csv", face_csv.text(values["value"], fps["num"], fps["den"]).encode())
        hashes["face"] = models.digest(root / "face.csv")
    else:
        (root / "face.csv").unlink(missing_ok=True)
    if wanted:
        info["face_read"] = int(values["ok"].sum()) if values else 0
    report = {"run": request["run"], "ok": True, "clip": clip["clip_sha256"], "files": hashes,
              "terms": models.digest(root / "terms.txt"), "draft": models.digest(root / "draft.json"),
              "error_mm": info["error_mm"], "preview_inputs": preview_inputs(job), "preview": "missing",
              "warnings": [{"code": row["code"], "range": row["range"]} for row in refined.meta["issues"]]}
    if shares:
        report["fingers"] = shares
    if seen is not None:
        report["face"] = seen
    lost = read_json(job.path("m1/track.json"))["lost"]
    if lost:
        report["warning"] = {"kind": "occluded", "frame": lost[0]["start"]}
    # Commit FBX verification first. A renderer failure must not invalidate the bake.
    models.atomic_json(root / "verified.json", report)
    if request["selection"].get("preview") is False:
        # One person of several: the stage step draws everyone together, so a preview of this person alone is skipped.
        return {**info, "preview": "missing"}
    return {**info, **publish_preview(job, request, progress, report, n)}

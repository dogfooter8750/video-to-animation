# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Read both hands of a person with the hand decoder of the body model, after its poses and in the same program.

The body decoder sees a hand as a few pixels of the whole person and says where it is. Cut out there, the hand is read
once more, by the part of the model that was made for hands. It knows right hands only: a left one is read in the
mirrored picture and stays mirrored in `rot`. `motion/m3/fingers.py` turns what is found here into rotations of bones.
"""
from __future__ import annotations

import hashlib
from itertools import repeat

import cv2
import numpy as np

from .. import steps
from ..io import canonical_json, write_npz
from ..m0_input import iter_frames
from ..m3.fingers import SCALE, SIZE
from . import body
from .compat import cuda_calls, on_processor
from .glance import outline

WRIST, POINTS = slice(42, 65), slice(21, 42)      # right wrist of MHR and its 22 finger joints, right hand among the 70
SHAPES = {"rot": (2, 23, 3, 3), "kp": (2, 21, 2), "cut": (2,), "size": (2,)}      # left, right


def part_key(poses, step):
    """What the hands depend on: the key of the poses, which tells the clip, the person and the model, and these options."""
    options = {"scale": SCALE, "step": step, "revision": 1}
    return hashlib.sha256(canonical_json({"body": poses, "options": options}).encode()).hexdigest()


def bring_hands(torch, model, device):
    """`compact_body` left the parts for the hands on the host."""
    if device != "cuda":
        on_processor(torch, model.head_pose_hand, device)
    for name, layer in model.named_children():
        if name.endswith("_hand"):
            layer.to(device)


def read_hand(bundle, torch, rgb, box, left, K, device):
    """One hand of a frame, or None when it is too small. `kp` is in the pixels of the whole picture."""
    model, estimator, prepare, move = bundle
    width, box = rgb.shape[1], np.asarray(box, np.float64)
    middle, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * SCALE
    (x0, y0), (x1, y1) = middle - half, middle + half
    if left:
        rgb, x0, x1 = rgb[:, ::-1], width - x1 - 1, width - x0 - 1
    with torch.no_grad(), cuda_calls(torch, device):
        # FP32, for part of the batch keeps the type of the box, and Metal has no FP64.
        batch = prepare(rgb, estimator.transform_hand, np.array([[x0, y0, x1, y1]], np.float32),
                        cam_int=torch.from_numpy(K.astype(np.float32)[None]))
        size = float(batch["bbox_scale"].reshape(-1)[0])
        if size <= SIZE:
            return None
        batch = move(batch, device)
        model._initialize_batch(batch)
        out = model.forward_step(batch, decoder_type="hand")["mhr_hand"]

        def array(tensor):
            return tensor[0].detach().float().cpu().numpy()

        points = array(out["pred_keypoints_2d"])[POINTS]
        if left:
            points[:, 0] = width - points[:, 0] - 1
        return {"rot": array(out["joint_global_rots"])[WRIST], "kp": points,
                "cut": np.abs(array(out["pred_keypoints_2d_cropped"])).max(), "size": np.float32(size)}


def run(job, clip, poses, masks, K, key, opened, glance, progress, torch, device):
    """`m2/raw-hands.npz`. `poses`: what is in raw-sam3dbody.npz, `key`: that of its parts, `opened()`: the model."""
    n, width, height = clip["frames"], clip["width"], clip["height"]
    picked = steps.hand_frames(n, clip["fps"]["num"] / clip["fps"]["den"])
    wanted = np.zeros(n, bool)
    wanted[picked] = poses["valid"][picked]
    total, done, reused = int(wanted.sum()), 0, False
    key, parts, chunk = part_key(key, picked.step), job.path("m2/parts-hands"), body.CHUNK
    blocks = [body.load_part(parts / f"{start:05d}.npz", key, min(chunk, n - start), SHAPES, "read", (2,))
              for start in range(0, n, chunk)]
    bundle = None
    pictures = repeat(None, n)
    if None in blocks:
        # Opening the model can take minutes. The page must not stay on the poses, which are finished.
        progress(n, n, step="hands", count=[0, total])
        pictures = iter_frames(job)
    for index, bgr in enumerate(pictures):
        block, at = divmod(index, chunk)
        if at == 0:
            data = blocks[block]
            missing = data is None
            if missing:
                size = min(chunk, n - index)
                data = blocks[block] = {k: np.zeros((size, *s), np.float32) for k, s in SHAPES.items()}
                data["read"] = np.zeros((size, 2), bool)
            else:
                reused = True
        if wanted[index]:
            if missing:
                if bundle is None:
                    bundle = opened()
                    bring_hands(torch, bundle[0], device)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for side, box in enumerate(poses["hand_box"][index]):          # one after the other, for the GPU memory
                    values = read_hand(bundle, torch, rgb, box, side == 0, K, device)
                    if values is None:
                        continue
                    for name, a in values.items():
                        if np.shape(a) != SHAPES[name][1:] or not np.isfinite(a).all():
                            raise FloatingPointError(name)
                        data[name][at, side] = a
                    data["read"][at, side] = True
            done += 1
            points = [(data["kp"][at, s] + .5) / (width, height) if data["read"][at, s] else None for s in (0, 1)]
            if missing or not wanted[index + 1:index - at + chunk].any():
                progress(n, n, step="hands", count=[done, total], **glance.hands(index, points, outline(masks[index])),
                         **({"reused": True} if reused else {}))
        if missing and at == len(data["read"]) - 1:
            body.store_part(parts / f"{index - at:05d}.npz", key, data)
    merged = {k: np.concatenate([b[k] for b in blocks]) for k in (*SHAPES, "read")}
    write_npz(job.path("m2/raw-hands.npz"), **merged)
    return {"hands_read": int(merged["read"].sum())}

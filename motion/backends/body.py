# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Run the separately installed body model with explicit boxes, masks and intrinsics."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import sys
from zipfile import BadZipFile

import cv2
import numpy as np

from .. import mhr_table, models
from ..core.camera import default_K
from ..io import canonical_json, read_json, read_npz, write_json, write_npz
from ..m0_input import iter_frames, read_clip
from ..paths import PINS, VERSION, model_root
from ..rig import F_MHR_TO_CAMERA
from .compat import cuda_calls, on_processor, without_compiler
from .glance import Glance, joints, outline
from .tracking import followed, unpack_masks
from .worker import check_file, checked_sources

CHUNK = 20
SHAPES = {"joint_pos_c": (mhr_table.JOINT_COUNT, 3), "joint_rot_c": (mhr_table.JOINT_COUNT, 3, 3),
          "kp70_c": (70, 3), "kp70_2d": (70, 2), "hand_box": (2, 4)}
OPTIONS = {"inference": "body", "mask": True, "inclusive_box": True, "chunk": CHUNK, "revision": 4}
RANDOM = ("kaiming_uniform_", "normal_", "trunc_normal_", "uniform_")
# Not in the checkpoint. The model sets them itself, and not at random. (MHR has a file of its own.)
UNSAVED = {"backbone.encoder.mask_token", "head_pose.hand_pose_comps_ori", "head_pose_hand.hand_pose_comps_ori"}


def inputs_key(clip, tracking, camera, precision, version=VERSION):
    inputs = {"clip": clip["clip_sha256"], "tracking": tracking, "camera": camera.tolist(),
              "precision": precision, "model": version, "options": OPTIONS}
    return hashlib.sha256(canonical_json(inputs).encode()).hexdigest()


def bf16_linear(torch, x, weight, bias):
    """Multiply the rounded input and its residual separately. Accumulate in FP32."""
    flat = x.reshape(-1, x.shape[-1])
    high = flat.bfloat16()
    low = (flat - high.float()).bfloat16()
    result = torch.mm(high, weight.t(), out_dtype=torch.float32)
    result += torch.mm(low, weight.t(), out_dtype=torch.float32)
    if bias is not None:
        result += bias
    return result.reshape(*x.shape[:-1], weight.shape[0])


def compact_body(torch, model, dtype, device):
    """Pack only lossless matrices. Keep the activation stream in FP32."""
    nn = torch.nn

    class Expand(nn.Module):
        def forward(self, weight):
            return weight.float()

    class PackedLinear(nn.Module):
        def __init__(self, weight, bias):
            super().__init__()
            self.register_buffer("weight", weight)
            self.bias = bias

        def forward(self, x):
            return bf16_linear(torch, x, self.weight, self.bias)

    encoder = model.backbone.encoder
    count = 0
    for name, layer in list(encoder.named_modules()):
        if isinstance(layer, nn.Linear):
            weight = layer.weight.detach()
            packed = weight.bfloat16()
            if weight.dtype == torch.bfloat16 or torch.equal(weight, packed.float()):
                # Custom Linear subclasses may mask biases in their own forward.
                if dtype == torch.bfloat16 and type(layer) is nn.Linear:
                    encoder.set_submodule(name, PackedLinear(packed, layer.bias))
                    count += 1
                else:
                    layer.weight = nn.Parameter(packed, requires_grad=False)
                    nn.utils.parametrize.register_parametrization(layer, "weight", Expand(), unsafe=True)

    # Body inference predicts all joints without the separate hand-only pass.
    # Keep those unused modules on the host, including during the initial move.
    unused = {k: v for k, v in model.named_children() if k.endswith("_hand")}
    try:
        for name in unused:
            delattr(model, name)
        if device != "cuda":
            on_processor(torch, model.head_pose, device)
        model.to(device)
    finally:
        for name, layer in unused.items():
            setattr(model, name, layer)
    return count


@contextmanager
def without_waste(torch, build_models):
    """Leave out what the upstream loader does in vain.

    It fills every weight with random numbers, the backbone's twice, and then replaces them all by the checkpoint's.
    It widens the backbone's BF16 matrices to FP32 for that, and `compact_body` would pack them again.

    It also opens the same MHR file for the body and again for the hands, both on the GPU. That stays. `compact_body`
    puts the backbone in the room they leave there, and with only one of them the GPU memory peaks 74 MB higher."""
    init = torch.nn.init
    usual = {name: getattr(init, name) for name in RANDOM}
    fill = build_models.load_state_dict

    def filled(model, values, **kwargs):
        if {name for name in model.state_dict() if ".mhr." not in name} - set(values) - UNSAVED:
            raise ValueError("weights")         # one would keep whatever its memory held
        for name, layer in model.named_modules():
            if isinstance(layer, torch.nn.Linear) and values[name + ".weight"].dtype == torch.bfloat16:
                layer.weight = torch.nn.Parameter(values[name + ".weight"], requires_grad=False)
        return fill(model, values, **kwargs)

    try:
        for name in RANDOM:
            setattr(init, name, lambda tensor, *args, **kwargs: tensor)
        build_models.load_state_dict = filled
        yield
    finally:
        build_models.load_state_dict = fill
        for name, function in usual.items():
            setattr(init, name, function)


@without_compiler()
def load_model(torch, dtype, device):
    # Only after verifying all sources and checkpoints. Use one pinned, local
    # backbone and change the upstream configuration in memory before loading.
    sys.path.insert(0, str(models.source_dir("sam-3d-body")))
    from sam_3d_body import build_models, SAM3DBodyEstimator
    from sam_3d_body.data.utils.prepare_batch import prepare_batch
    from sam_3d_body.utils import recursive_to

    load = torch.hub.load
    get_config = build_models.get_config

    def backbone(repo, model, *args, source=None, **kwargs):
        if repo != "facebookresearch/dinov3" or kwargs.get("pretrained") is not False:
            raise ValueError("backbone")
        return load(str(models.source_dir("dinov3")), model, *args, source="local", **kwargs)

    def configure(path):
        cfg = get_config(path)
        cfg.defrost()
        cfg.TRAIN.USE_FP16 = False
        cfg.freeze()
        return cfg

    try:
        torch.hub.load = backbone
        build_models.get_config = configure
        with without_waste(torch, build_models):
            model, cfg = build_models.load_sam_3d_body(
                str(model_root() / models.BODY / "model.ckpt"), device="cpu",
                mhr_path=str(model_root() / models.MHR))
    finally:
        torch.hub.load = load
        build_models.get_config = get_config
    if model.backbone_dtype != torch.float32:
        raise ValueError("backbone precision")
    bf16_layers = compact_body(torch, model, dtype, device)
    if dtype == torch.bfloat16 and not bf16_layers:
        raise ValueError("no lossless BF16 layers")
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg,
                                   human_detector=None, human_segmentor=None, fov_estimator=None)
    return (model, estimator, prepare_batch, recursive_to), bf16_layers


def infer_frame(bundle, torch, rgb, box, mask, K, device):
    model, estimator, prepare, move = bundle
    boxes = np.array([box], np.float32)
    boxes[:, 2:] += 1
    masks = mask.astype(np.uint8)[None, :, :, None]
    with torch.no_grad(), cuda_calls(torch, device):
        batch = move(prepare(rgb, estimator.transform, boxes, masks, np.ones(1, np.float32)), device)
        model._initialize_batch(batch)
        batch["cam_int"] = torch.from_numpy(K.astype(np.float32)[None]).to(batch["img"])
        pose = model.run_inference(rgb, batch, inference_type=OPTIONS["inference"],
                                   transform_hand=estimator.transform_hand,
                                   thresh_wrist_angle=estimator.thresh_wrist_angle)
        out, hand_box = pose["mhr"], np.concatenate(model._get_hand_box(pose, batch))      # left, right
        _, _, _, rotations = model.head_pose.mhr_forward(
            global_trans=torch.zeros_like(out["global_rot"]), global_rot=out["global_rot"],
            body_pose_params=out["body_pose"], hand_pose_params=out["hand"], scale_params=out["scale"],
            shape_params=out["shape"], expr_params=out["face"], return_joint_coords=True,
            return_model_params=True, return_joint_rotations=True)

        def array(tensor):
            return tensor[0].detach().float().cpu().numpy()

        offset = array(out["pred_cam_t"])
        return {"joint_pos_c": array(out["pred_joint_coords"]) + offset,
                "joint_rot_c": np.asarray(F_MHR_TO_CAMERA) @ array(rotations),
                "kp70_c": array(out["pred_keypoints_3d"]) + offset,
                "kp70_2d": array(out["pred_keypoints_2d"]), "hand_box": hand_box.astype(np.float32)}


def load_part(path, key, count, shapes=SHAPES, done="valid", each=()):
    """A stored part, or None when it has to be made again. `done`: what says which frames (and `each` of what) were found."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        marker = read_json(path.with_suffix(".json"))
        if marker != {"key": key, "part": path.stem, "sha256": models.digest(path)}:
            return None
        data = read_npz(path)
        if data[done].shape != (count, *each) or data[done].dtype != np.bool_:
            return None
        for name, shape in shapes.items():
            if data[name].shape != (count, *shape) or not np.isfinite(data[name]).all():
                return None
        return data
    except (OSError, KeyError, ValueError, TypeError, BadZipFile):
        return None


def store_part(path, key, data):
    write_npz(path, compress=True, **data)
    write_json(path.with_suffix(".json"), {"key": key, "part": path.stem, "sha256": models.digest(path)})


def run(job, request, progress, torch, dtype, device):
    checked_sources("sam-3d-body", "dinov3")
    for name in PINS["files"]:
        if name.startswith(models.BODY + "/"):
            check_file(name)
    clip = read_clip(job)
    track = read_json(job.path("m1/track.json"))
    mask_file = job.path("m1/masks.npz")
    if (track["clip"] != clip["clip_sha256"] or track["selection"] != followed(request["selection"]) or
            models.digest(mask_file) != track["masks_sha256"] or
            models.digest(job.path("clip.mp4")) != clip["clip_sha256"]):
        raise ValueError("stale tracking")
    n = clip["frames"]
    masks = unpack_masks(mask_file.read_bytes())
    if masks.shape != (n, clip["height"], clip["width"]):
        raise ValueError("mask shape")
    boxes = [f["box"] for f in track["frames"]]
    for lost in track["lost"]:
        for i in range(lost["start"], lost["end"] + 1):
            boxes[i] = None
    K = default_K(clip["width"], clip["height"])
    key = inputs_key(clip, track, K, str(dtype))
    parts = job.path("m2/parts")
    bundle = None
    bf16_layers = 0
    blocks = []
    reused = 0
    glance = Glance(request["folder"], n, "joints")

    def opened():
        nonlocal bundle, bf16_layers
        if bundle is None:
            bundle, bf16_layers = load_model(torch, dtype, device)
        return bundle

    for index, bgr in enumerate(iter_frames(job)):
        start = index // CHUNK * CHUNK
        size = min(CHUNK, n - start)
        if index == start:
            path = parts / f"{start:05d}.npz"
            data = load_part(path, key, size)
            missing = data is None
            if missing:
                data = {k: np.zeros((size, *s), np.float32) for k, s in SHAPES.items()}
                data["valid"] = np.zeros(size, dtype=bool)
            else:
                reused += size
        if missing and boxes[index] is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            values = infer_frame(opened(), torch, rgb, boxes[index], masks[index], K, device)
            for name, a in values.items():
                if name in ("joint_pos_c", "joint_rot_c") and a.shape[:1] != (mhr_table.JOINT_COUNT,):
                    raise mhr_table.JointCountError(f"{name} shape {a.shape}, expected {mhr_table.JOINT_COUNT} joints")
                if a.shape != SHAPES[name] or not np.isfinite(a).all():
                    raise FloatingPointError(name)
                data[name][index - start] = a
            data["valid"][index - start] = True
        glance.see(index, [joints(data["kp70_2d"][index - start], clip["width"], clip["height"])
                           if data["valid"][index - start] else None], outline(masks[index]))
        last = index == start + size - 1
        if last:
            if missing:
                store_part(path, key, data)
            blocks.append(data)
        # Until the model has done its first frame there is nothing to count, only a program that is loading.
        if (missing or last) and (bundle is not None or index == n - 1):
            progress(index + 1, n, step="pose", **glance.told(), **({"reused": True} if reused else {}))
    merged = {k: np.concatenate([b[k] for b in blocks]) for k in (*SHAPES, "valid")}
    write_npz(job.path("m2/raw-sam3dbody.npz"), **merged)
    hands = {}
    if request["selection"].get("fingers"):
        from . import fingers

        hands = fingers.run(job, clip, merged, masks, K, key, opened, glance, progress, torch, device)
    return {"frames": n, "valid": int(merged["valid"].sum()), "reused": reused, "key": key,
            "bf16_layers_loaded": bf16_layers, **hands}

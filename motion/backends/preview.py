# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Render the verified skeleton and combine it with the exact accepted clip."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from ..core import camera as cam, rot as R, skeleton as sk
from ..io import write_json, write_npz
from ..m5 import tail
from ..m5.export import (BLENDER_DIR, TOOL_DIR, BlenderError, Refined, add_fingers, add_followers, load_refined,
                         local_rotations, run_blender)
from ..m5.face_csv import SHAPES
from ..paths import child_env, patience
from ..tool_paths import find_media_tool


VIEWS = ("match", "side")
PREVIEW_HEIGHT = 540
SIDE_SIZE = (720, 480)
SENSOR_WIDTH = 36.0
SIDE_OFFSET = np.array([5.0, -3.0, 1.9])


def even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def reference_size(width: int, height: int) -> tuple[int, int]:
    scale = min(640 / width, PREVIEW_HEIGHT / height)
    return even(width * scale), even(height * scale)


def lookat_matrix(location, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Blender 카메라 물체 행렬(카메라 → 세계, −Z 를 보고 +Y 가 위)."""
    loc = np.asarray(location, dtype=np.float64)
    f = np.asarray(target, dtype=np.float64) - loc
    f = f / np.linalg.norm(f)
    right = np.cross(f, np.asarray(up, dtype=np.float64))
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, cam_up, -f, loc
    return M


def pose_points(refined: Refined, T=None) -> tuple[np.ndarray, np.ndarray]:
    """프레임마다 뼈 머리 `[N,26,3]` 와 칼끝 `[N,3]`(칼이 없으면 빈 배열 `[0,3]`)."""
    T = T or sk.load_target()
    heads = sk.fk_heads(T, refined.rot_w, refined.root_w)
    sword = refined.meta.get("sword") or {}
    if not sword.get("present", False):
        return heads, np.zeros((0, 3))
    hand = T.i(T.grip["hand"])
    Rh = R.mat_from_quat(refined.rot_w[:, hand])
    grip = heads[:, hand] + np.einsum("nij,j->ni", Rh, np.asarray(T.grip["local"], dtype=np.float64))
    length = float(sword.get("length_m") or T.grip.get("sword_length", 0.805))
    tip_axis = {"+X": 0, "+Y": 1, "+Z": 2}[T.grip["tip_axis"]]
    return heads, grip + length * Rh[:, :, tip_axis]


def side_camera(heads, tips, size=SIDE_SIZE, offset=SIDE_OFFSET) -> dict:
    """고정 3/4 정사영 시점. 대상 = 모든 뼈 머리 · 칼끝을 감싸는 상자의 가운데(높이는 0.8 m 이상). 화면에 다 들어가게 `ortho_scale` 을 정한다."""
    pts = np.concatenate([np.asarray(heads).reshape(-1, 3), np.asarray(tips).reshape(-1, 3)], axis=0)
    target = (pts.min(axis=0) + pts.max(axis=0)) * 0.5
    target[2] = max(0.8, target[2])
    M = lookat_matrix(target + offset, target)
    local = (pts - target) @ M[:3, :2]  # 카메라의 오른쪽 · 위 성분
    hx, hy = np.abs(local).max(axis=0)
    aspect = size[0] / size[1]
    scale = max(2 * (hx + 0.23), aspect * 2 * (hy + 0.24), 3.2)
    return {"matrix": M, "ortho_scale": float(scale), "target": target}


def above_floor(transforms, roots):
    """Raise a conflicting preview camera and keep the hips on the same ray."""
    views = np.array(transforms, dtype=float, copy=True)
    for view, root in zip(views, roots):
        if view[2, 3] <= 0 < root[2]:
            before = root - view[:3, 3]
            view[2, 3] = 0.05
            after = root - view[:3, 3]
            if np.linalg.norm(after) > 1e-6:
                view[:3, :3] = R.shortest_arc(before, after) @ view[:3, :3]
    return views


def reference_views(refined: Refined) -> dict:
    """참조 시점의 렌더 크기 · 렌즈 · 프레임별 카메라 행렬 `[N,4,4]`."""
    rw, rh = reference_size(refined.width, refined.height)
    s = rh / refined.height  # 가로는 짝수 맞춤 때문에 아주 조금 다르다 — 초점은 세로 비로 줄인다
    K = refined.K.copy()
    K[:2] *= s
    views = above_floor(refined.T_wc, refined.root_w)
    mats = np.stack([cam.blender_camera(Tw, K, rw, rh, SENSOR_WIDTH)["matrix"] for Tw in views])
    b0 = cam.blender_camera(refined.T_wc[0], K, rw, rh, SENSOR_WIDTH)
    return {"size": (rw, rh), "lens": b0["lens"], "shift_x": b0["shift_x"], "shift_y": b0["shift_y"], "matrices": mats}


def write_render_input(job, folder, views=VIEWS, frames=None, refined: Refined | None = None, hide_sword: bool | None = None) -> Path:
    """`m6/render-in.json` + `render-in.npz` 를 쓰고 JSON 경로를 돌려준다(자세는 세계 좌표 `W`, 루트 모션 판 그대로)."""
    T = sk.load_target()
    refined = refined or load_refined(job)
    n = refined.n
    frame_list = list(range(n)) if frames is None else sorted({int(i) for i in frames})
    bad = [i for i in frame_list if not 0 <= i < n]
    if bad:
        raise ValueError(f"프레임 번호가 범위(0..{n - 1}) 밖이다: {bad[:5]}")
    unknown = [v for v in views if v not in VIEWS]
    if unknown:
        raise ValueError(f"알 수 없는 시점: {unknown} (가능: {', '.join(VIEWS)})")
    q = local_rotations(T, refined.rot_w)
    if refined.fingers is not None:
        q = add_fingers(q, refined.fingers)
    loc = sk.hips_channel(T, refined.root_w).astype(np.float32)
    heads, tips = pose_points(refined, T)
    arrays = {"hips_loc": loc}
    if refined.face is not None:
        arrays["face"] = refined.face["value"]
    vspecs = []
    if "match" in views:
        rv = reference_views(refined)
        arrays["cam_matrix"] = rv["matrices"].astype(np.float32)
        vspecs.append({"name": "match", "kind": "reference", "size": list(rv["size"]), "lens": rv["lens"], "shift_x": rv["shift_x"],
                       "shift_y": rv["shift_y"], "sensor_width": SENSOR_WIDTH, "out_dir": (folder / "match").as_posix()})
    target = np.zeros(3)
    if "side" in views:
        sc = side_camera(heads, tips)
        target = sc["target"]
        vspecs.append({"name": "side", "kind": "ortho", "size": list(SIDE_SIZE), "matrix": sc["matrix"].tolist(),
                       "ortho_scale": sc["ortho_scale"], "out_dir": (folder / "side").as_posix()})
    else:
        target = np.array([refined.root_w[:, 0].mean(), refined.root_w[:, 1].mean(), 0.0])
    if hide_sword is None:  # `weapon = none` 이면 미리보기에서 칼 메시를 숨긴다
        hide_sword = refined.clip.get("weapon") == "none"
    if refined.fingers is not None:  # 카메라는 위에서 26뼈로 정했다. 손가락과 묶은 머리가 화면을 바꾸지 않는다
        T = sk.load_target("mannequin56")
    T, q = add_followers(T, q, tail.sway(refined.rot_w, refined.root_w, refined.fps))
    arrays["q_local"] = q.astype(np.float32)
    write_npz(job.path("m6", "render-in.npz"), **arrays)
    p = job.path("m6", "render-in.json")
    write_json(p, {
        "schema": "renderin/1", "blend": (TOOL_DIR / T.blend).as_posix(), "npz": job.path("m6", "render-in.npz").as_posix(),
        "fps": {"num": refined.fps_num, "den": refined.fps_den}, "frames": n, "frame_list": frame_list,
        "bones": list(T.bones), "driven": [bool(d) for d in T.driven], "views": vspecs,
        "floor": {"target": [float(target[0]), float(target[1]), 0.0], "half_m": 10.0}, "hide_sword": bool(hide_sword),
        **({} if refined.face is None else {"shapes": list(SHAPES)}),
    }, indent=1)
    return p


def sticks(refined, folder):
    target = sk.load_target()
    heads, _ = pose_points(refined, target)
    w, h = reference_size(refined.width, refined.height)
    folder.mkdir(parents=True, exist_ok=True)
    for i, transform in enumerate(refined.T_wc):
        xy = cam.project(refined.K, cam.apply_T(cam.invert_T(transform), heads[i]))
        xy *= [w / refined.width, h / refined.height]
        xy = np.clip(np.nan_to_num(xy), -10000, 10000).astype(int)
        img = np.full((h, w, 3), (32, 25, 19), dtype=np.uint8)
        for j, parent in enumerate(target.parent):
            if parent >= 0 and target.bones[j] != "Sword":
                cv2.line(img, tuple(xy[parent]), tuple(xy[j]), (95, 210, 236), 4, cv2.LINE_AA)
        cv2.imencode(".png", img)[1].tofile(folder / f"{i:05d}.png")


def encode(job, folder, refined, dest, compare):
    fps = f"{refined.fps_num}/{refined.fps_den}"
    args = [find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-framerate", fps,
            "-protocol_whitelist", "file", "-i", str(folder / "%05d.png")]
    if compare:
        w, h = reference_size(refined.width, refined.height)
        args += ["-protocol_whitelist", "file", "-i", str(job.path("clip.mp4")),
                 "-filter_complex", f"[1:v]scale={w}:{h},setsar=1[src];[src][0:v]hstack=shortest=1"]
    args += ["-an", "-map_metadata", "-1", "-frames:v", str(refined.n), "-pix_fmt", "yuv420p",
             "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "20", str(dest)]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=180 * patience(), env=child_env())
    probe = subprocess.check_output([find_media_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                     "-count_frames", "-show_entries", "stream=nb_read_frames,avg_frame_rate",
                                     "-of", "json", str(dest)], timeout=90 * patience(), env=child_env())
    streams = json.loads(probe).get("streams", [])
    rate = Fraction(fps)
    if (len(streams) != 1 or streams[0].get("nb_read_frames") != str(refined.n)
            or streams[0].get("avg_frame_rate") != f"{rate.numerator}/{rate.denominator}"):
        raise ValueError("preview timeline")


def make_previews(job, root, control, *, retry=False):
    """Publish a complete pair or keep the previous comparison intact."""
    refined = load_refined(job)
    with tempfile.TemporaryDirectory(dir=control, prefix="render-") as temp:
        folder = Path(temp)
        try:
            spec = write_render_input(job, folder, refined=refined)
            run_blender(BLENDER_DIR / "render_preview.py",
                        ["--input", spec, "--result", folder / "result.json"], timeout=2000)
            for view, output in (("match", "compare"), ("side", "side")):
                encode(job, folder / view, refined, folder / f"{output}.mp4", view == "match")
            # Fallback footage has its own name. Until verified.json switches
            # over, a failed or interrupted retry never replaces that video.
            for name in ("side.mp4", "compare.mp4"):
                (folder / name).replace(root / name)
            return "rendered"
        except (BlenderError, OSError, ValueError, subprocess.SubprocessError):
            if retry:
                return "missing"
        try:
            sticks(refined, folder / "sticks")
            encode(job, folder / "sticks", refined, folder / "sticks.mp4", True)
            (folder / "sticks.mp4").replace(root / "sticks.mp4")
            return "sticks"
        except (OSError, ValueError, subprocess.SubprocessError, cv2.error):
            return "missing"

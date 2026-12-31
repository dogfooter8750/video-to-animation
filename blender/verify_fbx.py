# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Blender 헤드리스: 내보낸 FBX 를 다시 들여 검증한다 (T23). 엔진 기술 설계 6.3절 '검증'.

부르는 법:
    blender.exe -b --factory-startup --python-exit-code 1 --python verify_fbx.py -- --input <verify-*.json> [--input …] --result <결과.json>

입력 JSON(`verifyin/1`)마다 한 파일을 검사한다:
  - FBX 머리말: 프레임률 · `UnitScaleFactor = 100` · `UpAxis = 1`(1.5절)
  - 키 개수 = 프레임 수, 키 간격 = 1/fps
  - 다시 들인 뿌리 뼈대 한 개 · 뼈 이름이 계약과 같음(26개) · `Sword` 의 부모 · 스킨 메시 · 액션 1개 · 액션 길이
  - 표정이 있는 작업(`shapes`)은 셰이프키의 이름과 차례, 프레임마다의 값이 기대값(`face`)과 `face_tol` 안
  - 프레임마다 모든 뼈 머리 위치(Hips 포함)가 기대값(`heads`, numpy FK)과 `tol_m`(1 mm) 안
  - 뼈 길이가 프레임을 따라 변하지 않음(`bone_len_dev_m`), 위팔 길이 0.28 ± 0.003
  - 크기 키 · `Hips` 밖의 위치 키가 시간에 따라 변하지 않음(내보내기가 모든 뼈에 상수 키를 넣어도 값이 일정하면 통과 — 6.6절 3번)
검사에 걸리는 것은 모두 모아 `errors` 에 적고, 하나라도 있으면 끝 코드 1 로 멈춘다.
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import bpy


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    inputs, result = [], None
    i = 0
    while i < len(argv):
        if argv[i] == "--input":
            inputs.append(argv[i + 1])
            i += 2
        elif argv[i] == "--result":
            result = argv[i + 1]
            i += 2
        else:
            raise SystemExit(f"알 수 없는 인자: {argv[i]}")
    if not inputs or result is None:
        raise SystemExit("--input <json> 과 --result <json> 이 필요하다")
    return inputs, result


def write_result(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_header(fbx):
    """FBX 머리말(GlobalSettings)과 키 시각 목록."""
    from io_scene_fbx import parse_fbx
    from io_scene_fbx.fbx_utils import FBX_KTIME_V7, FBX_KTIME_V8

    elements, file_version = parse_fbx.parse(str(fbx))
    settings = next(el for el in elements.elems if el.id == b"GlobalSettings")
    properties = next(el for el in settings.elems if el.id == b"Properties70")
    header = {el.props[0]: el.props[-1] for el in properties.elems}
    objects = next(el for el in elements.elems if el.id == b"Objects")
    timelines = [key.props[0] for el in objects.elems if el.id == b"AnimationCurve" for key in el.elems if key.id == b"KeyTime"]
    ticks = FBX_KTIME_V7 if file_version < 8000 else FBX_KTIME_V8
    return header, timelines, ticks, file_version


def verify_one(path):
    t0 = time.perf_counter()
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != "verifyin/1":
        raise ValueError(f"입력 스키마가 다르다: {spec.get('schema')}")
    errors = []
    frames = spec["frames"]
    fps = spec["fps"]
    fps_f = fps["num"] / fps["den"]
    fbx = Path(spec["fbx"])
    with np.load(spec["npz"], allow_pickle=False) as z:
        expect = z["heads"].astype(np.float64)
        face = z["face"].astype(np.float64) if "shapes" in spec else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps_f))
    scene.render.fps_base = scene.render.fps / fps_f

    # ---- 머리말 · 키 시각(파일을 직접 읽는다) ----
    header, timelines, ticks, file_version = read_header(fbx)
    if abs(header[b"CustomFrameRate"] - fps_f) >= 1e-4:
        errors.append(f"프레임률 {header[b'CustomFrameRate']} ≠ {fps_f}")
    if header[b"UnitScaleFactor"] != 100.0:
        errors.append(f"UnitScaleFactor {header[b'UnitScaleFactor']} ≠ 100")
    if header[b"UpAxis"] != 1 or header[b"UpAxisSign"] != 1:
        errors.append(f"UpAxis {header[b'UpAxis']}/{header[b'UpAxisSign']} ≠ 1/1")
    if not timelines:
        errors.append("애니메이션 곡선이 없다")
        timeline = []
    else:
        timeline = max(timelines, key=len)
        if len(timeline) != frames:
            errors.append(f"키 개수 {len(timeline)} ≠ 프레임 수 {frames}")
        elif frames > 1:
            step_err = float(np.max(np.abs(np.diff(np.asarray(timeline, dtype=np.float64)) / ticks - 1.0 / fps_f)))
            if step_err > 5e-8:
                errors.append(f"키 간격이 1/fps 와 다르다(최대 {step_err:.2e} s)")

    # ---- 다시 들이기 ----
    bpy.ops.import_scene.fbx(filepath=str(fbx), use_anim=True)
    armatures = [o for o in scene.objects if o.type == "ARMATURE"]
    info = {"fbx": str(fbx), "bytes": fbx.stat().st_size, "file_version": file_version, "frames": frames, "fps": fps,
            "unit_scale": header.get(b"UnitScaleFactor"), "axis_up": header.get(b"UpAxis"),
            "custom_frame_rate": header.get(b"CustomFrameRate"), "key_count": len(timeline)}
    if len(armatures) != 1:
        errors.append(f"뼈대 물체가 하나여야 한다({len(armatures)}개)")
        return {**info, "ok": False, "errors": errors, "seconds": time.perf_counter() - t0}
    rig = armatures[0]
    names = spec["bones"]
    imported = set(rig.pose.bones.keys())
    if imported != set(names):
        errors.append(f"뼈 이름이 계약과 다르다: 차이 {sorted(imported ^ set(names))}")
    if "Sword" in rig.pose.bones and (rig.pose.bones["Sword"].parent is None or rig.pose.bones["Sword"].parent.name != spec["sword_parent"]):
        errors.append(f"Sword 의 부모가 {spec['sword_parent']} 이 아니다")
    meshes = [o for o in scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)]
    if not meshes:
        errors.append("스킨 메시가 없다")
    actions = [a for a in bpy.data.actions if a.slots[0].target_id_type != "KEY"]  # 셰이프키의 곡선은 다른 액션으로 들어온다
    if len(actions) != 1:
        errors.append(f"액션이 하나여야 한다({len(actions)}개)")
    info.update(bones=len(rig.data.bones), skinned_meshes=len(meshes), actions=len(actions))
    shapes = [k for o in meshes if o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:]]
    if face is not None and [k.name for k in shapes] != spec["shapes"]:
        errors.append(f"셰이프키 이름이 계약과 다르다({len(shapes)}개)")
        face = None
    if errors and not (imported == set(names) and actions):
        return {**info, "ok": False, "errors": errors, "seconds": time.perf_counter() - t0}

    action = rig.animation_data.action
    start, end = map(float, action.frame_range)
    step = (end - start) / (frames - 1) if frames > 1 else 1.0
    info.update(action_start=start, action_end=end, action_step=step, action_name=action.name)
    if frames > 1 and abs(step * fps_f / scene.render.fps - 1.0) > 2e-3 and abs(step - 1.0) > 2e-3:
        errors.append(f"액션 길이가 이상하다: 시작 {start} 끝 {end} (프레임 {frames})")

    # ---- 프레임마다 뼈 머리 위치 ----
    got = np.zeros((frames, len(names), 3))
    scale = np.ones((frames, len(names), 3))
    loc = np.zeros((frames, len(names), 3))
    shown = np.zeros((frames, len(shapes)))
    for i in range(frames):
        frame = start + i * step
        scene.frame_set(int(np.floor(frame + 1e-9)), subframe=float(frame - np.floor(frame + 1e-9)))
        for j, name in enumerate(names):
            pb = rig.pose.bones[name]
            got[i, j] = list(rig.matrix_world @ pb.head)
            scale[i, j] = list(pb.scale)
            loc[i, j] = list(pb.location)
        shown[i] = [k.value for k in shapes]
    err = np.linalg.norm(got - expect, axis=2)
    worst = float(err.max())
    worst_bone = names[int(np.unravel_index(np.argmax(err), err.shape)[1])]
    hips_err = float(err[:, 0].max())
    tol = spec["tol_m"]
    if worst > tol:
        errors.append(f"뼈 머리 위치 왕복 오차 {worst * 1000:.3f} mm > {tol * 1000:.3f} mm (뼈 {worst_bone})")
    if face is not None:
        off = np.abs(shown - face)
        info["max_face_err"] = float(off.max())
        if off.max() > spec["face_tol"]:
            i, j = np.unravel_index(np.argmax(off), off.shape)
            errors.append(f"표정 값이 다르다: {spec['shapes'][j]} 프레임 {i} 에서 {off.max():.4f} > {spec['face_tol']}")
    # 뼈 길이 편차(굽기 뒤 길이가 변하지 않아야 한다)
    parent_idx = spec["parent"]
    child = [j for j in range(len(names)) if parent_idx[j] >= 0]
    lens = np.stack([np.linalg.norm(got[:, j] - got[:, parent_idx[j]], axis=1) for j in child], axis=1)
    bone_len_dev = float((lens.max(axis=0) - lens.min(axis=0)).max())
    if bone_len_dev > 1e-3:
        errors.append(f"뼈 길이가 프레임을 따라 변한다(최대 {bone_len_dev * 1000:.3f} mm)")
    arm_i, fore_i = names.index("LeftArm"), names.index("LeftForeArm")
    upper_arm = float(np.linalg.norm(got[0, fore_i] - got[0, arm_i]))
    if abs(upper_arm - spec["upper_arm_m"]) >= 0.003:
        errors.append(f"위팔 길이 {upper_arm:.4f} m ≠ {spec['upper_arm_m']} ± 0.003")
    scale_var = float(np.ptp(scale, axis=0).max())
    loc_var = float(np.ptp(loc[:, 1:], axis=0).max())  # Hips(0번) 밖의 뼈 위치
    if scale_var > 1e-4:
        errors.append(f"크기가 시간에 따라 변한다(최대 {scale_var:.2e})")
    if loc_var > 1e-4:
        errors.append(f"Hips 밖의 뼈 위치가 시간에 따라 변한다(최대 {loc_var:.2e} m)")
    info.update(scale_var=scale_var, nonroot_loc_var_m=loc_var, anim_curves=len(timelines))
    info.update(max_head_err_m=worst, max_head_err_bone=worst_bone, hips_err_m=hips_err, bone_len_dev_m=bone_len_dev,
                upper_arm_m=upper_arm, root_range_m=np.ptp(got[:, 0], axis=0).tolist(),
                hips_first=got[0, 0].tolist(), hips_last=got[-1, 0].tolist())
    # 첫 프레임의 몸 방위: 왼 · 오른 엉덩이 벡터(왼쪽 = 오른 → 왼)와 어깨 벡터(검사용으로 기록)
    lu, ru = names.index("LeftUpLeg"), names.index("RightUpLeg")
    info["hip_lr_first"] = (got[0, lu] - got[0, ru]).tolist()
    return {**info, "ok": not errors, "errors": errors, "seconds": time.perf_counter() - t0}


def main():
    inputs, result = parse_args()
    out = {"ok": False, "blender": bpy.app.version_string, "items": [], "error": None}
    try:
        for p in inputs:
            out["items"].append(verify_one(p))
        out["ok"] = all(i["ok"] for i in out["items"])
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        write_result(result, out)
        raise
    write_result(result, out)
    for item in out["items"]:
        print("VERIFY", Path(item["fbx"]).name, "OK" if item["ok"] else "FAIL", item.get("errors"), flush=True)
    if not out["ok"]:
        sys.exit(1)


main()

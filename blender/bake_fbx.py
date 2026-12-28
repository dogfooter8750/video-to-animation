# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Blender 헤드리스: 마네킹에 키를 넣고 FBX 로 내보낸다 (T23). 엔진 기술 설계 6.3절 · 1.5절.

부르는 법(창을 띄우지 않는다):
    blender.exe -b --factory-startup --python-exit-code 1 --python bake_fbx.py -- --input <bake-*.json> [--input …] --result <결과.json>

입력 JSON(`bakein/1`)은 `m5/export.py` 의 `write_bake_input` 이 쓴다. 로컬 회전 · `Hips` 위치 채널은 numpy 로 미리 계산해 `npz` 에 있고
(`q_local[N,26,4]` `[w,x,y,z]` · `hips_loc[N,3]` · `heads[N,26,3]`), 여기서는 계산하지 않고 키만 넣는다(`motion` 패키지를 불러오지 않는다).

- 키: 움직이는 뼈 22개의 회전 + `Hips` 위치만(크기 · 다른 뼈 위치 키 없음). 보간 LINEAR. 액션 이름 = 작업 슬러그. 장면 프레임 = 프레임 번호 `i`(0부터).
- 자기 점검: 0 · 가운데 · 끝 프레임에서 Blender 가 평가한 뼈 머리 위치가 numpy FK 와 `check_tol_m`(1e-5 m) 안에서 같아야 한다.
- 입력이 여럿이면 한 번 띄운 Blender 에서 차례로 처리한다(파일마다 `.blend` 를 다시 열어 장면을 깨끗이 한다).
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


def find_rig():
    rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "Hips" in o.data.bones]
    if len(rigs) != 1:
        raise ValueError(f"뼈대 물체가 하나여야 한다(Hips 가 든 ARMATURE {len(rigs)}개)")
    return rigs[0]


def set_clock(scene, fps, frames):
    """`set_clock`: fps = round(f), fps_base = round(f)/f. 프레임 번호 = i(0부터)."""
    f = fps["num"] / fps["den"]
    scene.render.fps = int(round(f))
    scene.render.fps_base = scene.render.fps / f
    scene.frame_start = 0
    scene.frame_end = frames - 1
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def key_rig(rig, spec, arrays):
    """움직이는 뼈 22개의 회전과 Hips 위치만 키로 넣는다."""
    q_local = arrays["q_local"].astype(np.float64)
    hips_loc = arrays["hips_loc"].astype(np.float64)
    bones = spec["bones"]
    driven = spec["driven"]
    n = spec["frames"]
    if q_local.shape != (n, len(bones), 4) or hips_loc.shape != (n, 3):
        raise ValueError(f"입력 모양이 다르다: q_local {q_local.shape}, hips_loc {hips_loc.shape}, 프레임 {n}")
    pbs = [rig.pose.bones[name] for name in bones]
    for pb in pbs:
        pb.rotation_mode = "QUATERNION"
    # 키를 넣기 전에 모든 뼈를 쉼 자세로(깨끗한 시작)
    for pb in pbs:
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
    keyed = [i for i, d in enumerate(driven) if d]
    hips = pbs[0]
    for f in range(n):
        hips.location = hips_loc[f]
        hips.keyframe_insert("location", frame=float(f), group="Hips")
        for b in keyed:
            pb = pbs[b]
            pb.rotation_quaternion = q_local[f, b]
            pb.keyframe_insert("rotation_quaternion", frame=float(f), group=pb.name)
    action = rig.animation_data.action
    action.name = spec["action"]
    curves = 0
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    curves += 1
                    for key in curve.keyframe_points:
                        key.interpolation = "LINEAR"
    return curves


def self_check(rig, spec, arrays):
    """0 · 가운데 · 끝 프레임의 뼈 머리 위치가 numpy FK 와 같은가."""
    scene = bpy.context.scene
    heads = arrays["heads"].astype(np.float64)
    n = spec["frames"]
    worst = 0.0
    for f in sorted({0, n // 2, n - 1}):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        actual = np.array([list(rig.matrix_world @ rig.pose.bones[name].head) for name in spec["bones"]])
        err = float(np.max(np.linalg.norm(actual - heads[f], axis=1)))
        worst = max(worst, err)
        if err > spec["check_tol_m"]:
            raise ValueError(f"Blender 뼈 평가가 numpy FK 와 다르다: 프레임 {f} 최대 {err:.3e} m (허용 {spec['check_tol_m']:.0e})")
    return worst


def check_rest(rig, spec):
    """계약의 쉼 자세 머리 위치와 .blend 의 쉼 자세가 같은가(자산이 바뀌었는지)."""
    rest = np.array(spec["rest_heads"], dtype=np.float64)
    actual = np.array([list(rig.matrix_world @ rig.data.bones[name].head_local) for name in spec["bones"]])
    err = float(np.max(np.linalg.norm(actual - rest, axis=1)))
    if err > 1e-5:
        raise ValueError(f".blend 의 쉼 자세가 대상 리그 계약과 다르다(최대 {err:.3e} m) — 자산이나 계약 파일이 바뀌었다")
    names = [b.name for b in rig.data.bones]
    if sorted(names) != sorted(spec["bones"]):
        raise ValueError(f"뼈 이름이 계약과 다르다: {sorted(set(names) ^ set(spec['bones']))}")
    return err


def export_fbx(rig, spec):
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers):
            obj.select_set(True)
    bpy.context.view_layer.objects.active = rig
    args = dict(spec["fbx_args"])
    for k in ("bake_anim_step", "bake_anim_simplify_factor"):
        if k in args:
            args[k] = float(args[k])
    Path(spec["fbx"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(filepath=str(spec["fbx"]), use_selection=True, object_types={"ARMATURE", "MESH"}, **args)
    # Blender 는 열어 둔 .blend 의 전체 경로를 FBX 에 적는다(`ApplicationNativeFile`). 파일을 받는 사람에게 설치 폴더와
    # 사용자 이름이 보이지 않게 빈칸으로 덮는다. 바이트 수가 같아 파일 안의 자리표는 그대로다.
    fbx, path = Path(spec["fbx"]), bpy.data.filepath.encode("utf-8")
    fbx.write_bytes(fbx.read_bytes().replace(path, b" " * len(path)))


def bake_one(path):
    t0 = time.perf_counter()
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != "bakein/1":
        raise ValueError(f"입력 스키마가 다르다: {spec.get('schema')}")
    with np.load(spec["npz"], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    bpy.ops.wm.open_mainfile(filepath=spec["blend"], load_ui=False)
    rig = find_rig()
    rest_err = check_rest(rig, spec)
    set_clock(bpy.context.scene, spec["fps"], spec["frames"])
    t_key = time.perf_counter()
    curves = key_rig(rig, spec, arrays)
    key_s = time.perf_counter() - t_key
    fk_err = self_check(rig, spec, arrays)
    t_exp = time.perf_counter()
    export_fbx(rig, spec)
    export_s = time.perf_counter() - t_exp
    fbx = Path(spec["fbx"])
    return {
        "variant": spec["variant"], "fbx": str(fbx), "bytes": fbx.stat().st_size, "frames": spec["frames"],
        "fps": spec["fps"], "action": spec["action"], "fcurves": curves, "rest_err_m": rest_err, "fk_check_err_m": fk_err,
        "seconds": time.perf_counter() - t0, "key_seconds": key_s, "export_seconds": export_s,
    }


def main():
    inputs, result = parse_args()
    out = {"ok": False, "blender": bpy.app.version_string, "numpy": np.__version__, "items": [], "error": None}
    try:
        for p in inputs:
            out["items"].append(bake_one(p))
        out["ok"] = True
    except BaseException as e:  # noqa: BLE001 — 결과 파일에 까닭을 남기고 다시 올린다
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        write_result(result, out)
        raise
    write_result(result, out)
    print("BAKE_OK", json.dumps([(i["variant"], i["frames"], round(i["seconds"], 2)) for i in out["items"]]), flush=True)


main()

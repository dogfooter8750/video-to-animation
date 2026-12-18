# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Blender 헤드리스: 마네킹을 참조 시점 · 옆 시점에서 PNG 로 그린다 (T24). 엔진 기술 설계 8.2절 `m6.render` · 1.1절 카메라 · 11절 T24.

부르는 법(창을 띄우지 않는다):
    blender.exe -b --factory-startup --python-exit-code 1 --python render_preview.py -- --input <renderin.json> --result <결과.json>

입력 JSON(`renderin/1`)은 `m6/compose.py` 의 `write_render_input` 이 쓴다. 자세는 키 없이 프레임마다 직접 넣는다(`q_local` · `hips_loc` — 굽기와 같은 값).
카메라 행렬 · 렌즈 · 옆 시점은 numpy 쪽에서 계산해 넘기므로 여기서는 그대로 쓴다(`motion` 패키지를 불러오지 않는다).

- 시점 `reference`: 프레임마다 카메라 행렬(`cam_matrix[N,4,4]`, 카메라 → 세계 `R_wc·diag(1,−1,−1)`)·렌즈 · 시프트.
- 시점 `ortho`: 고정 정사영 카메라(행렬 · `ortho_scale`).
- 시점마다 선택 칸 `frames`(번호 목록)가 있으면 그 프레임만 그린다(T27 판단 재료가 키 · 사건마다 다른 창을 한 번에 그리려고 더한 칸. 없으면 `frame_list` 전부).
- 바닥(큰 판 + 0.5 m 격자) · 중립 배경 · 워크벤치 렌더러. 렌더 결과는 `<out_dir>/<프레임 번호 5자리>.png`.
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import bpy
import bmesh
from mathutils import Matrix


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    spec, result = None, None
    i = 0
    while i < len(argv):
        if argv[i] == "--input":
            spec = argv[i + 1]
            i += 2
        elif argv[i] == "--result":
            result = argv[i + 1]
            i += 2
        else:
            raise SystemExit(f"알 수 없는 인자: {argv[i]}")
    if spec is None or result is None:
        raise SystemExit("--input <json> 과 --result <json> 이 필요하다")
    return spec, result


def write_result(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def surface(name, rgb):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*rgb, 1.0)
    return material


def floor_grid(target, half_m):
    """큰 바닥판 + 0.5 m 격자(2 m 마다 조금 굵게)."""
    bpy.ops.mesh.primitive_plane_add(size=150)
    floor = bpy.context.object
    floor.name = "Floor"
    floor.data.materials.append(surface("Ground", (0.17, 0.215, 0.25)))
    material = surface("Grid", (0.27, 0.32, 0.36))
    verts, faces = [], []
    steps = int(round(half_m / 0.5))
    for k in range(-steps, steps + 1):
        c = k * 0.5
        w = 0.007 if k % 2 else 0.011
        for corners in (((c - w, -half_m), (c + w, -half_m), (c + w, half_m), (c - w, half_m)),
                        ((-half_m, c - w), (half_m, c - w), (half_m, c + w), (-half_m, c + w))):
            faces.append(tuple(range(len(verts), len(verts) + 4)))
            verts.extend((x + target[0], y + target[1], 0.002) for x, y in corners)
    mesh = bpy.data.meshes.new("Grid")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Grid", mesh)
    bpy.context.scene.collection.objects.link(obj)


def render_setup():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.display.render_aa = "8"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    shading.background_type = "WORLD"
    shading.show_shadows = True
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.show_specular_highlight = True
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Neutral")
    scene.world.color = (0.105, 0.134, 0.17)


def make_camera(view):
    cam = bpy.data.objects.new(view["name"], bpy.data.cameras.new(view["name"]))
    bpy.context.scene.collection.objects.link(cam)
    cam.data.clip_start = 0.05
    cam.data.clip_end = 200
    if view["kind"] == "reference":
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.sensor_width = view["sensor_width"]
        cam.data.lens = view["lens"]
        cam.data.shift_x = view["shift_x"]
        cam.data.shift_y = view["shift_y"]
    elif view["kind"] == "ortho":
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = view["ortho_scale"]
        cam.matrix_world = Matrix(view["matrix"])
    else:
        raise ValueError(f"알 수 없는 시점 종류: {view['kind']}")
    return cam


def hide_sword(rig):
    """`weapon = none`: 칼 조각(정점 그룹 `Sword`)을 메시에서 뺀다(렌더 장면에서만)."""
    for mesh in bpy.context.scene.objects:
        if mesh.type != "MESH" or not any(m.type == "ARMATURE" and m.object == rig for m in mesh.modifiers):
            continue
        group = mesh.vertex_groups.get("Sword")
        if group is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(mesh.data)
        layer = bm.verts.layers.deform.active
        doomed = [v for v in bm.verts if layer is not None and group.index in v[layer] and v[layer][group.index] > 0.5]
        bmesh.ops.delete(bm, geom=doomed, context="VERTS")
        bm.to_mesh(mesh.data)
        bm.free()


def main():
    spec_path, result_path = parse_args()
    out = {"ok": False, "blender": bpy.app.version_string, "views": {}, "error": None}
    try:
        t0 = time.perf_counter()
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        if spec.get("schema") != "renderin/1":
            raise ValueError(f"입력 스키마가 다르다: {spec.get('schema')}")
        with np.load(spec["npz"], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        bpy.ops.wm.open_mainfile(filepath=spec["blend"], load_ui=False)
        rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "Hips" in o.data.bones]
        if len(rigs) != 1:
            raise ValueError("뼈대 물체가 하나여야 한다")
        rig = rigs[0]
        scene = bpy.context.scene
        f = spec["fps"]["num"] / spec["fps"]["den"]
        scene.render.fps = int(round(f))
        scene.render.fps_base = scene.render.fps / f
        scene.frame_start, scene.frame_end = 0, spec["frames"] - 1
        if spec.get("hide_sword"):
            hide_sword(rig)
        render_setup()
        floor_grid(spec["floor"]["target"], spec["floor"]["half_m"])
        cams = {v["name"]: make_camera(v) for v in spec["views"]}
        for v in spec["views"]:
            Path(v["out_dir"]).mkdir(parents=True, exist_ok=True)
        bones = spec["bones"]
        pbs = [rig.pose.bones[n] for n in bones]
        for pb in pbs:
            pb.rotation_mode = "QUATERNION"
        driven = [i for i, d in enumerate(spec["driven"]) if d]
        q_local = arrays["q_local"].astype(np.float64)
        hips_loc = arrays["hips_loc"].astype(np.float64)
        cam_matrix = arrays.get("cam_matrix")
        setup_s = time.perf_counter() - t0
        t_render = time.perf_counter()
        counts = {v["name"]: 0 for v in spec["views"]}
        # 시점마다 `frames`(선택)가 있으면 그 프레임만 그린다(없으면 `frame_list` 전부 — 이전 입력과 같은 동작)
        only = {v["name"]: (None if v.get("frames") is None else {int(k) for k in v["frames"]}) for v in spec["views"]}
        for i in spec["frame_list"]:
            pbs[0].location = hips_loc[i]
            for b in driven:
                pbs[b].rotation_quaternion = q_local[i, b]
            bpy.context.view_layer.update()
            for v in spec["views"]:
                if only[v["name"]] is not None and i not in only[v["name"]]:
                    continue
                cam = cams[v["name"]]
                if v["kind"] == "reference":
                    cam.matrix_world = Matrix(cam_matrix[i].astype(np.float64).tolist())
                scene.camera = cam
                scene.render.resolution_x, scene.render.resolution_y = v["size"]
                scene.render.filepath = str(Path(v["out_dir"]) / f"{i:05d}.png")
                bpy.ops.render.render(write_still=True)
                counts[v["name"]] += 1
        render_s = time.perf_counter() - t_render
        for v in spec["views"]:
            out["views"][v["name"]] = {"frames": counts[v["name"]], "size": v["size"]}
        out.update(setup_seconds=setup_s, render_seconds=render_s, frames=len(spec["frame_list"]),
                   seconds_per_image=render_s / max(1, sum(counts.values())), ok=True)
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        write_result(result_path, out)
        raise
    write_result(result_path, out)
    print("RENDER_OK", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k != "views"}), flush=True)


if __name__ == "__main__":
    main()

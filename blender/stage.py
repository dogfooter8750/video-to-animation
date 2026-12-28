# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Blender headless: several mannequins on one stage. Bake them into one FBX, check that FBX, or draw a preview.

How to call it (no window opens):
    blender -b --factory-startup --python-exit-code 1 --python stage.py -- --input <stagein.json> --result <result.json>

`stagein/1` carries `mode` ("bake", "verify" or "render"), the contract values the single person scripts use (`bones`,
`driven`, `parent`, `rest_heads`, `fbx_args`, `fps`, `frames`) and `npz` with, for P people, `q_local[P,N,26,4]`,
`hips_loc[P,N,3]` and `heads[P,N,26,3]` (the bone head positions the numbers should produce). Everything is computed
beforehand with numpy; this script only keys, exports, re-imports and draws. The `motion` package is not imported.

- bake: copies the mannequin once per person (own armature `Person1`, `Person2`, ... and own skinned mesh), keys every
  armature with the same 22 rotation channels and the Hips location as the single person FBX, checks three frames
  against the numpy positions and writes one FBX with one take.
- verify: re-imports that FBX and compares every bone head of every person in every frame, like verify_fbx.py (1 mm).
- render: draws the stage with the original camera, one colour per person.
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
    for flag, value in zip(argv[::2], argv[1::2]):
        if flag == "--input":
            spec = value
        elif flag == "--result":
            result = value
        else:
            raise SystemExit(f"unknown argument: {flag}")
    if spec is None or result is None:
        raise SystemExit("--input <json> and --result <json> are required")
    return spec, result


def write_result(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def find_rig():
    rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "Hips" in o.data.bones]
    if len(rigs) != 1:
        raise ValueError(f"expected one armature with a Hips bone, found {len(rigs)}")
    return rigs[0]


def skinned(rig):
    return [o for o in bpy.context.scene.objects
            if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)]


def set_clock(scene, fps, frames):
    f = fps["num"] / fps["den"]
    scene.render.fps = int(round(f))
    scene.render.fps_base = scene.render.fps / f
    scene.frame_start = 0
    scene.frame_end = frames - 1
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def tint(material, rgb, name):
    """The person's colour on the head and torso materials of the mannequin (`name` is the original material name);
    the left/right limb colours stay."""
    if name == "M_center":
        material.diffuse_color = (*rgb, 1.0)
    elif name == "M_chest":
        material.diffuse_color = (*[min(1.0, c * 0.55 + 0.45) for c in rgb], 1.0)
    elif name == "M_pelvis":
        material.diffuse_color = (*[c * 0.62 for c in rgb], 1.0)


def make_people(rig, people):
    """One armature + skinned mesh per person. The first person reuses the original objects."""
    meshes = skinned(rig)
    if len(meshes) != 1:
        raise ValueError(f"expected one skinned mesh, found {len(meshes)}")
    src, base = meshes[0], meshes[0].data
    out = []
    for p, person in enumerate(people):
        if p == 0:
            r, m = rig, src
            m.data = base.copy()
        else:
            r = rig.copy()
            r.data = rig.data.copy()
            bpy.context.scene.collection.objects.link(r)
            m = src.copy()
            m.data = base.copy()
            bpy.context.scene.collection.objects.link(m)
            m.parent = r if src.parent == rig else None
            if src.parent == rig:
                m.matrix_parent_inverse = src.matrix_parent_inverse.copy()
            for mod in m.modifiers:
                if mod.type == "ARMATURE":
                    mod.object = r
        r.name = r.data.name = person["name"]
        m.name = f"{person['name']}Mesh"
        for k, material in enumerate(list(m.data.materials)):
            fresh = material.copy()
            if person.get("skin"):
                tint(fresh, person["skin"], material.name)
            fresh.name = f"{material.name}.{person['name']}"
            m.data.materials[k] = fresh
        out.append((r, m))
    return out


def key_rig(rig, spec, q_local, hips_loc):
    n = spec["frames"]
    bones, driven = spec["bones"], spec["driven"]
    if q_local.shape != (n, len(bones), 4) or hips_loc.shape != (n, 3):
        raise ValueError(f"input shape differs: q_local {q_local.shape}, hips_loc {hips_loc.shape}, frames {n}")
    pbs = [rig.pose.bones[name] for name in bones]
    for pb in pbs:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
    keyed = [i for i, d in enumerate(driven) if d]
    for f in range(n):
        pbs[0].location = hips_loc[f]
        pbs[0].keyframe_insert("location", frame=float(f), group="Hips")
        for b in keyed:
            pbs[b].rotation_quaternion = q_local[f, b]
            pbs[b].keyframe_insert("rotation_quaternion", frame=float(f), group=pbs[b].name)
    action = rig.animation_data.action
    action.name = f"{rig.name}Take"
    curves = 0
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    curves += 1
                    for key in curve.keyframe_points:
                        key.interpolation = "LINEAR"
    return curves


def check_rest(rig, spec):
    rest = np.array(spec["rest_heads"], dtype=np.float64)
    actual = np.array([list(rig.matrix_world @ rig.data.bones[name].head_local) for name in spec["bones"]])
    err = float(np.max(np.linalg.norm(actual - rest, axis=1)))
    if err > 1e-5:
        raise ValueError(f"the .blend rest pose differs from the rig contract by {err:.3e} m")
    return err


def self_check(rigs, spec, heads):
    scene = bpy.context.scene
    n = spec["frames"]
    worst = 0.0
    for f in sorted({0, n // 2, n - 1}):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        for p, rig in enumerate(rigs):
            actual = np.array([list(rig.matrix_world @ rig.pose.bones[name].head) for name in spec["bones"]])
            err = float(np.max(np.linalg.norm(actual - heads[p, f], axis=1)))
            worst = max(worst, err)
            if err > spec["check_tol_m"]:
                raise ValueError(f"Blender differs from numpy FK: person {p + 1} frame {f} by {err:.3e} m")
    return worst


def bake(spec, arrays):
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=spec["blend"], load_ui=False)
    rig = find_rig()
    rest_err = check_rest(rig, spec)
    set_clock(bpy.context.scene, spec["fps"], spec["frames"])
    people = make_people(rig, spec["people"])
    curves = [key_rig(r, spec, arrays["q_local"][p].astype(np.float64), arrays["hips_loc"][p].astype(np.float64))
              for p, (r, _) in enumerate(people)]
    fk_err = self_check([r for r, _ in people], spec, arrays["heads"].astype(np.float64))
    bpy.ops.object.select_all(action="DESELECT")
    for r, m in people:
        r.select_set(True)
        m.select_set(True)
    bpy.context.view_layer.objects.active = people[0][0]
    args = dict(spec["fbx_args"])
    for k in ("bake_anim_step", "bake_anim_simplify_factor"):
        if k in args:
            args[k] = float(args[k])
    Path(spec["fbx"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(filepath=str(spec["fbx"]), use_selection=True, object_types={"ARMATURE", "MESH"}, **args)
    # Blender writes the full path of the open .blend into the FBX (`ApplicationNativeFile`). Blanks take its place, so that
    # nobody who gets the file sees the folder or the name of the user. As many bytes as before keep every offset.
    fbx, path = Path(spec["fbx"]), bpy.data.filepath.encode("utf-8")
    fbx.write_bytes(fbx.read_bytes().replace(path, b" " * len(path)))
    return {"mode": "bake", "fbx": str(fbx), "bytes": fbx.stat().st_size, "people": len(people), "frames": spec["frames"],
            "fcurves": curves, "rest_err_m": rest_err, "fk_check_err_m": fk_err, "seconds": time.perf_counter() - t0}


def verify(spec, arrays):
    from io_scene_fbx import parse_fbx
    from io_scene_fbx.fbx_utils import FBX_KTIME_V7, FBX_KTIME_V8

    t0 = time.perf_counter()
    errors = []
    frames, bones = spec["frames"], spec["bones"]
    fps = spec["fps"]["num"] / spec["fps"]["den"]
    fbx = Path(spec["fbx"])
    expect = arrays["heads"].astype(np.float64)
    count = expect.shape[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = scene.render.fps / fps
    elements, version = parse_fbx.parse(str(fbx))
    settings = next(el for el in elements.elems if el.id == b"GlobalSettings")
    header = {el.props[0]: el.props[-1] for el in next(el for el in settings.elems if el.id == b"Properties70").elems}
    objects = next(el for el in elements.elems if el.id == b"Objects")
    timelines = [key.props[0] for el in objects.elems if el.id == b"AnimationCurve" for key in el.elems if key.id == b"KeyTime"]
    ticks = FBX_KTIME_V7 if version < 8000 else FBX_KTIME_V8
    if abs(header[b"CustomFrameRate"] - fps) >= 1e-4:
        errors.append(f"frame rate {header[b'CustomFrameRate']} != {fps}")
    if header[b"UnitScaleFactor"] != 100.0 or header[b"UpAxis"] != 1:
        errors.append("units or up axis differ from the single person files")
    if not timelines or len(max(timelines, key=len)) != frames:
        errors.append(f"key count differs from {frames}")
    else:
        line = max(timelines, key=len)
        if frames > 1 and float(np.max(np.abs(np.diff(np.asarray(line, dtype=np.float64)) / ticks - 1.0 / fps))) > 5e-8:
            errors.append("key spacing differs from 1/fps")
    bpy.ops.import_scene.fbx(filepath=str(fbx), use_anim=True)
    rigs = sorted((o for o in scene.objects if o.type == "ARMATURE"), key=lambda o: o.name)
    info = {"mode": "verify", "fbx": str(fbx), "bytes": fbx.stat().st_size, "people": len(rigs), "frames": frames}
    if len(rigs) != count:
        errors.append(f"expected {count} armatures, found {len(rigs)}")
        return {**info, "ok": False, "errors": errors, "seconds": time.perf_counter() - t0}
    worst, worst_bone, length_dev, scale_var = 0.0, "", 0.0, 0.0
    parent = spec["parent"]
    child = [j for j in range(len(bones)) if parent[j] >= 0]
    for p, rig in enumerate(rigs):
        if set(rig.pose.bones.keys()) != set(bones):
            errors.append(f"person {p + 1}: bone names differ from the contract")
            continue
        if rig.animation_data is None or rig.animation_data.action is None:
            errors.append(f"person {p + 1}: no animation")
            continue
        start, end = map(float, rig.animation_data.action.frame_range)
        step = (end - start) / (frames - 1) if frames > 1 else 1.0
        got = np.zeros((frames, len(bones), 3))
        scale = np.ones((frames, len(bones), 3))
        for i in range(frames):
            frame = start + i * step
            scene.frame_set(int(np.floor(frame + 1e-9)), subframe=float(frame - np.floor(frame + 1e-9)))
            for j, name in enumerate(bones):
                pb = rig.pose.bones[name]
                got[i, j] = list(rig.matrix_world @ pb.head)
                scale[i, j] = list(pb.scale)
        err = np.linalg.norm(got - expect[p], axis=2)
        if float(err.max()) > worst:
            worst = float(err.max())
            worst_bone = bones[int(np.unravel_index(np.argmax(err), err.shape)[1])]
        lens = np.stack([np.linalg.norm(got[:, j] - got[:, parent[j]], axis=1) for j in child], axis=1)
        length_dev = max(length_dev, float((lens.max(axis=0) - lens.min(axis=0)).max()))
        scale_var = max(scale_var, float(np.ptp(scale, axis=0).max()))
    if worst > spec["tol_m"]:
        errors.append(f"bone head round trip error {worst * 1000:.3f} mm > {spec['tol_m'] * 1000:.3f} mm ({worst_bone})")
    if length_dev > 1e-3:
        errors.append(f"bone lengths change over time by {length_dev * 1000:.3f} mm")
    if scale_var > 1e-4:
        errors.append(f"scale changes over time by {scale_var:.2e}")
    info.update(max_head_err_m=worst, max_head_err_bone=worst_bone, bone_len_dev_m=length_dev, scale_var=scale_var,
                key_count=len(max(timelines, key=len)) if timelines else 0)
    return {**info, "ok": not errors, "errors": errors, "seconds": time.perf_counter() - t0}


def surface(name, rgb):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*rgb, 1.0)
    return material


def floor_grid(fl, floor_rgb, line_rgb):
    """A large floor with a 1 m grid (every 5th line a little thicker), laid as thin plates."""
    bpy.ops.mesh.primitive_plane_add(size=400)
    floor = bpy.context.object
    floor.name = "Floor"
    floor.data.materials.append(surface("Ground", floor_rgb))
    material = surface("Grid", line_rgb)
    verts, faces = [], []
    x0, x1, y0, y1, step = -fl["half_x"], fl["half_x"], fl["y0"], fl["y1"], fl["step"]
    for xi in range(int(np.floor(x0 / step)), int(np.ceil(x1 / step)) + 1):
        c, w = xi * step, (0.022 if xi % 5 == 0 else 0.012)
        faces.append(tuple(range(len(verts), len(verts) + 4)))
        verts.extend((x, y, 0.002) for x, y in ((c - w, y0), (c + w, y0), (c + w, y1), (c - w, y1)))
    for yi in range(int(np.floor(y0 / step)), int(np.ceil(y1 / step)) + 1):
        c, w = yi * step, (0.022 if yi % 5 == 0 else 0.012)
        faces.append(tuple(range(len(verts), len(verts) + 4)))
        verts.extend((x, y, 0.002) for x, y in ((x0, c - w), (x1, c - w), (x1, c + w), (x0, c + w)))
    mesh = bpy.data.meshes.new("Grid")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Grid", mesh))


def render_setup(style):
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
    if style.get("studio_light"):
        shading.studio_light = style["studio_light"]
    shading.color_type = "MATERIAL"
    shading.background_type = "WORLD"
    shading.show_shadows = True
    shading.shadow_intensity = style.get("shadow", 0.35)
    shading.show_cavity = False
    shading.show_specular_highlight = False
    shading.show_object_outline = bool(style.get("outline", True))
    shading.object_outline_color = (0.05, 0.05, 0.07)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Neutral")
    scene.world.color = tuple(style["world"])


def hide_sword(rig):
    for mesh in skinned(rig):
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


def render(spec, arrays):
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=spec["blend"], load_ui=False)
    scene = bpy.context.scene
    rig = find_rig()
    f = spec["fps"]["num"] / spec["fps"]["den"]
    scene.render.fps = int(round(f))
    scene.render.fps_base = scene.render.fps / f
    hide_sword(rig)
    style = spec["style"]
    render_setup(style)
    floor_grid(spec["floor"], style["floor"], style["grid"])
    people = make_people(rig, spec["people"])
    cs = spec["camera"]
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam)
    cam.data.clip_start, cam.data.clip_end = 0.05, 400
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = cs["sensor_width"]
    cam.data.lens = cs["lens"]
    cam.data.shift_x, cam.data.shift_y = cs["shift_x"], cs["shift_y"]
    cam.matrix_world = Matrix(cs["matrix"])
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = spec["size"]
    q_local, hips_loc = arrays["q_local"].astype(np.float64), arrays["hips_loc"].astype(np.float64)
    driven = [i for i, d in enumerate(spec["driven"]) if d]
    pbs = []
    for r, _ in people:
        row = [r.pose.bones[name] for name in spec["bones"]]
        for pb in row:
            pb.rotation_mode = "QUATERNION"
        pbs.append(row)
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = time.perf_counter() - t0
    drawn = 0
    for i in spec["frame_list"]:
        for p in range(len(people)):
            pbs[p][0].location = hips_loc[p, i]
            for b in driven:
                pbs[p][b].rotation_quaternion = q_local[p, i, b]
        bpy.context.view_layer.update()
        scene.render.filepath = str(out_dir / f"{i:05d}.png")
        bpy.ops.render.render(write_still=True)
        drawn += 1
    return {"mode": "render", "frames": drawn, "people": len(people), "setup_seconds": setup,
            "seconds": time.perf_counter() - t0}


def main():
    spec_path, result_path = parse_args()
    out = {"ok": False, "blender": bpy.app.version_string, "error": None}
    try:
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        if spec.get("schema") != "stagein/1":
            raise ValueError(f"unknown input schema: {spec.get('schema')}")
        with np.load(spec["npz"], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        item = {"bake": bake, "verify": verify, "render": render}[spec["mode"]](spec, arrays)
        out.update(item=item, ok=item.get("ok", True))
    except BaseException as e:  # noqa: BLE001 - leave the reason in the result file and raise again
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        write_result(result_path, out)
        raise
    write_result(result_path, out)
    print("STAGE_OK" if out["ok"] else "STAGE_FAIL", json.dumps(out["item"].get("errors", [])), flush=True)
    if not out["ok"]:
        sys.exit(1)


main()

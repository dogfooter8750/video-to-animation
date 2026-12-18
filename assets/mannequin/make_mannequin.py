# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""절차 생성 마네킹. Blender -b --factory-startup --python make_mannequin.py -- --out <directory>

규격:
  키 1.70 m, T 자세, Blender Z 위, 정면 -Y(캐릭터 왼쪽 = +X), Mixamo 식 이름, 손가락 없음.
  어깨 너비(두 어깨 관절 사이) 0.38, 위팔 0.28, 아래팔 0.26, 넓적다리 0.43, 정강이 0.42,
  Hips 높이 0.95 m. 칼 1.0 m(날 0.75 + 손잡이 0.25)는 RightHand 의 자식 뼈 'Sword'.

쉼 자세 로컬 축(뼈의 Y 는 늘 머리 -> 꼬리):
  가운데 · 다리 · 발 뼈: 로컬 X = 월드 +X(캐릭터 왼쪽).
  왼팔 사슬: 로컬 X = 월드 -Z(아래), 로컬 Z = 월드 -Y(앞).
  오른팔 사슬: 로컬 X = 월드 +Z(위),  로컬 Z = 월드 -Y(앞).
  -> Blender 좌우 대칭 관례(X 회전은 좌우 같은 부호가 같은 동작, Y · Z 회전은 부호가 반대).
"""
import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

# ---------------------------------------------------------------------------
# 뼈 정의 (Blender 월드 좌표, m)
# ---------------------------------------------------------------------------
CENTER = [
    ("Hips", None, (0, 0, 0.95), (0, 0, 1.05)),
    ("Spine", "Hips", (0, 0, 1.05), (0, 0, 1.17)),
    ("Spine1", "Spine", (0, 0, 1.17), (0, 0, 1.29)),
    ("Spine2", "Spine1", (0, 0, 1.29), (0, 0, 1.44)),
    ("Neck", "Spine2", (0, 0, 1.44), (0, 0, 1.54)),
    ("Head", "Neck", (0, 0, 1.54), (0, 0, 1.70)),
    ("HeadTop_End", "Head", (0, 0, 1.70), (0, 0, 1.75)),
]
LEFT_ARM = [
    ("LeftShoulder", "Spine2", (0.04, 0, 1.41), (0.19, 0, 1.41)),
    ("LeftArm", "LeftShoulder", (0.19, 0, 1.41), (0.47, 0, 1.41)),
    ("LeftForeArm", "LeftArm", (0.47, 0, 1.41), (0.73, 0, 1.41)),
    ("LeftHand", "LeftForeArm", (0.73, 0, 1.41), (0.83, 0, 1.41)),
]
LEFT_LEG = [
    ("LeftUpLeg", "Hips", (0.09, 0, 0.93), (0.09, 0, 0.50)),
    ("LeftLeg", "LeftUpLeg", (0.09, 0, 0.50), (0.09, 0, 0.08)),
    ("LeftFoot", "LeftLeg", (0.09, 0, 0.08), (0.09, -0.13, 0.025)),
    ("LeftToeBase", "LeftFoot", (0.09, -0.13, 0.025), (0.09, -0.19, 0.025)),
    ("LeftToe_End", "LeftToeBase", (0.09, -0.19, 0.025), (0.09, -0.21, 0.025)),
]
# 칼 쥐는 점: 오른손 손목에서 손 방향으로 0.075 m, 주먹 속(손바닥 아래 0.01 m)
GRIP = (-0.805, 0.0, 1.40)
SWORD_TIP = (-0.805, -0.805, 1.40)  # 엄지 쪽(쉼 자세에서 앞 -Y)으로 칼끝


def mirror_name(n):
    return n.replace("Left", "Right")


def mirror_pt(p):
    return (-p[0], p[1], p[2])


def bone_table():
    rows = []
    for n, p, h, t in CENTER:
        rows.append((n, p, h, t, "C"))
    for side in ("L", "R"):
        for n, p, h, t in LEFT_ARM:
            if side == "R":
                n, p, h, t = mirror_name(n), mirror_name(p), mirror_pt(h), mirror_pt(t)
            rows.append((n, p, h, t, "AL" if side == "L" else "AR"))
        for n, p, h, t in LEFT_LEG:
            if side == "R":
                n, p, h, t = mirror_name(n), mirror_name(p), mirror_pt(h), mirror_pt(t)
            rows.append((n, p, h, t, "C"))
    rows.append(("Sword", "RightHand", GRIP, SWORD_TIP, "S"))
    return rows


def desired_local_x(mode, direction):
    """쉼 자세에서 원하는 로컬 X 축(월드)."""
    if mode == "C":
        return Vector((1, 0, 0))
    if mode == "AL":
        return Vector((0, 0, -1))
    if mode == "AR":
        return Vector((0, 0, 1))
    if mode == "S":
        return Vector((0, 0, 1))  # 칼 납작면의 법선 = 위(쉼 자세), 날은 월드 -X(바깥) 쪽
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 장면 정리
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.unit_settings.system = 'METRIC'
    scn.unit_settings.scale_length = 1.0
    return scn


def make_armature(scn):
    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    scn.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    ebs = arm_data.edit_bones
    rows = bone_table()
    for n, p, h, t, mode in rows:
        eb = ebs.new(n)
        eb.head = Vector(h)
        eb.tail = Vector(t)
        d = (Vector(t) - Vector(h)).normalized()
        x = desired_local_x(mode, d)
        z = x.cross(d).normalized()  # Blender: Z = X x Y
        eb.align_roll(z)
    for n, p, h, t, mode in rows:
        if p:
            eb = ebs[n]
            eb.parent = ebs[p]
            # 머리가 부모 꼬리와 같으면 이음
            if (Vector(h) - ebs[p].tail).length < 1e-6:
                eb.use_connect = True
    bpy.ops.object.mode_set(mode='OBJECT')
    arm_data.display_type = 'STICK'
    return arm_obj


# ---------------------------------------------------------------------------
# 메시 조각
# ---------------------------------------------------------------------------
MATS = {
    # 이름: (r, g, b)
    "center": (0.78, 0.78, 0.76),
    "pelvis": (0.50, 0.50, 0.52),
    "chest": (0.86, 0.86, 0.84),
    "skin": (0.92, 0.80, 0.68),
    "hair": (0.10, 0.08, 0.08),
    "nose": (0.90, 0.12, 0.12),
    "buckle": (1.00, 1.00, 1.00),
    "backstripe": (0.15, 0.15, 0.18),
    "L1": (0.18, 0.38, 0.95),   # 왼쪽 위(위팔 · 넓적다리)
    "L2": (0.30, 0.62, 1.00),   # 왼쪽 아래(아래팔 · 정강이)
    "L3": (0.10, 0.20, 0.60),   # 왼쪽 끝(손 · 발)
    "R1": (0.95, 0.45, 0.08),
    "R2": (1.00, 0.66, 0.15),
    "R3": (0.62, 0.26, 0.04),
    "blade": (0.86, 0.89, 0.93),
    "bladeback": (0.30, 0.33, 0.38),
    "guard": (0.85, 0.68, 0.18),
    "handle": (0.16, 0.12, 0.10),
}
MAT_ORDER = list(MATS.keys())


def make_material(name, rgb):
    m = bpy.data.materials.new("M_" + name)
    m.diffuse_color = (rgb[0], rgb[1], rgb[2], 1.0)
    try:
        if m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == 'BSDF_PRINCIPLED':
                    nd.inputs['Base Color'].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                    nd.inputs['Roughness'].default_value = 0.6
    except Exception:
        pass
    return m


def look_matrix(p0, p1):
    """로컬 Z 를 p0->p1 로 돌리고 가운데에 놓는 행렬, 길이 반환."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    M = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4()
    return M, L


class Builder:
    def __init__(self, bone_names):
        self.bm = bmesh.new()
        self.dl = self.bm.verts.layers.deform.verify()
        self.gidx = {n: i for i, n in enumerate(bone_names)}

    def _finish(self, verts, bone, mat, smooth):
        vs = set(verts)
        faces = {f for v in vs for f in v.link_faces}
        for f in faces:
            f.material_index = MAT_ORDER.index(mat)
            f.smooth = smooth
        gi = self.gidx[bone]
        for v in vs:
            v[self.dl][gi] = 1.0

    def box(self, bone, mat, center, size, rot=None):
        S = Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        R = (rot.to_4x4() if rot is not None else Matrix.Identity(4))
        M = Matrix.Translation(Vector(center)) @ R @ S
        r = bmesh.ops.create_cube(self.bm, size=1.0, matrix=M)
        self._finish(r['verts'], bone, mat, False)

    def sphere(self, bone, mat, center, radii, segs=24, rings=12):
        if isinstance(radii, (int, float)):
            radii = (radii, radii, radii)
        M = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0))
        r = bmesh.ops.create_uvsphere(self.bm, u_segments=segs, v_segments=rings, radius=1.0, matrix=M)
        self._finish(r['verts'], bone, mat, True)

    def cyl(self, bone, mat, p0, p1, r0, r1, segs=20):
        M, L = look_matrix(p0, p1)
        # create_cone: radius1 은 -Z 끝(p0), radius2 는 +Z 끝(p1)
        r = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=segs,
                                  radius1=r0, radius2=r1, depth=L, matrix=M)
        self._finish(r['verts'], bone, mat, True)

    def to_mesh(self, name):
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        return me


def add_limb_pieces(b, side):
    s = 1 if side == "L" else -1
    P = lambda p: (p[0] * s, p[1], p[2])
    L = "Left" if side == "L" else "Right"
    m1, m2, m3 = (side + "1", side + "2", side + "3")
    # 빗장(어깨)
    b.cyl(L + "Shoulder", m1, P((0.04, 0, 1.41)), P((0.17, 0, 1.41)), 0.035, 0.04)
    # 위팔
    b.sphere(L + "Arm", m1, P((0.19, 0, 1.41)), 0.052)
    b.cyl(L + "Arm", m1, P((0.19, 0, 1.41)), P((0.47, 0, 1.41)), 0.048, 0.040)
    # 아래팔
    b.sphere(L + "ForeArm", m2, P((0.47, 0, 1.41)), 0.041)
    b.cyl(L + "ForeArm", m2, P((0.47, 0, 1.41)), P((0.73, 0, 1.41)), 0.040, 0.031)
    # 손(주먹, 손바닥이 아래 -Z, 엄지가 앞 -Y)
    b.box(L + "Hand", m3, P((0.785, 0, 1.40)), (0.11, 0.09, 0.055))
    b.box(L + "Hand", m3, P((0.765, -0.052, 1.405)), (0.05, 0.03, 0.03))  # 엄지 자리 돌기(앞)
    # 넓적다리
    b.sphere(L + "UpLeg", m1, P((0.09, 0, 0.93)), 0.075)
    b.cyl(L + "UpLeg", m1, P((0.09, 0, 0.93)), P((0.09, 0, 0.50)), 0.075, 0.055)
    # 정강이
    b.sphere(L + "Leg", m2, P((0.09, 0, 0.50)), 0.056)
    b.cyl(L + "Leg", m2, P((0.09, 0, 0.50)), P((0.09, 0, 0.08)), 0.055, 0.040)
    b.sphere(L + "Leg", m2, P((0.09, 0, 0.08)), 0.042)
    # 발(뒤꿈치 ~ 발볼), 발가락
    b.box(L + "Foot", m3, P((0.09, -0.04, 0.045)), (0.095, 0.18, 0.09))
    b.box(L + "ToeBase", m3, P((0.09, -0.17, 0.02)), (0.095, 0.08, 0.04))


def add_body_pieces(b):
    # 골반 · 배 · 가슴
    b.box("Hips", "pelvis", (0, 0, 0.955), (0.31, 0.20, 0.17))
    b.box("Hips", "buckle", (0, -0.105, 0.985), (0.07, 0.02, 0.045))  # 앞 표시(허리띠 고리)
    b.box("Spine", "center", (0, 0, 1.11), (0.27, 0.18, 0.12))
    b.box("Spine1", "center", (0, 0, 1.23), (0.29, 0.19, 0.12))
    b.box("Spine2", "chest", (0, 0, 1.36), (0.34, 0.21, 0.17))
    b.box("Spine2", "backstripe", (0, 0.108, 1.33), (0.05, 0.012, 0.20))  # 등 줄(뒤 표시)
    b.box("Spine1", "backstripe", (0, 0.098, 1.23), (0.05, 0.012, 0.12))
    # 목 · 머리
    b.cyl("Neck", "skin", (0, 0, 1.42), (0, 0, 1.56), 0.05, 0.045)
    b.sphere("Head", "skin", (0, -0.005, 1.595), (0.075, 0.095, 0.105), segs=32, rings=16)
    b.sphere("Head", "hair", (0, 0.014, 1.607), (0.081, 0.097, 0.108), segs=32, rings=16)
    b.cyl("Head", "nose", (0, -0.095, 1.585), (0, -0.135, 1.585), 0.022, 0.006, segs=12)


def add_sword_pieces(b):
    g = Vector(GRIP)
    # 손잡이: 쥔 점 뒤로 0.195, 앞으로 0.055 (합 0.25)
    b.box("Sword", "handle", g + Vector((0, 0.07, 0)), (0.026, 0.25, 0.032))
    # 코등이
    b.box("Sword", "guard", g + Vector((0, -0.055, 0)), (0.075, 0.012, 0.065))
    # 날 0.75 (-0.055 ~ -0.805), 날(엣지)은 월드 -X(손 방향 바깥), 등은 +X
    b.box("Sword", "blade", g + Vector((-0.004, -0.43, 0)), (0.034, 0.75, 0.009))
    b.box("Sword", "bladeback", g + Vector((0.0145, -0.43, 0)), (0.006, 0.75, 0.011))


def make_mesh(scn, arm_obj):
    names = [b.name for b in arm_obj.data.bones]
    b = Builder(names)
    add_body_pieces(b)
    add_limb_pieces(b, "L")
    add_limb_pieces(b, "R")
    add_sword_pieces(b)
    me = b.to_mesh("Mannequin")
    for k in MAT_ORDER:
        me.materials.append(make_material(k, MATS[k]))
    ob = bpy.data.objects.new("Mannequin", me)
    scn.collection.objects.link(ob)
    for n in names:
        ob.vertex_groups.new(name=n)
    ob.parent = arm_obj
    mod = ob.modifiers.new("Armature", 'ARMATURE')
    mod.object = arm_obj
    mod.use_vertex_groups = True
    return ob


# ---------------------------------------------------------------------------
# 확인 · 내보내기
# ---------------------------------------------------------------------------
def write_bones_txt(arm_obj, path):
    lines = ["# 공통 마네킹 뼈(쉼 = T 자세, Blender 월드: Z 위, 정면 -Y, 캐릭터 왼쪽 +X)",
             "# name | parent | head | tail | length | local X | local Y | local Z", ""]
    for bn in arm_obj.data.bones:
        m = bn.matrix_local.to_3x3()
        X, Y, Z = m.col[0], m.col[1], m.col[2]
        f = lambda v: "(%.3f, %.3f, %.3f)" % tuple(v)
        lines.append("%s | %s | %s | %s | %.3f | %s | %s | %s" % (
            bn.name, bn.parent.name if bn.parent else "-", f(bn.head_local), f(bn.tail_local),
            bn.length, f(X), f(Y), f(Z)))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def export_fbx(arm_obj, mesh_obj, path):
    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.export_scene.fbx(
        filepath=path, use_selection=True, object_types={'ARMATURE', 'MESH'},
        apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
        axis_forward='-Z', axis_up='Y', add_leaf_bones=False,
        primary_bone_axis='Y', secondary_bone_axis='X',
        use_armature_deform_only=False, bake_anim=False, mesh_smooth_type='FACE')


def render_previews(scn):
    scn.render.engine = 'BLENDER_WORKBENCH'
    sh = scn.display.shading
    sh.light = 'STUDIO'
    sh.color_type = 'MATERIAL'
    sh.show_shadows = False
    sh.show_cavity = True
    sh.background_type = 'VIEWPORT'
    sh.background_color = (0.93, 0.93, 0.95)
    scn.render.resolution_x = 900
    scn.render.resolution_y = 900
    scn.render.film_transparent = False
    scn.render.image_settings.file_format = 'PNG'
    # 글자 표지(L / R / 앞)
    def label(txt, loc, rgb, rot):
        cu = bpy.data.curves.new("lbl_" + txt, 'FONT')
        cu.body = txt
        cu.size = 0.12
        cu.align_x = 'CENTER'
        ob = bpy.data.objects.new("lbl_" + txt, cu)
        ob.location = loc
        ob.rotation_euler = rot
        cu.materials.append(make_material("lbl_" + txt, rgb))
        scn.collection.objects.link(ob)
        return ob
    front_rot = (math.radians(90), 0, 0)
    label("L (+X)", (0.62, 0.0, 1.58), MATS["L1"], front_rot)
    label("R (-X)", (-0.62, 0.0, 1.58), MATS["R1"], front_rot)
    cam_data = bpy.data.cameras.new("PrevCam")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 2.4
    cam = bpy.data.objects.new("PrevCam", cam_data)
    scn.collection.objects.link(cam)
    scn.camera = cam
    # 앞(-Y 에서 +Y 를 봄)
    cam.location = (0, -6, 0.95)
    cam.rotation_euler = (math.radians(90), 0, 0)
    scn.render.filepath = os.path.join(HERE, "preview-front.png")
    bpy.ops.render.render(write_still=True)
    # 옆(+X 에서 -X 를 봄: 캐릭터 왼쪽 옆, 코는 화면 왼쪽)
    for o in list(scn.collection.objects):
        if o.name.startswith("lbl_"):
            o.hide_render = True
    label("FRONT (-Y)", (0.0, -0.75, 1.80), MATS["nose"], (math.radians(90), 0, math.radians(90)))
    cam.location = (6, 0, 0.95)
    cam.rotation_euler = (math.radians(90), 0, math.radians(90))
    scn.render.filepath = os.path.join(HERE, "preview-side.png")
    bpy.ops.render.render(write_still=True)


def main():
    global HERE
    if "--out" in ARGV:
        HERE = os.path.abspath(ARGV[ARGV.index("--out")+1])
    os.makedirs(HERE, exist_ok=True)
    os.chdir(HERE)
    scn = reset_scene()
    arm = make_armature(scn)
    mesh = make_mesh(scn, arm)
    write_bones_txt(arm, os.path.join(HERE, "bones.txt"))
    bpy.data.libraries.write(os.path.join(HERE, "mannequin.blend"), {scn}, fake_user=True, compress=False)
    export_fbx(arm, mesh, "mannequin.fbx")
    print("MANNEQUIN bones=%d verts=%d" % (len(arm.data.bones), len(mesh.data.vertices)))
    if "--preview" in ARGV:
        render_previews(scn)
        print("MANNEQUIN previews written")


if __name__ == "__main__":
    main()

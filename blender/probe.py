# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Run under Blender -b. Exercise the FBX importer and a tiny render in memory, with the renderer of the previews."""
import sys
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-1], use_anim=False)
scene = bpy.context.scene
rig, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
if len(rig.data.bones) != 41 or "Hips" not in rig.data.bones or bpy.app.version < (5, 1):
    raise RuntimeError("Check Blender 5.1 or later and mannequin")
bpy.ops.object.camera_add(location=(0, -4, 1), rotation=(1.5707963267948966, 0, 0))
scene.camera = bpy.context.object
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = scene.render.resolution_y = 48
scene.render.resolution_percentage = 100
if "FINISHED" not in bpy.ops.render.render(write_still=False):
    raise RuntimeError("EEVEE render")
print("VTA_BLENDER_OK")

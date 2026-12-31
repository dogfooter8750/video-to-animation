# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""Make a three-second, 30 fps test input from the bundled mannequin, in background mode."""
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    import bpy
    from mathutils import Quaternion, Vector

    if not bpy.app.background:
        raise RuntimeError("Run Blender in background mode")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    import studio
    from render_preview import hide_sword

    output = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(HERE.parent / "assets/mannequin/mannequin.blend"), load_ui=False)
    scene = bpy.context.scene
    rig = next(o for o in scene.objects if o.type == "ARMATURE" and "Hips" in o.data.bones)
    hide_sword(rig)
    suns = studio.setup()
    scene.render.resolution_x, scene.render.resolution_y = 384, 512
    scene.render.fps = 30
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -.015))
    bpy.context.object.data.materials.append(studio.surface("Stage", (.36, .43, .51)))
    studio.spare(suns, bpy.context.object)
    camera = bpy.data.objects.new("Front", bpy.data.cameras.new("Front"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.30
    camera.location = (.24, -5.0, 1.32)
    camera.rotation_euler = (Vector((0, 0, .94)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    studio.aim(suns, camera)

    def rotate(name, axis, angle):
        bone = rig.pose.bones[name]
        local = bone.bone.matrix_local.to_3x3().transposed() @ Vector(axis)
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = Quaternion(local.normalized(), math.radians(angle))

    for i in range(90):
        phase = i * math.tau / 90
        raise_arm = .5 - .5 * math.cos(phase)
        rotate("Spine1", (0, 1, 0), 4 * math.sin(phase))
        rotate("Head", (0, 0, 1), 13 * math.sin(phase))
        rotate("RightArm", (0, 1, 0), -65 + 8 * math.sin(phase))
        rotate("RightForeArm", (0, 0, 1), 15)
        rotate("LeftArm", (0, 1, 0), 62 - 68 * raise_arm)
        rotate("LeftForeArm", (0, 1, 0), -8 - 68 * raise_arm)
        rotate("LeftHand", (0, 1, 0), 19 * math.sin(phase * 5) * raise_arm)
        scene.render.filepath = str(output / f"{i:05d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""What the scripts in this folder share: the lights and the floor of the previews, and the clean-up of an exported FBX."""
import os
from pathlib import Path

import numpy as np

import bpy
from mathutils import Vector

SAMPLES = 24
#: The wall behind the person, the floor and the lines on it (linear RGB).
WALL, FLOOR, GRID = (0.030, 0.040, 0.055), (0.030, 0.037, 0.048), (0.105, 0.128, 0.155)
#: Seen from the camera: degrees to the right, degrees up, strength, colour, shadow, width in degrees, how much stronger its
#: reflections are. The first one shapes the face from the right, wide and soft. A warm one comes from below, as from a
#: reflector. A small one is there for its reflections only: the glint in the eyes and on the lips. And one from behind
#: draws the edge of dark hair. That one is the last, and it spares the floor (`spare`): there is one shadow on it,
#: and it shows where the feet touch.
SUNS = ((16, 33, 1.80, (1.0, 0.982, 0.955), True, 46, 1.30), (-24, -15, 0.88, (1.0, 0.905, 0.878), False, 90, 0.4),
        (24, 22, 0.02, (1.0, 1.0, 1.0), False, 10, 50.0), (166, 52, 1.7, (0.86, 0.93, 1.0), True, 40, 0.25))
#: What the skin, the eyes and the hair mirror: the soft boxes of a studio. Degrees to the right and up, half the width and
#: half the height in degrees, strength, colour, how soft the edge is in degrees. Without them skin looks like chalk.
BOXES = ((52, 34, 26, 24, 2.4, (1.0, 0.975, 0.94), 18), (-8, 14, 8, 34, 0.5, (1.0, 0.94, 0.88), 16),
         (-94, 14, 9, 44, 1.1, (1.0, 0.955, 0.925), 14), (152, 40, 12, 26, 2.2, (0.95, 0.97, 1.0), 14),
         (0, 84, 30, 12, 1.3, (1.0, 1.0, 1.0), 8))
DOME = (0.042, 0.033, 0.032), (0.052, 0.047, 0.051)                 # the dark around them, below and above


def around(hand=1, width=1024):
    """The studio in all directions as one picture (equirectangular, linear), for a camera that looks along +Y.
    With `hand` -1 it is the other way around: what is on the right comes from the left."""
    high = width // 2
    up, right = np.meshgrid((np.arange(high) + 0.5) / high * np.pi - np.pi / 2,
                            (0.75 - (np.arange(width) + 0.5) / width) * 2 * np.pi, indexing="ij")      # Blender's order of the columns
    way = np.stack([np.cos(up) * np.sin(right), np.cos(up) * np.cos(right), np.sin(up)], -1)
    share = (way[..., 2:] + 1) / 2
    seen = np.array(DOME[0]) * (1 - share) + np.array(DOME[1]) * share
    for yaw, pitch, half, tall, strength, rgb, soft in BOXES:
        a, b = np.radians((hand * yaw, pitch))
        ahead = np.array([np.cos(b) * np.sin(a), np.cos(b) * np.cos(a), np.sin(b)])
        side = np.array([np.cos(a), -np.sin(a), 0.0])
        over = way @ ahead
        inside = np.where(over > 0, strength, 0.0)
        for axis, reach in ((side, half), (np.cross(ahead, side), tall)):
            edge = np.clip((reach + soft / 2 - np.degrees(np.arctan2(np.abs(way @ axis), over))) / soft, 0, 1)
            inside = inside * edge * edge * (3 - 2 * edge)
        seen = seen + inside[..., None] * np.array(rgb)
    image = bpy.data.images.new("Around", width, high, alpha=False, float_buffer=True)
    image.colorspace_settings.name = "Linear Rec.709"
    image.pixels.foreach_set(np.concatenate([seen, np.ones((high, width, 1))], -1).astype(np.float32).ravel())
    image.update()
    return image


def surface(name, rgb):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*rgb, 1.0)
    shader.inputs["Roughness"].default_value, shader.inputs["Specular IOR Level"].default_value = 1.0, 0.0
    return material


def round_off(part):
    """Divide the mesh of a part once, at rest. Left as a modifier it is computed again for every picture, which made each
    of them take ten times as long."""
    others = list(part.modifiers)
    shown = [m.show_viewport for m in others]
    for m in others:
        m.show_viewport = False
    part.modifiers.new("Round", "SUBSURF").levels = 1
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(part.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)
    part.modifiers.remove(part.modifiers["Round"])
    part.data = mesh
    for m, on in zip(others, shown):
        m.show_viewport = on


def setup(hand=1):
    """The renderer, the world, the lights and how the hair takes them. Call it after the .blend is open. Returns the lights
    for `aim`. With `hand` -1 the light on the face comes from the left."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples, scene.eevee.shadow_ray_count = SAMPLES, 4
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    # This one keeps the colours as they are in the pictures of the model. AgX takes the red out of the skin.
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.view_settings.look, scene.view_settings.exposure = "None", -0.05
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    pick, ray = tree.nodes.new("ShaderNodeMix"), tree.nodes.new("ShaderNodeLightPath")
    pick.data_type, pick.name = "RGBA", "Backdrop"
    where, turn, boxes = (tree.nodes.new("ShaderNode" + kind) for kind in ("TexCoord", "Mapping", "TexEnvironment"))
    turn.name, boxes.image = "Turn", around(hand)
    tree.links.new(where.outputs["Generated"], turn.inputs["Vector"])
    tree.links.new(turn.outputs["Vector"], boxes.inputs["Vector"])
    tree.links.new(boxes.outputs["Color"], pick.inputs["A"])
    pick.inputs["B"].default_value = (*WALL, 1.0)
    tree.links.new(ray.outputs["Is Camera Ray"], pick.inputs["Factor"])
    tree.links.new(pick.outputs["Result"], tree.nodes["Background"].inputs["Color"])
    # The boxes stay in the reflections. A larger picture of them looks the same, and takes 0.3 seconds more for every frame.
    scene.world.sun_threshold, scene.world.probe_resolution = 0.0, "512"
    eevee = scene.eevee
    eevee.use_raytracing, eevee.ray_tracing_method = True, "PROBE"             # needed for the next line: the nostrils and the corners of the eyes get dark
    eevee.use_fast_gi, eevee.fast_gi_method, eevee.fast_gi_distance = True, "AMBIENT_OCCLUSION_ONLY", 0.25
    suns = []
    for yaw, _, strength, rgb, shadow, width, shine in SUNS:
        lamp = bpy.data.lights.new("Sun", "SUN")
        lamp.energy, lamp.color, lamp.use_shadow = strength, rgb, shadow
        lamp.angle, lamp.specular_factor = np.radians(width), shine
        suns.append(bpy.data.objects.new("Sun", lamp))
        suns[-1]["yaw"] = hand * yaw
        scene.collection.objects.link(suns[-1])
    for part in scene.objects:
        if "Strands" in part.name:                        # the shadow of a single strand looks like a scar on the cheek
            part.visible_shadow = False
        elif "Hands" in part.name:                        # the outline of the fingertips
            round_off(part)
    for material in bpy.data.materials:
        if material.name.startswith("W_hair"):          # the backs of its thin sheets glitter and make dark spots
            material.use_backface_culling, material.use_backface_culling_shadow = True, False      # they keep their shadow
    return suns


def spare(suns, *floor):
    """The light from behind does not fall on these objects."""
    others = bpy.data.collections.new("Not from behind")
    for part in floor:
        others.objects.link(part)
    for part in others.collection_objects:
        part.light_linking.link_state = "EXCLUDE"
    suns[-1].light_linking.receiver_collection = others


def aim(suns, camera):
    """The light always comes from the side of the camera: when the camera turns, it turns too."""
    ahead = camera.matrix_world.to_3x3() @ Vector((0, 0, -1))
    turn = np.arctan2(-ahead.x, ahead.y)
    bpy.context.scene.world.node_tree.nodes["Turn"].inputs["Rotation"].default_value = (0, 0, -turn)
    for lamp, (_, pitch, *_) in zip(suns, SUNS):
        lamp.rotation_euler = (np.radians(90 - pitch), 0, np.radians(lamp["yaw"]) + turn)


def hide_folders(fbx):
    """Blender writes the full path of the open .blend (`ApplicationNativeFile`) and the folder of the FBX (in front of the
    names of the pictures inside) into the file. Blanks and `./` take their place, so that nobody who gets the file sees
    the folders or the name of the user. As many bytes as before keep every offset."""
    fbx = Path(fbx)
    blend = bpy.data.filepath.encode("utf-8")
    folder = (os.path.normpath(os.path.abspath(fbx.parent)) + os.sep).encode("utf-8")
    here = b"./" * (len(folder) // 2) + b"/" * (len(folder) % 2)
    fbx.write_bytes(fbx.read_bytes().replace(blend, b" " * len(blend)).replace(folder, here))

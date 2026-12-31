# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
"""The sunlit studio behind the people in the previews.

`tools/make_room.py` works out the light that bounces around in it once and writes it to `assets/room/`: one picture for
each face of the room, and `room.json` with everything else. Here the faces give off that light by themselves. One real sun
shines through the window, past its bars and the leaves in front of it, onto the floor, the wall behind and the people.

In the room x is to the right, y goes to the wall behind the people and z is up, in metres. The origin is a spot on the floor.
`place` finds out where the room goes. It needs numpy only, and so does everything above it: `bpy` is imported further down.
"""
import json
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / "assets" / "room"
#: The left and the right wall are at -+ half of `width`. The floor turns into the wall at `back` in a curve of this radius.
SIZE = {"width": 8.0, "front": -5.0, "back": 2.4, "height": 4.6, "curve": 1.0}
AWAY = {"back": 1.65, "side": 1.55, "front": 1.55}                  # how far people stay from the walls, at any size
USUAL = 2.5                                                         # a larger room than this is worth a word
UPRIGHT, AGREE = 0.05, 0.2      # looks: how level they have to be on average, and how much of that has to point one way
CURVE_STEPS = 24
JOINT, JOINT_WIDTH, JOINT_DARK = 1.0, 0.012, 0.10                   # the lines on the floor: metres apart, metres wide, how dark
NEAR, SHADED = 0.4, 1.15                                            # the floor is dark this close to a foot (metres), and how much
#: `studio.around` lights the floor too, and no setting keeps it away. So this much is taken off the baked light: everywhere,
#: per share of the face that points to the right of the camera, and per share that points up. EEVEE spreads that light so
#: evenly that these three numbers give it to within 0.02. Measured with a white plane
#: and the light on the face from the left.
SPARED = (0.42, -0.11, 0.34)
#: That is more than the baked light. So the floor is this much darker than its colour, and the sun on it that much stronger.
DIM = 4.0


def heading(looks):
    """The turn (radians around z) that puts the wall behind where the camera looks on average. A camera that looks almost
    straight up or down has no say in it, and one that goes all the way around has the wall where it looked first."""
    looks = np.asarray(looks, dtype=np.float64).reshape(-1, 3)
    looks = looks[np.isfinite(looks).all(axis=1)]
    long = np.linalg.norm(looks, axis=1)
    flat = looks[long > 1e-9, :2] / long[long > 1e-9, None]
    level = np.linalg.norm(flat, axis=1)
    if not len(flat) or level.mean() < UPRIGHT:
        return 0.0
    x, y = flat.mean(axis=0)
    if np.hypot(x, y) < AGREE * level.mean():
        x, y = flat[np.argmax(level >= min(0.5, level.max()))]
    return float(np.arctan2(-x, y)) + 0.0                             # no -0


def place(points, looks, size=SIZE):
    """Where the room goes: (turn, scale, shift). A point `p` of the room is at `shift + turned(scale * p)`.

    `points` [N,2] are the places on the floor where people were during the clip, `looks` [M,3] the directions in which the
    original camera looked. The room is never smaller than it was made. It grows with the people as far as it takes."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        points = np.zeros((1, 2))
    turn = heading(looks)
    axes = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])       # the x and y of the room, as columns
    low, high = (points @ axes).min(axis=0), (points @ axes).max(axis=0)
    wide, deep = high - low
    depth, bend = size["back"] - size["front"], size["curve"] + 0.1                      # nobody stands on the curve
    scale = max(1.0, (wide + 2 * AWAY["side"]) / size["width"], (deep + AWAY["back"] + AWAY["front"]) / depth,
                (deep + AWAY["front"]) / (depth - bend))
    back = max(AWAY["back"], bend * scale)
    middle = (low + high) / 2
    middle[1] = max(min(middle[1], low[1] - AWAY["front"] - size["front"] * scale), high[1] + back - size["back"] * scale)
    return turn, float(scale), tuple((axes @ middle).tolist())


def load(folder=None):
    """What `room.json` says, or None without one."""
    file = Path(folder or FOLDER) / "room.json"
    if not file.is_file():
        return None
    spec = json.loads(file.read_text(encoding="utf-8"))
    if spec.get("schema") != "room/1":
        raise ValueError(f"unknown room: {spec.get('schema')}")
    return spec


def sheet(face, scale=1.0):
    """The points, normals, picture coordinates and quads of a face. All of them look into the room."""
    corner, right, up = (np.array(face[k], dtype=np.float64) for k in ("corner", "right", "up"))
    curve = face.get("curve", 0.0)
    if not curve:
        rows = [(corner, np.cross(right, up), 0.0), (corner + up, np.cross(right, up), 1.0)]
    else:                                                             # floor, curve and wall in one: `up` is (0, depth, height)
        flat, tall = up[1] - curve, up[2] - curve
        whole = flat + curve * np.pi / 2 + tall
        rows = [(corner, (0, 0, 1), 0.0)]
        for a in np.linspace(0, np.pi / 2, CURVE_STEPS + 1):
            rows.append((corner + (0, flat + curve * np.sin(a), curve * (1 - np.cos(a))), (0, -np.sin(a), np.cos(a)),
                         (flat + curve * a) / whole))
        rows.append((corner + (0, up[1], up[2]), (0, -1, 0), 1.0))
    verts = np.array([p + side * right for p, _, _ in rows for side in (0, 1)]) * scale
    normals = np.array([n for _, n, _ in rows for _ in (0, 1)], dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uv = np.array([(side, v) for _, _, v in rows for side in (0, 1)], dtype=np.float64)
    return verts, normals, uv, [(k, k + 1, k + 3, k + 2) for k in range(0, len(verts) - 2, 2)]


def shade(spec, scale=1.0):
    """What the sun has to pass, as points and polygons: the wall around the window, its bars and the leaves outside."""
    x, window = -spec["size"]["width"] / 2 - 0.05, spec["window"]                       # behind the edge of the floor, or that shines
    (y0, y1), (z0, z1) = window["y"], window["z"]
    far = 4 * spec["size"]["width"]
    boxes = [(-far, y0, -far, far), (y1, far, -far, far), (y0, y1, -far, z0), (y0, y1, z1, far), *window["bars"]]
    shapes = [(x, ((a, c), (b, c), (b, d), (a, d))) for a, b, c, d in boxes]
    shapes += [(x - window["leaves_out"], leaf) for leaf in window["leaves"]]
    verts, polygons = [], []
    for out, shape in shapes:
        polygons.append(tuple(range(len(verts), len(verts) + len(shape))))
        verts.extend((out * scale, y * scale, z * scale) for y, z in shape)
    return verts, polygons


def add_mesh(name, verts, polygons, uv=None, normals=None):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in verts], [], polygons)
    if uv is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
    if normals is not None:
        mesh.normals_split_custom_set_from_vertices([tuple(map(float, n)) for n in normals])
    part = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(part)
    return part


def add_sun(name, way, strength, rgb, width):
    """A sun whose light goes `way`. `width` is its angle in radians."""
    import bpy
    from mathutils import Vector

    lamp = bpy.data.lights.new(name, "SUN")
    lamp.energy, lamp.color, lamp.angle = strength, rgb, width
    sun = bpy.data.objects.new(name, lamp)
    sun.rotation_euler = Vector(way).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(sun)
    return sun


def glow(name, picture, gain, spec=None):
    """A face that gives off its baked light and is seen from its front only. With `spec` it is the floor: the sun shines on
    it as well, there is a line every metre, and it gets dark where a foot is near."""
    import bpy

    material = bpy.data.materials.new(name)
    material.use_backface_culling = True
    tree = material.node_tree
    tree.nodes.clear()
    link = tree.links.new

    def node(kind, *inputs, **settings):
        made = tree.nodes.new("ShaderNode" + kind)
        for key, value in settings.items():
            setattr(made, key, value)
        for socket, value in zip(made.inputs, inputs):
            if isinstance(value, bpy.types.NodeSocket):
                link(value, socket)
            elif value is not None:
                socket.default_value = value
        return made.outputs[0]

    if isinstance(picture, bpy.types.Image):
        light = node("VectorMath", node("TexImage", image=picture, extension="EXTEND"), (gain,) * 3, operation="MULTIPLY")
    else:
        light = node("RGB")
        light.default_value = (*picture, 1.0)
    shine = tree.nodes.new("ShaderNodeEmission")
    end = shine.outputs[0]
    if spec:
        where = tree.nodes.new("ShaderNodeSeparateXYZ")
        link(node("TexCoord").node.outputs["Object"], where.inputs[0])
        lines = [node("Math", node("Math", node("Math", where.outputs[k], 0.5 * JOINT, operation="ADD"), JOINT, operation="FLOORED_MODULO"),
                      0.5 * JOINT, 0.5 * JOINT_WIDTH, operation="COMPARE") for k in (0, 1)]
        level = node("Math", where.outputs[2], 0.001, operation="LESS_THAN")                   # none of them on the wall
        dark = node("Math", node("Math", *lines, operation="MAXIMUM"), level, operation="MULTIPLY")
        plain = node("Math", dark, -JOINT_DARK, 1.0, operation="MULTIPLY_ADD")
        facing = node("NewGeometry").node.outputs["Normal"]
        up, across = tree.nodes.new("ShaderNodeSeparateXYZ"), tree.nodes.new("ShaderNodeSeparateXYZ")
        link(facing, up.inputs[0])
        link(node("VectorTransform", facing, vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA"), across.inputs[0])
        above = node("Math", up.outputs[2], SPARED[2], SPARED[0], operation="MULTIPLY_ADD")
        above = node("Math", across.outputs[0], SPARED[1], above, operation="MULTIPLY_ADD")
        lamp = node("VectorMath", tuple(-c / DIM for c in spec["base"]), operation="SCALE")
        link(above, lamp.node.inputs["Scale"])
        near = node("AmbientOcclusion", None, NEAR).node.outputs["AO"]
        near = node("Math", near, SHADED, operation="POWER")
        light = node("VectorMath", light, operation="SCALE")
        link(near, light.node.inputs["Scale"])
        light = node("VectorMath", light, lamp, operation="ADD")
        light = node("VectorMath", light, operation="SCALE")
        link(plain, light.node.inputs["Scale"])
        base = node("VectorMath", tuple(c / DIM for c in spec["base"]), operation="SCALE")
        link(plain, base.node.inputs["Scale"])
        both = tree.nodes.new("ShaderNodeAddShader")
        link(end, both.inputs[0])
        link(node("BsdfDiffuse", base), both.inputs[1])
        end = both.outputs[0]
    link(light, shine.inputs["Color"])
    link(end, tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return material


def only(lamp, kind, state, parts):
    """`lamp` leaves out these objects, or takes no others. `kind` is "receiver" (it lights them) or "blocker" (their shadow)."""
    import bpy

    group = bpy.data.collections.new(f"{lamp.name} {kind}")
    for part in parts:
        group.objects.link(part)
    for part in group.collection_objects:
        part.light_linking.link_state = state
    setattr(lamp.light_linking, kind + "_collection", group)


def build(spec, points, looks, suns, folder=None):
    """Puts the room up around the people. `suns` are the lights of the people: they spare the room, all of them."""
    import bpy
    from mathutils import Matrix, Vector

    folder = Path(folder or FOLDER)
    turn, scale, shift = place(points, looks, spec["size"])
    stand = Matrix.Translation((*shift, 0.0)) @ Matrix.Rotation(turn, 4, "Z")
    parts = []
    for name, face in spec["faces"].items():
        verts, normals, uv, quads = sheet(face, scale)
        part = add_mesh("Room " + name, verts, quads, uv, normals)
        picture = bpy.data.images.load(str(folder / face["image"]))
        part.data.materials.append(glow("Room " + name, picture, face["gain"], spec if "curve" in face else None))
        parts.append(part)
    size = {k: v * scale for k, v in spec["size"].items()}
    x, far = size["width"] / 2, 150.0
    # The camera may stand outside. There the floor goes on around the room, and the world takes the colour of the wall.
    ring = [(-far, -far), (far, -far), (far, far), (-far, far), (-x, size["front"]), (x, size["front"]), (x, size["back"]), (-x, size["back"])]
    outside = add_mesh("Room outside", [(*p, 0.0) for p in ring], [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)])
    outside.data.materials.append(glow("Room outside", spec["outside"], 1.0))
    parts.append(outside)
    bpy.context.scene.world.node_tree.nodes["Backdrop"].inputs["B"].default_value = (*spec["backdrop"], 1.0)
    for part in parts:
        part.visible_shadow = False
    bars = add_mesh("Room shade", *shade(spec, scale))
    bars.visible_camera = False
    for part in (*parts, bars):
        part.matrix_world = stand
    level = stand.to_3x3()
    shine = spec["sun"]
    sun, floor_sun = (add_sun(name, level @ Vector(shine["way"]), power * shine["strength"], shine["rgb"], shine["width"])
                      for name, power in (("Window", 1.0), ("Window on the floor", DIM)))
    for lamp in (*suns, sun):
        only(lamp, "receiver", "EXCLUDE", (*parts, bars))
    for lamp in suns:
        only(lamp, "blocker", "EXCLUDE", (bars,))
    only(floor_sun, "receiver", "INCLUDE", [p for p in parts if p.name == "Room sweep"])
    if scale > USUAL:
        print(f"ROOM_LARGE the people went so far that the room is {scale:.2f} times its size", flush=True)
    return {"turn_deg": float(np.degrees(turn)), "scale": scale, "shift": list(shift)}


def stood(rig, hips, hips_loc):
    """`[...,2]` places on the floor below the hips, from the values of the `Hips` bone."""
    rest = np.array(rig.matrix_world @ rig.data.bones[hips].matrix_local)
    return (np.asarray(hips_loc, dtype=np.float64) @ rest[:3, :3].T + rest[:3, 3])[..., :2].reshape(-1, 2)


def furnish(plain, points, looks):
    """The renderer, the lights and what is around the people. Without `room.json` that is the dark blue with the floor that
    `plain` lays. Returns the lights for `studio.aim` and what became of the room (None without one)."""
    import bpy
    import studio

    spec = load()
    suns = studio.setup(-1 if spec else 1)            # the window is on the left, and the light on the face comes from there
    if spec:
        return suns, build(spec, points, looks, suns)
    plain()
    studio.spare(suns, bpy.context.scene.objects["Floor"], bpy.context.scene.objects["Grid"])
    return suns, None

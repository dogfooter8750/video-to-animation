# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Work out the light in the sunlit studio of the previews and write it to `assets/room/`.

    blender -b --factory-startup -P tools/make_room.py -- <folder> [--samples 160] [--gpu]

`blender/room.py` has the shape of the room and reads what this writes. Every picture here is computed, none is loaded: the
plaster is noise, and the light is what Cycles finds on each face from the window, three soft boxes and the sun's light once it
has bounced. Where the sun falls directly is left out, because the preview has a real sun for that. The light is smooth, so it
is baked small, without the colour, then enlarged and multiplied with the plaster.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
import room  # noqa: E402

BASE = (0.72, 0.665, 0.60)                                          # the plaster (linear RGB)
SUN = {"way": (1.5, 1.0, -0.62), "strength": 4.3, "rgb": (1.0, 0.85, 0.66), "width": 0.016}
WINDOW = {"y": (-1.95, 0.5), "z": (1.85, 4.35)}
PANES, BAR, LEAVES_OUT = (3, 3), 0.045, 0.45
#: Power in watts and colour of the light from the window, from the ceiling, the front and the right.
SOFT = {"window": (98.0, (0.80, 0.91, 1.0)), "ceiling": (50.0, (0.83, 0.92, 1.0)), "front": (32.0, (0.83, 0.92, 1.0)),
        "right": (32.0, (0.83, 0.92, 1.0))}
PANE, FRAME = (1.30, 1.25, 1.12), (0.30, 0.27, 0.23)                # the window itself, seen from inside
WIDTHS, BAKED = {"sweep": 2048}, 4                                  # pixels across (1000 for the others), how much smaller the light is
QUALITY, BYTES = 93, 2_500_000
NOTE = "\n".join(line[2:] for line in Path(__file__).read_text(encoding="utf-8").splitlines()[:3]) + "\n"        # as in this file


def leaf(y, z, long, turn, thin=0.36):
    """A pointed leaf that hangs from (y, z)."""
    t = np.linspace(0, 1, 9)
    half = thin * long * np.sin(np.pi * t ** 0.8)
    outline = np.concatenate([np.stack([t * long, half], 1), np.stack([t * long, -half], 1)[-2:0:-1]])
    c, s = np.cos(turn), np.sin(turn)
    return outline @ np.array([[c, s], [-s, c]]) + (y, z)


def twigs(rng):
    """Two twigs with leaves in front of the pane that throws its light to the right end of the wall."""
    shapes = []
    for (y0, z0), (y1, z1), bow, count in (((-2.15, 4.7), (-1.30, 2.5), 0.16, 11), ((-2.10, 2.3), (-1.35, 3.35), -0.10, 6)):
        t = np.linspace(0, 1, 12)
        line = np.stack([y0 + (y1 - y0) * t + bow * np.sin(np.pi * t), z0 + (z1 - z0) * t], 1)
        along = np.gradient(line, axis=0)
        across = np.stack([-along[:, 1], along[:, 0]], 1) / np.linalg.norm(along, axis=1, keepdims=True)
        thick = (0.016 * (1 - 0.7 * t))[:, None]
        shapes.append(np.concatenate([line + across * thick, (line - across * thick)[::-1]]))
        for k, at in enumerate(np.linspace(0.12, 1.0, count)):
            y, z = (np.interp(at, t, line[:, i]) for i in (0, 1))
            way = np.arctan2(z1 - z0, y1 - y0) + (1 if k % 2 else -1) * rng.uniform(0.5, 1.15)
            shapes.append(leaf(y, z, rng.uniform(0.20, 0.34), way, rng.uniform(0.17, 0.25)))
    return [[[round(float(a), 3), round(float(b), 3)] for a, b in shape] for shape in shapes]


def describe():
    """`room.json` without what the bake finds out."""
    size, x = room.SIZE, room.SIZE["width"] / 2
    (y0, y1), (z0, z1) = WINDOW["y"], WINDOW["z"]
    bars = [(y - BAR / 2, y + BAR / 2, z0, z1) for y in np.linspace(y0, y1, PANES[0] + 1)[1:-1]]
    bars += [(y0, y1, z - BAR / 2, z + BAR / 2) for z in np.linspace(z0, z1, PANES[1] + 1)[1:-1]]
    front, back, high = size["front"], size["back"], size["height"]
    deep = back - front
    faces = {"sweep": ((-x, front, 0), (2 * x, 0, 0), (0, deep, high)),
             "left": ((-x, front, 0), (0, deep, 0), (0, 0, high)),
             "right": ((x, back, 0), (0, -deep, 0), (0, 0, high)),
             "front": ((x, front, 0), (-2 * x, 0, 0), (0, 0, high)),
             "ceiling": ((-x, back, high), (2 * x, 0, 0), (0, -deep, 0))}
    way = np.array(SUN["way"]) / np.linalg.norm(SUN["way"])
    return {"schema": "room/1", "size": size, "base": BASE, "sun": {**SUN, "way": [round(float(v), 5) for v in way]},
            "window": {**WINDOW, "bars": [[round(float(v), 4) for v in bar] for bar in bars], "leaves_out": LEAVES_OUT,
                       "leaves": twigs(np.random.default_rng(7))},
            "faces": {name: {"image": name + ".jpg", "corner": corner, "right": right, "up": up,
                             **({"curve": size["curve"]} if name == "sweep" else {})} for name, (corner, right, up) in faces.items()}}


def extent(face):
    """How wide and how high the picture of a face is, in metres."""
    up, curve = np.array(face["up"], float), face.get("curve", 0.0)
    high = up[1] + up[2] - 2 * curve + curve * np.pi / 2 if curve else np.linalg.norm(up)
    return float(np.linalg.norm(face["right"])), float(high)


def plaster(high, wide, per_metre, rng):
    """The colour of the wall: soft stains and a fine grain, [high, wide, 3] around 1."""
    fy, fx = np.fft.fftfreq(high)[:, None] * per_metre, np.fft.rfftfreq(wide)[None] * per_metre
    far = np.hypot(fy, fx)

    def noise(low, top, slope):
        """Noise between two sizes of detail (in waves per metre), with a spread of 1."""
        weight = np.where(far > 0, np.maximum(far, 1e-6) ** -slope, 0) * np.exp(-(far / top) ** 2) * (1 - np.exp(-(far / low) ** 2))
        made = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((high, wide))) * weight, (high, wide))
        return made / made.std()
    stains, warm, grain = noise(0.25, 6, 1.5), noise(0.2, 3, 1.5), noise(8, 70, 0.6)
    tone = 1 + 0.028 * stains + 0.018 * grain
    return tone[..., None] * (1 + 0.007 * warm[..., None] * np.array([1.0, 0.0, -1.2]))


def enlarge(light, high, wide):
    """Smooth the light a little (the rays leave noise) and bring it to the size of the picture."""
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.2) ** 2)
    kernel /= kernel.sum()
    known = (light.sum(axis=2, keepdims=True) > 0.02 * light.sum(axis=2).mean()).astype(float)       # not what the curve hides
    light = np.concatenate([light * known, known], axis=2)
    for axis in (0, 1):
        ends = [(6, 6) if a == axis else (0, 0) for a in range(3)]
        light = np.apply_along_axis(np.convolve, axis, np.pad(light, ends, mode="edge"), kernel, mode="valid")
        now, then = light.shape[axis], (high, wide)[axis]
        at = np.clip((np.arange(then) + 0.5) * now / then - 0.5, 0, now - 1)
        first = np.minimum(at.astype(int), now - 2)
        share = (at - first).reshape([-1 if a == axis else 1 for a in range(3)])
        light = np.take(light, first, axis) * (1 - share) + np.take(light, first + 1, axis) * share
    return light[..., :3] / np.maximum(light[..., 3:], 1e-3)


def inside(shape, y, z):
    """Which points lie in a polygon."""
    shape = np.asarray(shape, float)
    hit = np.zeros(np.broadcast(y, z).shape, bool)
    for (ay, az), (by, bz) in zip(shape, np.roll(shape, -1, axis=0)):
        if az != bz:
            hit ^= ((az > z) != (bz > z)) & (y < (by - ay) * (z - az) / (bz - az) + ay)
    return hit


def paint_window(seen, spec, face):
    """The bright panes, the bars and the leaves on the picture of the left wall. Row 0 is at the floor."""
    high, wide = seen.shape[:2]
    across, tall = extent(face)
    window, fine = spec["window"], 3
    y = face["corner"][1] + (np.arange(wide * fine) + 0.5) / (wide * fine) * across
    z = (np.arange(high * fine) + 0.5) / (high * fine) * tall
    y, z = np.meshgrid(y, z)

    def cover(mask):
        return mask.reshape(high, fine, wide, fine).mean(axis=(1, 3))[..., None]
    (y0, y1), (z0, z1) = window["y"], window["z"]
    edge = 0.05
    wood = (y > y0 - edge) & (y < y1 + edge) & (z > z0 - edge) & (z < z1 + edge)
    pane = (y > y0) & (y < y1) & (z > z0) & (z < z1)
    green = np.zeros(y.shape, bool)
    for shape in window["leaves"]:
        green |= inside(shape, y, z)
    for a, b, c, d in window["bars"]:
        pane &= ~((y > a) & (y < b) & (z > c) & (z < d))
    for mask, rgb in ((wood, FRAME), (pane, PANE), (pane & green, np.array(PANE) * (0.50, 0.55, 0.44))):
        share = cover(mask)
        seen = seen * (1 - share) + share * np.array(rgb)
    return seen


def add_soft(name, watts, rgb, at, way, size):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.shape, lamp.size, lamp.size_y, lamp.energy, lamp.color = "RECTANGLE", *size, watts, rgb
    part = bpy.data.objects.new(name, lamp)
    part.location, part.rotation_euler = at, Vector(way).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(part)
    return part


def pick_gpu():
    """Turns on the first kind of graphics card that Cycles can use."""
    settings = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            settings.compute_device_type = kind
        except TypeError:                                             # not in this build
            continue
        settings.refresh_devices()
        cards = [d for d in settings.devices if d.type == kind]
        if cards:
            for device in settings.devices:
                device.use = device.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return kind
    raise SystemExit("Cycles found no graphics card. Leave out --gpu.")


def set_up(spec, samples):
    """The room for Cycles. Returns its faces by name and the sun."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.seed, scene.cycles.use_adaptive_sampling = samples, 1, False
    scene.cycles.max_bounces = scene.cycles.diffuse_bounces = 8
    scene.render.bake.margin = 0
    scene.world = bpy.data.worlds.new("Dark")
    scene.world.color = (0, 0, 0)
    material = bpy.data.materials.new("Plaster")
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*spec["base"], 1.0)
    shader.inputs["Roughness"].default_value, shader.inputs["Specular IOR Level"].default_value = 1.0, 0.0
    parts = {}
    for name, face in spec["faces"].items():
        verts, normals, uv, quads = room.sheet(face)
        parts[name] = room.add_mesh(name, verts, quads, uv, normals)
        parts[name].data.materials.append(material.copy())
        parts[name].visible_shadow = False                            # the sun comes in through the shade below only
    room.add_mesh("Shade", *room.shade(spec)).visible_diffuse = False
    sun = room.add_sun("Sun", spec["sun"]["way"], spec["sun"]["strength"], spec["sun"]["rgb"], spec["sun"]["width"])
    size, window = spec["size"], spec["window"]
    x, middle = size["width"] / 2 - 0.03, (size["front"] + size["back"]) / 2
    (y0, y1), (z0, z1) = window["y"], window["z"]
    deep = size["back"] - size["front"]
    add_soft("window", *SOFT["window"], (-x, (y0 + y1) / 2, (z0 + z1) / 2), (1, 0, 0), (y1 - y0, z1 - z0))
    add_soft("ceiling", *SOFT["ceiling"], (0, middle, size["height"] - 0.03), (0, 0, -1), (0.8 * size["width"], 0.8 * deep))
    add_soft("front", *SOFT["front"], (0, size["front"] + 0.03, size["height"] / 2), (0, 1, 0), (0.8 * size["width"], 0.8 * size["height"]))
    add_soft("right", *SOFT["right"], (x, middle, size["height"] / 2), (-1, 0, 0), (0.8 * deep, 0.8 * size["height"]))
    return parts, sun


def bake(part, wide, high, kind):
    """The light on a face without the colour of the face: how bright white would be there, [high, wide, 3], row 0 at `corner`."""
    image = bpy.data.images.new("Light", wide, high, alpha=False, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    tree = part.data.materials[0].node_tree
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image, tree.nodes.active = image, target
    bpy.context.view_layer.update()                                   # until then a new object cannot be selected
    for other in bpy.context.view_layer.objects:
        other.select_set(other == part)
    bpy.context.view_layer.objects.active = part
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={kind}, use_clear=True, margin=0)
    got = np.empty(wide * high * 4, np.float32)
    image.pixels.foreach_get(got)
    tree.nodes.remove(target)
    bpy.data.images.remove(image)
    return got.reshape(high, wide, 4)[..., :3].astype(np.float64)


def clean(data):
    """A JPEG without anything that Blender adds about the scene or the computer. The licence takes its place."""
    note = NOTE.encode("ascii")
    out, at = [b"\xff\xd8"], 2
    while data[at + 1] != 0xDA:                                       # until the picture itself starts
        size = 2 + int.from_bytes(data[at + 2:at + 4], "big")
        if data[at + 1] == 0xE0:
            out += [data[at:at + size], b"\xff\xfe" + (len(note) + 2).to_bytes(2, "big") + note]
        elif not (0xE1 <= data[at + 1] <= 0xEF or data[at + 1] == 0xFE):
            out.append(data[at:at + size])
        at += size
    return b"".join(out) + data[at:]


def write_picture(file, seen):
    """Writes [high, wide, 3] linear values as a JPEG and returns by how much its values have to be multiplied."""
    gain = float(np.ceil(seen.max() * 100) / 100)
    share = np.clip(seen / gain, 0, 1)
    coded = np.where(share <= 0.0031308, share * 12.92, 1.055 * share ** (1 / 2.4) - 0.055)
    high, wide = seen.shape[:2]
    image = bpy.data.images.new(file.stem, wide, high, alpha=False)
    image.pixels.foreach_set(np.concatenate([coded, np.ones((high, wide, 1))], -1).astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(file), "JPEG"
    image.save(quality=QUALITY)
    file.write_bytes(clean(file.read_bytes()))
    return gain


def main():
    parser = argparse.ArgumentParser(prog="make_room.py")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    spec = describe()
    parts, sun = set_up(spec, args.samples)
    if args.gpu:
        print("Cycles:", pick_gpu())
    rng = np.random.default_rng(2026)
    total = 0
    for name, face in spec["faces"].items():
        across, tall = extent(face)
        wide = WIDTHS.get(name, 1000)
        high = round(wide * tall / across)
        small = (wide // BAKED, high // BAKED)
        sun.hide_render = False
        light = bake(parts[name], *small, "INDIRECT")
        sun.hide_render = True                                        # its direct light is the preview's to draw
        light += bake(parts[name], *small, "DIRECT")
        seen = enlarge(light, high, wide) * np.array(BASE) * plaster(high, wide, wide / across, rng)
        if name == "left":
            seen = paint_window(seen, spec, face)
        if name == "sweep":
            edge = seen[:high // 40].mean(axis=(0, 1))
            spec["outside"] = [round(float(v), 4) for v in edge]
            spec["backdrop"] = [round(float(v), 4) for v in seen[-high // 5:].mean(axis=(0, 1))]
        face["gain"] = write_picture(folder / face["image"], seen)
        size = (folder / face["image"]).stat().st_size
        total += size
        print(f"{face['image']}: {wide} x {high}, {size} bytes, x {face['gain']}, mean {seen.mean(axis=(0, 1)).round(3)}")
    if total >= BYTES:
        raise SystemExit(f"The pictures take {total} bytes, more than {BYTES}.")
    with open(folder / "room.json", "w", encoding="utf-8", newline="\n") as file:
        file.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in spec.items()) + "\n}\n")
    print(f"ROOM_OK {total} bytes")


if __name__ == "__main__":
    main()

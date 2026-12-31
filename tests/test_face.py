# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The mannequin and its face, and `m3/face.*` on its way into the FBX, the preview and the stage."""
import numpy as np
import pytest

from motion import paths
from motion.backends import people, pipeline, preview
from motion.core import skeleton as sk
from motion.group import flow
from motion.io import inputs_hash, read_json, read_npz, sha256_file, write_json
from motion.m3 import fingers
from motion.m5 import export, face_csv
from motion.m5.face_csv import SHAPES
from test_fingers_bake import BODY, FULL, bend, group_of_two, moving_job, real_blender, stage  # noqa: F401
from tools import check_public_tree as gate

ASSETS = paths.ROOT / "assets" / "mannequin"
# The meshes of the mannequin and what they are made of
MESHES = {"Face": {"W_skin", "W_eye", "W_mouth", "W_lash"}, "Hands": {"W_hand"}, "Top": {"W_knit"}, "Jeans": {"W_jeans"},
          "Sneakers": {"W_sneakers"}, "Hair": {"W_hair"}, "Strands": {"W_hair"}}
AT = {name: i for i, name in enumerate(SHAPES)}


def test_the_shapes_are_the_same_52_everywhere():
    """The mannequin has them too, in this order: `test_the_face_is_a_mesh_of_its_own_...`."""
    assert len(set(SHAPES)) == len(SHAPES) == 52
    mixed = read_json(paths.ROOT / "mappings/face.json")["mix"]                   # what the values are solved with
    assert mixed.keys() == {name for name in SHAPES if name.startswith(("mouth", "jaw"))}
    assert SHAPES[:3] == ("eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft") and SHAPES[-1] == "tongueOut"


# ---- the file --------------------------------------------------------------------------------------------------------
def show(job, seed=5, **changes):
    """`m3/face.*` as the coming step writes them, or with `changes` that break the agreement. Every shape has its own curve."""
    n = len(read_npz(job.path("m3", "refined.npz"))["rot_w"])
    value = np.random.default_rng(seed).random((n, 52)).astype(np.float32)
    value[:, AT["tongueOut"]] = 0
    arrays = {"value": value, "ok": np.ones(n, bool)}
    arrays |= {k: changes.pop(k) for k in tuple(changes) if k in arrays}
    np.savez(job.path("m3", "face.npz"), **arrays)
    write_json(job.path("m3", "face.json"), {
        "schema": "face/1", "frames": n, "shapes": list(SHAPES), "refined_sha256": sha256_file(job.path("m3", "refined.npz")),
        "read": 1., "unread": []} | changes)
    return arrays["value"]


def spoiled(number, dtype=np.float32):
    value = np.full((6, 52), .5, dtype)
    value[3, 7] = number
    return {"value": value}


@pytest.mark.parametrize("changes", [
    {"schema": "face/2"}, {"schema": None}, {"frames": 5}, {"refined_sha256": "0" * 64}, {"shapes": None},
    {"shapes": list(SHAPES[1::-1] + SHAPES[2:])}, {"shapes": list(SHAPES[:-1])},
    spoiled(np.nan), spoiled(np.inf), spoiled(1.001), spoiled(-.001), spoiled(.5, np.float64),
    {"value": np.zeros((5, 52), np.float32)}, {"value": np.zeros((6, 51), np.float32)},
    {"ok": np.ones(5, bool)}, {"ok": np.ones(6)},
], ids=lambda changes: "-".join(changes))
def test_a_face_that_breaks_the_agreement_is_refused(tmp_path, changes):
    job = moving_job(tmp_path, 6)
    bend(job)
    value = show(job)
    assert np.array_equal(export.load_refined(job).face["value"], value)
    show(job, **changes)
    with pytest.raises(ValueError):
        export.load_refined(job)


def test_a_face_file_that_is_missing_or_cut_off_is_refused(tmp_path):
    job = moving_job(tmp_path, 6)
    bend(job)
    show(job)
    path = job.path("m3", "face.npz")
    path.write_bytes(path.read_bytes()[:500])
    with pytest.raises(ValueError):
        export.load_refined(job)
    path.unlink()
    with pytest.raises(ValueError):
        export.load_refined(job)
    job.path("m3", "face.json").unlink()
    assert export.load_refined(job).face is None


# ---- the way to Blender ----------------------------------------------------------------------------------------------
def inputs(job, folder):
    """Everything that Blender is told about a job."""
    out = {}
    for variant in ("root", "inplace"):
        out[variant] = read_json(export.write_bake_input(job, variant)), read_npz(job.path("m5", f"bake-{variant}.npz"))
        out[f"{variant} back"] = read_json(export.write_verify_input(job, variant)), {}
    out["preview"] = read_json(preview.write_render_input(job, folder)), read_npz(job.path("m6", "render-in.npz"))
    return out


def test_only_a_face_on_a_mannequin_with_fingers_is_added(tmp_path):
    job = moving_job(tmp_path, 30)
    options = {"stage": "m5.bake", "version": export.BAKE_VERSION, "heading_norm": True, "name": "motion"}
    files = [job.path("m3", "refined.json"), job.path("m3", "refined.npz"), paths.ROOT / "targets/mannequin26.json",
             ASSETS / "mannequin.blend", job.path("clip.json")]
    plain = inputs(job, tmp_path)
    show(job, value=np.full((30, 52), 7, np.float32))                            # not even looked at without fingers
    assert export.load_refined(job).face is None and str(inputs(job, tmp_path)) == str(plain)
    assert export._bake_inputs(job, "motion", True) == inputs_hash(files, options)

    fingers.remove(job)
    assert not job.path("m3", "face.json").exists() and not job.path("m3", "face.npz").exists()
    bend(job)
    files += [job.path("m3", "fingers.json"), job.path("m3", "fingers.npz"), paths.ROOT / "targets/mannequin56.json",
              ASSETS / "mannequin_hands.blend"]
    neutral = inputs(job, tmp_path)
    for name, (doc, arrays) in neutral.items():                                  # the fields are the ones of any job
        assert doc.keys() == plain[name][0].keys() and arrays.keys() == plain[name][1].keys()
    assert export._bake_inputs(job, "motion", True) == inputs_hash(files, options)
    assert len(pipeline.preview_inputs(job)) == 5

    value = show(job)
    for name, (doc, arrays) in inputs(job, tmp_path).items():
        more = {"shapes": list(SHAPES)} | ({"face_tol": .002} if name.endswith("back") else {})
        assert doc == neutral[name][0] | more
        if arrays:
            assert np.array_equal(arrays.pop("face"), value)
        assert str(arrays) == str(neutral[name][1])
    files += [job.path("m3", "face.json"), job.path("m3", "face.npz")]
    assert export._bake_inputs(job, "motion", True) == inputs_hash(files, options)
    assert list(pipeline.preview_inputs(job))[-2:] == ["m3/face.json", "m3/face.npz"]
    flow.tidy(tmp_path)
    assert {"face.json", "face.npz", "fingers.json", "fingers.npz"} <= {p.name for p in job.path("m3").iterdir()}


def test_everyone_on_the_stage_has_their_own_face(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "run_blender", lambda script, args, timeout: write_json(args[3], {"item": {"ok": True}}))
    jobs = group_of_two(tmp_path, 30)
    show(jobs[1])                                                                # no fingers, so no face either
    assert "shapes" not in stage(tmp_path)[0]
    bend(jobs[0])
    spec, plain = stage(tmp_path)
    assert "shapes" not in spec and "face" not in plain
    first = show(jobs[0])
    told, got = stage(tmp_path)
    assert told == spec | {"shapes": list(SHAPES), "face_tol": .002}
    assert np.array_equal(got["face"][0], first) and got["face"].dtype == np.float32 and not got["face"][1].any()
    bend(jobs[1])
    second = show(jobs[1], seed=6)
    assert np.array_equal(stage(tmp_path)[1]["face"], [first, second])
    show(jobs[1], frames=29)
    with pytest.raises(ValueError):
        people.stage_step({"folder": str(tmp_path), "selection": {"done": [0, 1]}}, lambda *args, **details: None)


# ---- a real Blender --------------------------------------------------------------------------------------------------
LOOK = '''
import json, sys
import bpy
import numpy as np
name, result = sys.argv[-3], sys.argv[-1]
if name.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=name, load_ui=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=name, use_anim=True)


def read(items, what, width, kind=np.float32):
    out = np.zeros(len(items) * width, kind)
    items.foreach_get(what, out)
    return out.reshape(-1, width)


out, arrays = {}, {}
for o in bpy.context.scene.objects:
    if o.type != "MESH":
        continue
    keys, rig, mesh = o.data.shape_keys, o.find_armature(), o.data
    part = o.name.removeprefix(rig.name).split(".")[0]                # on a stage the name of the person comes first
    assert part not in out.setdefault(rig.name, {})
    here, scale, group = f"{rig.name}/{part}/", o.matrix_world.to_scale()[0], [g.name for g in o.vertex_groups]
    out[rig.name][part] = {
        "bones": {b.name: b.parent and b.parent.name for b in rig.data.bones},
        "faces": [[p.material_index, *p.vertices] for p in mesh.polygons], "materials": [m.name for m in mesh.materials],
        "weights": [{group[g.group]: g.weight for g in v.groups} for v in mesh.vertices], "scale": round(scale, 6),
        "shapes": [k.name for k in keys.key_blocks] if keys else [], "curves": bool(keys and keys.animation_data),
        "values": [k.value for k in keys.key_blocks[1:]] if keys else []}
    mesh.calc_loop_triangles()
    arrays[here + "triangles"] = read(mesh.loop_triangles, "vertices", 3, np.int32)
    arrays[here + "of"] = read(mesh.loop_triangles, "material_index", 1, np.int32)[:, 0]
    arrays[here + "points"] = read(mesh.vertices, "co", 3) * scale        # in metres
    if keys:
        rest, *moved = [read(k.points, "co", 3) * scale for k in keys.key_blocks]
        arrays[here + "moves"] = np.array(moved) - rest
        normal = np.zeros((len(mesh.vertices), 3), np.float32)
        normal[read(mesh.loops, "vertex_index", 1, np.int32)[:, 0]] = read(mesh.corner_normals, "vector", 3)
        arrays[here + "normals"] = normal
    if keys and keys.animation_data:
        first, last = map(round, rig.animation_data.action.frame_range)
        shown = []
        for f in range(first, last + 1):
            bpy.context.scene.frame_set(f)
            shown.append([k.value for k in keys.key_blocks[1:]])
        arrays[here + "shown"] = np.array(shown)
np.savez(result + ".npz", **arrays)
with open(result, "w", encoding="utf-8") as file:
    json.dump(out, file)
'''


def look(tmp_path, name):
    """What is in a file: {armature: {mesh: ..}}. Only the face has shape keys."""
    (tmp_path / "look.py").write_text(LOOK, encoding="utf-8")
    result = tmp_path / "look.json"
    out = export.run_blender(tmp_path / "look.py", [name, "--result", result])["result"]
    for key, value in read_npz(tmp_path / "look.json.npz").items():
        rig, part, what = key.split("/")
        out[rig][part][what] = value
    return out


@pytest.fixture(scope="module")
def shipped(tmp_path_factory, real_blender):  # noqa: F811
    seen, = look(tmp_path_factory.mktemp("shipped"), ASSETS / "mannequin_hands.blend").values()
    return seen


def posed(row, **values):
    """The points in millimetres. A name without its side means both sides."""
    out = row["points"].astype(float)
    for name, value in values.items():
        for full in ([name] if name in AT else [name + "Left", name + "Right"]):
            out += value * row["moves"][AT[full]]
    return out * 1000


def triangles(row):
    """Three corners and the name of the material of each."""
    return row["triangles"], np.array([name.removeprefix("W_") for name in row["materials"]])[row["of"]]


def dressed(seen):
    """All the meshes as one, for `picture`."""
    rows, first, names = list(seen.values()), 0, []
    parts = {"points": [], "moves": [], "triangles": [], "of": []}
    for row in rows:
        parts["points"].append(row["points"])
        parts["moves"].append(row.get("moves", np.zeros((len(SHAPES), *row["points"].shape), np.float32)))
        parts["triangles"].append(row["triangles"] + first)
        parts["of"].append(row["of"] + len(names))
        first, names = first + len(row["points"]), names + row["materials"]
    return {k: np.concatenate(v, axis=1 if k == "moves" else 0) for k, v in parts.items()} | {"materials": names}


def picture(row, box, step=.5, turn=0, culled=False, **values):
    """Which triangle is in front at every `step` mm of the box (x0, x1, z0, z1), or -1, and how deep it is, looking at the face
    from the front or at a head turned by so many degrees. And whether each triangle shows its back. `culled` leaves those out."""
    x0, x1, z0, z1 = box
    a, (x, y, z) = np.radians(turn), posed(row, **values).T
    shape, start = np.array([round((z1 - z0) / step), round((x1 - x0) / step)]), np.array([z0, x0])
    corners = np.stack([z, x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)], axis=1)[triangles(row)[0]]
    p, q, r = np.moveaxis(corners, 1, 0)
    area = (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]) - (r[:, 1] - p[:, 1]) * (q[:, 0] - p[:, 0])
    back = area < 0
    low = np.maximum(np.ceil((corners.min(1)[:, :2] - start) / step), 0).astype(int)
    size = np.maximum(np.minimum(np.floor((corners.max(1)[:, :2] - start) / step) + 1, shape).astype(int) - low, 0)
    count = size.prod(1) * (np.abs(area) > 1e-9) * ~(back & culled)
    i = np.repeat(np.arange(len(count)), count)                                  # one row for every triangle and place it may cover
    k = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
    at = low[i] + np.stack([k // size[i, 1], k % size[i, 1]], axis=1)
    z, x = (at * step + start).T
    p, q, r, area = p[i], q[i], r[i], area[i]
    u = ((x - p[:, 1]) * (r[:, 0] - p[:, 0]) - (r[:, 1] - p[:, 1]) * (z - p[:, 0])) / area
    v = ((q[:, 1] - p[:, 1]) * (z - p[:, 0]) - (x - p[:, 1]) * (q[:, 0] - p[:, 0])) / area
    y = p[:, 2] + u * (q[:, 2] - p[:, 2]) + v * (r[:, 2] - p[:, 2])
    hit = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1))
    hit = hit[np.argsort(-y[hit], kind="stable")]                                # the nearest is written last
    which, deep, place = np.full(shape.prod(), -1), np.full(shape.prod(), np.inf), at[hit] @ [shape[1], 1]
    which[place], deep[place] = i[hit], y[hit]
    return which.reshape(shape), deep.reshape(shape), back


def in_front(row, box, materials, **values):
    """How many mm2 of these materials are in front in the box."""
    which, *_ = picture(row, box, **values)
    return np.isin(triangles(row)[1][which[which >= 0]], materials).sum() * .5 ** 2


def test_the_face_is_a_mesh_of_its_own_on_the_head_and_the_neck(shipped):
    row = shipped["Face"]
    assert {part: set(seen["materials"]) for part, seen in shipped.items()} == MESHES
    for name in gate.BINARY:
        assert (paths.ROOT / name).stat().st_size <= gate.MODEL_LIMIT            # what check_public_tree.py lets through
    assert row["shapes"] == ["Basis", *SHAPES] and not any(row["values"])        # neutral until someone sets a value
    assert not any(shipped[part]["shapes"] for part in MESHES if part != "Face")
    assert len(row["points"]) < 32000
    # The shares have three decimals in the file.
    assert all(abs(sum(groups.values()) - 1) < .002 for seen in shipped.values() for groups in seen["weights"])
    head, z = np.array([groups.get("Head", 0) for groups in row["weights"]]), row["points"][:, 2]
    assert {name for groups in row["weights"] for name in groups} == {
        "Head", "Neck", "Spine2", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm"}
    # The whole head goes with its bone. The skin under the collar stays with the chest and the shoulders.
    assert (head[z > 1.6] > .998).all() and not head[z < z.min() + .02].any()


def test_unity_finds_the_normals_that_are_in_the_file(shipped):
    """It works out those of the shapes itself, by the area and the angles of the triangles, and adds how they differ from the
    normals in the file. Of triangles under a millimetre it finds none, so the points are written in centimetres."""
    row = shipped["Face"]
    assert row["scale"] == .01 and all(shipped[part]["scale"] == 1 for part in MESHES if part != "Face")
    corners, _ = triangles(row)
    p, normal = row["points"].astype(float)[corners] * 100, np.zeros((len(row["points"]), 3))
    edges = np.stack([p[:, (k + 1) % 3] - p[:, k] for k in range(3)], 1)
    for k in range(3):
        a, b = edges[:, k], -edges[:, k - 1]
        flat = np.cross(a, b)
        np.add.at(normal, corners[:, k], flat * np.arctan2(np.linalg.norm(flat, axis=1), (a * b).sum(1))[:, None])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip((normal * row["normals"]).sum(1), -1, 1)))
    assert np.median(off) < .1 and np.percentile(off, 99) < 1


@pytest.mark.parametrize("turn", [0, 40, 140])
def test_the_head_has_no_holes(shipped, turn):
    """Game engines do not draw the backs of triangles: where one is in front, they show what is behind it."""
    row = dressed(shipped)
    part = np.repeat(list(shipped), [len(seen["triangles"]) for seen in shipped.values()])
    for values in ({}, {"jawOpen": 1, "eyeWide": 1}, {"jawOpen": .6, "mouthSmile": 1, "eyeBlink": .5}):
        box = (-130, 130, 1420, 1810)
        which, deep, back = picture(row, box, 1, turn, **values)
        shown, behind, _ = picture(row, box, 1, turn, culled=True, **values)
        seen, backs = which >= 0, (which >= 0) & back[which]
        named = np.where(part == "Strands", "Hair", part)                       # the loose strands beside the face are hair too
        hair, gone = named[which] == "Hair", seen & (shown < 0)
        # Nowhere can one look through the head. Only single hairs at the outline are not drawn from behind (up to 28 mm2).
        assert seen.sum() > 25000 and hair[gone].all() and gone.sum() < 60, values
        assert (backs & (part[which] == "Face")).sum() < 10, values
        # Hair is made of thin sheets, and at the collar the sweater has a lining under a millimetre behind it. There a back
        # is in front in many places (up to 361 and 34 mm2). Behind hair comes more hair, and nobody sees the difference. It
        # is a hole where something else shows, or where the eye falls more than 3 mm into the sweater (12 mm2 at the collar).
        # From behind, the ear shows between the single hairs above it (14 mm2).
        hole = backs & ~gone & ((named[shown] != named[which]) | ~hair & (behind > deep + 3))
        top = part[which] == "Top"
        assert (hole & ~hair & ~top).sum() < 10 and (hole & top).sum() < 25 and (hole & hair).sum() < 40, values


def test_every_shape_moves_the_side_it_is_named_after(shipped):
    row = shipped["Face"]
    far = np.linalg.norm(row["moves"], axis=2)
    assert far.max(axis=1).min() > .002, SHAPES[far.max(axis=1).argmin()]
    for name in SHAPES:
        if name.endswith("Left") and name not in ("jawLeft", "mouthLeft"):       # the left of the character is +X
            left, right = far[AT[name]], far[AT[name.replace("Left", "Right")]]
            assert left @ row["points"][:, 0] > .005 * left.sum() and right @ row["points"][:, 0] < -.005 * right.sum(), name
            assert abs(left.sum() / right.sum() - 1) < .15, name                 # no face is the same on both sides
    for name, axis, sign in (("jawLeft", 0, 1), ("jawRight", 0, -1), ("mouthLeft", 0, 1), ("mouthRight", 0, -1),
                             ("jawOpen", 2, -1), ("jawForward", 1, -1), ("browInnerUp", 2, 1), ("tongueOut", 1, -1)):
        moved = far[AT[name]] > far[AT[name]].max() / 2                            # the points that it is about
        assert row["moves"][AT[name]][moved].mean(0)[axis] * sign > .002, name
    corners, names = triangles(row)
    iris = np.unique(corners[names == "eye"])
    iris = iris[row["points"][iris, 0] > 0]                                      # of the left eye: the nose is at -X
    iris = iris[row["points"][iris, 1] < row["points"][iris, 1].min() + .003]     # its front: white and iris are one picture
    for look_, axis, sign in (("In", 0, -1), ("Out", 0, 1), ("Up", 2, 1), ("Down", 2, -1)):
        assert row["moves"][AT[f"eyeLook{look_}Left"]][iris].mean(0)[axis] * sign > .003
        assert not row["moves"][AT[f"eyeLook{look_}Right"]][iris].any()


def test_closed_eyes_are_closed(shipped):
    eye = lambda **values: in_front(shipped["Face"], (10, 56, 1610, 1680), ("eye",), **values)
    open_ = eye()
    assert open_ > 80
    for others in ({}, {"eyeSquint": 1}, {"cheekSquint": 1}, {"eyeSquint": 1, "cheekSquint": 1}, {"eyeLookDown": 1},
                   {"eyeLookOutLeft": 1, "eyeLookInRight": 1}, {"browDown": 1}):
        assert eye(eyeBlink=1, **others) < .02 * open_, others
    assert eye(eyeBlink=1, eyeLookUp=.2) < .1 * open_                            # the lids go up with the eye
    assert eye(eyeBlinkRight=1) == open_                                         # this is the left eye


def test_the_lips_cover_the_teeth_until_they_part(shipped):
    mouth = lambda **values: in_front(shipped["Face"], (-45, 45, 1500, 1610), ("mouth",), **values)
    assert mouth(jawOpen=1) > 400
    for values in ({}, {"mouthSmile": 1}, {"mouthFrown": 1}, {"mouthPucker": 1}, {"mouthPress": 1}, {"mouthLeft": 1},
                   {"mouthRollLower": 1, "mouthRollUpper": 1}, {"jawForward": 1}, {"cheekPuff": 1}, {"jawLeft": .5},
                   {"jawOpen": .3, "mouthClose": .3}):
        assert mouth(**values) == 0, values
    assert mouth(jawOpen=1, mouthClose=1) < 20 and mouth(tongueOut=1) > 100


STILL = '''
import json, sys
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-3], use_anim=False)
off = [abs(v - (i == j)) for o in bpy.context.scene.objects if o.type == "ARMATURE" for b in o.pose.bones
       for i, row in enumerate(b.matrix_basis) for j, v in enumerate(row)]
shown = [abs(k.value) for keys in bpy.data.shape_keys for k in keys.key_blocks[1:]]
with open(sys.argv[-1], "w", encoding="utf-8") as file:
    json.dump({"off": max(off), "shown": max(shown)}, file)
'''


def in_the_t_pose(tmp_path, name):
    """What an FBX shows without its take: the T-pose and a face at rest, not the frame that Blender happened to stand on."""
    (tmp_path / "still.py").write_text(STILL, encoding="utf-8")
    got = export.run_blender(tmp_path / "still.py", [name, "--result", tmp_path / "still.json"])["result"]
    return got["off"] < 1e-5 and got["shown"] == 0


WRITE = '''
import json, sys
import bpy
name, target, fbx, result = *sys.argv[-5:-2], sys.argv[-1]
bpy.ops.wm.open_mainfile(filepath=name, load_ui=False)
with open(target, encoding="utf-8") as file:
    args = json.load(file)["fbx_args"]
args = {k: v for k, v in args.items() if not k.startswith("bake_anim")}
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.fbx(filepath=fbx, use_selection=True, object_types={"ARMATURE", "MESH"}, bake_anim=False, **args)
with open(result, "w", encoding="utf-8") as file:
    json.dump({}, file)
'''


@pytest.mark.parametrize("target", [BODY, FULL], ids=lambda target: target.name)
def test_the_fbx_of_the_mannequin_is_its_blend_file_written_as_the_contract_says(tmp_path, real_blender, target):  # noqa: F811
    """The .blend is the one that can be changed. The FBX beside it must not be left behind."""
    blend, script = paths.ROOT / target.blend, tmp_path / "write.py"
    script.write_text(WRITE, encoding="utf-8")
    export.run_blender(script, [blend, paths.ROOT / "targets" / f"{target.name}.json", tmp_path / "again.fbx",
                                "--result", tmp_path / "write.json"])
    new, old = (look(tmp_path, name)["Armature"] for name in (tmp_path / "again.fbx", blend.with_suffix(".fbx")))
    assert new.keys() == old.keys() == MESHES.keys()
    assert old["Face"]["bones"].keys() == set(sk.whole(target).bones)
    assert old["Face"]["shapes"] == (["Basis", *SHAPES] if target is FULL else [])     # without fingers no face either
    for part in MESHES:
        for what in ("bones", "faces", "materials", "shapes", "values", "curves", "scale"):
            assert new[part][what] == old[part][what], (part, what)
        assert all(a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-4 for k in a)
                   for a, b in zip(new[part]["weights"], old[part]["weights"], strict=True)), part
        for what in {"points", "moves"} & old[part].keys():
            assert np.allclose(new[part][what], old[part][what], rtol=0, atol=1e-4), (part, what)       # 0.1 mm


def test_a_real_blender_bakes_every_value_of_a_face(tmp_path, real_blender):  # noqa: F811
    job = moving_job(tmp_path, 30)
    bend(job)
    value = show(job)
    baked = export.bake(job)
    for item in baked["verify"]["items"]:
        assert item["ok"] and item["bones"] == 67 and item["max_head_err_m"] < 1e-3 and item["max_face_err"] < .002
    for name in ("root", "inplace"):
        seen, = look(tmp_path, baked["files"][name]).values()
        assert seen.keys() == MESHES.keys() and seen["Face"]["shapes"][1:] == list(SHAPES)
        assert [part for part in MESHES if seen[part]["curves"]] == ["Face"]
        assert np.allclose(seen["Face"]["shown"], value, rtol=0, atol=.002)
        assert in_the_t_pose(tmp_path, baked["files"][name])
    # The check itself: a file that shows something else is not let through.
    verify = job.path("m5", "verify-root.json")
    arrays = read_npz(job.path("m5", "bake-root.npz"))
    arrays["face"][17, 3] = abs(arrays["face"][17, 3] - .003)
    np.savez(job.path("m5", "bake-root.npz"), **arrays)
    with pytest.raises(export.BlenderError):
        export.run_blender(export.BLENDER_DIR / "verify_fbx.py", ["--input", verify, "--result", tmp_path / "again.json"])
    assert "eyeLookOutLeft" in str(read_json(tmp_path / "again.json")["items"][0]["errors"])

    fingers.remove(job)
    bend(job)
    seen = look(tmp_path, export.bake(job)["files"]["root"])["Armature"]["Face"]  # fingers without a face
    assert seen["shapes"][1:] == list(SHAPES) and not seen["curves"] and not any(seen["values"])


def test_a_real_blender_gives_each_person_on_the_stage_their_face(tmp_path, real_blender):  # noqa: F811
    jobs = group_of_two(tmp_path, 30)
    bend(jobs[0])
    value = show(jobs[0])
    stage(tmp_path)
    checked = read_json(tmp_path / "group" / "stage-verify-result.json")["item"]
    assert checked["ok"] and checked["people"] == 2 and checked["max_head_err_m"] < 1e-3 and checked["max_face_err"] < .002
    seen = look(tmp_path, tmp_path / "stage.fbx")
    assert seen.keys() == {"Person1", "Person2"} and all(rows.keys() == MESHES.keys() for rows in seen.values())
    assert np.allclose(seen["Person1"]["Face"]["shown"], value, rtol=0, atol=.002)
    other = seen["Person2"]["Face"]
    assert other["shapes"][1:] == list(SHAPES) and not other["curves"] and not any(other["values"])

    bend(jobs[1])
    other = show(jobs[1], seed=6)
    stage(tmp_path)
    seen = look(tmp_path, tmp_path / "stage.fbx")
    assert np.allclose([seen[f"Person{k}"]["Face"]["shown"] for k in (1, 2)], [value, other], rtol=0, atol=.002)
    assert in_the_t_pose(tmp_path, tmp_path / "stage.fbx")


# ---- the CSV ---------------------------------------------------------------------------------------------------------
def rows_of(value, num, den):
    text = face_csv.text(value, num, den)
    assert text.endswith("\n") and "\r" not in text
    return [line.split(",") for line in text.splitlines()]


def test_the_csv_is_the_one_of_live_link_face():
    value = np.random.default_rng(7).random((5, 52)).astype(np.float32)
    head, *rows = rows_of(value, 30, 1)
    assert head[:4] == ["Timecode", "BlendShapeCount", "EyeBlinkLeft", "EyeLookDownLeft"]
    assert head[53:] == ["TongueOut", "HeadYaw", "HeadPitch", "HeadRoll", "LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll",
                         "RightEyeYaw", "RightEyePitch", "RightEyeRoll"]
    assert len(rows) == 5 and all(len(row) == len(head) == 63 and row[1] == "61" for row in rows)
    assert np.allclose([list(map(float, row[2:54])) for row in rows], value, rtol=0, atol=1e-9)
    assert all(len(number.split(".")[1]) == 10 for row in rows for number in row[2:])


@pytest.mark.parametrize("rate, times", [
    ((24000, 1001), {0: "00:00:00:00.000", 23: "00:00:00:23.000", 24: "00:00:01:00.000", 1445: "00:01:00:05.000"}),
    ((60000, 1001), {59: "00:00:00:59.000", 60: "00:00:01:00.000", 3601: "00:01:00:01.000"}),
    ((1, 1), {3661: "01:01:01:00.000"}),
], ids=["23.976", "59.94", "an-hour"])
def test_the_clock_of_the_csv_counts_whole_frames(rate, times):
    rows = rows_of(np.zeros((max(times) + 1, 52), np.float32), *rate)[1:]
    assert len(rows) == max(times) + 1 and {i: rows[i][0] for i in times} == times


def test_the_eyes_of_the_csv_turn_the_way_they_look():
    def eyes(**look):
        value = np.zeros((1, 52), np.float32)
        for name, amount in look.items():
            value[0, AT[name]] = amount
        head, row = rows_of(value, 30, 1)
        turned = {name: float(x) for name, x in zip(head[54:], row[54:]) if float(x)}
        return {name: round(x, 6) for name, x in turned.items()}

    assert eyes(eyeLookOutLeft=1) == {"LeftEyeYaw": .611} and eyes(eyeLookInLeft=.5) == {"LeftEyeYaw": -.3055}
    assert eyes(eyeLookInRight=1) == {"RightEyeYaw": .611} and eyes(eyeLookOutRight=.5) == {"RightEyeYaw": -.3055}
    assert eyes(eyeLookDownLeft=1) == {"LeftEyePitch": .611} and eyes(eyeLookUpRight=1) == {"RightEyePitch": -.611}
    assert eyes(eyeLookOutLeft=.8, eyeLookInRight=.8) == {"LeftEyeYaw": .4888, "RightEyeYaw": .4888}   # both to one side
    assert eyes(jawOpen=1, eyeBlinkLeft=1) == {}

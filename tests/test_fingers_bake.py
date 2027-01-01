# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The 56 bone contract, and a bake that takes `m3/fingers.*` along when they are there and turns the body the same without."""
import re
import shutil
import subprocess

import numpy as np
import pytest

from motion import models, paths
from motion.backends import people, pipeline, preview
from motion.core import rot as R
from motion.core import skeleton as sk
from motion.group import flow, layout, tracks
from motion.io import inputs_hash, read_json, read_npz, sha256_file, write_json, write_npz
from motion.m5 import export, tail
from test_group import refined_for
from test_steps import small_job
from tools import make_target

BODY, FULL = sk.load_target("mannequin26"), sk.load_target("mannequin56")
FINGERS = [f"{side}Hand{finger}{k}" for side in ("Left", "Right")
           for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3)]
# They come last in every file for Blender. Nothing of them is read from the clip.
FOLLOWERS = [f"Ponytail{k}" for k in range(1, 6)] + ["LeftElbow", "RightElbow"] + \
            [f"{side}Sleeve{k}" for pair in ((1, 2), (3, 4)) for side in ("Left", "Right") for k in pair]
# From the wrist to the first joint (towards the tips, the thumb and the palm) and the three lengths, in metres.
SHAPE = {"Thumb": ((.024, .025, .015), (.0325, .0338, .0255)), "Index": ((.083, .021, 0), (.0379, .0243, .0212)),
         "Middle": ((.082, 0, 0), (.0429, .0275, .0235)), "Ring": ((.075, -.019, 0), (.0390, .0266, .0222)),
         "Pinky": ((.064, -.036, 0), (.0307, .0203, .0204))}
HANDS = [BODY.i("LeftHand"), BODY.i("RightHand")]
FORE = [BODY.i("LeftForeArm"), BODY.i("RightForeArm")]                           # they take half of the twist at the wrist
OTHERS = [i for i in range(26) if i not in HANDS + FORE]
TAIL, ELBOWS, SLEEVES = slice(-15, -10), slice(-10, -8), slice(-8, None)         # among all bones of a file


# ---- the contract ----------------------------------------------------------------------------------------------------
def test_the_first_26_bones_are_the_body_as_it_was():
    body, full = (read_json(paths.ROOT / "targets" / f"{t.name}.json") for t in (BODY, FULL))
    assert full["bones"][:26] == body["bones"] and [b["name"] for b in full["bones"][26:]] == FINGERS
    assert (full["name"], full["skeleton"]) == ("mannequin56", "mannequin56/1")
    assert full["blend"] == "assets/mannequin/mannequin_hands.blend"
    assert {k: v for k, v in full["humanoid"].items() if k not in FINGERS} == body["humanoid"]
    changed = ("name", "skeleton", "blend", "bones", "humanoid")
    assert {k: v for k, v in full.items() if k not in changed} == {k: v for k, v in body.items() if k not in changed}


@pytest.mark.parametrize("side", [1, -1])
def test_the_fingers_have_the_agreed_places_lengths_and_directions(side):
    hand = "LeftHand" if side == 1 else "RightHand"
    turn, wrist = np.array([side, 1, 1]), BODY.rest_head[BODY.i(hand)]
    for finger, ((out, front, down), lengths) in SHAPE.items():
        way = np.array([.70, -.60, -.39] if finger == "Thumb" else [1., 0, 0]) * turn
        way /= np.linalg.norm(way)
        across = np.array([0., 0, -side]) - way * (-side * way[2])                # local X of the arm, square to the bone
        across /= np.linalg.norm(across)
        head, parent = wrist + np.array([out, -front, -down]) * turn, hand
        for k, length in enumerate(lengths, 1):
            i = FULL.i(f"{hand}{finger}{k}")
            assert np.allclose(FULL.rest_head[i], head, rtol=0, atol=1e-6)
            assert abs(FULL.length[i] - length) < 1e-6
            assert np.allclose(FULL.rest_R[i], np.stack([across, way, np.cross(across, way)], axis=1), rtol=0, atol=1e-6)
            assert FULL.bones[FULL.parent[i]] == parent and FULL.driven[i]
            head, parent = head + way * length, FULL.bones[i]


def test_the_right_hand_mirrors_the_left_and_the_names_fit_unity():
    for i in range(26, 41):
        j = FULL.mirror[i]
        assert FULL.bones[j] == FULL.bones[i].replace("Left", "Right") and FULL.mirror[j] == i != j
        assert np.array_equal(FULL.rest_R[j], sk.SIGMA_LR @ FULL.rest_R[i] @ sk.MIRROR_LOCAL)
        assert np.array_equal(FULL.rest_head[j], sk.SIGMA_LR @ FULL.rest_head[i])
    assert FULL.humanoid["LeftHandThumb1"] == "LeftThumbProximal" and FULL.humanoid["RightHandRing2"] == "RightRingIntermediate"
    assert FULL.humanoid["LeftHandPinky3"] == "LeftLittleDistal" and len(set(FULL.humanoid.values())) == 52


def test_a_wrong_bone_order_is_not_made_into_a_contract(tmp_path):
    lines = make_target.HANDS_TXT.read_text(encoding="utf-8").splitlines()
    lines[-1], lines[-2] = lines[-2], lines[-1]
    (tmp_path / "bones.txt").write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError):
        make_target.build_hands(tmp_path / "bones.txt")


# ---- jobs with and without fingers -----------------------------------------------------------------------------------
def turns(rng, shape, size):
    """Random rotations of about `size` radians."""
    v = rng.normal(size=(*shape, 3))
    return R.quat_from_axis_angle(v, size * rng.uniform(.2, 1, shape))


def moving_job(folder, n=40, seed=1):
    """A job that is solved: every driven body bone turns and the hips travel."""
    job, rng = small_job(folder, n), np.random.default_rng(seed)
    q = turns(rng, (n, 26), .5)
    q[:, ~BODY.driven] = (1, 0, 0, 0)
    root = np.c_[np.linspace(0, 1, n), np.linspace(0, .5, n), np.full(n, .95)]
    write_npz(job.path("m3", "refined.npz"), **refined_for(BODY, n) | {"rot_w": sk.world_from_local(BODY, q), "root_w": root})
    write_json(job.path("m3", "refined.json"), {"schema": "refined/1", "camera": {"f": 50., "cx": 24., "cy": 20.}})
    return job


def bend(job, seed=2, **changes):
    """`m3/fingers.*` as the coming step writes them, or with `changes` that break the agreement."""
    n, rng = len(read_npz(job.path("m3", "refined.npz"))["rot_w"]), np.random.default_rng(seed)
    either = lambda k: rng.choice([-1., 1.], (n, k, 1))                          # q and -q are the same rotation
    arrays = {"hand_local": turns(rng, (n, 2), .8) * either(2), "finger_local": turns(rng, (n, 30), 1.2) * either(30),
              "ok": np.ones((n, 2), bool)}
    arrays |= {k: changes.pop(k) for k in tuple(changes) if k in arrays}
    np.savez(job.path("m3", "fingers.npz"), **{k: v if v.dtype == bool else v.astype(np.float32) for k, v in arrays.items()})
    write_json(job.path("m3", "fingers.json"), {
        "schema": "fingers/1", "frames": n, "bones": FINGERS, "refined_sha256": sha256_file(job.path("m3", "refined.npz")),
        "read": [1., 1.], "unread": {"L": [], "R": []}} | changes)
    return arrays


def without(job):
    for name in ("fingers.json", "fingers.npz"):
        job.path("m3", name).unlink(missing_ok=True)


def same_turns(a, b):
    """Are these the same rotations, whatever the sign of the quaternions?"""
    return np.allclose(np.abs((a * b).sum(-1)), 1, rtol=0, atol=1e-6)


def as_given(got, plain, given):
    """`[N,56,4]` with fingers, `[N,26,4]` without and the arrays of the file: the hands are turned in the world as the file
    says, on forearms that are turned about nothing but their own axis."""
    seen = R.quat_mul(got[:, FORE].astype(np.float64), got[:, HANDS].astype(np.float64))
    twist = R.quat_mul(R.quat_inv(plain[:, FORE].astype(np.float64)), got[:, FORE].astype(np.float64))
    assert same_turns(seen, R.quat_mul(plain[:, FORE].astype(np.float64), given["hand_local"]))
    assert np.abs(twist[..., [1, 3]]).max() < 1e-6 and np.abs(twist[..., 2]).max() > .05
    assert same_turns(got[:, 26:], given["finger_local"])


def test_a_job_without_fingers_turns_the_body_as_it_always_did(tmp_path):
    """The inputs, worked out here once more by the formulas from before there were fingers. The 26 bones of the body are the
    same to the last bit; the ponytail and the elbows come after them."""
    job = moving_job(tmp_path)
    refined, asset, target = export.load_refined(job), paths.ROOT / "assets/mannequin/mannequin.blend", BODY.raw
    assert refined.fingers is None
    clock = {"fps": {"num": 30, "den": 1}, "frames": 40}
    bones = [*target["bones"], *target["tail"], *target["halves"], *target["rolls"]]
    names, driven = [b["name"] for b in bones], [b["driven"] for b in bones]
    parent = [names.index(b["parent"]) if b["parent"] else -1 for b in bones]
    assert names == [*BODY.bones, *FOLLOWERS] and all(driven[26:])

    def same_text(path, doc):
        write_json(tmp_path / "expected.json", doc, indent=1)
        assert path.read_bytes() == (tmp_path / "expected.json").read_bytes()

    def same_arrays(path, **arrays):
        write_npz(tmp_path / "expected.npz", **arrays)
        got, want = read_npz(path), read_npz(tmp_path / "expected.npz")
        assert got.keys() == want.keys()
        for name in got.keys() & {"q_local", "heads"}:
            assert got[name].shape[1] == 41
            got[name] = got[name][:, :26]
        assert all(got[k].dtype == want[k].dtype and got[k].tobytes() == want[k].tobytes() for k in want)

    def channels(rot, root):
        return export.local_rotations(BODY, rot).astype(np.float32), sk.hips_channel(BODY, root).astype(np.float32)

    for variant in ("root", "inplace"):
        rot, root = export.to_export_space(refined)
        if variant == "inplace":
            root, _ = export.inplace(root, 30.)
        q, loc = channels(rot, root)
        heads = sk.fk_heads(BODY, sk.world_from_local(BODY, R.quat_normalize(q.astype(np.float64))),
                            sk.root_from_channel(BODY, loc.astype(np.float64)))
        spec, npz = export.write_bake_input(job, variant), job.path("m5", f"bake-{variant}.npz")
        fbx = job.path("m5", "motion.fbx" if variant == "root" else "motion-inplace.fbx").as_posix()
        same_arrays(npz, q_local=q, hips_loc=loc, heads=heads.astype(np.float32))
        same_text(spec, {
            "schema": "bakein/1", "name": "motion", "action": "motion", "variant": variant, **clock, "blend": asset.as_posix(),
            "fbx": fbx, "npz": npz.as_posix(), "bones": names, "driven": driven, "parent": parent,
            "rest_heads": [b["head"] for b in bones], "fbx_args": target["fbx_args"], "check_tol_m": 1e-5,
            "heading_norm": True})
        same_text(export.write_verify_input(job, variant), {
            "schema": "verifyin/1", "fbx": fbx, "npz": npz.as_posix(), **clock, "bones": names, "parent": parent,
            "sword_parent": "RightHand", "tol_m": 1e-3, "upper_arm_m": .28})

    q, loc = channels(refined.rot_w, refined.root_w)
    match, side = preview.reference_views(refined), preview.side_camera(*preview.pose_points(refined, BODY))
    path = preview.write_render_input(job, tmp_path)
    same_arrays(job.path("m6", "render-in.npz"), q_local=q, hips_loc=loc, cam_matrix=match["matrices"])
    same_text(path, {
        "schema": "renderin/1", "blend": asset.as_posix(), "npz": job.path("m6", "render-in.npz").as_posix(), **clock,
        "frame_list": list(range(40)), "bones": names, "driven": driven, "views": [
            {"name": "match", "kind": "reference", "size": list(match["size"]), "lens": match["lens"], "shift_x": match["shift_x"],
             "shift_y": match["shift_y"], "sensor_width": 36., "out_dir": (tmp_path / "match").as_posix()},
            {"name": "side", "kind": "ortho", "size": [720, 480], "matrix": side["matrix"].tolist(),
             "ortho_scale": side["ortho_scale"], "out_dir": (tmp_path / "side").as_posix()}],
        "floor": {"target": [*map(float, side["target"][:2]), 0.], "half_m": 10.}, "hide_sword": False})


def test_only_fingers_change_the_key_of_a_bake(tmp_path, monkeypatch):
    """A finished job must not be baked again because this version knows fingers."""
    target, asset = tmp_path / "targets", tmp_path / "assets" / "mannequin"
    shutil.copytree(paths.ROOT / "targets", target)
    asset.mkdir(parents=True)
    for name in ("mannequin.blend", "mannequin_hands.blend"):
        (asset / name).write_bytes(name.encode())
    monkeypatch.setattr(export, "TOOL_DIR", tmp_path)
    job = moving_job(tmp_path, 3)
    before = [job.path("m3", "refined.json"), job.path("m3", "refined.npz"), target / "mannequin26.json",
              asset / "mannequin.blend", job.path("clip.json")]
    options = {"stage": "m5.bake", "version": export.BAKE_VERSION, "heading_norm": True, "name": "motion"}
    old = export._bake_inputs(job, "motion", True)
    assert old == inputs_hash(before, options)
    for path in (target / "mannequin56.json", asset / "mannequin_hands.blend"):
        path.write_bytes(path.read_bytes() + b"\n")
        assert export._bake_inputs(job, "motion", True) == old
    assert list(pipeline.preview_inputs(job)) == ["clip.json", "m3/refined.json", "m3/refined.npz"]

    bend(job)
    seen = {old, export._bake_inputs(job, "motion", True)}
    files = [job.path("m3", "fingers.json"), job.path("m3", "fingers.npz"), target / "mannequin56.json",
             asset / "mannequin_hands.blend"]
    for path in files:
        path.write_bytes(path.read_bytes() + b"\n")
        seen.add(export._bake_inputs(job, "motion", True))
    assert len(seen) == 2 + len(files)
    shown = pipeline.preview_inputs(job)
    assert shown["m3/fingers.json"] == models.digest(files[0]) and shown["m3/fingers.npz"] == models.digest(files[1])
    without(job)
    assert len(pipeline.preview_inputs(job)) == 3


def test_fingers_change_the_hands_and_the_twist_of_the_forearms_and_nothing_else_of_the_body(tmp_path):
    job = moving_job(tmp_path)
    keep = [i for i in OTHERS if BODY.bones[i] != "Sword"]                       # its head hangs on the right hand
    for variant in ("root", "inplace"):
        without(job)
        export.write_bake_input(job, variant)
        plain = read_npz(job.path("m5", f"bake-{variant}.npz"))
        arrays = bend(job)
        spec = read_json(export.write_bake_input(job, variant))
        got = read_npz(job.path("m5", f"bake-{variant}.npz"))
        assert spec["bones"] == [*FULL.bones, *FOLLOWERS] == read_json(export.write_verify_input(job, variant))["bones"]
        assert spec["blend"].endswith("/mannequin_hands.blend") and len(spec["driven"]) == len(spec["parent"]) == 71
        assert got["q_local"].shape == (40, 71, 4) and got["heads"].shape == (40, 71, 3)
        assert np.array_equal(got["q_local"][:, OTHERS], plain["q_local"][:, OTHERS])
        assert np.array_equal(got["heads"][:, keep], plain["heads"][:, keep])
        assert np.array_equal(got["hips_loc"], plain["hips_loc"])
        assert np.array_equal(got["q_local"][:, TAIL], plain["q_local"][:, TAIL])
        as_given(got["q_local"][:, :56], plain["q_local"][:, :26], arrays)
        # Where the bones are is what it would be without the sharing.
        q = np.concatenate([plain["q_local"][:, :26], arrays["finger_local"]], 1).astype(np.float64)
        q[:, HANDS] = arrays["hand_local"]
        heads = sk.fk_heads(FULL, sk.world_from_local(FULL, R.quat_normalize(q)), sk.root_from_channel(FULL, got["hips_loc"]))
        assert np.allclose(got["heads"][:, :56], heads, rtol=0, atol=1e-6)


def test_the_forearm_takes_half_of_the_twist_at_the_wrist():
    n = 81
    twist, y = np.linspace(-200, 200, n), np.tile([0., 1, 0], (n, 1))
    fore, hand = turns(np.random.default_rng(3), (n,), .5), R.quat_from_axis_angle(y, np.radians(twist))
    got = export.share_twist(fore, hand)
    half = np.clip(twist, -120, 120) / 2                                         # and no more than 60 degrees
    assert same_turns(R.quat_mul(R.quat_inv(fore), got[0]), R.quat_from_axis_angle(y, np.radians(half)))
    assert same_turns(got[1], R.quat_from_axis_angle(y, np.radians(twist - half)))
    # A hand that is bent keeps the bend, and the forearm knows nothing of it.
    bent = R.quat_mul(hand, R.quat_from_axis_angle(np.tile([1., 0, 0], (n, 1)), np.full(n, .6)))
    fore_bent, hand_bent = export.share_twist(fore, bent)
    assert same_turns(fore_bent, got[0]) and same_turns(R.quat_mul(fore_bent, hand_bent), R.quat_mul(fore, bent))


def test_an_elbow_makes_half_of_the_bend_and_half_of_the_twist():
    n = 40
    y, x = (np.tile(axis, (n, 1)) for axis in ([0., 1, 0], [1., 0, 0]))
    bend, twist = np.linspace(-2.6, 2.6, n), np.linspace(1.5, -1.5, n)
    q = np.tile([1., 0, 0, 0], (n, 26, 1))
    q[:, FORE[0]] = R.quat_mul(R.quat_from_axis_angle(x, bend), R.quat_from_axis_angle(y, twist))
    whole, got = export.add_followers(BODY, q, np.tile([1., 0, 0, 0], (n, 5, 1)))
    assert list(whole.bones[26:]) == FOLLOWERS and np.array_equal(got[:, :26], q)
    assert same_turns(got[:, 31], R.quat_mul(R.quat_from_axis_angle(x, bend / 2), R.quat_from_axis_angle(y, twist / 2)))
    assert same_turns(got[:, 32], np.tile([1., 0, 0, 0], (n, 1)))                # the other arm did nothing


def test_the_sleeves_hang_from_the_upper_arm_and_undo_a_part_of_its_twist():
    """Unity leaves them still in a Humanoid rig. Hanging from the shoulder they stayed in the T-pose then, and the arm looked bent."""
    n, x, y = 25, np.array([1., 0, 0]), np.array([0., 1, 0])
    bend, twist = np.linspace(0, 1.4, n), np.linspace(-2.2, 2.2, n)              # 126 degrees to each side
    q = np.tile([1., 0, 0, 0], (n, 26, 1))
    q[:, BODY.i("LeftArm")] = arm = R.quat_mul(R.quat_from_axis_angle(x, bend), R.quat_from_axis_angle(y, twist))
    whole, got = export.add_followers(BODY, q, np.tile([1., 0, 0, 0], (n, 5, 1)))
    assert [whole.bones[whole.parent[whole.i(b)]] for b in FOLLOWERS[SLEEVES]] == [f"{s}{b}" for b in ("Arm", "ForeArm") for s in ("Left", "Right") for _ in range(2)]
    for k in (1, 2):
        want = R.quat_mul(R.quat_from_axis_angle(x, bend), R.quat_from_axis_angle(y, twist * k / 3))
        assert same_turns(R.quat_mul(arm, got[:, whole.i(f"LeftSleeve{k}")]), want)
        assert same_turns(got[:, whole.i(f"RightSleeve{k}")], np.tile([1., 0, 0, 0], (n, 1)))
    # They turn about the joint of the upper arm. Anywhere else the sleeve would break off when the arm is lifted.
    for side in ("Left", "Right"):
        for k in (1, 2):
            assert np.allclose(whole.rest_head[whole.i(f"{side}Sleeve{k}")], whole.rest_head[whole.i(f"{side}Arm")])


def test_the_twist_of_the_forearm_starts_at_nothing_in_the_elbow_and_is_half_done_midway():
    """With all of it at the elbow, turning the palm over left a step along the fold of a bent arm."""
    n, x, y = 25, np.array([1., 0, 0]), np.array([0., 1, 0])
    bend, twist = np.linspace(0, 2.2, n), np.linspace(-1.4, 1.4, n)
    q = np.tile([1., 0, 0, 0], (n, 26, 1))
    q[:, FORE[0]] = fore = R.quat_mul(R.quat_from_axis_angle(x, bend), R.quat_from_axis_angle(y, twist))
    whole, got = export.add_followers(BODY, q, np.tile([1., 0, 0, 0], (n, 5, 1)))
    for k, share in ((3, 0), (4, .5)):
        want = R.quat_mul(R.quat_from_axis_angle(x, bend), R.quat_from_axis_angle(y, twist * share))
        assert same_turns(R.quat_mul(fore, got[:, whole.i(f"LeftSleeve{k}")]), want)
        assert same_turns(got[:, whole.i(f"RightSleeve{k}")], np.tile([1., 0, 0, 0], (n, 1)))
    for side in ("Left", "Right"):
        for k in (3, 4):
            assert np.allclose(whole.rest_head[whole.i(f"{side}Sleeve{k}")], whole.rest_head[whole.i(f"{side}ForeArm")])


def test_the_ponytail_hangs_when_the_body_is_still_and_swings_behind_when_it_runs_off():
    whole, n = sk.with_tail(BODY), 60
    rot, root = np.tile(R.quat_from_mat(BODY.rest_R), (n, 1, 1)), np.tile([0., 0, .95], (n, 1))

    def ends(root):
        """Where the last joint is, seen from the head."""
        swing = tail.sway(rot, root, 30.)
        q = np.concatenate([sk.local_from_world(BODY, rot), swing], 1)
        assert np.allclose(np.linalg.norm(swing, axis=-1), 1, rtol=0, atol=1e-6)
        heads = sk.fk_heads(whole, sk.world_from_local(whole, q), root)
        return heads[:, whole.i("Ponytail5")] - heads[:, whole.i("Head")]

    still = ends(root)
    assert np.ptp(still, axis=0).max() < .01 and still[0, 2] < -.05              # below the head, and it stays there
    root[20:, 1] -= 3 * np.arange(n - 20) / 30                                   # 3 m/s forwards: the front is -Y
    run = ends(root)
    assert np.allclose(run[:20], still[:20], rtol=0, atol=1e-9) and (run - still)[20:, 1].max() > .05


def test_the_preview_draws_the_fingers_with_the_same_cameras(tmp_path):
    job = moving_job(tmp_path)
    docs, arrays = [], []
    for fingers in (False, True):
        if fingers:
            bend(job)
        docs.append(read_json(preview.write_render_input(job, tmp_path)))
        arrays.append(read_npz(job.path("m6", "render-in.npz")))
    plain, full = docs
    assert full["bones"] == [*FULL.bones, *FOLLOWERS] and full["driven"] == [*FULL.driven.tolist(), *[True] * 15]
    assert full["blend"].endswith("/mannequin_hands.blend")
    assert {k for k in plain if plain[k] != full[k]} == {"bones", "driven", "blend"}
    assert np.array_equal(arrays[0]["cam_matrix"], arrays[1]["cam_matrix"])
    assert np.array_equal(arrays[0]["q_local"][:, OTHERS], arrays[1]["q_local"][:, OTHERS])
    assert np.array_equal(arrays[0]["q_local"][:, TAIL], arrays[1]["q_local"][:, TAIL])
    want = export.add_fingers(arrays[0]["q_local"][:, :26], export.load_refined(job).fingers)
    assert np.allclose(arrays[1]["q_local"][:, :56], want, rtol=0, atol=1e-6)


def spoiled(name, value):
    array = np.tile([1., 0, 0, 0], (6, 2 if name == "hand_local" else 30, 1))
    array[3, 1, 0] = value
    return {name: array}


@pytest.mark.parametrize("changes", [
    {"schema": "fingers/2"}, {"schema": None}, {"frames": 5}, {"refined_sha256": "0" * 64},
    {"bones": FINGERS[1:2] + FINGERS[:1] + FINGERS[2:]}, {"bones": FINGERS[:-1]}, {"bones": None},
    spoiled("hand_local", np.nan), spoiled("finger_local", np.nan), spoiled("finger_local", np.inf),
    spoiled("hand_local", 1.002), spoiled("finger_local", .998), spoiled("finger_local", 0),
    {"hand_local": np.ones((5, 2, 4)) / 2}, {"finger_local": np.ones((6, 29, 4)) / 2}, {"ok": np.ones((6, 1), bool)},
    {"ok": np.ones((6, 2))},
], ids=str)
def test_fingers_that_break_the_agreement_are_refused(tmp_path, changes):
    job = moving_job(tmp_path, 6)
    bend(job)
    assert export.load_refined(job).fingers["finger_local"].shape == (6, 30, 4)
    bend(job, **changes)
    with pytest.raises(ValueError):
        export.load_refined(job)


def test_a_finger_file_that_is_missing_or_cut_off_is_refused(tmp_path):
    job = moving_job(tmp_path, 6)
    bend(job)
    path = job.path("m3", "fingers.npz")
    data = path.read_bytes()
    for part in (data[:len(data) // 2], b"", b"text"):
        path.write_bytes(part)
        with pytest.raises(ValueError):
            export.load_refined(job)
    path.unlink()
    with pytest.raises(ValueError):
        export.load_refined(job)


# ---- several people --------------------------------------------------------------------------------------------------
def group_of_two(folder, n=40):
    """Two people who are solved, side by side. Only the first one's fingers were read."""
    jobs = []
    for k in (0, 1):
        person = layout.person_dir(folder, k)
        person.mkdir(parents=True)
        jobs.append(moving_job(person, n, seed=10 + k))
    shutil.copy(person / "clip.json", folder)
    group = layout.group_dir(folder)
    group.mkdir()
    facts = tracks.Facts.empty(n, 2)
    facts.seen[:], facts.box[:], facts.foot[:] = True, [(2, 5, 12, 35), (30, 5, 40, 35)], [(7, 35), (35, 35)]
    facts.save(group / "tracks.npz")
    np.savez(group / "stage.npz", pos=np.tile([[-1., 6.], [1., 6.]], (n, 1, 1)))
    np.savez(group / "camera.npz", S=np.tile(np.eye(3), (n, 1, 1)))
    write_json(group / "scene.json", {"stage": {"f": 50.}})
    return jobs


class Baked(Exception):
    """Everyone is in one file and it was read back. The pictures come next."""


def stage(folder):
    def progress(*args, step, **details):
        if step == "stage_preview":
            raise Baked
    with pytest.raises(Baked):
        people.stage_step({"folder": str(folder), "selection": {"done": [0, 1]}}, progress)
    return read_json(folder / "group" / "stage-bake.json"), read_npz(folder / "group" / "stage-bake.npz")


def test_one_person_with_fingers_gives_everyone_on_the_stage_a_hand(tmp_path, monkeypatch):
    def answer(script, args, timeout):
        write_json(args[3], {"item": {"ok": True}})
    monkeypatch.setattr(export, "run_blender", answer)
    jobs = group_of_two(tmp_path)
    spec, plain = stage(tmp_path)
    assert spec["bones"] == [*BODY.bones, *FOLLOWERS] and spec["blend"].endswith("/mannequin.blend")
    assert plain["q_local"].shape == (2, 40, 41, 4)

    given = bend(jobs[0])
    spec, got = stage(tmp_path)
    assert spec["bones"] == [*FULL.bones, *FOLLOWERS] and spec["blend"].endswith("/mannequin_hands.blend")
    assert got["q_local"].shape == (2, 40, 71, 4) and got["heads"].shape == (2, 40, 71, 3)
    assert np.array_equal(got["q_local"][:, :, OTHERS], plain["q_local"][:, :, OTHERS])
    assert np.array_equal(got["hips_loc"], plain["hips_loc"])
    assert np.array_equal(got["q_local"][:, :, TAIL], plain["q_local"][:, :, TAIL])
    as_given(got["q_local"][0][:, :56], plain["q_local"][0][:, :26], given)
    assert np.array_equal(got["q_local"][1][:, :26], plain["q_local"][1][:, :26])
    assert np.array_equal(got["q_local"][1][:, ELBOWS], plain["q_local"][1][:, ELBOWS])
    assert (got["q_local"][1][:, 26:56] == [1, 0, 0, 0]).all()

    bend(jobs[1], frames=39)
    with pytest.raises(ValueError):
        people.stage_step({"folder": str(tmp_path), "selection": {"done": [0, 1]}}, lambda *args, **details: None)


def test_tidying_a_finished_person_keeps_the_fingers(tmp_path):
    job = moving_job(tmp_path, 3)
    bend(job)
    job.path("m3", "solve-log.json").write_text("{}")
    flow.tidy(tmp_path)
    assert sorted(p.name for p in job.path("m3").iterdir()) == ["fingers.json", "fingers.npz", "refined.json", "refined.npz"]


# ---- a real Blender --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_blender():
    try:
        found = subprocess.run([export.find_blender(), "--version"], capture_output=True, timeout=60).stdout
    except (export.BlenderError, OSError, subprocess.SubprocessError):
        found = b""
    version = re.match(rb"Blender (\d+)\.(\d+)", found)
    if not version or tuple(map(int, version.groups())) < (5, 1):
        pytest.skip("needs Blender 5.1 or later")


LOOK = '''
import json, sys
import bpy
name, result = sys.argv[-3], sys.argv[-1]
if name.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=name, load_ui=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=name, use_anim=True)
rig, = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
rows = lambda m: [list(r)[:3] for r in list(m)[:3]]
out = {"rest": {b.name: rows(b.matrix_local) for b in rig.data.bones}, "turned": [],
       "carry": sorted({o.vertex_groups[g.group].name for o in bpy.context.scene.objects if o.type == "MESH"
                        for v in o.data.vertices for g in v.groups if g.weight > 0})}
if rig.animation_data:                       # how far each bone is turned from its rest, whatever its own axes are
    first, last = map(round, rig.animation_data.action.frame_range)
    for f in range(first, last + 1):
        bpy.context.scene.frame_set(f)
        turn = (rig.matrix_world.to_3x3().normalized() @ b.matrix.to_3x3() @ b.bone.matrix_local.to_3x3().inverted()
                @ rig.matrix_world.to_3x3().normalized().inverted() for b in rig.pose.bones)
        out["turned"].append(dict(zip(rig.pose.bones.keys(), map(rows, turn))))
with open(result, "w", encoding="utf-8") as file:
    json.dump(out, file)
'''


def look(tmp_path, name):
    (tmp_path / "look.py").write_text(LOOK, encoding="utf-8")
    return export.run_blender(tmp_path / "look.py", [name, "--result", tmp_path / "look.json"])["result"]


@pytest.mark.parametrize("target", [BODY, FULL], ids=lambda target: target.name)
def test_the_bones_are_made_as_the_contract_says(tmp_path, real_blender, target):
    """Every bone of the file, how it lies at rest and that something hangs on it. Not on the ends, nor on the sword."""
    whole = sk.whole(target)
    seen = look(tmp_path, paths.ROOT / target.blend)
    assert seen["rest"].keys() == set(whole.bones) and list(whole.bones) == [*target.bones, *FOLLOWERS]
    # The ends of the bones are known to a micrometre. A thumb is three short bones that lie across all the axes: .004 degrees.
    off = np.abs([seen["rest"][name] - whole.rest_R[b] for b, name in enumerate(whole.bones)]).max((1, 2))
    assert all(off[b] < (1e-4 if "Thumb" in name else 1e-5) for b, name in enumerate(whole.bones))
    assert set(seen["carry"]) == set(whole.bones) - {"Sword", "HeadTop_End", "LeftToe_End", "RightToe_End"}


def test_a_real_blender_bakes_and_reads_back_bent_fingers(tmp_path, real_blender):
    job = moving_job(tmp_path)
    bend(job)
    baked = export.bake(job)                                                     # reads both files back and checks them
    assert [item["bones"] for item in baked["verify"]["items"]] == [71, 71]
    assert all(item["ok"] and item["max_head_err_m"] < 1e-3 for item in baked["verify"]["items"])
    # Nothing hangs on the last joints, so where the heads are says nothing about how these are turned.
    q = read_npz(job.path("m5", "bake-root.npz"))["q_local"].astype(np.float64)
    whole = sk.whole(FULL)
    want = sk.world_mats_from_local(whole, q) @ np.swapaxes(whole.rest_R, -1, -2)
    seen = look(tmp_path, baked["files"]["root"])["turned"]
    assert np.allclose([[frame[name] for name in whole.bones] for frame in seen], want, rtol=0, atol=1e-3)
    assert export.bake(job)["skipped"]
    without(job)
    assert not export.bake(job)["skipped"]                                       # the body alone again


def test_a_real_blender_bakes_a_stage_where_one_of_two_has_fingers(tmp_path, real_blender):
    bend(group_of_two(tmp_path)[0])
    stage(tmp_path)
    checked = read_json(tmp_path / "group" / "stage-verify-result.json")["item"]
    assert checked["ok"] and checked["people"] == 2 and checked["max_head_err_m"] < 1e-3

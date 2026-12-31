# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Fingers from the picture to `m3/fingers.*`: reading the hands, solving them, and the steps around both. The people, the
pictures and the model are made up."""
from contextlib import nullcontext
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from motion import mhr_table, models, steps
from motion.backends import body, fingers as reading, local, pipeline, tracking
from motion.backends.glance import Glance
from motion.core import rot as R, skeleton as sk
from motion.io import read_json, read_npz, sha256_file, write_json, write_npz
from motion.m3 import fingers
from motion.m5 import export, mapping
from test_device import Tensor
from test_group import refined_for
from test_steps import Said, small_job

BODY, FULL = sk.load_target("mannequin26"), sk.load_target("mannequin56")
NAMES, PARENTS = mhr_table.load()
AT = {name: i for i, name in enumerate(NAMES)}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def turns(rng, shape, size):
    return R.mat_from_quat(R.quat_from_axis_angle(rng.normal(size=(*shape, 3)), np.radians(size) * rng.uniform(.5, 1, shape)))


def about(axis, degrees):
    """Rotations about one axis, one for each angle."""
    degrees = np.asarray(degrees, float)
    axis = np.broadcast_to(np.asarray(axis, float), (*degrees.shape, 3))
    return R.mat_from_quat(R.quat_from_axis_angle(axis, np.radians(degrees)))


# ---- a person who is made up -----------------------------------------------------------------------------------------
def made_up_rig():
    """The joints of MHR on a person with the arms half down, in metres (+X left, +Y up, +Z front). As in the real one, the
    axes of a joint say nothing about the bone."""
    place = {"root": (0, .95, 0), "c_spine0": (0, 1., 0), "c_spine1": (0, 1.1, .01), "c_spine2": (0, 1.2, .01),
             "c_spine3": (0, 1.3, 0), "c_neck": (0, 1.48, 0), "c_head": (0, 1.58, .02), "c_head_null": (0, 1.76, .02)}
    for k, side in (("l", 1), ("r", -1)):
        arm, front = np.array([.8, -.6, 0]), np.array([0, 0, 1.])
        limbs = {"upleg": (.09, .9, 0), "lowleg": (.1, .5, .01), "foot": (.1, .08, 0), "ball": (.11, .02, .14),
                 "clavicle": (.03, 1.42, 0), "uparm": (.17, 1.42, 0), "lowarm": np.array([.17, 1.42, 0]) + .28 * arm,
                 "wrist": np.array([.17, 1.42, 0]) + .53 * arm}
        for j, finger in enumerate(FINGERS[1:]):
            for i, name in enumerate(("1", "2", "3", "_null")):
                limbs[finger + name] = limbs["wrist"] + (.09 + .03 * i) * arm + (.03 - .02 * j) * front - (0, .004 * i, 0)
        for i, name in enumerate("0123"):
            limbs["thumb" + name] = limbs["wrist"] + (.01 + .02 * i) * arm + (.015 + .02 * i) * front - (0, .01 * i, 0)
        limbs["thumb_null"] = limbs["thumb3"] + .02 * arm + .015 * front
        place |= {f"{k}_{name}": np.array(p) * (side, 1, 1) for name, p in limbs.items()}
    rest = np.zeros((len(NAMES), 3))
    for i, (name, parent) in enumerate(zip(NAMES, PARENTS)):
        rest[i] = place.get(name, rest[parent] - (0, .001, 0) if i else 0)
    return mapping.Rig(tuple(NAMES), np.array(PARENTS), rest, turns(np.random.default_rng(5), (len(NAMES),), 170))


RIG = made_up_rig()
LINK = fingers.Link(RIG)


class Shot:
    """`n` frames of a person whose arms swing while both hands turn and bend, and what the two decoders would say.

    The hands are bent as MHR bends them. So what the bones have to show (`aim`, `palm`) comes from the joints alone."""

    def __init__(self, n, fps=30, seed=0, body_sees=0.):
        rng, t = np.random.default_rng(seed), np.arange(n) / fps
        wave = lambda size: size * np.sin(rng.uniform(0, 6) + rng.uniform(1, 2) * t)      # degrees, at most 2 * size a second
        self.fps, self.n = fps, n
        camera = turns(rng, (), 60)
        self.refined = refined_for(BODY, n)
        self.refined["T_wc"] = np.tile(np.block([[camera, np.array([[1.], [2], [3]])], [np.zeros((1, 3)), 1]]), (n, 1, 1))
        local = np.tile(np.eye(3), (n, 26, 1, 1))
        for name in ("LeftArm", "LeftForeArm", "RightArm", "RightForeArm"):
            local[:, BODY.i(name)] = about(rng.normal(size=3), wave(30))
        world = R.mat_from_quat(sk.world_from_local(BODY, R.quat_from_mat(local)))
        self.raw = {"valid": np.ones(n, bool), "joint_rot_c": np.tile(np.eye(3), (n, 127, 1, 1)), "kp70_2d": np.zeros((n, 70, 2))}
        self.hands = {"read": np.ones((n, 2), bool), "rot": np.zeros((n, 2, 23, 3, 3)), "kp": np.zeros((n, 2, 21, 2)),
                      "cut": np.full((n, 2), .4), "size": np.full((n, 2), 100.)}
        self.mask = np.zeros((240, 320), bool)
        self.mask[30:200, 40:280] = True
        self.world, self.aim, self.palm = [], [], []
        for s, k in enumerate("lr"):
            wrist = AT[k + "_wrist"]
            joint = {wrist: turns(rng, (), 90) @ about(rng.normal(size=3), wave(30)) @ RIG.rest_rot[wrist]}      # of MHR
            for j in range(wrist + 1, wrist + 23):
                joint[j] = joint[PARENTS[j]] @ RIG.rest_rot[PARENTS[j]].T @ about(rng.normal(size=3), wave(35)) @ RIG.rest_rot[j]
            joints = np.stack(list(joint.values()), 1)
            self.raw["joint_rot_c"][:, wrist:wrist + 23] = mapping.F @ about((1, 0, 0), body_sees) @ joints
            self.hands["rot"][:, s] = (np.diag([1, -1, -1]) if k == "l" else np.eye(3)) @ joints     # of the mirrored picture
            self.hands["kp"][:, s] = (100 + 100 * s, 100) + rng.uniform(-25, 25, (21, 2))
            self.raw["kp70_2d"][:, 62 if k == "l" else 41] = self.hands["kp"][:, s, 20]
            to_world = camera @ mapping.F
            hand = LINK.hand[s]
            world[:, hand] = to_world @ about((1, 0, 0), body_sees) @ joints[:, 0] @ LINK.body.Q[hand]
            seen = lambda a, b: np.stack([to_world @ (m @ RIG.rest_rot[a].T @ (RIG.rest_pos_m[b] - RIG.rest_pos_m[a])) for m in joint[a]])
            self.aim.append(np.stack([seen(AT[f"{k}_{f}{i}"], AT[f"{k}_{f}{i + 1 if i < 3 else '_null'}"])
                                      for f in FINGERS for i in (1, 2, 3)], 1))
            across = RIG.rest_pos_m[AT[k + "_index1"]] - RIG.rest_pos_m[AT[k + "_pinky1"]]
            along = RIG.rest_pos_m[AT[k + "_middle1"]] - RIG.rest_pos_m[wrist]
            self.palm.append(np.stack([to_world @ m @ RIG.rest_rot[wrist].T @ np.stack([along, np.cross(along, across)], 1)
                                       for m in joint[wrist]]))
        self.refined["rot_w"] = R.quat_from_mat(world)

    def solve(self):
        frames = steps.hand_frames(self.n, self.fps)
        found = fingers.solve(self.raw, self.hands, self.refined, ((i, self.mask) for i in frames), self.fps, LINK)
        for name, shape in (("hand_local", (self.n, 2, 4)), ("finger_local", (self.n, 30, 4))):
            assert found[name].shape == shape and np.isfinite(found[name]).all()
            assert np.allclose(np.linalg.norm(found[name], axis=-1), 1)
        assert found["ok"].shape == (self.n, 2) and found["ok"].dtype == bool
        return found

    def off(self, found, s):
        """Degrees between the bones of a side and the joints they follow, `[N,16]`: the palm, then the fingers."""
        q = np.concatenate([sk.local_from_world(BODY, self.refined["rot_w"]), found["finger_local"]], 1)
        q[:, LINK.hand] = found["hand_local"]
        world = R.mat_from_quat(sk.world_from_local(FULL, q))
        name = ("Left", "Right")[s] + "Hand"
        head = lambda bone: FULL.rest_head[FULL.i(name + bone)]
        along = head("Middle1") - FULL.rest_head[FULL.i(name)]
        flat = np.stack([along, np.cross(along, head("Index1") - head("Pinky1"))], 1)
        palm = world[:, FULL.i(name)] @ FULL.rest_R[FULL.i(name)].T @ flat
        bones = [FULL.i(f"{name}{f.title()}{i}") for f in FINGERS for i in (1, 2, 3)]
        unit = lambda v, axis: v / np.linalg.norm(v, axis=axis, keepdims=True)
        angle = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        turned = angle(*(np.swapaxes(unit(p, 1), 1, 2) for p in (palm, self.palm[s]))).max(1)
        return np.c_[turned, angle(world[..., 1][:, bones], unit(self.aim[s], -1))]


def turned(q):
    """The most degrees that anything turns from one frame to the next."""
    return fingers.degrees(q[1:], q[:-1]).max()


# ---- the solve -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("s", [0, 1], ids=["left", "right"])
def test_the_bones_point_where_the_joints_of_the_hand_do(s):
    for seed in range(3):
        still = Shot(6, seed=seed)                             # so short that nothing is smoothed
        found = still.solve()
        assert found["ok"].all() and still.off(found, s).max() < 1e-3
        moving = Shot(60, seed=seed)
        found = moving.solve()
        assert found["ok"].all() and moving.off(found, s).max() < 3
        assert turned(found["hand_local"][:, s]) > .5          # it did move


@pytest.mark.parametrize("s", [0, 1], ids=["left", "right"])
def test_known_turns_of_the_hand_and_the_fingers_come_back(s):
    """The other way round: from the bones to what the decoder has to say, and through the solve to the same bones."""
    shot, rng = Shot(6), np.random.default_rng(7)
    hand = turns(rng, (), 60) @ about((0, 1, 0), 4 * np.arange(6))
    given = R.quat_from_mat(turns(rng, (15,), 50) @ about((1, 0, 0), 3 * np.arange(6))[:, None])
    fore = R.mat_from_quat(shot.refined["rot_w"][:, LINK.fore[s]])
    wrist = np.swapaxes(shot.refined["T_wc"][:, :3, :3] @ mapping.F, 1, 2) @ fore @ FULL.rest_rel[LINK.hand[s]] @ hand @ LINK.Qh[s].T
    joints = np.tile(np.eye(3), (6, 22, 1, 1))
    world = {LINK.hand[s]: np.tile(LINK.Qh[s], (6, 1, 1))}
    for i, (bone, joint) in enumerate(zip(LINK.bones[s], LINK.joint[s])):
        world[bone] = world[FULL.parent[bone]] @ FULL.rest_rel[bone] @ R.mat_from_quat(given[:, i])
        joints[:, joint] = world[bone] @ LINK.Q[s][i].T
    rot = np.concatenate([wrist[:, None], wrist[:, None] @ joints], 1)
    shot.hands["rot"][:, s] = np.diag([1, -1, -1]) @ rot if s == 0 else rot
    shot.raw["joint_rot_c"][:, (78, 42)[s]] = mapping.F @ wrist
    found = shot.solve()
    assert found["ok"].all()
    assert fingers.degrees(found["hand_local"][:, s], R.quat_from_mat(hand)).max() < 1e-3
    assert fingers.degrees(found["finger_local"][:, 15 * s:15 * s + 15], given).max() < 1e-3


def spoil(shot, at, how, s=1):
    h = shot.hands
    if how == "turned":
        h["rot"][at, s] = about((1, 0, 0), 70) @ h["rot"][at, s]
    elif how == "bent":
        h["rot"][at, s, 1:] = about((0, 0, 1), 90) @ h["rot"][at, s, 1:]
    elif how == "against the body":
        h["rot"][:, s] = about((1, 0, 0), 100) @ h["rot"][:, s]
    elif how == "another hand":
        h["kp"][at, s] += (0, 40)
    elif how == "beside the person":
        shot.mask[:, 170:] = False
    elif how == "cut off":
        h["cut"][at, s] = .7
    elif how == "small":
        h["size"][at, s] = 50
    elif how == "body lost":
        shot.raw["valid"][at] = False
        shot.raw["joint_rot_c"][at] = 0
    elif how == "unread":
        h["read"][at, s] = False
        for name in ("rot", "kp", "cut", "size"):
            h[name][at, s] = 0


@pytest.mark.parametrize("at", [[25], [25, 26]], ids=["one", "two"])
@pytest.mark.parametrize("how", ["turned", "bent", "another hand", "cut off", "small", "body lost", "unread"])
def test_a_reading_that_cannot_be_right_is_joined_from_both_sides(at, how):
    shot = Shot(60)
    spoil(shot, at, how)
    found = shot.solve()
    assert np.flatnonzero(~found["ok"][:, 1]).tolist() == at
    assert found["ok"][:, 0].all() or how == "body lost"
    assert shot.off(found, 1).max() < 4


@pytest.mark.parametrize("how", ["against the body", "beside the person"])
def test_a_hand_that_is_always_wrong_leaves_the_one_that_the_body_saw(how):
    shot = Shot(60)
    spoil(shot, None, how)
    found = shot.solve()
    assert not found["ok"][:, 1].any() and found["ok"][:, 0].all() and shot.off(found, 1).max() < 4


def test_a_few_readings_alone_are_not_believed():
    shot = Shot(60)
    spoil(shot, [i for i in range(60) if not 30 <= i < 34], "unread")
    assert not shot.solve()["ok"][:, 1].any()
    shot = Shot(60)
    spoil(shot, [i for i in range(60) if not 30 <= i < 35], "unread")
    assert np.flatnonzero(shot.solve()["ok"][:, 1]).tolist() == [30, 31, 32, 33, 34]


def test_a_short_gap_is_joined_and_a_long_one_goes_over_to_the_hand_of_the_body():
    # Here the body decoder sees both hands turned by 40 degrees.
    short, long = Shot(90, body_sees=40.), Shot(90, body_sees=40.)
    spoil(short, range(40, 50), "unread")
    spoil(long, range(40, 51), "unread")
    assert short.off(short.solve(), 1).max() < 6               # nothing of the 40 degrees
    assert long.off(long.solve(), 1)[45, 0] > 20
    spoil(long, range(51, 60), "unread")
    assert long.off(long.solve(), 1)[50, 0] == pytest.approx(40, abs=3)
    calm = turned(Shot(90, body_sees=40.).solve()["hand_local"][:, 1])
    for shot in (short, long):
        found = shot.solve()
        assert turned(found["hand_local"][:, 1]) < calm + 12   # 40 degrees in the six frames of .2 s, and no leap
        assert turned(found["finger_local"][:, 15:]) < 6
        assert found["ok"][:, 0].all()


@pytest.mark.parametrize("n,fps", [(90, 30), (120, 60), (121, 60), (1, 30), (2, 60), (3, 30), (6, 30), (6, 60), (13, 60)])
@pytest.mark.parametrize("gap", ["none", "front", "end", "both ends", "everything"])
def test_any_length_and_any_gap_gives_whole_rotations(n, fps, gap):
    shot = Shot(n, fps, body_sees=20.)
    third = n // 3
    spoil(shot, {"none": [], "front": range(third), "end": range(n - third, n), "everything": range(n),
                 "both ends": [*range(third), *range(n - third, n)]}[gap], "unread")
    found = shot.solve()
    for s in (0, 1):                                           # five readings in a row are the fewest at both rates
        assert found["ok"][:, s].any() == (shot.hands["read"][steps.hand_frames(n, fps), s].sum() >= 5)
    if n > 1:
        assert turned(found["hand_local"][:, 1]) < 12 and turned(found["finger_local"]) < 8
    if gap == "everything" and n > 80:
        assert np.abs(shot.off(found, 1)[:, 0] - 20).max() < 3                   # the hand that the body saw


def test_above_40_fps_the_frames_between_are_read_from_their_neighbours():
    shot = Shot(121, 60)
    for name in ("read", "rot", "kp", "cut", "size"):
        shot.hands[name][1::2] = 0
    found = shot.solve()
    assert found["ok"].all() and shot.off(found, 0).max() < 3 and shot.off(found, 1).max() < 3
    spoil(shot, [40], "unread")
    assert np.flatnonzero(~shot.solve()["ok"][:, 1]).tolist() == [39, 40, 41]


def solved_job(tmp_path, shot):
    """A job whose body is solved and whose hands are read."""
    job = small_job(tmp_path, shot.n, (320, 240))
    job.path("m1").mkdir()
    job.path("m1/masks.npz").write_bytes(tracking.pack_masks(np.tile(shot.mask, (shot.n, 1, 1))))
    write_npz(job.path("m2", "raw-sam3dbody.npz"), **shot.raw)
    write_npz(job.path("m2", "raw-hands.npz"), **shot.hands)
    write_npz(job.path("m3", "refined.npz"), **shot.refined)
    write_json(job.path("m3", "refined.json"), {"schema": "refined/1", "camera": {"f": 50., "cx": 24., "cy": 20.}, "issues": []})
    return job


def test_the_files_are_what_the_bake_asks_for(tmp_path, monkeypatch):
    monkeypatch.setattr(mapping, "load_rig", lambda: RIG)
    shot = Shot(60)
    spoil(shot, [0, 1], "unread", 0)
    spoil(shot, [*range(20, 40), 59], "unread")
    job = solved_job(tmp_path, shot)
    masks = tracking.masks_at(job.path("m1/masks.npz"), steps.hand_frames(60, 30))
    assert fingers.write(job, masks) == [.967, .65]
    told = read_json(job.path("m3/fingers.json"))
    assert told == {"schema": "fingers/1", "frames": 60, "bones": list(FULL.bones[26:]), "read": [.967, .65],
                    "refined_sha256": sha256_file(job.path("m3/refined.npz")), "unread": {"L": [[0, 1]], "R": [[20, 39], [59, 59]]}}
    want, got = shot.solve(), export.load_refined(job).fingers
    assert all(np.allclose(got[k], want[k], atol=1e-4) for k in want)
    fingers.remove(job)
    fingers.remove(job)
    assert not list(job.path("m3").glob("fingers.*")) and export.load_refined(job).fingers is None


# ---- reading ---------------------------------------------------------------------------------------------------------
WIDTH, HEIGHT = 320, 240


def hand_box(i, s):
    """Where the body decoder says a hand is. That on the left of the person is on the right of the picture."""
    x, y = (200 + i % 7, 60) if s == 0 else (30 + i % 5, 100)
    return x, y, x + 90, y + 80


def picture(i):
    """The number of the frame, and on each hand a thumb and a little finger. A right hand has its thumb on the right here."""
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[0, 0] = image[0, -1] = i
    for s in (0, 1):
        x0, y0, x1, y1 = hand_box(i, s)
        thumb, little = (x0 + 25, x1 - 25) if s == 0 else (x1 - 25, x0 + 25)
        image[y0 + 40, thumb], image[y0 + 40, little] = 200, 100
    return image


class Size(Tensor):
    def reshape(self, *shape):
        return self.numbers.reshape(*shape)


class Hands:
    """SAM 3D Body as far as its hand decoder goes. It knows right hands and finds them in the box that it is given."""

    def __init__(self):
        self.head_pose_hand = SimpleNamespace(mhr=lambda *values: values, to=lambda device: self.moved.append(device))
        self.head_camera_hand = SimpleNamespace(to=lambda device: self.moved.append(device))
        self.head_pose = None
        self.moved, self.read, self.stop, self.value = [], [], None, 1.

    def named_children(self):
        return [(name, layer) for name, layer in vars(self).items() if name.startswith("head_")]

    def _initialize_batch(self, batch):
        assert batch["img"].place == "mps"

    def prepare(self, image, transform, boxes, *, cam_int):
        assert transform == "for hands" and len(boxes) == 1 and cam_int.numbers.shape == (1, 3, 3)
        size = boxes[:, 2:] - boxes[:, :2]
        return {"img": Tensor(image), "bbox": Tensor(boxes.astype(np.float32)),
                "bbox_scale": Size([[np.float32(size.max())] * 2]), "orig_bbox_scale": Tensor(size)}     # this one as it came

    def forward_step(self, batch, decoder_type):
        assert decoder_type == "hand"
        image, (x0, y0, x1, y1) = batch["img"].numbers, batch["bbox"].numbers[0]
        frame = int(image[0, 0, 0])
        if frame == self.stop:
            raise KeyboardInterrupt
        self.read.append(frame)
        spots = [np.argwhere(image[..., 0] == value)[:, ::-1] for value in (200, 100)]
        inside = [p[(p > (x0, y0)).all(1) & (p < (x1, y1)).all(1)] for p in spots]
        assert [len(p) for p in inside] == [1, 1], "the hand is not in the box"
        (thumb,), (little,) = inside
        assert thumb[0] > little[0], "this is no right hand"
        assert thumb[0] + little[0] == pytest.approx(x0 + x1), "the box is beside the hand"
        points = np.full((70, 2), -1.)
        points[21:42] = np.linspace(thumb, little, 21)
        crop = np.zeros((70, 2))
        crop[3] = (.1, -.45)
        return {"mhr_hand": {"pred_keypoints_2d": Tensor(points[None], "mps"),
                             "pred_keypoints_2d_cropped": Tensor(crop[None], "mps"),
                             "joint_global_rots": Tensor(np.arange(127.)[None, :, None, None] * np.ones((3, 3)) * self.value, "mps")}}


class Read:
    """A job whose person was followed, and a body program in which only the two decoders are made up."""

    def __init__(self, tmp_path, monkeypatch, n=45, fps=30, nobody=(), small=()):
        self.n, self.folder, self.said = n, tmp_path, Said()
        self.job = small_job(tmp_path, n, (WIDTH, HEIGHT))
        clip = read_json(self.job.path("clip.json"))
        write_json(self.job.path("clip.json"), clip | {"fps": {"num": fps, "den": 1}})
        masks = self.job.path("m1", "masks.npz")
        masks.parent.mkdir()
        masks.write_bytes(tracking.pack_masks(np.tile(np.pad(np.ones((200, 280), bool), 20), (n, 1, 1))))
        write_json(self.job.path("m1/track.json"), {
            "clip": clip["clip_sha256"], "selection": {}, "lost": [], "masks_sha256": models.digest(masks),
            "frames": [{"box": None if i in nobody else [1, 1, 9, 9]} for i in range(n)]})
        self.model, self.opened, self.posed = Hands(), 0, []

        def infer_frame(bundle, torch, rgb, box, mask, K, device):
            i = int(rgb[0, 0, 0])
            self.posed.append(i)
            boxes = np.array([hand_box(i, 0), hand_box(i, 1)], np.float32)
            if i in small:
                boxes[0, 2:] = boxes[0, :2] + 63               # 50.4 once it is cut tighter
            return {k: np.full(s, i, np.float32) for k, s in body.SHAPES.items()} | {"hand_box": boxes}

        def load_model(torch, dtype, device):
            self.opened += 1
            self.told = self.said[-1:]                         # what the page shows while this takes minutes

            def move(batch, device):
                assert not [k for k, v in batch.items() if v.numbers.dtype == np.float64], "Metal has no FP64"
                return {k: v.to(device) for k, v in batch.items()}

            return (self.model, SimpleNamespace(transform_hand="for hands"), self.model.prepare, move), 0

        monkeypatch.setattr(body, "checked_sources", lambda *a: None)
        monkeypatch.setattr(body, "check_file", lambda name: None)
        monkeypatch.setattr(body, "infer_frame", infer_frame)
        monkeypatch.setattr(body, "load_model", load_model)
        for module in (body, reading):
            monkeypatch.setattr(module, "iter_frames", lambda job: map(picture, range(n)))
        self.torch = SimpleNamespace(Tensor=Tensor, from_numpy=Tensor, no_grad=nullcontext)

    def run(self, on=True):
        self.said.clear(), self.model.read.clear(), self.posed.clear()
        self.opened = 0
        request = {"folder": str(self.folder), "selection": {"fingers": True} if on else {}}
        return body.run(self.job, request, self.said, self.torch, "fp32", "mps")

    def found(self):
        return read_npz(self.job.path("m2/raw-hands.npz"))


def test_each_hand_is_read_as_a_right_one_and_lands_where_it_was(tmp_path, monkeypatch):
    shot = Read(tmp_path, monkeypatch, 25, nobody=(3, 4), small=(6,))
    report, found = shot.run(), shot.found()
    wanted = [i for i in range(25) if i not in (3, 4)]
    assert shot.opened == 1 and report["hands_read"] == 2 * 23 - 1
    assert shot.model.read == [i for i in wanted for _ in range(1 if i == 6 else 2)]              # one at a time
    assert {k: (v.shape, v.dtype) for k, v in found.items()} == {
        "read": ((25, 2), np.bool_), "rot": ((25, 2, 23, 3, 3), np.float32), "kp": ((25, 2, 21, 2), np.float32),
        "cut": ((25, 2), np.float32), "size": ((25, 2), np.float32)}
    assert np.argwhere(~found["read"]).tolist() == [[3, 0], [3, 1], [4, 0], [4, 1], [6, 0]]
    assert all((found[name][~found["read"]] == 0).all() for name in ("rot", "kp", "cut", "size"))
    for i, s in np.argwhere(found["read"]):
        x0, y0, x1, _ = hand_box(i, s)
        ends = [(x0 + 25, y0 + 40), (x1 - 25, y0 + 40)]
        assert np.allclose(found["kp"][i, s], np.linspace(*(ends if s == 0 else ends[::-1]), 21), atol=1e-3)
        assert np.allclose(found["rot"][i, s, :, 0, 0], np.arange(42, 65))
        assert found["cut"][i, s] == pytest.approx(.45) and found["size"][i, s] == pytest.approx(72)      # 90 * .8

    assert shot.said.order() == ["pose", "hands"] and shot.said.counts("hands") == [(i, 23) for i in range(24)]
    said = [e for e in shot.said if e["step"] == "hands"]
    assert all((e["done"], e["total"]) == (25, 25) and "film" not in e and "reused" not in e for e in said)
    assert "now" not in said[0] and [e["now"]["frame"] for e in said[1:]] == wanted
    person, = said[wanted.index(6) + 1]["now"]["people"]
    left, right = person["hands"]
    x0, y0, x1, _ = hand_box(6, 1)
    assert left is None and len(right) == 21 and len(person["outline"]) > 3
    assert right[0] == pytest.approx([(x1 - 25 + .5) / WIDTH, (y0 + 40 + .5) / HEIGHT], abs=1e-3)


def test_above_40_fps_every_second_frame_is_read(tmp_path, monkeypatch):
    shot = Read(tmp_path, monkeypatch, 45, fps=60, nobody=(4, 5))
    shot.run()
    wanted = [i for i in range(0, 45, 2) if i != 4]
    assert np.flatnonzero(shot.found()["read"].all(1)).tolist() == wanted
    assert not shot.found()["read"][1::2].any() and shot.said.counts("hands")[-1] == (len(wanted), len(wanted))
    assert [list(steps.hand_frames(5, fps)) for fps in (30, 40, 41, 59.94)] == [[0, 1, 2, 3, 4]] * 2 + [[0, 2, 4]] * 2


def test_reading_goes_on_where_it_was_stopped(tmp_path, monkeypatch):
    shot = Read(tmp_path, monkeypatch)
    shot.model.stop = 27
    with pytest.raises(KeyboardInterrupt):
        shot.run()
    assert len(shot.posed) == 45 and not shot.job.path("m2/raw-hands.npz").exists()
    shot.model.stop = None
    shot.run()
    whole = shot.found()
    assert whole["read"].all() and not shot.posed and sorted(set(shot.model.read)) == list(range(20, 45))
    # All of the poses were read back, so the model is opened now, and the page says for which step.
    assert shot.opened == 1 and (shot.told[0]["step"], shot.told[0]["count"]) == ("hands", [20, 45])
    assert shot.said.counts("hands") == [(0, 45), *((i, 45) for i in range(20, 46))]
    assert all(e.get("reused") for e in shot.said if e["step"] == "hands" and e["count"][0])
    # With everything there no model is needed, and one word says so.
    shot.run()
    assert shot.opened == 0 and shot.said.counts("hands") == [(20, 45), (40, 45), (45, 45)] and shot.said[-1]["reused"]
    assert all(np.array_equal(shot.found()[k], whole[k]) for k in whole)
    # A broken part is read again, and no other.
    part = shot.job.path("m2/parts-hands/00020.npz")
    for data in (b"broken", None):
        part.write_bytes(data) if data else part.unlink()
        shot.run()
        assert shot.opened == 1 and sorted(set(shot.model.read)) == list(range(20, 40))
        assert all(np.array_equal(shot.found()[k], whole[k]) for k in whole)


def test_what_the_hands_depend_on_is_in_the_key_of_their_parts(tmp_path, monkeypatch):
    keys = {reading.part_key("a", 1), reading.part_key("b", 1), reading.part_key("a", 2)}
    monkeypatch.setattr(reading, "SCALE", .9)
    assert len(keys | {reading.part_key("a", 1)}) == 4
    monkeypatch.undo()
    shot = Read(tmp_path, monkeypatch, 5)
    shot.run()
    write_npz(shot.job.path("m2/parts-hands/00000.npz"), **shot.found())         # not what its record says
    shot.run()
    assert shot.opened == 1 and (shot.told[0]["step"], shot.told[0]["count"]) == ("hands", [0, 5])
    monkeypatch.setitem(body.OPTIONS, "revision", 99)                            # other poses have other boxes
    shot.run()
    assert len(shot.posed) == 5 and len(shot.model.read) == 10


def test_a_number_that_is_none_stops_the_program(tmp_path, monkeypatch):
    shot = Read(tmp_path, monkeypatch, 5)
    shot.model.value = np.nan
    with pytest.raises(FloatingPointError, match="rot"):
        shot.run()
    assert not list(shot.job.path("m2/parts-hands").glob("*"))


@pytest.mark.parametrize("device,skeleton", [("cuda", "cuda"), ("mps", "cpu")])
def test_on_a_mac_the_skeleton_of_the_hands_stays_on_the_processor(device, skeleton):
    model, seen = Hands(), []
    model.head_pose_hand.mhr = lambda value: seen.append(value.place) or (value,)
    reading.bring_hands(None, model, device)
    back, = model.head_pose_hand.mhr(Tensor([1.], device))
    assert seen == [skeleton] and back.place == device and model.moved == [device] * 2


def test_a_person_of_several_shows_the_hands_in_the_whole_picture(tmp_path):
    write_json(tmp_path / "clip.json", {"width": 400, "height": 600, "place": {"origins": [[.5, .25], [.6, .25]], "size": [.2, .5]}})
    glance = Glance(tmp_path, 2, "joints")
    told = glance.hands(1, [None, np.array([[0, 0], [.5, 1]])], np.zeros((1, 2)))
    assert told == {"now": {"frame": 1, "people": [{"hands": [None, [[.6, .25], [.7, .75]]], "outline": [[.6, .25]]}]}}
    write_json(tmp_path / "clip.json", {"width": 400, "height": 600})
    folder = tmp_path / "people" / "p1"
    folder.mkdir(parents=True)
    write_json(folder / "clip.json", {"width": 400, "height": 600})              # cut before its place was kept
    assert Glance(folder, 2, "joints").hands(1, [None, None]) == {}


# ---- on and off again ------------------------------------------------------------------------------------------------
class Stop(Exception):
    pass


def test_fingers_go_on_and_off_without_following_or_posing_again(tmp_path, monkeypatch):
    shot, person = Read(tmp_path, monkeypatch, 24), Shot(24)
    job = shot.job
    write_json(job.path("m1/prompt.json"), {"frame": 0})
    pick = {"frame": 0, "point": [.5, .5]}
    assert tracking.cached_tracking(job, pick, "fp32", "v") is None
    job.stage_end("m1.track", [job.path("m1/track.json"), job.path("m1/masks.npz")], sha256=models.digest(job.path("m1/track.json")))
    assert tracking.cached_tracking(job, pick | {"fingers": True}, "fp32", "v") is not None
    assert tracking.cached_tracking(job, pick, "fp32", "v") is not None

    def solve(job):
        write_npz(job.path("m3", "refined.npz"), **person.refined)
        write_json(job.path("m3", "refined.json"), {"schema": "refined/1", "camera": {"f": 50., "cx": 24., "cy": 20.}, "issues": []})

    def bake(job, name):
        inputs.append([export.write_bake_input(job, variant).read_bytes() + job.path("m5", f"bake-{variant}.npz").read_bytes()
                       for variant in ("root", "inplace")] + [export._bake_inputs(job, name, True)])
        raise Stop

    inputs = []
    monkeypatch.setattr(mapping, "load_rig", lambda: RIG)
    monkeypatch.setattr(pipeline, "draft", lambda job: {})
    monkeypatch.setattr(pipeline, "solve", solve)
    monkeypatch.setattr(pipeline, "read_face", lambda *a: 0)                         # see test_face_read.py
    monkeypatch.setattr(pipeline.export, "bake", bake)
    files = lambda: sorted(p.name for p in job.path("m3").glob("fingers.*"))
    for on, posed, read in ((False, 24, 0), (True, 0, 48), (False, 0, 0), (True, 0, 0)):
        shot.run(on)
        assert (len(shot.posed), len(shot.model.read), shot.opened) == (posed, read, int(posed + read > 0))
        assert shot.said.order() == (["pose", "hands"] if on else ["pose"])
        with pytest.raises(Stop):
            pipeline.finish(job, {"folder": str(tmp_path), "selection": pick | ({"fingers": True} if on else {})}, Said())
        assert files() == (["fingers.json", "fingers.npz"] if on else [])
    assert inputs[0] == inputs[2] != inputs[1] == inputs[3]


@pytest.mark.parametrize("on", [False, True])
def test_the_report_of_a_finished_job_says_how_much_was_read(tmp_path, monkeypatch, on):
    monkeypatch.setattr(mapping, "load_rig", lambda: RIG)
    shot = Shot(24)
    spoil(shot, range(18, 24), "unread")
    job = solved_job(tmp_path, shot)
    write_json(job.path("m1/track.json"), {"lost": []})
    for name in ("terms.txt", "draft.json", "motion.fbx"):
        job.path("m2", name).write_bytes(b"{}")
    clip = read_json(job.path("clip.json"))
    write_json(job.path("m5", "verify.json"), {"items": [{"ok": True, "frames": 24, "key_count": 24, "fps": clip["fps"],
                                                          "max_head_err_m": 0.}] * 2})
    monkeypatch.setattr(pipeline, "draft", lambda job: {})
    monkeypatch.setattr(pipeline, "solve", lambda job: SimpleNamespace(meta={"issues": []}))
    monkeypatch.setattr(pipeline, "read_face", lambda *a: 0)                         # see test_face_read.py
    monkeypatch.setattr(pipeline.export, "bake", lambda job, name: {"files": {
        "verify": job.path("m5/verify.json"), "root": job.path("m2/motion.fbx"), "inplace": job.path("m2/motion.fbx")}})
    monkeypatch.setattr(pipeline.export, "checked_sidecars", lambda *a: [])
    pipeline.finish(job, {"folder": str(tmp_path), "run": "r", "selection": {"preview": False} | ({"fingers": True} if on else {})}, Said())
    report = read_json(tmp_path / "verified.json")
    assert report.get("fingers") == ([1., .75] if on else None)
    assert ("m3/fingers.npz" in report["preview_inputs"]) == on


@pytest.mark.parametrize("step,seen", [("pose", [6]), ("recheck", []), ("hands", [])])
def test_reading_the_hands_is_not_taken_for_a_slow_down(tmp_path, monkeypatch, step, seen):
    code = ("import json,sys,time,pathlib; r=json.load(sys.stdin); c=pathlib.Path(r['control'])\n"
            f"(c/'new').write_text(json.dumps({{'done':6,'total':6,'phase':None,'pid':1,'step':'{step}'}}))\n"
            "(c/'new').replace(c/'progress.json'); time.sleep(1)\n"
            "(c/'result.json').write_text('{\"frames\": 6}')")
    popen = local.subprocess.Popen
    monkeypatch.setattr(local.subprocess, "Popen", lambda args, **kw: popen([sys.executable, "-B", "-c", code], **kw))
    monkeypatch.setattr(local, "ROOT", tmp_path)
    monkeypatch.setattr(local, "shared_mib", lambda pid: None)
    observed = []
    monitor = SimpleNamespace(observe=lambda done, now, shared: observed.append(done), warn=False)
    said = Said()
    local.execute({"stage": "body", "folder": str(tmp_path), "monitor": monitor}, said, threading.Event(), 120)
    assert observed == seen and said.order() == [step]


def test_the_body_program_has_twice_the_time_with_fingers(tmp_path, monkeypatch):
    given = {}
    monkeypatch.setattr(local, "gpu_info", lambda: {"free": 9999})
    monkeypatch.setattr(local, "execute", lambda request, progress, cancel, limit: given.update({request["stage"]: limit}) or {})
    cancel = SimpleNamespace(is_set=lambda: False)
    times = []
    for selection in ({}, {"fingers": True}):
        for stage in ("track", "convert"):
            local.LocalBackend().process(stage, tmp_path, "run", selection, lambda *a, **k: None, cancel)
        times.append(dict(given))
    assert {name: times[1][name] / times[0][name] for name in given} == {
        "prompt": 1, "track": 1, "keypoints": 1, "body": 2, "finish": 1}

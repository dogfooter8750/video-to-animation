# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Regression coverage for shot selection, contacts, continuity and warnings."""
import numpy as np

from motion import scenes, sessions
from motion.backends import pressure, preview
from motion.core import rot as R, skeleton as sk
from motion.m3 import camera_motion, contacts, continuity
from motion.m3.solve import floor_warnings
from motion.web_media import interval


def test_caption_motion_needs_spread_out_still_anchors():
    room = np.column_stack((np.arange(32), np.linspace(15, 60, 32)))
    letters = np.column_stack((np.arange(60), np.full(60, 90)))
    start = np.vstack((room, letters))
    end = start.copy()
    end[len(room):, 0] += 6
    for points in camera_motion.reject_edge_motion(start, end, (100, 100)):
        np.testing.assert_array_equal(points, room)
    pan = camera_motion.reject_edge_motion(start, start + 4, (100, 100))
    np.testing.assert_array_equal(pan[1], start + 4)
    end[:len(room)] += 1
    assert len(camera_motion.reject_edge_motion(start, end, (100, 100))[0]) == len(start)


def test_preview_camera_keeps_hip_direction_and_original_export():
    transforms = np.tile(np.eye(4), (2, 1, 1))
    transforms[:, 2, 3] = [-.16, .7]
    roots = np.array([[.6, .2, 1.2]] * 2)
    assert floor_warnings(transforms, roots)[0]["range"] == [0, 0]
    out = preview.above_floor(transforms, roots)
    assert not floor_warnings(out, roots)
    assert transforms[0, 2, 3] < 0 < out[0, 2, 3]
    np.testing.assert_array_equal(out[1], transforms[1])
    def direction(view):
        ray = view[:3, :3].T @ (roots[0] - view[:3, 3])
        return ray / np.linalg.norm(ray)
    np.testing.assert_allclose(direction(out[0]), direction(transforms[0]), atol=1e-7)


def test_turn_bridge_respects_edits_and_fast_deliberate_spin():
    target = sk.load_target()
    n = 22
    q = R.quat_identity((n, target.n))
    q[:, 0] = R.quat_from_axis_angle([0, 0, 1], np.radians(16 * np.arange(n)))
    valid, locks = np.ones(n, bool), np.zeros(n, bool)
    assert not continuity.repair(target, q.copy(), valid, locks, 60)[1]
    bad = q.copy()
    bad[10, 0] = R.quat_identity()
    fixed, runs = continuity.repair(target, bad.copy(), valid, locks, 60)
    assert runs and abs(fixed[10, 0] @ q[10, 0]) > .999
    locks[10] = True
    assert not continuity.repair(target, bad.copy(), valid, locks, 60)[1]
    valid[10] = False
    locks[10] = False
    assert not continuity.repair(target, bad.copy(), valid, locks, 60)[1]


def test_settle_only_damps_slow_unlocked_samples():
    target = sk.load_target()
    n = 32
    q = R.quat_identity((n, target.n))
    valid, locks = np.ones(n, bool), np.zeros((n, 2), bool)
    root = np.zeros((n, 3))
    root[1::2, 2] += .01
    locks[10, 0] = True
    _, result = continuity.settle(target, q, root, 60, valid, locks)
    assert result[10, 2] == root[10, 2]
    assert np.abs(np.diff(result, n=2, axis=0)).sum() < .25 * np.abs(np.diff(root, n=2, axis=0)).sum()
    root[:, 0] = np.arange(n) * .2
    _, result = continuity.settle(target, q, root, 60, valid, locks)
    np.testing.assert_array_equal(result, root)


def _finish(target, q, root, locks, contacts=None, valid=None):
    if valid is None:
        valid = np.ones(len(root), bool)
    views = np.tile(np.eye(4), (len(root), 1, 1))
    views[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    return continuity.finish_motion(target, q, root, views, valid, locks, contacts or {}, 30, -.018)[:2]


def test_standing_depth_noise_keeps_visible_wave_and_quaternion_continuity():
    t = sk.load_target()
    n = 90
    q, root = sk.rest_pose(t, (n,))
    arm = t.i("LeftArm")
    hand = t.i("LeftHand")
    wave = .55 * np.sin(np.arange(n) * 2 * np.pi / n)
    q[:, arm] = R.quat_mul(R.quat_from_axis_angle([0, 1, 0], wave), q[:, arm])
    q[::2, arm] = R.quat_mul(R.quat_from_axis_angle([0, 0, 1], .08), q[::2, arm])
    q[1::2] *= -1
    before = sk.fk_heads(t, q, root)[:, hand]
    out, position = _finish(t, q, root, np.ones((n, 2), bool))
    after = sk.fk_heads(t, out, position)[:, hand]
    assert np.ptp(after[:, 2]) > .9 * np.ptp(before[:, 2])
    assert np.ptp(after[:, 1]) < .1 * np.ptp(before[:, 1])
    assert np.all((out[1:] * out[:-1]).sum(axis=-1) >= 0)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1, atol=1e-8)


def test_standing_filter_skips_clean_depth_motion_and_fast_gestures():
    t = sk.load_target()
    n = 60
    q, root = sk.rest_pose(t, (n,))
    locks = np.ones((n, 2), bool)
    arm = t.i("RightArm")
    axis = np.tile([0., 1., 0.], (n, 1))
    for freq, scale in ((1, .5), (3, 1.6)):
        angle = scale * np.sin(np.arange(n) * 2 * np.pi * freq / n)
        q[:, arm] = R.quat_mul(R.quat_from_axis_angle([0, 0, 1], angle), sk.rest_rot(t)[arm])
        assert not continuity._standing(t, sk.fk_heads(t, q, root), q, locks, axis, 30)


def test_circular_padding_needs_matching_visible_endpoints_and_rotations():
    t = sk.load_target()
    q, _ = sk.rest_pose(t, (60,))
    xy = np.zeros((60, 12, 2))
    xy[:, -2:, 1] = 300
    xy[-1, 4, 0] = 4
    assert continuity._matching_ends(q, xy)
    views = np.tile(np.eye(4), (60, 1, 1))
    views[:, 2, 3] = np.linspace(1, 1.03, 60)
    root = sk.rest_pose(t, (60,))[1]
    _, _, fixed = continuity._steady_pose(t, q, root, views, 30, xy)
    assert abs(fixed[0, 2, 3] - fixed[-1, 2, 3]) < .002
    assert views[0, 2, 3] == 1
    views[:, 0, 3] = np.linspace(0, 1, 60)
    _, _, moving = continuity._steady_pose(t, q, root, views, 30, xy)
    np.testing.assert_array_equal(moving, views)
    assert not continuity._matching_ends(q, None)
    xy[-1, 4, 0] = 50
    assert not continuity._matching_ends(q, xy)
    xy[-1, 4, 0] = 0
    q[-1, t.i("LeftArm")] *= -1  # A full turn can end on the other hemisphere.
    assert not continuity._matching_ends(q, xy)


def test_free_foot_damping_reduces_an_impulse_and_preserves_support_height():
    t = sk.load_target()
    q, root = sk.rest_pose(t, (30,))
    root[:, 2] -= .04
    for name, angle in (("LeftUpLeg", .31), ("LeftLeg", -.31)):
        idx = t.i(name)
        q[:, idx] = R.quat_mul(R.quat_from_axis_angle([1, 0, 0], angle), q[:, idx])
    root[14, 0] = .025
    old = sk.fk_heads(t, q, root)
    locks = np.zeros((30, 2), bool)
    locks[:, 1] = True
    continuity._ease_steps(t, q, old, locks)
    new = sk.fk_heads(t, q, root)
    toe = t.i("LeftToeBase")
    assert np.ptp(new[:, toe, 0]) < np.ptp(old[:, toe, 0])
    np.testing.assert_allclose(old[:, toe, 2], new[:, toe, 2], atol=1e-8)
    np.testing.assert_allclose(old[:, t.i("RightToeBase")], new[:, t.i("RightToeBase")])


def test_finish_joins_both_heel_edges_without_sliding_the_middle():
    t = sk.load_target()
    q, root = sk.rest_pose(t, (26,))
    locks = np.zeros((26, 2), bool)
    locks[6:20, 0] = True
    root[6:20, 0] += .024
    rows = {"L": [dict(start=6, end=19, point="heel", kind="planted", locked=True)]}
    out, pos = _finish(t, q, root, locks, rows)
    heel = sk.sole_points(t, out, sk.fk_heads(t, out, pos))["heel"][:, 0]
    assert np.max(np.linalg.norm(np.diff(heel, axis=0)[[5, 19]], axis=1)) <= .005
    np.testing.assert_array_equal(pos, root)
    np.testing.assert_allclose(out[10:16], q[10:16], atol=1e-8)


def test_finish_never_smooths_across_missing_observations():
    t = sk.load_target()
    q, root = sk.rest_pose(t, (24,))
    valid, locks = np.ones(24, bool), np.zeros((24, 2), bool)
    valid[12] = False
    root[13:, 0] += .12
    arm = t.i("LeftArm")
    q[13:, arm] = R.quat_mul(R.quat_from_axis_angle([0, 1, 0], .8), q[13:, arm])
    out, pos = _finish(t, q, root, locks, valid=valid)
    np.testing.assert_allclose(sk.fk_heads(t, out, pos), sk.fk_heads(t, q, root), atol=1e-8)


def test_jump_release_does_not_unpin_planted_feet_or_flat_shots():
    ground = np.ones((50, 2), bool)
    ground[15:35] = False
    planted = np.zeros_like(ground)
    box = np.tile([0., 0., 50., 100.], (50, 1))
    assert not contacts.flight_edges(ground, planted, box, 60).any()
    box[15:35, 3] -= 20
    box[[14, 35], 3] -= 3
    planted[35, 0] = True
    clear = contacts.flight_edges(ground, planted, box, 60)
    assert np.flatnonzero(clear).tolist() == [14]
    assert 0 < clear[14] <= .04


def test_scene_cut_on_same_background_but_neither_flash_nor_fast_motion():
    background = np.full((40, 80), 100, np.uint8)
    def person(x):
        image = background.copy()
        image[:, x:x+5] = 210
        return image
    from motion.m0_input import detect_cuts

    def transitions(frames):
        return scenes.scene_changes(frames)[1]

    shots = [person(5)] * 12 + [person(32)] * 12
    assert detect_cuts(iter(shots)) == [12]
    assert transitions(shots[:12] + [background] * 12) == []
    assert transitions(iter(shots)) == [12]
    shots[12] = person(5)
    shots[5] = person(60)
    assert transitions(iter(shots)) == [13]
    assert transitions(person(3*i) for i in range(24) for _ in range(2)) == []


def test_ranges_skip_title_split_at_600_and_preserve_boundaries():
    meta = {"seconds": 28.5, "fps": 60, "rate": "60"}
    rows = scenes.ranges([126, 286], 126, meta["seconds"], meta["fps"])
    assert rows[0] == {"start": 2.1, "end": 286/60}
    assert rows[-1]["end"] == meta["seconds"]
    assert len(rows) == 4
    assert all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
    assert all(interval(meta, **row) == row for row in rows)
    assert scenes.ranges([], 42, 3, 30) == [{"start": 1.4, "end": 3}]


def test_review_prioritises_turn_and_floor_over_routine_warnings():
    warnings = [{"code": "contact_doubt", "range": [i, i]} for i in range(0, 400, 10)]
    warnings += [{"code": code, "range": [i, i+1]} for i, code in
                 zip((0, 20, 30), ("turn_jump", "turn_repaired", "floor_view"))]
    result = sessions.review_ranges(warnings, 500)
    assert [r["kind"] for r in result[:3]] == ["turn", "turn", "floor"]
    assert len(result) == 32


def test_places_to_look_at_that_overlap_are_one_place():
    """One clip of 69 frames said "arms and legs" five times and two more over all of it."""
    limb, contact, camera = "ik_unreachable", "contact_doubt", "camera_moving"
    rows = [{"code": limb, "range": span} for span in ([31, 36], [1, 24], [2, 59], [30, 36], [60, 68])]
    rows += [{"code": contact, "range": [0, 68]}, {"code": camera, "range": [0, 68]}]
    assert sessions.review_ranges(rows, 69) == [
        {"kind": kind, "start": start, "end": 68, "whole": True} for kind, start in (("contact", 0), ("camera", 0), ("limb", 1))]
    # Three frames apart is one, four is two. Another sort in between changes nothing.
    rows = [{"code": limb, "range": [0, 10]}, {"code": contact, "range": [11, 12]}, {"code": limb, "range": [13, 20]},
            {"code": "ik_skipped", "range": [24, 30]}]
    assert sessions.review_ranges(rows, 100) == [
        {"kind": "limb", "start": 0, "end": 20}, {"kind": "contact", "start": 11, "end": 12},
        {"kind": "limb", "start": 24, "end": 30}]
    # Eighty percent is not all of it yet.
    assert ["whole" in r for end in (79, 80) for r in sessions.review_ranges([{"code": limb, "range": [0, end]}], 100)] == [
        False, True]
    for odd in (None, "text", [None, 3, {}, {"code": 3}, {"code": limb}, {"code": limb, "range": [3, 2]},
                               {"code": limb, "range": [0, 100]}, {"code": limb, "range": [0, 1.5]}]):
        assert sessions.review_ranges(odd, 100) == []


def test_memory_alarm_needs_shared_growth_and_sustained_slow_processing():
    for shared, seconds, expected in [(None, 4, False), (48, 4, False), (96, 1, False), (96, 4, True)]:
        monitor = pressure.Pressure()
        monitor.observe(1, 50, 24)
        monitor.observe(11, 51, 24)
        monitor.observe(21, 51 + seconds, shared)
        assert not monitor.warn
        monitor.observe(31, 51 + seconds*2, shared)
        assert monitor.warn is expected


def test_leg_exchange_can_jump_even_without_a_hip_turn():
    target = sk.load_target()
    local = R.quat_identity((22, target.n))
    for sign, name in ((1, "LeftUpLeg"), (-1, "RightUpLeg")):
        local[:, target.i(name)] = R.quat_from_axis_angle([1, 0, 0], sign * np.radians(18))
        local[10, target.i(name)] = R.quat_from_axis_angle([1, 0, 0], -sign * np.radians(24))
    pose = sk.world_from_local(target, local)
    assert list(continuity.jumps(target, pose, 60)) == [10, 11]
    fixed, runs = continuity.repair(target, local, np.ones(22, bool), np.zeros(22, bool), 60)
    assert runs and not list(continuity.jumps(target, sk.world_from_local(target, fixed), 60))


def test_leading_empty_frames_require_later_evidence(monkeypatch):
    import threading
    import time
    from contextlib import nullcontext
    from motion.m2 import kp2d

    class Detector:
        def pose(self, image):
            return True if image[0, 0, 0] else None

    monkeypatch.setattr(kp2d, "MediaPipeRunner", lambda **kw: nullcontext(Detector()))
    frames = np.zeros((60, 4, 4), np.uint8)
    args = (30, time.monotonic() + 5, threading.Event())
    assert scenes.first_person(frames, [0, 30, 60], *args) == 0
    frames[30:] = 100
    assert scenes.first_person(frames, [0, 30, 60], *args) == 30
    assert scenes.first_person(frames, [0, 60], *args) == 30

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Several people: numbering doubts, crops, the stage floor and placing each person back."""
from fractions import Fraction
import json
import subprocess

import cv2
import numpy as np
import pytest

from motion import paths
from motion.core import rot as R
from motion.core import skeleton as sk
from motion.group import MAX_PEOPLE, compose, crops, detect, seed, stage, tracks, util
from motion.paths import group_job_bytes, job_bytes, person_bytes
from motion.tool_paths import find_media_tool


def facts_for(frames, people):
    return tracks.Facts.empty(frames, people)


def put(f, i, k, x0, y0, x1, y1, hist):
    f.box[i, k] = (x0, y0, x1, y1)
    f.foot[i, k] = ((x0 + x1) / 2, y1)
    f.area[i, k] = int((x1 - x0) * (y1 - y0) * .6)
    f.seen[i, k] = True
    f.hist[i, k] = hist


def colour(channel):
    h = np.zeros((3, tracks.BINS), np.float32)
    h[:, channel] = 1.
    return h


def kinds(rows, kind, person):
    return [(r["start"], r["end"]) for r in rows if r["kind"] == kind and r["person"] == person]


def test_two_people_who_cross_are_reported_even_when_their_numbers_stay_right():
    f = facts_for(40, 2)
    red, blue = colour(1), colour(9)
    for i in range(40):
        put(f, i, 0, 20 + 5 * i, 100, 70 + 5 * i, 300, red)
        put(f, i, 1, 220 - 5 * i, 100, 270 - 5 * i, 300, blue)
    rows = tracks.audit(f)
    assert kinds(rows, "cross", 1) and kinds(rows, "cross", 2)
    a, b = kinds(rows, "cross", 1)[0]
    assert 12 <= a <= 18 and 21 <= b <= 27
    assert not any(r["kind"] == "swap" for r in rows) and not any(r["kind"] == "lost" for r in rows)


def test_numbers_that_traded_clothes_after_a_crossing_are_called_a_swap():
    f = facts_for(40, 2)
    red, blue = colour(1), colour(9)
    for i in range(40):
        after = i >= 28            # from here the tracker follows the other body under each number
        put(f, i, 0, 20 + 5 * i, 100, 70 + 5 * i, 300, blue if after else red)
        put(f, i, 1, 220 - 5 * i, 100, 270 - 5 * i, 300, red if after else blue)
    rows = tracks.audit(f)
    assert kinds(rows, "swap", 1) == [(28, 39)] and kinds(rows, "swap", 2) == [(28, 39)]


def test_one_dancer_whose_shirt_looks_different_in_another_pose_is_not_a_swap():
    f = facts_for(60, 3)
    red, blue, other = colour(1), colour(9), colour(5)
    for i in range(60):
        put(f, i, 0, 100, 100, 150, 300, red)
        put(f, i, 1, 180, 100, 230, 300, blue)
        put(f, i, 2, 700, 100, 750, 300, other)
    for i in range(20, 50):                 # number 2 bends over: the torso band now shows another person's colour, number 1 keeps theirs
        f.hist[i, 1] = red
    rows = tracks.audit(f)
    assert not any(r["kind"] == "swap" for r in rows)


def test_two_people_in_alike_clothes_far_apart_are_never_a_swap():
    f = facts_for(60, 3)
    dark, darker, other = colour(1), colour(2), colour(9)
    for i in range(60):
        swapped = 20 <= i < 50              # both look like the other's reference, but they stand 12 body widths apart
        put(f, i, 0, 20, 100, 70, 300, darker if swapped else dark)
        put(f, i, 1, 640, 100, 690, 300, dark if swapped else darker)
        put(f, i, 2, 330, 100, 380, 300, other)
    rows = tracks.audit(f)
    assert not any(r["kind"] == "swap" for r in rows)


def test_a_person_who_jumps_across_the_screen_in_one_frame_is_flagged():
    f = facts_for(20, 2)
    for i in range(20):
        put(f, i, 0, 20, 100, 70, 300, colour(1))
        x = 400 if i >= 10 else 150
        put(f, i, 1, x, 100, x + 50, 300, colour(9))
    rows = tracks.audit(f)
    assert kinds(rows, "swap", 2) and not kinds(rows, "swap", 1)
    assert kinds(rows, "swap", 2)[0][0] in (9, 10)


def test_missing_stretches_are_listed_per_person_and_one_dropout_frame_still_counts():
    f = facts_for(30, 3)
    for k in range(3):
        for i in range(30):
            put(f, i, k, 60 * k + 10, 100, 60 * k + 50, 300, colour(k))
    f.seen[5:9, 1] = False
    f.seen[20, 2] = False
    rows = tracks.audit(f)
    assert kinds(rows, "lost", 2) == [(5, 8)] and kinds(rows, "lost", 3) == [(20, 20)]
    assert not kinds(rows, "lost", 1)


def test_masks_survive_compression_and_the_describe_facts_are_exact():
    h, w = 90, 120
    mask = np.zeros((h, w), bool)
    mask[20:80, 40:70] = True
    image = np.zeros((h, w, 3), np.uint8)
    image[..., 2] = 200
    store = tracks.MaskStore(3, 2, h, w)
    store.put(1, 2, mask)
    assert (store.get(1, 2) == mask).all() and not store.get(0, 0).any()
    box, foot, area, hist = tracks.describe(image, mask)
    assert box == (40, 20, 70, 80) and area == 60 * 30 and foot[1] == 80 and 40 <= foot[0] <= 70
    assert hist[2].argmax() == 200 * tracks.BINS // 256 and abs(hist[2].sum() - 1) < 1e-5


def test_mask_store_round_trips_through_a_file(tmp_path):
    store = tracks.MaskStore(4, 2, 30, 40)
    rng = np.random.default_rng(1)
    expect = {}
    for person in range(2):
        for frame in range(4):
            mask = rng.random((30, 40)) > .5
            expect[person, frame] = mask
            store.put(person, frame, mask)
    store.save(tmp_path / "masks.npz")
    loaded = tracks.MaskStore.load(tmp_path / "masks.npz")
    assert all((loaded.get(p, f) == m).all() for (p, f), m in expect.items())


def test_a_mask_too_small_to_be_a_person_is_not_recorded():
    f = facts_for(2, 1)
    mask = np.zeros((50, 50), bool)
    mask[10:12, 10:12] = True
    assert not tracks.record(f, 0, 0, np.zeros((50, 50, 3), np.uint8), mask, 100)
    assert not f.seen.any()


def test_crop_window_follows_the_person_and_keeps_even_sizes():
    box = np.zeros((30, 4))
    for i in range(30):
        box[i] = (100 + 4 * i, 50, 140 + 4 * i, 250)
    origins, size, scale, out = crops.window(box, np.ones(30, bool))
    assert size[0] % 8 == 0 and size[1] % 8 == 0 and out[0] % 8 == 0 and out[1] % 8 == 0
    assert 2.5 < scale < 3.5            # a 200 px person grows to about 600 px
    centres = origins[:, 0] + size[0] / 2
    assert abs(centres[15] - (box[15, 0] + box[15, 2]) / 2) < 6
    assert (np.diff(centres) > 0).all()


def test_neighbours_outside_the_person_mask_turn_grey():
    image = np.full((100, 100, 3), 30, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[30:70, 40:60] = True
    out = crops.isolate(image, mask, (20, 10), (64, 88), (64, 88), 3)
    assert abs(int(out[40, 30, 0]) - 30) <= 2                 # inside the person: untouched
    assert abs(int(out[2, 2, 0]) - crops.GREY) <= 2 and abs(int(out[80, 60, 0]) - crops.GREY) <= 2
    inner = crops.interior(mask)
    assert 40 <= inner[0] <= 60 and 30 <= inner[1] <= 70


def test_the_click_is_on_the_trunk_even_where_an_arm_against_the_head_is_the_thickest_place():
    mask = np.zeros((400, 200), np.uint8)
    cv2.circle(mask, (100, 60), 40, 1, -1)                    # the head and an arm in front of it
    cv2.rectangle(mask, (75, 90), (125, 230), 1, -1)          # the trunk
    cv2.rectangle(mask, (80, 230), (120, 380), 1, -1)         # the legs
    assert cv2.distanceTransform(mask, cv2.DIST_L2, 5).argmax() // 200 < 100
    for turned, back in ((mask, lambda x, y: (x, y)), (mask[::-1], lambda x, y: (x, 399 - y)),              # upside down
                         (mask.T, lambda x, y: (y, x)), (mask.T[:, ::-1], lambda x, y: (y, 399 - x))):     # lying down
        x, y = back(*crops.interior(turned.astype(bool)))
        assert 75 <= x <= 125 and 100 <= y <= 230


def test_the_click_stays_at_the_thickest_place_of_a_person_whose_trunk_it_is():
    mask = np.zeros((400, 200), np.uint8)
    cv2.circle(mask, (100, 40), 25, 1, -1)
    cv2.ellipse(mask, (100, 170), (45, 90), 0, 0, 360, 1, -1)
    cv2.rectangle(mask, (80, 240), (120, 390), 1, -1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    assert crops.interior(mask.astype(bool)) == (x, y)
    assert crops.interior(np.zeros((20, 20), bool)) is None
    dot = np.zeros((20, 20), bool)
    dot[7, 9] = True
    assert crops.interior(dot) == (9, 7)


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    try:
        ffmpeg = find_media_tool("ffmpeg")
    except FileNotFoundError:
        pytest.skip("FFmpeg is needed")
    path = tmp_path_factory.mktemp("crop") / "clip.mp4"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=0.4", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], env=paths.child_env(), check=True, timeout=30)
    return path


def test_one_clip_per_person_has_the_same_frame_count_and_a_click_inside_the_person(tiny_clip, tmp_path):
    n, h, w = 12, 108, 192
    f = facts_for(n, 2)
    store = tracks.MaskStore(n, 2, h, w)
    for i in range(n):
        for k, x in ((0, 30), (1, 120)):
            mask = np.zeros((h, w), bool)
            mask[20:100, x + i:x + i + 24] = True
            store.put(k, i, mask)
            put(f, i, k, x + i, 20, x + i + 24, 100, colour(k))
    info = {"width": w, "height": h, "frames": n, "rate": "30"}
    calls = []
    specs = crops.build(tiny_clip, info, f, store, [0, 1], {0: tmp_path / "p1.mp4", 1: tmp_path / "p2.mp4"}, 3,
                        advance=lambda done, total: calls.append((done, total)))
    assert calls[-1] == (n, n)
    for k in (0, 1):
        spec = specs[k]
        probe = subprocess.run([find_media_tool("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
                                "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(tmp_path / f"p{k + 1}.mp4")],
                               capture_output=True, env=paths.child_env(), check=True, timeout=30)
        stream = json.loads(probe.stdout)["streams"][0]
        assert int(stream["nb_read_frames"]) == n and stream["width"] == spec["width"] and stream["height"] == spec["height"]
        assert 0 < spec["click"][0] < 1 and 0 < spec["click"][1] < 1
        assert spec["held"] == 0
        # From the crop back to the whole picture: the click is in the middle of this person.
        x, y = np.add(spec["place"]["origins"][3], np.multiply(spec["click"], spec["place"]["size"])) * (w, h)
        assert abs(x - ((30, 120)[k] + 3 + 12)) < 2 and 20 < y < 100


def test_a_hidden_person_keeps_the_last_mask_for_a_while_then_goes_grey(tiny_clip, tmp_path):
    n, h, w = 12, 108, 192
    f = facts_for(n, 1)
    store = tracks.MaskStore(n, 1, h, w)
    for i in range(n):
        if i < 4:
            mask = np.zeros((h, w), bool)
            mask[20:100, 60:90] = True
            store.put(0, i, mask)
            put(f, i, 0, 60, 20, 90, 100, colour(1))
    info = {"width": w, "height": h, "frames": n, "rate": "30"}
    specs = crops.build(tiny_clip, info, f, store, [0], {0: tmp_path / "p1.mp4"}, 0)
    assert specs[0]["held"] == n - 4


def camera_world(f, cx, cy, eye, pitch):
    return dict(f=f, cx=cx, cy=cy, eye=eye, pitch_deg=np.degrees(pitch))


def test_floor_and_pixel_agree_in_both_directions():
    f, cx, cy, eye, pitch = 914., 640., 360., 1.5, .12
    xy = np.array([[0., 4.], [-2., 7.], [3., 11.]])
    uv = stage.floor_to_pixel(xy, f, cx, cy, eye, pitch)
    assert np.allclose(stage.pixel_to_floor(uv, f, cx, cy, eye, pitch), xy, atol=1e-9)


def test_the_stage_recovers_camera_height_tilt_and_where_people_stand():
    W, H = 1280, 720
    f, cx, cy = stage.FOCAL_PER_WIDTH * W, W / 2, H / 2
    eye, pitch = 1.55, .10
    ground = np.array([[-2.5, 4.5], [0., 6.5], [2.2, 8.5], [-1., 10.5]])
    n = 40
    box = np.zeros((n, 4, 4))
    foot = np.zeros((n, 4, 2))
    seen = np.ones((n, 4), bool)
    for k, (x, y) in enumerate(ground):
        feet = stage.floor_to_pixel(np.array([x, y]), f, cx, cy, eye, pitch)
        head = stage.floor_to_pixel(np.array([x, y]), f, cx, cy, eye, pitch, z=1.7)
        left = stage.floor_to_pixel(np.array([x - .22, y]), f, cx, cy, eye, pitch)
        right = stage.floor_to_pixel(np.array([x + .22, y]), f, cx, cy, eye, pitch)
        box[:, k] = (left[0], head[1], right[0], feet[1])
        foot[:, k] = feet
    S = np.repeat(np.eye(3)[None], n, 0)
    info = stage.geometry(S, box, foot, seen, W, H, 1.7)
    assert not info["fallback"]
    assert abs(info["eye"] - eye) < .08 and abs(info["pitch_deg"] - np.degrees(pitch)) < 1.2
    where = stage.positions(S, foot, info)
    assert np.abs(where[0] - ground).max() < .25


def test_people_at_one_depth_fall_back_to_a_stated_guess_instead_of_a_wild_fit():
    W, H = 1280, 720
    n = 30
    box = np.zeros((n, 3, 4))
    foot = np.zeros((n, 3, 2))
    for k in range(3):
        box[:, k] = (100 + 300 * k, 200, 160 + 300 * k, 600)
        foot[:, k] = (130 + 300 * k, 600)
    S = np.repeat(np.eye(3)[None], n, 0)
    info = stage.geometry(S, box, foot, np.ones((n, 3), bool), W, H, 1.7)
    assert info["fallback"] and info["eye"] == stage.FALLBACK_HEIGHT and info["pitch_deg"] == 0
    assert np.isfinite(stage.positions(S, foot, info)).all()


def test_camera_motion_is_taken_out_of_the_floor_points():
    S = np.array([np.eye(3), [[1, 0, 10], [0, 1, 0], [0, 0, 1]]], float)
    where = stage.to_ref(S[:, None], np.array([[[100., 300.]], [[110., 300.]]]))
    assert np.allclose(where[0], where[1]) or np.allclose(where[1], [[120., 300.]])


def standing(T, n):
    """World rotations of the rest pose for n frames and the hips at rest height."""
    rot = R.quat_from_mat(T.rest_R)
    root = np.tile(T.rest_head[0], (n, 1))
    return np.tile(rot, (n, 1, 1)), root


def refined_for(T, n, planted=None):
    rot, root = standing(T, n)
    cam = np.tile(np.eye(4), (n, 1, 1))
    cam[:, :3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # looks along +Y
    return {"rot_w": rot, "root_w": root, "T_wc": cam, "conf": np.ones(n),
            "planted": np.zeros((n, 2), bool) if planted is None else planted}


def test_a_person_without_planted_feet_is_placed_exactly_on_every_frame():
    T = sk.load_target("mannequin26")
    n = 30
    base = np.c_[np.linspace(0, 3, n), np.linspace(5, 6, n)]
    got, report = compose.place(T, refined_for(T, n), base, np.ones(n, bool), np.zeros(n))
    assert got["q_local"].shape == (n, 26, 4) and got["hips_loc"].shape == (n, 3)
    assert np.allclose(got["root"][:, :2], base)                      # frame i stands where frame i was seen
    assert report["filled_frames"] == 0 and report["unseen_frames"] == 0


def test_the_body_turns_by_the_difference_of_the_two_views():
    T = sk.load_target("mannequin26")
    n = 20
    base = np.tile([2., 5.], (n, 1))
    _, report = compose.place(T, refined_for(T, n), base, np.ones(n, bool), np.zeros(n))
    want = np.degrees(np.arctan2(5, 2) - np.pi / 2)
    assert abs(report["turn_deg"][0] - want) < .6 and abs(report["turn_deg"][1] - want) < .6


def test_planted_feet_stop_sliding_when_the_seen_floor_point_wobbles():
    T = sk.load_target("mannequin26")
    n = 30
    rng = np.random.default_rng(3)
    base = np.tile([1., 6.], (n, 1)) + rng.normal(0, .03, (n, 2))
    planted = np.zeros((n, 2), bool)
    planted[5:25] = True
    got, report = compose.place(T, refined_for(T, n, planted), base, np.ones(n, bool), np.zeros(n))
    assert report["slid_over_1cm_before"] > 5
    assert report["slid_over_1cm"] == 0 and report["worst_slide_m"] < .01
    assert got["root"][:, 2].min() >= T.rest_head[0][2] - .2


def test_frames_where_the_person_is_hidden_and_doubtful_are_filled_from_good_ones():
    T = sk.load_target("mannequin26")
    n = 30
    refined = refined_for(T, n)
    refined["conf"][10:14] = .1
    hidden = np.zeros(n)
    hidden[9:16] = .8
    base = np.tile([0., 6.], (n, 1))
    _, report = compose.place(T, refined, base, np.ones(n, bool), hidden)
    assert report["filled"] == [[10, 13]] and report["hidden_frames"] == 7
    _, again = compose.place(T, refined_for(T, n), base, np.ones(n, bool), hidden)
    assert again["filled"] == []                    # hidden but well converted: kept as is


def test_unseen_frames_are_always_filled_and_listed():
    T = sk.load_target("mannequin26")
    n = 20
    seen = np.ones(n, bool)
    seen[8:11] = False
    _, report = compose.place(T, refined_for(T, n), np.tile([0., 6.], (n, 1)), seen, np.ones(n))
    assert report["filled"] == [[8, 10]] and report["unseen_frames"] == 3


def lowest_point(T, got):
    """Height of the lowest sole point or joint (4 cm of flesh) of every frame of a placed person."""
    heads = sk.fk_heads(T, got["rot_w"], got["root"])
    sole = sk.sole_points(T, got["rot_w"], heads)
    return np.minimum(np.minimum(sole["heel"][..., 2], sole["ball"][..., 2]).min(axis=1), heads[..., 2].min(axis=1) - compose.FLESH)


def held_up(T, n, run, lift):
    """A person whose conversion holds them `lift` metres too high over the frames `run` and says no foot is down there."""
    refined = refined_for(T, n)
    refined["root_w"][run[0]:run[1] + 1, 2] += lift
    refined["grounded"] = np.ones((n, 2), bool)
    refined["grounded"][run[0]:run[1] + 1] = False
    return refined


def test_a_stretch_held_in_the_air_that_stays_on_the_floor_line_is_lowered_onto_the_floor():
    T = sk.load_target("mannequin26")
    n = 60
    refined = held_up(T, n, (20, 39), .3)
    base = np.tile([0., 6.], (n, 1))
    seen = np.ones(n, bool)
    plain, _ = compose.place(T, refined, base, seen, np.zeros(n))
    got, report = compose.place(T, refined, base, seen, np.zeros(n), ground=(np.full(n, 600.), 400.))
    before, after = lowest_point(T, plain), lowest_point(T, got)
    assert before[25:35].min() > .25                                  # without the check the body hangs 30 cm up
    assert np.abs(after[24:36]).max() < 1e-6                          # with it the lowest point touches the floor
    assert np.allclose(got["root"][:19], plain["root"][:19]) and np.allclose(got["root"][41:], plain["root"][41:])
    assert report["air"] == [{"from": 20, "to": 39, "rise": 0.0, "jump": False}]
    assert report["lowered_frames"] == 20 and abs(report["lowered_max_m"] - before[25]) < 1e-6
    assert after.min() >= before.min() - 1e-9                         # nothing goes below where it was


def test_a_real_jump_keeps_its_height():
    T = sk.load_target("mannequin26")
    n = 60
    refined = held_up(T, n, (20, 39), .3)
    bottom = np.full(n, 600.)
    bottom[20:40] -= 60 * np.sin(np.linspace(0, np.pi, 22)[1:-1])      # the mask bottom goes up 60 px (15 % of the height) and comes back
    base = np.tile([0., 6.], (n, 1))
    plain, _ = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    got, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n), ground=(bottom, 400.))
    assert report["air"][0]["jump"] and report["air"][0]["rise"] > .1
    assert np.allclose(got["root"], plain["root"]) and report["lowered_frames"] == 0


def test_a_small_wobble_of_the_mask_bottom_is_not_a_jump_but_a_sustained_rise_is():
    n = 40
    grounded = np.ones((n, 2), bool)
    grounded[10:30] = False
    seen = np.ones(n, bool)
    bottom = np.full(n, 600.)
    bottom[15] -= 80                                                  # one frame of a bad mask: 20 % for a moment
    assert not compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]
    bottom = np.full(n, 600.)
    bottom[15:18] -= 20                                               # three frames 5 % up
    assert compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]
    bottom = np.full(n, 600.)
    bottom[10:30] -= 12                                               # 3 % up for the whole stretch is under the limit
    assert not compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]


def test_a_stretch_that_touches_the_end_or_the_start_of_the_clip_uses_the_one_side_it_has():
    n = 40
    seen = np.ones(n, bool)
    grounded = np.ones((n, 2), bool)
    grounded[30:] = False
    bottom = np.full(n, 600.)
    assert compose.air_stretches(grounded, bottom, 400., seen) == [{"from": 30, "to": 39, "rise": 0.0, "jump": False}]
    bottom[32:38] -= 60
    assert compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]
    grounded[:] = True
    grounded[:8] = False
    bottom = np.full(n, 600.)
    assert not compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]
    bottom[2:6] -= 60
    assert compose.air_stretches(grounded, bottom, 400., seen)[0]["jump"]
    grounded[:] = False                                               # the whole clip: no floor line at all, so no change
    assert compose.air_stretches(grounded, np.full(n, 600.), 400., seen)[0]["jump"]


def test_a_stretch_without_any_seen_frame_or_height_is_left_as_the_conversion_made_it():
    n = 40
    grounded = np.ones((n, 2), bool)
    grounded[10:20] = False
    seen = np.ones(n, bool)
    seen[8:22] = False
    assert compose.air_stretches(grounded, np.full(n, 600.), 400., seen)[0]["jump"]
    assert compose.air_stretches(grounded, np.full(n, 600.), 0., np.ones(n, bool))[0]["jump"]


def test_the_floor_line_is_measured_in_the_first_frames_picture_when_the_camera_moves():
    n = 40
    S = np.repeat(np.eye(3)[None], n, 0)
    S[:, 1, 2] = np.linspace(0, 50, n)                                # the camera drifts: picture i maps to frame 0 by +0..50 px down
    box = np.tile([100., 200., 160., 600.], (n, 1))
    box[:, [1, 3]] -= S[:, 1, 2:3]                                    # the person is still, so the raw rows move against the drift
    foot = np.c_[np.full(n, 130.), box[:, 3]]
    bottom, tall = compose.ground_view(S, box, foot, np.ones(n, bool))
    assert np.allclose(bottom, 600.) and abs(tall - 400.) < 1e-6
    grounded = np.ones((n, 2), bool)
    grounded[10:30] = False
    assert not compose.air_stretches(grounded, bottom, tall, np.ones(n, bool))[0]["jump"]
    raw = foot[:, 1]
    assert abs(raw[0] - raw[-1]) > 40                                 # taken raw the same person would look like they rise or sink
    jump = bottom.copy()
    jump[15:25] -= 60                                                 # a real jump on the same drifting camera
    assert compose.air_stretches(grounded, jump, tall, np.ones(n, bool))[0]["jump"]


def test_lowering_fades_in_and_out_between_neighbours_and_never_goes_below_the_floor():
    n = 30
    low = np.zeros(n)
    low[10:20] = .4
    low[14] = -.1                                                     # one frame already below the floor stays as it is
    rows = [{"from": 10, "to": 19, "rise": 0., "jump": False}]
    drop = compose.lowering(low, rows)
    assert np.allclose(drop[10:14], np.array([1, 2, 3, 4]) / 4 * .4)                  # fades in over three frames
    assert np.allclose(drop[15:20], [.4, .4, .3, .2, .1])                              # and out again
    assert drop[14] == 0 and (drop[:10] == 0).all() and (drop[20:] == 0).all()
    assert (low - drop >= np.minimum(low, 0) - 1e-12).all()
    start = compose.lowering(np.full(n, .4), [{"from": 0, "to": 9, "rise": 0., "jump": False}])
    assert start[0] == .4 and np.isclose(start[9], .4 / 4) and start[10] == 0
    kept = compose.lowering(np.full(n, .4), [{"from": 5, "to": 9, "rise": .2, "jump": True}])
    assert not kept.any()


def test_without_the_floor_information_or_the_contact_record_nothing_is_lowered():
    T = sk.load_target("mannequin26")
    n = 40
    refined = held_up(T, n, (10, 29), .3)
    base = np.tile([0., 6.], (n, 1))
    plain, _ = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    again, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n), ground=None)
    assert np.allclose(again["root"], plain["root"]) and "air" not in report
    del refined["grounded"]
    bare, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n), ground=(np.full(n, 600.), 400.))
    assert np.allclose(bare["root"], plain["root"]) and report["air"] == [] and report["lowered_frames"] == 0


STAGE = {"f": 914., "cx": 640., "cy": 360., "eye": .6, "pitch_deg": 9.}


def locked_for(T, n, run, wobble=0., seed=3):
    """A standing person whose conversion keeps both feet locked over `run` (first, last), and a floor point that wobbles."""
    planted = np.zeros((n, 2), bool)
    planted[run[0]:run[1] + 1] = True
    refined = refined_for(T, n, planted)
    refined["locked"] = planted.copy()
    base = np.tile([1., 6.], (n, 1)) + np.random.default_rng(seed).normal(0, wobble, (n, 2))
    return refined, base


def test_lock_blocks_join_close_runs_and_drop_short_ones():
    locked = np.zeros((40, 2), bool)
    locked[3:10, 0] = True
    locked[12:20, 1] = True                    # two frames after the first run: one block
    locked[25:27] = True                       # two frames only: dropped
    locked[32:38, 0] = True
    assert compose.lock_blocks(locked) == [[3, 19], [32, 37]]
    assert compose.lock_blocks(np.zeros((10, 2), bool)) == []


def test_block_const_is_the_mean_inside_a_block_straight_between_blocks_and_held_at_the_ends():
    v = np.arange(30, dtype=float)
    got = compose.block_const([[5, 9], [20, 24]], v, 30, v)
    assert np.allclose(got[5:10], 7.) and np.allclose(got[20:25], 22.) and np.allclose(got[:5], 7.) and np.allclose(got[25:], 22.)
    assert np.allclose(np.diff(got[9:21]), 15 / 11)                   # one straight line from block to block
    assert np.array_equal(compose.block_const([], v, 30, v), v)


def test_a_foot_the_conversion_locked_does_not_move_on_the_stage_even_when_the_seen_floor_point_wobbles():
    T = sk.load_target("mannequin26")
    n = 40
    refined, base = locked_for(T, n, (8, 27), wobble=.04)
    got, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    assert report["lock_blocks"] == [[8, 27]]
    assert report["slid_over_1cm_before"] > 5
    assert report["locked"]["frames"] == 40 and report["locked"]["slid_over_1cm"] == 0
    assert report["locked"]["worst_m"] < .002 and report["not_locked"]["frames"] == 0
    assert np.ptp(got["root"][8:28, :2], axis=0).max() < 1e-6          # nothing moves while the feet are locked
    assert np.linalg.norm(got["root"][8:28, :2].mean(axis=0) - base[8:28].mean(axis=0)) < .05      # and it stays where the video put them


def test_between_two_locked_blocks_the_body_goes_straight_without_a_step_at_the_block_edges():
    T = sk.load_target("mannequin26")
    n = 50
    refined = refined_for(T, n)
    refined["locked"] = np.zeros((n, 2), bool)
    refined["locked"][4:15] = True
    refined["locked"][35:46] = True
    base = np.c_[np.r_[np.full(25, 1.), np.full(25, 1.6)], np.full(n, 6.)]       # the video moved the feet 60 cm
    got, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    assert report["lock_blocks"] == [[4, 14], [35, 45]]
    x = got["root"][:, 0]
    assert np.ptp(x[4:15]) < 1e-6 and np.ptp(x[35:46]) < 1e-6
    step = np.abs(np.diff(x))
    assert step.max() < .6 / 15                                       # 60 cm over the 21 frames between the blocks, never more at an edge
    assert step[13:16].max() < .6 / 15 and step[34:36].max() < .6 / 15


def test_the_movement_the_conversion_made_after_the_locked_blocks_is_kept_and_turned_to_the_stage():
    T = sk.load_target("mannequin26")
    n = 50
    refined = refined_for(T, n)
    refined["locked"] = np.zeros((n, 2), bool)
    refined["locked"][:10] = True
    refined["root_w"][:, 0] += np.clip(np.arange(n) - 20, 0, None) * .02       # the tool's body walks 2 cm a frame after frame 20
    base = np.tile([2., 5.], (n, 1))                                  # the video sees no movement at all
    got, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    step = np.diff(got["root"][25:45, :2], axis=0)
    assert np.allclose(np.linalg.norm(step, axis=1), .02, atol=1e-6)    # the tool's own step, the video says none
    want = np.arctan2(5, 2) - np.pi / 2                                # and turned like the body is
    assert np.allclose(np.arctan2(step[:, 1], step[:, 0]), want, atol=.02)


def test_a_person_without_any_locked_foot_is_placed_the_way_it_always_was():
    T = sk.load_target("mannequin26")
    n = 30
    planted = np.zeros((n, 2), bool)
    planted[5:25] = True
    refined = refined_for(T, n, planted)
    base = np.tile([1., 6.], (n, 1)) + np.random.default_rng(3).normal(0, .03, (n, 2))
    plain, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    refined["locked"] = np.zeros((n, 2), bool)
    zeros, again = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n))
    assert report["lock_blocks"] == [] and again["lock_blocks"] == [] and report["locked"]["frames"] == 0
    assert np.array_equal(plain["root"], zeros["root"]) and np.array_equal(plain["rot_w"], zeros["rot_w"])
    assert report["slid_over_1cm"] == 0 and report["not_locked"]["frames"] == 40       # both feet over 20 frames: the planted frames are still held still
    free = np.zeros((n, 2), bool)
    exact, _ = compose.place(T, refined_for(T, n, free), base, np.ones(n, bool), np.zeros(n))
    assert np.allclose(exact["root"][:, :2], base)                     # and a person with no planted foot follows every frame


def test_the_slide_is_measured_at_the_point_the_conversion_pinned_and_only_over_planted_intervals():
    T = sk.load_target("mannequin26")
    n = 40
    refined, base = locked_for(T, n, (8, 27), wobble=.0)
    row = {"start": 8, "end": 27, "kind": "planted", "point": "mid", "locked": True}
    _, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n), contacts=[[row], [dict(row, locked=False)]])
    assert report["locked"]["frames"] == 20 and report["not_locked"]["frames"] == 20          # one foot each
    _, report = compose.place(T, refined, base, np.ones(n, bool), np.zeros(n), contacts=[[dict(row, kind="sliding")], []])
    assert report["locked"]["frames"] == 0 and report["not_locked"]["frames"] == 0
    assert compose.foot_intervals({"footcontacts": {"feet": {"L": {"intervals": [row]}, "R": {"intervals": []}}}}) == [[row], []]
    assert compose.foot_intervals({}) is None


def lowest_sole(T, got):
    """Height of the lowest sole point of every frame of a placed person."""
    sole = sk.sole_points(T, got["rot_w"], sk.fk_heads(T, got["rot_w"], got["root"]))
    return np.minimum(sole["heel"][..., 2], sole["ball"][..., 2]).min(axis=1)


def project_rise(depth, height):
    """Pixels a point `height` metres over the floor point at `depth` metres sits above that floor point in the picture."""
    xy = np.array([[0., depth]])
    pitch = np.radians(STAGE["pitch_deg"])
    row = lambda z: stage.floor_to_pixel(xy, STAGE["f"], STAGE["cx"], STAGE["cy"], STAGE["eye"], pitch, z)[0, 1]
    return row(0.) - row(height), row(0.)


def hopping(n, hop, depth=5., tall=400.):
    """The mask bottom of a person who hops (first, last) over a floor point `depth` metres away, and the bottom row of the floor."""
    h = np.zeros(n)
    h[hop[0]:hop[1] + 1] = .25 * np.sin(np.linspace(0, np.pi, hop[1] - hop[0] + 3)[1:-1])
    rows = [project_rise(depth, v) for v in h]
    return np.array([r for _, r in rows]) - np.array([u for u, _ in rows]), h


def test_a_short_rise_of_the_mask_bottom_that_comes_back_is_a_hop_and_a_walk_away_is_not():
    n = 60
    bottom, h = hopping(n, (20, 27))
    seen = np.ones(n, bool)
    hops = compose.find_hops(bottom, 400., seen, 24)
    assert [(r["from"], r["to"]) for r in hops] == [(20, 27)]
    assert abs(hops[0]["left"] - hops[0]["right"]) < 1e-6 and hops[0]["rise"] > .04
    away = np.interp(np.arange(n), [0, 10, 50, n - 1], [700., 700., 560., 560.])          # walks away from the camera and stays
    assert compose.find_hops(away, 400., seen, 24) == []
    quick = np.r_[np.full(20, 700.), np.full(40, 640.)]                                   # one quick step away that stays
    assert compose.find_hops(quick, 400., seen, 24) == []
    there_and_back = np.r_[np.full(20, 700.), np.full(30, 640.), np.full(10, 700.)]      # away for 30 frames (1 s) and back
    assert compose.find_hops(there_and_back, 400., seen, 24) == []
    assert compose.find_hops(there_and_back, 400., seen, 36) != []                         # a longer allowance would call it a hop
    assert compose.find_hops(bottom, 0., seen, 24) == [] and compose.find_hops(bottom, 400., np.zeros(n, bool), 24) == []
    covered = seen.copy()
    covered[22:26] = False                                             # someone stood in front of the feet: the mask bottom says nothing
    assert compose.find_hops(bottom, 400., covered, 24) == []


def test_a_rise_at_the_start_or_the_end_of_the_clip_or_of_one_or_two_frames_is_not_a_hop():
    n = 60
    seen = np.ones(n, bool)
    bottom = np.full(n, 700.)
    bottom[:8] = 650.                                                  # starts in the air or further away: nothing it comes back to
    assert compose.find_hops(bottom, 400., seen, 24) == []
    bottom = np.full(n, 700.)
    bottom[-8:] = 650.
    assert compose.find_hops(bottom, 400., seen, 24) == []
    bottom = np.full(n, 700.)
    bottom[30:32] = 640.                                               # two frames: a bad mask
    assert compose.find_hops(bottom, 400., seen, 24) == []
    bottom = np.full(n, 700.)
    bottom[30:36] -= 6.                                                # 1.5 % up: under the limit
    assert compose.find_hops(bottom, 400., seen, 24) == []


def test_a_hop_gets_its_height_in_metres_at_its_depth_and_keeps_its_floor_position():
    T = sk.load_target("mannequin26")
    n = 60
    for depth in (3.5, 6.):
        bottom, h = hopping(n, (20, 29), depth)
        seen = np.ones(n, bool)
        hops = compose.find_hops(bottom, 400., seen, 24)
        mask = compose.hop_mask(hops, n)
        assert mask.sum() == 10
        walk = np.c_[np.zeros(n), np.full(n, depth)]
        walk[mask, 1] += .9                                            # what the mask bottom alone says: the person moved back
        base = compose.floor_path(walk, seen, skip=mask)
        assert np.abs(base[:, 1] - depth).max() < 1e-9 and np.abs(compose.floor_path(walk, seen)[:, 1] - depth).max() > .2
        got, report = compose.place(T, refined_for(T, n), base, seen, np.zeros(n), ground=(bottom, 400.), hops=hops, stage=STAGE)
        low = lowest_sole(T, got)
        assert np.abs(low - h).max() < .005                            # the lowest point is as high as the mask bottom says, 0 elsewhere
        assert np.abs(got["root"][:, 1] - depth).max() < 1e-9          # and the floor position is the line between the grounded frames
        assert report["hops"][0]["from"] == 20 and abs(report["hops"][0]["height_m"] - h.max()) < .005


def test_a_hop_the_conversion_already_lifted_is_not_lifted_twice_and_the_rest_stays_as_it_was():
    T = sk.load_target("mannequin26")
    n = 60
    bottom, h = hopping(n, (20, 29))
    seen = np.ones(n, bool)
    hops = compose.find_hops(bottom, 400., seen, 24)
    base = np.tile([0., 5.], (n, 1))
    refined = held_up(T, n, (20, 29), .2)                              # the conversion lifted the whole body 20 cm over the hop
    plain, _ = compose.place(T, refined, base, seen, np.zeros(n))
    got, _ = compose.place(T, refined, base, seen, np.zeros(n), ground=(bottom, 400.), hops=hops, stage=STAGE)
    assert np.abs(lowest_sole(T, got) - h).max() < .005               # the height the mask says, not 20 cm more
    outside = ~compose.hop_mask(hops, n)
    assert np.allclose(got["root"][outside], plain["root"][outside])   # nothing outside the hop changes
    nothing, report = compose.place(T, refined_for(T, n), base, seen, np.zeros(n), ground=(bottom, 400.), hops=[], stage=STAGE)
    assert "hops" not in report and np.abs(lowest_sole(T, nothing)).max() < 1e-6


def test_the_stage_step_only_bridges_the_floor_position_over_a_hop_and_does_not_lift_the_body_unless_asked():
    T = sk.load_target("mannequin26")
    n = 60
    bottom, h = hopping(n, (20, 29))
    seen = np.ones(n, bool)
    hops = compose.find_hops(bottom, 400., seen, 24)
    base = np.tile([0., 5.], (n, 1))
    plain, _ = compose.place(T, refined_for(T, n), base, seen, np.zeros(n), ground=(bottom, 400.))
    got, report = compose.place(T, refined_for(T, n), base, seen, np.zeros(n), ground=(bottom, 400.), hops=hops, stage=None)
    assert np.array_equal(got["root"], plain["root"])                  # a mask can lose a dark shoe: no lift without the switch
    assert report["hops"] == [{"from": 20, "to": 29, "rise": report["hops"][0]["rise"], "height_m": None}]
    assert compose.LIFT_HOPS is False


def test_a_person_walking_backwards_is_not_lifted_and_keeps_the_depth_the_video_gives():
    T = sk.load_target("mannequin26")
    n = 60
    seen = np.ones(n, bool)
    depth = np.interp(np.arange(n), [0, 10, 50, n - 1], [4., 4., 6., 6.])
    rows = np.array([project_rise(d, 0.)[1] for d in depth])
    hops = compose.find_hops(rows, 400., seen, 24)
    assert hops == []
    base = compose.floor_path(np.c_[np.zeros(n), depth], seen, skip=compose.hop_mask(hops, n) if hops else None)
    got, report = compose.place(T, refined_for(T, n), base, seen, np.zeros(n), ground=(rows, 400.), hops=hops, stage=STAGE)
    assert np.allclose(got["root"][:, :2], base) and np.abs(lowest_sole(T, got)).max() < 1e-6 and "hops" not in report


def test_someone_nearer_covers_the_person_behind():
    box = np.zeros((1, 2, 4))
    box[0, 0] = (100, 100, 200, 300)          # behind (foot line 300)
    box[0, 1] = (150, 150, 250, 400)          # nearer (foot line 400)
    seen = np.ones((1, 2), bool)
    assert abs(compose.covered(box, seen, 0)[0] - .5 * 150 / 200) < 1e-9
    assert compose.covered(box, seen, 1)[0] == 0
    seen[0, 1] = False
    assert compose.covered(box, seen, 1)[0] == 1          # not seen counts as fully hidden


def test_smoothing_helpers_keep_straight_lines_and_bridge_gaps():
    x = np.linspace(0, 10, 40)
    assert np.allclose(util.gauss(x, 3)[15:25], x[15:25], atol=1e-6)
    ok = np.ones(10, bool)
    ok[3:6] = False
    assert np.allclose(util.fill(np.arange(10.), ok), np.arange(10.))
    assert util.spans([0, 1, 1, 0, 1]) == [[1, 2], [4, 4]]


def test_storage_grows_by_what_each_finished_person_keeps_not_by_a_full_job():
    frames = 300
    assert group_job_bytes(frames, 1) == job_bytes(frames)
    assert group_job_bytes(frames, 5) - group_job_bytes(frames, 4) == person_bytes(frames)
    extra = group_job_bytes(frames, 9) - job_bytes(frames)
    assert extra == 8 * person_bytes(frames) and extra < job_bytes(frames) / 10      # not nine full jobs
    assert MAX_PEOPLE == 9


def _candidates():
    """A person 40 wide and 100 tall at x 30..70, y 10..110: torso only, torso and thighs, whole body."""
    masks = np.zeros((3, 120, 200), bool)
    masks[0, 10:50, 30:70] = True
    masks[1, 10:110, 30:70] = True
    masks[2, 10:80, 30:70] = True
    return masks


def test_the_whole_body_candidate_wins_over_the_confident_torso_when_it_holds_the_click_and_nobody_else():
    masks = _candidates()
    ious = [0.89, 0.08, 0.82]                       # SAM 2 is least sure of the whole body (blur, partly hidden)
    assert seed.whole_person(masks, ious, [(50, 30), (150, 60)], [1, 0]) == 1


def test_a_candidate_that_swallows_another_picked_person_is_not_the_whole_person():
    masks = _candidates()
    masks[1, 10:110, 30:170] = True                 # the large candidate also covers the neighbour at x=150
    assert seed.whole_person(masks, [0.89, 0.08, 0.82], [(50, 30), (150, 60)], [1, 0]) == 2


def test_a_candidate_that_is_most_of_the_frame_or_does_not_contain_the_best_one_is_ignored():
    masks = _candidates()
    masks[1] = False
    masks[1, 0:110, 0:200] = True                   # the background
    assert seed.whole_person(masks, [0.89, 0.5, 0.2], [(50, 30)], [1]) == 2      # not the background, the next best
    masks = _candidates()
    masks[2] = False
    masks[2, 60:110, 80:120] = True                 # elsewhere: does not hold the click
    masks[1] = False
    assert seed.whole_person(masks, [0.89, 0.3, 0.2], [(50, 30)], [1]) == 0


def test_a_shirt_under_an_open_jacket_still_grows_to_the_whole_body_but_a_crowd_does_not():
    masks = np.zeros((3, 400, 600), bool)
    masks[0, 100:160, 100:160] = True               # the shirt, SAM 2's confident answer
    masks[2, 100:170, 100:160] = True
    masks[1, 40:340, 80:200] = True                 # the whole body: ten times the shirt in area, but one person tall
    assert seed.whole_person(masks, [0.78, 0.2, 0.75], [(120, 115)], [1]) == 1
    masks[1] = False
    masks[1, 100:200, 20:580] = True                # a wall of people: wider than tall
    assert seed.whole_person(masks, [0.78, 0.2, 0.75], [(120, 115)], [1]) != 1


def test_one_person_with_a_shirt_only_mask_does_not_ruin_the_camera_fit():
    W, H = 1280, 720
    f, cx, cy = stage.FOCAL_PER_WIDTH * W, W / 2, H / 2
    eye, pitch = 1.1, .12
    ground = np.array([[-2.0, 4.0], [0.2, 4.6], [2.2, 5.2]])
    n = 40
    box, foot, seen = np.zeros((n, 3, 4)), np.zeros((n, 3, 2)), np.ones((n, 3), bool)
    for k, (x, y) in enumerate(ground):
        feet = stage.floor_to_pixel(np.array([x, y]), f, cx, cy, eye, pitch)
        head = stage.floor_to_pixel(np.array([x, y]), f, cx, cy, eye, pitch, z=1.7)
        left = stage.floor_to_pixel(np.array([x - .22, y]), f, cx, cy, eye, pitch)
        right = stage.floor_to_pixel(np.array([x + .22, y]), f, cx, cy, eye, pitch)
        box[:, k] = (left[0], head[1], right[0], feet[1])
        foot[:, k] = feet
    S = np.repeat(np.eye(3)[None], n, 0)
    good = stage.geometry(S, box, foot, seen, W, H, 1.7)
    # person 2 is only the shirt: the box is the top quarter of the body and the "foot" sits at its bottom edge
    bad_box, bad_foot = box.copy(), foot.copy()
    cut = box[:, 1, 1] + .3 * (box[:, 1, 3] - box[:, 1, 1])
    bad_box[:, 1, 3] = cut
    bad_foot[:, 1, 1] = cut
    middle = (box[:, 1, 0] + box[:, 1, 2]) / 2
    half = .2 * (cut - box[:, 1, 1])                 # narrow enough to pass for a person standing with arms down
    bad_box[:, 1, 0], bad_box[:, 1, 2] = middle - half, middle + half
    bad = stage.geometry(S, bad_box, bad_foot, seen, W, H, 1.7)
    assert not good["fallback"] and not bad["fallback"]
    assert abs(good["eye"] - eye) < .15
    assert abs(bad["eye"] - good["eye"]) < .15 and abs(bad["pitch_deg"] - good["pitch_deg"]) < 1.5


def watched_finder(*people):
    """A finder whose windows are only noted down. It sees each `(box, biggest window, score)` in a window that holds all
    of the box and is small enough."""
    finder, looked = detect.PoseFinder(runner=object()), []

    def window(image, x0, y0, side):
        looked.append((x0, y0, side))
        return [detect.Cand(box=np.array(box, float), score=score, pts=np.zeros((17, 3))) for box, biggest, score in people
                if side <= biggest and x0 <= box[0] and y0 <= box[1] and box[2] <= x0 + side and box[3] <= y0 + side]

    finder.window = window
    return finder, looked


SCREEN = np.zeros((360, 640, 3), np.uint8)
STANDING = ([200, 80, 320, 330], 1e9, .9)               # seen in any window that holds all of them
FAR_AWAY = ([430, 220, 470, 300], 200, .9)              # only a small window sees them


def boxes(found):
    return [list(c.box) for c in found]


def test_the_find_button_still_looks_everywhere():
    finder, looked = watched_finder()
    assert finder.scan(SCREEN) == [] and len(looked) == 51


def test_a_search_at_a_spot_stops_once_someone_is_there():
    finder, looked = watched_finder(STANDING)
    assert boxes(finder.at(SCREEN, [(260, 200)])) == [STANDING[0]] and len(looked) == 1     # seen in the whole frame
    finder, looked = watched_finder(FAR_AWAY)
    assert boxes(finder.at(SCREEN, [(450, 260)])) == [FAR_AWAY[0]]
    sees = [side <= 200 and x0 <= 430 and y0 <= 220 and 470 <= x0 + side and 300 <= y0 + side for x0, y0, side in looked]
    assert sees.index(True) == len(looked) - 1 < 19                                  # the first that can see them is last


def test_a_search_at_several_spots_goes_on_until_each_has_someone():
    finder, looked = watched_finder(STANDING, FAR_AWAY)
    assert boxes(finder.at(SCREEN, [(450, 260), (260, 200), (250, 300)])) == [FAR_AWAY[0], STANDING[0]]
    assert all(x0 <= 450 < x0 + side and y0 <= 260 < y0 + side for x0, y0, side in looked[1:])     # the one still bare


@pytest.mark.parametrize("spot", [(600, 300), (639, 359), (0, 0), (639, 0)])
def test_a_search_at_an_empty_spot_starts_there_and_ends_everywhere(spot):
    finder, looked = watched_finder()
    assert finder.at(SCREEN, [spot]) == [] and len(set(looked)) == len(looked) == 51        # as the button does
    here = [x0 <= spot[0] <= x0 + side and y0 <= spot[1] <= y0 + side for x0, y0, side in looked]
    assert 1 < sum(here) < 20 and all(here[:sum(here)])


def test_a_pose_that_reaches_out_of_its_window_is_found_where_it_reaches():
    # Only small windows around the head see this person, and the model puts the legs far below them.
    body = detect.Cand(box=np.array([430., 40, 470, 330]), score=.6, pts=np.zeros((17, 3)))
    finder, looked = watched_finder()

    def window(image, x0, y0, side):
        looked.append((x0, y0, side))
        return [body] if side < 200 and x0 <= 430 and 470 <= x0 + side and y0 <= 40 else []

    finder.window = window
    assert boxes(finder.scan(SCREEN)) == [list(body.box)]
    looked.clear()
    assert boxes(finder.at(SCREEN, [(450, 320)])) == [list(body.box)] and len(looked) < 51


def test_a_tall_frame_is_not_searched_twice_in_the_same_window():
    finder, looked = watched_finder()
    assert finder.at(np.zeros((640, 360, 3), np.uint8), [(180, 320)]) == []
    assert len(set(looked)) == len(looked) > 5


def test_someone_beside_the_spot_does_not_end_the_search():
    # The margin around a person is a share of that person, as on the screen, not of the frame.
    big, small = ([100, 40, 300, 340], 1e9, .9), ([322, 200, 346, 260], 200, .6)
    finder, _ = watched_finder(big, small)
    assert boxes(finder.at(SCREEN, [(330, 230)])) == [small[0]]
    assert boxes(finder.at(SCREEN, [(314, 230)])) == [big[0]]
    # Half of this person is outside the picture. Only the visible part counts, because the screen knows no other.
    finder, _ = watched_finder()
    finder.whole = lambda image: [detect.Cand(box=np.array([-300., 40, 100, 340]), score=.9, pts=np.zeros((17, 3)))]
    assert finder.at(SCREEN, [(115, 200)]) == [] and len(finder.at(SCREEN, [(106, 200)])) == 1


def test_a_better_look_at_part_of_someone_does_not_hide_the_rest():
    # Two detections of one person: the surer one ends at the hips, and the click is on the feet.
    upper, whole = ([200, 80, 320, 200], 250, .9), ([200, 80, 320, 330], 400, .5)
    finder, _ = watched_finder(upper, whole)
    finder.whole = lambda image: finder.window(image, 100, 0, 240)
    assert boxes(finder.scan(SCREEN)) == [upper[0]]
    assert boxes(finder.at(SCREEN, [(260, 320)])) == [whole[0]]


def one_person(**heights):
    """A finder whose pose model sees one person, 40 px wide, in the whole frame and no one in a smaller window. The
    heights are of the nose, shoulders, hips, knees, feet and hands (or of the left and the right one)."""
    from types import SimpleNamespace as Namespace

    joints = dict(nose=range(11), shoulders=(11, 12), hands=range(13, 23), hips=(23, 24), knees=(25, 26), feet=range(27, 33))
    pose, looked = [None] * 33, []
    for part, numbers in joints.items():
        for i, number in enumerate(numbers):
            y = heights[part][i % 2] if isinstance(heights[part], tuple) else heights[part]
            pose[number] = Namespace(x=(300 + 40 * (i % 2)) / 640, y=(y + 140) / 640, visibility=1.)

    def look(crop):
        looked.append(crop)
        return Namespace(pose_landmarks=[pose] if len(looked) == 1 else [])

    return detect.PoseFinder(runner=Namespace(pose_lm=Namespace(detect=look), _image=lambda crop: crop))


@pytest.mark.parametrize("heights", [
    dict(nose=280, shoulders=240, hips=150, knees=90, feet=30, hands=330),                    # a handstand
    dict(nose=230, shoulders=220, hips=150, knees=180, feet=260, hands=290),                  # bent over backwards
    dict(nose=80, shoulders=110, hips=190, knees=(100, 250), feet=(40, 320), hands=150)])     # a high kick
def test_a_click_on_any_part_of_the_body_is_on_that_person(heights):
    for y in np.unique([value for value in heights.values() for value in np.atleast_1d(value)]):
        assert len(one_person(**heights).at(SCREEN, [(320, y)])) == 1, y
    assert one_person(**heights).at(SCREEN, [(500, 200)]) == []


def test_the_find_button_keeps_its_box_from_the_head_to_the_feet():
    upright = dict(nose=60, shoulders=100, hips=180, knees=250, feet=320, hands=20)
    assert np.allclose(boxes(one_person(**upright).scan(SCREEN)), [[300, 46, 340, 320]])
    assert np.allclose(boxes(one_person(**upright).at(SCREEN, [(320, 25)])), [[300, 20, 340, 320]])       # a raised hand


def test_the_find_step_looks_at_the_spots_it_is_given(tmp_path, monkeypatch):
    from motion.backends import people

    seen = []

    class Finder:
        def __init__(self, num_poses):
            pass

        def scan(self, image):
            seen.append("everywhere")
            return []

        def at(self, image, spots):
            seen.append(spots)
            return []

        def close(self):
            pass

    monkeypatch.setattr(people, "PoseFinder", Finder)
    monkeypatch.setattr(people, "check_file", lambda name: None)
    monkeypatch.setattr(people.video, "frame_at", lambda path, w, h, frame: SCREEN)
    (tmp_path / "clip.json").write_text(json.dumps({"width": 641, "height": 361, "frames": 8, "sha256": "x"}),
                                        encoding="utf-8")
    for selection in ({"frame": 0, "points": [[.5, .25], [1, 1]]}, {"frame": 0}):
        people.find({"folder": str(tmp_path), "selection": selection}, lambda *args: None)
    assert seen == [[(320.0, 90.0), (640.0, 360.0)], "everywhere"]

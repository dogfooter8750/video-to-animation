# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""From the points of a face to its 52 values. The face is made up (`made_up_face.py`), so what it does is known."""
import tracemalloc

import numpy as np
import pytest

from made_up_face import ARRAYS, FACE, NAMES, REST, TABLE, Person, turned
from motion.io import read_json, sha256_file, write_json, write_npz
from motion.m3 import face, face_fit
from motion.m5 import export
from motion.m5.face_csv import SHAPES
from test_steps import small_job

AT = face.AT


def solve(person, **options):
    value, ok = face.solve(FACE, person.found, person.kp2d, person.kp3d, person.valid, person.K, person.fps, **options)
    assert value.shape == (person.n, 52) and ok.shape == (person.n,) and ok.dtype == bool
    assert np.isfinite(value).all() and value.min() >= 0 and value.max() <= 1
    assert (value[:, AT["mouthClose"]] <= value[:, AT["jawOpen"]]).all() and not value[:, AT["tongueOut"]].any()
    for left, right in (("jawLeft", "jawRight"), ("mouthLeft", "mouthRight")):
        assert not np.minimum(value[:, AT[left]], value[:, AT[right]]).any()
    return value, ok


def during(n, a, b):
    return ((np.arange(n) >= a) & (np.arange(n) < b)).astype(float)


def trusted(person, **changed):
    given = person.found | changed
    middle, _, scale = face.head_window(person.kp2d, person.kp3d, person.valid)
    return face.trust(given["read"], *(given[k].astype(float) for k in ("rot", "box", "points")), person.kp2d, person.kp3d,
                      middle, scale, person.fps)


# ---- what the face does ----------------------------------------------------------------------------------------------
def test_an_open_jaw_opens_the_mouth():
    told = []
    value, ok = solve(Person(jaw=during(40, 15, 30)), tick=told.append)
    jaw = value[:, AT["jawOpen"]]
    assert ok.all() and jaw[18:27].min() > .8 and jaw[:12].max() < .05 and jaw[33:].max() < .05
    assert told == sorted(told) and 0 < told[0] and told[-1] <= 1 and len(told) > 5


def test_lips_that_stay_together_over_an_open_jaw_do_not_cross():
    down = during(40, 10, 30)
    value, _ = solve(Person(jaw=.5 * down, towLB=down, towRB=down, towLT=down, towRT=down, rollLB=down, rollRB=down))
    assert value[15:25, AT["jawOpen"]].min() > .1         # and `solve` has compared both values in every frame


@pytest.mark.parametrize("side,other", [("Left", "Right"), ("Right", "Left")])
def test_one_eye_closes_alone(side, other):
    value, _ = solve(Person(**{"close" + side[0]: during(40, 15, 30)}))
    lid = value[:, AT["eyeBlink" + side]]
    assert lid[18:27].min() > .8 and lid[:12].max() < .1 and value[:, AT["eyeBlink" + other]].max() < .1


@pytest.mark.parametrize("name,moves", [
    ("mouthSmile", ("smileL", "smileR")), ("browOuterUp", ("outerL", "outerR")), ("jaw", ("jawLeft", "jawRight")),
    ("mouth", ("mouthLeft", "mouthRight"))])
def test_left_and_right_are_the_character_s(name, moves):
    value, _ = solve(Person(**{moves[0]: during(40, 5, 18), moves[1]: during(40, 23, 36)}))
    left, right = value[:, AT[name + "Left"]], value[:, AT[name + "Right"]]
    assert left[9:14].min() > right[9:14].max() + .2 and right[27:32].min() > left[27:32].max() + .2


def test_a_smile_that_never_ends_is_not_the_shape_of_the_face(monkeypatch):
    mouth = face_fit.Mouth(FACE)
    calm = lambda **moves: REST + sum(far * ARRAYS["move"][NAMES.index(name)] for name, far in moves.items())
    assert mouth.held(REST) == 0
    assert mouth.held(calm(stretchL=1, stretchR=1)) == 0             # a wide mouth, but its corners are not raised
    assert mouth.held(calm(smileL=1, smileR=1)) > .3
    grin = [AT[name + side] for name in face_fit.GRIN for side in ("Left", "Right")]
    person = Person(smileL=.9, smileR=.9, stretchL=.5, stretchR=.5, dimpleL=.5, dimpleR=.5)
    found = solve(person)[0][:, grin].sum(1)
    monkeypatch.setattr(face_fit, "USUAL_WIDTH", 9.)                 # as if every mouth were usual
    assert found.min() > solve(person)[0][:, grin].sum(1).max() + .3


def test_the_two_sides_of_the_lower_lip_go_down_together_in_a_wide_grin():
    grin = dict.fromkeys([name + side for name in ("smile", "stretch", "dimple", "upper") for side in "LR"], during(40, 10, 40))
    value, _ = solve(Person(jaw=.5 * during(40, 10, 40), mouthRight=.3 * during(40, 10, 40), **grin))       # not quite even
    left, right = value[:, AT["mouthLowerDownLeft"]], value[:, AT["mouthLowerDownRight"]]
    assert np.abs(left - right).max() < .15                          # half a value apart without `LOWER`
    value, _ = solve(Person(lowerL=during(40, 15, 30), jaw=.3 * during(40, 15, 30)))      # and one side alone when that was seen
    assert value[18:27, AT["mouthLowerDownLeft"]].min() > value[18:27, AT["mouthLowerDownRight"]].max() + .1


def test_the_eyes_look_the_same_way():
    look = during(40, 15, 30)
    value, _ = solve(Person(lookLeftL=look, lookLeftR=look))
    assert min(value[18:27, AT["eyeLookOutLeft"]].min(), value[18:27, AT["eyeLookInRight"]].min()) > .5
    assert max(value[:, AT["eyeLookInLeft"]].max(), value[:, AT["eyeLookOutRight"]].max()) < .1


def test_where_a_small_face_looks_is_believed_only_when_it_is_steady():
    """An eye a few pixels wide: the iris of a dark face jumps about, and a character would roll its eyes."""
    look, looks = during(40, 15, 30), [i for name, i in AT.items() if name.startswith("eyeLook")]
    noise = np.random.default_rng(3).normal(0, 1, (40, 1, 2))
    for size, height in (((240, 180), 54), ((1280, 960), 288)):
        shot = Person(size=size, lookLeftL=look, lookLeftR=look)
        assert abs(np.ptp(shot.found["points"][0, :, 1]) / height - 1) < .05
        assert solve(shot)[0][18:27, AT["eyeLookOutLeft"]].min() > .5           # small or not, a steady look is a look
        for iris in (468, 473):
            shot.found["points"][:, iris:iris + 5, :2] += noise * height / 54
        value, _ = solve(shot)
        assert value[:, looks].any() == (height > face_fit.SIZE_PX)


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (np.linspace(-50, 50, 40), 10 * np.sin(np.arange(40) / 5)),
                                       (0, np.linspace(-20, 20, 40))], ids=["still", "turning", "nodding"])
def test_a_face_that_does_nothing_stays_near_zero(yaw, pitch):
    value, ok = solve(Person(yaw=yaw, pitch=pitch))
    assert ok.all() and value.max() < .25 and value.mean() < .01


def test_the_far_half_of_a_turned_face_follows_the_near_half():
    value = np.zeros((3, 52))
    value[:, [AT["mouthSmileLeft"], AT["eyeLookOutLeft"], AT["jawLeft"]]] = .8
    value[:, [AT["mouthSmileRight"], AT["eyeLookInRight"]]] = .2
    out = face.near_side(value, np.array([0., 60, -60]))
    pair = lambda *names: out[:, [AT[name] for name in names]].tolist()
    assert pair("mouthSmileLeft", "mouthSmileRight") == [[.8, .2], [.2, .2], [.8, .8]]
    assert pair("eyeLookOutLeft", "eyeLookInRight") == [[.8, .2], [.2, .2], [.8, .8]]
    assert pair("jawLeft", "jawRight") == [[.8, 0]] * 3


@pytest.mark.parametrize("yaw,near,far", [(58, "R", "L"), (-58, "L", "R")])
def test_a_turned_face_blinks_with_the_eye_that_is_seen(yaw, near, far):
    assert np.allclose(face.turn(turned([yaw], [0])), yaw)    # positive towards the character's left
    lids = [AT["eyeBlinkLeft"], AT["eyeBlinkRight"]]
    value, ok = solve(Person(yaw=yaw, **{"close" + near: during(40, 15, 30)}))
    assert ok.all() and value[18:27, lids].min() > .7
    assert solve(Person(yaw=yaw, **{"close" + far: during(40, 15, 30)}))[0][:, lids].max() < .2


# ---- which frames are believed ---------------------------------------------------------------------------------------
def test_a_face_is_believed_only_where_it_can_be():
    shot = Person(40)
    assert trusted(shot).all()
    shot.lose(slice(10, 20))
    edge = round(face.EDGE_S * 30)
    expected = np.ones(40, bool)
    expected[10 - edge:20 + edge] = False                     # the frames next to a gap are left out too
    assert np.array_equal(trusted(shot), expected)
    shot.lose(slice(27, 30))                                  # three frames remain between two gaps
    expected[27 - edge:30 + edge] = False
    assert np.array_equal(trusted(shot), expected) and expected[20 + edge:27 - edge].sum() == 3
    shot.lose(slice(26, 27))                                  # and two are too short a piece
    expected[20:27] = False
    assert np.array_equal(trusted(shot), expected)


def person_at(shot, place):
    """Where a place on the face is seen, meters from its middle to the right and down in the picture."""
    return shot.kp2d[:1, :5].mean(1) + shot.K[0, 0] * np.array(place) / shot.kp3d[0, :5, 2].mean()


def test_a_covered_face_is_not_believed():
    shot = Person(40)
    shot.cover(slice(20, 40))
    assert np.array_equal(trusted(shot), np.arange(40) < 20 - round(face.EDGE_S * 30))
    shot.kp3d[20:, 21:42, 2] = 1.2                            # behind the head it hides nothing
    assert trusted(shot).all()
    shot.kp3d[20:, 21:42, 2] = .93                            # nor behind the nose, at the side of the head
    assert trusted(shot).all()
    for place, hidden in (((0, -.02), True), ((.03, .042), True), ((-.11, 0), False), ((0, .15), False)):
        shot.kp3d[20:, 21:42] = (*place, .8)                  # an eye, the lips, next to the face, under the chin
        shot.kp2d[20:, 21:42] = person_at(shot, place)
        assert trusted(shot)[20:].any() != hidden
    shot.kp3d[20:, 21:42, 2] = 1.2
    shot.kp3d[20:, [8, 41]] = (0, 0, .7)                      # a forearm covers it without a hand
    shot.kp2d[20:, [8, 41]] = shot.seen(shot.kp3d[20:, [8, 41]])
    assert not trusted(shot)[20:].any()


def test_a_face_that_cannot_be_this_head_is_not_believed():
    shot = Person(40)
    small = np.concatenate([[[300, 230, 340, 230 + face.SMALL_PX - 1]]] * 40).astype(float)
    for changed in ({"rot": Person(40, yaw=50).found["rot"]}, {"box": shot.found["box"] + 60}, {"box": small}):
        assert not trusted(shot, **changed).any()
    assert trusted(shot, rot=Person(40, yaw=35).found["rot"]).all()       # the two models never agree exactly
    assert trusted(Person(40, yaw=65)).all() and not trusted(Person(40, yaw=75)).any() and not trusted(Person(40, yaw=-75)).any()


# ---- where nothing was read ------------------------------------------------------------------------------------------
def test_a_short_gap_is_bridged_and_a_long_one_relaxes_the_face():
    shot = Person(120, jaw=np.linspace(0, 1, 120))
    shot.lose(slice(20, 24))
    shot.lose(slice(50, 100))
    value, ok = solve(shot)
    jaw = value[:, AT["jawOpen"]]
    assert not ok[20:24].any() and not ok[50:100].any() and ok[30:45].all() and ok[105:].all()
    assert jaw[15] < jaw[22] < jaw[29] and abs(jaw[22] - (jaw[15] + jaw[29]) / 2) < .08
    assert jaw[45] > .2 and jaw[70:80].max() < .02 and jaw[105] > .6       # it closes, and comes back as it was
    assert np.abs(np.diff(jaw)).max() < .25


def test_the_ends_without_a_face_are_at_rest():
    shot = Person(90, jaw=.4 + .6 * during(90, 40, 60))
    shot.lose(slice(0, 30))
    shot.lose(slice(65, 90))
    value, _ = solve(shot)
    assert value[:15].max() < .02 and value[82:].max() < .02 and value[45:55, AT["jawOpen"]].min() > .3


def test_too_few_frames_are_no_performance():
    shot = Person(20)
    shot.lose(slice(0, 20))
    value, ok = solve(shot)
    assert not value.any() and not ok.any()


def test_a_long_clip_does_not_fill_the_memory(monkeypatch):
    monkeypatch.setattr(face_fit, "ROUNDS", 2)                # every step runs, and the rest would only repeat them
    shot = Person(600, jaw=.5 + .5 * np.sin(np.arange(600) / 9))
    tracemalloc.start()
    try:
        value, ok = solve(shot)
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert ok.all() and most < 700 * 2 ** 20


# ---- the files -------------------------------------------------------------------------------------------------------
@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "face_file", lambda: tmp_path / "mhr_face.json")
    write_json(tmp_path / "mhr_face.json", {"schema": "mhr-face/1"} | {k: v.tolist() for k, v in ARRAYS.items()})
    return small_job(tmp_path, 40, (640, 480))


def put(job, person):
    write_npz(job.path("m2", "raw-sam3dbody.npz"), kp70_2d=person.kp2d, kp70_c=person.kp3d, valid=person.valid)
    write_npz(job.path(face.RAW), **person.found)
    write_npz(job.path("m3", "refined.npz"), rot_w=np.zeros(3))


def test_the_files_are_what_the_bake_asks_for(job):
    person = Person(40, jaw=during(40, 5, 20))
    person.lose(slice(30, 40))
    put(job, person)
    assert face.write(job) == .7 == export.load_face(job.path("m3"), 40)["ok"].mean()
    record = read_json(job.path("m3/face.json"))
    assert record == {"schema": "face/1", "frames": 40, "shapes": list(SHAPES), "read": .7, "unread": [[28, 39]],
                      "refined_sha256": sha256_file(job.path("m3/refined.npz"))}
    value, ok = solve(person)
    assert np.allclose(export.load_face(job.path("m3"), 40)["value"], value, atol=1e-6)
    person.lose(slice(0, 40))                                 # read again, and now there is nothing
    put(job, person)
    assert face.write(job) == 0 and export.load_face(job.path("m3"), 40) is None
    assert not any(job.path(name).exists() for name in face.FILES) and job.path(face.RAW).exists()


def test_removing_leaves_nothing_of_the_face(job):
    put(job, Person(40))
    assert face.write(job) == 1
    face.remove(job)
    face.remove(job)
    assert not any(job.path(name).exists() for name in (*face.FILES, face.RAW)) and job.path("m3/refined.npz").exists()


def test_the_table_fits_the_code():
    assert len(NAMES) == 72 and set(TABLE["mix"]) >= {SHAPES[i] for i in face_fit.MOUTH}
    assert all(set(mix) <= set(NAMES) for mix in TABLE["mix"].values())
    assert len(TABLE["points"]["pull"]) == len(TABLE["points"]["mouth"]) == len(REST) == 478
    assert len(FACE.twins()) == len({i for pair in FACE.twins() for i in pair}) / 2 > 20

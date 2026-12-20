# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""T03 표준 골격 시험: 쉼 자세 FK = bones.txt 머리 값 · 거울(쉼) = 쉼 · 로컬↔세계 왕복 · 뼈 길이 불변 · 계약 파일 = bones.txt."""
import json
from pathlib import Path

import numpy as np
import pytest

from motion.core import rot as R
from motion.core import skeleton as sk
from tools import make_target

TOOL = Path(__file__).resolve().parents[1]
BONES_TXT = TOOL / "assets" / "mannequin" / "bones.txt"
RNG = np.random.default_rng(1210)


# --- 독립 파서(make_target 을 쓰지 않는다) ------------------------------------------------
def parse_bones_txt():
    rows = {}
    order = []
    for line in BONES_TXT.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = [c.strip() for c in line.split("|")]
        v = lambda s: np.array([float(t) for t in s.strip("()").split(",")])  # noqa: E731
        rows[f[0]] = {"parent": None if f[1] == "-" else f[1], "head": v(f[2]), "tail": v(f[3]), "length": float(f[4]),
                      "x": v(f[5]), "y": v(f[6]), "z": v(f[7])}
        order.append(f[0])
    return order, rows


@pytest.fixture(scope="module")
def T():
    return sk.load_target("mannequin26")


def random_pose(T, n, spread=0.6, rng=RNG):
    """움직이는 뼈에만 무작위 로컬 회전, 움직이지 않는 뼈는 0. `(q_local, root)`."""
    rv = rng.normal(size=(n, T.n, 3)) * spread
    rv[:, ~T.driven] = 0.0
    q = R.quat_exp(rv)
    root = rng.normal(size=(n, 3))
    return q, root


# --- 계약 파일 ------------------------------------------------------------------------------
def test_target_matches_bones_txt(T):
    order, rows = parse_bones_txt()
    assert list(T.bones) == order and T.n == 26
    for i, name in enumerate(order):
        r = rows[name]
        assert (T.parent[i] == -1) if r["parent"] is None else (T.bones[T.parent[i]] == r["parent"])
        assert np.allclose(T.rest_head[i], r["head"], atol=1e-12)
        assert abs(T.length[i] - r["length"]) < 1e-12
        # bones.txt 의 축은 3자리 반올림 — 같은 방향이다
        assert np.allclose(T.rest_R[i][:, 0], r["x"], atol=1.5e-3), name
        assert np.allclose(T.rest_R[i][:, 1], r["y"], atol=1.5e-3), name
        assert np.allclose(T.rest_R[i][:, 2], r["z"], atol=1.5e-3), name
    # 부모가 늘 자식보다 앞
    assert all(T.parent[c] < c for c in range(T.n))


def test_rest_R_is_exact_rotation_matrices(T):
    I = np.eye(3)
    assert np.abs(np.einsum("nij,nkj->nik", T.rest_R, T.rest_R) - I).max() < 1e-11
    assert np.abs(np.linalg.det(T.rest_R) - 1).max() < 1e-11
    # 로컬 Y = 머리 → 꼬리, Z = X × Y (Blender 규약)
    order, rows = parse_bones_txt()
    for i, name in enumerate(order):
        y = rows[name]["tail"] - rows[name]["head"]
        assert np.allclose(T.rest_R[i][:, 1], y / np.linalg.norm(y), atol=1e-11)
        assert np.allclose(np.cross(T.rest_R[i][:, 0], T.rest_R[i][:, 1]), T.rest_R[i][:, 2], atol=1e-11)


def test_target_facts_from_spec(T):
    assert T.bones[:3] == ("Hips", "Spine", "Spine1") and T.bones[-1] == "RightToe_End"
    assert int(T.driven.sum()) == 22
    assert sorted(np.array(T.bones)[~T.driven].tolist()) == ["HeadTop_End", "LeftToe_End", "RightToe_End", "Sword"]
    assert T.leg_length == 0.85 and np.allclose(T.hip_mid_to_root, [0, 0.02, 0])
    # 길이: 위팔 0.28 · 아래팔 0.26 · 넓적다리 0.43 · 정강이 0.42
    d = lambda a, b: np.linalg.norm(T.rest_head[T.i(a)] - T.rest_head[T.i(b)])  # noqa: E731
    assert abs(d("LeftForeArm", "LeftArm") - 0.28) < 1e-9 and abs(d("LeftHand", "LeftForeArm") - 0.26) < 1e-9
    assert abs(d("LeftLeg", "LeftUpLeg") - 0.43) < 1e-9 and abs(d("LeftFoot", "LeftLeg") - 0.42) < 1e-9
    assert abs(T.rest_head[T.i("LeftFoot")][2] - 0.08) < 1e-12  # 발목 높이
    assert abs(T.rest_head[T.i("Hips")][2] - 0.95) < 1e-12
    # 엉덩이 관절(*UpLeg 머리) 높이 0.93 m · 좌우 ±0.09 m
    assert np.allclose(T.rest_head[T.i("LeftUpLeg")], [0.09, 0, 0.93]) and np.allclose(T.rest_head[T.i("RightUpLeg")], [-0.09, 0, 0.93])
    # Hips 로컬 축: X = +X, Y = +Z, Z = −Y(몸 정면)
    assert np.allclose(T.rest_R[0], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    # 오른손 로컬 축: X = +Z, Y = −X, Z = −Y → 칼끝 방향(로컬 +Z) = 세계 −Y
    RH = T.rest_R[T.i("RightHand")]
    assert np.allclose(RH[:, 0], [0, 0, 1]) and np.allclose(RH[:, 1], [-1, 0, 0]) and np.allclose(RH[:, 2], [0, -1, 0])


def test_mirror_pairs_and_humanoid(T):
    assert np.array_equal(T.mirror[T.mirror], np.arange(T.n))  # 대합
    assert T.bones[T.mirror[T.i("LeftArm")]] == "RightArm" and T.mirror[T.i("Spine")] == T.i("Spine")
    assert set(T.humanoid) == set(np.array(T.bones)[T.driven])  # 움직이는 22뼈가 모두 Unity 사람 뼈에 대응
    assert T.humanoid["LeftArm"] == "LeftUpperArm" and T.humanoid["RightLeg"] == "RightLowerLeg"
    assert T.humanoid["Spine1"] == "Chest" and T.humanoid["Spine2"] == "UpperChest" and T.humanoid["LeftToeBase"] == "LeftToes"
    assert len(set(T.humanoid.values())) == 22


def test_contract_file_is_exactly_what_make_target_builds():
    on_disk = json.loads((TOOL / "targets" / "mannequin26.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(make_target.dumps(make_target.build()))
    assert make_target.main(["--check"]) == 0
    assert not (TOOL / "targets" / "mannequin26.json").read_bytes().startswith(b"\xef\xbb\xbf")
    assert on_disk["schema"] == "target/1" and on_disk["skeleton"] == "mannequin26/1"
    assert (on_disk["forward"], on_disk["up"], on_disk["left"]) == ("-Y", "+Z", "+X")
    assert on_disk["fbx_args"]["axis_forward"] == "-Z" and on_disk["fbx_args"]["bake_anim_force_startend_keying"] is True
    assert on_disk["grip"]["local"] == [-0.01, 0.075, 0.0] and on_disk["grip"]["hilt_back"] == 0.14
    assert (TOOL / on_disk["blend"]).is_file()


def test_load_target_missing_and_cached(T):
    with pytest.raises(FileNotFoundError):
        sk.load_target("nope")
    assert sk.load_target("mannequin26") is T


# --- FK ---------------------------------------------------------------------------------------
def test_rest_pose_fk_equals_bones_txt_heads(T):
    order, rows = parse_bones_txt()
    rot, root = sk.rest_pose(T)
    heads = sk.fk_heads(T, rot, root)
    assert heads.shape == (26, 3)
    for i, name in enumerate(order):
        assert np.allclose(heads[i], rows[name]["head"], atol=1e-12), name
    # 프레임 차원이 있어도 같다
    rot, root = sk.rest_pose(T, shape=(5,))
    assert np.allclose(sk.fk_heads(T, rot, root)[3], heads, atol=1e-12)
    # 쉼 자세의 로컬 회전은 모두 단위
    assert np.allclose(np.abs(sk.local_from_world(T, rot)[..., 0]), 1.0, atol=1e-12)
    assert np.allclose(sk.hips_channel(T, root), 0, atol=1e-12)


def test_fk_matches_homogeneous_matrix_chain(T):
    """4×4 동차 행렬 사슬로 따로 쌓은 값과 같다."""
    q, root = random_pose(T, 20)
    rot_w = sk.world_from_local(T, q)
    heads = sk.fk_heads(T, rot_w, root)
    order, rows = parse_bones_txt()
    for f in range(20):
        Lm = R.mat_from_quat(q[f])
        M = [None] * T.n
        for c in range(T.n):
            p = T.parent[c]
            A = np.eye(4)
            if p < 0:
                A[:3, :3] = T.rest_R[c] @ Lm[c]
                A[:3, 3] = root[f]
                M[c] = A
            else:
                A[:3, :3] = T.rest_R[p].T @ T.rest_R[c] @ Lm[c]
                A[:3, 3] = T.rest_R[p].T @ (rows[order[c]]["head"] - rows[order[p]]["head"])
                M[c] = M[p] @ A
            assert np.allclose(M[c][:3, 3], heads[f, c], atol=1e-12)
            assert R.ang(M[c][:3, :3], R.mat_from_quat(rot_w[f, c])) < 1e-7


def test_bone_lengths_never_change(T):
    q, root = random_pose(T, 200, spread=1.2)
    heads = sk.fk_heads(T, sk.world_from_local(T, q), root)
    for c in range(1, T.n):
        p = T.parent[c]
        d = np.linalg.norm(heads[:, c] - heads[:, p], axis=-1)
        rest = np.linalg.norm(T.rest_head[c] - T.rest_head[p])
        assert np.abs(d - rest).max() < 1e-12, T.bones[c]


def test_fk_is_equivariant_to_world_transform(T):
    q, root = random_pose(T, 10)
    rot_w = sk.world_from_local(T, q)
    heads = sk.fk_heads(T, rot_w, root)
    Q = R.mat_from_quat(R.quat_normalize(RNG.normal(size=4)))
    t = RNG.normal(size=3)
    rot_w2 = R.quat_from_mat(Q @ R.mat_from_quat(rot_w))
    heads2 = sk.fk_heads(T, rot_w2, root @ Q.T + t)
    assert np.allclose(heads2, heads @ Q.T + t, atol=1e-12)
    # 뿌리 이외 뼈의 로컬 회전은 몸 전체를 돌려도 같다
    L1, L2 = sk.local_from_world(T, rot_w), sk.local_from_world(T, rot_w2)
    assert np.abs(np.abs(np.sum(L1[:, 1:] * L2[:, 1:], axis=-1)) - 1).max() < 1e-12


# --- 로컬 ↔ 세계 ----------------------------------------------------------------------------------
def test_local_world_roundtrip(T):
    q, root = random_pose(T, 300, spread=0.9)
    rot_w = sk.world_from_local(T, q)
    assert np.abs(np.linalg.norm(rot_w, axis=-1) - 1).max() < 1e-12
    q2 = sk.local_from_world(T, rot_w)
    same = np.minimum(np.linalg.norm(q - q2, axis=-1), np.linalg.norm(q + q2, axis=-1))
    assert same.max() < 1e-12
    # 세계 → 로컬 → 세계
    rot_w3 = RNG.normal(size=(50, T.n, 4))  # 임의의 세계 회전도 왕복된다
    rot_w3 = R.quat_normalize(rot_w3)
    back = sk.world_from_local(T, sk.local_from_world(T, rot_w3))
    d = np.minimum(np.linalg.norm(back - rot_w3, axis=-1), np.linalg.norm(back + rot_w3, axis=-1))
    assert d.max() < 1e-12


def test_world_from_local_with_hips_rot(T):
    q, root = random_pose(T, 30)
    hips = R.quat_normalize(RNG.normal(size=(30, 4)))
    rot_w = sk.world_from_local(T, q, hips_rot=hips)
    # Hips 의 세계 회전은 준 값 그대로
    assert np.abs(np.abs(np.sum(rot_w[:, 0] * hips, axis=-1)) - 1).max() < 1e-12
    # 나머지 뼈의 로컬은 q 그대로 되돌아온다(Hips 칸은 hips_rot 이 정한다)
    L = sk.local_from_world(T, rot_w)
    assert np.abs(np.abs(np.sum(L[:, 1:] * q[:, 1:], axis=-1)) - 1).max() < 1e-12
    # hips_rot 을 쉼 회전으로 주면 q 의 Hips 가 단위일 때의 기본값과 같다
    q0 = q.copy()
    q0[:, 0] = [1, 0, 0, 0]
    a = sk.world_from_local(T, q0)
    b = sk.world_from_local(T, q0, hips_rot=np.broadcast_to(sk.rest_rot(T)[0], (30, 4)))
    assert np.abs(np.abs(np.sum(a * b, axis=-1)) - 1).max() < 1e-12


def test_local_from_world_hemisphere_option(T):
    q, _ = random_pose(T, 60, spread=2.5)
    rot_w = sk.world_from_local(T, q)
    L = sk.local_from_world(T, rot_w, hemi=True)
    assert np.all(np.sum(L[1:] * L[:-1], axis=-1) >= 0)


def test_hips_channel_roundtrip(T):
    root = RNG.normal(size=(40, 3))
    loc = sk.hips_channel(T, root)
    assert np.allclose(sk.root_from_channel(T, loc), root, atol=1e-12)
    # 쉼 자세 높이에서의 변위는 Hips 로컬 축으로 적힌다: 위(+Z)로 0.1 → 로컬 Y +0.1
    assert np.allclose(sk.hips_channel(T, T.rest_head[0] + [0, 0, 0.1]), [0, 0.1, 0], atol=1e-12)
    # 앞(−Y)으로 0.1 → 로컬 Z +0.1
    assert np.allclose(sk.hips_channel(T, T.rest_head[0] + [0, -0.1, 0]), [0, 0, 0.1], atol=1e-12)


# --- 거울 ---------------------------------------------------------------------------------------------
def test_mirror_of_rest_is_rest(T):
    """쉼 자세는 좌우(X) 대칭이라 좌우 거울에 대해서만 쉼을 보존한다(깊이 거울은 몸 정면을 뒤집는다)."""
    rot, _ = sk.rest_pose(T)
    out = sk.mirror(T, rot, sk.SIGMA_LR)
    d = np.minimum(np.linalg.norm(out - rot, axis=-1), np.linalg.norm(out + rot, axis=-1))
    assert d.max() < 1e-12


def test_mirror_is_involution(T):
    q, _ = random_pose(T, 80)
    rot_w = sk.world_from_local(T, q)
    for sigma in (sk.SIGMA_LR, sk.SIGMA_DEPTH, np.eye(3) - 2 * np.outer([0.3, 0.5, 0.8], [0.3, 0.5, 0.8]) / 0.98):
        twice = sk.mirror(T, sk.mirror(T, rot_w, sigma), sigma)
        # 움직이는 뼈는 정확히 돌아오고, 움직이지 않는 뼈는 부모를 따라간다(로컬 0)
        d = np.minimum(np.linalg.norm(twice - rot_w, axis=-1), np.linalg.norm(twice + rot_w, axis=-1))
        assert d.max() < 1e-9


def test_mirror_reflects_geometry(T):
    """거울에 비친 자세의 뼈 머리 = 원래 자세의 짝 뼈 머리를 Σ 로 비춘 것(뿌리는 Σ·root)."""
    q, root = random_pose(T, 60)
    rot_w = sk.world_from_local(T, q)
    heads = sk.fk_heads(T, rot_w, root)
    no_sword = np.array([i for i in range(T.n) if T.bones[i] != "Sword"])  # Sword 는 짝이 자기 자신이라 비교에서 뺀다
    v = np.array([0.3, 0.5, 0.8])
    refl = np.eye(3) - 2 * np.outer(v, v) / (v @ v)  # 임의의 평면 반사
    for sigma in (sk.SIGMA_LR, sk.SIGMA_DEPTH, refl):
        rot_m = sk.mirror(T, rot_w, sigma)
        root_m = root @ np.asarray(sigma).T
        heads_m = sk.fk_heads(T, rot_m, root_m)
        expect = np.einsum("ij,fbj->fbi", sigma, heads[:, T.mirror])
        assert np.allclose(heads_m[:, no_sword], expect[:, no_sword], atol=1e-10)
        # 거울 자세도 같은 뼈 길이
        d0 = np.linalg.norm(heads[:, 1:] - heads[:, T.parent[1:]], axis=-1)
        d1 = np.linalg.norm(heads_m[:, 1:] - heads_m[:, T.parent[1:]], axis=-1)
        assert np.abs(d0 - d1).max() < 1e-10


def test_mirror_rejects_non_reflection(T):
    rot, _ = sk.rest_pose(T)
    with pytest.raises(ValueError):
        sk.mirror(T, rot, np.eye(3))
    with pytest.raises(ValueError):
        sk.mirror(T, rot, np.diag([-1.0, 1.0]))


def test_mirror_swaps_left_and_right_for_world_lr(T):
    """왼팔을 들면(앞으로 90°) 거울에서는 오른팔이 같은 동작."""
    q = np.broadcast_to(R.quat_identity((T.n,)), (T.n, 4)).copy()
    q[T.i("LeftArm")] = R.quat_from_axis_angle([1, 0, 0], np.pi / 2)  # 로컬 X: 앞으로 흔듦
    rot_w = sk.world_from_local(T, q)
    mir = sk.mirror(T, rot_w, sk.SIGMA_LR)
    L = sk.local_from_world(T, mir)
    assert np.abs(np.abs(L[T.i("RightArm")] @ R.quat_from_axis_angle([1, 0, 0], np.pi / 2)) - 1) < 1e-12
    assert np.abs(np.abs(L[T.i("LeftArm")][0]) - 1) < 1e-12  # 왼팔은 이제 쉼


# --- 발바닥 점 -----------------------------------------------------------------------------------------
def test_sole_points_rest_values(T):
    rot, root = sk.rest_pose(T)
    sp = sk.sole_points(T, rot, sk.fk_heads(T, rot, root))
    # 발목 기준 세계 벡터 뒤꿈치 (0, +0.05, −0.08) · 발볼 (0, −0.13, −0.08) · 발끝 (0, −0.21, −0.08), 발목 = (±0.09, 0, 0.08)
    assert np.allclose(sp["heel"], [[0.09, 0.05, 0.0], [-0.09, 0.05, 0.0]], atol=1e-12)
    assert np.allclose(sp["ball"], [[0.09, -0.13, 0.0], [-0.09, -0.13, 0.0]], atol=1e-12)
    assert np.allclose(sp["toe"], [[0.09, -0.21, 0.0], [-0.09, -0.21, 0.0]], atol=1e-12)


def test_sole_points_follow_pose(T):
    q, root = random_pose(T, 25)
    rot_w = sk.world_from_local(T, q)
    heads = sk.fk_heads(T, rot_w, root)
    sp = sk.sole_points(T, rot_w, heads)
    assert sp["heel"].shape == (25, 2, 3)
    # 발볼 점은 발목에서 일정한 거리(강체)
    ankles = heads[:, [T.i("LeftFoot"), T.i("RightFoot")]]
    d = np.linalg.norm(sp["ball"] - ankles, axis=-1)
    assert np.abs(d - np.hypot(0.13, 0.08)).max() < 1e-12
    # 몸 전체를 옮기면 같이 옮겨진다
    sp2 = sk.sole_points(T, rot_w, sk.fk_heads(T, rot_w, root + [1, 2, 3]))
    assert np.allclose(sp2["toe"], sp["toe"] + [1, 2, 3], atol=1e-12)
    # 발끝(발가락 뼈) 점은 ToeBase 를 따라 돈다: ToeBase 만 위로 접으면 발끝 점이 올라간다
    q0 = np.broadcast_to(R.quat_identity((T.n,)), (T.n, 4)).copy()
    q0[T.i("LeftToeBase")] = R.quat_from_axis_angle([1, 0, 0], -0.5)  # 로컬 X 회전(방향 시험)
    r0 = sk.world_from_local(T, q0)
    s0 = sk.sole_points(T, r0, sk.fk_heads(T, r0, T.rest_head[0]))
    assert abs(s0["toe"][0, 2]) > 0.01 and abs(s0["toe"][1, 2]) < 1e-12 and np.allclose(s0["heel"][0], [0.09, 0.05, 0], atol=1e-12)


def test_bone_dirs_at_rest(T):
    rot, _ = sk.rest_pose(T)
    d = sk.bone_dirs(T, rot)
    assert np.allclose(d[T.i("Spine")], [0, 0, 1]) and np.allclose(d[T.i("LeftArm")], [1, 0, 0]) and np.allclose(d[T.i("RightArm")], [-1, 0, 0])
    assert np.allclose(d[T.i("LeftUpLeg")], [0, 0, -1])

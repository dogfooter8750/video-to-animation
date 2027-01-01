# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""표준 골격(마네킹 26뼈) 계산 (T03). 엔진 기술 설계 1.3절.

`Target` 은 `targets/<이름>.json`(대상 리그 계약, 6.5절)을 읽은 것이다. 뼈 번호 = 계약 파일의 `bones[]` 차례
(`Hips` `Spine` … 부모가 늘 자식보다 앞).

회전은 모두 **단위 쿼터니언 `[w,x,y,z]`** 배열 `rot[..., 26, 4]` 로 주고받는다(앞쪽 차원 = 프레임). 좌표계는 부르는 쪽이 정한다 —
`rot_c`(카메라 좌표) 든 `rot_w`(세계 좌표) 든 같은 식이다. `root` = `Hips` **머리** 위치 `[..., 3]`.

식(1.3절):
    FK 머리:   head[Hips] = root
               head[c]    = head[p] + Rw[p] · (rest_R[p]ᵀ · (rest_head[c] − rest_head[p]))
    로컬 회전: L[Hips] = rest_R[Hips]ᵀ · Rw[Hips]
               L[c]    = (rest_R[p]ᵀ · rest_R[c])ᵀ · (Rw[p]ᵀ · Rw[c])        ⇔  Rw[c] = Rw[p] · rest_R[p]ᵀ · rest_R[c] · L[c]
    Hips 위치 채널 = rest_R[Hips]ᵀ · (root − rest_head[Hips])
    좌우 거울:  Rmir[b] = Σ · Rw[짝(b)] · diag(−1, 1, 1)         (Σ = 반사 3×3, 행렬식 +1 인 회전이 된다)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..io import read_json
from . import rot as R

TOOL_DIR = Path(__file__).resolve().parents[2]
TARGETS_DIR = TOOL_DIR / "targets"

#: 거울 식의 `diag(−1, 1, 1)` — 좌우 짝 뼈의 쉼 자세 축은 로컬 X 만 반대다
MIRROR_LOCAL = np.diag([-1.0, 1.0, 1.0])
#: 세계(`W`) · 표준 골격 기준의 좌우 반사: 캐릭터 왼쪽 +X ↔ 오른쪽 −X
SIGMA_LR = np.diag([-1.0, 1.0, 1.0])
#: 카메라 좌표의 깊이 거울(M3 가 앞뒤 뒤집힘 가설에 쓴다, 5.1절)
SIGMA_DEPTH = np.diag([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class Target:
    name: str
    bones: tuple
    idx: dict
    parent: np.ndarray        # [26] 부모 번호(뿌리는 −1)
    rest_head: np.ndarray     # [26,3] 쉼 자세 뼈 머리(Blender 세계)
    rest_R: np.ndarray        # [26,3,3] 열 = 로컬 X · Y · Z 축(세계)
    length: np.ndarray        # [26]
    driven: np.ndarray        # [26] bool — 22개(HeadTop_End · *Toe_End · Sword 는 늘 로컬 회전 0)
    mirror: np.ndarray        # [26] 좌우 짝 번호(가운데 뼈는 자기 자신)
    rest_rel: np.ndarray      # [26,3,3] rest_R[부모]ᵀ·rest_R[자식] (뿌리는 rest_R 그대로)
    rest_off: np.ndarray      # [26,3] 부모 로컬 좌표로 적은 머리 간 벡터 rest_R[부모]ᵀ·(머리[자식] − 머리[부모]) (뿌리는 0)
    leg_length: float
    hip_mid_to_root: np.ndarray
    sole: dict                # {"L"|"R": {"heel"|"ball"|"toe": (뼈 번호, 로컬 점[3])}}
    grip: dict
    humanoid: dict
    blend: str
    fbx_args: dict
    raw: dict = field(repr=False, compare=False, default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.bones)

    @property
    def driven_idx(self) -> np.ndarray:
        return np.flatnonzero(self.driven)

    def i(self, name: str) -> int:
        return self.idx[name]

    # 자주 쓰는 뼈 번호 묶음 — 짝(왼, 오른)은 늘 이 차례
    def pair(self, suffix: str) -> tuple[int, int]:
        return self.idx["Left" + suffix], self.idx["Right" + suffix]


def _build(raw: dict) -> Target:
    bones = tuple(b["name"] for b in raw["bones"])
    idx = {n: i for i, n in enumerate(bones)}
    n = len(bones)
    parent = np.array([idx[b["parent"]] if b["parent"] is not None else -1 for b in raw["bones"]], dtype=np.int64)
    head = np.array([b["head"] for b in raw["bones"]], dtype=np.float64)
    Rr = np.array([b["rest_R"] for b in raw["bones"]], dtype=np.float64)
    rel = np.empty((n, 3, 3))
    off = np.zeros((n, 3))
    for c in range(n):
        p = parent[c]
        if p < 0:
            rel[c] = Rr[c]
        else:
            rel[c] = Rr[p].T @ Rr[c]
            off[c] = Rr[p].T @ (head[c] - head[p])
    sole = {}
    for side, d in raw["sole_points"].items():
        sole[side] = {k: (idx[v["bone"]], np.array(v["local"], dtype=np.float64)) for k, v in d.items()}
    return Target(
        name=raw["name"], bones=bones, idx=idx, parent=parent, rest_head=head, rest_R=Rr,
        length=np.array([b["length"] for b in raw["bones"]]),
        driven=np.array([b["driven"] for b in raw["bones"]], dtype=bool),
        mirror=np.array([idx[b["mirror"]] for b in raw["bones"]], dtype=np.int64),
        rest_rel=rel, rest_off=off, leg_length=float(raw["leg_length"]),
        hip_mid_to_root=np.array(raw["hip_mid_to_root"], dtype=np.float64),
        sole=sole, grip=dict(raw["grip"]), humanoid=dict(raw["humanoid"]),
        blend=raw["blend"], fbx_args=dict(raw["fbx_args"]), raw=raw,
    )


@lru_cache(maxsize=8)
def _load_cached(path: str) -> Target:
    raw = read_json(path, schema="target/1")
    return _build(raw)


def load_target(name: str = "mannequin26", targets_dir=None) -> Target:
    """대상 리그 계약을 읽는다. 같은 파일은 한 번만 읽어 둔다."""
    base = Path(targets_dir) if targets_dir is not None else TARGETS_DIR
    return _load_cached(str((base / f"{name}.json").resolve()))


def with_tail(T: Target) -> Target:
    """묶은 머리의 뼈 다섯(`tail`)까지 든 계약."""
    return _build({**T.raw, "bones": [*T.raw["bones"], *T.raw["tail"]]})


def whole(T: Target) -> Target:
    """묶은 머리의 뼈 다섯, 팔꿈치에서 반만 도는 둘(`halves`), 위팔과 아래팔의 비틀림을 나눠 도는 소매의 여덟(`rolls`)까지 든 계약. FBX 와 미리보기에 나가는 뼈 전부다. 영상을 푸는 쪽은 이 뼈들을 모른다."""
    return _build({**T.raw, "bones": [*T.raw["bones"], *T.raw["tail"], *T.raw["halves"], *T.raw["rolls"]]})


# ---------------------------------------------------------------------------
# 쉼 자세
# ---------------------------------------------------------------------------
def rest_rot(T: Target) -> np.ndarray:
    """쉼 자세 뼈 세계 회전 쿼터니언 `[26,4]`."""
    return R.quat_from_mat(T.rest_R)


def rest_pose(T: Target, shape=()) -> tuple[np.ndarray, np.ndarray]:
    """쉼 자세 `(rot[shape,26,4], root[shape,3])`."""
    rot = np.broadcast_to(rest_rot(T), tuple(shape) + (T.n, 4)).copy()
    root = np.broadcast_to(T.rest_head[0], tuple(shape) + (3,)).copy()
    return rot, root


# ---------------------------------------------------------------------------
# FK · 로컬 ↔ 세계
# ---------------------------------------------------------------------------
def fk_heads(T: Target, rot_w, root) -> np.ndarray:
    """뼈 머리 위치 `[..., 26, 3]`. `rot_w[...,26,4]` 는 뼈 세계 회전, `root[...,3]` 는 `Hips` 머리."""
    Rw = R.mat_from_quat(rot_w)
    root = np.asarray(root, dtype=np.float64)
    heads = np.empty(Rw.shape[:-2] + (3,))
    for c in range(T.n):
        p = T.parent[c]
        if p < 0:
            heads[..., c, :] = root
        else:
            heads[..., c, :] = heads[..., p, :] + np.einsum("...ij,j->...i", Rw[..., p, :, :], T.rest_off[c])
    return heads


def world_mats_from_local(T: Target, q_local, hips_rot=None) -> np.ndarray:
    Lm = R.mat_from_quat(q_local)
    Rw = np.empty_like(Lm)
    for c in range(T.n):
        p = T.parent[c]
        if p < 0:
            if hips_rot is None:
                Rw[..., c, :, :] = T.rest_R[c] @ Lm[..., c, :, :]
            else:
                Rw[..., c, :, :] = R.mat_from_quat(hips_rot)
        else:
            Rw[..., c, :, :] = Rw[..., p, :, :] @ T.rest_rel[c] @ Lm[..., c, :, :]
    return Rw


def world_from_local(T: Target, q_local, hips_rot=None) -> np.ndarray:
    """로컬 회전 `[..., 26, 4]` → 뼈 세계 회전 쿼터니언 `[..., 26, 4]`.

    `hips_rot[..., 4]`(`Hips` 의 세계 회전)를 주면 `q_local` 의 `Hips` 칸은 쓰지 않고 그것을 쓴다
    (M3 평활이 `Hips` 만 세계 회전으로 다루기 때문, 5.2절). 안 주면 `rest_R[Hips]·L[Hips]`.
    """
    return R.quat_from_mat(world_mats_from_local(T, q_local, hips_rot))


def local_from_world(T: Target, rot_w, hemi: bool = False) -> np.ndarray:
    """뼈 세계 회전 `[..., 26, 4]` → 로컬 회전 쿼터니언 `[..., 26, 4]`(Blender pose 의 `rotation_quaternion` 과 같은 뜻).

    `hemi=True` 면 0 번 축(프레임)을 따라 부호를 이어 맞춘다(5.9절 — 프레임 배열일 때만 쓴다).
    """
    Rw = R.mat_from_quat(rot_w)
    Lm = np.empty_like(Rw)
    for c in range(T.n):
        p = T.parent[c]
        if p < 0:
            Lm[..., c, :, :] = T.rest_R[c].T @ Rw[..., c, :, :]
        else:
            Lm[..., c, :, :] = T.rest_rel[c].T @ (np.swapaxes(Rw[..., p, :, :], -1, -2) @ Rw[..., c, :, :])
    q = R.quat_from_mat(Lm)
    return R.hemisphere(q) if hemi else q


def hips_channel(T: Target, root) -> np.ndarray:
    """Blender `Hips` pose 의 location 채널 `[..., 3]` = rest_R[Hips]ᵀ · (root − rest_head[Hips])."""
    root = np.asarray(root, dtype=np.float64)
    return np.einsum("ji,...j->...i", T.rest_R[0], root - T.rest_head[0])


def root_from_channel(T: Target, loc) -> np.ndarray:
    """`hips_channel` 의 역."""
    loc = np.asarray(loc, dtype=np.float64)
    return np.einsum("ij,...j->...i", T.rest_R[0], loc) + T.rest_head[0]


def mirror(T: Target, rot, sigma) -> np.ndarray:
    """자세를 반사면 `sigma`(3×3 반사, 행렬식 −1)에 대해 거울에 비춘다. 입력 · 출력 모두 뼈 세계 회전 `[..., 26, 4]`.

    움직이는 뼈는 `Σ · Rw[짝(b)] · diag(−1,1,1)`. 움직이지 않는 뼈(`HeadTop_End` · `*Toe_End` · `Sword`)는 거울상의 부모를 따라
    로컬 회전 0 으로 다시 세운다(`Sword` 는 짝이 자기 자신이라 식을 그대로 쓰면 틀린다).
    거울에 비친 `Hips` 위치는 호출하는 쪽이 `Σ · root` 로 만든다. 쉼 자세 · `Σ = diag(−1,1,1)` 이면 쉼 자세가 그대로 나온다.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    if sigma.shape != (3, 3) or np.linalg.det(sigma) > 0:
        raise ValueError("sigma 는 행렬식 −1 인 3×3 반사 행렬이어야 한다")
    Rw = R.mat_from_quat(rot)
    out = np.empty_like(Rw)
    for c in range(T.n):
        p = T.parent[c]
        if T.driven[c]:
            out[..., c, :, :] = sigma @ Rw[..., T.mirror[c], :, :] @ MIRROR_LOCAL
        else:
            out[..., c, :, :] = out[..., p, :, :] @ T.rest_rel[c]
    return R.quat_from_mat(out)


def sole_points(T: Target, rot_w, heads) -> dict:
    """발바닥 세 점의 위치. `{"heel", "ball", "toe"}` 각각 `[..., 2, 3]`(0 = 왼발, 1 = 오른발).

    `heads` = `fk_heads` 의 결과. 점 = 뼈 머리 + Rw[뼈] · 뼈 로컬 점(뒤꿈치 · 발볼은 `*Foot`, 발끝은 `*ToeBase`).
    """
    Rw = R.mat_from_quat(rot_w)
    out = {}
    for key in ("heel", "ball", "toe"):
        pts = []
        for side in ("L", "R"):
            b, loc = T.sole[side][key]
            pts.append(heads[..., b, :] + np.einsum("...ij,j->...i", Rw[..., b, :, :], loc))
        out[key] = np.stack(pts, axis=-2)
    return out


def bone_dirs(T: Target, rot_w) -> np.ndarray:
    """뼈마다 머리 → 꼬리 방향(로컬 +Y 의 세계 방향) `[..., 26, 3]`."""
    return R.mat_from_quat(rot_w)[..., :, 1]

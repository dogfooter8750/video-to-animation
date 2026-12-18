# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
"""MHR 골격 → 표준 골격(마네킹 26뼈) 대응표와 크기 맞춤 (T09, 엔진 기술 설계 6.1절 · 6.2절).

설계 4.2절 · 6.1절: 주 엔진은 프레임마다 MHR 127관절의 **세계 회전**을 낸다. 이 파일은
  - `build_mapping(rig, T, spec)`  쉼 자세 축 보정까지 포함한 대응표를 만든다. 뼈마다 상수 행렬 `Q[b]` 가 나온다.
  - `apply_mapping(raw, M, T)`     프레임마다 `Rw_C[b] = joint_rot_c[j] · Q[b]`, 크기 맞춤(`k_i`) · `Hips` 위치까지 → `(rot_c, root_c, kp3d_c, k)`.

대응식
    A = MHR → 마네킹(Blender) 좌표 행렬(`rig.A_MHR_TO_BLENDER`)        F = MHR → 카메라 좌표 부호 뒤집기(`rig.F_MHR_TO_CAMERA`)
    대응된 뼈 b(원천 관절 j, 방향 점 c)마다 한 번만:
        dir_B   = normalize(A · (rest_pos[c] − rest_pos[j]))
        corr[b] = I (rest=neutral) 또는 최단 호 회전( rest_R[b]·(0,1,0) → dir_B )
        Q[b]    = (A · rest_rot[j])ᵀ · corr[b] · rest_R[b]           # 상수
    프레임마다:  Rw_C[b] = joint_rot_c[j] · Q[b]                      # joint_rot_c = F · R_M (rig.rotations_to_camera)

"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk
from ..io import canonical_json, read_json
from .. import rig as S3
from ..paths import rig_file

TOOL_DIR = Path(__file__).resolve().parents[2]
MAPPINGS_DIR = TOOL_DIR / "mappings"
RIG_FILE = "mhr_rig.json"
SPEC_FILE = "mhr_to_mannequin26.json"

A = np.asarray(S3.A_MHR_TO_BLENDER, dtype=np.float64)
F = np.asarray(S3.F_MHR_TO_CAMERA, dtype=np.float64)
#: `draft.npz` `kp3d_c` 의 고정 차례(2.4절)와 70점 번호
AUX_NAMES = tuple(S3.KP70)
AUX_IDX = np.array([S3.KP70[n] for n in AUX_NAMES], dtype=np.int64)
COCO17_IDX = np.array(S3.COCO17_FROM_KP70, dtype=np.int64)


class MappingError(Exception):
    """대응표를 못 만들 때. `code` 와 사람이 읽을 `message`, 보여 줄 자료 `data`(예: 없는 이름 · 전체 names 목록)."""

    def __init__(self, code: str, message: str = "", data=None):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message
        self.data = data


# ---------------------------------------------------------------------------
# 리그(MHR 쉼 자세)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Rig:
    """`dump_rig` 가 읽은 MHR 쉼 자세. `names` · `parents` 는 못 읽었으면 `None`."""

    names: tuple | None
    parents: np.ndarray | None
    rest_pos_m: np.ndarray            # [J,3] m, MHR 좌표(+X 왼쪽 · +Y 위 · +Z 앞)
    rest_rot: np.ndarray              # [J,3,3] 쉼 자세 관절 세계 회전
    source: dict = field(default_factory=dict, compare=False)

    @property
    def n(self) -> int:
        return int(self.rest_pos_m.shape[0])

    @classmethod
    def from_json(cls, obj) -> "Rig":
        """`mhr_rig.json`(경로 또는 읽은 사전)에서. 6.1절 4번 꼴: `names · parents · rest_pos_m · rest_rot · source`."""
        if isinstance(obj, (str, Path)):
            obj = read_json(obj, schema="mhr-rig/1")
        names = obj.get("names")
        parents = obj.get("parents")
        return cls(names=None if names is None else tuple(str(n) for n in names),
                   parents=None if parents is None else np.asarray(parents, dtype=np.int64),
                   rest_pos_m=np.asarray(obj["rest_pos_m"], dtype=np.float64), rest_rot=np.asarray(obj["rest_rot"], dtype=np.float64),
                   source=dict(obj.get("source") or {}))

    @classmethod
    def from_raw(cls, raw: dict) -> "Rig":
        """`raw-sam3dbody.npz` 가 한 번만 싣는 `rest_pos_m` · `rest_rot_m`(+ 읽혔다면 `joint_names` · `joint_parents`)에서."""
        names = raw.get("joint_names")
        parents = raw.get("joint_parents")
        return cls(names=None if names is None or len(names) == 0 else tuple(str(n) for n in names),
                   parents=None if parents is None or len(parents) == 0 else np.asarray(parents, dtype=np.int64),
                   rest_pos_m=np.asarray(raw["rest_pos_m"], dtype=np.float64), rest_rot=np.asarray(raw["rest_rot_m"], dtype=np.float64),
                   source={"from": "raw"})

    def digest(self) -> str:
        """같은 리그인지 알아보는 해시(이름 · 부모 · 쉼 위치 · 쉼 회전을 1e-6 으로 반올림)."""
        doc = {"names": None if self.names is None else list(self.names), "parents": None if self.parents is None else self.parents.tolist(),
               "pos": np.round(self.rest_pos_m, 6).tolist(), "rot": np.round(self.rest_rot, 6).tolist()}
        return hashlib.sha256(canonical_json(doc).encode("utf-8")).hexdigest()

    def same_rest(self, other: "Rig", tol: float = 1e-3) -> bool:
        """쉼 자세가 같은가(위치 m · 회전 행렬 원소의 최대 차). 이름은 보지 않는다."""
        return (self.rest_pos_m.shape == other.rest_pos_m.shape and float(np.abs(self.rest_pos_m - other.rest_pos_m).max()) <= tol
                and float(np.abs(self.rest_rot - other.rest_rot).max()) <= tol)


def load_rig(path=None) -> Rig:
    p = Path(path) if path is not None else rig_file()
    if not p.is_file():
        raise MappingError("mhr_rig_missing", f"{p} 가 없다 — models 명령으로 만든다")
    doc = read_json(p, schema="mhr-rig/1")
    if doc.get("status") == "check_failed":                   # 6.1절 3번 검증이 어긋났다 — 가정(이름 · 좌표)이 틀렸다는 뜻이라 쓰지 않는다
        bad = [c for c in doc.get("checks", []) if not c.get("ok")]
        raise MappingError("rig_check_failed", f"{p.name} 의 검증이 실패했다: " + "; ".join(f"{c['id']}({c['detail']})" for c in bad), {"checks": bad})
    return Rig.from_json(doc)


def load_spec(path=None) -> dict:
    p = Path(path) if path is not None else MAPPINGS_DIR / SPEC_FILE
    spec = read_json(p, schema="mapping/1")
    if "bones" not in spec:
        raise MappingError("spec_invalid", f"{p}: bones 칸이 없다")
    return spec


# ---------------------------------------------------------------------------
# 이름 · 규칙 풀기
# ---------------------------------------------------------------------------
def _excluded(name: str) -> bool:
    low = name.lower()
    return any(s in low for s in S3.EXCLUDE_JOINT_SUBSTRINGS)


def _ancestors(parents: np.ndarray, j: int) -> list[int]:
    """`j` 의 부모, 조부모, … (가까운 것부터). `j` 자신은 넣지 않는다. 순환이면 멈춘다."""
    out = []
    seen = {j}
    p = int(parents[j])
    while p >= 0 and p not in seen:
        out.append(p)
        seen.add(p)
        p = int(parents[p])
    return out


def _spine_chain(rig: Rig, hips: int, neck: int) -> list[int]:
    """골반(`hips`)과 목(`neck`) 사이 가운데 줄 관절: 목의 조상 가운데 골반 아래(골반 쪽)까지, 양 끝은 뺀다. 비틀림 · 절차 관절은 뺀다. 아래에서 위로."""
    anc = _ancestors(rig.parents, neck)
    if hips not in anc:
        raise MappingError("spine_chain", f"목 관절({neck}) 의 조상에 골반 관절({hips}) 이 없다", {"neck": neck, "hips": hips})
    chain = anc[:anc.index(hips)]                       # 목에 가까운 것부터
    chain = [j for j in chain if not (rig.names is not None and _excluded(rig.names[j]))]
    chain.reverse()
    return chain


def pick_spine(rig: Rig, T: sk.Target, hips: int, neck: int) -> list[int]:
    """6.1절 표: 척추 `Spine · Spine1 · Spine2` 의 원천 관절. 골반 ~ 목을 0 ~ 1 로 본 높이(MHR 위 = +Y)가 마네킹 값(0.20 · 0.45 · 0.69)에 가장 가까운 것."""
    chain = _spine_chain(rig, hips, neck)
    names = ["Spine", "Spine1", "Spine2"]
    z0, z1 = T.rest_head[T.idx["Hips"], 2], T.rest_head[T.idx["Neck"], 2]
    targets = [(T.rest_head[T.idx[b], 2] - z0) / (z1 - z0) for b in names]
    if len(chain) < len(names):
        raise MappingError("spine_too_few", f"골반 ~ 목 사이 가운데 줄 관절이 {len(chain)} 개뿐이다(필요 {len(names)}). 이름: "
                           f"{[rig.names[j] if rig.names else j for j in chain]}", {"chain": chain})
    y0, y1 = rig.rest_pos_m[hips, 1], rig.rest_pos_m[neck, 1]
    t = np.array([(rig.rest_pos_m[j, 1] - y0) / (y1 - y0) for j in chain])
    used: list[int] = []
    for tg in targets:
        order = np.argsort(np.abs(t - tg))
        pick = next((int(k) for k in order if int(k) not in used), None)
        if pick is None:
            raise MappingError("spine_too_few", "서로 다른 척추 관절을 고르지 못했다", {"chain": chain})
        used.append(pick)
    if used != sorted(used):
        raise MappingError("spine_order", f"고른 척추 관절의 높이 순서가 어긋난다: {[chain[k] for k in used]}", {"chain": chain, "t": t.tolist()})
    return [chain[k] for k in used]


def _name_index(rig: Rig) -> dict | None:
    if rig.names is None:
        return None
    idx: dict[str, int] = {}
    dup = []
    for i, n in enumerate(rig.names):
        if n in idx:
            dup.append(n)
        idx[n] = i
    if dup:
        raise MappingError("names_duplicate", f"같은 이름의 관절이 둘 이상이다: {dup[:10]}", {"duplicates": dup})
    return idx


def resolve_spec(spec: dict, rig: Rig, T: sk.Target) -> dict:
    """설정(`spec`)을 리그에 맞춰 푼다. 돌려주는 사전: `{"joint": {뼈: 관절 번호}, "aim": {뼈: 번호 | "@parent_dir" | "@parent_dir_horizontal"}, "aim_used": {뼈: 글},
    "spine": [번호 3개 | 없음]}`. 이름이 없으면 `MappingError("joint_not_found")` — `data` 에 없는 이름과 전체 names 목록을 싣는다(보고용)."""
    bones = spec["bones"]
    unknown = [b for b in bones if b not in T.idx]
    if unknown:
        raise MappingError("spec_bone_unknown", f"표준 골격에 없는 뼈 이름: {unknown}", {"unknown": unknown})
    absent = [T.bones[b] for b in range(T.n) if T.driven[b] and T.bones[b] not in bones]
    if absent:
        raise MappingError("spec_bone_missing", f"움직이는 뼈인데 설정에 없다: {absent}", {"missing": absent})
    names_idx = _name_index(rig)
    J = rig.n
    missing: list[tuple[str, str]] = []

    def lookup(x, ctx):
        if isinstance(x, bool):
            raise MappingError("spec_invalid", f"{ctx}: 불 값")
        if isinstance(x, int):
            if not 0 <= x < J:
                raise MappingError("spec_invalid", f"{ctx}: 관절 번호 {x} 가 0..{J - 1} 밖이다")
            return x
        if names_idx is None:
            raise MappingError("names_unreadable", f"{ctx}: 관절 이름 '{x}' 을 쓰려면 리그의 names 가 있어야 한다(TorchScript 에서 못 읽었으면 rig.npz)", None)
        if x not in names_idx:
            missing.append((ctx, str(x)))
            return None
        return names_idx[x]

    def need_parents(ctx):
        if rig.parents is None:
            raise MappingError("parents_unreadable", f"{ctx}: 규칙을 쓰려면 리그의 parents 가 있어야 한다")

    joint: dict[str, int] = {}
    rules: dict[str, str] = {}
    for b, ent in bones.items():
        j = ent["joint"]
        if isinstance(j, str) and j.startswith("@"):
            rules[b] = j
        else:
            v = lookup(j, f"{b}.joint")
            if v is not None:
                joint[b] = v
    if missing:
        _raise_missing(rig, missing)
    spine_cache: list[int] | None = None

    # 규칙이 다른 뼈의 관절을 기다릴 수 있어 진전이 없을 때까지 되풀이한다
    progress = True
    while rules and progress:
        progress = False
        for b, rule in list(rules.items()):
            kind, _, arg = rule[1:].partition(":")
            if kind == "common_parent":
                need_parents(f"{b}.joint")
                a, c = (s.strip() for s in arg.split(","))
                if a in joint and c in joint:
                    anc_c = set(_ancestors(rig.parents, joint[c]))
                    cp = next((p for p in _ancestors(rig.parents, joint[a]) if p in anc_c), None)
                    if cp is None:
                        raise MappingError("common_parent", f"{a} · {c} 의 관절에 공통 조상이 없다")
                    joint[b] = cp
                    del rules[b]
                    progress = True
            elif kind == "parent_of":
                need_parents(f"{b}.joint")
                if arg in joint:
                    p = int(rig.parents[joint[arg]])
                    if p < 0:
                        raise MappingError("parent_of", f"{arg} 의 관절이 뿌리라 부모가 없다")
                    joint[b] = p
                    del rules[b]
                    progress = True
            elif kind == "spine":
                need_parents(f"{b}.joint")
                if "Hips" in joint and "Neck" in joint:
                    if spine_cache is None:
                        spine_cache = pick_spine(rig, T, joint["Hips"], joint["Neck"])
                    k = int(arg)
                    joint[b] = spine_cache[k]
                    del rules[b]
                    progress = True
            else:
                raise MappingError("spec_invalid", f"{b}.joint: 알 수 없는 규칙 '{rule}'")
    if rules:
        raise MappingError("rule_unresolved", f"규칙을 풀지 못했다(서로 기다리거나 재료가 없다): {rules}", {"rules": rules})
    if "Hips" in joint and "Neck" in joint and spine_cache is None and any(
            isinstance(a, str) and a.startswith("@spine") for e in bones.values() for a in e.get("aim", [])):
        need_parents("spine")
        spine_cache = pick_spine(rig, T, joint["Hips"], joint["Neck"])

    aim: dict[str, object] = {}
    used: dict[str, str] = {}
    for b in sorted(bones, key=lambda n: T.idx[n]):
        cands = bones[b].get("aim") or []
        if not cands:
            raise MappingError("spec_invalid", f"{b}.aim 이 비었다")
        got = None
        for ci, c in enumerate(cands):
            last = ci == len(cands) - 1
            if isinstance(c, str) and c.startswith("@"):
                kind, _, arg = c[1:].partition(":")
                if kind in ("parent_dir", "parent_dir_horizontal"):
                    got = ("@" + kind, f"{c}")
                elif kind == "joint":
                    if arg not in joint:
                        raise MappingError("spec_invalid", f"{b}.aim: '@joint:{arg}' — 그 뼈의 관절이 정해지지 않았다")
                    got = (joint[arg], f"@joint:{arg}")
                elif kind == "spine":
                    if spine_cache is None:
                        raise MappingError("spec_invalid", f"{b}.aim: 척추 관절을 고르지 못했다")
                    got = (spine_cache[int(arg)], f"@spine:{arg}")
                else:
                    raise MappingError("spec_invalid", f"{b}.aim: 알 수 없는 규칙 '{c}'")
                break
            before = len(missing)
            v = lookup(c, f"{b}.aim")
            if v is not None:
                got = (v, str(c))
                break
            if not last:
                del missing[before:]                      # 뒤에 다른 후보가 있으면 이 이름 없음은 덮는다(다음 후보로)
        if got is None:
            continue                                      # missing 에 쌓였다 — 아래에서 한꺼번에 보고
        aim[b], used[b] = got
    if missing:
        _raise_missing(rig, missing)
    return {"joint": joint, "aim": aim, "aim_used": used, "spine": spine_cache}


def _raise_missing(rig: Rig, missing: list) -> None:
    names = list(rig.names) if rig.names is not None else None
    lines = ", ".join(f"{ctx}='{nm}'" for ctx, nm in missing)
    raise MappingError("joint_not_found", f"리그에 없는 이름이 있다: {lines}. 리그의 names({0 if names is None else len(names)}개) 목록을 확인하고 "
                       "mappings/mhr_to_mannequin26.json 을 확정한다.", {"missing": [{"where": c, "name": n} for c, n in missing], "names": names})


# ---------------------------------------------------------------------------
# 대응표
# ---------------------------------------------------------------------------
@dataclass
class Mapping:
    joint: np.ndarray              # [26] 원천 관절 번호(구동하지 않는 뼈는 −1)
    aim: list                      # [26] 방향 점 설명(구동하지 않는 뼈는 "")
    dirs: np.ndarray               # [26,3] 쉼 방향(마네킹 좌표)
    corr: np.ndarray               # [26,3,3]
    Q: np.ndarray                  # [26,3,3]
    legs: dict                     # {"L": (엉덩이, 무릎, 발목 관절 번호), "R": …}
    confirmed: bool
    rig_digest: str
    spine: list | None = None
    names: tuple | None = None     # 리그 이름(기록용)

    def to_json(self, T: sk.Target) -> dict:
        bones = {}
        for b in range(T.n):
            if self.joint[b] < 0:
                continue
            bones[T.bones[b]] = {"joint": int(self.joint[b]), "joint_name": None if self.names is None else self.names[int(self.joint[b])],
                                 "aim": self.aim[b], "dir": [round(float(v), 6) for v in self.dirs[b]]}
        return {"schema": "mapping-resolved/1", "confirmed": bool(self.confirmed), "rig_sha256": self.rig_digest, "bones": bones,
                "legs": {s: [int(v) for v in ids] for s, ids in self.legs.items()}, "spine": None if self.spine is None else [int(v) for v in self.spine]}


def build_mapping(rig: Rig, T: sk.Target, spec: dict | None = None) -> Mapping:
    """6.1절. `spec` 을 안 주면 `mappings/mhr_to_mannequin26.json` 을 읽는다. 이름이 없거나 규칙을 못 풀면 `MappingError`."""
    spec = load_spec() if spec is None else spec
    res = resolve_spec(spec, rig, T)
    joint, aim = res["joint"], res["aim"]
    n = T.n
    jarr = np.full(n, -1, dtype=np.int64)
    dirs = np.zeros((n, 3))
    corr = np.tile(np.eye(3), (n, 1, 1))
    Q = np.tile(np.eye(3), (n, 1, 1))
    aim_txt = [""] * n
    up = np.array([0.0, 0.0, 1.0])
    for b in range(n):
        name = T.bones[b]
        if name not in joint:
            continue
        j = joint[name]
        jarr[b] = j
        a = aim[name]
        if isinstance(a, str):
            p = int(T.parent[b])
            if p < 0 or not np.any(dirs[p]):
                raise MappingError("aim_parent_dir", f"{name}: '{a}' 는 방향이 정해진 부모 뼈가 있어야 한다")
            d = dirs[p].copy()
            if a == "@parent_dir_horizontal":
                d = d - np.dot(d, up) * up
                if np.linalg.norm(d) < 1e-3:                 # 부모 방향이 거의 수직이면 마네킹 쉼 방향의 수평 성분을 쓴다
                    d = T.rest_R[b][:, 1] - np.dot(T.rest_R[b][:, 1], up) * up
        else:
            d = A @ (rig.rest_pos_m[a] - rig.rest_pos_m[j])
        nd = float(np.linalg.norm(d))
        if nd < 1e-6:
            raise MappingError("aim_degenerate", f"{name}: 방향 점과 관절이 같은 자리다(번호 {j} → {a})")
        d = d / nd
        dirs[b] = d
        aim_txt[b] = res["aim_used"][name]
        # Keep anatomical offsets in dirs for diagnostics and @parent_dir.
        # Only the limbs need the change from a T pose to an A pose.
        rest = spec["bones"][name].get("rest", "aim")
        if rest == "aim":
            corr[b] = R.shortest_arc(T.rest_R[b][:, 1], d)
        elif rest != "neutral":
            raise MappingError("spec_invalid", f"{name}.rest: {rest!r}")
        aligned = corr[b] @ T.rest_R[b]
        Q[b] = (A @ rig.rest_rot[j]).T @ aligned
    legs = {}
    for s, side in (("L", "Left"), ("R", "Right")):
        ids = tuple(int(joint[side + part]) for part in ("UpLeg", "Leg", "Foot"))
        legs[s] = ids
    return Mapping(joint=jarr, aim=aim_txt, dirs=dirs, corr=corr, Q=Q, legs=legs, confirmed=bool(spec.get("confirmed", False)),
                   rig_digest=rig.digest(), spine=res["spine"], names=rig.names)


# ---------------------------------------------------------------------------
# 적용 · 크기 맞춤
# ---------------------------------------------------------------------------
def leg_lengths(pos: np.ndarray, M: Mapping) -> np.ndarray:
    """프레임마다 두 다리의 (엉덩이 − 무릎) + (무릎 − 발목) 길이 평균(6.2절 `k_i` 의 분모). `pos[N,127,3]`(카메라 좌표)."""
    out = []
    for s in ("L", "R"):
        up, low, foot = M.legs[s]
        out.append(np.linalg.norm(pos[:, up] - pos[:, low], axis=-1) + np.linalg.norm(pos[:, low] - pos[:, foot], axis=-1))
    return 0.5 * (out[0] + out[1])


def apply_mapping(raw: dict, M: Mapping, T: sk.Target) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """6.1절 · 6.2절을 프레임 전체에 적용한다.

    입력 `raw`: `joint_pos_c[N,J,3]`(카메라 좌표 m) · `joint_rot_c[N,J,3,3]`(= F·R_M) · `kp70_c[N,70,3]` · 있으면 `valid[N]`.
    돌려주는 값: `rot_c[N,26,4]`(뼈 세계 회전 `[w,x,y,z]`, 카메라 좌표, 프레임을 따라 부호 이음) · `root_c[N,3]`(`Hips` 머리, m, 크기 맞춤 뒤) ·
    `kp3d_c[N,17,3]`(보조 점, 크기 맞춤 뒤, `AUX_NAMES` 차례) · `k[N]`(크기 비 — 무효 프레임은 nan).
    크기 맞춤은 카메라 중심 기준으로 세계 전체를 `k_i = 0.85 / 다리 길이` 배 한다 — 투영은 그대로다(6.2절).
    `valid` 가 거짓인 프레임은 계산하지 않고 앞 유효 프레임 값으로 채운다(앞이 없으면 첫 유효 프레임, 유효한 프레임이 없으면 단위 회전 · 카메라 앞 3 m).
    """
    pos = np.asarray(raw["joint_pos_c"], dtype=np.float64)
    rot = np.asarray(raw["joint_rot_c"], dtype=np.float64)
    kp70 = np.asarray(raw["kp70_c"], dtype=np.float64)
    N = pos.shape[0]
    valid = np.ones(N, dtype=bool) if raw.get("valid") is None else np.asarray(raw["valid"], dtype=bool).copy()
    ll = np.zeros(N)
    ll[valid] = leg_lengths(pos[valid], M) if valid.any() else 0.0
    valid &= np.isfinite(ll) & (ll > 1e-6)
    k = np.full(N, np.nan)
    k[valid] = T.leg_length / ll[valid]

    Rw = np.tile(np.eye(3), (N, T.n, 1, 1))
    for b in range(T.n):
        if T.driven[b]:
            Rw[:, b] = rot[:, M.joint[b]] @ M.Q[b]
        else:                                             # 구동하지 않는 뼈는 부모를 따라간다(로컬 회전 0)
            Rw[:, b] = Rw[:, T.parent[b]] @ T.rest_rel[b]
    hips = T.idx["Hips"]
    up_l, up_r = M.legs["L"][0], M.legs["R"][0]
    mid_hip = 0.5 * (pos[:, up_l] + pos[:, up_r])
    root = k[:, None] * mid_hip + np.einsum("nij,j->ni", Rw[:, hips], T.hip_mid_to_root)
    aux = kp70[:, AUX_IDX]
    kp3d = k[:, None, None] * aux
    quats = R.quat_from_mat(Rw)

    # 무효 프레임은 앞 유효 프레임 값으로 채운다(값은 `valid = false` 로 가려 쓴다)
    idx = np.flatnonzero(valid)
    if len(idx):
        last = idx[0]
        for i in range(N):
            if valid[i]:
                last = i
            else:
                quats[i], root[i], kp3d[i] = quats[last], root[last], kp3d[last]
    else:
        quats[:] = np.array([1.0, 0.0, 0.0, 0.0])
        root[:] = np.array([0.0, 0.0, 3.0])
        kp3d[:] = 0.0
    return R.hemisphere(quats), root, kp3d, k


def scale_stats(k: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """6.2절 `scale`: `k_median` · `k_spread = |k/k_median − 1|` 의 95번째 백분위 · 프레임별 `q_size = exp(−(ln(k/k_median)/0.08)²)`(4.2절, 유효하지 않으면 0)."""
    k = np.asarray(k, dtype=np.float64)
    ok = np.isfinite(k) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(k))
    q_size = np.zeros(len(k))
    if not ok.any():
        return {"k_median": 1.0, "k_spread": 0.0, "q_size": q_size, "ok": ok}
    med = float(np.median(k[ok]))
    spread = float(np.percentile(np.abs(k[ok] / med - 1.0), 95))
    q_size[ok] = np.exp(-(np.log(k[ok] / med) / 0.08) ** 2)
    return {"k_median": med, "k_spread": spread, "q_size": q_size, "ok": ok}

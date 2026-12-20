# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""`assets/mannequin/bones.txt` → `targets/mannequin26.json` (대상 리그 계약, 엔진 기술 설계 6.5절).

  python tools/make_target.py            # 계약 파일을 다시 만든다
  python tools/make_target.py --check    # 파일이 bones.txt 와 같은지만 확인(다르면 끝 코드 1)

`rest_R` 은 뼈 로컬 X · Y · Z 축을 열로 가진 3×3(`Rw` 의 쉼 값). 직교 행렬이 되도록 다시 세운다:
`Y = normalize(꼬리 − 머리)`(bones.txt 의 3자리 반올림 값 대신 정확한 값), `X` 는 bones.txt 의 축을 `Y` 에 수직으로 정리한 것,
`Z = X × Y`(make_mannequin.py 의 Blender 규약과 같다).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOL_DIR = Path(__file__).resolve().parents[1]
BONES_TXT = TOOL_DIR / "assets" / "mannequin" / "bones.txt"
OUT = TOOL_DIR / "targets" / "mannequin26.json"

#: 움직이지 않는(늘 로컬 회전 0) 뼈 — 1.3절
UNDRIVEN = ("HeadTop_End", "LeftToe_End", "RightToe_End", "Sword")

#: 1.3절 발바닥 점(쉼 자세에서 발목 머리 기준 세계 벡터). 뒤꿈치 · 발볼은 *Foot 로컬, 발끝은 *ToeBase 로컬로 적는다.
SOLE_WORLD = {"heel": (0.0, 0.05, -0.08), "ball": (0.0, -0.13, -0.08), "toe": (0.0, -0.21, -0.08)}

#: 1.5절 FBX 내보내기 인자(PoC 세 갈래가 쓴 그대로)
FBX_ARGS = {
    "axis_forward": "-Z", "axis_up": "Y", "apply_unit_scale": True, "apply_scale_options": "FBX_SCALE_UNITS",
    "primary_bone_axis": "Y", "secondary_bone_axis": "X", "add_leaf_bones": False, "bake_anim": True,
    "bake_anim_step": 1, "bake_anim_simplify_factor": 0, "bake_anim_use_nla_strips": False,
    "bake_anim_use_all_actions": False, "bake_anim_force_startend_keying": True, "mesh_smooth_type": "FACE",
}

#: 6.5절 Unity 사람 뼈 대응(오른쪽은 Left → Right 로 같은 규칙)
HUMANOID_BASE = {
    "Hips": "Hips", "Spine": "Spine", "Spine1": "Chest", "Spine2": "UpperChest", "Neck": "Neck", "Head": "Head",
    "LeftShoulder": "LeftShoulder", "LeftArm": "LeftUpperArm", "LeftForeArm": "LeftLowerArm", "LeftHand": "LeftHand",
    "LeftUpLeg": "LeftUpperLeg", "LeftLeg": "LeftLowerLeg", "LeftFoot": "LeftFoot", "LeftToeBase": "LeftToes",
}


def _vec(text: str) -> list[float]:
    return [float(v) for v in text.strip().strip("()").split(",")]


def parse_bones(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = [c.strip() for c in line.split("|")]
        if len(f) != 8:
            raise ValueError(f"bones.txt 줄 형식이 맞지 않다: {line!r}")
        name, parent, head, tail, length, x, y, z = f
        rows.append({
            "name": name, "parent": None if parent == "-" else parent, "head": _vec(head), "tail": _vec(tail),
            "length": float(length), "x": _vec(x), "y": _vec(y), "z": _vec(z),
        })
    return rows


def _rest_R(row: dict) -> np.ndarray:
    y = np.array(row["tail"]) - np.array(row["head"])
    y = y / np.linalg.norm(y)
    x = np.array(row["x"], dtype=float)
    x = x - y * float(x @ y)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)  # 열 = 로컬 X · Y · Z


def _pair_name(name: str) -> str:
    if name.startswith("Left"):
        return "Right" + name[4:]
    if name.startswith("Right"):
        return "Left" + name[5:]
    return name


def _r(a, nd: int = 12):
    return [round(float(v) + 0.0, nd) for v in np.asarray(a).ravel()]


def build(bones_txt: Path = BONES_TXT) -> dict:
    rows = parse_bones(bones_txt)
    names = [r["name"] for r in rows]
    if len(rows) != 26 or len(set(names)) != 26:
        raise ValueError(f"뼈가 26개가 아니다: {len(rows)}")
    idx = {n: i for i, n in enumerate(names)}
    Rr = [_rest_R(r) for r in rows]
    for r in rows:
        if r["parent"] is not None and idx[r["parent"]] >= idx[r["name"]]:
            raise ValueError(f"부모가 자식보다 뒤에 있다: {r['name']}")
    heads = [np.array(r["head"]) for r in rows]

    bones = []
    for i, r in enumerate(rows):
        pair = _pair_name(r["name"])
        if pair not in idx:
            raise ValueError(f"좌우 짝이 없다: {r['name']} ↔ {pair}")
        bones.append({
            "name": r["name"],
            "parent": r["parent"],
            "head": _r(heads[i]),
            "rest_R": [_r(row) for row in Rr[i]],  # 3×3 행 순서
            "length": r["length"],
            "driven": r["name"] not in UNDRIVEN,
            "mirror": pair,
        })

    sole = {}
    for side in ("Left", "Right"):
        foot, toe = idx[f"{side}Foot"], idx[f"{side}ToeBase"]
        ankle = heads[foot]
        w = {k: np.array(v) for k, v in SOLE_WORLD.items()}
        sole[side[0]] = {
            "heel": {"bone": f"{side}Foot", "local": _r(Rr[foot].T @ w["heel"])},
            "ball": {"bone": f"{side}Foot", "local": _r(Rr[foot].T @ w["ball"])},
            # 발끝은 ToeBase 로컬 — ToeBase 머리에서 발끝 점까지의 쉼 자세 세계 벡터를 ToeBase 로컬로
            "toe": {"bone": f"{side}ToeBase", "local": _r(Rr[toe].T @ (ankle + w["toe"] - heads[toe]))},
        }

    humanoid = dict(HUMANOID_BASE)
    for k, v in HUMANOID_BASE.items():
        if k.startswith("Left"):
            humanoid["Right" + k[4:]] = "Right" + v[4:]

    return {
        "schema": "target/1",
        "name": "mannequin26",
        "skeleton": "mannequin26/1",
        "forward": "-Y", "up": "+Z", "left": "+X",
        "height_m": 1.70,
        "leg_length": 0.85,
        "hip_mid_to_root": [0.0, 0.02, 0.0],
        "bones": bones,
        "sole_points": sole,
        "grip": {"hand": "RightHand", "local": [-0.01, 0.075, 0.0], "tip_axis": "+Z", "edge_axis": "+Y",
                 "hilt_back": 0.14, "sword_bone": "Sword", "sword_length": 0.805},
        "humanoid": humanoid,
        "blend": "assets/mannequin/mannequin.blend",
        "fbx_args": FBX_ARGS,
    }


def dumps(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    text = dumps(build())
    if "--check" in argv:
        cur = OUT.read_text(encoding="utf-8") if OUT.exists() else None
        ok = cur is not None and cur.replace("\r\n", "\n") == text
        print("mannequin26.json: " + ("bones.txt 와 같다" if ok else "bones.txt 와 다르다 — make_target.py 를 돌려 다시 만든다"))
        return 0 if ok else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"쓴 파일: {OUT} ({len(text)} 자)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

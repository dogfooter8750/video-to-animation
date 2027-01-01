# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""`assets/mannequin/bones.txt` → `targets/mannequin26.json` (대상 리그 계약, 엔진 기술 설계 6.5절).
`assets/mannequin/bones_hands.txt` → `targets/mannequin56.json` (위의 26뼈 뒤에 손가락 뼈 30개를 붙인 계약).
`assets/mannequin/bones_followers.txt` → 두 계약의 `tail`(묶은 머리의 뼈 다섯. `motion/m5/tail.py` 가 흔들리게 한다)과
`halves`(팔꿈치에서 아래팔의 반만 도는 뼈 둘), `rolls`(위팔과 아래팔의 비틀림을 나눠 도는 소매의 뼈 여덟. 둘 다 `motion/m5/export.py`). 이 열다섯은 영상에서 읽지 않는다.

  python tools/make_target.py            # 두 계약 파일을 다시 만든다
  python tools/make_target.py --check    # 파일이 bones.txt · bones_hands.txt 와 같은지만 확인(다르면 끝 코드 1)

`rest_R` 은 뼈 로컬 X · Y · Z 축을 열로 가진 3×3(`Rw` 의 쉼 값). 직교 행렬이 되도록 다시 세운다:
`Y = normalize(꼬리 − 머리)`(bones.txt 의 3자리 반올림 값 대신 정확한 값), `X` 는 bones.txt 의 축을 `Y` 에 수직으로 정리한 것,
`Z = X × Y`(Blender 의 뼈 축과 같다).
손가락은 마디가 짧아 머리 · 꼬리의 반올림이 방향을 흔든다. 그래서 `Y` 도 bones_hands.txt 의 축(6자리)에서 낸다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOL_DIR = Path(__file__).resolve().parents[1]
BONES_TXT = TOOL_DIR / "assets" / "mannequin" / "bones.txt"
HANDS_TXT = TOOL_DIR / "assets" / "mannequin" / "bones_hands.txt"
FOLLOWERS_TXT = TOOL_DIR / "assets" / "mannequin" / "bones_followers.txt"
OUT = TOOL_DIR / "targets" / "mannequin26.json"
OUT_HANDS = TOOL_DIR / "targets" / "mannequin56.json"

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
    "path_mode": "COPY", "embed_textures": True,      # 피부와 옷의 그림을 FBX 안에 넣는다
}

#: 그 뼈의 반만 도는 뼈. 깊게 굽힌 팔꿈치의 살이 납작해지지 않게 한다
HALVES = {"LeftElbow": "LeftForeArm", "RightElbow": "RightForeArm"}
# 위팔의 굽힘은 다 따르고 비틀림은 3분의 1 · 3분의 2만 돈다. 이 뼈들이 없으면 비틀림이 어깨 이음매 한 줄에 몰려 소매가 꼬인다
ROLLS = {f"{side}Sleeve{k}": (f"{side}Arm", round(k / 3, 12)) for side in ("Left", "Right") for k in (1, 2)}
# 아래팔의 비틀림은 팔꿈치에서 0, 가운데서 절반, 손목에서 다 돈다. 없으면 손바닥을 뒤집을 때 그 각도가 팔꿈치의 접힌 줄 한 곳에 걸려 턱이 진다
ROLLS |= {f"{side}Sleeve{k}": (f"{side}ForeArm", share) for side in ("Left", "Right") for k, share in ((3, 0.0), (4, 0.5))}

#: 6.5절 Unity 사람 뼈 대응(오른쪽은 Left → Right 로 같은 규칙)
HUMANOID_BASE = {
    "Hips": "Hips", "Spine": "Spine", "Spine1": "Chest", "Spine2": "UpperChest", "Neck": "Neck", "Head": "Head",
    "LeftShoulder": "LeftShoulder", "LeftArm": "LeftUpperArm", "LeftForeArm": "LeftLowerArm", "LeftHand": "LeftHand",
    "LeftUpLeg": "LeftUpperLeg", "LeftLeg": "LeftLowerLeg", "LeftFoot": "LeftFoot", "LeftToeBase": "LeftToes",
}

#: 손가락 뼈 30개(56뼈 계약의 뒤쪽 차례)와 Unity 이름. 마디 1 · 2 · 3 = Proximal · Intermediate · Distal
HUMANOID_FINGERS = {
    f"{side}Hand{finger}{k}": f"{side}{unity}{joint}" for side in ("Left", "Right")
    for finger, unity in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Pinky", "Little"))
    for k, joint in enumerate(("Proximal", "Intermediate", "Distal"), 1)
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


def _rest_R(row: dict, y=None) -> np.ndarray:
    y = np.array(row["tail"]) - np.array(row["head"]) if y is None else np.array(y)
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


def followers(path: Path = FOLLOWERS_TXT) -> dict:
    """영상에서 읽지 않고 다른 뼈를 따라 움직이는 뼈: 묶은 머리 `tail`, `of` 가 도는 만큼의 반만 도는 `halves`, `of` 의 비틀림을 `share` 만큼만 도는 `rolls`."""
    out = {"tail": [], "halves": [], "rolls": []}
    for r in parse_bones(path):
        bone = {"name": r["name"], "parent": r["parent"], "head": _r(r["head"]), "rest_R": [_r(row) for row in _rest_R(r)],
                "length": r["length"], "driven": True, "mirror": _pair_name(r["name"])}
        if r["name"] in HALVES:
            out["halves"].append({**bone, "of": HALVES[r["name"]]})
        elif r["name"] in ROLLS:
            of, share = ROLLS[r["name"]]
            out["rolls"].append({**bone, "of": of, "share": share})
        else:
            out["tail"].append(bone)
    return out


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
        **followers(),
        "sole_points": sole,
        "grip": {"hand": "RightHand", "local": [-0.01, 0.075, 0.0], "tip_axis": "+Z", "edge_axis": "+Y",
                 "hilt_back": 0.14, "sword_bone": "Sword", "sword_length": 0.805},
        "humanoid": humanoid,
        "blend": "assets/mannequin/mannequin.blend",
        "fbx_args": FBX_ARGS,
    }


def build_hands(bones_txt: Path = HANDS_TXT, body_txt: Path = BONES_TXT) -> dict:
    """26뼈 계약의 값을 그대로 두고 손가락 뼈만 더한다."""
    body, rows = build(body_txt), parse_bones(bones_txt)
    names = [b["name"] for b in body["bones"]] + list(HUMANOID_FINGERS)
    if [r["name"] for r in rows] != names:
        raise ValueError("bones_hands.txt 의 뼈 이름이나 차례가 다르다")
    for bone, row in zip(body["bones"], rows):
        if bone["parent"] != row["parent"] or not np.allclose(bone["head"], row["head"], rtol=0, atol=5e-4):
            raise ValueError(f"bones_hands.txt 의 몸이 bones.txt 와 다르다: {bone['name']}")
    fingers = [{
        "name": r["name"], "parent": r["parent"], "head": _r(r["head"]), "rest_R": [_r(row) for row in _rest_R(r, r["y"])],
        "length": r["length"], "driven": True, "mirror": _pair_name(r["name"]),
    } for r in rows[len(body["bones"]):]]
    return {**body, "name": "mannequin56", "skeleton": "mannequin56/1", "bones": body["bones"] + fingers,
            "humanoid": {**body["humanoid"], **HUMANOID_FINGERS}, "blend": "assets/mannequin/mannequin_hands.blend"}


def dumps(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    code = 0
    for out, source, target in ((OUT, BONES_TXT, build()), (OUT_HANDS, HANDS_TXT, build_hands())):
        text = dumps(target)
        if "--check" in argv:
            cur = out.read_text(encoding="utf-8") if out.exists() else None
            ok = cur is not None and cur.replace("\r\n", "\n") == text
            print(f"{out.name}: {source.name} " + ("와 같다" if ok else "와 다르다 — make_target.py 를 돌려 다시 만든다"))
            code = code if ok else 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"쓴 파일: {out} ({len(text)} 자)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

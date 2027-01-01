# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""M5 굽기 · 내보내기 (T23). 엔진 기술 설계 6.3 · 6.4 · 6.6절, 1.5절, 11절 T23.

`refined`(표준 골격 · 세계 좌표 `W`)를 내보내기 좌표 `E` 로 옮기고(방위 정규화), 로컬 회전 · `Hips` 위치 채널을 numpy 로 미리 계산해
Blender 헤드리스(`blender/bake_fbx.py`)에서 키만 넣어 FBX 로 굽는다. 두 판을 낸다:

  - 루트 모션 판 `<이름>.fbx`            : `E` 로 옮긴 그대로(`Hips` 위치 키가 이동을 싣는다)
  - 제자리 판 `<이름>-inplace.fbx`        : `Hips` xy 에서 가우시안(σ = 0.25초)으로 평활한 경로를 뺀다. 뺀 경로는 `<이름>.rootpath.json`
  - 곁 파일 `<이름>.grip.json`            : 두 손 쥠(6.4절)
  - 곁 파일 `<이름>.footcontacts.json`    : 발별 접지 · 관측과 온몸의 공중 구간(6.4절)

굽고 나면 FBX 를 다시 들여(`blender/verify_fbx.py`) 뼈 머리 위치가 기대값과 1 mm 안인지, 프레임 수 · fps · 머리말을 확인한다.
내보내기 문(4.1절 `m2.engine.export_gate`)은 `export()` 가 지킨다.

이 모듈은 numpy 만 쓴다(`bpy` · torch 를 불러오지 않는다). Blender 는 `run_blender` 가 따로 띄운다.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk
from ..io import inputs_hash, read_json, read_npz, sha256_file, write_json, write_npz
from ..m2.engine import export_gate
from ..tool_paths import find_media_tool
from ..paths import child_env, patience
from . import tail
from .face_csv import SHAPES

TOOL_DIR = Path(__file__).resolve().parents[2]
BLENDER_DIR = TOOL_DIR / "blender"


BAKE_VERSION = 7  # 아래팔의 비틀림도 소매의 뼈가 나눠 돈다. 앞 판이 구운 파일을 이어서 하는 작업이 다시 내주지 않게

#: 6.3절: 방위 정규화에 쓰는 처음 구간 · 제자리 경로 평활
HEADING_WINDOW_S = 0.2
INPLACE_SIGMA_S = 0.25
#: 방위를 못 믿는 기준: Hips 정면 벡터의 수평 성분이 이보다 작으면(거의 눕거나 선 채 위를 봄) 그 프레임은 방위 계산에서 뺀다
HEADING_MIN_XY = 0.3
#: 왕복 검증 허용 오차(m) — 설계 6.3절 '1 mm'
ROUNDTRIP_TOL_M = 1e-3
UPPER_ARM_M = 0.28
#: 다시 들인 셰이프키 값이 넣은 값과 이만큼까지 달라도 된다
FACE_TOL = 2e-3


class BlenderError(Exception):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class ExportBlocked(Exception):
    """내보내기 문에 걸렸다(라이선스). `code` 는 `commercial_ok_false` · `license_snapshot_missing` 등."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# refined 읽기
# ---------------------------------------------------------------------------
@dataclass
class Refined:
    """`m3/refined.json` + `refined.npz`(2.5절)와 정본 클립의 fps."""
    rot_w: np.ndarray          # [N,26,4]
    root_w: np.ndarray         # [N,3]
    T_wc: np.ndarray           # [N,4,4]
    fps_num: int
    fps_den: int
    K: np.ndarray              # [3,3]
    width: int
    height: int
    meta: dict = field(default_factory=dict)     # refined.json 전체
    clip: dict = field(default_factory=dict)     # clip.json 전체
    arrays: dict = field(default_factory=dict)   # refined.npz 의 나머지 배열
    fingers: dict | None = None                  # fingers.npz(`load_fingers`). 손가락이 없는 작업은 None
    face: dict | None = None                     # face.npz(`load_face`). 표정이 없거나 손가락이 없는 작업은 None

    @property
    def n(self) -> int:
        return int(self.rot_w.shape[0])

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den


def load_fingers(folder, frames: int) -> dict | None:
    """`refined.npz` 옆의 손가락 `fingers.json` + `fingers.npz`: `hand_local[N,2,4]`(왼 · 오른손 뼈의 로컬 회전) · `finger_local[N,30,4]` · `ok[N,2]`.

    json 이 없으면 손가락을 켜지 않은 작업이라 None. 있는데 `refined.npz` 와 짝이 아니거나 값이 약속과 다르면 `ValueError`.
    """
    folder = Path(folder)
    if not (folder / "fingers.json").is_file():
        return None
    meta = read_json(folder / "fingers.json", schema="fingers/1")
    names = list(sk.load_target("mannequin56").bones[26:])
    if (meta.get("frames"), meta.get("bones")) != (frames, names):
        raise ValueError("fingers.json: 프레임 수나 뼈 이름이 다르다")
    if meta.get("refined_sha256") != sha256_file(folder / "refined.npz"):
        raise ValueError("fingers.json: 다른 refined.npz 에서 만든 손가락이다")
    try:
        arrays = read_npz(folder / "fingers.npz")
        hand, finger, ok = (arrays[k] for k in ("hand_local", "finger_local", "ok"))
    except (OSError, EOFError, KeyError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"fingers.npz 를 읽을 수 없다: {e}") from e
    if hand.shape != (frames, 2, 4) or finger.shape != (frames, len(names), 4) or ok.shape != (frames, 2) or ok.dtype != np.bool_:
        raise ValueError(f"fingers.npz: 모양이 다르다: {hand.shape}, {finger.shape}, {ok.shape} {ok.dtype}")
    out = {"hand_local": hand.astype(np.float64), "finger_local": finger.astype(np.float64), "ok": ok}
    for key in ("hand_local", "finger_local"):
        if not np.all(np.abs(np.linalg.norm(out[key], axis=-1) - 1.0) <= 1e-3):  # NaN · Inf 도 여기서 걸린다
            raise ValueError(f"fingers.npz:{key}: 단위 쿼터니언이 아니다")
    return out


def load_face(folder, frames: int) -> dict | None:
    """`refined.npz` 옆의 표정 `face.json` + `face.npz`: `value[N,52]`(`SHAPES` 차례, 0~1) · `ok[N]`.

    json 이 없으면 표정이 없는 작업이라 None. 있는데 `refined.npz` 와 짝이 아니거나 값이 약속과 다르면 `ValueError`.
    """
    folder = Path(folder)
    if not (folder / "face.json").is_file():
        return None
    meta = read_json(folder / "face.json", schema="face/1")
    if (meta.get("frames"), meta.get("shapes")) != (frames, list(SHAPES)):
        raise ValueError("face.json: 프레임 수나 셰이프 이름이 다르다")
    if meta.get("refined_sha256") != sha256_file(folder / "refined.npz"):
        raise ValueError("face.json: 다른 refined.npz 에서 만든 표정이다")
    try:
        arrays = read_npz(folder / "face.npz")
        value, ok = arrays["value"], arrays["ok"]
    except (OSError, EOFError, KeyError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"face.npz 를 읽을 수 없다: {e}") from e
    if value.shape != (frames, len(SHAPES)) or value.dtype != np.float32 or ok.shape != (frames,) or ok.dtype != np.bool_:
        raise ValueError(f"face.npz: 모양이 다르다: {value.shape} {value.dtype}, {ok.shape} {ok.dtype}")
    if not np.all((value >= 0) & (value <= 1)):  # NaN 도 여기서 걸린다
        raise ValueError("face.npz:value: 0~1 밖의 값이 있다")
    return {"value": value, "ok": ok}


def load_refined(job) -> Refined:
    """작업 폴더에서 `refined` 를 읽는다. fps · 크기는 `clip.json` 에서(2.5절의 `refined.json` 에는 없다)."""
    meta = read_json(job.path("m3", "refined.json"), schema="refined/1")
    arrays = read_npz(job.path("m3", "refined.npz"))
    clip = read_json(job.path("clip.json"), schema="clip/1")
    cam = meta["camera"]
    from ..core.camera import make_K

    n = len(arrays["rot_w"])
    fingers = load_fingers(job.path("m3"), n)
    return Refined(
        rot_w=arrays["rot_w"].astype(np.float64), root_w=arrays["root_w"].astype(np.float64),
        T_wc=arrays["T_wc"].astype(np.float64), fps_num=int(clip["fps"]["num"]), fps_den=int(clip["fps"]["den"]),
        K=make_K(cam["f"], cam["cx"], cam["cy"]), width=int(clip["width"]), height=int(clip["height"]),
        meta=meta, clip=clip, arrays=arrays, fingers=fingers,
        face=None if fingers is None else load_face(job.path("m3"), n))  # 얼굴은 손가락 마네킹에만 있다


def _get(refined, name):
    return refined[name] if isinstance(refined, dict) else getattr(refined, name)


# ---------------------------------------------------------------------------
# 내보내기 좌표 E
# ---------------------------------------------------------------------------
def hips_forward(rot_w) -> np.ndarray:
    """`Hips` 정면 벡터 `Rw[Hips]·(0,0,1)` `[N,3]`(1.3절)."""
    return R.mat_from_quat(np.asarray(rot_w, dtype=np.float64)[:, 0])[:, :, 2]


def heading_angle(rot_w, fps: float, window_s: float = HEADING_WINDOW_S) -> tuple[float, dict]:
    """처음 `window_s` 초의 `Hips` 정면 방위(수평면에서 +X 로부터 반시계)의 중앙값. 돌려주는 값 = (방위 rad, 설명).

    수평 성분이 `HEADING_MIN_XY` 보다 작은 프레임(거의 위 · 아래를 봄)은 뺀다. 처음 구간에 믿을 프레임이 없으면 클립 전체에서,
    그래도 없으면 `None`(방위를 정할 수 없어 돌리지 않는다). 방위는 원을 돌므로 ±π 경계를 넘는 값이 섞여도 중앙값이 튀지 않게
    첫 믿을 프레임의 방위를 기준으로 차이만 모아 중앙값을 낸다.
    """
    f = hips_forward(rot_w)
    xy = np.hypot(f[:, 0], f[:, 1])
    n0 = max(1, int(round(window_s * fps)))
    ok = xy >= HEADING_MIN_XY
    scope = "window"
    use = np.flatnonzero(ok[:n0])
    if use.size == 0:
        use = np.flatnonzero(ok)
        scope = "clip"
    if use.size == 0:
        return None, {"scope": "none", "frames": 0, "reason": "heading_undefined"}
    psi = np.arctan2(f[use, 1], f[use, 0])
    ref = psi[0]
    d = (psi - ref + np.pi) % (2 * np.pi) - np.pi
    med = ref + float(np.median(d))
    return float((med + np.pi) % (2 * np.pi) - np.pi), {"scope": scope, "frames": int(use.size), "spread_rad": float(d.max() - d.min())}


def rz_matrix(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def to_export_space(refined, heading_norm: bool = True, fps: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`W` → `E`(1.1 · 6.3절). 돌려주는 값 = `(rot_e[N,26,4], root_e[N,3])`.

    `heading_norm`: 처음 0.2초의 `Hips` 정면 방위의 중앙값이 −Y 가 되게 Z 축으로 돌리고, 0번 프레임 `Hips` 의 xy 를 원점으로 옮긴다
    (높이는 그대로). 끄면 `W` 그대로다(돌리지도 옮기지도 않는다). `refined` 는 `Refined` · dict(`rot_w` · `root_w` [· `fps`]) 어느 쪽이든 된다.
    """
    rot_w = np.asarray(_get(refined, "rot_w"), dtype=np.float64)
    root_w = np.asarray(_get(refined, "root_w"), dtype=np.float64)
    if not heading_norm:
        return rot_w.copy(), root_w.copy()
    if fps is None:
        fps = float(_get(refined, "fps"))
    psi, _ = heading_angle(rot_w, fps)
    theta = 0.0 if psi is None else -math.pi / 2 - psi
    Rz = rz_matrix(theta)
    qz = R.quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), theta)
    rot_e = R.quat_mul(qz, rot_w)
    p0 = root_w[0]
    root_e = (root_w - p0) @ Rz.T
    root_e[:, 2] += p0[2]
    return rot_e, root_e


def gaussian_path(xy, sigma_frames: float) -> np.ndarray:
    """가우시안 평활. 가장자리는 끝점에 대한 점대칭(odd) 반사로 채워 직선 이동이 끝까지 그대로 남는다. `xy` = `[N,d]`."""
    x = np.asarray(xy, dtype=np.float64)
    n = x.shape[0]
    if n < 2 or sigma_frames <= 0:
        return x.copy()
    r = int(min(math.ceil(4.0 * sigma_frames), n - 1))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
    k /= k.sum()
    left = 2 * x[0] - x[1:r + 1][::-1]
    right = 2 * x[-1] - x[-r - 1:-1][::-1]
    pad = np.concatenate([left, x, right], axis=0)
    return np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(x.shape[1])], axis=1)


def inplace(root_e, fps: float, sigma_s: float = INPLACE_SIGMA_S) -> tuple[np.ndarray, np.ndarray]:
    """제자리 판(6.3절). `path(i)` = `E` 에서 `Hips` xy 를 가우시안(σ = 0.25초)으로 평활한 것.

    `Hips.xy(i) ← Hips.xy(i) − path(i) + path(0)`. 높이 · 회전은 그대로. 돌려주는 값 = `(root[N,3], path[N,2])`.
    """
    root_e = np.asarray(root_e, dtype=np.float64)
    path = gaussian_path(root_e[:, :2], sigma_s * fps)
    root = root_e.copy()
    root[:, :2] = root_e[:, :2] - path + path[0]
    return root, path


# ---------------------------------------------------------------------------
# 굽기 입력
# ---------------------------------------------------------------------------
def export_name(job) -> str:
    """산출 파일의 이름 = 작업 슬러그(`YYYYMMDD-HHMMSS-<슬러그>` 에서 앞의 시각을 뗀 것)."""
    m = re.match(r"^\d{8}-\d{6}-(.+)$", job.id)
    return m.group(1) if m else job.id


def local_rotations(T, rot_e) -> np.ndarray:
    """굽기용 로컬 회전 `[N,26,4]`. 움직이지 않는 뼈(`HeadTop_End` · `*Toe_End` · `Sword`)는 로컬 회전 0 으로 고정하고(1.3절),
    프레임을 따라 쿼터니언 부호를 맞춘다(6.6절 5번)."""
    q = sk.local_from_world(T, rot_e, hemi=False)
    q[:, ~T.driven] = np.array([1.0, 0.0, 0.0, 0.0])
    return R.hemisphere(R.quat_normalize(q))


TWIST = np.radians(120)   # 앞팔과 나누는 비틀림의 한계(손목에서 본 각)


def share_twist(fore, hand):
    """손목의 비틀림(앞팔 축 둘레)의 반을 앞팔 뼈로 옮긴다. `[N,4]` 로컬 회전 둘 → 같은 꼴 둘.

    사람은 손목이 아니라 앞팔의 두 뼈에서 돈다. 손의 세계 회전과 모든 뼈의 머리 위치는 그대로다.
    """
    q = R.hemisphere(hand)
    a = 2 * np.arctan2(q[:, 2], q[:, 0])                              # 뼈 축(로컬 Y) 둘레의 각
    a -= 2 * np.pi * np.round(np.median(a) / (2 * np.pi))
    h = np.clip(a, -TWIST, TWIST) / 4
    turn = np.stack([np.cos(h), 0 * h, np.sin(h), 0 * h], 1)
    return R.quat_mul(fore, turn), R.quat_mul(R.quat_inv(turn), q)


def add_fingers(q, fingers) -> np.ndarray:
    """26뼈의 로컬 회전 `[N,26,4]` 뒤에 손가락 30개를 붙이고 손 뼈 둘을 갈아 끼운다 → `[N,56,4]`.

    손목의 비틀림은 앞팔 둘이 반을 가진다. 다른 22뼈는 그대로다.
    `fingers` 가 None 이면(무대에서 손가락이 없는 사람) 앞팔과 손은 원래 값, 손가락은 쉼 자세다.
    """
    T = sk.load_target("mannequin56")
    out = np.concatenate([q, R.quat_identity((len(q), T.n - 26))], axis=1)
    if fingers is not None:
        for s, (fore, hand) in enumerate(zip(T.pair("ForeArm"), T.pair("Hand"))):
            out[:, fore], out[:, hand] = share_twist(q[:, fore], R.quat_normalize(fingers["hand_local"][:len(q), s]))
        out[:, 26:] = R.hemisphere(R.quat_normalize(fingers["finger_local"][:len(q)]))
    return out


def half_turn(q):
    """로컬 회전 `[N,4]` 의 절반. 굽힘과 비틀림(뼈 축 Y 둘레)을 갈라 반씩 나누어, 둘이 함께 커도 엉뚱한 쪽으로 돌지 않는다."""
    none = R.quat_identity((len(q),))
    twist = R.quat_normalize(q * np.array([1., 0, 1, 0]))
    bend = R.quat_mul(q, R.quat_inv(twist))
    return R.hemisphere(R.quat_mul(R.slerp(none, bend, .5), R.slerp(none, twist, .5)))


def part_twist(q, share):
    """위팔이나 아래팔에 달린 소매 뼈의 로컬 회전 `[N,4]`. 그 팔의 비틀림(뼈 축 Y 둘레)을 되돌려 `share` 만큼만 남긴다. 굽힘은 팔을 그대로 따른다.

    유니티의 사람형은 이 뼈를 움직이지 않는다. 팔에 달려 있어야 그때도 소매가 팔을 따라간다(어깨에 달면 T 자세로 남아 팔이 휜다)."""
    twist = R.quat_normalize(q * np.array([1., 0, 1, 0]))
    return R.hemisphere(R.quat_inv(R.slerp(R.quat_identity((len(q),)), twist, 1 - share)))


def add_followers(T, q, swing):
    """로컬 회전 `[N,뼈,4]` 뒤에 따라 움직이는 뼈 열다섯을 붙인다 → `(그 뼈까지 든 계약, [N,뼈+15,4])`.

    묶은 머리의 다섯(`tail.sway` 의 결과)과, 팔꿈치에서 아래팔의 반만 도는 둘, 위팔과 아래팔의 비틀림을 나눠 도는 소매의 넷씩이다.
    둘이 없으면 깊게 굽힌 팔꿈치가 납작해지고, 위팔의 넷이 없으면 허리에 손을 얹을 때 어깨가 꼬이고, 아래팔의 넷이 없으면 손바닥을 뒤집을 때 팔꿈치의 접힌 줄에 턱이 진다.
    """
    halves = [half_turn(q[:, T.i(b["of"])])[:, None] for b in T.raw["halves"]]
    rolls = [part_twist(q[:, T.i(b["of"])], b["share"])[:, None] for b in T.raw["rolls"]]
    return sk.whole(T), np.concatenate([q, swing, *halves, *rolls], axis=1)


def bake_arrays(T, rot_e, root_e, fingers=None, swing=None) -> dict:
    """키로 들어가는 값 `q_local`(`float32`로 굳힌 것) · `hips_loc` 와, 그 값에서 다시 계산한 기대 뼈 머리 위치 `heads[N,26,3]`.
    `fingers` 가 있으면 `q_local` · `heads` 가 56뼈다. `swing`(묶은 머리)이 있으면 그 뒤에 따라 움직이는 열다섯이 더 붙는다.

    기대값은 Blender 가 실제로 읽을 `float32` 값에서 계산해 숫자 반올림이 비교에 섞이지 않게 한다.
    """
    q = local_rotations(T, rot_e)
    if fingers is not None:
        T, q = sk.load_target("mannequin56"), add_fingers(q, fingers)
    if swing is not None:
        T, q = add_followers(T, q, swing)
    q = q.astype(np.float32)
    loc = sk.hips_channel(T, root_e).astype(np.float32)
    q64 = R.quat_normalize(q.astype(np.float64))
    rot_chk = sk.world_from_local(T, q64)
    root_chk = sk.root_from_channel(T, loc.astype(np.float64))
    heads = sk.fk_heads(T, rot_chk, root_chk)
    return {"q_local": q, "hips_loc": loc, "heads": heads.astype(np.float32), "rot_chk": rot_chk, "root_chk": root_chk}


def bake_paths(job, variant: str, name: str | None = None) -> dict:
    name = name or export_name(job)
    suffix = "" if variant == "root" else "-inplace"
    return {"fbx": job.path("m5", f"{name}{suffix}.fbx"), "json": job.path("m5", f"bake-{variant}.json"),
            "npz": job.path("m5", f"bake-{variant}.npz")}


def prepare_variant(job, variant: str, refined: Refined, heading_norm: bool, T=None):
    """한 판의 `(rot_e, root_e, path)`. `path` 는 제자리 판만."""
    T = T or sk.load_target()
    rot_e, root_e = to_export_space(refined, heading_norm)
    path = None
    if variant == "inplace":
        root_e, path = inplace(root_e, refined.fps)
    elif variant != "root":
        raise ValueError(f"variant 는 'root' 나 'inplace': {variant}")
    return rot_e, root_e, path


def write_bake_input(job, variant: str = "root", refined: Refined | None = None, name: str | None = None,
                     heading_norm: bool | None = None) -> Path:
    """굽기 입력(`m5/bake-<판>.json` + `.npz`)을 쓰고 JSON 경로를 돌려준다. 기대 뼈 머리 위치(`heads`)도 같은 npz 에 든다."""
    T = sk.load_target()
    refined = refined or load_refined(job)
    if heading_norm is None:
        heading_norm = bool(job.options.get("export", {}).get("heading_norm", True))
    name = name or export_name(job)
    rot_e, root_e, _ = prepare_variant(job, variant, refined, heading_norm, T)
    swing = tail.sway(*to_export_space(refined, heading_norm), refined.fps)     # 제자리 판도 실제로 움직인 길로 흔들린다
    arrays = bake_arrays(T, rot_e, root_e, refined.fingers, swing)
    if refined.fingers is not None:
        T = sk.load_target("mannequin56")
    T = sk.whole(T)
    paths = bake_paths(job, variant, name)
    write_npz(paths["npz"], q_local=arrays["q_local"], hips_loc=arrays["hips_loc"], heads=arrays["heads"],
              **({} if refined.face is None else {"face": refined.face["value"]}))
    write_json(paths["json"], {
        "schema": "bakein/1", "name": name, "action": name, "variant": variant,
        "fps": {"num": refined.fps_num, "den": refined.fps_den}, "frames": refined.n,
        "blend": (TOOL_DIR / T.blend).as_posix(), "fbx": paths["fbx"].as_posix(), "npz": paths["npz"].as_posix(),
        "bones": list(T.bones), "driven": [bool(d) for d in T.driven], "parent": [int(p) for p in T.parent],
        "rest_heads": T.rest_head.tolist(), "fbx_args": T.fbx_args, "check_tol_m": 1e-5,
        "heading_norm": bool(heading_norm),
        **({} if refined.face is None else {"shapes": list(SHAPES)}),
    }, indent=1)
    return paths["json"]


def write_verify_input(job, variant: str, name: str | None = None) -> Path:
    """다시 들여 검증할 입력(`m5/verify-<판>.json`). 기대값은 굽기 입력의 npz 를 그대로 쓴다."""
    T = sk.load_target()
    spec = read_json(bake_paths(job, variant, name)["json"], schema="bakein/1")
    p = job.path("m5", f"verify-{variant}.json")
    write_json(p, {
        "schema": "verifyin/1", "fbx": spec["fbx"], "npz": spec["npz"], "fps": spec["fps"], "frames": spec["frames"],
        "bones": spec["bones"], "parent": spec["parent"], "sword_parent": T.bones[int(T.parent[T.i("Sword")])],
        "tol_m": ROUNDTRIP_TOL_M, "upper_arm_m": UPPER_ARM_M,
        **({"shapes": spec["shapes"], "face_tol": FACE_TOL} if "shapes" in spec else {}),
    }, indent=1)
    return p


# ---------------------------------------------------------------------------
# 곁 파일
# ---------------------------------------------------------------------------
def grip_weights(n: int, segments, ramp: int = 2) -> np.ndarray:
    """프레임별 두 손 쥠 가중 `[N]`. 구간 `[start, end]`(양 끝 포함) 안에서 가장자리 `ramp` 프레임은 경사(1/(ramp+1), 2/(ramp+1), … → 1)."""
    w = np.zeros(n)
    for seg in segments:
        s, e = int(seg["start"]), int(seg["end"])
        for i in range(max(s, 0), min(e, n - 1) + 1):
            w[i] = max(w[i], min(1.0, (i - s + 1) / (ramp + 1), (e - i + 1) / (ramp + 1)))
    return w


def _grip_segments(refined: Refined) -> list[dict]:
    segs = refined.meta.get("grip")
    if segs is not None:
        return [{"start": int(s["start"]), "end": int(s["end"])} for s in segs]
    th = refined.arrays.get("two_hand")
    if th is None:
        return []
    on = np.asarray(th) > 0.5
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            out.append({"start": i, "end": j})
            i = j + 1
        else:
            i += 1
    return out


def write_grip(job, refined: Refined | None = None, name: str | None = None) -> Path:
    """왼손 쥠 곁 파일 `m5/<이름>.grip.json`(6.4절)."""
    T = sk.load_target()
    refined = refined or load_refined(job)
    name = name or export_name(job)
    segs = _grip_segments(refined)
    sword = refined.meta.get("sword") or {}
    present = bool(sword.get("present", False))
    length = float(sword.get("length_m") or T.grip.get("sword_length", 0.805))
    w = grip_weights(refined.n, segs)
    p = job.path("m5", f"{name}.grip.json")
    write_json(p, {
        "schema": "grip/1", "clip": name, "fps": {"num": refined.fps_num, "den": refined.fps_den}, "frames": refined.n,
        "two_hand": segs, "weight": [round(float(x), 4) for x in w],
        "left_grip": {"bone": T.grip["sword_bone"], "along_tip_m": -float(T.grip["hilt_back"])},
        "sword": {"bone": T.grip["sword_bone"], "parent": T.grip["hand"], "tip_axis": "bone +Y", "length_m": length, "present": present},
    }, indent=1)
    return p


def _frame_flags(values, shape, source: str) -> tuple[np.ndarray, str]:
    """관측 기록이 없는 옛 작업은 거짓으로 두고 그 출처를 표시한다."""
    if values is None:
        return np.zeros(shape, dtype=bool), f"{source} (missing, false)"
    flags = np.asarray(values, dtype=bool)
    if flags.shape != shape:
        raise ValueError(f"{source}: expected {shape}, got {flags.shape}")
    return flags, source


def _foot_track(segments, observed: np.ndarray, frame_locks: np.ndarray | None) -> dict:
    """같은 접지 구간으로 프레임별 상태를 채운다. 이웃한 고정 구간은 게임이 각각 새로 고정할 수 있게 보존한다."""
    state = ["none"] * len(observed)
    locked = np.zeros(len(state), dtype=bool)
    intervals = []
    for seg in sorted(segments, key=lambda s: s["start"]):
        start, end, kind = seg["start"], seg["end"], seg["kind"]
        if not 0 <= start <= end < len(state) or (intervals and start <= intervals[-1]["end"]):
            raise ValueError(f"refined.json:contacts 구간이 겹치거나 프레임 범위를 벗어났다: {seg}")
        if kind not in ("planted", "sliding"):
            raise ValueError(f"refined.json:contacts 알 수 없는 접지 상태: {kind}")
        point = seg.get("point")
        if point == "toe":
            point = "ball"  # Unity ContactFootTest의 앞꿈치 이름
        span = slice(start, end + 1)
        default_lock = True if frame_locks is None else frame_locks[start]
        accepted = kind == "planted" and bool(seg.get("locked", default_lock))
        locked[span] = accepted if frame_locks is None else frame_locks[span]
        if np.any(locked[span] != accepted):
            raise ValueError(f"refined.json:contacts와 refined.npz:locked의 고정 여부가 다르다: {seg}")
        intervals.append({"start": start, "end": end, "kind": kind, "point": point if point in ("heel", "ball") else "mid", "locked": accepted})
        state[span] = [kind] * (end - start + 1)
    return {"state": state, "intervals": intervals, "observed": observed.tolist(), "locked": locked.tolist()}


def write_footcontacts(job, refined: Refined | None = None, name: str | None = None) -> Path:
    """두 FBX가 공유하는 발 접지 곁 파일. 접지 표시와 원본 관측 여부는 별개다."""
    refined = refined or load_refined(job)
    name = name or export_name(job)
    n = refined.n
    draft_valid = None
    draft_path = job.path("m2", "draft.npz")
    if draft_path.is_file():
        with np.load(draft_path, allow_pickle=False) as draft:
            draft_valid = draft.get("valid")
    present, present_source = _frame_flags(draft_valid, (n,), "m2/draft.npz:valid")
    foot_flags = refined.arrays.get("foot_observed")
    observed, observed_source = _frame_flags(foot_flags, (n, 2), "m3/refined.npz:foot_observed")
    contacts = refined.meta.get("contacts", {})
    contacts_source = "m3/refined.json:contacts"
    frame_locks = refined.arrays.get("locked")
    planted = [seg for rows in contacts.values() for seg in rows if seg["kind"] == "planted"]
    lock_sources = []
    if any("locked" in seg for seg in planted):
        lock_sources.append("m3/refined.json:contacts[].locked")
    if frame_locks is not None:
        frame_locks, source = _frame_flags(frame_locks, (n, 2), "m3/refined.npz:locked")
        lock_sources.append(source)
    elif not lock_sources or any("locked" not in seg for seg in planted):
        lock_sources.append("missing — treated as locked")
    if any(issue["code"] == "no_ground_contact" for issue in refined.meta.get("issues", [])):
        contacts = {}
        observed = np.zeros_like(observed)
        contacts_source = observed_source = "m3/refined.json:issues[no_ground_contact]"
        lock_sources = [contacts_source]

    feet = {}
    for k, side in enumerate(("L", "R")):
        segments = contacts.get(side, [])
        if foot_flags is not None and not observed[:, k].any():
            segments = []
        feet[side] = _foot_track(segments, observed[:, k], None if frame_locks is None else frame_locks[:, k])
    air = []
    for row in refined.meta.get("air", []):
        start, end = max(0, row["takeoff"] + 1), min(n - 1, row["land"] - 1)
        if start <= end:
            air.append({"start": start, "end": end})

    path = job.path("m5", f"{name}.footcontacts.json")
    payload = {
        "schema": "footcontacts/1", "clip": name, "fps": {"num": refined.fps_num, "den": refined.fps_den}, "frames": n,
        "feet": feet, "air": air, "person_present": present.tolist(),
        "floor": {"space": "E", "axis": "Z", "height": 0.0, "unit": "m"},
        "source": {"frames": "m3/refined.npz:rot_w", "fps": "clip.json:fps", "contacts": contacts_source,
                   "observed": observed_source, "locked": " / ".join(lock_sources), "air": "m3/refined.json:air (takeoff < frame < land)",
                   "person_present": present_source, "floor": "m3/refined.json:floor (W z=0, E preserves z)"},
    }
    avatar = job.path("m3", "avatar-floor.json")
    if avatar.is_file():
        calibration = read_json(avatar, "avatar-floor/1")
        if calibration["refined_sha256"] == sha256_file(job.path("m3", "refined.npz")):
            if len(calibration["keys"]) != n:
                raise ValueError("Avatar floor keys must cover the entire exported clip")
            payload["avatar_floor"] = {k: calibration[k] for k in ("schema", "avatar", "human_scale", "bones", "keys")}
    write_json(path, payload, indent=1)
    return path


def write_rootpath(job, path_xy, refined: Refined, name: str | None = None) -> Path:
    """제자리 판에서 뺀 경로 `m5/<이름>.rootpath.json`(`E` 좌표 m)."""
    name = name or export_name(job)
    p = job.path("m5", f"{name}.rootpath.json")
    write_json(p, {
        "schema": "rootpath/1", "clip": name, "fps": {"num": refined.fps_num, "den": refined.fps_den}, "frames": refined.n,
        "sigma_s": INPLACE_SIGMA_S, "xy": [[round(float(x), 6), round(float(y), 6)] for x, y in path_xy],
    }, indent=1)
    return p


def checked_sidecars(files, clip, name):
    """Verify the common timeline and the redundant per-frame contact tracks."""
    n = clip["frames"]
    docs = {key: read_json(files[key], schema=key + "/1") for key in ("rootpath", "footcontacts", "grip")}
    for doc in docs.values():
        if doc["clip"] != name or doc["frames"] != n or doc["fps"] != clip["fps"]:
            raise ValueError("sidecar timeline")

    def intervals(rows):
        last = -1
        for row in rows:
            start, end = row["start"], row["end"]
            if type(start) is not int or type(end) is not int or not last < start <= end < n:
                raise ValueError("sidecar interval")
            last = end

    def flags(values):
        array = np.asarray(values)
        if array.shape != (n,) or array.dtype != np.bool_:
            raise ValueError("sidecar flags")
        return array

    path = np.asarray(docs["rootpath"]["xy"], dtype=float)
    if path.shape != (n, 2) or not np.isfinite(path).all():
        raise ValueError("root path")
    grip = docs["grip"]
    intervals(grip["two_hand"])
    weight = np.asarray(grip["weight"], dtype=float)
    if weight.shape != (n,) or not np.allclose(weight, grip_weights(n, grip["two_hand"]), atol=5.1e-5):
        raise ValueError("grip weight")
    contacts = docs["footcontacts"]
    intervals(contacts["air"])
    flags(contacts["person_present"])
    for side in ("L", "R"):
        foot = contacts["feet"][side]
        intervals(foot["intervals"])
        expected = _foot_track(foot["intervals"], flags(foot["observed"]), flags(foot["locked"]))
        if expected != foot:
            raise ValueError("foot contacts")
    return docs


# ---------------------------------------------------------------------------
# Blender 실행
# ---------------------------------------------------------------------------
def find_blender(blender=None, *, settings=None) -> Path:
    if blender:
        settings = {"blender": blender}
    try:
        return Path(find_media_tool("blender", settings))
    except FileNotFoundError as exc:
        raise BlenderError("blender_not_found", "Blender 5.1 이상을 설치하고 경로를 확인해 주세요.") from exc


def _tail(text: str, n: int = 3000) -> str:
    return text[-n:] if text else ""


def run_blender(script, args=(), timeout: float = 900.0, blender=None, check: bool = True) -> dict:
    """헤드리스 Blender 로 `script` 를 돌린다: `blender -b --factory-startup --python-exit-code 1 --python <script> -- <인자>`.

    창을 띄우지 않는다. `args` 에 `--result <경로>` 가 있으면 그 JSON 을 읽어 `result` 로 돌려준다.
    `timeout` 초가 지나면 끝낸다. 맥에서는 그 세 배를 기다린다(`patience`).
    돌려주는 값: `{ok, returncode, seconds, result, stdout, stderr, cmd}`. `check=True`(기본)면 실패 때 `BlenderError`.
    """
    exe = find_blender(blender)
    args = [str(a) for a in args]
    cmd = [str(exe), "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(script), "--", *args]
    result_path = Path(args[args.index("--result") + 1]) if "--result" in args else None
    if result_path is not None and result_path.exists():
        result_path.unlink()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    timeout *= patience()
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(cmd, env=child_env(), capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, creationflags=flags)
    except subprocess.TimeoutExpired as e:
        raise BlenderError("blender_timeout", f"{Path(script).name} 가 {timeout:.0f}초 안에 끝나지 않았다") from e
    seconds = time.perf_counter() - t0
    out = cp.stdout.decode("utf-8", errors="replace")
    err = cp.stderr.decode("utf-8", errors="replace")
    result = None
    if result_path is not None and result_path.is_file():
        try:
            result = read_json(result_path)
        except (OSError, ValueError):
            result = None
    info = {"ok": cp.returncode == 0, "returncode": cp.returncode, "seconds": seconds, "result": result,
            "stdout": _tail(out), "stderr": _tail(err), "cmd": cmd}
    if check and cp.returncode != 0:
        why = (result or {}).get("error") or _tail(err or out, 1500)
        raise BlenderError("blender_failed", f"{Path(script).name} 끝 코드 {cp.returncode}: {why}")
    return info


# ---------------------------------------------------------------------------
# 단계: 굽기 · 내보내기
# ---------------------------------------------------------------------------
def _bake_inputs(job, name: str, heading_norm: bool) -> str:
    T_json = TOOL_DIR / "targets" / "mannequin26.json"
    blend = TOOL_DIR / "assets" / "mannequin" / "mannequin.blend"
    files = [job.path("m3", "refined.json"), job.path("m3", "refined.npz"), T_json, blend, job.path("clip.json")]
    draft = job.path("m2", "draft.npz")
    avatar = job.path("m3", "avatar-floor.json")
    if avatar.is_file():
        files.append(avatar)
    if draft.is_file():
        files.append(draft)  # 곁 파일의 원본 인물 유무(valid)
    if job.path("m3", "fingers.json").is_file():  # 손가락이 없는 작업의 지문은 그대로 둔다
        files += [job.path("m3", "fingers.json"), job.path("m3", "fingers.npz"), TOOL_DIR / "targets" / "mannequin56.json",
                  TOOL_DIR / "assets" / "mannequin" / "mannequin_hands.blend"]
        files += [p for p in (job.path("m3", "face.json"), job.path("m3", "face.npz")) if p.is_file()]
    return inputs_hash(files, {"stage": "m5.bake", "version": BAKE_VERSION, "heading_norm": bool(heading_norm), "name": name})


def bake(job, name: str | None = None, heading_norm: bool | None = None, timeout: float = 900.0) -> dict:
    """`m5.bake` 단계: 두 판 FBX · 곁 파일을 만들고 다시 들여 검증한다. 같은 입력이면 건너뛴다(`{"skipped": True}`).

    돌려주는 값: `{skipped, name, files{root, inplace, grip, footcontacts, rootpath, verify}, seconds{…}, verify{…}}`.
    """
    refined = load_refined(job)
    if heading_norm is None:
        heading_norm = bool(job.options.get("export", {}).get("heading_norm", True))
    name = name or export_name(job)
    stage = "m5.bake"
    inputs = _bake_inputs(job, name, heading_norm)
    if not job.stage_begin(stage, inputs):
        # A resumed run must not sign an edited FBX with an old verification report.
        files = _bake_files(job, name)
        if _bake_intact(files, job.stage(stage).get("sha256")):
            return {"skipped": True, "name": name, "files": files}
        job.stage_fail(stage, "damaged")
        job.stage_begin(stage, inputs)
    t0 = time.perf_counter()
    secs = {}
    try:
        t = time.perf_counter()
        variants = ("root", "inplace")
        specs = [write_bake_input(job, v, refined, name, heading_norm) for v in variants]
        rot_e, root_e = to_export_space(refined, heading_norm)
        _, path = inplace(root_e, refined.fps)
        write_rootpath(job, path, refined, name)
        write_grip(job, refined, name)
        write_footcontacts(job, refined, name)
        secs["prepare"] = time.perf_counter() - t
        job.log(stage, f"굽기 입력 {len(specs)}개 · 프레임 {refined.n} · fps {refined.fps_num}/{refined.fps_den} · 방위 정규화 {heading_norm}")

        bake_res = job.path("m5", "bake-result.json")
        args = [a for s in specs for a in ("--input", s)] + ["--result", bake_res]
        info = run_blender(BLENDER_DIR / "bake_fbx.py", args, timeout=timeout)
        secs["bake_blender"] = info["seconds"]
        job.log(stage, f"Blender 굽기 {info['seconds']:.1f}초")

        vspecs = [write_verify_input(job, v, name) for v in variants]
        ver_res = job.path("m5", "verify.json")
        vargs = [a for s in vspecs for a in ("--input", s)] + ["--result", ver_res]
        try:
            vinfo = run_blender(BLENDER_DIR / "verify_fbx.py", vargs, timeout=timeout)
        except BlenderError:
            result = read_json(ver_res) if ver_res.is_file() else {}
            raise BlenderError("verify_failed", "; ".join(
                f"{Path(i['fbx']).name}: {i.get('errors')}" for i in result.get("items", [])) or "검증이 멈췄다") from None
        secs["verify_blender"] = vinfo["seconds"]
        job.log(stage, f"Blender 검증 {vinfo['seconds']:.1f}초 · " + ", ".join(
            f"{Path(i['fbx']).name} 오차 {i['max_head_err_m'] * 1000:.4f} mm" for i in vinfo["result"]["items"]))
        secs["total"] = time.perf_counter() - t0
        files = _bake_files(job, name)
        job.stage_end(stage, outputs=files.values(), sha256={k: sha256_file(p) for k, p in files.items()},
                      bake={"frames": refined.n, "heading_norm": bool(heading_norm), "seconds": secs,
                            "bytes": {k: files[k].stat().st_size for k in ("root", "inplace")}})
    except BaseException as e:
        code = getattr(e, "code", type(e).__name__)
        job.stage_fail(stage, str(code), str(e))
        job.log(stage, f"실패: {e}", level="ERROR")
        raise
    return {"skipped": False, "name": name, "files": files, "seconds": secs, "verify": vinfo["result"]}


def _bake_intact(files, hashes):
    return (isinstance(hashes, dict) and hashes.keys() == files.keys() and
            all(p.is_file() and not p.is_symlink() and hashes[k] == sha256_file(p) for k, p in files.items()))


def _bake_files(job, name: str) -> dict:
    return {"root": job.path("m5", f"{name}.fbx"), "inplace": job.path("m5", f"{name}-inplace.fbx"),
            "grip": job.path("m5", f"{name}.grip.json"), "footcontacts": job.path("m5", f"{name}.footcontacts.json"),
            "rootpath": job.path("m5", f"{name}.rootpath.json"),
            "verify": job.path("m5", "verify.json")}


def check_export_gate(job) -> None:
    """내보내기 문(4.1절). 막히면 `ExportBlocked`."""
    draft = job.path("m2", "draft.json")
    ok, reason = export_gate(draft)
    if not ok and reason.startswith("license_snapshot_missing"):
        ok, reason = export_gate(draft, base=job.dir)  # 사본 경로가 작업 폴더 기준일 수도 있다
    if not ok:
        code, _, msg = reason.partition(":")
        raise ExportBlocked(code.strip(), msg.strip())


def export(job, out_dir, inplace: bool | None = None, heading_norm: bool | None = None) -> dict:
    """FBX · 곁 파일을 `out_dir` 로 내준다. 내보내기 문을 지난 뒤 `bake` 를 돌리고(같은 입력이면 건너뜀) 파일을 복사한다.

    `inplace=True` 면 제자리 판 + `rootpath.json`, 아니면 루트 모션 판. 두 판 모두 `grip.json` · `footcontacts.json` 을 함께 낸다.
    돌려주는 값: `{out_dir, files:[경로…], inplace, bake}`.
    """
    check_export_gate(job)
    if inplace is None:
        inplace = bool(job.options.get("export", {}).get("inplace", False))
    res = bake(job, heading_norm=heading_norm)
    files = res["files"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pick = ["inplace", "rootpath"] if inplace else ["root"]
    pick.extend(("grip", "footcontacts"))
    copied = []
    for key in pick:
        dst = out / files[key].name
        shutil.copyfile(files[key], dst)
        copied.append(dst)
    return {"out_dir": out, "files": copied, "inplace": bool(inplace), "bake": res}

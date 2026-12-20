# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""위치 → 회전 (T10). 엔진 기술 설계 4.3절 4번 · 4.4절.

관절 **위치**만 내는 엔진(MediaPipe 등)의 결과를 표준 골격(마네킹 26뼈)의 뼈 세계 회전으로 바꾼다.


좌표계: 입력 위치와 출력 회전은 **카메라 좌표 `C`**(+X 오른쪽 · +Y 아래 · +Z 앞)다. 안에서는 마네킹이 쓰는 모델 좌표(Blender 와 같은
Z 위 · 정면 −Y · 왼쪽 +X)로 바꿔 계산하고 끝에서 되돌린다 — `C = C_FROM_MODEL · 모델`(6.1절 시험 ①: 쉼 자세 `Hips` 정면이 카메라 쪽
`(0,0,−1)`, 위가 `(0,−1,0)`, 왼쪽이 화면 오른쪽).

  solve_translation(X, uv, K, w) -> t        엔진 좌표(원점이 엉덩이 가운데인 m)에 더하면 2D 점에 투영되게 하는 옮김 `t`
  rotations_from_positions(P, conf, T, prev) 위치 `[K,3]`(또는 `[N,K,3]`) → 뼈 세계 회전 쿼터니언 `[26,4]`(또는 `[N,26,4]`)

관절 이름(`JOINTS`)은 엔진과 상관없는 표준 이름이다. 엔진 어댑터가 자기 점을 이 이름 차례로 채운다.
"""
from __future__ import annotations

from math import atan2

import numpy as np

from ..core import rot as R
from ..core.skeleton import Target

#: 위치 입력의 표준 이름(차례가 배열의 점 번호)
JOINTS = ("nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
          "left_big_toe", "right_big_toe", "left_index", "right_index", "left_pinky", "right_pinky", "left_thumb", "right_thumb")
JI = {n: i for i, n in enumerate(JOINTS)}

#: 모델 좌표(Z 위 · 정면 −Y · 왼쪽 +X) → 카메라 좌표. 위치에는 `C_FROM_MODEL`, 역은 전치. 열 = 모델 축을 `C` 로 적은 것
#: (카메라를 보는 사람: 몸 왼쪽 +X → 화면 오른쪽 +X_C, 위 +Z → −Y_C, 정면 −Y → 카메라 쪽 −Z_C)
C_FROM_MODEL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

UP = np.array([0.0, 0.0, 1.0])
BONE_AXIS = np.array([0.0, 1.0, 0.0])
HINGE = np.array([1.0, 0.0, 0.0])

# 의 값(출발값 — 9.1절 풀이기 시험 · 0단계에서 잰 뒤 고친다)
TORSO_PELVIS = (0.60, 0.40)       # 골반 틀의 좌우선: 엉덩이 너비 · 어깨 너비 비중(너비는 .18 · .38 m 로 나눠 섞는다)
TORSO_CHEST = (0.25, 0.75)
HIP_W, SHOULDER_W = 0.18, 0.38
SPINE_T = {"Spine": 0.26, "Spine1": 0.65, "Spine2": 1.0, "Neck": 1.0, "Head": 1.0}
HEAD_FACE_CONF, HEAD_FACE_AMOUNT = 0.38, 0.40
ROLL_AMOUNT = 0.42                # 팔다리 굽힘 평면으로 비틀림 잡기
REACH_AMOUNT = 0.64               # 닿는 범위로 누르기
FOOT_CONF, FOOT_LEN = 0.28, (0.025, 0.30)
HAND_CONF, HAND_LEN, HAND_BLEND, THUMB_CONF, THUMB_AMOUNT = 0.34, (0.019, 0.19), 0.70, 0.35, 0.60


# ---------------------------------------------------------------------------
# 옮김 풀이
# ---------------------------------------------------------------------------
def solve_translation(X, uv, K, w=None, return_residual: bool = False):
    """엔진 좌표 점 `X[J,3]`(원점이 엉덩이 가운데) 에 옮김 `t` 를 더한 것이 2D 점 `uv[J,2]` 에 투영되게 하는 `t[3]`(가중 최소제곱).

    점마다 두 식 `f·(X.x + t.x) − (u − cx)·(X.z + t.z) = 0`, `f·(X.y + t.y) − (v − cy)·(X.z + t.z) = 0`(4.3절 3번).
    `w[J]`(≥ 0)가 0 인 점은 쓰지 않는다. 쓸 수 있는 점이 둘 미만이면 `ValueError`. `return_residual=True` 면 `(t, rms_px)` —
    잔차는 투영한 점과 `uv` 의 화소 거리 RMS(가중 안 함, 쓴 점만).
    """
    X = np.asarray(X, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    w = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
    use = w > 0
    if use.sum() < 2:
        raise ValueError("옮김을 풀려면 가중치가 0 보다 큰 점이 둘 이상 있어야 한다")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Xs, us, ws = X[use], uv[use], np.sqrt(w[use])
    du, dv = us[:, 0] - cx, us[:, 1] - cy
    n = len(Xs)
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    A[0::2, 0], A[0::2, 2], b[0::2] = fx, -du, du * Xs[:, 2] - fx * Xs[:, 0]
    A[1::2, 1], A[1::2, 2], b[1::2] = fy, -dv, dv * Xs[:, 2] - fy * Xs[:, 1]
    sw = np.repeat(ws, 2)
    t, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
    if not return_residual:
        return t
    Xc = Xs + t
    z = np.where(Xc[:, 2] > 1e-9, Xc[:, 2], np.nan)
    pu, pv = fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy
    d = np.hypot(pu - us[:, 0], pv - us[:, 1])
    return t, float(np.sqrt(np.nanmean(d * d))) if np.isfinite(d).any() else float("inf")


# ---------------------------------------------------------------------------
# key_rig 의 부품(모델 좌표, 3×3 회전 행렬)
# ---------------------------------------------------------------------------
def _unit(v, default):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array(default, dtype=np.float64)


def _proj(v, normal):
    return v - normal * np.dot(v, normal)


def torso_rotation(up, left, prior) -> np.ndarray:
    """몸통 틀: 위 방향 `up` 과 왼쪽 방향 `left` 로 세운 회전(쉼 자세 축에 곱하는 변화량). `prior` = 앞 프레임 값(축이 퇴화할 때 쓴다)."""
    vertical = _unit(up, prior @ UP)
    side = _unit(_proj(left, vertical), _unit(_proj(prior @ HINGE, vertical), HINGE))
    back = _unit(np.cross(vertical, side), prior @ BONE_AXIS)
    side = _unit(np.cross(back, vertical), side)
    return np.stack([side, back, vertical], axis=1)


def aim(Rm, direction) -> np.ndarray:
    """뼈의 로컬 Y 축이 `direction` 을 향하도록 최단 호로 돌린다."""
    if np.linalg.norm(direction) < 1e-6:
        return Rm
    return R.shortest_arc(Rm @ BONE_AXIS, direction) @ Rm


def roll_toward(Rm, direction, local_reference, hint, amount) -> np.ndarray:
    """`direction` 축 둘레로 `Rm @ local_reference` 를 `hint` 쪽으로 `amount` 만큼 돌린다(비틀림 잡기)."""
    axis = _unit(direction, Rm @ BONE_AXIS)
    a = _proj(Rm @ local_reference, axis)
    b = _proj(hint, axis)
    if np.linalg.norm(a) * np.linalg.norm(b) < 0.00006:
        return Rm
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    angle = atan2(float(np.dot(axis, np.cross(a, b))), float(np.dot(a, b)))
    return R.rot_from_axis_angle(axis, amount * angle) @ Rm


def two_bones(origin, start, middle, end, lengths, amount, bend_fallback):
    """두 뼈(위팔 · 아래팔, 넓적다리 · 정강이)의 방향 벡터 둘. `amount` 만큼 '지금 만든 뼈대의 닿는 범위'(origin → end)로 누른다."""
    first = middle - start
    second = end - middle
    if amount == 0:
        return first, second
    v = (end - start) * (1 - amount) + (end - origin) * amount
    a, b = lengths
    if np.linalg.norm(v) < 0.025:
        return first, second
    axis = v / np.linalg.norm(v)
    reach = min(max(np.linalg.norm(v), abs(a - b) + 0.012), a + b - 0.005)
    along = (a * a + reach * reach - b * b) / (2 * reach)
    elbow_out = _unit(_proj(middle - origin, axis), _unit(_proj(bend_fallback, axis), HINGE))
    first_target = axis * along + elbow_out * max(0.0, a * a - along * along) ** 0.5
    return first_target, axis * reach - first_target


# ---------------------------------------------------------------------------
# 한 프레임
# ---------------------------------------------------------------------------
class _State:
    """프레임 사이로 넘기는 값: 골반 · 가슴 틀(모델 좌표 3×3). 시작은 단위 행렬(쉼 자세 그대로)."""

    def __init__(self, pelvis=None, chest=None):
        self.pelvis = np.eye(3) if pelvis is None else pelvis
        self.chest = np.eye(3) if chest is None else chest


def _frame(P, conf, T: Target, st: _State) -> np.ndarray:
    """모델 좌표 위치 `P[K,3]` · 신뢰도 `conf[K]` → 뼈 세계 회전 행렬 `[26,3,3]`(모델 좌표). `st` 를 갱신한다."""
    p = {n: P[i] for n, i in JI.items()}
    c = {n: float(conf[i]) for n, i in JI.items()}
    hip_center = (p["left_hip"] + p["right_hip"]) * 0.5
    shoulder_center = (p["left_shoulder"] + p["right_shoulder"]) * 0.5
    up = _unit(shoulder_center - hip_center, st.chest @ UP)
    hip_width = (p["left_hip"] - p["right_hip"]) / HIP_W
    shoulder_width = (p["left_shoulder"] - p["right_shoulder"]) / SHOULDER_W
    st.pelvis = torso_rotation(up, TORSO_PELVIS[0] * hip_width + TORSO_PELVIS[1] * shoulder_width, st.pelvis)
    st.chest = torso_rotation(up, TORSO_CHEST[0] * hip_width + TORSO_CHEST[1] * shoulder_width, st.chest)
    body_forward = st.chest @ -BONE_AXIS
    q_pelvis, q_chest = R.quat_from_mat(st.pelvis), R.quat_from_mat(st.chest)

    n = T.n
    Rw = np.empty((n, 3, 3))
    head = np.empty((n, 3))
    desired: dict[str, np.ndarray] = {}
    bends: dict[str, np.ndarray] = {}
    for b, name in enumerate(T.bones):
        par = T.parent[b]
        base = (Rw[par] @ T.rest_rel[b]) if par >= 0 else T.rest_R[b]
        head[b] = hip_center if par < 0 else head[par] + Rw[par] @ T.rest_off[b]
        q = base
        if name == "Hips":
            q = st.pelvis @ T.rest_R[b]
        elif name in SPINE_T:
            tt = SPINE_T[name]
            m = R.mat_from_quat(R.slerp(q_pelvis, q_chest, tt))
            q = m @ T.rest_R[b]
            if name == "Head":
                face_strength = min(c["nose"], max(c["left_ear"], c["right_ear"]))
                if face_strength > HEAD_FACE_CONF:
                    face = p["nose"] - (p["left_ear"] + p["right_ear"]) * 0.5
                    if 0.035 < np.linalg.norm(face) < 0.25:
                        q = roll_toward(q, up, T.rest_R[b].T @ -BONE_AXIS, face, HEAD_FACE_AMOUNT)
        elif name.startswith(("Left", "Right")):
            side = "Left" if name.startswith("Left") else "Right"
            part = side.lower()
            suffix = name[len(side):]
            if suffix == "Shoulder":
                q = aim(base, p[f"{part}_shoulder"] - shoulder_center)
            if suffix in ("Arm", "UpLeg"):
                is_arm = suffix == "Arm"
                names = ("shoulder", "elbow", "wrist") if is_arm else ("hip", "knee", "ankle")
                distal = side + ("ForeArm" if is_arm else "Leg")
                pts = [p[f"{part}_{j}"] for j in names]
                lengths = (float(T.length[b]), float(T.length[T.idx[distal]]))
                a_dir, b_dir = two_bones(head[b], *pts, lengths, REACH_AMOUNT, -body_forward if is_arm else body_forward)
                desired[name], desired[distal] = a_dir, b_dir
                bends[name] = np.cross(a_dir, b_dir)
                bends[distal] = bends[name]
            if name in desired:
                q = aim(base, desired[name])
                hint = bends[name]
                if np.dot(q @ HINGE, hint) < 0:
                    hint = -hint
                q = roll_toward(q, desired[name], HINGE, hint, ROLL_AMOUNT)
            if suffix == "Foot":
                ankle, toe = p[f"{part}_ankle"], p[f"{part}_big_toe"]
                direction = toe - ankle
                if c[f"{part}_big_toe"] < FOOT_CONF or not FOOT_LEN[0] < np.linalg.norm(direction) < FOOT_LEN[1]:
                    direction = body_forward - 0.20 * UP
                q = aim(base, direction)
            if suffix == "Hand":
                wrist = p[f"{part}_wrist"]
                fingers = (p[f"{part}_index"] + p[f"{part}_pinky"]) * 0.5
                conf = min(c[f"{part}_index"], c[f"{part}_pinky"])
                hand = fingers - wrist
                if conf > HAND_CONF and HAND_LEN[0] < np.linalg.norm(hand) < HAND_LEN[1]:
                    cur = _unit(base @ BONE_AXIS, BONE_AXIS)
                    blend = cur * (1 - HAND_BLEND) + (hand / np.linalg.norm(hand)) * HAND_BLEND
                    q = aim(base, blend)
                    thumb = p[f"{part}_thumb"] - fingers
                    if c[f"{part}_thumb"] > THUMB_CONF:
                        q = roll_toward(q, q @ BONE_AXIS, UP, thumb, THUMB_AMOUNT)
        Rw[b] = q
    return Rw


def prior_from_rot(T: Target, rot_c) -> _State:
    """앞 프레임의 뼈 세계 회전(카메라 좌표 `[26,4]`)에서 골반 · 가슴 틀의 시작값을 만든다(`prev` 인자)."""
    Rc = R.mat_from_quat(np.asarray(rot_c))
    Rm = np.einsum("ji,bjk->bik", C_FROM_MODEL, Rc)           # 모델 좌표로
    pelvis = Rm[T.idx["Hips"]] @ T.rest_R[T.idx["Hips"]].T
    chest = Rm[T.idx["Spine2"]] @ T.rest_R[T.idx["Spine2"]].T
    return _State(pelvis, chest)


def rotations_from_positions(P, conf, T: Target, prev=None) -> np.ndarray:
    """관절 위치 → 표준 골격의 뼈 세계 회전(카메라 좌표) 쿼터니언 `[w,x,y,z]`.

    `P` = `[K,3]`(한 프레임) 또는 `[N,K,3]`(여러 프레임, 차례로 이어서 푼다) — 카메라 좌표(m). 점 차례 = `JOINTS`.
    `conf` = `[K]` 또는 `[N,K]` 0..1. `prev` = 앞 프레임의 결과 `[26,4]`(없으면 쉼 자세에서 시작). 여러 프레임이면 쿼터니언 부호를 프레임을 따라 잇는다.
    움직이지 않는 뼈(`HeadTop_End` · `*Toe_End` · `Sword`)는 부모를 따라 로컬 회전 0 이다.
    """
    P = np.asarray(P, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    single = P.ndim == 2
    if single:
        P, conf = P[None], conf[None]
    if P.shape[-2] != len(JOINTS) or P.shape[-1] != 3 or conf.shape != P.shape[:2]:
        raise ValueError(f"위치는 [N, {len(JOINTS)}, 3], 신뢰도는 [N, {len(JOINTS)}] 이어야 한다: {P.shape}, {conf.shape}")
    st = prior_from_rot(T, prev) if prev is not None else _State()
    Pm = np.einsum("ij,nkj->nki", C_FROM_MODEL.T, P)        # 카메라 → 모델
    out = np.empty((len(P), T.n, 4))
    for i in range(len(P)):
        Rm = _frame(Pm[i], conf[i], T, st)
        out[i] = R.quat_from_mat(C_FROM_MODEL @ Rm)          # 모델 → 카메라(왼쪽에 곱한다)
    out = R.hemisphere(out)
    return out[0] if single else out

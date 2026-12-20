# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""좌우 뒤바뀜 (T13). 엔진 기술 설계 5.1절 ① · ② (③ 튀는 프레임은 `outliers.py`).

한 장씩 추정하는 엔진의 좌우 뒤바뀜은 두 꼴이다.

① **몸 전체의 앞뒤 뒤집힘**(등을 앞으로 읽음 — 실루엣은 같고 깊이가 거울상): 프레임마다 가설 둘 `H0`(엔진 그대로) · `H1`(깊이 거울
   `R1[b] = S·R0[짝(b)]·diag(−1,1,1)`, `S = diag(1,1,−1)`)을 두고 두 상태 비터비로 고른다.
② **팔 · 다리 한 쌍의 맞바뀜**(①을 적용한 뒤, 다리 쌍 · 팔 쌍 따로): 가설 `S1` = 그 쌍만 좌우를 바꿈
   `R'[왼] = Σ_b·R[오른]·diag(−1,1,1)`, `Σ_b = R[Hips]·diag(−1,1,1)·R[Hips]ᵀ`(골반 정중면 거울).

모든 회전은 카메라 좌표 `rot_c[N,26,4]`(`[w,x,y,z]`). `valid = false` 프레임은 두 상태의 자리 비용이 0 이고 전이 비용은 건너뛴 프레임 수로 나눈다.
"""
from __future__ import annotations

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk

#: 5.1절 ① 의 전이 비용에 쓰는 뼈
FLIP_BONES = ("Hips", "Spine2", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg")
LEG_SWAP_BONES = ("UpLeg", "Leg", "Foot", "ToeBase")
ARM_SWAP_BONES = ("Shoulder", "Arm", "ForeArm", "Hand")

#: 출발값(5.1절). `solve` 가 설정으로 덮어쓸 수 있다.
DEFAULTS = {
    "flip_unary": 0.30,          # U(H1)
    "flip_trans_clip": 2.1,      # rad
    "margin_ambiguous": 0.15,    # 여유가 이 값 미만이면 lr_ambiguous
    "swap_unary": 0.15,          # U(S1)
    "swap_min_len": 2,           # 프레임
    "swap_min_gain": 0.10,       # 비용 감소 비율(아래 swap_gain_scope 가 '무엇의' 비율인지 정한다)
    "swap_gain_scope": "path",   # "path"(전체 경로 비용 — 5.1절 글 그대로) | "segment"(그 구간 + 양쪽 경계 전이)
    "swap_frame": "hips",        # 위치를 어느 틀로 재나: "hips"(골반 축으로 적은 Hips 기준 위치) | "camera"(카메라 축)
    # 개정 1: 벌점을 '상태 1 인 프레임마다'(occupancy — 본문 5.1절)가 아니라 '상태가 바뀔 때마다'(switch)로 매긴다.
    # 프레임마다 매기면 벌점이 구간 길이에 비례해 쌓여 긴 맞바뀜 · 뒤집힘을 못 고쳤다(합성 다리 맞바뀜 976프레임 중 0).
    # 앞뒤 뒤집힘은 switch 가 기본이다(합성 70개: 틀린 프레임 257 → 164). 팔 · 다리 맞바뀜은 본문(occupancy)이 기본이다 — switch 로 켜면 맞게 고친 것(111)보다
    # 잘못 바꾼 것(133)이 많았다. 가설(골반 거울)이 진짜 엔진의 맞바뀜(관절 자리가 서로 바뀜)과 다르다는 것도 확인했다 → 개정 1 문서 '남은 것'.
    "flip_cost_model": "switch", "swap_cost_model": "occupancy", "flip_switch": 0.30, "swap_switch": 0.30, "prior_frame": 0.02,
    "margin_switch": 0.30,       # switch 모형의 모호 문턱: 구간을 반대로 했을 때 늘어나는 비용이 벌점 한 번(0.30)보다 작으면 lr_ambiguous
    # 개정 1: 클립의 처음이나 끝에 닿은 뒤집힘 구간은 경계가 하나뿐이다. 그 경계가 진짜 뒤집힘인지 동작이 한 프레임에 크게 바뀐 것인지(뛰기 · 빠른 돌기)
    # 연속성으로는 가를 수 없어, 고치지 않고 lr_ambiguous 로만 올린다(초안보다 나빠지지 않게). True 면 고친다.
    "flip_edge_apply": False,
    # 개정 1 후속: 팔다리 이름 바뀜(엔진이 무릎 · 발목 점의 좌우 이름을 바꿔 찍은 걸음)을 엔진 2D 로 찾는다(`detect_limb_label_swaps`).
    # 걸음의 판정: 속도로 예측한 자리에 '그대로' 맞춘 거리 − '서로 바꿔' 맞춘 거리 > max(label_gain_min, label_gamma × 평소 예측 오차)  (두 점의 합 ÷ 몸통 길이)
    # label_max_s 초 안에 갔다가 돌아온 토막만 스스로 고치고, 짝이 없는 걸음은 lr_ambiguous 로 올린다. label_overlap = '두 점이 겹쳤다'고 보는 거리(몸통 길이 단위)
    "limb_label": True, "label_gain_min": 0.30, "label_gamma": 6.0, "label_max_s": 0.2, "label_overlap": 0.15,
    "swap_max_frac": 0.5,        # 맞바뀜으로 뽑힌 프레임이 유효 프레임의 이 비율을 넘으면 통째로 버린다(엔진이 대부분 맞다고 본다 — 전체를 바꾸는 쪽은 벌점이 없어 우연히 뽑힌다)
}


def _params(params) -> dict:
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULTS})
    return p


# ---------------------------------------------------------------------------
# 가설 · 비터비
# ---------------------------------------------------------------------------
def flip_hypothesis(T: sk.Target, rot_c) -> np.ndarray:
    """깊이 거울 가설 `H1`(`[..., 26, 4]` → 같은 모양). `Hips` 위치는 그대로 둔다(호출하는 쪽)."""
    return sk.mirror(T, rot_c, sk.SIGMA_DEPTH)


def viterbi2(unary, trans) -> np.ndarray:
    """상태 둘의 최소 비용 경로. `unary[N,2]`, `trans[N−1,2,2]`(`trans[i,s,t]` = 프레임 i 의 상태 s → 프레임 i+1 의 상태 t). 돌려주는 값 `states[N]`(0 · 1).

    비용이 같으면 상태 0 을 고른다(엔진을 믿는 쪽).
    """
    unary = np.asarray(unary, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64)
    n = unary.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cost = np.empty((n, 2))
    back = np.zeros((n, 2), dtype=np.int64)
    cost[0] = unary[0]
    for i in range(1, n):
        for t in (0, 1):
            c0 = cost[i - 1, 0] + trans[i - 1, 0, t]
            c1 = cost[i - 1, 1] + trans[i - 1, 1, t]
            if c1 < c0:
                cost[i, t], back[i, t] = c1 + unary[i, t], 1
            else:
                cost[i, t], back[i, t] = c0 + unary[i, t], 0
    states = np.zeros(n, dtype=np.int64)
    states[-1] = 0 if cost[-1, 0] <= cost[-1, 1] else 1
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return states


def path_cost(unary, trans, states) -> float:
    """상태열의 총 비용."""
    states = np.asarray(states, dtype=np.int64)
    n = len(states)
    if n == 0:
        return 0.0
    c = float(unary[np.arange(n), states].sum())
    if n > 1:
        c += float(trans[np.arange(n - 1), states[:-1], states[1:]].sum())
    return c


def _runs(states) -> list[tuple[int, int, int]]:
    """상태열 → `[(시작, 끝, 상태)]`(양 끝 포함)."""
    out = []
    n = len(states)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and states[j + 1] == states[i]:
            j += 1
        out.append((i, j, int(states[i])))
        i = j + 1
    return out


def _margins(unary, trans, states, gap_len, per_frame: bool = True) -> list[dict]:
    """같은 상태가 이어진 구간마다 '그 구간만 반대 상태로 바꿨을 때 늘어나는 비용 ÷ 구간 길이'(5.1절 여유 기록)."""
    base = path_cost(unary, trans, states)
    rows = []
    for a, b, s in _runs(states):
        alt = states.copy()
        alt[a:b + 1] = 1 - s
        inc = path_cost(unary, trans, alt) - base
        rows.append({"a": a, "b": b, "state": s, "margin": inc / max(1, int(gap_len[a:b + 1].sum())) if per_frame else inc})
    return rows


def _valid_index(valid, n):
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, dtype=bool)
    return valid, np.flatnonzero(valid)


def _expand(states_v, idx_v, n) -> np.ndarray:
    """유효 프레임의 상태를 전체 프레임으로 넓힌다: 빠진 프레임은 바로 앞 유효 프레임의 상태(맨 앞은 첫 유효 프레임)."""
    out = np.zeros(n, dtype=np.int64)
    if len(idx_v) == 0:
        return out
    pos = np.searchsorted(idx_v, np.arange(n), side="right") - 1
    pos = np.clip(pos, 0, len(idx_v) - 1)
    return states_v[pos]


# ---------------------------------------------------------------------------
# ① 앞뒤 뒤집힘
# ---------------------------------------------------------------------------
def _switch_model(unary, trans, p, switch_cost: float, key: str) -> None:
    """개정 1 의 비용 모형(`cost_model = "switch"`): 자리 비용은 동률을 가르는 아주 작은 값만 두고, 상태가 바뀌는 전이에 벌점을 더한다(제자리에서 고친다)."""
    if p.get(key, "occupancy") != "switch":
        return
    unary[:, 1] = p["prior_frame"]
    if len(trans):
        trans[:, 0, 1] += switch_cost
        trans[:, 1, 0] += switch_cost


def _flip_costs(T, rot0, rot1, valid, p):
    """유효 프레임열(`v`)의 자리 · 전이 비용. 돌려주는 값 `(idx_v, unary[V,2], trans[V−1,2,2], gap[V])`."""
    n = rot0.shape[0]
    valid, v = _valid_index(valid, n)
    bones = [T.idx[b] for b in FLIP_BONES]
    M = np.stack([R.mat_from_quat(rot0[:, bones]), R.mat_from_quat(rot1[:, bones])], axis=0)  # [2,N,nb,3,3]
    V = len(v)
    unary = np.zeros((V, 2))
    unary[:, 1] = p["flip_unary"]
    trans = np.zeros((max(V - 1, 0), 2, 2))
    gap = np.ones(V)
    if V > 1:
        gaps = np.diff(v).astype(np.float64)
        gap[1:] = gaps
        for s in (0, 1):
            for t in (0, 1):
                a = R.ang(M[s][v[:-1]], M[t][v[1:]])        # [V−1, nb]
                trans[:, s, t] = np.minimum(a, p["flip_trans_clip"]).mean(axis=1) / gaps
    _switch_model(unary, trans, p, p["flip_switch"], "flip_cost_model")
    return v, unary, trans, gap


def fix_flips(draft, T: sk.Target, params=None, valid=None, locked=None) -> tuple[np.ndarray, dict]:
    """몸 전체 앞뒤 뒤집힘 고치기(5.1절 ①). `draft` 는 `rot_c[N,26,4]` · `valid[N]` 를 가진 객체(또는 dict).

    돌려주는 값 `(rot_c, log)`. `log`: `flip_frames`(H1 로 뽑혀 바뀐 프레임) · `segments`(연속 상태 구간마다 `start` `end` `flipped` `margin`) ·
    `ambiguous`(여유 < 0.15 rad 인 구간 — `issues: lr_ambiguous` 심각도 2) · `cost`.
    `locked[N]`(bool, 개정 1 후속): 사람 · AI 가 손으로 정한 프레임. 그 프레임은 뒤집지 않는다(상태 1 의 자리 비용을 아주 크게 — 둘레는 거기에 이어지게 맞춰진다).
    """
    p = _params(params)
    get = (lambda k: draft[k]) if isinstance(draft, dict) else (lambda k: getattr(draft, k))
    rot0 = np.asarray(get("rot_c"), dtype=np.float64)
    n = rot0.shape[0]
    valid = np.asarray(get("valid"), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    rot1 = flip_hypothesis(T, rot0)
    v, unary, trans, gap = _flip_costs(T, rot0, rot1, valid, p)
    if len(v) == 0:
        return rot0.copy(), {"flip_frames": [], "segments": [], "ambiguous": [], "cost": 0.0, "n_valid": 0}
    lock_v = np.zeros(len(v), dtype=bool) if locked is None else np.asarray(locked, dtype=bool)[v]
    unary[lock_v, 1] += 1e6
    states_v = viterbi2(unary, trans)
    sw_model = p.get("flip_cost_model") == "switch"
    states_dp = states_v.copy()
    held = set()
    if sw_model and not p.get("flip_edge_apply", False):
        runs = _runs(states_v)
        for a, b, st in runs:
            if st == 1 and len(runs) > 1 and (a == 0 or b == len(states_v) - 1):
                # A single boundary is normally ambiguous. Accept an edge
                # correction only if both shoulders visibly exchange places
                # and the neighbouring hips agree with the mirrored path.
                points = draft.get("kp2d_e") if isinstance(draft, dict) else getattr(draft, "kp2d_e", None)
                edge = b + 1 if a == 0 else a
                if points is not None and len(v) >= 6 and 3 <= edge <= len(v) - 3:
                    block = v[edge - 3:edge + 3]
                    sh = np.asarray(points)[block, 5:7].copy()
                    flip = states_v[edge - 3:edge + 3].copy().astype(bool)
                    if a == 0:
                        flip[:3] = False
                    else:
                        flip[3:] = False
                    sh[flip] = sh[flip, ::-1]
                    before, after = np.median(sh[:3], axis=0), np.median(sh[3:], axis=0)
                    same = np.linalg.norm(before - after)
                    crossed = np.linalg.norm(before - after[::-1])
                    x, y = v[edge - 1:edge + 1]
                    if (np.all(np.diff(block) == 1) and same > np.linalg.norm(before[0] - before[1])
                            and crossed < 0.25 * same and abs(rot0[x, 0] @ rot0[y, 0]) < 0.5
                            and abs(rot0[x, 0] @ rot1[y, 0]) > 0.95):
                        continue
                states_v[a:b + 1] = 0                      # 경계가 하나뿐인 가장자리 구간은 고치지 않는다
                held.add(int(a))
    states = _expand(states_v, v, n)
    rot = np.where((states == 1)[:, None, None], rot1, rot0)
    rot = R.hemisphere(rot)
    # 여유 기록: 유효 프레임 기준 구간(빠진 프레임은 앞 구간에 붙는다)
    # 여유: 본문 모형은 '프레임당 비용 증가', switch 모형은 '그 구간을 반대로 했을 때 늘어나는 비용 전체'(벌점이 경계에 있으니 길이로 나누지 않는다)
    margins = _margins(unary, trans, states_dp, gap, per_frame=not sw_model)
    if sw_model and len(margins) == 1:
        margins[0]["margin"] = 9.99        # 구간이 하나뿐이면 연속성으로 가를 것이 없다(전체가 뒤집혔는지는 연속성으로 알 수 없다) — 모호 표시를 하지 않는다
    segs = []
    for m in margins:
        a_f, b_f = int(v[m["a"]]), int(v[m["b"]])
        # 구간 끝은 다음 구간의 시작 직전까지(빠진 프레임 포함)
        hold = bool(m["state"]) and int(m["a"]) in held
        segs.append({"start": a_f, "end": b_f, "flipped": bool(m["state"]) and not hold, "margin": float(m["margin"]), **({"held": "edge"} if hold else {})})
    for k in range(len(segs) - 1):
        segs[k]["end"] = segs[k + 1]["start"] - 1
    segs[0]["start"] = 0
    segs[-1]["end"] = n - 1
    amb = [s for s in segs if s.get("held") or s["margin"] < (p["margin_switch"] if sw_model else p["margin_ambiguous"])]
    log = {"flip_frames": [int(i) for i in np.flatnonzero(states == 1)], "segments": segs, "ambiguous": amb,
           "cost": path_cost(unary, trans, states_dp), "n_valid": int(len(v))}
    return rot, log


# ---------------------------------------------------------------------------
# ② 팔 · 다리 한 쌍 맞바뀜
# ---------------------------------------------------------------------------
def pelvis_mirror(rot_c) -> np.ndarray:
    """`Σ_b = R[Hips]·diag(−1,1,1)·R[Hips]ᵀ`(골반 정중면 거울, 3×3 반사) `[..., 3, 3]`."""
    Rh = R.mat_from_quat(np.asarray(rot_c)[..., 0, :])
    return Rh @ sk.MIRROR_LOCAL @ np.swapaxes(Rh, -1, -2)


def swap_pair(T: sk.Target, rot_c, kind: str) -> np.ndarray:
    """한 쌍(`"legs"` · `"arms"`)의 좌우를 바꾼 가설 `S1`. 움직이지 않는 자식 뼈(`*Toe_End` · `Sword`)는 새 부모를 따라간다."""
    names = LEG_SWAP_BONES if kind == "legs" else ARM_SWAP_BONES
    Rm = R.mat_from_quat(rot_c)
    Sg = pelvis_mirror(rot_c)
    out = Rm.copy()
    moved = set()
    for nm in names:
        l, r = T.idx["Left" + nm], T.idx["Right" + nm]
        out[..., l, :, :] = Sg @ Rm[..., r, :, :] @ sk.MIRROR_LOCAL
        out[..., r, :, :] = Sg @ Rm[..., l, :, :] @ sk.MIRROR_LOCAL
        moved.update((l, r))
    for c in range(T.n):
        if not T.driven[c] and int(T.parent[c]) in moved:
            out[..., c, :, :] = out[..., T.parent[c], :, :] @ T.rest_rel[c]
    return R.quat_from_mat(out)


def _swap_points(T, kind):
    """맞바뀜 비용에 쓰는 점: (관절, 끝) — 다리는 무릎 · 발목, 팔은 팔꿈치 · 손목의 머리 위치(왼 둘 + 오른 둘)."""
    if kind == "legs":
        return [T.idx["LeftLeg"], T.idx["LeftFoot"], T.idx["RightLeg"], T.idx["RightFoot"]], 0.85
    return [T.idx["LeftForeArm"], T.idx["LeftHand"], T.idx["RightForeArm"], T.idx["RightHand"]], 0.54


AUX_SWAP_POINTS = {"legs": (("heel_L", "bigtoe_L"), ("heel_R", "bigtoe_R")), "arms": (("wrist_L",), ("wrist_R",))}


def _swap_costs(T, rot0, rot1, valid, p, kind, aux=None):
    """`aux = (rel[N,K,3], names)`(개정 1): 엔진이 직접 낸 발 · 손목 점의 `Hips` 기준 위치(카메라 축)를 주면 전이 비용을 그 점으로 잰다 — 가설 `S1` 의 점은
    짝 점의 골반 정중면 거울이다. FK 로 만든 무릎 · 발목(회전 잡음 4° 에 7 cm 흔들림)보다 훨씬 또렷하다. 안 주면 본문대로 FK 점."""
    n = rot0.shape[0]
    valid, v = _valid_index(valid, n)
    pts, length = _swap_points(T, kind)
    zero = np.zeros((n, 3))
    Rh = R.mat_from_quat(rot0[:, 0, :])                       # 이 프레임의 골반 틀(두 가설이 같은 틀을 쓴다)
    P = []
    if aux is not None:
        rel, names = aux
        names = list(names)
        li = [names.index(x) for x in AUX_SWAP_POINTS[kind][0]]
        ri = [names.index(x) for x in AUX_SWAP_POINTS[kind][1]]
        a = np.einsum("nji,npj->npi", Rh, np.asarray(rel, dtype=np.float64))            # 골반 축
        mir = a * np.array([-1.0, 1.0, 1.0])
        scale = 4.0 / (len(li) + len(ri))                                               # 점 수가 달라도 비용 눈금을 본문(네 점)과 맞춘다
        P = [np.concatenate([a[:, li], a[:, ri]], axis=1) * scale, np.concatenate([mir[:, ri], mir[:, li]], axis=1) * scale]
    for rot in (() if aux is not None else (rot0, rot1)):
        h = sk.fk_heads(T, rot, zero)[:, pts, :]              # [N,4,3] Hips 기준(카메라 축)
        if p["swap_frame"] == "hips":
            h = np.einsum("nji,npj->npi", Rh, h)              # 골반 축으로 적는다: Rhᵀ·h — 골반 회전 잡음이 S1 에만 실리지 않게
        P.append(h)
    V = len(v)
    unary = np.zeros((V, 2))
    unary[:, 1] = p["swap_unary"]
    trans = np.zeros((max(V - 1, 0), 2, 2))
    gap = np.ones(V)
    if V > 1:
        gaps = np.diff(v).astype(np.float64)
        gap[1:] = gaps
        for s in (0, 1):
            for t in (0, 1):
                d = np.linalg.norm(P[t][v[1:]] - P[s][v[:-1]], axis=-1).sum(axis=1)   # [V−1]
                trans[:, s, t] = d / length / gaps
    _switch_model(unary, trans, p, p["swap_switch"], "swap_cost_model")
    return v, unary, trans, gap


def _segment_gain(unary, trans, states) -> list[tuple[int, int, float]]:
    """상태 1 구간마다 (그 구간 + 양쪽 경계 전이)의 비용이 모두 상태 0 일 때보다 얼마나(비율) 줄었나."""
    out = []
    n = len(states)
    for a, b, s in _runs(states):
        if s != 1:
            continue
        lo, hi = max(a - 1, 0), min(b + 1, n - 1)
        seg1 = states[lo:hi + 1]
        seg0 = np.zeros_like(seg1)
        c1 = path_cost(unary[lo:hi + 1], trans[lo:hi], seg1)
        c0 = path_cost(unary[lo:hi + 1], trans[lo:hi], seg0)
        out.append((a, b, (c0 - c1) / c0 if c0 > 1e-12 else 0.0))
    return out


def fix_limb_swaps(rot_c, heads, T: sk.Target, valid=None, params=None, aux=None) -> tuple[np.ndarray, dict]:
    """팔 · 다리 한 쌍 맞바뀜 고치기(5.1절 ②). 다리 쌍을 먼저, 팔 쌍을 나중에 따로 본다.

    `heads` 는 `rot_c` 의 FK 머리 위치(지금 판의 값 — 로그의 기록용 · 시험용). 돌려주는 값 `(rot_c, log)`.
    `log["legs"]` · `log["arms"]`: `segments`(적용한 구간 `[{start, end, gain}]`) · `rejected`(기준 미달로 버린 구간) · `path_gain`(전체 경로 비용 감소 비율).
    """
    p = _params(params)
    rot = np.asarray(rot_c, dtype=np.float64).copy()
    n = rot.shape[0]
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, dtype=bool)
    log = {}
    for kind in ("legs", "arms"):
        rot1 = swap_pair(T, rot, kind)
        v, unary, trans, gap = _swap_costs(T, rot, rot1, valid, p, kind, aux=aux)
        entry = {"segments": [], "rejected": [], "path_gain": 0.0, "applied_frames": []}
        log[kind] = entry
        if len(v) < 3:
            continue
        states_v = viterbi2(unary, trans)
        cost_all0 = path_cost(unary, trans, np.zeros(len(v), dtype=np.int64))
        cost_best = path_cost(unary, trans, states_v)
        entry["path_gain"] = float((cost_all0 - cost_best) / cost_all0) if cost_all0 > 1e-12 else 0.0
        keep = np.zeros(len(v), dtype=np.int64)
        if p.get("swap_cost_model") == "switch" and states_v.mean() > p["swap_max_frac"]:
            entry["rejected"].append({"start": int(v[0]), "end": int(v[-1]), "gain": entry["path_gain"], "path_gain": entry["path_gain"], "why": "majority"})
            states_v = np.zeros_like(states_v)
        for a, b, gain in _segment_gain(unary, trans, states_v):
            fa, fb = int(v[a]), int(v[b])
            length = fb - fa + 1
            gain_used = gain if p["swap_gain_scope"] == "segment" else entry["path_gain"]
            row = {"start": fa, "end": fb, "gain": float(gain), "path_gain": entry["path_gain"]}
            if p.get("swap_cost_model") == "switch" or (length >= p["swap_min_len"] and gain_used >= p["swap_min_gain"]):
                keep[a:b + 1] = 1
                entry["segments"].append(row)
            else:
                entry["rejected"].append(row)
        # 구간 안쪽의 빠진 프레임도 함께 바뀐다(구간 끝은 유효 프레임)
        sel = np.zeros(n, bool)
        for s_ in entry["segments"]:
            sel[s_["start"]:s_["end"] + 1] = True
        rot = np.where(sel[:, None, None], rot1, rot)
        entry["applied_frames"] = [int(i) for i in np.flatnonzero(sel)]
        rot = R.hemisphere(rot)
    return rot, log


# ---------------------------------------------------------------------------
# 보조 점(`kp3d_c`) 에도 같은 고침을 적용
# ---------------------------------------------------------------------------
def aux_pair_index(names) -> np.ndarray:
    """`aux_names` 에서 `_L` ↔ `_R` 짝 번호(가운데 점은 자기 자신)."""
    names = list(names)
    out = []
    for i, nm in enumerate(names):
        if nm.endswith("_L"):
            out.append(names.index(nm[:-2] + "_R"))
        elif nm.endswith("_R"):
            out.append(names.index(nm[:-2] + "_L"))
        else:
            out.append(i)
    return np.array(out, dtype=np.int64)


def fix_aux_points(kp3d_c, root_c, rot_fixed_flip, aux_names, flip_frames, leg_frames=(), arm_frames=()) -> np.ndarray:
    """`fix_flips` · `fix_limb_swaps` 가 바꾼 프레임에 보조 점을 똑같이 옮긴다(깊이 거울 → 다리 · 팔 맞바뀜 차례).

    `rot_fixed_flip` = ①을 적용한 뒤의 `rot_c`(Σ_b 를 만드는 데 쓴다).
    """
    out = np.array(kp3d_c, dtype=np.float64, copy=True)
    root = np.asarray(root_c, dtype=np.float64)
    pair = aux_pair_index(aux_names)
    Sd = sk.SIGMA_DEPTH
    for f in flip_frames:
        out[f] = root[f] + (out[f][pair] - root[f]) @ Sd.T
    if len(leg_frames) or len(arm_frames):
        Sg = pelvis_mirror(rot_fixed_flip)
        names = list(aux_names)
        legs = [i for i, nm in enumerate(names) if nm.split("_")[0] in ("heel", "bigtoe", "smalltoe") and nm.endswith(("_L", "_R"))]
        arms = [i for i, nm in enumerate(names) if nm.split("_")[0] in ("wrist", "index", "pinky", "middle") and nm.endswith(("_L", "_R"))]
        for frames, idxs in ((leg_frames, legs), (arm_frames, arms)):
            for f in frames:
                old = out[f].copy()
                for j in idxs:
                    out[f][j] = root[f] + Sg[f] @ (old[pair[j]] - root[f])
    return out


# ---------------------------------------------------------------------------
# 개정 1 후속: M4(AI 다듬기)의 `flip_lr` · `swap_limbs` 가 부르는 함수 — 프레임 구간에 가설을 손으로 건다
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 개정 1 후속: 팔다리 이름 바뀜 — 찾기 · 다시 겨누기
# ---------------------------------------------------------------------------
COCO_LR_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
#: 쌍마다 — 가운데 · 끝 관절의 이름, COCO 17 번호(왼, 오른), 다시 겨눌 뼈 둘(위 · 아래), 끝 뼈들, 끝 관절을 따라 이름이 바뀌는 보조 점
LIMB = {
    "legs": {"mid": "knee", "end": "ankle", "coco": {"knee": (13, 14), "ankle": (15, 16)}, "chain": ("UpLeg", "Leg"), "tips": ("Foot", "ToeBase"),
             "aux": ("heel", "bigtoe", "smalltoe")},
    "arms": {"mid": "elbow", "end": "wrist", "coco": {"elbow": (7, 8), "wrist": (9, 10)}, "chain": ("Arm", "ForeArm"), "tips": ("Hand",),
             "aux": ("wrist", "index_mcp", "pinky_mcp", "middle_tip")},
}


def _draft_arrays(draft):
    get = (lambda k, dflt=None: draft.get(k, dflt)) if isinstance(draft, dict) else (lambda k, dflt=None: getattr(draft, k, dflt))
    rot = np.asarray(get("rot_c"), dtype=np.float64)
    kp3 = get("kp3d_c")
    kp2 = get("kp2d_e")
    root = get("root_c")
    return (rot, None if root is None else np.asarray(root, dtype=np.float64), None if kp3 is None else np.array(kp3, dtype=np.float64, copy=True),
            list(get("aux_names") or []), None if kp2 is None else np.array(kp2, dtype=np.float64, copy=True), rot.shape[0])


def _range_mask(n: int, start: int, end: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    a, b = max(0, int(start)), min(n - 1, int(end))
    if a <= b:
        m[a:b + 1] = True
    return m


def _joint_set(pair: str, joints) -> tuple[bool, bool]:
    if pair not in LIMB:
        raise ValueError(f"pair 는 {LIMB_PAIRS} 중 하나: {pair}")
    spec = LIMB[pair]
    if joints is None:
        return True, True
    js = {joints} if isinstance(joints, str) else set(joints)
    bad = js - {spec["mid"], spec["end"]}
    if bad or not js:
        raise ValueError(f"joints 는 {(spec['mid'], spec['end'])} 의 부분이어야 한다: {joints}")
    return spec["mid"] in js, spec["end"] in js


def relabel_limb(T: sk.Target, rot_c, kp3d_c, aux_names, kp2d, frames, pair: str = "legs", joints=None):
    """`frames`(bool `[N]`)에서 그 쌍의 관절 이름을 좌우 맞바꾸고 팔다리를 다시 겨눈다: `(rot_c, kp3d_c, kp2d)`(새 배열, 없는 입력은 `None`).

    다시 겨누기(왼쪽 기준, 오른쪽도 같다 — 뿌리 관절(엉덩이 · 어깨)은 그대로):
      윗뼈 = 뿌리 관절 → (가운데 이름이 바뀌었으면) 다른 쪽 가운데 관절이 있던 자리, 아랫뼈 = 새 가운데 관절 → (끝 이름이 바뀌었으면) 다른 쪽 끝 관절이 있던 자리.
      끝 이름이 바뀌었으면 끝 뼈(발 · 발가락, 손)는 다른 쪽의 것을 받는다. 두 쪽의 기준 자세 축이 같은 뼈(다리)는 회전을 통째로, 거울인 뼈(팔)는 뼈 축 방향만
      받는다(비틀림은 제 것). 뼈 길이는 표준 골격 그대로라 관절 자리가 원래 자리와 조금 어긋날 수 있다."""
    sw_mid, sw_end = _joint_set(pair, joints)
    spec = LIMB[pair]
    rot = np.array(rot_c, dtype=np.float64, copy=True)
    k3 = None if kp3d_c is None else np.array(kp3d_c, dtype=np.float64, copy=True)
    k2 = None if kp2d is None else np.array(kp2d, dtype=np.float64, copy=True)
    f = np.flatnonzero(np.asarray(frames, dtype=bool))
    if len(f) == 0:
        return rot, k3, k2
    Rm = R.mat_from_quat(rot[f])
    heads = sk.fk_heads(T, rot[f], np.zeros((len(f), 3)))
    ids = [[T.idx[nm + b] for b in spec["chain"] + spec["tips"]] for nm in ("Left", "Right")]
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    swing = lambda R_old, y: R.shortest_arc(R_old[..., :, 1], y) @ R_old
    same = lambda a, b: bool(np.allclose(T.rest_R[a], T.rest_R[b], atol=1e-6))
    new = {}
    for k in (0, 1):
        own, oth = ids[k], ids[1 - k]
        up, lo, tips = own[0], own[1], own[2:]
        root_j = heads[:, up]
        mid_t = heads[:, oth[1]] if sw_mid else heads[:, lo]
        end_t = heads[:, oth[2]] if sw_end else heads[:, tips[0]]
        y1 = unit(mid_t - root_j)
        new[up] = swing(Rm[:, oth[0]] if (sw_mid and same(up, oth[0])) else Rm[:, up], y1)
        mid_new = root_j + float(T.length[up]) * y1
        y2 = unit(end_t - mid_new)
        new[lo] = swing(Rm[:, oth[1]] if (sw_end and same(lo, oth[1])) else Rm[:, lo], y2)
        if sw_end:
            for b_own, b_oth in zip(tips, oth[2:]):
                new[b_own] = Rm[:, b_oth] if same(b_own, b_oth) else swing(Rm[:, b_own], Rm[:, b_oth][..., :, 1])
    for b, M_ in new.items():
        q = R.quat_from_mat(M_)
        rot[f, b] = np.where(np.sum(q * rot[f, b], axis=-1, keepdims=True) < 0, -q, q)
    if k2 is not None:
        for name, on in ((spec["mid"], sw_mid), (spec["end"], sw_end)):
            if on:
                a_, b_ = spec["coco"][name]
                k2[f[:, None], [a_, b_]] = k2[f[:, None], [b_, a_]]
    if k3 is not None and sw_end:
        names = list(aux_names or [])
        for stem in spec["aux"]:
            if stem + "_L" in names and stem + "_R" in names:
                ia, ib = names.index(stem + "_L"), names.index(stem + "_R")
                k3[f[:, None], [ia, ib]] = k3[f[:, None], [ib, ia]]
    return rot, k3, k2


def _exchange_track(x, frames, thr_min: float, gamma: float):
    """한 관절 쌍(왼 · 오른)의 자취 `x[M,2,2]`(몸통 길이 단위, 유효 프레임만)에서 '이름이 서로 바뀐 걸음'을 찾는다: `(걸음 목록, 이름을 따라간 자취 y, 문턱)`.

    걸음 i−1 → i 마다 속도로 예측한 자리(`y_{i−1} + (y_{i−1} − y_{i−2})`)에 '그대로' 맞춘 거리 `c0` 와 '서로 바꿔' 맞춘 거리 `c1`(두 점의 합)을 견준다.
    `c0 − c1 > 문턱` 이면 그 걸음에서 이름이 바뀐 것이고, 그 뒤로는 바뀐 이름으로 자취를 따라간다. 자리만이 아니라 **속도로 예측한 자리**와 견주므로 달리기처럼
    두 발이 진짜로 스쳐 지나가는 걸음(예측이 제 발을 따라간다)은 걸리지 않는다. 문턱 = `max(thr_min, gamma × 평소 예측 오차의 중앙값)`.
    어느 쪽으로 맞춰도 크게 어긋난 걸음(한쪽 점의 튐)은 이름 바뀜이 아니며, 그다음 걸음의 예측에 속도를 쓰지 않는다."""
    M = len(x)
    nrm = lambda d: float(np.linalg.norm(d, axis=-1).sum())
    cons = np.diff(frames) == 1
    res = [nrm(x[i] - (2 * x[i - 1] - x[i - 2])) for i in range(2, M) if cons[i - 1] and cons[i - 2]]
    thr = max(float(thr_min), float(gamma) * (float(np.median(res)) if res else 0.0))
    y = x.copy()
    state, big, events = 0, True, []
    for i in range(1, M):
        a = x[i] if state == 0 else x[i][::-1]
        if not cons[i - 1]:
            y[i], big = a, True
            continue
        v = (y[i - 1] - y[i - 2]) if (i >= 2 and cons[i - 2] and not big) else 0.0
        pred = y[i - 1] + v
        c0, c1 = nrm(a - pred), nrm(a[::-1] - pred)
        if c0 - c1 > thr:
            state ^= 1
            a = a[::-1]
            events.append({"step": i - 1, "gain": c0 - c1})
        y[i] = a
        big = min(c0, c1) > thr
    return events, y, thr


def detect_limb_label_swaps(kp2d, valid, fps: float, params=None, pair: str = "legs", locked=None) -> dict:
    """팔다리 좌우 이름 바뀜을 엔진 2D(`kp2d[N,17,2]`, 채점용 2D 가 아니다)로 찾는다. 돌려주는 값
    `{"fix": {관절: bool[N]}, "segments": […], "issues": […], "events": […], "thr": {관절: 문턱}}`.

    진짜 엔진의 맞바뀜은 두 발이 엇갈린 뒤 관절 점의 이름이 서로 바뀌는 꼴이다(엉덩이는 그대로, 무릎과 발목이 따로 바뀌기도 한다). 바뀌는 순간은 두 점이 겹쳐
    티가 나지 않고 되돌아오는 순간에 두 점이 서로의 자리로 건너뛴다. 그래서 **연속성으로는 '여기서 바뀌었다'는 알아도 '어느 쪽이 틀렸나'는 못 정한다.**
      ① 관절(가운데 · 끝)마다 이름이 바뀐 걸음을 찾는다(`_exchange_track`).
      ② `label_max_s`(0.2초) 안에 갔다가 돌아온 짧은 토막만 고칠 프레임(`fix`)으로 낸다 — 발이 0.2초 안에 건너뛰었다 돌아올 수는 없다.
      ③ 짝이 없는 걸음은 고치지 않고 `issues` 에 `lr_ambiguous` 로 올린다. `candidates` = 후보 구간 둘: 앞쪽(두 점이 마지막으로 겹친 프레임부터 그 걸음까지)과
         뒤쪽(그 걸음부터 다음 겹침 · 다음 걸음 · 클립 끝까지). AI 다듬기가 그림을 보고 틀린 쪽에 `swap_limbs {range, pair, joints}` 를 건다.
    `locked[N]`: 손으로 정한 프레임. 잠긴 프레임에 닿은 걸음은 고치지도 올리지도 않는다."""
    p = _params(params)
    spec = LIMB[pair]
    kp = np.asarray(kp2d, dtype=np.float64)
    n = len(kp)
    val, _ = _valid_index(valid, n)
    lock = np.zeros(n, dtype=bool) if locked is None else np.asarray(locked, dtype=bool)
    out = {"fix": {spec["mid"]: np.zeros(n, dtype=bool), spec["end"]: np.zeros(n, dtype=bool)}, "segments": [], "issues": [], "events": [], "thr": {}}
    ok = val & (np.abs(kp[:, 5:17]).sum(axis=(1, 2)) > 0)
    v = np.flatnonzero(ok)
    if len(v) < 4:
        return out
    ref = kp[v]
    torso = max(float(np.median(np.linalg.norm(0.5 * (ref[:, 5] + ref[:, 6]) - 0.5 * (ref[:, 11] + ref[:, 12]), axis=-1))), 2.0)
    kmax = max(1, int(round(p["label_max_s"] * fps)))
    loose = {}                                                                # 짝 없는 걸음: 걸음의 앞 프레임 → {관절: (앞 후보 시작, 뒤 후보 끝, 이득)}
    for joint in (spec["mid"], spec["end"]):
        x = ref[:, list(spec["coco"][joint])] / torso                         # [M,2,2]
        events, y, thr = _exchange_track(x, v, p["label_gain_min"], p["label_gamma"])
        out["thr"][joint] = float(thr)
        near = np.linalg.norm(y[:, 0] - y[:, 1], axis=-1) < p["label_overlap"]
        steps = [e["step"] for e in events]
        i = 0
        while i < len(events):
            e = events[i]
            fa, fb = int(v[e["step"]]), int(v[e["step"] + 1])
            row = {"joint": joint, "frames": [fa, fb], "gain": float(e["gain"])}
            touched = bool(lock[fa] or lock[fb])
            if i + 1 < len(events) and int(v[events[i + 1]["step"]]) - fa <= kmax:
                e2 = events[i + 1]
                a_, b_ = fb, int(v[e2["step"]])
                if not (touched or lock[a_:b_ + 1].any() or lock[int(v[e2["step"] + 1])]):
                    out["fix"][joint][a_:b_ + 1] = True
                    out["segments"].append({"joint": joint, "start": a_, "end": b_, "gain": float(e["gain"] + e2["gain"])})
                    row["action"] = "fixed"
                else:
                    row["action"] = "locked"
                out["events"].append(row)
                out["events"].append({"joint": joint, "frames": [b_, int(v[e2["step"] + 1])], "gain": float(e2["gain"]), "action": row["action"]})
                i += 2
                continue
            if touched:
                row["action"] = "locked"
            else:
                g = e["step"]                                                  # 앞쪽: 두 점이 마지막으로 겹친 프레임(또는 앞 걸음 바로 뒤 · 클립 처음)부터
                lo_lim = steps[i - 1] + 1 if i > 0 else 0
                while g > lo_lim and not near[g]:
                    g -= 1
                h = e["step"] + 1                                              # 뒤쪽: 다음 겹침 · 다음 걸음 · 클립 끝까지
                hi_lim = steps[i + 1] if i + 1 < len(events) else len(v) - 1
                while h < hi_lim and not near[h]:
                    h += 1
                loose.setdefault(fa, {"after": fb})[joint] = (int(v[g]), int(v[h]), float(e["gain"]))
                row["action"] = "flagged"
            out["events"].append(row)
            i += 1
    kor = {"knee": "무릎", "ankle": "발목", "elbow": "팔꿈치", "wrist": "손목"}
    limb = {"legs": "다리", "arms": "팔"}[pair]
    for fa in sorted(loose):
        rec = loose[fa]
        fb = rec.pop("after")
        js = [j for j in (spec["mid"], spec["end"]) if j in rec]
        a0, b1 = min(rec[j][0] for j in js), max(rec[j][1] for j in js)
        cands = [[a0, fa], [fb, b1]]
        out["issues"].append({
            "code": "lr_ambiguous", "range": [fa, fb], "severity": 2, "kind": "limb_labels", "pair": pair, "joints": js, "candidates": cands,
            "detail": (f"{fa} → {fb}번에서 {limb} 좌우 이름({' · '.join(kor[j] for j in js)})이 바뀐다 — 앞쪽 {a0} ~ {fa} 이 틀렸는지 "
                       f"뒤쪽 {fb} ~ {b1} 이 틀렸는지 연속성으로는 못 정한다(그림을 보고 틀린 쪽에 swap_limbs 를 건다)")})
    return out


LIMB_PAIRS = ("legs", "arms")


def flip_range(T: sk.Target, draft, start: int, end: int) -> dict:
    """[M4 `flip_lr {range}` 가 부른다] 프레임 구간 `[start, end]`(양 끝 포함)에 5.1′ 의 **앞뒤 뒤집힘(깊이 거울) 가설**을 건다.

    풀이 (가)단계가 스스로 고르는 것과 같은 가설이다(`flip_hypothesis` + `fix_aux_points` + 엔진 2D 의 좌우 이름 맞바꿈). 자동 단계가 못 정해 `lr_ambiguous` 로
    올린 구간이나 잘못 고른 구간을 사람 · AI 가 그림을 보고 정할 때 쓴다.

    받는 값
      - `draft`: 초안 배열을 가진 딕셔너리 또는 `solve.DraftIn`(같은 이름의 속성). 읽는 칸: `rot_c[N,B,4]`(카메라 좌표 뼈 회전 `[w,x,y,z]`) · `root_c[N,3]` ·
        `kp3d_c[N,K,3]`(보조 점) · `aux_names`(보조 점 이름 K개) · `kp2d_e[N,17,2]`(엔진 자기 2D, 없으면 `None`).
      - `start`, `end`: 프레임 번호(0부터, 양 끝 포함). 클립 밖은 잘라 낸다.
    내는 값 `dict`(입력은 건드리지 않는다 — 모두 새 배열)
      - `rot_c`: 그 구간의 모든 뼈 회전을 깊이 거울로 바꾼 것(좌우 뼈 이름도 서로 바뀐다).
      - `kp3d_c`: 그 구간의 보조 점을 같은 거울로 옮기고 좌우 이름을 바꾼 것.
      - `kp2d_e`: 그 구간의 좌우 짝(어깨 · 팔꿈치 · 손목 · 엉덩이 · 무릎 · 발목 · 눈 · 귀) 이름을 바꾼 것(입력이 `None` 이면 `None`).
      - `frames`: 바뀐 프레임 번호 목록. `root_c` · `valid` · `q_mask` 는 바뀌지 않는다.
    그 뒤 풀이: **(가)부터 다시 돈다.** 회전 입력이 바뀌므로 `reconstrain`((마) ~ (아)만)으로는 안 된다. 바꾼 배열을 초안에 넣어
      `solve_clip(dataclasses.replace(d, rot_c=…, kp3d_c=…, kp2d_e=…), …, overrides={"lr_locked": [[start, end], …]})` 로 부른다.
      `lr_locked` 는 (가)의 자동 판단이 그 구간을 다시 뒤집거나 맞바꾸지 못하게 잠근다(구간 밖은 잠긴 구간에 이어지도록 자동으로 맞춰진다).
    """
    rot0, root, kp3, names, kp2, n = _draft_arrays(draft)
    m = _range_mask(n, start, end)
    fr = np.flatnonzero(m)
    rot = R.hemisphere(np.where(m[:, None, None], flip_hypothesis(T, rot0), rot0))
    k3 = fix_aux_points(kp3, root, rot, names, [int(f) for f in fr]) if kp3 is not None else None
    k2 = None
    if kp2 is not None:
        k2 = kp2.copy()
        for a_, b_ in COCO_LR_PAIRS:
            k2[fr[:, None], [a_, b_]] = k2[fr[:, None], [b_, a_]]
    return {"rot_c": rot, "kp3d_c": k3, "kp2d_e": k2, "frames": [int(f) for f in fr]}


def swap_limb_labels(T: sk.Target, draft, start: int, end: int, pair: str = "legs", joints=None) -> dict:
    """[M4 `swap_limbs {range, pair}` 가 부른다] 프레임 구간 `[start, end]`(양 끝 포함)에 **'이름 맞바꿈' 가설**을 건다.

    가설(개정 1 후속 — 본문 5.1절 ②의 '골반 거울'이 아니다): 엔진이 그 쌍의 가운데 · 끝 관절 이름을 좌우 바꿔 찍었다고 보고, 이름을 맞바꾼 뒤 팔다리를 다시 겨눈다.
      - `pair = "legs"`: 무릎 · 발목(과 발 점)의 좌우를 맞바꾼다. 엉덩이는 그대로다. 왼 윗다리는 '오른 무릎이 있던 자리'를, 왼 아랫다리는 '오른 발목이 있던 자리'를
        향하게 다시 겨누고(오른다리도 같게), 발 · 발가락은 다른 다리의 회전을 그대로 받는다.
      - `pair = "arms"`: 팔꿈치 · 손목(과 손 점)의 좌우를 맞바꾼다. 어깨는 그대로다. 위팔 · 아래팔을 같은 식으로 다시 겨누고 손은 다른 손의 방향(뼈 축)을 받는다.
        손바닥이 향하는 쪽(손의 비틀림)은 물려받지 못한다(좌우 손의 기준 축이 거울이라) — 칼 · 두 손 쥠 단계가 다시 잡는다.
    받는 값: `draft` 는 `flip_range` 와 같다. `pair` 는 `"legs"` 또는 `"arms"`(다른 값은 `ValueError`).
      `joints`(없어도 된다): 그 쌍에서 이름이 바뀐 관절만 고른다 — 다리 `("knee", "ankle")`, 팔 `("elbow", "wrist")` 의 부분. 안 주면 둘 다.
      풀이가 올린 `lr_ambiguous` 에 `joints` 칸이 있으면 그 값을 그대로 넘긴다.
    내는 값 `dict`(입력은 건드리지 않는다)
      - `rot_c`: 그 구간에서 그 쌍의 뼈(다리: `*UpLeg` `*Leg` `*Foot` `*ToeBase`, 팔: `*Arm` `*ForeArm` `*Hand`)만 바뀐다. 뼈 길이는 표준 골격 그대로라
        다시 겨눈 관절 자리가 원래 자리와 몇 cm 어긋날 수 있다.
      - `kp3d_c`: 그 구간의 보조 점 좌우 맞바꿈(다리: `heel_*` `bigtoe_*` `smalltoe_*`, 팔: `wrist_*` `index_mcp_*` `pinky_mcp_*` `middle_tip_*`). 자리는 그대로, 이름만.
      - `kp2d_e`: 그 구간의 COCO 17 좌우 맞바꿈(다리: 무릎 13 · 14, 발목 15 · 16 / 팔: 팔꿈치 7 · 8, 손목 9 · 10). 입력이 `None` 이면 `None`.
      - `frames`: 바뀐 프레임 번호 목록.
    그 뒤 풀이: `flip_range` 와 같다 — **(가)부터 다시**, `overrides={"lr_locked": [[start, end], …]}` 와 함께.
    어느 구간에 걸지: 풀이가 `issues` 에 올린 `lr_ambiguous`(다리 이름 바뀜)의 `candidates`(후보 구간 둘)와 `pair` 를 본다. 둘 가운데 그림과 어긋난 쪽에 건다.
    """
    rot0, root, kp3, names, kp2, n = _draft_arrays(draft)
    m = _range_mask(n, start, end)
    rot, k3, k2 = relabel_limb(T, rot0, kp3, names, kp2, m, pair, joints)
    return {"rot_c": rot, "kp3d_c": k3, "kp2d_e": k2, "frames": [int(f) for f in np.flatnonzero(m)]}

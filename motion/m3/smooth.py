# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""회전 평활 (T15). 엔진 기술 설계 5.2절.

- 대상: `Hips` 는 **0번 카메라 좌표로 옮긴 세계 회전**(`R_0i · Rw_C[Hips]` — 카메라 흔들림을 뺀 뒤에 평활한다), 나머지 뼈는 **로컬 회전**.
  `Hips` 위치는 여기서 건드리지 않는다(5.6절이 푼다).
- 방법: 쿼터니언 One-Euro 필터를 앞 · 뒤 두 방향으로 돌려 구면 평균한다(위상 지연 0). `core/filters.py` 의 `one_euro_quat` · `bidir`.
- 값(5.2절 표, 출발값 — **설정으로 열려 있다**): `Hips` · 척추 · 목 · 머리 · 다리 · 발 `fc_min 3.0 · beta 1.0`, 팔 · 아래팔 `4.0 · 1.5`, 손 `5.0 · 2.0`.
  어깨(`*Shoulder`)는 표에 없어 몸통 묶음에 넣었다. `gain[i] = clip(w[i], 0.3, 1)` 은 부르는 쪽이 준다.
- `params["enabled"] = False` 면 입력을 그대로 돌려준다.
"""
from __future__ import annotations

import numpy as np

from ..core import filters as F
from ..core import rot as R

#: 묶음 → 뼈 이름(5.2절 표). 어깨는 몸통 묶음.
GROUP_BONES = {
    "torso": ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "RightShoulder",
              "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"),
    "arm": ("LeftArm", "LeftForeArm", "RightArm", "RightForeArm"),
    "hand": ("LeftHand", "RightHand"),
}

DEFAULTS = {
    "enabled": True,
    "torso": {"fc_min": 3.0, "beta": 1.0},
    "arm": {"fc_min": 4.0, "beta": 1.5},
    "hand": {"fc_min": 5.0, "beta": 2.0},
    "fc_d": 1.0,           # 각속도 추정의 차단 주파수(Hz)
    "gain_floor": 0.3,     # gain = clip(w, floor, 1)
    # 개정 1: "adaptive" = 창을 스스로 고르는 국소 2차 맞춤(`smooth_adaptive`, 풀이 묶기가 부른다) · "one_euro" = 본문 5.2절
    "method": "adaptive", "windows_s": (0.08, 0.12, 0.20, 0.32, 0.48), "gamma": 3.5, "sigma_floor_deg": 0.05, "spike_c": 0.0, "keep_raw": False, "min_weight": 3.5,
    # 개정 3: 엇갈린 튐 걷어 내기(`flip_c` · `flip_iso`) · 한 방향으로 이어지는 빠른 휘두름은 깎지 않기(`swing_lo` · `swing_hi`) — `ADAPTIVE_DEFAULTS` 의 설명
    "flip_c": 8.0, "flip_half": 3, "flip_rho": 0.5, "flip_max_run": 3, "swing_c_lo": 2.5, "swing_c_hi": 5.0, "swing_e_lo": 3.0, "swing_e_hi": 5.0,
}


def default_params() -> dict:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}


def merge_params(params=None) -> dict:
    """`params` 를 출발값 위에 덮는다(묶음은 `fc_min` · `beta` 만 골라 덮을 수 있다)."""
    p = default_params()
    for k, v in (params or {}).items():
        if k in ("torso", "arm", "hand") and isinstance(v, dict):
            p[k].update(v)
        elif k in p:
            p[k] = v
    return p


def frame_gain(w, floor=0.3) -> np.ndarray:
    """프레임 가중 `w[i]` → One-Euro 계수에 곱할 `gain = clip(w, floor, 1)`."""
    return np.clip(np.asarray(w, dtype=np.float64), floor, 1.0)


def _one(x, fps, fc_min, beta, gain, fc_d):
    return F.bidir(F.one_euro_quat, x, fps, fc_min, beta, quat=True, gain=gain, fc_d=fc_d)


def smooth_rotations(q_local, hips_w0, gain, fps, params=None, bone_names=None):
    """로컬 회전 `q_local[N,26,4]` 와 0번 카메라 좌표의 `Hips` 세계 회전 `hips_w0[N,4]` 를 평활한다. 돌려주는 값 `(q, hips)`.

    `q_local` 의 `Hips` 칸은 쓰지 않고 그대로 돌려준다(`Hips` 는 `hips_w0` 로 다룬다). 묶음에 안 든 뼈(`HeadTop_End` · `*Toe_End` · `Sword`)는 그대로.
    `gain[N]` 은 프레임 가중(`None` 이면 모두 1). 프레임이 3개 미만이면 입력을 그대로 돌려준다.
    """
    p = merge_params(params)
    q = np.asarray(q_local, dtype=np.float64)
    h = np.asarray(hips_w0, dtype=np.float64)
    n = q.shape[0]
    if not p["enabled"] or n < 3:
        return q.copy(), h.copy()
    if bone_names is None:
        from ..core import skeleton as sk
        bone_names = sk.load_target().bones
    idx = {nm: i for i, nm in enumerate(bone_names)}
    g = None if gain is None else np.asarray(gain, dtype=np.float64)
    out = q.copy()
    for grp in ("torso", "arm", "hand"):
        cols = [idx[nm] for nm in GROUP_BONES[grp] if nm != "Hips"]
        if cols:
            out[:, cols] = _one(R.hemisphere(q[:, cols]), fps, p[grp]["fc_min"], p[grp]["beta"], g, p["fc_d"])
    hips = _one(R.hemisphere(h[:, None, :]), fps, p["torso"]["fc_min"], p["torso"]["beta"], g, p["fc_d"])[:, 0]
    return out, hips


# ---------------------------------------------------------------------------
# 진단: 평활 전후의 각가속도(solve-log 에 적는다)
# ---------------------------------------------------------------------------
def angular_accel_mean(q, fps, cols=None) -> float:
    """회전 열 `q[N,...,4]` 의 각가속도 크기 평균(rad/s²) — 각속도 `ω_i = log(q_{i−1}⁻¹ ⊗ q_i)·fps` 의 차분. 프레임이 3개 미만이면 0."""
    q = np.asarray(q, dtype=np.float64)
    if cols is not None:
        q = q[:, cols]
    if q.shape[0] < 3:
        return 0.0
    w = R.quat_log(R.quat_mul(R.quat_inv(q[:-1]), q[1:])) * fps
    a = np.diff(w, axis=0) * fps
    return float(np.linalg.norm(a, axis=-1).mean())


def smoothing_stats(q_before, q_after, hips_before, hips_after, fps, driven=None) -> dict:
    """평활 전후의 각가속도 평균(뼈는 `driven` 열만, `Hips` 는 따로)."""
    cols = None if driven is None else np.flatnonzero(driven)
    return {
        "accel_before_rad_s2": angular_accel_mean(q_before, fps, cols),
        "accel_after_rad_s2": angular_accel_mean(q_after, fps, cols),
        "hips_accel_before_rad_s2": angular_accel_mean(np.asarray(hips_before)[:, None, :], fps),
        "hips_accel_after_rad_s2": angular_accel_mean(np.asarray(hips_after)[:, None, :], fps),
    }


# ---------------------------------------------------------------------------
# 개정 1 (2026-12-10): 창을 스스로 고르는 국소 2차 맞춤 — 뼈의 방향과 비틀림을 갈라서
# ---------------------------------------------------------------------------
ADAPTIVE_DEFAULTS = {
    "windows_s": (0.08, 0.12, 0.20, 0.32, 0.48),   # 창 반폭 후보(초, 반폭 2프레임 이상 = 다섯 점 2차 맞춤부터)
    "keep_raw": False,                              # 참이면 '그대로 두기'(창 0)를 가장 작은 후보로 붙인다. 꼬리가 두꺼운 실제 잡음에서는 튄 프레임이 그대로 남아 끈다
    "gamma": 3.5,                                   # 창 판정의 배수: 두 창의 추정 차이가 `γ·σ·√(분산 차)` 를 넘으면 큰 창을 버린다(작을수록 덜 평활). 출발값
    "sigma_floor_deg": 0.05,                        # 잡음 어림의 하한(°)
    "min_weight": 3.5,                              # 창 안 프레임 가중의 합이 이보다 작으면 그 창은 그 프레임에서 쓰지 않는다(2차식의 세 값을 정할 점이 모자람)
    # 한 프레임 튐(개정 1): 세 가지 이웃 예측(양쪽 · 앞쪽만 · 뒤쪽만) 모두에서 `spike_c·σ` 넘게 벗어나면 양쪽 예측으로 바꾼다. **개정 3 에서 껐다(0)** — 잡음이 작은 클립에서
    # 짧은 휘두름의 시작 · 끝 프레임이 세 예측을 모두 벗어나 튐으로 잡혔다(합성 자: 4 ~ 6프레임 휘두름의 가장 빠른 걸음이 0.68 ~ 0.87 배). 튐은 `despike_flips` 가 맡는다
    "spike_c": 0.0,
    # 개정 3 — 엇갈린 튐(`despike_flips`): 이웃 ±`flip_half` 프레임의 접공간 중앙값에서 `max(flip_c·√3·σ, flip_rho × 둘레의 빠르기)` 넘게 떨어진 프레임 묶음
    # (`flip_max_run` 프레임까지)을 양옆 사이의 보간으로 바꾼다(`flip_c` 0 = 끔). 흐린 프레임에서 엔진이 한 ~ 세 프레임 딴 자세였다가 돌아오는 꼴이다
    "flip_c": 8.0, "flip_half": 3, "flip_rho": 0.5, "flip_max_run": 3,
    # 개정 3 — 휘두름 지키기(`swing_restore`): '한 방향으로 간 걸음'이 `swing_c_lo·σ` ~ `swing_c_hi·σ` 에서 열리고(한 방향인가), 그 프레임을 지나는 빠르기가 원본보다
    # `swing_e_lo·σ` ~ `swing_e_hi·σ` 넘게 준 프레임과 그 앞뒤에서(깎였는가) 움직이는 방향 성분만 되돌린다. `swing_c_hi ≤ 0` = 끔
    "swing_c_lo": 2.5, "swing_c_hi": 5.0, "swing_e_lo": 3.0, "swing_e_hi": 5.0,
}


def step_vectors(q) -> np.ndarray:
    """프레임 사이 걸음(회전 벡터, rad) `w[N−1,3]`: `w[i] = log(q_i⁻¹ · q_{i+1})`."""
    q = np.asarray(q, dtype=np.float64)
    return R.quat_log(R.quat_mul(R.quat_inv(q[:-1]), q[1:]))


def coherent_steps(q) -> np.ndarray:
    """프레임마다 **한 방향으로 간 걸음**(rad) `[N]`(개정 3 — 휘두름과 떨림을 가르는 자).

    프레임 `i` 로 들어오는 걸음 `a = w[i−1]` 과 나가는 걸음 `b = w[i]` 가 같은 쪽이면 `min(‖a‖, ‖b‖)·cos(a, b)`, 엇갈리면(cos ≤ 0) 0. 양 끝 프레임은 0.
    진짜 휘두름은 이웃 걸음이 같은 쪽으로 이어져 이 값이 걸음 크기만 하고, 한두 프레임짜리 뒤집힘(갔다가 돌아옴)과 프레임마다 독립인 잡음은 0 에 가깝다.
    """
    w = step_vectors(q)
    n = len(w) + 1
    out = np.zeros(n)
    if n < 3:
        return out
    a, b = w[:-1], w[1:]
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-18)
    out[1:-1] = np.where(cos > 0.0, np.minimum(na, nb) * cos, 0.0)
    return out


def coherent_speed_deg_s(q, fps: float) -> np.ndarray:
    """`coherent_steps` 를 각속도(°/s)로. `q[N,4]` → `[N]`, `q[N,B,4]` → `[N,B]`."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 2:
        return np.degrees(coherent_steps(q)) * float(fps)
    return np.stack([np.degrees(coherent_steps(q[:, b])) * float(fps) for b in range(q.shape[1])], axis=1)


def despike_flips(q, sigma: float, c: float = 8.0, half: int = 3, rho: float = 0.5, max_run: int = 3, passes: int = 2):
    """한 ~ 세 프레임짜리 **엇갈린 튐**(잠깐 딴 자세였다가 돌아오는 뒤집힘)을 걷어 낸다(개정 3). `q[N,4]`, `sigma` = 성분당 잡음 σ(rad). 돌려주는 값 `(q′, 바꾼 프레임 bool[N])`.

    찾기 — 접공간의 **중앙값**(Hampel 꼴): 프레임 `i` 의 접공간에서 본 이웃 `log(q_i⁻¹·q_{i+d})`(`|d| ≤ half`, 가운데 = 0)의 성분별 중앙값 `m_i` 가
    `max(c·√3·σ, rho × 둘레의 빠르기)` 보다 크고(둘레의 빠르기 = 그 창의 걸음 크기 중앙값), **뾰족하면**(바로 옆 두 프레임으로 본 굽음이 ±`half` 프레임으로 본
    굽음의 두 배를 넘는다) 그 프레임은 이웃들이 있는 곳에서 혼자 튄 것이다. 매끈하게 되돌아가는 꼭짓점(빠른 흔들기의 끝)은 중앙값에서 멀어도 두 굽음이 같아 걸리지 않는다.
      - 한 방향으로 이어지는 움직임(휘두름)은 창의 중앙값이 가운데 표본 자신이라 `m_i = 0` — 아무리 빨라도 걸리지 않는다(이동 평균 · 맞춤과 다른 점).
      - 창의 절반 미만(`half` = 3 이면 세 프레임까지)인 뒤집힘은 중앙값이 제자리 쪽에 남아 걸린다.
      - 둘째 문턱(`rho`)은 빠른 휘두름 안에서 튐 옆의 멀쩡한 프레임이 걸리지 않게 한다(옆 프레임의 중앙값이 한 걸음쯤 밀린다).
    바꾸기: 걸린 프레임 묶음(`max_run` 프레임까지 — 더 길면 튐이 아니라 움직임으로 본다)을 양옆의 멀쩡한 프레임 사이의 구면 보간으로. 클립 끝에 붙은 묶음은 그대로 둔다."""
    q = R.hemisphere(np.array(q, dtype=np.float64, copy=True))
    n = len(q)
    done = np.zeros(n, dtype=bool)
    h = int(half)
    if n < 2 * h + 3 or c <= 0.0:
        return q, done
    off = np.arange(-h, h + 1)
    idx = np.clip(np.arange(n)[:, None] + off[None, :], 0, n - 1)
    floor = float(c) * np.sqrt(3.0) * float(sigma)
    for _ in range(int(passes)):
        V = R.quat_log(R.quat_mul(R.quat_inv(q)[:, None, :], q[idx]))            # [N,D,3]
        dev = np.linalg.norm(np.median(V, axis=1), axis=-1)                      # 가운데(0)에서 중앙값까지
        mag = np.linalg.norm(step_vectors(q), axis=-1)                           # [N−1]
        sidx = np.clip(np.arange(n)[:, None] + np.arange(-h, h)[None, :], 0, n - 2)
        typ = np.median(mag[sidx], axis=1)                                       # 둘레의 빠르기(창의 걸음 크기 중앙값)
        far = dev > np.maximum(floor, float(rho) * typ)
        c1 = np.linalg.norm(V[:, h - 1] + V[:, h + 1], axis=-1)                  # 바로 옆 두 프레임으로 본 굽음(2차 차분)
        cf = np.linalg.norm(V[:, 0] + V[:, 2 * h], axis=-1) / float(h * h)       # ±h 프레임으로 본 굽음(같은 단위)
        flag = far & (c1 > 2.0 * cf)
        gap = far & ~flag
        gap[1:-1] &= flag[:-2] & flag[2:]                                        # 세 프레임짜리 튐의 가운데(양옆이 걸렸다)
        gap[0] = gap[-1] = False
        flag = flag | gap
        changed = False
        i = 0
        while i < n:
            if not flag[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            if i > 0 and j < n - 1 and (j - i + 1) <= int(max_run):
                if j == i and i >= 2 and i + 2 < n and not flag[i - 2] and not flag[i + 2]:
                    # 한 프레임: 양옆 두 프레임씩(−2 · −1 · +1 · +2)을 지나는 3차식의 가운데 값 — 휘두름이 시작 · 끝나는 굽은 자리에서 직선 보간보다 덜 깎는다
                    L = R.quat_log(R.quat_mul(R.quat_inv(q[i - 1])[None, :], q[[i - 2, i + 1, i + 2]]))
                    q[i] = R.quat_mul(q[i - 1], R.quat_exp((-1.0 / 6.0) * L[0] + (2.0 / 3.0) * L[1] - (1.0 / 6.0) * L[2]))
                else:
                    span = float(j - i + 2)
                    for k in range(i, j + 1):
                        q[k] = R.slerp(q[i - 1], q[j + 1], (k - i + 1) / span)
                done[i:j + 1] = True
                changed = True
            i = j + 1
        q = R.hemisphere(q)
        if not changed:
            break
    return q, done


def smoothstep_(x):
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def swing_restore(q_smooth, q_raw, sigma: float, c_lo: float = 2.5, c_hi: float = 5.0, e_lo: float = 3.0, e_hi: float = 5.0):
    """**한 방향으로 이어지는 빠른 휘두름에서 평활이 깎은 몫을 되돌린다**(개정 3). `q_smooth[N,4]` 평활 결과, `q_raw[N,4]` (튐을 걷어 낸) 원본, `sigma` 성분당 잡음 σ(rad).
    돌려주는 값 `(q′, λ[N])`.

    평활(국소 2차 맞춤)은 짧은 휘두름의 봉우리를 깎는다: 휘두름이 시작 · 끝나는 프레임의 값을 움직이는 쪽으로 앞뒤로 밀어, 가운데의 걸음이 작아진다
    (4프레임 120° 휘두름: 양쪽이 ±5° 밀려 가장 빠른 걸음이 0.83 배). 프레임 `i` 에서 두 문을 본다:
      ① **한 방향인가** — `coherent_steps`(들어오는 걸음과 나가는 걸음이 같은 쪽일 때 작은 쪽 × cos)가 `c_lo·σ` 에서 열리기 시작해 `c_hi·σ` 에서 다 열리고,
         이웃 프레임 하나도 그래야 한다(같은 쪽 걸음 셋이 이어짐). 한두 프레임짜리 뒤집힘과 프레임마다 독립인 잡음은 이웃 걸음이 엇갈려 닫힌다.
      ② **깎였는가** — 그 프레임을 지나는 빠르기(앞 프레임에서 뒤 프레임까지 간 회전의 절반)가 원본보다 `e_lo·σ` ~ `e_hi·σ` 넘게 줄었다. 앞뒤 프레임 사이의 회전은
         가운데 표본의 잡음을 타지 않고(잡음 0.71σ), 맞춤이 원본을 따라가는 프레임(느린 움직임 · 긴 휘두름)은 줄지 않으므로 닫힌다.
    두 문을 지난 프레임과 그 앞뒤 한 프레임(밀린 값이 있는 자리)에서, 평활 결과에서 원본까지의 차이 가운데 **움직이는 방향 성분만** 되돌린다. 그 방향에 수직인 성분은
    휘두름과 상관없는 잡음이라 평활한 값을 그대로 둔다(원본을 통째로 두는 것보다 남는 떨림이 작다)."""
    qs = np.asarray(q_smooth, dtype=np.float64)
    qb = np.asarray(q_raw, dtype=np.float64)
    n = len(qs)
    if c_hi <= 0.0 or n < 3:
        return qs, np.zeros(n)
    sg = max(float(sigma), 1e-9)
    w = step_vectors(qb)
    g1 = smoothstep_((coherent_steps(qb) - c_lo * sg) / max((c_hi - c_lo) * sg, 1e-12))
    nb = np.zeros(n)                                                 # 이웃 프레임도 한 방향이어야 한다(걸음 셋이 이어짐) — 걸음 둘이 우연히 같은 쪽인 잡음은 닫힌다
    nb[1:] = np.maximum(nb[1:], g1[:-1])
    nb[:-1] = np.maximum(nb[:-1], g1[1:])
    gate = g1 * nb
    net_raw = np.zeros(n)
    net_s = np.zeros(n)
    net_raw[1:-1] = 0.5 * np.linalg.norm(R.quat_log(R.quat_mul(R.quat_inv(qb[:-2]), qb[2:])), axis=-1)
    net_s[1:-1] = 0.5 * np.linalg.norm(R.quat_log(R.quat_mul(R.quat_inv(qs[:-2]), qs[2:])), axis=-1)
    lam = gate * smoothstep_(((net_raw - net_s) - e_lo * sg) / max((e_hi - e_lo) * sg, 1e-12))
    wide = lam.copy()
    wide[1:] = np.maximum(wide[1:], lam[:-1])
    wide[:-1] = np.maximum(wide[:-1], lam[1:])
    d = np.zeros((n, 3))
    d[1:-1] = w[:-1] + w[1:]
    d[0], d[-1] = w[0], w[-1]
    nd = np.linalg.norm(d, axis=-1, keepdims=True)
    d = np.where(nd > 1e-12, d / np.maximum(nd, 1e-12), 0.0)
    e = R.quat_log(R.quat_mul(R.quat_inv(qs), qb))                   # 평활 결과의 자리에서 본 원본(작은 회전 벡터)
    ax = np.sum(e * d, axis=-1)
    return R.hemisphere(R.quat_mul(qs, R.quat_exp((wide * ax)[:, None] * d))), wide


def _fit_weights(gain, h: int, hmax: int, skip_center: bool = False, side: int = 0, order: int = 2) -> np.ndarray:
    """프레임마다 가운데 값의 국소 다항식 맞춤 계수 `c[N, 2·hmax+1]`(추정 = Σ_δ c[i,δ]·값[i+δ]). 창 = `abs(δ) ≤ h`, 가중 = 프레임 가중, 클립 밖은 0.
    `skip_center` 면 가운데 표본을 빼고 맞춘다(이웃만으로 한 예측 — 튐 판정용). `side` = −1 · +1 이면 앞쪽 · 뒤쪽 이웃만 쓴다. `order` = 1(직선) · 2(2차).
    쓸 점이 하나도 없는 프레임의 계수는 0 이다."""
    n = len(gain)
    off = np.arange(-hmax, hmax + 1)
    idx = np.arange(n)[:, None] + off[None, :]
    inside = (idx >= 0) & (idx < n) & (np.abs(off)[None, :] <= h)
    if skip_center or side:
        inside = inside & (off[None, :] != 0)
    if side:
        inside = inside & ((off[None, :] * side) > 0)
    W = np.where(inside, gain[np.clip(idx, 0, n - 1)], 0.0)                      # [N, D]
    t = off / float(max(h, 1))
    X = np.stack([t ** k for k in range(order + 1)], axis=1)                     # [D, order+1]
    m = order + 1
    A = np.einsum("nd,da,db->nab", W, X, X)
    tr = np.trace(A, axis1=1, axis2=2)
    A = A + (1e-6 * tr)[:, None, None] * np.diag([0.0] + [1.0] * order)         # 점이 모자랄 때(가장자리)만 기울기 · 곡률을 0 쪽으로
    Ainv = np.linalg.inv(A + 1e-15 * np.eye(m))
    c = np.einsum("na,nd,da->nd", Ainv[:, 0, :], W, X)                           # e0ᵀ A⁻¹ Xᵀ W
    return np.where((W.sum(axis=1) > 0)[:, None], c, 0.0)


def _noise_sigma4(V, mid: int) -> float:
    """가운데 프레임의 접공간에서 본 이웃 `V[N,D,C]`(가운데 = 0)의 **4차 차분**에서 프레임 독립 잡음 σ(성분당): MAD ÷ √70.

    2차 차분(÷ √6)은 빠른 동작의 곡률이 섞여 잡음을 크게 본다(25 fps 에서 2 Hz · 1 rad 휘두르기의 2차 차분 14° 대 잡음 3° 의 7°). 4차 차분은 동작 쪽이
    (2πf/fps)⁴ 로 줄어(3.6°) 잡음(√70·σ = 25°)이 주가 된다. 시간에 걸쳐 천천히 흐르는 오차는 여기에 안 잡힌다 — 평활로 못 줄이는 몫이라 그게 맞다."""
    d4 = V[:, mid - 2] - 4.0 * V[:, mid - 1] - 4.0 * V[:, mid + 1] + V[:, mid + 2]
    x = d4[2:-2]
    x = x[np.isfinite(x).all(axis=-1)].reshape(-1)
    if len(x) < 6:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))) / np.sqrt(70.0))


def _ici(est, var_fac, sigma, gamma, usable=None):
    """프레임마다 창을 고른다. `est[K,N,C]` 창별 추정(작은 창부터), `var_fac[K,N]` = 추정의 분산 ÷ σ², `sigma` 잡음 σ, `usable[K,N]` = 그 프레임에서 쓸 수 있는 창
    (맞출 점이 모자란 창은 뺀다 — 없으면 가장 큰 창). 돌려주는 값 `(섞은 추정[N,C], 고른 창 번호[N])`.

    창 k 를 받아들이는 조건: 그보다 작은 (쓸 수 있는) 모든 창 j 에 대해 `‖est_k − est_j‖ ≤ γ·σ·√(var_j − var_k)`. 처음 어긋나는 창에서 멈춘다.
    문턱이 `√(var_j − var_k)` 인 까닭: 같은 모형을 겹친 창에 맞춘 두 추정의 차이는 분산이 '분산의 차'다(큰 창의 추정과 그 차이는 상관이 없다).
    신뢰구간을 겹쳐 보는 흔한 식 `√var_k + √var_j` 는 이웃한 창끼리는 3배 느슨하고 '그대로'(var = 1)와 견줄 때는 빡빡해, 잡음이 큰 프레임일수록 원본이
    남았다(3성분 노름으로 22%).
    고른 번호는 이웃 프레임과 한 칸 넘게 벌어지지 않게 낮추고(창이 갑자기 바뀌는 자리의 턱), 이웃 프레임이 고른 창으로 낸 **같은 프레임의** 추정을
    `[¼, ½, ¼]` 로 섞는다(시간으로 한 번 더 뭉개지 않는다)."""
    K, n, _ = est.shape
    use = np.ones((K, n), dtype=bool) if usable is None else np.array(usable, dtype=bool)
    use[-1] |= ~use.any(axis=0)
    first = np.argmax(use, axis=0)
    pick = first.copy()
    alive = np.ones(n, dtype=bool)
    for k in range(1, K):
        tested = use[k] & (k > first)
        ok = alive & tested
        for j in range(k):
            near = np.linalg.norm(est[k] - est[j], axis=-1) <= gamma * sigma * np.sqrt(np.maximum(var_fac[j] - var_fac[k], 0.02 * var_fac[j]))
            ok &= near | ~use[j]
        pick[ok] = k
        alive &= ok | ~tested
    i = np.arange(n)
    pick = np.minimum(np.minimum.accumulate(pick - i) + i, np.minimum.accumulate((pick + i)[::-1])[::-1] - i)
    pick = np.maximum(pick, first)
    prev = np.maximum(pick[np.maximum(i - 1, 0)], first)
    nxt = np.maximum(pick[np.minimum(i + 1, n - 1)], first)
    out = 0.25 * est[prev, i] + 0.5 * est[pick, i] + 0.25 * est[nxt, i]
    return out, pick


def _sphere_log(y, z):
    """단위 벡터 `y` 의 접평면에서 본 `z` 의 로그 사상(크기 = 사이 각, 방향 = `y` 에 수직)."""
    c = np.clip(np.sum(y * z, axis=-1, keepdims=True), -1.0, 1.0)
    perp = z - c * y
    nrm = np.linalg.norm(perp, axis=-1, keepdims=True)
    ang_ = np.arctan2(nrm, c)
    return np.where(nrm > 1e-12, perp / np.maximum(nrm, 1e-12) * ang_, 0.0)


def _sphere_exp(y, v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    d = np.where(th > 1e-12, v / np.maximum(th, 1e-12), 0.0)
    return y * np.cos(th) + d * np.sin(th)


def smooth_adaptive(rot, gain, fps, params=None, driven=None):
    """뼈 세계 회전 `rot[N,B,4]`(0번 카메라 좌표)을 뼈마다 따로 평활한다(개정 1). 돌려주는 값 `(rot_s, info)`.

    왜 세계 회전인가: 로컬 회전을 뼈마다 따로 평활하면 부모의 비틀림 잡음과 자식의 보상 회전이 서로 어긋난다(위치 → 회전 엔진에서 팔이 그렇다).
    왜 방향과 비틀림을 가르나: 뼈 축 방향은 화면에서 보이는 값이라 잡음이 작고, 축 둘레 비틀림은 한 장 추정이 못 정해 잡음이 크다. 한 σ 로 재면 큰 쪽이
    창을 키워 빠른 베기의 방향이 깎인다.
      ⓪ 한 프레임 튐: 이웃으로 한 세 예측(양쪽 ±3 의 2차 · 앞 4프레임 직선 · 뒤 4프레임 직선) **모두**에서 `spike_c·σ` 넘게 벗어난 표본만 양쪽 예측으로
         바꾼다 — 급정지 · 급출발 같은 진짜 모서리는 한쪽 예측이 맞으므로 건드리지 않는다,
      ① 뼈 축 방향(단위 벡터)을 구면의 접평면에서 국소 2차 맞춤, ② 회전 전체를 접공간(`log(q_i⁻¹ q_j)`)에서 국소 2차 맞춤,
      ③ ②의 결과를 최단 호로 돌려 축을 ①에 맞춘다(비틀림은 ②에서, 방향은 ①에서).
    창은 후보(`windows_s`) 가운데 **겹침 규칙**(`_ici`)으로 프레임마다 고른다: 잡음 σ(4차 차분의 MAD, 뼈마다 · 방향과 전체 따로)에 비해 추정이 서로
    어긋나지 않는 가장 큰 창. 느린 구간은 큰 창(잡음이 많이 준다), 빠른 구간은 작은 창(동작을 깎지 않는다)이 된다 — 차단 주파수를 손으로 정하지 않는다.
    """
    p = dict(ADAPTIVE_DEFAULTS)
    for k_, v_ in (params or {}).items():
        if k_ in p:
            p[k_] = v_
    q = R.hemisphere(np.asarray(rot, dtype=np.float64))
    n, B = q.shape[0], q.shape[1]
    if n < 7:
        return q.copy(), {"method": "adaptive", "skipped": "too_short"}
    g = np.ones(n) if gain is None else np.clip(np.asarray(gain, dtype=np.float64), 1e-3, 1.0)
    hs = sorted({max(2, int(round(s * fps))) for s in p["windows_s"]})
    hs = [h for h in hs if 2 * h + 1 <= n] or [2]
    hmax = max(hs[-1], 3)
    C = np.stack([_fit_weights(g, h, hmax) for h in hs])                         # [K,N,D]
    hs_all = np.asarray(hs)
    if p["keep_raw"]:
        C = np.concatenate([np.zeros_like(C[:1]), C], axis=0)                    # 0번 후보 = 그대로 두기(가운데 표본만)
        C[0, :, hmax] = 1.0
        hs_all = np.asarray([0] + hs)
    off = np.arange(-hmax, hmax + 1)
    idx = np.clip(np.arange(n)[:, None] + off[None, :], 0, n - 1)                # [N,D]
    inv_g = 1.0 / g[idx]                                                         # 프레임 가중 = 잡음 분산의 역수로 본다(가중 0.3 인 프레임은 분산 3.3배)
    var_fac = np.sum(C * C * inv_g[None], axis=-1)                               # [K,N] 추정의 분산 ÷ σ²
    cs = np.concatenate([[0.0], np.cumsum(g)])
    ii = np.arange(n)
    wsum = np.stack([(cs[np.minimum(ii + h, n - 1) + 1] - cs[np.maximum(ii - h, 0)]) if h > 0 else g for h in hs_all])
    usable = wsum >= p["min_weight"]                                             # 2차식(세 값)을 맞추기에 점이 모자란 창은 그 프레임에서 뺀다
    # 튐 판정에 쓰는 세 예측: 양쪽 이웃 ±3 의 2차 · 앞쪽 4프레임의 직선 · 뒤쪽 4프레임의 직선(가운데는 빼고)
    Cp = [_fit_weights(g, 3, hmax, skip_center=True), _fit_weights(g, min(4, hmax), hmax, side=-1, order=1), _fit_weights(g, min(4, hmax), hmax, side=1, order=1)]
    vp = [np.sum(c_ * c_ * inv_g, axis=-1) + (1.0 / g - 1.0) for c_ in Cp]       # [N] 씩(가운데 표본 자신의 분산이 1/g 인 몫을 더한다)
    has = [np.abs(c_).sum(axis=-1) > 0 for c_ in Cp]
    cols = np.arange(B) if driven is None else np.flatnonzero(np.asarray(driven, dtype=bool))
    out = q.copy()
    floor = np.radians(p["sigma_floor_deg"])
    pick_full = np.zeros((n, B), dtype=np.int64)
    pick_dir = np.zeros((n, B), dtype=np.int64)
    sig_full = np.zeros(B)
    sig_dir = np.zeros(B)
    clipped = flips = kept = 0
    mid = hmax
    for b in cols:
        qb = q[:, b]
        V = R.quat_log(R.quat_mul(R.quat_inv(qb)[:, None, :], qb[idx]))          # [N,D,3] 가운데 프레임의 접공간에서 본 이웃
        s_f = max(_noise_sigma4(V, mid), floor)
        if p["flip_c"] > 0:                                                      # 개정 3: 엇갈린 튐(한두 프레임 뒤집힘)을 먼저 걷어 낸다
            qb, fl = despike_flips(qb, s_f, p["flip_c"], p["flip_half"], p["flip_rho"], p["flip_max_run"])
            if fl.any():
                flips += int(fl.sum())
                V = R.quat_log(R.quat_mul(R.quat_inv(qb)[:, None, :], qb[idx]))
                s_f = max(_noise_sigma4(V, mid), floor)
        if p["spike_c"] > 0:                                                     # ⓪ 한 프레임 튐
            e = [np.einsum("nd,ndc->nc", c_, V) for c_ in Cp]                    # 예측 − 가운데(= 0)
            # 예측 오차의 자: 잡음이 만드는 몫(σ·√(1 + 예측 분산))과, 그 예측이 이 뼈의 동작에서 평소 벗어나는 크기(노름의 중앙값 ÷ 1.538) 가운데 큰 쪽.
            # 뒤의 것이 없으면 잡음 없는 매끈한 동작에서 곡률만으로 '튐'이 된다(1.5 Hz · 50° 흔들기 100프레임 중 60).
            z = []
            for e_, v_, h_ in zip(e, vp, has):
                en = np.linalg.norm(e_, axis=-1)
                typ = float(np.median(en[h_])) / 1.538 if h_.any() else 0.0
                z.append(np.where(h_, en / (np.sqrt(3.0) * np.maximum(s_f * np.sqrt(1.0 + v_), typ)), 0.0))
            over = np.minimum(np.minimum(z[0], z[1]), z[2]) > p["spike_c"]       # 셋 다 벗어나야 튐이다(급정지 · 급출발은 한쪽 예측이 맞는다)
            if over.any():
                qb = R.hemisphere(R.quat_mul(qb, R.quat_exp(np.where(over[:, None], e[0], 0.0))))
                V = R.quat_log(R.quat_mul(R.quat_inv(qb)[:, None, :], qb[idx]))
                clipped += int(over.sum())
        # ② 회전 전체
        est = np.einsum("knd,ndc->knc", C, V)
        yf, kf = _ici(est, var_fac, s_f, p["gamma"], usable)
        q_full = R.quat_mul(qb, R.quat_exp(yf))
        # ① 뼈 축 방향
        y = R.mat_from_quat(qb)[:, :, 1]
        U = _sphere_log(y[:, None, :], y[idx])                                   # [N,D,3]
        s_d = max(_noise_sigma4(U, mid) * np.sqrt(1.5), floor)                   # 접평면 2성분을 공간 3성분으로 재서 √(3/2) 를 곱한다
        est_d = np.einsum("knd,ndc->knc", C, U)
        ud, kd = _ici(est_d, var_fac, s_d, p["gamma"], usable)
        d_new = _sphere_exp(y, ud)
        d_new = d_new / np.maximum(np.linalg.norm(d_new, axis=-1, keepdims=True), 1e-12)
        # ③ 축을 ①에 맞춘다
        Rf = R.mat_from_quat(q_full)
        qs = R.hemisphere(R.quat_from_mat(R.shortest_arc(Rf[:, :, 1], d_new) @ Rf))
        if p["swing_c_hi"] > 0:                                                  # 개정 3: 한 방향으로 이어지는 빠른 휘두름에서 깎인 몫을 되돌린다
            qs, lam = swing_restore(qs, qb, s_f, p["swing_c_lo"], p["swing_c_hi"], p["swing_e_lo"], p["swing_e_hi"])
            kept += int((lam > 0.5).sum())
        out[:, b] = qs
        pick_full[:, b], pick_dir[:, b], sig_full[b], sig_dir[b] = kf, kd, s_f, s_d
    out = R.hemisphere(out)
    hs_arr = hs_all
    info = {"method": "adaptive", "windows_frames": [int(h) for h in hs], "spike_replaced": clipped, "flip_replaced": flips, "swing_kept": kept,
            "window_mean_frames": {"direction": float(hs_arr[pick_dir[:, cols]].mean()), "full": float(hs_arr[pick_full[:, cols]].mean())},
            "sigma_deg": {"direction_median": float(np.degrees(np.median(sig_dir[cols]))), "full_median": float(np.degrees(np.median(sig_full[cols]))),
                          "direction_max": float(np.degrees(sig_dir[cols].max())), "full_max": float(np.degrees(sig_full[cols].max()))}}
    return out, info

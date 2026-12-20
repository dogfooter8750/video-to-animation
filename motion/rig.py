# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Local rig conventions and rest-pose validation. No weights are distributed."""
import numpy as np

from . import mhr_table

F_MHR_TO_CAMERA = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))

A_MHR_TO_BLENDER = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))

RIG_NAME_CONTAINS = {76: "lowarm", 40: "lowarm", 78: "wrist", 42: "wrist"}

RIG_POSITION_CHECKS = (("l_wrist", "x", ">", 0.4), ("r_wrist", "x", "<", -0.4))

EXCLUDE_JOINT_SUBSTRINGS = ("twist", "null", "proc")

KP70 = {
    "heel_L": 17, "bigtoe_L": 15, "smalltoe_L": 16, "heel_R": 20, "bigtoe_R": 18, "smalltoe_R": 19,
    "wrist_L": 62, "wrist_R": 41, "index_mcp_L": 49, "pinky_mcp_L": 61, "index_mcp_R": 28, "pinky_mcp_R": 40,
    "middle_tip_L": 50, "middle_tip_R": 29, "nose": 0, "ear_L": 3, "ear_R": 4,
}
#: COCO 17 차례(`m2/kp2d.py` `COCO17`)에 대응하는 70점 번호. 손목은 70점의 왼 62 · 오른 41.
COCO17_FROM_KP70 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14)

class BodyError(RuntimeError):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message

def quat_xyzw_to_mat(q) -> np.ndarray:
    """단위 쿼터니언 `[..., 4]`(`x, y, z, w` — MHR 순서)를 회전 행렬 `[..., 3, 3]` 로(roma `unitquat_to_rotmat` 와 같다)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def build_rig_record(rest_pos_m, rest_rot, source: dict) -> dict:
    """Combine the published MHR hierarchy with the private forward pass."""
    names, parents = mhr_table.load()
    rest_pos_m = np.asarray(rest_pos_m, dtype=np.float64)
    rest_rot = np.asarray(rest_rot, dtype=np.float64)
    parents_a = np.asarray(parents, dtype=np.int64)
    J = len(names)
    if rest_pos_m.shape[:1] != (J,) or rest_rot.shape[:1] != (J,):
        raise mhr_table.JointCountError(
            f"MHR table has {J} joints, model returned positions {rest_pos_m.shape} and rotations {rest_rot.shape}")
    if rest_pos_m.shape != (J, 3) or rest_rot.shape != (J, 3, 3):
        raise BodyError("rig_shape", f"rest_pos_m {rest_pos_m.shape} · rest_rot {rest_rot.shape}")
    checks = []

    def add(cid, ok, detail):
        checks.append({"id": cid, "ok": bool(ok), "detail": str(detail)})

    add("joint_count", J == mhr_table.JOINT_COUNT, f"{J} (기대 {mhr_table.JOINT_COUNT})")
    det = np.linalg.det(rest_rot)
    add("rest_rot_proper", bool(np.all(np.abs(det - 1.0) < 1e-3)), f"행렬식 범위 {det.min():.4f} ~ {det.max():.4f}")
    add("parents_shape", parents_a.shape == (J,), f"{parents_a.shape}")
    add("root_parent", int((parents_a < 0).sum()) == 1, f"뿌리(부모 < 0) {int((parents_a < 0).sum())} 개")
    add("names_count", len(names) == J, f"{len(names)} (위치 {J})")
    index = {n: i for i, n in enumerate(names)}
    for jid, sub in RIG_NAME_CONTAINS.items():
        if jid < len(names):
            add(f"name_{jid}_contains_{sub}", sub in names[jid].lower(), f"번호 {jid} = '{names[jid]}'")
    for nm, axis, op, thr in RIG_POSITION_CHECKS:
        if nm in index:
            v = float(rest_pos_m[index[nm], "xyz".index(axis)])
            add(f"{nm}.{axis}{op}{thr}", (v > thr) if op == ">" else (v < thr), f"{v:.4f} m")
        else:
            add(f"{nm}.{axis}{op}{thr}", False, f"이름 '{nm}' 이 없다")
    if "c_head" in index and "l_upleg" in index:
        dy = float(rest_pos_m[index["c_head"], 1] - rest_pos_m[index["l_upleg"], 1])
        add("c_head.y>l_upleg.y+0.5", dy > 0.5, f"{dy:.4f} m")
    else:
        add("c_head.y>l_upleg.y+0.5", False, "이름 c_head · l_upleg 중 없는 것이 있다")
    status = "ok" if all(c["ok"] for c in checks) else "check_failed"
    return {
        "schema": "mhr-rig/1", "status": status, "n_joints": int(J),
        "names": names, "parents": parents,
        "rest_pos_m": [[float(v) for v in row] for row in rest_pos_m],
        "rest_rot": [[[float(v) for v in row] for row in mat] for mat in rest_rot],
        "source": source, "checks": checks,
    }

def zero_rest(mhr, torch, device: str) -> tuple[np.ndarray, np.ndarray]:
    """MHR(TorchScript 모듈)을 **매개변수 0** 으로 순전파해 쉼 자세 `(rest_pos_m[127,3], rest_rot[127,3,3])`(MHR 좌표, 위치는 m)를 얻는다(6.1절 1번).

    체형 45 · 모델 204 · 표정 72 를 모두 0 으로. 순전파 인자 꼴은 `MHRHead.mhr_forward` 가 부르는 `self.mhr(shape, model_params, expr)` 와 같다(Z07).
    돌려주는 골격 상태 `[1,127,8]` = 위치 3(cm) · 쿼터니언 4(xyzw) · 크기 1 — 위치는 100 으로 나눠 m 로(`mhr_forward` 와 같다)."""
    shape = torch.zeros(1, 45, device=device)
    model_params = torch.zeros(1, 204, device=device)
    expr = torch.zeros(1, 72, device=device)
    with torch.no_grad():
        _verts, skel_state = mhr(shape, model_params, expr)
    if skel_state.ndim != 3 or skel_state.shape[0] != 1 or skel_state.shape[2] != 8:
        raise BodyError("rig_shape", f"MHR state {tuple(skel_state.shape)}")
    if skel_state.shape[1] != mhr_table.JOINT_COUNT:
        raise mhr_table.JointCountError(
            f"MHR returned {skel_state.shape[1]} joints, expected {mhr_table.JOINT_COUNT}")
    st = skel_state.detach().float().cpu().numpy()[0]
    return st[:, :3] / 100.0, quat_xyzw_to_mat(st[:, 3:7])

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The 52 face values of ARKit, and the CSV that the iPhone app Live Link Face records them in."""
from __future__ import annotations

import numpy as np

#: The order of `value[N,52]` in `m3/face.npz` and of the shape keys of the mannequin (assets/mannequin/mannequin_hands.blend)
SHAPES = tuple("""
eyeBlinkLeft eyeLookDownLeft eyeLookInLeft eyeLookOutLeft eyeLookUpLeft eyeSquintLeft eyeWideLeft
eyeBlinkRight eyeLookDownRight eyeLookInRight eyeLookOutRight eyeLookUpRight eyeSquintRight eyeWideRight
jawForward jawRight jawLeft jawOpen mouthClose mouthFunnel mouthPucker mouthRight mouthLeft
mouthSmileLeft mouthSmileRight mouthFrownLeft mouthFrownRight mouthDimpleLeft mouthDimpleRight
mouthStretchLeft mouthStretchRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper
mouthPressLeft mouthPressRight mouthLowerDownLeft mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight
browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight noseSneerLeft noseSneerRight tongueOut
""".split())
TURNS = [f"{part}{axis}" for part in ("Head", "LeftEye", "RightEye") for axis in ("Yaw", "Pitch", "Roll")]
EYE = .611                            # radians an eye has turned when its look is 1 (35 degrees)


def text(value, fps_num: int, fps_den: int) -> str:
    """`value[N,52]` as the CSV, one line a frame. The head stays 0: the bones of the FBX turn it."""
    value = np.asarray(value, dtype=np.float64)
    look = {name: value[:, i] for i, name in enumerate(SHAPES)}
    turns = np.zeros((len(value), len(TURNS)))
    for side, column, right, left in (("Left", 3, "Out", "In"), ("Right", 6, "In", "Out")):
        turns[:, column] = EYE * (look[f"eyeLook{right}{side}"] - look[f"eyeLook{left}{side}"])
        turns[:, column + 1] = EYE * (look[f"eyeLookDown{side}"] - look[f"eyeLookUp{side}"])
    rate = round(fps_num / fps_den)
    lines = [",".join(["Timecode", "BlendShapeCount", *(name[0].upper() + name[1:] for name in SHAPES), *TURNS])]
    for i, row in enumerate(np.concatenate([value, turns], axis=1)):
        s = i // rate
        clock = f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{i % rate:02d}.000"
        lines.append(",".join([clock, str(len(row)), *(f"{x:.10f}" for x in row)]))
    return "\n".join(lines) + "\n"

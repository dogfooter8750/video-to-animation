# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A user name or folder outside plain English must not stop a conversion. No GPU."""
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest

from motion.backends.compat import torchscript
from motion.io import read_image
from motion.m2 import kp2d

ROOT = Path(__file__).resolve().parent.parent

#: Calls that hand a path string to C++ code, which opens it with the Windows ANSI code page.
NATIVE_OPENS = (r"cv2\.imread\(", r"cv2\.imwrite\(", r"cv2\.VideoCapture\(", r"model_asset_path\s*=",
                r"torch\.jit\.load\(\s*str\(")


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "사용자 이름" / "テスト"
    path.mkdir(parents=True)
    return path


def test_no_native_call_takes_a_path_string():
    found = [f"{source.relative_to(ROOT).as_posix()}: {pattern}"
             for source in sorted((ROOT / "motion").rglob("*.py"))
             for pattern in NATIVE_OPENS
             if re.search(pattern, source.read_text(encoding="utf-8"))]
    assert not found


def test_pictures_are_read_from_any_folder(folder):
    picture = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    (folder / "a.png").write_bytes(cv2.imencode(".png", picture)[1].tobytes())

    assert np.array_equal(read_image(folder / "a.png"), picture)
    assert read_image(folder / "a.png", cv2.IMREAD_GRAYSCALE).shape == (6, 8)


def test_a_missing_or_broken_picture_reads_as_none(folder):
    (folder / "empty.png").write_bytes(b"")
    (folder / "text.png").write_bytes(b"not a picture")

    assert read_image(folder / "missing.png") is None
    assert read_image(folder / "empty.png") is None
    assert read_image(folder / "text.png") is None


def test_pose_models_are_given_as_bytes(folder, monkeypatch):
    given = []
    vision = SimpleNamespace(
        RunningMode=SimpleNamespace(IMAGE=1),
        PoseLandmarkerOptions=lambda **kw: kw, HandLandmarkerOptions=lambda **kw: kw,
        PoseLandmarker=SimpleNamespace(create_from_options=lambda options: options),
        HandLandmarker=SimpleNamespace(create_from_options=lambda options: options))

    def base_options(**kw):
        given.append(kw)
        return kw

    for name, module in {"mediapipe": ModuleType("mediapipe"), "mediapipe.tasks": ModuleType("mediapipe.tasks"),
                         "mediapipe.tasks.python": ModuleType("mediapipe.tasks.python")}.items():
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["mediapipe.tasks.python"].BaseOptions = base_options
    sys.modules["mediapipe.tasks.python"].vision = vision
    monkeypatch.setattr(kp2d, "state", lambda path, pin: "ready")
    (folder / kp2d.POSE_MODEL).write_bytes(b"pose")
    (folder / kp2d.HAND_MODEL).write_bytes(b"hand")

    kp2d.MediaPipeRunner(folder)

    assert given == [{"model_asset_buffer": b"pose"}, {"model_asset_buffer": b"hand"}]


def fake_torch(received, public):
    """A stand-in with the two private entry points `torchscript` imports."""
    def load(f, *args, **kwargs):
        received.append(f.read() if hasattr(f, "read") else f)

    jit = ModuleType("torch.jit")
    serialization, script = ModuleType("torch.jit._serialization"), ModuleType("torch.jit._script")
    serialization.load, script.script = load, lambda obj: obj
    if public:
        jit.load = load
    return SimpleNamespace(jit=jit), {"torch": ModuleType("torch"), "torch.jit": jit,
                                      "torch.jit._serialization": serialization, "torch.jit._script": script}


@pytest.mark.parametrize("public", [False, True])
def test_torchscript_opens_non_english_paths_itself(folder, tmp_path, monkeypatch, public):
    received = []
    torch, modules = fake_torch(received, public)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    before = getattr(torch.jit, "load", None)
    (folder / "m.pt").write_bytes(b"model")
    english = Path("models") / "m.pt"

    with torchscript(torch):
        torch.jit.load(str(folder / "m.pt"))
        torch.jit.load(folder / "m.pt", map_location="cpu")
        torch.jit.load(str(english))

    assert received == [b"model", b"model", str(english)]
    assert getattr(torch.jit, "load", None) is before

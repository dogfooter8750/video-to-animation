# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Local paths. The source checkout remains read-only at runtime."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"
PINS = json.loads(MANIFEST.read_text(encoding="utf-8"))
VERSION = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]
# The hash of the manifest names the folder of the models. A model that came later is pinned beside it, or everyone who has
# the others would download them again.
PINS["files"].update(json.loads((ROOT / "models" / "added.json").read_text(encoding="utf-8"))["files"])
ENVIRONMENTS = {"ui": "3.12", "track": "3.11", "body": "3.11"}
GIB = 1024 ** 3


class AlreadyRunning(OSError):
    """Another start holds the job queue. `address` is where it answers, when it said so."""

    def __init__(self, address=None):
        super().__init__("queue busy")
        self.address = address


def system() -> str:
    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


def patience() -> int:
    """How many times as long a step, and every program it waits for, may take on this system.
    An M1 has about a third of the graphics speed of the M3 Pro that this was tried on."""
    return 3 if system() == "macos" else 1


def recent(macos: str) -> bool:
    """Whether this version of macOS is one that the packages are made for."""
    major = macos.split(".")[0]
    return major.isdecimal() and int(major) >= 15


def korean() -> bool:
    """Whether the system shows its own text in Korean. Terminal messages follow it."""
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3ff == 0x12
    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        if os.environ.get(name):
            return os.environ[name].lower().startswith("ko")
    return False


def say(ko: str, en: str) -> str:
    return ko if korean() else en


def home() -> Path:
    custom = os.getenv("VTA_HOME")
    if custom:
        return Path(custom).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "video-to-animation"


def model_root() -> Path:
    return home() / "models" / VERSION


def rig_file() -> Path:
    return model_root() / "mhr_rig.json"


def face_file() -> Path:
    return model_root() / "mhr_face.json"


def work_root() -> Path:
    return Path(os.getenv("VTA_JOBS_DIR") or home() / "work" / "jobs")


FRAME_BYTES = 1536 * 1024  # temporary frames and outputs of one clip frame


def job_bytes(frames: int) -> int:
    return 15 * GIB + 60 * 1024 * 1024 + frames * FRAME_BYTES


# Several people are converted one after another and each finished person's working files are deleted, so the peak is
# one person's working set (`job_bytes`) plus what every finished person keeps: two FBX files, the contacts record, the
# solved motion for the stage, and a cropped clip of the person.
PERSON_FIXED_BYTES = 48 * 1024 * 1024
PERSON_FRAME_BYTES = 192 * 1024


def person_bytes(frames: int) -> int:
    """What each person beyond the first adds to the space a job needs."""
    return PERSON_FIXED_BYTES + frames * PERSON_FRAME_BYTES


def group_job_bytes(frames: int, people: int) -> int:
    return job_bytes(frames) + max(0, people - 1) * person_bytes(frames)


def env_python(group: str) -> Path:
    return home() / "env" / group / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def remaining(folder: Path) -> int:
    folder = folder.absolute()
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def replace_file(src: Path, dst: Path, attempts: int = 200) -> None:
    """Keep publication atomic when a Windows reader briefly holds the old file."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(min(0.005 * (1 + i), 0.05))


def child_env(*, install=False) -> dict[str, str]:
    # Do not forward arbitrary login credentials to media or compute processes.
    names = ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "ProgramFiles", "ProgramFiles(x86)",
             "LOCALAPPDATA", "APPDATA", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
             "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_PATH",
             "CUDA_VISIBLE_DEVICES", "DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY")
    env = {key: os.environ[key] for key in names if key in os.environ}
    env.update(VTA_HOME=str(home()), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", MOMENTUM_ENABLED="0", SAM2_BUILD_CUDA="0",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HOME=str(home() / "offline"), TORCH_HOME=str(model_root() / "torch"),
               CUDA_CACHE_PATH=str(home() / "cuda"), MPLCONFIGDIR=str(home() / "matplotlib"),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if system() == "macos":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"      # what Metal cannot do is done by the processor
    if install:
        env.update(UV_CACHE_DIR=str(home() / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(home() / "python"),
                   UV_NO_CONFIG="1", UV_NO_PROGRESS="1")
    return env

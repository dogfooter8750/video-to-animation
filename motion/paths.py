# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
"""Local paths. The source checkout remains read-only at runtime."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"
PINS = json.loads(MANIFEST.read_text(encoding="utf-8"))
VERSION = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]
ENVIRONMENTS = {"ui": "3.12", "track": "3.11", "body": "3.11"}
GIB = 1024 ** 3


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


def work_root() -> Path:
    return Path(os.getenv("VTA_JOBS_DIR") or home() / "work" / "jobs")


def job_bytes(frames: int) -> int:
    return 15 * GIB + (60 * 1024 + frames * 1536) * 1024


def env_python(group: str) -> Path:
    return home() / "env" / group / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def remaining(folder: Path) -> int:
    folder = folder.absolute()
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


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
               HF_HOME=str(home() / "offline"), TORCH_HOME=str(model_root() / "torch"))
    if install:
        env.update(UV_CACHE_DIR=str(home() / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(home() / "python"),
                   UV_NO_CONFIG="1", UV_NO_PROGRESS="1")
    return env

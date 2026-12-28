# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Executable overrides are local to this user. Never print searched paths."""
import json
import os
import re
import shutil
from pathlib import Path

from .paths import home, system


def configured_tools() -> dict:
    try:
        data = json.loads((home() / "config.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (ValueError, OSError):
        raise ValueError("config.json 파일의 형식과 읽기 권한을 확인해 주세요.") from None
    if not isinstance(data, dict) or not isinstance(data.get("tools"), dict):
        raise ValueError("config.json의 tools 설정을 확인해 주세요.")
    return data["tools"]


def installed_blenders(folder: Path) -> list:
    """On Windows every Blender has a folder of its own, such as `Blender 5.3`. 5.1 and later, the oldest first."""
    found = [(tuple(map(int, version.groups())), exe) for exe in folder.glob("Blender */blender.exe")
             if (version := re.fullmatch(r"Blender (\d+)\.(\d+)", exe.parent.name))]
    return [exe for version, exe in sorted(found) if version >= (5, 1)]


def find_media_tool(name: str, settings=None) -> str:
    if name not in ("ffmpeg", "ffprobe", "blender", "nvidia-smi"):
        raise ValueError("Unknown tool")
    explicit = (configured_tools() if settings is None else settings).get(name)
    if explicit:
        options = [Path(explicit).expanduser()]
    else:
        found = shutil.which(name)
        options = [Path(found)] if found else []
        if os.name == "nt":
            if local := os.getenv("LOCALAPPDATA"):
                options.append(Path(local) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe")
            if pf := os.getenv("ProgramFiles"):
                if name == "blender":
                    options += installed_blenders(Path(pf) / "Blender Foundation")
                elif name == "nvidia-smi":
                    options.append(Path(pf) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")
        elif system() == "macos":
            # Homebrew's folder is on the PATH of a terminal only when the shell was set up for it.
            options += [Path(prefix) / name for prefix in ("/opt/homebrew/bin", "/usr/local/bin")]
            if name == "blender":
                options += [Path(folder).expanduser() / "Blender.app/Contents/MacOS/Blender"
                            for folder in ("/Applications", "~/Applications")]
        else:
            options += [Path(prefix) / name for prefix in ("/usr/bin", "/usr/local/bin", "/snap/bin")]
            if name == "nvidia-smi":
                options.append(Path("/usr/lib/wsl/lib/nvidia-smi"))
    for path in options:
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(f"{name} 실행 파일을 찾지 못했어요. 설치와 config.json 설정을 확인해 주세요.")

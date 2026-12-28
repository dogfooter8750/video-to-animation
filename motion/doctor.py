# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Offline preflight. The web layer receives only the fields assembled here."""
from __future__ import annotations

import csv
import ctypes
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from . import models
from .paths import (ENVIRONMENTS, FRAME_BYTES, GIB, ROOT, child_env, env_python, home, job_bytes,
                    recent, remaining, system, work_root)
from .tool_paths import find_media_tool


def run(cmd, timeout=12):
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=child_env(), capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def media(name: str, args, timeout=12):
    try:
        return run([find_media_tool(name), *args], timeout)
    except (OSError, ValueError, TypeError):
        return None


def sysctl(name):
    return (run(["/usr/sbin/sysctl", "-n", name]) or "").strip()


def ram_gib():
    if system() == "macos":
        size = sysctl("hw.memsize")
        return round(int(size) / GIB, 2) if size.isdecimal() else 0
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("other", ctypes.c_uint64 * 6)]
        info = Memory()
        info.length = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return round(info.total / GIB, 2)
        return 0
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB, 2)
    except (OSError, ValueError):
        return 0


def gpu_info():
    if system() == "macos":
        # Its graphics processor is on the same chip and shares the memory. There is no driver to install.
        chip = sysctl("machdep.cpu.brand_string")
        return {"name": chip[:100], "macos": platform.mac_ver()[0][:30]} if chip else {}
    flags = ["--query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free",
             "--format=csv,noheader,nounits"]
    rows = media("nvidia-smi", flags)
    if not rows:
        return {}
    try:
        devices = list(csv.reader(rows.splitlines(), skipinitialspace=True))
        selected = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        index, name, driver, capability, total, free = next(r for r in devices if r[0] == selected)
        return {"name": name[:100], "driver": driver[:30], "capability": float(capability),
                "vram": int(total), "free": int(free)}
    except (ValueError, StopIteration, IndexError, csv.Error):
        return {}


ADVISORY = {"vram", "free_vram"}


def hardware_checks(gpu, ram):
    if system() == "macos":
        return {"chip": gpu.get("name", "").startswith("Apple "), "macos": recent(gpu.get("macos", "")), "ram": ram >= 15}
    # CUDA 13.x minor compatibility. The actual computation is tested separately.
    driver = gpu.get("driver", "").split(".")[0]
    return {"gpu": bool(gpu and gpu["capability"] >= 7.5),
            "driver": driver.isdecimal() and int(driver) >= 580,
            "vram": gpu.get("vram", 0) >= 5900, "free_vram": gpu.get("free", 0) >= 4096,
            "ram": ram >= 15}


def diagnostics(*, deep=False, frames=600, quick_models=False, on_hash=None):
    gpu, ram = gpu_info(), ram_gib()
    checks = hardware_checks(gpu, ram)
    statuses = models.inventory(quick=quick_models, on_hash=on_hash)
    available = models.remaining(home())
    work_free = remaining(work_root())
    tmp_free = remaining(Path(tempfile.gettempdir()))
    required = job_bytes(frames)
    need = models.bytes_needed(statuses)
    checks.update(disk=work_free >= required, cache=available >= need + models.RESERVE,
                  temp=tmp_free >= frames * FRAME_BYTES,
                  ffmpeg="libx264 " in (media("ffmpeg", ["-hide_banner", "-encoders"]) or ""),
                  ffprobe="ffprobe version" in (media("ffprobe", ["-version"]) or ""))
    if deep:
        out = media("blender", ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                                "--python", str(ROOT / "blender" / "probe.py"), "--",
                                str(ROOT / "assets" / "mannequin" / "mannequin.fbx")], timeout=90)
        checks["blender"] = "VTA_BLENDER_OK" in (out or "")
    else:
        try:
            find_media_tool("blender")
            checks["blender"] = True
        except (OSError, ValueError, TypeError):
            checks["blender"] = False
    checks["models"] = all(value == "ready" for value in statuses.values())
    access = models.last_access()
    checks["access"] = access == "approved" or all(
        statuses[k] == "ready" for k, pin in models.PINS["files"].items() if "revision" in pin)
    kind, needs = ("metal_", ("chip", "macos")) if system() == "macos" else ("cuda_", ("gpu", "driver"))
    for group in ENVIRONMENTS:
        python = env_python(group)
        checks[group] = python.is_file()
        if group != "ui":
            checks[kind + group] = None
        if deep and checks[group]:
            cmd = [str(python), "-B", "-m", "motion.probe", group]
            if group != "ui" and checks["models"]:
                cmd.append("--sources")
            checks[group] = run(cmd, 180) is not None
            if group != "ui" and checks[group] and all(checks[k] for k in needs):
                checks[kind + group] = run([*cmd, "--gpu"], 180) is not None
    return {"os": system(),
            "gpu": gpu, "ram": ram, "work_gib": round(work_free / GIB, 2),
            "required_gib": round(required / GIB, 2), "cache_gib": round(available / GIB, 2),
            "need_gib": round(need / GIB, 2), "temp_gib": round(tmp_free / GIB, 2),
            "access": access, "models": statuses, "checks": checks, "deep": deep,
            "ready": deep and all(ok for key, ok in checks.items() if key not in ADVISORY)}

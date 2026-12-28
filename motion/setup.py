# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Install separate, hash-locked environments from a single uv entry point."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys

from .models import PreparationError
from .paths import ENVIRONMENTS, GIB, ROOT, child_env, env_python, home, recent, remaining, say


def mac() -> str:
    """PyTorch comes for Apple silicon only, and OpenCV for macOS 15 and later."""
    if platform.machine() != "arm64":
        # Rosetta runs programs for Intel. To them the Mac looks like one with an Intel processor.
        asked = subprocess.run(["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"], capture_output=True)
        raise PreparationError("rosetta" if asked.stdout.strip() == b"1" else "intel")
    if not recent(platform.mac_ver()[0]):
        raise PreparationError("macos")
    return "macos"


def target() -> str:
    if sys.platform == "darwin":
        return mac()
    if platform.machine().lower() not in ("amd64", "x86_64") or sys.maxsize < 2 ** 32:
        raise PreparationError("platform")
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "linux":
        return "linux"
    raise PreparationError("platform")


def python_name(group: str) -> str:
    """A Mac with Apple silicon also runs a Python for Intel, and uv would take one that an older Homebrew left behind.
    None of the packages fit it. So a Mac asks for the other kind by its full name."""
    version = ENVIRONMENTS[group]
    return f"cpython-{version}-macos-aarch64-none" if target() == "macos" else version


def for_this_mac(python) -> bool:
    """Whether the Python of an earlier setup is one for Apple silicon."""
    try:
        asked = subprocess.run([str(python), "-I", "-c", "import platform; print(platform.machine())"],
                               env=child_env(), capture_output=True)
    except OSError:                 # one for Intel does not even start without Rosetta
        return False
    return asked.stdout.strip() == b"arm64"


def plan(ui_only: bool, test: bool):
    system = target()
    # Cold volume budget includes unpacked environments, an unshared uv cache,
    # Python and space for the largest temporary wheel. Models are checked separately.
    budget = 2 if ui_only else {"windows": 14, "linux": 21, "macos": 5}[system]
    locks = {}
    for group in ("ui",) if ui_only else ENVIRONMENTS:
        variant = "test" if group == "ui" and test else "runtime"
        locks[group] = ROOT / "env" / group / f"{system}-{variant}.txt"
    return budget, locks


def setup(*, ui_only=False, test=False, dry_run=False):
    budget, locks = plan(ui_only, test)
    free = remaining(home()) / GIB
    print(say(f"설치용 저장 공간  {free:.2f} GiB / 권장 여유 {budget} GiB",
              f"Free space for installing  {free:.2f} GiB / recommended {budget} GiB"))
    for group, path in locks.items():
        print(f"  {group}  Python {ENVIRONMENTS[group]}  {path.name}")
    if dry_run:
        return
    if free < budget:
        raise PreparationError("disk")
    uv = shutil.which("uv")
    if not uv:
        raise PreparationError("uv")
    if home().resolve().is_relative_to(ROOT):
        raise PreparationError("home")
    if target() == "macos":
        wrong = [home() / "env" / group for group in locks
                 if env_python(group).is_file() and not for_this_mac(env_python(group))]
        for folder in wrong:
            print(say(f"지울 폴더  {folder}", f"Folder to delete  {folder}"), flush=True)
        if wrong:
            raise PreparationError("python")
    env = child_env(install=True)
    if target() == "linux":
        # The Linux CUDA runtime is split across many large wheels. Avoid
        # saturating the connection with all of them at once on a cold install.
        env["UV_CONCURRENT_DOWNLOADS"] = "2"
    tmp = home() / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    for group, lock in locks.items():
        python = env_python(group)
        venv = home() / "env" / group
        print(say(f"설치 중  {group}", f"Installing  {group}"), flush=True)
        if not python.is_file():
            subprocess.run([uv, "venv", "--python", python_name(group), str(venv)],
                           cwd=ROOT, env=env, check=True)
        cmd = [uv, "pip", "sync", "--python", str(python), "--require-hashes", "--strict", str(lock)]
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        subprocess.run([uv, "pip", "check", "--python", str(python)], cwd=ROOT, env=env, check=True)
        try:
            subprocess.run([str(python), "-B", "-m", "motion.probe", group],
                           cwd=ROOT, env=child_env(), check=True, timeout=180, capture_output=True)
        except subprocess.CalledProcessError as exc:
            if group == "ui" and b"libGLESv2.so.2" in (exc.stderr or b""):
                raise PreparationError("gles") from None
            raise
    print(say("설치와 패키지 검사가 끝났어요. start 명령으로 준비 상태를 볼 수 있어요.",
              "Installation and package checks are done. Run start to see whether this PC is ready."))

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The time this PC was awake, and keeping it awake while a conversion runs.

It can go to sleep in the middle of a conversion, for minutes or for a night. Nothing runs meanwhile, so that time counts
neither for what the page shows, nor for how fast this PC is, nor for how long a step may take.

Windows and macOS are asked not to do so by themselves: a busy graphics card is no sign to them that the PC is in use.
Someone can still send it to sleep or close the lid, and some laptops on battery go to sleep all the same.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import subprocess
import threading
import time

from .paths import system

ASLEEP = 30              # seconds. What looks many times a second and was away for this long has slept

lock = threading.Lock()
zero = time.time() - time.monotonic()
seen = None              # the last look, while something looks
running = 0              # conversions, and the request that the system has because of them
request = None


def now():
    """Seconds like those of time.time(), without the time asleep. Setting the clock of the PC does not change them."""
    with lock:
        at = time.monotonic()
        return zero + (at if seen is None or at - seen <= ASLEEP else seen)      # just awake, and not looked yet


def look(more=True):
    """Called many times a second by what waits for a worker, with `more=False` when it stops looking.

    Windows counts the time asleep in time.monotonic(), Linux and macOS do not. A long silence means the same on all."""
    global zero, seen, request
    with lock:
        at = time.monotonic()
        if seen is not None and at - seen > ASLEEP:
            zero -= at - seen
            if running:                           # Windows forgets a request when the PC is sent to sleep
                old, request = request, ask()
                drop(old)
        seen = at if more else None


@contextmanager
def kept(needed=True):
    """In here this PC does not go to sleep by itself. The screen still turns off."""
    global running, request
    if not needed:
        yield
        return
    with lock:
        running += 1
        if running == 1:
            request = ask()
    try:
        yield
    finally:
        with lock:
            running -= 1
            if not running:
                old, request = request, None
                drop(old)


class Reason(ctypes.Structure):
    """REASON_CONTEXT with one line of text, which `powercfg /requests` shows."""
    _fields_ = [("version", ctypes.c_ulong), ("flags", ctypes.c_ulong), ("text", ctypes.c_wchar_p),
                ("rest", ctypes.c_void_p * 2)]


def ask():
    """The handle of a new request, or None. The system ends it with the program, also when that is killed."""
    if system() == "macos":
        try:
            return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            return None
    if os.name != "nt":
        return None
    try:
        kernel = ctypes.WinDLL("kernel32")
        create, begin = kernel.PowerCreateRequest, kernel.PowerSetRequest
        create.argtypes, create.restype = [ctypes.POINTER(Reason)], ctypes.c_void_p
        begin.argtypes = [ctypes.c_void_p, ctypes.c_int]
        handle = create(ctypes.byref(Reason(0, 1, "video-to-animation is converting a video")))      # 1: a simple text
        return handle if begin(handle, 1) else None        # PowerRequestSystemRequired, and nothing about the screen
    except (AttributeError, OSError):
        return None


def drop(handle):
    if isinstance(handle, subprocess.Popen):
        handle.terminate()
        handle.wait()
    elif handle:
        close = ctypes.WinDLL("kernel32").CloseHandle
        close.argtypes = [ctypes.c_void_p]
        close(handle)

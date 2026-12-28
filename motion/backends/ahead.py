# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Read the files of the programs of a conversion before they start.

A conversion starts two programs that each hold a model. On a hard drive most of the time before their first frame goes
into reading: a thousand small Python files, bits of PyTorch's libraries, gigabytes of weights. None of it depends on
the video. So it is read while the part and the person are still being chosen, and the system keeps it in memory that
nothing else uses until the program asks for it.

Each program writes down which files it used, and those are read the next time. Nothing depends on this: what was not
read, or was read in vain, only changes how long the program takes. It checks every model file itself, as before.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import struct
import sys
import threading

from .. import models
from ..paths import GIB, PINS, ROOT, home, model_root, system

WEIGHTS = {"ui": "mediapipe/", "track": "sam2/", "body": models.BODY + "/"}
SOURCES = {"ui": (), "track": ("sam2",), "body": ("sam-3d-body", "dinov3")}
OPENS = {"ui": "mediapipe", "track": "sam2", "body": "sam_3d_body"}      # what a program imports to open its model
# What is read: for a new video, or for the model that is opened next. First the little that the steps on the screen need,
# because someone waits for those. While one model is opened, nothing is read for the other.
ORDER = {"video": ("ui", "track", "body"), "track": ("ui", "track"), "body": ("ui", "body")}
SPARE = 2 * GIB            # memory that must be left for other programs, beside all that will be read
GAP = 1024 ** 2            # parts of a library this close are read in one go
PAGE = 4096
TOGETHER = 8               # reads at a time: a hard drive takes them in the order they lie, and gets to them sooner
PART = 1024 ** 2           # of each. With more of it, every small file that a running program writes waits behind 100 MB.


def record(group: str) -> Path:
    return home() / "ahead" / f"{group}.json"


def room() -> int:
    """Bytes of memory that are free or can be freed without taking any from a program. 0 when that is not known.

    Also 0 on a Mac: it has no hard drive to be slow, and its memory is that of the graphics processor as well."""
    if system() == "macos":
        return 0
    if os.name == "nt":
        import ctypes

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("free", ctypes.c_uint64), ("other", ctypes.c_uint64 * 5)]
        info = Memory()
        info.length = ctypes.sizeof(info)
        return info.free if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)) else 0
    with open("/proc/meminfo", encoding="ascii") as lines:
        return next((int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:")), 0)


# ---- in a program, when its work is done

def python_files():
    """The Python files behind the modules that this program loaded, and where Python looked for their compiled form."""
    names = set()
    for module in list(sys.modules.values()):
        for name in (getattr(module, "__file__", None), getattr(getattr(module, "__spec__", None), "cached", None)):
            if isinstance(name, str) and name.endswith((".py", ".pyc")) and os.path.isabs(name):
                names.add(os.path.normpath(name))
    return sorted(names)


def spans(offsets, size=PAGE, gap=GAP):
    """Sorted places of `size` bytes as `[start, length]`, those with less than `gap` between them put together."""
    found = []
    for at in offsets:
        if found and at - sum(found[-1]) <= gap:
            found[-1][1] = at + size - found[-1][0]
        else:
            found.append([at, size])
    return found


def libraries():
    """`[path, [[offset, length], ...]]` for each library of this program: the parts of the file that it has used.

    PyTorch loads 2.8 GB of libraries and uses about a tenth. Windows only, so elsewhere they are not read ahead."""
    if os.name != "nt":
        return []
    import ctypes as ct
    import numpy as np
    from ctypes import wintypes as wt

    class Module(ct.Structure):
        _fields_ = [("base", ct.c_void_p), ("size", wt.DWORD), ("entry", ct.c_void_p)]
    system, me = ct.WinDLL("psapi"), wt.HANDLE(-1)
    system.EnumProcessModules.argtypes = [wt.HANDLE, ct.c_void_p, wt.DWORD, ct.POINTER(wt.DWORD)]
    system.GetModuleFileNameExW.argtypes = [wt.HANDLE, ct.c_void_p, wt.LPWSTR, wt.DWORD]
    system.GetModuleInformation.argtypes = [wt.HANDLE, ct.c_void_p, ct.POINTER(Module), wt.DWORD]
    system.QueryWorkingSetEx.argtypes = [wt.HANDLE, ct.c_void_p, wt.DWORD]
    loaded, size = (ct.c_void_p * 4096)(), wt.DWORD()
    system.EnumProcessModules(me, loaded, ct.sizeof(loaded), ct.byref(size))
    result = []
    for base in loaded[:size.value // ct.sizeof(ct.c_void_p)]:
        name, info = ct.create_unicode_buffer(2048), Module()
        if not (system.GetModuleFileNameExW(me, base, name, len(name))
                and system.GetModuleInformation(me, base, ct.byref(info), ct.sizeof(info))):
            continue
        pages = np.zeros((info.size // PAGE, 2), np.uint64)
        pages[:, 0] = np.arange(len(pages), dtype=np.uint64) * PAGE + np.uint64(base)
        if not system.QueryWorkingSetEx(me, pages.ctypes.data, pages.nbytes):
            continue
        used = np.flatnonzero(pages[:, 1] & np.uint64(1)).astype(np.int64) * PAGE
        # A library lies in memory in sections, each at another place than in its file.
        head = ct.string_at(base, PAGE)
        start = int.from_bytes(head[60:64], "little")
        count, optional = struct.unpack_from("<H12xH", head, start + 6)
        offsets = [0]
        for k in range(count):
            _, place, length, raw = struct.unpack_from("<4I", head, start + 24 + optional + 40 * k + 8)
            offsets += (used[(used >= place) & (used < place + length)] - place + raw).tolist()
        result.append([name.value, spans(sorted(offsets))])
    return result


def note(group: str) -> None:
    """Write down what this program has used, for the next time."""
    try:
        places = tuple(os.path.join(os.path.normcase(place), "") for place in (home(), ROOT))

        def ours(name):
            return os.path.normcase(name).startswith(places)
        models.atomic_json(record(group), {"files": [name for name in python_files() if ours(name)],
                                           "libraries": [row for row in libraries() if ours(row[0])]}, indent=None)
    except Exception:            # noqa: BLE001  the work is done, and it must not fail over this
        pass


def finished() -> None:
    """The work of this program is done. One that only found a stored result has not opened its model, and notes nothing."""
    for group, module in OPENS.items():
        if module in sys.modules:
            note(group)


# ---- in the app

def wanted(group: str):
    """`(path, start, size)` of all that a program reads, in the order it needs it. Size 0: the whole of a small file."""
    small, large = [], []
    try:
        data = json.loads(record(group).read_text(encoding="utf-8"))
        small += [Path(name) for name in data["files"]]
        large += [(Path(name), int(at), int(size)) for name, parts in data["libraries"] for at, size in parts]
    except (OSError, ValueError, KeyError, TypeError):
        small, large = [], []    # the program has not run yet
    small += [models.source_dir(key) / name for key in SOURCES[group] for name in PINS["sources"][key]["files"]]
    large += [(model_root() / name, 0, pin["bytes"]) for name, pin in PINS["files"].items()
              if name.startswith(WEIGHTS[group])]
    return [(path, 0, 0) for path in small] + [(path, start + at, min(PART, size - at))
                                               for path, start, size in large for at in range(0, size, PART)]


def touch(path: Path, start: int, size: int) -> None:
    with path.open("rb", buffering=0) as stream:
        stream.seek(start)
        stream.read(size or -1)


def fetch(parts, end: threading.Event, free: threading.Event) -> None:
    """Read `parts` until they are all in memory, memory gets short or `end` is set. Holds while `free` is not set."""
    left = queue.SimpleQueue()
    for part in parts:
        left.put(part)

    def read():
        while free.wait() and not end.is_set() and room() > SPARE:
            try:
                touch(*left.get_nowait())
            except queue.Empty:
                return
            except OSError:
                pass

    # Not a pool: Python lets a pool finish its work before it exits.
    readers = [threading.Thread(target=read, daemon=True) for _ in range(TOGETHER)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join()


class Reader:
    """Reads for the programs of a conversion, in a thread that nothing waits for."""

    def __init__(self):
        self.lock = threading.Lock()
        self.order = self.thread = None
        self.end, self.free, self.others = threading.Event(), threading.Event(), 0
        self.free.set()

    def start(self, order: str) -> None:
        """Read what is needed next, by its name in `ORDER`. Goes on if it does so already."""
        with self.lock:
            if self.order == order and self.thread.is_alive() and not self.end.is_set():
                return
            self.end.set()
            self.order, self.end = order, threading.Event()
            self.thread = threading.Thread(target=self.run, args=(order, self.end), daemon=True)
            self.thread.start()

    def run(self, order, end):
        size = 0
        try:
            for name in ORDER[order]:
                parts = wanted(name)
                size += sum(length for _, _, length in parts)
                if end.is_set() or room() <= SPARE + size:        # all of it: the later must not push out the earlier
                    return
                fetch(parts, end, self.free)
        except Exception:        # noqa: BLE001  the conversion then reads for itself
            pass

    @contextmanager
    def pause(self):
        """Leave the disk to a step that someone waits for."""
        with self.lock:
            self.others += 1
            self.free.clear()
        try:
            yield
        finally:
            with self.lock:
                self.others -= 1
                if not self.others:
                    self.free.set()

    def stop(self) -> None:
        self.end.set()

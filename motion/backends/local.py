# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""One active GPU worker. Jobs cross process boundaries as JSON and private files."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .. import awake
from ..doctor import gpu_info
from .ahead import Reader
from .pressure import Pressure, shared_mib
from ..models import atomic_json
from ..paths import ROOT, child_env, env_python, home, patience
from ..sessions import TrackingIssue, acquire, missed_at_once, owned_directory
from ..transfer import Problem

GROUPS = {"prompt": "ui", "track": "track", "keypoints": "ui", "body": "body", "finish": "ui", "preview": "ui",
          "find": "ui", "gprompt": "ui", "gtrack": "track", "gscene": "ui", "gstage": "ui"}
# The small step a program is on from the moment it starts: loading it can take minutes on a cold PC.
OPENING = {"prompt": "look", "track": "open_track", "keypoints": "joints", "body": "open_body", "finish": "smooth",
           "preview": "preview", "gprompt": "people_look", "gtrack": "people_open", "gscene": "people_crop",
           "gstage": "stage"}
# Budgets include initial imports, model verification, and cold CUDA startup.
TIMEOUTS = {"prompt": 240, "track": 2400, "keypoints": 900, "body": 3600, "finish": 2400, "preview": 2100,
            "find": 300, "gprompt": 600, "gtrack": 3600, "gscene": 1800, "gstage": 7200}


def read_status(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def stop_tree(child):
    if child.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                           capture_output=True, timeout=12, creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if child.poll() is None:
        child.kill()
    child.wait(timeout=12)


class Limits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION of 64-bit Windows. Only its flags are used."""
    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", ctypes.c_uint32), ("rest", ctypes.c_size_t * 15)]


@contextmanager
def tied(child):
    """Windows ends `child`, and what it has started, when this program is gone: it was killed or its window was closed.
    They would go on for up to an hour, with the memory of the GPU. Elsewhere the program ends as with Ctrl+C."""
    job = None
    try:
        if os.name == "nt":
            kernel, handle = ctypes.WinDLL("kernel32"), ctypes.c_void_p
            kernel.CreateJobObjectW.restype = handle
            job, limits = handle(kernel.CreateJobObjectW(None, None)), Limits(flags=0x2000)      # end with its last handle
            kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            kernel.AssignProcessToJobObject(job, handle(int(child._handle)))
    except (AttributeError, OSError):
        pass                                      # a conversion does without
    try:
        yield
    finally:
        if job:
            kernel.CloseHandle(job)


def execute(request, progress, cancel, timeout):
    stage = request["stage"]
    monitor = request.pop("monitor", None)
    root = Path(request["folder"])
    command = [str(env_python(GROUPS[stage])), "-B", "-m", "motion.backends.worker"]
    start = awake.now()
    with tempfile.TemporaryDirectory(dir=root, prefix="control-") as folder:
        path = Path(folder)
        request = {**request, "control": folder}
        with subprocess.Popen(command, cwd=ROOT, env=child_env(), stdin=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              start_new_session=os.name != "nt") as child, tied(child):
            try:
                child.stdin.write(json.dumps(request, allow_nan=False).encode())
                child.stdin.close()
                last, running = None, True
                while running:
                    running = child.poll() is None        # and once more after it ended, for its last word
                    if running and cancel.wait(.12):
                        return {"error": "cancelled"}
                    awake.look()
                    if running and awake.now() - start >= timeout:
                        return {"error": "timeout"}
                    event = read_status(path / "progress.json")
                    if event and event != last and progress is not None:
                        details = {key: event[key] for key in ("step", "count", "reused", "now", "film") if key in event}
                        if monitor is not None:
                            if running and event.get("step") not in ("recheck", "hands"):    # they count from one again
                                # On Windows the venv launcher may own a separate Python process.
                                monitor.observe(event["done"], awake.now(), shared_mib(event["pid"]))
                            details["slow"] = monitor.warn
                        progress(event["done"], event["total"], event.get("phase"), **details)
                        last = event
            finally:
                awake.look(more=False)
                stop_tree(child)
        result = read_status(path / "result.json")
        if not result or child.returncode:
            return {"error": "processing", "exit": child.returncode}
        return result


class LocalBackend:
    def __init__(self):
        self.baselines = {}
        self.reader = Reader()

    def ahead(self, order="video"):
        """Read what the programs will need, so that they find it in memory."""
        self.reader.start(order)

    def rest(self):
        self.reader.stop()

    def quiet(self):
        """Hold that during a step that someone waits for."""
        return self.reader.pause()

    def after_opening(self, name, progress):
        """`progress` that, at a model's first frame, turns to what the next one needs. This one has read everything."""
        opened = False

        def report(done, total, phase=None, **details):
            nonlocal opened
            if not opened:
                opened = True
                if name == "body":
                    self.rest()
                else:
                    self.ahead("body")
            progress(done, total, phase, **details)
        return report if progress is not None else None

    def process(self, stage, folder, run, selection, progress, cancel):
        if stage == "find":              # it also ends when a conversion or a new cut begins, so no end of the reading
            with self.quiet():
                return self.run(stage, folder, run, selection, progress, cancel)
        try:
            self.run(stage, folder, run, selection, progress, cancel)
        finally:
            if cancel.is_set():
                self.rest()

    def run(self, stage, folder, run, selection, progress, cancel):
        steps = {"track": ("prompt", "track"), "convert": ("keypoints", "body", "finish"),
                 "preview": ("preview",), "people": ("gprompt", "gtrack", "gscene"), "stage": ("gstage",),
                 "find": ("find",)}[stage]
        stats_file = folder / "timings.json"
        stats = read_status(stats_file)
        if stats.get("run") != run:
            stats = {"run": run, "stages": {}}
        opens = [GROUPS[name] for name in steps if GROUPS[name] != "ui"]
        if opens and not cancel.is_set():
            self.ahead(opens[0])        # goes on with it, when that has begun already
        for name in steps:
            if cancel.is_set():
                return
            budget = TIMEOUTS[name] * patience()
            if name == "body" and selection.get("fingers"):
                budget *= 2                       # the hands are read after the poses
            request = {"folder": str(folder), "stage": name, "run": run, "selection": selection}
            begin = time.monotonic()
            if progress is not None and name in OPENING:
                progress(0, 0, step=OPENING[name])
            if name in ("track", "body", "gtrack"):
                # Launchers sharing a data directory cannot run the two models concurrently.
                try:
                    lease = acquire(owned_directory(home() / "gpu"))
                except OSError:
                    raise Problem("busy", 409) from None
                with lease:
                    before = gpu_info().get("free")
                    if progress is not None:
                        progress(0, 0, memory={"stage": name, "free": before})
                    monitor = Pressure(self.baselines.get(name))
                    info = execute(dict(request, monitor=monitor), self.after_opening(name, progress), cancel,
                                   budget)
                    if monitor.baseline is not None:
                        self.baselines[name] = monitor.baseline
                    info.update(shared_slow=monitor.warn)
                    info.update(free_before_mib=before, free_after_mib=gpu_info().get("free"))
            else:
                info = execute(request, progress, cancel, budget)
            info["wall_s"] = round(time.monotonic() - begin, 3)
            stats["stages"][name] = info
            if name != "find":    # a look, not a step of the job: it can end after a conversion has written its records
                atomic_json(stats_file, stats)
            if cancel.is_set():
                return
            if "error" in info:
                if "frame" in info:
                    reason = info["error"]
                    if (name == "track" and reason in ("lost", "occluded")
                            and stats["stages"].get("prompt", {}).get("expanded") is False
                            and missed_at_once(info.get("near"), info["frame"], selection["frame"])):
                        reason = "nobody"      # the click found no person, so there was no one to lose
                    raise TrackingIssue(reason, info["frame"], info.get("near"))
                raise Problem(info["error"], 503)

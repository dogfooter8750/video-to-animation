# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Run one stage, without inheriting network access or a web server."""
import json
import os
from pathlib import Path
import sys
import time

from .. import models
from ..paths import PINS, model_root
from ..probe import offline
from . import FrameIssue, ahead, device


GROUP_STAGES = ("find", "gprompt", "gtrack", "gscene", "gstage")


def checked_sources(*names):
    for name in names:
        if models.source_state(models.source_dir(name), PINS["sources"][name]) != "ready":
            raise models.PreparationError("damaged")


def check_file(name):
    if models.state(model_root() / name, PINS["files"][name]) != "ready":
        raise models.PreparationError("damaged")


def check_face():
    """What only a conversion with fingers needs. Looked at first: it is used a quarter of an hour later."""
    from ..m2.kp2d import FACE_MODEL
    check_file("mediapipe/" + FACE_MODEL)
    if models.face_state() != "ready":
        raise models.PreparationError("damaged")


def peak_mib():
    if os.name != "nt":
        import resource
        # Linux counts it in KiB, macOS in bytes.
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 1)
    import ctypes
    # PROCESS_MEMORY_COUNTERS starts with cb, PageFaultCount and peak working set.
    class Counts(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]
    data = Counts()
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(data), ctypes.sizeof(data)):
        return round(data.peak / 2**20, 1)


def on(gpu, stage, report, compute):
    """`compute(dtype)`, a model's work on the graphics processor, and what it took."""
    from .compat import torchscript
    dtype = gpu.precision(stage)
    gpu.begin(stage)
    report.update(precision=str(dtype), torch=str(gpu.torch.__version__))
    try:
        started = time.monotonic()
        with torchscript(gpu.torch):
            report.update(compute(dtype))
        gpu.wait()
        report["compute_s"] = round(time.monotonic() - started, 3)
    except Exception as exc:
        if not gpu.full(exc):
            raise
        report["error"] = "memory"
    finally:
        report.update(gpu.peak())


def run(request, progress, report, pick=device.pick):
    folder = Path(request["folder"])
    stage = request["stage"]
    if stage in GROUP_STAGES:
        # Several people: these steps work on the job folder itself, not on one pipeline job.
        from . import people
        if stage == "gtrack":
            import torch
            gpu = pick(torch)
            on(gpu, stage, report, lambda dtype: people.track(request, progress, torch, dtype, gpu.name))
        else:
            report.update(people.STEPS[stage](request, progress))
        return
    from ..jobs import Job
    base = folder / "pipeline"
    names = Job.list_ids(base)
    if not names and stage == "prompt":
        job = Job.create("motion", root=base, options={"weapon": "none"})
    else:
        if len(names) != 1 or (base / names[0]).resolve().parent != base:
            raise ValueError("pipeline")
        job = Job.load(names[0], root=base)
    if stage in ("track", "body"):
        import torch
        if stage == "track":
            from .tracking import run as compute
        else:
            from .body import run as compute
        gpu = pick(torch)
        on(gpu, stage, report, lambda dtype: compute(job, request, progress, torch, dtype, gpu.name))
    else:
        from .pipeline import prompt, keypoints, finish, retry_preview
        step = {"prompt": prompt, "keypoints": keypoints, "finish": finish, "preview": retry_preview}[stage]
        report.update(step(job, request, progress))


def main():
    sys.addaudithook(offline)
    request = json.load(sys.stdin)
    control = Path(request["control"])
    result = {}

    def progress(done, total, phase=None, **details):
        """`details`: the small `step`, its own `count` when that is not (done, total), `reused`, `now` and `film`."""
        models.atomic_json(control / "progress.json", {"done": done, "total": total, "phase": phase,
                                                        "pid": os.getpid(), **details}, indent=None)

    try:
        run(request, progress, result)
    except FrameIssue as exc:
        result.update(error=exc.reason, frame=exc.frame)
        if exc.near is not None:
            result["near"] = exc.near
    except models.PreparationError:
        result.update(error="damaged")
    except Exception as exc:
        import traceback
        # Never save exception text, local paths, command lines, or credential values.
        trace = traceback.extract_tb(exc.__traceback__)[-6:]
        result.update(error="processing", failure=type(exc).__name__,
                      trace=[[Path(t.filename).name, t.name, t.lineno] for t in trace])
    result["peak_ram_mib"] = peak_mib()
    if "error" not in result:
        ahead.finished()
    models.atomic_json(control / "result.json", result)


if __name__ == "__main__":
    main()

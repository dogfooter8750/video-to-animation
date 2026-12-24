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
from . import FrameIssue, ahead


GROUP_STAGES = ("find", "gprompt", "gtrack", "gscene", "gstage")


def checked_sources(*names):
    for name in names:
        if models.source_state(models.source_dir(name), PINS["sources"][name]) != "ready":
            raise models.PreparationError("damaged")


def check_file(name):
    if models.state(model_root() / name, PINS["files"][name]) != "ready":
        raise models.PreparationError("damaged")


def precision(torch, stage):
    if not torch.cuda.is_available():
        raise RuntimeError("cuda")
    # Small tracking differences can move the inclusive crop by several pixels.
    if stage == "body" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float32


def peak_mib():
    if os.name != "nt":
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    import ctypes
    # PROCESS_MEMORY_COUNTERS starts with cb, PageFaultCount and peak working set.
    class Counts(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]
    data = Counts()
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(data), ctypes.sizeof(data)):
        return round(data.peak / 2**20, 1)


def run(request, progress, report):
    folder = Path(request["folder"])
    stage = request["stage"]
    if stage in GROUP_STAGES:
        # Several people: these steps work on the job folder itself, not on one pipeline job.
        from . import people
        if stage == "gtrack":
            import torch
            from .compat import torchscript
            dtype = precision(torch, "track")
            torch.backends.cudnn.fp32_precision = "ieee"
            torch.cuda.reset_peak_memory_stats()
            report.update(precision=str(dtype), torch=str(torch.__version__))
            try:
                started = time.monotonic()
                with torchscript(torch):
                    report.update(people.track(request, progress, torch, dtype))
                torch.cuda.synchronize()
                report["compute_s"] = round(time.monotonic() - started, 3)
            except torch.cuda.OutOfMemoryError:
                report["error"] = "memory"
            finally:
                report.update(allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                              reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))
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
        from .compat import torchscript
        if stage == "track":
            from .tracking import run as compute
        else:
            from .body import run as compute
        dtype = precision(torch, stage)
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.cuda.reset_peak_memory_stats()
        report.update(precision=str(dtype), torch=str(torch.__version__))
        try:
            started = time.monotonic()
            with torchscript(torch):
                report.update(compute(job, request, progress, torch, dtype))
            torch.cuda.synchronize()
            report["compute_s"] = round(time.monotonic() - started, 3)
        except torch.cuda.OutOfMemoryError:
            report["error"] = "memory"
        finally:
            report.update(allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                          reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))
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

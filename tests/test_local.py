# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
"""No network or GPU required. Exercise the worker boundaries and resumption checks."""
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from motion import models, paths, server, sessions
from motion.backends import body, local, quality, tracking, worker
from motion.io import write_json
from motion.jobs import Job
from motion.m5 import export
from motion.transfer import Problem


@pytest.mark.parametrize("native", [True, False])
def test_precision_requires_native_bf16(native):
    def supports(*, including_emulation):
        assert not including_emulation
        return native

    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=supports)
    torch = SimpleNamespace(cuda=cuda, float16="fp16", bfloat16="bf16")
    assert worker.precision(torch) == ("bf16" if native else "fp16")
    cuda.is_available = lambda: False
    with pytest.raises(RuntimeError):
        worker.precision(torch)


def test_experiment_is_explicit_and_still_needs_model_files():
    required = "ui track body driver vram ram disk temp models access ffmpeg ffprobe blender"
    checks = dict.fromkeys(required.split(), True)
    checks.update(gpu=False, free_vram=False)
    status = {"checks": checks, "gpu": {"capability": 7.5}}
    assert server.local_backend(status) is None
    assert isinstance(server.local_backend(status, experimental=True), local.LocalBackend)
    status["gpu"]["capability"] = 6.1
    assert server.local_backend(status, experimental=True) is None
    status["gpu"]["capability"] = 8
    checks.update(gpu=True, free_vram=True)
    assert isinstance(server.local_backend(status), local.LocalBackend)
    checks["models"] = False
    assert server.local_backend(status, experimental=True) is None


def test_masks_and_failure_locations():
    masks = np.zeros((3, 41, 43), bool)
    masks[0, 1:6, 2:7] = True
    masks[1, 1:15, 2:17] = True
    np.testing.assert_array_equal(tracking.unpack_masks(tracking.pack_masks(masks)), masks)
    stats = tracking.frame_stats(masks, [1, 2, None], None)
    assert stats[0]["box"] == [2, 1, 6, 5] and stats[2]["box"] is None
    assert tracking.choose_candidate(masks, [.95, .8, .5], (4, 2), 43, 41)[1] == 1
    assert quality.lost_summary([dict(start=7, end=39)], 90, 30, 1)["suggest_frame"] == 23


@pytest.mark.parametrize("change", ["clip", "click", "version", "mask", "report", "prompt", "precision"])
def test_tracking_requires_matching_inputs_and_intact_outputs(tmp_path, change):
    job = Job.create("test", root=tmp_path)
    job.path("clip.mp4").write_bytes(b"one")
    prompt = job.path("m1/prompt.json")
    write_json(prompt, {"frame": 0})
    args = [{"point": [.5, .4]}, "float16", "v1"]
    assert tracking.cached_tracking(job, *args) is None
    mask = job.path("m1/masks.npz")
    mask.write_bytes(tracking.pack_masks(np.ones((3, 17, 13), bool)))
    report = job.path("m1/track.json")
    data = {"masks_sha256": models.digest(mask)}
    write_json(report, data)
    job.stage_end("m1.track", [report, mask], sha256=models.digest(report))
    assert tracking.cached_tracking(job, *args) == data
    if change == "clip":
        job.path("clip.mp4").write_bytes(b"two")
    elif change == "click":
        args[0]["point"][0] = .1
    elif change == "version":
        args[2] = "v2"
    elif change == "mask":
        mask.write_bytes(b"bad")
    elif change == "report":
        report.write_bytes(b"bad")
    elif change == "prompt":
        write_json(prompt, {"frame": 2})
    else:
        args[1] = "float32"
    assert tracking.cached_tracking(job, *args) is None


def test_chunk_fingerprint_and_atomic_recovery(tmp_path, monkeypatch):
    clip, track, camera = {"clip_sha256": "one"}, {"masks_sha256": "first"}, np.eye(3)

    def key(c=clip, t=track, K=camera, d="half", v="a"):
        return body.inputs_key(c, t, K, d, v)

    old = key()
    assert len({old, key(c={"clip_sha256": "two"}), key(t={"masks_sha256": "second"}),
                key(K=camera*2), key(d="float"), key(v="b")}) == 6
    monkeypatch.setitem(body.OPTIONS, "mask", False)
    assert key() != old
    data = {k: np.zeros((20, *s), np.float32) for k, s in body.SHAPES.items()}
    data["valid"] = np.ones(20, bool)
    path = tmp_path / "00000.npz"
    assert body.load_part(path, old, 20) is None
    body.store_part(path, old, data)
    assert body.load_part(path, old, 20)["valid"].all()
    assert body.load_part(path, old, 19) is None
    assert body.load_part(path, key(), 20) is None
    other = tmp_path / "00020.npz"
    for p in (path, path.with_suffix(".json")):
        shutil.copyfile(p, other.with_suffix(p.suffix))
    assert body.load_part(other, old, 20) is None
    path.write_bytes(b"incomplete")
    assert body.load_part(path, old, 20) is None


@pytest.mark.parametrize("stop", ["cancelled", "timeout"])
def test_termination_reaps_child_and_clears_control_directory(tmp_path, monkeypatch, stop):
    spawned = []
    popen = subprocess.Popen

    def launch(args, **kwargs):
        if args[0] == "taskkill":
            return popen(args, **kwargs)
        p = popen([sys.executable, "-B", "-c", "import time; time.sleep(30)"], **kwargs)
        spawned.append(p)
        return p

    monkeypatch.setattr(local.subprocess, "Popen", launch)
    cancel = threading.Event()
    if stop == "cancelled":
        cancel.set()
    result = local.execute({"stage": "body", "folder": str(tmp_path)}, None, cancel, 0)
    assert result == {"error": stop}
    assert len(spawned) == 1 and spawned[0].poll() is not None
    assert not list(tmp_path.iterdir())


def test_lease_covers_whole_gpu_process_and_errors_release_it(tmp_path, monkeypatch):
    monkeypatch.setenv("VTA_HOME", str(tmp_path))
    monkeypatch.setattr(local, "gpu_info", lambda: {"free": 3500})
    stages = []

    def execute(request, *args):
        stages.append(request["stage"])
        if request["stage"] == "track":
            with pytest.raises(OSError):
                sessions.acquire(tmp_path / "gpu")
            return {"error": "lost", "frame": 12}
        return {}

    monkeypatch.setattr(local, "execute", execute)
    with pytest.raises(sessions.TrackingIssue) as failed:
        local.LocalBackend().process("track", tmp_path, "run", {}, None, threading.Event())
    assert failed.value.frame == 12 and stages == ["prompt", "track"]
    with sessions.acquire(tmp_path / "gpu"), pytest.raises(Problem) as busy:
        local.LocalBackend().process("track", tmp_path, "run", {}, None, threading.Event())
    assert busy.value.code == "busy"


def test_resume_rejects_changed_fbx_and_verification(tmp_path):
    files = {"root": tmp_path / "motion.fbx", "verify": tmp_path / "verify.json"}
    for p in files.values():
        p.write_bytes(b"verified")
    hashes = {k: models.digest(p) for k, p in files.items()}
    assert export._bake_intact(files, hashes)
    assert not export._bake_intact(files, None)
    for path in files.values():
        path.write_bytes(b"tampered")
        assert not export._bake_intact(files, hashes)
        path.write_bytes(b"verified")


def test_progress_replace_retries_a_busy_reader(tmp_path, monkeypatch):
    dst = tmp_path / "progress.json"
    models.atomic_json(dst, {"done": 20})
    replace = paths.os.replace
    calls = []

    def busy_reader(src, target):
        calls.append(target)
        assert local.read_status(target) == {"done": 20}
        if len(calls) <= 2:
            raise PermissionError("busy reader")
        replace(src, target)

    monkeypatch.setattr(paths.os, "replace", busy_reader)
    models.atomic_json(dst, {"done": 40})
    assert calls == [dst] * 3
    assert local.read_status(dst) == {"done": 40}
    assert list(tmp_path.iterdir()) == [dst]

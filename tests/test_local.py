# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""No network or GPU required. Exercise the worker boundaries and resumption checks."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from motion import models, paths, server, sessions, tool_paths
from motion.backends import body, compat, device, local, people, preview, quality, tracking, worker
from motion.core import skeleton
from motion.group import layout, tracks
from motion.io import write_json
from motion.jobs import Job
from motion.m5 import export
from motion.transfer import Problem
from test_group import refined_for
from test_steps import small_job


@pytest.mark.parametrize("native", [True, False])
def test_precision_requires_native_bf16(native):
    def supports(*, including_emulation):
        assert not including_emulation
        return native

    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=supports)
    torch = SimpleNamespace(cuda=cuda, float32="fp32", bfloat16="bf16")
    card = device.Cuda(torch)
    assert card.precision("track") == "fp32"
    assert card.precision("body") == ("bf16" if native else "fp32")
    cuda.is_available = lambda: False
    with pytest.raises(RuntimeError):
        card.precision("body")


@pytest.mark.parametrize("bias", [None, np.array([.25, -.5], dtype=np.float32)])
def test_bf16_linear_restores_small_residual_and_preserves_batch_shape(bias):
    class Tensor(np.ndarray):
        def bfloat16(self):
            bits = self.view(np.uint32)
            return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)

        def float(self):
            return self

        def t(self):
            return self.T

    def mm(left, right, *, out_dtype):
        assert out_dtype == np.float32
        np.testing.assert_array_equal(left, left.bfloat16())
        return left @ right

    torch = SimpleNamespace(mm=mm, float32=np.float32)
    x = np.array([[[1 + 1/1024, -1], [-2, 2 + 1/512]]], np.float32).view(Tensor)
    w = np.array([[1, 1], [1, -2]], np.float32).view(Tensor)
    expected = x @ w.T
    assert not np.array_equal(x.bfloat16() @ w.T, expected)
    if bias is not None:
        expected += bias
    np.testing.assert_array_equal(body.bf16_linear(torch, x, w, bias), expected)


def test_low_memory_is_advisory_and_still_needs_model_files():
    required = "ui track body driver vram ram disk temp models access ffmpeg ffprobe blender"
    checks = dict.fromkeys(required.split(), True)
    checks.update(gpu=True, free_vram=False)
    status = {"checks": checks, "gpu": {"capability": 7.5}}
    assert isinstance(server.local_backend(status), local.LocalBackend)
    assert isinstance(server.local_backend(status, experimental=True), local.LocalBackend)
    checks.update(free_vram=True, vram=False)
    assert isinstance(server.local_backend(status), local.LocalBackend)
    checks["vram"] = True
    assert isinstance(server.local_backend(status), local.LocalBackend)
    status["gpu"]["capability"] = 6.1
    checks["gpu"] = False
    assert server.local_backend(status, experimental=True) is None
    status["gpu"]["capability"] = 8
    checks.update(gpu=True, free_vram=True)
    assert isinstance(server.local_backend(status), local.LocalBackend)
    # Space depends on the range, so each job measures it instead of the launch.
    checks.update(disk=False, temp=False)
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


BEATING = """
import json, pathlib, sys, time
beat = pathlib.Path(json.load(sys.stdin)["folder"]) / "beat"
for i in range(150):
    beat.write_text(str(i))
    time.sleep(.1)
"""
CONVERTING = """
import subprocess, sys, threading
from motion.backends import local
popen = subprocess.Popen
subprocess.Popen = lambda args, **options: popen([sys.executable, "-B", "-c", sys.argv[2]], **options)
local.execute({"stage": "body", "folder": sys.argv[1]}, None, threading.Event(), 60)
"""


@pytest.mark.skipif(os.name != "nt", reason="a program on Linux is told that its terminal is gone")
def test_a_worker_ends_with_a_program_that_is_killed(tmp_path):
    program = subprocess.Popen([sys.executable, "-B", "-c", CONVERTING, str(tmp_path), BEATING], cwd=paths.ROOT)
    beat, end = tmp_path / "beat", time.monotonic() + 20
    try:
        while not beat.exists():
            assert program.poll() is None and time.monotonic() < end
            time.sleep(.05)
    finally:
        program.kill()                            # what closing its window does as well
        program.wait()
    time.sleep(1)
    last = beat.read_text()
    time.sleep(1)
    assert beat.read_text() == last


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


SYSTEMS = pytest.mark.parametrize("name,times", [("windows", 1), ("linux", 1), ("macos", 3)])


@SYSTEMS
def test_a_mac_gets_longer_for_every_step(tmp_path, monkeypatch, name, times):
    monkeypatch.setenv("VTA_HOME", str(tmp_path))
    monkeypatch.setattr(local, "gpu_info", lambda: {"free": 3500})
    monkeypatch.setattr(paths, "system", lambda: name)
    given = {}
    monkeypatch.setattr(local, "execute", lambda request, progress, cancel, limit: given.update({request["stage"]: limit}) or {})
    for step in ("track", "convert", "preview", "people", "stage", "find"):
        local.LocalBackend().process(step, tmp_path, "run", {}, None, threading.Event())
    assert given == {step: limit * times for step, limit in local.TIMEOUTS.items()}


def group_of_one(folder, n=3):
    """What the last steps find: a job for several people, here one who stands still, and the pose of that person."""
    person = layout.person_dir(folder, 0)
    person.mkdir(parents=True)
    job = small_job(person, n)
    shutil.copy(person / "clip.json", folder)
    job.path("m3").mkdir(exist_ok=True)
    np.savez(job.path("m3", "refined.npz"), **refined_for(skeleton.load_target("mannequin26"), n))
    write_json(job.path("m3", "refined.json"), {"schema": "refined/1", "camera": {"f": 50., "cx": 24., "cy": 20.}})
    group = layout.group_dir(folder)
    group.mkdir()
    facts = tracks.Facts.empty(n, 1)
    facts.seen[:], facts.box[:], facts.foot[:] = True, (10, 5, 20, 35), (15, 35)
    facts.save(group / "tracks.npz")
    np.savez(group / "stage.npz", pos=np.full((n, 1, 2), 6.))
    np.savez(group / "camera.npz", S=np.tile(np.eye(3), (n, 1, 1)))
    write_json(group / "scene.json", {"stage": {"f": 50.}})
    return job


@SYSTEMS
def test_a_program_that_a_step_waits_for_gets_longer_too(tmp_path, monkeypatch, name, times):
    job = group_of_one(tmp_path)
    monkeypatch.setattr(paths, "system", lambda: name)
    monkeypatch.setattr(export, "find_blender", lambda _: "blender")
    monkeypatch.setattr(preview, "find_media_tool", lambda tool: tool)
    given = {}

    def slow(cmd, *, timeout, **kwargs):
        given[Path(cmd[cmd.index("--python") + 1]).stem] = timeout
        raise subprocess.TimeoutExpired(cmd, timeout)
    monkeypatch.setattr(subprocess, "run", slow)
    with pytest.raises(export.BlenderError, match=f" {900 * times}초 "):
        export.bake(job)
    assert preview.make_previews(job, tmp_path, tmp_path, retry=True) == "missing"
    with pytest.raises(export.BlenderError, match=f" {3000 * times}초 "):
        people.stage_step({"folder": str(tmp_path), "selection": {"done": [0]}}, lambda *args, **details: None)

    def media(cmd, *, timeout, **kwargs):
        given[cmd[0]] = timeout
        return subprocess.CompletedProcess(cmd, 0, b"{}")
    monkeypatch.setattr(subprocess, "run", media)
    with pytest.raises(ValueError, match="preview timeline"):
        preview.encode(job, tmp_path, export.load_refined(job), tmp_path / "side.mp4", False)
    assert given == {"bake_fbx": 900 * times, "render_preview": 2000 * times, "stage": 3000 * times,
                     "ffmpeg": 180 * times, "ffprobe": 90 * times}
    # Each gives up before its step does. Otherwise nobody would learn which program was too slow.
    limits = {step: limit * times for step, limit in local.TIMEOUTS.items()}
    assert given.pop("stage") < limits["gstage"] and max(given.values()) < min(limits["finish"], limits["preview"])


@pytest.mark.parametrize("script", ["bake_fbx", "stage"])
def test_an_fbx_does_not_say_where_this_is_installed(tmp_path, monkeypatch, script):
    """Blender writes the full path of the open .blend into every FBX, and the folder of the FBX in front of the names of the
    pictures in it. Here `bpy` is a stand-in that does the same."""
    blend = str(tmp_path / "홍 길동" / "video to animation" / "mannequin.blend")
    fbx = tmp_path / "홍 길동" / "work" / "motion.fbx"
    folder = str(fbx.parent) + os.sep
    before = "".join(["Kaydara ApplicationNativeFile S", blend, " GlobalSettings", " Filename S", folder, "skin.jpg",
                      " RelativeFilename Sskin.jpg Filename S", folder, "hair.jpg", " Content"]).encode()
    bpy = MagicMock()
    bpy.data.filepath = blend
    bpy.ops.export_scene.fbx = lambda filepath, **options: Path(filepath).write_bytes(before)
    for name, module in (("bpy", bpy), ("bmesh", MagicMock()), ("mathutils", MagicMock())):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))                                # the script looks for studio.py beside it
    monkeypatch.delitem(sys.modules, "studio", raising=False)
    file = paths.ROOT / "blender" / f"{script}.py"
    source, code = file.read_text(encoding="utf-8"), {"__file__": str(file)}
    try:
        exec(compile(source.removesuffix("\nmain()\n"), script, "exec"), code)      # its functions, and nothing runs yet
    finally:
        sys.modules.pop("studio", None)                                            # it holds the stand-in
    spec = {"fbx": str(fbx), "fbx_args": {}, "blend": blend, "fps": None, "frames": 3, "people": []}
    if script == "bake_fbx":
        code["export_fbx"](MagicMock(), spec)
    else:
        code.update(dict.fromkeys(("find_rig", "check_rest", "set_clock", "key_rig", "self_check"), MagicMock()),
                    make_people=lambda rig, people: [(MagicMock(), MagicMock())])
        code["bake"](spec, MagicMock())
    # As many bytes as the paths had, which is more than they have letters. All else is as Blender wrote it.
    after, blank = fbx.read_bytes(), b" " * len(blend.encode())
    assert len(after) == len(before) and b"NativeFile S" + blank + b" GlobalSettings Filename S./" in after
    shown = re.fullmatch(rb"(.*Filename S)([./]+)(skin.jpg Relative.*Filename S)([./]+)(hair.jpg Content)", after)
    assert shown and len(shown[2]) == len(shown[4]) == len(folder.encode())
    for secret in ("홍 길동", "work", "video to animation", tmp_path.name, "mannequin.blend"):
        assert secret.encode() in before and secret.encode() not in after


def test_the_files_of_a_real_blender_do_not_say_it_either(tmp_path, monkeypatch):
    try:
        found = subprocess.run([export.find_blender(), "--version"], capture_output=True, timeout=60).stdout
    except (export.BlenderError, OSError, subprocess.SubprocessError):
        found = b""
    version = re.match(rb"Blender (\d+)\.(\d+)", found)
    if not version or tuple(map(int, version.groups())) < (5, 1):
        pytest.skip("needs Blender 5.1 or later")
    home = tmp_path / "홍 길동" / "video to animation"
    shutil.copytree(paths.ROOT / "blender", home / "blender")
    for name in ("targets/mannequin26.json", "assets/mannequin/mannequin.blend"):
        (home / name).parent.mkdir(parents=True)
        shutil.copy(paths.ROOT / name, home / name)
    monkeypatch.setattr(export, "TOOL_DIR", home)
    monkeypatch.setattr(export, "BLENDER_DIR", home / "blender")

    class Baked(Exception):
        """Everyone is in one file and it was read back. The pictures come next, and they are not looked at here."""

    def progress(*args, step, **details):
        if step == "stage_preview":
            raise Baked
    files = export.bake(group_of_one(tmp_path))["files"]                    # reads both files back and checks them
    with pytest.raises(Baked):
        people.stage_step({"folder": str(tmp_path), "selection": {"done": [0]}}, progress)
    for fbx in (files["root"], files["inplace"], tmp_path / "stage.fbx"):
        data = fbx.read_bytes()
        value = data.partition(b"ApplicationNativeFileS\x07\0\0\0KStringS\0\0\0\0S\0\0\0\0S")[2]
        size = int.from_bytes(value[:4], "little")
        assert size and value[4:4 + size] == b" " * size
        for secret in ("홍 길동", "video to animation", tmp_path.name, "mannequin.blend"):
            assert secret.encode() not in data


@pytest.mark.parametrize("version,taken", [((4, 5, 3), False), ((5, 0, 1), False), ((5, 1, 0), True), ((5, 3, 1), True),
                                           ((6, 0, 0), True)])
def test_the_diagnostic_takes_blender_5_1_and_later(monkeypatch, capsys, version, taken):
    bones = {"Hips": None} | {str(i): None for i in range(40)}
    bpy, rig = MagicMock(), SimpleNamespace(type="ARMATURE", data=SimpleNamespace(bones=bones))
    bpy.app.version, bpy.context.scene.objects, bpy.ops.render.render.return_value = version, [rig], {"FINISHED"}
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    code = compile((paths.ROOT / "blender/probe.py").read_text(encoding="utf-8"), "probe", "exec")
    if taken:
        exec(code, {})
    else:
        with pytest.raises(RuntimeError, match="Blender 5.1 or later"):
            exec(code, {})
    assert ("VTA_BLENDER_OK" in capsys.readouterr().out) == taken


def test_windows_finds_every_blender_from_5_1_on(tmp_path, monkeypatch):
    """Its installer makes one folder for each version. The number decides, so 5.10 is later than 5.2."""
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(tool_paths, "os", SimpleNamespace(name="nt", getenv=os.getenv, X_OK=os.X_OK, access=lambda *_: True))
    monkeypatch.setattr(tool_paths.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError):                                      # there is not even the folder of its maker
        tool_paths.find_media_tool("blender")

    def install(name):
        exe = tmp_path / "Blender Foundation" / name / "blender.exe"
        exe.parent.mkdir(parents=True)
        exe.touch()
        return str(exe)
    for name in ("Blender 4.5", "Blender 5.0", "Blender 5.3 copy", "Blender"):
        install(name)
    (tmp_path / "Blender Foundation" / "Blender 5.4").mkdir()                   # what is left of one that was removed
    with pytest.raises(FileNotFoundError):
        tool_paths.find_media_tool("blender")
    for name in ("Blender 6.0", "Blender 5.10", "Blender 5.2", "Blender 5.1"):  # the oldest of them, whatever comes later
        exe = install(name)
        assert tool_paths.find_media_tool("blender") == exe


@pytest.mark.parametrize("expanded,picked,tracked,expected", [
    (False, 0, {"error": "occluded", "frame": 4, "near": 4}, "nobody"),          # a clip with no one on it
    (False, 0, {"error": "lost", "frame": 0, "near": 0}, "nobody"),              # two frames
    (False, 0, {"error": "occluded", "frame": 106, "near": 106}, "occluded"),    # a person followed for a long while
    (False, 0, {"error": "lost", "frame": 77, "near": 5}, "nobody"),             # gone at once, the longest gap far off
    (False, 0, {"error": "lost", "frame": 8, "near": 11}, "lost"),               # one frame past "nearby"
    (False, 10, {"error": "occluded", "frame": 12}, "nobody"),                   # without "near", from the picked frame
    (False, 40, {"error": "occluded", "frame": 12}, "occluded"),
    (True, 0, {"error": "occluded", "frame": 4, "near": 4}, "occluded"),         # a person was found at the click
    (False, 0, {"error": "cut", "frame": 12}, "cut"),
])
def test_a_click_on_nobody_is_told_apart_from_a_lost_person(tmp_path, monkeypatch, expanded, picked, tracked, expected):
    monkeypatch.setenv("VTA_HOME", str(tmp_path))
    monkeypatch.setattr(local, "gpu_info", lambda: {"free": 3500})
    monkeypatch.setattr(local, "execute", lambda request, *args: {"frames": 150, "expanded": expanded}
                        if request["stage"] == "prompt" else dict(tracked))
    with pytest.raises(sessions.TrackingIssue) as failed:
        local.LocalBackend().process("track", tmp_path, "run", {"frame": picked}, None, threading.Event())
    assert failed.value.code == expected and failed.value.frame == tracked["frame"]


def test_the_library_export_needs_the_terms_and_asks_nothing(tmp_path):
    job = Job.create("terms", root=tmp_path)
    engine = {"name": "body", "license": "test", "commercial_ok": True, "license_snapshot": "m2/terms.txt"}
    write_json(job.path("m2/draft.json"), {"engine": engine})
    with pytest.raises(export.ExportBlocked, match="license_snapshot_missing"):
        export.check_export_gate(job)
    job.path("m2/terms.txt").write_bytes(b"Test data only")
    export.check_export_gate(job)
    write_json(job.path("clip.json"), {"rights": {"kind": None, "confirmed": False}})        # of an older version
    export.check_export_gate(job)
    write_json(job.path("m2/draft.json"), {"engine": engine | {"commercial_ok": False}})
    with pytest.raises(export.ExportBlocked, match="commercial_ok_false"):
        export.check_export_gate(job)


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


@pytest.mark.parametrize("fps", [30, 60])
def test_long_export_tracks_and_boundaries(tmp_path, fps):
    n = 600
    job = Job.create("long", root=tmp_path)
    runs = [{"start": 0, "end": 298, "kind": "planted", "locked": True},
            {"start": 299, "end": 300, "kind": "sliding"},
            {"start": 301, "end": 599, "kind": "planted", "locked": True}]
    ref = SimpleNamespace(n=n, fps_num=fps, fps_den=1,
                          arrays={"foot_observed": np.ones((n, 2), bool)},
                          meta={"contacts": {"L": runs, "R": []},
                                "grip": [{"start": 296, "end": 303}]})
    xy = np.column_stack((np.arange(n) / fps, np.zeros(n)))
    files = {"rootpath": export.write_rootpath(job, xy, ref, "motion"),
             "footcontacts": export.write_footcontacts(job, ref, "motion"),
             "grip": export.write_grip(job, ref, "motion")}
    clip = {"frames": n, "fps": {"num": fps, "den": 1}}
    data = export.checked_sidecars(files, clip, "motion")
    foot = data["footcontacts"]["feet"]["L"]
    assert foot["locked"][298:302] == [True, False, False, True]
    assert foot["locked"][-1] and foot["observed"][-1]
    assert data["grip"]["weight"][295] == 0 < data["grip"]["weight"][296]
    assert np.allclose(data["rootpath"]["xy"], xy, atol=1e-6)
    for field, changed in (("grip", {"weight": [1.] * n}), ("rootpath", {"xy": xy[:-1].tolist()}),
                           ("footcontacts", {"fps": {"num": 24, "den": 1}})):
        write_json(files[field], data[field] | changed)
        with pytest.raises(ValueError):
            export.checked_sidecars(files, clip, "motion")
        write_json(files[field], data[field])
    foot["locked"][299] = True
    write_json(files["footcontacts"], data["footcontacts"])
    with pytest.raises(ValueError):
        export.checked_sidecars(files, clip, "motion")


def test_retry_worker_only_renders_and_checks_refined_files(tmp_path, monkeypatch):
    from motion.backends import pipeline, preview

    job = Job.create("retry", root=tmp_path / "pipeline")
    job.path("clip.mp4").write_bytes(b"sample")
    clip_hash = models.digest(job.path("clip.mp4"))
    write_json(job.path("clip.json"), {"schema": "clip/1", "frames": 3, "clip_sha256": clip_hash})
    for name in ("refined.json", "refined.npz"):
        job.path("m3", name).parent.mkdir(exist_ok=True)
        job.path("m3", name).write_bytes(b"verified")
    request = {"stage": "preview", "folder": str(tmp_path), "control": str(tmp_path), "run": "verified"}
    report = {"preview": "sticks", "run": "verified", "clip": clip_hash,
              "preview_inputs": pipeline.preview_inputs(job), "files": {"motion": "preserved"}}
    write_json(tmp_path / "verified.json", report)

    def render(job, root, control, *, retry):
        assert retry
        for k in ("side", "compare"):
            (root / (k + ".mp4")).write_bytes(k.encode())
        return "rendered"

    monkeypatch.setattr(preview, "make_previews", render)
    info = {}
    worker.run(request, lambda *args, **details: None, info)
    assert info["preview"] == "rendered"
    published = sessions.read(tmp_path, "verified.json")
    assert published["files"]["motion"] == "preserved"
    assert published["side"] == models.digest(tmp_path / "side.mp4")
    write_json(tmp_path / "verified.json", report)
    job.path("m3", "refined.npz").write_bytes(b"stale")
    with pytest.raises(ValueError, match="stale"):
        worker.run(request, lambda *args, **details: None, {})
    assert sessions.read(tmp_path, "verified.json") == report


def test_a_search_leaves_the_conversion_records_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "execute", lambda request, *args: {"found": 1})
    records = tmp_path / "timings.json"
    records.write_text('{"run": "now", "stages": {"prompt": {"expanded": false}}}', encoding="utf-8")
    # A search the page stopped waiting for can end after the conversion has written its own records.
    local.LocalBackend().process("find", tmp_path, "earlier", {"frame": 0}, None, threading.Event())
    assert records.read_text(encoding="utf-8").startswith('{"run": "now"')


def test_the_body_model_is_made_without_random_numbers():
    made, filled = [], []

    def random(tensor, *args, **kwargs):
        made.append(tensor)
        return tensor

    class Linear:
        weight = "random"
    init = SimpleNamespace(**{name: random for name in body.RANDOM}, zeros_=random)
    torch = SimpleNamespace(
        nn=SimpleNamespace(init=init, Linear=Linear, Parameter=lambda value, requires_grad: (value, requires_grad)),
        bfloat16="bf16")
    upstream = SimpleNamespace(load_state_dict=lambda model, values, **k: filled.append((model, values, k)))
    before = dict(vars(init)), upstream.load_state_dict
    layers = {"": object(), "a": Linear(), "b": Linear(), "norm": object()}
    names = ["a.weight", "b.weight", "norm.weight", "head_pose.mhr.points", *body.UNSAVED]
    model = SimpleNamespace(state_dict=lambda: dict.fromkeys(names), named_modules=layers.items)
    half, full = SimpleNamespace(dtype="bf16"), SimpleNamespace(dtype="fp32")
    values = {"a.weight": half, "b.weight": full, "norm.weight": half}
    with body.without_waste(torch, upstream):
        for name in body.RANDOM:
            assert getattr(init, name)("weight", std=.02) == "weight"
        assert made == []
        init.zeros_("bias")
        assert made == ["bias"]                        # what is not random stays: some of it is not in the checkpoint
        upstream.load_state_dict(model, values, strict=False)
        assert filled == [(model, values, {"strict": False})]
        assert layers["a"].weight == (half, False) and layers["b"].weight == "random"     # not widened and packed again
        names.append("c.weight")
        with pytest.raises(ValueError, match="weights"):
            upstream.load_state_dict(model, values, strict=False)
        assert len(filled) == 1
    assert (dict(vars(init)), upstream.load_state_dict) == before


def test_pytorchs_compiler_is_left_out_only_while_the_body_model_opens(monkeypatch):
    names = ["torch._dynamo", "torch._dynamo.utils"]
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    seen = []

    @compat.without_compiler()
    def opening():
        # what torchvision, Lightning, roma, PyTorch itself and DINOv3 do
        from torch._dynamo.utils import is_compile_supported
        from torch._dynamo import OptimizedModule
        compiler = sys.modules["torch._dynamo"]
        assert not is_compile_supported("cuda") and not isinstance(compiler, OptimizedModule)
        assert compiler.disable(opening) is opening and compiler.disable(opening, True, reason="r") is opening
        assert compiler.disable(recursive=False)(opening) is opening and compiler.allow_in_graph(opening) is opening
        compiler.config.automatic_dynamic_shapes = False
        seen.append(compiler)
        raise ValueError("weights")
    for _ in range(2):
        with pytest.raises(ValueError, match="weights"):
            opening()
        assert not set(names) & set(sys.modules)
    monkeypatch.setitem(sys.modules, names[0], "the real one")
    with compat.without_compiler():
        assert sys.modules[names[0]] == "the real one" and names[1] not in sys.modules
    assert sys.modules[names[0]] == "the real one" and len(seen) == 2

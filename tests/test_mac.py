# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Setup, diagnostics and the page on a Mac. These tests run on every system: it answers as a Mac would."""
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from motion import awake, cli, doctor, models, paths, server, setup, tool_paths
from motion.backends import local, worker
from motion.models import PreparationError
from tests.test_sessions import running

HARDWARE = {"chip", "macos", "ram"}
CHECKS = HARDWARE | {"disk", "cache", "temp", "ffmpeg", "ffprobe", "blender", "models", "access", "ui", "track", "body",
                     "metal_track", "metal_body"}
OTHERS = re.compile("nvidia|cuda|vram|driver|드라이버|ドライバー|驅動", re.I)


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """What this computer says when it is asked. The tests change it."""
    says = SimpleNamespace(machine="arm64", version="15.5", asked=[], facts={
        "machdep.cpu.brand_string": "Apple M4 Pro", "hw.memsize": str(24 * paths.GIB), "sysctl.proc_translated": "0"})
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("VTA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: says.machine)
    monkeypatch.setattr(platform, "mac_ver", lambda: (says.version, ("", "", ""), says.machine))

    def run(cmd, **kwargs):
        cmd = [str(part) for part in cmd]
        says.asked.append(cmd)
        if cmd[0] == "/usr/sbin/sysctl":
            fact = says.facts.get(cmd[-1])
            return subprocess.CompletedProcess(cmd, int(fact is None), (fact or "").encode() + b"\n", b"")
        return subprocess.CompletedProcess(cmd, 0, b"V....D libx264 \nffprobe version 8.0\nVTA_BLENDER_OK\n", b"")
    monkeypatch.setattr(subprocess, "run", run)
    return says


@pytest.fixture
def ready(mac, monkeypatch):
    """A Mac on which everything is installed."""
    monkeypatch.setattr(doctor, "find_media_tool", lambda name: f"/opt/homebrew/bin/{name}")
    monkeypatch.setattr(doctor, "remaining", lambda _: 90 * paths.GIB)
    monkeypatch.setattr(models, "remaining", lambda _: 90 * paths.GIB)
    monkeypatch.setattr(models, "inventory", lambda **options: dict.fromkeys([*models.PINS["files"], *models.PINS["sources"]],
                                                                             "ready"))
    for group in paths.ENVIRONMENTS:
        python = paths.env_python(group)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
    return mac


# ---- setup -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version", ["15.0", "15.7.2", "26.1"])
def test_a_mac_with_apple_silicon_can_run_it(mac, version, capsys):
    mac.version = version
    assert setup.target() == "macos"
    assert cli.main(["setup", "--dry-run"]) == 0


@pytest.mark.parametrize("machine,version,translated,reason,korean,english", [
    ("x86_64", "15.5", None, "intel", "애플 칩", "Apple silicon"),       # an Intel Mac does not know that name
    ("x86_64", "15.5", "1", "rosetta", "Rosetta", "Rosetta"),
    ("arm64", "14.7.1", "0", "macos", "macOS 15", "macOS 15"),
    ("arm64", "", "0", "macos", "macOS 15", "macOS 15"),
])
def test_another_mac_is_told_in_one_line_what_it_needs(mac, monkeypatch, capsys, machine, version, translated, reason,
                                                       korean, english):
    mac.machine, mac.version = machine, version
    mac.facts["sysctl.proc_translated"] = translated
    with pytest.raises(PreparationError, match=f"^{reason}$"):
        setup.target()
    monkeypatch.setattr(setup.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(setup, "remaining", lambda _: 90 * paths.GIB)
    for is_korean, words in ((True, korean), (False, english)):
        monkeypatch.setattr(paths, "korean", lambda: is_korean)
        assert cli.main(["setup"]) == 2
        said = capsys.readouterr()
        assert words in said.err and said.err.count("\n") == 1 and not OTHERS.search(said.out + said.err)
    assert not any("uv" in cmd for cmd in mac.asked)              # nothing was installed


@pytest.mark.parametrize("computer,wanted", [
    ("Darwin arm64", "cpython-3.12-macos-aarch64-none"), ("Darwin x86_64", "3.12"), ("Linux x86_64", "3.12")])
def test_a_mac_does_not_start_with_a_python_for_intel(tmp_path, computer, wanted):
    shell = shutil.which("sh")
    if not shell:
        pytest.skip("no shell for this launcher")
    for name, line in (("uname", f"echo {computer}"), ("uv", 'echo "$@"')):
        program = tmp_path / name
        program.write_text(f"#!/bin/sh\n{line}\n", newline="\n")
        program.chmod(0o755)
    env = {**os.environ, "PATH": os.pathsep.join([str(tmp_path), os.path.dirname(shell)]), "VTA_HOME": str(tmp_path / "empty")}
    for word, offline in (("setup", []), ("doctor", ["--offline"])):
        done = subprocess.run([shell, str(paths.ROOT / "run.sh"), word], env=env, capture_output=True, timeout=60)
        assert done.stdout.decode().split() == ["run", *offline, "--no-project", "--python", wanted, "python", "-B", "-m",
                                                "motion", word], done.stderr


@pytest.fixture
def answers(ready, monkeypatch):
    """The processor that the Python of each environment is made for. The tests change it."""
    monkeypatch.setattr(setup, "remaining", lambda _: 90 * paths.GIB)
    monkeypatch.setattr(setup.shutil, "which", lambda _: "uv")
    answers = {str(paths.env_python(group)): "arm64" for group in paths.ENVIRONMENTS}
    others = subprocess.run

    def run(cmd, **kwargs):
        if len(cmd) == 4 and "platform.machine()" in cmd[-1]:
            answer = answers[cmd[0]]
            if isinstance(answer, OSError):
                raise answer
            return subprocess.CompletedProcess(cmd, 0, answer.encode() + b"\n", b"")
        return others(cmd, **kwargs)
    monkeypatch.setattr(subprocess, "run", run)
    return answers


@pytest.mark.parametrize("found", ["x86_64", "", OSError(86, "Bad CPU type in executable")])
def test_setup_does_not_go_on_with_a_python_for_intel(ready, answers, monkeypatch, capsys, found):
    monkeypatch.setattr(paths, "korean", lambda: False)
    assert cli.main(["setup"]) == 0                # those of an earlier setup are used again
    assert not any("venv" in cmd for cmd in ready.asked) and sum("sync" in cmd for cmd in ready.asked) == 3
    ready.asked.clear(), capsys.readouterr()
    for group in ("track", "body"):
        answers[str(paths.env_python(group))] = found
    for korean, words in ((True, "애플 칩용이 아니에요"), (False, "not for Apple silicon")):
        monkeypatch.setattr(paths, "korean", lambda: korean)
        assert cli.main(["setup"]) == 2
        said = capsys.readouterr()
        assert words in said.err and said.err.count("\n") == 1
        assert [Path(line.split("  ")[1]) for line in said.out.splitlines()[-2:]] == [
            paths.home() / "env" / group for group in ("track", "body")]
    assert not any(cmd[0] == "uv" for cmd in ready.asked)         # and nothing was changed
    raw = io.BytesIO()                             # in a file as well the folder comes first: the message says "above"
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="utf-8"))
    with pytest.raises(PreparationError, match="^python$"):
        setup.setup()
    assert raw.getvalue().decode().splitlines()[-1].endswith("body")
    assert all(paths.env_python(group).is_file() for group in paths.ENVIRONMENTS)


@pytest.mark.parametrize("group,options,code,synced", [
    ("track", ["--ui-only"], 0, 1), ("track", [], 2, 0), ("ui", ["--ui-only"], 2, 0)])
def test_setup_looks_only_at_the_environments_it_sets_up(ready, answers, group, options, code, synced):
    answers[str(paths.env_python(group))] = "x86_64"
    assert cli.main(["setup", *options]) == code
    assert sum("sync" in cmd for cmd in ready.asked) == synced


def test_a_mac_gets_the_versions_of_the_other_systems():
    def pins(text):
        return dict(re.findall(r"^([\w.-]+)(?:\[[\w,]+\])?==([^\s;]+)", text, re.M))

    for group, kind in (("ui", "runtime"), ("ui", "test"), ("track", "runtime"), ("body", "runtime")):
        texts = [(paths.ROOT / "env" / group / f"{system}-{kind}.txt").read_text() for system in ("linux", "macos")]
        linux, apple = map(pins, texts)
        for name in ("torch", "torchvision") if group != "ui" else ():      # for Linux by the address of a CUDA build
            assert f"/{name}-{apple.pop(name)}%2Bcu132-" in texts[0]
        assert apple.items() <= linux.items()
        assert all(name.startswith(("nvidia-", "cuda-")) or name == "triton" for name in linux.keys() - apple.keys())
        assert not re.search("nvidia|cuda|cu1", texts[1])


def test_only_a_mac_lets_the_processor_do_what_metal_cannot(monkeypatch, mac):
    assert paths.child_env()["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    for name in ("win32", "linux"):
        monkeypatch.setattr(sys, "platform", name)
        assert "PYTORCH_ENABLE_MPS_FALLBACK" not in paths.child_env()


# ---- diagnostics -------------------------------------------------------------------------------------------------
def test_a_mac_is_checked_for_what_a_mac_needs(ready, monkeypatch, capsys):
    status = doctor.diagnostics(deep=True)
    assert status["os"] == "macos" and status["gpu"] == {"name": "Apple M4 Pro", "macos": "15.5"} and status["ram"] == 24
    assert set(status["checks"]) == CHECKS and all(status["checks"].values()) and status["ready"]
    assert not OTHERS.search(json.dumps(status))
    assert not any("nvidia-smi" in cmd[0] for cmd in ready.asked)
    tried = [cmd[-3:] for cmd in ready.asked if cmd[-1] == "--gpu"]
    assert tried == [[group, "--sources", "--gpu"] for group in ("track", "body")]
    for korean in (True, False):
        monkeypatch.setattr(paths, "korean", lambda: korean)
        cli.show_status(status)
        said = capsys.readouterr().out
        assert said.startswith("Apple M4 Pro · macOS 15.5\n") and not OTHERS.search(said), said


@pytest.mark.parametrize("change,failed", [
    ({"machdep.cpu.brand_string": "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz"}, {"chip"}),
    ({"version": "14.7"}, {"macos"}),
    ({"hw.memsize": str(8 * paths.GIB)}, {"ram"}),
    ({"machdep.cpu.brand_string": None, "hw.memsize": None}, HARDWARE),      # nothing is known about it
])
def test_a_mac_that_is_not_enough_is_not_ready(ready, change, failed):
    ready.version = change.pop("version", ready.version)
    ready.facts.update(change)
    status = doctor.diagnostics(deep=True)
    assert {key for key in HARDWARE if not status["checks"][key]} == failed and not status["ready"]
    # The graphics processor is tried only on a Mac that it can work on.
    assert status["checks"]["metal_body"] is (True if failed == {"ram"} else None)
    assert server.local_backend(status) is None


def test_the_page_can_convert_on_a_mac_that_is_ready(ready, tmp_path):
    status = doctor.diagnostics()
    assert isinstance(server.local_backend(status), local.LocalBackend)
    for key in ("chip", "macos", "ram", "models", "blender"):
        assert server.local_backend({**status, "checks": {**status["checks"], key: False}}) is None
    with running(tmp_path) as api:                 # an old page may still ask for the graphics memory
        assert api.call("memory", {}) == {"gpu": status["gpu"], "checks": {}}


def test_the_page_names_every_check_in_four_languages(ready):
    status = doctor.diagnostics()
    copy = json.loads((paths.ROOT / "web/copy.json").read_text(encoding="utf-8"))
    assert len(copy) == 4
    for code, words in copy.items():
        shown = [words["terms_mac"], words["snapshot_mac"], words["one"], words["two"], words["three"], words["state"],
                 *(words[part][key] for part in ("names", "help") for key in status["checks"])]
        assert all(line.strip() for line in shown) and not OTHERS.search("\n".join(shown)), code
        for key in ("track", "body"):              # the same check as elsewhere has the same name
            assert words["names"]["metal_" + key] == words["names"]["cuda_" + key]


def test_the_page_speaks_of_the_key_and_the_memory_of_a_mac():
    script = (paths.ROOT / "web/app.js").read_text(encoding="utf-8")
    assert script.count('memory:own("memoryError")') == 2 and 't(own("pasteFile"))' in script
    for code in ("ko", "en", "ja", "zh-Hant"):
        words = json.loads((paths.ROOT / f"web/locales/{code}.json").read_text(encoding="utf-8"))
        assert "Ctrl+V" in words["pasteFile"] and words["pasteFile_mac"] == words["pasteFile"].replace("Ctrl+V", "⌘V"), code
        for word in ("GPU", "그래픽"):
            assert word not in words["memoryError_mac"], code
        assert words["memoryError_mac"] != words["memoryError"], code


# ---- the rest ----------------------------------------------------------------------------------------------------
def test_tools_are_found_where_a_mac_keeps_them(mac, monkeypatch):
    there = set()
    monkeypatch.setattr(tool_paths, "os", SimpleNamespace(name="posix", getenv=os.getenv, X_OK=os.X_OK,
                                                          access=lambda path, mode: True))
    monkeypatch.setattr(tool_paths.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "is_absolute", lambda path: True)
    monkeypatch.setattr(Path, "is_file", lambda path: path.as_posix() in there)
    app = PurePosixPath("Applications/Blender.app/Contents/MacOS/Blender")
    for name, place in [("ffmpeg", "/opt/homebrew/bin/ffmpeg"), ("ffprobe", "/usr/local/bin/ffprobe"),
                        ("blender", f"/{app}"), ("blender", (Path("~").expanduser() / app).as_posix())]:
        there.clear()
        with pytest.raises(FileNotFoundError):
            tool_paths.find_media_tool(name)
        there.add(place)
        assert Path(tool_paths.find_media_tool(name)).as_posix() == place


def test_a_mac_stays_awake_while_a_conversion_runs_and_no_longer(mac, monkeypatch):
    begun, ended = [], []

    class Popen:
        def __init__(self, cmd, **kwargs):
            begun.append(cmd)

        def terminate(self):
            ended.append("told")

        def wait(self):
            ended.append("gone")
    monkeypatch.setattr(subprocess, "Popen", Popen)
    with awake.kept():
        with awake.kept():                         # a second conversion asks for nothing more
            pass
        assert begun == [["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]] and not ended
    assert len(begun) == 1 and ended == ["told", "gone"]

    class Missing:
        def __init__(self, *args, **kwargs):
            raise FileNotFoundError
    monkeypatch.setattr(subprocess, "Popen", Missing)
    with awake.kept():                             # the conversion does without
        assert awake.request is None


def test_a_mac_counts_the_memory_of_a_program_in_bytes(monkeypatch, mac):
    monkeypatch.setattr(worker, "os", SimpleNamespace(name="posix"))
    usage = SimpleNamespace(ru_maxrss=3 * 2 ** 30)
    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: usage))
    assert worker.peak_mib() == 3072
    monkeypatch.setattr(sys, "platform", "linux")
    usage.ru_maxrss = 3 * 2 ** 20
    assert worker.peak_mib() == 3072

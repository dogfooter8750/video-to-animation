# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Exercise setup planning, offline diagnostics and the loopback HTTP contract."""
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser
import zipfile

import pytest

from motion import cli, doctor, models, paths, server, setup
from tools import check_public_tree as gate


@pytest.fixture(autouse=True)
def temporary_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("VTA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@pytest.mark.parametrize("system,budget", [("windows", 14), ("linux", 21), ("macos", 5)])
def test_setup_plans(system, budget, monkeypatch):
    monkeypatch.setattr(setup, "target", lambda: system)
    size, locks = setup.plan(False, False)
    assert size == budget
    assert set(locks) == {"ui", "track", "body"}
    test_size, test = setup.plan(True, True)
    assert test_size == 2 and set(test) == {"ui"}
    assert "pytest==" in test["ui"].read_text()
    for lock in [*locks.values(), *test.values()]:
        assert lock.name.startswith(system + "-")
        groups = lock.read_text().replace("\\\n", "").splitlines()
        packages = [line for line in groups if line.strip() and not line.startswith("#")]
        assert packages and all("--hash=sha256:" in p and ("==" in p or " @ https://" in p) for p in packages)


def test_setup_dry_run_and_shortfall_never_install(monkeypatch):
    monkeypatch.setattr(setup, "remaining", lambda _: 0)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    assert cli.main(["setup", "--dry-run"]) == 0
    assert cli.main(["setup"]) == 2


@pytest.mark.parametrize("system", ["windows", "linux", "macos"])
def test_setup_commands_and_isolation(monkeypatch, system):
    monkeypatch.setattr(setup, "target", lambda: system)
    monkeypatch.setattr(setup, "remaining", lambda _: 25 * paths.GIB)
    monkeypatch.setattr(setup.shutil, "which", lambda _: "uv")
    monkeypatch.setenv("HF_TOKEN", "ignored")
    commands = []

    def run(cmd, **kw):
        assert "HF_TOKEN" not in kw["env"]
        if cmd[1:3] == ["pip", "sync"] and system == "linux":
            assert kw["env"]["UV_CONCURRENT_DOWNLOADS"] == "2"
        assert kw["check"]
        commands.append(cmd)

    monkeypatch.setattr(subprocess, "run", run)
    setup.setup()
    assert len(commands) == 12
    for i, group in enumerate(paths.ENVIRONMENTS):
        venv, sync, check, probe = commands[i * 4:i * 4 + 4]
        version = paths.ENVIRONMENTS[group]
        assert venv[3] == (f"cpython-{version}-macos-aarch64-none" if system == "macos" else version)
        assert "--strict" in sync and "--require-hashes" in sync
        assert check[1:3] == ["pip", "check"]
        assert probe[-2:] == ["motion.probe", group]


def test_missing_native_mediapipe_library(monkeypatch, capsys):
    monkeypatch.setattr(setup, "remaining", lambda _: 25 * paths.GIB)
    monkeypatch.setattr(setup.shutil, "which", lambda _: "uv")

    def fail_probe(cmd, **kwargs):
        if "motion.probe" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr=b"OSError: libGLESv2.so.2")

    monkeypatch.setattr(subprocess, "run", fail_probe)
    assert cli.main(["setup", "--ui-only"]) == 2
    assert "libgles2" in capsys.readouterr().err


def test_gpu_selection_and_limits(monkeypatch):
    monkeypatch.setattr(doctor, "system", lambda: "linux")
    monkeypatch.setattr(doctor, "media", lambda *a: "0, A, 610.88, 7.5, 6144, 5300\n1, B, 580.72, 8.6, 6000, 4300")
    assert doctor.hardware_checks(doctor.gpu_info(), 16)["gpu"]
    assert not doctor.hardware_checks(dict(doctor.gpu_info(), capability=7.0), 16)["gpu"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    device = doctor.gpu_info()
    assert all(doctor.hardware_checks(device, 15.1).values())
    low = doctor.hardware_checks(dict(device, free=2048, driver="570.00", vram=4096), 8)
    assert not any(low[k] for k in ("free_vram", "driver", "vram", "ram"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert doctor.gpu_info() == {}
    assert not any(doctor.hardware_checks({}, 0).values())


def test_offline_diagnostics_messages(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "system", lambda: "linux")
    monkeypatch.setattr(doctor, "media", lambda *a, **kw: None)
    monkeypatch.setattr(doctor, "remaining", lambda _: 0)
    monkeypatch.setattr(models, "remaining", lambda _: 0)
    assert cli.main(["doctor", "--json", "--quick", "--frames", "90"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["ready"] and not result["checks"]["disk"]
    assert result["checks"]["cuda_body"] is None
    assert result["required_gib"] == round(paths.job_bytes(90) / paths.GIB, 2)
    copy = json.loads((paths.ROOT / "web/copy.json").read_text(encoding="utf-8"))
    assert set(copy) == {"ko", "en", "ja", "zh-Hant"}
    for obj in copy.values():
        # Beside these, what only a Mac is checked for.
        assert set(obj["names"]) == set(obj["help"]) == {*result["checks"], "chip", "macos", "metal_track", "metal_body"}


def test_launch_reports_space_for_the_smallest_job(monkeypatch):
    seen = []
    monkeypatch.setattr(server, "start", lambda status, **options: seen.append(status))
    monkeypatch.setattr(doctor, "media", lambda *a, **kw: None)
    monkeypatch.setattr(doctor, "remaining", lambda _: paths.job_bytes(1))
    monkeypatch.setattr(models, "remaining", lambda _: 0)
    assert cli.main(["start", "--no-browser"]) == 0
    assert seen[0]["checks"]["disk"] and seen[0]["required_gib"] == round(paths.job_bytes(1) / paths.GIB, 2)


def test_loopback_status_legal_files_and_source(monkeypatch):
    def request(path, method="GET", **headers):
        conn = http.client.HTTPConnection(httpd.address, timeout=10)
        try:
            conn.request(method, path, headers=headers)
            with conn.getresponse() as response:
                return response.status, response.headers, response.read()
        finally:
            conn.close()

    with server.create_server({"ready": False}) as httpd:
        assert httpd.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            code, headers, body = request("/")
            assert code == 200 and b"video-to-animation by dogfooter" in body
            assert b"https://github.com/dogfooter8750/video-to-animation" in body
            assert b"/source.zip" in body
            assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
            videos = (paths.ROOT / "docs/media").is_dir()           # not in a copy from the source ZIP
            assert json.loads(request("/status.json")[2]) == {"ready": False, "available": False, "example": videos}
            for route, (name, _) in server.ASSETS.items():
                if videos or not gate.is_media(name):
                    assert request(route)[2] == (paths.ROOT / name).read_bytes()
            assert request("/", Host="example.org")[0] == 403
            assert request("/", Origin="https://example.org")[0] == 403
            assert request("/../config.json")[0] == 404
            assert request("/source.zip?path=other")[0] == 404
            assert request("/", "POST")[0] == 501
            code, headers, body = request("/source.zip")
            assert code == 200 and headers["Content-Type"] == "application/zip"
            with zipfile.ZipFile(io.BytesIO(body)) as package:
                sources = {name: digest for name, digest in gate.manifest().items() if not gate.is_media(name)}
                assert set(package.namelist()) == set(sources) | {gate.RECORD}
                assert package.read(gate.RECORD) == gate.canonical(sources)
                assert all(package.read(name) == (paths.ROOT / name).read_bytes() for name in sources)

            def stale():
                raise ValueError()

            monkeypatch.setattr(server, "archive", stale)
            assert request("/source.zip")[0] == 409
            monkeypatch.setitem(server.ASSETS, server.EXAMPLE, ("docs/media/none.mp4", "video/mp4"))
            assert request(server.EXAMPLE)[0] == 404                # what the source ZIP leaves out
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
    with server.create_server({}) as httpd:                         # and then the screen is told not to offer it
        assert json.loads(httpd.status)["example"] is False


def test_the_terminal_speaks_the_systems_language(monkeypatch, capsys):
    hangul = re.compile("[\uac00-\ud7a3]")
    names = json.loads((paths.ROOT / "web/copy.json").read_text(encoding="utf-8"))["en"]["names"]
    status = {"gpu": None, "ram": 1, "work_gib": 1, "required_gib": 2, "cache_gib": 1, "temp_gib": 1,
              "access": "login", "checks": dict.fromkeys(names, False) | {"ffmpeg": True, "blender": None},
              "models": {"a/b": "missing", "c/d": "damaged"}}
    monkeypatch.setattr(setup, "remaining", lambda _: 0)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    monkeypatch.setattr(paths, "korean", lambda: False)
    assert cli.main(["setup", "--dry-run"]) == 0
    cli.show_status(status)
    assert cli.main(["setup"]) == 2                  # not enough space: the reason goes to stderr
    out = capsys.readouterr()
    assert out.out and out.err and not hangul.search(out.out + out.err), out
    for key, (korean, english) in cli.MESSAGES.items():
        assert hangul.search(korean) and not hangul.search(english), key
    monkeypatch.setattr(paths, "korean", lambda: True)
    assert cli.main(["setup"]) == 2
    out = capsys.readouterr()
    assert "설치용 저장 공간" in out.out and "저장 공간이 부족해요" in out.err


@pytest.mark.parametrize("lang,expected", [("ko_KR.UTF-8", True), ("en_US.UTF-8", False), ("ja_JP.UTF-8", False)])
def test_the_linux_locale_picks_the_terminal_language(monkeypatch, lang, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.delenv("LC_MESSAGES", raising=False)
    monkeypatch.setenv("LANG", lang)
    assert paths.korean() is expected


@pytest.mark.parametrize("script,lang", [("run.ps1", ""), ("run.sh", "en_US.UTF-8"), ("run.sh", "ko_KR.UTF-8")])
def test_a_missing_uv_is_named_in_one_line(tmp_path, script, lang):
    shell = shutil.which("powershell" if script == "run.ps1" else "sh")
    if not shell or (script == "run.ps1" and os.name != "nt"):
        pytest.skip("no shell for this launcher")
    bare = [os.path.dirname(shell)]                 # nothing on this PATH provides uv
    if os.name == "nt":
        bare.append(os.path.join(os.environ["SystemRoot"], "System32"))
    if sys.platform == "darwin":
        bare.append("/usr/bin")                     # sh is in /bin there, and dirname is not
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PATH", "LANG", "LC_ALL", "LC_MESSAGES")}
    env.update(PATH=os.pathsep.join(bare), VTA_HOME=str(tmp_path / "empty"), LANG=lang)
    command = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"] if script == "run.ps1" else [shell]
    for word in ("setup", "doctor"):                # both ways into uv
        done = subprocess.run([*command, str(paths.ROOT / script), word], env=env, capture_output=True, timeout=60)
        text = (done.stdout + done.stderr).decode("utf-8", "replace")
        assert done.returncode == 2, text
        assert len([line for line in text.splitlines() if line.strip()]) == 1, text
        assert "https://docs.astral.sh/uv/" in text
        if lang:
            assert ("먼저" in text) is lang.startswith("ko"), text
    raw = (paths.ROOT / "run.ps1").read_bytes()
    assert raw.isascii() or raw.startswith(b"\xef\xbb\xbf")     # Windows PowerShell reads it as UTF-8


def test_local_input_only(tmp_path):
    from motion.io import inputs_hash, write_json
    from motion.jobs import Job, JobError
    from motion.m0_input import run_input
    from motion.tool_paths import find_media_tool

    job = Job.create("synthetic")
    with pytest.raises(JobError):
        run_input(job, "https://example.org/remote", 0, 1)
    try:
        ffmpeg = find_media_tool("ffmpeg")
        find_media_tool("ffprobe")
    except FileNotFoundError:
        pytest.skip("FFmpeg is optional for setup tests")
    source = tmp_path / "local file.mp4"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=blue:s=160x120:r=30:d=1", "-c:v", "libx264", str(source)],
                   check=True, env=paths.child_env(), timeout=20)
    clip = run_input(job, source, 0, 1)
    assert clip["frames"] == 30 and "rights" not in clip
    assert run_input(job, source, 0, 1)["frames"] == 30
    # Older versions also wrote where the video came from. The steps after this one take both files for the same input.
    path = job.path("clip.json")
    same = inputs_hash([path])
    write_json(path, clip | {"rights": {"kind": "self_shot", "note": "", "confirmed": True}})
    assert inputs_hash([path]) == same


def test_a_second_start_shows_the_running_address(monkeypatch, capsys):
    monkeypatch.setattr(paths, "korean", lambda: True)
    record, seen, opened = paths.work_root() / "web-v1" / "address.txt", [], []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr(doctor, "media", lambda *a, **kw: None)
    monkeypatch.setattr(models, "remaining", lambda _: 0)

    def serve(app, *args):
        # While this server waits for requests, the person starts the tool once more.
        url = "http://" + app.address + "/"
        capsys.readouterr()
        monkeypatch.setattr(server.LocalServer, "serve_forever", lambda *a: pytest.fail("second server"))
        assert cli.main(["start"]) == 0
        seen.append((url, record.read_text(encoding="ascii"), capsys.readouterr()))
        # A record that is not a local address is never printed or opened.
        record.write_text("https://example.org/", encoding="ascii")
        assert cli.main(["start"]) == 2
        seen.append(capsys.readouterr())
        raise KeyboardInterrupt

    monkeypatch.setattr(server.LocalServer, "serve_forever", serve)
    server.start({"checks": {}}, launch=False)
    (url, written, second), tampered = seen
    assert written == url and url in second.out and opened == [url]
    assert "이미 켜져 있어요" in tampered.err and "example.org" not in tampered.out + tampered.err
    assert not record.exists()


@pytest.mark.parametrize("part,name", [(server, "print"), (webbrowser, "open")], ids=["terminal", "browser"])
def test_ctrl_c_ends_the_program_as_soon_as_its_address_is_shown(monkeypatch, part, name):
    record = paths.work_root() / "web-v1" / "address.txt"

    def stop(text, **options):
        assert text.startswith(record.read_text(encoding="ascii"))
        raise KeyboardInterrupt

    monkeypatch.setattr(webbrowser, "open", lambda url: None)               # never a real one, nor a server that waits
    monkeypatch.setattr(server.LocalServer, "serve_forever", lambda *a: None)
    monkeypatch.setattr(part, name, stop, raising=False)
    try:
        server.start({"checks": {}})
    except KeyboardInterrupt:
        pytest.fail("the program did not end by itself")
    assert not record.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows ends the worker of a program that is gone")
@pytest.mark.parametrize("name,ignored", [("SIGHUP", False), ("SIGTERM", False), ("SIGHUP", True)])
def test_a_closed_terminal_ends_the_program_as_ctrl_c_does(name, ignored):
    code = f"""
import signal
from motion import server
close = server.LocalServer.server_close
def closing(app):
    signal.raise_signal(signal.{name})                # the shell in that terminal sends it once more
    close(app)
server.LocalServer.server_close = closing
if {ignored}:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
server.start({{}}, launch=False)
print("closed")
"""
    program = subprocess.Popen([sys.executable, "-B", "-c", code], cwd=paths.ROOT, stdout=subprocess.PIPE, text=True)
    assert "Ctrl+C" in program.stdout.readline()
    program.send_signal(getattr(signal, name))
    if ignored:                                   # nohup: it is meant to go on
        with pytest.raises(subprocess.TimeoutExpired):
            program.wait(1)
        program.send_signal(signal.SIGINT)
    assert program.communicate(timeout=20)[0] == "closed\n" and program.returncode == 0


def test_start_reads_an_unchanged_model_only_once(monkeypatch, capsys):
    monkeypatch.setattr(paths, "korean", lambda: True)
    pin = {"bytes": 3, "sha256": hashlib.sha256(b"one").hexdigest()}
    monkeypatch.setitem(models.PINS, "files", {"small/model.bin": pin})
    monkeypatch.setitem(models.PINS, "sources", {})
    monkeypatch.setattr(server, "start", lambda status, **options: None)
    monkeypatch.setattr(doctor, "media", lambda *a, **kw: None)
    read, digest = [], models.digest
    monkeypatch.setattr(models, "digest", lambda path: read.append(path.name) or digest(path))
    path = models.model_root() / "small/model.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"one")

    def start():
        read.clear()
        assert cli.main(["start", "--no-browser"]) == 0
        return read == ["model.bin"], "모델 파일을 확인하고 있어요" in capsys.readouterr().out

    assert start() == (True, True)              # read and said so
    assert start() == (False, False)            # same size and time: nothing to read
    read.clear()
    assert models.inventory()["small/model.bin"] == "ready" and read == ["model.bin"]      # models, doctor
    later = path.stat().st_mtime_ns + 2_000_000_000
    path.write_bytes(b"two")
    os.utime(path, ns=(later, later))
    assert start() == (True, True)
    assert models.inventory(quick=True)["small/model.bin"] == "damaged"

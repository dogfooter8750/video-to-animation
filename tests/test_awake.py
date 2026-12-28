# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A PC that goes to sleep during a conversion. It does not really: its clocks are put forward, as they are afterwards."""
import ctypes
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from motion import awake, steps
from motion.backends import local
from test_group_sessions import GROUP, FakeGroup
from test_sessions import PICK, FakeBackend, movie, private_data, running  # noqa: F401  (movie and private_data are fixtures)
from test_steps import Talking

HOUR = 3600
WORKER = """
import json, pathlib, sys, time
control = pathlib.Path(json.load(sys.stdin)["control"])
for i in range(1, 25):
    (control / "progress.json").write_text(json.dumps({"done": i, "total": 24, "pid": 1, "step": "follow"}))
    time.sleep(.05)
(control / "result.json").write_text('{"frames": 24}')
"""


@pytest.fixture
def ahead(monkeypatch):
    """Seconds that each clock is ahead by from now on."""
    ahead = {"time": 0, "monotonic": 0}
    for name in ahead:
        clock = getattr(time, name)
        monkeypatch.setattr(time, name, lambda name=name, clock=clock: clock() + ahead[name])
    return ahead


@pytest.fixture
def follow(monkeypatch, tmp_path, ahead):
    """Runs a small program for the tracking. The PC sleeps for so many seconds when half of its frames are done."""
    popen = local.subprocess.Popen
    monkeypatch.setattr(local.subprocess, "Popen", lambda args, **options: popen(
        [sys.executable, "-B", "-c", WORKER] if args[-1] == "motion.backends.worker" else args, **options))
    monkeypatch.setattr(local, "ROOT", tmp_path)

    def run(folder, asleep, progress, cancel, timeout):
        def said(done, total, phase=None, **details):
            progress(done, total, **details)
            if done >= 12 and not ahead["monotonic"]:
                ahead.update(time=asleep, monotonic=asleep)

        return local.execute({"stage": "track", "folder": str(folder)}, said, cancel, timeout)

    return run


class Windows:
    """Takes the requests instead of the real one."""

    def __init__(self):
        self.made, self.open = 0, set()

    def ask(self):
        self.made += 1
        self.open.add(self.made)
        return self.made

    def drop(self, handle):
        self.open.remove(handle)


@pytest.fixture
def windows(monkeypatch):
    windows = Windows()
    monkeypatch.setattr(awake, "ask", windows.ask)
    monkeypatch.setattr(awake, "drop", windows.drop)
    return windows


# ---- the time asleep ---------------------------------------------------------------------------------------------
def test_a_night_asleep_does_not_use_up_the_time_a_step_may_take(tmp_path, follow):
    counts = []
    assert follow(tmp_path, 8 * HOUR, lambda done, total, **_: counts.append(done), threading.Event(), 60) == {"frames": 24}
    assert counts[-1] == 24


def test_a_program_that_hangs_is_still_ended(tmp_path, follow):
    assert follow(tmp_path, 0, lambda *a, **k: None, threading.Event(), .5) == {"error": "timeout"}


def test_the_time_asleep_is_neither_shown_nor_remembered(tmp_path, movie, follow, windows):
    """Asked to stay awake or not: someone can close the lid, and on battery Windows gives up a request after a while."""
    class Sleeper(Talking):
        def process(self, stage, folder, run, selection, progress, cancel):
            if stage == "track":
                assert follow(folder, HOUR / 2, progress, cancel, HOUR) == {"frames": 24}
            super().process(stage, folder, run, selection, progress, cancel)

    begin = time.perf_counter()                        # the only clock here that goes on as it did
    with running(tmp_path, Sleeper()) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        while (view := api.call("jobs/" + key))["state"] in ("queued", "running") and time.perf_counter() < begin + 60:
            time.sleep(.05)
        done, spent = view["progress"], time.perf_counter() - begin
        assert view["state"] == "done"
        assert done["elapsed"] <= spent and sum(s.get("seconds", 0) for s in done["steps"]) <= spent
        assert 24 * steps.runs()[0]["steps"]["follow"]["each"] <= spent       # so the next one is not expected to take as long
        assert api.call("jobs")["jobs"][0]["took"] <= spent
        assert windows.made == 2 and not windows.open                         # it was asked once more after waking up


def test_setting_the_clock_changes_nothing(tmp_path, movie, ahead):
    backend = Talking()
    backend.hold.set()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5)
        time.sleep(1.1)
        before = api.call("jobs/" + key)["progress"]
        for hours in (-9, 9):
            ahead["time"] = hours * HOUR
            after = api.call("jobs/" + key)["progress"]
            assert before["elapsed"] <= after["elapsed"] <= before["elapsed"] + 10 and after["percent"] >= before["percent"]
        backend.hold.clear()
        assert api.wait(key, "done")["progress"]["elapsed"] <= 60


# ---- staying awake -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("end", ["done", "failed", "canceled", "closed"])
def test_the_pc_stays_awake_while_a_conversion_runs_and_no_longer(tmp_path, movie, windows, end):
    backend = FakeBackend()
    backend.error = end == "failed"
    backend.hold.set()
    with running(tmp_path, backend) as api:
        key = api.create(movie)
        assert not windows.made                                   # not while a range is cut and someone is picked
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5) and len(windows.open) == 1
        if end == "canceled":
            api.call(f"jobs/{key}/cancel", {})
        elif end != "closed":
            backend.hold.clear()
        if end != "closed":
            api.wait(key, end)
            assert not windows.open
            api.call(f"jobs/{key}/preview", {"view": "clip"})     # nor while its result is watched
    assert windows.made == 1 and not windows.open


def test_several_people_are_one_conversion_and_looking_for_them_is_none(tmp_path, movie, windows):
    with running(tmp_path, FakeGroup()) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/find", {"frame": 0})
        assert not windows.made
        api.call(f"jobs/{key}/select", GROUP)
        api.wait(key, "done")
        assert windows.made == 1 and not windows.open


def test_a_conversion_runs_as_well_when_windows_refuses(tmp_path, movie, monkeypatch):
    monkeypatch.setattr(awake, "ask", lambda: None)
    with running(tmp_path, FakeBackend()) as api:
        key = api.create(movie)
        api.call(f"jobs/{key}/select", PICK)
        api.wait(key, "done")


def test_no_request_is_no_error(monkeypatch):
    def broken(name):
        raise OSError(name)

    monkeypatch.setattr(awake, "system", lambda: "windows")
    refuses = SimpleNamespace(PowerCreateRequest=lambda reason: ctypes.c_void_p(-1).value,
                              PowerSetRequest=lambda handle, kind: 0)
    for library in (broken, lambda name: SimpleNamespace(), lambda name: refuses):
        monkeypatch.setattr(ctypes, "WinDLL", library, raising=False)
        assert awake.ask() is None
    awake.drop(None)
    # Another system is not asked at all.
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: pytest.fail(name), raising=False)
    monkeypatch.setattr(awake, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(awake, "system", lambda: "linux")
    assert awake.ask() is None


@pytest.mark.skipif(os.name != "nt", reason="asks Windows")
def test_windows_takes_the_request():
    state = ctypes.c_ulong()
    with awake.kept():
        # SystemExecutionState. Another program can ask for the same, so nothing is said about before and after.
        assert ctypes.WinDLL("powrprof").CallNtPowerInformation(16, None, 0, ctypes.byref(state), 4) == 0
        assert state.value & 1

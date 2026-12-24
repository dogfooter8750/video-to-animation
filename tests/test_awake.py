# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""A PC that goes to sleep during a conversion. It does not really: its clocks are put forward, as they are afterwards."""
import sys
import threading
import time

import pytest

from motion import steps
from motion.backends import local
from test_sessions import PICK, movie, private_data, running  # noqa: F401  (movie and private_data are fixtures)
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


def test_a_night_asleep_does_not_use_up_the_time_a_step_may_take(tmp_path, follow):
    counts = []
    assert follow(tmp_path, 8 * HOUR, lambda done, total, **_: counts.append(done), threading.Event(), 60) == {"frames": 24}
    assert counts[-1] == 24


def test_a_program_that_hangs_is_still_ended(tmp_path, follow):
    assert follow(tmp_path, 0, lambda *a, **k: None, threading.Event(), .5) == {"error": "timeout"}


def test_the_time_asleep_is_neither_shown_nor_remembered(tmp_path, movie, follow):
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
        done, awake = view["progress"], time.perf_counter() - begin
        assert view["state"] == "done"
        assert done["elapsed"] <= awake and sum(s.get("seconds", 0) for s in done["steps"]) <= awake
        assert 24 * steps.runs()[0]["steps"]["follow"]["each"] <= awake       # so the next one is not expected to take as long
        assert api.call("jobs")["jobs"][0]["took"] <= awake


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

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What the programs of a conversion need is read before they start."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from motion import models, paths, probe
from motion.backends import ahead, local, worker
from tests.test_sessions import PATIENCE, FakeBackend, hold_one, movie, private_data, running  # noqa: F401


class Telling(FakeBackend):
    def __init__(self):
        super().__init__()
        self.told = []

    def ahead(self):
        self.told.append("ahead")

    def rest(self):
        self.told.append("rest")

    @contextmanager
    def quiet(self):
        self.told.append("quiet")
        yield
        self.told.append("on")


def until(what):
    end = time.monotonic() + PATIENCE
    while not what():
        assert time.monotonic() < end
        time.sleep(.01)


# ---- when something is read

def test_reading_begins_with_the_video_and_ends_with_the_job_or_the_app(tmp_path, movie):  # noqa: F811
    backend = Telling()
    with running(tmp_path, backend) as api:
        api.call("uploads", b"plain text", 415)
        assert backend.told == []
        key, cut = api.create(movie), ["ahead", "quiet", "on"]        # the cut has the disk to itself
        api.wait(key, "needs_user")
        assert backend.told == cut
        api.call(f"jobs/{key}/range", {"start": 0, "end": .5})
        api.wait(key, "needs_user")
        assert backend.told == cut + cut
        api.call(f"jobs/{key}/delete", {"confirm": True})
        assert backend.told == cut + cut + ["rest"]
        api.wait(api.create(movie), "needs_user")
        told = cut + cut + ["rest"] + cut
        assert backend.told == told
    assert set(backend.told[len(told):]) == {"rest"}


def test_a_running_conversion_has_the_disk_to_itself(tmp_path, movie):  # noqa: F811
    backend = Telling()
    with running(tmp_path, backend) as api:
        other = api.create(movie)
        key = hold_one(api, backend, movie)
        backend.told.clear()
        api.call(f"jobs/{other}/delete", {"confirm": True})
        api.wait(api.create(movie), "needs_user")
        assert backend.told == ["quiet", "on"]         # nothing for another one, and a pause for the person who waits
        backend.hold.clear()
        api.wait(key, "done")


def test_a_backend_need_not_read_ahead(tmp_path, movie):  # noqa: F811
    with running(tmp_path, FakeBackend()) as api:
        api.call(f"jobs/{api.create(movie)}/delete", {"confirm": True})


@pytest.mark.parametrize("stage, wanted", [
    ("track", ["track", "body"]), ("people", ["track", "body"]), ("convert", ["body", "rest"])])
def test_each_model_program_gives_way_to_the_next(tmp_path, monkeypatch, stage, wanted):
    told = []

    def execute(request, progress, cancel, timeout):
        if progress is not None:
            for done in (1, 2, 3):
                progress(done, 3, step="follow")
        return {}

    monkeypatch.setattr(local, "execute", execute)
    monkeypatch.setattr(local, "gpu_info", dict)
    backend = local.LocalBackend()
    backend.reader = SimpleNamespace(start=told.append, stop=lambda: told.append("rest"),
                                     pause=lambda: told.append("pause") or nullcontext())
    seen, cancel = [], threading.Event()
    backend.process(stage, tmp_path, "run", {"frame": 0}, lambda *a, **k: seen.append(a), cancel)
    assert told == wanted and (3, 3, None) in seen
    cancel.set()
    backend.process(stage, tmp_path, "run", {"frame": 0}, lambda *a, **k: None, cancel)
    assert told == wanted + ["rest"]
    backend.process("find", tmp_path, "run", {"frame": 0}, None, cancel)      # ended by a new cut, and the reading goes on
    assert told == wanted + ["rest", "pause"]


# ---- what is read

@pytest.fixture
def files(tmp_path, monkeypatch):
    """A data folder with one code file, two parts of a library and the weights of small models."""
    folder = tmp_path / "home"
    root = folder / "models" / paths.VERSION
    (root / "sources/sam2").mkdir(parents=True)
    (root / "sam2").mkdir()
    (root / "sources/sam2/a.py").write_bytes(b"source")
    (root / "sam2/weights.pt").write_bytes(b"w" * 25)
    (folder / "code.py").write_bytes(b"code")
    (folder / "big.dll").write_bytes(bytes(range(100)))
    monkeypatch.setitem(ahead.PINS, "sources", {"sam2": {"files": {"a.py": ""}}, "sam-3d-body": {"files": {}},
                                                "dinov3": {"files": {}}})
    (root / "mediapipe").mkdir()
    (root / "mediapipe/pose.task").write_bytes(b"pose")
    (root / models.BODY).mkdir()
    (root / models.BODY / "body.pt").write_bytes(b"b" * 6)
    monkeypatch.setitem(ahead.PINS, "files", {"sam2/weights.pt": {"bytes": 25}, "other/x.pt": {"bytes": 9},
                                              "mediapipe/pose.task": {"bytes": 4}, models.BODY + "/body.pt": {"bytes": 6}})
    monkeypatch.setattr(ahead, "PART", 10)
    monkeypatch.setattr(ahead, "TOGETHER", 1)
    models.atomic_json(ahead.record("track"), {"files": [str(folder / "code.py"), str(folder / "gone.py")],
                                               "libraries": [[str(folder / "big.dll"), [[8, 4], [40, 12]]]]})
    seen, opened = [], ahead.touch

    def touch(path, start, size):
        opened(path, start, size)
        seen.append((path.name, start, size))
    monkeypatch.setattr(ahead, "touch", touch)
    monkeypatch.setattr(ahead, "room", lambda: 2 ** 40)
    return seen


ALL = [("code.py", 0, 0), ("a.py", 0, 0), ("big.dll", 8, 4), ("big.dll", 40, 10), ("big.dll", 50, 2),
       ("weights.pt", 0, 10), ("weights.pt", 10, 10), ("weights.pt", 20, 5)]
SCREEN, BODY = [("pose.task", 0, 4)], [("body.pt", 0, 6)]


def fetch(group):
    free = threading.Event()
    free.set()
    ahead.fetch(ahead.wanted(group), threading.Event(), free)


def test_code_first_then_the_used_parts_of_libraries_then_the_weights(files):
    fetch("track")                                     # a file that is gone is passed over
    assert files == ALL


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"files": [1], "libraries": []}', '{"files": [], "libraries": [["x"]]}'])
def test_before_the_first_conversion_or_with_a_broken_record_the_models_are_read(files, text):
    ahead.record("track").write_text(text, encoding="utf-8")
    fetch("track")
    assert files == [part for part in ALL if part[0] in ("a.py", "weights.pt")]


def test_nothing_is_read_that_would_leave_other_programs_short_of_memory(files, monkeypatch):
    track = sum(size for _, _, size in ALL)
    for room, read in [(4, []), (4 + track, SCREEN), (4 + track + 6, SCREEN + ALL), (4 + track + 7, SCREEN + ALL + BODY)]:
        monkeypatch.setattr(ahead, "room", lambda: ahead.SPARE + room)
        ahead.Reader().run("video", threading.Event())
        assert files == read                           # what two models need, only when there is room for both
        files.clear()
    rooms = iter([ahead.SPARE + 1] * 4)                # one before each file
    monkeypatch.setattr(ahead, "room", lambda: next(rooms, ahead.SPARE))      # another program takes memory meanwhile
    fetch("track")
    assert files == ALL[:3]


def test_the_free_memory_of_this_system_is_known(monkeypatch):
    if sys.platform != "darwin":
        assert 2 ** 26 < ahead.room() < 2 ** 50
    monkeypatch.setattr(sys, "platform", "darwin")
    assert ahead.room() == 0                           # a Mac: nothing is read ahead


def test_reading_stops_at_once_and_never_twice_for_the_same(files, monkeypatch):
    hold, entered = threading.Event(), []
    real = ahead.touch

    def slow(path, start, size):
        entered.append(path.name)
        assert hold.wait(PATIENCE)
        real(path, start, size)
    monkeypatch.setattr(ahead, "touch", slow)
    reader = ahead.Reader()
    reader.start("video")
    first = reader.thread
    until(lambda: entered)
    reader.start("video")
    assert reader.thread is first
    reader.stop()
    hold.set()
    first.join(PATIENCE)
    assert files == SCREEN                             # the file that it was at, and no other
    files.clear()
    reader.start("video")
    reader.thread.join(PATIENCE)
    assert files == SCREEN + ALL + BODY                # what someone may be waiting for comes first
    files.clear()
    reader.start("track")
    reader.thread.join(PATIENCE)
    assert files == SCREEN + ALL                       # nothing for the next model while this one is opened
    monkeypatch.setattr(ahead, "wanted", lambda group: 1 / 0)
    reader.start("track")                              # what goes wrong here is not a conversion's trouble
    reader.thread.join(PATIENCE)
    assert not reader.thread.is_alive()


def test_reading_holds_while_someone_waits_for_a_step(files):
    reader = ahead.Reader()
    with reader.pause():
        with reader.pause():
            reader.start("body")
        reader.thread.join(.2)
        assert reader.thread.is_alive() and files == []
    reader.thread.join(PATIENCE)
    assert files == SCREEN + BODY
    with pytest.raises(ValueError), reader.pause():
        raise ValueError
    reader.start("body")                               # and goes on when that step has failed
    reader.thread.join(PATIENCE)
    assert files == 2 * (SCREEN + BODY)


def test_pages_that_lie_close_are_one_part():
    page = ahead.PAGE
    places = [0, page, 5 * page, 100 * page]
    assert ahead.spans(places, gap=3 * page) == [[0, 6 * page], [100 * page, page]]
    assert ahead.spans(places, gap=0) == [[0, 2 * page], [5 * page, page], [100 * page, page]]
    assert ahead.spans([]) == []


# ---- what a program writes down

def test_a_program_writes_down_its_own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ahead, "home", lambda: Path(sys.prefix))
    monkeypatch.setattr(ahead, "record", lambda group: tmp_path / f"{group}.json")
    ahead.note("track")
    data = json.loads((tmp_path / "track.json").read_text(encoding="utf-8"))
    assert str(Path(ahead.__file__).resolve()) in map(str, map(Path, data["files"]))
    assert all(Path(name).is_file() for name in data["files"] if name.endswith(".py"))
    if os.name == "nt":
        import numpy
        parts = {Path(name).name: parts for name, parts in data["libraries"]}
        core = next(name for name in parts if name.startswith("_multiarray_umath"))
        assert parts[core] and any(Path(name).is_relative_to(Path(numpy.__file__).parent) for name, _ in data["libraries"])
        for name, found in data["libraries"]:
            assert all(0 <= at < at + size for at, size in found)
            assert not found or found[-1][0] < Path(name).stat().st_size
    monkeypatch.setattr(ahead, "python_files", lambda: 1 / 0)
    ahead.note("track")                                # the conversion is done, so nothing may fail over this
    assert json.loads((tmp_path / "track.json").read_text(encoding="utf-8")) == data


@pytest.mark.parametrize("opened, result, groups", [
    ("sam2", {}, ["track"]), ("sam_3d_body", {}, ["body"]), ("mediapipe", {}, ["ui"]), (None, {}, []),
    ("sam2", {"error": "memory"}, [])])
def test_only_a_program_that_opened_its_model_writes_anything_down(tmp_path, monkeypatch, opened, result, groups):
    noted = []
    monkeypatch.setattr(ahead, "note", noted.append)
    for name in ahead.OPENS.values():
        monkeypatch.delitem(sys.modules, name, raising=False)
    if opened:
        monkeypatch.setitem(sys.modules, opened, SimpleNamespace())
    monkeypatch.setattr(worker, "run", lambda request, progress, report: report.update(result))
    monkeypatch.setattr(worker.sys, "addaudithook", lambda hook: None)
    monkeypatch.setattr(worker.sys, "stdin", SimpleNamespace(read=lambda: json.dumps({"stage": "x", "control": str(tmp_path)})))
    worker.main()
    assert noted == groups
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["peak_ram_mib"] > 1


def test_an_installation_leaves_something_to_go_by(tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(probe, "check", lambda *asked: done.append(asked))
    monkeypatch.setattr(ahead, "record", lambda group: tmp_path / group)
    monkeypatch.setattr(ahead, "note", done.append)
    probe.main("ui")
    probe.main("track", "--sources")
    assert done == [("ui", False, False), "ui", ("track", False, True), "track"]
    (tmp_path / "track").write_text("a conversion knows better")
    probe.main("track", "--gpu")
    assert done[4:] == [("track", True, False)]
    assert set(ahead.WEIGHTS) == set(ahead.SOURCES) == set(ahead.OPENS) == set(paths.ENVIRONMENTS)

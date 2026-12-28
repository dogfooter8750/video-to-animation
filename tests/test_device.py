# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The graphics processor of a program: an NVIDIA card is asked what it was always asked, and a Mac never for CUDA."""
from contextlib import nullcontext
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from motion.backends import body, compat, device, people, sam2_frames, tracking, worker
from motion.group import layout
from motion.io import write_json
from motion.jobs import Job
from test_glance import no_model  # noqa: F401  (a fixture)

MIB = 2 ** 20
STAGES = {"track": (tracking, "run"), "body": (body, "run"), "gtrack": (people, "track")}


class Full(RuntimeError):
    """torch.OutOfMemoryError"""


class Part:
    """A part of PyTorch that writes down what is called on it and what it is set to."""

    def __init__(self, log, name, **answers):
        self.__dict__.update(log=log, name=name, answers=answers)

    def __getattr__(self, key):
        answer = self.answers[key]
        if isinstance(answer, type):
            return answer

        def call(*args, **kwargs):
            self.log.append(f"{self.name}.{key}")
            return answer(*args, **kwargs)
        return call

    def __setattr__(self, key, value):
        self.log.append(f"{self.name}.{key} = {value}")


def with_an_nvidia_card(log, native=True):
    cuda = Part(log, "cuda", is_available=lambda: True, is_bf16_supported=lambda including_emulation: native,
                reset_peak_memory_stats=lambda: None, synchronize=lambda: None, max_memory_allocated=lambda: 3 * MIB,
                max_memory_reserved=lambda: 5 * MIB, OutOfMemoryError=Full)
    backends = SimpleNamespace(cudnn=Part(log, "cudnn"), cuda=SimpleNamespace(matmul=Part(log, "matmul")))
    return SimpleNamespace(cuda=cuda, backends=backends, float32="fp32", bfloat16="bf16", OutOfMemoryError=Full,
                           __version__="2.16")


class NoCuda:
    def __getattr__(self, name):
        pytest.fail(f"a Mac was asked for cuda.{name}")


class Memory:
    """That of a Mac. `looks` counts how often someone asked how much is in use."""

    def __init__(self):
        self.used, self.held, self.looks = 1, 2, threading.Semaphore(0)

    def current(self):
        self.looks.release()
        return self.used * MIB

    def set(self, used, held):
        self.used, self.held = used, held
        while self.looks.acquire(blocking=False):
            pass
        for _ in range(2):                         # the first of them may have begun before
            assert self.looks.acquire(timeout=20), "nobody looks at the memory"


def on_a_mac(log, memory, ready=True):
    mps = Part(log, "mps", synchronize=lambda: None)
    mps.__dict__.update(current_allocated_memory=memory.current, driver_allocated_memory=lambda: memory.held * MIB)
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: ready))
    return SimpleNamespace(cuda=NoCuda(), mps=mps, backends=backends, float32="fp32", bfloat16="bf16",
                           OutOfMemoryError=Full, __version__="2.16")


@pytest.fixture
def work(tmp_path, monkeypatch):
    """Run a stage with `torch` and, instead of its model, `compute`. Returns the report and what the model was given."""
    monkeypatch.setattr(compat, "torchscript", lambda torch: nullcontext())
    Job.create("motion", root=tmp_path / "pipeline", options={"weapon": "none"})

    def run(stage, torch, compute, report):
        given = []

        def model(*args):
            given.extend(args)
            return compute()
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr(*STAGES[stage], model)
        worker.run({"folder": str(tmp_path), "stage": stage}, None, report)
        return given
    return run


@pytest.mark.parametrize("stage,native,asked", [
    ("track", True, ["cuda.is_available"]),
    ("body", True, ["cuda.is_available", "cuda.is_bf16_supported"]),
    ("body", False, ["cuda.is_available", "cuda.is_bf16_supported"]),
    ("gtrack", True, ["cuda.is_available"]),
])
def test_an_nvidia_card_is_asked_the_same_in_the_same_order(monkeypatch, work, stage, native, asked):
    monkeypatch.setattr(sys, "platform", "linux")
    log, report = [], {}
    dtype = "bf16" if stage == "body" and native else "fp32"
    given = work(stage, with_an_nvidia_card(log, native), lambda: log.append("work") or {"frames": 2}, report)
    assert log == [*asked, "cudnn.fp32_precision = ieee",
                   *(["matmul.allow_bf16_reduced_precision_reduction = False"] if stage != "gtrack" else []),
                   "cuda.reset_peak_memory_stats", "work", "cuda.synchronize",
                   "cuda.max_memory_allocated", "cuda.max_memory_reserved"]
    assert report.pop("compute_s") >= 0
    assert report == {"precision": dtype, "torch": "2.16", "frames": 2, "allocated_mib": 3, "reserved_mib": 5}
    assert given[-2:] == [dtype, "cuda"]


@pytest.mark.parametrize("stage", STAGES)
def test_a_mac_computes_in_fp32_and_its_memory_is_watched(monkeypatch, work, stage):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(device.Metal, "EVERY", .001)
    log, report, memory, threads = [], {}, Memory(), threading.active_count()

    def compute():
        memory.set(700, 900)                       # for a moment in the middle of the work
        memory.set(3, 950)
        memory.set(3, 4)
        log.append("work")
        return {"frames": 2}
    given = work(stage, on_a_mac(log, memory), compute, report)
    assert log == ["work", "mps.synchronize"] and given[-2:] == ["fp32", "mps"]
    assert report.pop("compute_s") >= 0
    assert report == {"precision": "fp32", "torch": "2.16", "frames": 2, "allocated_mib": 700, "reserved_mib": 950}
    assert threading.active_count() == threads     # nobody goes on looking


def test_a_mac_without_metal_is_an_error(monkeypatch, work):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="mps"):
        work("track", on_a_mac([], Memory(), ready=False), lambda: pytest.fail("it began"), {})


@pytest.mark.parametrize("system,error,memory", [
    ("linux", Full("CUDA out of memory"), True),
    ("linux", RuntimeError("MPS backend out of memory"), False),
    ("darwin", RuntimeError("MPS backend out of memory (MPS allocated: 17.10 GiB, other allocations: 1.02 GiB)"), True),
    ("darwin", RuntimeError("Invalid buffer size: 30.10 GiB"), True),
    ("darwin", Full("out of memory"), True),
    ("darwin", RuntimeError("The size of tensor a (3) must match the size of tensor b (4)"), False),
    ("darwin", ValueError("MPS backend out of memory"), False),
])
def test_too_little_memory_is_told_apart_from_other_errors(monkeypatch, work, system, error, memory):
    monkeypatch.setattr(sys, "platform", system)
    report, torch = {}, with_an_nvidia_card([]) if system == "linux" else on_a_mac([], Memory())

    def compute():
        raise error
    with nullcontext() if memory else pytest.raises(type(error)):
        work("body", torch, compute, report)
    assert report.get("error") == ("memory" if memory else None)
    assert report["allocated_mib"] and report["reserved_mib"] and "compute_s" not in report


@pytest.mark.parametrize("name,frames,moved", [("cuda", 400, False), ("cuda", 401, True), ("mps", 401, False)])
def test_only_an_nvidia_card_moves_what_it_remembers_of_many_people(
        tmp_path, monkeypatch, no_model, name, frames, moved):  # noqa: F811
    built, torch = no_model
    built.append(None)

    def init_state(predictor, folder, **options):
        raise KeyError(options["offload_state_to_cpu"])
    monkeypatch.setattr(sam2_frames, "init_state", init_state)
    monkeypatch.setattr(people.video, "frames", lambda *a: (np.zeros((12, 16, 3), np.uint8) for _ in range(frames)))
    write_json(tmp_path / "clip.json", {"width": 16, "height": 12, "frames": frames, "rate": "30", "sha256": "0" * 64})
    write_json(layout.group_dir(tmp_path) / "prompts.json", {"frame": 0, "people": [{}] * 3})
    with pytest.raises(KeyError) as asked:
        people.track({"folder": str(tmp_path), "control": str(tmp_path)}, None, torch, "fp32", name)
    assert asked.value.args == (moved,)


def test_a_cuda_call_of_the_body_model_goes_to_the_device_in_use():
    class Base:
        def cuda(self):
            return "cuda"

    class Tensor(Base):
        def to(self, name):
            return name

    torch = SimpleNamespace(Tensor=Tensor)
    for name in ("mps", "cpu"):
        with pytest.raises(KeyError), compat.cuda_calls(torch, name):
            assert Tensor().cuda() == Tensor().cuda(non_blocking=True) == name
            raise KeyError                         # put back after an error as well
        assert Tensor().cuda() == "cuda" and "cuda" not in vars(Tensor)
    with compat.cuda_calls(torch, "cuda"):
        assert "cuda" not in vars(Tensor)          # with an NVIDIA card nothing is touched


def test_the_skeleton_is_worked_out_on_the_processor():
    class Value:
        def __init__(self, place):
            self.place = place

        def cpu(self):
            return Value("cpu")

        def to(self, name):
            return Value(name)

    def mhr(*values):
        assert [value.place for value in values] == ["cpu"] * 3
        return Value("cpu"), Value("cpu")

    head = SimpleNamespace(mhr=mhr)
    compat.on_processor(None, head, "mps")
    assert [value.place for value in head.mhr(Value("mps"), Value("mps"), Value("mps"))] == ["mps", "mps"]

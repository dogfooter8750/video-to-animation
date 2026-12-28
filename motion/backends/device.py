# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The graphics processor that the two models run on: an NVIDIA card through CUDA, or that of a Mac through Metal.

Its name for PyTorch, the type of the numbers, waiting for it, how much memory it took at most, and whether an error means
that its memory was too small: all of this is asked here and nowhere else. The system decides which of the two it is.
"""
from __future__ import annotations

import sys
import threading


class Cuda:
    """An NVIDIA card. The calls and their order decide the numbers it gives, so they stay as they are."""

    name = "cuda"

    def __init__(self, torch):
        self.torch = torch

    def precision(self, stage):
        cuda = self.torch.cuda
        if not cuda.is_available():
            raise RuntimeError("cuda")
        # Small tracking differences can move the inclusive crop by several pixels.
        if stage == "body" and cuda.is_bf16_supported(including_emulation=False):
            return self.torch.bfloat16
        return self.torch.float32

    def check(self):
        if self.torch.cuda.get_device_capability() < (7, 5):
            raise RuntimeError("cuda")

    def begin(self, stage):
        self.torch.backends.cudnn.fp32_precision = "ieee"
        if stage != "gtrack":
            self.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.torch.cuda.reset_peak_memory_stats()

    def wait(self):
        self.torch.cuda.synchronize()

    def full(self, error):
        return isinstance(error, self.torch.cuda.OutOfMemoryError)

    def peak(self):
        cuda = self.torch.cuda
        return {"allocated_mib": round(cuda.max_memory_allocated() / 2**20, 2),
                "reserved_mib": round(cuda.max_memory_reserved() / 2**20, 2)}


class Metal:
    """The graphics processor of Apple silicon. It has no FP64, and it shares the memory of the Mac.

    `name` is another one only in tests: they compute on "cpu" what a Mac computes on its graphics processor."""

    EVERY = .05          # seconds. PyTorch keeps no maximum for it, so its memory is looked at again and again

    def __init__(self, torch, name="mps"):
        self.torch, self.name = torch, name
        self.most, self.over, self.watcher = (0, 0), threading.Event(), None

    def precision(self, stage):
        if self.name == "mps" and not self.torch.backends.mps.is_available():
            raise RuntimeError("mps")
        return self.torch.float32

    def check(self):
        pass

    def look(self):
        mps = self.torch.mps
        now = mps.current_allocated_memory(), mps.driver_allocated_memory()
        self.most = tuple(map(max, self.most, now))

    def begin(self, stage):
        if self.name != "mps":
            return
        self.look()

        def watch():
            while not self.over.wait(self.EVERY):
                self.look()
        self.watcher = threading.Thread(target=watch, daemon=True)
        self.watcher.start()

    def wait(self):
        if self.name == "mps":
            self.torch.mps.synchronize()

    def full(self, error):
        # Metal's own limit for one piece of memory has another text than the end of all of it.
        return (isinstance(error, self.torch.OutOfMemoryError) or isinstance(error, RuntimeError)
                and any(text in str(error) for text in ("MPS backend out of memory", "Invalid buffer size")))

    def peak(self):
        if self.watcher is None:
            return {}
        self.over.set()
        self.watcher.join()
        self.look()
        used, held = self.most
        return {"allocated_mib": round(used / 2**20, 2), "reserved_mib": round(held / 2**20, 2)}


def pick(torch):
    return Metal(torch) if sys.platform == "darwin" else Cuda(torch)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Short-lived checks inside the selected environment. Never import a model during setup."""
from __future__ import annotations

import importlib
import sys

from .paths import ENVIRONMENTS, PINS

REQUIRED = {
    "ui": "numpy PIL cv2 mediapipe mediapipe.tasks.python.vision",
    "track": "numpy PIL cv2 torch torchvision hydra iopath omegaconf tqdm",
    "body": ("numpy PIL cv2 torch torchvision roma einops omegaconf yacs "
             "pytorch_lightning braceexpand huggingface_hub termcolor torchmetrics"),
}


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("network unavailable")


def check(group: str, gpu=False, sources=False):
    if "%d.%d" % sys.version_info[:2] != ENVIRONMENTS[group]:
        raise RuntimeError("python version")
    for name in REQUIRED[group].split():
        importlib.import_module(name)
    if group == "ui":
        # Importing the Python API alone does not load its native tasks library.
        # In particular a missing libGLESv2 can otherwise pass setup on Linux.
        from mediapipe.tasks.python.core.mediapipe_c_bindings import load_raw_library
        load_raw_library()
        return
    if sources:
        from .models import source_dir, source_state
        keys = ["sam2"] if group == "track" else ["sam-3d-body", "dinov3"]
        for key in keys:
            path = source_dir(key)
            if source_state(path, PINS["sources"][key]) != "ready":
                raise RuntimeError("source integrity")
        # Diagnostics do not load the separately licensed body or backbone code.
        if group == "track":
            sys.path.insert(0, str(source_dir("sam2")))
            importlib.import_module("sam2")
    if gpu:
        import torch

        from .backends.worker import precision

        dtype = precision(torch, group)
        if torch.cuda.get_device_capability() < (7, 5):
            raise RuntimeError("cuda")
        value = torch.ones((16, 16), device="cuda", dtype=dtype)
        if dtype == torch.bfloat16:
            from .backends.body import bf16_linear
            result = bf16_linear(torch, value.float() + 1 / 1024, value, None)
            expected = 4100
        else:
            value = value.bfloat16().float()
            result, expected = value @ value, 4096
        if result.sum().item() != expected:
            raise RuntimeError("cuda math")
        torch.cuda.synchronize()


def main(group: str, *flags):
    check(group, "--gpu" in flags, "--sources" in flags)
    from .backends import ahead
    if not ahead.record(group).is_file():
        ahead.note(group)                # so that the first conversion after an installation has something to go by


if __name__ == "__main__":
    sys.addaudithook(offline)
    main(*sys.argv[1:])

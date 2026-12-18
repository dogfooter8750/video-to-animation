# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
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

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError("cuda")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("bf16")
        value = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
        if (value @ value).sum().item() != 4096:
            raise RuntimeError("cuda math")
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.addaudithook(offline)
    check(sys.argv[1], "--gpu" in sys.argv, "--sources" in sys.argv)

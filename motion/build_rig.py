# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Derive rest-pose data privately from the exact approved MHR asset."""
from . import mhr_table
from .models import BODY, MHR, PreparationError, atomic_json, state
from .paths import PINS, model_root, rig_file


def build():
    # Never accept a checkpoint path or URL from the command line.
    for name in (MHR, BODY + "/LICENSE"):
        if state(model_root() / name, PINS["files"][name]) != "ready":
            raise PreparationError("damaged")
    import torch
    from .backends.compat import torchscript
    from .rig import build_rig_record, zero_rest

    with torchscript(torch):
        module = torch.jit.load(str(model_root() / MHR), map_location="cpu").eval()
    positions, rotations = zero_rest(module, torch, "cpu")
    record = build_rig_record(positions, rotations,
                              {"mhr_model_sha256": PINS["files"][MHR]["sha256"],
                               "revision": PINS["files"][MHR]["revision"]})
    if record["status"] != "ok":
        raise PreparationError("rig")
    atomic_json(rig_file(), record)


if __name__ == "__main__":
    try:
        build()
    except mhr_table.JointCountError as exc:
        import sys
        print(exc, file=sys.stderr)
        sys.exit(mhr_table.COUNT_ERROR_EXIT)

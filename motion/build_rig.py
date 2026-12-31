# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Derive rest-pose data and the face privately from the exact approved MHR asset."""
import json
import operator

from . import mhr_table
from .build_face import BUFFERS, face_arrays
from .models import BODY, FACE_TABLE, MHR, PreparationError, atomic_json, digest, state
from .paths import PINS, face_file, model_root, rig_file


def build():
    # Never accept a checkpoint path or URL from the command line.
    for name in (MHR, BODY + "/LICENSE"):
        if state(model_root() / name, PINS["files"][name]) != "ready":
            raise PreparationError("damaged")
    import torch
    from .backends.compat import torchscript
    from .rig import build_rig_record, zero_rest

    with torchscript(torch):
        module = torch.jit.load(model_root() / MHR, map_location="cpu").eval()
    positions, rotations = zero_rest(module, torch, "cpu")
    record = build_rig_record(positions, rotations,
                              {"mhr_model_sha256": PINS["files"][MHR]["sha256"],
                               "revision": PINS["files"][MHR]["revision"]})
    if record["status"] != "ok":
        raise PreparationError("rig")
    atomic_json(rig_file(), record)
    try:
        buffers = {key: operator.attrgetter(name)(module).detach().cpu().numpy() for key, name in BUFFERS.items()}
    except AttributeError:
        return                          # the skeleton is good without a face. `models.generate_rig` tells what is missing
    source = {"mhr_model_sha256": PINS["files"][MHR]["sha256"], "table_sha256": digest(FACE_TABLE)}
    table = json.loads(FACE_TABLE.read_text(encoding="utf-8"))
    atomic_json(face_file(), {"schema": "mhr-face/1", "source": source, **face_arrays(buffers, table)}, indent=None)


if __name__ == "__main__":
    try:
        build()
    except mhr_table.JointCountError as exc:
        import sys
        print(exc, file=sys.stderr)
        sys.exit(mhr_table.COUNT_ERROR_EXIT)

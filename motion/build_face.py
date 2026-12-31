# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The face of the body model at the points of MediaPipe, taken on this PC from the exact approved MHR asset.

`build_rig.py` calls this with the module it has open. What comes out belongs to that model and is not distributed. Our
own part, where the points lie on it, is `mappings/face.json`.
"""
from __future__ import annotations

import numpy as np

ORIGIN = np.array([0., 157., 0.])     # between the eyes, about. The model stands on the floor
FORMS = slice(20, 40)                 # of the 45 of a body, those that shape the head
BUFFERS = {"rest": "character_torch.mesh.rest_vertices", "faces": "character_torch.mesh.faces",
           "move": "face_expressions_model.shape_vectors", "form": "character_torch.blend_shape.shape_vectors"}


def face_arrays(buffers, table):
    """`rest` [478,3], `move` [72,478,3], `form` [20,478,3] in cm and `normal` [478,3]. `buffers`: arrays by the names above."""
    rest, faces, move, form = (np.asarray(buffers[k]) for k in ("rest", "faces", "move", "form"))
    corners, shares = np.array(table["points"]["corners"]), np.array(table["points"]["shares"])[..., None]

    def at(a):
        return (a[..., corners, :].astype(np.float64) * shares).sum(-2)

    # Normals of the mesh around the points only: every triangle that has one of their corners
    wanted = np.zeros(len(rest), bool)
    wanted[corners] = True
    near = faces[wanted[faces].any(1)]
    a, b, c = (rest[near[:, j]].astype(np.float64) for j in range(3))
    flat, normal = np.cross(b - a, c - a), np.zeros((len(rest), 3))
    for j in range(3):
        np.add.at(normal, near[:, j], flat)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    normal = at(normal)
    out = {"rest": at(rest) - ORIGIN, "move": at(move), "form": at(form[FORMS]),
           "normal": normal / np.linalg.norm(normal, axis=1, keepdims=True)}
    return {k: np.round(v, 5).tolist() for k, v in out.items()}      # 1e-5 cm. About a megabyte as JSON

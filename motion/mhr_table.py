# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Shared by the standard-library launcher and the numeric workers."""
from .paths import ROOT

TABLE = ROOT / "mappings" / "mhr_skeleton.txt"
JOINT_COUNT = 127
COUNT_ERROR_EXIT = 3


class JointCountError(ValueError):
    """The pinned skeleton and model must agree before any mapping."""


def load() -> tuple[list[str], list[int]]:
    names, parents = [], []
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, index = line.split()
        parent = int(index)
        valid_parent = 0 <= parent < len(names) if names else parent == -1
        if name in names or not valid_parent:
            raise ValueError(f"Invalid MHR skeleton entry at row {len(names)}")
        names.append(name)
        parents.append(parent)
    if len(names) != JOINT_COUNT:
        raise JointCountError(f"MHR table has {len(names)} joints, expected {JOINT_COUNT}")
    return names, parents

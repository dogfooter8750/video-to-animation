# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Where a several-people job keeps its files. People are numbered from 1 for users and from 0 inside code."""
from __future__ import annotations

from pathlib import Path

# What one person's folder keeps once that person is finished. Everything else in it is an intermediate the tool deletes
# itself (masks, raw body output, the baked copies): the finished person keeps its FBX files, the solved motion for
# the stage and the records that prove them.
KEEP_FILES = ("clip.mp4", "clip.json", "motion.fbx", "inplace.fbx", "contacts.json", "face.csv", "verified.json",
              "draft.json", "terms.txt", "timings.json", "film.jsonl")
KEEP_RUN = ("m3/refined.json", "m3/refined.npz", "m3/fingers.json", "m3/fingers.npz", "m3/face.json", "m3/face.npz",
            "clip.json")


def group_dir(root: Path) -> Path:
    return root / "group"


def person_dir(root: Path, person: int) -> Path:
    return root / "people" / f"p{person + 1}"


def run_dir(folder: Path) -> Path | None:
    """The one conversion run inside a person's folder (`pipeline/<id>`), if there is exactly one."""
    base = folder / "pipeline"
    runs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
    return runs[0] if len(runs) == 1 else None

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Outlines and joints of the people, kept at forty places of a clip while it is converted.

The conversion writes them (backends/glance.py) and the server reads them, for a page that is opened later.
"""
from __future__ import annotations

import json

FILE = "film.jsonl"      # a line for each place that was passed, so the last one costs no more than the first
PLACES = 40              # spread evenly over the clip, or every frame of a shorter one


def places(n):
    count = min(n, PLACES)
    return [round(i * (n - 1) / max(1, count - 1)) for i in range(count)]


def add(folder, kind, frame, found):
    """`found` has the points of each person, or None."""
    with (folder / FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps([kind, frame, found]) + "\n")


def read(folder):
    """`(kind, frame, found)` of every place so far."""
    try:
        lines = (folder / FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        try:
            kind, frame, found = json.loads(line)
        except ValueError:                             # half of a line: it is being written, or the program was ended there
            continue
        yield kind, frame, found

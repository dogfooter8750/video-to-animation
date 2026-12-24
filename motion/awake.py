# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The time this PC was awake.

It can go to sleep in the middle of a conversion, for minutes or for a night. Nothing runs meanwhile, so that time counts
neither for what the page shows, nor for how fast this PC is, nor for how long a step may take.
"""
from __future__ import annotations

import threading
import time

ASLEEP = 30              # seconds. What looks many times a second and was away for this long has slept

lock = threading.Lock()
zero = time.time() - time.monotonic()
seen = None              # the last look, while something looks


def now():
    """Seconds like those of time.time(), without the time asleep. Setting the clock of the PC does not change them."""
    with lock:
        at = time.monotonic()
        return zero + (at if seen is None or at - seen <= ASLEEP else seen)      # just awake, and not looked yet


def look(more=True):
    """Called many times a second by what waits for a worker, with `more=False` when it stops looking.

    Windows counts the time asleep in time.monotonic() and Linux does not. A long silence means the same on both."""
    global zero, seen
    with lock:
        at = time.monotonic()
        if seen is not None and at - seen > ASLEEP:
            zero -= at - seen
        seen = at if more else None

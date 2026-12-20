# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Optional Windows process counters and a sustained slowdown detector."""
import ctypes as ct
import os


class CounterValue(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("status", ct.c_uint32), ("value", ct.c_int64)]


def shared_mib(pid):
    """Read the worker's process instances, never other applications' totals."""
    if os.name != "nt":
        return None
    query, counter = ct.c_void_p(), ct.c_void_p()
    try:
        pdh = ct.windll.pdh
        if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
            return None
        path = r"\GPU Process Memory(*)\Shared Usage"
        if pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(counter)) or pdh.PdhCollectQueryData(query):
            return None
        size, count = ct.c_uint32(), ct.c_uint32()
        args = (counter, 0x400, ct.byref(size), ct.byref(count))  # PDH_FMT_LARGE
        pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not 0 < size.value <= 4 * 1024**2:
            return None
        buf = ct.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(*args, buf) or count.value * ct.sizeof(CounterValue) > len(buf):
            return None
        rows = (CounterValue * count.value).from_buffer(buf)
        values = [r.value for r in rows if r.status in (0, 1) and r.name and r.name.startswith(f"pid_{pid}_")]
        return round(sum(values) / 2**20, 1) if values else None
    except (AttributeError, OSError, ValueError):
        return None
    finally:
        if query.value:
            pdh.PdhCloseQuery(query)


class Pressure:
    """Ignore model loading. Compare successive ten-frame windows per stage."""

    def __init__(self, baseline=None):
        self.baseline = baseline
        self.previous = None
        self.slow = 0
        self.warn = False

    def observe(self, done, now, shared):
        if shared is None or done <= 0:
            return
        if self.previous is None:
            self.previous = done, now
            return
        count = done - self.previous[0]
        if count < 10:
            return
        elapsed = (now - self.previous[1]) / count
        self.previous = done, now
        if elapsed <= .05:  # cached frames
            return
        if self.baseline is not None:
            seconds, memory = self.baseline
            if shared >= memory + 32 and elapsed >= 2 * seconds:
                self.slow += 1
                self.warn |= self.slow >= 2
                return
        self.slow = 0
        if self.baseline is None or elapsed < self.baseline[0]:
            self.baseline = elapsed, shared

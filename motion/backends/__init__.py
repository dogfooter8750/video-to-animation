# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Local pipeline stages, with a separate process for each environment."""
from contextlib import contextmanager
import threading


class FrameIssue(Exception):
    """A user-correctable problem at a zero-based frame of the normalized clip."""

    def __init__(self, reason, frame, near=None):
        self.reason, self.frame = reason, int(frame)
        self.near = near      # tracking only: frames from the picked frame to the nearest one it lost


@contextmanager
def counting(folder, pattern, total, report, every=.5):
    """Report how many pictures another program has written below `folder` so far."""
    stop = threading.Event()

    def look():
        last = 0
        while not stop.wait(every):
            try:
                count = min(total, sum(1 for _ in folder.glob(pattern)))
            except OSError:              # the folder is being cleared
                continue
            if count > last:
                last = count
                report(count)

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()

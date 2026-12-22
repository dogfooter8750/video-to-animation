# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Local pipeline stages, with a separate process for each environment."""


class FrameIssue(Exception):
    """A user-correctable problem at a zero-based frame of the normalized clip."""

    def __init__(self, reason, frame, near=None):
        self.reason, self.frame = reason, int(frame)
        self.near = near      # tracking only: frames from the picked frame to the nearest one it lost

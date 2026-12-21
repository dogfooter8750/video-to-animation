# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Several people in one clip: number them, convert one by one, put them back on one stage."""

#: The most people one run accepts. Each person is converted on their own, so time grows with the count.
MAX_PEOPLE = 9

#: One colour per person number (RGB 0..1), shared by the preview render and the web page.
PALETTE = ((0.88, 0.30, 0.32), (0.34, 0.72, 0.40), (0.96, 0.82, 0.28), (0.62, 0.44, 0.86), (0.28, 0.76, 0.86),
           (0.96, 0.56, 0.76), (0.60, 0.60, 0.62), (0.94, 0.58, 0.24), (0.64, 0.70, 0.26))

#: Warning kinds the result page lists. `stage` and `filled` come from the stage step, the rest from numbering.
KINDS = ("swap", "cross", "filled", "lost")

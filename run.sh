#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
set -eu
cd "$(dirname "$0")"
root=${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}
python="$root/env/ui/bin/python"
if [ "${1:-}" = setup ]; then
    exec uv run --no-project --python 3.12 python -B -m motion "$@"
fi
if [ -x "$python" ]; then
    exec "$python" -B -m motion "$@"
fi
exec uv run --offline --no-project --python 3.12 python -B -m motion "$@"

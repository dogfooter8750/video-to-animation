#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
set -eu
cd "$(dirname "$0")"
root=${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}
python="$root/env/ui/bin/python"
need_uv() {
    command -v uv >/dev/null 2>&1 && return 0
    case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in
        ko*) echo 'uv를 먼저 설치한 뒤 다시 실행해 주세요: https://docs.astral.sh/uv/getting-started/installation/' >&2 ;;
        *) echo 'Install uv first, then run this again: https://docs.astral.sh/uv/getting-started/installation/' >&2 ;;
    esac
    exit 2
}
# uv would also take a Python for Intel, and with it a Mac with Apple silicon looks like one with an Intel processor.
wanted() {
    case "$(uname -sm)" in
        'Darwin arm64') echo cpython-3.12-macos-aarch64-none ;;
        *) echo 3.12 ;;
    esac
}
if [ "${1:-}" = setup ]; then
    need_uv
    exec uv run --no-project --python "$(wanted)" python -B -m motion "$@"
fi
if [ -x "$python" ]; then
    exec "$python" -B -m motion "$@"
fi
need_uv
exec uv run --offline --no-project --python "$(wanted)" python -B -m motion "$@"

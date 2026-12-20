# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $root = if ($env:VTA_HOME) { $env:VTA_HOME } else { Join-Path $env:LOCALAPPDATA 'video-to-animation' }
    $python = Join-Path $root 'env/ui/Scripts/python.exe'
    if ((Test-Path -LiteralPath $python -PathType Leaf) -and $args[0] -ne 'setup') {
        & $python -B -m motion @args
    } else {
        $options = @('run', '--no-project', '--python', '3.12')
        if ($args[0] -ne 'setup') { $options += '--offline' }
        & uv @options python -B -m motion @args
    }
    $status = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $status

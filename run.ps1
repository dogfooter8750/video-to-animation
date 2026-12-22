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
        $status = $LASTEXITCODE
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        $options = @('run', '--no-project', '--python', '3.12')
        if ($args[0] -ne 'setup') { $options += '--offline' }
        & uv @options python -B -m motion @args
        $status = $LASTEXITCODE
    } else {
        $message = if ((Get-UICulture).TwoLetterISOLanguageName -eq 'ko') {
            'uv를 먼저 설치한 뒤 다시 실행해 주세요: https://docs.astral.sh/uv/getting-started/installation/'
        } else {
            'Install uv first, then run this again: https://docs.astral.sh/uv/getting-started/installation/'
        }
        [Console]::Error.WriteLine($message)
        $status = 2
    }
} finally {
    Pop-Location
}
exit $status

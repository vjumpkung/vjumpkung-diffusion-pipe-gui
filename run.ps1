# Launch Diffusion Pipe GUI on Windows for browser or pywebview use.
#
#   .\run.ps1               open the pywebview window
#   .\run.ps1 -Browser      open the browser UI
#   .\run.ps1 -Demo         use the clearly labelled simulation runtime
#
# Real DeepSpeed training is not supported natively on Windows. Use WSL 2, Linux
# or the Docker image for real runs; this script can still preview configs and
# exercise the complete flow with -Demo.
param(
    [switch]$Browser,
    [switch]$Demo,
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Backend = Join-Path $Root 'backend'

if ($Demo) {
    $env:DIFFUSION_PIPE_GUI_RUNTIME = 'demo'
}
if (-not (Test-Path (Join-Path $Backend 'web\index.html'))) {
    Write-Error "The frontend build is missing. From the frontend folder run: pnpm install; pnpm build"
    exit 1
}
if (-not (Test-Path (Join-Path $Backend '.venv'))) {
    Write-Error "The backend environment is missing. Run: uv sync --extra desktop  (inside backend), then build the frontend."
    exit 1
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv was not found. Install it from https://docs.astral.sh/uv/."
    exit 1
}

Push-Location $Backend
try {
    if ($Browser) {
        $env:DIFFUSION_PIPE_GUI_PORT = "$Port"
        & uv run --extra desktop python -m app.browser
    } else {
        & uv run --extra desktop python -m app.desktop
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

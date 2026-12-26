#!/usr/bin/env bash
# Launch Diffusion Pipe GUI locally.
#
#   bash run.sh                 desktop window via pywebview
#   bash run.sh --browser       browser UI (prints the URL; opens a tab when possible)
#   bash run.sh --demo          use the clearly labelled simulation runtime
#   bash run.sh --port 8123     preferred port for --browser (falls back if taken)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="desktop"
PORT_VALUE="${DIFFUSION_PIPE_GUI_PORT:-8000}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --browser)
            MODE="browser"
            shift
            ;;
        --demo)
            export DIFFUSION_PIPE_GUI_RUNTIME="demo"
            shift
            ;;
        --port)
            if [[ $# -lt 2 ]]; then
                echo "--port needs a value" >&2
                exit 2
            fi
            PORT_VALUE="$2"
            shift 2
            ;;
        --help|-h)
            sed -n '1,10p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (try --help)" >&2
            exit 2
            ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "uv was not found. Run 'bash scripts/install.sh' first, or install uv from https://docs.astral.sh/uv/." >&2
    exit 1
fi
if [[ ! -f "${ROOT}/backend/web/index.html" ]]; then
    echo "The frontend build is missing. Run: pnpm --dir \"${ROOT}/frontend\" install && pnpm --dir \"${ROOT}/frontend\" build" >&2
    exit 1
fi
if [[ ! -x "${ROOT}/backend/.venv/bin/python" && ! -f "${ROOT}/backend/.venv/Scripts/python.exe" ]]; then
    echo "The backend environment is missing. Run 'bash scripts/install.sh' first." >&2
    exit 1
fi

cd "${ROOT}/backend"
if [[ "${MODE}" == "browser" ]]; then
    export DIFFUSION_PIPE_GUI_PORT="${PORT_VALUE}"
    exec uv run --extra desktop python -m app.browser
fi
exec uv run --extra desktop python -m app.desktop

#!/usr/bin/env bash
# Container entrypoint for Diffusion Pipe GUI.
#
# Password policy: when no password is supplied, a random one is generated and
# printed to the container log. DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1 is an explicit
# opt-out for an isolated, trusted network. There is no fixed default password.
set -euo pipefail

APP_PYTHON="/opt/app/backend/.venv/bin/python"
APP_UVICORN="/opt/app/backend/.venv/bin/uvicorn"
RUNTIME="${DIFFUSION_PIPE_GUI_RUNTIME:-deepspeed}"
export DIFFUSION_PIPE_GUI_RUNTIME="${RUNTIME}"

if [[ "${RUNTIME}" == "demo" ]]; then
    echo "[diffusion-pipe-gui] Demo runtime is ON: jobs run the simulator and outputs are labelled SIMULATION ONLY."
elif [[ "${RUNTIME}" == "deepspeed" ]]; then
    DP_DIR="${DIFFUSION_PIPE_GUI_DP_DIR:-/opt/diffusion-pipe}"
    if [[ ! -f "${DP_DIR}/train.py" ]]; then
        echo "[diffusion-pipe-gui] ERROR: ${DP_DIR}/train.py was not found. The upstream diffusion-pipe checkout is missing." >&2
        exit 1
    fi
else
    echo "[diffusion-pipe-gui] ERROR: DIFFUSION_PIPE_GUI_RUNTIME must be 'deepspeed' or 'demo'." >&2
    exit 1
fi

if [[ -z "${DIFFUSION_PIPE_GUI_PASSWORD:-}" && "${DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH:-0}" != "1" ]]; then
    GENERATED_PASSWORD="$("${APP_PYTHON}" -c 'import secrets; print(secrets.token_urlsafe(15))')"
    export DIFFUSION_PIPE_GUI_PASSWORD="${GENERATED_PASSWORD}"
    echo "[diffusion-pipe-gui] Generated a GUI password for this container start:"
    echo "[diffusion-pipe-gui] GUI password: ${DIFFUSION_PIPE_GUI_PASSWORD}"
    echo "[diffusion-pipe-gui] This password is printed once per start. Set DIFFUSION_PIPE_GUI_PASSWORD to choose your own."
elif [[ -z "${DIFFUSION_PIPE_GUI_PASSWORD:-}" && "${DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH:-0}" == "1" ]]; then
    echo "[diffusion-pipe-gui] WARNING: password protection is disabled because DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1."
    unset DIFFUSION_PIPE_GUI_PASSWORD
else
    echo "[diffusion-pipe-gui] Password protection is enabled from DIFFUSION_PIPE_GUI_PASSWORD."
fi

WORKSPACE="${DIFFUSION_PIPE_GUI_WORKSPACE_ROOT:-/workspace}"
mkdir -p "${WORKSPACE}/datasets/library" "${WORKSPACE}/training_runs" "${DIFFUSION_PIPE_GUI_DATA_ROOT:-${WORKSPACE}/.diffusion-pipe-gui}/jobs"

echo "[diffusion-pipe-gui] Runtime: ${RUNTIME}"
echo "[diffusion-pipe-gui] Workspace: ${WORKSPACE}"
echo "[diffusion-pipe-gui] Listening on 0.0.0.0:${PORT:-8000} (one worker; the queue lives in this process)."

exec "${APP_UVICORN}" app.main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers 1

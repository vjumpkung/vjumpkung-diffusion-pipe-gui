#!/usr/bin/env bash
# Container entrypoint for Diffusion Pipe GUI and JupyterLab.
#
# Password policy: when no password is supplied, a random one is generated and
# printed to the container log. DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1 is an explicit
# opt-out for an isolated, trusted network. There is no fixed default password.
# JupyterLab token policy: when JUPYTER_TOKEN is unset, a random token is
# generated for each start and printed once to the container log.
set -euo pipefail

APP_PYTHON="/opt/app/backend/.venv/bin/python"
APP_UVICORN="/opt/app/backend/.venv/bin/uvicorn"
JUPYTER_BIN="/opt/diffusion-pipe/.venv/bin/jupyter"
RUNTIME="${DIFFUSION_PIPE_GUI_RUNTIME:-deepspeed}"
JUPYTER_PORT="${JUPYTER_PORT:-8888}"
export DIFFUSION_PIPE_GUI_RUNTIME="${RUNTIME}"

if [[ ! -x "${JUPYTER_BIN}" ]]; then
    echo "[diffusion-pipe-gui] ERROR: JupyterLab is missing at ${JUPYTER_BIN}." >&2
    exit 1
fi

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
    echo "[diffusion-pipe-gui] API and MCP clients send it as: Authorization: Bearer <password>"
    echo "[diffusion-pipe-gui] This password is printed once per start. Set DIFFUSION_PIPE_GUI_PASSWORD to choose your own."
elif [[ -z "${DIFFUSION_PIPE_GUI_PASSWORD:-}" && "${DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH:-0}" == "1" ]]; then
    echo "[diffusion-pipe-gui] WARNING: password protection is disabled because DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1."
    unset DIFFUSION_PIPE_GUI_PASSWORD
else
    echo "[diffusion-pipe-gui] Password protection is enabled from DIFFUSION_PIPE_GUI_PASSWORD."
fi

if [[ -z "${JUPYTER_TOKEN:-}" ]]; then
    JUPYTER_TOKEN="$("${APP_PYTHON}" -c 'import secrets; print(secrets.token_urlsafe(24))')"
    export JUPYTER_TOKEN
    echo "[diffusion-pipe-gui] Generated a JupyterLab token for this container start:"
    echo "[diffusion-pipe-gui] JupyterLab token: ${JUPYTER_TOKEN}"
else
    echo "[diffusion-pipe-gui] JupyterLab token protection is enabled from JUPYTER_TOKEN."
fi

WORKSPACE="${DIFFUSION_PIPE_GUI_WORKSPACE_ROOT:-/workspace}"
mkdir -p "${WORKSPACE}/datasets/library" "${WORKSPACE}/training_runs" "${DIFFUSION_PIPE_GUI_DATA_ROOT:-${WORKSPACE}/.diffusion-pipe-gui}/jobs"

JUPYTER_PID=""
cleanup() {
    if [[ -n "${JUPYTER_PID}" ]] && kill -0 "${JUPYTER_PID}" 2>/dev/null; then
        kill "${JUPYTER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "[diffusion-pipe-gui] Starting JupyterLab on 0.0.0.0:${JUPYTER_PORT} with workspace ${WORKSPACE}."
"${JUPYTER_BIN}" lab \
    --no-browser \
    --allow-root \
    --ip=0.0.0.0 \
    --port="${JUPYTER_PORT}" \
    --port-retries=0 \
    --ServerApp.root_dir="${WORKSPACE}" &
JUPYTER_PID=$!

JUPYTER_READY=0
for _ in {1..30}; do
    if ! kill -0 "${JUPYTER_PID}" 2>/dev/null; then
        echo "[diffusion-pipe-gui] ERROR: JupyterLab exited during startup. See the log above." >&2
        exit 1
    fi
    if (echo > "/dev/tcp/127.0.0.1/${JUPYTER_PORT}") 2>/dev/null; then
        JUPYTER_READY=1
        break
    fi
    sleep 1
done
if [[ "${JUPYTER_READY}" != "1" ]]; then
    echo "[diffusion-pipe-gui] ERROR: JupyterLab did not listen on port ${JUPYTER_PORT} within 30 seconds." >&2
    exit 1
fi
echo "[diffusion-pipe-gui] JupyterLab ready on port ${JUPYTER_PORT}."

echo "[diffusion-pipe-gui] Runtime: ${RUNTIME}"
echo "[diffusion-pipe-gui] Workspace: ${WORKSPACE}"
echo "[diffusion-pipe-gui] Listening on 0.0.0.0:${PORT:-8000} (one worker; the queue lives in this process)."
if [[ "${DIFFUSION_PIPE_GUI_MCP:-1}" != "0" ]]; then
    echo "[diffusion-pipe-gui] MCP endpoint: http://localhost:${PORT:-8000}/api/mcp"
    if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
        echo "[diffusion-pipe-gui] Runpod MCP: https://${RUNPOD_POD_ID}-${PORT:-8000}.proxy.runpod.net/api/mcp"
    fi
fi

exec "${APP_UVICORN}" app.main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers 1

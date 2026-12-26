#!/usr/bin/env bash
# Local real-training installer for Linux and WSL 2.
#
# Installs:
#   1. this repository's FastAPI backend (+ pywebview desktop extra)
#   2. the production React build into backend/web
#   3. tdrussell/diffusion-pipe with submodules and its CUDA Python environment
#
# Native Windows cannot run DeepSpeed training. Use WSL 2, Linux, or the Docker
# image on a cloud GPU. Optional environment overrides:
#   DP_REPO, INSTALL_FLASH_ATTN=1, TORCH_VERSION, TORCHVISION_VERSION,
#   TORCHAUDIO_VERSION, TORCH_INDEX_URL.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DP_REPO="${DP_REPO:-https://github.com/tdrussell/diffusion-pipe.git}"
TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Real diffusion-pipe training needs Linux (or WSL 2)." >&2
    echo "On Windows, install the GUI for browser/demo use from README.md, or run this script inside WSL 2." >&2
    exit 1
fi

for command in git uv node pnpm; do
    if ! command -v "${command}" >/dev/null 2>&1; then
        echo "Missing required command: ${command}" >&2
        echo "Install git, uv, Node.js 24+ and pnpm, then run this script again." >&2
        exit 1
    fi
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Warning: nvidia-smi is not available. The GUI will still install, but real training needs an NVIDIA driver/CUDA GPU." >&2
else
    echo "==> GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
fi

echo "==> Installing the GUI backend"
uv sync --project "${ROOT}/backend" --dev --extra desktop

echo "==> Installing frontend dependencies and building the SPA"
pnpm --dir "${ROOT}/frontend" install --frozen-lockfile
pnpm --dir "${ROOT}/frontend" build

DP_DIR="${ROOT}/diffusion-pipe"
if [[ ! -d "${DP_DIR}/.git" ]]; then
    echo "==> Cloning diffusion-pipe into ${DP_DIR}"
    git clone --recurse-submodules "${DP_REPO}" "${DP_DIR}"
else
    echo "==> Updating diffusion-pipe submodules"
    git -C "${DP_DIR}" submodule update --init --recursive
fi

echo "==> Creating the diffusion-pipe Python 3.12 environment"
uv venv --python 3.12 "${DP_DIR}/.venv"
DP_PYTHON="${DP_DIR}/.venv/bin/python"

echo "==> Installing PyTorch ${TORCH_VERSION} (${TORCH_INDEX_URL})"
uv pip install --python "${DP_PYTHON}" \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" \
    --index-url "${TORCH_INDEX_URL}"

echo "==> Installing diffusion-pipe requirements"
uv pip install --python "${DP_PYTHON}" -r "${DP_DIR}/requirements.txt"

if [[ "${INSTALL_FLASH_ATTN:-0}" == "1" ]]; then
    echo "==> Installing optional Flash Attention (compiles against the installed PyTorch)"
    uv pip install --python "${DP_PYTHON}" flash-attn --no-build-isolation
fi

echo
echo "Installation complete."
echo "  Desktop window:  bash \"${ROOT}/run.sh\""
echo "  Browser UI:      bash \"${ROOT}/run.sh\" --browser"
echo "  Demo simulation: bash \"${ROOT}/run.sh\" --browser --demo"
echo "  Upstream commit: $(git -C "${DP_DIR}" rev-parse --short HEAD)"

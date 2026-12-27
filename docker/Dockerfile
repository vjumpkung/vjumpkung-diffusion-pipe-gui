# syntax=docker/dockerfile:1
#
# Diffusion Pipe GUI — cloud GPU image for RunPod, Vast.ai and any Docker host
# with an NVIDIA GPU. Build from the repository root:
#
#   docker build -f docker/Dockerfile -t diffusion-pipe-gui:latest .
#
# Optional build args:
#   INSTALL_FLASH_ATTN=0     omit the prebuilt Flash Attention wheel (installed by default)
#   DP_SHA=<git commit>      pin a different upstream diffusion-pipe commit
#   JUPYTERLAB_VERSION=4.7.0  pin a different JupyterLab release

###############################################################################
# Stage 1: build the React SPA into /src/backend/web
###############################################################################
FROM node:24-slim AS web

WORKDIR /src/frontend
RUN npm install -g pnpm@12.31.0
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
# Vite writes to ../backend/web, which resolves to /src/backend/web here.
RUN pnpm build

###############################################################################
# Stage 2: CUDA + Python runtime with diffusion-pipe, DeepSpeed, JupyterLab and FastAPI
###############################################################################
# The devel image includes nvcc for DeepSpeed kernels. Flash Attention is
# installed from a prebuilt wheel and does not need nvcc.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git curl ca-certificates tini procps libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /usr/local/bin/
RUN uv python install 3.12

# --- PyTorch cu130 layer. Kept independent of the upstream checkout so moving
# --- diffusion-pipe commits does not re-download the CUDA wheels.
ARG TORCH_VERSION=2.9.0
ARG TORCHVISION_VERSION=0.24.0
ARG TORCHAUDIO_VERSION=2.9.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
RUN uv venv --python 3.12 /opt/diffusion-pipe/.venv \
    && uv pip install --python /opt/diffusion-pipe/.venv/bin/python \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        --index-url "${TORCH_INDEX_URL}" \
    && /opt/diffusion-pipe/.venv/bin/python -c \
        "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda); sys.exit(0 if torch.version.cuda else 1)"

# --- Upstream diffusion-pipe at a pinned commit, including its submodules.
ARG DP_REPO=https://github.com/tdrussell/diffusion-pipe.git
ARG DP_SHA=fa36dccb1c5cd0b9f70303a63d1670809b1fff2c
RUN git init /opt/diffusion-pipe \
    && git -C /opt/diffusion-pipe remote add origin "${DP_REPO}" \
    && git -C /opt/diffusion-pipe fetch --depth 1 origin "${DP_SHA}" \
    && git -C /opt/diffusion-pipe checkout --detach FETCH_HEAD \
    && git -C /opt/diffusion-pipe submodule update --init --recursive --depth 1

WORKDIR /opt/diffusion-pipe
RUN uv pip install --python /opt/diffusion-pipe/.venv/bin/python -r requirements.txt

# JupyterLab shares the training venv so notebooks can import PyTorch and
# diffusion-pipe dependencies. Install it before the Flash Attention layer so
# toggling that build arg keeps this layer cached.
ARG JUPYTERLAB_VERSION=4.7.0
RUN uv pip install --python /opt/diffusion-pipe/.venv/bin/python \
        "jupyterlab==${JUPYTERLAB_VERSION}" \
    && /opt/diffusion-pipe/.venv/bin/python -c \
        "import jupyterlab, torch, sys; print('jupyterlab', jupyterlab.__version__, 'torch', torch.__version__); sys.exit(0 if torch.version.cuda else 1)"

# Flash Attention 2.8.3 is installed by default from the official prebuilt
# wheel for CPython 3.12, PyTorch 2.9 + CUDA 13 on linux x86_64. The download
# is pinned to a release URL and verified against its SHA256 before install,
# so nothing is compiled and no source build is triggered. The wheel contains
# sm_80/sm_90/sm_100/sm_120 kernels: Ampere, Ada, Hopper and Blackwell. Turing
# (RTX 20 series) is not supported by Flash Attention 2.
# Opt out with --build-arg INSTALL_FLASH_ATTN=0. To switch wheels (another
# Python, torch or CUDA build), override FLASH_ATTN_VERSION along with
# FLASH_ATTN_WHEEL_URL, FLASH_ATTN_WHEEL_FILENAME and FLASH_ATTN_WHEEL_SHA256.
ARG INSTALL_FLASH_ATTN=1
ARG FLASH_ATTN_VERSION=2.8.3
ARG FLASH_ATTN_WHEEL_URL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
ARG FLASH_ATTN_WHEEL_FILENAME=flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
ARG FLASH_ATTN_WHEEL_SHA256=a4b43bd016f5d475dc34a87aa91b5a239bd0e8972c13f4fc32839b4032465d21
RUN if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then \
        WHEEL_FILE="/tmp/${FLASH_ATTN_WHEEL_FILENAME}" \
        && curl -fsSL --retry 3 -o "${WHEEL_FILE}" "${FLASH_ATTN_WHEEL_URL}" \
        && echo "${FLASH_ATTN_WHEEL_SHA256}  ${WHEEL_FILE}" | sha256sum -c - \
        && uv pip install --python /opt/diffusion-pipe/.venv/bin/python \
            --no-deps "${WHEEL_FILE}" \
        && rm -f "${WHEEL_FILE}" \
        && /opt/diffusion-pipe/.venv/bin/python -c \
            "import sys, torch, flash_attn; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda); sys.exit(0 if flash_attn.__version__ == '${FLASH_ATTN_VERSION}' and torch.__version__.startswith('${TORCH_VERSION}') and torch.version.cuda == '13.0' else 1)"; \
    else \
        echo "Skipping Flash Attention (build with --build-arg INSTALL_FLASH_ATTN=1 to include the prebuilt wheel)."; \
    fi

###############################################################################
# Stage 3: FastAPI backend and built frontend
###############################################################################
WORKDIR /opt/app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
RUN uv sync --frozen --no-dev
COPY --from=web /src/backend/web /opt/app/backend/web
COPY VERSION /opt/app/VERSION
RUN /opt/app/backend/.venv/bin/python -c "from app.main import app; print('backend import ok')"

ENV DIFFUSION_PIPE_GUI_RUNTIME=deepspeed \
    DIFFUSION_PIPE_GUI_WORKSPACE_ROOT=/workspace \
    DIFFUSION_PIPE_GUI_DATA_ROOT=/workspace/.diffusion-pipe-gui \
    DIFFUSION_PIPE_GUI_DP_DIR=/opt/diffusion-pipe \
    DIFFUSION_PIPE_GUI_DP_PYTHON=/opt/diffusion-pipe/.venv/bin/python \
    DIFFUSION_PIPE_GUI_DP_LAUNCHER=/opt/diffusion-pipe/.venv/bin/deepspeed \
    DIFFUSION_PIPE_GUI_WEB_DIR=/opt/app/backend/web \
    JUPYTER_PORT=8888 \
    HF_HOME=/workspace/.cache/huggingface

RUN mkdir -p /workspace
COPY docker/start.sh /start.sh
RUN chmod +x /start.sh

ARG GIT_REVISION=unknown
ARG APP_VERSION=0.1.0
LABEL org.opencontainers.image.title="Diffusion Pipe GUI" \
      org.opencontainers.image.description="Web GUI for tdrussell/diffusion-pipe training on local, RunPod and Vast.ai GPU hosts." \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.revision="${GIT_REVISION}"

EXPOSE 8000 8888
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/start.sh"]

# Cloud GPU deployment: Runpod, Vast.ai and Docker

The repository ships one image for NVIDIA GPU hosts. It contains the built React SPA, the FastAPI backend, JupyterLab, upstream diffusion-pipe at a pinned commit, and a Python 3.12 virtualenv with PyTorch 2.9.0 (cu130), Flash Attention 2.8.3 (prebuilt wheel), diffusion-pipe's requirements and DeepSpeed. No model weights are baked in.

The `docker` GitHub Actions workflow publishes the image to `ghcr.io/vjumpkung/vjumpkung-diffusion-pipe-gui`. You can also build it yourself and push it to any registry your GPU provider can pull from.

## What is inside the image

| Layer | Detail |
|---|---|
| Base | `nvidia/cuda:13.0.3-devel-ubuntu24.04` (devel includes `nvcc`, needed by DeepSpeed kernels; Flash Attention comes from a prebuilt wheel) |
| Frontend build stage | `node:24-slim`, pnpm 12.31.0, Vite build output copied to `/opt/app/backend/web` |
| Diffusion-pipe | `/opt/diffusion-pipe`, checked out at `fa36dccb1c5cd0b9f70303a63d1670809b1fff2c` by default, submodules initialised |
| Python for training | `/opt/diffusion-pipe/.venv` (Python 3.12), PyTorch 2.9.0+cu130 / torchvision 0.24.0 / torchaudio 2.9.0, then `requirements.txt`, JupyterLab 4.7.0 and Flash Attention 2.8.3 from the official prebuilt wheel |
| JupyterLab | Runs from the training virtualenv on port `8888`, so notebooks and terminals can import PyTorch and diffusion-pipe packages; its root is `/workspace` and it requires a token |
| Backend | `/opt/app/backend/.venv` with production dependencies; uvicorn on port `8000`, one worker |
| Entrypoint | `tini -- /start.sh`, which checks the runtime, handles GUI password and JupyterLab token generation, starts JupyterLab and execs uvicorn |
| Persistent paths | `/workspace` mounted as a volume; notebooks and terminals start there; app data at `/workspace/.diffusion-pipe-gui`; HF cache at `/workspace/.cache/huggingface` |

The image installs `ffmpeg` and common library dependencies for media and Pillow/ImageIO. Flash Attention 2.8.3 is installed by default from the official Dao-AILab prebuilt wheel `flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl` (CUDA 13.0, PyTorch 2.9, CPython 3.12, x86_64). The Dockerfile pins the release URL, saves it under that PEP 427 wheel filename, verifies the wheel's SHA256 before installing it and then imports it to assert the version, so no compiler or `nvcc` is involved. Pass `--build-arg INSTALL_FLASH_ATTN=0` to omit it.

The wheel ships kernels for `sm_80`, `sm_90`, `sm_100` and `sm_120`: Ampere (A100, A10, A30, RTX 30 series), Ada (L4, L40S, RTX 40 series), Hopper (H100/H200) and Blackwell (B200/GB200, RTX 50 series). Flash Attention 2 has no Turing (`sm_75`) kernels, so RTX 20-series GPUs can run the rest of the image but cannot use Flash Attention.

## Published image

The `docker` workflow publishes `ghcr.io/vjumpkung/vjumpkung-diffusion-pipe-gui` with the tags `:<VERSION>` and `:latest`, for `linux/amd64`, with Flash Attention 2.8.3 installed from the prebuilt wheel. It uses the Dockerfile defaults; build with `--build-arg INSTALL_FLASH_ATTN=0` if you publish your own image without it.

It runs when a push to `main` changes `VERSION`, which must be `X.Y.Z`. To force a rebuild, use **Actions → docker → Run workflow** on `main`, or `gh workflow run docker.yml --ref main`. This replaces the current version tag and `latest`.

A new GHCR package is private until its visibility is changed. Until then, hosts need registry credentials to pull it.

## Build and push

Build from the repository root:

```bash
docker build -f docker/Dockerfile -t diffusion-pipe-gui:latest .
docker tag diffusion-pipe-gui:latest <registry>/diffusion-pipe-gui:latest
docker push <registry>/diffusion-pipe-gui:latest
```

Useful build arguments:

| Argument | Default | Use |
|---|---|---|
| `JUPYTERLAB_VERSION` | `4.7.0` | Pin a different JupyterLab release in the training virtualenv |
| `INSTALL_FLASH_ATTN` | `1` | Set `0` to skip the prebuilt Flash Attention wheel |
| `FLASH_ATTN_VERSION` | `2.8.3` | Flash Attention version asserted after install; change it together with the wheel URL, filename and SHA256 |
| `FLASH_ATTN_WHEEL_URL` | Official `v2.8.3` release asset `flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl` | Point at another prebuilt wheel for a different Python, torch or CUDA build (linux x86_64 only) |
| `FLASH_ATTN_WHEEL_FILENAME` | `flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl` | Filename used for the downloaded wheel; it must be the wheel's PEP 427 name, including version, so `uv pip` accepts it. Update it with the URL, SHA256 and version whenever you switch wheels. |
| `FLASH_ATTN_WHEEL_SHA256` | `a4b43bd016f5d475dc34a87aa91b5a239bd0e8972c13f4fc32839b4032465d21` | SHA256 compared against the downloaded wheel before install; update it whenever the URL changes |
| `DP_SHA` | `fa36dccb…` | Pin a different upstream diffusion-pipe commit |
| `DP_REPO` | upstream GitHub | Build from your fork |
| `TORCH_VERSION` / `TORCHVISION_VERSION` / `TORCHAUDIO_VERSION` | `2.9.0` / `0.24.0` / `2.9.0` | Match another compatible CUDA PyTorch set |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu130` | Matching CUDA 13 PyTorch wheel index |
| `GIT_REVISION`, `APP_VERSION` | `unknown`, `0.1.0` | OCI labels for traceability |

The pinned wheel is the official [Dao-AILab `v2.8.3` release asset](https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl) (244,226,500 bytes, SHA256 `a4b43bd016f5d475dc34a87aa91b5a239bd0e8972c13f4fc32839b4032465d21`). The wheel requires `torch` and `einops`, which the training virtualenv already provides, so it is installed with `--no-deps`. The download URL percent-encodes the `+` in the wheel version, so the Dockerfile saves it under the decoded `FLASH_ATTN_WHEEL_FILENAME`; `uv pip` rejects a wheel filename without a version. Changing only `FLASH_ATTN_WHEEL_URL` fails the build at the checksum check by design: update the version, URL, filename and SHA256 together.

A full build downloads several GB of CUDA/PyTorch layers and diffusion-pipe packages; the resulting image is roughly 20 GB on disk. Run the build on a machine with a reliable connection and sufficient Docker disk space. The build checks the PyTorch CUDA wheel set, JupyterLab, the backend import and, when enabled, the Flash Attention version. On arm64 or a different PyTorch/CUDA combination, pass `INSTALL_FLASH_ATTN=0` or supply a matching wheel URL, filename and SHA256.

The base image and PyTorch index are CUDA 13.0, so the host GPU driver must support CUDA 13.0: NVIDIA Linux driver **580.65.06 or newer**. To target a different CUDA version, change the `FROM` tag together with `TORCH_INDEX_URL` and the `TORCH_*` versions in the Dockerfile (and the Flash Attention wheel, if you keep it enabled); overriding only `TORCH_INDEX_URL` produces a mismatched image.

## Runpod

The quickest way to launch on Runpod is the [Diffusion Pipe GUI Runpod template](https://console.runpod.io/hub/template/w8kr5hfo99?ref=6h6f9kga). Open it in the Runpod console, create a pod from the template, and check the GPU, `/workspace` volume, exposed ports and environment for your run. The manual checklist below covers the same configuration if you prefer to set up the pod yourself.

1. Push the image to a registry (Docker Hub, GHCR, ECR, etc.) that your Runpod account can pull from. Private registries require Runpod registry credentials.
2. Create a **GPU pod** with a GPU that fits your model and training settings. Attach a network volume mounted at `/workspace`.
3. Set the container image to `<registry>/diffusion-pipe-gui:latest`. Expose HTTP ports **8000** (GUI) and **8888** (JupyterLab).
4. Optional environment variables:
   - `HF_TOKEN` for gated Hugging Face models
   - `DIFFUSION_PIPE_GUI_PASSWORD` for a stable GUI password
   - `DIFFUSION_PIPE_GUI_MCP=0` to disable the built-in MCP endpoint (enabled by default)
   - `JUPYTER_TOKEN` for a stable JupyterLab token
   - `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1` if you terminate HTTPS directly at the app
5. Start the pod and open the proxy URLs for the GUI and JupyterLab:

   ```text
   https://<POD_ID>-8000.proxy.runpod.net
   https://<POD_ID>-8888.proxy.runpod.net/lab
   ```

6. If you did not set a GUI password or JupyterLab token, open the pod's **Logs** tab and find:

   ```text
   [diffusion-pipe-gui] GUI password: <random value>
   [diffusion-pipe-gui] JupyterLab token: <random value>
   ```

   Sign in to the GUI with the password and to JupyterLab with the token. They are regenerated on every container start.
7. Open **Settings** in the app to confirm `DeepSpeed · ready` and optionally save your `HF_TOKEN`. Open **Deploy** for the same checklist from inside the app.
8. To let an AI agent drive the pod, point an MCP client at
   `https://<POD_ID>-8000.proxy.runpod.net/api/mcp` with
   `Authorization: Bearer <GUI password>`. The endpoint uses the same password, runs in
   the same single worker and is on by default; see [MCP for AI agents](mcp.md).

Mounting `/workspace` is strongly recommended: models you download, datasets, queue state, logs, config snapshots, a saved HF token and trained outputs all live there. Without a volume, stopping or recreating the pod loses them. Use the in-app **Downloads** section (or [Training reference — Model downloads](training.md#model-downloads)) to pre-download weights into `/workspace/models`; starting a real training job with missing managed model files downloads them automatically before training begins.

## Vast.ai

1. Push the image to a registry your Vast.ai instance can pull from.
2. Create a GPU instance with that image. Choose a volume or host mount for persistent storage and mount it at `/workspace`.
3. Map container ports **8000** (GUI) and **8888** (JupyterLab) to exposed host ports (the equivalent of `-p 8000:8000 -p 8888:8888`). Vast.ai exposes the instance's HTTP URL for each port.
4. Set environment variables as for Runpod (`HF_TOKEN`, `DIFFUSION_PIPE_GUI_PASSWORD`, optional `JUPYTER_TOKEN`, `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1` and `DIFFUSION_PIPE_GUI_MCP=0`).
5. Start the instance, open the HTTP URL for port 8000 (GUI) or port 8888 (JupyterLab at `/lab`), and read the generated password and token in the instance logs if you did not supply them.

The built-in MCP endpoint is at `http://<PUBLIC_IP>:<MAPPED_PORT>/api/mcp` (same password as Bearer auth). On a plain `http://` Vast.ai port the password travels in clear text; prefer an SSH tunnel as described in [MCP for AI agents](mcp.md#the-url).

If your Vast.ai setup uses a direct HTTPS endpoint and you enable `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1`, the browser will only send the session cookie over HTTPS. Conversely, do not enable it when testing over plain `http://` on a LAN.

## Plain Docker / Docker Compose

```bash
docker run --rm --gpus all -p 8000:8000 -p 8888:8888 \
  -v diffusion-pipe-workspace:/workspace \
  -e HF_TOKEN \
  -e DIFFUSION_PIPE_GUI_PASSWORD='choose-something-strong' \
  -e JUPYTER_TOKEN='choose-a-different-strong-token' \
  -e DIFFUSION_PIPE_GUI_RUNTIME=deepspeed \
  <registry>/diffusion-pipe-gui:latest
```

Or let the entrypoint generate a password:

```bash
docker run --rm --gpus all -p 8000:8000 -p 8888:8888 \
  -v diffusion-pipe-workspace:/workspace \
  -e HF_TOKEN \
  <registry>/diffusion-pipe-gui:latest
```

Open `http://127.0.0.1:8000` with the printed GUI password, and `http://127.0.0.1:8888/lab` with the printed JupyterLab token. To use host paths instead of a named volume:

```bash
docker run --rm --gpus all -p 8000:8000 -p 8888:8888 \
  -v /srv/diffusion/models:/workspace/models:ro \
  -v /srv/diffusion/data:/workspace \
  <registry>/diffusion-pipe-gui:latest
```

A read-only models mount is fine as long as the configured output folder and datasets remain writable under `/workspace`. The app refuses output folders that overlap its managed dataset or data directories.

You can check the container runs on a non-GPU host with the labelled simulator:

```bash
docker run --rm -p 8000:8000 -p 8888:8888 \
  -e DIFFUSION_PIPE_GUI_RUNTIME=demo \
  <registry>/diffusion-pipe-gui:latest
```

This is useful for verifying the image, login, dataset uploads and queue before renting a GPU. Demo outputs are marked `SIMULATION ONLY`; no GPU is required or used.

## Runtime check and configuration

The backend resolves the runtime at startup:

- **Real (`deepspeed`)** — requires Linux, `/opt/diffusion-pipe/train.py`, the Python interpreter and the deepspeed launcher. `/start.sh` fails fast if `train.py` is missing.
- **Demo** — requires only the backend's Python interpreter; `DIFFUSION_PIPE_GUI_RUNTIME=demo` must be set explicitly.

Key container environment variables are listed in the main [README configuration table](../README.md#configuration). The Dockerfile defaults include:

```text
DIFFUSION_PIPE_GUI_RUNTIME=deepspeed
DIFFUSION_PIPE_GUI_WORKSPACE_ROOT=/workspace
DIFFUSION_PIPE_GUI_DATA_ROOT=/workspace/.diffusion-pipe-gui
DIFFUSION_PIPE_GUI_DP_DIR=/opt/diffusion-pipe
DIFFUSION_PIPE_GUI_DP_PYTHON=/opt/diffusion-pipe/.venv/bin/python
DIFFUSION_PIPE_GUI_DP_LAUNCHER=/opt/diffusion-pipe/.venv/bin/deepspeed
DIFFUSION_PIPE_GUI_WEB_DIR=/opt/app/backend/web
JUPYTER_PORT=8888
HF_HOME=/workspace/.cache/huggingface
```

`JUPYTER_TOKEN` has no default in the image. When it is unset, `/start.sh` generates a random token for that container start and prints it in the log. Set it to a different secret from `DIFFUSION_PIPE_GUI_PASSWORD` for a stable login, and override `JUPYTER_PORT` if port `8888` is not available.

The backend values are shown in the app under **Settings**. Do not include real passwords or tokens in image layers, Dockerfiles or committed compose files.

## Password and security behavior

- No password supplied and `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH` is not `1`: `/start.sh` generates a random 20-character URL-safe password, exports it for this process only and prints it to stdout. It is not written to a file.
- `DIFFUSION_PIPE_GUI_PASSWORD` set: the entrypoint leaves it in place; the GUI requires sign-in.
- `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1` and no password: the entrypoint prints a warning and unsets any empty password so the backend runs without authentication. Use only on an isolated/trusted network. This is an explicit opt-out, never a default.
- JupyterLab starts alongside the GUI on port `8888` with `/workspace` as its root. When `JUPYTER_TOKEN` is unset, `/start.sh` generates a random URL-safe token for that start and prints it to stdout. Setting `JUPYTER_TOKEN` uses your token without printing it. There is no unauthenticated mode for JupyterLab.
- JupyterLab runs as root in the container and can execute arbitrary code and modify files under `/workspace`. Protect its token like the GUI password, use a different value, and expose only the ports you need. JupyterLab and the GUI both use plain HTTP inside the container; terminate TLS at your provider or reverse proxy.
- Login sessions are in-memory, HttpOnly, SameSite=Strict cookies valid for 12 hours; restarting the container signs everyone out. Failed logins hit a global backoff after five attempts.
- The app listens on `0.0.0.0` only inside the container. Public cloud exposure is controlled by your port mapping/provider proxy. Use HTTPS (provider proxy or your own TLS termination).
- Any request with `Sec-Fetch-Site: cross-site` to `/api` is rejected; CORS is disabled. Cookies are host-only, so only expose one GUI per hostname if you run multiple instances.
- Container jobs and secrets: `DIFFUSION_PIPE_GUI_PASSWORD` is removed from child training environments. `HF_TOKEN` is inherited for real model loading and is never added to configs or logs by the backend. A token saved from Settings is written to `/workspace/.diffusion-pipe-gui/settings.json` (inside the volume) and takes precedence over the environment value; protect the workspace volume and GUI password accordingly. Do not put secrets in TOML overrides—they are rejected.

## Storage layout and backups

Inside the `/workspace` volume:

```text
workspace/
  models/                       downloaded weights (<preset_id>/<repo>/... when fetched in-app)
  datasets/library/...          managed media + captions
  training_runs/<folder>/<timestamp>/   checkpoints, adapters, TB logs, configs
  .diffusion-pipe-gui/
    datasets.json
    jobs.json
    settings.json               saved HF token (mode 0600 where supported)
    jobs/<id>/{train.toml,dataset.toml,job.log}
    tmp/
  .cache/huggingface/
```

Back up model files, dataset media, training runs and `.diffusion-pipe-gui` together if you need to preserve queue history and snapshots. A job's output downloads include the run's train/dataset configs copied into the run directory by upstream. Deleting a job in the UI removes its snapshot/log folder but leaves `training_runs/` intact.

## Updating

To move to a newer upstream diffusion-pipe revision:

1. Review upstream's supported models and release notes for config changes.
2. Update `DP_SHA` at build time (and `UPSTREAM_REFERENCE`/docs if you are changing the repo defaults).
3. Rebuild and push a new tag.
4. Check preset previews for fields that upstream renamed. You can add missing options immediately through Advanced TOML overrides.
5. Upstream sometimes changes latent caching or text embedding shapes; regenerate dataset caches (`--regenerate_cache`) after such upgrades.

For local installs, `scripts/install.sh` clones/updates via git and rebuilds the environment on re-run; use `git -C diffusion-pipe pull && git -C diffusion-pipe submodule update --init --recursive` before repeating the installer if you want to control the update.

## Troubleshooting

| Symptom | Likely cause and action |
|---|---|
| Settings shows `DeepSpeed · not ready`: missing checkout | The image or local install did not place diffusion-pipe where `DIFFUSION_PIPE_GUI_DP_DIR` points. In Docker, verify `/opt/diffusion-pipe/train.py` exists. |
| Settings shows `DeepSpeed · not ready`: native Windows/platform | Real training needs Linux. Use Docker/WSL 2/Linux. This is not a GUI bug. |
| Trainer fails with a CUDA driver error (for example "CUDA driver version is insufficient") | The CUDA 13 image needs NVIDIA Linux driver 580.65.06 or newer on the host. Update the GPU driver or run on a host with a 580+ driver; a CUDA 12.8 install (`scripts/install.sh`) is the local fallback for older drivers. |
| Flash Attention fails on an RTX 20-series (Turing) GPU (for example `no kernel image is available for execution on the device`) | The prebuilt Flash Attention 2 wheel only ships `sm_80`/`sm_90`/`sm_100`/`sm_120` kernels (Ampere and newer); importing the package can succeed, but running its kernels on Turing cannot. Use a model/preset that does not require Flash Attention, and build with `INSTALL_FLASH_ATTN=0` when targeting a 20-series host. |
| Flash Attention is missing in a self-built image | Check the build did not pass `INSTALL_FLASH_ATTN=0`. Rebuild without it, or build the wheel for your Python/torch/CUDA combination and override `FLASH_ATTN_WHEEL_URL`, `FLASH_ATTN_WHEEL_FILENAME`, `FLASH_ATTN_WHEEL_SHA256` and `FLASH_ATTN_VERSION`. |
| `Could not start the trainer` or immediate `failed` | Open Live log. Common causes: CUDA/driver mismatch, OOM, missing model files, bad upstream option, or a port conflict. Fix the cause and Retry. |
| GPU shows `—` in System resources | `nvidia-smi` is not available inside the container on this host; the app still runs. Check that the container was started with GPU access (`--gpus all` or provider GPU selection) and that the driver is installed. |
| Login cookie does not persist over direct HTTP | `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1` was set without HTTPS. Remove it or use HTTPS. Behind an HTTPS provider proxy, the browser sees HTTPS and a Secure cookie is appropriate even if the internal hop is HTTP. |
| `401` after restart | Sessions are in memory. Sign in again; password is in the startup log or your env. |
| Port 8000 not reachable | Providers only expose ports you declare. Check HTTP port `8000` on Runpod or the mapped port URL on Vast.ai; verify the container log shows uvicorn listening. |
| Port 8888 not reachable or JupyterLab rejects the token | Expose port `8888` on Runpod/Vast.ai or map `-p 8888:8888` locally. Copy the generated token from the `[diffusion-pipe-gui] JupyterLab token:` line in the startup log, or set `JUPYTER_TOKEN`. JupyterLab redacts tokens in its own startup log. |
| Container exits immediately | `/start.sh` failed its runtime or JupyterLab startup check, or a port bind failed. Inspect Docker/pod logs. |
| Login throttled (`429`) | Five failed attempts in a row trigger a global 30-second backoff. Wait for `Retry-After` and try again. |
| Out of disk | Model weights and CUDA layers are large. Expand the `/workspace` volume, prune unused runs, and remember Docker's own disk usage for the image. |

For real model-specific issues, consult upstream diffusion-pipe documentation and logs; the GUI surfaces the trainer's output and never fakes a successful real run.

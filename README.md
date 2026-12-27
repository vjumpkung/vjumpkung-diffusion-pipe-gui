<p align="center">
  <img src="frontend/public/favicon.svg" alt="Diffusion Pipe GUI logo" width="88">
</p>

<h1 align="center">Diffusion Pipe GUI</h1>

<p align="center">A calm, highlighter-notebook workspace for <a href="https://github.com/tdrussell/diffusion-pipe">tdrussell/diffusion-pipe</a> training — from dataset to checkpoint.</p>

![Diffusion Pipe GUI jobs page in the dark theme](docs/images/hero-dark.png)

Diffusion Pipe GUI is a local-first web app for configuring, queueing and watching diffusion-pipe runs. It pairs a preset-driven training form with a real dataset editor, a live command/TOML preview, a persisted single-worker queue, streamed logs, resource telemetry and collected artifacts. The same FastAPI + React application runs in a pywebview window on Linux/WSL 2, in a browser tab, or inside the Docker image on RunPod and Vast.ai.

> The screenshots show the clearly labelled **demo runtime**, which runs the built-in simulator and writes `SIMULATION ONLY` placeholders. Real training requires an NVIDIA GPU with the DeepSpeed environment described below. The app never silently falls back to simulation.

## Features

- **Thirty curated model presets** — every model on upstream's supported-models list, from SDXL and FLUX through HiDream, Cosmos-Predict2, Qwen-Image-2.1, MOSS-Image and MiniMax-H3-Image, with model-specific fields, LoRA/full fine-tune defaults and official Hugging Face download locations.
- **Model Downloads section** — every preset links to the Hugging Face repositories and files upstream expects, with a one-click background download, live progress, copyable `hf download` commands and gated-repository hints. Missing managed model files also download automatically before the first real training run.
- **Dataset workspace** — managed folders under the workspace, upload images, videos and matching `.txt` captions (files or whole folders), edit captions beside the media, and tune resolutions, aspect-ratio buckets, frame buckets, caption prefixes and shuffle settings.
- **Readiness before runs** — a live readiness checklist aggregates field errors, dataset warnings and runtime availability. Nothing enters the queue until the configuration is valid.
- **Inspectable commands** — preview the exact launcher command, generated `train.toml` and `dataset.toml`. Commands are built as argument lists and launched without a shell.
- **Persistent queue** — one job at a time, Start next, cancel with process-tree termination, retry failed/cancelled/interrupted jobs, and recover orphaned runs as interrupted after a backend restart. Each job snapshots its configs.
- **Live jobs console** — CPU/RAM and NVIDIA GPU/VRAM telemetry, step/epoch progress, auto-following ANSI-stripped logs, a training-config viewer, per-file downloads and a zip of the collected run folder.
- **Advanced TOML overrides** — add any upstream option not exposed by the form; managed paths, the adapter table, `model.type`, monitoring and secret-looking keys are rejected.
- **MCP server for AI agents.** A built-in [MCP](docs/mcp.md) endpoint (`/api/mcp`) lets Claude Code, Claude Desktop or Cursor manage datasets, download models, preview and queue training, start the queue and follow logs/outputs with 34 tools. It uses the same password and runs inside the single backend worker. On by default; `DIFFUSION_PIPE_GUI_MCP=0` turns it off.
- **Local and cloud** — pywebview desktop window, browser launcher, Dockerfile for centralised CUDA/PyTorch/DeepSpeed, and RunPod/Vast.ai deployment instructions.
- **Safe defaults** — optional password with HttpOnly SameSite=Strict sessions and global login backoff; Docker generates a random password at startup unless explicitly disabled. A saved HF token is stored locally under app data, never returned by the API and never written to job snapshots or logs. Writes are confined to the workspace.
- **Strict typed Python backend** — Pydantic v2 models with strict config, full annotations, mypy strict mode, Ruff including flake8-annotations, and a Domain-Driven Clean Architecture split.

## Screenshots

| Training (light) | Training (dark) |
|---|---|
| ![Training page in light theme](docs/images/training-light.png) | ![Training page in dark theme](docs/images/training-dark.png) |

| Dataset editor | Dataset bucket settings |
|---|---|
| ![Dataset editor with media and caption editor](docs/images/dataset-editor.png) | ![Dataset settings tab](docs/images/dataset-settings.png) |

| Live jobs (light) | Outputs (dark) |
|---|---|
| ![Training jobs page with running queue](docs/images/hero-light.png) | ![Collected outputs in dark theme](docs/images/jobs-outputs.png) |

More: [datasets library](docs/images/datasets.png) · [command preview](docs/images/training-command.png) · [jobs log](docs/images/jobs-log.png) · [deploy guide](docs/images/deploy.png) · [settings](docs/images/settings.png) · [login](docs/images/login.png) · [mobile training](docs/images/mobile-training.png)

## Supported presets

The curated presets follow upstream's [supported models documentation](https://github.com/tdrussell/diffusion-pipe/blob/main/docs/supported_models.md) at commit `fa36dccb1c5cd0b9f70303a63d1670809b1fff2c` (2026-12-10) and cover **all 30 model entries in that list**. Upstream continues to evolve; **Advanced TOML overrides** reach options and future additions beyond the form.

| Preset | Upstream `model.type` | Media | LoRA | Full fine-tune | Notable defaults |
|---|---|---|:-:|:-:|---|
| SDXL | `sdxl` | Image | Yes | Yes | Rank 16, separate UNet/text-encoder LRs, 1024 px buckets |
| FLUX.1 | `flux` | Image | Yes | Yes | Rank 32, fp8 transformer, shifted timesteps |
| LTX-Video | `ltx-video` | Video | Yes | No | Diffusers path, optional single-file checkpoint |
| HunyuanVideo | `hunyuan-video` | Video | Yes | No | ComfyUI/official components, fp8 transformer |
| Cosmos | `cosmos` | Video | Yes | No | Tentative upstream support; fixed `size_buckets`, 121-frame video |
| Lumina Image 2.0 | `lumina_2` | Image | Yes | Yes | ComfyUI components, Lumina shift |
| Wan 2.1 | `wan` | Video | Yes | Yes | T2V / I2V, `AdamW8bitKahan`, optional ComfyUI transformer / UMT5 |
| Chroma | `chroma` | Image | Yes | Yes | FLUX components + Chroma transformer, fp8 |
| HiDream | `hidream` | Image | Yes | No | HiDream-I1-Full, Llama3 4-bit default, 1024 px+, heavy VRAM |
| Stable Diffusion 3 | `sd3` | Image | Yes | No | Full Diffusers folder, tested with SD3.5 Medium/Large |
| Cosmos-Predict2 | `cosmos_predict2` | Image | Yes | Yes | T2I variants; native transformer, Wan VAE, old T5; `float8_e5m2` warned |
| OmniGen2 | `omnigen2` | Image | Yes | No | T2I only, original Diffusers folder |
| Flux Kontext | `flux` | Image | Yes | Yes | Kontext transformer or Diffusers folder; standard T2I works |
| Wan 2.2 | `wan` | Video | Yes | Yes | Explicit low/high-noise expert `transformer_path` with `min_t`/`max_t` |
| Qwen-Image | `qwen_image` | Image | Yes | Yes | Automagic, block swap 8, caching batch 8 — 24 GB friendly start |
| Qwen-Image-Edit | `qwen_image` | Image | Yes | Yes | Qwen-Image-Edit folder or base Qwen-Image + edit transformer |
| HunyuanImage-2.1 | `hunyuan_image` | Image | Yes | Yes | ComfyUI transformer, VAE, Qwen2.5-VL and ByT5 encoders |
| AuraFlow | `auraflow` | Image | Yes | No | ComfyUI files, `max_sequence_length` 768 for Pony-V7 / 256 base |
| Z-Image | `z_image` | Image | Yes | Yes | ComfyUI single-file weights, Qwen3 encoder, optional Turbo adapter |
| HunyuanVideo-1.5 | `hunyuan_video_15` | Video | Yes | Yes | ComfyUI diffusion/VAE, Qwen2.5-VL + ByT5 encoders, optional shift |
| FLUX.2 (Dev & Klein) | `flux2` | Image | Yes | Yes | Mistral Dev or Qwen3 Klein encoder, diffusion model dtype, shift 3 |
| Anima | `anima` | Image | Yes | Yes | ComfyUI files; `llm_adapter_lr` 0 by default; lower LRs often preferred |
| Ernie-Image | `ernie_image` | Image | Yes | No* | ComfyUI files, FLUX.2 VAE, Ministral-3 encoder, shift 3 |
| LTX 2.3 | `ltx2` | Video | Yes | No | T2I/T2V without audio for now; blocks_to_swap up to 46 |
| Ideogram4 | `ideogram4` | Image | Yes | Yes | fp8 diffusion, FLUX.2 VAE, Qwen3-VL encoder, shift 3 |
| Krea 2 | `krea2` | Image | Yes | Yes | ComfyUI files, Qwen-Image VAE, Qwen3-VL encoder; rank 32 at 512 px fits 24 GB |
| MiniMax H3 | `minimax_h3` | Video | Yes | Yes | T2VA/T2I; audio VAE, CFG 4, shift 8, block swap 48, unsloth checkpointing |
| Qwen-Image-2.1 | `qwen_image21` | Image | Yes | Yes | T2I only; ComfyUI int8 weights, optional de-distillation adapter |
| MOSS-Image | `moss_image` | Image | Yes | Yes | ComfyUI files, FLUX.2 VAE, Qwen3.5 encoder, shift 3 |
| MiniMax-H3-Image | `minimax_h3` | Image | Yes | Yes | T2I only; required Undistill LoRA, H3 VAE, Qwen3-VL encoder |

`*` Upstream's pinned summary table does not list Ernie-Image; this app exposes it as LoRA-only. Every preset's generated config is tested for upstream-shaped keys, typed model values and unresolved placeholders. `T2I`, `T2V`, `I2V` and `T2VA` mean text-to-image, text-to-video, image-to-video and text-to-video-plus-audio. See [Training reference](docs/training.md) for field semantics, edit-dataset/Cosmos notes and full fine-tune/caching/resume behavior.

## Model downloads

The in-app **Downloads** section links every preset to its official Hugging Face repositories and expected file names. Use **Download model** to fetch the required files in the background with live progress, or copy a manual `hf download` command. Downloads go under `<workspace>/models/<preset_id>/<repo>/...`, complete files are skipped on retry, and fresh training drafts default to those workspace paths.

If you start a real training run before downloading, missing managed model files are downloaded automatically (the job shows `PREPARING MODEL FILES` in its log) before the trainer launches. You can watch or pre-fetch the same download from the Downloads page. Gated repositories such as FLUX, FLUX.2, Llama 3.1 and HiDream need you to accept the license on Hugging Face and configure an HF token in **Settings** or via `HF_TOKEN` in the environment. A token saved in Settings overrides the environment value; it is stored locally at `<data_root>/settings.json` and is never returned by the API or written to snapshots/logs.

```bash
pip install -U "huggingface_hub[cli]"

# Download a full repository (Diffusers folders, checkpoint folders)
hf download <repo> --local-dir models/<folder>

# Download specific files (ComfyUI single-file components)
hf download <repo> path/to/file.safetensors --local-dir models/<folder>

# Gated repositories: accept the license, then authenticate
export HF_TOKEN=hf_...
```

`huggingface-cli download` is the older alias for `hf download`. Download locations are also available from [`GET /api/presets`](docs/api.md) as each preset's `downloads` and `download_paths` lists; background download tasks use [`GET/POST /api/downloads`](docs/api.md), and the detailed component table lives in the [Training reference](docs/training.md#model-downloads).

| Preset | Official Hugging Face download locations |
|---|---|
| SDXL | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (`sd_xl_base_1.0.safetensors`) |
| FLUX.1 | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (Diffusers folder, gated) |
| Chroma | [lodestones/Chroma](https://huggingface.co/lodestones/Chroma) (Chroma transformer) + [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (FLUX components, gated) |
| Lumina Image 2.0 | [Comfy-Org/Lumina-Image-2](https://huggingface.co/Comfy-Org/Lumina-Image-2) |
| Qwen-Image | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) (Diffusers folder) |
| Z-Image | [Comfy-Org/Z-Image-Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo) + [ostris/zimage_turbo_training_adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter) (optional adapter) |
| FLUX.2 (Dev & Klein) | [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), [Comfy-Org/Flux-2-Dev](https://huggingface.co/Comfy-Org/Flux-2-Dev), [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B), [Comfy-Org/Flux-2-Klein-9B](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B) |
| HunyuanVideo | [Comfy-Org/Hunyuan-Video](https://huggingface.co/Comfy-Org/Hunyuan-Video) + [Kijai/llava-llama-3-8b-text-encoder-tokenizer](https://huggingface.co/Kijai/llava-llama-3-8b-text-encoder-tokenizer) + [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| Wan 2.1 | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) (or `Wan-AI/Wan2.1-T2V-14B`, `Wan-AI/Wan2.1-I2V-14B-480P`) + [Comfy-Org/Wan-2.1](https://huggingface.co/Comfy-Org/Wan-2.1) (optional ComfyUI files) |
| LTX-Video | [Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video) (Diffusers folder and single-file checkpoints) |
| Flux Kontext | [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (Diffusers folder, gated) + [Comfy-Org/Flux-1-Kontext-Dev](https://huggingface.co/Comfy-Org/Flux-1-Kontext-Dev) (optional transformer) |
| Wan 2.2 | [Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) (or `Wan-AI/Wan2.2-I2V-A14B`, `Wan-AI/Wan2.2-TI2V-5B`) + [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2) (optional ComfyUI files) |
| Qwen-Image-Edit | [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) (Diffusers folder) + [Comfy-Org/Qwen-Image-Edit](https://huggingface.co/Comfy-Org/Qwen-Image-Edit) (optional bf16 transformer) |
| HunyuanImage-2.1 | [Comfy-Org/Hunyuan-Image-2.1](https://huggingface.co/Comfy-Org/Hunyuan-Image-2.1) |
| AuraFlow | [fal/AuraFlow-v0.3](https://huggingface.co/fal/AuraFlow-v0.3) + [purplesmartai/pony-v7-base](https://huggingface.co/purplesmartai/pony-v7-base) |
| HunyuanVideo-1.5 | [Comfy-Org/Hunyuan-Video-1.5](https://huggingface.co/Comfy-Org/Hunyuan-Video-1.5) |
| Anima | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) |
| Ernie-Image | [Comfy-Org/ERNIE-Image](https://huggingface.co/Comfy-Org/ERNIE-Image) |
| LTX 2.3 | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) (diffusion model) + [Comfy-Org/ltx-2](https://huggingface.co/Comfy-Org/ltx-2) (Gemma 3 text encoder) |
| Ideogram4 | [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4) |
| Krea 2 | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) |
| MiniMax H3 | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) + [ostris/minimax_h3_training_adapter](https://huggingface.co/ostris/minimax_h3_training_adapter) (optional adapter) |
| Qwen-Image-2.1 | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) + [ostris/qwen_image_2_turbo_training_adapter](https://huggingface.co/ostris/qwen_image_2_turbo_training_adapter) (optional adapter) |
| MOSS-Image | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |
| MiniMax-H3-Image | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) + [circlestone-labs/MiniMax-H3-Image-Undistill-Lora](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Undistill-Lora) |
| Cosmos | [nvidia/Cosmos-1.0-Diffusion-7B-Text2World](https://huggingface.co/nvidia/Cosmos-1.0-Diffusion-7B-Text2World) + [comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI](https://huggingface.co/comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI) |
| HiDream | [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) + [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) (gated) |
| Stable Diffusion 3 | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) (also `stable-diffusion-3.5-large`, `stable-diffusion-3-medium`) |
| Cosmos-Predict2 | [nvidia/Cosmos-Predict2-2B-Text2Image](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image) (or `nvidia/Cosmos-Predict2-14B-Text2Image`) + [Comfy-Org/Wan-2.1](https://huggingface.co/Comfy-Org/Wan-2.1) (VAE) + [comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI](https://huggingface.co/comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI) (old T5) |
| OmniGen2 | [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) (Diffusers folder) |

Files, repository notes and `hf download` commands for each preset are listed in the app's **Downloads** section and in [docs/training.md](docs/training.md#model-downloads).

## Quick start

### Option A — Local real training (Linux or WSL 2)

Requirements: an NVIDIA GPU with a CUDA 12.8-compatible driver, `git`, [`uv`](https://docs.astral.sh/uv/), Node.js 24+ and `pnpm`, and enough disk space for PyTorch and the model you choose. Native Windows cannot run DeepSpeed training; use WSL 2, Linux, or the Docker image for real runs.

```bash
# from a checkout of this repository
bash scripts/install.sh

bash run.sh                 # pywebview desktop window
# or
bash run.sh --browser       # browser at http://127.0.0.1:8000
```

[`scripts/install.sh`](scripts/install.sh) installs the backend (with the desktop extra), builds the frontend, clones upstream diffusion-pipe with submodules into `diffusion-pipe/`, creates its Python 3.12 virtualenv, installs PyTorch 2.9.0 (cu128), `requirements.txt`, and optionally compiles Flash Attention when `INSTALL_FLASH_ATTN=1`. Save an HF token in **Settings** (or export `HF_TOKEN`), then fetch weights from the **Downloads** page or start a real run and let missing managed files download automatically. If the upstream environment is incomplete, the in-app readiness check explains what is missing instead of letting a doomed job start.

### Option B — Windows GUI and labelled demo

The browser and pywebview UI work on Windows 10/11 for preparing datasets, editing configs and exercising the complete queue/log/output flow in demo mode.

```powershell
cd backend
uv sync --dev --extra desktop
cd ..\frontend
pnpm install --frozen-lockfile
pnpm build
cd ..
.\run.ps1 -Browser          # preview/dataset work; runtime check says how to enable real training
.\run.ps1 -Browser -Demo    # clearly labelled simulation runtime
```

For real training on a Windows workstation, use the Docker image inside WSL 2 or run on a Linux machine. The pywebview launcher can be started with `.\run.ps1` once the frontend is built and the desktop extra is installed (WebView2 runtime required).

### Option C — Seed a demo workspace and explore

This generates seven original abstract images and captions, two folders, real managed-dataset metadata and an empty second dataset through the actual API.

```bash
uv run --with pillow --project backend python scripts/seed_demo.py

# Linux / WSL 2
bash run.sh --browser --demo

# Windows PowerShell
.\run.ps1 -Browser -Demo

# Or start the demo server without opening a browser (good for screenshots/CI)
DIFFUSION_PIPE_GUI_NO_BROWSER=1 bash run.sh --browser --demo
```

The seed script defaults to `workspace/`; pass `--workspace` and `--data` if you use custom roots. Demo output files are visibly named `SIMULATION_ONLY_*` and the UI shows a Demo runtime badge in the sidebar, readiness panel, command preview, job header and outputs panel. Demo mode never creates model weights.

### Option D — Docker / cloud GPU (RunPod, Vast.ai)

```bash
docker pull ghcr.io/vjumpkung/vjumpkung-diffusion-pipe-gui:latest
```

Or build and push your own:

```bash
docker build -f docker/Dockerfile -t diffusion-pipe-gui:latest .
docker tag diffusion-pipe-gui:latest <registry>/diffusion-pipe-gui:latest
docker push <registry>/diffusion-pipe-gui:latest
```

On Runpod, you can launch from the [Diffusion Pipe GUI template](https://console.runpod.io/hub/template/w8kr5hfo99?ref=6h6f9kga) instead of configuring the pod by hand. To deploy manually (Runpod or Vast.ai), use these settings:

| Setting | Value |
|---|---|
| HTTP / container ports | `8000` (GUI), `8888` (JupyterLab) |
| Volume | `/workspace` |
| Env (recommended) | `DIFFUSION_PIPE_GUI_PASSWORD`, `JUPYTER_TOKEN`, `HF_TOKEN` (gated models) |
| Optional | `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1` behind direct HTTPS, `DIFFUSION_PIPE_GUI_RUNTIME=demo` for a simulation pod |
| RunPod URLs | `https://<POD_ID>-8000.proxy.runpod.net` (GUI), `https://<POD_ID>-8888.proxy.runpod.net/lab` (JupyterLab) |
| Vast.ai URLs | the instance's HTTP URL for each mapped port: `8000` (GUI), `8888` (JupyterLab at `/lab`) |

Try it locally with Docker:

```bash
docker run --rm --gpus all -p 8000:8000 -p 8888:8888 \
  -v diffusion-pipe-workspace:/workspace \
  -e HF_TOKEN -e DIFFUSION_PIPE_GUI_PASSWORD -e JUPYTER_TOKEN \
  <registry>/diffusion-pipe-gui:latest
```

The image builds from `nvidia/cuda:13.0.3-devel-ubuntu24.04`, installs PyTorch 2.9.0+cu130/DeepSpeed, upstream diffusion-pipe and JupyterLab in `/opt/diffusion-pipe`, and installs Flash Attention 2.8.3 by default from the official prebuilt wheel for CUDA 13 (no compiling); pass `--build-arg INSTALL_FLASH_ATTN=0` to omit it. It serves the built SPA from the backend and uses a single uvicorn worker. The CUDA 13 image needs an NVIDIA driver that supports CUDA 13.0 (580.65.06 or newer on Linux); the local installer described above still uses cu128. JupyterLab starts on port `8888` with `/workspace` as its root. When `JUPYTER_TOKEN` is unset, the entrypoint generates one and prints it in the container log alongside the GUI password. See [Cloud deployment](docs/cloud.md) for the complete RunPod/Vast.ai checklist, password and token behavior, pinning a different upstream commit and troubleshooting.

## Running the backend manually

```bash
cd backend
uv sync --dev --extra desktop
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep exactly **one worker**: the queue lives in this process. Keep the backend bound to loopback unless you have enabled a password or put it behind an authenticated proxy. During frontend development run `pnpm dev` in `frontend/`; Vite proxies `/api` to `http://127.0.0.1:8000` so cookies and fetch-metadata checks behave as a single origin. The SPA is served by FastAPI once `pnpm build` has written `backend/web`.

## Configuration

Runtime configuration comes from environment variables at startup; restart the backend after changing those values. The Hugging Face token is the exception: it can be saved or cleared from the Settings page immediately. A token saved in Settings takes precedence over the environment fallback.

| Variable | Default | Purpose |
|---|---|---|
| `DIFFUSION_PIPE_GUI_RUNTIME` | `deepspeed` | `deepspeed` for real training or `demo` for the labelled simulator |
| `DIFFUSION_PIPE_GUI_WORKSPACE_ROOT` | `<repo>/workspace` | All managed writes: datasets, runs, app data |
| `DIFFUSION_PIPE_GUI_DATA_ROOT` | `<workspace>/.diffusion-pipe-gui` | Job snapshots, logs, queue/dataset JSON |
| `DIFFUSION_PIPE_GUI_DP_DIR` | `<repo>/diffusion-pipe` | Upstream diffusion-pipe checkout (Docker: `/opt/diffusion-pipe`) |
| `DIFFUSION_PIPE_GUI_DP_PYTHON` | `<dp_dir>/.venv/bin/python` | Python inside the diffusion-pipe environment |
| `DIFFUSION_PIPE_GUI_DP_LAUNCHER` | `<venv>/bin/deepspeed` (or beside `DP_PYTHON`) | Explicit DeepSpeed launcher override |
| `DIFFUSION_PIPE_GUI_PASSWORD` | unset (local) | Require a password; Docker generates one when unset and auth is not explicitly disabled |
| `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH` | `0` | Docker entrypoint opt-out from password generation/authentication |
| `DIFFUSION_PIPE_GUI_MCP` | `1` | `0` disables the built-in MCP endpoint at `/api/mcp`; restart required |
| `DIFFUSION_PIPE_GUI_COOKIE_SECURE` | `0` | Set `1` when the browser reaches the app over direct HTTPS |
| `DIFFUSION_PIPE_GUI_MAX_UPLOAD_BYTES` | `536870912` (512 MB) | Per-file upload limit |
| `HF_TOKEN` | unset | Fallback Hugging Face token for gated model downloads and real training runs; saved Settings tokens take precedence |
| `DIFFUSION_PIPE_GUI_DEMO_STEP_DELAY` | `0.12` | Seconds between simulated steps (demo only) |
| `DIFFUSION_PIPE_GUI_WEB_DIR` | `<repo>/backend/web` | Built SPA directory |
| `DIFFUSION_PIPE_GUI_PORT` | `8000` | Preferred browser-launcher port; falls back to a free port |
| `JUPYTER_PORT` | `8888` (Docker) | Port for the JupyterLab server started by the Docker entrypoint |
| `JUPYTER_TOKEN` | generated (Docker) | Token for JupyterLab; when unset, the Docker entrypoint generates and prints one |

Copy [`.env.example`](.env.example) if you prefer a file-based reminder; the app deliberately does not auto-load `.env` files.

### Authentication and exposure

Local development with no password binds to `127.0.0.1` and is open. When `DIFFUSION_PIPE_GUI_PASSWORD` is set, every `/api` route except health and auth endpoints requires either the `dpg_session` HttpOnly/SameSite=Strict cookie or `Authorization: Bearer <password>`. Sessions last 12 hours and live in memory only; failed logins share a global five-attempt/30-second backoff. Cross-site browser requests carrying `Sec-Fetch-Site: cross-site` are rejected and CORS is off by default.

The built-in MCP endpoint at `/api/mcp` is protected by the same password and failure backoff: agents send `Authorization: Bearer <password>` with each request. MCP clients use Streamable HTTP with JSON responses, and no OAuth is offered. See [MCP for AI agents](docs/mcp.md) for the URL in each launcher, client setup, the 34-tool catalog and security notes.

The Docker entrypoint generates and prints a random password at each container start unless `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1`. Do not rely on plain HTTP for remote access; terminate TLS at your provider/proxy. Collaborators who can reach the GUI can start jobs and manage workspace files.

The HF token saved in Settings is kept in `<data_root>/settings.json` (mode `0600` where supported). It is passed to model downloads and child training processes as `HF_TOKEN`, but is never displayed again by the API, logged, or snapshotted into `train.toml`/`dataset.toml`. Keep the workspace/data volume private and protect the GUI with a password when shared.

## Architecture at a glance

```text
backend/app/
  domain/          strict Pydantic entities, errors, preset catalogue, path policies, ports
  application/     use cases, DTOs, training builder, dataset service, job queue, auth,
                   HF token and background model-download services
  infrastructure/  JSON adapters, local dataset/token stores, TOML codec, Hugging Face
                   downloader, DeepSpeed/demo launcher, runtime detection, resource monitor
  presentation/    FastAPI routers, strict HTTP schemas, auth/Fetch-Metadata middleware, SPA serving
  mcp_server/      FastMCP endpoint at /api/mcp; tools call REST in-process (loopback)
  container.py     composition root (Pydantic typed service graph)
  factory.py       FastAPI app factory and lifespan
  desktop.py       pywebview launcher
  browser.py       local browser launcher

frontend/src/
  api/             typed API client, TanStack Query hooks, response types
  store/           Zustand UI/router state, training drafts, toasts
  hooks/           theme sync, debounce, offset-based polling log hook
  components/      highlighter-notebook UI primitives, layout, dataset editor, job log
  pages/           Training, Datasets, Jobs, Deploy, Downloads, Settings, About, Login
```

- Dependencies point inward: presentation → application → domain; infrastructure implements domain ports and is wired only in the composition root.
- Data objects are strict Pydantic models (`extra="forbid"`, typed fields, assignment validation on mutable entities). Behaviour lives on entities and typed services; loose dicts exist only at the TOML/JSON boundary.
- Jobs follow an explicit state machine (`queued → running → completed | failed | cancelled | interrupted`). Only one process runs at a time under an asyncio lock.
- All user-entered write paths (`output_folder`) are validated segment-by-segment and proved inside the workspace; managed data directories are protected from overlap. Uploaded filenames are reduced to safe basenames. Output downloads cannot escape the job's run folder.
- Training is launched with an argument vector (`asyncio.create_subprocess_exec`), stdout+stderr merged, ANSI stripped, secret-bearing backend env removed; cancellation terminates the whole process tree on POSIX or via `taskkill /T /F` on Windows.
- The MCP server is mounted at `/api/mcp` in the same FastAPI process and shares its lifespan, auth middleware and REST routes. Its tools contain no business logic; each calls the existing REST API in-process, so workspace confinement, queue locks and snapshots cannot drift from the GUI.

Details: [Architecture](docs/architecture.md) · [API contract](docs/api.md) · [Training reference](docs/training.md) · [MCP for AI agents](docs/mcp.md) · [Cloud deployment](docs/cloud.md).

## Development and verification

```bash
# backend
cd backend
uv sync --dev --extra desktop
uv run ruff check .
uv run ruff format --check .
uv run mypy app
uv run pytest -q

# frontend
cd ../frontend
pnpm install --frozen-lockfile
pnpm typecheck
pnpm format:check
pnpm build
```

The backend suite runs against temporary workspaces and covers domain policies, all thirty presets, config generation and overrides, dataset CRUD/upload/caption/path safety/advanced dataset options, auth/throttling/fetch metadata, runtime detection, the complete queue lifecycle and the MCP endpoint's catalog, tools, auth forwarding and loopback guards. Queue tests start the actual simulator through the real subprocess launcher (including process-tree cancellation, logs, outputs, downloads and orphan recovery). Playwright was used during development to exercise training → queue → jobs → outputs, dataset creation/upload/caption/settings/delete, login, both themes, and mobile layouts. **No real GPU training run is executed by this repository's automated tests**; a first real run should be validated against your GPU, upstream checkout and model files.

## Repository layout

| Path | Content |
|---|---|
| [`backend/`](backend/) | FastAPI application, strict domain/application/infrastructure/presentation layers, tests |
| [`frontend/`](frontend/) | React 19 + Vite + TypeScript + Zustand + TanStack Query UI |
| [`docker/`](docker/) | Cloud GPU Dockerfile and secure entrypoint |
| [`deploy` guide](docs/cloud.md) | RunPod, Vast.ai and Docker instructions |
| [`scripts/`](scripts/) | Local installer, demo-data seeder, browser screenshot capture |
| [`run.sh`](run.sh), [`run.ps1`](run.ps1) | Launchers |
| [`docs/`](docs/) | Architecture, API, training, cloud and UI screenshots |

## Scope and limitations

- Model downloads are limited to the official Hugging Face repositories catalogued per preset (manual download, Downloads page button, or automatic missing-file fetch before a real run); there is no arbitrary URL installer. Also absent: dataset auto-captioning, TensorBoard embedding, W&B UI, multi-user roles and multi-worker queue. W&B API keys are not accepted by the form/overrides; keep secrets out of TOML.
- All 30 upstream model entries have presets, but edit-specific target/control datasets (`control_path`) are not yet exposed by the managed dataset editor. Edit-capable presets train on standard image + caption data; Cosmos fixed `size_buckets` are supported through the dataset editor's Advanced dataset TOML overrides. MiniMax H3's audio-video (T2VA) path needs the required audio VAE and audio-bearing data; managed media folders accept video files and paired captions, while per-directory audio/mask options remain upstream-level features.
- Datasets are managed flat folders (no nested subdirectories inside a folder); re-uploading the same filename replaces it, while names differing only by letter case from an existing media file are rejected to avoid silent overwrites on case-insensitive filesystems. The dataset editor uploads files one at a time in sequence (media before captions) and reports per-file failures, so large folders are not sent as one giant request. Videos are uploaded and paired with captions, but previews show a placeholder rather than decoding the video.
- The dataset editor exposes common upstream options; more advanced per-directory or eval configuration belongs in TOML overrides and upstream docs.
- Resuming requires the generated command-line config to match the checkpoint's training setup; the UI reminds you but cannot infer full model/optimizer compatibility.
- Simulation mode follows the real command line, queue, logs and output folder layout, but only writes marked JSON placeholders — it is a product demo/test harness, not a substitute for training.
- Native Windows real training is an upstream DeepSpeed limitation; the GUI itself runs on Windows, but real jobs need Linux/WSL 2 or Docker.

## Credits

- [tdrussell/diffusion-pipe](https://github.com/tdrussell/diffusion-pipe) — the training pipeline this app configures and runs.
- [vjump.dev](https://vjump.dev) — the **Highlighter Notebook** design system (cool grey paper, graphite ink, three highlighter pens) followed by the interface.
- The workflow is inspired by the author's earlier SD-Scripts GUI: presets and readiness first, queue and outputs second, logs always within reach.

## License

Apache License 2.0. See [LICENSE](LICENSE).

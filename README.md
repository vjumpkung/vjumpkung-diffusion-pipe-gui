<p align="center">
  <img src="frontend/public/favicon.svg" alt="Diffusion Pipe GUI logo" width="88">
</p>

<h1 align="center">Diffusion Pipe GUI</h1>

<p align="center">A calm, highlighter-notebook workspace for <a href="https://github.com/tdrussell/diffusion-pipe">tdrussell/diffusion-pipe</a> training — from dataset to checkpoint.</p>

![Diffusion Pipe GUI jobs page in the dark theme](docs/images/hero-dark.png)

Diffusion Pipe GUI is a local-first web app for configuring, queueing and watching diffusion-pipe runs. It pairs a preset-driven training form with a real dataset editor, a live command/TOML preview, a persisted single-worker queue, streamed logs, resource telemetry and collected artifacts. The same FastAPI + React application runs in a pywebview window on Linux/WSL 2, in a browser tab, or inside the Docker image on RunPod and Vast.ai.

> The screenshots show the clearly labelled **demo runtime**, which runs the built-in simulator and writes `SIMULATION ONLY` placeholders. Real training requires an NVIDIA GPU with the DeepSpeed environment described below. The app never silently falls back to simulation.

## Features

- **Thirty curated model presets** — every model on upstream's supported-models list, from SDXL and FLUX through HiDream, Cosmos-Predict2, Qwen-Image-2.1, MOSS-Image and MiniMax-H3-Image, with model-specific fields and LoRA/full fine-tune defaults.
- **Dataset workspace** — managed folders under the workspace, upload images, videos and matching `.txt` captions (files or whole folders), edit captions beside the media, and tune resolutions, aspect-ratio buckets, frame buckets, caption prefixes and shuffle settings.
- **Readiness before runs** — a live readiness checklist aggregates field errors, dataset warnings and runtime availability. Nothing enters the queue until the configuration is valid.
- **Inspectable commands** — preview the exact launcher command, generated `train.toml` and `dataset.toml`. Commands are built as argument lists and launched without a shell.
- **Persistent queue** — one job at a time, Start next, cancel with process-tree termination, retry failed/cancelled/interrupted jobs, and recover orphaned runs as interrupted after a backend restart. Each job snapshots its configs.
- **Live jobs console** — CPU/RAM and NVIDIA GPU/VRAM telemetry, step/epoch progress, auto-following ANSI-stripped logs, a training-config viewer, per-file downloads and a zip of the collected run folder.
- **Advanced TOML overrides** — add any upstream option not exposed by the form; managed paths, the adapter table, `model.type`, monitoring and secret-looking keys are rejected.
- **Local and cloud** — pywebview desktop window, browser launcher, Dockerfile for centralised CUDA/PyTorch/DeepSpeed, and RunPod/Vast.ai deployment instructions.
- **Safe defaults** — optional password with HttpOnly SameSite=Strict sessions and global login backoff; Docker generates a random password at startup unless explicitly disabled. Writes are confined to the workspace; secrets never enter snapshots or logs.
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

[`scripts/install.sh`](scripts/install.sh) installs the backend (with the desktop extra), builds the frontend, clones upstream diffusion-pipe with submodules into `diffusion-pipe/`, creates its Python 3.12 virtualenv, installs PyTorch 2.9.0 (cu128), `requirements.txt`, and optionally compiles Flash Attention when `INSTALL_FLASH_ATTN=1`. You supply model weights yourself. If the upstream environment is incomplete, the in-app readiness check explains what is missing instead of letting a doomed job start.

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
docker build -f docker/Dockerfile -t diffusion-pipe-gui:latest .
docker tag diffusion-pipe-gui:latest <registry>/diffusion-pipe-gui:latest
docker push <registry>/diffusion-pipe-gui:latest
```

Then create a GPU pod/instance with that image:

| Setting | Value |
|---|---|
| HTTP / container port | `8000` |
| Volume | `/workspace` |
| Env (recommended) | `DIFFUSION_PIPE_GUI_PASSWORD`, `HF_TOKEN` (gated models) |
| Optional | `DIFFUSION_PIPE_GUI_COOKIE_SECURE=1` behind direct HTTPS, `DIFFUSION_PIPE_GUI_RUNTIME=demo` for a simulation pod |
| RunPod URL | `https://<POD_ID>-8000.proxy.runpod.net` |
| Vast.ai URL | the instance's HTTP URL for mapped port `8000` |

Try it locally with Docker:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -v diffusion-pipe-workspace:/workspace \
  -e HF_TOKEN -e DIFFUSION_PIPE_GUI_PASSWORD \
  <registry>/diffusion-pipe-gui:latest
```

The image builds from `nvidia/cuda:12.8.1-devel-ubuntu24.04`, installs PyTorch cu128/DeepSpeed and upstream diffusion-pipe in `/opt/diffusion-pipe`, serves the built SPA from the backend, and uses a single uvicorn worker. See [Cloud deployment](docs/cloud.md) for the complete RunPod/Vast.ai checklist, password behavior, pinning a different upstream commit and troubleshooting.

## Running the backend manually

```bash
cd backend
uv sync --dev --extra desktop
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep exactly **one worker**: the queue lives in this process. Keep the backend bound to loopback unless you have enabled a password or put it behind an authenticated proxy. During frontend development run `pnpm dev` in `frontend/`; Vite proxies `/api` to `http://127.0.0.1:8000` so cookies and fetch-metadata checks behave as a single origin. The SPA is served by FastAPI once `pnpm build` has written `backend/web`.

## Configuration

All configuration comes from environment variables at startup. Settings are read-only in the UI; restart after changing them.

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
| `DIFFUSION_PIPE_GUI_COOKIE_SECURE` | `0` | Set `1` when the browser reaches the app over direct HTTPS |
| `DIFFUSION_PIPE_GUI_MAX_UPLOAD_BYTES` | `536870912` (512 MB) | Per-file upload limit |
| `DIFFUSION_PIPE_GUI_DEMO_STEP_DELAY` | `0.12` | Seconds between simulated steps (demo only) |
| `DIFFUSION_PIPE_GUI_WEB_DIR` | `<repo>/backend/web` | Built SPA directory |
| `DIFFUSION_PIPE_GUI_PORT` | `8000` | Preferred browser-launcher port; falls back to a free port |

Copy [`.env.example`](.env.example) if you prefer a file-based reminder; the app deliberately does not auto-load `.env` files.

### Authentication and exposure

Local development with no password binds to `127.0.0.1` and is open. When `DIFFUSION_PIPE_GUI_PASSWORD` is set, every `/api` route except health and auth endpoints requires either the `dpg_session` HttpOnly/SameSite=Strict cookie or `Authorization: Bearer <password>`. Sessions last 12 hours and live in memory only; failed logins share a global five-attempt/30-second backoff. Cross-site browser requests carrying `Sec-Fetch-Site: cross-site` are rejected and CORS is off by default.

The Docker entrypoint generates and prints a random password at each container start unless `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1`. Do not rely on plain HTTP for remote access; terminate TLS at your provider/proxy. Collaborators who can reach the GUI can start jobs and manage workspace files.

## Architecture at a glance

```text
backend/app/
  domain/          strict Pydantic entities, errors, preset catalogue, path policies, ports
  application/     use cases, DTOs, training builder, dataset service, job queue, auth
  infrastructure/  JSON adapters, local dataset store, TOML codec, DeepSpeed/demo launcher,
                   runtime detection, psutil/nvidia-smi monitor
  presentation/    FastAPI routers, strict HTTP schemas, auth/Fetch-Metadata middleware, SPA serving
  container.py     composition root (Pydantic typed service graph)
  factory.py       FastAPI app factory and lifespan
  desktop.py       pywebview launcher
  browser.py       local browser launcher

frontend/src/
  api/             typed API client, TanStack Query hooks, response types
  store/           Zustand UI/router state, training drafts, toasts
  hooks/           theme sync, debounce, offset-based polling log hook
  components/      highlighter-notebook UI primitives, layout, dataset editor, job log
  pages/           Training, Datasets, Jobs, Deploy, Settings, About, Login
```

- Dependencies point inward: presentation → application → domain; infrastructure implements domain ports and is wired only in the composition root.
- Data objects are strict Pydantic models (`extra="forbid"`, typed fields, assignment validation on mutable entities). Behaviour lives on entities and typed services; loose dicts exist only at the TOML/JSON boundary.
- Jobs follow an explicit state machine (`queued → running → completed | failed | cancelled | interrupted`). Only one process runs at a time under an asyncio lock.
- All user-entered write paths (`output_folder`) are validated segment-by-segment and proved inside the workspace; managed data directories are protected from overlap. Uploaded filenames are reduced to safe basenames. Output downloads cannot escape the job's run folder.
- Training is launched with an argument vector (`asyncio.create_subprocess_exec`), stdout+stderr merged, ANSI stripped, secret-bearing backend env removed; cancellation terminates the whole process tree on POSIX or via `taskkill /T /F` on Windows.

Details: [Architecture](docs/architecture.md) · [API contract](docs/api.md) · [Training reference](docs/training.md) · [Cloud deployment](docs/cloud.md).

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

The backend suite runs against temporary workspaces and covers domain policies, all thirty presets, config generation and overrides, dataset CRUD/upload/caption/path safety/advanced dataset options, auth/throttling/fetch metadata, runtime detection and the complete queue lifecycle. Queue tests start the actual simulator through the real subprocess launcher (including process-tree cancellation, logs, outputs, downloads and orphan recovery). Playwright was used during development to exercise training → queue → jobs → outputs, dataset creation/upload/caption/settings/delete, login, both themes, and mobile layouts. **No real GPU training run is executed by this repository's automated tests**; a first real run should be validated against your GPU, upstream checkout and model files.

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

- No model downloads, dataset auto-captioning, TensorBoard embedding, W&B UI, multi-user roles or multi-worker queue. W&B API keys are not accepted by the form/overrides; keep secrets out of TOML.
- All 30 upstream model entries have presets, but edit-specific target/control datasets (`control_path`) are not yet exposed by the managed dataset editor. Edit-capable presets train on standard image + caption data; Cosmos fixed `size_buckets` are supported through the dataset editor's Advanced dataset TOML overrides. MiniMax H3's audio-video (T2VA) path needs the required audio VAE and audio-bearing data; managed media folders accept video files and paired captions, while per-directory audio/mask options remain upstream-level features.
- Datasets are managed flat folders (no nested subdirectories inside a folder); duplicates of the same filename overwrite. Videos are uploaded and paired with captions, but previews show a placeholder rather than decoding the video.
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

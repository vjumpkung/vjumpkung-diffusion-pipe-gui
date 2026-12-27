# Repository Guidelines

Diffusion Pipe GUI is a React + FastAPI cockpit for tdrussell/diffusion-pipe training. Read [README.md](README.md) first, then [docs/architecture.md](docs/architecture.md), [docs/api.md](docs/api.md) and [docs/training.md](docs/training.md) before changing behavior.

## Project layout

| Path | Content |
|---|---|
| `backend/app/domain/` | Strict Pydantic entities/presets/errors/path policies and `typing.Protocol` ports. No FastAPI, filesystem, subprocess or app-layer imports. |
| `backend/app/application/` | Use cases, Pydantic DTOs and services (`TrainingConfigBuilder`, `JobQueueService`, `TrainingService`, `DatasetService`, `AuthService`, `SystemService`). Imports domain only. |
| `backend/app/infrastructure/` | JSON stores, `LocalDatasetStore`, TOML codec, runtime inspector/launcher and simulator, psutil/nvidia-smi monitor. Implements domain ports. |
| `backend/app/presentation/` | FastAPI routers, strict HTTP schemas, auth/fetch-metadata middleware, SPA static files. Thin only. |
| `backend/app/mcp_server/` | FastMCP server mounted at `/api/mcp`; tools call existing REST routes in-process only (no business logic), with a loopback gateway, compact result shaping and workflow instructions. |
| `backend/app/container.py`, `factory.py`, `main.py` | Composition root, application factory/lifespan, ASGI entry. |
| `backend/tests/` | Domain, policy, preview and real subprocess API tests using temporary workspaces. |
| `frontend/src/` | React 19 + TypeScript: `api/` (typed client + TanStack hooks), `store/` (Zustand), `components/`, `pages/`. |
| `docker/` | Cloud GPU Dockerfile and `start.sh` entrypoint. |
| `docs/` | Architecture, API, training, MCP and cloud docs + screenshots. |
| `scripts/` | Installer, demo seeder, screenshot capture. |

Generated/runtime folders are ignored and must never be committed: `backend/data/`, `backend/web/`, `workspace/`, `diffusion-pipe/`, `.venv/`, `node_modules/`, `tmp/`, `.env*` (except `.env.example`).

## Non-negotiable conventions

1. **OOP + strict types.** Every entity, DTO, preset definition, settings object and HTTP schema is a Pydantic model (`StrictModel`/`FrozenStrictModel` in `domain/base.py`; `extra="forbid"`, strict mode where possible). Keep behavior on classes; annotate every Python function/method. `mypy app` runs strict; Ruff includes `ANN`. Only dynamic TOML maps may be `dict[str, Any]` at the codec/builder boundary. TypeScript is strict with `noUncheckedIndexedAccess`.
2. **Dependency rule.** Domain imports only stdlib/Pydantic. Application imports only domain/Pydantic. Presentation never reaches into infrastructure except through the container graph. New adapters implement domain ports; wire in `AppContainer.build`.
3. **Single worker.** The queue lock/task lives in the process. Docs, Docker entrypoint and launchers pin `--workers 1`. Never add multi-worker queue support casually.
4. **Queue semantics.** Under the queue lock: check no active job, runtime readiness, claim oldest queued by `(created_at,id)`, update shared `self._active_job`/Pydantic entity, save before/after launching. A job's cancel flag must be set on the shared active object as well as the repository copy. Start next is explicit; do not auto-start queued jobs.
5. **Snapshots.** `train.toml` and `dataset.toml` are rendered once at queue time, written with LF newlines, and stored in Job/config snapshots and `data_root/jobs/<id>/`. Retry is a new job; never mutate a terminal job. Outputs are scoped to `job.run_dir` (timestamped upstream run directory), not the whole output folder.
6. **Runtime is explicit.** `runtime_mode` is `deepspeed` or `demo`. Never fall back silently. Demo is selected only with `DIFFUSION_PIPE_GUI_RUNTIME=demo`; simulator output/files/job records must stay clearly labelled. Real readiness requires Linux, `train.py`, Python and DeepSpeed launcher.
7. **Write-path safety.** Use `validate_display_name`, `validate_relative_folder`, `resolve_in_workspace`, `safe_upload_name`. Output folders must stay inside the workspace and must not overlap `workspace/datasets` or `data_root`. Uploads are basenames only and copied to temp files before `os.replace`. Downloads/ZIPs resolve under `job.run_dir`, reject `..`/absolute paths, skip symlinks.
8. **No shell for training.** Build argv lists in `TrainingConfigBuilder.build_argv`; launch through `LocalProcessLauncher`. Cancellation terminates the process tree (POSIX process group; Windows `taskkill /T /F`). Child env strips `DIFFUSION_PIPE_GUI_PASSWORD`; HF_TOKEN is inherited for gated model loading.
9. **No secrets in snapshots/logs.** Passwords are memory-only sessions/bearer; Docker generates a random password unless `DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1`. TOML overrides forbid `output_dir`, `dataset`, `adapter`, `monitoring`, `model.type`, and any key containing api_key/token/secret/password. W&B UI is out of scope.
10. **Contract changes.** A route/request/response change updates `docs/api.md`, Pydantic schemas, frontend `api/types.ts`, client/hooks and tests together. Preserve status semantics (201/202/204/409/413/422). MCP tool changes update `docs/mcp.md`, `mcp_server/instructions.py` when the workflow changes, and `tests/test_mcp.py`'s catalog together. MCP tools must stay thin REST callers through `Loopback` and never add business logic or a second queue.
11. **Frontend state.** Server-derived data belongs in TanStack Query (`api/hooks.ts`); Zustand owns UI navigation/hash/theme/editor/job selection and persisted training drafts. Do not mirror server data into Zustand. Use typed API helpers; no raw `fetch` in components.
12. **Design system.** Follow `D:\vjump\vjump-dev-new-website\DESIGN.md` (and its tokens in `frontend/src/index.css`): cool grey paper, graphite ink, exactly yellow/cyan/pink highlighters with ink-on-pastel; Plus Jakarta Sans + Geist Mono; pill controls, soft sheet cards, flat surfaces, marker signature; light and dark themes. Do not add a fourth accent, separate display font, resting-card shadows or extra component libraries.
13. **Tests use the simulator, never a real GPU job or network.** Backend tests run via in-process ASGI + real subprocess demo trainer in temp directories. Keep them deterministic and short.

## Commands

```bash
# backend (run in backend/)
uv sync --dev --extra desktop
uv run ruff check .
uv run ruff format --check .
uv run mypy app
uv run pytest -q

# frontend (run in frontend/)
pnpm install --frozen-lockfile
pnpm typecheck
pnpm format:check
pnpm build            # writes ../backend/web

# demo workspace + screenshots
uv run --with pillow --project backend python scripts/seed_demo.py
uv run --with playwright playwright install chromium
uv run --with playwright --project backend python scripts/capture_screenshots.py --base-url http://127.0.0.1:8000
```

Use the dev proxy (`pnpm dev` + backend on 8000) when developing frontend calls; CORS is deliberately off. Polling is used for logs/resources (no Socket.IO/WebSocket channel). Keep `.prettierrc` formatting (4 spaces, single quotes, no semicolons, 100 columns).

If you add a preset, ensure `tests/test_training_preview.py` renders it and validates typed values. If you add an option, prefer preset template/model fields or generic form fields over frontend branches. Update README/docs when user-visible behavior or setup changes.

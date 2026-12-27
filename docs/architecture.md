# Architecture

Diffusion Pipe GUI is a modular monolith with a React SPA and a single FastAPI process. The backend follows **Domain-Driven Design** and the **Clean Architecture dependency rule**: outer layers know about inner layers, never the reverse. Data that crosses a boundary is a strict Pydantic model or a typed value, never a loose dictionary pretending to be an entity.

## Dependency rule

```text
presentation (FastAPI)  ──►  application (use cases)  ──►  domain (entities, policies, ports)
         ▲                          ▲                                  ▲
         └──────────── container.py / factory.py ────────── infrastructure adapters
```

- **Domain** has no FastAPI, filesystem, subprocess or Pydantic-settings concerns. Its models use strict Pydantic config; its services are pure path/name policies; its ports are `typing.Protocol` interfaces.
- **Application** orchestrates use cases through ports. It does not import FastAPI or infrastructure modules. Request/response objects, readiness checks, validation issues, previews, log chunks and outputs are Pydantic models in `application/dto.py`.
- **Infrastructure** implements the ports (`JsonJobRepository`, `LocalDatasetStore`, `LocalHFTokenStore`, `TomlKitCodec`, `HuggingFaceDownloader`, `RuntimeDetectionService`, `LocalProcessLauncher`, `PsutilSystemMonitor`). These are the only classes that touch disk, network, processes or host telemetry.
- **Presentation** owns HTTP: Pydantic request/response schemas, thin routers, middleware, exception-to-status mapping and static SPA serving. It maps domain entities into `presentation/schemas.py` objects.
- **MCP server** (`mcp_server/`) is a second inbound adapter beside FastAPI: a FastMCP server mounted at `/api/mcp` with stateless, JSON-response Streamable HTTP. Its 34 tools contain no business logic; they call the app's own REST routes in-process through `httpx.ASGITransport`, forwarding the caller's `Authorization`, `Cookie` and `Host` headers. Tool inputs that mirror training requests reuse the strict application DTOs. The MCP app's lifespan runs inside the FastAPI lifespan in the same single worker, so there is no second container, queue, lock or writer.
- **Composition root** — `container.py` constructs the concrete graph; `factory.py` wires routers, middleware and lifespan. Domain, policy, use-case and API tests live in `backend/tests/`.

The clean-architecture MCP checker (`ca_scan`) should report no outward imports from `domain` or `application` into infrastructure/presentation. The only allowed domain import of a library is Pydantic and the standard library.

## Object model and strict typing (OOP first)

All persisted/transferred data objects are Pydantic v2 `BaseModel` subclasses:

| Object | Base / config | Behaviour |
|---|---|---|
| `Job`, `JobProgress`, `LaunchOptions`, `Dataset`, `DatasetFolder`, `MediaFile`, `DatasetOptions`, `JobStatus` | `StrictModel` (`extra="forbid"`, `strict=True`, `validate_assignment=True`) | `Job.transition()` enforces the state machine and timestamps; dataset count properties are computed; progress validates ranges. |
| `RuntimeInfo`, `GpuSample`, `SystemSnapshot`, `Preset`, `PresetPublic`, model/training/optimizer/adapter definitions, validation issues, readiness checks, preview, output/log DTOs, HTTP schemas | `FrozenStrictModel` or strict Pydantic models | Immutable value objects suitable for passing between layers. |
| `Settings` | Strict Pydantic config with resolved `Path` values | Startup environment resolution and directory creation. |
| `TrainingRequest`, `TrainingValues`, `AdapterValues`, `OptimizerValues`, `LaunchValues`, `DatasetCreateInput`, etc. | Strict input models | Typed API/form contracts; optional fields let preview report problems as readiness errors instead of raw 422s for incomplete forms. |

`validate_assignment=True` means an entity cannot be silently put into an invalid state (for example a negative step count or unknown literal). Services such as `TrainingConfigBuilder`, `JobQueueService`, `TrainingService`, `DatasetService`, `AuthService`, `HFTokenService`, `ModelDownloadService` and `SystemService` are classes with annotated `__init__` dependencies and annotated methods; state lives on the object, not in module globals. Only genuinely dynamic TOML maps are `dict[str, Any]`, confined to the codec/builder boundary where TOML syntax demands it. Exceptions remain typed exception classes; protocols/ports remain Protocols by design.

Static checks:

- mypy `strict = true` with the Pydantic mypy plugin over `backend/app`.
- Ruff selects `E,F,I,UP,B,SIM,RUF,ANN` (annotations are mandatory; tests are exempted from `ANN`). `ANN401` is allowed only for inherently dynamic TOML values and untyped third-party boundaries; `E501` is relaxed only for preset prose strings and the simulator banner.
- TypeScript `strict` plus `noUncheckedIndexedAccess`; no `any` in application code.
- FastMCP registration and tool schemas are covered by the backend tests; the MCP modules stay outside `domain` and `application`, so the Clean Architecture dependency rule is unchanged.

## Domain model

### Job lifecycle

```text
QUEUED ──start_next──► RUNNING ──exit 0──► COMPLETED
   │                       ├──cancel requested──► CANCELLED
   ├──cancel_job──► CANCELLED
   ├──backend restart──► INTERRUPTED        (only RUNNING at recovery)
   └──START fails / launcher error──► FAILED (from RUNNING)
RUNNING ──exit non-zero──► FAILED
```

- `Job.transition(target, when_iso)` validates allowed transitions using `can_transition_to`.
- `created_at/started_at/finished_at`, `pid`, `returncode`, `cancel_requested`, `run_dir` and `progress` are maintained on the entity.
- Retry never mutates a terminal job; `TrainingService.retry_job()` creates a new queued job with a new id and job folder, copies the dataset snapshot and rewrites the output/dataset paths in the copied training TOML. The old job remains for audit/download.
- A failed or interrupted retry keeps its captured launch options; a fresh run creates another timestamped directory inside the same output folder. A resume run reuses the run folder selected by `resume_mode`.

### Dataset model

- `Dataset` owns `DatasetOptions` and one or more `DatasetFolder`s. Each folder is backed by `workspace/datasets/library/<dataset_id>/<folder_id>`.
- Filesystem media is the source of truth. The metadata index (`data_root/datasets.json`) stores dataset/folder configuration; hydrated `Dataset` objects scan their folders and pair each media file with `<stem>.txt`.
- `MediaFile` carries `kind` (`image`/`video`), byte size, caption text or `None`, and `has_caption`.
- `DatasetService` validates names, unique dataset/folder names, options ranges, caption length and uploads. `LocalDatasetStore.save_uploads()` skips unsupported or unsafe file names, rejects case-insensitive duplicates, copies in bounded chunks to temporary files, enforces the per-file byte limit, pairs captions by stem (case-insensitively, including caption-only updates for existing media), and only then `os.replace`s files into place. Partial temp files are removed on failure. The upload route parses the multipart form without Starlette's default 1000-file cap; the dataset editor sends files one request at a time and shows progress.

### Preset catalogue

- `domain/presets.py` defines 30 immutable Pydantic `Preset` objects covering every entry in upstream's supported-models list, with typed `ModelField`s, nested model templates with `${key}` / `${key?}` placeholders, `TrainingDefaults`, `OptimizerDefaults` and `AdapterDefaults`.
- Per-preset template tricks (such as Z-Image's `text_encoders` list or FLUX.2's list of encoder tables) live beside the preset, not in the UI. The frontend renders whatever typed fields the API returns.
- `TrainingConfigBuilder` converts form string values into typed TOML scalars (`float`, `bool`, string), resolves optional placeholders, removes empty optional arrays, validates and deep-merges TOML overrides.
- Preset downloads also carry `DownloadTarget`s mapping repository files or roots to model path fields. `model_assets.py` derives deterministic workspace paths (`<workspace>/models/<preset_id>/<repo>/...`); in the `deepspeed` runtime missing/empty required paths with a managed target resolve to those paths, and fresh drafts default to them.
- Model paths are kept as absolute POSIX paths when given as such, even when previewed on a Windows host. Relative paths resolve against the diffusion-pipe checkout.

## Ports and adapters

| Port (`domain/ports.py`) | Adapter | Notes |
|---|---|---|
| `Clock`, `IdGenerator` | `SystemClock`, `UuidGenerator` | UTC ISO timestamps; prefixed 12-hex ids |
| `TomlCodec` | `TomlKitCodec` | `tomllib` read, `tomli-w` write, newline-exact output |
| `JobRepository` | `JsonJobRepository` | One JSON file, asyncio lock, temp+`os.replace`, strict rehydration |
| `DatasetStore` | `LocalDatasetStore` | Metadata + media files; per-instance `RLock`; sync operations wrapped by `asyncio.to_thread` at the use-case boundary |
| `RuntimeInspector` | `RuntimeDetectionService` | Read-only environment probe; detects Linux vs native Windows, checkout, Python, launcher; caches upstream `git rev-parse --short HEAD` |
| `RuntimeLauncher` / `RunningTraining` | `LocalProcessLauncher` / `SubprocessTraining` | `asyncio.create_subprocess_exec`; no shell; new session/process group; streaming log reads by chunks; cross-platform tree termination |
| `SystemMonitor` | `PsutilSystemMonitor` | CPU/RAM via `psutil`; NVIDIA telemetry via `nvidia-smi --query-gpu`, gracefully reports absence |
| `HFTokenStore` / `HFTokenProvider` | `LocalHFTokenStore` / `HFTokenService` | Local JSON token persistence under `data_root/settings.json`; environment `HF_TOKEN` fallback; saved token overrides env |
| `ModelDownloader` | `HuggingFaceDownloader` | Standard-library streaming downloads from official Hugging Face repos with `.part` atomic writes, existing-file skip and token header; never logs tokens |
| `BinaryStream` | `UploadFile.file` / `io.BytesIO` | Runtime-checkable protocol accepted by `UploadItem` |

### Why a demo runtime exists

The domain/application boundary makes it possible to swap only the launcher/inspector for a deterministic simulator, while keeping the queue, persistence, logs, cancellation and artifact collection identical to real runs:

- `DIFFUSION_PIPE_GUI_RUNTIME=demo` is explicit; there is no silent fallback from failed DeepSpeed detection.
- `RuntimeInfo.mode == "demo"` produces visible badges in every relevant UI surface, `Job.runtime_mode == "demo"` persists with the snapshot, and the simulator's stdout begins with `[demo]` plus a no-GPU-training banner.
- Demo files are named `SIMULATION_ONLY_*` JSON placeholders. The simulator writes no model weights.
- Because the demo trainer is a real child process launched via the same `RuntimeLauncher` port, queue tests exercise cancellation, streaming, log parsing, run-directory detection, downloads and recovery for real—not just mocks.

## Request-to-run flow

```text
TrainingPage draft (Zustand, persisted)
   │ debounce 320 ms
   ▼
POST /api/training/preview  ──►  TrainingService.preview()
   │                                TrainingConfigBuilder.prepare()
   │                                  validate name/dataset/model/training/adapter/optimizer/launch/overrides
   │                                  check path safety + runtime readiness
   │                                  render train.toml + dataset.toml, build argv
   ▼
Readiness + Command preview tabs + Add to queue button
   │
POST /api/training/jobs (202)
   │ TrainingService.enqueue(): re-run validation, assign job id, snapshot configs
   ▼
JobQueueService.enqueue() → write data/jobs/<id>/{train.toml,dataset.toml,job.log}, repository.add
   │
POST /api/queue/start (202) → JobQueueService.start_next()
    │ under lock: guard active job + runtime, pick oldest queued by (created_at,id)
    │ transition RUNNING, write snapshots
    │ if deepspeed job references missing managed model files:
    │   log PREPARING MODEL FILES, wait on ModelDownloadService, then launch
    │ else launch immediately
   ▼
_supervise() task: stream stdout/stderr → strip ANSI → log file + incremental log API;
                    parse step/epoch/loss → throttled repo saves;
                    watcher records the newly created timestamped run dir;
                    on exit → completed/failed/cancelled/interrupted + snapshot save
```

TanStack Query polls jobs every 1.4 s while work is active (5 s when idle), logs every 0.7 s while active (2 s otherwise, using a byte-offset cursor), outputs every 1.5 s while active and resources every 3 s. Zustand owns UI concerns (route/hash, selected job/tab, theme, dataset editor state, toast queue) and training drafts; it does not duplicate server state.

## Persistence and job folders

```text
<workspace>/
  models/<preset_id>/<repo>/...  managed in-app downloads (skipped when complete)
  datasets/library/<dataset_id>/<folder_id>/  media + paired <stem>.txt captions
  training_runs/<user output folder>/<timestamped upstream run dir>/...
  .diffusion-pipe-gui/
    jobs.json            queue + job snapshots (config TOML, dataset TOML, argv, status, progress)
    datasets.json        dataset/folder metadata (media is rescanned from disk)
    settings.json        saved Hugging Face token (never returned or logged)
    jobs/<job_id>/
      train.toml         exact bytes written with LF; snapshot used by the job
      dataset.toml       snapshot of the rendered dataset config
      job.log            queue/start/end headers + redacted stdout/stderr
    tmp/                 transient zip archives (removed after download)
```

- Outputs are isolated by job `run_dir` (the timestamped directory created inside the user's output folder). Downloads resolve only inside that directory and reject `..`/absolute paths; zip archives are built from the same file list and skip symlinks.
- Deleting a job removes its record and job snapshot folder; collected training outputs remain in `training_runs/`.
- `recover_running_jobs()` runs in the FastAPI lifespan and converts any persisted `running` job to `interrupted` with a retry hint.
- A single uvicorn worker is mandatory. The queue's asyncio lock and active task live in that process; the container entrypoint and all docs pin `--workers 1`.

### MCP request path

```text
AI client ──Streamable HTTP POST /api/mcp──► FastAPI middleware (Fetch-Metadata, Auth)
                                               │
                                               ▼
                                        FastMCP ASGI app (stateless, JSON)
                                               │  tool call
                                               ▼
                               Loopback (httpx.ASGITransport, forwarded headers)
                                               │
                                               ▼
                          existing REST route ──► application service ──► domain/ports
```

`Loopback` creates no socket and calls no service directly, so the middleware, validation, domain exception mapping, queue locks and snapshots are the same ones the GUI uses. `path_segment()` rejects empty, `.`, `..` and names containing `/`, `\` or NUL before a value becomes a URL path segment, because `%2F` is decoded and dot segments are resolved inside the in-process transport. Tools compact the REST results for agents, drop nulls and cap/paginate lists. A missing id becomes an HTTP error with a hint to call the matching list/get tool; per-item caption/media batch failures are returned as data instead of aborting the whole batch.

`DIFFUSION_PIPE_GUI_MCP=0` skips building the FastMCP app and leaves `/api/mcp` as an ordinary 404. When enabled, the plain Starlette `Route` is appended before the SPA mount, so `/api/mcp` matches exactly and `/api/mcp/` gets the normal redirect. The MCP lifespan is entered inside `factory.lifespan` after queue recovery and before job/download shutdown.

## Runtime adapters: real vs demo

The real runtime check requires **all** of: Linux platform, diffusion-pipe directory, `train.py`, the configured Python interpreter and a DeepSpeed launcher. Native Windows gets an actionable explanation pointing to WSL 2/Linux/Docker. Demo runtime is always considered ready but carries its own description and warning surfaces.

Real command shape (built by `TrainingConfigBuilder.build_argv`):

```text
<venv>/bin/deepspeed --num_gpus <N> <dp_dir>/train.py --deepspeed --config <job>/train.toml
    [--cache_only] [--regenerate_cache] [--trust_cache]
    [--resume_from_checkpoint | --resume_from_checkpoint=<folder>] --master_port <port>
```

The demo launcher uses the same flags to invoke `simulate_train.py` with the configured Python interpreter; the simulator ignores real model files and only reads the configs to drive its progress/output simulation.

`LocalProcessLauncher` removes `DIFFUSION_PIPE_GUI_PASSWORD` from the inherited environment, sets `PYTHONUNBUFFERED=1`, and adds the demo step delay only in demo mode. `HF_TOKEN` is intentionally inherited for gated model loading during real runs; it is never written into configs, errors or logs by the backend. Logs are streamed from stdout+stderr into a file and returned through an offset-based API so a reconnecting UI never duplicates earlier bytes.

## Security and path invariants

1. **Workspace confinement** — `validate_relative_folder` rejects absolute paths, drive letters, control chars, Windows-reserved names, invalid characters, `.`/`..` segments and trailing-dot/space tricks. `resolve_in_workspace` proves the resolved candidate stays inside the workspace. `TrainingConfigBuilder` additionally rejects output folders that overlap `workspace/datasets` or the app data root (including ancestors).
2. **No arbitrary writes in TOML overrides** — training overrides reject `output_dir`, `dataset`, `adapter`, `model.type` and `monitoring` at top level; any key containing `api_key`, `token`, `secret` or `password` is rejected recursively. Dataset-level advanced overrides reject any key containing `directory`, `path` or `dir`, so managed folder entries, cache locations and other write paths stay under the workspace. Other paths in overrides are read-only inputs to the trainer.
3. **Uploads** — names are reduced to safe basenames (path segments discarded), invalid Windows characters/reserved names/hidden names rejected, and size limited per file. File writes use temp files + `os.replace`. Symlink outputs are skipped in listings/zips.
4. **Process launch** — argv arrays only; no shell. Cancellation sends `SIGTERM` then `SIGKILL` to the process group (POSIX) or `taskkill /T /F` (Windows). Shutdown terminates the child and marks the job interrupted.
5. **Auth** — optional password via env; random generated container password printed once; HttpOnly + SameSite=Strict session cookie (Secure optional); bearer password accepted; constant-time comparisons; global login backoff; logout removes the in-memory grant. Sessions are lost on restart.
6. **Browser boundaries** — no CORS middleware; cross-site fetch-metadata requests are rejected; Vite development proxy keeps `/api` same-origin. There is no WebSocket channel; all realtime features are polling, so proxy WebSocket support is not required.
7. **Explicit demo** — a job is always stamped with `runtime_mode`; outputs and UI mark simulation. Passing `DIFFUSION_PIPE_GUI_RUNTIME=demo` is the only way to enable it.
8. **MCP boundary** — `/api/mcp` sits behind the same `AuthMiddleware` and `FetchMetadataMiddleware` as every `/api` route. When a password is set, agents need `Authorization: Bearer <password>`; failed attempts share the same global login backoff as the GUI. On a loopback bind FastMCP's `auto` host/origin guard rejects rebound `Host` headers (421) and cross-origin browser `Origin` headers (403); non-loopback Docker/proxy binds remain reachable by their proxy hostname. There is no OAuth. The loopback REST hop validates path segments and forwards credentials, and `DIFFUSION_PIPE_GUI_MCP=0` removes the endpoint entirely.

These controls reduce accidental damage and casual abuse; they are not a container sandbox. As with any training cockpit, whoever can reach the GUI can influence training jobs and workspace files. Use isolated instances and a strong password for shared or public deployments.

## Extending the app

- **New preset**: add a `Preset` in `domain/presets.py` with typed `ModelField`s, placeholders, defaults and capability flags; add/enable coverage in `test_training_preview.py` (all presets are generated and validated). If the model needs a new top-level/table shape, extend the template resolver rather than adding UI conditionals.
- **New application feature**: define strict input/output models, add a port method or use case if I/O or external services are involved, then implement in infrastructure and expose a thin route + response schema. Add tests at the policy/use-case/HTTP layer as appropriate.
- **New frontend page/panel**: add a typed hook in `src/api/hooks.ts`, keep server-derived data in TanStack Query and local/UI state in Zustand. Reuse `Field`, `Modal`, `CodeBlock`, `StatusPill` and the design tokens rather than introducing new colours or fonts.
- **Different runtime**: implement `RuntimeLauncher`/`RunningTraining` or `RuntimeInspector`; wire it in `AppContainer.build`. The queue and UI should not need changes beyond runtime labels.
- **New agent capability**: add a tool in `mcp_server/tools_*.py` that calls the matching REST route through `Loopback` and shapes a compact result. If the capability is missing from REST/services, add the strict DTO and application/route first; do not put domain logic inside an MCP tool. Update `instructions.py`, `docs/mcp.md`, the tool catalog test and the API docs together.

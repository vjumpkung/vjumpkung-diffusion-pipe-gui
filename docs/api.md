# HTTP API

Base URL: same origin as the SPA (local default `http://127.0.0.1:8000`). All routes are under `/api`. Interactive OpenAPI docs are available at `/api/docs`; the schema at `/api/openapi.json` (both require authentication when a password is configured). Request/response bodies are strict Pydantic models; unknown request keys are rejected.

## Authentication

When `DIFFUSION_PIPE_GUI_PASSWORD` is unset and auth is not required, all `/api` routes are open. When a password is configured:

- Send the `dpg_session` cookie set by login, or `Authorization: Bearer <password>`.
- Unauthenticated protected requests return `401 {"detail":"Authentication required."}`.
- Public routes: `GET /api/health`, `GET /api/auth/status`, `POST /api/auth/login`, `POST /api/auth/logout`.
- Cross-site browser requests (`Sec-Fetch-Site: cross-site`) are rejected with `403`.

| Method | Path | Body / response |
|---|---|---|
| `GET` | `/api/auth/status` | `{required: bool, authenticated: bool}` |
| `POST` | `/api/auth/login` | `{password: string}` → `204`, sets HttpOnly SameSite=Strict `dpg_session` cookie. Wrong password `401`; after five failures a global 30 s backoff returns `429` with `Retry-After`. |
| `POST` | `/api/auth/logout` | No body → `204`, invalidates the cookie's session and clears cookie. |

## System and presets

| Method | Path | Response |
|---|---|---|
| `GET` | `/api/health` | `{status: "ok"}` |
| `GET` | `/api/system/status` | System status: version, runtime (`mode`, `ready`, `problem`, `hint`, paths, commit, description), workspace/data/job/dataset/training paths, limits, upstream pin, auth flags, `hf_token_configured` and `hf_token_source` (`settings`, `environment` or `none`). The token value is never returned. |
| `GET` | `/api/system/runtime` | `{runtime: RuntimeInfo}` |
| `GET` | `/api/system/resources` | `{resources: {captured_at, cpu_percent, cpu_logical_cores, cpu_physical_cores, ram_total_bytes, ram_used_bytes, gpus: [{index,name,utilization_percent,memory_used_bytes,memory_total_bytes,temperature_c}], gpu_error}}` |
| `GET` | `/api/presets` | `{presets: [{id,name,model_type,summary,media_kind,supports_lora,supports_full_finetune,output_format,dataset_hint,tags,fields,downloads,download_paths,training_defaults,optimizer_defaults,adapter_defaults}]}`. Each `downloads` item is `{label,repo,files:[string],targets:[{field,path}],auto_download,note}` with a Hugging Face repository id (`repo`), expected file paths (`files`, empty when the whole repository is needed), mapping from model path fields to downloaded files/repo roots and whether the built-in downloader fetches it automatically. `download_paths` is `[{field,path}]` with the workspace paths fresh training drafts use for that preset. |

`GET /api/system/status` and resources may be polled. The frontend polls status every 15 s, resources every 3 s on the Jobs page, and jobs/logs/outputs as described below.

## Settings and model downloads

| Method | Path | Body / response |
|---|---|---|
| `PUT` | `/api/settings/hf-token` | `{token: string}` → `{configured: bool, source}` where `source` is `settings`, `environment` or `none`. Saves/overrides the Hugging Face token locally; rejects empty, whitespace-containing or overlong tokens with `422` (`field: "token"`). The value is never returned by any endpoint. |
| `DELETE` | `/api/settings/hf-token` | No body → `204`. Clears the saved token and falls back to the startup `HF_TOKEN` environment value, if any. |
| `GET` | `/api/downloads` | `{tasks: [{id,preset_id,preset_name,status,destination,downloaded_bytes,total_bytes,files_downloaded,files_total,current_file,error,created_at,started_at,finished_at}], presets: [{preset_id,downloaded,files_total,files_existing,destination}]}`. Tasks are newest first and live in memory; `presets` reflects whether each preset's managed workspace targets exist. |
| `POST` | `/api/downloads` | `202 {task}`. Body `{preset_id}`. Starts a background download of that preset's auto-download Hugging Face repositories into `<workspace>/models/<preset_id>/<repo>/...`; if an active task for the preset already exists, that task is returned. Existing complete files are skipped; errors are surfaced on the task without exposing the token. Unknown presets return `404`. |

Downloads use the token saved in Settings first, then `HF_TOKEN` from the backend environment. The downloader writes files atomically through `.part` files, preserves repository-relative paths, and runs in the single backend process; restarting the backend cancels in-flight tasks (already downloaded files remain and are skipped on retry). Frontend polling uses 1.5 s while a download task is active and 5 s otherwise.

## Training preview and queueing

### Request body (used by preview and create job)

```json
{
  "name": "Nocturne SDXL LoRA",
  "preset_id": "sdxl",
  "adapter_mode": "lora",
  "output_folder": "training_runs/sdxl-nocturne",
  "dataset_id": "ds_…",
  "model": {"checkpoint_path": "/workspace/models/sdxl.safetensors", "dtype": "bfloat16", "unet_lr": "4e-5", "text_encoder_1_lr": "2e-5", "text_encoder_2_lr": "2e-5"},
  "training": {"epochs": 12, "max_steps": null, "micro_batch_size_per_gpu": 1, "pipeline_stages": 1, "gradient_accumulation_steps": 1, "gradient_clipping": 1.0, "warmup_steps": 100, "lr_scheduler": "constant", "blocks_to_swap": null, "activation_checkpointing": "true", "save_every_n_epochs": 2, "checkpoint_every_n_minutes": 120, "save_dtype": "bfloat16", "caching_batch_size": 4, "steps_per_print": 1, "compile": false, "video_clip_mode": "single_beginning"},
  "adapter": {"rank": 16, "dtype": "bfloat16", "dropout": 0},
  "optimizer": {"type": "adamw_optimi", "lr": 4e-5, "betas": "0.9, 0.99", "weight_decay": 0.01, "eps": 1e-8, "gradient_release": false},
  "launch": {"num_gpus": 1, "cache_only": false, "regenerate_cache": false, "trust_cache": false, "resume_mode": "none", "checkpoint_name": "", "master_port": 29500},
  "overrides_toml": ""
}
```

Form fields are nullable in the API so incomplete input can be previewed. `model` is a string map keyed by the preset's `fields[].key` (selects, paths, numeric strings such as `"4e-5"`). `training` missing fields use preset defaults; `max_steps` and `blocks_to_swap` may be explicitly `null`. `betas` accepts a list or a comma-separated string. `adapter` is ignored for `adapter_mode: "full"`.

| Method | Path | Result |
|---|---|---|
| `POST` | `/api/training/preview` | Always `200` for schema-valid request bodies, even when configuration is invalid. Returns `valid`, `errors[{field,message,severity}]`, `warnings`, `checks[{id,label,ok,detail}]`, `runtime`, `preset_id`, `preset_name`, `model_type`, `output_dir`, `dataset_name`, `dataset_media_count`, `dataset_toml`, `config_toml`, `argv`, `command`, `launch`. `config_toml`, `dataset_toml` and `command` are `null` when the config cannot be generated. Writes nothing. |
| `POST` | `/api/training/jobs` | `202` with a Job resource (see below), status `queued`. Validation problems return `422` with `{detail, errors}`. A real runtime that is not ready returns `409`. Preview does **not** queue; this call snapshots configs and creates `data_root/jobs/<id>/`. |

Readiness checks: `job_name`, `dataset`, `model`, `output`, `training`, `runtime`, `config`. The runtime check reports the demo runtime description in demo mode. Errors carry field keys such as `name`, `dataset_id`, `output_folder`, `model.checkpoint_path`, `training.pipeline_stages`, `launch.num_gpus`, `launch.resume_mode`, `adapter.rank`, `optimizer.lr`, `optimizer.betas`, `optimizer.gradient_release`, `overrides_toml`, `runtime`.

Validation highlights: `num_gpus` must be divisible by `pipeline_stages`; `blocks_to_swap > 0` requires LoRA and one pipeline stage; gradient release is AdamW8bitKahan-only and requires `pipeline_stages == num_gpus`; full fine-tune must be supported by the preset; specific resume requires an existing checkpoint folder; latest resume requires at least one existing run folder. In the `deepspeed` runtime, an empty required model path (or a missing path that matches a preset download target) resolves to its managed workspace target; a `model` warning notes that missing files will download automatically before the run starts. Paths with no managed target still fail existence validation. Overrides reject `output_dir`, `dataset`, `adapter`, `monitoring`, `model.type` and secret-looking keys, and must parse as TOML.

## Jobs and queue

A Job resource contains: `id,name,preset_id,preset_name,model_type,adapter_mode,dataset_id,dataset_name,output_folder,output_dir,config_toml,dataset_toml,launch,argv,command,runtime_mode,status,created_at,started_at,finished_at,error,returncode,pid,run_dir,progress{step,max_steps,epoch,total_epochs,loss},cancel_requested`. `status` is one of `queued`, `running`, `completed`, `failed`, `cancelled`, `interrupted`. `runtime_mode` is `deepspeed` or `demo`. Both `config_toml` and `dataset_toml` are immutable snapshots; `command` is the exact stored argv joined for display.

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/api/jobs` | `{jobs: [...]}` newest first by `created_at`. Frontend polls active queues every 1.4 s and idle every 5 s. |
| `POST` | `/api/queue/start` | `202 {job}`. Under a lock, rejects `409` if a job is running, runtime is not ready or the queue is empty. Claims the oldest queued run, writes snapshots, and starts supervision. In the `deepspeed` runtime, if the job config references missing managed model files, the job enters `running` and downloads them first (`PREPARING MODEL FILES` / `MODEL DOWNLOAD COMPLETE` in the log) before launching the trainer; download failure marks the job `failed`. |
| `GET` | `/api/jobs/{id}` | Job resource; `404` if missing. |
| `POST` | `/api/jobs/{id}/cancel` | `200` Job resource. Queued → `cancelled` immediately. Running → sets `cancel_requested`, terminates the process tree and awaits supervision; typical result is `cancelled`. Terminal jobs return `409`. |
| `POST` | `/api/jobs/{id}/retry` | `202 {job}`. Only `failed`, `cancelled` or `interrupted` jobs. Creates a new queued job named `<old> (retry)` with a new id/job folder and copied configs; never mutates the old job. |
| `DELETE` | `/api/jobs/{id}` | `204`. Not allowed while running (`409`). Removes the job record and `jobs/<id>/` snapshots/log; collected files under the output folder are left in place. |
| `GET` | `/api/jobs/{id}/logs?offset=0&limit=262144` | `{content,next_offset,total_size,reset}`. Reads at most 256 KiB of UTF-8 log text from a byte offset. If offset is negative or beyond EOF, `reset: true` and the read restarts at 0. Poll with the previous `next_offset`. |
| `GET` | `/api/jobs/{id}/outputs` | `{job_id,run_dir,output_dir,files:[{path,name,size,modified_at,kind,download_url}],total_size,count,available}`. Files are scoped to the job's current `run_dir`, skip hidden files and symlinks. `kind` is `config`, `checkpoint`, `adapter` or `other`. |
| `GET` | `/api/jobs/{id}/files?path=<relative>` | Streams a file from the job's run folder with `Content-Disposition` download. Rejects absolute/`..` paths and paths resolving outside the run folder (`404`). |
| `GET` | `/api/jobs/{id}/download` | Streams a zip of all listed output files; `404` when no outputs exist. The temporary archive is removed after the response. |

While running, the supervisor writes the queue/start/end header and each ANSI-stripped stdout/stderr line to `jobs/<id>/job.log`. Jobs that need model files log a preparation header, wait for the shared download task, and then launch the trainer under the same supervision task. Step/epoch/loss updates are extracted from DeepSpeed-style (`step=…`, `Started new epoch:` …) and simulator (`[Step 0001/0010] epoch=1 loss=…`) lines and saved at most every ~0.4 s. A failure message contains the exit code plus the last error-looking line. Ctrl-C/shutdown or backend restart marks a running job `interrupted` with a retry hint; cancelling during preparation marks it `cancelled`. `startup` recovery converts persisted `running` jobs to `interrupted`.

### Queue state

There is no synthetic “paused” field in the API: the worker is idle unless a job is `running`; queued jobs wait until an explicit `POST /api/queue/start`. After a job finishes, the next queued job does **not** start automatically. This makes Start next deterministic and matches the Jobs page's queue summary (`Queue empty`, `Worker idle`, `Training`).

## Datasets

Dataset detail fields: `id,name,description,options,folders[{id,name,num_repeats,path,media_count,captioned_count,media:[{media_name,stem,kind,size,caption,has_caption}]}]`, plus `media_count,captioned_count,image_count,video_count,created_at,updated_at`. Dataset summary (list) has `id,name,description,resolutions,folders,media,captioned,images,videos,created_at,updated_at`.

`options`: `{resolutions: int[], enable_ar_bucket, min_ar, max_ar, num_ar_buckets, frame_buckets: int[], skip_empty_caption, caption_prefix, cache_shuffle_num, cache_shuffle_delimiter, advanced_toml}`. `advanced_toml` holds optional top-level dataset TOML (for example Cosmos `size_buckets`) merged into the generated dataset config after the form fields. Invalid TOML or keys containing `directory`, `path` or `dir` are rejected with `422` (`field: "advanced_toml"`); managed folder entries and path-bearing options cannot be overridden.

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/api/datasets` | `{datasets: [DatasetSummary]}` newest updated first. |
| `POST` | `/api/datasets` | `201` Dataset detail. Body `{name, description?, options?}`. Creates a first folder named `images`; IDs like `ds_<12hex>`, `fd_<12hex>`. Names are unique case-insensitively. |
| `GET` | `/api/datasets/{id}` | Dataset detail. |
| `PATCH` | `/api/datasets/{id}` | Dataset detail. Body `{name, description, options}` (complete options). |
| `DELETE` | `/api/datasets/{id}` | `204`. Removes metadata and the managed dataset/library folder. |
| `GET` | `/api/datasets/{id}/config` | `{dataset_id, toml}` generated dataset TOML. |
| `POST` | `/api/datasets/{id}/folders` | `201` Dataset detail. Body `{name, num_repeats}` (`num_repeats` 1–1000). |
| `PATCH` | `/api/datasets/{id}/folders/{folder_id}` | Dataset detail. Rename/repeat count update. |
| `DELETE` | `/api/datasets/{id}/folders/{folder_id}` | Dataset detail. Removing the last folder returns `422`. |
| `POST` | `/api/datasets/{id}/folders/{folder_id}/uploads` | Multipart field `files` repeated for images/videos and optional `.txt` captions; there is no limit on the number of files per request. Returns Dataset detail. Files are staged to temporary files and written atomically; images/videos and captions are limited to the configured per-file byte limit (`413` on exceed). Unsupported files and names that cannot be stored safely are skipped; duplicate names within a request (case-insensitive) or a media name differing only by letter case from an existing media file → `422`; a request with no usable media or matching caption → `422`. Filenames are reduced to safe basenames. Captions pair by filename stem case-insensitively; a caption-only request updates captions for existing media; unmatched `.txt` files are ignored. The web UI uploads selected files sequentially, one per request, media before captions. |
| `PATCH` | `/api/datasets/{id}/folders/{folder_id}/media/{media_name}` | Body `{caption}`; writes `<stem>.txt` and returns Dataset detail. Max 20,000 characters; empty string creates an empty (present) caption. |
| `DELETE` | `/api/datasets/{id}/folders/{folder_id}/media/{media_name}` | Removes the media and its caption if no sibling shares the stem; returns Dataset detail. |
| `GET` | `/api/datasets/{id}/folders/{folder_id}/media/{media_name}` | Serves the media file inline (`Cache-Control: no-cache`) for browser thumbnails/previews. Videos are served as files; the UI shows a placeholder rather than decoding them. |

Errors follow `{detail: string, field?: string, errors?: ValidationIssue[]}`. Unknown resources return `404`; invalid input `422`; conflicts/state errors `409`; oversize uploads `413`; auth failures `401`/`429`; cross-site browser API requests `403`.

## MCP endpoint

`/api/mcp` is the built-in [MCP](mcp.md) endpoint. It is a FastMCP Streamable HTTP
server (stateless, JSON responses), mounted in the same FastAPI process and using the
same `/api` middleware. It is not included in the OpenAPI schema.

| Aspect | Behaviour |
|---|---|
| Path | `/api/mcp` (use it without a trailing slash; a trailing slash returns `307`) |
| Methods | MCP `POST` JSON-RPC (`initialize`, `tools/list`, `tools/call`); `GET` returns `405` |
| Auth | Same password as the GUI; agents send `Authorization: Bearer <password>`. A valid `dpg_session` cookie also works. No OAuth and no `WWW-Authenticate` challenge. |
| Guards | Cross-site Fetch-Metadata requests are `403`; on a loopback bind FastMCP rejects rebound `Host` (`421`) and cross-origin browser `Origin` (`403`). Request bodies over 4 MiB are rejected with `413`. |
| Disable | Set `DIFFUSION_PIPE_GUI_MCP=0` before startup; `/api/mcp` then returns the normal unknown-route `404` and the rest of the API is unchanged. |
| Tools | 34 tools: system/presets/settings (4), datasets/folders/media/captions (14), downloads (4), training/jobs/queue/outputs (12). See [MCP — the tools](mcp.md#the-tools). |

The tools are thin in-process clients of the REST routes above (they create no second
queue or worker), so validation, safe paths, snapshots, logs, output URLs and status
codes keep their REST semantics. Agent-facing results are compact JSON with bounded
lists and pagination; the catalogue includes `preview_training`, `submit_training_job`
and `start_next_job` (the queue still never starts automatically). MCP does not add
pause/reorder queue endpoints, download cancellation, workspace browsing or dataset
TOML import. Tool calls with a long wait (`wait_for_job`, `get_download`) block for at
most 55 seconds and can be called again. See [MCP for AI agents](mcp.md) for client
setup, the full tool table, security notes and troubleshooting.

## Static SPA and caching

When `backend/web/index.html` exists, `/` and non-API routes are served by `SpaStaticFiles`:

- unknown `/api/*`, `/.well-known/*` and missing hashed `/assets/*` paths return 404 rather than `index.html`;
- hashed `assets/*` responses receive `Cache-Control: public, max-age=31536000, immutable`;
- `index.html`, favicon, fonts and fallbacks receive `Cache-Control: no-cache`.

If the frontend has not been built, `GET /` returns `503` with an actionable JSON message while `/api` continues to work for frontend development through Vite's proxy.

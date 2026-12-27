# MCP: let an AI agent run Diffusion Pipe GUI

## What it is

Diffusion Pipe GUI has a built-in [Model Context Protocol](https://modelcontextprotocol.io)
(MCP) server. It lets an AI agent such as Claude Code, Claude Desktop or Cursor manage
datasets, download models, preview training configs, queue jobs, follow logs and collect
outputs — with the same validation, workspace limits and queue rules as the web interface.

- It is part of the app: no extra program, port or separate login.
- It is **on by default** at `/api/mcp` on the same address and port as the GUI.
- It offers **34 tools**, each a thin wrapper around the app's own REST API.
- It uses the stateless, JSON-response **Streamable HTTP** transport of MCP.
- Clients that can only start a local program can use the small `fastmcp-remote` bridge,
  described under [Claude Desktop](#claude-desktop).

The server runs inside the single backend worker, so tools share the same job queue,
download tasks and workspace files as the GUI. A separate MCP process never creates a
second queue or touches the queue state directly.

## The URL

Use the GUI address plus `/api/mcp`, without a trailing slash. A trailing slash answers
with a `307` redirect; some MCP clients do not follow that for `POST` or drop the
`Authorization` header behind an HTTPS proxy.

| How you run the app | MCP URL |
|---|---|
| `run.ps1 -Browser` or `run.sh --browser` | `http://127.0.0.1:8000/api/mcp`. The port is `8000` unless changed with `-Port` / `--port` or `DIFFUSION_PIPE_GUI_PORT`. The browser launcher prints the exact URL. |
| Desktop window (`run.ps1`, `run.sh`, `python -m app.desktop`) | `http://127.0.0.1:17861/api/mcp`, only while the window is open. If that port is taken, a free port is chosen; read the console line `MCP endpoint (while this window is open): ...`. |
| Uvicorn manually | `http://127.0.0.1:<port>/api/mcp` |
| Docker on your own machine | `http://localhost:8000/api/mcp` |
| Runpod | `https://<POD_ID>-8000.proxy.runpod.net/api/mcp` |
| Vast.ai | `http://<PUBLIC_IP>:<MAPPED_PORT>/api/mcp`, where the public address and port map to container port `8000` |

**Vast.ai through an SSH tunnel.** A Vast.ai port is plain `http://` on a public address.
To keep the password off the open internet, forward the port over SSH and use `localhost`:

```bash
ssh -p <SSH_PORT> root@<IP> -L 8000:localhost:8000
```

Leave that terminal open, then use `http://localhost:8000/api/mcp`.

## Authentication

| Where | Password |
|---|---|
| Local browser or desktop | None by default. Set `DIFFUSION_PIPE_GUI_PASSWORD` before starting to require one. |
| Docker, Runpod, Vast.ai | Yes. The container generates a random password at each start and prints it in the log as `GUI password: ...`. Set `DIFFUSION_PIPE_GUI_PASSWORD` to choose a stable password. |

When a password is active, the client sends it with every request:

```text
Authorization: Bearer <password>
```

The server has no OAuth login page for agents. When the header is missing or wrong the
endpoint answers `401`. A browser session cookie from the normal GUI login also works,
but MCP clients should use the static Bearer header. There is no separate agent token.

**Wrong passwords lock everyone out for a while.** The login page and every Bearer client
share one failure counter. After five wrong passwords in a row, every password check is
refused with `429` for up to a minute, and the lock grows with further failures. If a
Docker restart generates a new password, update the client header and stop any client
that still sends the old one. Already signed-in browser sessions remain valid.

## Connect a client

Replace `<URL>` with the address from the table above and `<password>` with your
password. Omit the header when no password is configured.

### Claude Code

```bash
# local, no password
claude mcp add --transport http diffusion-pipe-gui http://127.0.0.1:8000/api/mcp

# with a password
claude mcp add --transport http diffusion-pipe-gui <URL> \
  --header "Authorization: Bearer <password>"
```

To share a project setup without writing the password into a file, create `.mcp.json` in
the project and read the password from an environment variable:

```json
{
  "mcpServers": {
    "diffusion-pipe-gui": {
      "type": "http",
      "url": "https://<POD_ID>-8000.proxy.runpod.net/api/mcp",
      "headers": {
        "Authorization": "Bearer ${DPG_PASSWORD}"
      }
    }
  }
}
```

Set `DPG_PASSWORD` in the shell that starts Claude Code. Run `/mcp` inside Claude Code to
check that `diffusion-pipe-gui` is connected.

### Claude Desktop

Claude Desktop starts local programs. Reach the HTTP endpoint through
[`fastmcp-remote`](https://pypi.org/project/fastmcp-remote/), started with `uvx` (the
local installer adds `uv`; otherwise install [uv](https://docs.astral.sh/uv/)). Open
**Settings > Developer > Edit Config** and add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "diffusion-pipe-gui": {
      "command": "uvx",
      "args": [
        "fastmcp-remote",
        "https://<POD_ID>-8000.proxy.runpod.net/api/mcp",
        "--header",
        "Authorization:${AUTH_HEADER}"
      ],
      "env": {
        "AUTH_HEADER": "Bearer <password>"
      }
    }
  }
}
```

For a local server without a password, stop the bridge from starting an OAuth sign-in:

```json
{
  "mcpServers": {
    "diffusion-pipe-gui": {
      "command": "uvx",
      "args": [
        "fastmcp-remote",
        "http://127.0.0.1:8000/api/mcp",
        "--auth",
        "none"
      ]
    }
  }
}
```

Restart Claude Desktop afterwards. `npx mcp-remote <URL> --header
"Authorization:${AUTH_HEADER}"` works the same way if you prefer Node.js.

### Cursor and other clients

In Cursor, put this in `~/.cursor/mcp.json` (or `.cursor/mcp.json` in a project):

```json
{
  "mcpServers": {
    "diffusion-pipe-gui": {
      "url": "http://127.0.0.1:8000/api/mcp",
      "headers": {
        "Authorization": "Bearer <password>"
      }
    }
  }
}
```

Any client that supports remote MCP servers with custom headers works. The settings are
the URL, the Streamable HTTP transport (called `http` in most clients), and the
`Authorization` header when a password is active.

## The tools

The agent also receives a short workflow guide when it connects, so you do not have to
explain the order of the steps. All tools return compact JSON (except TOML text and image
content noted below), omit null fields and use bounded lists with `next_offset`.

### System, presets and settings

| Tool | What it does |
|---|---|
| `get_overview` | Start here: runtime readiness (`demo` or `deepspeed`), active and queued jobs, active downloads, HF token status and optionally GPU/CPU/RAM usage. |
| `list_presets` | The 30 training presets in compact form, filterable by image/video and full-fine-tune support. |
| `get_preset` | One preset's model fields, training/optimizer/adapter defaults, official downloads, workspace download paths, a ready-to-fill `request_template` and `missing_required` fields. |
| `set_hf_token` | Store or clear the Hugging Face token used for gated downloads and real training. The value is never returned or logged. |

### Datasets, folders, media and captions

| Tool | What it does |
|---|---|
| `list_datasets` | The managed datasets with folder, media and caption counts. |
| `get_dataset` | One dataset's options and folders with their ids, optionally including media. |
| `create_dataset` | Create a dataset with its first `images` folder; optional resolutions, buckets, caption and advanced TOML options. |
| `update_dataset` | Change name, description and/or options; omitted values keep their current values. |
| `delete_dataset` | Delete a dataset, its metadata and managed media. Past job outputs remain. |
| `export_dataset_toml` | Return the rendered dataset TOML as plain text. |
| `add_dataset_folder` | Add a media folder with a repeat count. |
| `update_dataset_folder` | Rename a folder or change repeats; omitted fields are preserved. |
| `delete_dataset_folder` | Delete a folder with its media and captions (the last folder is protected). |
| `list_dataset_media` | Page through media with captions; filter to missing captions or one folder. |
| `upload_dataset_media` | Upload one image or video from base64 (max 3 MB decoded) with an optional caption. |
| `view_dataset_media` | Return one image as image content (max 2 MiB). |
| `set_captions` | Write or replace `.txt` captions for up to 500 files by name or stem. |
| `delete_dataset_media` | Delete up to 500 media files/captions by name or stem; each is reported separately. |

Large files and batches can use the multipart REST route
`POST /api/datasets/{dataset_id}/folders/{folder_id}/uploads` with the `files` field, as
documented in [HTTP API](api.md#datasets).

### Model downloads

| Tool | What it does |
|---|---|
| `list_download_catalog` | Presets with official Hugging Face repos/files and how many managed files already exist. |
| `start_model_download` | Start downloading a preset's model files in the background. |
| `list_downloads` | Downloads started since the backend launched, newest first; optionally active only. |
| `get_download` | One download's progress; can wait up to 55 seconds for completion. |

### Training and jobs

| Tool | What it does |
|---|---|
| `preview_training` | Validate a structured training request and show its command/configs; writes nothing. |
| `submit_training_job` | Snapshot the configs and add a queued job. It does not start. |
| `list_jobs` | Jobs newest first, with status filter, pagination and queue positions. |
| `get_job` | One job: status, progress, output folder and full error. |
| `wait_for_job` | Wait up to 55 seconds for a status change or terminal state. |
| `get_job_logs` | Cleaned log tail, or follow new whole lines from a previous byte offset. |
| `list_job_artifacts` | Paginated output files with download URLs and an all-files zip URL. |
| `get_job_config` | The immutable `train.toml`, `dataset.toml`, argv, command and launch options. |
| `cancel_job` | Cancel a queued or running job; a running job's process tree is killed. |
| `retry_job` | Queue a new copy of a failed, cancelled or interrupted job. |
| `delete_job` | Delete a job's record and snapshots; training outputs are never deleted. |
| `start_next_job` | Start the oldest queued job (queue position 0). |

### Things an agent should know

- **The queue never auto-starts.** `submit_training_job` only queues. Call
  `start_next_job` to run exactly one job; when it finishes, the next queued job does not
  start until `start_next_job` is called again. Cancelling also does not start the next
  job.
- **Training requests are structured.** `model` maps the preset's field keys to strings.
  `training`, `adapter`, `optimizer` and `launch` are typed objects matching the fields in
  `get_preset.request_template`. Omitted values use preset defaults. Unknown keys are
  rejected with validation details. `overrides_toml` is for advanced upstream options.
- **Jobs snapshot configs, not media.** Editing a dataset's options/name is snapshot-safe,
  but changing media, captions or folders while a job that uses the dataset is queued or
  running can break that run. Let jobs finish or cancel them first.
- Relative `output_folder` values must stay inside the workspace and out of managed
  dataset/app-data folders. Model paths follow `get_preset.download_paths` or readable
  local locations.
- MCP-specific limits: image/video upload is base64 and capped at 3 MB decoded, image
  viewing at 2 MiB, one MCP request body at 4 MiB. Use the REST upload route for large
  files or batches.
- The built-in download manager has no cancel tool and keeps progress tasks in memory;
  tasks are lost on restart, while completed files remain and are skipped on retry.
- There are no queue pause/reorder tools, no workspace file browser and no dataset TOML
  import tool in this version. Use the REST API or GUI for operations the app does not
  expose.

## A typical session

A good agent follows roughly this order:

1. `get_overview` — check runtime readiness (`runtime.ready`), active/queued jobs and
   active downloads.
2. `list_presets` and `get_preset` — choose a preset and copy its `request_template`.
3. `list_download_catalog` and `start_model_download` — start missing model files, then
   `get_download(download_id, wait_seconds=50)` until `completed`. Gated models need an
   HF token first (`set_hf_token` or `HF_TOKEN`).
4. `create_dataset` (or `list_datasets`), `add_dataset_folder`, `upload_dataset_media`
   per file, `list_dataset_media(only_missing_captions=true)` and `set_captions`.
5. Fill the preset template with `name`, `dataset_id`, `output_folder`, model values and
   any training changes, then call `preview_training`. Fix every entry in `errors`.
6. `submit_training_job`, then `start_next_job`.
7. `wait_for_job` and `get_job_logs` to follow progress. Call `start_next_job` again for
   the next queued job.
8. `list_job_artifacts` for output files/download URLs, and `get_job_config` for the exact
   rendered configs.

You can watch the same run in the GUI at the same time: jobs, datasets, downloads and
logs are the same records the pages poll.

## Security

- **Whoever has the MCP URL and password controls the machine**, exactly like someone
  signed in to the GUI: they can queue training, edit or delete managed data, download
  models and read training configs/logs. Treat the password like a server password.
- **On plain `http://` (for example Vast.ai) the password travels in clear text.** Prefer
  an SSH tunnel or HTTPS proxy. Do not commit the password; use environment-variable
  substitution in client configuration and do not paste it into a chat.
- **The Docker password changes at every start** unless you set
  `DIFFUSION_PIPE_GUI_PASSWORD`. Update the client header after a restart.
- **Fetch-Metadata is enforced:** cross-site browser requests to `/api` are rejected with
  `403`, and there is no CORS. On loopback binds FastMCP also rejects rebound `Host` and
  cross-origin `Origin` headers (`421`/`403`), which protects local desktop/browser use
  from DNS-rebinding pages. Non-loopback deployments (Docker/proxies) remain reachable by
  their proxy hostname, so protect them with a strong password or a TLS/authenticated
  proxy.
- **The HF token passed to `set_hf_token` travels through the conversation with the AI
  client** and is persisted in `<data_root>/settings.json`. Prefer `HF_TOKEN` in the
  environment when you do not want it in the conversation. The token value is never
  returned, logged or written into job snapshots.
- Workspace-only write paths, no-shell process launching, secret redaction and all other
  app checks still apply because every tool calls the normal REST route in-process.

## Turn it off

Set `DIFFUSION_PIPE_GUI_MCP=0` before starting the app. `/api/mcp` then answers `404` and
the GUI/API keep working. Restart is required. On Docker/Runpod/Vast.ai add the variable
to the template environment.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| `401` / "Authentication required" | Send `Authorization: Bearer <password>` with every request. A Docker restart may have generated a new password. |
| `429` | Too many wrong passwords; wait for the `Retry-After` seconds. Update or stop clients that retry a stale password. |
| `403` "Cross-site..." or "Forbidden Origin" | A browser page or cross-origin request reached `/api/mcp`. Use an MCP client, not a web page. |
| `404` | MCP is off (`DIFFUSION_PIPE_GUI_MCP=0`), the path is wrong, or a job/dataset/download id is stale. Use `list_*`/`get_*` tools for valid ids. |
| `307` redirect or `401` after adding a trailing slash | Use the exact URL ending in `/api/mcp`, without the slash. |
| `421` "Misdirected Request" on a loopback bind | The client is using a LAN IP or another hostname. Use `127.0.0.1` or `localhost`; for a remote tunnel, use the tunnel's local URL. |
| `405` when opening the URL in a browser | Normal: the endpoint accepts MCP `POST` requests, not browser `GET`. |
| `413` | The request body exceeds 4 MiB (or an upload exceeds a tool limit). Use smaller images or the REST multipart route. |
| Connection refused | The backend is not running, the port differs (the desktop may choose a random port and prints it), or the SSH tunnel is closed. |
| `get_download` or `wait_for_job` returns with `timed_out`/still running | Waits are capped at 55 seconds per call; call the tool again to keep waiting. |
| A tool says HTTP `409` | State conflict: a job is already running, the queue is empty, the runtime is not ready, or the resource is in the wrong state. Read the overview/current state first. |
| Agent forgets to start the job | The queue never auto-starts. Call `start_next_job` after `submit_training_job`. |

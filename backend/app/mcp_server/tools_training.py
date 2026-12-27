"""Training preview, queueing, job monitoring, logs and output tools."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ..application.dto import (
    AdapterValues,
    LaunchValues,
    OptimizerValues,
    TrainingValues,
)
from .format import (
    RO,
    D,
    W,
    compact_job,
    drop_empty,
    gb,
    mb,
    paginate,
    queue_positions,
    reply,
    tail_of,
    take_lines,
    truncate,
)
from .loopback import Loopback, path_segment

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
POLL_SECONDS = 1.0
TAIL_WINDOW_BYTES = 64 * 1024
MAX_ERRORS = 50
MAX_CONFIG_CHARS = 6000
MAX_DATASET_TOML_CHARS = 4000
QUEUE_NOTE = (
    "The job is queued but will not start by itself. Call start_next_job to run "
    "the oldest queued job; each call starts exactly one job."
)

ModelValues = Annotated[
    dict[str, str] | None,
    Field(
        description="Preset model values keyed by fields[].key; every value is a "
        "string. Use get_preset.request_template.model as a starting point"
    ),
]
TrainingInput = Annotated[
    TrainingValues | None,
    Field(
        description="Training values using the keys from get_preset.training_defaults. "
        "Omitted keys use preset defaults"
    ),
]
AdapterInput = Annotated[
    AdapterValues | None,
    Field(
        description="LoRA values: rank, dtype, dropout. Omitted keys use preset "
        "defaults; ignored for adapter_mode='full'"
    ),
]
OptimizerInput = Annotated[
    OptimizerValues | None,
    Field(
        description="Optimizer values: type, lr, betas, weight_decay, eps, "
        "gradient_release. Omitted keys use preset defaults"
    ),
]
LaunchInput = Annotated[
    LaunchValues | None,
    Field(
        description="Launch values: num_gpus, cache_only, regenerate_cache, "
        "trust_cache, resume_mode, checkpoint_name, master_port"
    ),
]
OverridesToml = Annotated[
    str,
    Field(
        description="Advanced upstream TOML overrides. Managed paths, model.type, "
        "adapter and secret-looking keys are rejected by the backend"
    ),
]


def _training_body(
    *,
    preset_id: str,
    name: str,
    dataset_id: str,
    adapter_mode: Literal["lora", "full"],
    output_folder: str,
    model: dict[str, str] | None,
    training: TrainingValues | None,
    adapter: AdapterValues | None,
    optimizer: OptimizerValues | None,
    launch: LaunchValues | None,
    overrides_toml: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "preset_id": preset_id,
        "adapter_mode": adapter_mode,
        "output_folder": output_folder,
        "dataset_id": dataset_id,
        "model": model or {},
        "overrides_toml": overrides_toml,
    }
    if training is not None:
        body["training"] = training.model_dump(exclude_unset=True)
    if adapter is not None:
        body["adapter"] = adapter.model_dump(exclude_unset=True)
    if optimizer is not None:
        body["optimizer"] = optimizer.model_dump(exclude_unset=True)
    if launch is not None:
        body["launch"] = launch.model_dump(exclude_unset=True)
    return body


def register(mcp: FastMCP, gw: Loopback) -> None:
    @mcp.tool(annotations=RO)
    async def preview_training(
        preset_id: Annotated[str, Field(min_length=1, description="A preset id from list_presets")],
        name: Annotated[str, Field(max_length=200)] = "",
        dataset_id: Annotated[str, Field(description="A dataset id from list_datasets")] = "",
        adapter_mode: Literal["lora", "full"] = "lora",
        output_folder: Annotated[
            str,
            Field(description="Workspace-relative output folder, e.g. training_runs/my-run"),
        ] = "",
        model: ModelValues = None,
        training: TrainingInput = None,
        adapter: AdapterInput = None,
        optimizer: OptimizerInput = None,
        launch: LaunchInput = None,
        overrides_toml: OverridesToml = "",
    ) -> ToolResult:
        """Validate a training request and show its command and configs.

        Writes nothing. Returns valid, every error/warning, the command, config_toml
        and dataset_toml (bounded), runtime readiness and the resolved output_dir.
        Fix all errors before submitting. Start from get_preset's request_template.
        """
        body = _training_body(
            preset_id=preset_id,
            name=name,
            dataset_id=dataset_id,
            adapter_mode=adapter_mode,
            output_folder=output_folder,
            model=model,
            training=training,
            adapter=adapter,
            optimizer=optimizer,
            launch=launch,
            overrides_toml=overrides_toml,
        )
        result = await gw.json("POST", "/api/training/preview", json=body)
        errors = result.get("errors") or []
        warnings = result.get("warnings") or []
        config_toml = result.get("config_toml")
        dataset_toml = result.get("dataset_toml")
        runtime = result.get("runtime") or {}
        return reply(
            drop_empty(
                {
                    "valid": bool(result.get("valid")),
                    "errors": errors[:MAX_ERRORS],
                    "warnings": warnings[:MAX_ERRORS],
                    "runtime_mode": runtime.get("mode"),
                    "runtime_ready": runtime.get("ready"),
                    "command": result.get("command") or None,
                    "config_toml": (
                        truncate(config_toml, MAX_CONFIG_CHARS) if config_toml else None
                    ),
                    "dataset_toml": (
                        truncate(dataset_toml, MAX_DATASET_TOML_CHARS) if dataset_toml else None
                    ),
                    "output_dir": gw.relative(result.get("output_dir")),
                }
            )
        )

    @mcp.tool(annotations=W)
    async def submit_training_job(
        preset_id: Annotated[str, Field(min_length=1, description="A preset id from list_presets")],
        name: Annotated[
            str,
            Field(min_length=1, max_length=200, description="A name for the job"),
        ],
        dataset_id: Annotated[str, Field(description="A dataset id from list_datasets")] = "",
        adapter_mode: Literal["lora", "full"] = "lora",
        output_folder: Annotated[
            str,
            Field(description="Workspace-relative output folder, e.g. training_runs/my-run"),
        ] = "",
        model: ModelValues = None,
        training: TrainingInput = None,
        adapter: AdapterInput = None,
        optimizer: OptimizerInput = None,
        launch: LaunchInput = None,
        overrides_toml: OverridesToml = "",
    ) -> ToolResult:
        """Add a training job to the queue. It does not start by itself.

        Call preview_training first. The configs are snapshotted at queue time.
        HTTP 422 lists every invalid value, 409 means the runtime is not ready,
        and 404 means a wrong dataset id. Use start_next_job to run the job.
        """
        body = _training_body(
            preset_id=preset_id,
            name=name,
            dataset_id=dataset_id,
            adapter_mode=adapter_mode,
            output_folder=output_folder,
            model=model,
            training=training,
            adapter=adapter,
            optimizer=optimizer,
            launch=launch,
            overrides_toml=overrides_toml,
        )
        job = await gw.json("POST", "/api/training/jobs", json=body)
        return reply({"job": compact_job(job), "note": QUEUE_NOTE})

    @mcp.tool(annotations=RO)
    async def list_jobs(
        status: Annotated[JobStatus | None, Field(description="Only jobs with this status")] = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> ToolResult:
        """List training jobs, newest first, in compact form.

        Queued jobs include queue_position (0 runs first). Failed jobs show the
        last error line as error_tail; get_job has the full error and progress.
        """
        payload = await gw.json("GET", "/api/jobs")
        jobs: list[dict[str, Any]] = payload["jobs"]
        positions = queue_positions(jobs)
        if status is not None:
            jobs = [job for job in jobs if job["status"] == status]
        window, meta = paginate(jobs, offset, limit)
        return reply(
            {
                **meta,
                "jobs": [
                    compact_job(job, queue_position=positions.get(job["id"])) for job in window
                ],
            }
        )

    @mcp.tool(annotations=RO)
    async def get_job(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
    ) -> ToolResult:
        """Read one job: status, progress, output folder and the full error."""
        job = await gw.json("GET", f"/api/jobs/{path_segment(job_id)}")
        out = compact_job(job, full_error=True)
        out["output_dir"] = gw.relative(job.get("output_dir"))
        for key in ("dataset_id", "dataset_name"):
            if job.get(key):
                out[key] = job[key]
        return reply(drop_empty(out))

    @mcp.tool(annotations=RO)
    async def wait_for_job(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
        timeout_seconds: Annotated[int, Field(ge=1, le=55)] = 30,
    ) -> ToolResult:
        """Wait for a job to change status (queued -> running -> finished).

        Returns immediately when the job is already completed, failed, cancelled or
        interrupted. Otherwise returns when its status changes or after
        timeout_seconds with timed_out=true; call again to keep waiting. Read the
        log with get_job_logs.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        path = f"/api/jobs/{path_segment(job_id)}"
        first = await gw.json("GET", path)
        job = first
        while (
            job["status"] == first["status"]
            and job["status"] not in TERMINAL
            and loop.time() < deadline
        ):
            await asyncio.sleep(POLL_SECONDS)
            job = await gw.json("GET", path)
        changed = job["status"] != first["status"]
        out = compact_job(job, full_error=True)
        out["output_dir"] = gw.relative(job.get("output_dir"))
        if changed:
            out["previous_status"] = first["status"]
        out["timed_out"] = not changed and job["status"] not in TERMINAL
        return reply(drop_empty(out))

    @mcp.tool(annotations=RO)
    async def get_job_logs(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
        tail_lines: Annotated[int, Field(ge=1, le=400)] = 60,
        offset: Annotated[
            int | None,
            Field(
                ge=0,
                description="Continue from this byte offset (a previous next_offset)",
            ),
        ] = None,
    ) -> ToolResult:
        """Read a job's log, cleaned (ANSI removed, progress bars collapsed).

        Without offset: the last tail_lines lines (at most the final 64 KiB).
        To follow a running job, pass the returned next_offset as offset on the
        next call: you get whole lines written since, up to tail_lines per call.
        eof is true only once the job is finished and everything was read; a
        running job's incomplete last line is held back for the next call.
        """
        job_path = f"/api/jobs/{path_segment(job_id)}"
        path = f"{job_path}/logs"
        if offset is not None:
            chunk, job = await asyncio.gather(
                gw.json("GET", path, params={"offset": offset}),
                gw.json("GET", job_path),
            )
            terminal = job["status"] in TERMINAL
            at_end = chunk["next_offset"] >= chunk["total_size"]
            lines, consumed = take_lines(chunk["content"], tail_lines, final=terminal and at_end)
            start = 0 if chunk.get("reset") else offset
            return reply(
                {
                    "job_id": job_id,
                    "log": "\n".join(lines),
                    "lines": len(lines),
                    "next_offset": (chunk["next_offset"] if consumed is None else start + consumed),
                    "eof": terminal and at_end and consumed is None,
                    "reset": bool(chunk.get("reset")),
                }
            )
        probe, job = await asyncio.gather(
            gw.json("GET", path, params={"offset": 0, "limit": 1}),
            gw.json("GET", job_path),
        )
        terminal = job["status"] in TERMINAL
        size = int(probe["total_size"])
        if size == 0:
            return reply(
                {
                    "job_id": job_id,
                    "log": "",
                    "lines": 0,
                    "next_offset": 0,
                    "eof": terminal,
                }
            )
        start = max(0, size - TAIL_WINDOW_BYTES)
        chunk = await gw.json("GET", path, params={"offset": start})
        content = chunk["content"]
        next_offset = chunk["next_offset"]
        if not terminal and content and not content.endswith("\n"):
            # Hold back the unfinished last line so a later follow read starts
            # before it and never skips bytes that are still being written.
            complete = content.rsplit("\n", 1)[0] if "\n" in content else ""
            content = f"{complete}\n" if complete else ""
            next_offset = start + len(content.encode("utf-8"))
        lines, earlier = tail_of(content, tail_lines, starts_mid_line=start > 0)
        return reply(
            {
                "job_id": job_id,
                "log": "\n".join(lines),
                "lines": len(lines),
                "earlier_output": earlier,
                "next_offset": next_offset,
                "eof": terminal and chunk["next_offset"] >= size,
            }
        )

    @mcp.tool(annotations=RO)
    async def list_job_artifacts(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
        limit: Annotated[int, Field(ge=1, le=500)] = 100,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> ToolResult:
        """List files produced by a job, with download URLs.

        `download_url` fetches one file and `zip_url` all of them as a zip. When a
        password is configured, send the same Authorization: Bearer header to
        those REST URLs. Files stay in output_dir (workspace-relative). Results
        are paginated; pass next_offset as offset when it is not null.
        """
        quoted = path_segment(job_id)
        job, listing = await asyncio.gather(
            gw.json("GET", f"/api/jobs/{quoted}"),
            gw.json("GET", f"/api/jobs/{quoted}/outputs"),
        )
        base = gw.base_url()
        all_files = [
            drop_empty(
                {
                    "path": item["path"],
                    "name": item["name"],
                    "kind": item["kind"],
                    "size_mb": mb(item["size"]),
                    "download_url": f"{base}{item['download_url']}",
                }
            )
            for item in listing["files"]
        ]
        files, meta = paginate(all_files, offset, limit)
        return reply(
            drop_empty(
                {
                    "job_id": job_id,
                    "status": job["status"],
                    "available": listing.get("available"),
                    "output_dir": gw.relative(job.get("output_dir") or listing.get("output_dir")),
                    "run_dir": gw.relative(job.get("run_dir")),
                    "total_size_gb": gb(listing.get("total_size")),
                    **meta,
                    "files": files,
                    "zip_url": (f"{base}/api/jobs/{quoted}/download" if all_files else None),
                }
            )
        )

    @mcp.tool(annotations=RO)
    async def get_job_config(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
    ) -> ToolResult:
        """Read a job's immutable config snapshots, command and launch options."""
        job = await gw.json("GET", f"/api/jobs/{path_segment(job_id)}")
        return reply(
            drop_empty(
                {
                    "job_id": job["id"],
                    "name": job["name"],
                    "preset_id": job["preset_id"],
                    "adapter_mode": job["adapter_mode"],
                    "runtime_mode": job["runtime_mode"],
                    "status": job["status"],
                    "dataset_id": job.get("dataset_id"),
                    "dataset_name": job.get("dataset_name"),
                    "output_folder": job.get("output_folder"),
                    "output_dir": gw.relative(job.get("output_dir")),
                    "command": job.get("command"),
                    "argv": job.get("argv"),
                    "launch": job.get("launch"),
                    "config_toml": job.get("config_toml"),
                    "dataset_toml": job.get("dataset_toml"),
                }
            )
        )

    @mcp.tool(annotations=D)
    async def cancel_job(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
    ) -> ToolResult:
        """Cancel a queued or running job; a running job's process tree is killed.

        The next queued job is not started automatically. HTTP 409 means the job
        already finished.
        """
        path = f"/api/jobs/{path_segment(job_id)}"
        job = await gw.json("POST", f"{path}/cancel")
        return reply(compact_job(job, full_error=True))

    @mcp.tool(annotations=W)
    async def retry_job(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
    ) -> ToolResult:
        """Queue a copy of a failed, cancelled or interrupted job.

        Returns the new queued job. HTTP 409 means the job is not retryable or the
        runtime is not ready. The old job and its outputs are untouched.
        """
        path = f"/api/jobs/{path_segment(job_id)}"
        payload = await gw.json("POST", f"{path}/retry")
        return reply({"job": compact_job(payload["job"]), "note": QUEUE_NOTE})

    @mcp.tool(annotations=D)
    async def delete_job(
        job_id: Annotated[str, Field(description="A job id from list_jobs")],
    ) -> ToolResult:
        """Delete a finished job's record, log and job snapshots.

        Never deletes training outputs in output_dir. HTTP 409 means the job is
        still running/active; cancel it first. Queued jobs can be deleted too.
        """
        await gw.call("DELETE", f"/api/jobs/{path_segment(job_id)}")
        return reply({"deleted": job_id})

    @mcp.tool(annotations=W)
    async def start_next_job() -> ToolResult:
        """Start the oldest queued training job (queue_position 0).

        The queue never starts by itself. Each call starts exactly one job and the
        next queued job does not start when it finishes; call this tool again.
        HTTP 409 means a job is already running, the queue is empty or the runtime
        is not ready.
        """
        payload = await gw.json("POST", "/api/queue/start")
        job = payload["job"]
        return reply(
            {
                "job": compact_job(job, full_error=True),
                "note": (
                    "Only this job was started. The next queued job will not start "
                    "automatically; call start_next_job again when you want it to run."
                ),
            }
        )

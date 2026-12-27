"""System status, presets and settings tools."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field

from .format import (
    RO,
    WI,
    compact_download,
    compact_job,
    drop_empty,
    gb,
    queue_positions,
    reply,
)
from .loopback import Loopback

MediaKind = Literal["image", "video"]
QUEUED_SHOWN = 20


async def find_preset(gw: Loopback, preset_id: str) -> dict[str, Any] | None:
    """Return one preset from GET /api/presets, or None when the id is unknown."""
    payload = await gw.json("GET", "/api/presets")
    return next((preset for preset in payload["presets"] if preset["id"] == preset_id), None)


def _unknown_preset(preset_id: str) -> ToolError:
    return ToolError(f"HTTP 404: Unknown preset '{preset_id}'. Call list_presets for valid ids")


def _resources(raw: dict[str, Any]) -> dict[str, Any]:
    total_ram = raw.get("ram_total_bytes")
    used_ram = raw.get("ram_used_bytes")
    ram_percent = (
        round(used_ram / total_ram * 100, 1)
        if isinstance(total_ram, int) and isinstance(used_ram, int) and total_ram > 0
        else None
    )
    gpus = [
        drop_empty(
            {
                "name": gpu.get("name"),
                "util_percent": gpu.get("utilization_percent"),
                "mem_used_gb": gb(gpu.get("memory_used_bytes")),
                "mem_total_gb": gb(gpu.get("memory_total_bytes")),
                "temp_c": gpu.get("temperature_c"),
            }
        )
        for gpu in raw.get("gpus") or []
    ]
    return drop_empty(
        {
            "cpu_percent": raw.get("cpu_percent"),
            "ram_percent": ram_percent,
            "ram_used_gb": gb(used_ram),
            "ram_total_gb": gb(total_ram),
            "gpus": gpus,
            "gpu_error": raw.get("gpu_error"),
        }
    )


def register(mcp: FastMCP, gw: Loopback) -> None:
    @mcp.tool(annotations=RO)
    async def get_overview(
        include_resources: Annotated[
            bool, Field(description="Also report GPU, RAM and CPU usage")
        ] = True,
    ) -> ToolResult:
        """Start here: the state of the whole system in one call.

        Reports runtime readiness, the active and queued training jobs, active
        model downloads, HF token configuration and, optionally, resources.
        """
        calls = [
            gw.json("GET", "/api/system/status"),
            gw.json("GET", "/api/jobs"),
            gw.json("GET", "/api/downloads"),
        ]
        if include_resources:
            calls.append(gw.json("GET", "/api/system/resources"))
        status, job_payload, downloads, *extra = await asyncio.gather(*calls)
        jobs: list[dict[str, Any]] = job_payload["jobs"]
        queued = sorted(
            (job for job in jobs if job["status"] == "queued"),
            key=lambda job: (job.get("created_at") or "", job.get("id") or ""),
        )
        running = next((job for job in jobs if job["status"] == "running"), None)
        positions = queue_positions(jobs)
        runtime = status["runtime"]
        runtime_view = drop_empty(
            {
                "mode": runtime["mode"],
                "ready": runtime["ready"],
                "problem": runtime.get("problem"),
                "hint": runtime.get("hint"),
                "description": runtime.get("description"),
            }
        )
        out: dict[str, Any] = {
            "version": status["version"],
            "auth_required": status["auth_required"],
            "authenticated": status["authenticated"],
            "workspace_root": gw.relative(status["paths"]["workspace"]),
            "runtime": runtime_view,
            "hf_token_configured": status["hf_token_configured"],
            "hf_token_source": status["hf_token_source"],
            "queue": {
                "state": "running" if running is not None else "idle",
                "queued": len(queued),
                "running_job_id": running["id"] if running is not None else None,
            },
            "running_job": compact_job(running) if running is not None else None,
            "queued_jobs": [
                compact_job(job, queue_position=positions[job["id"]])
                for job in queued[:QUEUED_SHOWN]
            ],
            "queued_total": len(queued),
            "active_downloads": [
                compact_download(task)
                for task in downloads["tasks"]
                if task["status"] in {"queued", "running"}
            ],
        }
        if not runtime["ready"]:
            problem = runtime.get("problem") or "The training runtime is not ready."
            hint = runtime.get("hint")
            out["problems"] = [f"{problem} {hint}".strip()]
        if extra:
            out["resources"] = _resources(extra[0]["resources"])
        return reply(out)

    @mcp.tool(annotations=RO)
    async def list_presets(
        media_kind: Annotated[
            MediaKind | None, Field(description="Only presets for image or video training")
        ] = None,
        supports_full_finetune: Annotated[
            bool | None, Field(description="Only presets that support full fine-tuning")
        ] = None,
    ) -> ToolResult:
        """List the curated training presets in compact form.

        Each entry has the id, model type, media kind, full-fine-tune support,
        tags and summary. Defaults and model fields come from get_preset.
        """
        payload = await gw.json("GET", "/api/presets")
        presets = []
        for preset in payload["presets"]:
            if media_kind is not None and preset["media_kind"] != media_kind:
                continue
            if (
                supports_full_finetune is not None
                and bool(preset["supports_full_finetune"]) != supports_full_finetune
            ):
                continue
            presets.append(
                {
                    "id": preset["id"],
                    "name": preset["name"],
                    "model_type": preset["model_type"],
                    "media_kind": preset["media_kind"],
                    "supports_full_finetune": preset["supports_full_finetune"],
                    "tags": preset["tags"],
                    "summary": preset["summary"],
                }
            )
        return reply({"total": len(presets), "presets": presets})

    @mcp.tool(annotations=RO)
    async def get_preset(preset_id: str) -> ToolResult:
        """Everything needed to configure one training run for a preset.

        Returns the preset's model fields, training/optimizer/adapter defaults,
        official download locations, workspace download_paths, a ready-to-fill
        request_template for preview_training/submit_training_job, and the fields
        still missing from that template.
        """
        preset = await find_preset(gw, preset_id)
        if preset is None:
            raise _unknown_preset(preset_id)
        downloads = await gw.json("GET", "/api/downloads")
        download_status = next(
            (item for item in downloads["presets"] if item["preset_id"] == preset_id),
            None,
        )
        path_defaults = {item["field"]: item["path"] for item in preset.get("download_paths", [])}
        model_template: dict[str, str] = {}
        for field in preset["fields"]:
            key = field["key"]
            if key in path_defaults:
                model_template[key] = path_defaults[key]
            elif field.get("default") is not None:
                model_template[key] = str(field["default"])
            else:
                model_template[key] = ""
        missing_required = [
            "name",
            "dataset_id",
            *[
                f"model.{field['key']}"
                for field in preset["fields"]
                if field["required"] and not model_template[field["key"]]
            ],
        ]
        adapter = {key: value for key, value in preset["adapter_defaults"].items() if key != "type"}
        request_template: dict[str, Any] = {
            "name": "",
            "preset_id": preset["id"],
            "adapter_mode": "lora",
            "output_folder": f"training_runs/{preset['id']}-run",
            "dataset_id": "<id from list_datasets>",
            "model": model_template,
            "training": preset["training_defaults"],
            "adapter": adapter,
            "optimizer": preset["optimizer_defaults"],
            "launch": {
                "num_gpus": 1,
                "cache_only": False,
                "regenerate_cache": False,
                "trust_cache": False,
                "resume_mode": "none",
                "checkpoint_name": "",
                "master_port": 29500,
            },
            "overrides_toml": "",
        }
        out = dict(preset)
        if download_status is not None:
            out["download_status"] = drop_empty(
                {
                    "downloaded": download_status["downloaded"],
                    "files_existing": download_status["files_existing"],
                    "files_total": download_status["files_total"],
                    "destination": gw.relative(download_status.get("destination")),
                }
            )
        out["request_template"] = request_template
        out["missing_required"] = missing_required
        return reply(drop_empty(out))

    @mcp.tool(annotations=WI)
    async def set_hf_token(
        hf_token: Annotated[
            str | None,
            Field(
                description="Hugging Face token; null/omitted keeps the current one, "
                "an empty string clears it"
            ),
        ] = None,
    ) -> ToolResult:
        """Store or clear the Hugging Face token used for gated downloads.

        The token is persisted in the app data settings file and passed to model
        downloads and real training subprocesses. The value is never returned,
        logged or snapped into training configs. Prefer setting HF_TOKEN in the
        environment for shared deployments; a value passed here travels through
        the conversation with the AI client.
        """
        if hf_token is not None:
            if hf_token == "":
                await gw.call("DELETE", "/api/settings/hf-token")
            else:
                await gw.json("PUT", "/api/settings/hf-token", json={"token": hf_token})
        status = await gw.json("GET", "/api/system/status")
        return reply(
            {
                "hf_token_configured": status["hf_token_configured"],
                "hf_token_source": status["hf_token_source"],
            }
        )

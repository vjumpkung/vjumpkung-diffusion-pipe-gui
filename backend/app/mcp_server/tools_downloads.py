"""Model download tools for the preset-owned Hugging Face repositories."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field

from .format import OPEN_WORLD, RO, compact_download, drop_empty, reply
from .loopback import Loopback, path_segment
from .tools_system import MediaKind

TERMINAL = {"completed", "failed"}
POLL_SECONDS = 1.0

DownloadId = Annotated[str, Field(description="A download id from list_downloads")]


def register(mcp: FastMCP, gw: Loopback) -> None:
    @mcp.tool(annotations=RO)
    async def list_download_catalog(
        media_kind: Annotated[
            MediaKind | None, Field(description="Only presets for image or video training")
        ] = None,
    ) -> ToolResult:
        """List the preset model downloads that are built into the app.

        Each entry has the preset id to pass to start_model_download, its official
        Hugging Face repositories/files, auto-download support, and how many
        managed model files already exist under the workspace.
        """
        overview, presets_payload = await asyncio.gather(
            gw.json("GET", "/api/downloads"),
            gw.json("GET", "/api/presets"),
        )
        status_by_id: dict[str, dict[str, Any]] = {
            item["preset_id"]: item for item in overview["presets"]
        }
        presets = []
        for preset in presets_payload["presets"]:
            if media_kind is not None and preset["media_kind"] != media_kind:
                continue
            status = status_by_id.get(preset["id"])
            entry: dict[str, Any] = {
                "preset_id": preset["id"],
                "name": preset["name"],
                "media_kind": preset["media_kind"],
                "downloads": [
                    drop_empty(
                        {
                            "label": item["label"],
                            "repo": item["repo"],
                            "files": item["files"],
                            "auto_download": item["auto_download"],
                            "note": item.get("note") or None,
                        }
                    )
                    for item in preset["downloads"]
                ],
            }
            if status is not None:
                entry.update(
                    drop_empty(
                        {
                            "downloaded": status["downloaded"],
                            "files_existing": status["files_existing"],
                            "files_total": status["files_total"],
                            "destination": gw.relative(status.get("destination")),
                        }
                    )
                )
            presets.append(entry)
        return reply({"total": len(presets), "presets": presets})

    @mcp.tool(annotations=OPEN_WORLD)
    async def start_model_download(
        preset_id: Annotated[str, Field(description="A preset_id from list_download_catalog")],
    ) -> ToolResult:
        """Download one preset's official model files from Hugging Face.

        Runs in the background. Gated repositories need an accepted license and a
        Hugging Face token (set_hf_token or HF_TOKEN). Existing complete files are
        skipped. Follow the returned task with
        get_download(download_id, wait_seconds=50).
        """
        payload = await gw.json("POST", "/api/downloads", json={"preset_id": preset_id})
        return reply(compact_download(payload["task"]))

    @mcp.tool(annotations=RO)
    async def list_downloads(
        active_only: Annotated[bool, Field(description="Only queued or running downloads")] = False,
    ) -> ToolResult:
        """List downloads started since the backend launched, newest first.

        Tasks are kept in memory and are lost after a backend restart; complete
        files already in the workspace remain and are skipped on retry.
        """
        overview = await gw.json("GET", "/api/downloads")
        tasks = overview["tasks"]
        if active_only:
            tasks = [task for task in tasks if task["status"] not in TERMINAL]
        return reply(
            {
                "total": len(tasks),
                "downloads": [compact_download(task) for task in tasks],
            }
        )

    @mcp.tool(annotations=RO)
    async def get_download(
        download_id: DownloadId,
        wait_seconds: Annotated[
            int,
            Field(
                ge=0,
                le=55,
                description="Wait up to this long for the download to finish",
            ),
        ] = 0,
    ) -> ToolResult:
        """Read a download's progress, optionally waiting for it to finish.

        Returns as soon as the download is completed or failed, or after
        wait_seconds. 'running' or 'queued' means it is still going. A failed task
        carries the reason in 'error'. Tasks are lost after a backend restart.
        """
        path_segment(download_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        while True:
            overview = await gw.json("GET", "/api/downloads")
            task = next(
                (item for item in overview["tasks"] if item["id"] == download_id),
                None,
            )
            if task is None:
                raise ToolError(
                    f"HTTP 404: Download task '{download_id}' was not found. "
                    "Call list_downloads for valid ids (tasks are lost after a restart)"
                )
            if task["status"] in TERMINAL or loop.time() >= deadline:
                break
            await asyncio.sleep(POLL_SECONDS)
        return reply(compact_download(task))

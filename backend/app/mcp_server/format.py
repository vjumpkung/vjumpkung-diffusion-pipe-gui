"""Compact MCP result shaping and shared tool annotations.

These helpers are pure: they trim REST payloads into small, agent-friendly JSON
results (no null fields, bounded text) and define the MCP tool hints.
"""

from __future__ import annotations

import json
import re
from typing import Any

from fastmcp.tools import ToolResult

# Tool annotations accepted by FastMCP's ``@mcp.tool(annotations=...)``.
RO = {"read_only_hint": True, "open_world_hint": False}
W = {"read_only_hint": False, "destructive_hint": False, "open_world_hint": False}
WI = {**W, "idempotent_hint": True}
D = {"read_only_hint": False, "destructive_hint": True, "open_world_hint": False}
DI = {**D, "idempotent_hint": True}
OPEN_WORLD = {**W, "open_world_hint": True}

ERROR_TAIL_CHARS = 300
ERROR_MAX_CHARS = 1500
LOG_LINE_MAX_CHARS = 600
GB = 1024**3
MB = 1024**2

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def reply(payload: Any) -> ToolResult:
    """Return one compact JSON text result."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    return ToolResult(content=text)


def truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def gb(size_bytes: int | float | None) -> float | None:
    return None if size_bytes is None else round(size_bytes / GB, 2)


def mb(size_bytes: int | float | None) -> float | None:
    return None if size_bytes is None else round(size_bytes / MB, 2)


def drop_empty(data: dict[str, Any]) -> dict[str, Any]:
    """Remove None values while keeping meaningful zero, false and empty values."""
    return {key: value for key, value in data.items() if value is not None}


def paginate(items: list[Any], offset: int, limit: int) -> tuple[list[Any], dict[str, Any]]:
    """Return a window of items plus total/returned/next_offset metadata."""
    window = items[offset : offset + limit]
    end = offset + len(window)
    return window, {
        "total": len(items),
        "returned": len(window),
        "next_offset": end if end < len(items) else None,
    }


def last_line(text: str | None, limit: int = ERROR_TAIL_CHARS) -> str | None:
    """Return the last non-empty line of text, shortened."""
    for line in reversed((text or "").splitlines()):
        if line.strip():
            return truncate(line.strip(), limit)
    return None


def compact_job(
    job: dict[str, Any],
    *,
    full_error: bool = False,
    queue_position: int | None = None,
) -> dict[str, Any]:
    """A job without null fields; errors become a one-line tail or bounded text."""
    out: dict[str, Any] = {
        "id": job["id"],
        "name": job["name"],
        "preset_id": job["preset_id"],
        "status": job["status"],
    }
    if queue_position is not None:
        out["queue_position"] = queue_position
    if job.get("runtime_mode"):
        out["runtime_mode"] = job["runtime_mode"]
    if job.get("adapter_mode"):
        out["adapter_mode"] = job["adapter_mode"]
    progress = {
        key: value for key, value in (job.get("progress") or {}).items() if value is not None
    }
    if progress:
        out["progress"] = progress
    if full_error:
        error = (job.get("error") or "").strip()
        if error:
            out["error"] = error[-ERROR_MAX_CHARS:]
    elif tail := last_line(job.get("error")):
        out["error_tail"] = tail
    for key in ("output_folder", "created_at", "started_at", "finished_at"):
        if job.get(key):
            out[key] = job[key]
    return out


def queue_positions(jobs: list[dict[str, Any]]) -> dict[str, int]:
    """Map queued job ids to their 0-based order in ``start_next``."""
    queued = sorted(
        (job for job in jobs if job.get("status") == "queued"),
        key=lambda job: (job.get("created_at") or "", job.get("id") or ""),
    )
    return {str(job["id"]): index for index, job in enumerate(queued)}


def compact_download(task: dict[str, Any]) -> dict[str, Any]:
    """A download task with byte counts also shown in readable units."""
    downloaded = task.get("downloaded_bytes")
    total = task.get("total_bytes")
    progress = (
        round(downloaded / total * 100, 1)
        if isinstance(downloaded, int) and isinstance(total, int) and total > 0
        else None
    )
    return drop_empty(
        {
            "id": task["id"],
            "preset_id": task["preset_id"],
            "preset_name": task.get("preset_name"),
            "status": task["status"],
            "progress_percent": progress,
            "files_downloaded": task.get("files_downloaded"),
            "files_total": task.get("files_total"),
            "downloaded_gb": gb(downloaded),
            "total_gb": gb(total),
            "current_file": task.get("current_file"),
            "error": task.get("error"),
        }
    )


def clean_log_lines(raw_lines: list[str]) -> list[str]:
    """Strip ANSI codes, keep text after the last carriage return, drop blanks."""
    lines: list[str] = []
    for raw in raw_lines:
        line = _ANSI.sub("", raw).rstrip("\r\n").rsplit("\r", 1)[-1].rstrip()
        if line.strip():
            lines.append(truncate(line, LOG_LINE_MAX_CHARS))
    return lines


def tail_of(content: str, count: int, *, starts_mid_line: bool) -> tuple[list[str], bool]:
    """Return the last cleaned lines and whether earlier output was omitted."""
    parts = content.split("\n")
    if starts_mid_line:
        parts = parts[1:]
    lines = clean_log_lines(parts)
    return lines[-count:], starts_mid_line or len(lines) > count


def take_lines(content: str, max_lines: int, *, final: bool) -> tuple[list[str], int | None]:
    """Take whole lines from the start, holding back an unterminated line.

    Returns the cleaned lines and bytes consumed, or None when every line was
    consumed (the caller then uses the REST next offset).
    """
    if not content:
        return [], None
    parts = content.split("\n")
    rest = parts.pop()
    complete = parts
    if final and rest:
        complete.append(rest)
        rest = ""
    taken = complete[:max_lines]
    if len(taken) == len(complete) and not rest:
        return clean_log_lines(taken), None
    consumed = sum(len(line.encode("utf-8")) + 1 for line in taken)
    return clean_log_lines(taken), consumed

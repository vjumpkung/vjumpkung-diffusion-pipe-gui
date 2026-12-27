"""In-process calls from MCP tools to the app's own REST routes.

Every tool goes through the full FastAPI app (middleware, auth, validation,
locks and exception handlers) using an ASGI transport. The caller's
``Authorization``, ``Cookie`` and ``Host`` headers are forwarded so the REST
hop sees the same credentials and host as the MCP request itself.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx
from fastapi import FastAPI
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request

from ..config import Settings

BASE_URL = "http://127.0.0.1"
TIMEOUT_SECONDS = 120
FORWARDED_HEADERS = ("authorization", "cookie", "host")

HINTS = {
    400: "The path or input is invalid; paths must stay inside the workspace",
    401: "Check the Authorization: Bearer header; the password may have changed after a restart",
    403: "Cross-site request blocked",
    404: "Call the matching list_* tool for valid ids",
    409: "State conflict; read the current state and retry",
    413: "The payload is too large",
    422: "Fix the values; the detail lists every problem",
    429: "Too many failed login attempts; wait and retry",
    503: "The training runtime is unavailable; see get_overview",
}


def _format_errors(errors: object) -> list[str]:
    if not isinstance(errors, list):
        return []
    parts: list[str] = []
    for item in errors[:50]:
        if not isinstance(item, dict):
            continue
        field = item.get("field")
        message = item.get("message")
        if field and message:
            parts.append(f"{field}: {message}")
        elif message:
            parts.append(str(message))
    return parts


def describe_detail(response: httpx.Response) -> str:
    """Return the error detail of a REST response as one line of text."""
    try:
        payload: Any = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str):
        text = detail.strip()
        if isinstance(payload, dict):
            field = payload.get("field")
            if isinstance(field, str) and field:
                text = f"{text} (field: {field})"
            errors = _format_errors(payload.get("errors"))
            if errors:
                text = f"{text}: {'; '.join(errors)}"
        return text
    if isinstance(detail, list):  # FastAPI's own request-validation shape
        parts = []
        for item in detail:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            location = [str(part) for part in item.get("loc") or []]
            if location[:1] == ["body"]:
                location = location[1:]
            message = str(item.get("msg", ""))
            parts.append(f"{'.'.join(location)}: {message}" if location else message)
        return "; ".join(parts)
    return (response.text or "").strip()[:1000] or "no details"


def error_for(response: httpx.Response) -> ToolError:
    """Build the ToolError for an HTTP error response: code, detail and a next step."""
    status = response.status_code
    if status == 429:
        wait = response.headers.get("retry-after", "a few")
        hint = f"Wait {wait} seconds and retry"
    elif status >= 500 and status != 503:
        hint = "Server error"
    else:
        hint = HINTS.get(status, "")
    detail = describe_detail(response).rstrip(" .")
    return ToolError(f"HTTP {status}: {detail}. {hint}".rstrip())


def path_segment(value: str) -> str:
    """Return one client value as exactly one URL path segment.

    ASGI's in-process transport decodes ``%2F`` back into a slash and the URL
    parser resolves dot segments, so values containing slashes or standing for
    ``.``/``..`` are refused instead.
    """
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value:
        raise ToolError(
            f"HTTP 422: invalid id or name {value!r}. It must be a single name "
            "without slashes; use the matching list_* or get_* tool for valid values"
        )
    return quote(value, safe="")


class Loopback:
    """Call the app's own REST API in-process."""

    def __init__(self, app: FastAPI, settings: Settings) -> None:
        self.app = app
        self.workspace_root = settings.workspace_root.as_posix().rstrip("/")

    @staticmethod
    def _forwarded_headers() -> dict[str, str]:
        try:
            incoming = get_http_request().headers
        except RuntimeError:  # an in-memory MCP client has no HTTP request
            return {}
        return {
            name: value for name in FORWARDED_HEADERS if (value := incoming.get(name)) is not None
        }

    async def call(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    ) -> httpx.Response:
        """Send one REST request; an HTTP error status becomes a ToolError."""
        transport = httpx.ASGITransport(app=self.app, raise_app_exceptions=False)
        try:
            async with httpx.AsyncClient(
                transport=transport,
                base_url=BASE_URL,
                headers=self._forwarded_headers(),
                timeout=TIMEOUT_SECONDS,
            ) as client:
                response = await client.request(method, path, params=params, json=json, files=files)
        except httpx.HTTPError as error:
            raise ToolError(
                f"Internal request failed ({type(error).__name__}). Server error"
            ) from error
        if response.status_code >= 400:
            raise error_for(response)
        return response

    async def json(self, method: str, path: str, **kwargs: Any) -> Any:
        """Like ``call`` but returns the decoded JSON body (None when empty)."""
        response = await self.call(method, path, **kwargs)
        return response.json() if response.content else None

    @staticmethod
    def base_url() -> str:
        """Return the caller's base URL (https behind a proxy) or '' in-memory."""
        try:
            return str(get_http_request().base_url).rstrip("/")
        except RuntimeError:
            return ""

    def relative(self, path: str | None) -> str | None:
        """Return an absolute workspace path as a workspace-relative path."""
        if not path:
            return path
        normalized = path.replace("\\", "/")
        if normalized == self.workspace_root:
            return "."
        prefix = self.workspace_root + "/"
        return normalized[len(prefix) :] if normalized.startswith(prefix) else path

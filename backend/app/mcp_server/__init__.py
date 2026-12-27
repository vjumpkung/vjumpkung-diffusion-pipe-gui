"""MCP server: the GUI's functionality as tools for AI agents.

The server speaks stateless, JSON-response Streamable HTTP at ``/api/mcp``. It
is mounted in the FastAPI app (see ``factory.create_app``), so the auth and
Fetch-Metadata middleware guard it like every other ``/api`` route and its
lifespan runs inside the single-worker process.

Tools contain no business logic: each calls the matching REST route in-process
through ``Loopback`` and shapes the answer for an agent.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastmcp import FastMCP
from starlette.applications import Starlette

from ..config import MCP_PATH, Settings
from . import tools_datasets, tools_downloads, tools_system, tools_training
from .instructions import INSTRUCTIONS
from .loopback import Loopback

__all__ = ["MCP_PATH", "build_mcp_http_app"]


def build_mcp_http_app(app: FastAPI, settings: Settings) -> Starlette:
    """Build a new MCP server for ``app`` as an ASGI app."""
    server = FastMCP(
        "Diffusion Pipe GUI",
        instructions=INSTRUCTIONS,
        version=settings.version,
        mask_error_details=True,
    )
    gateway = Loopback(app, settings)
    for module in (tools_system, tools_datasets, tools_downloads, tools_training):
        module.register(server, gateway)
    return server.http_app(
        path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        # On loopback binds FastMCP rejects rebound Host and cross-origin
        # browser calls; non-loopback deployments (Docker/proxies) stay usable.
        host_origin_protection="auto",
    )

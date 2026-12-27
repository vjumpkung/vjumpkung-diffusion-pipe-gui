"""Pytest fixtures for isolated application instances."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.config import Settings
from app.factory import create_app
from tests.support import make_settings


@pytest.fixture
async def api(tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI, Settings]]:
    # FastMCP's lifespan uses an anyio task group that must be entered and
    # exited in the same task; pytest-asyncio runs async fixture teardown in a
    # different task. MCP tests opt in and own their app lifespan in the test.
    settings = make_settings(tmp_path, mcp_enabled=False)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app, settings


@pytest.fixture
def client(api: tuple[httpx.AsyncClient, FastAPI, Settings]) -> httpx.AsyncClient:
    return api[0]


@pytest.fixture
def app(api: tuple[httpx.AsyncClient, FastAPI, Settings]) -> FastAPI:
    return api[1]


@pytest.fixture
def settings(api: tuple[httpx.AsyncClient, FastAPI, Settings]) -> Settings:
    return api[2]


@pytest.fixture
def tmp_work(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def factory_settings(tmp_path: Path) -> Any:
    def _make(**overrides: Any) -> Settings:
        return make_settings(tmp_path, **overrides)

    return _make

"""Typed access to the service graph from FastAPI routes."""

from __future__ import annotations

from typing import cast

from fastapi import Request

from ..container import AppContainer


def container_of(request: Request) -> AppContainer:
    return cast(AppContainer, request.app.state.container)

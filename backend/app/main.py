"""ASGI entry point: ``uvicorn app.main:app --workers 1``."""

from __future__ import annotations

from .factory import create_app

app = create_app()

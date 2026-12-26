"""Small infrastructure primitives shared by adapters."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4


class SystemClock:
    def now_iso(self) -> str:
        return datetime.now(UTC).isoformat()


class UuidGenerator:
    def new_id(self, prefix: str = "") -> str:
        suffix = uuid4().hex[:12]
        return f"{prefix}_{suffix}" if prefix else suffix

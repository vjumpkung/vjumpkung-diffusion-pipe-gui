"""Local JSON persistence for the optional Hugging Face token."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, cast

from ...domain.base import StrictModel


class _StoredSettings(StrictModel):
    hf_token: str | None = None


class LocalHFTokenStore:
    """Stores the token under the app data root and never returns it to API clients."""

    def __init__(self, path: Path) -> None:
        self._path: Path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> str | None:
        if not self._path.is_file():
            return None
        try:
            raw = cast(object, json.loads(self._path.read_text(encoding="utf-8")))
            if not isinstance(raw, dict):
                return None
            payload = cast(dict[str, Any], raw)
            stored = _StoredSettings.model_validate({"hf_token": payload.get("hf_token")})
        except (OSError, ValueError):
            return None
        if stored.hf_token is None:
            return None
        token = stored.hf_token.strip()
        return token or None

    def save(self, token: str | None) -> None:
        payload: dict[str, str | None] = {"hf_token": token}
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(temporary, 0o600)
        os.replace(temporary, self._path)

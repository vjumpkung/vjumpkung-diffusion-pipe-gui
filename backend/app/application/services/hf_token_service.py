"""Hugging Face token resolution and safe local persistence."""

from __future__ import annotations

from typing import Literal

from ...config import Settings
from ...domain.errors import ValidationError
from ...domain.ports import HFTokenStore
from ..dto import HFTokenStatus


class HFTokenService:
    """Prefers the user-saved token, then falls back to HF_TOKEN from the environment."""

    def __init__(self, settings: Settings, store: HFTokenStore) -> None:
        self._settings: Settings = settings
        self._store: HFTokenStore = store

    def token(self) -> str | None:
        stored = self._store.load()
        if stored:
            return stored
        return self._settings.hf_token

    def source(self) -> Literal["settings", "environment", "none"]:
        if self._store.load():
            return "settings"
        if self._settings.hf_token:
            return "environment"
        return "none"

    def status(self) -> HFTokenStatus:
        source = self.source()
        return HFTokenStatus(configured=source != "none", source=source)

    def set_token(self, token: str) -> HFTokenStatus:
        cleaned = token.strip()
        if not cleaned:
            raise ValidationError("Hugging Face token cannot be empty.", field="token")
        if len(cleaned) > 512:
            raise ValidationError("Hugging Face token is too long.", field="token")
        if any(character.isspace() for character in cleaned):
            raise ValidationError(
                "Hugging Face token cannot contain spaces or line breaks.", field="token"
            )
        self._store.save(cleaned)
        return self.status()

    def clear(self) -> HFTokenStatus:
        self._store.save(None)
        return self.status()

"""Shared strict Pydantic bases for domain and application objects."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Mutable strict model. Extra keys are rejected instead of silently dropped."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        protected_namespaces=(),
    )


class FrozenStrictModel(BaseModel):
    """Immutable strict model for value objects and preset definitions."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        protected_namespaces=(),
    )

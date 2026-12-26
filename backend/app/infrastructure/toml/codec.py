"""TOML encode/decode adapter backed by stdlib tomllib and tomli-w."""

from __future__ import annotations

import tomllib
from typing import Any

import tomli_w


class TomlKitCodec:
    def dumps(self, data: dict[str, Any]) -> str:
        rendered = tomli_w.dumps(data)
        return rendered if rendered.endswith("\n") else rendered + "\n"

    def loads(self, text: str) -> dict[str, Any]:
        return tomllib.loads(text)

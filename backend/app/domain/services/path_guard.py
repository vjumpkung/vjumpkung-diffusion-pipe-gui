"""Path and name policies. Every client-supplied write path passes through here."""

from __future__ import annotations

import re
from pathlib import Path

from ..errors import PathEscapeError, ValidationError

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_INVALID_SEGMENT = re.compile(r'[<>:"\\|?*]')
_RESERVED_WINDOWS_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9_]{2,63}$")


def validate_display_name(value: str, *, field: str = "name", max_length: int = 100) -> str:
    text = (value or "").strip()
    if not text:
        raise ValidationError(f"{field.replace('_', ' ').capitalize()} is required", field)
    if len(text) > max_length:
        raise ValidationError(
            f"{field.replace('_', ' ').capitalize()} must be at most {max_length} characters",
            field,
        )
    if _CONTROL.search(text):
        raise ValidationError(
            f"{field.replace('_', ' ').capitalize()} cannot contain control characters", field
        )
    return text


def validate_safe_id(value: str, *, field: str = "id") -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValidationError("Invalid identifier", field)
    return value


def validate_relative_folder(value: str, *, field: str = "output_folder") -> str:
    """Validate a relative folder like ``training_runs/my-run`` and return normalised POSIX form."""
    raw = (value or "").strip()
    if not raw:
        raise ValidationError("Output folder is required", field)
    if _CONTROL.search(raw):
        raise ValidationError("Output folder contains invalid characters", field)
    normalised = raw.replace("\\", "/")
    if normalised.startswith("/") or re.match(r"^[A-Za-z]:", normalised):
        raise PathEscapeError("Output folder must be relative to the workspace", field)
    parts = [part for part in normalised.split("/") if part != ""]
    if not parts:
        raise ValidationError("Output folder is required", field)
    for part in parts:
        if part in {".", ".."}:
            raise PathEscapeError("Output folder cannot contain '.' or '..' segments", field)
        if part != part.strip() or part.endswith("."):
            raise ValidationError(
                "Output folder segments cannot start or end with spaces or end with a dot", field
            )
        if _INVALID_SEGMENT.search(part):
            raise ValidationError("Output folder contains invalid characters", field)
        stem = part.split(".", 1)[0].lower()
        if stem in _RESERVED_WINDOWS_NAMES:
            raise ValidationError("Output folder uses a reserved name", field)
    if len(normalised) > 240:
        raise ValidationError("Output folder is too long", field)
    return "/".join(parts)


def resolve_in_workspace(root: Path, relative: str, *, field: str = "path") -> Path:
    """Resolve a validated relative path and prove it stays inside ``root``."""
    parts = validate_relative_folder(relative, field=field).split("/")
    base = root.expanduser().resolve()
    candidate = base.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as error:
        raise PathEscapeError("Path must stay inside the workspace", field) from error
    return candidate


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def safe_upload_name(raw: str) -> str:
    """Return a single safe basename for an uploaded media or caption file."""
    candidate = (raw or "").replace("\\", "/").split("/")[-1].strip()
    if not candidate or candidate in {".", ".."} or candidate.startswith("."):
        raise ValidationError("Upload filename is invalid", "files")
    if len(candidate) > 180:
        raise ValidationError("Upload filename is too long", "files")
    if _CONTROL.search(candidate) or _INVALID_SEGMENT.search(candidate):
        raise ValidationError(f"Upload filename '{candidate}' contains invalid characters", "files")
    if candidate.endswith(".") or candidate.endswith(" "):
        raise ValidationError(f"Upload filename '{candidate}' has an invalid ending", "files")
    stem = candidate.split(".", 1)[0].lower()
    if stem in _RESERVED_WINDOWS_NAMES:
        raise ValidationError(f"Upload filename '{candidate}' is reserved", "files")
    return candidate


def validate_checkpoint_name(value: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValidationError("Checkpoint folder name is required for a specific resume", "launch")
    if "/" in text or "\\" in text or text in {".", ".."} or _CONTROL.search(text):
        raise ValidationError("Checkpoint folder must be a single folder name", "launch")
    return text

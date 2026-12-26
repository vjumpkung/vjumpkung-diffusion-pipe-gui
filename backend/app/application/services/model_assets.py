"""Deterministic local paths and download groups for preset model assets."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

from ...domain.presets import ModelPathDefault, Preset


def download_destination(workspace_root: Path, preset_id: str, repo: str) -> Path:
    return workspace_root / "models" / preset_id / Path(*repo.split("/"))


def target_local_path(
    workspace_root: Path,
    preset_id: str,
    repo: str,
    relative_path: str,
) -> Path:
    destination = download_destination(workspace_root, preset_id, repo)
    if not relative_path:
        return destination
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe model download target path: {relative_path}")
    return destination / Path(*pure.parts)


def managed_model_paths(preset: Preset, workspace_root: Path) -> dict[str, Path]:
    """Fields that can be resolved to an auto-downloaded workspace location."""
    paths: dict[str, Path] = {}
    for download in preset.downloads:
        if not download.auto_download:
            continue
        for target in download.targets:
            if target.field in paths:
                continue
            paths[target.field] = target_local_path(
                workspace_root, preset.id, download.repo, target.path
            )
    return paths


def preset_path_defaults(preset: Preset, workspace_root: Path) -> list[ModelPathDefault]:
    resolved = managed_model_paths(preset, workspace_root)
    return [
        ModelPathDefault(field=field.key, path=str(resolved[field.key]))
        for field in preset.fields
        if field.kind == "path" and field.key in resolved
    ]


def grouped_preset_downloads(preset: Preset) -> list[tuple[str, tuple[str, ...]]]:
    """Combine auto-download entries by repository, preserving declaration order."""
    grouped: dict[str, list[str] | None] = {}
    for download in preset.downloads:
        if not download.auto_download:
            continue
        if not download.files:
            grouped[download.repo] = None
            continue
        if download.repo in grouped:
            existing = grouped[download.repo]
            if existing is None:
                continue
            for file in download.files:
                if file not in existing:
                    existing.append(file)
            continue
        grouped[download.repo] = list(download.files)
    return [(repo, () if files is None else tuple(files)) for repo, files in grouped.items()]


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        found: list[str] = []
        for item in value.values():
            found.extend(_iter_strings(item))
        return found
    if isinstance(value, list):
        found = []
        for item in value:
            found.extend(_iter_strings(item))
        return found
    return []


def missing_download_paths(
    preset: Preset,
    model_config: dict[str, Any],
    workspace_root: Path,
) -> list[Path]:
    """Managed paths referenced by a rendered model config that are absent on disk."""
    managed = {str(path): path for path in managed_model_paths(preset, workspace_root).values()}
    referenced = {
        managed[value]
        for value in _iter_strings(model_config)
        if value in managed and not managed[value].exists()
    }
    return sorted(referenced)

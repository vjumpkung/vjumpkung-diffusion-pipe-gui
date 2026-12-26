"""Stream Hugging Face repository files using only the Python standard library."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ...domain.entities import DownloadProgress

_HF_API = "https://huggingface.co/api/models"
_HF_BASE = "https://huggingface.co"
_CHUNK_BYTES = 1024 * 1024
_PROGRESS_INTERVAL_SECONDS = 0.25


def _http_message(error: HTTPError, repo: str) -> str:
    if error.code in {401, 403}:
        return (
            f"Access denied for {repo}. Accept the repository license on Hugging Face "
            "and configure a valid HF_TOKEN."
        )
    if error.code == 404:
        return f"Hugging Face repository or file was not found for {repo}."
    return f"Hugging Face returned HTTP {error.code} for {repo}."


class HuggingFaceDownloader:
    """Implements the ModelDownloader port for public and gated Hugging Face repos."""

    async def download_repository(
        self,
        *,
        repo: str,
        files: Sequence[str],
        destination: Path,
        token: str | None,
        on_progress: Callable[[DownloadProgress], None],
    ) -> None:
        await asyncio.to_thread(
            self._download_sync,
            repo=repo,
            files=tuple(files),
            destination=destination,
            token=token,
            on_progress=on_progress,
        )

    def _download_sync(
        self,
        *,
        repo: str,
        files: tuple[str, ...],
        destination: Path,
        token: str | None,
        on_progress: Callable[[DownloadProgress], None],
    ) -> None:
        headers = {"User-Agent": "diffusion-pipe-gui/1"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        tree = self._repo_tree(repo, headers)
        sizes: dict[str, int | None] = {}
        for entry in tree:
            if entry.get("type") != "file":
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not path:
                continue
            raw_size = entry.get("size")
            sizes[path] = (
                int(raw_size)
                if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0
                else None
            )

        paths = list(dict.fromkeys(files)) if files else sorted(sizes)
        if not paths:
            raise RuntimeError(f"No downloadable files were found in {repo}.")

        destination.mkdir(parents=True, exist_ok=True)
        root = destination.resolve()
        expected_sizes = [sizes.get(path) for path in paths]
        total_bytes = (
            sum(size for size in expected_sizes if size is not None)
            if all(size is not None for size in expected_sizes)
            else None
        )

        downloaded_bytes = 0
        files_downloaded = 0
        pending: list[tuple[str, Path, int | None]] = []
        for path, expected in zip(paths, expected_sizes, strict=True):
            target = self._safe_target(root, path)
            if target.is_file() and (expected is None or target.stat().st_size == expected):
                downloaded_bytes += target.stat().st_size
                files_downloaded += 1
                continue
            pending.append((path, target, expected))

        def emit(*, current_file: str | None = None) -> None:
            on_progress(
                DownloadProgress(
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=total_bytes,
                    files_downloaded=files_downloaded,
                    files_total=len(paths),
                    current_file=current_file,
                )
            )

        emit(current_file=pending[0][0] if pending else None)
        last_emit = time.monotonic()
        for path, target, expected in pending:
            emit(current_file=path)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            url = f"{_HF_BASE}/{repo}/resolve/main/{quote(path, safe='/')}"
            request = Request(url, headers=headers)
            try:
                with urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
                    while True:
                        chunk = response.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded_bytes += len(chunk)
                        now = time.monotonic()
                        if now - last_emit >= _PROGRESS_INTERVAL_SECONDS:
                            emit(current_file=path)
                            last_emit = now
            except HTTPError as error:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Could not download {path} from {repo}. {_http_message(error, repo)}"
                ) from error
            except (URLError, OSError) as error:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Network error while downloading {path} from {repo}: {error}"
                ) from error
            actual_size = temporary.stat().st_size
            if expected is not None and actual_size != expected:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Downloaded size mismatch for {path} from {repo} "
                    f"(expected {expected} bytes, got {actual_size})."
                )
            os.replace(temporary, target)
            files_downloaded += 1
            emit(current_file=path)
        emit(current_file=None)

    def _repo_tree(self, repo: str, headers: dict[str, str]) -> list[dict[str, Any]]:
        url = f"{_HF_API}/{repo}/tree/main?recursive=true&expand=false"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=60) as response:
                raw = cast(object, json.loads(response.read().decode("utf-8")))
        except HTTPError as error:
            raise RuntimeError(_http_message(error, repo)) from error
        except (URLError, OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not list files for {repo}: {error}") from error
        if not isinstance(raw, list):
            raise RuntimeError(f"Unexpected file listing for {repo}.")
        entries: list[dict[str, Any]] = []
        for item in cast(list[object], raw):
            if isinstance(item, dict):
                entries.append(cast(dict[str, Any], item))
        return entries

    def _safe_target(self, root: Path, relative_path: str) -> Path:
        pure = PurePosixPath(relative_path)
        if pure.is_absolute() or ".." in pure.parts:
            raise RuntimeError(f"Refusing to download unsafe path '{relative_path}'.")
        candidate = (root / Path(*pure.parts)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise RuntimeError(f"Refusing to download unsafe path '{relative_path}'.") from error
        return candidate

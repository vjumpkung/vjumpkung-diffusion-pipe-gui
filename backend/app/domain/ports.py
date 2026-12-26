"""Ports implemented by infrastructure adapters and consumed by application use cases."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .entities import Dataset, DatasetOptions, DownloadProgress, Job, RuntimeInfo, SystemSnapshot


@runtime_checkable
class BinaryStream(Protocol):
    """Readable binary stream accepted from HTTP uploads and in-memory test buffers."""

    def read(self, size: int = -1) -> bytes: ...


class Clock(Protocol):
    def now_iso(self) -> str: ...


class IdGenerator(Protocol):
    def new_id(self, prefix: str = "") -> str: ...


class TomlCodec(Protocol):
    def dumps(self, data: dict[str, Any]) -> str: ...

    def loads(self, text: str) -> dict[str, Any]: ...


class JobRepository(Protocol):
    async def list_all(self) -> list[Job]: ...

    async def get(self, job_id: str) -> Job | None: ...

    async def add(self, job: Job) -> None: ...

    async def save(self, job: Job) -> None: ...

    async def delete(self, job_id: str) -> None: ...


class DatasetStore(Protocol):
    """Managed dataset metadata and media. Implementations are synchronous and thread-safe."""

    def list_all(self) -> list[Dataset]: ...

    def get(self, dataset_id: str) -> Dataset | None: ...

    def add(self, dataset: Dataset) -> None: ...

    def update(
        self,
        dataset_id: str,
        *,
        name: str,
        description: str,
        options: DatasetOptions,
        updated_at: str,
    ) -> Dataset: ...

    def delete(self, dataset_id: str) -> bool: ...

    def add_folder(
        self, dataset_id: str, folder_id: str, name: str, num_repeats: int, updated_at: str
    ) -> Dataset: ...

    def update_folder(
        self,
        dataset_id: str,
        folder_id: str,
        *,
        name: str,
        num_repeats: int,
        updated_at: str,
    ) -> Dataset: ...

    def delete_folder(self, dataset_id: str, folder_id: str, updated_at: str) -> Dataset: ...

    def save_uploads(
        self,
        dataset_id: str,
        folder_id: str,
        files: Sequence[tuple[str, BinaryStream]],
        *,
        max_bytes: int,
        updated_at: str,
    ) -> Dataset: ...

    def set_caption(
        self,
        dataset_id: str,
        folder_id: str,
        media_name: str,
        caption: str,
        *,
        updated_at: str,
    ) -> Dataset: ...

    def delete_media(
        self, dataset_id: str, folder_id: str, media_name: str, *, updated_at: str
    ) -> Dataset: ...

    def media_file_path(self, dataset_id: str, folder_id: str, media_name: str) -> Path: ...


class RunningTraining(Protocol):
    @property
    def pid(self) -> int: ...

    def read_lines(self) -> AsyncIterator[str]: ...

    async def wait(self) -> int: ...

    async def terminate(self) -> None: ...


class RuntimeLauncher(Protocol):
    async def launch(self, argv: list[str], cwd: str, log_path: Path) -> RunningTraining: ...


class RuntimeInspector(Protocol):
    def inspect(self) -> RuntimeInfo: ...


class SystemMonitor(Protocol):
    def snapshot(self) -> SystemSnapshot: ...


class HFTokenStore(Protocol):
    """Persists the user-provided Hugging Face token outside job snapshots."""

    def load(self) -> str | None: ...

    def save(self, token: str | None) -> None: ...


class HFTokenProvider(Protocol):
    def token(self) -> str | None: ...


class ModelDownloader(Protocol):
    """Downloads repository files into a local directory without exposing tokens in logs."""

    async def download_repository(
        self,
        *,
        repo: str,
        files: Sequence[str],
        destination: Path,
        token: str | None,
        on_progress: Callable[[DownloadProgress], None],
    ) -> None: ...

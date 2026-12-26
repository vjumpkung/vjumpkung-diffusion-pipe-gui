"""Background model downloads with in-memory progress and status views."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Literal

from ...config import Settings
from ...domain.entities import DownloadProgress
from ...domain.errors import NotFoundError
from ...domain.ports import Clock, IdGenerator, ModelDownloader
from ...domain.presets import ModelPathDefault, Preset, get_preset, list_presets
from ..dto import (
    DownloadsOverview,
    DownloadTaskView,
    PresetDownloadStatus,
)
from .hf_token_service import HFTokenService
from .model_assets import (
    download_destination,
    grouped_preset_downloads,
    managed_model_paths,
    preset_path_defaults,
)

DownloadStatus = Literal["queued", "running", "completed", "failed"]


@dataclass
class _TaskState:
    id: str
    preset_id: str
    preset_name: str
    status: DownloadStatus
    destination: str
    downloaded_bytes: int
    total_bytes: int | None
    files_downloaded: int
    files_total: int
    current_file: str | None
    error: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None

    def view(self) -> DownloadTaskView:
        return DownloadTaskView(
            id=self.id,
            preset_id=self.preset_id,
            preset_name=self.preset_name,
            status=self.status,
            destination=self.destination,
            downloaded_bytes=self.downloaded_bytes,
            total_bytes=self.total_bytes,
            files_downloaded=self.files_downloaded,
            files_total=self.files_total,
            current_file=self.current_file,
            error=self.error,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
        )


class ModelDownloadService:
    """Runs one active download per preset and exposes progress to the UI."""

    def __init__(
        self,
        settings: Settings,
        ids: IdGenerator,
        clock: Clock,
        token_service: HFTokenService,
        downloader: ModelDownloader,
    ) -> None:
        self._settings: Settings = settings
        self._ids: IdGenerator = ids
        self._clock: Clock = clock
        self._tokens: HFTokenService = token_service
        self._downloader: ModelDownloader = downloader
        self._tasks: dict[str, _TaskState] = {}
        self._handles: dict[str, asyncio.Task[None]] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    async def start_preset_download(self, preset_id: str) -> DownloadTaskView:
        preset = get_preset(preset_id)
        async with self._lock:
            for state in self._tasks.values():
                if state.preset_id == preset_id and state.status in {"queued", "running"}:
                    return state.view()
            task_id = self._ids.new_id("dl")
            state = _TaskState(
                id=task_id,
                preset_id=preset.id,
                preset_name=preset.name,
                status="queued",
                destination=str(self._settings.workspace_root / "models" / preset.id),
                downloaded_bytes=0,
                total_bytes=None,
                files_downloaded=0,
                files_total=0,
                current_file=None,
                error=None,
                created_at=self._clock.now_iso(),
                started_at=None,
                finished_at=None,
            )
            self._tasks[task_id] = state
            self._handles[task_id] = asyncio.create_task(
                self._run(state, preset), name=f"download-{task_id}"
            )
            return state.view()

    async def wait_for_task(self, task_id: str) -> DownloadTaskView:
        state = self._tasks.get(task_id)
        if state is None:
            raise NotFoundError(f"Download task '{task_id}' was not found.")
        handle = self._handles.get(task_id)
        if handle is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(handle)
        return state.view()

    async def ensure_preset_downloaded(self, preset_id: str) -> DownloadTaskView:
        started = await self.start_preset_download(preset_id)
        view = await self.wait_for_task(started.id)
        if view.status == "failed":
            raise RuntimeError(view.error or "Model download failed.")
        return view

    def overview(self) -> DownloadsOverview:
        ordered_tasks = sorted(
            self._tasks.values(), key=lambda state: (state.created_at, state.id), reverse=True
        )
        preset_statuses: list[PresetDownloadStatus] = []
        for preset in list_presets():
            managed = list(
                dict.fromkeys(managed_model_paths(preset, self._settings.workspace_root).values())
            )
            existing = sum(1 for path in managed if path.exists())
            preset_statuses.append(
                PresetDownloadStatus(
                    preset_id=preset.id,
                    downloaded=bool(managed) and existing == len(managed),
                    files_total=len(managed),
                    files_existing=existing,
                    destination=str(self._settings.workspace_root / "models" / preset.id),
                )
            )
        return DownloadsOverview(
            tasks=[state.view() for state in ordered_tasks],
            presets=preset_statuses,
        )

    def preset_paths(self, preset: Preset) -> list[ModelPathDefault]:
        return preset_path_defaults(preset, self._settings.workspace_root)

    async def shutdown(self) -> None:
        handles = list(self._handles.values())
        for handle in handles:
            if not handle.done():
                handle.cancel()
        for handle in handles:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await handle

    async def _run(self, state: _TaskState, preset: Preset) -> None:
        token = self._tokens.token()
        state.status = "running"
        state.started_at = self._clock.now_iso()
        base_downloaded = 0
        base_total: int | None = 0
        base_files_downloaded = 0
        base_files_total = 0
        last_progress = DownloadProgress()

        def on_progress(progress: DownloadProgress) -> None:
            nonlocal last_progress
            last_progress = progress
            state.downloaded_bytes = base_downloaded + progress.downloaded_bytes
            if base_total is not None and progress.total_bytes is not None:
                state.total_bytes = base_total + progress.total_bytes
            else:
                state.total_bytes = None
            state.files_downloaded = base_files_downloaded + progress.files_downloaded
            state.files_total = base_files_total + (progress.files_total or 0)
            state.current_file = progress.current_file

        try:
            entries = grouped_preset_downloads(preset)
            if not entries:
                raise RuntimeError(f"{preset.name} has no downloadable model files.")
            for repo, files in entries:
                destination = download_destination(self._settings.workspace_root, preset.id, repo)
                last_progress = DownloadProgress()
                await self._downloader.download_repository(
                    repo=repo,
                    files=files,
                    destination=destination,
                    token=token,
                    on_progress=on_progress,
                )
                base_downloaded += last_progress.downloaded_bytes
                if base_total is not None and last_progress.total_bytes is not None:
                    base_total += last_progress.total_bytes
                else:
                    base_total = None
                base_files_downloaded += last_progress.files_downloaded
                base_files_total += last_progress.files_total or 0
            state.downloaded_bytes = base_downloaded
            state.total_bytes = base_total
            state.files_downloaded = base_files_downloaded
            state.files_total = base_files_total
            state.current_file = None
            state.status = "completed"
            state.finished_at = self._clock.now_iso()
        except asyncio.CancelledError:
            state.status = "failed"
            state.error = "Download cancelled."
            state.current_file = None
            state.finished_at = self._clock.now_iso()
            raise
        except Exception as error:
            state.status = "failed"
            state.error = self._redact(str(error), token) or "Model download failed."
            state.current_file = None
            state.finished_at = self._clock.now_iso()

    def _redact(self, message: str, token: str | None) -> str:
        if token:
            message = message.replace(token, "***")
        return message[:600]

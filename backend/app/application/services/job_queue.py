"""Single-worker training queue, process supervision and output collection."""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import shutil
import time
import tomllib
import zipfile
from collections import deque
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast
from urllib.parse import quote
from uuid import uuid4

from ...config import Settings
from ...domain.entities import Job, JobStatus, RuntimeInfo
from ...domain.errors import (
    InvalidStateError,
    NotFoundError,
    RuntimeUnavailableError,
)
from ...domain.ports import (
    Clock,
    JobRepository,
    RunningTraining,
    RuntimeInspector,
    RuntimeLauncher,
)
from ...domain.presets import get_preset, has_preset
from ..dto import LogChunk, OutputFile, OutputListing
from .log_parser import TrainingLogParser
from .model_assets import missing_download_paths
from .model_downloads import ModelDownloadService
from .training_builder import TrainingConfigBuilder

_LOG_CHUNK_LIMIT = 262_144
_WATCHER_INTERVAL_SECONDS = 0.35
_PROGRESS_SAVE_INTERVAL_SECONDS = 0.4


class JobQueueService:
    """Owns the single active training process and all legal job state transitions."""

    def __init__(
        self,
        settings: Settings,
        repository: JobRepository,
        clock: Clock,
        runtime_inspector: RuntimeInspector,
        launcher: RuntimeLauncher,
        builder: TrainingConfigBuilder,
        log_parser: TrainingLogParser,
        downloads: ModelDownloadService,
    ) -> None:
        self._settings: Settings = settings
        self._repository: JobRepository = repository
        self._clock: Clock = clock
        self._runtime_inspector: RuntimeInspector = runtime_inspector
        self._launcher: RuntimeLauncher = launcher
        self._builder: TrainingConfigBuilder = builder
        self._log_parser: TrainingLogParser = log_parser
        self._downloads: ModelDownloadService = downloads
        self._lock: asyncio.Lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._process: RunningTraining | None = None
        self._active_job_id: str | None = None
        self._active_job: Job | None = None
        self._shutting_down: bool = False

    # ------------------------------------------------------------------ queries
    async def list_jobs(self) -> list[Job]:
        jobs = await self._repository.list_all()
        return sorted(jobs, key=lambda job: (job.created_at, job.id), reverse=True)

    async def get_job(self, job_id: str) -> Job:
        job = await self._repository.get(job_id)
        if job is None:
            raise NotFoundError(f"Job '{job_id}' was not found")
        return job

    def job_dir(self, job_id: str) -> Path:
        return self._settings.data_root / "jobs" / job_id

    def log_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.log"

    async def read_log(self, job_id: str, offset: int, limit: int = _LOG_CHUNK_LIMIT) -> LogChunk:
        await self.get_job(job_id)
        path = self.log_path(job_id)
        if not path.is_file():
            return LogChunk(content="", next_offset=0, total_size=0, reset=offset != 0)
        total = path.stat().st_size
        reset = offset < 0 or offset > total
        start = 0 if reset else offset
        safe_limit = max(1, min(limit, _LOG_CHUNK_LIMIT))
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(safe_limit)
        return LogChunk(
            content=data.decode("utf-8", errors="replace"),
            next_offset=start + len(data),
            total_size=total,
            reset=reset,
        )

    async def list_outputs(self, job_id: str) -> OutputListing:
        job = await self.get_job(job_id)
        run_dir = self._run_dir(job)
        if run_dir is None:
            return OutputListing(
                job_id=job.id,
                run_dir=job.run_dir,
                output_dir=job.output_dir,
                files=[],
                total_size=0,
                count=0,
                available=False,
            )
        files: list[OutputFile] = []
        total_size = 0
        for path in sorted(run_dir.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(run_dir)
            if any(part.startswith(".") for part in relative.parts):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            rel_posix = relative.as_posix()
            kind = self._classify_output(relative)
            total_size += stat.st_size
            files.append(
                OutputFile(
                    path=rel_posix,
                    name=path.name,
                    size=stat.st_size,
                    modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                    kind=kind,
                    download_url=f"/api/jobs/{job.id}/files?path={quote(rel_posix, safe='')}",
                )
            )
        return OutputListing(
            job_id=job.id,
            run_dir=job.run_dir,
            output_dir=job.output_dir,
            files=files,
            total_size=total_size,
            count=len(files),
            available=True,
        )

    async def resolve_output_file(self, job_id: str, relative_path: str) -> Path:
        job = await self.get_job(job_id)
        run_dir = self._run_dir(job)
        if run_dir is None:
            raise NotFoundError("This job has no output folder yet.")
        pure = PurePosixPath(relative_path)
        if not relative_path or pure.is_absolute() or ".." in pure.parts:
            raise NotFoundError("Output file was not found.")
        candidate = (run_dir / Path(*pure.parts)).resolve()
        try:
            candidate.relative_to(run_dir)
        except ValueError as error:
            raise NotFoundError("Output file was not found.") from error
        if not candidate.is_file():
            raise NotFoundError("Output file was not found.")
        return candidate

    async def create_archive(self, job_id: str) -> Path:
        listing = await self.list_outputs(job_id)
        if not listing.files:
            raise NotFoundError("No output files are available to download yet.")
        job = await self.get_job(job_id)
        run_dir = self._run_dir(job)
        if run_dir is None:
            raise NotFoundError("No output files are available to download yet.")
        tmp_dir = self._settings.data_root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        archive = tmp_dir / f"{job.id}-{uuid4().hex[:8]}.zip"
        try:
            with zipfile.ZipFile(
                archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as zf:
                for item in listing.files:
                    source = run_dir / Path(*PurePosixPath(item.path).parts)
                    if source.is_symlink() or not source.is_file():
                        continue
                    zf.write(source, arcname=item.path)
        except Exception:
            archive.unlink(missing_ok=True)
            raise
        return archive

    # ------------------------------------------------------------------ queueing
    async def enqueue(self, job: Job) -> Job:
        job_dir = self.job_dir(job.id)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "train.toml").write_text(job.config_toml, encoding="utf-8", newline="\n")
        (job_dir / "dataset.toml").write_text(job.dataset_toml, encoding="utf-8", newline="\n")
        log_path = job_dir / "job.log"
        if not log_path.exists():
            header = [
                "=== Diffusion Pipe GUI ===",
                f"Job: {job.name} ({job.id})",
                f"Queued: {job.created_at}",
                f"Runtime: {job.runtime_mode}",
                f"Command: {job.command}",
                "Waiting in queue.",
                "",
            ]
            log_path.write_text("\n".join(header), encoding="utf-8")
        async with self._lock:
            await self._repository.add(job)
        return job

    async def recover_running_jobs(self) -> None:
        async with self._lock:
            jobs = await self._repository.list_all()
            now = self._clock.now_iso()
            for job in jobs:
                if job.status != JobStatus.RUNNING:
                    continue
                job.transition(JobStatus.INTERRUPTED, now)
                job.error = (
                    "The backend stopped while this job was running. Retry it from the queue."
                )
                await self._repository.save(job)
                self._append_log_lines(
                    job,
                    [
                        "",
                        f"=== INTERRUPTED at {now}: "
                        "backend restarted while training was running ===",
                    ],
                )

    async def start_next(self) -> Job:
        async with self._lock:
            if self._shutting_down:
                raise InvalidStateError("The backend is shutting down.")
            if self._task is not None and not self._task.done():
                raise InvalidStateError(
                    "A training job is already running. Wait for it to finish or cancel it."
                )
            self._task = None
            runtime = self._runtime_inspector.inspect()
            if not runtime.ready:
                raise RuntimeUnavailableError(self._runtime_unavailable_message(runtime))
            jobs = await self._repository.list_all()
            queued = sorted(
                (job for job in jobs if job.status == JobStatus.QUEUED),
                key=lambda job: (job.created_at, job.id),
            )
            if not queued:
                raise InvalidStateError("The queue is empty. Add a training run first.")
            job = queued[0]
            job_dir = self.job_dir(job.id)
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "train.toml").write_text(job.config_toml, encoding="utf-8", newline="\n")
            (job_dir / "dataset.toml").write_text(job.dataset_toml, encoding="utf-8", newline="\n")
            log_path = job_dir / "job.log"

            output_dir = Path(job.output_dir)
            resume_dir = self._resume_run_dir(job, output_dir)
            if job.launch.resume_mode != "none" and resume_dir is None:
                raise InvalidStateError(
                    "The checkpoint folder for resuming no longer exists. Queue a fresh run."
                )

            baseline = (
                self._directory_names(output_dir) if job.launch.resume_mode == "none" else set()
            )
            now = self._clock.now_iso()
            job.transition(JobStatus.RUNNING, now)
            job.run_dir = str(resume_dir) if resume_dir is not None else None
            job.runtime_mode = runtime.mode
            job.argv = self._builder.build_argv(runtime, str(job_dir / "train.toml"), job.launch)
            job.command = shlex.join(job.argv)
            self._append_log_lines(
                job,
                ["", f"=== STARTED at {now} ===", f"Command: {job.command}", ""],
            )
            if runtime.mode == "deepspeed" and self._needs_model_download(job):
                self._active_job_id = job.id
                self._active_job = job
                self._process = None
                await self._repository.save(job)
                self._task = asyncio.create_task(
                    self._prepare_and_launch(job, runtime, log_path, baseline),
                    name=f"prepare-{job.id}",
                )
                return job
            return await self._launch_now(job, runtime, log_path, baseline)

    async def cancel_job(self, job_id: str) -> Job:
        async with self._lock:
            job = await self.get_job(job_id)
            if job.status == JobStatus.QUEUED:
                job.transition(JobStatus.CANCELLED, self._clock.now_iso())
                await self._repository.save(job)
                self._append_log_lines(job, ["", "=== CANCELLED while waiting in the queue ==="])
                return job
            if job.status != JobStatus.RUNNING:
                raise InvalidStateError("Only queued or running jobs can be cancelled.")
            job.cancel_requested = True
            if self._active_job is not None and self._active_job.id == job.id:
                self._active_job.cancel_requested = True
            await self._repository.save(job)
            process = self._process if self._active_job_id == job.id else None
            task = self._task

        if process is not None:
            with contextlib.suppress(Exception):
                await process.terminate()
        if task is not None:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=15)
        return await self.get_job(job_id)

    async def delete_job(self, job_id: str) -> None:
        async with self._lock:
            job = await self.get_job(job_id)
            if job.status == JobStatus.RUNNING or self._active_job_id == job_id:
                raise InvalidStateError("Cancel the running job before deleting it.")
            await self._repository.delete(job_id)
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    async def shutdown(self) -> None:
        async with self._lock:
            self._shutting_down = True
            task = self._task
            process = self._process
        if process is not None:
            with contextlib.suppress(Exception):
                await process.terminate()
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=12)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            except (asyncio.CancelledError, Exception):
                pass

    # ------------------------------------------------------------------ supervision
    async def _prepare_and_launch(
        self,
        job: Job,
        runtime: RuntimeInfo,
        log_path: Path,
        baseline: set[str],
    ) -> None:
        launched = False
        try:
            self._append_log_lines(
                job,
                [
                    "=== PREPARING MODEL FILES ===",
                    f"Downloading missing model files for {job.preset_name}…",
                    "",
                ],
            )
            download = asyncio.create_task(
                self._downloads.ensure_preset_downloaded(job.preset_id),
                name=f"model-download-{job.id}",
            )
            while not download.done():
                await asyncio.wait({download}, timeout=0.25)
                if not job.cancel_requested and not self._shutting_down:
                    continue
                download.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await download
                finished_at = self._clock.now_iso()
                if self._shutting_down:
                    job.error = "The backend stopped while this job was preparing model files."
                    job.transition(JobStatus.INTERRUPTED, finished_at)
                else:
                    job.error = None
                    job.transition(JobStatus.CANCELLED, finished_at)
                self._append_log_lines(
                    job,
                    [
                        "",
                        f"=== {job.status.value.upper()} at {finished_at} ==="
                        + (f" {job.error}" if job.error else ""),
                    ],
                )
                await self._repository.save(job)
                self._clear_active(job.id)
                return
            view = download.result()
            if job.cancel_requested or self._shutting_down:
                finished_at = self._clock.now_iso()
                if self._shutting_down:
                    job.error = "The backend stopped while this job was preparing model files."
                    job.transition(JobStatus.INTERRUPTED, finished_at)
                else:
                    job.error = None
                    job.transition(JobStatus.CANCELLED, finished_at)
                self._append_log_lines(
                    job,
                    [
                        "",
                        f"=== {job.status.value.upper()} at {finished_at} ==="
                        + (f" {job.error}" if job.error else ""),
                    ],
                )
                await self._repository.save(job)
                self._clear_active(job.id)
                return
            self._append_log_lines(
                job,
                [
                    f"=== MODEL DOWNLOAD COMPLETE ({view.files_downloaded} files) ===",
                    "",
                ],
            )
            await self._launch_now(job, runtime, log_path, baseline)
            launched = True
        except asyncio.CancelledError:
            if job.status == JobStatus.RUNNING:
                finished_at = self._clock.now_iso()
                job.error = "The backend stopped while this job was preparing model files."
                job.transition(JobStatus.INTERRUPTED, finished_at)
                with contextlib.suppress(Exception):
                    await self._repository.save(job)
                self._append_log_lines(
                    job,
                    ["", f"=== INTERRUPTED at {finished_at}: backend stopped ==="],
                )
            self._clear_active(job.id)
            raise
        except Exception as error:
            if job.status == JobStatus.RUNNING:
                finished_at = self._clock.now_iso()
                job.error = f"Could not download model files: {error}"
                job.transition(JobStatus.FAILED, finished_at)
                self._append_log_lines(job, ["", f"=== FAILED at {finished_at}: {job.error} ==="])
                with contextlib.suppress(Exception):
                    await self._repository.save(job)
            self._clear_active(job.id)
        finally:
            if not launched:
                self._clear_active(job.id)

    async def _launch_now(
        self,
        job: Job,
        runtime: RuntimeInfo,
        log_path: Path,
        baseline: set[str],
    ) -> Job:
        try:
            process = await self._launcher.launch(job.argv, runtime.working_dir, log_path)
        except Exception as error:
            failed_at = self._clock.now_iso()
            job.error = f"Could not start the trainer: {error}"
            job.transition(JobStatus.FAILED, failed_at)
            self._append_log_lines(job, [f"=== FAILED at {failed_at}: {job.error} ==="])
            await self._repository.save(job)
            self._clear_active(job.id)
            return job
        job.pid = process.pid
        self._process = process
        self._active_job_id = job.id
        self._active_job = job
        await self._repository.save(job)
        self._task = asyncio.create_task(
            self._supervise(job, process, log_path, baseline),
            name=f"training-{job.id}",
        )
        return job

    def _clear_active(self, job_id: str) -> None:
        if self._active_job_id == job_id and self._process is None:
            self._active_job_id = None
            self._active_job = None
            self._task = None

    def _needs_model_download(self, job: Job) -> bool:
        if job.runtime_mode != "deepspeed" or not has_preset(job.preset_id):
            return False
        try:
            config = tomllib.loads(job.config_toml)
        except tomllib.TOMLDecodeError:
            return False
        raw_model = config.get("model")
        if not isinstance(raw_model, dict):
            return False
        model = cast(dict[str, Any], raw_model)
        return bool(
            missing_download_paths(get_preset(job.preset_id), model, self._settings.workspace_root)
        )

    async def _supervise(
        self,
        job: Job,
        process: RunningTraining,
        log_path: Path,
        baseline: set[str],
    ) -> None:
        watcher: asyncio.Task[None] | None = None
        error_hints: deque[str] = deque(maxlen=5)
        try:
            if job.launch.resume_mode == "none":
                watcher = asyncio.create_task(
                    self._watch_for_run_dir(job, baseline),
                    name=f"run-dir-{job.id}",
                )
            last_save = time.monotonic()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8", errors="replace") as stream:
                async for raw_line in process.read_lines():
                    line = self._log_parser.clean(raw_line)
                    stream.write(line + "\n")
                    stream.flush()
                    if (
                        line.strip()
                        and self._log_parser.looks_like_error(line)
                        and len(line) <= 1000
                    ):
                        error_hints.append(line.strip())
                    changed = self._log_parser.parse(line, job.progress)
                    now_monotonic = time.monotonic()
                    if changed and now_monotonic - last_save >= _PROGRESS_SAVE_INTERVAL_SECONDS:
                        await self._repository.save(job)
                        last_save = now_monotonic
                returncode = await process.wait()

            if watcher is not None:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
                watcher = None
            if job.run_dir is None:
                discovered = self._newest_new_dir(Path(job.output_dir), baseline)
                if discovered is not None:
                    job.run_dir = str(discovered)

            job.returncode = returncode
            finished_at = self._clock.now_iso()
            if self._shutting_down:
                target = JobStatus.INTERRUPTED
                error: str | None = (
                    "The backend stopped while this job was running. Retry it from the queue."
                )
            elif job.cancel_requested:
                target = JobStatus.CANCELLED
                error = None
            elif returncode == 0:
                target = JobStatus.COMPLETED
                error = None
            else:
                target = JobStatus.FAILED
                hint = error_hints[-1][:500] if error_hints else ""
                error = f"Trainer exited with code {returncode}."
                if hint:
                    error = f"{error} Last error line: {hint}"
            job.error = error
            job.transition(target, finished_at)
            self._append_log_lines(
                job,
                [
                    "",
                    f"=== {target.value.upper()} at {finished_at} (exit code {returncode}) ==="
                    + (f" {error}" if error else ""),
                ],
            )
            await self._repository.save(job)
        except asyncio.CancelledError:
            if job.status == JobStatus.RUNNING:
                finished_at = self._clock.now_iso()
                job.error = (
                    "The backend stopped while this job was running. Retry it from the queue."
                )
                job.transition(JobStatus.INTERRUPTED, finished_at)
                with contextlib.suppress(Exception):
                    await self._repository.save(job)
                self._append_log_lines(
                    job, ["", f"=== INTERRUPTED at {finished_at}: backend stopped ==="]
                )
            raise
        except Exception as error:
            if job.status == JobStatus.RUNNING:
                finished_at = self._clock.now_iso()
                job.error = f"Training supervisor failed: {error}"
                job.transition(JobStatus.FAILED, finished_at)
                with contextlib.suppress(Exception):
                    await self._repository.save(job)
                self._append_log_lines(job, ["", f"=== FAILED at {finished_at}: {job.error} ==="])
        finally:
            if watcher is not None:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            if self._active_job_id == job.id:
                self._process = None
                self._active_job_id = None
                self._active_job = None
                self._task = None

    async def _watch_for_run_dir(self, job: Job, baseline: set[str]) -> None:
        output_dir = Path(job.output_dir)
        while True:
            discovered = self._newest_new_dir(output_dir, baseline)
            if discovered is not None:
                if job.run_dir is None:
                    job.run_dir = str(discovered)
                    await self._repository.save(job)
                return
            await asyncio.sleep(_WATCHER_INTERVAL_SECONDS)

    # ------------------------------------------------------------------ helpers
    def _append_log_lines(self, job: Job, lines: list[str]) -> None:
        path = self.log_path(job.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", errors="replace") as stream:
            for line in lines:
                stream.write(line + "\n")
            stream.flush()

    def _directory_names(self, output_dir: Path) -> set[str]:
        if not output_dir.is_dir():
            return set()
        try:
            return {item.name for item in output_dir.iterdir() if item.is_dir()}
        except OSError:
            return set()

    def _newest_new_dir(self, output_dir: Path, baseline: set[str]) -> Path | None:
        if not output_dir.is_dir():
            return None
        try:
            new_names = sorted(
                item.name
                for item in output_dir.iterdir()
                if item.is_dir() and item.name not in baseline
            )
        except OSError:
            return None
        if not new_names:
            return None
        return output_dir / new_names[-1]

    def _resume_run_dir(self, job: Job, output_dir: Path) -> Path | None:
        if job.launch.resume_mode == "latest":
            if not output_dir.is_dir():
                return None
            directories = sorted(
                (item for item in output_dir.iterdir() if item.is_dir()),
                key=lambda item: item.name,
            )
            return directories[-1] if directories else None
        if job.launch.resume_mode == "specific" and job.launch.checkpoint_name:
            candidate = output_dir / job.launch.checkpoint_name
            return candidate if candidate.is_dir() else None
        return None

    def _run_dir(self, job: Job) -> Path | None:
        if not job.run_dir:
            return None
        candidate = Path(job.run_dir).resolve()
        output_root = Path(job.output_dir).resolve()
        try:
            candidate.relative_to(output_root)
        except ValueError:
            return None
        return candidate if candidate.is_dir() else None

    def _classify_output(
        self, relative: Path
    ) -> Literal["config", "checkpoint", "adapter", "other"]:
        name = relative.name.lower()
        parts = [part.lower() for part in relative.parts]
        if name in {"train.toml", "dataset.toml"} or name.endswith(".toml"):
            return "config"
        if any(part.startswith("global_step") or "checkpoint" in part for part in parts):
            return "checkpoint"
        if (
            "adapter" in name
            or "lora" in name
            or name.endswith((".safetensors", ".pt", ".pth", ".bin", ".ckpt"))
        ):
            return "adapter"
        return "other"

    def _runtime_unavailable_message(self, runtime: RuntimeInfo) -> str:
        message = runtime.problem or "The training runtime is not ready."
        if runtime.hint:
            message = f"{message} {runtime.hint}"
        return message

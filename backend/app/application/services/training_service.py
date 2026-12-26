"""Training use cases: preview a run, queue it, and retry a terminal job."""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import Any

from ...config import Settings
from ...domain.entities import Job, JobProgress, JobStatus, RuntimeInfo
from ...domain.errors import (
    InvalidStateError,
    RuntimeUnavailableError,
    TrainingValidationError,
)
from ...domain.ports import (
    Clock,
    DatasetStore,
    IdGenerator,
    RuntimeInspector,
    TomlCodec,
)
from ...domain.services.path_guard import validate_relative_folder
from ..dto import (
    PreparedTraining,
    TrainingPreview,
    TrainingRequest,
    ValidationIssue,
)
from .job_queue import JobQueueService
from .training_builder import TrainingConfigBuilder


class TrainingService:
    def __init__(
        self,
        settings: Settings,
        clock: Clock,
        ids: IdGenerator,
        codec: TomlCodec,
        dataset_store: DatasetStore,
        queue: JobQueueService,
        runtime_inspector: RuntimeInspector,
        builder: TrainingConfigBuilder,
    ) -> None:
        self._settings: Settings = settings
        self._clock: Clock = clock
        self._ids: IdGenerator = ids
        self._codec: TomlCodec = codec
        self._dataset_store: DatasetStore = dataset_store
        self._queue: JobQueueService = queue
        self._runtime_inspector: RuntimeInspector = runtime_inspector
        self._builder: TrainingConfigBuilder = builder

    async def preview(self, request: TrainingRequest) -> TrainingPreview:
        runtime = self._runtime_inspector.inspect()
        dataset = (
            await asyncio.to_thread(self._dataset_store.get, request.dataset_id)
            if request.dataset_id
            else None
        )
        placeholder_dir = self._settings.data_root / "jobs" / "<job-id>"
        prepared = self._builder.prepare(request, placeholder_dir, runtime, dataset)
        return prepared.to_preview()

    async def enqueue(self, request: TrainingRequest) -> Job:
        runtime = self._runtime_inspector.inspect()
        if not runtime.ready:
            raise RuntimeUnavailableError(self._runtime_message(runtime))
        job_id = self._ids.new_id("job")
        job_dir = self._settings.data_root / "jobs" / job_id
        dataset = (
            await asyncio.to_thread(self._dataset_store.get, request.dataset_id)
            if request.dataset_id
            else None
        )
        prepared = self._builder.prepare(request, job_dir, runtime, dataset)
        self._raise_if_invalid(prepared)
        return await self._enqueue_prepared(request, prepared, runtime, job_id, job_dir)

    async def retry_job(self, job_id: str) -> Job:
        old = await self._queue.get_job(job_id)
        if old.status not in {JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED}:
            raise InvalidStateError("Only failed, cancelled or interrupted jobs can be retried.")
        runtime = self._runtime_inspector.inspect()
        if not runtime.ready:
            raise RuntimeUnavailableError(self._runtime_message(runtime))
        new_id = self._ids.new_id("job")
        new_dir = self._settings.data_root / "jobs" / new_id
        new_dir.mkdir(parents=True, exist_ok=True)

        config = self._codec.loads(old.config_toml)
        config["output_dir"] = old.output_dir
        config["dataset"] = str(new_dir / "dataset.toml")
        config_toml = self._codec.dumps(config)
        launch = old.launch.model_copy(deep=True)
        argv = self._builder.build_argv(runtime, str(new_dir / "train.toml"), launch)
        now = self._clock.now_iso()
        base_name = old.name
        name = base_name if len(base_name) <= 92 else base_name[:92].rstrip()
        job = Job(
            id=new_id,
            name=f"{name} (retry)",
            preset_id=old.preset_id,
            preset_name=old.preset_name,
            model_type=old.model_type,
            adapter_mode=old.adapter_mode,
            dataset_id=old.dataset_id,
            dataset_name=old.dataset_name,
            output_folder=old.output_folder,
            output_dir=old.output_dir,
            config_toml=config_toml,
            dataset_toml=old.dataset_toml,
            launch=launch,
            argv=argv,
            command=shlex.join(argv),
            runtime_mode=runtime.mode,
            status=JobStatus.QUEUED,
            created_at=now,
            progress=JobProgress(
                max_steps=_optional_int(config.get("max_steps")),
                total_epochs=_optional_int(config.get("epochs")),
            ),
        )
        return await self._queue.enqueue(job)

    async def _enqueue_prepared(
        self,
        request: TrainingRequest,
        prepared: PreparedTraining,
        runtime: RuntimeInfo,
        job_id: str,
        job_dir: Path,
    ) -> Job:
        if prepared.config_toml is None or prepared.command is None:
            raise TrainingValidationError(
                [
                    ValidationIssue(
                        field="config", message="The training config could not be rendered."
                    )
                ]
            )
        if prepared.dataset_toml is None:
            raise TrainingValidationError(
                [
                    ValidationIssue(
                        field="dataset_id", message="The dataset config could not be rendered."
                    )
                ]
            )
        output_dir = prepared.output_dir or str(job_dir)
        now = self._clock.now_iso()
        job = Job(
            id=job_id,
            name=request.name.strip(),
            preset_id=prepared.preset_id,
            preset_name=prepared.preset_name,
            model_type=prepared.model_type,
            adapter_mode=request.adapter_mode,
            dataset_id=request.dataset_id,
            dataset_name=prepared.dataset_name,
            output_folder=validate_relative_folder(request.output_folder, field="output_folder"),
            output_dir=output_dir,
            config_toml=prepared.config_toml,
            dataset_toml=prepared.dataset_toml,
            launch=prepared.launch.model_copy(deep=True),
            argv=list(prepared.argv),
            command=prepared.command,
            runtime_mode=runtime.mode,
            status=JobStatus.QUEUED,
            created_at=now,
            progress=JobProgress(
                max_steps=_optional_int((prepared.config_dict or {}).get("max_steps")),
                total_epochs=_optional_int((prepared.config_dict or {}).get("epochs")),
            ),
        )
        return await self._queue.enqueue(job)

    def _raise_if_invalid(self, prepared: PreparedTraining) -> None:
        if prepared.valid:
            return
        if any(issue.field == "runtime" for issue in prepared.errors):
            raise RuntimeUnavailableError(self._runtime_message(prepared.runtime))
        raise TrainingValidationError(list(prepared.errors))

    def _runtime_message(self, runtime: RuntimeInfo) -> str:
        message = runtime.problem or "The training runtime is not ready."
        if runtime.hint:
            message = f"{message} {runtime.hint}"
        return message


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None

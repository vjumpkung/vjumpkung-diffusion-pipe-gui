"""Composition root. The only place where infrastructure adapters meet use cases."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .application.services.auth_service import AuthService
from .application.services.dataset_renderer import DatasetTomlRenderer
from .application.services.dataset_service import DatasetService
from .application.services.job_queue import JobQueueService
from .application.services.log_parser import TrainingLogParser
from .application.services.system_service import SystemService
from .application.services.training_builder import TrainingConfigBuilder
from .application.services.training_service import TrainingService
from .config import Settings
from .infrastructure.common import SystemClock, UuidGenerator
from .infrastructure.persistence.job_repository import JsonJobRepository
from .infrastructure.persistence.local_dataset_store import LocalDatasetStore
from .infrastructure.runtime.runtime import (
    LocalProcessLauncher,
    RuntimeDetectionService,
)
from .infrastructure.system.probe import PsutilSystemMonitor
from .infrastructure.toml.codec import TomlKitCodec


class AppContainer(BaseModel):
    """Typed service graph shared by routes and the application lifespan."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        protected_namespaces=(),
    )

    settings: Settings
    clock: SystemClock
    ids: UuidGenerator
    codec: TomlKitCodec
    repository: JsonJobRepository
    dataset_store: LocalDatasetStore
    renderer: DatasetTomlRenderer
    builder: TrainingConfigBuilder
    runtime_inspector: RuntimeDetectionService
    launcher: LocalProcessLauncher
    log_parser: TrainingLogParser
    queue: JobQueueService
    datasets: DatasetService
    training: TrainingService
    system: SystemService
    auth: AuthService
    monitor: PsutilSystemMonitor

    @classmethod
    def build(cls, settings: Settings) -> AppContainer:
        settings.ensure_directories()
        clock = SystemClock()
        ids = UuidGenerator()
        codec = TomlKitCodec()
        repository = JsonJobRepository(settings.data_root / "jobs.json")
        dataset_store = LocalDatasetStore(
            settings.workspace_root, settings.data_root / "datasets.json"
        )
        renderer = DatasetTomlRenderer(codec)
        builder = TrainingConfigBuilder(settings, codec, renderer)
        runtime_inspector = RuntimeDetectionService(settings)
        launcher = LocalProcessLauncher(settings)
        log_parser = TrainingLogParser()
        queue = JobQueueService(
            settings=settings,
            repository=repository,
            clock=clock,
            runtime_inspector=runtime_inspector,
            launcher=launcher,
            builder=builder,
            log_parser=log_parser,
        )
        datasets = DatasetService(
            store=dataset_store,
            clock=clock,
            ids=ids,
            renderer=renderer,
            max_upload_bytes=settings.max_upload_bytes,
        )
        training = TrainingService(
            settings=settings,
            clock=clock,
            ids=ids,
            codec=codec,
            dataset_store=dataset_store,
            queue=queue,
            runtime_inspector=runtime_inspector,
            builder=builder,
        )
        monitor = PsutilSystemMonitor(clock)
        system = SystemService(settings, runtime_inspector, monitor)
        auth = AuthService(settings.password)
        return cls(
            settings=settings,
            clock=clock,
            ids=ids,
            codec=codec,
            repository=repository,
            dataset_store=dataset_store,
            renderer=renderer,
            builder=builder,
            runtime_inspector=runtime_inspector,
            launcher=launcher,
            log_parser=log_parser,
            queue=queue,
            datasets=datasets,
            training=training,
            system=system,
            auth=auth,
            monitor=monitor,
        )

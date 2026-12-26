"""Strict Pydantic HTTP contracts. Domain entities are mapped here, never returned raw."""

from __future__ import annotations

from typing import Literal

from ..application.dto import DatasetSummary, DownloadTaskView, SystemStatus
from ..application.dto import TrainingPreview as TrainingPreviewOut
from ..domain.base import FrozenStrictModel, StrictModel
from ..domain.entities import (
    Dataset,
    DatasetOptions,
    Job,
    JobProgress,
    JobStatus,
    LaunchOptions,
    RuntimeInfo,
    SystemSnapshot,
)
from ..domain.presets import PresetPublic


class HealthOut(FrozenStrictModel):
    status: Literal["ok"] = "ok"


class LoginIn(StrictModel):
    password: str


class AuthStatusOut(FrozenStrictModel):
    required: bool
    authenticated: bool


class PresetListOut(FrozenStrictModel):
    presets: list[PresetPublic]


class HfTokenIn(StrictModel):
    token: str


class DownloadStartIn(StrictModel):
    preset_id: str


class DownloadStartOut(FrozenStrictModel):
    task: DownloadTaskView


class JobOut(FrozenStrictModel):
    id: str
    name: str
    preset_id: str
    preset_name: str
    model_type: str
    adapter_mode: Literal["lora", "full"]
    dataset_id: str
    dataset_name: str
    output_folder: str
    output_dir: str
    config_toml: str
    dataset_toml: str
    launch: LaunchOptions
    argv: list[str]
    command: str
    runtime_mode: Literal["deepspeed", "demo"]
    status: JobStatus
    created_at: str
    started_at: str | None
    finished_at: str | None
    error: str | None
    returncode: int | None
    pid: int | None
    run_dir: str | None
    progress: JobProgress
    cancel_requested: bool

    @classmethod
    def from_job(cls, job: Job) -> JobOut:
        return cls.model_validate(job.model_dump())


class JobListOut(FrozenStrictModel):
    jobs: list[JobOut]

    @classmethod
    def from_jobs(cls, jobs: list[Job]) -> JobListOut:
        return cls(jobs=[JobOut.from_job(job) for job in jobs])


class QueueStartOut(FrozenStrictModel):
    job: JobOut


class RetryOut(FrozenStrictModel):
    job: JobOut


class MediaOut(FrozenStrictModel):
    media_name: str
    stem: str
    kind: Literal["image", "video"]
    size: int
    caption: str | None
    has_caption: bool


class DatasetFolderOut(FrozenStrictModel):
    id: str
    name: str
    num_repeats: int
    path: str
    media: list[MediaOut]
    media_count: int
    captioned_count: int


class DatasetOut(FrozenStrictModel):
    id: str
    name: str
    description: str
    options: DatasetOptions
    folders: list[DatasetFolderOut]
    media_count: int
    captioned_count: int
    image_count: int
    video_count: int
    created_at: str
    updated_at: str

    @classmethod
    def from_entity(cls, dataset: Dataset) -> DatasetOut:
        return cls(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            options=dataset.options.model_copy(deep=True),
            folders=[
                DatasetFolderOut(
                    id=folder.id,
                    name=folder.name,
                    num_repeats=folder.num_repeats,
                    path=folder.path,
                    media_count=folder.media_count,
                    captioned_count=folder.captioned_count,
                    media=[
                        MediaOut(
                            media_name=item.media_name,
                            stem=item.stem,
                            kind=item.kind,
                            size=item.size,
                            caption=item.caption,
                            has_caption=item.has_caption,
                        )
                        for item in folder.media
                    ],
                )
                for folder in dataset.folders
            ],
            media_count=dataset.media_count,
            captioned_count=dataset.captioned_count,
            image_count=dataset.image_count,
            video_count=dataset.video_count,
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
        )


class DatasetListOut(FrozenStrictModel):
    datasets: list[DatasetSummary]


class DatasetTomlOut(FrozenStrictModel):
    dataset_id: str
    toml: str


class RuntimeOut(FrozenStrictModel):
    runtime: RuntimeInfo


class ResourcesOut(FrozenStrictModel):
    resources: SystemSnapshot


__all__ = [
    "AuthStatusOut",
    "DatasetFolderOut",
    "DatasetListOut",
    "DatasetOut",
    "DatasetTomlOut",
    "DownloadStartIn",
    "DownloadStartOut",
    "HealthOut",
    "HfTokenIn",
    "JobListOut",
    "JobOut",
    "LoginIn",
    "MediaOut",
    "PresetListOut",
    "QueueStartOut",
    "ResourcesOut",
    "RetryOut",
    "RuntimeOut",
    "SystemStatus",
    "TrainingPreviewOut",
]

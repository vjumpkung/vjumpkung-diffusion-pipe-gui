"""Pydantic domain entities and value objects for datasets, jobs and runtime status."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, field_validator

from .base import FrozenStrictModel, StrictModel


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"

    @property
    def terminal(self) -> bool:
        return self in {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.INTERRUPTED,
        }


class LaunchOptions(StrictModel):
    """How the DeepSpeed command is launched. Stored with the job snapshot."""

    num_gpus: int = Field(default=1, ge=1, le=64)
    cache_only: bool = False
    regenerate_cache: bool = False
    trust_cache: bool = False
    resume_mode: Literal["none", "latest", "specific"] = "none"
    checkpoint_name: str | None = None
    master_port: int = Field(default=29500, ge=1024, le=65535)


class JobProgress(StrictModel):
    step: int | None = Field(default=None, ge=0)
    max_steps: int | None = Field(default=None, ge=1)
    epoch: int | None = Field(default=None, ge=0)
    total_epochs: int | None = Field(default=None, ge=1)
    loss: float | None = None

    @field_validator("loss")
    @classmethod
    def _loss_is_finite(cls, value: float | None) -> float | None:
        if value is not None and (value != value or value in {float("inf"), float("-inf")}):
            return None
        return value


class Job(StrictModel):
    """A queued training run with an immutable config snapshot and state transitions."""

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
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    returncode: int | None = None
    pid: int | None = None
    run_dir: str | None = None
    progress: JobProgress = Field(default_factory=JobProgress)
    cancel_requested: bool = False

    @property
    def is_terminal(self) -> bool:
        return self.status.terminal

    def can_transition_to(self, target: JobStatus) -> bool:
        if self.status == target:
            return False
        if self.status == JobStatus.QUEUED:
            return target in {
                JobStatus.RUNNING,
                JobStatus.CANCELLED,
                JobStatus.INTERRUPTED,
            }
        if self.status == JobStatus.RUNNING:
            return target in {
                JobStatus.COMPLETED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
                JobStatus.INTERRUPTED,
            }
        return False

    def transition(self, target: JobStatus, when: str) -> None:
        """Apply a legal state transition and maintain lifecycle timestamps."""
        if not self.can_transition_to(target):
            raise ValueError(f"Cannot move job from {self.status} to {target}")
        self.status = target
        if target == JobStatus.RUNNING:
            self.started_at = when
            self.error = None
            self.returncode = None
            self.cancel_requested = False
            self.finished_at = None
            self.pid = None
            self.run_dir = None
            self.progress = JobProgress(
                max_steps=self.progress.max_steps,
                total_epochs=self.progress.total_epochs,
            )
        elif target.terminal:
            self.finished_at = when
            self.pid = None

    def to_record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> Job:
        payload = dict(data)
        raw_status = payload.get("status", JobStatus.QUEUED.value)
        payload["status"] = (
            raw_status if isinstance(raw_status, JobStatus) else JobStatus(raw_status)
        )
        return cls.model_validate(payload)


class DatasetOptions(StrictModel):
    resolutions: list[int] = Field(default_factory=lambda: [512])
    enable_ar_bucket: bool = True
    min_ar: float = Field(default=0.5, gt=0)
    max_ar: float = Field(default=2.0, gt=0)
    num_ar_buckets: int = Field(default=7, ge=1, le=64)
    frame_buckets: list[int] = Field(default_factory=lambda: [1])
    skip_empty_caption: bool = True
    caption_prefix: str = ""
    cache_shuffle_num: int = Field(default=0, ge=0, le=100)
    cache_shuffle_delimiter: str = ", "
    # Top-level dataset TOML overrides (for example Cosmos ``size_buckets``).
    advanced_toml: str = ""


class MediaFile(StrictModel):
    media_name: str
    stem: str
    kind: Literal["image", "video"]
    size: int = Field(ge=0)
    caption: str | None = None
    has_caption: bool = False


class DatasetFolder(StrictModel):
    id: str
    name: str
    num_repeats: int = Field(ge=1, le=1000)
    path: str
    media: list[MediaFile] = Field(default_factory=list)

    @property
    def media_count(self) -> int:
        return len(self.media)

    @property
    def captioned_count(self) -> int:
        return sum(1 for item in self.media if item.has_caption)


class Dataset(StrictModel):
    id: str
    name: str
    description: str
    options: DatasetOptions
    folders: list[DatasetFolder]
    created_at: str
    updated_at: str

    @property
    def media_count(self) -> int:
        return sum(folder.media_count for folder in self.folders)

    @property
    def captioned_count(self) -> int:
        return sum(folder.captioned_count for folder in self.folders)

    @property
    def image_count(self) -> int:
        return sum(1 for folder in self.folders for item in folder.media if item.kind == "image")

    @property
    def video_count(self) -> int:
        return sum(1 for folder in self.folders for item in folder.media if item.kind == "video")


class RuntimeInfo(FrozenStrictModel):
    mode: Literal["deepspeed", "demo"]
    ready: bool
    problem: str | None
    hint: str | None
    dp_dir: str
    train_script: str
    python_executable: str
    launcher: str
    working_dir: str
    upstream_commit: str | None
    platform: str
    description: str


class GpuSample(FrozenStrictModel):
    index: int = Field(ge=0)
    name: str
    utilization_percent: float = Field(ge=0, le=100)
    memory_used_bytes: int = Field(ge=0)
    memory_total_bytes: int = Field(ge=0)
    temperature_c: int | None = None


class SystemSnapshot(FrozenStrictModel):
    captured_at: str
    cpu_percent: float = Field(ge=0, le=100)
    cpu_logical_cores: int = Field(ge=1)
    cpu_physical_cores: int | None = None
    ram_total_bytes: int = Field(ge=0)
    ram_used_bytes: int = Field(ge=0)
    gpus: list[GpuSample] = Field(default_factory=list)
    gpu_error: str | None = None


class DownloadProgress(FrozenStrictModel):
    """Progress reported by a model downloader while streaming files."""

    downloaded_bytes: int = Field(default=0, ge=0)
    total_bytes: int | None = Field(default=None, ge=0)
    files_downloaded: int = Field(default=0, ge=0)
    files_total: int | None = Field(default=None, ge=0)
    current_file: str | None = None

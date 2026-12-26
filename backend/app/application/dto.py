"""Strict Pydantic data transfer objects used between application and presentation layers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field

from ..domain.base import FrozenStrictModel, StrictModel
from ..domain.entities import Dataset, LaunchOptions, RuntimeInfo, SystemSnapshot
from ..domain.ports import BinaryStream

Number = int | float


class ValidationIssue(FrozenStrictModel):
    field: str
    message: str
    severity: Literal["error", "warning", "info"] = "error"


class ReadinessCheck(FrozenStrictModel):
    id: str
    label: str
    ok: bool
    detail: str | None = None


class TrainingValues(StrictModel):
    """Nullable form values so preview can explain incomplete input instead of returning 422."""

    epochs: int | None = None
    max_steps: int | None = None
    micro_batch_size_per_gpu: int | None = None
    pipeline_stages: int | None = None
    gradient_accumulation_steps: int | None = None
    gradient_clipping: Number | None = None
    warmup_steps: int | None = None
    lr_scheduler: str | None = None
    blocks_to_swap: int | None = None
    activation_checkpointing: bool | str | None = None
    save_every_n_epochs: int | None = None
    checkpoint_every_n_minutes: int | None = None
    save_dtype: str | None = None
    caching_batch_size: int | None = None
    steps_per_print: int | None = None
    compile: bool | None = None
    video_clip_mode: str | None = None


class AdapterValues(StrictModel):
    rank: int | None = None
    dtype: str | None = None
    dropout: Number | None = None


class OptimizerValues(StrictModel):
    type: str | None = None
    lr: Number | None = None
    betas: str | list[Number] | None = None
    weight_decay: Number | None = None
    eps: Number | None = None
    gradient_release: bool | None = None


class LaunchValues(StrictModel):
    num_gpus: int | None = None
    cache_only: bool | None = None
    regenerate_cache: bool | None = None
    trust_cache: bool | None = None
    resume_mode: str | None = None
    checkpoint_name: str | None = None
    master_port: int | None = None


class TrainingRequest(StrictModel):
    name: str = ""
    preset_id: str = ""
    adapter_mode: Literal["lora", "full"] = "lora"
    output_folder: str = ""
    dataset_id: str = ""
    model: dict[str, str] = Field(default_factory=dict)
    training: TrainingValues = Field(default_factory=TrainingValues)
    adapter: AdapterValues = Field(default_factory=AdapterValues)
    optimizer: OptimizerValues = Field(default_factory=OptimizerValues)
    launch: LaunchValues = Field(default_factory=LaunchValues)
    overrides_toml: str = ""


class TrainingPreview(FrozenStrictModel):
    valid: bool
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    checks: list[ReadinessCheck]
    runtime: RuntimeInfo
    preset_id: str
    preset_name: str
    model_type: str
    output_dir: str | None
    dataset_name: str
    dataset_media_count: int
    dataset_toml: str | None
    config_toml: str | None
    argv: list[str]
    command: str | None
    launch: LaunchOptions


class PreparedTraining(StrictModel):
    """Full result of preview/build, including internal config only when valid."""

    request: TrainingRequest
    preset_id: str
    preset_name: str
    model_type: str
    output_dir: str | None
    dataset_name: str
    dataset_media_count: int
    dataset_toml: str | None
    config_dict: dict[str, Any] | None
    config_toml: str | None
    launch: LaunchOptions
    argv: list[str]
    command: str | None
    runtime: RuntimeInfo
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    checks: list[ReadinessCheck]

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_preview(self) -> TrainingPreview:
        return TrainingPreview(
            valid=self.valid,
            errors=list(self.errors),
            warnings=list(self.warnings),
            checks=list(self.checks),
            runtime=self.runtime,
            preset_id=self.preset_id,
            preset_name=self.preset_name,
            model_type=self.model_type,
            output_dir=self.output_dir,
            dataset_name=self.dataset_name,
            dataset_media_count=self.dataset_media_count,
            dataset_toml=self.dataset_toml,
            config_toml=self.config_toml,
            argv=list(self.argv),
            command=self.command,
            launch=self.launch.model_copy(deep=True),
        )


class LogChunk(FrozenStrictModel):
    content: str
    next_offset: int
    total_size: int
    reset: bool = False


class OutputFile(FrozenStrictModel):
    path: str
    name: str
    size: int
    modified_at: str
    kind: Literal["config", "checkpoint", "adapter", "other"]
    download_url: str


class OutputListing(FrozenStrictModel):
    job_id: str
    run_dir: str | None
    output_dir: str
    files: list[OutputFile]
    total_size: int
    count: int
    available: bool


class UploadItem(StrictModel):
    """A filename and a blocking binary stream supplied by the HTTP layer."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        protected_namespaces=(),
        arbitrary_types_allowed=True,
    )

    filename: str
    stream: BinaryStream


class DatasetOptionsInput(StrictModel):
    """Input shape for numeric JSON where an integer literal may stand for a float."""

    resolutions: list[int]
    enable_ar_bucket: bool
    min_ar: Number
    max_ar: Number
    num_ar_buckets: int
    frame_buckets: list[int]
    skip_empty_caption: bool
    caption_prefix: str = ""
    cache_shuffle_num: int = 0
    cache_shuffle_delimiter: str = ", "
    advanced_toml: str = ""


class DatasetCreateInput(StrictModel):
    name: str
    description: str = ""
    options: DatasetOptionsInput | None = None


class DatasetUpdateInput(StrictModel):
    name: str
    description: str = ""
    options: DatasetOptionsInput


class FolderInput(StrictModel):
    name: str
    num_repeats: int = 1


class CaptionInput(StrictModel):
    caption: str


class DatasetSummary(FrozenStrictModel):
    id: str
    name: str
    description: str
    resolutions: list[int]
    folders: int
    media: int
    captioned: int
    images: int
    videos: int
    created_at: str
    updated_at: str

    @classmethod
    def from_entity(cls, dataset: Dataset) -> DatasetSummary:
        return cls(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            resolutions=list(dataset.options.resolutions),
            folders=len(dataset.folders),
            media=dataset.media_count,
            captioned=dataset.captioned_count,
            images=dataset.image_count,
            videos=dataset.video_count,
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
        )


class SystemPaths(FrozenStrictModel):
    workspace: str
    data: str
    jobs: str
    datasets: str
    training_runs: str


class SystemLimits(FrozenStrictModel):
    max_upload_bytes: int


class UpstreamInfo(FrozenStrictModel):
    repo_url: str
    reference_commit: str
    installed_commit: str | None


class SystemStatus(FrozenStrictModel):
    version: str
    runtime: RuntimeInfo
    paths: SystemPaths
    limits: SystemLimits
    upstream: UpstreamInfo
    auth_required: bool
    authenticated: bool
    hf_token_configured: bool
    hf_token_source: Literal["settings", "environment", "none"]


class HFTokenStatus(FrozenStrictModel):
    configured: bool
    source: Literal["settings", "environment", "none"]


class DownloadTaskView(FrozenStrictModel):
    id: str
    preset_id: str
    preset_name: str
    status: Literal["queued", "running", "completed", "failed"]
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


class PresetDownloadStatus(FrozenStrictModel):
    preset_id: str
    downloaded: bool
    files_total: int
    files_existing: int
    destination: str


class DownloadsOverview(FrozenStrictModel):
    tasks: list[DownloadTaskView]
    presets: list[PresetDownloadStatus]


class SystemResources(FrozenStrictModel):
    resources: SystemSnapshot

"""Pure application service that validates form input and renders diffusion-pipe TOML."""

from __future__ import annotations

import re
import shlex
from copy import deepcopy
from pathlib import Path, PureWindowsPath
from typing import Any, Literal, cast

from ...config import Settings
from ...domain.entities import (
    Dataset,
    LaunchOptions,
    RuntimeInfo,
)
from ...domain.errors import PathEscapeError
from ...domain.errors import ValidationError as DomainValidationError
from ...domain.ports import TomlCodec
from ...domain.presets import (
    OptimizerDefaults,
    Preset,
    TrainingDefaults,
    get_preset,
    has_preset,
)
from ...domain.services.path_guard import (
    is_within,
    resolve_in_workspace,
    validate_checkpoint_name,
    validate_display_name,
    validate_relative_folder,
)
from ..dto import (
    PreparedTraining,
    ReadinessCheck,
    TrainingRequest,
    ValidationIssue,
)
from .dataset_renderer import DatasetTomlRenderer
from .model_assets import managed_model_paths

_PLACEHOLDER = re.compile(r"^\$\{([A-Za-z0-9_]+)(\?)?\}$")
_OMIT = object()
_ALLOWED_LR_SCHEDULERS = {"constant", "linear", "cosine"}
_ALLOWED_DTYPES = {"bfloat16", "float16", "float32", "float8"}
_ALLOWED_VIDEO_CLIP_MODES = {"single_beginning", "single_middle"}
_ALLOWED_OPTIMIZERS = {
    "adamw_optimi",
    "adamw8bitkahan",
    "automagic",
    "prodigy",
    "adamw8bit",
    "adamw",
}
_RESUME_MODES = {"none", "latest", "specific"}
_FORBIDDEN_OVERRIDE_KEYS = {"output_dir", "dataset", "monitoring", "adapter"}
_SECRET_MARKERS = ("api_key", "token", "secret", "password")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(cast(dict[str, Any], merged[key]), value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_template(template: Any, values: dict[str, Any]) -> Any:
    """Resolve ``${key}`` / ``${key?}`` placeholders without mutating the preset."""
    if isinstance(template, str):
        match = _PLACEHOLDER.fullmatch(template)
        if match:
            key, optional = match.group(1), bool(match.group(2))
            if key not in values:
                return _OMIT if optional else ""
            value = values[key]
            if value is None or value == "":
                return _OMIT if optional else ""
            return value
        return template
    if isinstance(template, list):
        items: list[Any] = []
        for item in template:
            resolved = _resolve_template(item, values)
            if resolved is not _OMIT:
                items.append(resolved)
        return items
    if isinstance(template, dict):
        result: dict[str, Any] = {}
        for key, item in template.items():
            resolved = _resolve_template(item, values)
            if resolved is not _OMIT:
                result[str(key)] = resolved
        return result
    return template


def _find_forbidden_override(value: Any, path: str = "") -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return "Advanced overrides keys must be strings."
            full = f"{path}.{key}" if path else key
            if any(marker in key.lower() for marker in _SECRET_MARKERS):
                return f"'{full}' looks like a secret. Secrets are not accepted in TOML overrides."
            if not path and key in _FORBIDDEN_OVERRIDE_KEYS:
                return f"'{key}' is managed by the training form and cannot be overridden."
            if path == "model" and key == "type":
                return "model.type is chosen by the preset and cannot be overridden."
            found = _find_forbidden_override(item, full)
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _find_forbidden_override(item, f"{path}[{index}]")
            if found:
                return found
    return None


def _is_windows_absolute(value: str) -> bool:
    return PureWindowsPath(value).is_absolute()


class TrainingConfigBuilder:
    """Builds and validates complete training snapshots for preview and queueing."""

    def __init__(
        self,
        settings: Settings,
        codec: TomlCodec,
        dataset_renderer: DatasetTomlRenderer,
    ) -> None:
        self._settings: Settings = settings
        self._codec: TomlCodec = codec
        self._dataset_renderer: DatasetTomlRenderer = dataset_renderer

    def build_argv(
        self, runtime: RuntimeInfo, config_path: str, launch: LaunchOptions
    ) -> list[str]:
        flags: list[str] = []
        if launch.cache_only:
            flags.append("--cache_only")
        if launch.regenerate_cache:
            flags.append("--regenerate_cache")
        if launch.trust_cache:
            flags.append("--trust_cache")
        if launch.resume_mode == "latest":
            flags.append("--resume_from_checkpoint")
        elif launch.resume_mode == "specific" and launch.checkpoint_name:
            flags.append(f"--resume_from_checkpoint={launch.checkpoint_name}")
        tail = [*flags, "--master_port", str(launch.master_port)]
        if runtime.mode == "demo":
            upstream_train = str(Path(runtime.dp_dir) / "train.py")
            return [
                runtime.launcher,
                "-u",
                runtime.train_script,
                "--num_gpus",
                str(launch.num_gpus),
                upstream_train,
                "--deepspeed",
                "--config",
                config_path,
                *tail,
            ]
        return [
            runtime.launcher,
            "--num_gpus",
            str(launch.num_gpus),
            runtime.train_script,
            "--deepspeed",
            "--config",
            config_path,
            *tail,
        ]

    def prepare(
        self,
        request: TrainingRequest,
        job_dir: Path,
        runtime: RuntimeInfo,
        dataset: Dataset | None,
    ) -> PreparedTraining:
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []

        if not has_preset(request.preset_id):
            errors.append(
                ValidationIssue(field="preset_id", message=f"Unknown preset '{request.preset_id}'.")
            )
            return PreparedTraining(
                request=request,
                preset_id=request.preset_id,
                preset_name="Unknown",
                model_type="",
                output_dir=None,
                dataset_name="",
                dataset_media_count=0,
                dataset_toml=None,
                config_dict=None,
                config_toml=None,
                launch=LaunchOptions(),
                argv=[],
                command=None,
                runtime=runtime,
                errors=errors,
                warnings=warnings,
                checks=[
                    ReadinessCheck(
                        id="preset",
                        label="Model preset",
                        ok=False,
                        detail="Choose a supported model family.",
                    )
                ],
            )

        preset: Preset = get_preset(request.preset_id)
        name_ok = True
        try:
            validate_display_name(request.name, field="name")
        except DomainValidationError as error:
            name_ok = False
            errors.append(ValidationIssue(field="name", message=error.message))

        dataset_ok = False
        dataset_name = dataset.name if dataset else ""
        dataset_media_count = dataset.media_count if dataset else 0
        dataset_toml: str | None = None
        if not request.dataset_id:
            errors.append(
                ValidationIssue(
                    field="dataset_id", message="Choose a dataset config before queueing."
                )
            )
        elif dataset is None:
            errors.append(
                ValidationIssue(
                    field="dataset_id",
                    message="The selected dataset no longer exists. Refresh the dataset list.",
                )
            )
        elif dataset.media_count == 0:
            errors.append(
                ValidationIssue(
                    field="dataset_id",
                    message="This dataset has no media. Upload images or videos before training.",
                )
            )
        else:
            dataset_ok = True
            dataset_toml = self._dataset_renderer.render(dataset)
            missing = sum(
                1
                for folder in dataset.folders
                for media in folder.media
                if not media.has_caption or media.caption == ""
            )
            if missing:
                warnings.append(
                    ValidationIssue(
                        field="dataset_id",
                        severity="warning",
                        message=(
                            f"{missing} of {dataset.media_count} media files have no caption text."
                            + (
                                " They will be skipped because skip_empty_caption is enabled."
                                if dataset.options.skip_empty_caption
                                else " They will train with an empty caption."
                            )
                        ),
                    )
                )

        output_dir_abs, output_ok = self._validate_output_folder(request, errors)
        model_values, model_ok = self._validate_model(preset, request, runtime, errors)
        if runtime.mode == "deepspeed":
            managed = managed_model_paths(preset, self._settings.workspace_root)
            missing_managed = [
                path
                for field_key, path in managed.items()
                if isinstance(model_values.get(field_key), str)
                and Path(cast(str, model_values[field_key])) == path
                and not path.exists()
            ]
            if missing_managed:
                warnings.append(
                    ValidationIssue(
                        field="model",
                        severity="warning",
                        message=(
                            f"{len(missing_managed)} model asset(s) are not downloaded yet; "
                            "they will be downloaded from Hugging Face automatically before "
                            "the first real run starts."
                        ),
                    )
                )

        training_values = self._merge_training(preset, request)
        launch_options, launch_ok = self._validate_launch(request, errors)
        training_ok = self._validate_training(
            preset,
            training_values,
            launch_options,
            request.adapter_mode,
            errors,
        )
        adapter_config, adapter_ok = self._validate_adapter(preset, request, errors)
        optimizer_config, optimizer_ok, gradient_release = self._validate_optimizer(
            preset, request, errors
        )

        if request.adapter_mode == "full" and not preset.supports_full_finetune:
            errors.append(
                ValidationIssue(
                    field="adapter_mode",
                    message=f"{preset.name} supports LoRA training only in diffusion-pipe.",
                )
            )
            adapter_ok = False
        if gradient_release and launch_options.num_gpus != training_values.pipeline_stages:
            errors.append(
                ValidationIssue(
                    field="optimizer.gradient_release",
                    message=(
                        "Gradient release requires data-parallel size 1: set pipeline_stages "
                        "equal to the number of GPUs."
                    ),
                )
            )
            optimizer_ok = False

        if output_ok and output_dir_abs is not None:
            if launch_options.resume_mode == "latest":
                if not self._has_run_folder(output_dir_abs):
                    errors.append(
                        ValidationIssue(
                            field="launch.resume_mode",
                            message=(
                                "No existing run folder was found in this output folder. "
                                "Choose a fresh run or a folder containing a checkpoint."
                            ),
                        )
                    )
                    launch_ok = False
            elif launch_options.resume_mode == "specific":
                if not launch_options.checkpoint_name:
                    errors.append(
                        ValidationIssue(
                            field="launch.checkpoint_name",
                            message="Enter the checkpoint folder name to resume from.",
                        )
                    )
                    launch_ok = False
                elif not (output_dir_abs / launch_options.checkpoint_name).is_dir():
                    errors.append(
                        ValidationIssue(
                            field="launch.checkpoint_name",
                            message=(
                                f"Checkpoint folder '{launch_options.checkpoint_name}' "
                                "was not found in this output folder."
                            ),
                        )
                    )
                    launch_ok = False

        overrides: dict[str, Any] | None = None
        if request.overrides_toml.strip():
            overrides = self._parse_overrides(request.overrides_toml, errors, warnings)

        if not runtime.ready:
            detail = runtime.problem or "The training runtime is not ready."
            if runtime.hint:
                detail = f"{detail} {runtime.hint}"
            errors.append(ValidationIssue(field="runtime", message=detail))

        checks = [
            ReadinessCheck(
                id="job_name",
                label="Job name",
                ok=name_ok,
                detail=None if name_ok else "Give this run a name.",
            ),
            ReadinessCheck(
                id="dataset",
                label="Dataset has media",
                ok=dataset_ok,
                detail=None
                if dataset_ok
                else "Select a dataset that contains at least one image or video.",
            ),
            ReadinessCheck(
                id="model",
                label="Model files",
                ok=model_ok,
                detail=None if model_ok else "Complete the required model paths and values.",
            ),
            ReadinessCheck(
                id="output",
                label="Output folder",
                ok=output_ok,
                detail=None if output_ok else "Choose a safe folder inside the workspace.",
            ),
            ReadinessCheck(
                id="training",
                label="Training settings",
                ok=training_ok and adapter_ok and optimizer_ok and launch_ok,
                detail=(
                    None
                    if training_ok and adapter_ok and optimizer_ok and launch_ok
                    else "Fix the highlighted training values."
                ),
            ),
            ReadinessCheck(
                id="runtime",
                label="Runtime ready",
                ok=runtime.ready,
                detail=(
                    "Demo runtime — runs are simulated."
                    if runtime.mode == "demo"
                    else None
                    if runtime.ready
                    else runtime.problem
                ),
            ),
            ReadinessCheck(
                id="config",
                label="All values are valid",
                ok=not any(issue.field != "runtime" for issue in errors),
                detail=None,
            ),
        ]

        config_ok = not any(issue.field != "runtime" for issue in errors)
        config_dict: dict[str, Any] | None = None
        config_toml: str | None = None
        argv: list[str] = []
        command: str | None = None
        if config_ok and output_dir_abs is not None and overrides is not None:
            model_config = self._resolve_model_config(preset, model_values)
            config_dict = self._assemble_config(
                preset,
                output_dir_abs,
                job_dir,
                training_values,
                model_config,
                adapter_config,
                optimizer_config,
                request.adapter_mode,
            )
            config_dict = _deep_merge(config_dict, overrides)
            config_toml = self._codec.dumps(config_dict)
            argv = self.build_argv(runtime, str(job_dir / "train.toml"), launch_options)
            command = shlex.join(argv)
        elif config_ok and output_dir_abs is not None and overrides is None:
            model_config = self._resolve_model_config(preset, model_values)
            config_dict = self._assemble_config(
                preset,
                output_dir_abs,
                job_dir,
                training_values,
                model_config,
                adapter_config,
                optimizer_config,
                request.adapter_mode,
            )
            config_toml = self._codec.dumps(config_dict)
            argv = self.build_argv(runtime, str(job_dir / "train.toml"), launch_options)
            command = shlex.join(argv)

        return PreparedTraining(
            request=request,
            preset_id=preset.id,
            preset_name=preset.name,
            model_type=preset.model_type,
            output_dir=str(output_dir_abs) if output_dir_abs is not None else None,
            dataset_name=dataset_name,
            dataset_media_count=dataset_media_count,
            dataset_toml=dataset_toml,
            config_dict=config_dict,
            config_toml=config_toml,
            launch=launch_options,
            argv=argv,
            command=command,
            runtime=runtime,
            errors=errors,
            warnings=warnings,
            checks=checks,
        )

    def _validate_output_folder(
        self, request: TrainingRequest, errors: list[ValidationIssue]
    ) -> tuple[Path | None, bool]:
        try:
            normalised = validate_relative_folder(request.output_folder, field="output_folder")
            candidate = resolve_in_workspace(
                self._settings.workspace_root, normalised, field="output_folder"
            )
        except (DomainValidationError, PathEscapeError) as error:
            errors.append(ValidationIssue(field="output_folder", message=error.message))
            return None, False
        protected_dirs = [self._settings.workspace_root / "datasets", self._settings.data_root]
        for protected in protected_dirs:
            if is_within(candidate, protected) or is_within(protected, candidate):
                errors.append(
                    ValidationIssue(
                        field="output_folder",
                        message=(
                            "Output folder overlaps managed app data. "
                            "Use a separate folder such as training_runs/my-run."
                        ),
                    )
                )
                return None, False
        return candidate, True

    def _validate_model(
        self,
        preset: Preset,
        request: TrainingRequest,
        runtime: RuntimeInfo,
        errors: list[ValidationIssue],
    ) -> tuple[dict[str, Any], bool]:
        typed: dict[str, Any] = {}
        ok = True
        managed = (
            managed_model_paths(preset, self._settings.workspace_root)
            if runtime.mode == "deepspeed"
            else {}
        )
        for spec in preset.fields:
            raw = request.model.get(spec.key, "").strip()
            if not raw and spec.default is not None:
                raw = spec.default
            field_name = f"model.{spec.key}"
            if spec.kind == "path":
                if not raw:
                    if spec.required:
                        managed_path = managed.get(spec.key)
                        if managed_path is not None:
                            typed[spec.key] = str(managed_path)
                        else:
                            errors.append(
                                ValidationIssue(
                                    field=field_name, message=f"{spec.label} is required."
                                )
                            )
                            ok = False
                    continue
                value = self._normalise_model_path(raw, runtime.dp_dir)
                if runtime.mode == "deepspeed" and not Path(value).exists():
                    managed_path = managed.get(spec.key)
                    if managed_path is not None:
                        typed[spec.key] = str(managed_path)
                        continue
                    errors.append(
                        ValidationIssue(
                            field=field_name,
                            message=f"Path does not exist: {value}",
                        )
                    )
                    ok = False
                    continue
                typed[spec.key] = value
            elif spec.kind == "select":
                if not raw or raw not in spec.options:
                    errors.append(
                        ValidationIssue(
                            field=field_name,
                            message=f"Choose one of: {', '.join(spec.options)}.",
                        )
                    )
                    ok = False
                    continue
                if spec.options == ["true", "false"]:
                    typed[spec.key] = raw == "true"
                else:
                    typed[spec.key] = raw
            elif spec.kind == "number":
                if not raw and not spec.required:
                    continue
                try:
                    numeric = float(raw)
                except ValueError:
                    errors.append(
                        ValidationIssue(field=field_name, message=f"{spec.label} must be a number.")
                    )
                    ok = False
                    continue
                invalid = numeric != numeric or numeric in {float("inf"), float("-inf")}
                if spec.minimum is None:
                    invalid = invalid or numeric <= 0
                else:
                    invalid = invalid or numeric < spec.minimum
                if invalid:
                    label = (
                        f"{spec.label} must be greater than zero."
                        if spec.minimum is None
                        else f"{spec.label} must be at least {spec.minimum:g}."
                    )
                    errors.append(ValidationIssue(field=field_name, message=label))
                    ok = False
                    continue
                typed[spec.key] = numeric
        return typed, ok

    def _normalise_model_path(self, value: str, dp_dir: str) -> str:
        if value.startswith("/") or _is_windows_absolute(value):
            return value
        return str(Path(dp_dir) / value)

    def _resolve_model_config(self, preset: Preset, typed: dict[str, Any]) -> dict[str, Any]:
        resolved = _resolve_template(deepcopy(preset.model_template), typed)
        if not isinstance(resolved, dict):
            raise TypeError("Preset model template must be a mapping")
        model = cast(dict[str, Any], resolved)
        if model.get("merge_adapters") == []:
            model.pop("merge_adapters", None)
        return model

    def _merge_training(self, preset: Preset, request: TrainingRequest) -> TrainingDefaults:
        values = request.training
        defaults = preset.training_defaults
        explicitly_set = values.model_fields_set

        def number_or_default(value: int | float | None, default: int | float) -> float:
            return float(value) if value is not None else float(default)

        checkpointing_raw = (
            values.activation_checkpointing
            if values.activation_checkpointing is not None
            else defaults.activation_checkpointing
        )
        if isinstance(checkpointing_raw, bool):
            checkpointing = "true" if checkpointing_raw else "false"
        else:
            checkpointing = str(checkpointing_raw).strip().lower()

        return TrainingDefaults(
            epochs=values.epochs if values.epochs is not None else defaults.epochs,
            max_steps=values.max_steps if "max_steps" in explicitly_set else defaults.max_steps,
            micro_batch_size_per_gpu=(
                values.micro_batch_size_per_gpu
                if values.micro_batch_size_per_gpu is not None
                else defaults.micro_batch_size_per_gpu
            ),
            pipeline_stages=(
                values.pipeline_stages
                if values.pipeline_stages is not None
                else defaults.pipeline_stages
            ),
            gradient_accumulation_steps=(
                values.gradient_accumulation_steps
                if values.gradient_accumulation_steps is not None
                else defaults.gradient_accumulation_steps
            ),
            gradient_clipping=number_or_default(
                values.gradient_clipping, defaults.gradient_clipping
            ),
            warmup_steps=(
                values.warmup_steps if values.warmup_steps is not None else defaults.warmup_steps
            ),
            lr_scheduler=(
                values.lr_scheduler.strip().lower()
                if values.lr_scheduler is not None
                else defaults.lr_scheduler
            ),
            blocks_to_swap=(
                values.blocks_to_swap
                if "blocks_to_swap" in explicitly_set
                else defaults.blocks_to_swap
            ),
            activation_checkpointing=checkpointing,
            save_every_n_epochs=(
                values.save_every_n_epochs
                if values.save_every_n_epochs is not None
                else defaults.save_every_n_epochs
            ),
            checkpoint_every_n_minutes=(
                values.checkpoint_every_n_minutes
                if values.checkpoint_every_n_minutes is not None
                else defaults.checkpoint_every_n_minutes
            ),
            save_dtype=values.save_dtype or defaults.save_dtype,
            caching_batch_size=(
                values.caching_batch_size
                if values.caching_batch_size is not None
                else defaults.caching_batch_size
            ),
            steps_per_print=(
                values.steps_per_print
                if values.steps_per_print is not None
                else defaults.steps_per_print
            ),
            compile=values.compile if values.compile is not None else defaults.compile,
            video_clip_mode=values.video_clip_mode or defaults.video_clip_mode,
        )

    def _validate_launch(
        self, request: TrainingRequest, errors: list[ValidationIssue]
    ) -> tuple[LaunchOptions, bool]:
        values = request.launch
        ok = True
        num_gpus = values.num_gpus if values.num_gpus is not None else 1
        if num_gpus < 1 or num_gpus > 64:
            errors.append(
                ValidationIssue(
                    field="launch.num_gpus", message="Number of GPUs must be between 1 and 64."
                )
            )
            num_gpus = 1
            ok = False
        resume_mode_raw = (values.resume_mode or "none").strip().lower()
        resume_mode_ok = resume_mode_raw in _RESUME_MODES
        if not resume_mode_ok:
            errors.append(
                ValidationIssue(
                    field="launch.resume_mode",
                    message="Resume mode must be none, latest or specific.",
                )
            )
            ok = False
            resume_mode_raw = "none"
        resume_mode = cast(Literal["none", "latest", "specific"], resume_mode_raw)
        checkpoint_name: str | None = None
        if resume_mode == "specific":
            try:
                checkpoint_name = validate_checkpoint_name(values.checkpoint_name or "")
            except DomainValidationError as error:
                errors.append(
                    ValidationIssue(field="launch.checkpoint_name", message=error.message)
                )
                ok = False
        master_port = values.master_port if values.master_port is not None else 29500
        if master_port < 1024 or master_port > 65535:
            errors.append(
                ValidationIssue(
                    field="launch.master_port",
                    message="Master port must be between 1024 and 65535.",
                )
            )
            master_port = 29500
            ok = False
        launch = LaunchOptions(
            num_gpus=num_gpus,
            cache_only=bool(values.cache_only) if values.cache_only is not None else False,
            regenerate_cache=(
                bool(values.regenerate_cache) if values.regenerate_cache is not None else False
            ),
            trust_cache=bool(values.trust_cache) if values.trust_cache is not None else False,
            resume_mode=resume_mode,
            checkpoint_name=checkpoint_name,
            master_port=master_port,
        )
        return launch, ok

    def _validate_training(
        self,
        preset: Preset,
        training: TrainingDefaults,
        launch: LaunchOptions,
        adapter_mode: str,
        errors: list[ValidationIssue],
    ) -> bool:
        ok = True

        def error(field: str, message: str) -> None:
            nonlocal ok
            ok = False
            errors.append(ValidationIssue(field=f"training.{field}", message=message))

        if training.epochs < 1 or training.epochs > 1_000_000:
            error("epochs", "Epochs must be between 1 and 1,000,000.")
        if training.max_steps is not None and training.max_steps < 1:
            error("max_steps", "Max steps must be empty or at least 1.")
        for field_name, value, label in (
            ("micro_batch_size_per_gpu", training.micro_batch_size_per_gpu, "Micro batch size"),
            ("pipeline_stages", training.pipeline_stages, "Pipeline stages"),
            (
                "gradient_accumulation_steps",
                training.gradient_accumulation_steps,
                "Gradient accumulation",
            ),
            ("caching_batch_size", training.caching_batch_size, "Caching batch size"),
            ("steps_per_print", training.steps_per_print, "Steps per print"),
            (
                "checkpoint_every_n_minutes",
                training.checkpoint_every_n_minutes,
                "Checkpoint interval",
            ),
        ):
            if value < 1:
                error(field_name, f"{label} must be at least 1.")
        if training.save_every_n_epochs < 1:
            error("save_every_n_epochs", "Save every N epochs must be at least 1.")
        if training.warmup_steps < 0:
            error("warmup_steps", "Warmup steps cannot be negative.")
        if training.gradient_clipping < 0:
            error("gradient_clipping", "Gradient clipping cannot be negative.")
        if training.lr_scheduler not in _ALLOWED_LR_SCHEDULERS:
            error("lr_scheduler", "LR scheduler must be constant, linear or cosine.")
        if training.save_dtype not in _ALLOWED_DTYPES - {"float8"}:
            error("save_dtype", "Save dtype must be bfloat16, float16 or float32.")
        if training.activation_checkpointing not in {"true", "false", "unsloth"}:
            error(
                "activation_checkpointing",
                "Activation checkpointing must be true, false or unsloth.",
            )
        if training.blocks_to_swap is not None and training.blocks_to_swap < 0:
            error("blocks_to_swap", "Blocks to swap cannot be negative.")
        if (
            training.blocks_to_swap is not None
            and training.blocks_to_swap > 0
            and (adapter_mode != "lora" or training.pipeline_stages != 1)
        ):
            error(
                "blocks_to_swap", "Block swapping requires LoRA training with pipeline_stages = 1."
            )
        if training.pipeline_stages >= 1 and (
            launch.num_gpus % training.pipeline_stages != 0
            or training.pipeline_stages > launch.num_gpus
        ):
            error(
                "pipeline_stages",
                "Number of GPUs must be divisible by pipeline_stages "
                "(and at least pipeline_stages).",
            )
        if (
            preset.media_kind == "video"
            and training.video_clip_mode not in _ALLOWED_VIDEO_CLIP_MODES
        ):
            error("video_clip_mode", "Video clip mode must be single_beginning or single_middle.")
        return ok

    def _validate_adapter(
        self, preset: Preset, request: TrainingRequest, errors: list[ValidationIssue]
    ) -> tuple[dict[str, Any] | None, bool]:
        if request.adapter_mode != "lora":
            if request.adapter_mode == "full" and preset.supports_full_finetune:
                return None, True
            return None, request.adapter_mode == "full" and preset.supports_full_finetune
        ok = True
        rank = (
            request.adapter.rank
            if request.adapter.rank is not None
            else preset.adapter_defaults.rank
        )
        if rank < 1 or rank > 2048:
            errors.append(
                ValidationIssue(
                    field="adapter.rank", message="LoRA rank must be between 1 and 2048."
                )
            )
            ok = False
        dtype = request.adapter.dtype or preset.adapter_defaults.dtype
        if dtype not in _ALLOWED_DTYPES - {"float8"}:
            errors.append(
                ValidationIssue(
                    field="adapter.dtype",
                    message="LoRA dtype must be bfloat16, float16 or float32.",
                )
            )
            ok = False
        dropout = (
            float(request.adapter.dropout)
            if request.adapter.dropout is not None
            else preset.adapter_defaults.dropout
        )
        if dropout < 0 or dropout >= 1:
            errors.append(
                ValidationIssue(
                    field="adapter.dropout", message="LoRA dropout must be between 0 and 1."
                )
            )
            ok = False
        return {"type": "lora", "rank": rank, "dtype": dtype, "dropout": dropout}, ok

    def _validate_optimizer(
        self, preset: Preset, request: TrainingRequest, errors: list[ValidationIssue]
    ) -> tuple[dict[str, Any], bool, bool]:
        defaults: OptimizerDefaults = preset.optimizer_defaults
        requested = request.optimizer
        ok = True
        opt_type = (requested.type or defaults.type).strip()
        if opt_type.lower() not in _ALLOWED_OPTIMIZERS:
            errors.append(
                ValidationIssue(
                    field="optimizer.type",
                    message=(
                        f"Unsupported optimizer '{opt_type}'. Use advanced TOML overrides "
                        "for other pytorch-optimizer classes."
                    ),
                )
            )
            ok = False
            opt_type = defaults.type
        opt_lower = opt_type.lower()

        raw_lr = requested.lr if requested.lr is not None else defaults.lr
        lr: float | None = float(raw_lr) if raw_lr is not None else None
        raw_betas = requested.betas if requested.betas is not None else defaults.betas
        betas: list[float] | None = None
        beta_error: str | None = None
        if raw_betas is None:
            betas = None
        elif isinstance(raw_betas, str):
            pieces = [piece.strip() for piece in raw_betas.split(",") if piece.strip()]
            try:
                parsed = [float(piece) for piece in pieces]
                if len(parsed) != 2:
                    raise ValueError
                betas = parsed
            except ValueError:
                beta_error = "Betas must be two comma-separated numbers, for example 0.9, 0.99."
        else:
            try:
                betas = [float(item) for item in raw_betas]
                if len(betas) != 2:
                    raise ValueError
            except ValueError:
                beta_error = "Betas must contain exactly two numbers."

        raw_wd = (
            requested.weight_decay if requested.weight_decay is not None else defaults.weight_decay
        )
        weight_decay = float(raw_wd)
        raw_eps = requested.eps if requested.eps is not None else defaults.eps
        eps: float | None = float(raw_eps) if raw_eps is not None else None
        gradient_release = (
            requested.gradient_release
            if requested.gradient_release is not None
            else defaults.gradient_release
        )

        if opt_lower != "automagic":
            if lr is None or lr <= 0 or lr != lr:
                errors.append(
                    ValidationIssue(
                        field="optimizer.lr", message="Learning rate must be greater than zero."
                    )
                )
                ok = False
            if beta_error:
                errors.append(ValidationIssue(field="optimizer.betas", message=beta_error))
                ok = False
            elif betas is not None and not all(0 <= item < 1 for item in betas):
                errors.append(
                    ValidationIssue(
                        field="optimizer.betas", message="Betas must each be between 0 and 1."
                    )
                )
                ok = False
        if weight_decay < 0:
            errors.append(
                ValidationIssue(
                    field="optimizer.weight_decay", message="Weight decay cannot be negative."
                )
            )
            ok = False
        if eps is not None and eps <= 0:
            errors.append(
                ValidationIssue(field="optimizer.eps", message="Epsilon must be greater than zero.")
            )
            ok = False
        if gradient_release and opt_lower != "adamw8bitkahan":
            errors.append(
                ValidationIssue(
                    field="optimizer.gradient_release",
                    message="Gradient release is supported only with AdamW8bitKahan.",
                )
            )
            ok = False

        config: dict[str, Any] = {"type": opt_type}
        if opt_lower == "automagic":
            config["weight_decay"] = weight_decay
        else:
            if lr is not None:
                config["lr"] = lr
            if betas is not None:
                config["betas"] = betas
            config["weight_decay"] = weight_decay
            if eps is not None:
                config["eps"] = eps
        if opt_lower == "adamw8bitkahan":
            config["stabilize"] = False
        if gradient_release:
            config["gradient_release"] = True
        return config, ok, gradient_release

    def _parse_overrides(
        self, text: str, errors: list[ValidationIssue], warnings: list[ValidationIssue]
    ) -> dict[str, Any] | None:
        try:
            parsed = self._codec.loads(text)
        except Exception as error:  # tomllib raises several TOMLDecodeError subclasses
            errors.append(
                ValidationIssue(
                    field="overrides_toml",
                    message=f"Advanced overrides are not valid TOML: {str(error)[:240]}",
                )
            )
            return None
        forbidden = _find_forbidden_override(parsed)
        if forbidden:
            errors.append(ValidationIssue(field="overrides_toml", message=forbidden))
            return None
        warnings.append(
            ValidationIssue(
                field="overrides_toml",
                severity="warning",
                message="Advanced TOML overrides are applied after the form values.",
            )
        )
        return parsed

    def _assemble_config(
        self,
        preset: Preset,
        output_dir: Path,
        job_dir: Path,
        training: TrainingDefaults,
        model_config: dict[str, Any],
        adapter_config: dict[str, Any] | None,
        optimizer_config: dict[str, Any],
        adapter_mode: str,
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "output_dir": str(output_dir),
            "dataset": str(job_dir / "dataset.toml"),
            "epochs": training.epochs,
        }
        if training.max_steps is not None:
            config["max_steps"] = training.max_steps
        config.update(
            {
                "micro_batch_size_per_gpu": training.micro_batch_size_per_gpu,
                "pipeline_stages": training.pipeline_stages,
                "gradient_accumulation_steps": training.gradient_accumulation_steps,
                "gradient_clipping": training.gradient_clipping,
                "warmup_steps": training.warmup_steps,
                "lr_scheduler": training.lr_scheduler,
                "partition_method": "parameters",
                "activation_checkpointing": (
                    True
                    if training.activation_checkpointing == "true"
                    else False
                    if training.activation_checkpointing == "false"
                    else "unsloth"
                ),
                "save_every_n_epochs": training.save_every_n_epochs,
                "checkpoint_every_n_minutes": training.checkpoint_every_n_minutes,
                "save_dtype": training.save_dtype,
                "caching_batch_size": training.caching_batch_size,
                "steps_per_print": training.steps_per_print,
                "logging_steps": training.steps_per_print,
                "compile": training.compile,
                "model": model_config,
            }
        )
        if training.blocks_to_swap is not None and training.blocks_to_swap > 0:
            config["blocks_to_swap"] = training.blocks_to_swap
        if preset.media_kind == "video":
            config["video_clip_mode"] = training.video_clip_mode
        if adapter_mode == "lora" and adapter_config is not None:
            config["adapter"] = adapter_config
        config["optimizer"] = optimizer_config
        return config

    def _has_run_folder(self, output_dir: Path) -> bool:
        if not output_dir.is_dir():
            return False
        return any(item.is_dir() for item in output_dir.iterdir())

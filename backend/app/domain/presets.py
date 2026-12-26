"""Curated diffusion-pipe presets.

The model field names and model types follow the upstream documentation at
``docs/supported_models.md`` (reference commit fa36dccb). Each preset owns a
typed model template and defaults for the builder; advanced users can add any
upstream option through TOML overrides.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import FrozenStrictModel, StrictModel
from .errors import NotFoundError


class ModelField(FrozenStrictModel):
    key: str
    label: str
    kind: Literal["path", "select", "number"]
    required: bool = True
    placeholder: str = ""
    help: str = ""
    default: str | None = None
    options: list[str] = Field(default_factory=list)
    # None keeps the usual "must be greater than zero" rule; 0.0 allows zero.
    minimum: float | None = None


class DownloadTarget(FrozenStrictModel):
    """Maps a repository file (or the repo root) to a preset model path field."""

    field: str
    path: str = ""


class ModelDownload(FrozenStrictModel):
    """An official Hugging Face location used to download a preset's model files."""

    label: str
    repo: str
    files: tuple[str, ...] = ()
    targets: tuple[DownloadTarget, ...] = ()
    auto_download: bool = True
    note: str = ""


class ModelPathDefault(FrozenStrictModel):
    """Workspace path the GUI uses for a preset's path field on a fresh draft."""

    field: str
    path: str


class TrainingDefaults(StrictModel):
    epochs: int
    max_steps: int | None
    micro_batch_size_per_gpu: int
    pipeline_stages: int
    gradient_accumulation_steps: int
    gradient_clipping: float
    warmup_steps: int
    lr_scheduler: str
    blocks_to_swap: int | None
    activation_checkpointing: str
    save_every_n_epochs: int
    checkpoint_every_n_minutes: int
    save_dtype: str
    caching_batch_size: int
    steps_per_print: int
    compile: bool
    video_clip_mode: str


class OptimizerDefaults(StrictModel):
    type: str
    lr: float | None
    betas: list[float] | None
    weight_decay: float
    eps: float | None
    gradient_release: bool


class AdapterDefaults(StrictModel):
    type: Literal["lora"] = "lora"
    rank: int
    dtype: str
    dropout: float


def _path(
    key: str,
    label: str,
    *,
    required: bool = True,
    placeholder: str = "",
    help: str = "",
) -> ModelField:
    return ModelField(
        key=key,
        label=label,
        kind="path",
        required=required,
        placeholder=placeholder,
        help=help,
    )


def _select(
    key: str,
    label: str,
    options: list[str],
    default: str,
    *,
    help: str = "",
) -> ModelField:
    return ModelField(
        key=key,
        label=label,
        kind="select",
        options=options,
        default=default,
        required=True,
        help=help,
    )


def _number(
    key: str,
    label: str,
    default: str,
    *,
    help: str = "",
    placeholder: str = "",
    minimum: float | None = None,
) -> ModelField:
    return ModelField(
        key=key,
        label=label,
        kind="number",
        default=default,
        required=True,
        placeholder=placeholder or default,
        help=help,
        minimum=minimum,
    )


def _optional_number(key: str, label: str, *, help: str = "", placeholder: str = "") -> ModelField:
    """An optional numeric field. Empty input omits the key so upstream defaults apply."""
    return ModelField(
        key=key,
        label=label,
        kind="number",
        default=None,
        required=False,
        placeholder=placeholder,
        help=help,
        minimum=0.0,
    )


def _download(
    label: str,
    repo: str,
    *,
    files: tuple[str, ...] = (),
    targets: tuple[tuple[str, str], ...] = (),
    auto_download: bool = True,
    note: str = "",
) -> ModelDownload:
    return ModelDownload(
        label=label,
        repo=repo,
        files=files,
        targets=tuple(DownloadTarget(field=field, path=path) for field, path in targets),
        auto_download=auto_download,
        note=note,
    )


def _base_training(
    *,
    epochs: int = 20,
    micro_batch_size_per_gpu: int = 1,
    gradient_accumulation_steps: int = 1,
    warmup_steps: int = 100,
    save_every_n_epochs: int = 2,
    caching_batch_size: int = 1,
    blocks_to_swap: int | None = None,
    activation_checkpointing: str = "true",
    lr_scheduler: str = "constant",
    compile: bool = False,
) -> TrainingDefaults:
    return TrainingDefaults(
        epochs=epochs,
        max_steps=None,
        micro_batch_size_per_gpu=micro_batch_size_per_gpu,
        pipeline_stages=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clipping=1.0,
        warmup_steps=warmup_steps,
        lr_scheduler=lr_scheduler,
        blocks_to_swap=blocks_to_swap,
        activation_checkpointing=activation_checkpointing,
        save_every_n_epochs=save_every_n_epochs,
        checkpoint_every_n_minutes=120,
        save_dtype="bfloat16",
        caching_batch_size=caching_batch_size,
        steps_per_print=1,
        compile=compile,
        video_clip_mode="single_beginning",
    )


def _adamw_optimi(lr: float = 2e-5) -> OptimizerDefaults:
    return OptimizerDefaults(
        type="adamw_optimi",
        lr=lr,
        betas=[0.9, 0.99],
        weight_decay=0.01,
        eps=1e-8,
        gradient_release=False,
    )


def _adamw8bit_kahan(lr: float = 2e-5) -> OptimizerDefaults:
    return OptimizerDefaults(
        type="AdamW8bitKahan",
        lr=lr,
        betas=[0.9, 0.99],
        weight_decay=0.01,
        eps=1e-8,
        gradient_release=False,
    )


def _automagic() -> OptimizerDefaults:
    return OptimizerDefaults(
        type="automagic",
        lr=2e-5,
        betas=[0.9, 0.99],
        weight_decay=0.01,
        eps=1e-8,
        gradient_release=False,
    )


def _adapter(rank: int = 32) -> AdapterDefaults:
    return AdapterDefaults(type="lora", rank=rank, dtype="bfloat16", dropout=0.0)


class Preset(FrozenStrictModel):
    id: str
    name: str
    model_type: str
    summary: str
    media_kind: Literal["image", "video"]
    supports_full_finetune: bool
    output_format: str
    dataset_hint: str
    tags: tuple[str, ...]
    fields: tuple[ModelField, ...]
    downloads: tuple[ModelDownload, ...]
    model_template: dict[str, Any]
    training_defaults: TrainingDefaults
    optimizer_defaults: OptimizerDefaults
    adapter_defaults: AdapterDefaults

    def to_public(self) -> PresetPublic:
        return PresetPublic(
            id=self.id,
            name=self.name,
            model_type=self.model_type,
            summary=self.summary,
            media_kind=self.media_kind,
            supports_lora=True,
            supports_full_finetune=self.supports_full_finetune,
            output_format=self.output_format,
            dataset_hint=self.dataset_hint,
            tags=list(self.tags),
            fields=list(self.fields),
            downloads=list(self.downloads),
            training_defaults=self.training_defaults.model_copy(deep=True),
            optimizer_defaults=self.optimizer_defaults.model_copy(deep=True),
            adapter_defaults=self.adapter_defaults.model_copy(deep=True),
        )


class PresetPublic(FrozenStrictModel):
    """Public API shape of a preset, including the ``fields`` list the UI renders."""

    id: str
    name: str
    model_type: str
    summary: str
    media_kind: Literal["image", "video"]
    supports_lora: bool
    supports_full_finetune: bool
    output_format: str
    dataset_hint: str
    tags: list[str]
    fields: list[ModelField]
    downloads: list[ModelDownload]
    download_paths: list[ModelPathDefault] = Field(default_factory=list)
    training_defaults: TrainingDefaults
    optimizer_defaults: OptimizerDefaults
    adapter_defaults: AdapterDefaults


_DTYPES = ["bfloat16", "float16", "float32"]
_TRANSFORMER_DTYPES = ["float8", "bfloat16"]
_TIMESTEP_METHODS = ["logit_normal", "uniform"]


_PRESETS: tuple[Preset, ...] = (
    Preset(
        id="sdxl",
        name="SDXL",
        model_type="sdxl",
        summary="Stable Diffusion XL image training with Kohya-format LoRAs or full fine-tuning.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="Kohya LoRA / original SDXL checkpoint",
        dataset_hint="1024 px buckets suit SDXL. Text encoders are trained and not cached.",
        tags=("Image", "LoRA", "Full fine-tune"),
        fields=(
            _path(
                "checkpoint_path",
                "Base checkpoint",
                placeholder="/workspace/models/sd_xl_base_1.0.safetensors",
                help="A single-file SDXL checkpoint including its VAE.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _number("unet_lr", "UNet learning rate", "4e-5"),
            _number("text_encoder_1_lr", "Text encoder 1 LR", "2e-5"),
            _number("text_encoder_2_lr", "Text encoder 2 LR", "2e-5"),
        ),
        downloads=(
            _download(
                "Base checkpoint",
                "stabilityai/stable-diffusion-xl-base-1.0",
                files=("sd_xl_base_1.0.safetensors",),
                targets=(("checkpoint_path", "sd_xl_base_1.0.safetensors"),),
                note="The repository also has sd_xl_base_1.0_0.9vae.safetensors; point checkpoint_path at either single file.",
            ),
        ),
        model_template={
            "type": "sdxl",
            "checkpoint_path": "${checkpoint_path}",
            "dtype": "${dtype}",
            "unet_lr": "${unet_lr}",
            "text_encoder_1_lr": "${text_encoder_1_lr}",
            "text_encoder_2_lr": "${text_encoder_2_lr}",
        },
        training_defaults=_base_training(caching_batch_size=4),
        optimizer_defaults=_adamw_optimi(4e-5),
        adapter_defaults=_adapter(16),
    ),
    Preset(
        id="flux",
        name="FLUX.1",
        model_type="flux",
        summary="FLUX.1 Dev image training with optional fp8 transformer and shifted timesteps.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="Diffusers LoRA / FLUX.1 fine-tune",
        dataset_hint="1024 px buckets suit FLUX.1. A Diffusers folder supplies the VAE and text encoders.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/FLUX.1-dev",
                help="Folder containing model_index.json, transformer, VAE and text encoders.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "float8"),
            _select(
                "flux_shift",
                "Flux timestep shift",
                ["true", "false"],
                "true",
                help="Resolution-dependent timestep shift, matching upstream's flux_shift option.",
            ),
        ),
        downloads=(
            _download(
                "Diffusers model folder",
                "black-forest-labs/FLUX.1-dev",
                targets=(("diffusers_path", ""),),
                note="Gated: accept the license on Hugging Face first and use HF_TOKEN when downloading. Download the whole repository as diffusers_path.",
            ),
        ),
        model_template={
            "type": "flux",
            "diffusers_path": "${diffusers_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="chroma",
        name="Chroma",
        model_type="chroma",
        summary="Chroma unlocked image training. Builds on FLUX Diffusers components plus a Chroma transformer.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Chroma fine-tune",
        dataset_hint="1024 px buckets suit Chroma. Point diffusers_path at FLUX.1 and transformer_path at the Chroma file.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusers_path",
                "FLUX Diffusers folder",
                placeholder="/workspace/models/FLUX.1-dev",
                help="Supplies the VAE and text encoders.",
            ),
            _path(
                "transformer_path",
                "Chroma transformer file",
                placeholder="/workspace/models/chroma/chroma-unlocked.safetensors",
                help="Single-file Chroma transformer.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "float8"),
            _select("flux_shift", "Flux timestep shift", ["true", "false"], "true"),
        ),
        downloads=(
            _download(
                "FLUX Diffusers components",
                "black-forest-labs/FLUX.1-dev",
                targets=(("diffusers_path", ""),),
                note="Gated; supplies the VAE and text encoders. Set diffusers_path to this folder.",
            ),
            _download(
                "Chroma transformer",
                "lodestones/Chroma",
                files=("v1-v10/chroma-unlocked-v10.safetensors",),
                targets=(("transformer_path", "v1-v10/chroma-unlocked-v10.safetensors"),),
                note="Upstream's example uses v10; newer chroma-unlocked revisions live in the root of the same repository.",
            ),
        ),
        model_template={
            "type": "chroma",
            "diffusers_path": "${diffusers_path}",
            "transformer_path": "${transformer_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="lumina_2",
        name="Lumina Image 2.0",
        model_type="lumina_2",
        summary="Lumina Image 2.0 with ComfyUI single-file components and Lumina timestep shifting.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Lumina fine-tune",
        dataset_hint="Use the resolutions recommended by upstream's Lumina example (768–1024 px buckets).",
        tags=("Image", "LoRA", "Full fine-tune"),
        fields=(
            _path(
                "transformer_path",
                "Transformer file",
                placeholder="/workspace/models/lumina/lumina_2_model_bf16.safetensors",
            ),
            _path(
                "llm_path",
                "Text encoder file",
                placeholder="/workspace/models/lumina/gemma_2_2b_fp16.safetensors",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/lumina/flux_vae.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("lumina_shift", "Lumina timestep shift", ["true", "false"], "true"),
        ),
        downloads=(
            _download(
                "ComfyUI transformer, Gemma 2 encoder and VAE",
                "Comfy-Org/Lumina-Image-2",
                files=(
                    "split_files/diffusion_models/lumina_2_model_bf16.safetensors",
                    "split_files/text_encoders/gemma_2_2b_fp16.safetensors",
                    "split_files/vae/ae.safetensors",
                ),
                targets=(
                    (
                        "transformer_path",
                        "split_files/diffusion_models/lumina_2_model_bf16.safetensors",
                    ),
                    ("llm_path", "split_files/text_encoders/gemma_2_2b_fp16.safetensors"),
                    ("vae_path", "split_files/vae/ae.safetensors"),
                ),
                note="ae.safetensors is the Flux VAE (the same file upstream calls flux_vae.safetensors).",
            ),
        ),
        model_template={
            "type": "lumina_2",
            "transformer_path": "${transformer_path}",
            "llm_path": "${llm_path}",
            "vae_path": "${vae_path}",
            "dtype": "${dtype}",
            "lumina_shift": "${lumina_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="qwen_image",
        name="Qwen-Image",
        model_type="qwen_image",
        summary="Qwen-Image LoRA or full fine-tuning, with Automagic and block swapping ready for 24 GB cards.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Qwen-Image fine-tune",
        dataset_hint="640 px buckets are a good starting point for Qwen-Image on 24 GB.",
        tags=("Image", "LoRA", "Full fine-tune", "24 GB friendly"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/Qwen-Image",
                help="Diffusers folder with transformer, text_encoder and VAE components.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "float8"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "Diffusers model folder",
                "Qwen/Qwen-Image",
                targets=(("diffusers_path", ""),),
                note="Download the full repository as diffusers_path; it includes the transformer, Qwen2.5-VL text encoder and VAE.",
            ),
        ),
        model_template={
            "type": "qwen_image",
            "diffusers_path": "${diffusers_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(
            gradient_accumulation_steps=4,
            warmup_steps=0,
            save_every_n_epochs=5,
            caching_batch_size=8,
            blocks_to_swap=8,
        ),
        optimizer_defaults=_automagic(),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="z_image",
        name="Z-Image",
        model_type="z_image",
        summary="Z-Image and Z-Image-Turbo from ComfyUI single-file weights. Add the Turbo training adapter when needed.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Z-Image fine-tune",
        dataset_hint="Use a resolution close to the model's training size (768–1024 px buckets).",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/z_image/z_image_turbo_bf16.safetensors",
                help="ComfyUI single-file Z-Image diffusion model.",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/z_image/flux_vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-4B text encoder",
                placeholder="/workspace/models/z_image/qwen_3_4b.safetensors",
                help="Loaded as a Lumina-style text encoder inside the Z-Image config.",
            ),
            _path(
                "merge_adapter",
                "Turbo training adapter (optional)",
                required=False,
                placeholder="/workspace/models/z_image/zimage_turbo_training_adapter_v1.safetensors",
                help="Optional. Merge upstream's adapter when training Z-Image-Turbo.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                _TRANSFORMER_DTYPES,
                "float8",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI Z-Image-Turbo files",
                "Comfy-Org/Z-Image-Turbo",
                files=(
                    "split_files/diffusion_models/z_image_turbo_bf16.safetensors",
                    "split_files/text_encoders/qwen_3_4b.safetensors",
                    "split_files/vae/ae.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "split_files/diffusion_models/z_image_turbo_bf16.safetensors",
                    ),
                    ("vae", "split_files/vae/ae.safetensors"),
                    ("text_encoder_path", "split_files/text_encoders/qwen_3_4b.safetensors"),
                ),
                note="ae.safetensors is the Flux VAE. Non-Turbo weights are in Comfy-Org/Z-Image.",
            ),
            _download(
                "Turbo training adapter (optional)",
                "ostris/zimage_turbo_training_adapter",
                files=("zimage_turbo_training_adapter_v1.safetensors",),
                targets=(("merge_adapter", "zimage_turbo_training_adapter_v1.safetensors"),),
                note="Merge this when training Z-Image-Turbo; the same repository hosts adapter v2.",
            ),
        ),
        model_template={
            "type": "z_image",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "lumina2"}],
            "merge_adapters": ["${merge_adapter?}"],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="flux2",
        name="FLUX.2 (Dev & Klein)",
        model_type="flux2",
        summary="FLUX.2 Dev and Klein from ComfyUI single-file weights with shifted timestep sampling.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / FLUX.2 fine-tune",
        dataset_hint="1024 px buckets suit FLUX.2. Regenerate latent caches after upgrading upstream.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/flux2/flux2-dev.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/flux2/flux2-vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Mistral / Qwen3 text encoder",
                placeholder="/workspace/models/flux2/mistral_3_small_flux2_fp8.safetensors",
                help="For Dev use the Mistral encoder; for Klein 4B/9B use the matching Qwen3 encoder.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                _TRANSFORMER_DTYPES,
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "FLUX.2 Dev raw checkpoint",
                "black-forest-labs/FLUX.2-dev",
                files=("flux2-dev.safetensors",),
                auto_download=False,
                note="Gated; accept the license first. Use this raw single file or the ComfyUI components below as diffusion_model.",
            ),
            _download(
                "ComfyUI Dev files",
                "Comfy-Org/Flux-2-Dev",
                files=(
                    "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
                    "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
                    "split_files/vae/flux2-vae.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
                    ),
                    ("vae", "split_files/vae/flux2-vae.safetensors"),
                    (
                        "text_encoder_path",
                        "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
                    ),
                ),
                note="Mistral Small is the Dev text encoder. Klein base uses Comfy-Org/Flux-2-Klein-4B or Comfy-Org/Flux-2-Klein-9B and a matching Qwen3 encoder; use the base, not step-distilled, weights.",
            ),
        ),
        model_template={
            "type": "flux2",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "flux2"}],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": 3,
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="hunyuan_video",
        name="HunyuanVideo",
        model_type="hunyuan-video",
        summary="HunyuanVideo text-to-video LoRA training from ComfyUI or official checkpoint components.",
        media_kind="video",
        supports_full_finetune=False,
        output_format="Diffusers-style LoRA (ComfyUI compatible)",
        dataset_hint="Video presets typically use frame_buckets [1, 33] or [1, 33, 65] when VRAM allows.",
        tags=("Video", "LoRA only", "fp8"),
        fields=(
            _path(
                "transformer_path",
                "Transformer file",
                placeholder="/workspace/models/hunyuan_video/hunyuan_video_720.safetensors",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/hunyuan_video/hunyuan_video_vae_bf16.safetensors",
            ),
            _path(
                "llm_path",
                "LLM text encoder folder",
                placeholder="/workspace/models/hunyuan_video/llava-llama-3-8b-text-encoder-tokenizer",
            ),
            _path(
                "clip_path",
                "CLIP image encoder folder",
                placeholder="/workspace/models/hunyuan_video/clip-vit-large-patch14",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "float8"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "ComfyUI transformer and VAE",
                "Comfy-Org/Hunyuan-Video",
                files=(
                    "split_files/diffusion_models/hunyuan_video_t2v_720p_bf16.safetensors",
                    "split_files/vae/hunyuan_video_vae_bf16.safetensors",
                ),
                targets=(
                    (
                        "transformer_path",
                        "split_files/diffusion_models/hunyuan_video_t2v_720p_bf16.safetensors",
                    ),
                    ("vae_path", "split_files/vae/hunyuan_video_vae_bf16.safetensors"),
                ),
                note="Swap in hunyuan_video_image_to_video_720p_bf16.safetensors for I2V.",
            ),
            _download(
                "LLaVA-Llama-3 text encoder",
                "Kijai/llava-llama-3-8b-text-encoder-tokenizer",
                targets=(("llm_path", ""),),
                note="Download the whole repository folder and set llm_path to it.",
            ),
            _download(
                "CLIP ViT-L/14 image encoder",
                "openai/clip-vit-large-patch14",
                targets=(("clip_path", ""),),
                note="Download the whole repository folder and set clip_path to it.",
            ),
        ),
        model_template={
            "type": "hunyuan-video",
            "transformer_path": "${transformer_path}",
            "vae_path": "${vae_path}",
            "llm_path": "${llm_path}",
            "clip_path": "${clip_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(caching_batch_size=1),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="wan21",
        name="Wan 2.1",
        model_type="wan",
        summary="Wan 2.1 text-to-video and image-to-video training, with optional ComfyUI transformer and UMT5 overrides.",
        media_kind="video",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Wan fine-tune",
        dataset_hint="Use frame_buckets such as [1, 33]. For i2v training, use a dataset of videos only.",
        tags=("Video", "T2V / I2V", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "ckpt_path",
                "Checkpoint folder",
                placeholder="/workspace/models/Wan2.1-T2V-14B",
                help="Official Wan checkpoint folder containing the VAE and config files.",
            ),
            _path(
                "transformer_path",
                "ComfyUI transformer (optional)",
                required=False,
                placeholder="/workspace/models/wan/wan2.1_t2v_1.3B_bf16.safetensors",
                help="Optional single-file transformer. Keep ckpt_path for the VAE and configs.",
            ),
            _path(
                "llm_path",
                "UMT5 file (optional)",
                required=False,
                placeholder="/workspace/models/wan/umt5-xxl-enc-bf16.safetensors",
                help="Optional ComfyUI UMT5 file. Only needed with a custom transformer file.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "float8"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "Official checkpoint folder",
                "Wan-AI/Wan2.1-T2V-1.3B",
                targets=(("ckpt_path", ""),),
                note="Use Wan-AI/Wan2.1-T2V-14B or Wan-AI/Wan2.1-I2V-14B-480P for larger variants. Upstream shows excluding diffusion_pytorch_model* and models_t5* when loading the transformer and UMT5 from ComfyUI files.",
            ),
            _download(
                "ComfyUI transformer, UMT5 and VAE (optional)",
                "Comfy-Org/Wan-2.1",
                files=(
                    "split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors",
                    "split_files/text_encoders/umt5_xxl_fp16.safetensors",
                    "split_files/vae/wan_2.1_vae.safetensors",
                ),
                auto_download=False,
                note="Optional space-saving path: still keep ckpt_path for the VAE and configs. Kijai/WanVideo_comfy hosts the wrapper files too.",
            ),
        ),
        model_template={
            "type": "wan",
            "ckpt_path": "${ckpt_path}",
            "transformer_path": "${transformer_path?}",
            "llm_path": "${llm_path?}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(save_every_n_epochs=5, warmup_steps=10),
        optimizer_defaults=_adamw8bit_kahan(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="ltx_video",
        name="LTX-Video",
        model_type="ltx-video",
        summary="LTX-Video text/image-to-video LoRA training using Diffusers files and an optional single-file checkpoint.",
        media_kind="video",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="Video presets typically use frame_buckets [1, 33]. Only t2i and t2v training are supported upstream.",
        tags=("Video", "LoRA only"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/LTX-Video",
                help="Supplies the text encoder and default components.",
            ),
            _path(
                "single_file_path",
                "Single-file checkpoint (optional)",
                required=False,
                placeholder="/workspace/models/LTX-Video/ltx-video-2b-v0.9.1.safetensors",
                help="Optional transformer + VAE single-file checkpoint.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("transformer_dtype", "Transformer dtype", _TRANSFORMER_DTYPES, "bfloat16"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "LTX-Video repository",
                "Lightricks/LTX-Video",
                targets=(
                    ("diffusers_path", ""),
                    ("single_file_path", "ltx-video-2b-v0.9.1.safetensors"),
                ),
                note="Download the full repository as diffusers_path. single_file_path can point at ltx-video-2b-v0.9.1.safetensors or another single-file version in this repository.",
            ),
        ),
        model_template={
            "type": "ltx-video",
            "diffusers_path": "${diffusers_path}",
            "single_file_path": "${single_file_path?}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="flux_kontext",
        name="Flux Kontext",
        model_type="flux",
        summary="FLUX.1 Kontext image editing and text-to-image training. Shares Flux Dev's architecture and LoRA format.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="Diffusers LoRA / FLUX Kontext fine-tune",
        dataset_hint="Image + caption datasets train t2i. Edit-specific target/control datasets (control_path) are not in the managed dataset editor yet.",
        tags=("Image", "Edit + T2I", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/FLUX.1-Kontext-dev",
                help="The Kontext Diffusers folder, or a FLUX.1 Dev folder paired with transformer_path.",
            ),
            _path(
                "transformer_path",
                "Kontext transformer (optional)",
                required=False,
                placeholder="/workspace/models/flux/flux1-kontext-dev.safetensors",
                help="Optional BFL/ComfyUI transformer file; omit when diffusers_path already points at Kontext.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select("flux_shift", "Flux timestep shift", ["true", "false"], "false"),
        ),
        downloads=(
            _download(
                "Kontext Diffusers folder",
                "black-forest-labs/FLUX.1-Kontext-dev",
                targets=(("diffusers_path", ""),),
                note="Gated; accept the license first. Use this full folder as diffusers_path, or pair FLUX.1-dev components with the Kontext transformer below.",
            ),
            _download(
                "Kontext transformer (optional)",
                "Comfy-Org/Flux-1-Kontext-Dev",
                files=("split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors",),
                auto_download=False,
                note="Optional transformer_path when diffusers_path is a FLUX.1-dev folder.",
            ),
        ),
        model_template={
            "type": "flux",
            "diffusers_path": "${diffusers_path}",
            "transformer_path": "${transformer_path?}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="wan22",
        name="Wan 2.2",
        model_type="wan",
        summary="Wan 2.2 text-to-video and image-to-video training with explicit low-noise / high-noise timestep windows.",
        media_kind="video",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Wan 2.2 fine-tune",
        dataset_hint="A14B has low-noise and high-noise experts. Point transformer_path at one expert and set min_t/max_t to its window.",
        tags=("Video", "T2V / I2V", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "ckpt_path",
                "Checkpoint folder",
                placeholder="/workspace/models/Wan2.2-T2V-A14B",
                help="Official Wan checkpoint folder with the VAE and config files.",
            ),
            _path(
                "transformer_path",
                "Expert transformer",
                placeholder="/workspace/models/Wan2.2-T2V-A14B/low_noise_model",
                help="For A14B: the low_noise_model or high_noise_model subfolder, or a ComfyUI expert file. For 5B: the transformer file/folder.",
            ),
            _path(
                "llm_path",
                "UMT5 file (optional)",
                required=False,
                placeholder="/workspace/models/wan/umt5-xxl-enc-bf16.safetensors",
                help="Optional ComfyUI UMT5 file.",
            ),
            _number(
                "min_t",
                "Min timestep",
                "0.0",
                help="Low-noise expert: 0.0; high-noise expert: 0.875 (T2V) or 0.9 (I2V).",
                minimum=0.0,
            ),
            _number(
                "max_t",
                "Max timestep",
                "0.875",
                help="Low-noise expert: 0.875 (T2V) or 0.9 (I2V); high-noise expert: 1.0.",
                minimum=0.0,
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "Official A14B checkpoint folder",
                "Wan-AI/Wan2.2-T2V-A14B",
                targets=(
                    ("ckpt_path", ""),
                    ("transformer_path", "low_noise_model"),
                ),
                note="I2V uses Wan-AI/Wan2.2-I2V-A14B; 5B uses Wan-AI/Wan2.2-TI2V-5B. A14B has low_noise_model and high_noise_model subfolders: point transformer_path at one expert and set min_t/max_t to its window.",
            ),
            _download(
                "ComfyUI expert files and UMT5 (optional)",
                "Comfy-Org/Wan-2.2",
                files=(
                    "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp16.safetensors",
                    "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors",
                    "split_files/text_encoders/umt5_xxl_fp16.safetensors",
                ),
                auto_download=False,
                note="Optional space-saving path; still keep ckpt_path for the VAE and configs. Swap in i2v_* or ti2v_5B files for other variants.",
            ),
        ),
        model_template={
            "type": "wan",
            "ckpt_path": "${ckpt_path}",
            "transformer_path": "${transformer_path}",
            "llm_path": "${llm_path?}",
            "min_t": "${min_t}",
            "max_t": "${max_t}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(save_every_n_epochs=5, warmup_steps=10),
        optimizer_defaults=_adamw8bit_kahan(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="qwen_image_edit",
        name="Qwen-Image-Edit",
        model_type="qwen_image",
        summary="Qwen-Image-Edit instruction-based image editing or standard Qwen-Image text-to-image training.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Qwen-Image-Edit fine-tune",
        dataset_hint="Training follows Flux Kontext. Standard image + caption data trains t2i; edit-specific target/control datasets (control_path) are not in the managed dataset editor yet.",
        tags=("Image", "Edit + T2I", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/Qwen-Image-Edit",
                help="The Qwen-Image-Edit Diffusers folder, or a Qwen-Image folder paired with transformer_path.",
            ),
            _path(
                "transformer_path",
                "Edit transformer (optional)",
                required=False,
                placeholder="/workspace/models/qwen/qwen_image_edit_bf16.safetensors",
                help="Optional ComfyUI transformer. Needed when diffusers_path points at the base Qwen-Image model.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "Qwen-Image-Edit Diffusers folder",
                "Qwen/Qwen-Image-Edit",
                targets=(("diffusers_path", ""),),
                note="Full repository as diffusers_path, or use Qwen/Qwen-Image with the edit transformer below.",
            ),
            _download(
                "ComfyUI edit transformer (optional)",
                "Comfy-Org/Qwen-Image-Edit",
                files=("split_files/diffusion_models/qwen_image_edit_bf16.safetensors",),
                auto_download=False,
                note="Use a bf16 transformer; upstream notes fp8_scaled Qwen-Image weights will not work for training.",
            ),
        ),
        model_template={
            "type": "qwen_image",
            "diffusers_path": "${diffusers_path}",
            "transformer_path": "${transformer_path?}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(
            gradient_accumulation_steps=4,
            warmup_steps=0,
            save_every_n_epochs=5,
            caching_batch_size=8,
            blocks_to_swap=8,
        ),
        optimizer_defaults=_automagic(),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="hunyuan_image",
        name="HunyuanImage-2.1",
        model_type="hunyuan_image",
        summary="HunyuanImage-2.1 image training from ComfyUI-compatible transformer, VAE and dual text encoders.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / HunyuanImage-2.1 fine-tune",
        dataset_hint="HunyuanImage-2.1's VAE and DiT compress more, so 1024 px here costs roughly like 512 px on other image DiTs. 1024+ suits fine details.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "transformer_path",
                "Transformer file",
                placeholder="/workspace/models/hunyuan_image/hunyuanimage2.1.safetensors",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/hunyuan_image/hunyuan_image_2.1_vae_fp16.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen2.5-VL text encoder",
                placeholder="/workspace/models/hunyuan_image/qwen_2.5_vl_7b.safetensors",
            ),
            _path(
                "byt5_path",
                "ByT5 glyph encoder",
                placeholder="/workspace/models/hunyuan_image/byt5_small_glyphxl_fp16.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI transformer, VAE and encoders",
                "Comfy-Org/Hunyuan-Image-2.1",
                files=(
                    "split_files/diffusion_models/hunyuanimage2.1_bf16.safetensors",
                    "split_files/vae/hunyuan_image_2.1_vae_fp16.safetensors",
                    "split_files/text_encoders/qwen_2.5_vl_7b.safetensors",
                    "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
                ),
                targets=(
                    (
                        "transformer_path",
                        "split_files/diffusion_models/hunyuanimage2.1_bf16.safetensors",
                    ),
                    ("vae_path", "split_files/vae/hunyuan_image_2.1_vae_fp16.safetensors"),
                    ("text_encoder_path", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors"),
                    ("byt5_path", "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors"),
                ),
                note="The same repository hosts fp8 and distilled diffusion variants.",
            ),
        ),
        model_template={
            "type": "hunyuan_image",
            "transformer_path": "${transformer_path}",
            "vae_path": "${vae_path}",
            "text_encoder_path": "${text_encoder_path}",
            "byt5_path": "${byt5_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="auraflow",
        name="AuraFlow",
        model_type="auraflow",
        summary="AuraFlow image LoRA training from ComfyUI single-file transformer, UMT5 encoder and SDXL VAE.",
        media_kind="image",
        supports_full_finetune=False,
        output_format="Diffusers-format LoRA (ComfyUI compatible)",
        dataset_hint="ComfyUI files only. max_sequence_length = 768 matches Pony-V7; use 256 for base AuraFlow.",
        tags=("Image", "LoRA only", "fp8"),
        fields=(
            _path(
                "transformer_path",
                "Transformer file",
                placeholder="/workspace/models/auraflow/pony-v7-base.safetensors",
            ),
            _path(
                "text_encoder_path",
                "UMT5 text encoder file",
                placeholder="/workspace/models/auraflow/umt5_auraflow.fp16.safetensors",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/auraflow/sdxl_vae.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _number(
                "max_sequence_length",
                "Max sequence length",
                "768",
                help="768 for Pony-V7; 256 for base AuraFlow.",
            ),
        ),
        downloads=(
            _download(
                "AuraFlow v0.3 files",
                "fal/AuraFlow-v0.3",
                files=(
                    "aura_flow_0.3.safetensors",
                    "text_encoder/model.fp16.safetensors",
                    "vae/diffusion_pytorch_model.safetensors",
                ),
                auto_download=False,
                note="Transformer, UMT5 text encoder and SDXL-compatible VAE. Use max_sequence_length 256 for base AuraFlow.",
            ),
            _download(
                "Pony-V7 base files",
                "purplesmartai/pony-v7-base",
                files=(
                    "safetensor/pony-v7-base.safetensors",
                    "text_encoder/model.fp16.safetensors",
                    "vae/diffusion_pytorch_model.safetensors",
                ),
                targets=(
                    ("transformer_path", "safetensor/pony-v7-base.safetensors"),
                    ("text_encoder_path", "text_encoder/model.fp16.safetensors"),
                    ("vae_path", "vae/diffusion_pytorch_model.safetensors"),
                ),
                note="Pony-V7 uses the same UMT5 and SDXL VAE components; set max_sequence_length 768.",
            ),
        ),
        model_template={
            "type": "auraflow",
            "transformer_path": "${transformer_path}",
            "text_encoder_path": "${text_encoder_path}",
            "vae_path": "${vae_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "max_sequence_length": "${max_sequence_length}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="hunyuan_video_15",
        name="HunyuanVideo-1.5",
        model_type="hunyuan_video_15",
        summary="HunyuanVideo-1.5 video training from ComfyUI diffusion model, VAE, Qwen2.5-VL and ByT5 encoders.",
        media_kind="video",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / HunyuanVideo-1.5 fine-tune",
        dataset_hint="Use ComfyUI model files. Frame buckets such as [1, 33] are a start; shift is optional and defaults to 1 upstream.",
        tags=("Video", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/hunyuan_video_15/hunyuanvideo1.5_480p_t2v_fp16.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/hunyuan_video_15/hunyuanvideo15_vae_fp16.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen2.5-VL text encoder",
                placeholder="/workspace/models/hunyuan_video_15/qwen_2.5_vl_7b.safetensors",
            ),
            _path(
                "byt5_path",
                "ByT5 glyph encoder",
                placeholder="/workspace/models/hunyuan_video_15/byt5_small_glyphxl_fp16.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _optional_number(
                "shift",
                "Timestep shift (optional)",
                placeholder="Upstream default 1",
                help="Higher values may help video training; leave empty to omit.",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI diffusion, VAE and encoders",
                "Comfy-Org/Hunyuan-Video-1.5",
                files=(
                    "split_files/diffusion_models/hunyuanvideo1.5_480p_t2v_fp16.safetensors",
                    "split_files/vae/hunyuanvideo15_vae_fp16.safetensors",
                    "split_files/text_encoders/qwen_2.5_vl_7b.safetensors",
                    "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "split_files/diffusion_models/hunyuanvideo1.5_480p_t2v_fp16.safetensors",
                    ),
                    ("vae", "split_files/vae/hunyuanvideo15_vae_fp16.safetensors"),
                    ("text_encoder_path", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors"),
                    ("byt5_path", "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors"),
                ),
                note="Pick the T2V or I2V 480p/720p diffusion file that matches your data; the preset placeholder uses 480p T2V.",
            ),
        ),
        model_template={
            "type": "hunyuan_video_15",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [
                {
                    "paths": ["${text_encoder_path}", "${byt5_path}"],
                    "type": "hunyuan_video_15",
                }
            ],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift?}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="anima",
        name="Anima",
        model_type="anima",
        summary="Anima image training from ComfyUI transformer, Qwen3 text encoder and Qwen-Image VAE files.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Anima fine-tune",
        dataset_hint="Use official ComfyUI-format Anima files. Anima often prefers lower learning rates. Raise llm_adapter_lr above 0 to train the LLM adapter.",
        tags=("Image", "LoRA", "Full fine-tune"),
        fields=(
            _path(
                "transformer_path",
                "Transformer file",
                placeholder="/workspace/models/anima/anima-preview.safetensors",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/anima/qwen_image_vae.safetensors",
            ),
            _path(
                "llm_path",
                "Qwen3 text encoder file",
                placeholder="/workspace/models/anima/qwen_3_06b_base.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _number(
                "llm_adapter_lr",
                "LLM adapter learning rate",
                "0",
                help="0 trains the diffusion LoRA only (more stable for small datasets). A positive value also trains the LLM adapter.",
                minimum=0.0,
            ),
        ),
        downloads=(
            _download(
                "ComfyUI Anima files",
                "circlestone-labs/Anima",
                files=(
                    "split_files/diffusion_models/anima-preview.safetensors",
                    "split_files/vae/qwen_image_vae.safetensors",
                    "split_files/text_encoders/qwen_3_06b_base.safetensors",
                ),
                targets=(
                    ("transformer_path", "split_files/diffusion_models/anima-preview.safetensors"),
                    ("vae_path", "split_files/vae/qwen_image_vae.safetensors"),
                    ("llm_path", "split_files/text_encoders/qwen_3_06b_base.safetensors"),
                ),
                note="Other Anima releases (base, aesthetic, turbo) are in the same repository; the preset placeholder matches anima-preview.",
            ),
        ),
        model_template={
            "type": "anima",
            "transformer_path": "${transformer_path}",
            "vae_path": "${vae_path}",
            "llm_path": "${llm_path}",
            "dtype": "${dtype}",
            "llm_adapter_lr": "${llm_adapter_lr}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(1e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="ernie_image",
        name="Ernie-Image",
        model_type="ernie_image",
        summary="Ernie-Image LoRA training from ComfyUI diffusion weights, FLUX.2 VAE and a Ministral-3 text encoder.",
        media_kind="image",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="ComfyUI model files only. Ernie-Image uses the FLUX.2 VAE; shift 3 is a reasonable starting point. Regenerate latent caches after precision changes.",
        tags=("Image", "LoRA only", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/ernie/ernie-image.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/ernie/flux2-vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Ministral-3 text encoder",
                placeholder="/workspace/models/ernie/ministral-3-3b.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _number(
                "shift",
                "Timestep shift",
                "3",
                help="The upstream example suggests 3 for FLUX.2 VAE models.",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI ERNIE-Image files",
                "Comfy-Org/ERNIE-Image",
                files=(
                    "diffusion_models/ernie-image.safetensors",
                    "vae/flux2-vae.safetensors",
                    "text_encoders/ministral-3-3b.safetensors",
                ),
                targets=(
                    ("diffusion_model", "diffusion_models/ernie-image.safetensors"),
                    ("vae", "vae/flux2-vae.safetensors"),
                    ("text_encoder_path", "text_encoders/ministral-3-3b.safetensors"),
                ),
                note="The repository also has ernie-image-turbo.safetensors and a prompt enhancer.",
            ),
        ),
        model_template={
            "type": "ernie_image",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "flux2"}],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="ltx2",
        name="LTX 2.3",
        model_type="ltx2",
        summary="LTX 2.3 text-to-image and text-to-video LoRA training from ComfyUI diffusion and Gemma 3 text encoder files.",
        media_kind="video",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="Upstream supports T2I and T2V without audio for now. blocks_to_swap can go up to 46; lower resolution, frames and rank for 24 GB.",
        tags=("Video", "T2V / T2I", "LoRA only", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/ltx2/ltx-2.3-22b-dev.safetensors",
            ),
            _path(
                "text_encoder",
                "Gemma 3 text encoder file",
                placeholder="/workspace/models/ltx2/gemma_3_12B_it_fp4_mixed.safetensors",
                help="ComfyUI-compatible safetensors in any weight format, such as fp4_mixed.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _number(
                "shift",
                "Timestep shift",
                "1",
                help="The upstream example starts at 1; try higher values for video.",
            ),
        ),
        downloads=(
            _download(
                "Diffusion model",
                "Lightricks/LTX-2.3",
                files=("ltx-2.3-22b-dev.safetensors",),
                targets=(("diffusion_model", "ltx-2.3-22b-dev.safetensors"),),
                note="Use the dev single-file checkpoint as diffusion_model; distilled variants are in the same repository.",
            ),
            _download(
                "Gemma 3 12B text encoder",
                "Comfy-Org/ltx-2",
                files=("split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",),
                targets=(
                    (
                        "text_encoder",
                        "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
                    ),
                ),
                note="Text encoder can be any safetensors weight format; fp8_scaled and full weights are in the same repository.",
            ),
        ),
        model_template={
            "type": "ltx2",
            "diffusion_model": "${diffusion_model}",
            "text_encoder": "${text_encoder}",
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="ideogram4",
        name="Ideogram4",
        model_type="ideogram4",
        summary="Ideogram4 image LoRA or full fine-tuning from ComfyUI diffusion, FLUX.2 VAE and Qwen3-VL encoder files.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Ideogram4 fine-tune",
        dataset_hint="ComfyUI files. The documented configuration trains a LoRA on 24 GB with shift 3. Saved models are ComfyUI format.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/ideogram4/ideogram4_fp8_scaled.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/ideogram4/flux2-vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-VL text encoder",
                placeholder="/workspace/models/ideogram4/qwen3vl_8b_fp8_scaled.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _number("shift", "Timestep shift", "3"),
        ),
        downloads=(
            _download(
                "ComfyUI Ideogram4 files",
                "Comfy-Org/Ideogram-4",
                files=(
                    "diffusion_models/ideogram4_fp8_scaled.safetensors",
                    "vae/flux2-vae.safetensors",
                    "text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
                ),
                targets=(
                    ("diffusion_model", "diffusion_models/ideogram4_fp8_scaled.safetensors"),
                    ("vae", "vae/flux2-vae.safetensors"),
                    ("text_encoder_path", "text_encoders/qwen3vl_8b_fp8_scaled.safetensors"),
                ),
                note="int8_convrot and nvfp4 variants are in the same repository.",
            ),
        ),
        model_template={
            "type": "ideogram4",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "ideogram4"}],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="krea2",
        name="Krea 2",
        model_type="krea2",
        summary="Krea 2 image LoRA or full fine-tuning from ComfyUI diffusion, Qwen-Image VAE and Qwen3-VL encoder files.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Krea 2 fine-tune",
        dataset_hint="ComfyUI files. A rank-32 LoRA at 512 px is documented to fit 24 GB.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/krea2/krea2_raw.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/krea2/qwen_image_vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-VL text encoder",
                placeholder="/workspace/models/krea2/qwen3vl_4b_bf16.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "diffusion_model_dtype",
                "Diffusion model dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "ComfyUI Krea 2 files",
                "Comfy-Org/Krea-2",
                files=(
                    "diffusion_models/krea2_raw_fp8_scaled.safetensors",
                    "vae/qwen_image_vae.safetensors",
                    "text_encoders/qwen3vl_4b_bf16.safetensors",
                ),
                targets=(
                    ("diffusion_model", "diffusion_models/krea2_raw_fp8_scaled.safetensors"),
                    ("vae", "vae/qwen_image_vae.safetensors"),
                    ("text_encoder_path", "text_encoders/qwen3vl_4b_bf16.safetensors"),
                ),
                note="bf16 and int8_convrot raw weights plus Krea-2-Turbo files are in the same repository. The preset placeholder names krea2_raw.safetensors as the diffusion path.",
            ),
        ),
        model_template={
            "type": "krea2",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "krea2"}],
            "dtype": "${dtype}",
            "diffusion_model_dtype": "${diffusion_model_dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="minimax_h3",
        name="MiniMax H3",
        model_type="minimax_h3",
        summary="MiniMax H3 text-to-video/audio and image training. Upstream currently supports T2I and T2VA for this model.",
        media_kind="video",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / MiniMax H3 fine-tune",
        dataset_hint="H3's VAE encodes chunks of 17 frames; upstream suggests frame_buckets [1, 34, 68, 102, 136]. Read upstream's MiniMax H3 notes before a real run.",
        tags=("Video", "T2VA / T2I", "LoRA", "Full fine-tune", "fp8 / int8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                help="ComfyUI-format H3 weights. int8 convrot is the upstream-recommended quantization.",
            ),
            _path(
                "vae",
                "Video VAE file",
                placeholder="/workspace/models/minimax_h3/minimax_h3_video_vae_fp16.safetensors",
            ),
            _path(
                "audio_vae",
                "Audio VAE file",
                placeholder="/workspace/models/minimax_h3/minimax_h3_audio_vae_fp32.safetensors",
                help="Required for H3's audio-video (T2VA) training path.",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-VL text encoder",
                placeholder="/workspace/models/minimax_h3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "timestep_sample_method",
                "Timestep sampling",
                ["uniform", "logit_normal"],
                "uniform",
            ),
            _number(
                "shift",
                "Video timestep shift",
                "8",
                help="Shift for video frames; the upstream example starts at 8.",
            ),
            _number(
                "image_shift",
                "Image timestep shift",
                "1",
                help="Shift for images in mixed training; 1 or slightly higher.",
            ),
            _number(
                "cfg",
                "CFG augmentation",
                "4",
                help="Preserves H3's distillation. Use CFG augmentation or merge_adapter, not both.",
            ),
            _path(
                "merge_adapter",
                "Training adapter (optional)",
                required=False,
                placeholder="/workspace/models/minimax_h3/minimax_h3_training_adapter.safetensors",
                help="Optional adapter merged before training. Do not combine with CFG augmentation.",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI H3 files",
                "Comfy-Org/MiniMax-H3",
                files=(
                    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    "vae/minimax_h3_video_vae_fp16.safetensors",
                    "vae/minimax_h3_audio_vae_fp32.safetensors",
                    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    ),
                    ("vae", "vae/minimax_h3_video_vae_fp16.safetensors"),
                    ("audio_vae", "vae/minimax_h3_audio_vae_fp32.safetensors"),
                    (
                        "text_encoder_path",
                        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    ),
                ),
                note="int8 convrot is upstream's recommended quantization; other pruned and bf16 variants are in the same repository.",
            ),
            _download(
                "Training adapter (optional)",
                "ostris/minimax_h3_training_adapter",
                files=("minimax_h3_training_adapter_v1.safetensors",),
                targets=(("merge_adapter", "minimax_h3_training_adapter_v1.safetensors"),),
                note="Use either CFG augmentation (the preset's cfg = 4 default) or a training adapter such as this one, not both.",
            ),
        ),
        model_template={
            "type": "minimax_h3",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "audio_vae": "${audio_vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "minimax"}],
            "dtype": "${dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift}",
            "image_shift": "${image_shift}",
            "cfg": "${cfg}",
            "merge_adapters": ["${merge_adapter?}"],
        },
        training_defaults=_base_training(
            warmup_steps=10,
            save_every_n_epochs=1,
            caching_batch_size=1,
            blocks_to_swap=48,
            activation_checkpointing="unsloth",
            compile=True,
        ),
        optimizer_defaults=_adamw_optimi(1e-4),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="qwen_image21",
        name="Qwen-Image-2.1",
        model_type="qwen_image21",
        summary="Qwen-Image-2.1 text-to-image training from ComfyUI diffusion, VAE and Qwen3-VL int8 weights.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Qwen-Image-2.1 fine-tune",
        dataset_hint="T2I only. Qwen-Image-2.1 is CFG-distilled: merge a de-distillation training adapter, or expect to use CFG at inference. Everything is ComfyUI format.",
        tags=("Image", "T2I only", "LoRA", "Full fine-tune", "fp8 / int8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/qwen_image21/qwen_image_2.1_int8_convrot.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/qwen_image21/qwen_image_2.1_vae_bf16.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-VL text encoder",
                placeholder="/workspace/models/qwen_image21/qwen3vl_8b_int8_convrot.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _path(
                "merge_adapter",
                "De-distillation adapter (optional)",
                required=False,
                placeholder="/workspace/models/qwen_image21/qwen_image_2.1_training_adapter.safetensors",
                help="Optional adapter merged before training. Upstream recommends one to preserve the distilled model.",
            ),
        ),
        downloads=(
            _download(
                "ComfyUI Qwen-Image-2.1 files",
                "Comfy-Org/Qwen-Image-2.1",
                files=(
                    "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                    "vae/qwen_image_2.1_vae_bf16.safetensors",
                    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                ),
                targets=(
                    ("diffusion_model", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"),
                    ("vae", "vae/qwen_image_2.1_vae_bf16.safetensors"),
                    ("text_encoder_path", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
                ),
                note="int8 convrot is the documented baseline; bf16 weights and other encoders are in the same repository.",
            ),
            _download(
                "De-distillation adapter (optional)",
                "ostris/qwen_image_2_turbo_training_adapter",
                files=("qwen_image_2_turbo_training_adapter_v1.safetensors",),
                targets=(("merge_adapter", "qwen_image_2_turbo_training_adapter_v1.safetensors"),),
                note="Upstream recommends a de-distillation adapter to preserve CFG-distilled behavior. Point merge_adapter at the downloaded file.",
            ),
        ),
        model_template={
            "type": "qwen_image21",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "qwen_image"}],
            "dtype": "${dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "merge_adapters": ["${merge_adapter?}"],
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="moss_image",
        name="MOSS-Image",
        model_type="moss_image",
        summary="MOSS-Image LoRA or full fine-tuning from ComfyUI diffusion, FLUX.2 VAE and Qwen3.5 text encoder files.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / MOSS-Image fine-tune",
        dataset_hint="Everything is ComfyUI format. int8 convrot diffusion/encoder weights are the documented baseline; shift 3 suits the FLUX.2 VAE.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8 / int8"),
        fields=(
            _path(
                "diffusion_model",
                "Diffusion model file",
                placeholder="/workspace/models/moss_image/moss_image_base_int8_convrot_attn.safetensors",
            ),
            _path(
                "vae",
                "VAE file",
                placeholder="/workspace/models/moss_image/flux2-vae.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Qwen3.5 text encoder",
                placeholder="/workspace/models/moss_image/qwen3.5_9b_int8_convrot.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
            _number("shift", "Timestep shift", "3"),
        ),
        downloads=(
            _download(
                "ComfyUI MOSS-Image files",
                "Comfy-Org/MOSS-Image",
                files=(
                    "diffusion_models/moss_image_base_int8_convrot.safetensors",
                    "vae/flux2-vae.safetensors",
                    "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "diffusion_models/moss_image_base_int8_convrot.safetensors",
                    ),
                    ("vae", "vae/flux2-vae.safetensors"),
                    ("text_encoder_path", "text_encoders/qwen3.5_9b_int8_convrot.safetensors"),
                ),
                note="The repository also hosts SFT and bf16 variants. The preset placeholder names moss_image_base_int8_convrot_attn.safetensors; pick the matching single file you download.",
            ),
        ),
        model_template={
            "type": "moss_image",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "moss_image"}],
            "dtype": "${dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "shift": "${shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="minimax_h3_image",
        name="MiniMax-H3-Image",
        model_type="minimax_h3",
        summary="MiniMax-H3-Image text-to-image training from ComfyUI weights, with the Undistill LoRA merged before training.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / MiniMax-H3-Image fine-tune",
        dataset_hint="T2I only. H3's shared VAE compresses heavily, so use at least 1024 px buckets. The Undistill training LoRA is required for this image model.",
        tags=("Image", "T2I only", "LoRA", "Full fine-tune", "fp8 / int8"),
        fields=(
            _path(
                "diffusion_model",
                "Image diffusion model file",
                placeholder="/workspace/models/minimax_h3/minimax_h3_image_pruned_int8_convrot.safetensors",
            ),
            _path(
                "vae",
                "H3 VAE file",
                placeholder="/workspace/models/minimax_h3/minimax_h3_video_vae_fp16.safetensors",
                help="The image and video H3 VAE variants share the encoder and latent space used for training.",
            ),
            _path(
                "text_encoder_path",
                "Qwen3-VL text encoder",
                placeholder="/workspace/models/minimax_h3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            ),
            _path(
                "merge_adapter",
                "Undistill training LoRA",
                placeholder="/workspace/models/minimax_h3/minimax_h3_image_undistill_lora.safetensors",
                help="Merged into the weights before training. Upstream's MiniMax-H3-Image-Undistill-LoRA is intended here.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "timestep_sample_method", "Timestep sampling", _TIMESTEP_METHODS, "logit_normal"
            ),
        ),
        downloads=(
            _download(
                "ComfyUI MiniMax-H3-Image files",
                "Comfy-Org/MiniMax-H3-Image",
                files=(
                    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                    "vae/minimax_h3_image_vae_fp16.safetensors",
                    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                ),
                targets=(
                    (
                        "diffusion_model",
                        "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                    ),
                    ("vae", "vae/minimax_h3_image_vae_fp16.safetensors"),
                    (
                        "text_encoder_path",
                        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    ),
                ),
                note="bf16 and nvfp4 variants are in the same repository; the video H3 VAE shares the training latent space.",
            ),
            _download(
                "Undistill training LoRA",
                "circlestone-labs/MiniMax-H3-Image-Undistill-Lora",
                files=("minimax_h3_image_undistill_lora.safetensors",),
                targets=(("merge_adapter", "minimax_h3_image_undistill_lora.safetensors"),),
                note="Required by this preset; merge_adapter is mandatory for MiniMax-H3-Image.",
            ),
        ),
        model_template={
            "type": "minimax_h3",
            "diffusion_model": "${diffusion_model}",
            "vae": "${vae}",
            "text_encoders": [{"path": "${text_encoder_path}", "type": "minimax"}],
            "dtype": "${dtype}",
            "timestep_sample_method": "${timestep_sample_method}",
            "merge_adapters": ["${merge_adapter}"],
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="cosmos",
        name="Cosmos",
        model_type="cosmos",
        summary="Tentative Cosmos text2world diffusion training from ComfyUI transformer, VAE and old T5 text encoder files.",
        media_kind="video",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="Cosmos expects fixed size_buckets rather than AR bucketing; add them in the dataset editor's Advanced dataset TOML overrides. Video needs full 121-frame clips.",
        tags=("Video", "LoRA only", "Experimental", "Large VRAM"),
        fields=(
            _path(
                "transformer_path",
                "Diffusion transformer file",
                placeholder="/workspace/models/cosmos/cosmos-1.0-diffusion-7b-text2world.pt",
            ),
            _path(
                "vae_path",
                "VAE file",
                placeholder="/workspace/models/cosmos/cosmos_cv8x8x8_1.0.safetensors",
            ),
            _path(
                "text_encoder_path",
                "Old T5 text encoder file",
                placeholder="/workspace/models/cosmos/oldt5_xxl_fp16.safetensors",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
        ),
        downloads=(
            _download(
                "Cosmos text2world diffusion model",
                "nvidia/Cosmos-1.0-Diffusion-7B-Text2World",
                files=("model.pt",),
                targets=(("transformer_path", "model.pt"),),
                note="Use the original model.pt transformer.",
            ),
            _download(
                "Cosmos VAE and old T5 encoder",
                "comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI",
                files=(
                    "vae/cosmos_cv8x8x8_1.0.safetensors",
                    "text_encoders/oldt5_xxl_fp16.safetensors",
                ),
                targets=(
                    ("vae_path", "vae/cosmos_cv8x8x8_1.0.safetensors"),
                    ("text_encoder_path", "text_encoders/oldt5_xxl_fp16.safetensors"),
                ),
                note="Old T5 XXL, not the T5 used by most other models.",
            ),
        ),
        model_template={
            "type": "cosmos",
            "transformer_path": "${transformer_path}",
            "vae_path": "${vae_path}",
            "text_encoder_path": "${text_encoder_path}",
            "dtype": "${dtype}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="hidream",
        name="HiDream",
        model_type="hidream",
        summary="HiDream-I1-Full image LoRA training with Llama-3.1-8B text features, 4-bit loading and an fp8 transformer.",
        media_kind="image",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="HiDream-I1-Full is the tested variant; use 1024 px or higher. Llama3 embeddings stay online (not cached); expect heavy VRAM without pipeline parallelism.",
        tags=("Image", "LoRA only", "fp8", "Llama3 4bit"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/HiDream-I1-Full",
            ),
            _path(
                "llama3_path",
                "Llama 3.1 8B Instruct folder",
                placeholder="/workspace/models/Meta-Llama-3.1-8B-Instruct",
            ),
            _select("llama3_4bit", "Load Llama3 in 4-bit", ["true", "false"], "true"),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["float8", "bfloat16", "float16", "float32"],
                "float8",
            ),
            _number(
                "max_llama3_sequence_length",
                "Max Llama3 sequence length",
                "128",
                help="128 matches upstream's inference default; 256 is untested but may help long captions.",
            ),
            _select("flux_shift", "Flux-style timestep shift", ["true", "false"], "false"),
        ),
        downloads=(
            _download(
                "HiDream-I1-Full Diffusers folder",
                "HiDream-ai/HiDream-I1-Full",
                targets=(("diffusers_path", ""),),
                note="Download the whole repository as diffusers_path. Only Full is tested upstream; Dev and Fast are distilled.",
            ),
            _download(
                "Llama 3.1 8B Instruct folder",
                "meta-llama/Llama-3.1-8B-Instruct",
                targets=(("llama3_path", ""),),
                note="Gated: accept the license on Hugging Face first and use HF_TOKEN. Download the whole folder as llama3_path.",
            ),
        ),
        model_template={
            "type": "hidream",
            "diffusers_path": "${diffusers_path}",
            "llama3_path": "${llama3_path}",
            "llama3_4bit": "${llama3_4bit}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "max_llama3_sequence_length": "${max_llama3_sequence_length}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="sd3",
        name="Stable Diffusion 3",
        model_type="sd3",
        summary="Stable Diffusion 3 LoRA training from a full Diffusers folder. Tested upstream with SD3.5 Medium and Large.",
        media_kind="image",
        supports_full_finetune=False,
        output_format="Diffusers LoRA (ComfyUI compatible)",
        dataset_hint="Point diffusers_path at the full SD3 / SD3.5 Diffusers folder. LoRA only; saved LoRAs work in ComfyUI.",
        tags=("Image", "LoRA only", "SD3.5"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/stable-diffusion-3.5-medium",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["bfloat16", "float8", "float16", "float32"],
                "bfloat16",
            ),
            _select("flux_shift", "Flux-style timestep shift", ["false", "true"], "false"),
        ),
        downloads=(
            _download(
                "SD3.5 Medium Diffusers folder",
                "stabilityai/stable-diffusion-3.5-medium",
                targets=(("diffusers_path", ""),),
                note="Also works with stabilityai/stable-diffusion-3.5-large or stabilityai/stable-diffusion-3-medium; point diffusers_path at the full Diffusers folder.",
            ),
        ),
        model_template={
            "type": "sd3",
            "diffusers_path": "${diffusers_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="cosmos_predict2",
        name="Cosmos-Predict2",
        model_type="cosmos_predict2",
        summary="Cosmos-Predict2 text-to-image LoRA or full fine-tuning from native transformer weights, Wan 2.1 VAE and the old T5 encoder.",
        media_kind="image",
        supports_full_finetune=True,
        output_format="ComfyUI LoRA / Cosmos-Predict2 fine-tune",
        dataset_hint="Only Predict2 text-to-image variants are supported. Use the Wan 2.1 VAE and old T5 model; prefer bf16 or float8_e5m2 because Predict2 is sensitive to quantization.",
        tags=("Image", "LoRA", "Full fine-tune", "fp8"),
        fields=(
            _path(
                "transformer_path",
                "Native diffusion model checkpoint",
                placeholder="/workspace/models/Cosmos-Predict2-2B-Text2Image/model.pt",
                help="The original Cosmos-Predict2 model.pt transformer, not a ComfyUI repack.",
            ),
            _path(
                "vae_path",
                "Wan 2.1 VAE file",
                placeholder="/workspace/models/wan/wan_2.1_vae.safetensors",
            ),
            _path(
                "t5_path",
                "Old T5 XXL text encoder",
                placeholder="/workspace/models/cosmos/oldt5_xxl_fp16.safetensors",
                help="The older T5 XXL weights used by Cosmos, not the standard T5 usually paired with other models.",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select(
                "transformer_dtype",
                "Transformer dtype",
                ["bfloat16", "float8_e5m2", "float16", "float8_e4m3fn"],
                "bfloat16",
                help="float8_e4m3fn is documented not to work well. Use float8_e5m2 for large models when you need fp8; avoid fp8 on the 2B model if possible.",
            ),
        ),
        downloads=(
            _download(
                "Cosmos-Predict2 Text2Image checkpoint",
                "nvidia/Cosmos-Predict2-2B-Text2Image",
                files=("model.pt",),
                targets=(("transformer_path", "model.pt"),),
                note="Also nvidia/Cosmos-Predict2-14B-Text2Image. Use the original model.pt transformer; T2I variants only.",
            ),
            _download(
                "Wan 2.1 VAE",
                "Comfy-Org/Wan-2.1",
                files=("split_files/vae/wan_2.1_vae.safetensors",),
                targets=(("vae_path", "split_files/vae/wan_2.1_vae.safetensors"),),
            ),
            _download(
                "Old T5 XXL text encoder",
                "comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI",
                files=("text_encoders/oldt5_xxl_fp16.safetensors",),
                targets=(("t5_path", "text_encoders/oldt5_xxl_fp16.safetensors"),),
                note="This is the older T5 XXL used by Cosmos, not the standard T5 paired with other models.",
            ),
        ),
        model_template={
            "type": "cosmos_predict2",
            "transformer_path": "${transformer_path}",
            "vae_path": "${vae_path}",
            "t5_path": "${t5_path}",
            "dtype": "${dtype}",
            "transformer_dtype": "${transformer_dtype}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
    Preset(
        id="omnigen2",
        name="OmniGen2",
        model_type="omnigen2",
        summary="OmniGen2 text-to-image LoRA training from the original Diffusers checkpoint directory.",
        media_kind="image",
        supports_full_finetune=False,
        output_format="ComfyUI LoRA",
        dataset_hint="Only t2i training (a single image and caption) is supported upstream. Point diffusers_path at the original OmniGen2 Diffusers folder.",
        tags=("Image", "T2I only", "LoRA only"),
        fields=(
            _path(
                "diffusers_path",
                "Diffusers model folder",
                placeholder="/workspace/models/OmniGen2",
            ),
            _select("dtype", "Base dtype", _DTYPES, "bfloat16"),
            _select("flux_shift", "Flux-style timestep shift", ["false", "true"], "false"),
        ),
        downloads=(
            _download(
                "Diffusers model folder",
                "OmniGen2/OmniGen2",
                targets=(("diffusers_path", ""),),
                note="Download the whole repository as diffusers_path; only T2I training is supported upstream.",
            ),
        ),
        model_template={
            "type": "omnigen2",
            "diffusers_path": "${diffusers_path}",
            "dtype": "${dtype}",
            "flux_shift": "${flux_shift}",
        },
        training_defaults=_base_training(),
        optimizer_defaults=_adamw_optimi(2e-5),
        adapter_defaults=_adapter(32),
    ),
)

_BY_ID = {preset.id: preset for preset in _PRESETS}


def list_presets() -> list[Preset]:
    return list(_PRESETS)


def get_preset(preset_id: str) -> Preset:
    preset = _BY_ID.get(preset_id)
    if preset is None:
        raise NotFoundError(f"Unknown preset '{preset_id}'")
    return preset


def has_preset(preset_id: str) -> bool:
    return preset_id in _BY_ID

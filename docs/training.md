# Training reference

The GUI renders upstream diffusion-pipe configs; it does not patch or reimplement the trainer. This page explains what the generator writes and where the curated defaults come from. Upstream is the source of truth for exact runtime behaviour.

## Curated presets

Curated presets mirror **all 30 entries** in upstream's `docs/supported_models.md` at commit `fa36dccb1c5cd0b9f70303a63d1670809b1fff2c` (2026-12-10). Check upstream release notes when using a newer checkout or a model marked tentative/experimental. Unknown or newly added options belong in **Advanced TOML overrides**.

| Preset | Model values exposed | LoRA | Full fine-tune | Output format (upstream) |
|---|---|:-:|:-:|---|
| SDXL | `checkpoint_path`, `dtype`, `unet_lr`, `text_encoder_1_lr`, `text_encoder_2_lr` | Yes, rank 16 | Yes | Kohya LoRA / original SDXL checkpoint |
| FLUX.1 | `diffusers_path`, `dtype`, `transformer_dtype` (float8 default), `flux_shift` | Yes, rank 32 | Yes | Diffusers LoRA / FLUX.1 fine-tune |
| LTX-Video | `diffusers_path`, optional `single_file_path`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | No | ComfyUI LoRA |
| HunyuanVideo | `transformer_path`, `vae_path`, `llm_path`, `clip_path`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | No | Diffusers-style LoRA |
| Cosmos | `transformer_path`, `vae_path`, `text_encoder_path`, `dtype` | Yes, rank 32 | No | ComfyUI LoRA (tentative upstream support) |
| Lumina Image 2.0 | `transformer_path`, `llm_path`, `vae_path`, `dtype`, `lumina_shift` | Yes, rank 32 | Yes | ComfyUI LoRA / Lumina fine-tune |
| Wan 2.1 | `ckpt_path`, optional `transformer_path`, optional `llm_path`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / Wan fine-tune |
| Chroma | `diffusers_path`, `transformer_path`, `dtype`, `transformer_dtype`, `flux_shift` | Yes, rank 32 | Yes | ComfyUI LoRA / Chroma fine-tune |
| HiDream | `diffusers_path`, `llama3_path`, `llama3_4bit`, `dtype`, `transformer_dtype`, `max_llama3_sequence_length`, `flux_shift` | Yes, rank 32 | No | ComfyUI LoRA |
| Stable Diffusion 3 | `diffusers_path`, `dtype`, `transformer_dtype`, `flux_shift` | Yes, rank 32 | No | Diffusers LoRA (ComfyUI compatible) |
| Cosmos-Predict2 | `transformer_path`, `vae_path`, `t5_path`, `dtype`, `transformer_dtype` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| OmniGen2 | `diffusers_path`, `dtype`, `flux_shift` | Yes, rank 32 | No | ComfyUI LoRA |
| Flux Kontext | `diffusers_path`, optional `transformer_path`, `dtype`, `transformer_dtype`, `flux_shift` | Yes, rank 32 | Yes | Diffusers LoRA / fine-tune |
| Wan 2.2 | `ckpt_path`, `transformer_path`, optional `llm_path`, `min_t`, `max_t`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / Wan 2.2 fine-tune |
| Qwen-Image | `diffusers_path`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / Qwen-Image fine-tune |
| Qwen-Image-Edit | `diffusers_path`, optional `transformer_path`, `dtype`, `transformer_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / Qwen-Image-Edit fine-tune |
| HunyuanImage-2.1 | `transformer_path`, `vae_path`, `text_encoder_path`, `byt5_path`, `dtype`, `transformer_dtype` | Yes, rank 32 | Yes | ComfyUI LoRA / HunyuanImage fine-tune |
| AuraFlow | `transformer_path`, `text_encoder_path`, `vae_path`, `dtype`, `transformer_dtype`, `timestep_sample_method`, `max_sequence_length` | Yes, rank 32 | No | Diffusers-format LoRA |
| Z-Image | `diffusion_model`, `vae`, `text_encoder_path`, optional `merge_adapter`, `dtype`, `diffusion_model_dtype` | Yes, rank 32 | Yes | ComfyUI LoRA / Z-Image fine-tune |
| HunyuanVideo-1.5 | `diffusion_model`, `vae`, `text_encoder_path`, `byt5_path`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method`, optional `shift` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| FLUX.2 (Dev & Klein) | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / FLUX.2 fine-tune |
| Anima | `transformer_path`, `vae_path`, `llm_path`, `dtype`, `llm_adapter_lr` | Yes, rank 32 | Yes | ComfyUI LoRA / Anima fine-tune |
| Ernie-Image | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method`, `shift` | Yes, rank 32 | No* | ComfyUI LoRA |
| LTX 2.3 | `diffusion_model`, `text_encoder`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method`, `shift` | Yes, rank 32 | No | ComfyUI LoRA |
| Ideogram4 | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method`, `shift` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| Krea 2 | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `diffusion_model_dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| MiniMax H3 | `diffusion_model`, `vae`, `audio_vae`, `text_encoder_path`, `dtype`, `timestep_sample_method`, `shift`, `image_shift`, `cfg`, optional `merge_adapter` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| Qwen-Image-2.1 | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `timestep_sample_method`, optional `merge_adapter` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| MOSS-Image | `diffusion_model`, `vae`, `text_encoder_path`, `dtype`, `timestep_sample_method`, `shift` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |
| MiniMax-H3-Image | `diffusion_model`, `vae`, `text_encoder_path`, `merge_adapter`, `dtype`, `timestep_sample_method` | Yes, rank 32 | Yes | ComfyUI LoRA / fine-tune |

`*` Upstream's pinned summary table does not list Ernie-Image; this app exposes it as LoRA-only rather than guessing full fine-tune support. `T2I` = text-to-image, `T2V` = text-to-video, `I2V` = image-to-video, `T2VA` = text-to-video-plus-audio.

Path fields accept absolute paths or paths relative to the diffusion-pipe checkout. Required path existence is checked when the real runtime is ready; the demo runtime skips existence checks so demo workspaces do not need model weights. Relative paths resolve against the configured checkout directory.

Model-specific notes from upstream:

- **SDXL** trains text encoders and does not cache their embeddings. Full fine-tuning needs substantial VRAM; use pipeline stages across multiple GPUs when needed.
- **FLUX.1 / Chroma** write `transformer_dtype = "float8"` by default. Override with the form select if you need bf16.
- **Qwen-Image** defaults to Automagic (only `type` and `weight_decay` are written), `blocks_to_swap = 8`, `caching_batch_size = 8`, and `gradient_accumulation_steps = 4`.
- **Z-Image** writes `text_encoders = [{path = "...", type = "lumina2"}]`; when the optional Turbo adapter is provided it becomes `merge_adapters = ["..."]`. The key is omitted when the field is empty.
- **FLUX.2** writes `text_encoders = [{path = "...", type = "flux2"}]`, `shift = 3` and the chosen sampling method.
- **Wan 2.1** uses `model.type = "wan"`. Optional `transformer_path` and `llm_path` let you load ComfyUI/Kijai files while `ckpt_path` still supplies the VAE/configs. For i2v training, use videos only and keep `video_clip_mode = "single_beginning"` unless you have a reason to change it.
- **Wan 2.2** also uses `model.type = "wan"` but exposes `transformer_path`, `min_t` and `max_t`. A14B has independent low-noise and high-noise experts: the low-noise expert uses `min_t = 0.0, max_t = 0.875` for T2V (0.9 for I2V); the high-noise expert uses `min_t = 0.875` (0.9 for I2V), `max_t = 1.0`. Point `transformer_path` at the chosen expert subfolder or ComfyUI expert file.
- **HiDream** is LoRA-only upstream. The tested variant is HiDream-I1-Full, 1024 px or larger. `llama3_4bit = true` by default; Llama3 embeddings are computed online and not cached. The pinned upstream dtype map does not actually accept `nf4`, so this form offers float8/bf16/fp16/fp32 transformer dtypes. Heavy VRAM is expected without multi-GPU pipeline parallelism.
- **Stable Diffusion 3 / Cosmos-Predict2 / OmniGen2** follow the upstream examples: full Diffusers folder for SD3, native `model.pt` + Wan 2.1 VAE + old T5 for Predict2 (prefer `bfloat16` or `float8_e5m2`; `float8_e4m3fn` is documented as unsuitable), original Diffusers directory for OmniGen2 (t2i only).
- **Flux Kontext / Qwen-Image-Edit** share their base model types (`flux` / `qwen_image`). A standard image+caption dataset trains t2i. Upstream edit training needs target folders with a per-directory `control_path` pointing at same-named control images. The managed dataset editor does not yet expose `control_path`; only the model configs and standard t2i datasets are covered here.
- **HunyuanImage-2.1 / HunyuanVideo-1.5** use ComfyUI diffusion/VAE and dual text-encoder files. HunyuanVideo-1.5 writes `text_encoders = [{paths = [qwen, byt5], type = "hunyuan_video_15"}]`; its optional `shift` is omitted when empty so upstream's default 1 applies.
- **HunyuanImage-2.1** compresses latents more than common image DiTs: 1024 px here costs roughly the same compute as 512 px on FLUX/Qwen/Lumina. 1024 or higher suits fine details.
- **AuraFlow** exposes `max_sequence_length` (default 768 for Pony-V7; use 256 for base AuraFlow). **Anima** defaults `llm_adapter_lr` to 0 (diffusion LoRA only); set it above 0 to train the LLM adapter. Its optimizer starts at a lower LR than other models.
- **HunyuanVideo-1.5 / LTX 2.3** are video models. LTX 2.3 supports only T2I/T2V without audio for now; its upstream maximum `blocks_to_swap` is 46, which may just fit a low-rank/low-resolution LoRA on 24 GB.
- **Ernie-Image** writes `text_encoders = [{path = "...", type = "flux2"}]` with a FLUX.2 VAE and shift 3. Upstream's pinned summary table omits an Ernie-Image row, so this app conservatively exposes LoRA-only.
- **Ideogram4 / Krea 2 / MOSS-Image** write FLUX.2-style `text_encoders` tables with type `ideogram4`, `krea2` or `moss_image` respectively. All three support LoRA and full fine-tuning per the upstream table; ComfyUI files only.
- **MiniMax H3** writes an `audio_vae`, `text_encoders = [{path = ..., type = "minimax"}]`, `shift = 8`, `image_shift = 1` and `cfg = 4`. CFG augmentation preserves distillation; use either `cfg` or a training adapter, not both. Upstream's 24 GB example uses `activation_checkpointing = "unsloth"`, `blocks_to_swap = 48` and `compile = true`, which are the preset defaults. Block swapping requires LoRA; clear it in the form if you switch to full fine-tuning.
- **MiniMax-H3-Image** uses `model.type = "minimax_h3"` with only the image-relevant fields plus a required `merge_adapters` from the Undistill training LoRA. T2I only; aim for 1024 px or higher because H3's shared VAE compresses more.
- **Qwen-Image-2.1** uses `model.type = "qwen_image21"` with `text_encoders = [{path = ..., type = "qwen_image"}]`. T2I only. It is CFG-distilled: supply a de-distillation adapter via `merge_adapter`, or expect to use CFG at inference. Diffusion weights are typically already int8_convrot ComfyUI files.

## Form sections and emitted TOML

For an SDXL LoRA in demo mode, a minimal generated config looks like this (paths abbreviated; `tomli-w` may wrap arrays across lines):

```toml
output_dir = "/workspace/training_runs/sdxl-nocturne"
dataset = "/workspace/.diffusion-pipe-gui/jobs/<job-id>/dataset.toml"
epochs = 12
micro_batch_size_per_gpu = 1
pipeline_stages = 1
gradient_accumulation_steps = 1
gradient_clipping = 1.0
warmup_steps = 100
lr_scheduler = "constant"
partition_method = "parameters"
activation_checkpointing = true
save_every_n_epochs = 2
checkpoint_every_n_minutes = 120
save_dtype = "bfloat16"
caching_batch_size = 4
steps_per_print = 1
logging_steps = 1
compile = false

[model]
type = "sdxl"
checkpoint_path = "/workspace/models/sdxl-base-1.0.safetensors"
dtype = "bfloat16"
unet_lr = 4e-05
text_encoder_1_lr = 2e-05
text_encoder_2_lr = 2e-05

[adapter]
type = "lora"
rank = 16
dtype = "bfloat16"
dropout = 0.0

[optimizer]
type = "adamw_optimi"
lr = 4e-05
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-08
```

Important points:

- **Full fine-tune** removes the `[adapter]` table entirely. Saving/eval keys are unaffected. The full-fine-tune option is disabled for presets where upstream only documents LoRA (HunyuanVideo, LTX-Video).
- **Optimizer** choices are `adamw_optimi`, `AdamW8bitKahan`, `automagic`, `Prodigy`, `AdamW8bit`, `adamw`. `AdamW8bitKahan` also gets `stabilize = false`; gradient release is available only for it and requires `pipeline_stages == num_gpus` (data-parallel size 1). Automagic omits learning rate and betas.
- **Parallelism**: `launch.num_gpus` is the `--num_gpus` value passed to DeepSpeed; `training.pipeline_stages` is written to the config and must divide the GPU count. `blocks_to_swap > 0` requires LoRA and `pipeline_stages = 1` (upstream restriction). `gradient_release` requires all GPUs in one pipeline (`pipeline_stages = num_gpus`).
- **LR schedulers**: constant, linear, cosine. `warmup_steps` precedes the chosen schedule.
- **Caching flags** `--cache_only`, `--regenerate_cache`, `--trust_cache` are part of the command preview; `--cache_only` performs cache preparation and exits; `--trust_cache` skips dataset fingerprint checks for large stable datasets; `--regenerate_cache` rebuilds cached tensors after files or latent scaling change.
- **Checkpoint behavior**: Start a new run, Resume the latest checkpoint, or Resume a specific checkpoint folder. The preview checks that the output folder contains a run folder (latest) or a matching subfolder (specific). Resuming uses the config on the command line, so the job snapshot must match the original training setup. The backend appends `--resume_from_checkpoint` or `--resume_from_checkpoint=<folder>`.
- **Saving**: `save_every_n_epochs` and `checkpoint_every_n_minutes` are always written (upstream requires a save cadence and uses the minute timer for resumable state). `save_dtype` accepts bfloat16/float16/float32. Training state and model weights are saved by upstream into the timestamped run folder and listed under Outputs.
- `logging_steps` mirrors Steps per print; `steps_per_print` is also passed for DeepSpeed console output.

## Command line

Real runtime:

```text
/path/to/diffusion-pipe/.venv/bin/deepspeed --num_gpus 1 /path/to/diffusion-pipe/train.py \
  --deepspeed --config /workspace/.diffusion-pipe-gui/jobs/<job-id>/train.toml \
  [--cache_only] [--regenerate_cache] [--trust_cache] \
  [--resume_from_checkpoint[=<folder>]] --master_port 29500
```

The command preview uses `<job-id>` for job-specific paths; once queued, the job's exact argv and command are stored and shown under Training config. Training subprocesses run with cwd at the diffusion-pipe checkout (real) or app data root (demo), inherit `HF_TOKEN` for gated models, and never receive the GUI password.

## Dataset generation

Each managed folder becomes a `[[directory]]` entry with its absolute path and `num_repeats`:

```toml
resolutions = [768, 1024]
enable_ar_bucket = true
min_ar = 0.5
max_ar = 2.0
num_ar_buckets = 9
frame_buckets = [1]
skip_empty_caption = true
caption_prefix = "nocturne, "
cache_shuffle_num = 4
cache_shuffle_delimiter = ", "

[[directory]]
path = "/workspace/datasets/library/<dataset-id>/<folder-id>"
num_repeats = 2
```

Semantics to remember:

- `resolutions` are square side lengths representing pixel areas, not a single output size. Upstream groups images into aspect-ratio buckets and resizes each image to every listed area, effectively duplicating training examples per area.
- Buckets are derived from `min_ar`, `max_ar`, `num_ar_buckets` (log-spaced) unless you add explicit `ar_buckets` via TOML overrides.
- `frame_buckets` must be strictly increasing whole numbers starting at `1`; `1` keeps still images trainable. Video models typically use `[1, 33]` or longer when VRAM allows. Upstream assigns each video to the longest frame bucket it fits and drops videos shorter than the smallest non-image bucket.
- Captions are paired by filename stem (`portrait.png` ↔ `portrait.txt`). Missing or empty captions: if `skip_empty_caption = true` they are skipped; otherwise training uses an empty caption. The UI readiness panel warns about uncaptioned/empty files.
- `caption_prefix` is prepended after optional tag shuffling (cache_shuffle_num > 0). Shuffle delimiter defaults to `", "`.
- **Advanced dataset TOML overrides** (in the dataset editor's Settings tab) are top-level TOML keys merged after the fields above. They exist for model-specific needs that the generic form does not cover. For example, Cosmos requires fixed size buckets:

  ```toml
  resolutions = [960]
  size_buckets = [[960, 960, 1], [960, 704, 1], [704, 960, 1], [1280, 704, 1], [704, 1280, 1]]
  ```

  Override keys containing `directory`, `path` or `dir` are rejected so managed target folders, cache locations and other write paths stay under the workspace. Invalid TOML is rejected with `422` before anything is saved.
- Per-directory options such as a different resolution per folder, `control_path` for Flux Kontext/Qwen-Image-Edit/FLUX.2 edit datasets, audio or mask paths are not exposed in the dataset editor. They are upstream-level features outside the current managed dataset form.

The dataset snapshot file is written beside the training snapshot in the job folder and copied by upstream into the run directory. Changing the dataset later does not change queued runs.

## Advanced TOML overrides

Overrides are parsed with TOML, validated for forbidden keys, then **deep-merged after** the form-generated values. Tables merge recursively; arrays and scalars replace the form value. They are shown in the final preview and included in `train.toml`.

Allowed examples:

```toml
pseudo_huber_c = 0.5
min_snr_gamma = 5.0

[model]
min_t = 0.0
max_t = 0.875
transformer_path = "/workspace/models/wan-low-noise"

[optimizer]
beta2_half_life = 1000
```

The override text must not contain:

- top-level `output_dir`, `dataset`, `adapter` or `monitoring`;
- `model.type`;
- any key whose name contains `api_key`, `token`, `secret` or `password` anywhere in the document.

Secrets are therefore rejected even though upstream supports W&B fields; this version does not offer W&B monitoring. Logging to TensorBoard still happens inside the upstream run folder, and the collected files can be downloaded from the job.

## Preset defaults and real-run expectations

Defaults are starting points, not guarantees. VRAM depends on the base model, rank, sequence/frame buckets, resolution, optimizer, quantization, block swapping and pipeline setup. Warnings in upstream docs matter:

- Native Windows DeepSpeed training is not supported; use WSL 2, Linux or Docker.
- Some models require Flash Attention; the Docker/local installer leaves it optional because it compiles against PyTorch and GPU architecture.
- Full fine-tuning is documented only for some families and needs much more VRAM and disk.
- Upstream occasionally changes latent caching or model loading; regenerate caches after updating if its release notes ask you to.
- Model downloads, licenses and gated-repository access are your responsibility. A job with missing files fails visibly with the upstream traceback in the Live log; the GUI never fabricates success for real runs.

When a real run fails, inspect the Live log end, check the job's Training config, and confirm the runtime in Settings/Deploy. The included simulation exists to validate the application flow without a GPU; it cannot validate numerical training or model quality.

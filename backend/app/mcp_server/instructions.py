"""Workflow guide sent to MCP clients in the initialize result."""

INSTRUCTIONS = """\
Diffusion Pipe GUI configures and runs tdrussell/diffusion-pipe training for \
SDXL, FLUX, Qwen-Image, Wan, LTX and other supported models on one machine. Every \
tool wraps one REST route of the web UI, so the same validation, workspace limits \
and queue rules apply. Tools return compact JSON.

Typical workflow
1. get_overview: runtime readiness (runtime.ready), active job, queued jobs, \
active model downloads, HF token status and optionally resources.
2. Models: list_download_catalog (preset download status), \
start_model_download(preset_id), then get_download(download_id, wait_seconds=50) \
until status is completed. Gated models need set_hf_token(hf_token=...) first, \
or HF_TOKEN configured by the user.
3. Datasets: list_datasets, create_dataset(name) (it starts with an images \
folder), add_dataset_folder for more folders, upload_dataset_media per file with \
base64 and an optional caption, list_dataset_media(only_missing_captions=true) \
to find gaps, set_captions to write .txt captions, and export_dataset_toml to \
inspect the rendered config. Use the REST upload route in docs/api.md for large \
files or batches.
4. get_preset(preset_id) (ids come from list_presets): it returns fields, \
training/optimizer/adapter defaults, download_paths, a request_template and \
missing_required. Fill in name, dataset_id, output_folder and model values.
5. preview_training with those fields. It writes nothing. Fix every entry in \
errors and review warnings, then submit_training_job.
6. start_next_job: the queue never auto-starts. It starts the oldest queued job \
(queue_position 0). Call wait_for_job (long-poll) and get_job_logs to follow it; \
call start_next_job again for the next queued job.
7. list_job_artifacts for output files and download URLs; get_job_config for the \
rendered train.toml, dataset.toml and command.

Rules
- submit_training_job snapshots the configs and creates a queued job only. No \
job starts automatically, and finishing or cancelling one job never starts the next.
- Training requests are structured. model maps the preset's field keys to \
strings; training, adapter, optimizer and launch are objects using the keys in \
get_preset's request_template. Omitted values use preset defaults. Use \
overrides_toml only for advanced upstream options.
- output_folder is relative to the workspace and must stay out of managed \
dataset and app-data folders. Model paths follow get_preset's download_paths or \
your own readable locations. Datasets are managed under the workspace. Jobs \
snapshot their rendered configs, not media files, so do not change media, \
captions or folders of a dataset while a job using it is queued or running.
- Long operations run in the background. Poll with get_download and wait_for_job \
instead of tight loops. Waits are bounded (at most 55 seconds); call the tool \
again to keep waiting.
- Lists are capped and include total/returned/next_offset. When next_offset is \
not null, call again with offset=next_offset.
- HTTP 404 means a wrong id: call the matching list_* or get_* tool. HTTP 422 \
lists validation errors; 409 is a state conflict such as starting a job while \
another is running or cancelling a finished job.
- set_hf_token stores or clears the Hugging Face token. The value is never \
returned or logged, is persisted in app data, and passes through the AI \
conversation; prefer the HF_TOKEN environment variable for shared deployments.
"""

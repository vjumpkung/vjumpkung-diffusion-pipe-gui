export type Page = 'training' | 'datasets' | 'jobs' | 'deploy' | 'downloads' | 'settings' | 'about'

export type StreamStatus = 'idle' | 'loading' | 'success' | 'error'

export interface AuthStatus {
    required: boolean
    authenticated: boolean
}

export type RuntimeMode = 'deepspeed' | 'demo'

export interface RuntimeInfo {
    mode: RuntimeMode
    ready: boolean
    problem: string | null
    hint: string | null
    dp_dir: string
    train_script: string
    python_executable: string
    launcher: string
    working_dir: string
    upstream_commit: string | null
    platform: string
    description: string
}

export interface SystemPaths {
    workspace: string
    data: string
    jobs: string
    datasets: string
    training_runs: string
}

export interface SystemLimits {
    max_upload_bytes: number
}

export interface UpstreamInfo {
    repo_url: string
    reference_commit: string
    installed_commit: string | null
}

export type HFTokenSource = 'settings' | 'environment' | 'none'

export interface HFTokenStatus {
    configured: boolean
    source: HFTokenSource
}

export interface SystemStatus {
    version: string
    runtime: RuntimeInfo
    paths: SystemPaths
    limits: SystemLimits
    upstream: UpstreamInfo
    auth_required: boolean
    authenticated: boolean
    hf_token_configured: boolean
    hf_token_source: HFTokenSource
}

export interface GpuSample {
    index: number
    name: string
    utilization_percent: number
    memory_used_bytes: number
    memory_total_bytes: number
    temperature_c: number | null
}

export interface SystemSnapshot {
    captured_at: string
    cpu_percent: number
    cpu_logical_cores: number
    cpu_physical_cores: number | null
    ram_total_bytes: number
    ram_used_bytes: number
    gpus: GpuSample[]
    gpu_error: string | null
}

export interface ResourcesResponse {
    resources: SystemSnapshot
}

export interface RuntimeResponse {
    runtime: RuntimeInfo
}

export interface ModelField {
    key: string
    label: string
    kind: 'path' | 'select' | 'number'
    required: boolean
    placeholder: string
    help: string
    default: string | null
    options: string[]
    minimum?: number | null
}

export interface ModelDownload {
    label: string
    repo: string
    files: string[]
    targets: DownloadTarget[]
    auto_download: boolean
    note: string
}

export interface DownloadTarget {
    field: string
    path: string
}

export interface ModelPathDefault {
    field: string
    path: string
}

export interface TrainingDefaults {
    epochs: number
    max_steps: number | null
    micro_batch_size_per_gpu: number
    pipeline_stages: number
    gradient_accumulation_steps: number
    gradient_clipping: number
    warmup_steps: number
    lr_scheduler: string
    blocks_to_swap: number | null
    activation_checkpointing: string
    save_every_n_epochs: number
    checkpoint_every_n_minutes: number
    save_dtype: string
    caching_batch_size: number
    steps_per_print: number
    compile: boolean
    video_clip_mode: string
}

export interface OptimizerDefaults {
    type: string
    lr: number | null
    betas: number[] | null
    weight_decay: number
    eps: number | null
    gradient_release: boolean
}

export interface AdapterDefaults {
    type: 'lora'
    rank: number
    dtype: string
    dropout: number
}

export interface Preset {
    id: string
    name: string
    model_type: string
    summary: string
    media_kind: 'image' | 'video'
    supports_lora: boolean
    supports_full_finetune: boolean
    output_format: string
    dataset_hint: string
    tags: string[]
    fields: ModelField[]
    downloads: ModelDownload[]
    download_paths: ModelPathDefault[]
    training_defaults: TrainingDefaults
    optimizer_defaults: OptimizerDefaults
    adapter_defaults: AdapterDefaults
}

export interface PresetsResponse {
    presets: Preset[]
}

export interface DatasetOptions {
    resolutions: number[]
    enable_ar_bucket: boolean
    min_ar: number
    max_ar: number
    num_ar_buckets: number
    frame_buckets: number[]
    skip_empty_caption: boolean
    caption_prefix: string
    cache_shuffle_num: number
    cache_shuffle_delimiter: string
    advanced_toml: string
}

export interface MediaFile {
    media_name: string
    stem: string
    kind: 'image' | 'video'
    size: number
    caption: string | null
    has_caption: boolean
}

export interface DatasetFolder {
    id: string
    name: string
    num_repeats: number
    path: string
    media: MediaFile[]
    media_count: number
    captioned_count: number
}

export interface Dataset {
    id: string
    name: string
    description: string
    options: DatasetOptions
    folders: DatasetFolder[]
    media_count: number
    captioned_count: number
    image_count: number
    video_count: number
    created_at: string
    updated_at: string
}

export interface DatasetSummary {
    id: string
    name: string
    description: string
    resolutions: number[]
    folders: number
    media: number
    captioned: number
    images: number
    videos: number
    created_at: string
    updated_at: string
}

export interface DatasetListResponse {
    datasets: DatasetSummary[]
}

export interface DatasetTomlResponse {
    dataset_id: string
    toml: string
}

export interface TrainingValues {
    epochs: number | null
    max_steps: number | null
    micro_batch_size_per_gpu: number | null
    pipeline_stages: number | null
    gradient_accumulation_steps: number | null
    gradient_clipping: number | null
    warmup_steps: number | null
    lr_scheduler: string | null
    blocks_to_swap: number | null
    activation_checkpointing: string | null
    save_every_n_epochs: number | null
    checkpoint_every_n_minutes: number | null
    save_dtype: string | null
    caching_batch_size: number | null
    steps_per_print: number | null
    compile: boolean | null
    video_clip_mode: string | null
}

export interface AdapterValues {
    rank: number | null
    dtype: string | null
    dropout: number | null
}

export interface OptimizerValues {
    type: string | null
    lr: number | null
    betas: string | null
    weight_decay: number | null
    eps: number | null
    gradient_release: boolean | null
}

export type ResumeMode = 'none' | 'latest' | 'specific'

export interface LaunchValues {
    num_gpus: number | null
    cache_only: boolean | null
    regenerate_cache: boolean | null
    trust_cache: boolean | null
    resume_mode: string | null
    checkpoint_name: string | null
    master_port: number | null
}

export interface TrainingDraft {
    name: string
    preset_id: string
    adapter_mode: 'lora' | 'full'
    output_folder: string
    dataset_id: string
    model: Record<string, string>
    training: TrainingValues
    adapter: AdapterValues
    optimizer: OptimizerValues
    launch: LaunchValues
    overrides_toml: string
}

export interface LaunchOptions {
    num_gpus: number
    cache_only: boolean
    regenerate_cache: boolean
    trust_cache: boolean
    resume_mode: ResumeMode
    checkpoint_name: string | null
    master_port: number
}

export interface ValidationIssue {
    field: string
    message: string
    severity: 'error' | 'warning' | 'info'
}

export interface ReadinessCheck {
    id: string
    label: string
    ok: boolean
    detail: string | null
}

export interface TrainingPreview {
    valid: boolean
    errors: ValidationIssue[]
    warnings: ValidationIssue[]
    checks: ReadinessCheck[]
    runtime: RuntimeInfo
    preset_id: string
    preset_name: string
    model_type: string
    output_dir: string | null
    dataset_name: string
    dataset_media_count: number
    dataset_toml: string | null
    config_toml: string | null
    argv: string[]
    command: string | null
    launch: LaunchOptions
}

export type JobStatusKind =
    'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'

export interface JobProgress {
    step: number | null
    max_steps: number | null
    epoch: number | null
    total_epochs: number | null
    loss: number | null
}

export interface Job {
    id: string
    name: string
    preset_id: string
    preset_name: string
    model_type: string
    adapter_mode: 'lora' | 'full'
    dataset_id: string
    dataset_name: string
    output_folder: string
    output_dir: string
    config_toml: string
    dataset_toml: string
    launch: LaunchOptions
    argv: string[]
    command: string
    runtime_mode: RuntimeMode
    status: JobStatusKind
    created_at: string
    started_at: string | null
    finished_at: string | null
    error: string | null
    returncode: number | null
    pid: number | null
    run_dir: string | null
    progress: JobProgress
    cancel_requested: boolean
}

export interface JobListResponse {
    jobs: Job[]
}

export interface QueueStartResponse {
    job: Job
}

export interface RetryResponse {
    job: Job
}

export interface LogChunk {
    content: string
    next_offset: number
    total_size: number
    reset: boolean
}

export interface OutputFile {
    path: string
    name: string
    size: number
    modified_at: string
    kind: 'config' | 'checkpoint' | 'adapter' | 'other'
    download_url: string
}

export interface OutputListing {
    job_id: string
    run_dir: string | null
    output_dir: string
    files: OutputFile[]
    total_size: number
    count: number
    available: boolean
}

export type DownloadTaskStatus = 'queued' | 'running' | 'completed' | 'failed'

export interface DownloadTask {
    id: string
    preset_id: string
    preset_name: string
    status: DownloadTaskStatus
    destination: string
    downloaded_bytes: number
    total_bytes: number | null
    files_downloaded: number
    files_total: number
    current_file: string | null
    error: string | null
    created_at: string
    started_at: string | null
    finished_at: string | null
}

export interface PresetDownloadStatus {
    preset_id: string
    downloaded: boolean
    files_total: number
    files_existing: number
    destination: string
}

export interface DownloadsOverview {
    tasks: DownloadTask[]
    presets: PresetDownloadStatus[]
}

export interface DownloadStartResponse {
    task: DownloadTask
}

export interface ApiErrorBody {
    detail?: unknown
    errors?: ValidationIssue[]
    field?: string
}

import { api, ApiError, errorMessage } from '@/api/client'
import { queryKeys, useDatasets, useJobs, usePresets, useSystemStatus } from '@/api/hooks'
import type {
    Job,
    OptimizerValues,
    Preset,
    QueueStartResponse,
    TrainingDraft,
    TrainingPreview,
    TrainingValues,
    ValidationIssue
} from '@/api/types'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import { EmptyState } from '@/components/ui/EmptyState'
import {
    FieldFrame,
    NumericField,
    SegmentedField,
    SelectField,
    SwitchField,
    TextAreaField,
    TextField,
    type SelectOption
} from '@/components/ui/Field'
import { PageHeader } from '@/components/ui/PageHeader'
import { useDebouncedValue } from '@/hooks/useDebouncedValue'
import { cx, pluralize } from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useTrainingStore } from '@/store/trainingStore'
import { useUiStore } from '@/store/uiStore'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
    ArrowRight,
    CircleAlert,
    CircleCheck,
    Info,
    Layers,
    Play,
    Plus,
    RotateCcw
} from 'lucide-react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'

const optimizerOptions: SelectOption[] = [
    { value: 'adamw_optimi', label: 'AdamW (optimi) — recommended default' },
    { value: 'AdamW8bitKahan', label: 'AdamW 8-bit Kahan — lower VRAM' },
    { value: 'automagic', label: 'Automagic — automatic learning rate' },
    { value: 'Prodigy', label: 'Prodigy — automatic learning rate' },
    { value: 'AdamW8bit', label: 'AdamW 8-bit — bitsandbytes' },
    { value: 'adamw', label: 'AdamW — PyTorch' }
]
const lrSchedulerOptions: SelectOption[] = [
    { value: 'constant', label: 'Constant' },
    { value: 'linear', label: 'Linear decay' },
    { value: 'cosine', label: 'Cosine decay' }
]
const activationOptions: SelectOption[] = [
    { value: 'true', label: 'Enabled' },
    { value: 'false', label: 'Disabled' },
    { value: 'unsloth', label: 'Unsloth (lowest VRAM)' }
]
const saveDtypeOptions: SelectOption[] = [
    { value: 'bfloat16', label: 'bfloat16' },
    { value: 'float16', label: 'float16' },
    { value: 'float32', label: 'float32' }
]
const resumeOptions: SelectOption[] = [
    { value: 'none', label: 'Start a new run' },
    { value: 'latest', label: 'Resume the latest checkpoint' },
    { value: 'specific', label: 'Resume a specific checkpoint' }
]
const videoClipOptions: SelectOption[] = [
    { value: 'single_beginning', label: 'Single clip from the beginning' },
    { value: 'single_middle', label: 'Single clip from the middle' }
]
const tagTones = ['tag-yellow', 'tag-cyan', 'tag-pink']
type PreviewTab = 'command' | 'config' | 'dataset'

function SectionHeader({
    title,
    description,
    id
}: {
    title: string
    description?: string
    id: string
}) {
    return (
        <div>
            <h2 id={id} className="text-xl leading-[1.35] font-bold tracking-[-0.01em]">
                {title}
            </h2>
            {description ? (
                <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">
                    {description}
                </p>
            ) : null}
        </div>
    )
}

function Card({
    title,
    description,
    children,
    id
}: {
    title: string
    description?: string
    children: ReactNode
    id: string
}) {
    return (
        <section aria-labelledby={id} className="card flex flex-col gap-5 p-5 sm:p-6">
            <SectionHeader id={id} title={title} description={description} />
            {children}
        </section>
    )
}

export function TrainingPage() {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const family = useUiStore((state) => state.family)
    const go = useUiStore((state) => state.go)
    const selectJob = useUiStore((state) => state.selectJob)
    const presetsQuery = usePresets()
    const datasetsQuery = useDatasets(Boolean(presetsQuery.data))
    const statusQuery = useSystemStatus()
    const jobsQuery = useJobs()
    const presets = presetsQuery.data?.presets
    const datasets = datasetsQuery.data?.datasets
    const activePresetId = presets?.some((preset) => preset.id === family)
        ? family
        : (presets?.[0]?.id ?? null)
    const draft = useTrainingStore((state) =>
        activePresetId ? state.drafts[activePresetId] : undefined
    )
    const ensureDraft = useTrainingStore((state) => state.ensureDraft)
    const updateDraft = useTrainingStore((state) => state.updateDraft)
    const resetDraft = useTrainingStore((state) => state.resetDraft)
    const [resetOpen, setResetOpen] = useState(false)
    const [previewTab, setPreviewTab] = useState<PreviewTab>('command')
    const debouncedDraft = useDebouncedValue(draft, 320)

    useEffect(() => {
        if (!presets || presets.length === 0) return
        const desired = presets.find((preset) => preset.id === family) ?? presets[0]
        if (!desired) return
        if (desired.id !== family) go('training', desired.id, true)
        const preferredDataset = datasets?.find((dataset) => dataset.media > 0) ?? datasets?.[0]
        ensureDraft(desired, preferredDataset?.id ?? '')
    }, [presets, family, datasets, ensureDraft, go])

    useEffect(() => {
        if (!datasets || !activePresetId || !draft) return
        const current = draft.dataset_id
        if (datasets.length === 0) {
            if (current) updateDraft(activePresetId, { dataset_id: '' })
            return
        }
        if (!datasets.some((dataset) => dataset.id === current)) {
            const first = datasets.find((dataset) => dataset.media > 0) ?? datasets[0]
            if (first) updateDraft(activePresetId, { dataset_id: first.id })
        }
    }, [datasets, activePresetId, draft, updateDraft])

    const previewQuery = useQuery({
        queryKey: queryKeys.preview(debouncedDraft ?? null),
        queryFn: () => api.post<TrainingPreview>('/api/training/preview', debouncedDraft),
        enabled: Boolean(debouncedDraft),
        placeholderData: keepPreviousData,
        staleTime: 0,
        retry: false
    })

    const enqueue = useMutation({
        mutationFn: (payload: TrainingDraft) => api.post<Job>('/api/training/jobs', payload),
        onSuccess: (job) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            pushToast({
                tone: 'success',
                title: 'Run added to the queue',
                message: `${job.name} is queued. Start it from the Queue card or the Jobs page.`
            })
        },
        onError: (error) => {
            const extra =
                error instanceof ApiError && error.errors[0] ? ` ${error.errors[0].message}` : ''
            pushToast({
                tone: 'error',
                title: 'Could not add the run',
                message: `${errorMessage(error)}${extra}`
            })
        }
    })

    const startQueue = useMutation({
        mutationFn: () => api.post<QueueStartResponse>('/api/queue/start', {}),
        onSuccess: (response) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            selectJob(response.job.id, 'logs')
            go('jobs')
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not start the queue',
                message: errorMessage(error)
            })
        }
    })

    if (presetsQuery.isPending) {
        return (
            <div>
                <PageHeader
                    title="Train a diffusion model"
                    description="Loading model presets and their upstream configuration options…"
                />
                <div className="card mt-8 flex flex-col gap-4 p-6" aria-hidden="true">
                    <div className="skeleton h-6 w-48" />
                    <div className="grid gap-4 sm:grid-cols-2">
                        {[0, 1, 2, 3].map((index) => (
                            <div key={index} className="skeleton h-11 w-full !rounded-[10px]" />
                        ))}
                    </div>
                </div>
            </div>
        )
    }
    if (presetsQuery.isError) {
        return (
            <div>
                <PageHeader
                    title="Train a diffusion model"
                    description="The preset catalogue could not be loaded from the backend."
                />
                <div className="mt-8">
                    <EmptyState
                        icon={<Layers />}
                        title="Presets unavailable"
                        description="Check that the backend is running, then retry."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => void presetsQuery.refetch()}
                            >
                                <RotateCcw /> Retry
                            </button>
                        }
                    />
                </div>
            </div>
        )
    }
    const preset = presets?.find((item) => item.id === activePresetId)
    if (!preset) {
        return (
            <div>
                <PageHeader title="Train a diffusion model" />
                <div className="mt-8">
                    <EmptyState
                        icon={<Layers />}
                        title="No presets available"
                        description="The backend returned an empty preset list."
                    />
                </div>
            </div>
        )
    }
    if (!draft) {
        return (
            <div>
                <PageHeader title="Train a diffusion model" description="Preparing the form…" />
            </div>
        )
    }

    const preview = previewQuery.data?.preset_id === preset.id ? previewQuery.data : undefined
    const previewIsCurrent =
        Boolean(preview) && debouncedDraft === draft && !previewQuery.isFetching
    const issues = preview?.errors ?? []
    const warnings = preview?.warnings ?? []
    const errorsByField = new Map<string, string>()
    for (const issue of issues) {
        if (!errorsByField.has(issue.field)) errorsByField.set(issue.field, issue.message)
    }
    const fieldError = (field: string): string | undefined => errorsByField.get(field)
    const runtimeIssue = issues.find((issue) => issue.field === 'runtime')
    const nonRuntimeErrors = issues.filter((issue) => issue.field !== 'runtime')
    const jobs = jobsQuery.data?.jobs ?? []
    const activeJob = jobs.find((job) => job.status === 'running')
    const waiting = jobs.filter((job) => job.status === 'queued').length
    const selectedDataset = datasets?.find((dataset) => dataset.id === draft.dataset_id)
    const canQueue = Boolean(preview?.valid) && previewIsCurrent && !enqueue.isPending
    const canStart = waiting > 0 && !activeJob && !startQueue.isPending && !jobsQuery.isError

    const updateModel = (key: string, value: string) =>
        updateDraft(preset.id, { model: { ...draft.model, [key]: value } })
    const updateTraining = <K extends keyof TrainingValues>(key: K, value: TrainingValues[K]) =>
        updateDraft(preset.id, { training: { ...draft.training, [key]: value } })
    const updateAdapter = <K extends keyof TrainingDraft['adapter']>(
        key: K,
        value: TrainingDraft['adapter'][K]
    ) => updateDraft(preset.id, { adapter: { ...draft.adapter, [key]: value } })
    const updateOptimizer = <K extends keyof OptimizerValues>(key: K, value: OptimizerValues[K]) =>
        updateDraft(preset.id, { optimizer: { ...draft.optimizer, [key]: value } })
    const updateLaunch = <K extends keyof TrainingDraft['launch']>(
        key: K,
        value: TrainingDraft['launch'][K]
    ) => updateDraft(preset.id, { launch: { ...draft.launch, [key]: value } })

    const optimizerType = draft.optimizer.type ?? preset.optimizer_defaults.type
    const isAutomagic = optimizerType.toLowerCase() === 'automagic'
    const isKahan = optimizerType.toLowerCase() === 'adamw8bitkahan'
    const supportsFull = preset.supports_full_finetune
    const previewCode =
        previewTab === 'command'
            ? preview?.command
            : previewTab === 'config'
              ? preview?.config_toml
              : preview?.dataset_toml
    const previewRuntime = preview?.runtime ?? statusQuery.data?.runtime

    return (
        <div>
            <PageHeader
                title={
                    <>
                        Train{' '}
                        <span key={preset.id} className="marker marker-yellow marker-animate">
                            {preset.name}
                        </span>
                    </>
                }
                description={preset.summary}
                actions={
                    <button
                        type="button"
                        className="btn btn-quiet"
                        onClick={() => setResetOpen(true)}
                    >
                        <RotateCcw /> Reset form
                    </button>
                }
            />
            <div className="mt-4 flex flex-wrap items-center gap-2">
                {preset.tags.map((tag, index) => (
                    <span key={tag} className={cx('tag', tagTones[index % tagTones.length])}>
                        {tag}
                    </span>
                ))}
                <span className="ml-1 font-mono text-xs text-muted-foreground">
                    {preset.output_format}
                </span>
            </div>
            <div className="mt-8 grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_22rem] 2xl:grid-cols-[minmax(0,1fr)_24rem]">
                <div className="flex min-w-0 flex-col gap-5">
                    <Card
                        id="project-heading"
                        title="Project & dataset"
                        description="Name the run, choose where its outputs land, and pick a dataset."
                    >
                        <div className="grid gap-x-5 gap-y-4 md:grid-cols-2">
                            <TextField
                                id="training-name"
                                label="Job name"
                                required
                                value={draft.name}
                                onChange={(value) => updateDraft(preset.id, { name: value })}
                                placeholder={`My first ${preset.name} LoRA`}
                                help="Shown in the queue and on the Jobs page."
                                error={fieldError('name')}
                                maxLength={100}
                            />
                            <SegmentedField
                                id="adapter-mode"
                                label="Training mode"
                                required
                                value={draft.adapter_mode}
                                onChange={(value) =>
                                    updateDraft(preset.id, {
                                        adapter_mode: value === 'full' ? 'full' : 'lora'
                                    })
                                }
                                options={[
                                    { value: 'lora', label: 'LoRA adapter' },
                                    {
                                        value: 'full',
                                        label: 'Full fine-tune',
                                        disabled: !supportsFull,
                                        title: supportsFull
                                            ? 'Update the base weights'
                                            : `${preset.name} is LoRA-only in diffusion-pipe`
                                    }
                                ]}
                                help={
                                    draft.adapter_mode === 'full'
                                        ? 'No [adapter] table is written; the base model is updated directly.'
                                        : supportsFull
                                          ? 'Train a small adapter. You can switch to full fine-tuning.'
                                          : 'This preset supports LoRA training only in diffusion-pipe.'
                                }
                                error={fieldError('adapter_mode')}
                            />
                            <TextField
                                id="output-folder"
                                label="Output folder"
                                required
                                mono
                                value={draft.output_folder}
                                onChange={(value) =>
                                    updateDraft(preset.id, { output_folder: value })
                                }
                                placeholder="training_runs/my-first-lora"
                                help="Relative to the workspace. Upstream creates a timestamped run folder inside it for each fresh run."
                                error={fieldError('output_folder')}
                            />
                            {datasets && datasets.length > 0 ? (
                                <SelectField
                                    id="dataset-config"
                                    label="Dataset config"
                                    required
                                    value={draft.dataset_id}
                                    onChange={(value) =>
                                        updateDraft(preset.id, { dataset_id: value })
                                    }
                                    options={datasets.map((dataset) => ({
                                        value: dataset.id,
                                        label: `${dataset.name} (${pluralize(dataset.media, 'media file')}${dataset.media === 0 ? ' · empty' : ''})`
                                    }))}
                                    placeholder="Choose a dataset"
                                    help={
                                        selectedDataset
                                            ? `${pluralize(selectedDataset.media, 'media file')} · ${pluralize(selectedDataset.captioned, 'caption')} · ${pluralize(selectedDataset.folders, 'folder')}`
                                            : 'Create a dataset before queueing a run.'
                                    }
                                    error={fieldError('dataset_id')}
                                />
                            ) : (
                                <div className="min-w-0">
                                    <p className="field-label">
                                        <span>Dataset config</span>
                                        <span className="field-required" aria-hidden="true">
                                            *
                                        </span>
                                    </p>
                                    <div className="dashed-state flex min-h-[4.25rem] flex-wrap items-center justify-between gap-3 px-4 py-3 text-sm">
                                        <span>
                                            No datasets yet. Add image or video files first.
                                        </span>
                                        <button
                                            type="button"
                                            className="btn btn-sm"
                                            onClick={() => go('datasets')}
                                        >
                                            <Plus /> Create dataset
                                        </button>
                                    </div>
                                    {fieldError('dataset_id') ? (
                                        <p className="field-error" role="alert">
                                            {fieldError('dataset_id')}
                                        </p>
                                    ) : (
                                        <p className="field-help">
                                            The dataset bucket settings travel with the run.
                                        </p>
                                    )}
                                </div>
                            )}
                        </div>
                        <div className="flex items-start gap-2.5 rounded-xl bg-note-bg px-3.5 py-3 text-[0.8125rem] leading-relaxed">
                            <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                            <div className="min-w-0 flex-1">
                                <span>{preset.dataset_hint}</span>
                                {datasets && datasets.length > 0 ? (
                                    <button
                                        type="button"
                                        className="link-underline ml-1 text-[0.8125rem]"
                                        onClick={() => {
                                            if (selectedDataset)
                                                useUiStore
                                                    .getState()
                                                    .openDataset(selectedDataset.id)
                                            else go('datasets')
                                        }}
                                    >
                                        Manage dataset
                                    </button>
                                ) : null}
                            </div>
                        </div>
                    </Card>

                    <Card
                        id="model-heading"
                        title="Model files"
                        description="Paths may be absolute or relative to the diffusion-pipe checkout. Nothing is downloaded for you."
                    >
                        <div className="grid gap-x-5 gap-y-4 md:grid-cols-2">
                            {preset.fields.map((field) => {
                                const fieldId = `model-${preset.id}-${field.key}`
                                const value = draft.model[field.key] ?? ''
                                const error = fieldError(`model.${field.key}`)
                                if (field.kind === 'path') {
                                    return (
                                        <TextField
                                            key={field.key}
                                            id={fieldId}
                                            className="md:col-span-2"
                                            label={field.label}
                                            required={field.required}
                                            mono
                                            value={value}
                                            onChange={(next) => updateModel(field.key, next)}
                                            placeholder={field.placeholder}
                                            help={field.help}
                                            error={error}
                                        />
                                    )
                                }
                                if (field.kind === 'select') {
                                    return (
                                        <SelectField
                                            key={field.key}
                                            id={fieldId}
                                            label={field.label}
                                            required={field.required}
                                            value={value}
                                            onChange={(next) => updateModel(field.key, next)}
                                            options={field.options.map((option) => ({
                                                value: option,
                                                label: option
                                            }))}
                                            help={field.help}
                                            error={error}
                                        />
                                    )
                                }
                                return (
                                    <TextField
                                        key={field.key}
                                        id={fieldId}
                                        label={field.label}
                                        required={field.required}
                                        mono
                                        value={value}
                                        onChange={(next) => updateModel(field.key, next)}
                                        placeholder={field.placeholder}
                                        help={
                                            field.help ??
                                            'Scientific notation is fine, for example 4e-5.'
                                        }
                                        error={error}
                                    />
                                )
                            })}
                        </div>
                        <div className="flex flex-col gap-2.5 rounded-xl bg-note-bg px-3.5 py-3 text-[0.8125rem] leading-relaxed sm:flex-row sm:items-center sm:justify-between">
                            <span>
                                Need {preset.name} weights? Official Hugging Face locations and
                                copyable download commands live in Downloads. Missing files download
                                automatically before the first real run.
                            </span>
                            <button
                                type="button"
                                className="btn btn-sm shrink-0 self-start sm:self-auto"
                                onClick={() => go('downloads')}
                            >
                                Model downloads
                            </button>
                        </div>
                    </Card>

                    <Card
                        id="schedule-heading"
                        title="Training schedule"
                        description="How many GPUs, how long to train, and what each step holds in memory."
                    >
                        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
                            <NumericField
                                id="training-num-gpus"
                                label="GPUs for this run"
                                required
                                integer
                                value={draft.launch.num_gpus}
                                onChange={(value) => updateLaunch('num_gpus', value)}
                                help="Passed to deepspeed --num_gpus."
                                error={fieldError('launch.num_gpus')}
                            />
                            <NumericField
                                id="training-pipeline-stages"
                                label="Pipeline stages"
                                required
                                integer
                                value={draft.training.pipeline_stages}
                                onChange={(value) => updateTraining('pipeline_stages', value)}
                                help="Must divide the GPU count."
                                error={fieldError('training.pipeline_stages')}
                            />
                            <NumericField
                                id="training-micro-batch"
                                label="Micro batch / GPU"
                                required
                                integer
                                value={draft.training.micro_batch_size_per_gpu}
                                onChange={(value) =>
                                    updateTraining('micro_batch_size_per_gpu', value)
                                }
                                error={fieldError('training.micro_batch_size_per_gpu')}
                            />
                            <NumericField
                                id="training-epochs"
                                label="Epochs"
                                required
                                integer
                                value={draft.training.epochs}
                                onChange={(value) => updateTraining('epochs', value)}
                                error={fieldError('training.epochs')}
                            />
                            <NumericField
                                id="training-max-steps"
                                label="Max steps (optional)"
                                integer
                                value={draft.training.max_steps}
                                onChange={(value) => updateTraining('max_steps', value)}
                                placeholder="No limit"
                                help="Stops training when this step is reached."
                                error={fieldError('training.max_steps')}
                            />
                            <NumericField
                                id="training-gradient-accumulation"
                                label="Gradient accumulation"
                                required
                                integer
                                value={draft.training.gradient_accumulation_steps}
                                onChange={(value) =>
                                    updateTraining('gradient_accumulation_steps', value)
                                }
                                error={fieldError('training.gradient_accumulation_steps')}
                            />
                            <NumericField
                                id="training-warmup"
                                label="Warmup steps"
                                required
                                integer
                                value={draft.training.warmup_steps}
                                onChange={(value) => updateTraining('warmup_steps', value)}
                                error={fieldError('training.warmup_steps')}
                            />
                            <NumericField
                                id="training-gradient-clipping"
                                label="Gradient clipping"
                                required
                                value={draft.training.gradient_clipping}
                                onChange={(value) => updateTraining('gradient_clipping', value)}
                                error={fieldError('training.gradient_clipping')}
                            />
                            <SelectField
                                id="training-lr-scheduler"
                                label="LR scheduler"
                                required
                                value={draft.training.lr_scheduler ?? ''}
                                onChange={(value) => updateTraining('lr_scheduler', value)}
                                options={lrSchedulerOptions}
                                error={fieldError('training.lr_scheduler')}
                            />
                            <NumericField
                                id="training-blocks-to-swap"
                                label="Blocks to swap (optional)"
                                integer
                                value={draft.training.blocks_to_swap}
                                onChange={(value) => updateTraining('blocks_to_swap', value)}
                                placeholder="Off"
                                help="Offloads blocks to RAM. LoRA only, pipeline stages = 1."
                                error={fieldError('training.blocks_to_swap')}
                            />
                            <SelectField
                                id="training-activation-checkpointing"
                                label="Activation checkpointing"
                                required
                                value={draft.training.activation_checkpointing ?? 'true'}
                                onChange={(value) =>
                                    updateTraining('activation_checkpointing', value)
                                }
                                options={activationOptions}
                                help="Keeps VRAM lower by recomputing activations."
                                error={fieldError('training.activation_checkpointing')}
                            />
                            {preset.media_kind === 'video' ? (
                                <SelectField
                                    id="training-video-clip-mode"
                                    label="Video clip mode"
                                    required
                                    value={draft.training.video_clip_mode ?? 'single_beginning'}
                                    onChange={(value) => updateTraining('video_clip_mode', value)}
                                    options={videoClipOptions}
                                    error={fieldError('training.video_clip_mode')}
                                />
                            ) : null}
                        </div>
                    </Card>

                    <Card
                        id="saving-heading"
                        title="Saving & performance"
                        description="Checkpoint cadence and the small knobs that make long runs easier to live with."
                    >
                        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
                            <NumericField
                                id="training-save-every-epochs"
                                label="Save model every N epochs"
                                required
                                integer
                                value={draft.training.save_every_n_epochs}
                                onChange={(value) => updateTraining('save_every_n_epochs', value)}
                                error={fieldError('training.save_every_n_epochs')}
                            />
                            <NumericField
                                id="training-checkpoint-every-minutes"
                                label="Training checkpoint every N minutes"
                                required
                                integer
                                value={draft.training.checkpoint_every_n_minutes}
                                onChange={(value) =>
                                    updateTraining('checkpoint_every_n_minutes', value)
                                }
                                help="Saves optimizer and dataloader state for resuming."
                                error={fieldError('training.checkpoint_every_n_minutes')}
                            />
                            <SelectField
                                id="training-save-dtype"
                                label="Save dtype"
                                required
                                value={draft.training.save_dtype ?? 'bfloat16'}
                                onChange={(value) => updateTraining('save_dtype', value)}
                                options={saveDtypeOptions}
                                error={fieldError('training.save_dtype')}
                            />
                            <NumericField
                                id="training-caching-batch-size"
                                label="Caching batch size"
                                required
                                integer
                                value={draft.training.caching_batch_size}
                                onChange={(value) => updateTraining('caching_batch_size', value)}
                                help="Higher values speed up caching when memory allows."
                                error={fieldError('training.caching_batch_size')}
                            />
                            <NumericField
                                id="training-steps-per-print"
                                label="Steps per print"
                                required
                                integer
                                value={draft.training.steps_per_print}
                                onChange={(value) => updateTraining('steps_per_print', value)}
                                help="Controls how often DeepSpeed prints a step."
                                error={fieldError('training.steps_per_print')}
                            />
                            <div className="flex items-end">
                                <SwitchField
                                    id="training-compile"
                                    className="w-full pb-1"
                                    label="Compile with torch.compile"
                                    checked={draft.training.compile ?? false}
                                    onChange={(value) => updateTraining('compile', value)}
                                    help="Can raise throughput; not tested for every model."
                                    error={fieldError('training.compile')}
                                />
                            </div>
                        </div>
                    </Card>

                    {draft.adapter_mode === 'lora' ? (
                        <Card
                            id="adapter-heading"
                            title="LoRA adapter"
                            description="Rank and dtype for the adapter that diffusion-pipe saves at each checkpoint."
                        >
                            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-3">
                                <NumericField
                                    id="adapter-rank"
                                    label="Rank"
                                    required
                                    integer
                                    value={draft.adapter.rank}
                                    onChange={(value) => updateAdapter('rank', value)}
                                    help="Alpha is forced to equal rank upstream."
                                    error={fieldError('adapter.rank')}
                                />
                                <SelectField
                                    id="adapter-dtype"
                                    label="Adapter dtype"
                                    required
                                    value={draft.adapter.dtype ?? 'bfloat16'}
                                    onChange={(value) => updateAdapter('dtype', value)}
                                    options={saveDtypeOptions}
                                    error={fieldError('adapter.dtype')}
                                />
                                <NumericField
                                    id="adapter-dropout"
                                    label="Dropout"
                                    required
                                    value={draft.adapter.dropout}
                                    onChange={(value) => updateAdapter('dropout', value)}
                                    help="Usually 0."
                                    error={fieldError('adapter.dropout')}
                                />
                            </div>
                        </Card>
                    ) : (
                        <div className="prose-note flex items-start gap-2.5">
                            <Info className="mt-1 size-4 shrink-0" aria-hidden="true" />
                            <span>
                                <strong className="font-semibold">Full fine-tune is on.</strong> No{' '}
                                <code className="rounded-md bg-code-bg px-1.5 py-0.5 font-mono text-[0.75rem] text-code-fg">
                                    [adapter]
                                </code>{' '}
                                table is written. Save dtype and checkpoints still use the saving
                                settings above.
                            </span>
                        </div>
                    )}

                    <Card
                        id="optimizer-heading"
                        title="Optimizer"
                        description="AdamW via optimi is a sensible default. Automagic and Prodigy choose their own learning-rate schedule."
                    >
                        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
                            <SelectField
                                id="optimizer-type"
                                className="sm:col-span-2 xl:col-span-1"
                                label="Optimizer"
                                required
                                value={optimizerType}
                                onChange={(value) =>
                                    updateDraft(preset.id, {
                                        optimizer: {
                                            ...draft.optimizer,
                                            type: value,
                                            gradient_release:
                                                value.toLowerCase() === 'adamw8bitkahan'
                                                    ? draft.optimizer.gradient_release
                                                    : false
                                        }
                                    })
                                }
                                options={optimizerOptions}
                                error={fieldError('optimizer.type')}
                            />
                            <NumericField
                                id="optimizer-weight-decay"
                                label="Weight decay"
                                required
                                value={draft.optimizer.weight_decay}
                                onChange={(value) => updateOptimizer('weight_decay', value)}
                                error={fieldError('optimizer.weight_decay')}
                            />
                            {!isAutomagic ? (
                                <>
                                    <NumericField
                                        id="optimizer-lr"
                                        label="Learning rate"
                                        required
                                        value={draft.optimizer.lr}
                                        onChange={(value) => updateOptimizer('lr', value)}
                                        help="Example: 2e-5."
                                        error={fieldError('optimizer.lr')}
                                    />
                                    <TextField
                                        id="optimizer-betas"
                                        label="Betas"
                                        required
                                        mono
                                        value={draft.optimizer.betas ?? ''}
                                        onChange={(value) => updateOptimizer('betas', value)}
                                        placeholder="0.9, 0.99"
                                        help="Two comma-separated values between 0 and 1."
                                        error={fieldError('optimizer.betas')}
                                    />
                                    <NumericField
                                        id="optimizer-eps"
                                        label="Epsilon"
                                        value={draft.optimizer.eps}
                                        onChange={(value) => updateOptimizer('eps', value)}
                                        placeholder="Usually 1e-8"
                                        help="Optional; leave empty to omit."
                                        error={fieldError('optimizer.eps')}
                                    />
                                </>
                            ) : (
                                <div className="prose-note flex items-start gap-2.5 sm:col-span-2 xl:col-span-2">
                                    <Info className="mt-1 size-4 shrink-0" aria-hidden="true" />
                                    <span>
                                        Automagic chooses its own learning rate and betas. The
                                        generated optimizer table only includes its type and weight
                                        decay; those extra values stay in the form for if you switch
                                        optimizers.
                                    </span>
                                </div>
                            )}
                            {isKahan ? (
                                <SwitchField
                                    id="optimizer-gradient-release"
                                    className="sm:col-span-2 xl:col-span-3"
                                    label="Gradient release"
                                    checked={draft.optimizer.gradient_release ?? false}
                                    onChange={(value) => updateOptimizer('gradient_release', value)}
                                    help="Experimental LuaMemory saving mode for AdamW8bitKahan. Requires pipeline_stages equal to the GPU count."
                                    error={fieldError('optimizer.gradient_release')}
                                />
                            ) : null}
                        </div>
                    </Card>

                    <Card
                        id="launch-heading"
                        title="Caching & resume"
                        description="Caching decisions and checkpoint resumption are part of the snapshot and the command preview."
                    >
                        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
                            <SelectField
                                id="launch-resume-mode"
                                label="Checkpoint behavior"
                                required
                                value={draft.launch.resume_mode ?? 'none'}
                                onChange={(value) => updateLaunch('resume_mode', value)}
                                options={resumeOptions}
                                help="Resuming reuses the config on the command line; keep this form matching the previous run."
                                error={fieldError('launch.resume_mode')}
                            />
                            {draft.launch.resume_mode === 'specific' ? (
                                <TextField
                                    id="launch-checkpoint-name"
                                    label="Checkpoint folder name"
                                    required
                                    mono
                                    value={draft.launch.checkpoint_name ?? ''}
                                    onChange={(value) => updateLaunch('checkpoint_name', value)}
                                    placeholder="20260101_12-00-00"
                                    help="A single run folder name inside the output folder."
                                    error={fieldError('launch.checkpoint_name')}
                                />
                            ) : (
                                <NumericField
                                    id="launch-master-port"
                                    label="Master port"
                                    required
                                    integer
                                    value={draft.launch.master_port}
                                    onChange={(value) => updateLaunch('master_port', value)}
                                    help="Passed to train.py for distributed init."
                                    error={fieldError('launch.master_port')}
                                />
                            )}
                        </div>
                        <div className="grid gap-x-8 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
                            <SwitchField
                                id="launch-cache-only"
                                label="Cache only"
                                checked={draft.launch.cache_only ?? false}
                                onChange={(value) => updateLaunch('cache_only', value)}
                                help="Run latent and text-embedding caching, then exit."
                            />
                            <SwitchField
                                id="launch-regenerate-cache"
                                label="Regenerate cache"
                                checked={draft.launch.regenerate_cache ?? false}
                                onChange={(value) => updateLaunch('regenerate_cache', value)}
                                help="Ignore existing cached tensors and rebuild them."
                            />
                            <SwitchField
                                id="launch-trust-cache"
                                label="Trust cache"
                                checked={draft.launch.trust_cache ?? false}
                                onChange={(value) => updateLaunch('trust_cache', value)}
                                help="Skip fingerprint checks for large, stable datasets."
                            />
                        </div>
                    </Card>

                    <details className="card group p-5 sm:p-6" open={Boolean(draft.overrides_toml)}>
                        <summary className="flex cursor-pointer items-center justify-between gap-4">
                            <div>
                                <h2 className="text-xl leading-[1.35] font-bold tracking-[-0.01em]">
                                    Advanced TOML overrides
                                </h2>
                                <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">
                                    Add upstream options the form does not expose. Overrides are
                                    deep-merged after form values.
                                </p>
                            </div>
                            <ChevronDownIcon />
                        </summary>
                        <div className="mt-5">
                            <TextAreaField
                                id="training-overrides"
                                label="Extra TOML"
                                mono
                                rows={9}
                                value={draft.overrides_toml}
                                onChange={(value) =>
                                    updateDraft(preset.id, { overrides_toml: value })
                                }
                                placeholder={
                                    'pseudo_huber_c = 0.5\n\n[model]\nmin_t = 0.0\nmax_t = 0.875\n'
                                }
                                help="Paths and names are not resolved inside overrides. Do not put secrets here: output_dir, dataset, adapter, model.type, monitoring and any API-key/token field are rejected."
                                error={fieldError('overrides_toml')}
                            />
                        </div>
                    </details>
                </div>

                <aside className="training-aside flex min-w-0 flex-col gap-5">
                    <section aria-labelledby="readiness-heading" className="card p-5 sm:p-6">
                        <div className="flex items-center justify-between gap-3">
                            <h2
                                id="readiness-heading"
                                className="text-xl font-bold tracking-[-0.01em]"
                            >
                                Readiness
                            </h2>
                            {!previewIsCurrent ? (
                                <span
                                    className="spinner text-muted-foreground"
                                    role="status"
                                    aria-label="Checking configuration"
                                />
                            ) : null}
                        </div>
                        {preview ? (
                            <div
                                className={cx(
                                    'mt-4 flex flex-col gap-2.5 transition-opacity',
                                    !previewIsCurrent && 'opacity-60'
                                )}
                            >
                                {preview.checks.map((check) => (
                                    <div key={check.id} className="flex items-start gap-2.5">
                                        {check.ok ? (
                                            <CircleCheck
                                                className="mt-0.5 size-[18px] shrink-0"
                                                aria-hidden="true"
                                            />
                                        ) : (
                                            <CircleAlert
                                                className="mt-0.5 size-[18px] shrink-0 text-destructive"
                                                aria-hidden="true"
                                            />
                                        )}
                                        <div className="min-w-0">
                                            <p className="text-sm leading-[1.55] font-medium">
                                                {check.label}
                                            </p>
                                            {!check.ok && check.detail ? (
                                                <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
                                                    {check.detail}
                                                </p>
                                            ) : null}
                                            {check.id === 'runtime' && check.ok && check.detail ? (
                                                <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
                                                    {check.detail}
                                                </p>
                                            ) : null}
                                        </div>
                                    </div>
                                ))}
                                <div className="mt-1 border-t border-border pt-3.5">
                                    {preview.valid ? (
                                        <p className="text-sm font-semibold">
                                            Ready to add to the queue.
                                        </p>
                                    ) : runtimeIssue && nonRuntimeErrors.length === 0 ? (
                                        <div className="text-sm leading-relaxed">
                                            <p className="font-semibold">
                                                Training runtime needs attention
                                            </p>
                                            <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                                                {runtimeIssue.message}
                                            </p>
                                            <button
                                                type="button"
                                                className="link-underline mt-2 inline-flex items-center gap-1 text-[0.8125rem]"
                                                onClick={() => go('deploy')}
                                            >
                                                Open the deploy guide{' '}
                                                <ArrowRight className="size-3.5" />
                                            </button>
                                        </div>
                                    ) : (
                                        <p className="text-sm leading-relaxed text-muted-foreground">
                                            Fix{' '}
                                            {pluralize(
                                                nonRuntimeErrors.length || issues.length,
                                                'issue'
                                            )}{' '}
                                            before queueing. Fields with a problem are marked in the
                                            form.
                                        </p>
                                    )}
                                </div>
                                {warnings.length > 0 ? (
                                    <div className="prose-note mt-1 flex flex-col gap-2 !px-3.5 !py-3 text-xs leading-relaxed">
                                        {warnings.map((warning, index) => (
                                            <div
                                                key={`${warning.field}-${index}`}
                                                className="flex items-start gap-2"
                                            >
                                                <Info
                                                    className="mt-0.5 size-3.5 shrink-0"
                                                    aria-hidden="true"
                                                />
                                                <span>{warning.message}</span>
                                            </div>
                                        ))}
                                    </div>
                                ) : null}
                            </div>
                        ) : (
                            <div className="mt-4 flex flex-col gap-3" aria-hidden="true">
                                {[0, 1, 2, 3, 4, 5].map((index) => (
                                    <div key={index} className="flex items-center gap-2.5">
                                        <div className="size-[18px] shrink-0 rounded-full bg-muted" />
                                        <div className="skeleton h-4 w-32 !rounded-md" />
                                    </div>
                                ))}
                            </div>
                        )}
                    </section>

                    <section aria-labelledby="queue-heading" className="card p-5 sm:p-6">
                        <h2 id="queue-heading" className="text-xl font-bold tracking-[-0.01em]">
                            Queue
                        </h2>
                        <div className="mt-3 flex items-center justify-between gap-4">
                            <div className="min-w-0">
                                <p className="truncate text-sm font-medium">
                                    {activeJob ? `Training · ${activeJob.name}` : 'Worker idle'}
                                </p>
                                <p className="mt-0.5 text-xs text-muted-foreground">
                                    {activeJob
                                        ? waiting > 0
                                            ? `${pluralize(waiting, 'job')} waiting`
                                            : 'No jobs waiting'
                                        : jobsQuery.isError
                                          ? 'Queue state unavailable'
                                          : `${pluralize(waiting, 'job')} waiting`}
                                </p>
                            </div>
                            <button
                                type="button"
                                className="btn btn-sm shrink-0"
                                onClick={() => startQueue.mutate()}
                                disabled={!canStart}
                            >
                                {startQueue.isPending ? (
                                    <span className="spinner" aria-hidden="true" />
                                ) : (
                                    <Play />
                                )}
                                Start next
                            </button>
                        </div>
                        {jobs.length > 0 ? (
                            <button
                                type="button"
                                className="btn btn-quiet btn-sm mt-3 -ml-2"
                                onClick={() => go('jobs')}
                            >
                                Open jobs <ArrowRight />
                            </button>
                        ) : null}
                    </section>

                    <section aria-labelledby="preview-heading" className="card p-5 sm:p-6">
                        <div className="flex items-center justify-between gap-3">
                            <h2
                                id="preview-heading"
                                className="text-xl font-bold tracking-[-0.01em]"
                            >
                                Command preview
                            </h2>
                        </div>
                        <div
                            className="segmented preview-tabs mt-3 flex w-full flex-nowrap"
                            role="group"
                            aria-label="Generated output to preview"
                        >
                            {(
                                [
                                    ['command', 'Command'],
                                    ['config', 'train.toml'],
                                    ['dataset', 'dataset.toml']
                                ] as Array<[PreviewTab, string]>
                            ).map(([value, label]) => (
                                <button
                                    key={value}
                                    type="button"
                                    aria-pressed={previewTab === value}
                                    onClick={() => setPreviewTab(value)}
                                >
                                    {label}
                                </button>
                            ))}
                        </div>
                        <div className="mt-3">
                            {previewCode ? (
                                <CodeBlock
                                    code={previewCode}
                                    maxHeight={220}
                                    ariaLabel={`${previewTab} preview`}
                                />
                            ) : (
                                <div className="dashed-state px-4 py-6 text-center text-xs leading-relaxed">
                                    {previewIsCurrent
                                        ? 'Complete the required fields to generate the command and config.'
                                        : 'Generating the command and config…'}
                                </div>
                            )}
                        </div>
                        {previewRuntime?.mode === 'demo' ? (
                            <p className="mt-3 flex items-start gap-2 text-xs leading-relaxed text-muted-foreground">
                                <span className="tag tag-pink shrink-0">Demo</span>
                                <span>
                                    This command runs the built-in simulation, not GPU training. Job
                                    paths use <code className="font-mono">&lt;job-id&gt;</code>{' '}
                                    until the run is queued.
                                </span>
                            </p>
                        ) : previewRuntime && !previewRuntime.ready ? (
                            <p className="mt-3 text-xs leading-relaxed text-destructive">
                                The runtime is not ready; this command will not start until the
                                problem above is fixed.
                            </p>
                        ) : previewCode ? (
                            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
                                Job paths use <code className="font-mono">&lt;job-id&gt;</code>{' '}
                                until the run is queued.
                            </p>
                        ) : null}
                    </section>

                    <button
                        type="button"
                        className="btn btn-primary w-full"
                        onClick={() => enqueue.mutate(draft)}
                        disabled={!canQueue}
                    >
                        {enqueue.isPending ? <span className="spinner" aria-hidden="true" /> : null}
                        {enqueue.isPending ? 'Adding…' : 'Add to queue'}
                    </button>
                </aside>
            </div>

            <ConfirmDialog
                open={resetOpen}
                title={`Reset the ${preset.name} form?`}
                description="Model paths, dataset choice, settings and overrides return to this preset's defaults. Drafts for other model families stay untouched."
                confirmLabel="Reset form"
                destructive
                onConfirm={() => {
                    const preferredDataset =
                        datasets?.find((dataset) => dataset.media > 0) ?? datasets?.[0]
                    resetDraft(preset, preferredDataset?.id ?? '')
                    setResetOpen(false)
                    setPreviewTab('command')
                    pushToast({
                        tone: 'info',
                        title: 'Form reset',
                        message: `${preset.name} is back to its preset defaults.`
                    })
                }}
                onClose={() => setResetOpen(false)}
            />
        </div>
    )
}

function ChevronDownIcon() {
    return (
        <svg
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
            className="disclosure-chevron size-5 shrink-0 text-muted-foreground"
        >
            <path
                d="M5 7.5 10 12.5 15 7.5"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    )
}

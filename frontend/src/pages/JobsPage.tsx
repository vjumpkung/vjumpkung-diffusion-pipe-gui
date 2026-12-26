import { api, errorMessage } from '@/api/client'
import { isActiveJob, queryKeys, useJobs, useResources } from '@/api/hooks'
import type {
    Job,
    JobStatusKind,
    OutputListing,
    QueueStartResponse,
    ResourcesResponse,
    RetryResponse,
    SystemSnapshot
} from '@/api/types'
import { JobLogView } from '@/components/jobs/JobLogView'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import { EmptyState } from '@/components/ui/EmptyState'
import { Modal } from '@/components/ui/Modal'
import { PageHeader } from '@/components/ui/PageHeader'
import { StatusPill } from '@/components/ui/StatusPill'
import {
    clampPercent,
    cx,
    formatBytes,
    formatClock,
    formatDateTime,
    formatLoss,
    outputKindLabel,
    pluralize,
    progressLabel,
    progressPercent
} from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore, type JobTab } from '@/store/uiStore'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
    CircleAlert,
    Cpu,
    Download,
    FileText,
    Gauge,
    HardDrive,
    MemoryStick,
    Play,
    RefreshCw,
    RotateCcw,
    Square,
    SquareTerminal,
    Terminal,
    Trash2
} from 'lucide-react'
import { useEffect, useState } from 'react'

function ResourceCard({
    icon,
    label,
    value,
    detail,
    percent,
    title
}: {
    icon: typeof Cpu
    label: string
    value: string
    detail: string
    percent: number
    title?: string
}) {
    const Icon = icon
    return (
        <div
            className="min-w-0 rounded-[10px] border border-border bg-background p-4"
            title={title}
        >
            <div className="flex items-center gap-2">
                <Icon className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                <p className="eyebrow truncate !text-[11px]">{label}</p>
                <p className="tabular ml-auto text-2xl leading-none font-bold tracking-[-0.02em]">
                    {value}
                </p>
            </div>
            <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-muted">
                <div
                    className="h-full rounded-full bg-foreground transition-[width] duration-500"
                    style={{ width: `${clampPercent(percent)}%` }}
                />
            </div>
            <p
                className="mt-2 truncate text-[11px] leading-relaxed text-muted-foreground"
                title={detail}
            >
                {detail}
            </p>
        </div>
    )
}

function ResourcesPanel({
    query
}: {
    query: {
        data?: ResourcesResponse
        isPending: boolean
        isError: boolean
        isFetching: boolean
        refetch: () => unknown
    }
}) {
    const snapshot: SystemSnapshot | undefined = query.data?.resources
    const gpu = snapshot?.gpus[0]
    const ramPercent =
        snapshot && snapshot.ram_total_bytes > 0
            ? (snapshot.ram_used_bytes / snapshot.ram_total_bytes) * 100
            : 0
    const vramPercent =
        gpu && gpu.memory_total_bytes > 0
            ? (gpu.memory_used_bytes / gpu.memory_total_bytes) * 100
            : 0
    return (
        <section aria-labelledby="resources-heading" className="card mt-7 p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                    <h2
                        id="resources-heading"
                        className="text-xl leading-[1.35] font-bold tracking-[-0.01em]"
                    >
                        System resources
                    </h2>
                    <p className="mt-1 text-sm text-muted-foreground">
                        Live host usage, refreshed every few seconds.
                    </p>
                </div>
                <div className="flex items-center gap-3 text-xs text-muted-foreground">
                    {snapshot ? (
                        <span className="tabular">Updated {formatClock(snapshot.captured_at)}</span>
                    ) : null}
                    <button
                        type="button"
                        className="btn btn-quiet btn-sm"
                        onClick={() => void query.refetch()}
                        disabled={query.isFetching}
                    >
                        <RefreshCw className={query.isFetching ? 'motion-safe:animate-spin' : ''} />
                        Refresh
                    </button>
                </div>
            </div>
            {query.isPending ? (
                <div className="mt-5 grid gap-3 sm:grid-cols-2 2xl:grid-cols-4" aria-hidden="true">
                    {[0, 1, 2, 3].map((index) => (
                        <div key={index} className="skeleton h-28 w-full !rounded-[10px]" />
                    ))}
                </div>
            ) : query.isError || !snapshot ? (
                <div className="prose-note mt-5 flex items-start gap-2.5" role="alert">
                    <CircleAlert
                        className="mt-1 size-4 shrink-0 text-destructive"
                        aria-hidden="true"
                    />
                    <span>Resource telemetry could not be read from the backend.</span>
                </div>
            ) : (
                <div className="mt-5 grid gap-3 sm:grid-cols-2 2xl:grid-cols-4">
                    <ResourceCard
                        icon={Cpu}
                        label="CPU"
                        value={`${Math.round(snapshot.cpu_percent)}%`}
                        detail={`${snapshot.cpu_logical_cores} logical cores${snapshot.cpu_physical_cores ? ` · ${snapshot.cpu_physical_cores} physical` : ''}`}
                        percent={snapshot.cpu_percent}
                    />
                    <ResourceCard
                        icon={MemoryStick}
                        label="RAM"
                        value={`${ramPercent.toFixed(0)}%`}
                        detail={`${formatBytes(snapshot.ram_used_bytes)} of ${formatBytes(snapshot.ram_total_bytes)}`}
                        percent={ramPercent}
                    />
                    <ResourceCard
                        icon={Gauge}
                        label={gpu ? `GPU ${gpu.index} · ${gpu.name}` : 'GPU'}
                        value={gpu ? `${Math.round(gpu.utilization_percent)}%` : '—'}
                        detail={
                            gpu
                                ? `${gpu.temperature_c !== null ? `${gpu.temperature_c}°C · ` : ''}Compute utilization`
                                : (snapshot.gpu_error ?? 'No NVIDIA GPU reported')
                        }
                        percent={gpu ? gpu.utilization_percent : 0}
                        title={gpu?.name}
                    />
                    <ResourceCard
                        icon={HardDrive}
                        label={gpu ? `GPU ${gpu.index} VRAM` : 'GPU VRAM'}
                        value={gpu ? `${vramPercent.toFixed(0)}%` : '—'}
                        detail={
                            gpu
                                ? `${formatBytes(gpu.memory_used_bytes)} of ${formatBytes(gpu.memory_total_bytes)}`
                                : 'Unavailable'
                        }
                        percent={vramPercent}
                    />
                </div>
            )}
        </section>
    )
}

const outputTagTones: Record<string, string> = {
    adapter: 'tag-yellow',
    checkpoint: 'tag-cyan',
    config: 'tag-neutral',
    other: 'tag-neutral'
}

function outputEmptyMessage(status: JobStatusKind): string {
    switch (status) {
        case 'queued':
            return 'The job is waiting in the queue. Output files appear here once a worker starts it.'
        case 'running':
            return 'No output files yet. They will appear here as the trainer creates them.'
        case 'completed':
            return 'The run finished without writing any output files into its run folder.'
        case 'failed':
            return 'No output files were written before the trainer stopped. Check the log for the cause.'
        case 'cancelled':
            return 'The job was cancelled before any output files were written.'
        case 'interrupted':
            return 'The backend stopped before any output files were collected. Retry the job from the queue.'
    }
}

export function JobsPage() {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const selectedJobId = useUiStore((state) => state.selectedJobId)
    const jobTab = useUiStore((state) => state.jobTab)
    const selectJob = useUiStore((state) => state.selectJob)
    const setJobTab = useUiStore((state) => state.setJobTab)
    const go = useUiStore((state) => state.go)
    const family = useUiStore((state) => state.family)
    const jobsQuery = useJobs()
    const resourcesQuery = useResources()
    const [confirmCancel, setConfirmCancel] = useState(false)
    const [confirmDelete, setConfirmDelete] = useState(false)
    const [configOpen, setConfigOpen] = useState(false)

    const jobs = jobsQuery.data?.jobs ?? []
    const activeJob = jobs.find((job) => job.status === 'running')
    const waiting = jobs.filter((job) => job.status === 'queued').length
    const selectedJob: Job | null =
        jobs.find((job) => job.id === selectedJobId) ?? activeJob ?? jobs[0] ?? null
    const active = selectedJob !== null && isActiveJob(selectedJob)
    const effectiveTab: JobTab =
        selectedJob && selectedJobId === selectedJob.id
            ? jobTab
            : selectedJob && active
              ? 'logs'
              : 'outputs'

    useEffect(() => {
        if (!selectedJob || selectedJob.id === selectedJobId) return
        selectJob(selectedJob.id, isActiveJob(selectedJob) ? 'logs' : 'outputs')
    }, [selectedJob, selectedJobId, selectJob])

    useEffect(() => {
        setConfirmCancel(false)
        setConfirmDelete(false)
        setConfigOpen(false)
    }, [selectedJob?.id])

    const outputsQuery = useQuery({
        queryKey: queryKeys.outputs(selectedJob?.id ?? 'none'),
        queryFn: () => api.get<OutputListing>(`/api/jobs/${selectedJob?.id}/outputs`),
        enabled: Boolean(selectedJob),
        refetchInterval: selectedJob ? (active ? 1_500 : 5_000) : false,
        staleTime: 0
    })

    const startQueue = useMutation({
        mutationFn: () => api.post<QueueStartResponse>('/api/queue/start', {}),
        onSuccess: (response) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            selectJob(response.job.id, 'logs')
            pushToast({
                tone: 'success',
                title: 'Training started',
                message: response.job.name
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not start the next job',
                message: errorMessage(error)
            })
        }
    })

    const cancelJob = useMutation({
        mutationFn: (id: string) => api.post<Job>(`/api/jobs/${id}/cancel`, {}),
        onSuccess: (job) => {
            setConfirmCancel(false)
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            void queryClient.invalidateQueries({ queryKey: queryKeys.outputs(job.id) })
            pushToast({
                tone: 'note',
                title: job.status === 'cancelled' ? 'Job cancelled' : 'Cancellation requested',
                message:
                    job.status === 'cancelled'
                        ? `${job.name} is no longer running.`
                        : `${job.name} is stopping. Partial logs and outputs stay available.`
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not cancel the job',
                message: errorMessage(error)
            })
        }
    })

    const retryJob = useMutation({
        mutationFn: (id: string) => api.post<RetryResponse>(`/api/jobs/${id}/retry`, {}),
        onSuccess: (response) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            selectJob(response.job.id, 'logs')
            pushToast({
                tone: 'success',
                title: 'Retry queued',
                message: `${response.job.name} is waiting for a worker.`
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not retry the job',
                message: errorMessage(error)
            })
        }
    })

    const deleteJob = useMutation({
        mutationFn: (id: string) => api.delete(`/api/jobs/${id}`),
        onSuccess: (_data, id) => {
            queryClient.removeQueries({ queryKey: queryKeys.outputs(id) })
            queryClient.removeQueries({ queryKey: queryKeys.jobLog(id) })
            if (selectedJob?.id === id) selectJob(null)
            setConfirmDelete(false)
            void queryClient.invalidateQueries({ queryKey: queryKeys.jobs })
            pushToast({ tone: 'info', title: 'Job deleted' })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not delete the job',
                message: errorMessage(error)
            })
        }
    })

    const canStart = waiting > 0 && !activeJob && !startQueue.isPending && !jobsQuery.isError
    const queueLine = activeJob ? 'Training' : waiting > 0 ? 'Worker idle' : 'Queue empty'
    const queueDetail = activeJob
        ? waiting > 0
            ? `${pluralize(waiting, 'job')} waiting`
            : 'No jobs waiting'
        : `${pluralize(waiting, 'job')} waiting`
    const header = (
        <PageHeader
            title={
                <>
                    Training <span className="marker marker-yellow marker-animate">jobs</span>
                </>
            }
            description="Watch the queue, follow live output, and collect the weights and checkpoints when a run finishes."
            actions={
                <>
                    <div className="hidden text-right sm:block">
                        <p className="text-xs leading-snug font-semibold">{queueLine}</p>
                        <p className="text-xs leading-snug text-muted-foreground">{queueDetail}</p>
                    </div>
                    <button
                        type="button"
                        className="btn btn-primary"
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
                </>
            }
        />
    )

    if (jobsQuery.isPending) {
        return (
            <div>
                {header}
                <ResourcesPanel query={resourcesQuery} />
                <div
                    className="mt-6 grid gap-6 xl:grid-cols-[20rem_minmax(0,1fr)]"
                    aria-hidden="true"
                >
                    <div className="card skeleton h-64 w-full !rounded-[14px]" />
                    <div className="card skeleton h-96 w-full !rounded-[14px]" />
                </div>
            </div>
        )
    }
    if (jobsQuery.isError && !jobsQuery.data) {
        return (
            <div>
                {header}
                <div className="mt-7">
                    <EmptyState
                        icon={<SquareTerminal />}
                        title="Jobs could not be loaded"
                        description="The queue state did not come back from the backend. Check that it is running, then retry."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => void jobsQuery.refetch()}
                            >
                                Try again
                            </button>
                        }
                    />
                </div>
            </div>
        )
    }

    const outputs = outputsQuery.data
    const configHref = selectedJob ? `/api/jobs/${selectedJob.id}/download` : '#'
    const outputsAvailable = Boolean(outputs && outputs.files.length > 0)
    const terminal = ['completed', 'failed', 'cancelled', 'interrupted'].includes(
        selectedJob?.status ?? ''
    )

    return (
        <div>
            {header}
            <ResourcesPanel query={resourcesQuery} />
            {selectedJob === null ? (
                <div className="mt-6">
                    <EmptyState
                        icon={<SquareTerminal />}
                        title="No training jobs yet"
                        description="Set up a model and dataset on the training page, add the run to the queue, then start a worker here. The demo runtime is clearly labelled whenever real GPU training is unavailable."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => {
                                    if (family) go('training', family)
                                    else go('training')
                                }}
                            >
                                Set up a training run
                            </button>
                        }
                    />
                </div>
            ) : (
                <div className="mt-6 grid gap-6 xl:grid-cols-[20rem_minmax(0,1fr)] 2xl:grid-cols-[22rem_minmax(0,1fr)]">
                    <section
                        aria-labelledby="job-list-heading"
                        className="card flex min-w-0 flex-col p-4 sm:p-5 xl:self-start"
                    >
                        <div className="flex items-center justify-between gap-3 px-1">
                            <h2
                                id="job-list-heading"
                                className="text-xl font-bold tracking-[-0.01em]"
                            >
                                Jobs
                            </h2>
                            <span className="tabular inline-flex size-6 items-center justify-center rounded-full bg-muted text-xs font-semibold text-muted-foreground">
                                {jobs.length}
                            </span>
                        </div>
                        <div className="mt-3 flex flex-col gap-1">
                            {jobs.map((job) => {
                                const selected = job.id === selectedJob.id
                                return (
                                    <button
                                        key={job.id}
                                        type="button"
                                        onClick={() =>
                                            selectJob(job.id, isActiveJob(job) ? 'logs' : 'outputs')
                                        }
                                        aria-current={selected ? 'true' : undefined}
                                        className={cx(
                                            'flex w-full flex-col gap-1 rounded-[10px] px-3 py-3 text-left transition-colors',
                                            selected
                                                ? 'bg-muted shadow-[inset_0_0_0_1px_var(--border)]'
                                                : 'hover:bg-muted/55'
                                        )}
                                    >
                                        <span className="flex w-full items-start justify-between gap-2">
                                            <span className="min-w-0 truncate text-sm leading-snug font-semibold">
                                                {job.name}
                                            </span>
                                            <StatusPill
                                                status={job.status}
                                                cancelRequested={job.cancel_requested}
                                            />
                                        </span>
                                        <span className="flex flex-wrap items-center gap-x-2 text-[11px] leading-snug text-muted-foreground">
                                            <span>{job.preset_name}</span>
                                            <span aria-hidden="true">·</span>
                                            <span>{formatDateTime(job.created_at)}</span>
                                        </span>
                                    </button>
                                )
                            })}
                        </div>
                    </section>

                    <section
                        aria-labelledby="job-detail-heading"
                        className="card min-w-0 p-5 sm:p-6"
                    >
                        <div className="flex flex-wrap items-start justify-between gap-4">
                            <div className="min-w-0">
                                <div className="flex flex-wrap items-center gap-2">
                                    <h2
                                        id="job-detail-heading"
                                        className="min-w-0 text-2xl leading-[1.25] font-bold tracking-[-0.02em] break-words"
                                    >
                                        {selectedJob.name}
                                    </h2>
                                    <StatusPill
                                        status={selectedJob.status}
                                        cancelRequested={selectedJob.cancel_requested}
                                    />
                                    {selectedJob.runtime_mode === 'demo' ? (
                                        <span className="tag tag-pink">Demo runtime</span>
                                    ) : null}
                                </div>
                                <p className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs leading-relaxed text-muted-foreground">
                                    <span>Created {formatDateTime(selectedJob.created_at)}</span>
                                    <span aria-hidden="true">·</span>
                                    <span>{selectedJob.preset_name}</span>
                                    <span aria-hidden="true">·</span>
                                    <span>
                                        {selectedJob.adapter_mode === 'lora'
                                            ? 'LoRA adapter'
                                            : 'Full fine-tune'}
                                    </span>
                                    <span aria-hidden="true">·</span>
                                    <span>Dataset: {selectedJob.dataset_name}</span>
                                </p>
                            </div>
                            <div className="flex shrink-0 flex-wrap items-center gap-2">
                                <button
                                    type="button"
                                    className="btn btn-quiet btn-sm"
                                    onClick={() => setConfigOpen(true)}
                                >
                                    <FileText /> Training config
                                </button>
                                {!terminal && selectedJob.status !== 'running' ? (
                                    <button
                                        type="button"
                                        className="btn btn-sm"
                                        onClick={() => setConfirmCancel(true)}
                                        disabled={
                                            cancelJob.isPending || selectedJob.cancel_requested
                                        }
                                    >
                                        <Square /> Cancel
                                    </button>
                                ) : null}
                                {selectedJob.status === 'running' ? (
                                    <button
                                        type="button"
                                        className="btn btn-danger btn-sm"
                                        onClick={() => setConfirmCancel(true)}
                                        disabled={
                                            cancelJob.isPending || selectedJob.cancel_requested
                                        }
                                    >
                                        {selectedJob.cancel_requested ? (
                                            <span className="spinner" aria-hidden="true" />
                                        ) : (
                                            <Square />
                                        )}
                                        {selectedJob.cancel_requested
                                            ? 'Cancelling…'
                                            : 'Cancel job'}
                                    </button>
                                ) : null}
                                {['failed', 'cancelled', 'interrupted'].includes(
                                    selectedJob.status
                                ) ? (
                                    <button
                                        type="button"
                                        className="btn btn-primary btn-sm"
                                        onClick={() => retryJob.mutate(selectedJob.id)}
                                        disabled={retryJob.isPending}
                                    >
                                        {retryJob.isPending ? (
                                            <span className="spinner" aria-hidden="true" />
                                        ) : (
                                            <RotateCcw />
                                        )}
                                        Retry
                                    </button>
                                ) : null}
                                {selectedJob.status !== 'running' ? (
                                    <button
                                        type="button"
                                        className="btn btn-quiet btn-icon"
                                        onClick={() => setConfirmDelete(true)}
                                        disabled={deleteJob.isPending}
                                        aria-label={`Delete job ${selectedJob.name}`}
                                        title="Delete job"
                                    >
                                        <Trash2 />
                                    </button>
                                ) : null}
                            </div>
                        </div>

                        <div className="mt-5 rounded-xl border border-border bg-background p-4">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="text-sm font-medium">Training progress</p>
                                <span className="tabular rounded-full border border-border px-2.5 py-0.5 text-xs font-semibold">
                                    {progressPercent(selectedJob)}%
                                </span>
                            </div>
                            <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                                {progressLabel(selectedJob)}
                            </p>
                            <div
                                className="mt-3 h-2 w-full overflow-hidden rounded-full bg-muted"
                                role="progressbar"
                                aria-label="Training progress"
                                aria-valuemin={0}
                                aria-valuemax={100}
                                aria-valuenow={progressPercent(selectedJob)}
                            >
                                <div
                                    className={cx(
                                        'h-full rounded-full bg-foreground transition-[width] duration-500',
                                        selectedJob.status === 'running' &&
                                            'motion-safe:animate-pulse'
                                    )}
                                    style={{ width: `${progressPercent(selectedJob)}%` }}
                                />
                            </div>
                            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] leading-relaxed text-muted-foreground">
                                <span>
                                    Loss{' '}
                                    <span className="tabular font-mono font-medium text-foreground">
                                        {formatLoss(selectedJob.progress.loss)}
                                    </span>
                                </span>
                                <span>
                                    {selectedJob.runtime_mode === 'demo'
                                        ? 'Simulation — no GPU work is performed'
                                        : `${pluralize(selectedJob.launch.num_gpus, 'GPU')} requested`}
                                </span>
                            </div>
                        </div>

                        {selectedJob.error ? (
                            <div className="prose-note mt-4 flex items-start gap-2.5" role="alert">
                                <CircleAlert
                                    className="mt-1 size-4 shrink-0 text-destructive"
                                    aria-hidden="true"
                                />
                                <div className="min-w-0">
                                    <p className="text-sm font-semibold text-destructive">
                                        {selectedJob.status === 'interrupted'
                                            ? 'The run was interrupted'
                                            : 'The trainer stopped'}
                                    </p>
                                    <p className="mt-1 text-xs leading-relaxed break-words">
                                        {selectedJob.error}
                                    </p>
                                </div>
                            </div>
                        ) : null}

                        <div
                            className="segmented mt-5"
                            role="group"
                            aria-label="Job detail section"
                        >
                            <button
                                type="button"
                                aria-pressed={effectiveTab === 'logs'}
                                onClick={() => setJobTab('logs')}
                            >
                                <Terminal aria-hidden="true" /> Live log
                            </button>
                            <button
                                type="button"
                                aria-pressed={effectiveTab === 'outputs'}
                                onClick={() => setJobTab('outputs')}
                            >
                                <FileText aria-hidden="true" /> Outputs
                                {outputs ? (
                                    <span className="tabular text-[11px] opacity-70">
                                        {outputs.count}
                                    </span>
                                ) : null}
                            </button>
                        </div>

                        <div className="mt-4">
                            {effectiveTab === 'logs' ? (
                                <JobLogView
                                    key={selectedJob.id}
                                    jobId={selectedJob.id}
                                    active={isActiveJob(selectedJob)}
                                />
                            ) : (
                                <div>
                                    {selectedJob.runtime_mode === 'demo' ? (
                                        <div className="prose-note mb-4 flex items-start gap-2.5 !py-3 text-xs leading-relaxed">
                                            <FileText
                                                className="mt-0.5 size-4 shrink-0"
                                                aria-hidden="true"
                                            />
                                            <span>
                                                <strong className="font-semibold">
                                                    Demo runtime.
                                                </strong>{' '}
                                                These files are clearly marked simulation
                                                placeholders, not trained model weights.
                                            </span>
                                        </div>
                                    ) : null}
                                    <div className="flex flex-wrap items-center justify-between gap-3">
                                        <div>
                                            <h3 className="text-base font-semibold">Outputs</h3>
                                            <p className="mt-0.5 text-xs text-muted-foreground">
                                                {outputs
                                                    ? `${pluralize(outputs.count, 'file')}${outputs.total_size > 0 ? ` · ${formatBytes(outputs.total_size)}` : ''}`
                                                    : 'Collecting output files…'}
                                            </p>
                                        </div>
                                        <div className="flex flex-wrap items-center gap-2">
                                            <a
                                                href={configHref}
                                                className={cx(
                                                    'btn btn-primary btn-sm',
                                                    !outputsAvailable &&
                                                        'pointer-events-none opacity-40'
                                                )}
                                                aria-disabled={!outputsAvailable}
                                            >
                                                <Download /> Download all
                                            </a>
                                        </div>
                                    </div>
                                    {outputsQuery.isPending ? (
                                        <div
                                            className="mt-4 flex flex-col gap-3"
                                            aria-hidden="true"
                                        >
                                            {[0, 1, 2].map((index) => (
                                                <div
                                                    key={index}
                                                    className="skeleton h-12 w-full !rounded-[10px]"
                                                />
                                            ))}
                                        </div>
                                    ) : outputsQuery.isError ? (
                                        <div
                                            className="prose-note mt-4 flex flex-wrap items-center justify-between gap-3 text-xs"
                                            role="alert"
                                        >
                                            <span>Output files could not be listed.</span>
                                            <button
                                                type="button"
                                                className="btn btn-sm"
                                                onClick={() => void outputsQuery.refetch()}
                                            >
                                                Try again
                                            </button>
                                        </div>
                                    ) : !outputs || outputs.files.length === 0 ? (
                                        <div className="dashed-state mt-4 px-5 py-8 text-center text-xs leading-relaxed">
                                            {outputEmptyMessage(selectedJob.status)}
                                        </div>
                                    ) : (
                                        <ul className="mt-3 flex flex-col">
                                            {outputs.files.map((file) => (
                                                <li
                                                    key={file.path}
                                                    className="flex min-w-0 items-center gap-3 border-b border-border py-3 last:border-b-0"
                                                >
                                                    <span
                                                        className={cx(
                                                            'tag shrink-0',
                                                            outputTagTones[file.kind] ??
                                                                'tag-neutral'
                                                        )}
                                                    >
                                                        {outputKindLabel(file.kind)}
                                                    </span>
                                                    <div className="min-w-0 flex-1">
                                                        <p
                                                            className="truncate font-mono text-xs"
                                                            title={file.path}
                                                        >
                                                            {file.path}
                                                        </p>
                                                        <p className="mt-1 text-[11px] text-muted-foreground">
                                                            {formatBytes(file.size)} ·{' '}
                                                            {formatDateTime(file.modified_at)}
                                                        </p>
                                                    </div>
                                                    <a
                                                        href={file.download_url}
                                                        download
                                                        className="btn btn-quiet btn-icon shrink-0"
                                                        aria-label={`Download ${file.path}`}
                                                        title={`Download ${file.name}`}
                                                    >
                                                        <Download />
                                                    </a>
                                                </li>
                                            ))}
                                        </ul>
                                    )}
                                    {outputs?.run_dir ? (
                                        <p className="mt-4 text-[11px] leading-relaxed break-all text-muted-foreground">
                                            Run folder:{' '}
                                            <span className="font-mono">{outputs.run_dir}</span>
                                        </p>
                                    ) : null}
                                </div>
                            )}
                        </div>
                    </section>
                </div>
            )}

            <ConfirmDialog
                open={confirmCancel && Boolean(selectedJob)}
                title={
                    selectedJob?.status === 'queued'
                        ? `Remove “${selectedJob.name}” from the queue?`
                        : `Stop “${selectedJob?.name ?? 'this job'}”?`
                }
                description={
                    selectedJob?.status === 'queued'
                        ? 'The job will be marked cancelled and will not start. You can retry it later.'
                        : 'The whole trainer process tree will be stopped. Partial logs and outputs stay available, and the job can be retried.'
                }
                confirmLabel={
                    selectedJob?.status === 'queued' ? 'Cancel queued job' : 'Stop the job'
                }
                destructive
                pending={cancelJob.isPending}
                onConfirm={() => {
                    if (selectedJob) cancelJob.mutate(selectedJob.id)
                }}
                onClose={() => setConfirmCancel(false)}
            />
            <ConfirmDialog
                open={confirmDelete && Boolean(selectedJob)}
                title={`Delete “${selectedJob?.name ?? 'this job'}”?`}
                description="This removes the job record and its saved TOML and log snapshot. Collected training outputs stay in the workspace."
                confirmLabel="Delete job"
                destructive
                pending={deleteJob.isPending}
                onConfirm={() => {
                    if (selectedJob) deleteJob.mutate(selectedJob.id)
                }}
                onClose={() => setConfirmDelete(false)}
            />
            <Modal
                open={configOpen && Boolean(selectedJob)}
                title={selectedJob ? `${selectedJob.name} · training config` : 'Training config'}
                description="Immutable snapshot used for this job (train.toml)."
                onClose={() => setConfigOpen(false)}
                size="lg"
            >
                {selectedJob ? (
                    <CodeBlock
                        code={selectedJob.config_toml}
                        maxHeight={460}
                        ariaLabel="Job training config"
                    />
                ) : null}
            </Modal>
        </div>
    )
}

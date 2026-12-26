import { api, errorMessage } from '@/api/client'
import { queryKeys, useDownloads, usePresets, useSystemStatus } from '@/api/hooks'
import type { DownloadTask, Preset } from '@/api/types'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { EmptyState } from '@/components/ui/EmptyState'
import { PageHeader } from '@/components/ui/PageHeader'
import { clampPercent, formatBytes } from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore } from '@/store/uiStore'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ArrowRight, CircleAlert, Download, ExternalLink, Layers, RotateCcw } from 'lucide-react'

const setupCommands = [
    '# Install the Hugging Face CLI once',
    'pip install -U "huggingface_hub[cli]"',
    '',
    '# Download a repository',
    'hf download <repo> --local-dir models/<folder>',
    '',
    '# Gated repositories: accept the license, then set HF_TOKEN',
    'export HF_TOKEN=hf_...    # Linux / WSL 2 / Docker'
].join('\n')

const basics = [
    [
        'One-click downloads',
        'Download model starts a background fetch into the workspace models folder using your saved HF token. Complete files are skipped, so retries and pre-downloads are fast.'
    ],
    [
        'Gated repositories',
        'Accept the model license on Hugging Face first. HF_TOKEN is used for gated downloads and is inherited by real training runs.'
    ],
    [
        'Automatic before training',
        'If you skip this page, starting a real training run downloads missing model files automatically before launching the trainer. Fresh form drafts use the same workspace paths.'
    ]
]

function repoUrl(repo: string): string {
    return `https://huggingface.co/${repo}`
}

function workspaceModelRoot(workspace: string | undefined, presetId: string): string {
    if (!workspace) return `models/${presetId}`
    return `${workspace.replace(/[\\/]+$/, '')}/models/${presetId}`
}

function downloadCommands(preset: Preset, workspace: string | undefined): string {
    const filesByRepo = new Map<string, string[]>()
    for (const download of preset.downloads) {
        const files = filesByRepo.get(download.repo) ?? []
        for (const file of download.files) {
            if (!files.includes(file)) files.push(file)
        }
        filesByRepo.set(download.repo, files)
    }
    return [...filesByRepo.entries()]
        .map(([repo, files]) => {
            const fileArgs = files.length > 0 ? ` ${files.join(' ')}` : ''
            const destination = `${workspaceModelRoot(workspace, preset.id)}/${repo}`
            return `hf download ${repo}${fileArgs} --local-dir ${destination}`
        })
        .join('\n')
}

function progressPercent(task: DownloadTask): number {
    if (!task.total_bytes || task.total_bytes <= 0) return 0
    return clampPercent((task.downloaded_bytes / task.total_bytes) * 100)
}

function progressLabel(task: DownloadTask): string {
    const parts = [
        `${task.files_downloaded} / ${task.files_total || '?'} files`,
        formatBytes(task.downloaded_bytes)
    ]
    if (task.total_bytes) parts.push(`of ${formatBytes(task.total_bytes)}`)
    return parts.join(' · ')
}

export function DownloadsPage() {
    const presetsQuery = usePresets()
    const downloadsQuery = useDownloads()
    const statusQuery = useSystemStatus()
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const go = useUiStore((state) => state.go)
    const presets = presetsQuery.data?.presets
    const downloads = downloadsQuery.data
    const workspace = statusQuery.data?.paths.workspace
    const startDownload = useMutation({
        mutationFn: (presetId: string) =>
            api.post<{ task: DownloadTask }>('/api/downloads', { preset_id: presetId }),
        onSuccess: (response) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.downloads })
            pushToast({
                tone: 'info',
                title: 'Model download started',
                message: `${response.task.preset_name} is downloading in the background. You can keep working.`
            })
        },
        onError: (error) =>
            pushToast({
                tone: 'error',
                title: 'Could not start the download',
                message: errorMessage(error)
            })
    })

    if (presetsQuery.isPending) {
        return (
            <div>
                <PageHeader
                    title="Model downloads"
                    description="Loading model presets and their official download locations…"
                />
                <div className="mt-8 grid gap-5 xl:grid-cols-2" aria-hidden="true">
                    {[0, 1, 2, 3].map((index) => (
                        <div key={index} className="card flex flex-col gap-4 p-6">
                            <div className="skeleton h-5 w-24" />
                            <div className="skeleton h-7 w-48" />
                            <div className="skeleton h-24 w-full" />
                        </div>
                    ))}
                </div>
            </div>
        )
    }
    if (presetsQuery.isError) {
        return (
            <div>
                <PageHeader
                    title="Model downloads"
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
    if (!presets || presets.length === 0) {
        return (
            <div>
                <PageHeader title="Model downloads" />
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

    return (
        <div>
            <PageHeader
                title={
                    <>
                        Download the weights,{' '}
                        <span className="marker marker-cyan marker-animate">then train.</span>
                    </>
                }
                description="Every preset links to the Hugging Face repositories and files upstream expects. Copy a download command, fetch the artifacts where your runtime can see them, then point the training form at them."
            />

            <section aria-labelledby="download-basics-heading" className="card mt-8 p-5 sm:p-6">
                <p className="eyebrow">Before you download</p>
                <h2
                    id="download-basics-heading"
                    className="mt-2 text-2xl leading-tight font-bold tracking-[-0.02em]"
                >
                    Official repositories, your workspace
                </h2>
                <div className="mt-5 grid gap-4 lg:grid-cols-3">
                    {basics.map(([title, text], index) => (
                        <div key={title} className="rounded-xl bg-background p-4">
                            <span
                                className={
                                    index === 0
                                        ? 'tag tag-yellow'
                                        : index === 1
                                          ? 'tag tag-cyan'
                                          : 'tag tag-pink'
                                }
                            >
                                {title}
                            </span>
                            <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                                {text}
                            </p>
                        </div>
                    ))}
                </div>
                <div className="mt-5">
                    <CodeBlock
                        code={setupCommands}
                        maxHeight={220}
                        ariaLabel="Hugging Face CLI download basics"
                    />
                </div>
            </section>

            <div className="mt-6 grid gap-5 xl:grid-cols-2">
                {presets.map((preset) => {
                    const task = downloads?.tasks.find((item) => item.preset_id === preset.id)
                    const presetStatus = downloads?.presets.find(
                        (item) => item.preset_id === preset.id
                    )
                    const active = Boolean(
                        task && (task.status === 'queued' || task.status === 'running')
                    )
                    const starting =
                        startDownload.isPending && startDownload.variables === preset.id
                    return (
                        <section
                            key={preset.id}
                            id={`download-${preset.id}`}
                            aria-labelledby={`download-${preset.id}-heading`}
                            className="card flex min-w-0 flex-col p-5 sm:p-6"
                        >
                            <div className="flex items-start justify-between gap-3">
                                <div className="min-w-0">
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="tag tag-yellow">
                                            {preset.media_kind === 'image' ? 'Image' : 'Video'}
                                        </span>
                                        <span className="font-mono text-xs text-muted-foreground">
                                            {preset.model_type}
                                        </span>
                                        {presetStatus?.downloaded ? (
                                            <span className="tag tag-cyan">Downloaded</span>
                                        ) : null}
                                    </div>
                                    <h2
                                        id={`download-${preset.id}-heading`}
                                        className="mt-3 text-2xl leading-tight font-bold tracking-[-0.02em]"
                                    >
                                        {preset.name}
                                    </h2>
                                </div>
                                <div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
                                    <button
                                        type="button"
                                        className="btn btn-sm"
                                        onClick={() => startDownload.mutate(preset.id)}
                                        disabled={active || starting}
                                    >
                                        {active || starting ? (
                                            <span className="spinner" aria-hidden="true" />
                                        ) : (
                                            <Download />
                                        )}
                                        {active || starting
                                            ? 'Downloading…'
                                            : presetStatus?.downloaded
                                              ? 'Download again'
                                              : 'Download model'}
                                    </button>
                                    <button
                                        type="button"
                                        className="btn btn-quiet btn-sm shrink-0"
                                        onClick={() => go('training', preset.id)}
                                    >
                                        Configure <ArrowRight />
                                    </button>
                                </div>
                            </div>

                            <ul className="mt-5 flex flex-1 flex-col gap-3.5">
                                {preset.downloads.map((download, index) => (
                                    <li
                                        key={`${download.repo}-${download.label}-${index}`}
                                        className="rounded-xl bg-background p-4"
                                    >
                                        <p className="text-sm font-semibold">{download.label}</p>
                                        <a
                                            href={repoUrl(download.repo)}
                                            target="_blank"
                                            rel="noreferrer"
                                            className="link-underline mt-1 inline-flex items-start gap-1 font-mono text-xs break-all"
                                        >
                                            {download.repo}
                                            <ExternalLink
                                                className="mt-0.5 size-3.5 shrink-0"
                                                aria-hidden="true"
                                            />
                                        </a>
                                        {download.files.length > 0 ? (
                                            <ul className="mt-2 flex flex-col gap-1 font-mono text-[0.7rem] leading-relaxed break-all text-muted-foreground">
                                                {download.files.map((file) => (
                                                    <li key={file}>{file}</li>
                                                ))}
                                            </ul>
                                        ) : (
                                            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                                                Download the whole repository folder.
                                            </p>
                                        )}
                                        {download.note ? (
                                            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                                                {download.note}
                                            </p>
                                        ) : null}
                                    </li>
                                ))}
                            </ul>

                            {active && task ? (
                                <div
                                    className="mt-4 rounded-xl border border-border bg-background p-4"
                                    role="status"
                                >
                                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                        <span className="font-semibold">
                                            Downloading model files…
                                        </span>
                                        <span className="tabular text-muted-foreground">
                                            {progressLabel(task)}
                                        </span>
                                    </div>
                                    <div
                                        className="mt-2 h-2 overflow-hidden rounded-full bg-muted"
                                        aria-hidden="true"
                                    >
                                        <div
                                            className="h-full rounded-full bg-brand-yellow transition-[width]"
                                            style={{ width: `${progressPercent(task)}%` }}
                                        />
                                    </div>
                                    <p className="mt-2 text-xs leading-relaxed break-all text-muted-foreground">
                                        {task.current_file
                                            ? `Downloading ${task.current_file}`
                                            : 'Preparing download…'}
                                    </p>
                                </div>
                            ) : task?.status === 'failed' ? (
                                <div
                                    className="prose-note mt-4 flex items-start gap-2.5 text-xs leading-relaxed"
                                    role="alert"
                                >
                                    <CircleAlert
                                        className="mt-0.5 size-4 shrink-0"
                                        aria-hidden="true"
                                    />
                                    <span>
                                        Download failed:{' '}
                                        {task.error ?? 'Check the backend log for details.'}
                                    </span>
                                </div>
                            ) : task?.status === 'completed' ? (
                                <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
                                    Downloaded to{' '}
                                    <code className="font-mono break-all">{task.destination}</code>.
                                </p>
                            ) : null}

                            <details className="mt-4 rounded-xl border border-border bg-background p-4">
                                <summary className="flex cursor-pointer items-center gap-2 text-sm font-semibold">
                                    <Download className="size-4" aria-hidden="true" />
                                    Download command
                                </summary>
                                <div className="mt-3">
                                    <CodeBlock
                                        code={downloadCommands(preset, workspace)}
                                        maxHeight={220}
                                        ariaLabel={`${preset.name} download commands`}
                                    />
                                </div>
                            </details>
                        </section>
                    )
                })}
            </div>
        </div>
    )
}

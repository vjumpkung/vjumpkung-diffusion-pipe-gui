import { api, errorMessage } from '@/api/client'
import { queryKeys, useSystemStatus } from '@/api/hooks'
import type { HFTokenStatus, RuntimeInfo, SystemPaths, SystemStatus } from '@/api/types'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { EmptyState } from '@/components/ui/EmptyState'
import { TextField } from '@/components/ui/Field'
import { PageHeader } from '@/components/ui/PageHeader'
import { cx, formatBytes } from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore } from '@/store/uiStore'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CircleAlert, Download, FolderOpen, Gauge, KeyRound, RefreshCw, Server } from 'lucide-react'
import { useState } from 'react'

function shellQuote(value: string): string {
    return `'${value.replaceAll("'", "'\\''")}'`
}

function environmentPreview(status: SystemStatus): string {
    const runtime = status.runtime
    return [
        `export DIFFUSION_PIPE_GUI_RUNTIME=${shellQuote(runtime.mode)}`,
        `export DIFFUSION_PIPE_GUI_WORKSPACE_ROOT=${shellQuote(status.paths.workspace)}`,
        `export DIFFUSION_PIPE_GUI_DATA_ROOT=${shellQuote(status.paths.data)}`,
        `export DIFFUSION_PIPE_GUI_DP_DIR=${shellQuote(runtime.dp_dir)}`,
        `export DIFFUSION_PIPE_GUI_DP_PYTHON=${shellQuote(runtime.python_executable)}`,
        `export DIFFUSION_PIPE_GUI_DP_LAUNCHER=${shellQuote(runtime.launcher)}`,
        `export DIFFUSION_PIPE_GUI_MAX_UPLOAD_BYTES=${shellQuote(String(status.limits.max_upload_bytes))}`,
        '',
        '# Optional; never displayed here. Restart the backend after changing it:',
        "# export DIFFUSION_PIPE_GUI_PASSWORD='…'",
        '# export DIFFUSION_PIPE_GUI_COOKIE_SECURE=1   # behind direct HTTPS',
        '# export HF_TOKEN=hf_…   # fallback; a token saved in Settings takes precedence'
    ].join('\n')
}

function InfoRow({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
    return (
        <div className="min-w-0">
            <dt className="eyebrow !text-[10px]">{label}</dt>
            <dd
                className={cx(
                    'mt-1 text-sm leading-relaxed break-words',
                    mono && 'font-mono text-xs leading-relaxed'
                )}
            >
                {value}
            </dd>
        </div>
    )
}

function RuntimeDetails({ runtime }: { runtime: RuntimeInfo }) {
    return (
        <dl className="mt-5 grid gap-x-6 gap-y-4 sm:grid-cols-2">
            <InfoRow
                label="Mode"
                value={runtime.mode === 'demo' ? 'Demo (simulation)' : 'DeepSpeed'}
            />
            <InfoRow label="Ready" value={runtime.ready ? 'Yes' : 'No — see the problem above'} />
            <InfoRow label="Host platform" value={runtime.platform} mono />
            <InfoRow label="Working directory" value={runtime.working_dir} mono />
            <InfoRow label="Train script" value={runtime.train_script} mono />
            <InfoRow label="Python interpreter" value={runtime.python_executable} mono />
            <InfoRow label="Launcher" value={runtime.launcher} mono />
            <InfoRow
                label="Upstream commit"
                value={
                    runtime.upstream_commit ??
                    'Not detected (checkout missing or not a git repository)'
                }
                mono={Boolean(runtime.upstream_commit)}
            />
        </dl>
    )
}

function PathDetails({ paths }: { paths: SystemPaths }) {
    return (
        <dl className="mt-5 grid gap-x-6 gap-y-4 sm:grid-cols-2">
            <InfoRow label="Workspace root" value={paths.workspace} mono />
            <InfoRow label="App data & job snapshots" value={paths.data} mono />
            <InfoRow label="Job folders & logs" value={paths.jobs} mono />
            <InfoRow label="Managed datasets" value={paths.datasets} mono />
            <InfoRow label="Training output root" value={paths.training_runs} mono />
        </dl>
    )
}

const behaviorNotes = [
    'One job runs at a time. Queueing never starts a worker; Start next claims the oldest queued run.',
    'Each job stores an immutable copy of train.toml and dataset.toml, so later dataset edits do not change queued runs.',
    'Training subprocesses are launched as an argument list, never through a shell.',
    'Missing model files download automatically before a first real training run. Pre-download them from the Downloads page to save time.',
    'Deleting a job removes its record and log snapshot. Collected files under training_runs are left in place.'
]

export function SettingsPage() {
    const queryClient = useQueryClient()
    const go = useUiStore((state) => state.go)
    const pushToast = useToastStore((state) => state.push)
    const statusQuery = useSystemStatus()
    const status = statusQuery.data
    const [tokenDraft, setTokenDraft] = useState('')
    const saveToken = useMutation({
        mutationFn: () => api.put<HFTokenStatus>('/api/settings/hf-token', { token: tokenDraft }),
        onSuccess: (result) => {
            setTokenDraft('')
            void queryClient.invalidateQueries({ queryKey: queryKeys.system })
            pushToast({
                tone: 'success',
                title: 'Hugging Face token saved',
                message:
                    result.source === 'settings'
                        ? 'Gated downloads and real training runs now use the saved token.'
                        : 'Token status was refreshed.'
            })
        },
        onError: (error) =>
            pushToast({
                tone: 'error',
                title: 'Could not save the token',
                message: errorMessage(error)
            })
    })
    const clearToken = useMutation({
        mutationFn: () => api.delete<void>('/api/settings/hf-token'),
        onSuccess: () => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.system })
            pushToast({
                tone: 'info',
                title: 'Saved HF token cleared',
                message: 'The app falls back to HF_TOKEN from the environment, if one is set.'
            })
        },
        onError: (error) =>
            pushToast({
                tone: 'error',
                title: 'Could not clear the token',
                message: errorMessage(error)
            })
    })
    const refresh = () => {
        void queryClient.invalidateQueries({ queryKey: queryKeys.system })
        void queryClient.invalidateQueries({ queryKey: queryKeys.resources })
    }
    const header = (
        <PageHeader
            title={
                <>
                    <span className="marker marker-pink marker-animate">Settings</span>
                </>
            }
            description="How this instance is wired at startup. Runtime paths and authentication come from environment variables; the Hugging Face token can also be saved here for downloads and training."
            actions={
                <button
                    type="button"
                    className="btn"
                    onClick={refresh}
                    disabled={statusQuery.isFetching}
                >
                    <RefreshCw
                        className={statusQuery.isFetching ? 'motion-safe:animate-spin' : ''}
                    />
                    Refresh
                </button>
            }
        />
    )

    if (statusQuery.isPending) {
        return (
            <div>
                {header}
                <div
                    className="mt-8 grid gap-6 xl:grid-cols-[minmax(0,1fr)_20rem]"
                    aria-hidden="true"
                >
                    <div className="card skeleton h-72 w-full !rounded-[14px]" />
                    <div className="card skeleton h-72 w-full !rounded-[14px]" />
                </div>
            </div>
        )
    }
    if (statusQuery.isError || !status) {
        return (
            <div>
                {header}
                <div className="mt-8">
                    <EmptyState
                        icon={<Server />}
                        title="Settings could not be loaded"
                        description="The backend did not return its effective environment."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => void statusQuery.refetch()}
                            >
                                Try again
                            </button>
                        }
                    />
                </div>
            </div>
        )
    }

    const runtime = status.runtime
    const uploadLimit = formatBytes(status.limits.max_upload_bytes)
    return (
        <div>
            {header}
            {runtime.mode === 'demo' ? (
                <div className="prose-note mt-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="flex items-start gap-2.5">
                        <CircleAlert className="mt-1 size-4 shrink-0" aria-hidden="true" />
                        <span>
                            <strong className="font-semibold">Demo runtime is on.</strong> Every
                            queued job runs the built-in simulation, not GPU training. Outputs say{' '}
                            <span className="font-mono text-xs">SIMULATION ONLY</span>.
                        </span>
                    </div>
                    <button
                        type="button"
                        className="btn btn-sm shrink-0 self-start sm:self-auto"
                        onClick={() => go('deploy')}
                    >
                        Switch to real training
                    </button>
                </div>
            ) : null}

            <div className="mt-6 grid gap-6 xl:grid-cols-[minmax(0,1fr)_20rem]">
                <div className="flex min-w-0 flex-col gap-6">
                    <section aria-labelledby="runtime-settings-heading" className="card p-5 sm:p-6">
                        <div className="flex flex-wrap items-start justify-between gap-3">
                            <div className="flex items-start gap-3">
                                <span className="inline-flex size-10 shrink-0 items-center justify-center rounded-full bg-card text-foreground">
                                    <Gauge className="size-5" aria-hidden="true" />
                                </span>
                                <div>
                                    <h2
                                        id="runtime-settings-heading"
                                        className="text-xl leading-tight font-bold tracking-[-0.01em]"
                                    >
                                        Training runtime
                                    </h2>
                                    <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                                        {runtime.description}
                                    </p>
                                </div>
                            </div>
                            <span
                                className={cx(
                                    'tag shrink-0',
                                    runtime.mode === 'demo'
                                        ? 'tag-pink'
                                        : runtime.ready
                                          ? 'tag-cyan'
                                          : 'tag-yellow'
                                )}
                            >
                                {runtime.mode === 'demo'
                                    ? 'Demo · ready'
                                    : runtime.ready
                                      ? 'DeepSpeed · ready'
                                      : 'DeepSpeed · not ready'}
                            </span>
                        </div>
                        {!runtime.ready && runtime.problem ? (
                            <div className="prose-note mt-4 flex items-start gap-2.5" role="alert">
                                <CircleAlert
                                    className="mt-1 size-4 shrink-0 text-destructive"
                                    aria-hidden="true"
                                />
                                <div className="min-w-0">
                                    <p className="text-sm font-semibold">{runtime.problem}</p>
                                    {runtime.hint ? (
                                        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                                            {runtime.hint}
                                        </p>
                                    ) : null}
                                </div>
                            </div>
                        ) : null}
                        <RuntimeDetails runtime={runtime} />
                    </section>

                    <section aria-labelledby="paths-settings-heading" className="card p-5 sm:p-6">
                        <div className="flex items-start gap-3">
                            <span className="inline-flex size-10 shrink-0 items-center justify-center rounded-full bg-card text-foreground">
                                <FolderOpen className="size-5" aria-hidden="true" />
                            </span>
                            <div>
                                <h2
                                    id="paths-settings-heading"
                                    className="text-xl leading-tight font-bold tracking-[-0.01em]"
                                >
                                    Workspace &amp; data
                                </h2>
                                <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                                    Training writes only inside these managed areas. Model files may
                                    be read from anywhere the runtime can see.
                                </p>
                            </div>
                        </div>
                        <PathDetails paths={status.paths} />
                    </section>

                    <section
                        aria-labelledby="hf-token-settings-heading"
                        className="card p-5 sm:p-6"
                    >
                        <div className="flex items-start gap-3">
                            <span className="inline-flex size-10 shrink-0 items-center justify-center rounded-full bg-card text-foreground">
                                <Download className="size-5" aria-hidden="true" />
                            </span>
                            <div>
                                <h2
                                    id="hf-token-settings-heading"
                                    className="text-xl leading-tight font-bold tracking-[-0.01em]"
                                >
                                    Hugging Face access
                                </h2>
                                <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                                    Save a Hugging Face token for gated model downloads and training
                                    runs. It is stored locally under the app data folder and is
                                    never returned by the API or written to snapshots and logs.
                                </p>
                            </div>
                        </div>
                        <div className="mt-4 flex flex-wrap items-center gap-2">
                            <span
                                className={cx(
                                    'tag',
                                    status.hf_token_configured ? 'tag-cyan' : 'tag-neutral'
                                )}
                            >
                                {status.hf_token_source === 'settings'
                                    ? 'Saved in Settings'
                                    : status.hf_token_source === 'environment'
                                      ? 'Using environment HF_TOKEN'
                                      : 'No token configured'}
                            </span>
                        </div>
                        <form
                            className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-end"
                            onSubmit={(event) => {
                                event.preventDefault()
                                if (tokenDraft.trim()) saveToken.mutate()
                            }}
                        >
                            <TextField
                                id="hf-token"
                                className="min-w-0 flex-1"
                                label="Hugging Face token"
                                type="password"
                                mono
                                value={tokenDraft}
                                onChange={setTokenDraft}
                                placeholder={
                                    status.hf_token_configured
                                        ? 'Enter a new token to replace the saved one'
                                        : 'hf_…'
                                }
                                help="Used for gated model downloads and passed to real training runs as HF_TOKEN."
                                autoComplete="off"
                                maxLength={512}
                            />
                            <button
                                type="submit"
                                className="btn btn-primary shrink-0"
                                disabled={!tokenDraft.trim() || saveToken.isPending}
                            >
                                {saveToken.isPending ? (
                                    <span className="spinner" aria-hidden="true" />
                                ) : (
                                    <Download />
                                )}
                                Save token
                            </button>
                        </form>
                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                            <p className="text-xs leading-relaxed text-muted-foreground">
                                {status.hf_token_source === 'environment'
                                    ? 'The environment HF_TOKEN is active. Saving a token here overrides it; clearing falls back to the environment value.'
                                    : status.hf_token_source === 'settings'
                                      ? 'The token is saved locally. Clearing it falls back to HF_TOKEN from the environment, if any.'
                                      : 'You can also provide HF_TOKEN in the environment; a token saved here takes precedence.'}
                            </p>
                            {status.hf_token_source === 'settings' ? (
                                <button
                                    type="button"
                                    className="btn btn-quiet btn-sm shrink-0"
                                    onClick={() => clearToken.mutate()}
                                    disabled={clearToken.isPending}
                                >
                                    {clearToken.isPending ? (
                                        <span className="spinner" aria-hidden="true" />
                                    ) : null}
                                    Clear saved token
                                </button>
                            ) : null}
                        </div>
                    </section>

                    <section aria-labelledby="env-settings-heading" className="card p-5 sm:p-6">
                        <div className="flex flex-col gap-1.5">
                            <h2
                                id="env-settings-heading"
                                className="text-xl leading-tight font-bold tracking-[-0.01em]"
                            >
                                Effective environment
                            </h2>
                            <p className="text-sm leading-relaxed text-muted-foreground">
                                The values this backend resolved at startup. Copy them into your
                                launcher or container configuration; never commit real passwords.
                            </p>
                        </div>
                        <div className="mt-4">
                            <CodeBlock
                                code={environmentPreview(status)}
                                maxHeight={340}
                                ariaLabel="Effective backend environment"
                            />
                        </div>
                    </section>
                </div>

                <div className="flex min-w-0 flex-col gap-6">
                    <section aria-labelledby="auth-settings-heading" className="card p-5">
                        <div className="flex items-center gap-2.5">
                            <KeyRound className="size-4 text-muted-foreground" aria-hidden="true" />
                            <h2
                                id="auth-settings-heading"
                                className="text-xl font-bold tracking-[-0.01em]"
                            >
                                Authentication
                            </h2>
                        </div>
                        <div className="mt-3 flex items-center gap-2">
                            <span
                                className={cx(
                                    'tag',
                                    status.auth_required ? 'tag-cyan' : 'tag-neutral'
                                )}
                            >
                                {status.auth_required ? 'Password required' : 'No password set'}
                            </span>
                            {status.authenticated ? (
                                <span className="text-xs text-muted-foreground">
                                    You are signed in
                                </span>
                            ) : null}
                        </div>
                        <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                            {status.auth_required
                                ? 'API requests require a session cookie or Bearer password. Sessions live in memory for 12 hours and are lost when the backend restarts.'
                                : 'This instance is open to anyone who can reach its URL. Set DIFFUSION_PIPE_GUI_PASSWORD before starting the backend to require a password. The Docker entrypoint generates a random one automatically unless you explicitly opt out.'}
                        </p>
                        <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
                            Passwords are never written to job snapshots, logs or this page. Sign
                            out from the sidebar when you are finished on a shared instance.
                        </p>
                    </section>

                    <section aria-labelledby="limits-settings-heading" className="card p-5">
                        <h2
                            id="limits-settings-heading"
                            className="text-xl font-bold tracking-[-0.01em]"
                        >
                            Limits &amp; behavior
                        </h2>
                        <dl className="mt-4 grid gap-4">
                            <InfoRow
                                label="Worker concurrency"
                                value="1 job at a time; Start next claims the oldest queued run."
                            />
                            <InfoRow
                                label="Upload limit per file"
                                value={`${uploadLimit} (${status.limits.max_upload_bytes.toLocaleString()} bytes)`}
                            />
                            <InfoRow
                                label="Auth session lifetime"
                                value="12 hours, in backend memory only"
                            />
                            <InfoRow label="GUI version" value={status.version} />
                        </dl>
                        <ul className="mt-5 flex flex-col gap-3 border-t border-border pt-4">
                            {behaviorNotes.map((note) => (
                                <li
                                    key={note}
                                    className="flex items-start gap-2.5 text-xs leading-relaxed text-muted-foreground"
                                >
                                    <span
                                        className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-brand-pink"
                                        aria-hidden="true"
                                    />
                                    <span>{note}</span>
                                </li>
                            ))}
                        </ul>
                    </section>

                    <section className="card p-5">
                        <p className="eyebrow">Upstream pin</p>
                        <h2 className="mt-2 text-lg leading-tight font-bold tracking-[-0.01em]">
                            tdrussell/diffusion-pipe
                        </h2>
                        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                            Curated presets follow the upstream documentation at commit{' '}
                            <span className="font-mono">fa36dcc</span> (2026-12-10). Your installed
                            checkout is reported above. Model support and option names can change
                            upstream; use the Deploy guide to update deliberately.
                        </p>
                        <a
                            href={status.upstream.repo_url}
                            target="_blank"
                            rel="noreferrer"
                            className="link-underline mt-4 inline-block text-sm"
                        >
                            Open upstream repository
                        </a>
                    </section>
                </div>
            </div>
        </div>
    )
}

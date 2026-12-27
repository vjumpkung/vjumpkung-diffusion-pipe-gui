import { useSystemStatus } from '@/api/hooks'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { PageHeader } from '@/components/ui/PageHeader'
import { cx } from '@/lib/format'
import { useUiStore } from '@/store/uiStore'
import { CircleAlert, Cloud, HardDrive, Laptop, ShieldCheck } from 'lucide-react'

const localCommands = [
    '# From the repository root (Linux or WSL 2)',
    'bash scripts/install.sh',
    '',
    'bash run.sh                    # pywebview window',
    'bash run.sh --browser          # browser UI on :8000',
    'bash run.sh --browser --demo   # clearly labelled simulation'
].join('\n')

const dockerCommands = [
    '# Build from this checkout, then push to a registry your GPU host can pull from',
    'docker build -f docker/Dockerfile -t diffusion-pipe-gui:latest .',
    'docker tag diffusion-pipe-gui:latest <registry>/diffusion-pipe-gui:latest',
    'docker push <registry>/diffusion-pipe-gui:latest'
].join('\n')

const runCommands = [
    'docker run --rm --gpus all -p 8000:8000 -p 8888:8888 \\',
    '  -v diffusion-pipe-workspace:/workspace \\',
    '  -e HF_TOKEN -e DIFFUSION_PIPE_GUI_PASSWORD -e JUPYTER_TOKEN \\',
    '  -e DIFFUSION_PIPE_GUI_RUNTIME=deepspeed \\',
    '  <registry>/diffusion-pipe-gui:latest'
].join('\n')

const runpodSettings = [
    'Image     <registry>/diffusion-pipe-gui:latest',
    'HTTP port 8000 (GUI), 8888 (JupyterLab)',
    'Volume    /workspace',
    'Env       HF_TOKEN, DIFFUSION_PIPE_GUI_PASSWORD, JUPYTER_TOKEN',
    '',
    '# Open the pod proxy URLs:',
    'https://<POD_ID>-8000.proxy.runpod.net',
    'https://<POD_ID>-8888.proxy.runpod.net/lab'
].join('\n')

const vastSettings = [
    'Image          <registry>/diffusion-pipe-gui:latest',
    'Container port 8000 (GUI), 8888 (JupyterLab)',
    'Volume         /workspace',
    'Env            HF_TOKEN, DIFFUSION_PIPE_GUI_PASSWORD, JUPYTER_TOKEN',
    '',
    '# Open the instance HTTP URL for port 8000 or 8888/lab'
].join('\n')

const deployCards: Array<{
    title: string
    kicker: string
    tone: string
    icon: typeof Laptop
    description: string
    code: string
}> = [
    {
        title: 'Linux or WSL 2',
        kicker: 'Local',
        tone: 'tag-yellow',
        icon: Laptop,
        description:
            'The installer builds the GUI, clones upstream diffusion-pipe with submodules, and creates its CUDA Python environment. Pick the desktop window or the browser.',
        code: localCommands
    },
    {
        title: 'RunPod',
        kicker: 'Cloud GPU',
        tone: 'tag-cyan',
        icon: Cloud,
        description:
            'Use a GPU pod with the pushed image. Attach a network volume at /workspace so models, datasets, configs and outputs survive pod restarts.',
        code: runpodSettings
    },
    {
        title: 'Vast.ai',
        kicker: 'Cloud GPU',
        tone: 'tag-pink',
        icon: HardDrive,
        description:
            'Launch an instance with the pushed image and map container ports 8000 and 8888. Keep /workspace on a volume, or mount a host path you already use for models.',
        code: vastSettings
    }
]

export function DeployPage() {
    const statusQuery = useSystemStatus()
    const go = useUiStore((state) => state.go)
    const runtime = statusQuery.data?.runtime
    return (
        <div>
            <PageHeader
                title={
                    <>
                        Run it{' '}
                        <span className="marker marker-cyan marker-animate">where the GPU is</span>
                    </>
                }
                description="The same FastAPI server and built React app run behind pywebview, in a browser tab, or inside the Docker image on RunPod and Vast.ai. Only the command that starts the trainer changes."
            />

            {runtime ? (
                <div
                    className={cx(
                        'mt-6 flex flex-col gap-3 rounded-xl px-4 py-3.5 text-sm leading-relaxed sm:flex-row sm:items-center sm:justify-between',
                        runtime.mode === 'demo' || !runtime.ready ? 'bg-note-bg' : 'card'
                    )}
                >
                    <div className="flex min-w-0 items-start gap-2.5">
                        {runtime.mode === 'demo' || !runtime.ready ? (
                            <CircleAlert className="mt-1 size-4 shrink-0" aria-hidden="true" />
                        ) : (
                            <ShieldCheck className="mt-1 size-4 shrink-0" aria-hidden="true" />
                        )}
                        <div className="min-w-0">
                            <p className="font-semibold">
                                {runtime.mode === 'demo'
                                    ? 'This workspace is in demo runtime'
                                    : runtime.ready
                                      ? 'Real DeepSpeed runtime detected'
                                      : 'Real runtime needs attention'}
                            </p>
                            <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
                                {runtime.mode === 'demo'
                                    ? 'Jobs run the built-in simulation and outputs are marked SIMULATION ONLY. Follow the steps below, then restart with the deepspeed runtime for real training.'
                                    : runtime.ready
                                      ? runtime.description
                                      : `${runtime.problem ?? ''} ${runtime.hint ?? ''}`}
                            </p>
                        </div>
                    </div>
                    <button
                        type="button"
                        className="btn btn-sm shrink-0 self-start sm:self-auto"
                        onClick={() => go('settings')}
                    >
                        View effective setup
                    </button>
                </div>
            ) : null}

            <section aria-labelledby="docker-heading" className="card mt-8 p-5 sm:p-6">
                <div className="flex flex-col gap-2">
                    <p className="eyebrow">Cloud GPU image</p>
                    <h2
                        id="docker-heading"
                        className="text-2xl leading-tight font-bold tracking-[-0.02em]"
                    >
                        One image, built for an NVIDIA GPU host
                    </h2>
                    <p className="max-w-[48rem] text-sm leading-relaxed text-muted-foreground">
                        The image pins the upstream diffusion-pipe commit, installs CUDA 13 PyTorch
                        2.9, DeepSpeed, JupyterLab and prebuilt Flash Attention 2.8.3 in its
                        training virtualenv, builds this interface, and listens on port 8000 for the
                        GUI and 8888 for JupyterLab. The repository&apos;s docker workflow publishes
                        it to ghcr.io/vjumpkung/vjumpkung-diffusion-pipe-gui; you can also build and
                        push it to your own registry.
                    </p>
                </div>
                <div className="mt-5">
                    <CodeBlock
                        code={dockerCommands}
                        maxHeight={260}
                        ariaLabel="Build and push Docker image"
                    />
                </div>
                <div className="mt-5 flex flex-col gap-2 text-sm leading-relaxed">
                    {[
                        'Choose a GPU with enough VRAM for the model and settings you selected.',
                        'Mount a persistent volume at /workspace. Models, datasets, jobs, configs and weights all live under it.',
                        'Expose HTTP ports 8000 (GUI) and 8888 (JupyterLab). Set HF_TOKEN for gated model downloads, and set your own GUI password and JupyterLab token for shared instances.',
                        'Use an NVIDIA driver that supports CUDA 13.0 (580.65.06 or newer on Linux).',
                        'Flash Attention 2.8.3 is installed by default from the official prebuilt wheel (no compiling); pass INSTALL_FLASH_ATTN=0 to omit it. It needs an Ampere-or-newer GPU (RTX 30 series and up), so RTX 20-series hosts should omit it.'
                    ].map((line) => (
                        <p key={line} className="flex items-start gap-2.5 text-muted-foreground">
                            <span
                                className="mt-2 h-2.5 w-5 shrink-0 rounded-full bg-brand-cyan"
                                aria-hidden="true"
                            />
                            <span>{line}</span>
                        </p>
                    ))}
                </div>
                <details className="mt-5 rounded-xl border border-border bg-background p-4">
                    <summary className="cursor-pointer text-sm font-semibold">
                        Run the image yourself with Docker
                    </summary>
                    <div className="mt-4">
                        <CodeBlock
                            code={runCommands}
                            maxHeight={220}
                            ariaLabel="Docker run command"
                        />
                    </div>
                </details>
            </section>

            <div className="mt-6 grid gap-5 lg:grid-cols-3">
                {deployCards.map((card) => {
                    const Icon = card.icon
                    return (
                        <section key={card.title} className="card flex min-w-0 flex-col p-5 sm:p-6">
                            <div className="flex items-center justify-between gap-3">
                                <span className={cx('tag', card.tone)}>{card.kicker}</span>
                                <Icon className="size-5 text-muted-foreground" aria-hidden="true" />
                            </div>
                            <h2 className="mt-4 text-2xl leading-tight font-bold tracking-[-0.02em]">
                                {card.title}
                            </h2>
                            <p className="mt-2 flex-1 text-sm leading-relaxed text-muted-foreground">
                                {card.description}
                            </p>
                            <div className="mt-5">
                                <CodeBlock
                                    code={card.code}
                                    maxHeight={260}
                                    ariaLabel={`${card.title} commands`}
                                />
                            </div>
                        </section>
                    )
                })}
            </div>

            <section aria-labelledby="security-heading" className="card mt-6 p-5 sm:p-6">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:gap-10">
                    <div className="lg:w-[22rem] lg:shrink-0">
                        <p className="eyebrow">Before you share a link</p>
                        <h2
                            id="security-heading"
                            className="mt-2 text-2xl leading-tight font-bold tracking-[-0.02em]"
                        >
                            Expose the workspace, not the whole machine
                        </h2>
                        <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                            Reaching the GUI means controlling training jobs and files in its
                            workspace. Keep the instance behind a strong password and HTTPS.
                        </p>
                    </div>
                    <ul className="flex min-w-0 flex-1 flex-col gap-4 text-sm leading-relaxed">
                        <li className="flex items-start gap-3">
                            <span className="tag tag-yellow mt-0.5 shrink-0">Password</span>
                            <span>
                                <code className="rounded-md bg-brand-yellow px-1.5 py-0.5 font-mono text-[0.75rem] text-ink">
                                    docker/start.sh
                                </code>{' '}
                                prints a randomly generated{' '}
                                <span className="font-mono text-xs">GUI password: …</span> at
                                startup when no password is supplied. Set{' '}
                                <span className="font-mono text-xs">
                                    DIFFUSION_PIPE_GUI_PASSWORD
                                </span>{' '}
                                yourself for a stable login. There is no fixed default password.
                            </span>
                        </li>
                        <li className="flex items-start gap-3">
                            <span className="tag tag-cyan mt-0.5 shrink-0">HTTPS</span>
                            <span>
                                Prefer the provider&apos;s HTTPS proxy URL. On a direct HTTPS setup
                                set{' '}
                                <span className="font-mono text-xs">
                                    DIFFUSION_PIPE_GUI_COOKIE_SECURE=1
                                </span>{' '}
                                so the session cookie is marked Secure. Cookies are HttpOnly and
                                SameSite=Strict.
                            </span>
                        </li>
                        <li className="flex items-start gap-3">
                            <span className="tag tag-cyan mt-0.5 shrink-0">Notebooks</span>
                            <span>
                                JupyterLab starts on port 8888 with a random{' '}
                                <span className="font-mono text-xs">JupyterLab token: …</span>{' '}
                                printed at startup when{' '}
                                <span className="font-mono text-xs">JUPYTER_TOKEN</span> is not set.
                                It can run code as root inside the container and change workspace
                                files, so protect its token like the GUI password.
                            </span>
                        </li>
                        <li className="flex items-start gap-3">
                            <span className="tag tag-pink mt-0.5 shrink-0">Opt-out</span>
                            <span>
                                For a trusted, isolated network only,{' '}
                                <span className="font-mono text-xs">
                                    DIFFUSION_PIPE_GUI_ALLOW_NO_AUTH=1
                                </span>{' '}
                                tells the container entrypoint not to generate a password and not to
                                require one. Use it deliberately.
                            </span>
                        </li>
                        <li className="flex items-start gap-3">
                            <span className="tag tag-neutral mt-0.5 shrink-0">Runtime</span>
                            <span>
                                Child training processes are started without a shell, and every path
                                written by a training form stays inside the workspace. Docker
                                defaults to real DeepSpeed; pass{' '}
                                <span className="font-mono text-xs">
                                    DIFFUSION_PIPE_GUI_RUNTIME=demo
                                </span>{' '}
                                only when you want the labelled simulation.
                            </span>
                        </li>
                    </ul>
                </div>
            </section>
        </div>
    )
}

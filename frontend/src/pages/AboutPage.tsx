import { useSystemStatus } from '@/api/hooks'
import { BrandMark } from '@/components/Brand'
import { PageHeader } from '@/components/ui/PageHeader'
import { useUiStore } from '@/store/uiStore'
import { BookOpen, Download, Layers, Palette, ShieldCheck } from 'lucide-react'

const capabilities = [
    {
        title: 'Preset-driven training',
        text: 'Thirty curated diffusion-pipe presets covering every entry on upstream’s supported-models list, from SDXL and FLUX to HiDream, Qwen-Image-2.1, MiniMax-H3-Image and LTX 2.3, with model-specific fields, VRAM-aware defaults and official Hugging Face download locations. Any other upstream option can be added as TOML.'
    },
    {
        title: 'Datasets that stay yours',
        text: 'Upload images, videos and matching .txt captions, edit captions side by side with their media, and tune resolution, aspect-ratio and frame buckets. Every job snapshots its dataset config at queue time.'
    },
    {
        title: 'A queue you can inspect',
        text: 'See the exact command, generated train.toml and dataset.toml before queueing. Then follow redacted console logs, step and epoch progress, per-file downloads or a zip of the collected run folder.'
    },
    {
        title: 'Local or on a cloud GPU',
        text: 'Run through pywebview on Linux or WSL 2, or build the Docker image for RunPod and Vast.ai. The desktop and browser versions share one UI and one backend; the cloud image adds CUDA PyTorch and DeepSpeed.'
    }
]

const stack = [
    'React 19',
    'Vite',
    'TypeScript',
    'Zustand',
    'TanStack Query',
    'FastAPI',
    'Pydantic v2',
    'Clean Architecture',
    'DeepSpeed',
    'Docker'
]

export function AboutPage() {
    const statusQuery = useSystemStatus()
    const go = useUiStore((state) => state.go)
    const version = statusQuery.data?.version ?? '0.1.0'
    return (
        <div>
            <PageHeader
                title={
                    <>
                        A calmer way to run{' '}
                        <span className="marker marker-yellow marker-animate">diffusion-pipe.</span>
                    </>
                }
                description="Diffusion Pipe GUI is a focused notebook for configuring, queueing and watching tdrussell/diffusion-pipe training runs — locally or on a rented GPU."
            />

            <section aria-labelledby="about-overview-heading" className="card mt-8 overflow-hidden">
                <div className="grid gap-8 p-6 sm:p-8 lg:grid-cols-[1.25fr_0.75fr] lg:items-center lg:gap-12">
                    <div>
                        <p className="eyebrow">Why this exists</p>
                        <h2
                            id="about-overview-heading"
                            className="mt-3 max-w-[34rem] text-[clamp(1.75rem,1.35rem+1.4vw,2.5rem)] leading-[1.2] font-bold tracking-[-0.025em]"
                        >
                            Training scripts should not need a scavenger hunt through documentation.
                        </h2>
                        <div className="mt-4 flex max-w-[40rem] flex-col gap-3 text-[0.9375rem] leading-[1.75] text-muted-foreground">
                            <p>
                                diffusion-pipe is a powerful, config-driven trainer. This workspace
                                wraps its TOML format in guided forms without hiding the generated
                                files: you always see the command and configs before a job joins the
                                queue.
                            </p>
                            <p>
                                Weights are never fetched silently: the Downloads section can
                                pre-fetch each preset from official Hugging Face repositories with
                                live progress, or a first real run can download missing managed
                                files automatically before training starts using your own HF token.
                                Nothing here claims to replace upstream; installation, GPU selection
                                and model choices stay explicit.
                            </p>
                        </div>
                        <div className="mt-5">
                            <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => go('downloads')}
                            >
                                <Download /> Model downloads
                            </button>
                        </div>
                        <div className="mt-6 flex flex-wrap gap-2">
                            {stack.map((item, index) => (
                                <span
                                    key={item}
                                    className={
                                        index % 3 === 0
                                            ? 'tag tag-yellow'
                                            : index % 3 === 1
                                              ? 'tag tag-cyan'
                                              : 'tag tag-pink'
                                    }
                                >
                                    {item}
                                </span>
                            ))}
                        </div>
                    </div>
                    <div className="flex flex-col items-start gap-5 rounded-[14px] bg-background p-6 lg:items-center lg:text-center">
                        <BrandMark className="size-24" />
                        <div>
                            <p className="font-mono text-xs text-muted-foreground">
                                Version {version}
                            </p>
                            <p className="mt-1 text-xl leading-tight font-bold tracking-[-0.02em]">
                                Diffusion Pipe GUI
                            </p>
                            <p className="mt-1 text-sm text-muted-foreground">
                                Highlighter Notebook interface
                            </p>
                        </div>
                    </div>
                </div>
            </section>

            <div className="mt-6 grid gap-5 md:grid-cols-2">
                {capabilities.map((capability, index) => {
                    const Icon =
                        index === 0
                            ? Layers
                            : index === 1
                              ? BookOpen
                              : index === 2
                                ? Palette
                                : ShieldCheck
                    return (
                        <section key={capability.title} className="card p-5 sm:p-6">
                            <span className="inline-flex size-10 items-center justify-center rounded-full bg-background text-foreground">
                                <Icon className="size-[18px]" aria-hidden="true" />
                            </span>
                            <h3 className="mt-4 text-xl leading-tight font-bold tracking-[-0.01em]">
                                {capability.title}
                            </h3>
                            <p className="mt-2 text-sm leading-[1.75] text-muted-foreground">
                                {capability.text}
                            </p>
                        </section>
                    )
                })}
            </div>

            <div className="mt-6 grid gap-5 lg:grid-cols-2">
                <section className="card p-5 sm:p-6">
                    <p className="eyebrow">Credits</p>
                    <h2 className="mt-2 text-2xl leading-tight font-bold tracking-[-0.02em]">
                        Standing on good work
                    </h2>
                    <ul className="mt-5 flex flex-col gap-4 text-sm leading-relaxed">
                        <li>
                            <a
                                href="https://github.com/tdrussell/diffusion-pipe"
                                target="_blank"
                                rel="noreferrer"
                                className="link-underline"
                            >
                                tdrussell/diffusion-pipe
                            </a>{' '}
                            by the upstream authors is the training engine. Its documentation and
                            examples are the source of truth for every generated config.
                        </li>
                        <li>
                            The interface follows the{' '}
                            <span className="font-medium text-foreground">
                                Highlighter Notebook
                            </span>{' '}
                            design system from{' '}
                            <a
                                href="https://vjump.dev"
                                target="_blank"
                                rel="noreferrer"
                                className="link-underline"
                            >
                                vjump.dev
                            </a>
                            : cool paper, graphite ink, and three highlighter pens used sparingly.
                        </li>
                        <li>
                            Model family defaults were checked against upstream&apos;s supported
                            models guide at commit{' '}
                            <span className="font-mono text-xs">fa36dcc</span>. Training behaviour
                            belongs to the pinned revision installed in your runtime.
                        </li>
                    </ul>
                </section>
                <section className="card p-5 sm:p-6">
                    <p className="eyebrow">Good to know</p>
                    <h2 className="mt-2 text-2xl leading-tight font-bold tracking-[-0.02em]">
                        What this app deliberately does not do
                    </h2>
                    <ul className="mt-5 flex flex-col gap-3.5 text-sm leading-relaxed">
                        {[
                            [
                                'No silent model downloads.',
                                'Weights only download from official Hugging Face repositories when you click Download model or start the first real run with missing files. The saved HF_TOKEN is never returned by the API or written to job snapshots and logs.'
                            ],
                            [
                                'No silent fallback.',
                                'If real DeepSpeed is unavailable, the runtime check says why. The clearly labelled demo mode is only enabled explicitly.'
                            ],
                            [
                                'No hidden secrets.',
                                'Passwords are never stored in job snapshots or logs. W&B API keys are not accepted in TOML overrides.'
                            ],
                            [
                                'No multi-user tenancy.',
                                'This is a single-workspace cockpit. Use one instance per person or team workspace, protected by a password when remote.'
                            ]
                        ].map(([title, text]) => (
                            <li key={title}>
                                <span className="font-semibold">{title}</span>{' '}
                                <span className="text-muted-foreground">{text}</span>
                            </li>
                        ))}
                    </ul>
                </section>
            </div>

            <p className="mt-8 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-5 text-xs text-muted-foreground">
                <span>Built for the tdrussell/diffusion-pipe community.</span>
                <span>Source-available under the Apache License 2.0.</span>
            </p>
        </div>
    )
}

import { cx } from '@/lib/format'

export function BrandMark({ className }: { className?: string }) {
    return (
        <svg viewBox="0 0 40 40" aria-hidden="true" className={cx('size-10 shrink-0', className)}>
            <rect
                x="1"
                y="1"
                width="38"
                height="38"
                rx="11"
                fill="var(--card)"
                stroke="var(--ink)"
                strokeWidth="1.6"
            />
            <path
                d="M9 12.5h19"
                stroke="var(--brand-yellow)"
                strokeWidth="6"
                strokeLinecap="round"
            />
            <path d="M9 20h14" stroke="var(--brand-cyan)" strokeWidth="6" strokeLinecap="round" />
            <path d="M9 27.5h18" stroke="var(--brand-pink)" strokeWidth="6" strokeLinecap="round" />
            <circle cx="31" cy="12.5" r="2.2" fill="var(--ink)" />
            <circle cx="26.5" cy="20" r="2.2" fill="var(--ink)" />
            <circle cx="30.5" cy="27.5" r="2.2" fill="var(--ink)" />
        </svg>
    )
}

export function Brand({ onClick, compact = false }: { onClick?: () => void; compact?: boolean }) {
    const body = (
        <>
            <BrandMark className={compact ? 'size-9' : 'size-10'} />
            <span className="min-w-0">
                <span className="block truncate text-base leading-tight font-bold tracking-[-0.01em]">
                    Diffusion Pipe
                </span>
                <span className="block truncate text-xs leading-tight text-muted-foreground">
                    GUI for diffusion-pipe
                </span>
            </span>
        </>
    )
    if (onClick) {
        return (
            <button
                type="button"
                onClick={onClick}
                className="-m-1 flex items-center gap-3 rounded-lg p-1 text-left"
                aria-label="Diffusion Pipe GUI home"
            >
                {body}
            </button>
        )
    }
    return <div className="flex items-center gap-3">{body}</div>
}

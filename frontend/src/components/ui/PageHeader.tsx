import { type ReactNode } from 'react'

export function PageHeader({
    title,
    description,
    actions,
    leading
}: {
    title: ReactNode
    description?: ReactNode
    actions?: ReactNode
    leading?: ReactNode
}) {
    return (
        <header className="page-enter flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
            <div className="min-w-0">
                {leading ? <div className="mb-2">{leading}</div> : null}
                <h1 className="text-[clamp(2rem,1.55rem+1.8vw,2.75rem)] leading-[1.18] font-bold tracking-[-0.02em]">
                    {title}
                </h1>
                {description ? (
                    <div className="mt-3 max-w-[42rem] text-[0.9375rem] leading-[1.7] text-muted-foreground">
                        {description}
                    </div>
                ) : null}
            </div>
            {actions ? (
                <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>
            ) : null}
        </header>
    )
}

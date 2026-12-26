import { type ReactNode } from 'react'

export function EmptyState({
    icon,
    title,
    description,
    action
}: {
    icon?: ReactNode
    title: string
    description: ReactNode
    action?: ReactNode
}) {
    return (
        <div className="dashed-state flex flex-col items-center px-6 py-12 text-center sm:py-16">
            {icon ? (
                <span className="mb-4 inline-flex size-12 items-center justify-center rounded-full bg-card text-foreground [&_svg]:size-5">
                    {icon}
                </span>
            ) : null}
            <h2 className="text-lg font-bold tracking-[-0.01em] text-foreground">{title}</h2>
            <div className="mt-2 max-w-md text-sm leading-relaxed">{description}</div>
            {action ? (
                <div className="mt-5 flex flex-wrap justify-center gap-2">{action}</div>
            ) : null}
        </div>
    )
}

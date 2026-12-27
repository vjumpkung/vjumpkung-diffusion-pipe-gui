import { cx } from '@/lib/format'
import { useToastStore, type ToastTone } from '@/store/toastStore'
import { CircleAlert, CircleCheck, Info, Sparkles, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'

const toneIcon: Record<ToastTone, typeof Info> = {
    success: CircleCheck,
    error: CircleAlert,
    info: Info,
    note: Sparkles
}

const toneBorder: Record<ToastTone, string> = {
    success: 'var(--brand-yellow)',
    error: 'var(--destructive)',
    info: 'var(--brand-cyan)',
    note: 'var(--brand-pink)'
}

export function ToastHost() {
    const toasts = useToastStore((state) => state.toasts)
    const dismiss = useToastStore((state) => state.dismiss)
    const [container, setContainer] = useState<HTMLElement | null>(null)

    useEffect(() => {
        const sync = () => {
            const dialogs = document.querySelectorAll<HTMLDialogElement>('dialog[open]')
            setContainer(dialogs[dialogs.length - 1] ?? document.body)
        }
        sync()
        window.addEventListener('dpg:dialogs-changed', sync)
        return () => window.removeEventListener('dpg:dialogs-changed', sync)
    }, [])

    if (!container) return null

    return createPortal(
        <div className="toast-host" aria-live="polite" aria-atomic="false">
            {toasts.map((toast) => {
                const Icon = toneIcon[toast.tone]
                return (
                    <div
                        key={toast.id}
                        role={toast.tone === 'error' ? 'alert' : 'status'}
                        className="toast-enter pointer-events-auto flex items-start gap-3 rounded-xl border border-border bg-popover p-3.5 text-popover-foreground shadow-[0_10px_15px_-3px_rgb(0_0_0_/_0.1),0_4px_6px_-4px_rgb(0_0_0_/_0.1)]"
                        style={{ borderLeft: `4px solid ${toneBorder[toast.tone]}` }}
                    >
                        <Icon className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                        <div className="min-w-0 flex-1">
                            <p className="text-sm leading-snug font-semibold">{toast.title}</p>
                            {toast.message ? (
                                <p className="mt-1 text-xs leading-relaxed break-words text-muted-foreground">
                                    {toast.message}
                                </p>
                            ) : null}
                        </div>
                        <button
                            type="button"
                            className="-mt-1 -mr-1 inline-flex size-8 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                            onClick={() => dismiss(toast.id)}
                            aria-label="Dismiss notification"
                        >
                            <X className="size-3.5" />
                        </button>
                    </div>
                )
            })}
        </div>,
        container
    )
}

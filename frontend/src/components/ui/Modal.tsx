import { cx } from '@/lib/format'
import { X } from 'lucide-react'
import { type ReactNode, useEffect, useId, useRef } from 'react'

type ModalSize = 'sm' | 'md' | 'lg' | 'xl'

const sizes: Record<ModalSize, string> = {
    sm: 'max-w-md',
    md: 'max-w-lg',
    lg: 'max-w-2xl',
    xl: 'max-w-5xl'
}

function notifyDialogsChanged() {
    window.dispatchEvent(new Event('dpg:dialogs-changed'))
}

interface ModalProps {
    open: boolean
    title: ReactNode
    description?: ReactNode
    onClose: () => void
    size?: ModalSize
    children: ReactNode
    footer?: ReactNode
    bodyClassName?: string
}

export function Modal({
    open,
    title,
    description,
    onClose,
    size = 'md',
    children,
    footer,
    bodyClassName
}: ModalProps) {
    const dialogRef = useRef<HTMLDialogElement>(null)
    const titleId = useId()
    const descriptionId = useId()

    useEffect(() => {
        const dialog = dialogRef.current
        if (!dialog) return
        if (open && !dialog.open) {
            dialog.showModal()
            notifyDialogsChanged()
        }
        if (!open && dialog.open) {
            dialog.close()
            notifyDialogsChanged()
        }
    }, [open])

    useEffect(() => {
        const dialog = dialogRef.current
        return () => {
            if (dialog?.open) {
                dialog.close()
                queueMicrotask(notifyDialogsChanged)
            }
        }
    }, [])

    useEffect(() => {
        const dialog = dialogRef.current
        if (!dialog) return
        const handleCancel = (event: Event) => {
            event.preventDefault()
        }
        dialog.addEventListener('cancel', handleCancel)
        return () => dialog.removeEventListener('cancel', handleCancel)
    }, [])

    return (
        <dialog
            ref={dialogRef}
            className="modal"
            aria-labelledby={titleId}
            aria-describedby={description ? descriptionId : undefined}
        >
            <div className={cx('dialog-panel', sizes[size])}>
                <div className="flex items-start justify-between gap-4 px-5 pt-5 pb-4 sm:px-6 sm:pt-6">
                    <div className="min-w-0">
                        <h2
                            id={titleId}
                            className="text-xl leading-[1.35] font-bold tracking-[-0.01em]"
                        >
                            {title}
                        </h2>
                        {description ? (
                            <p
                                id={descriptionId}
                                className="mt-1.5 text-sm leading-relaxed text-muted-foreground"
                            >
                                {description}
                            </p>
                        ) : null}
                    </div>
                    <button
                        type="button"
                        className="btn btn-quiet btn-icon -mt-1 -mr-1"
                        onClick={onClose}
                        aria-label="Close dialog"
                    >
                        <X />
                    </button>
                </div>
                {children !== null && children !== undefined ? (
                    <div className={cx('dialog-scroll px-5 pb-5 sm:px-6', bodyClassName)}>
                        {children}
                    </div>
                ) : null}
                {footer ? (
                    <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border bg-card px-5 py-4 sm:px-6">
                        {footer}
                    </div>
                ) : null}
            </div>
        </dialog>
    )
}

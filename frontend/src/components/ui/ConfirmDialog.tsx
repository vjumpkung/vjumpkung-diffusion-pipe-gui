import { Modal } from './Modal'
import { type ReactNode } from 'react'

interface ConfirmDialogProps {
    open: boolean
    title: string
    description: ReactNode
    confirmLabel: string
    cancelLabel?: string
    destructive?: boolean
    pending?: boolean
    onConfirm: () => void
    onClose: () => void
    children?: ReactNode
}

export function ConfirmDialog({
    open,
    title,
    description,
    confirmLabel,
    cancelLabel = 'Cancel',
    destructive = false,
    pending = false,
    onConfirm,
    onClose,
    children
}: ConfirmDialogProps) {
    return (
        <Modal
            open={open}
            title={title}
            description={description}
            onClose={() => {
                if (!pending) onClose()
            }}
            size="sm"
            footer={
                <>
                    <button type="button" className="btn" onClick={onClose} disabled={pending}>
                        {cancelLabel}
                    </button>
                    <button
                        type="button"
                        className={destructive ? 'btn btn-danger' : 'btn btn-primary'}
                        onClick={onConfirm}
                        disabled={pending}
                    >
                        {pending ? <span className="spinner" aria-hidden="true" /> : null}
                        {pending ? 'Working…' : confirmLabel}
                    </button>
                </>
            }
        >
            {children ? (
                <div className="text-sm leading-relaxed text-muted-foreground">{children}</div>
            ) : null}
        </Modal>
    )
}

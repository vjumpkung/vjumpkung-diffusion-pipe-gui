import type { JobStatusKind } from '@/api/types'
import { cx } from '@/lib/format'

const labels: Record<JobStatusKind, string> = {
    queued: 'Queued',
    running: 'Running',
    completed: 'Completed',
    failed: 'Failed',
    cancelled: 'Cancelled',
    interrupted: 'Interrupted'
}

export function StatusPill({
    status,
    cancelRequested = false
}: {
    status: JobStatusKind
    cancelRequested?: boolean
}) {
    const label = status === 'running' && cancelRequested ? 'Cancelling' : labels[status]
    return (
        <span className={cx('status-pill', `status-${status}`)}>
            {status === 'running' ? (
                <span
                    className={cx('status-dot', !cancelRequested && 'motion-safe:animate-pulse')}
                    aria-hidden="true"
                />
            ) : null}
            {label}
        </span>
    )
}

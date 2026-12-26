import type { Job, MediaFile } from '@/api/types'

export function cx(...values: Array<string | false | null | undefined>): string {
    return values.filter(Boolean).join(' ')
}

const byteUnits = ['B', 'KB', 'MB', 'GB', 'TB']

export function formatBytes(bytes: number): string {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
    const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), byteUnits.length - 1)
    const value = bytes / Math.pow(1024, exponent)
    const digits = exponent === 0 ? 0 : value >= 100 ? 0 : value >= 10 ? 1 : 2
    return `${value.toFixed(digits)} ${byteUnits[exponent]}`
}

export function formatDateTime(iso: string | null | undefined): string {
    if (!iso) return '—'
    const date = new Date(iso)
    if (Number.isNaN(date.getTime())) return '—'
    return new Intl.DateTimeFormat(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: 'numeric',
        minute: '2-digit'
    }).format(date)
}

export function formatClock(iso: string | null | undefined): string {
    if (!iso) return '—'
    const date = new Date(iso)
    if (Number.isNaN(date.getTime())) return '—'
    return new Intl.DateTimeFormat(undefined, {
        hour: 'numeric',
        minute: '2-digit',
        second: '2-digit'
    }).format(date)
}

export function clampPercent(value: number): number {
    return Math.max(0, Math.min(100, Math.round(value)))
}

export function progressPercent(job: Job): number {
    if (job.status === 'completed') return 100
    if (job.status === 'queued' || job.status === 'cancelled') return 0
    const { step, max_steps, epoch, total_epochs } = job.progress
    if (step !== null && max_steps && max_steps > 0) {
        const percent = clampPercent((step / max_steps) * 100)
        return job.status === 'running' ? Math.min(percent, 99) : percent
    }
    if (epoch !== null && total_epochs && total_epochs > 0) {
        const percent = clampPercent((epoch / total_epochs) * 100)
        return job.status === 'running' ? Math.min(percent, 99) : percent
    }
    return 0
}

export function progressLabel(job: Job): string {
    if (job.status === 'queued') return 'Waiting in the queue'
    if (job.status === 'cancelled') return 'Cancelled before finishing'
    if (job.status === 'interrupted') return 'Interrupted — retry to continue'
    const parts: string[] = []
    const { step, max_steps, epoch, total_epochs } = job.progress
    if (step !== null) {
        parts.push(max_steps ? `Step ${step} of ${max_steps}` : `Step ${step}`)
    }
    if (epoch !== null) {
        parts.push(total_epochs ? `Epoch ${epoch} of ${total_epochs}` : `Epoch ${epoch}`)
    }
    if (parts.length === 0) {
        return job.status === 'running' ? 'Starting the trainer…' : 'No step information was logged'
    }
    return parts.join(' · ')
}

export function formatLoss(loss: number | null): string {
    if (loss === null || !Number.isFinite(loss)) return '—'
    return loss.toFixed(4)
}

export function parseIntegerList(text: string): number[] | null {
    const pieces = text
        .split(/[,\s]+/)
        .map((piece) => piece.trim())
        .filter(Boolean)
    if (pieces.length === 0) return null
    const values: number[] = []
    for (const piece of pieces) {
        if (!/^\d+$/.test(piece)) return null
        const value = Number(piece)
        if (!Number.isSafeInteger(value)) return null
        values.push(value)
    }
    return values
}

export function formatIntegerList(values: number[]): string {
    return values.join(', ')
}

export function mediaUrl(datasetId: string, folderId: string, media: MediaFile): string {
    return `/api/datasets/${encodeURIComponent(datasetId)}/folders/${encodeURIComponent(folderId)}/media/${encodeURIComponent(media.media_name)}`
}

export function pluralize(count: number, singular: string, plural?: string): string {
    return `${count} ${count === 1 ? singular : (plural ?? `${singular}s`)}`
}

export function outputKindLabel(kind: string): string {
    switch (kind) {
        case 'adapter':
            return 'LoRA'
        case 'checkpoint':
            return 'Checkpoint'
        case 'config':
            return 'Config'
        default:
            return 'File'
    }
}

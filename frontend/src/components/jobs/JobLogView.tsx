import { useJobLog } from '@/hooks/useJobLog'
import { copyText } from '@/lib/clipboard'
import { cx } from '@/lib/format'
import { ArrowDown, Check, Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

export function JobLogView({ jobId, active }: { jobId: string; active: boolean }) {
    const log = useJobLog(jobId, active, true)
    const [autoFollow, setAutoFollow] = useState(true)
    const [copied, setCopied] = useState(false)
    const preRef = useRef<HTMLPreElement>(null)
    const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

    useEffect(() => {
        setAutoFollow(true)
        setCopied(false)
    }, [jobId])

    useEffect(() => {
        if (!autoFollow) return
        const element = preRef.current
        if (element) element.scrollTop = element.scrollHeight
    }, [log.text, autoFollow])

    useEffect(
        () => () => {
            if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
        },
        []
    )

    const handleCopy = async () => {
        if (!log.text) return
        const success = await copyText(log.text)
        if (!success) return
        setCopied(true)
        if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
        copyTimerRef.current = setTimeout(() => setCopied(false), 1_800)
    }

    const jumpToEnd = () => {
        const element = preRef.current
        if (element) element.scrollTop = element.scrollHeight
    }

    const emptyText = log.isLoading
        ? 'Waiting for the first log lines…'
        : log.error
          ? `The log could not be loaded: ${log.error.message}`
          : 'No log output yet. The trainer writes its stdout and stderr here.'

    return (
        <div>
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs leading-relaxed text-muted-foreground">
                    Trainer stdout and stderr, with terminal colours stripped.{' '}
                    {active
                        ? 'Polling while the job is active.'
                        : 'Auto-refreshing every few seconds.'}
                </p>
                <div className="flex items-center gap-3">
                    <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
                        <input
                            type="checkbox"
                            className="size-4 accent-[var(--foreground)]"
                            checked={autoFollow}
                            onChange={(event) => setAutoFollow(event.target.checked)}
                        />
                        Follow output
                    </label>
                    {!autoFollow ? (
                        <button
                            type="button"
                            className="inline-flex items-center gap-1 text-xs text-muted-foreground underline decoration-pink-ink underline-offset-2 hover:text-foreground"
                            onClick={jumpToEnd}
                        >
                            <ArrowDown className="size-3.5" aria-hidden="true" />
                            Jump to end
                        </button>
                    ) : null}
                </div>
            </div>
            <div className="codeblock-wrap">
                {log.text ? (
                    <pre
                        ref={preRef}
                        className="codeblock"
                        style={{ maxHeight: 390 }}
                        tabIndex={0}
                        aria-label="Training log"
                        onScroll={(event) => {
                            if (!autoFollow) return
                            const element = event.currentTarget
                            const atBottom =
                                element.scrollHeight - element.scrollTop - element.clientHeight < 28
                            if (!atBottom) setAutoFollow(false)
                        }}
                    >
                        {log.text}
                    </pre>
                ) : (
                    <div
                        className="flex min-h-52 items-center justify-center rounded-[14px] border border-dashed border-border bg-background px-5 text-center text-xs leading-relaxed text-muted-foreground"
                        role={log.error ? 'alert' : 'status'}
                    >
                        {emptyText}
                    </div>
                )}
                <button
                    type="button"
                    className={cx('code-copy', !log.text && 'hidden')}
                    onClick={handleCopy}
                    aria-label={copied ? 'Log copied to clipboard' : 'Copy log'}
                    title={copied ? 'Copied' : 'Copy log'}
                    disabled={!log.text}
                >
                    {copied ? <Check /> : <Copy />}
                </button>
            </div>
        </div>
    )
}

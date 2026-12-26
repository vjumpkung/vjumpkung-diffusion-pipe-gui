import { copyText } from '@/lib/clipboard'
import { Check, Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

interface CodeBlockProps {
    code: string
    maxHeight?: number | string
    ariaLabel?: string
}

export function CodeBlock({ code, maxHeight = 420, ariaLabel = 'Code' }: CodeBlockProps) {
    const [copied, setCopied] = useState(false)
    const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

    useEffect(
        () => () => {
            if (timerRef.current) clearTimeout(timerRef.current)
        },
        []
    )

    const handleCopy = async () => {
        const success = await copyText(code)
        if (!success) return
        setCopied(true)
        if (timerRef.current) clearTimeout(timerRef.current)
        timerRef.current = setTimeout(() => setCopied(false), 1_800)
    }

    return (
        <div className="codeblock-wrap">
            <pre className="codeblock" style={{ maxHeight }} tabIndex={0} aria-label={ariaLabel}>
                {code}
            </pre>
            <button
                type="button"
                className="code-copy"
                onClick={handleCopy}
                aria-label={copied ? 'Copied to clipboard' : 'Copy to clipboard'}
                title={copied ? 'Copied' : 'Copy'}
            >
                {copied ? <Check /> : <Copy />}
            </button>
        </div>
    )
}

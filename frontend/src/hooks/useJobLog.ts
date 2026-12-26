import { api } from '@/api/client'
import { queryKeys } from '@/api/hooks'
import type { LogChunk } from '@/api/types'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

export interface JobLogState {
    text: string
    isLoading: boolean
    error: Error | null
}

/**
 * Polls the job log using a byte offset. TanStack Query owns network state; a ref owns
 * the cursor because polling must continue from where the previous chunk ended.
 */
export function useJobLog(
    jobId: string | undefined,
    active: boolean,
    enabled: boolean
): JobLogState {
    const [text, setText] = useState('')
    const offsetRef = useRef(0)

    useEffect(() => {
        offsetRef.current = 0
        setText('')
    }, [jobId])

    const query = useQuery({
        queryKey: queryKeys.jobLog(jobId ?? 'none'),
        queryFn: async () => {
            if (!jobId) throw new Error('No job selected')
            const chunk = await api.get<LogChunk>(
                `/api/jobs/${encodeURIComponent(jobId)}/logs?offset=${offsetRef.current}`
            )
            offsetRef.current = chunk.next_offset
            return chunk
        },
        enabled: Boolean(jobId) && enabled,
        refetchInterval: enabled && jobId ? (active ? 700 : 2_000) : false,
        staleTime: 0,
        gcTime: 0,
        retry: false
    })

    useEffect(() => {
        const chunk = query.data
        if (!chunk || !jobId) return
        if (chunk.reset) {
            setText(chunk.content)
        } else if (chunk.content) {
            setText((previous) => previous + chunk.content)
        }
    }, [query.data, jobId])

    return {
        text,
        isLoading: query.isPending,
        error: query.error instanceof Error ? query.error : null
    }
}

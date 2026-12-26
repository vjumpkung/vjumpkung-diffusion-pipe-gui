import type { ApiErrorBody, ValidationIssue } from './types'

export class ApiError extends Error {
    readonly status: number
    readonly detail: string
    readonly errors: ValidationIssue[]
    readonly field: string | null

    constructor(
        status: number,
        detail: string,
        errors: ValidationIssue[] = [],
        field: string | null = null
    ) {
        super(detail)
        this.name = 'ApiError'
        this.status = status
        this.detail = detail
        this.errors = errors
        this.field = field
    }
}

type RequestOptions = {
    method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
    body?: unknown
    formData?: FormData
    signal?: AbortSignal
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
    const headers: Record<string, string> = { Accept: 'application/json' }
    let body: BodyInit | undefined
    if (options.formData) {
        body = options.formData
    } else if (options.body !== undefined) {
        headers['Content-Type'] = 'application/json'
        body = JSON.stringify(options.body)
    }
    let response: Response
    try {
        response = await fetch(path, {
            method: options.method ?? 'GET',
            headers,
            body,
            signal: options.signal,
            credentials: 'same-origin'
        })
    } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') throw error
        throw new ApiError(
            0,
            'Could not reach the backend. Check that it is running and try again.'
        )
    }
    if (response.status === 204) {
        return undefined as T
    }
    const contentType = response.headers.get('content-type') ?? ''
    let payload: unknown = null
    if (contentType.includes('application/json')) {
        try {
            payload = await response.json()
        } catch {
            payload = null
        }
    } else {
        const text = await response.text()
        payload = text ? { detail: text } : null
    }
    if (!response.ok) {
        const errorBody: ApiErrorBody = isRecord(payload) ? (payload as ApiErrorBody) : {}
        let detail = `Request failed (${response.status})`
        if (typeof errorBody.detail === 'string') {
            detail = errorBody.detail
        } else if (Array.isArray(errorBody.detail)) {
            detail = errorBody.detail
                .map((item: unknown) => {
                    if (!isRecord(item)) return ''
                    const loc = Array.isArray(item.loc) ? item.loc.join('.') : ''
                    const msg = typeof item.msg === 'string' ? item.msg : 'Invalid value'
                    return loc ? `${loc}: ${msg}` : msg
                })
                .filter(Boolean)
                .join('; ')
        }
        if (response.status === 401 && !path.startsWith('/api/auth/')) {
            window.dispatchEvent(new CustomEvent('dpg:unauthorized'))
        }
        throw new ApiError(
            response.status,
            detail,
            errorBody.errors ?? [],
            typeof errorBody.field === 'string' ? errorBody.field : null
        )
    }
    return payload as T
}

export const api = {
    get<T>(path: string, signal?: AbortSignal): Promise<T> {
        return request<T>(path, { signal })
    },
    post<T>(path: string, body: unknown): Promise<T> {
        return request<T>(path, { method: 'POST', body })
    },
    put<T>(path: string, body: unknown): Promise<T> {
        return request<T>(path, { method: 'PUT', body })
    },
    patch<T>(path: string, body: unknown): Promise<T> {
        return request<T>(path, { method: 'PATCH', body })
    },
    delete<T = void>(path: string): Promise<T> {
        return request<T>(path, { method: 'DELETE' })
    },
    upload<T>(path: string, formData: FormData): Promise<T> {
        return request<T>(path, { method: 'POST', formData })
    }
}

export function errorMessage(error: unknown): string {
    if (error instanceof ApiError) return error.detail
    if (error instanceof Error) return error.message
    return 'Something went wrong. Please try again.'
}

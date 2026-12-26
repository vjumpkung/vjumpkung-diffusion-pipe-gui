import { api } from './client'
import type {
    AuthStatus,
    Dataset,
    DatasetListResponse,
    DatasetTomlResponse,
    DownloadsOverview,
    Job,
    JobListResponse,
    PresetsResponse,
    ResourcesResponse,
    SystemStatus
} from './types'
import { useQuery } from '@tanstack/react-query'

export const queryKeys = {
    auth: ['auth'] as const,
    system: ['system'] as const,
    resources: ['resources'] as const,
    presets: ['presets'] as const,
    datasets: ['datasets'] as const,
    dataset: (id: string) => ['datasets', id] as const,
    datasetToml: (id: string) => ['datasets', id, 'toml'] as const,
    jobs: ['jobs'] as const,
    jobLog: (id: string) => ['job-log', id] as const,
    outputs: (id: string) => ['jobs', id, 'outputs'] as const,
    downloads: ['downloads'] as const,
    preview: (draft: unknown) => ['training-preview', draft] as const
}

export function useAuthStatus() {
    return useQuery({
        queryKey: queryKeys.auth,
        queryFn: () => api.get<AuthStatus>('/api/auth/status'),
        retry: false,
        staleTime: 10_000,
        refetchOnWindowFocus: true
    })
}

export function useSystemStatus(enabled = true) {
    return useQuery({
        queryKey: queryKeys.system,
        queryFn: () => api.get<SystemStatus>('/api/system/status'),
        enabled,
        staleTime: 4_000,
        refetchInterval: 15_000
    })
}

export function usePresets(enabled = true) {
    return useQuery({
        queryKey: queryKeys.presets,
        queryFn: () => api.get<PresetsResponse>('/api/presets'),
        enabled,
        staleTime: 5 * 60_000
    })
}

export function useDatasets(enabled = true) {
    return useQuery({
        queryKey: queryKeys.datasets,
        queryFn: () => api.get<DatasetListResponse>('/api/datasets'),
        enabled,
        staleTime: 5_000
    })
}

export function useDataset(id: string | null, enabled = true) {
    return useQuery({
        queryKey: queryKeys.dataset(id ?? 'none'),
        queryFn: () => api.get<Dataset>(`/api/datasets/${id}`),
        enabled: Boolean(id) && enabled,
        staleTime: 2_000
    })
}

export function useDatasetToml(id: string | null, enabled = true) {
    return useQuery({
        queryKey: queryKeys.datasetToml(id ?? 'none'),
        queryFn: () => api.get<DatasetTomlResponse>(`/api/datasets/${id}/config`),
        enabled: Boolean(id) && enabled,
        staleTime: 5_000
    })
}

export function isActiveJob(job: Job): boolean {
    return job.status === 'running' || job.status === 'queued'
}

export function useJobs(enabled = true, activeInterval = 1_400, idleInterval = 5_000) {
    return useQuery({
        queryKey: queryKeys.jobs,
        queryFn: () => api.get<JobListResponse>('/api/jobs'),
        enabled,
        refetchInterval: (query) => {
            const data = query.state.data as JobListResponse | undefined
            return data?.jobs.some(isActiveJob) ? activeInterval : idleInterval
        }
    })
}

export function useResources(enabled = true) {
    return useQuery({
        queryKey: queryKeys.resources,
        queryFn: () => api.get<ResourcesResponse>('/api/system/resources'),
        enabled,
        refetchInterval: enabled ? 3_000 : false,
        staleTime: 1_000
    })
}

export function useDownloads(enabled = true) {
    return useQuery({
        queryKey: queryKeys.downloads,
        queryFn: () => api.get<DownloadsOverview>('/api/downloads'),
        enabled,
        refetchInterval: (query) => {
            const data = query.state.data as DownloadsOverview | undefined
            const active = data?.tasks.some(
                (task) => task.status === 'queued' || task.status === 'running'
            )
            return active ? 1_500 : 5_000
        },
        staleTime: 1_000
    })
}

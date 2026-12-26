import type { Page } from '@/api/types'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type Theme = 'light' | 'dark'
export type DatasetEditorTab = 'media' | 'settings'
export type JobTab = 'logs' | 'outputs'

const PAGES: Page[] = ['training', 'datasets', 'jobs', 'deploy', 'downloads', 'settings', 'about']

export interface ParsedLocation {
    page: Page
    family: string | null
}

export function parseHash(hash: string): ParsedLocation {
    const clean = hash.replace(/^#\/?/, '').split('?')[0] ?? ''
    const segments = clean.split('/').filter(Boolean)
    const candidate = segments[0] ?? 'training'
    if (!PAGES.includes(candidate as Page)) {
        return { page: 'training', family: null }
    }
    const page = candidate as Page
    if (page === 'training' && segments[1]) {
        try {
            return { page, family: decodeURIComponent(segments[1]) }
        } catch {
            return { page, family: null }
        }
    }
    return { page, family: null }
}

function hashFor(page: Page, family: string | null): string {
    if (page === 'training' && family) {
        return `#/training/${encodeURIComponent(family)}`
    }
    return `#/${page}`
}

function initialTheme(): Theme {
    if (typeof document !== 'undefined' && document.documentElement.classList.contains('dark')) {
        return 'dark'
    }
    return 'light'
}

interface UiState {
    page: Page
    family: string | null
    theme: Theme
    sidebarOpen: boolean
    datasetEditorId: string | null
    datasetEditorTab: DatasetEditorTab
    datasetEditorFolderId: string | null
    selectedJobId: string | null
    jobTab: JobTab
    go: (page: Page, family?: string, replace?: boolean) => void
    applyLocation: (location: ParsedLocation) => void
    toggleTheme: () => void
    setSidebarOpen: (open: boolean) => void
    openDataset: (id: string, tab?: DatasetEditorTab) => void
    closeDataset: () => void
    setDatasetTab: (tab: DatasetEditorTab) => void
    setDatasetFolder: (folderId: string | null) => void
    selectJob: (id: string | null, tab?: JobTab) => void
    setJobTab: (tab: JobTab) => void
}

export const useUiStore = create<UiState>()(
    persist(
        (set, get) => ({
            page: 'training',
            family: null,
            theme: initialTheme(),
            sidebarOpen: false,
            datasetEditorId: null,
            datasetEditorTab: 'media',
            datasetEditorFolderId: null,
            selectedJobId: null,
            jobTab: 'outputs',
            go: (page, family, replace = false) => {
                const nextFamily = family ?? get().family
                set({ page, family: nextFamily, sidebarOpen: false })
                if (typeof window !== 'undefined') {
                    const hash = hashFor(page, nextFamily)
                    if (window.location.hash !== hash) {
                        if (replace) window.history.replaceState(null, '', hash)
                        else window.history.pushState(null, '', hash)
                    }
                }
            },
            applyLocation: (location) => set({ ...location, sidebarOpen: false }),
            toggleTheme: () =>
                set((state) => ({ theme: state.theme === 'dark' ? 'light' : 'dark' })),
            setSidebarOpen: (open) => set({ sidebarOpen: open }),
            openDataset: (id, tab = 'media') =>
                set({
                    datasetEditorId: id,
                    datasetEditorTab: tab,
                    datasetEditorFolderId: null
                }),
            closeDataset: () => set({ datasetEditorId: null, datasetEditorFolderId: null }),
            setDatasetTab: (tab) => set({ datasetEditorTab: tab }),
            setDatasetFolder: (folderId) => set({ datasetEditorFolderId: folderId }),
            selectJob: (id, tab) =>
                set((state) => ({
                    selectedJobId: id,
                    jobTab: tab ?? state.jobTab
                })),
            setJobTab: (tab) => set({ jobTab: tab })
        }),
        {
            name: 'dpg:ui',
            version: 1,
            partialize: (state) => ({ theme: state.theme })
        }
    )
)

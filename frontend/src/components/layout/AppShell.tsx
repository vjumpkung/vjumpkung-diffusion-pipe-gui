import { api } from '@/api/client'
import { queryKeys, useAuthStatus, useJobs, usePresets, useSystemStatus } from '@/api/hooks'
import type { Page, Preset } from '@/api/types'
import { Brand } from '@/components/Brand'
import { cx } from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore } from '@/store/uiStore'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
    Database,
    Download,
    Info,
    LogOut,
    Menu,
    Moon,
    Rocket,
    Search,
    Settings,
    SquareTerminal,
    Sun,
    X
} from 'lucide-react'
import { type ReactNode, useEffect, useRef, useState } from 'react'

const secondaryNav: Array<{ page: Page; label: string; icon: typeof Database }> = [
    { page: 'datasets', label: 'Datasets', icon: Database },
    { page: 'jobs', label: 'Jobs', icon: SquareTerminal },
    { page: 'deploy', label: 'Deploy', icon: Rocket },
    { page: 'downloads', label: 'Downloads', icon: Download },
    { page: 'settings', label: 'Settings', icon: Settings },
    { page: 'about', label: 'About', icon: Info }
]

function ThemeToggle({ className }: { className?: string }) {
    const theme = useUiStore((state) => state.theme)
    const toggleTheme = useUiStore((state) => state.toggleTheme)
    return (
        <button
            type="button"
            className={cx('btn btn-icon theme-toggle', className)}
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Light theme' : 'Dark theme'}
        >
            {theme === 'dark' ? <Sun /> : <Moon />}
        </button>
    )
}

function SidebarContent() {
    const [query, setQuery] = useState('')
    const page = useUiStore((state) => state.page)
    const family = useUiStore((state) => state.family)
    const go = useUiStore((state) => state.go)
    const presetsQuery = usePresets()
    const statusQuery = useSystemStatus()
    const authQuery = useAuthStatus()
    const jobsQuery = useJobs()
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const presets: Preset[] = presetsQuery.data?.presets ?? []
    const activePresetId = presets.some((preset) => preset.id === family)
        ? family
        : (presets[0]?.id ?? null)

    const logout = useMutation({
        mutationFn: () => api.post<void>('/api/auth/logout', {}),
        onSuccess: () => {
            queryClient.clear()
            void queryClient.invalidateQueries({ queryKey: queryKeys.auth })
        },
        onError: () => {
            pushToast({
                tone: 'error',
                title: 'Could not sign out',
                message: 'Check the backend log and try again.'
            })
        }
    })

    const runtime = statusQuery.data?.runtime
    const waiting = (jobsQuery.data?.jobs ?? []).filter((job) => job.status === 'queued').length
    const modelQuery = query
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9]/g, '')
    const filteredPresets = modelQuery
        ? presets.filter((preset) => {
              const haystack = `${preset.name} ${preset.model_type}`
                  .toLowerCase()
                  .replace(/[^a-z0-9]/g, '')
              return haystack.includes(modelQuery)
          })
        : presets
    return (
        <div className="flex h-full min-h-0 flex-col gap-5">
            <Brand
                onClick={() => {
                    if (activePresetId) go('training', activePresetId)
                    else go('training')
                }}
            />
            <nav
                aria-label="Main navigation"
                className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto px-0.5 pb-2"
            >
                <div className="flex flex-col gap-1">
                    <p className="eyebrow px-4 pb-1">Training</p>
                    <div className="relative px-1 pb-1.5">
                        <Search
                            className="pointer-events-none absolute top-1/2 left-4 size-4 -translate-y-1/2 text-muted-foreground"
                            aria-hidden="true"
                        />
                        <input
                            type="search"
                            value={query}
                            onChange={(event) => setQuery(event.target.value)}
                            placeholder="Find a model…"
                            aria-label="Find a model preset"
                            className="h-10 w-full rounded-full border border-input bg-background pr-3 pl-9 text-sm text-foreground placeholder:text-muted-foreground focus:border-ring focus:outline-2 focus:outline-offset-1 focus:outline-ring"
                        />
                    </div>
                    {presetsQuery.isPending ? (
                        <div className="flex flex-col gap-2 px-4 py-2" aria-hidden="true">
                            {[0, 1, 2, 3, 4, 5].map((index) => (
                                <div key={index} className="skeleton h-5 w-full" />
                            ))}
                        </div>
                    ) : presetsQuery.isError ? (
                        <div className="px-4 py-2 text-xs text-muted-foreground">
                            Presets could not be loaded.
                            <button
                                type="button"
                                className="link-underline mt-1 block text-left text-xs"
                                onClick={() => void presetsQuery.refetch()}
                            >
                                Try again
                            </button>
                        </div>
                    ) : (
                        filteredPresets.map((preset) => {
                            const active = page === 'training' && activePresetId === preset.id
                            return (
                                <button
                                    key={preset.id}
                                    type="button"
                                    className={cx('nav-item', active && 'nav-item-active')}
                                    aria-current={active ? 'page' : undefined}
                                    onClick={() => go('training', preset.id)}
                                >
                                    <span className="truncate">{preset.name}</span>
                                </button>
                            )
                        })
                    )}
                    {!presetsQuery.isPending &&
                    !presetsQuery.isError &&
                    filteredPresets.length === 0 ? (
                        <p className="px-4 py-1.5 text-xs leading-relaxed text-muted-foreground">
                            No presets match “{query.trim()}”.
                        </p>
                    ) : null}
                </div>
                <div className="flex flex-col gap-1">
                    {secondaryNav.map((item) => {
                        const Icon = item.icon
                        const active = page === item.page
                        return (
                            <button
                                key={item.page}
                                type="button"
                                className={cx('nav-item', active && 'nav-item-active')}
                                aria-current={active ? 'page' : undefined}
                                onClick={() => go(item.page)}
                            >
                                <Icon aria-hidden="true" />
                                <span>{item.label}</span>
                                {item.page === 'jobs' && waiting > 0 ? (
                                    <span className="tabular ml-auto rounded-full bg-muted px-2 py-0.5 text-[11px] leading-none font-semibold text-muted-foreground">
                                        {waiting}
                                    </span>
                                ) : null}
                            </button>
                        )
                    })}
                </div>
            </nav>
            <div className="flex flex-col gap-3 border-t border-border pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2 px-1">
                    {runtime ? (
                        <span
                            className={cx('tag', runtime.mode === 'demo' ? 'tag-pink' : 'tag-cyan')}
                            title={runtime.description}
                        >
                            {runtime.mode === 'demo' ? 'Demo runtime' : 'DeepSpeed'}
                        </span>
                    ) : (
                        <span className="tag tag-neutral">Connecting</span>
                    )}
                    <div className="flex items-center gap-1">
                        {authQuery.data?.required ? (
                            <button
                                type="button"
                                className="btn btn-quiet btn-icon"
                                aria-label="Sign out"
                                title="Sign out"
                                onClick={() => logout.mutate()}
                                disabled={logout.isPending}
                            >
                                <LogOut />
                            </button>
                        ) : null}
                        <ThemeToggle />
                    </div>
                </div>
                <div className="flex items-center justify-between gap-3 px-1">
                    <div className="flex items-center gap-3 text-xs text-muted-foreground">
                        <a
                            href="https://vjump.dev"
                            target="_blank"
                            rel="noreferrer"
                            className="underline decoration-pink-ink decoration-[0.08em] underline-offset-[0.22em] hover:text-foreground"
                        >
                            vjump.dev
                        </a>
                        <a
                            href="https://github.com/tdrussell/diffusion-pipe"
                            target="_blank"
                            rel="noreferrer"
                            className="underline decoration-pink-ink decoration-[0.08em] underline-offset-[0.22em] hover:text-foreground"
                        >
                            GitHub
                        </a>
                    </div>
                    {statusQuery.data ? (
                        <span
                            className="tabular shrink-0 text-xs whitespace-nowrap text-muted-foreground"
                            translate="no"
                        >
                            v{statusQuery.data.version}
                        </span>
                    ) : null}
                </div>
            </div>
        </div>
    )
}

export function AppShell({ children }: { children: ReactNode }) {
    const sidebarOpen = useUiStore((state) => state.sidebarOpen)
    const setSidebarOpen = useUiStore((state) => state.setSidebarOpen)
    const closeRef = useRef<HTMLButtonElement>(null)

    useEffect(() => {
        if (!sidebarOpen) return
        closeRef.current?.focus()
        const handleKey = (event: KeyboardEvent) => {
            if (event.key === 'Escape') setSidebarOpen(false)
        }
        document.addEventListener('keydown', handleKey)
        const previousOverflow = document.body.style.overflow
        document.body.style.overflow = 'hidden'
        return () => {
            document.removeEventListener('keydown', handleKey)
            document.body.style.overflow = previousOverflow
        }
    }, [sidebarOpen, setSidebarOpen])

    return (
        <div className="min-h-screen">
            <a
                href="#main-content"
                className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-[90] focus:inline-flex focus:h-10 focus:items-center focus:rounded-full focus:bg-brand-yellow focus:px-4 focus:text-sm focus:font-medium focus:text-ink"
                onClick={(event) => {
                    event.preventDefault()
                    document.getElementById('main-content')?.focus()
                }}
            >
                Skip to content
            </a>
            <aside className="fixed inset-y-0 left-0 z-40 hidden w-72 flex-col border-r border-border bg-card p-5 lg:flex">
                <SidebarContent />
            </aside>
            <div className="sticky top-0 z-40 flex h-16 items-center justify-between gap-3 border-b border-border bg-background/85 px-5 backdrop-blur-md lg:hidden">
                <div className="flex min-w-0 items-center gap-2">
                    <button
                        type="button"
                        className="btn btn-quiet btn-icon"
                        aria-label="Open navigation"
                        onClick={() => setSidebarOpen(true)}
                    >
                        <Menu />
                    </button>
                    <Brand compact />
                </div>
                <ThemeToggle />
            </div>
            {sidebarOpen ? (
                <div className="fixed inset-0 z-50 lg:hidden">
                    <div
                        className="absolute inset-0 bg-ink/65 backdrop-blur-sm"
                        onClick={() => setSidebarOpen(false)}
                        aria-hidden="true"
                    />
                    <aside
                        className="absolute inset-y-0 left-0 flex w-[min(20rem,calc(100vw-2rem))] flex-col border-r border-border bg-card p-5 shadow-2xl"
                        role="dialog"
                        aria-modal="true"
                        aria-label="Navigation"
                    >
                        <div className="mb-2 flex justify-end">
                            <button
                                ref={closeRef}
                                type="button"
                                className="btn btn-quiet btn-icon"
                                aria-label="Close navigation"
                                onClick={() => setSidebarOpen(false)}
                            >
                                <X />
                            </button>
                        </div>
                        <SidebarContent />
                    </aside>
                </div>
            ) : null}
            <div className="lg:pl-72">
                <main
                    id="main-content"
                    tabIndex={-1}
                    className="mx-auto w-full max-w-[92rem] px-5 pt-8 pb-20 outline-none sm:px-8 lg:px-10 lg:pt-12"
                >
                    {children}
                </main>
            </div>
        </div>
    )
}

import { queryKeys, useAuthStatus } from '@/api/hooks'
import { Brand } from '@/components/Brand'
import { AppShell } from '@/components/layout/AppShell'
import { ToastHost } from '@/components/ui/ToastHost'
import { useThemeSync } from '@/hooks/useThemeSync'
import { AboutPage } from '@/pages/AboutPage'
import { DatasetsPage } from '@/pages/DatasetsPage'
import { DeployPage } from '@/pages/DeployPage'
import { DownloadsPage } from '@/pages/DownloadsPage'
import { JobsPage } from '@/pages/JobsPage'
import { LoginPage } from '@/pages/LoginPage'
import { SettingsPage } from '@/pages/SettingsPage'
import { TrainingPage } from '@/pages/TrainingPage'
import { parseHash, useUiStore } from '@/store/uiStore'
import { useQueryClient } from '@tanstack/react-query'
import { CircleAlert } from 'lucide-react'
import { useEffect } from 'react'

function SplashScreen() {
    return (
        <div className="flex min-h-screen flex-col items-center justify-center gap-5 px-5 text-center">
            <Brand />
            <span
                className="spinner text-muted-foreground"
                role="status"
                aria-label="Loading workspace"
            />
        </div>
    )
}

function BackendUnavailable({ retry, pending }: { retry: () => void; pending: boolean }) {
    return (
        <div className="flex min-h-screen items-center justify-center px-5 py-12">
            <div className="card w-full max-w-lg p-6 sm:p-8">
                <Brand />
                <div className="mt-7 flex size-11 items-center justify-center rounded-full bg-brand-pink text-ink">
                    <CircleAlert className="size-5" aria-hidden="true" />
                </div>
                <h1 className="mt-5 text-2xl leading-tight font-bold tracking-[-0.02em]">
                    The backend is not answering
                </h1>
                <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                    Start the FastAPI backend on port 8000, then try again. During development the
                    Vite server proxies <code className="font-mono text-xs">/api</code> to it.
                </p>
                <button
                    type="button"
                    className="btn btn-primary mt-6"
                    onClick={retry}
                    disabled={pending}
                >
                    {pending ? <span className="spinner" aria-hidden="true" /> : null}
                    {pending ? 'Checking…' : 'Try again'}
                </button>
            </div>
        </div>
    )
}

function CurrentPage() {
    const page = useUiStore((state) => state.page)
    switch (page) {
        case 'training':
            return <TrainingPage />
        case 'datasets':
            return <DatasetsPage />
        case 'jobs':
            return <JobsPage />
        case 'deploy':
            return <DeployPage />
        case 'downloads':
            return <DownloadsPage />
        case 'settings':
            return <SettingsPage />
        case 'about':
            return <AboutPage />
    }
}

export default function App() {
    useThemeSync()
    const authQuery = useAuthStatus()
    const queryClient = useQueryClient()
    const page = useUiStore((state) => state.page)
    const family = useUiStore((state) => state.family)
    const applyLocation = useUiStore((state) => state.applyLocation)

    useEffect(() => {
        const applyHash = () => applyLocation(parseHash(window.location.hash))
        applyHash()
        window.addEventListener('popstate', applyHash)
        window.addEventListener('hashchange', applyHash)
        return () => {
            window.removeEventListener('popstate', applyHash)
            window.removeEventListener('hashchange', applyHash)
        }
    }, [applyLocation])

    useEffect(() => {
        const handleUnauthorized = () => {
            queryClient.removeQueries({ predicate: (query) => query.queryKey[0] !== 'auth' })
            void queryClient.invalidateQueries({ queryKey: queryKeys.auth })
        }
        window.addEventListener('dpg:unauthorized', handleUnauthorized)
        return () => window.removeEventListener('dpg:unauthorized', handleUnauthorized)
    }, [queryClient])

    useEffect(() => {
        if (!authQuery.data?.authenticated) return
        window.scrollTo({ top: 0, behavior: 'instant' })
        const main = document.getElementById('main-content')
        if (main) main.focus({ preventScroll: true })
    }, [page, family, authQuery.data?.authenticated])

    let content
    if (authQuery.isPending) {
        content = <SplashScreen />
    } else if (authQuery.isError) {
        content = (
            <BackendUnavailable
                retry={() => void authQuery.refetch()}
                pending={authQuery.isFetching}
            />
        )
    } else if (authQuery.data.required && !authQuery.data.authenticated) {
        content = <LoginPage />
    } else {
        content = (
            <AppShell>
                <CurrentPage />
            </AppShell>
        )
    }

    return (
        <>
            {content}
            <ToastHost />
        </>
    )
}

import { api, errorMessage } from '@/api/client'
import { queryKeys } from '@/api/hooks'
import { Brand } from '@/components/Brand'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CircleAlert, Eye, EyeOff, LockKeyhole } from 'lucide-react'
import { type FormEvent, useState } from 'react'

const notes = [
    { tone: 'bg-brand-yellow', text: 'Datasets, captions and bucket settings in one place.' },
    {
        tone: 'bg-brand-cyan',
        text: 'A queued DeepSpeed run with its generated config visible first.'
    },
    { tone: 'bg-brand-pink', text: 'Live logs, checkpoints and downloads when the run finishes.' }
]

export function LoginPage() {
    const [password, setPassword] = useState('')
    const [visible, setVisible] = useState(false)
    const [error, setError] = useState<string | null>(null)
    const queryClient = useQueryClient()
    const login = useMutation({
        mutationFn: (value: string) => api.post<void>('/api/auth/login', { password: value }),
        onSuccess: () => {
            setError(null)
            setPassword('')
            void queryClient.invalidateQueries({ queryKey: queryKeys.auth })
        },
        onError: (cause) => setError(errorMessage(cause))
    })

    const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        if (!password) {
            setError('Enter the instance password.')
            return
        }
        setError(null)
        login.mutate(password)
    }

    return (
        <div className="flex min-h-screen flex-col">
            <header className="mx-auto flex w-full max-w-6xl items-center justify-between px-5 py-6 sm:px-8">
                <Brand />
                <span className="tag tag-neutral hidden sm:inline-flex">Protected instance</span>
            </header>
            <main className="mx-auto grid w-full max-w-6xl flex-1 items-center gap-10 px-5 pt-6 pb-12 sm:px-8 lg:grid-cols-[1.15fr_0.85fr] lg:gap-16">
                <section className="page-enter">
                    <p className="eyebrow">Your training workspace</p>
                    <h1 className="mt-4 max-w-[40rem] text-[clamp(2.4rem,1.5rem+3.2vw,4.25rem)] leading-[1.08] font-bold tracking-[-0.035em]">
                        A calmer way to run{' '}
                        <span className="marker marker-yellow marker-animate">diffusion-pipe.</span>
                    </h1>
                    <p className="mt-6 max-w-[35rem] text-[1.0625rem] leading-[1.7] text-muted-foreground">
                        This instance is password protected. Sign in to prepare datasets, shape a
                        training run, and watch the GPU work from one notebook-like workspace.
                    </p>
                    <ul className="mt-9 flex max-w-[35rem] flex-col gap-4">
                        {notes.map((note) => (
                            <li
                                key={note.text}
                                className="flex items-start gap-3 text-[0.9375rem] leading-relaxed"
                            >
                                <span
                                    className={`mt-2 h-2.5 w-7 shrink-0 rounded-full ${note.tone}`}
                                    aria-hidden="true"
                                />
                                <span>{note.text}</span>
                            </li>
                        ))}
                    </ul>
                </section>
                <section className="card page-enter w-full max-w-md justify-self-start p-6 sm:p-8 lg:justify-self-end">
                    <div className="flex size-11 items-center justify-center rounded-full bg-brand-cyan text-ink">
                        <LockKeyhole className="size-5" aria-hidden="true" />
                    </div>
                    <h2 className="mt-5 text-2xl leading-tight font-bold tracking-[-0.02em]">
                        Open the workspace
                    </h2>
                    <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                        Enter the password for this instance. It was set with{' '}
                        <code className="rounded-md bg-brand-yellow px-1.5 py-0.5 font-mono text-[0.78rem] text-ink">
                            DIFFUSION_PIPE_GUI_PASSWORD
                        </code>{' '}
                        or printed in the container log at startup.
                    </p>
                    <form className="mt-6 flex flex-col gap-4" onSubmit={handleSubmit} noValidate>
                        <div>
                            <label htmlFor="login-password" className="field-label">
                                Password
                            </label>
                            <div className="relative">
                                <input
                                    id="login-password"
                                    type={visible ? 'text' : 'password'}
                                    className="field-input pr-12"
                                    value={password}
                                    onChange={(event) => setPassword(event.target.value)}
                                    autoComplete="current-password"
                                    autoFocus
                                    aria-invalid={error ? true : undefined}
                                    aria-describedby={error ? 'login-error' : undefined}
                                />
                                <button
                                    type="button"
                                    className="absolute top-1/2 right-1.5 inline-flex size-9 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                                    onClick={() => setVisible((current) => !current)}
                                    aria-label={visible ? 'Hide password' : 'Show password'}
                                >
                                    {visible ? (
                                        <EyeOff className="size-4" aria-hidden="true" />
                                    ) : (
                                        <Eye className="size-4" aria-hidden="true" />
                                    )}
                                </button>
                            </div>
                        </div>
                        {error ? (
                            <div
                                id="login-error"
                                role="alert"
                                className="prose-note flex items-start gap-2 !py-2.5 text-destructive"
                            >
                                <CircleAlert className="mt-1 size-4 shrink-0" aria-hidden="true" />
                                <span>{error}</span>
                            </div>
                        ) : null}
                        <button
                            type="submit"
                            className="btn btn-primary mt-1 w-full"
                            disabled={login.isPending}
                        >
                            {login.isPending ? (
                                <>
                                    <span className="spinner" aria-hidden="true" />
                                    Signing in…
                                </>
                            ) : (
                                'Sign in'
                            )}
                        </button>
                    </form>
                    <p className="mt-5 border-t border-border pt-4 text-xs leading-relaxed text-muted-foreground">
                        Sessions stay in backend memory for 12 hours. Restarting the server signs
                        everyone out.
                    </p>
                </section>
            </main>
            <footer className="mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-2 px-5 pb-6 text-xs text-muted-foreground sm:px-8">
                <span>Built for tdrussell/diffusion-pipe.</span>
                <a
                    href="https://github.com/tdrussell/diffusion-pipe"
                    target="_blank"
                    rel="noreferrer"
                    className="link-underline text-xs"
                >
                    Upstream documentation
                </a>
            </footer>
        </div>
    )
}

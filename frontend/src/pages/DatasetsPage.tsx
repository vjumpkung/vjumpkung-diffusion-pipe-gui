import { api, ApiError, errorMessage } from '@/api/client'
import { queryKeys, useDatasets } from '@/api/hooks'
import type { Dataset, DatasetSummary } from '@/api/types'
import { DatasetEditor } from '@/components/datasets/DatasetEditor'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import { EmptyState } from '@/components/ui/EmptyState'
import { TextAreaField, TextField } from '@/components/ui/Field'
import { Modal } from '@/components/ui/Modal'
import { PageHeader } from '@/components/ui/PageHeader'
import { formatDateTime, pluralize } from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore } from '@/store/uiStore'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Database, Film, Image as ImageIcon, Plus, Trash2 } from 'lucide-react'
import { type FormEvent, useState } from 'react'

export function DatasetsPage() {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const openDataset = useUiStore((state) => state.openDataset)
    const editorId = useUiStore((state) => state.datasetEditorId)
    const closeEditor = useUiStore((state) => state.closeDataset)
    const datasetsQuery = useDatasets()
    const [createOpen, setCreateOpen] = useState(false)
    const [name, setName] = useState('')
    const [description, setDescription] = useState('')
    const [formError, setFormError] = useState<string | null>(null)
    const [deleteTarget, setDeleteTarget] = useState<DatasetSummary | null>(null)

    const createDataset = useMutation({
        mutationFn: () => api.post<Dataset>('/api/datasets', { name, description }),
        onSuccess: (dataset) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            setCreateOpen(false)
            setName('')
            setDescription('')
            setFormError(null)
            openDataset(dataset.id, 'media')
            pushToast({
                tone: 'success',
                title: 'Dataset created',
                message: 'Upload images or videos and their .txt captions to get started.'
            })
        },
        onError: (error) => {
            const message =
                error instanceof ApiError && error.errors[0]
                    ? `${error.detail} ${error.errors[0].message}`
                    : errorMessage(error)
            setFormError(message)
        }
    })

    const deleteDataset = useMutation({
        mutationFn: (id: string) => api.delete(`/api/datasets/${id}`),
        onSuccess: (_data, id) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            queryClient.removeQueries({ queryKey: queryKeys.dataset(id) })
            if (editorId === id) closeEditor()
            setDeleteTarget(null)
            pushToast({ tone: 'info', title: 'Dataset deleted' })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not delete the dataset',
                message: errorMessage(error)
            })
        }
    })

    const handleCreate = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        if (!name.trim()) {
            setFormError('Dataset name is required.')
            return
        }
        setFormError(null)
        createDataset.mutate()
    }

    const datasets = datasetsQuery.data?.datasets ?? []
    return (
        <div>
            <PageHeader
                title={
                    <>
                        <span className="marker marker-yellow marker-animate">Datasets</span>
                    </>
                }
                description="Group your images or videos, pair captions, and tune resolution and frame buckets. Each training job snapshots these settings when it is queued."
                actions={
                    <button
                        type="button"
                        className="btn btn-primary"
                        onClick={() => setCreateOpen(true)}
                    >
                        <Plus /> New dataset
                    </button>
                }
            />

            <div className="mt-8">
                {datasetsQuery.isPending ? (
                    <div className="grid gap-5 sm:grid-cols-2 2xl:grid-cols-3" aria-hidden="true">
                        {[0, 1, 2].map((index) => (
                            <div key={index} className="card flex flex-col gap-4 p-5">
                                <div className="skeleton h-5 w-40" />
                                <div className="skeleton h-4 w-full !rounded-md" />
                                <div className="skeleton h-4 w-2/3 !rounded-md" />
                                <div className="mt-4 flex gap-2">
                                    <div className="skeleton h-6 w-20" />
                                    <div className="skeleton h-6 w-24" />
                                </div>
                            </div>
                        ))}
                    </div>
                ) : datasetsQuery.isError ? (
                    <EmptyState
                        icon={<Database />}
                        title="Datasets could not be loaded"
                        description="The backend did not return the dataset library. Check that it is running and try again."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => void datasetsQuery.refetch()}
                            >
                                Try again
                            </button>
                        }
                    />
                ) : datasets.length === 0 ? (
                    <EmptyState
                        icon={<Database />}
                        title="No datasets yet"
                        description="Create your first dataset, then upload images or videos with matching .txt captions. Bucket settings can be adjusted at any time."
                        action={
                            <button
                                type="button"
                                className="btn btn-primary"
                                onClick={() => setCreateOpen(true)}
                            >
                                <Plus /> New dataset
                            </button>
                        }
                    />
                ) : (
                    <div className="grid gap-5 sm:grid-cols-2 2xl:grid-cols-3">
                        {datasets.map((dataset) => (
                            <article
                                key={dataset.id}
                                className="card flex min-w-0 flex-col p-5 transition-colors hover:border-input"
                            >
                                <div className="flex items-start justify-between gap-3">
                                    <button
                                        type="button"
                                        className="group min-w-0 text-left"
                                        onClick={() => openDataset(dataset.id, 'media')}
                                    >
                                        <span className="flex items-center gap-2">
                                            {dataset.videos > 0 && dataset.images === 0 ? (
                                                <Film
                                                    className="size-4 shrink-0 text-muted-foreground"
                                                    aria-hidden="true"
                                                />
                                            ) : (
                                                <ImageIcon
                                                    className="size-4 shrink-0 text-muted-foreground"
                                                    aria-hidden="true"
                                                />
                                            )}
                                            <span className="truncate text-lg leading-snug font-bold tracking-[-0.01em] transition-colors group-hover:text-pink-ink">
                                                {dataset.name}
                                            </span>
                                        </span>
                                    </button>
                                    <span className="tag tag-yellow shrink-0">
                                        {dataset.resolutions[0] ?? '—'} px
                                    </span>
                                </div>
                                <p className="mt-2 line-clamp-2 min-h-[2.75rem] text-sm leading-relaxed text-muted-foreground">
                                    {dataset.description || 'No description yet.'}
                                </p>
                                <div className="mt-4 flex flex-wrap gap-2">
                                    <span className="tag tag-neutral">
                                        {pluralize(dataset.media, 'media file')}
                                    </span>
                                    <span
                                        className={
                                            dataset.media > 0 && dataset.captioned === dataset.media
                                                ? 'tag tag-cyan'
                                                : dataset.captioned > 0
                                                  ? 'tag tag-pink'
                                                  : 'tag tag-neutral'
                                        }
                                    >
                                        {pluralize(dataset.captioned, 'caption')}
                                    </span>
                                    <span className="tag tag-neutral">
                                        {pluralize(dataset.folders, 'folder')}
                                    </span>
                                </div>
                                <div className="mt-5 flex items-center justify-between gap-3 border-t border-border pt-4">
                                    <span className="text-xs leading-relaxed text-muted-foreground">
                                        Updated {formatDateTime(dataset.updated_at)}
                                    </span>
                                    <div className="flex shrink-0 items-center gap-1">
                                        <button
                                            type="button"
                                            className="btn btn-quiet btn-sm"
                                            onClick={() => openDataset(dataset.id, 'media')}
                                        >
                                            Open
                                        </button>
                                        <button
                                            type="button"
                                            className="btn btn-quiet btn-icon"
                                            aria-label={`Delete ${dataset.name}`}
                                            title="Delete dataset"
                                            onClick={() => setDeleteTarget(dataset)}
                                        >
                                            <Trash2 />
                                        </button>
                                    </div>
                                </div>
                            </article>
                        ))}
                    </div>
                )}
            </div>

            <Modal
                open={createOpen}
                title="New dataset"
                description="Give the dataset a name now. You can add media, captions and bucket settings next."
                onClose={() => {
                    if (!createDataset.isPending) {
                        setCreateOpen(false)
                        setFormError(null)
                    }
                }}
                footer={
                    <>
                        <button
                            type="button"
                            className="btn"
                            onClick={() => setCreateOpen(false)}
                            disabled={createDataset.isPending}
                        >
                            Cancel
                        </button>
                        <button
                            type="submit"
                            form="create-dataset-form"
                            className="btn btn-primary"
                            disabled={createDataset.isPending}
                        >
                            {createDataset.isPending ? (
                                <span className="spinner" aria-hidden="true" />
                            ) : (
                                <Plus />
                            )}
                            {createDataset.isPending ? 'Creating…' : 'Create dataset'}
                        </button>
                    </>
                }
            >
                <form
                    id="create-dataset-form"
                    className="flex flex-col gap-4"
                    onSubmit={handleCreate}
                >
                    <TextField
                        id="new-dataset-name"
                        label="Name"
                        required
                        value={name}
                        onChange={setName}
                        placeholder="Portrait style, Product shots, Wan clips…"
                        maxLength={80}
                        error={formError ?? undefined}
                    />
                    <TextAreaField
                        id="new-dataset-description"
                        label="Description (optional)"
                        value={description}
                        onChange={setDescription}
                        rows={3}
                        placeholder="What is in this dataset, and what are you trying to teach?"
                    />
                    <div className="prose-note text-xs leading-relaxed">
                        A managed <span className="font-mono">images</span> folder is created for
                        uploads. The defaults are 512 px, 7 aspect-ratio buckets and frame buckets{' '}
                        <span className="font-mono">[1]</span>; everything is editable later.
                    </div>
                </form>
            </Modal>

            <ConfirmDialog
                open={Boolean(deleteTarget)}
                title={`Delete “${deleteTarget?.name ?? 'dataset'}”?`}
                description="This removes its config and uploaded media from the workspace. Training jobs keep their own snapshots, so queued runs are not affected."
                confirmLabel="Delete dataset"
                destructive
                pending={deleteDataset.isPending}
                onConfirm={() => {
                    if (deleteTarget) deleteDataset.mutate(deleteTarget.id)
                }}
                onClose={() => setDeleteTarget(null)}
            />

            <DatasetEditor />
        </div>
    )
}

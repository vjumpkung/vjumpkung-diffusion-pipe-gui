import { api, ApiError, errorMessage } from '@/api/client'
import { queryKeys, useDataset, useDatasetToml } from '@/api/hooks'
import type { Dataset, DatasetFolder, DatasetSummary, MediaFile } from '@/api/types'
import { CodeBlock } from '@/components/ui/CodeBlock'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import { NumericField, SwitchField, TextAreaField, TextField } from '@/components/ui/Field'
import { Modal } from '@/components/ui/Modal'
import {
    cx,
    formatBytes,
    formatIntegerList,
    mediaUrl,
    parseIntegerList,
    pluralize
} from '@/lib/format'
import { useToastStore } from '@/store/toastStore'
import { useUiStore } from '@/store/uiStore'
import { type UseMutationResult, useMutation, useQueryClient } from '@tanstack/react-query'
import {
    Film,
    FolderOpen,
    Image as ImageIcon,
    Info,
    Plus,
    Save,
    Settings as SettingsIcon,
    Trash2,
    Upload
} from 'lucide-react'
import { type DragEvent, type FormEvent, useEffect, useRef, useState } from 'react'

const IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'])
const VIDEO_EXTENSIONS = new Set(['mp4', 'webm', 'mov', 'mkv', 'avi'])
const SUPPORTED_FILES_HINT =
    'Choose images (PNG, JPG, WEBP, BMP, GIF), videos (MP4, WEBM, MOV, MKV, AVI) or .txt captions.'

type UploadFailure = { name: string; reason: string }
type UploadOutcome = {
    uploaded: number
    failures: UploadFailure[]
    total: number
    skipped: number
}
type UploadProgress = { completed: number; total: number }
type UploadVariables = { datasetId: string; folderId: string; files: File[] }
type UploadMutation = UseMutationResult<UploadOutcome, Error, UploadVariables>

function fileExtension(name: string): string {
    const dot = name.lastIndexOf('.')
    return dot > 0 ? name.slice(dot + 1).toLowerCase() : ''
}

function fileStemKey(name: string): string {
    const dot = name.lastIndexOf('.')
    return (dot > 0 ? name.slice(0, dot) : name).toLowerCase()
}

function isCaptionFileName(name: string): boolean {
    return fileExtension(name) === 'txt'
}

function isMediaFileName(name: string): boolean {
    const extension = fileExtension(name)
    return IMAGE_EXTENSIONS.has(extension) || VIDEO_EXTENSIONS.has(extension)
}

function isSupportedUpload(name: string): boolean {
    return isCaptionFileName(name) || isMediaFileName(name)
}

function describeUploadFailures(failures: UploadFailure[]): string {
    const shown = failures
        .slice(0, 3)
        .map((failure) => `${failure.name}: ${failure.reason}`)
        .join('; ')
    const hidden = failures.length - 3
    return hidden > 0 ? `${shown} (+${hidden} more)` : shown
}

function uploadProgressLabel(progress: UploadProgress | null): string {
    if (!progress) return 'Uploading…'
    if (progress.completed >= progress.total) return 'Finishing upload…'
    return `Uploading ${progress.completed + 1} of ${progress.total}…`
}

function foldersOf(dataset: Dataset): DatasetFolder[] {
    return dataset.folders
}

export function DatasetEditor() {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const datasetId = useUiStore((state) => state.datasetEditorId)
    const tab = useUiStore((state) => state.datasetEditorTab)
    const setTab = useUiStore((state) => state.setDatasetTab)
    const closeEditor = useUiStore((state) => state.closeDataset)
    const datasetQuery = useDataset(datasetId, Boolean(datasetId))
    const tomlQuery = useDatasetToml(datasetId, Boolean(datasetId) && tab === 'settings')
    const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null)

    const upload = useMutation({
        mutationFn: async ({
            datasetId: uploadDatasetId,
            folderId: uploadFolderId,
            files
        }: UploadVariables): Promise<UploadOutcome> => {
            const failures: UploadFailure[] = []
            const seenMedia = new Set<string>()
            const seenCaptions = new Set<string>()
            const mediaStemSucceeded = new Map<string, boolean>()
            const queue: File[] = []
            let skipped = 0
            for (const file of files) {
                if (isCaptionFileName(file.name)) {
                    const key = fileStemKey(file.name)
                    if (seenCaptions.has(key)) {
                        failures.push({
                            name: file.name,
                            reason: 'duplicate caption filename in this selection'
                        })
                        continue
                    }
                    seenCaptions.add(key)
                    queue.push(file)
                } else if (isMediaFileName(file.name)) {
                    const key = file.name.toLowerCase()
                    const stemKey = fileStemKey(file.name)
                    if (seenMedia.has(key)) {
                        mediaStemSucceeded.set(stemKey, mediaStemSucceeded.get(stemKey) ?? false)
                        failures.push({
                            name: file.name,
                            reason: 'duplicate media filename in this selection'
                        })
                        continue
                    }
                    seenMedia.add(key)
                    queue.push(file)
                } else {
                    skipped += 1
                }
            }
            // Media goes first so every caption finds its matching media on the server.
            queue.sort(
                (a, b) => Number(isCaptionFileName(a.name)) - Number(isCaptionFileName(b.name))
            )
            let uploaded = 0
            for (const [index, file] of queue.entries()) {
                setUploadProgress({ completed: index, total: queue.length })
                const caption = isCaptionFileName(file.name)
                const stemKey = fileStemKey(file.name)
                if (caption && mediaStemSucceeded.get(stemKey) === false) {
                    failures.push({
                        name: file.name,
                        reason: 'skipped because its media file was not uploaded'
                    })
                    setUploadProgress({ completed: index + 1, total: queue.length })
                    continue
                }
                const formData = new FormData()
                formData.append('files', file, file.name)
                try {
                    const updated = await api.upload<Dataset>(
                        `/api/datasets/${uploadDatasetId}/folders/${uploadFolderId}/uploads`,
                        formData
                    )
                    uploaded += 1
                    if (!caption) mediaStemSucceeded.set(stemKey, true)
                    queryClient.setQueryData(queryKeys.dataset(uploadDatasetId), updated)
                } catch (error) {
                    if (!caption) {
                        mediaStemSucceeded.set(stemKey, mediaStemSucceeded.get(stemKey) ?? false)
                    }
                    failures.push({ name: file.name, reason: errorMessage(error) })
                }
                setUploadProgress({ completed: index + 1, total: queue.length })
            }
            return { uploaded, failures, total: queue.length, skipped }
        },
        onSuccess: (outcome, variables) => {
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({
                queryKey: queryKeys.datasetToml(variables.datasetId)
            })
            const skippedNote =
                outcome.skipped > 0
                    ? ` ${pluralize(outcome.skipped, 'unsupported file')} skipped.`
                    : ''
            if (outcome.total === 0) {
                pushToast({
                    tone: 'error',
                    title: 'Nothing to upload',
                    message:
                        outcome.failures.length > 0
                            ? `${describeUploadFailures(outcome.failures)}${skippedNote}`
                            : `${SUPPORTED_FILES_HINT}${skippedNote}`
                })
                return
            }
            if (outcome.uploaded === 0) {
                pushToast({
                    tone: 'error',
                    title: 'Upload failed',
                    message: `${describeUploadFailures(outcome.failures)}${skippedNote}`
                })
                return
            }
            if (outcome.failures.length > 0) {
                pushToast({
                    tone: 'info',
                    title: 'Upload finished with issues',
                    message: `Uploaded ${outcome.uploaded} of ${outcome.total} files.${skippedNote} ${describeUploadFailures(outcome.failures)}`
                })
                return
            }
            pushToast({
                tone: outcome.skipped > 0 ? 'info' : 'success',
                title: 'Upload finished',
                message: `Uploaded ${pluralize(outcome.uploaded, 'file')}.${skippedNote} Captions pair by matching filename stem.`
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Upload failed',
                message: errorMessage(error)
            })
        },
        onSettled: () => setUploadProgress(null)
    })

    const closeEditorSafely = () => {
        if (upload.isPending) {
            pushToast({
                tone: 'info',
                title: 'Upload in progress',
                message: 'Wait for the current upload to finish before closing the editor.'
            })
            return
        }
        closeEditor()
    }

    if (!datasetId) return null
    const dataset = datasetQuery.data
    return (
        <Modal
            open={Boolean(datasetId)}
            title="Edit dataset"
            description="Media, captions and diffusion-pipe bucket settings. Changes save straight to the workspace."
            onClose={closeEditorSafely}
            size="xl"
        >
            {datasetQuery.isPending ? (
                <div className="flex flex-col gap-4" aria-hidden="true">
                    <div className="skeleton h-10 w-56" />
                    <div className="skeleton h-48 w-full !rounded-[14px]" />
                </div>
            ) : datasetQuery.isError || !dataset ? (
                <div className="dashed-state flex flex-col items-center px-6 py-10 text-center text-sm">
                    <p>The dataset could not be loaded. It may have been deleted.</p>
                    <button
                        type="button"
                        className="btn btn-primary mt-4"
                        onClick={() => void datasetQuery.refetch()}
                    >
                        Try again
                    </button>
                </div>
            ) : (
                <div className="flex flex-col gap-5">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="min-w-0">
                            <p className="truncate text-lg font-bold tracking-[-0.01em]">
                                {dataset.name}
                            </p>
                            <p className="text-xs text-muted-foreground">
                                {upload.isPending
                                    ? uploadProgressLabel(uploadProgress)
                                    : `${pluralize(dataset.media_count, 'media file')} across ${pluralize(dataset.folders.length, 'folder')}`}
                            </p>
                        </div>
                        <div
                            className="segmented"
                            role="group"
                            aria-label="Dataset editor sections"
                        >
                            <button
                                type="button"
                                aria-pressed={tab === 'media'}
                                onClick={() => setTab('media')}
                                disabled={upload.isPending}
                            >
                                <ImageIcon aria-hidden="true" /> Media &amp; captions
                            </button>
                            <button
                                type="button"
                                aria-pressed={tab === 'settings'}
                                onClick={() => setTab('settings')}
                                disabled={upload.isPending}
                            >
                                <SettingsIcon aria-hidden="true" /> Settings
                            </button>
                        </div>
                    </div>
                    {tab === 'media' ? (
                        <MediaTab
                            dataset={dataset}
                            upload={upload}
                            uploadProgress={uploadProgress}
                        />
                    ) : (
                        <SettingsTab
                            key={`${dataset.id}:${dataset.updated_at}`}
                            dataset={dataset}
                            toml={tomlQuery.data?.toml}
                            tomlLoading={tomlQuery.isPending}
                        />
                    )}
                </div>
            )}
        </Modal>
    )
}

function MediaTab({
    dataset,
    upload,
    uploadProgress
}: {
    dataset: Dataset
    upload: UploadMutation
    uploadProgress: UploadProgress | null
}) {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const folderId = useUiStore((state) => state.datasetEditorFolderId)
    const setDatasetFolder = useUiStore((state) => state.setDatasetFolder)
    const setTab = useUiStore((state) => state.setDatasetTab)
    const folders = foldersOf(dataset)
    const folder = folders.find((item) => item.id === folderId) ?? folders[0]
    const [selectedName, setSelectedName] = useState<string | null>(null)
    const [caption, setCaption] = useState('')
    const [confirmDelete, setConfirmDelete] = useState<MediaFile | null>(null)
    const [dragging, setDragging] = useState(false)
    const fileInputRef = useRef<HTMLInputElement>(null)
    const folderInputRef = useRef<HTMLInputElement>(null)

    useEffect(() => {
        if (folder && folder.id !== folderId) setDatasetFolder(folder.id)
    }, [folder, folderId, setDatasetFolder])

    useEffect(() => {
        setSelectedName(null)
        setConfirmDelete(null)
    }, [dataset.id, folder?.id])

    useEffect(() => {
        if (!folder) return
        if (selectedName && folder.media.some((item) => item.media_name === selectedName)) {
            return
        }
        setSelectedName(folder.media[0]?.media_name ?? null)
    }, [folder, selectedName])

    const selectedMedia = folder?.media.find((item) => item.media_name === selectedName) ?? null
    const selectedKey =
        folder && selectedMedia ? `${dataset.id}:${folder.id}:${selectedMedia.media_name}` : ''
    const selectedCaption = selectedMedia?.caption ?? ''

    useEffect(() => {
        setCaption(selectedCaption)
        // Reset only when a different file is selected; refreshes keep unsaved edits.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [selectedKey])

    const captionDirty = selectedMedia ? caption !== selectedCaption : false

    useEffect(() => {
        if (!captionDirty) setCaption(selectedCaption)
    }, [selectedCaption, captionDirty])

    const saveCaption = useMutation({
        mutationFn: () => {
            if (!folder || !selectedMedia) throw new Error('No media selected')
            return api.patch<Dataset>(
                `/api/datasets/${dataset.id}/folders/${folder.id}/media/${encodeURIComponent(selectedMedia.media_name)}`,
                { caption }
            )
        },
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            pushToast({
                tone: 'success',
                title: 'Caption saved',
                message: selectedMedia ? `${selectedMedia.media_name} was updated.` : undefined
            })
        },
        onError: (error) => {
            const extra =
                error instanceof ApiError && error.errors[0] ? ` ${error.errors[0].message}` : ''
            pushToast({
                tone: 'error',
                title: 'Could not save the caption',
                message: `${errorMessage(error)}${extra}`
            })
        }
    })

    const deleteMedia = useMutation({
        mutationFn: (media: MediaFile) => {
            if (!folder) throw new Error('No folder selected')
            return api.delete<Dataset>(
                `/api/datasets/${dataset.id}/folders/${folder.id}/media/${encodeURIComponent(media.media_name)}`
            )
        },
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            setConfirmDelete(null)
            setSelectedName(null)
            pushToast({ tone: 'info', title: 'Media removed' })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not remove the media',
                message: errorMessage(error)
            })
        }
    })

    if (!folder) return null

    const startUpload = (files: File[]) => {
        if (files.length === 0) {
            pushToast({
                tone: 'error',
                title: 'Nothing to upload',
                message: SUPPORTED_FILES_HINT
            })
            return
        }
        if (!files.some((file) => isSupportedUpload(file.name))) {
            pushToast({
                tone: 'error',
                title: 'Nothing to upload',
                message: SUPPORTED_FILES_HINT
            })
            return
        }
        if (upload.isPending) return
        upload.mutate({ datasetId: dataset.id, folderId: folder.id, files })
    }

    const handleInput = (input: HTMLInputElement | null) => {
        if (!input) return
        const files = input.files ? Array.from(input.files) : []
        startUpload(files)
        input.value = ''
    }

    const handleDrop = (event: DragEvent<HTMLDivElement>) => {
        event.preventDefault()
        setDragging(false)
        startUpload(Array.from(event.dataTransfer.files))
    }

    const dropButtons = (
        <div className="flex flex-wrap items-center justify-center gap-2">
            <button
                type="button"
                className="btn btn-sm"
                onClick={() => fileInputRef.current?.click()}
                disabled={upload.isPending}
            >
                <Upload /> Choose files
            </button>
            <button
                type="button"
                className="btn btn-sm"
                onClick={() => folderInputRef.current?.click()}
                disabled={upload.isPending}
            >
                <FolderOpen /> Choose folder
            </button>
        </div>
    )

    return (
        <div className="flex flex-col gap-4">
            <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".png,.jpg,.jpeg,.webp,.bmp,.gif,.mp4,.webm,.mov,.mkv,.avi,.txt"
                className="sr-only"
                aria-label="Choose media and caption files"
                onChange={(event) => handleInput(event.currentTarget)}
            />
            <input
                ref={(node) => {
                    folderInputRef.current = node
                    if (node) node.setAttribute('webkitdirectory', '')
                }}
                type="file"
                multiple
                className="sr-only"
                aria-label="Choose a folder of media and captions"
                onChange={(event) => handleInput(event.currentTarget)}
            />

            <div className="flex flex-wrap items-center gap-2 overflow-x-auto pb-1">
                {folders.map((item) => {
                    const active = item.id === folder.id
                    return (
                        <button
                            key={item.id}
                            type="button"
                            onClick={() => setDatasetFolder(item.id)}
                            disabled={upload.isPending}
                            className={cx(
                                'inline-flex min-h-10 shrink-0 items-center gap-2 rounded-full border px-3.5 text-[0.8125rem] font-medium transition-colors',
                                'disabled:cursor-not-allowed disabled:opacity-60',
                                active
                                    ? 'border-transparent bg-brand-yellow text-ink'
                                    : 'border-input bg-card text-foreground hover:bg-muted'
                            )}
                            aria-pressed={active}
                        >
                            {item.name}
                            <span className="tabular text-xs">
                                {item.media.length}
                                {item.num_repeats > 1 ? ` · ×${item.num_repeats}` : ''}
                            </span>
                        </button>
                    )
                })}
                <button
                    type="button"
                    className="btn btn-quiet btn-sm ml-auto shrink-0"
                    onClick={() => setTab('settings')}
                    disabled={upload.isPending}
                >
                    <SettingsIcon /> Manage folders
                </button>
            </div>

            {folder.media.length === 0 ? (
                <div
                    onDragOver={(event) => {
                        event.preventDefault()
                        setDragging(true)
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={handleDrop}
                    className={cx(
                        'dashed-state flex flex-col items-center px-6 py-12 text-center transition-colors',
                        dragging && 'border-solid border-foreground bg-muted'
                    )}
                >
                    <span className="mb-4 inline-flex size-12 items-center justify-center rounded-full bg-card text-foreground">
                        {upload.isPending ? (
                            <span className="spinner" aria-hidden="true" />
                        ) : (
                            <Upload className="size-5" aria-hidden="true" />
                        )}
                    </span>
                    <h3 className="text-lg font-bold tracking-[-0.01em] text-foreground">
                        {upload.isPending
                            ? uploadProgressLabel(uploadProgress)
                            : `Add media to “${folder.name}”`}
                    </h3>
                    <p className="mt-2 max-w-md text-sm leading-relaxed">
                        Drop images, videos and <code className="font-mono">.txt</code> captions
                        here, or choose a folder from your computer. Captions pair when the file
                        stem matches, for example <code className="font-mono">portrait.png</code>{' '}
                        and <code className="font-mono">portrait.txt</code>.
                    </p>
                    <div className="mt-5">{dropButtons}</div>
                    <p className="mt-4 text-xs text-muted-foreground">
                        Images: PNG, JPG, WEBP, BMP, GIF · Video: MP4, WEBM, MOV, MKV, AVI
                    </p>
                </div>
            ) : (
                <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_20rem]">
                    <div className="min-w-0">
                        <div
                            onDragOver={(event) => {
                                event.preventDefault()
                                setDragging(true)
                            }}
                            onDragLeave={() => setDragging(false)}
                            onDrop={handleDrop}
                            className={cx(
                                'dashed-state flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs transition-colors',
                                dragging && 'border-solid border-foreground bg-muted'
                            )}
                        >
                            <span className="flex items-center gap-2">
                                {upload.isPending ? (
                                    <span className="spinner" aria-hidden="true" />
                                ) : (
                                    <Upload className="size-4" aria-hidden="true" />
                                )}
                                {upload.isPending
                                    ? uploadProgressLabel(uploadProgress)
                                    : 'Drop more files here, or add a whole folder.'}
                            </span>
                            {dropButtons}
                        </div>
                        <div className="mt-4 grid grid-cols-3 gap-x-3 gap-y-4 sm:grid-cols-4">
                            {folder.media.map((media) => {
                                const active = media.media_name === selectedName
                                const captionOk =
                                    media.has_caption && (media.caption ?? '').trim() !== ''
                                return (
                                    <div key={media.media_name} className="min-w-0">
                                        <button
                                            type="button"
                                            aria-label={`Edit caption for ${media.media_name}`}
                                            aria-pressed={active}
                                            onClick={() => setSelectedName(media.media_name)}
                                            className={cx(
                                                'relative block aspect-square w-full overflow-hidden rounded-[10px] border bg-muted transition-shadow',
                                                active
                                                    ? 'border-transparent ring-2 ring-ring ring-offset-2 ring-offset-card'
                                                    : 'border-border hover:border-foreground'
                                            )}
                                        >
                                            {media.kind === 'image' ? (
                                                <img
                                                    src={mediaUrl(dataset.id, folder.id, media)}
                                                    alt=""
                                                    loading="lazy"
                                                    className="size-full object-cover"
                                                />
                                            ) : (
                                                <span className="flex size-full items-center justify-center text-muted-foreground">
                                                    <Film className="size-7" aria-hidden="true" />
                                                </span>
                                            )}
                                            <span
                                                className={cx(
                                                    'absolute top-2 right-2 size-2.5 rounded-full border border-ink/30',
                                                    captionOk ? 'bg-brand-cyan' : 'bg-brand-pink'
                                                )}
                                                title={
                                                    captionOk
                                                        ? 'Has caption text'
                                                        : media.has_caption
                                                          ? 'Caption file is empty'
                                                          : 'No caption yet'
                                                }
                                            />
                                        </button>
                                        <p className="mt-1.5 truncate font-mono text-[11px] leading-tight text-muted-foreground">
                                            {media.media_name}
                                        </p>
                                    </div>
                                )
                            })}
                        </div>
                    </div>

                    <aside className="min-w-0 rounded-xl border border-border bg-background p-4">
                        {selectedMedia ? (
                            <>
                                <div className="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-[10px] border border-border bg-muted">
                                    {selectedMedia.kind === 'image' ? (
                                        <img
                                            src={mediaUrl(dataset.id, folder.id, selectedMedia)}
                                            alt={selectedMedia.caption ?? selectedMedia.media_name}
                                            className="size-full object-contain"
                                        />
                                    ) : (
                                        <div className="flex flex-col items-center gap-2 text-muted-foreground">
                                            <Film className="size-8" aria-hidden="true" />
                                            <span className="text-xs">
                                                Video preview is not rendered
                                            </span>
                                        </div>
                                    )}
                                </div>
                                <div className="mt-3 flex items-center justify-between gap-3">
                                    <p
                                        className="min-w-0 truncate font-mono text-xs"
                                        title={selectedMedia.media_name}
                                    >
                                        {selectedMedia.media_name}
                                    </p>
                                    <span className="tag tag-neutral shrink-0">
                                        {selectedMedia.kind === 'image' ? 'Image' : 'Video'} ·{' '}
                                        {formatBytes(selectedMedia.size)}
                                    </span>
                                </div>
                                <div className="mt-4">
                                    <label htmlFor="media-caption" className="field-label">
                                        <span>Caption</span>
                                        {captionDirty ? (
                                            <span className="tag tag-pink ml-auto !py-0 !text-[10px]">
                                                Unsaved
                                            </span>
                                        ) : null}
                                    </label>
                                    <textarea
                                        id="media-caption"
                                        className="field-input font-sans"
                                        rows={8}
                                        value={caption}
                                        onChange={(event) => setCaption(event.target.value)}
                                        placeholder="Describe what should be learned from this file…"
                                        aria-describedby="media-caption-help"
                                    />
                                    <p id="media-caption-help" className="field-help">
                                        Saved beside the media as{' '}
                                        <code className="font-mono">{selectedMedia.stem}.txt</code>.
                                        Multi-line captions are allowed.
                                    </p>
                                </div>
                                <button
                                    type="button"
                                    className="btn btn-primary mt-4 w-full"
                                    onClick={() => saveCaption.mutate()}
                                    disabled={!captionDirty || saveCaption.isPending}
                                >
                                    {saveCaption.isPending ? (
                                        <span className="spinner" aria-hidden="true" />
                                    ) : (
                                        <Save />
                                    )}
                                    {saveCaption.isPending ? 'Saving…' : 'Save caption'}
                                </button>
                                <button
                                    type="button"
                                    className="btn btn-danger btn-sm mt-2 w-full"
                                    onClick={() => setConfirmDelete(selectedMedia)}
                                    disabled={deleteMedia.isPending}
                                >
                                    <Trash2 /> Remove media
                                </button>
                            </>
                        ) : (
                            <div className="dashed-state px-4 py-8 text-center text-xs leading-relaxed">
                                Select a file to edit its caption.
                            </div>
                        )}
                    </aside>
                </div>
            )}

            <ConfirmDialog
                open={Boolean(confirmDelete)}
                title={`Remove “${confirmDelete?.media_name ?? 'media'}”?`}
                description={
                    confirmDelete
                        ? `This deletes the media file and its paired ${confirmDelete.stem}.txt caption from the dataset folder. It cannot be undone.`
                        : ''
                }
                confirmLabel="Remove media"
                destructive
                pending={deleteMedia.isPending}
                onConfirm={() => {
                    if (confirmDelete) deleteMedia.mutate(confirmDelete)
                }}
                onClose={() => setConfirmDelete(null)}
            />
        </div>
    )
}

function SettingsTab({
    dataset,
    toml,
    tomlLoading
}: {
    dataset: Dataset
    toml?: string
    tomlLoading: boolean
}) {
    return (
        <div className="flex flex-col gap-5">
            <DetailsForm dataset={dataset} />
            <FoldersManager dataset={dataset} />
            <details className="rounded-xl border border-border bg-card p-4 sm:p-5">
                <summary className="flex cursor-pointer items-center justify-between gap-3 text-base font-semibold">
                    <span>Dataset TOML preview</span>
                    <span className="text-xs font-normal text-muted-foreground">
                        What diffusion-pipe reads
                    </span>
                </summary>
                <div className="mt-4">
                    {toml ? (
                        <CodeBlock code={toml} maxHeight={280} ariaLabel="Dataset TOML preview" />
                    ) : (
                        <div className="dashed-state px-4 py-6 text-center text-xs">
                            {tomlLoading ? 'Rendering dataset.toml…' : 'Preview unavailable.'}
                        </div>
                    )}
                </div>
            </details>
        </div>
    )
}

function DetailsForm({ dataset }: { dataset: Dataset }) {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const options = dataset.options
    const [name, setName] = useState(dataset.name)
    const [description, setDescription] = useState(dataset.description)
    const [resolutionsText, setResolutionsText] = useState(formatIntegerList(options.resolutions))
    const [frameBucketsText, setFrameBucketsText] = useState(
        formatIntegerList(options.frame_buckets)
    )
    const [enableAr, setEnableAr] = useState(options.enable_ar_bucket)
    const [minAr, setMinAr] = useState<number | null>(options.min_ar)
    const [maxAr, setMaxAr] = useState<number | null>(options.max_ar)
    const [numArBuckets, setNumArBuckets] = useState<number | null>(options.num_ar_buckets)
    const [skipEmpty, setSkipEmpty] = useState(options.skip_empty_caption)
    const [captionPrefix, setCaptionPrefix] = useState(options.caption_prefix)
    const [shuffleNum, setShuffleNum] = useState<number | null>(options.cache_shuffle_num)
    const [delimiter, setDelimiter] = useState(options.cache_shuffle_delimiter)
    const [advancedToml, setAdvancedToml] = useState(options.advanced_toml ?? '')
    const [formError, setFormError] = useState<string | null>(null)

    const save = useMutation({
        mutationFn: (payload: {
            name: string
            description: string
            options: {
                resolutions: number[]
                enable_ar_bucket: boolean
                min_ar: number
                max_ar: number
                num_ar_buckets: number
                frame_buckets: number[]
                skip_empty_caption: boolean
                caption_prefix: string
                cache_shuffle_num: number
                cache_shuffle_delimiter: string
                advanced_toml: string
            }
        }) => api.patch<Dataset>(`/api/datasets/${dataset.id}`, payload),
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            setFormError(null)
            pushToast({
                tone: 'success',
                title: 'Dataset settings saved',
                message: 'New training jobs will snapshot these bucket settings.'
            })
        },
        onError: (error) => {
            const message =
                error instanceof ApiError && error.errors[0]
                    ? `${error.detail} ${error.errors[0].message}`
                    : errorMessage(error)
            setFormError(message)
            pushToast({ tone: 'error', title: 'Could not save dataset settings', message })
        }
    })

    const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        if (!name.trim()) {
            setFormError('Dataset name is required.')
            return
        }
        if (name.trim().length > 80) {
            setFormError('Dataset name must be at most 80 characters.')
            return
        }
        const resolutions = parseIntegerList(resolutionsText)
        const frameBuckets = parseIntegerList(frameBucketsText)
        if (!resolutions) {
            setFormError('Resolutions must be comma-separated whole numbers, for example 512, 768.')
            return
        }
        if (!frameBuckets) {
            setFormError('Frame buckets must be comma-separated whole numbers, for example 1, 33.')
            return
        }
        if (minAr === null || maxAr === null || numArBuckets === null || shuffleNum === null) {
            setFormError('Complete the aspect-ratio, bucket and shuffle numbers before saving.')
            return
        }
        if (!Number.isInteger(numArBuckets) || !Number.isInteger(shuffleNum)) {
            setFormError('Aspect-ratio buckets and shuffle count must be whole numbers.')
            return
        }
        setFormError(null)
        save.mutate({
            name: name.trim(),
            description,
            options: {
                resolutions,
                enable_ar_bucket: enableAr,
                min_ar: minAr,
                max_ar: maxAr,
                num_ar_buckets: numArBuckets,
                frame_buckets: frameBuckets,
                skip_empty_caption: skipEmpty,
                caption_prefix: captionPrefix,
                cache_shuffle_num: shuffleNum,
                cache_shuffle_delimiter: delimiter,
                advanced_toml: advancedToml
            }
        })
    }

    return (
        <form
            className="rounded-xl border border-border bg-card p-4 sm:p-5"
            onSubmit={handleSubmit}
        >
            <h3 className="text-base font-bold tracking-[-0.01em]">Details &amp; bucket options</h3>
            <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                Resolutions are side lengths in pixels. Each image is bucketed by aspect ratio at
                every listed area, so more resolutions means more training examples.
            </p>
            <div className="mt-4 grid gap-x-5 gap-y-4 sm:grid-cols-2">
                <TextField
                    id="dataset-edit-name"
                    label="Name"
                    required
                    value={name}
                    onChange={setName}
                    maxLength={80}
                />
                <TextAreaField
                    id="dataset-edit-description"
                    label="Description"
                    value={description}
                    onChange={setDescription}
                    rows={2}
                    placeholder="Optional notes about this dataset"
                    className="sm:row-span-1"
                />
                <TextField
                    id="dataset-resolutions"
                    label="Resolutions (px)"
                    required
                    mono
                    value={resolutionsText}
                    onChange={setResolutionsText}
                    placeholder="512"
                    help="Comma-separated side lengths, for example 512, 768, 1024."
                />
                <TextField
                    id="dataset-frame-buckets"
                    label="Frame buckets"
                    required
                    mono
                    value={frameBucketsText}
                    onChange={setFrameBucketsText}
                    placeholder="1"
                    help="Increasing frame counts separated by commas, always starting with 1."
                />
                <NumericField
                    id="dataset-min-ar"
                    label="Min aspect ratio"
                    required
                    value={minAr}
                    onChange={setMinAr}
                    help="Width ÷ height, for example 0.5."
                />
                <NumericField
                    id="dataset-max-ar"
                    label="Max aspect ratio"
                    required
                    value={maxAr}
                    onChange={setMaxAr}
                    help="Width ÷ height, for example 2."
                />
                <NumericField
                    id="dataset-ar-buckets"
                    label="Aspect-ratio buckets"
                    required
                    integer
                    value={numArBuckets}
                    onChange={setNumArBuckets}
                    help="Evenly spaced between min and max in log space."
                />
                <NumericField
                    id="dataset-shuffle-num"
                    label="Caption shuffle count"
                    required
                    integer
                    value={shuffleNum}
                    onChange={setShuffleNum}
                    help="0 keeps the original caption. Higher values expand shuffled tag variants."
                />
                <TextField
                    id="dataset-caption-prefix"
                    label="Caption prefix"
                    value={captionPrefix}
                    onChange={setCaptionPrefix}
                    placeholder="Optional"
                    help="Prepended to every caption, for example “masterpiece, ”."
                />
                <TextField
                    id="dataset-shuffle-delimiter"
                    label="Shuffle delimiter"
                    value={delimiter}
                    onChange={setDelimiter}
                    placeholder=", "
                    disabled={shuffleNum === 0}
                    help="Only used when caption shuffle count is above 0."
                />
                <div className="flex items-end">
                    <SwitchField
                        id="dataset-enable-ar"
                        className="w-full pb-1"
                        label="Enable aspect-ratio bucketing"
                        checked={enableAr}
                        onChange={setEnableAr}
                        help="Groups images into buckets that share an aspect ratio."
                    />
                </div>
                <div className="flex items-end">
                    <SwitchField
                        id="dataset-skip-empty"
                        className="w-full pb-1"
                        label="Skip empty captions"
                        checked={skipEmpty}
                        onChange={setSkipEmpty}
                        help="Drops media without caption text. Turn off to train with empty captions."
                    />
                </div>
                <TextAreaField
                    id="dataset-advanced-toml"
                    className="sm:col-span-2"
                    label="Advanced dataset TOML overrides (optional)"
                    mono
                    rows={5}
                    value={advancedToml}
                    onChange={setAdvancedToml}
                    placeholder={'size_buckets = [[960, 960, 1], [960, 704, 1]]'}
                    help="Top-level options merged after this form. Useful for Cosmos fixed size_buckets. Folder entries and any path/directory keys are rejected."
                />
            </div>
            {formError ? (
                <p className="field-error mt-4" role="alert">
                    {formError}
                </p>
            ) : null}
            <div className="mt-5 flex items-center justify-end gap-3 border-t border-border pt-4">
                <button type="submit" className="btn btn-primary" disabled={save.isPending}>
                    {save.isPending ? <span className="spinner" aria-hidden="true" /> : <Save />}
                    {save.isPending ? 'Saving…' : 'Save details & options'}
                </button>
            </div>
        </form>
    )
}

function FoldersManager({ dataset }: { dataset: Dataset }) {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const [newName, setNewName] = useState('')
    const [newRepeats, setNewRepeats] = useState<number | null>(1)

    const addFolder = useMutation({
        mutationFn: (payload: { name: string; num_repeats: number }) =>
            api.post<Dataset>(`/api/datasets/${dataset.id}/folders`, payload),
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            setNewName('')
            setNewRepeats(1)
            pushToast({
                tone: 'success',
                title: 'Folder added',
                message: 'Open the Media tab to upload files into it.'
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not add the folder',
                message: errorMessage(error)
            })
        }
    })

    const handleAdd = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        if (!newName.trim()) {
            pushToast({ tone: 'error', title: 'Folder name is required' })
            return
        }
        if (
            newRepeats === null ||
            !Number.isInteger(newRepeats) ||
            newRepeats < 1 ||
            newRepeats > 1000
        ) {
            pushToast({ tone: 'error', title: 'Repeats must be a whole number from 1 to 1000' })
            return
        }
        addFolder.mutate({ name: newName.trim(), num_repeats: newRepeats })
    }

    return (
        <section className="rounded-xl border border-border bg-card p-4 sm:p-5">
            <h3 className="text-base font-bold tracking-[-0.01em]">Folders</h3>
            <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                Every folder becomes one <code className="font-mono">[[directory]]</code> entry in
                the dataset config. Repeats duplicate the folder for each epoch.
            </p>
            <div className="mt-4 flex flex-col gap-3">
                {dataset.folders.map((folder) => (
                    <FolderRow
                        key={`${folder.id}:${folder.name}:${folder.num_repeats}`}
                        dataset={dataset}
                        folder={folder}
                        canDelete={dataset.folders.length > 1}
                    />
                ))}
            </div>
            <form
                className="mt-4 grid items-end gap-3 border-t border-border pt-4 sm:grid-cols-[minmax(0,1fr)_8rem_auto]"
                onSubmit={handleAdd}
            >
                <TextField
                    id="new-folder-name"
                    label="Add a folder"
                    value={newName}
                    onChange={setNewName}
                    placeholder="style reference, close-ups…"
                    maxLength={60}
                />
                <NumericField
                    id="new-folder-repeats"
                    label="Repeats"
                    integer
                    value={newRepeats}
                    onChange={setNewRepeats}
                />
                <button
                    type="submit"
                    className="btn mb-[1px] sm:mb-0"
                    disabled={addFolder.isPending}
                >
                    {addFolder.isPending ? (
                        <span className="spinner" aria-hidden="true" />
                    ) : (
                        <Plus />
                    )}
                    Add folder
                </button>
            </form>
        </section>
    )
}

function FolderRow({
    dataset,
    folder,
    canDelete
}: {
    dataset: Dataset
    folder: DatasetFolder
    canDelete: boolean
}) {
    const queryClient = useQueryClient()
    const pushToast = useToastStore((state) => state.push)
    const [name, setName] = useState(folder.name)
    const [repeats, setRepeats] = useState<number | null>(folder.num_repeats)
    const [confirmDelete, setConfirmDelete] = useState(false)
    const dirty = name !== folder.name || repeats !== folder.num_repeats

    const save = useMutation({
        mutationFn: (payload: { name: string; num_repeats: number }) =>
            api.patch<Dataset>(`/api/datasets/${dataset.id}/folders/${folder.id}`, payload),
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            pushToast({
                tone: 'success',
                title: 'Folder saved',
                message: `${name.trim()} was updated.`
            })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not save the folder',
                message: errorMessage(error)
            })
        }
    })

    const remove = useMutation({
        mutationFn: () => api.delete<Dataset>(`/api/datasets/${dataset.id}/folders/${folder.id}`),
        onSuccess: (updated) => {
            queryClient.setQueryData(queryKeys.dataset(dataset.id), updated)
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasets })
            void queryClient.invalidateQueries({ queryKey: queryKeys.datasetToml(dataset.id) })
            setConfirmDelete(false)
            pushToast({ tone: 'info', title: 'Folder removed' })
        },
        onError: (error) => {
            pushToast({
                tone: 'error',
                title: 'Could not remove the folder',
                message: errorMessage(error)
            })
        }
    })

    const handleSave = () => {
        if (!name.trim()) {
            pushToast({ tone: 'error', title: 'Folder name is required' })
            return
        }
        if (repeats === null || !Number.isInteger(repeats) || repeats < 1 || repeats > 1000) {
            pushToast({ tone: 'error', title: 'Repeats must be a whole number from 1 to 1000' })
            return
        }
        save.mutate({ name: name.trim(), num_repeats: repeats })
    }

    return (
        <div className="rounded-xl border border-border bg-background p-3.5">
            <div className="grid items-end gap-3 sm:grid-cols-[minmax(0,1fr)_7.5rem_auto]">
                <TextField
                    id={`folder-name-${folder.id}`}
                    label="Folder name"
                    value={name}
                    onChange={setName}
                    maxLength={60}
                />
                <NumericField
                    id={`folder-repeats-${folder.id}`}
                    label="Repeats"
                    integer
                    value={repeats}
                    onChange={setRepeats}
                />
                <div className="flex items-center gap-1 sm:pb-0.5">
                    <button
                        type="button"
                        className="btn btn-icon"
                        onClick={handleSave}
                        disabled={!dirty || save.isPending}
                        aria-label={`Save folder ${folder.name}`}
                        title="Save folder"
                    >
                        {save.isPending ? (
                            <span className="spinner" aria-hidden="true" />
                        ) : (
                            <Save />
                        )}
                    </button>
                    <button
                        type="button"
                        className="btn btn-quiet btn-icon"
                        onClick={() => setConfirmDelete(true)}
                        disabled={!canDelete}
                        aria-label={`Delete folder ${folder.name}`}
                        title={canDelete ? 'Delete folder' : 'A dataset needs at least one folder.'}
                    >
                        <Trash2 />
                    </button>
                </div>
            </div>
            <p className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
                <span className="font-mono">{folder.id}</span>
                <span>·</span>
                <span>{pluralize(folder.media.length, 'media file')}</span>
                {folder.media.length > 0 ? (
                    <>
                        <span>·</span>
                        <span>{pluralize(folder.captioned_count, 'caption')}</span>
                    </>
                ) : null}
            </p>
            <ConfirmDialog
                open={confirmDelete}
                title={`Delete the “${folder.name}” folder?`}
                description="This removes the folder, its uploaded files and captions. Jobs that already captured this dataset keep their own snapshot."
                confirmLabel="Delete folder"
                destructive
                pending={remove.isPending}
                onConfirm={() => remove.mutate()}
                onClose={() => setConfirmDelete(false)}
            >
                <p className="flex items-start gap-2 text-xs">
                    <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                    {pluralize(folder.media.length, 'media file')} in this folder will be deleted.
                </p>
            </ConfirmDialog>
        </div>
    )
}

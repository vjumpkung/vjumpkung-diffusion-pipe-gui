import type { Preset, TrainingDraft } from '@/api/types'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export function createDraftFromPreset(preset: Preset, datasetId = ''): TrainingDraft {
    const defaults = preset.training_defaults
    const optimizer = preset.optimizer_defaults
    const adapter = preset.adapter_defaults
    const downloadPaths = new Map(
        preset.download_paths.map((item) => [item.field, item.path] as const)
    )
    const model: Record<string, string> = {}
    for (const field of preset.fields) {
        if (field.kind === 'path') {
            model[field.key] = downloadPaths.get(field.key) ?? ''
        } else {
            model[field.key] = field.default ?? ''
        }
    }
    return {
        name: `My first ${preset.name} LoRA`,
        preset_id: preset.id,
        adapter_mode: 'lora',
        output_folder: `training_runs/${preset.id}-first-lora`,
        dataset_id: datasetId,
        model,
        training: {
            epochs: defaults.epochs,
            max_steps: defaults.max_steps,
            micro_batch_size_per_gpu: defaults.micro_batch_size_per_gpu,
            pipeline_stages: defaults.pipeline_stages,
            gradient_accumulation_steps: defaults.gradient_accumulation_steps,
            gradient_clipping: defaults.gradient_clipping,
            warmup_steps: defaults.warmup_steps,
            lr_scheduler: defaults.lr_scheduler,
            blocks_to_swap: defaults.blocks_to_swap,
            activation_checkpointing: defaults.activation_checkpointing,
            save_every_n_epochs: defaults.save_every_n_epochs,
            checkpoint_every_n_minutes: defaults.checkpoint_every_n_minutes,
            save_dtype: defaults.save_dtype,
            caching_batch_size: defaults.caching_batch_size,
            steps_per_print: defaults.steps_per_print,
            compile: defaults.compile,
            video_clip_mode: defaults.video_clip_mode
        },
        adapter: {
            rank: adapter.rank,
            dtype: adapter.dtype,
            dropout: adapter.dropout
        },
        optimizer: {
            type: optimizer.type,
            lr: optimizer.lr,
            betas: optimizer.betas ? optimizer.betas.join(', ') : '',
            weight_decay: optimizer.weight_decay,
            eps: optimizer.eps,
            gradient_release: optimizer.gradient_release
        },
        launch: {
            num_gpus: 1,
            cache_only: false,
            regenerate_cache: false,
            trust_cache: false,
            resume_mode: 'none',
            checkpoint_name: '',
            master_port: 29500
        },
        overrides_toml: ''
    }
}

interface TrainingStore {
    drafts: Record<string, TrainingDraft>
    ensureDraft: (preset: Preset, datasetId?: string) => void
    updateDraft: (presetId: string, patch: Partial<TrainingDraft>) => void
    resetDraft: (preset: Preset, datasetId?: string) => void
}

export const useTrainingStore = create<TrainingStore>()(
    persist(
        (set, get) => ({
            drafts: {},
            ensureDraft: (preset, datasetId = '') => {
                const existing = get().drafts[preset.id]
                if (existing) {
                    const downloadPaths = new Map(
                        preset.download_paths.map((item) => [item.field, item.path] as const)
                    )
                    const model = { ...existing.model }
                    let changed = false
                    for (const field of preset.fields) {
                        if (
                            field.kind === 'path' &&
                            !(model[field.key] ?? '').trim() &&
                            downloadPaths.has(field.key)
                        ) {
                            const fallback = downloadPaths.get(field.key)
                            if (fallback) {
                                model[field.key] = fallback
                                changed = true
                            }
                        }
                    }
                    if (changed) {
                        set({
                            drafts: {
                                ...get().drafts,
                                [preset.id]: { ...existing, model }
                            }
                        })
                    }
                    return
                }
                set({
                    drafts: {
                        ...get().drafts,
                        [preset.id]: createDraftFromPreset(preset, datasetId)
                    }
                })
            },
            updateDraft: (presetId, patch) => {
                const current = get().drafts[presetId]
                if (!current) return
                set({
                    drafts: {
                        ...get().drafts,
                        [presetId]: { ...current, ...patch }
                    }
                })
            },
            resetDraft: (preset, datasetId = '') =>
                set({
                    drafts: {
                        ...get().drafts,
                        [preset.id]: createDraftFromPreset(preset, datasetId)
                    }
                })
        }),
        {
            name: 'dpg:training',
            version: 1,
            partialize: (state) => ({ drafts: state.drafts })
        }
    )
)

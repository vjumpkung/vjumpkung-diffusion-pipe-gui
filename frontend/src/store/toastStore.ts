import { create } from 'zustand'

export type ToastTone = 'success' | 'error' | 'info' | 'note'

export interface ToastItem {
    id: string
    title: string
    message?: string | null
    tone: ToastTone
}

interface ToastState {
    toasts: ToastItem[]
    push: (toast: Omit<ToastItem, 'id'>) => void
    dismiss: (id: string) => void
}

let sequence = 0

export const useToastStore = create<ToastState>((set, get) => ({
    toasts: [],
    push: (toast) => {
        sequence += 1
        const id = `toast-${Date.now()}-${sequence}`
        set({ toasts: [...get().toasts.slice(-3), { ...toast, id }] })
        globalThis.setTimeout(() => {
            set({ toasts: get().toasts.filter((item) => item.id !== id) })
        }, 5_200)
    },
    dismiss: (id) => set({ toasts: get().toasts.filter((item) => item.id !== id) })
}))

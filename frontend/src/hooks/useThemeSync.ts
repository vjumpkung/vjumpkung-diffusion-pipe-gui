import { useUiStore } from '@/store/uiStore'
import { useEffect } from 'react'

export function useThemeSync(): void {
    const theme = useUiStore((state) => state.theme)
    useEffect(() => {
        const root = document.documentElement
        root.classList.add('theme-switching')
        root.classList.toggle('dark', theme === 'dark')
        document
            .querySelector('meta[name="theme-color"]')
            ?.setAttribute('content', theme === 'dark' ? '#2a313a' : '#e0e5ec')
        let secondFrame = 0
        const firstFrame = requestAnimationFrame(() => {
            secondFrame = requestAnimationFrame(() => root.classList.remove('theme-switching'))
        })
        return () => {
            cancelAnimationFrame(firstFrame)
            cancelAnimationFrame(secondFrame)
            root.classList.remove('theme-switching')
        }
    }, [theme])
}

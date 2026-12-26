import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath, URL } from 'node:url'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
    const env = loadEnv(mode, '.', '')
    return {
        plugins: [react(), tailwindcss()],
        resolve: {
            alias: {
                '@': fileURLToPath(new URL('./src', import.meta.url))
            }
        },
        server: {
            port: 5173,
            proxy: {
                // Same-origin during development, so the backend's cookie and Fetch-Metadata
                // checks behave exactly as they do in production.
                '/api': {
                    target: env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000',
                    changeOrigin: true
                }
            }
        },
        build: {
            // FastAPI serves the production build from backend/web.
            outDir: '../backend/web',
            emptyOutDir: true
        }
    }
})

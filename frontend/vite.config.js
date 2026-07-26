import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The React dev server (5173) proxies /api/* to the Django backend (8000),
// so the browser makes same-origin requests — no CORS setup needed.
export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',    // bind IPv4 explicitement (sinon Vite n'écoute qu'en IPv6)
    port: 5174,           // 5173 peut être pris par un autre projet
    strictPort: true,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})

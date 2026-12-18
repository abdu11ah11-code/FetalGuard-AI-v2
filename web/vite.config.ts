import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// base './' so the same build works on GitHub Pages (/FetalGuard-AI-v2/), Netlify, or a local folder.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
})

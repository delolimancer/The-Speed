/// <reference types="vitest" />
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import { crx } from '@crxjs/vite-plugin'
import manifest from './manifest.json' with { type: 'json' }

import { existsSync } from 'fs'
import { resolve } from 'path'

/** '1' when the file is there; see src/shared/bundle.ts. Tests count every file as there. */
const carries = (file: string) => JSON.stringify(process.env.VITEST || existsSync(resolve(__dirname, file)) ? '1' : '0')

export default defineConfig(({ mode }) => {
  const isProd = mode === 'production'
  return {
    // Outside node_modules, which may share its files with another project on the disk.
    cacheDir: '.cache',
    define: {
      'import.meta.env.DEV': JSON.stringify(!isProd),
      'import.meta.env.VITE_HAS_ONEOCR_MODEL': carries('public/oneocr/model/manifest.json'),
      'import.meta.env.VITE_HAS_COMIC_FONTS': carries('public/fonts/CCWildWords-Regular.otf')
    },
    server: {
      port: 5173,
      strictPort: true
    },
    plugins: [
      react(),
      crx({ manifest }),
    ],
    // WORKAROUND: @crxjs/vite-plugin 2.7.1 only discovers extra extension
    // entries from build.rollupOptions during serve. Explicit entries prevent Vite 8
    // from discovering dependencies after Chrome starts the MV3 worker, which can
    // return 504 Outdated Optimize Dep and abort service-worker registration.
    optimizeDeps: {
      entries: [
        'popup.html',
        'src/offscreen/offscreen.html',
        'src/content/index.tsx',
        'src/content/untaint.ts',
        'src/background/index.ts',
      ],
      exclude: [
        '@napi-rs/canvas',
        '@napi-rs/canvas-darwin-arm64',
        'canvas',
        'ppu-paddle-ocr',
        'onnxruntime-node'
      ]
    },
    build: {
      minify: isProd,
      modulePreload: false,
      // WORKAROUND: Keep deprecated rollupOptions until CRXJS reads Vite 8's
      // rolldownOptions in its raw config hook. Vite 8 aliases this internally.
      // Native Node dependencies must stay external so Rolldown never parses .node
      // binaries or bundles ppu-paddle-ocr's desktop/OpenCV fallback.
      rollupOptions: {
        external: [
          'ppu-paddle-ocr',
          'ppu-paddle-ocr/node',
          '@napi-rs/canvas',
          '@napi-rs/canvas-darwin-arm64',
          'canvas',
          'onnxruntime-node'
        ],
        input: {
          offscreen: resolve(__dirname, 'src/offscreen/offscreen.html'),
          popup: resolve(__dirname, 'popup.html'),
        },
      },
    },
    test: {
      environment: 'jsdom',
      testTimeout: 15000,
      exclude: [
        '**/node_modules/**', 
        '**/dist/**', 
        '**/docs/reference/**',
        '**/scratches/**'
      ],
      setupFiles: ['./test.setup.ts']
    }
  }
})

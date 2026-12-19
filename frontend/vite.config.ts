import { defineConfig, loadEnv } from 'vite';
import vue from '@vitejs/plugin-vue';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '');
  const apiTarget = env.VITE_API_TARGET || 'http://127.0.0.1:8000';

  return {
    plugins: [vue()],
    server: {
      port: 5173,
      proxy: {
        '/auth': { target: apiTarget, changeOrigin: true },
        '/chat': { target: apiTarget, changeOrigin: true },
        '/sessions': { target: apiTarget, changeOrigin: true },
        '/feedback': { target: apiTarget, changeOrigin: true },
        '/kbs': { target: apiTarget, changeOrigin: true },
        '/documents': { target: apiTarget, changeOrigin: true },
        '/metrics': { target: apiTarget, changeOrigin: true },
        '/cache': { target: apiTarget, changeOrigin: true },
        '/mcp': { target: apiTarget, changeOrigin: true },
      },
    },
    build: {
      outDir: 'dist',
      emptyOutDir: true,
      sourcemap: false,
      rollupOptions: {
        output: {
          manualChunks: {
            vue: ['vue'],
            markdown: ['marked', 'dompurify', 'highlight.js', 'katex'],
            charts: ['chart.js'],
            mermaid: ['mermaid'],
          },
        },
      },
    },
  };
});

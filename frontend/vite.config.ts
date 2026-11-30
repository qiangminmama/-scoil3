import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// dev 时前端与后端分离开发;生产构建后由后端 FastAPI 直接托管 dist
export default defineConfig({
  plugins: [react()],
  publicDir: false,
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8010",
        changeOrigin: true,
      },
      "/kits": {
        target: "http://127.0.0.1:8010",
        changeOrigin: true,
      },
    },
  },
  build: {
    sourcemap: false,
    chunkSizeWarningLimit: 3000,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three", "@react-three/fiber", "@react-three/drei"],
          splats: ["@sparkjsdev/spark"],
        },
      },
    },
  },
});

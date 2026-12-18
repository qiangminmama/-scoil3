import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// dev 时前端与后端分离开发;生产构建后由后端 FastAPI 直接托管 dist
export default defineConfig({
  plugins: [react()],
  // `public/` holds robots.txt, sitemap.xml, the hero GLB/poster, and demo
  // photo-world assets. Vite must copy it into dist; the frontend container
  // only serves the built directory.
  publicDir: "public",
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
        // Keep React out of the three.js chunk. The previous object form
        // grouped @react-three/fiber with three, which pulled React into that
        // chunk and made every page preload the 1.1 MB renderer.
        manualChunks(id) {
          const path = id.replace(/\\/g, "/");
          // Vite's tiny preload helper is shared by every dynamic import. If
          // Rollup parks it in the three chunk, the entry imports that chunk
          // and the browser downloads the whole renderer on first paint.
          if (path.includes("vite/preload-helper")) return "vite";
          if (!path.includes("node_modules")) return;
          if (
            path.includes("/node_modules/react/") ||
            path.includes("/node_modules/react-dom/") ||
            path.includes("/node_modules/scheduler/") ||
            path.includes("/node_modules/react-router")
          ) {
            return "react";
          }
          if (
            path.includes("/node_modules/three/") ||
            path.includes("/node_modules/@react-three/")
          ) {
            return "three";
          }
          if (path.includes("/node_modules/@sparkjsdev/")) {
            return "splats";
          }
        },
      },
    },
  },
});

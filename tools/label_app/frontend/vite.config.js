import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const BACKEND = "http://127.0.0.1:5556";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 8080,
    strictPort: false,
    proxy: {
      "/api": {
        target: BACKEND,
        changeOrigin: true,
        // backend가 /api prefix를 직접 수용 → rewrite 없이 그대로 통과.
        // 통합 모드 (npm run build → backend serves)와 동일 경로 유지.
      },
    },
  },
});

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/ocr": "http://127.0.0.1:8000",
      "/feedback": "http://127.0.0.1:8000",
      "/models": "http://127.0.0.1:8000",
      "/metrics": "http://127.0.0.1:8000",
      "/api-usage": "http://127.0.0.1:8000",
      "/training": "http://127.0.0.1:8000",
      "/datasets": "http://127.0.0.1:8000",
      "/config": "http://127.0.0.1:8000",
      "/images": "http://127.0.0.1:8000"
    }
  }
});

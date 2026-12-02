import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// Dev modunda /api istekleri Python API'ye (port 8000) yönlendirilir.
// Böylece `npm run dev` ile açılan sitede (localhost:5173) CORS sorunu olmaz.
// rewrite: /api öneki atılır — FastAPI'de yol /chat, /api/chat değil.
export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});

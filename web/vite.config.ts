import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../python/joltsim/viewer/static",
    emptyOutDir: true,
    sourcemap: false,
  },
});

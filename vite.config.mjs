import { defineConfig } from "vite";
import kaggle from "./api/kaggle.mjs";

export default defineConfig({
  plugins: [
    {
      name: "local-kaggle-api",
      configureServer(server) {
        server.middlewares.use("/api/kaggle", kaggle);
      },
      configurePreviewServer(server) {
        server.middlewares.use("/api/kaggle", kaggle);
      },
    },
  ],
});

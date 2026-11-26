import { defineConfig } from "vite";
import basicSsl from "@vitejs/plugin-basic-ssl";

export default defineConfig({
  plugins: [basicSsl()],
  build: {
    rollupOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: "three-core",
              test: "/node_modules/three/build/three.core.js",
            },
            {
              name: "three-module",
              test: "/node_modules/three/build/three.module.js",
            },
            {
              name: "three-examples",
              test: "/node_modules/three/examples",
            },
          ],
        },
      },
    },
  },
});

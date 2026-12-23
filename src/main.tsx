import "@fontsource-variable/overpass/wght.css";
import "./ui/styles.css";
import { createRoot } from "react-dom/client";
import { App } from "./ui/App";

createRoot(document.getElementById("root")!).render(<App />);

// Offline use and, on plain static hosts, the isolation headers that allow multi-threaded WebAssembly.
if (import.meta.env.PROD && !import.meta.env.VITE_JSON_MODELS && "serviceWorker" in navigator) addEventListener("load", async () => {
  try {
    await navigator.serviceWorker.register("./sw.js"); const w = (await navigator.serviceWorker.ready).active;
    w?.postMessage({ keep: [location.origin + location.pathname, ...performance.getEntriesByType("resource").map((r) => r.name)] });
  } catch { /* e.g. inside a sandboxed frame */ }
});

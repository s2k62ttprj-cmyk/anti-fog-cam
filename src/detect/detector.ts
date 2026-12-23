import type { Backend, FromWorker } from "./protocol";
import type { Detection } from "./yolox";

export interface DetectorInfo { state: "idle" | "loading" | "ready" | "failed"; progress: number; backend?: Backend; model?: string; threads?: number; message?: string }

const CRASH_KEY = "cv.webgpu.pending";
const store = {
  get: (k: string) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k: string, v: string | null) => { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* private mode */ } },
};

/** Owns the inference worker. Loads each model once; tries WebGPU first and drops to WebAssembly if it fails. */
export class Detector {
  info: DetectorInfo = { state: "idle", progress: 0 };
  private worker: Worker | null = null;
  private busy = false; private id = 0; private good = 0; private errors = 0; private watchdog = 0;
  private waiting: ((r: { dets: Detection[]; ms: number } | null) => void) | null = null;
  constructor(private changed: (i: DetectorInfo) => void, private forced: Backend | null = null) {}

  get ready() { return this.info.state === "ready"; }
  get idle() { return this.ready && !this.busy; }
  private set(i: Partial<DetectorInfo>) { this.info = { ...this.info, ...i }; this.changed(this.info); }

  start() {
    if (this.info.state === "loading" || this.info.state === "ready") return;
    // A flag still set from last time means the page died while WebGPU was starting, so skip it once.
    const crashed = store.get(CRASH_KEY) === "1"; store.set(CRASH_KEY, null);
    this.spawn(this.forced ?? ("gpu" in navigator && !crashed ? "webgpu" : "wasm"));
  }

  private spawn(backend: Backend) {
    this.worker?.terminate(); this.busy = false; this.good = this.errors = 0; this.waiting?.(null); this.waiting = null;
    this.set({ state: "loading", progress: 0, backend, message: undefined });
    if (backend === "webgpu") store.set(CRASH_KEY, "1");
    const w = (this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }));
    const threads = globalThis.crossOriginIsolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1)) : 1;
    const fail = (message: string) => {
      if (w !== this.worker) return;
      clearTimeout(this.watchdog); store.set(CRASH_KEY, null);
      if (backend === "webgpu" && this.forced !== "webgpu") { console.warn("WebGPU unavailable, using WebAssembly:", message); this.spawn("wasm"); }
      else { w.terminate(); this.worker = null; this.busy = false; this.waiting?.(null); this.waiting = null; this.set({ state: "failed", message }); }
    };
    w.onerror = (e) => fail(e.message || "The detection worker could not start");
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data; if (w !== this.worker) return;
      if (m.type === "progress") this.set({ progress: m.loaded / m.total });
      else if (m.type === "ready") this.set({ state: "ready", progress: 1, model: m.model, threads: m.threads });
      else if (m.type === "failed") fail(m.message);
      else {
        clearTimeout(this.watchdog); this.busy = false; const f = this.waiting; this.waiting = null;
        if (m.type === "error") { f?.(null); if (++this.errors >= 3) fail(m.message); return; }
        this.errors = 0; if (++this.good === 10) store.set(CRASH_KEY, null);
        f?.({ dets: m.dets, ms: m.ms });
      }
    };
    w.postMessage({ type: "init", backend, base: document.baseURI, threads, insist: this.forced === backend });
    // Leaving the page normally is not a crash.
    addEventListener("pagehide", () => store.set(CRASH_KEY, null), { once: true });
    this.onStuck = () => fail("Inference stopped responding");
  }
  private onStuck = () => {};

  /** One frame at a time; callers check `idle` and simply skip frames while busy. */
  detect(px: Uint8Array, w: number, h: number, cw: number, ch: number, minScore: number) {
    if (!this.idle) return Promise.resolve(null);
    this.busy = true;
    return new Promise<{ dets: Detection[]; ms: number } | null>((r) => {
      this.waiting = r; this.watchdog = window.setTimeout(() => this.onStuck(), 15000);
      this.worker!.postMessage({ type: "run", id: ++this.id, px, w, h, cw, ch, minScore }, [px.buffer]);
    });
  }
}

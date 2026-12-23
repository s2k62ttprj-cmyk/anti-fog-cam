/// <reference lib="webworker" />
import type * as Ort from "onnxruntime-web";
import type { FromWorker, ToWorker } from "./protocol";
import { decode, toTensor } from "./yolox";
// Each backend gets its own runtime build. The combined ort.min.js must not be used for the CPU path:
// its WebAssembly makes WebKit allocate gigabytes (microsoft/onnxruntime#33516, #26827).
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import wasmMjs from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import gpuUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import gpuMjs from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";

const post = (m: FromWorker) => self.postMessage(m);
let ort: typeof Ort, session: Ort.InferenceSession | null = null;
let input = new Float32Array(0);

async function download(url: string, report: (n: number) => void): Promise<ArrayBuffer> {
  const r = await fetch(url); if (!r.ok || !r.body) throw new Error(`${url.split("/").pop()}: HTTP ${r.status}`);
  const parts: Uint8Array[] = []; let n = 0; const rd = r.body.getReader();
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; report(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out.buffer;
}

// Some hosts serve only common web file types. `npm run build:json` ships the models as base64 text for those.
const JSON_MODELS = import.meta.env.VITE_JSON_MODELS === "1";
function fromJson(b: ArrayBuffer): ArrayBuffer {
  const parts = (JSON.parse(new TextDecoder().decode(b)) as string[]).map(atob), out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0)); let o = 0;
  for (const p of parts) for (let i = 0; i < p.length; i++) out[o++] = p.charCodeAt(i);
  return out.buffer;
}

async function init(m: Extract<ToWorker, { type: "init" }>) {
  const gpu = m.backend === "webgpu", model = gpu ? "yolox_tiny" : "yolox_nano";
  if (gpu) {
    if (!("gpu" in navigator)) throw new Error("WebGPU is not available");
    const a = await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter();
    if (!a) throw new Error("No WebGPU adapter");
  }
  const k = JSON_MODELS ? 4 / 3 : 1; let loaded = 0; const total = gpu ? 28_747_738 + 20_211_000 * k : 14_848_852 + 3_648_000 * k;
  const add = (n: number) => post({ type: "progress", loaded: (loaded += n), total: Math.max(total, loaded) });
  const [bin, net] = await Promise.all([download(new URL(gpu ? gpuUrl : wasmUrl, self.location.href).href, add), download(new URL(`models/${model}.${JSON_MODELS ? "json" : "onnx"}`, m.base).href, add)]);
  ort = (gpu ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm")) as typeof Ort;
  ort.env.wasm.wasmBinary = bin; ort.env.wasm.numThreads = m.threads; ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { mjs: new URL(gpu ? gpuMjs : wasmMjs, self.location.href).href };
  ort.env.logLevel = "error";
  session = await ort.InferenceSession.create(JSON_MODELS ? fromJson(net) : net, { executionProviders: [m.backend], graphOptimizationLevel: "all" });
  // First run compiles shaders; do it now so it is not mistaken for the running speed.
  await infer(new Uint8Array(416 * 256 * 4).fill(114), 416, 256);
  if (gpu && !m.insist) {
    // Emulated or badly supported GPUs do work, only slower than the processor would be.
    const t = performance.now(); await infer(new Uint8Array(416 * 256 * 4).fill(114), 416, 256); const ms = performance.now() - t;
    if (ms > 350) throw new Error(`WebGPU took ${Math.round(ms)} ms for a small frame`);
  }
  post({ type: "ready", backend: m.backend, model: gpu ? "YOLOX-Tiny" : "YOLOX-Nano", threads: m.threads });
}

async function infer(px: Uint8Array, w: number, h: number): Promise<Float32Array> {
  const n = w * h * 3; if (input.length !== n) input = new Float32Array(n);
  const t = new ort.Tensor("float32", toTensor(px, w, h, input), [1, 3, h, w]);
  const r = await session!.run({ [session!.inputNames[0]]: t }), o = r[session!.outputNames[0]];
  const d = (await o.getData()) as Float32Array; o.dispose(); t.dispose(); return d;
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  if (m.type === "init") { try { await init(m); } catch (x) { post({ type: "failed", message: String((x as Error)?.message ?? x) }); } return; }
  try {
    const t = performance.now(), o = await infer(m.px, m.w, m.h);
    const dets = decode(o, m.w, m.h, m.cw, m.ch, m.minScore);
    post({ type: "result", id: m.id, dets, ms: performance.now() - t });
  } catch (x) { post({ type: "error", id: m.id, message: String((x as Error)?.message ?? x) }); }
};

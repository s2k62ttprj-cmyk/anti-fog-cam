import type { Detection } from "./yolox";
export type Backend = "webgpu" | "wasm";
export type ToWorker =
  | { type: "init"; backend: Backend; base: string; threads: number; /** accept the backend even if it is slow */ insist: boolean }
  | { type: "run"; id: number; px: Uint8Array; w: number; h: number; cw: number; ch: number; minScore: number };
export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; backend: Backend; model: string; threads: number }
  | { type: "failed"; message: string }
  | { type: "result"; id: number; dets: Detection[]; ms: number }
  | { type: "error"; id: number; message: string };

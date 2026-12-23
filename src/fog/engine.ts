import { CpuEngine } from "./cpu";
import { FogEngine, UnsupportedGpu, type DetectorInput, type Source } from "./gpu";
import type { EnhanceParams, FogStats } from "./params";

export interface Engine {
  stats: FogStats | null;
  readonly size: { w: number; h: number };
  upload(s: Source, w: number, h: number, maxSide: number): void;
  process(p: EnhanceParams): boolean;
  present(enhanced: boolean, split?: number): void;
  detectorFrame(i: DetectorInput, p: EnhanceParams, long: number, done: (px: Uint8Array, w: number, h: number, cw: number, ch: number, ms: number) => void): void;
  poll(): void;
  timeGpu(done: (ms: number) => void): void;
  reset(): void; restore(): void; dispose(): void;
}

/** WebGL2 where the device supports it, otherwise the plain-canvas version of the same algorithm. */
export function createEngine(canvas: HTMLCanvasElement, forceCpu = false): { engine: Engine; kind: "gpu" | "cpu" } {
  if (!forceCpu) try { return { engine: new FogEngine(canvas), kind: "gpu" }; } catch (e) { if (!(e instanceof UnsupportedGpu)) throw e; console.warn(e.message); }
  return { engine: new CpuEngine(canvas), kind: "cpu" };
}

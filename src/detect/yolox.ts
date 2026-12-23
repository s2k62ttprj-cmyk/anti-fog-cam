import { ROAD } from "./labels";

/** Box in 0..1 image coordinates. */
export interface Detection { x: number; y: number; w: number; h: number; score: number; cls: number }

/** RGBA bytes to the planar BGR 0..255 floats YOLOX was trained on. */
export function toTensor(rgba: Uint8Array, w: number, h: number, out: Float32Array): Float32Array {
  const n = w * h;
  for (let i = 0, j = 0; i < n; i++, j += 4) { out[i] = rgba[j + 2]; out[i + n] = rgba[j + 1]; out[i + 2 * n] = rgba[j]; }
  return out;
}

export function iou(a: Detection, b: Detection): number {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  const i = w * h; return i / (a.w * a.h + b.w * b.h - i);
}

const FOUR_WHEELS = new Set([2, 5, 7]);
/** Car, bus and truck compete for the same object; everything else only with its own class. */
const rivals = (a: number, b: number) => a === b || (FOUR_WHEELS.has(a) && FOUR_WHEELS.has(b));

/** Keeps the best of each overlapping group so one object gets one box. */
export function nms(d: Detection[], thr = 0.45, max = 60): Detection[] {
  d.sort((a, b) => b.score - a.score);
  const keep: Detection[] = [];
  for (const x of d) {
    if (keep.length >= max) break;
    if (!keep.some((k) => rivals(k.cls, x.cls) && iou(k, x) > (k.cls === x.cls ? thr : 0.7))) keep.push(x);
  }
  return keep;
}

/**
 * Decode raw YOLOX output [n, 85] for a W x H input whose picture fills the top-left cw x ch pixels.
 */
export function decode(o: Float32Array, W: number, H: number, cw: number, ch: number, minScore: number): Detection[] {
  const found: Detection[] = []; let i = 0;
  for (const s of [8, 16, 32]) for (let gy = 0; gy < H / s; gy++) for (let gx = 0; gx < W / s; gx++, i += 85) {
    const obj = o[i + 4]; if (obj < minScore) continue;
    let best = 0, cls = -1;
    for (let c = 0; c < 80; c++) if (o[i + 5 + c] > best) { best = o[i + 5 + c]; cls = c; }
    const score = obj * best; if (score < minScore || !(cls in ROAD)) continue;
    const w = Math.exp(o[i + 2]) * s, h = Math.exp(o[i + 3]) * s, x = (o[i] + gx) * s - w / 2, y = (o[i + 1] + gy) * s - h / 2;
    const x0 = Math.max(0, x / cw), y0 = Math.max(0, y / ch), x1 = Math.min(1, (x + w) / cw), y1 = Math.min(1, (y + h) / ch);
    if (x1 > x0 && y1 > y0) found.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0, score, cls });
  }
  return nms(found);
}

import { airlight, BINS, claheLuts, stats, TILES_X, TILES_Y } from "./analysis";
import type { DetectorInput, Source } from "./gpu";
import { T_MIN, type EnhanceParams, type FogStats } from "./params";

const L = (d: ArrayLike<number>, i: number) => (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;

/** Running-sum box filter, clamped at the borders. */
export function box(a: Float32Array, w: number, h: number, r: number): Float32Array {
  const t = new Float32Array(a.length), o = new Float32Array(a.length), n = 2 * r + 1;
  for (let y = 0; y < h; y++) { let s = 0; const q = y * w; for (let k = -r; k <= r; k++) s += a[q + Math.min(w - 1, Math.max(0, k))];
    for (let x = 0; x < w; x++) { t[q + x] = s / n; s += a[q + Math.min(w - 1, x + r + 1)] - a[q + Math.max(0, x - r)]; } }
  for (let x = 0; x < w; x++) { let s = 0; for (let k = -r; k <= r; k++) s += t[Math.min(h - 1, Math.max(0, k)) * w + x];
    for (let y = 0; y < h; y++) { o[y * w + x] = s / n; s += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x]; } }
  return o;
}

/** Dark channel prior refined by a guided filter: the share of scene light reaching the camera, per pixel. */
export function transmission(d: Uint8ClampedArray, w: number, h: number, A: readonly number[], patch: number, radius: number): Float32Array {
  const n = w * h, m = new Float32Array(n), v = new Float32Array(n);
  for (let i = 0; i < n; i++) m[i] = Math.min(1, d[i * 4] / A[0] / 255, d[i * 4 + 1] / A[1] / 255, d[i * 4 + 2] / A[2] / 255);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let q = 1; for (let k = Math.max(0, x - patch); k <= Math.min(w - 1, x + patch); k++) q = Math.min(q, m[y * w + k]); v[y * w + x] = q; }
  const p = new Float32Array(n), I = new Float32Array(n), Ip = new Float32Array(n), II = new Float32Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let q = 1; for (let k = Math.max(0, y - patch); k <= Math.min(h - 1, y + patch); k++) q = Math.min(q, v[k * w + x]);
    const i = y * w + x; p[i] = 1 - q; I[i] = L(d, i * 4); Ip[i] = I[i] * p[i]; II[i] = I[i] * I[i]; }
  const mp = box(p, w, h, radius), mI = box(I, w, h, radius), mIp = box(Ip, w, h, radius), mII = box(II, w, h, radius), a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { a[i] = (mIp[i] - mI[i] * mp[i]) / (Math.max(0, mII[i] - mI[i] * mI[i]) + 1.5e-3); b[i] = mp[i] - a[i] * mI[i]; }
  const ma = box(a, w, h, radius), mb = box(b, w, h, radius), t = new Float32Array(n);
  for (let i = 0; i < n; i++) t[i] = Math.min(1, Math.max(0, ma[i] * I[i] + mb[i]));
  return t;
}

/** Fallback for devices without WebGL2 float targets. Same steps at 320 px, without denoise and sharpening. */
export class CpuEngine {
  stats: FogStats | null = null;
  private ctx: CanvasRenderingContext2D;
  private c = document.createElement("canvas"); private x: CanvasRenderingContext2D;
  private det = document.createElement("canvas"); private dx: CanvasRenderingContext2D;
  private A: [number, number, number] = [0.85, 0.85, 0.85]; private n = 0; private lut: Float32Array | null = null;
  private src: Source | null = null; private srcW = 0; private srcH = 0; private w = 0; private h = 0;
  private out: ImageData | null = null; private queue: (() => void)[] = [];

  constructor(readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d", { alpha: false })!; this.x = this.c.getContext("2d", { willReadFrequently: true })!; this.dx = this.det.getContext("2d", { willReadFrequently: true })!;
  }
  get size() { return { w: this.w, h: this.h }; }
  upload(s: Source, w: number, h: number) {
    const k = Math.min(1, 320 / Math.max(w, h)); this.src = s; this.srcW = w; this.srcH = h; this.w = Math.round(w * k); this.h = Math.round(h * k);
    if (this.c.width !== this.w || this.c.height !== this.h) { this.c.width = this.w; this.c.height = this.h; }
    this.x.drawImage(s, 0, 0, this.w, this.h);
  }
  process(p: EnhanceParams): boolean {
    const { w, h } = this, im = this.x.getImageData(0, 0, w, h), d = im.data, n = w * h;
    const a = airlight(d, w, h), k = this.n++ ? 0.2 : 1; this.A = this.A.map((v, i) => v + k * (a[i] - v)) as typeof this.A;
    const t = transmission(d, w, h, this.A, 6, 14), A = this.A.map((v) => v * 255), plain = new ImageData(w, h), q = plain.data;
    for (let i = 0; i < n; i++) {
      const te = Math.max(T_MIN, 1 - p.dehaze * (1 - t[i])), j = i * 4;
      for (let c = 0; c < 3; c++) q[j + c] = (d[j + c] - A[c]) / te + A[c];
      const l = L(q, j) * 255, s = Math.min(1, Math.max(0, (te - T_MIN) / (0.75 - T_MIN))), g = 0.35 + 0.65 * s * s * (3 - 2 * s);
      for (let c = 0; c < 3; c++) q[j + c] = l + (q[j + c] - l) * g;
      q[j + 3] = t[i] * 255;
    }
    if (this.n % 5 === 1) this.stats = stats(new Uint8Array(d.buffer), new Uint8Array(q.buffer), w, h);
    const next = claheLuts(q, w, h); this.lut = this.lut ? this.lut.map((v, i) => v + 0.2 * (next[i] - v)) : next;
    for (let i = 3; i < q.length; i += 4) q[i] = 255;
    if (p.dehaze <= 0.001) { this.out = null; return false; }
    const o = new ImageData(w, h), z = o.data, lut = this.lut;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const j = (y * w + x) * 4, l = L(q, j), b = Math.min(BINS - 1, l * BINS | 0);
      const gx = Math.min(TILES_X - 1, Math.max(0, (x + 0.5) * TILES_X / w - 0.5)), gy = Math.min(TILES_Y - 1, Math.max(0, (y + 0.5) * TILES_Y / h - 0.5));
      const x0 = gx | 0, y0 = gy | 0, x1 = Math.min(TILES_X - 1, x0 + 1), y1 = Math.min(TILES_Y - 1, y0 + 1), fx = gx - x0, fy = gy - y0, v = (X: number, Y: number) => lut[(Y * TILES_X + X) * BINS + b];
      const e = (v(x0, y0) * (1 - fx) + v(x1, y0) * fx) * (1 - fy) + (v(x0, y1) * (1 - fx) + v(x1, y1) * fx) * fy;
      const g = 1 + p.clahe * (Math.min(2.2, Math.max(0.6, e / Math.max(l, 0.02))) - 1), r = [0, 1, 2].map((c) => Math.pow(q[j + c] / 255 * g, p.gamma) * 255), m = 0.299 * r[0] + 0.587 * r[1] + 0.114 * r[2];
      for (let c = 0; c < 3; c++) z[j + c] = m + (r[c] - m) * p.saturation; z[j + 3] = 255;
    }
    this.out = o; return true;
  }
  present(enhanced: boolean, split = 0) {
    const { w, h } = this; if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    if (enhanced && this.out) this.ctx.putImageData(this.out, 0, 0);
    if (!enhanced || !this.out) this.ctx.drawImage(this.c, 0, 0);
    else if (split > 0) this.ctx.drawImage(this.c, 0, 0, w * split, h, 0, 0, w * split, h);
  }
  /** Always the original: the enhanced picture is only 320 px here, which would cost the detector more than haze does. */
  detectorFrame(_i: DetectorInput, _p: EnhanceParams, long: number, done: (px: Uint8Array, w: number, h: number, cw: number, ch: number, ms: number) => void) {
    const t0 = performance.now(), r = long / Math.max(this.srcW, this.srcH), cw = this.srcW * r, ch = this.srcH * r, W = Math.ceil(cw / 32 - 1e-6) * 32, H = Math.ceil(ch / 32 - 1e-6) * 32;
    this.det.width = W; this.det.height = H; this.dx.fillStyle = "rgb(114,114,114)"; this.dx.fillRect(0, 0, W, H); this.dx.drawImage(this.src!, 0, 0, cw, ch);
    const px = new Uint8Array(this.dx.getImageData(0, 0, W, H).data.buffer); this.queue.push(() => done(px, W, H, cw, ch, performance.now() - t0));
  }
  poll() { const q = this.queue; this.queue = []; q.forEach((f) => f()); }
  timeGpu(done: (ms: number) => void) { done(0); }
  reset() { this.n = 0; this.lut = null; this.stats = null; }
  restore() { this.reset(); }
  dispose() {}
}

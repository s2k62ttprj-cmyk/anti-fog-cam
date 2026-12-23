import type { FogStats } from "./params";

export const TILES_X = 8;
export const TILES_Y = 6;
export const BINS = 64;

const luma = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;

/** Raw measurements from one thumbnail; kept separate so the fog score can be calibrated offline. */
export interface Features {
  dark: number;
  contrast: number;
  saturation: number;
  brightness: number;
  /** 5th and 95th luma percentiles. */
  p5: number;
  p95: number;
}

export function features(px: Uint8Array | Uint8ClampedArray, w: number, h: number): Features {
  const n = w * h;
  const hist = new Uint32Array(256);
  let sum = 0, sat = 0, dark = 0;
  const L = new Float32Array(n), D = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
    const l = luma(r, g, b), mn = Math.min(r, g, b), mx = Math.max(r, g, b);
    L[i] = l; D[i] = mn; hist[l | 0]++; sum += l;
    sat += mx ? (mx - mn) / mx : 0;
  }
  // Dark channel with a small patch: the mean of local minima stays near zero in clear air.
  const R = Math.max(1, Math.round(Math.max(w, h) / 50));
  let cells = 0;
  for (let y = R; y < h - R; y += R) for (let x = R; x < w - R; x += R) {
    let m = 255;
    for (let v = -R; v <= R; v++) for (let u = -R; u <= R; u++) m = Math.min(m, D[(y + v) * w + x + u]);
    dark += m; cells++;
  }
  // Local contrast over tiles.
  let contrast = 0;
  for (let ty = 0; ty < TILES_Y; ty++) for (let tx = 0; tx < TILES_X; tx++) {
    const x0 = (tx * w / TILES_X) | 0, x1 = ((tx + 1) * w / TILES_X) | 0, y0 = (ty * h / TILES_Y) | 0, y1 = ((ty + 1) * h / TILES_Y) | 0;
    let s = 0, q = 0, c = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const l = L[y * w + x]; s += l; q += l * l; c++; }
    const m = s / c; contrast += Math.sqrt(Math.max(0, q / c - m * m)) / (m + 8);
  }
  const pct = (f: number) => { let a = 0; for (let i = 0; i < 256; i++) if ((a += hist[i]) >= f * n) return i / 255; return 1; };
  return {
    dark: cells ? dark / cells / 255 : 0, contrast: contrast / (TILES_X * TILES_Y), saturation: sat / n,
    brightness: sum / n / 255, p5: pct(0.05), p95: pct(0.95),
  };
}

/** Logistic weights fitted by eval/calibrate_fog.py; see docs/TESTING.md for the held-out result. */
export const FOG_WEIGHTS = { bias: -0.47, dark: 2.23, contrast: -3.44, saturation: -1.4, p5: 3.63 };

export function fogScore(f: Features): number {
  const w = FOG_WEIGHTS;
  const z = w.bias + w.dark * f.dark + w.contrast * f.contrast + w.saturation * f.saturation + w.p5 * f.p5;
  return 1 / (1 + Math.exp(-z));
}

/** 0 for daylight, 1 for night. Uses the median-ish brightness, not the peaks, so lamps do not count as day. */
export const nightScore = (f: Features) => Math.min(1, Math.max(0, (0.3 - f.brightness) / 0.15));

/**
 * Atmospheric light: mean colour of the pixels with the haziest dark channel.
 * Pixels that are clipped (lamps, sun, white paint) are skipped unless nothing else is left, and the
 * colour is pulled halfway to grey so that a tinted lamp cannot tint the whole frame.
 */
export function airlight(px: Uint8Array | Uint8ClampedArray, w: number, h: number): [number, number, number] {
  const n = w * h, R = 2, mins = new Uint8Array(n), hist = new Uint32Array(256);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = 255;
    for (let v = -R; v <= R; v++) for (let u = -R; u <= R; u++) {
      const i = (Math.min(h - 1, Math.max(0, y + v)) * w + Math.min(w - 1, Math.max(0, x + u))) * 4;
      m = Math.min(m, px[i], px[i + 1], px[i + 2]);
    }
    mins[y * w + x] = m; hist[m]++;
  }
  let thr = 255, acc = 0; const want = Math.max(8, n * 0.01);
  while (thr > 0 && (acc += hist[thr]) < want) thr--;
  const pick = (skipClipped: boolean) => {
    let r = 0, g = 0, b = 0, c = 0;
    for (let i = 0; i < n; i++) {
      if (mins[i] < thr) continue;
      const R0 = px[i * 4], G0 = px[i * 4 + 1], B0 = px[i * 4 + 2];
      if (skipClipped && Math.min(R0, G0, B0) > 250) continue;
      r += R0; g += G0; b += B0; c++;
    }
    return c ? [r / c, g / c, b / c] : null;
  };
  const [r, g, b] = pick(true) ?? pick(false) ?? [220, 220, 220];
  const m = (r + g + b) / 3, f = (v: number) => Math.min(0.98, Math.max(0.35, (v + m) / 2 / 255));
  return [f(r), f(g), f(b)];
}

/** Contrast-limited tile tone curves (CLAHE) from a thumbnail, as TILES_Y rows of TILES_X * BINS bytes. */
export function claheLuts(px: Uint8Array | Uint8ClampedArray, w: number, h: number, clip = 2.2, out = new Float32Array(TILES_X * TILES_Y * BINS)): Float32Array {
  const hist = new Float32Array(BINS);
  for (let ty = 0; ty < TILES_Y; ty++) for (let tx = 0; tx < TILES_X; tx++) {
    // Tiles overlap by half so that few-pixel thumbnails still give smooth histograms.
    const x0 = Math.max(0, Math.floor((tx - 0.25) * w / TILES_X)), x1 = Math.min(w, Math.ceil((tx + 1.25) * w / TILES_X));
    const y0 = Math.max(0, Math.floor((ty - 0.25) * h / TILES_Y)), y1 = Math.min(h, Math.ceil((ty + 1.25) * h / TILES_Y));
    hist.fill(0); let n = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = (y * w + x) * 4; hist[Math.min(BINS - 1, luma(px[i], px[i + 1], px[i + 2]) * BINS / 256 | 0)]++; n++;
    }
    const lim = clip * n / BINS; let over = 0;
    for (let b = 0; b < BINS; b++) if (hist[b] > lim) { over += hist[b] - lim; hist[b] = lim; }
    let c = 0; const add = over / BINS, o = (ty * TILES_X + tx) * BINS;
    for (let b = 0; b < BINS; b++) { const v = hist[b] + add; out[o + b] = (c + v / 2) / n; c += v; }
  }
  return out;
}

export function transmissionStats(px: Uint8Array | Uint8ClampedArray, w: number, h: number, bandsN = 12) {
  const bands: number[] = []; let s = 0, q = 0;
  for (let b = 0; b < bandsN; b++) {
    const y0 = (b * h / bandsN) | 0, y1 = Math.max(y0 + 1, ((b + 1) * h / bandsN) | 0); let a = 0, c = 0;
    for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) { a += px[(y * w + x) * 4 + 3]; c++; }
    const v = a / c / 255;
    bands.push(v); s += v; q += v * v;
  }
  const m = s / bandsN;
  return { bands, variation: Math.sqrt(Math.max(0, q / bandsN - m * m)) };
}

export function stats(raw: Uint8Array, dehazed: Uint8Array | null, w: number, h: number): FogStats {
  const f = features(raw, w, h);
  const t = dehazed ? transmissionStats(dehazed, w, h) : { bands: [], variation: 0 };
  return { fog: fogScore(f), brightness: f.brightness, contrast: f.contrast, airlight: airlight(raw, w, h), night: nightScore(f), ...t };
}

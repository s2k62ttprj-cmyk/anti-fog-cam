import { describe, expect, it } from "vitest";
import { airlight, claheLuts, features, fogScore, BINS } from "../src/fog/analysis";
import { box, transmission } from "../src/fog/cpu";
import { autoStrength, IDENTITY, paramsFor } from "../src/fog/params";
import { decode, iou, nms, toTensor, type Detection } from "../src/detect/yolox";
import { Tracker } from "../src/track/tracker";
import { Governor, Rate } from "../src/perf";
import { placeImage } from "../src/overlay";

const W = 160, H = 90;
/** Textured scene with known depth, fogged with I = J t + A (1 - t). */
function scene(beta: number, A = 0.85) {
  const d = new Uint8ClampedArray(W * H * 4), t = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, tr = Math.exp(-beta * (1 - y / H) * 2); t[i] = tr;
    const j = [(x >> 2) % 2 ? 0.55 : 0.02, (y >> 2) % 2 ? 0.45 : 0.03, 0.02 + 0.3 * (((x + y) >> 3) % 2)];
    for (let c = 0; c < 3; c++) d[i * 4 + c] = 255 * (j[c] * tr + A * (1 - tr)); d[i * 4 + 3] = 255;
  }
  return { d, t };
}
const det = (x: number, y: number, score = 0.8, cls = 2, w = 0.1, h = 0.1): Detection => ({ x, y, w, h, score, cls });

describe("fog analysis", () => {
  it("scores haze above clear air, monotonically", () => {
    const s = [0, 0.5, 1, 2].map((b) => fogScore(features(scene(b).d, W, H)));
    for (let i = 1; i < s.length; i++) expect(s[i]).toBeGreaterThan(s[i - 1]);
  });
  it("recovers known transmission", () => {
    const { d, t } = scene(0.8), e = transmission(d, W, H, [0.85, 0.85, 0.85], 6, 10); let err = 0; e.forEach((v, i) => (err += Math.abs(v - t[i])));
    expect(err / e.length).toBeLessThan(0.08);
  });
  it("ignores clipped lamps when estimating airlight", () => {
    const { d } = scene(1.5, 0.7); for (let y = 40; y < 52; y++) for (let x = 60; x < 72; x++) d.fill(255, (y * W + x) * 4, (y * W + x) * 4 + 3);
    expect(airlight(d, W, H)[0]).toBeLessThan(0.8);
  });
  it("produces monotonic tone curves", () => {
    const l = claheLuts(scene(1).d, W, H); for (let b = 1; b < BINS; b++) expect(l[b]).toBeGreaterThanOrEqual(l[b - 1]);
  });
  it("box filter keeps a constant image", () => { for (const v of box(new Float32Array(200).fill(0.5), 20, 10, 4)) expect(v).toBeCloseTo(0.5, 5); });
  it("leaves clear scenes alone and is off at zero", () => { expect(autoStrength({ fog: 0.3 })).toBe(0); expect(paramsFor(0, { brightness: 0.5, night: 0 })).toBe(IDENTITY); });
});

describe("detector decoding", () => {
  it("orders channels as planar BGR", () => expect([...toTensor(new Uint8Array([1, 2, 3, 255, 4, 5, 6, 255]), 2, 1, new Float32Array(6))]).toEqual([3, 6, 2, 5, 1, 4]));
  it("maps a grid cell to image coordinates and drops off-road classes", () => {
    const Wd = 64, Hd = 32, n = 8 * 4 + 4 * 2 + 2, o = new Float32Array(n * 85), put = (i: number, cls: number) => { o.set([0.5, 0.5, Math.log(2), Math.log(1), 0.9], i * 85); o[i * 85 + 5 + cls] = 1; };
    put(8 + 2, 2); put(8 + 5, 56 /* chair */);
    const r = decode(o, Wd, Hd, 64, 32, 0.3); expect(r).toHaveLength(1);
    expect(r[0].cls).toBe(2); expect(r[0].x).toBeCloseTo((2.5 * 8 - 8) / 64); expect(r[0].y).toBeCloseTo((1.5 * 8 - 4) / 32); expect(r[0].score).toBeCloseTo(0.9);
  });
  it("merges duplicates, including car/truck doubles, but keeps a rider and their bike", () => {
    expect(nms([det(0.1, 0.1), det(0.105, 0.1, 0.6)])).toHaveLength(1); expect(nms([det(0.1, 0.1), det(0.101, 0.1, 0.6, 7)])).toHaveLength(1); expect(nms([det(0.1, 0.1, 0.8, 0), det(0.101, 0.1, 0.6, 1)])).toHaveLength(2);
  });
  it("iou", () => { expect(iou(det(0, 0), det(0, 0))).toBeCloseTo(1); expect(iou(det(0, 0), det(0.5, 0.5))).toBe(0); });
});

describe("tracker", () => {
  it("needs a second sighting unless the first is strong", () => { const t = new Tracker(0.35); t.update([det(0.1, 0.1, 0.5)], 0); expect(t.view(0)).toHaveLength(0); t.update([det(0.1, 0.1, 0.5)], 100); expect(t.view(100)).toHaveLength(1); });
  it("never starts a track from weak detections", () => { const t = new Tracker(0.35); for (let i = 0; i < 9; i++) t.update([det(0.1, 0.1, 0.25)], i * 100); expect(t.view(900)).toHaveLength(0); });
  it("keeps identity through motion and a short occlusion, then lets go", () => {
    const t = new Tracker(0.35); let now = 0; for (let i = 0; i < 10; i++) t.update([det(0.1 + i * 0.02, 0.4)], (now = i * 100)); const id = t.view(now)[0].id;
    t.update([], (now += 100)); t.update([], (now += 100)); expect(t.view(now)[0].id).toBe(id); expect(t.view(now)[0].age).toBe(200);
    t.update([det(0.1 + 12 * 0.02, 0.4)], (now += 100)); expect(t.view(now)[0].id).toBe(id);
    for (let i = 0; i < 9; i++) t.update([], (now += 100)); expect(t.view(now)).toHaveLength(0);
  });
  it("predicts forward between detections", () => { const t = new Tracker(0.35); for (let i = 0; i < 12; i++) t.update([det(0.1 + i * 0.02, 0.4)], i * 100); const a = t.view(1100)[0].x; expect(t.view(1200)[0].x - a).toBeGreaterThan(0.012); expect(t.view(1200)[0].x - a).toBeLessThan(0.028); });
  it("damps jitter", () => { const t = new Tracker(0.35), xs: number[] = []; for (let i = 0; i < 40; i++) { t.update([det(0.4 + (i % 2 ? 0.004 : -0.004), 0.4)], i * 100); if (i > 20) xs.push(t.view(i * 100)[0].x); } expect(Math.max(...xs) - Math.min(...xs)).toBeLessThan(0.008); });
  it("does not flip the label on one odd frame, and marks low confidence", () => { const t = new Tracker(0.35); for (let i = 0; i < 6; i++) t.update([det(0.1, 0.1, 0.8, i === 4 ? 7 : 2)], i * 100); expect(t.view(500)[0].cls).toBe(2); const u = new Tracker(0.35); u.update([det(0.1, 0.1, 0.4)], 0); u.update([det(0.1, 0.1, 0.4)], 100); expect(u.view(100)[0].uncertain).toBe(true); });
});

describe("scheduling and layout", () => {
  it("steps down when slow and does not bounce straight back", () => { const g = new Governor(4, 0, 26, 10); let now = 1; for (; now < 3000; now += 100) g.update(40, now); expect(g.level).toBe(1); for (; now < 40000; now += 100) g.update(5, now); expect(g.level).toBe(1); for (; now < 90000; now += 100) g.update(5, now); expect(g.level).toBe(0); });
  it("reports no rate before it has samples", () => { const r = new Rate(); expect(r.value(0)).toBeNull(); for (let i = 0; i <= 30; i++) r.tick(i * 33.333); expect(r.value(1000)).toBeCloseTo(30, 0); });
  it("never crops more than a fifth of the picture", () => { const r = placeImage(1280, 720, 390, 844); expect(390 / r.w).toBeGreaterThanOrEqual(0.799); const p = placeImage(720, 1280, 390, 844); expect(p.h).toBeCloseTo(844); });
});

import { CameraError, openCamera } from "./camera";
import { Detector, type DetectorInfo } from "./detect/detector";
import type { Backend } from "./detect/protocol";
import { createEngine, type Engine } from "./fog/engine";
import type { DetectorInput } from "./fog/gpu";
import { autoStrength, IDENTITY, paramsFor, type FogStats } from "./fog/params";
import { Overlay, placeImage, type Insets, type Rect } from "./overlay";
import { Avg, Governor, Rate } from "./perf";
import { Tracker } from "./track/tracker";

export interface Settings { enhance: boolean; auto: boolean; strength: number; detect: boolean; input: DetectorInput; compare: boolean; split: number; ladder: boolean }
export type SourceState = "off" | "starting" | "live" | "file" | "interrupted" | "error";
export interface Metrics {
  cameraFps: number | null; displayFps: number | null; detectHz: number | null; gpuMs: number | null; submitMs: number | null; readMs: number | null;
  inferMs: number | null; trackMs: number | null; overlayMs: number | null; imageLatencyMs: number | null; boxLatencyMs: number | null;
  frame: string; detectorSize: number; engine: "gpu" | "cpu"; reduced: boolean;
}
export interface Status { source: SourceState; detail?: string; title?: string; detector: DetectorInfo; fog: FogStats | null; strength: number; objects: number; metrics: Metrics; rect: Rect }
export interface InputTrial { input: DetectorInput; objects: number; meanScore: number | null; ms: number }

const FRAME_SIDES = [1280, 960, 720, 540], DETECT_SIDES = [640, 512, 416, 320];
const NEW_TRACK = 0.35, WEAK = 0.15;
type VFC = HTMLVideoElement & { requestVideoFrameCallback?: (f: (now: number, m: { presentedFrames: number; captureTime?: number }) => void) => number };

/** Camera to screen. Display and detection run at independent rates; nothing here waits for the detector. */
export class Pipeline {
  private engine: Engine; private kind: "gpu" | "cpu"; private overlay: Overlay; private detector: Detector; private tracker = new Tracker(NEW_TRACK);
  private video: VFC; private image: ImageBitmap | null = null; private stream: MediaStream | null = null; private fileUrl: string | null = null; private lock: { release(): Promise<void> } | null = null;
  private state: SourceState = "off"; private title?: string; private detail?: string; private gen = 0; private raf = 0; private timer = 0; private lastFrame = 0; private lastDetect = 0; private fetching = false; private lost = false;
  private rect: Rect = { x: 0, y: 0, w: 1, h: 1 }; private inset: Insets = { top: 0, right: 0, bottom: 0 }; private strength = 0; private presented = 0; private wanted = false; private restarting = false;
  private cam = new Rate(); private disp = new Rate(); private det = new Rate(4000);
  private a = { gpu: new Avg(), submit: new Avg(), read: new Avg(), infer: new Avg(0.2), track: new Avg(), overlay: new Avg(), image: new Avg(), box: new Avg(0.2) };
  private frameGov = new Governor(FRAME_SIDES.length, 0, 26, 10); private detGov = new Governor(DETECT_SIDES.length, 0, 210, 60);
  private trial: ((r: InputTrial[]) => void) | null = null;

  constructor(private canvas: HTMLCanvasElement, overlay: HTMLCanvasElement, public settings: Settings, private emit: (s: Status) => void, opts: { backend?: Backend | null; cpu?: boolean } = {}) {
    const e = createEngine(canvas, opts.cpu); this.engine = e.engine; this.kind = e.kind; this.overlay = new Overlay(overlay);
    this.detector = new Detector(() => this.publish(), opts.backend ?? null);
    const v = (this.video = document.createElement("video") as VFC); v.muted = true; v.playsInline = true; v.setAttribute("playsinline", ""); v.setAttribute("muted", "");
    canvas.addEventListener("webglcontextlost", this.onLost); canvas.addEventListener("webglcontextrestored", this.onRestored);
    document.addEventListener("visibilitychange", this.onVisible); addEventListener("resize", this.onResize); this.onResize();
    this.timer = window.setInterval(() => { this.watch(); this.publish(); }, 250);
  }

  // Sources ---------------------------------------------------------------------------------------
  async startCamera() {
    const g = this.begin("starting"); this.wanted = true;
    try {
      const s = await openCamera(); if (g !== this.gen) { s.getTracks().forEach((t) => t.stop()); return; }
      this.stream = s; const t = s.getVideoTracks()[0];
      t.onended = () => this.interrupted("The camera was taken over or disconnected."); t.onmute = () => this.interrupted("iOS paused the camera, for example for a call.");
      t.onunmute = () => { if (this.state === "interrupted" && g === this.gen) { this.state = "live"; void this.video.play().catch(() => {}); } };
      this.video.srcObject = s; await this.video.play(); if (g !== this.gen) return; this.state = "live"; void this.keepAwake(); this.loop(g);
    } catch (e) { if (g !== this.gen) return; this.fail(e); }
  }

  async startFile(f: File) {
    const g = this.begin("starting"); this.wanted = false;
    try {
      if (f.type.startsWith("image/")) { this.image = await createImageBitmap(f); if (g !== this.gen) return; }
      else { this.fileUrl = URL.createObjectURL(f); this.video.srcObject = null; this.video.src = this.fileUrl; this.video.loop = true; await this.video.play(); if (g !== this.gen) return; }
      this.state = "file"; this.loop(g);
    } catch { if (g === this.gen) this.fail(new CameraError("That file could not be opened", "Use an MP4 or MOV video, or a JPEG or PNG photo.")); }
  }

  stop() { this.begin("off"); this.wanted = false; }

  /** Tears down whatever was running. Returns a token that stale async work checks. */
  private begin(state: SourceState) {
    this.gen++; cancelAnimationFrame(this.raf); this.stream?.getTracks().forEach((t) => { t.onended = t.onmute = t.onunmute = null; t.stop(); }); this.stream = null;
    this.video.pause(); this.video.srcObject = null; if (this.fileUrl) { URL.revokeObjectURL(this.fileUrl); this.fileUrl = null; this.video.removeAttribute("src"); this.video.load(); }
    this.image?.close(); this.image = null; void this.lock?.release().catch(() => {}); this.lock = null; this.fetching = false; this.trial?.([]); this.trial = null;
    this.engine.reset(); this.tracker.reset(); for (const r of [this.cam, this.disp, this.det]) r.reset(); for (const k in this.a) this.a[k as keyof typeof this.a].reset();
    this.presented = 0; this.lastFrame = performance.now(); this.state = state; this.title = this.detail = undefined; this.overlay.draw([], this.rect, null, this.inset);
    if (state === "starting" && this.settings.detect) this.detector.start(); this.publish(); return this.gen;
  }
  private fail(e: unknown) { const c = e instanceof CameraError ? e : new CameraError("Something went wrong", (e as Error).message); this.begin("error"); this.title = c.title; this.detail = c.message; this.publish(); }
  private interrupted(m: string) { if (this.state !== "live") return; this.state = "interrupted"; this.detail = m; this.tracker.reset(); this.overlay.draw([], this.rect, null, this.inset); this.publish(); }

  private onVisible = () => {
    if (document.hidden) { if (this.state === "file") this.video.pause(); return; }
    if (this.state === "file") void this.video.play().catch(() => {});
    if (this.wanted && (this.state === "live" || this.state === "interrupted")) void this.revive();
  };
  /** iOS ends or freezes the camera when the app is in the background; reopen it only if it really stopped. */
  private async revive() {
    if (this.restarting) return; this.restarting = true;
    try { const t = this.stream?.getVideoTracks()[0]; if (t && t.readyState === "live" && !t.muted) { await this.video.play().catch(() => {}); this.lastFrame = performance.now(); this.state = "live"; void this.keepAwake(); } else await this.startCamera(); } finally { this.restarting = false; }
  }
  private watch() {
    if (document.hidden || this.lost) return; const stalled = performance.now() - this.lastFrame;
    if (this.state === "live" && stalled > 3000) { this.interrupted("The camera stopped sending frames. Reconnecting."); void this.revive(); }
    else if (this.state === "interrupted" && stalled > 6000) { this.lastFrame = performance.now(); void this.revive(); }
  }
  private async keepAwake() { try { this.lock = await (navigator as unknown as { wakeLock: { request(k: string): Promise<{ release(): Promise<void> }> } }).wakeLock.request("screen"); } catch { /* unsupported or low power mode */ } }
  private onLost = (e: Event) => { e.preventDefault(); this.lost = true; };
  private onRestored = () => { this.engine.restore(); this.fetching = false; this.lost = false; };
  private onResize = () => { this.overlay.resize(innerWidth, innerHeight); this.place(); };
  setInsets(i: Insets) { this.inset = i; this.place(); }
  private place() {
    const { w, h } = this.engine.size; if (!w) return; const r = placeImage(w, h, innerWidth, innerHeight, this.inset), s = this.canvas.style; this.rect = r;
    s.left = `${r.x}px`; s.top = `${r.y}px`; s.width = `${r.w}px`; s.height = `${r.h}px`;
  }

  // Frames ----------------------------------------------------------------------------------------
  private loop(g: number) {
    let fresh = false, at = 0; const v = this.video;
    if (this.image) { let last = 0; const tick = (n: number) => { if (g !== this.gen) return; this.raf = requestAnimationFrame(tick); this.engine.poll(); if (n - last > 100) { last = n; this.frame(this.image!, this.image!.width, this.image!.height, n); } }; this.raf = requestAnimationFrame(tick); return; }
    if (v.requestVideoFrameCallback) {
      const cb = (n: number, m: { presentedFrames: number; captureTime?: number }) => {
        if (g !== this.gen) return; v.requestVideoFrameCallback!(cb);
        // presentedFrames also counts frames this page was too slow to see, which is the true camera rate.
        for (let i = this.presented ? Math.min(5, m.presentedFrames - this.presented) : 1; i > 0; i--) this.cam.tick(n);
        this.presented = m.presentedFrames; fresh = true; at = m.captureTime ?? n;
      };
      v.requestVideoFrameCallback(cb);
    }
    let seen = -1;
    const tick = (n: number) => {
      if (g !== this.gen) return; this.raf = requestAnimationFrame(tick); if (this.lost) return; this.engine.poll();
      if (!v.requestVideoFrameCallback && v.currentTime !== seen) { seen = v.currentTime; fresh = true; at = n; this.cam.tick(n); }
      if (fresh && v.readyState >= 2 && v.videoWidth) { fresh = false; this.frame(v, v.videoWidth, v.videoHeight, at); }
    };
    this.raf = requestAnimationFrame(tick);
  }

  private frame(src: HTMLVideoElement | ImageBitmap, w: number, h: number, captured: number) {
    const t0 = performance.now(), s = this.settings, e = this.engine, before = e.size; this.lastFrame = t0;
    e.upload(src, w, h, FRAME_SIDES[this.frameGov.level]); if (before.w !== e.size.w || before.h !== e.size.h) this.place();
    // Ease towards the target so automatic mode does not visibly step.
    const goal = !s.enhance ? 0 : s.auto ? (e.stats ? autoStrength(e.stats) : 0) : s.strength; this.strength += (goal - this.strength) * (s.auto ? 0.08 : 0.5); if (Math.abs(goal - this.strength) < 0.004) this.strength = goal;
    const on = e.process(this.strength > 0.01 ? paramsFor(this.strength, e.stats ?? { brightness: 0.5, night: 0 }) : IDENTITY);
    e.present(on, s.compare ? s.split : 0); this.a.submit.add(performance.now() - t0);
    this.disp.tick(t0); const g = this.gen;
    e.timeGpu((ms) => { if (g !== this.gen) return; this.a.gpu.add(ms); this.a.image.add(performance.now() - captured); });
    if (s.detect && !this.trial) this.maybeDetect(t0, captured);
    if (!s.detect) this.tracker.reset();
    const t1 = performance.now(); this.overlay.draw(this.tracker.view(captured), this.rect, s.ladder && e.stats ? e.stats.bands : null, this.inset); this.a.overlay.add(performance.now() - t1);
    const cam = this.cam.value(t0), disp = this.disp.value(t0);
    if (this.kind === "gpu" && !this.image) this.frameGov.update(this.a.gpu.v, t0, !!cam && !!disp && disp < 0.7 * cam && (this.a.gpu.v ?? 0) > 14);
    if (this.detGov.update(this.a.infer.v, t0)) this.a.infer.reset();
  }

  /** The strength the evaluation measured: automatic, whatever the viewer has set for the screen. */
  private detectorParams() { const s = this.engine.stats; return s ? paramsFor(autoStrength(s), s) : IDENTITY; }

  private maybeDetect(now: number, captured: number) {
    const cost = this.a.infer.v ?? 0;
    // At most 15 passes a second, and leave the chip a breather after slow ones to limit heat.
    if (!this.detector.idle || this.fetching || now - this.lastDetect < Math.max(66, cost * 1.2)) return;
    this.fetching = true; this.lastDetect = now; const g = this.gen;
    this.engine.detectorFrame(this.settings.input, this.detectorParams(), DETECT_SIDES[this.detGov.level], (px, W, H, cw, ch, ms) => {
      if (g !== this.gen) return; this.fetching = false; this.a.read.add(ms);
      void this.detector.detect(px, W, H, cw, ch, WEAK).then((r) => {
        if (!r || g !== this.gen || !this.settings.detect) return; const n = performance.now(); this.det.tick(n); this.a.infer.add(r.ms);
        const t = performance.now(); this.tracker.update(r.dets, captured); this.a.track.add(performance.now() - t); this.a.box.add(n - captured);
      });
    });
  }

  /** Runs the detector on inputs A, B and C of one and the same frame. Counts, not accuracy: there is no ground truth here. */
  async compareInputs(): Promise<InputTrial[]> {
    if (!this.detector.ready || this.trial || (this.state !== "live" && this.state !== "file")) return [];
    const g = this.gen, out: InputTrial[] = []; let cancel = false; this.trial = () => { cancel = true; };
    const grabs: Promise<[DetectorInput, Uint8Array, number, number, number, number]>[] = (["original", "dehazed", "enhanced"] as const).map((i) => new Promise((r) => this.engine.detectorFrame(i, this.detectorParams(), DETECT_SIDES[this.detGov.level], (px, w, h, cw, ch) => r([i, px, w, h, cw, ch]))));
    try {
      const frames = await Promise.race([Promise.all(grabs), new Promise<never[]>((r) => setTimeout(() => r([]), 3000))]);
      for (const [i, px, w, h, cw, ch] of frames) {
        for (let k = 0; !this.detector.idle && k < 200 && !cancel; k++) await new Promise((r) => setTimeout(r, 20));
        const r = await this.detector.detect(px, w, h, cw, ch, WEAK); if (!r || cancel || g !== this.gen) return [];
        const d = r.dets.filter((x) => x.score >= NEW_TRACK); out.push({ input: i, objects: d.length, meanScore: d.length ? d.reduce((a, b) => a + b.score, 0) / d.length : null, ms: r.ms });
      }
    } finally { this.trial = null; } return out;
  }

  set(s: Partial<Settings>) { this.settings = { ...this.settings, ...s }; if (s.detect && this.state !== "off" && this.state !== "error") this.detector.start(); if (s.detect === false) this.det.reset(); this.publish(); }

  private publish() {
    const n = performance.now(), a = this.a, s = this.engine.size, running = this.state === "live" || this.state === "file";
    this.emit({
      source: this.state, title: this.title, detail: this.detail, detector: this.detector.info, fog: running ? this.engine.stats : null, strength: this.strength, rect: this.rect,
      objects: running && this.settings.detect ? this.tracker.view(n).filter((v) => !v.stale).length : 0,
      metrics: { cameraFps: this.cam.value(n), displayFps: this.disp.value(n), detectHz: this.det.value(n), gpuMs: this.kind === "gpu" ? a.gpu.v : null, submitMs: a.submit.v, readMs: a.read.v, inferMs: a.infer.v, trackMs: a.track.v, overlayMs: a.overlay.v, imageLatencyMs: this.image ? null : a.image.v, boxLatencyMs: this.image ? null : a.box.v, frame: s.w ? `${s.w} × ${s.h}` : "", detectorSize: DETECT_SIDES[this.detGov.level], engine: this.kind, reduced: this.frameGov.level > 0 || this.detGov.level > 0 },
    });
  }

  dispose() { this.stop(); clearInterval(this.timer); document.removeEventListener("visibilitychange", this.onVisible); removeEventListener("resize", this.onResize); this.canvas.removeEventListener("webglcontextlost", this.onLost); this.canvas.removeEventListener("webglcontextrestored", this.onRestored); }
}

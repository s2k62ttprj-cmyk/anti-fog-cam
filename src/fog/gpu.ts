import { airlight, BINS, claheLuts, stats, TILES_X, TILES_Y } from "./analysis";
import type { EnhanceParams, FogStats } from "./params";
import * as S from "./shaders";

/** Which picture the detector looks at. These are inputs A, B and C of the evaluation. */
export type DetectorInput = "original" | "dehazed" | "enhanced";
export type Source = HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap;

interface Target { tex: WebGLTexture; fbo: WebGLFramebuffer; w: number; h: number }
interface Prog { p: WebGLProgram; u: Record<string, WebGLUniformLocation> }
interface Pending { buf: WebGLBuffer; sync: WebGLSync; size: number; at: number; done: (px: Uint8Array, ms: number) => void }

const THUMB = 160;
const mix = (a: number, b: number, k: number) => a + (b - a) * k;

export class UnsupportedGpu extends Error {}

/**
 * WebGL2 fog-reduction engine. One upload per frame; every later step stays on the GPU.
 * The CPU only sees a 160-pixel thumbnail, read back asynchronously, from which it derives
 * the fog statistics, airlight and CLAHE curves for the following frames.
 */
export class FogEngine {
  readonly gl: WebGL2RenderingContext;
  stats: FogStats | null = null;
  private progs = {} as Record<"down" | "darkH" | "moments" | "blur" | "coeff" | "small" | "enhance" | "present", Prog>;
  private src!: WebGLTexture;
  private lutTex!: WebGLTexture;
  private lut = new Float32Array(TILES_X * TILES_Y * BINS);
  private lutBytes = new Uint8Array(TILES_X * TILES_Y * BINS);
  private haveLut = false;
  private A: [number, number, number] = [0.85, 0.85, 0.85];
  private haveA = false;
  private t: Partial<Record<"thumb" | "dark" | "m0" | "m1" | "c0" | "c1" | "small" | "out" | "alt" | "det", Target>> = {};
  private pending: Pending[] = [];
  private pool: { buf: WebGLBuffer; size: number }[] = [];
  private w = 0; private h = 0;
  private statsBusy = false;
  private rawThumb: Uint8Array | null = null;
  private fresh = false;

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false, powerPreference: "high-performance" });
    if (!gl) throw new UnsupportedGpu("WebGL2 is not available");
    if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) throw new UnsupportedGpu("This GPU cannot render to half-float textures");
    this.gl = gl;
    this.init();
  }

  private init() {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      return s;
    };
    const vs = compile(gl.VERTEX_SHADER, S.VERT);
    const make = (fs: string): Prog => {
      const p = gl.createProgram()!; gl.attachShader(p, vs); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p) ?? "link");
      const u: Prog["u"] = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) ?? 0;
      for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i)!; u[a.name] = gl.getUniformLocation(p, a.name)!; }
      return { p, u };
    };
    this.progs = { down: make(S.DOWN), darkH: make(S.DARK_H), moments: make(S.MOMENTS), blur: make(S.BLUR), coeff: make(S.COEFF), small: make(S.RECOVER_SMALL), enhance: make(S.ENHANCE), present: make(S.PRESENT) };
    gl.bindVertexArray(gl.createVertexArray());
    this.src = this.texture(); this.lutTex = this.texture();
    gl.disable(gl.DITHER);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  }

  private texture() {
    const gl = this.gl, t = gl.createTexture()!; gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  /** Reuses the target unless its size changed, so steady state allocates nothing. */
  private target(name: keyof FogEngine["t"], w: number, h: number, float = false): Target {
    const gl = this.gl, old = this.t[name];
    if (old && old.w === w && old.h === h) return old;
    if (old) { gl.deleteTexture(old.tex); gl.deleteFramebuffer(old.fbo); }
    const tex = this.texture(), fbo = gl.createFramebuffer()!;
    if (float) gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, w, h); else gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return (this.t[name] = { tex, fbo, w, h });
  }

  private draw(prog: Prog, dst: Target | null, tex: Record<string, WebGLTexture>, uni: Record<string, number | number[]>) {
    const gl = this.gl; gl.useProgram(prog.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst?.fbo ?? null);
    gl.viewport(0, 0, dst?.w ?? this.canvas.width, dst?.h ?? this.canvas.height);
    let i = 0;
    for (const k in tex) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, tex[k]); gl.uniform1i(prog.u[k], i++); }
    for (const k in uni) {
      const v = uni[k], l = prog.u[k]; if (!l) continue;
      if (typeof v === "number") gl.uniform1f(l, v); else if (v.length === 2) gl.uniform2fv(l, v); else gl.uniform3fv(l, v);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Upload one frame. Textures keep the picture upside down in GL terms, i.e. row 0 is the top, for readback. */
  upload(source: Source, w: number, h: number, maxSide: number) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.src);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
    const k = Math.min(1, maxSide / Math.max(w, h));
    this.w = Math.round(w * k); this.h = Math.round(h * k); this.fresh = false;
  }

  get size() { return { w: this.w, h: this.h }; }

  private thumbSize() {
    const k = THUMB / Math.max(this.w, this.h);
    return { w: Math.max(8, Math.round(this.w * k)), h: Math.max(8, Math.round(this.h * k)) };
  }

  /** Estimates transmission at thumbnail size. Must run before enhance(). */
  private estimate() {
    const { w, h } = this.thumbSize(), g = this.progs, px = [1 / w, 1 / h];
    const thumb = this.target("thumb", w, h);
    this.draw(g.down, thumb, { src: this.src }, { dst: [w, h], scale: [1, 1] });
    const dark = this.target("dark", w, h);
    this.draw(g.darkH, dark, { src: thumb.tex }, { A: this.A, px });
    const m0 = this.target("m0", w, h, true), m1 = this.target("m1", w, h, true);
    this.draw(g.moments, m0, { dark: dark.tex, src: thumb.tex }, { px });
    this.draw(g.blur, m1, { src: m0.tex }, { dir: [px[0], 0] });
    this.draw(g.blur, m0, { src: m1.tex }, { dir: [0, px[1]] });
    const c0 = this.target("c0", w, h, true), c1 = this.target("c1", w, h, true);
    this.draw(g.coeff, c0, { src: m0.tex }, {});
    this.draw(g.blur, c1, { src: c0.tex }, { dir: [px[0], 0] });
    this.draw(g.blur, c0, { src: c1.tex }, { dir: [0, px[1]] });
    this.fresh = true; return { thumb, coef: c0 };
  }

  private enhanceTo(dst: Target, p: EnhanceParams, coef: Target, toneOnly: boolean) {
    this.draw(this.progs.enhance, dst, { src: this.src, coef: coef.tex, lut: this.lutTex }, {
      px: [1 / this.w, 1 / this.h], A: this.A, omega: p.dehaze,
      clahe: toneOnly || !this.haveLut ? 0 : p.clahe, gamma: toneOnly ? 1 : p.gamma, sat: toneOnly ? 1 : p.saturation,
      sharpen: toneOnly ? 0 : p.sharpen, denoise: p.denoise,
    });
  }

  /** Runs the enhancement chain for the uploaded frame. Returns false if it was a no-op (strength 0). */
  process(p: EnhanceParams): boolean {
    const active = p.dehaze > 0.001;
    if (!active && this.statsBusy) return false;
    const e = this.estimate();
    if (active) this.enhanceTo(this.target("out", this.w, this.h), p, e.coef, false);
    if (!this.statsBusy) this.requestStats(p, e);
    return active;
  }

  private requestStats(p: EnhanceParams, e: { thumb: Target; coef: Target }) {
    const { w, h } = e.thumb; this.statsBusy = true;
    const small = this.target("small", w, h);
    this.draw(this.progs.small, small, { src: e.thumb.tex, coef: e.coef.tex }, { A: this.A, omega: p.dehaze });
    this.read(e.thumb, w, h, (px) => { this.rawThumb = px; });
    this.read(small, w, h, (px) => { this.statsBusy = false; if (this.rawThumb) this.absorb(this.rawThumb, px, w, h); });
  }

  /** Folds new measurements into the running estimates. Smoothing stops exposure pumping between frames. */
  private absorb(raw: Uint8Array, small: Uint8Array, w: number, h: number, k = 0.2) {
    const s = stats(raw, small, w, h), o = this.stats, a = airlight(raw, w, h);
    this.A = this.haveA ? [mix(this.A[0], a[0], k), mix(this.A[1], a[1], k), mix(this.A[2], a[2], k)] : a; this.haveA = true;
    const next = claheLuts(small, w, h);
    for (let i = 0; i < next.length; i++) this.lutBytes[i] = 255 * (this.lut[i] = this.haveLut ? mix(this.lut[i], next[i], k) : next[i]);
    this.haveLut = true;
    const gl = this.gl; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, TILES_X * BINS, TILES_Y, 0, gl.RED, gl.UNSIGNED_BYTE, this.lutBytes);
    this.stats = o ? {
      fog: mix(o.fog, s.fog, k), brightness: mix(o.brightness, s.brightness, k), contrast: mix(o.contrast, s.contrast, k),
      night: mix(o.night, s.night, k), variation: mix(o.variation, s.variation, k), airlight: this.A,
      bands: s.bands.map((b, i) => mix(o.bands[i] ?? b, b, k)),
    } : s;
  }

  /** Draws to the visible canvas. `split` is the share of the width showing the original. */
  present(enhanced: boolean, split = 0) {
    if (this.canvas.width !== this.w || this.canvas.height !== this.h) { this.canvas.width = this.w; this.canvas.height = this.h; }
    this.draw(this.progs.present, null, { a: this.src, b: enhanced && this.t.out ? this.t.out.tex : this.src }, { split });
  }

  /**
   * Scales the chosen input to the detector's size and reads it back without stalling.
   * The picture sits in the top-left corner with grey padding, matching YOLOX training.
   * `p` is separate from the picture on screen, so what the viewer chooses to see never changes what is detected.
   */
  detectorFrame(input: DetectorInput, p: EnhanceParams, long: number, done: (px: Uint8Array, w: number, h: number, contentW: number, contentH: number, ms: number) => void) {
    const r = long / Math.max(this.w, this.h), W = Math.ceil(this.w * r / 32 - 1e-6) * 32, H = Math.ceil(this.h * r / 32 - 1e-6) * 32;
    let tex = this.src;
    if (input !== "original" && p.dehaze > 0.001) {
      const coef = this.fresh ? this.t.c0! : this.estimate().coef, alt = this.target("alt", this.w, this.h);
      this.enhanceTo(alt, p, coef, input === "dehazed"); tex = alt.tex;
    }
    const det = this.target("det", W, H);
    this.draw(this.progs.down, det, { src: tex }, { dst: [W, H], scale: [W / (this.w * r), H / (this.h * r)] });
    this.read(det, W, H, (px, ms) => done(px, W, H, this.w * r, this.h * r, ms));
  }

  private read(t: Target, w: number, h: number, done: Pending["done"]) {
    const gl = this.gl, size = w * h * 4;
    const i = this.pool.findIndex((b) => b.size === size);
    const buf = i >= 0 ? this.pool.splice(i, 1)[0].buf : gl.createBuffer()!;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    if (i < 0) gl.bufferData(gl.PIXEL_PACK_BUFFER, size, gl.STREAM_READ);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.pending.push({ buf, size, sync: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!, at: performance.now(), done });
    gl.flush();
  }

  /** Delivers finished readbacks. Call once or more per frame. */
  poll() {
    const gl = this.gl;
    while (this.pending.length) {
      const p = this.pending[0], s = gl.clientWaitSync(p.sync, 0, 0);
      if (s === gl.TIMEOUT_EXPIRED) return;
      this.pending.shift(); gl.deleteSync(p.sync);
      if (s === gl.WAIT_FAILED) { gl.deleteBuffer(p.buf); this.statsBusy = false; continue; }
      const px = new Uint8Array(p.size);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, p.buf); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, px); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      if (this.pool.length < 6) this.pool.push({ buf: p.buf, size: p.size }); else gl.deleteBuffer(p.buf);
      p.done(px, performance.now() - p.at);
    }
  }

  /** Resolves with the time until the GPU finished everything submitted so far. */
  timeGpu(done: (ms: number) => void) {
    const gl = this.gl, sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), t0 = performance.now(); if (!sync) return;
    gl.flush();
    const check = () => {
      if (gl.isContextLost()) return;
      if (gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED && performance.now() - t0 < 500) { setTimeout(check, 0); return; }
      gl.deleteSync(sync); done(performance.now() - t0);
    };
    setTimeout(check, 0);
  }

  /** Still images: iterate until airlight and tone curves belong to this image. Blocks; not for video. */
  settle(choose: (s: FogStats) => EnhanceParams): EnhanceParams {
    this.haveA = this.haveLut = false; this.stats = null; this.A = [0.85, 0.85, 0.85];
    const probe: EnhanceParams = { dehaze: 0.95, clahe: 0, gamma: 1, saturation: 1, sharpen: 0, denoise: 0 };
    let p = probe; const gl = this.gl;
    for (let i = 0; i < 3; i++) {
      const e = this.estimate(), { w, h } = e.thumb, small = this.target("small", w, h);
      this.draw(this.progs.small, small, { src: e.thumb.tex, coef: e.coef.tex }, { A: this.A, omega: p.dehaze });
      const grab = (t: Target) => { const b = new Uint8Array(w * h * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, b); return b; };
      this.absorb(grab(e.thumb), grab(small), w, h, 1);
      p = choose(this.stats!);
    }
    return p;
  }

  /** Forget the previous scene, e.g. after switching source. */
  reset() { this.haveA = this.haveLut = false; this.stats = null; }

  /** After webglcontextrestored: every GL object is gone, so start over on the same context. */
  restore() { this.t = {}; this.pending = []; this.pool = []; this.statsBusy = false; this.reset(); this.init(); }

  dispose() { this.gl.getExtension("WEBGL_lose_context")?.loseContext(); }
}

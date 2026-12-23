import { ROAD } from "./detect/labels";
import type { View } from "./track/tracker";

export interface Rect { x: number; y: number; w: number; h: number }

/** Fill the screen, but never crop away more than a fifth of the picture: hidden edges can hide a pedestrian. */
/** Screen edges taken up by the panels. */
export interface Insets { top: number; right: number; bottom: number }

export function placeImage(iw: number, ih: number, fullW: number, vh: number, inset: Insets = { top: 0, right: 0, bottom: 0 }): Rect {
  const vw = fullW - inset.right, contain = Math.min(vw / iw, vh / ih), k = Math.min(Math.max(vw / iw, vh / ih), contain * 1.25);
  // Pictures shorter than the screen sit in the gap between the panels rather than behind them.
  const h = ih * k, free = vh - inset.top - inset.bottom;
  return { x: (vw - iw * k) / 2, y: h >= vh ? (vh - h) / 2 : Math.max(0, Math.min(vh - h, inset.top + (free - h) / 2)), w: iw * k, h };
}

const LAMP = "#ffc62b", ALERT = "#ff7a45", SIGN = "#f2f5f4", INK = "rgba(18,22,24,.82)";

export class Overlay {
  private g: CanvasRenderingContext2D; private dpr = 1; private vw = 0; private vh = 0; private labels: Rect[] = [];
  constructor(private c: HTMLCanvasElement) { this.g = c.getContext("2d")!; }
  resize(vw: number, vh: number) { this.dpr = Math.min(2, devicePixelRatio || 1); this.vw = vw; this.vh = vh; this.c.width = vw * this.dpr; this.c.height = vh * this.dpr; }

  draw(views: View[], r: Rect, bands: number[] | null, inset: Insets) {
    const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.clearRect(0, 0, this.vw, this.vh);
    if (bands?.length) this.ladder(bands, r, inset);
    g.font = "600 13px 'Overpass Variable', system-ui, sans-serif"; g.textBaseline = "middle";
    // Most important first: when two labels would collide, the later one is dropped but its box stays.
    this.labels = [];
    for (const v of [...views].sort((a, b) => +a.stale - +b.stale || +b.priority - +a.priority || b.score - a.score)) this.box(v, r, v.stale, inset);
  }

  /** How much scene light gets through, per band of rows, drawn beside the rows it describes. */
  private ladder(b: number[], r: Rect, inset: Insets) {
    const g = this.g, x = Math.min(r.x + r.w, this.vw - inset.right) - 5, y0 = Math.max(r.y, inset.top + 6), h = (Math.min(r.y + r.h, this.vh - inset.bottom - 4) - y0) / r.h, off = (y0 - r.y) / r.h;
    for (let i = 0; i < b.length; i++) {
      const f = (i + 0.5) / b.length; if (f < off || f > off + h) continue;
      const y = r.y + f * r.h, len = 4 + b[i] * 26;
      g.lineCap = "round"; g.strokeStyle = INK; g.lineWidth = 5; line(g, x - len, y, x, y);
      g.strokeStyle = SIGN; g.lineWidth = 2; line(g, x - len, y, x, y);
    }
  }

  private box(v: View, r: Rect, stale: boolean, inset: Insets) {
    const g = this.g, x = r.x + v.x * r.w, y = r.y + v.y * r.h, w = v.w * r.w, h = v.h * r.h, L = ROAD[v.cls];
    if (x > this.vw || y > this.vh || x + w < 0 || y + h < 0) return;
    const col = L.group === "person" || L.group === "cycle" || L.group === "animal" ? ALERT : L.group === "signal" || L.group === "obstacle" ? SIGN : LAMP;
    g.globalAlpha = stale ? 0.45 : 1; g.lineCap = "butt"; g.lineJoin = "round";
    const c = Math.min(22, w * 0.32, h * 0.32), path = new Path2D();
    if (v.uncertain || stale) path.rect(x, y, w, h);
    else for (const [px, py, sx, sy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x + w, y + h, -1, -1], [x, y + h, 1, -1]]) { path.moveTo(px + sx * c, py); path.lineTo(px, py); path.lineTo(px, py + sy * c); }
    g.setLineDash(v.uncertain || stale ? [5, 5] : []);
    g.strokeStyle = INK; g.lineWidth = v.priority ? 6 : 4; g.stroke(path); g.strokeStyle = col; g.lineWidth = v.priority ? 3 : 1.75; g.stroke(path); g.setLineDash([]);
    if (w < 14 && h < 14 && !v.priority) { g.globalAlpha = 1; return; }
    const pct = `${Math.round(v.score * 100)}%`, name = stale ? `${cap(L.name)}, last seen` : v.uncertain ? `Possible ${L.name} ${pct}` : `${cap(L.name)} ${pct}`;
    const tw = g.measureText(name).width + 12, ty = y - 23 > inset.top ? y - 23 : Math.min(y + h + 3, this.vh - inset.bottom - 22), tx = Math.min(Math.max(2, x - 1), this.vw - inset.right - tw - 2);
    if (this.labels.some((l) => tx < l.x + l.w && tx + tw > l.x && ty < l.y + l.h && ty + 20 > l.y)) { g.globalAlpha = 1; return; }
    this.labels.push({ x: tx, y: ty, w: tw, h: 20 });
    g.fillStyle = INK; g.beginPath(); g.roundRect(tx, ty, tw, 20, 3); g.fill(); g.fillStyle = col; g.fillText(name, tx + 6, ty + 11); g.globalAlpha = 1;
  }
}
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
function line(g: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number) { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); }

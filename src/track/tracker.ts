import { ROAD } from "../detect/labels";
import { iou, type Detection } from "../detect/yolox";

export interface Track {
  id: number; cls: number;
  /** Smoothed confidence of real detections. Never rises without one. */
  score: number;
  x: number; y: number; w: number; h: number;
  vx: number; vy: number; vw: number; vh: number;
  hits: number; seenAt: number; at: number; /** detector passes in a row that did not find it */ missed: number; confirmed: boolean;
  votes: Record<number, number>;
}
export interface View { id: number; cls: number; score: number; x: number; y: number; w: number; h: number; /** ms since the model last actually saw it */ age: number; /** the last two passes did not find it; the box is only a memory */ stale: boolean; uncertain: boolean; priority: boolean }

const HIGH = 0.4, MAX_COAST = 700, MAX_AGE = 1500, MAX_PREDICT = 250;
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/**
 * ByteTrack-style two-stage association with a constant-velocity model.
 * Strong detections are matched first; weak ones may only continue an existing track, which is what
 * carries partly hidden objects without letting noise create new boxes.
 */
export class Tracker {
  private tracks: Track[] = []; private next = 1;
  /** Confidence needed to start a track; the display floor follows it. */
  constructor(public newScore = HIGH) {}
  reset() { this.tracks = []; }

  private predict(t: Track, now: number) {
    const d = clamp(now - t.at, 0, MAX_PREDICT) / 1000;
    const w = Math.max(0.004, t.w + t.vw * d), h = Math.max(0.004, t.h + t.vh * d);
    return { x: t.x + t.w / 2 + t.vx * d - w / 2, y: t.y + t.h / 2 + t.vy * d - h / 2, w, h };
  }

  /** `now` is the capture time of the frame the detections came from. */
  update(dets: Detection[], now: number) {
    const strong = dets.filter((d) => d.score >= this.newScore), weak = dets.filter((d) => d.score < this.newScore);
    let free = [...this.tracks];
    const match = (ds: Detection[], min: number, sameGroup: boolean) => {
      const pairs: [number, Track, Detection][] = [];
      for (const t of free) { const p = { ...this.predict(t, now), score: 0, cls: t.cls };
        for (const d of ds) if (!sameGroup || ROAD[t.cls].group === ROAD[d.cls].group) {
          // Small far-away boxes barely overlap between slow detections, so allow near misses by centre distance.
          const dist = Math.hypot(p.x + p.w / 2 - d.x - d.w / 2, p.y + p.h / 2 - d.y - d.h / 2) / Math.hypot(p.w + d.w, p.h + d.h);
          const s = Math.max(iou(p, d), 0.6 - 2 * dist); if (s > min) pairs.push([s, t, d]);
        } }
      pairs.sort((a, b) => b[0] - a[0]);
      const usedT = new Set<Track>(), usedD = new Set<Detection>();
      for (const [, t, d] of pairs) if (!usedT.has(t) && !usedD.has(d)) { usedT.add(t); usedD.add(d); this.absorb(t, d, now); }
      free = free.filter((t) => !usedT.has(t)); return ds.filter((d) => !usedD.has(d));
    };
    const rest = match(strong, 0.2, true); match(weak, 0.35, true);
    for (const d of rest) this.tracks.push({ id: this.next++, cls: d.cls, score: d.score, x: d.x, y: d.y, w: d.w, h: d.h, vx: 0, vy: 0, vw: 0, vh: 0, hits: 1, seenAt: now, at: now, missed: 0, confirmed: d.score >= 0.65, votes: { [d.cls]: d.score } });
    for (const t of this.tracks) if (t.seenAt !== now) t.missed++;
    // Unconfirmed tracks get one chance; confirmed ones coast briefly through occlusion.
    this.tracks = this.tracks.filter((t) => t.seenAt === now || (t.confirmed && (t.missed < 2 || now - t.seenAt < MAX_COAST)));
  }

  private absorb(t: Track, d: Detection, now: number) {
    const dt = Math.max(0.016, (now - t.at) / 1000), p = this.predict(t, now);
    const k = 0.55 + 0.25 * d.score, kv = t.hits < 3 ? 0.6 : 0.3;
    const cx = p.x + p.w / 2, cy = p.y + p.h / 2, ex = d.x + d.w / 2 - cx, ey = d.y + d.h / 2 - cy, ew = d.w - p.w, eh = d.h - p.h;
    const dead = Math.min(d.w, d.h) * 0.02, calm = (e: number) => (Math.abs(e) < dead ? e * 0.4 : e);
    t.w = p.w + k * calm(ew); t.h = p.h + k * calm(eh); t.x = cx + k * calm(ex) - t.w / 2; t.y = cy + k * calm(ey) - t.h / 2;
    t.vx = clamp(t.vx + kv * calm(ex) / dt, -2, 2); t.vy = clamp(t.vy + kv * calm(ey) / dt, -2, 2);
    t.vw = clamp(t.vw + kv * 0.5 * calm(ew) / dt, -1, 1); t.vh = clamp(t.vh + kv * 0.5 * calm(eh) / dt, -1, 1);
    t.score += 0.4 * (d.score - t.score); t.hits++; t.missed = 0; t.seenAt = t.at = now; if (t.hits >= 2) t.confirmed = true;
    // The label follows accumulated evidence so car/truck does not flip every frame.
    for (const c in t.votes) t.votes[c] *= 0.85; t.votes[d.cls] = (t.votes[d.cls] ?? 0) + d.score;
    const best = Object.entries(t.votes).sort((a, b) => b[1] - a[1])[0]; if (best[1] > (t.votes[t.cls] ?? 0) * 1.15) t.cls = +best[0];
  }

  /** Boxes for the display at time `now`, moved forward to make up for inference delay. */
  view(now: number): View[] {
    return this.tracks.filter((t) => t.confirmed && now - t.seenAt < MAX_AGE).map((t) => {
      const p = this.predict(t, now), votes = Object.values(t.votes), total = votes.reduce((a, b) => a + b, 0), age = now - t.seenAt, g = ROAD[t.cls].group;
      const vulnerable = g === "person" || g === "cycle" || g === "animal", cx = p.x + p.w / 2, near = p.h > 0.3 && cx > 0.25 && cx < 0.75;
      return { id: t.id, cls: t.cls, score: t.score, ...p, age, stale: t.missed >= 2, uncertain: t.score < 0.5 || (t.votes[t.cls] ?? 0) / total < 0.6, priority: vulnerable || near };
    });
  }
}

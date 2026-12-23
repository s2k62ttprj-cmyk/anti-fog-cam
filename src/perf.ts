/** Exponential average that starts from the first real sample, so nothing is shown before it is measured. */
export class Avg { v: number | null = null; constructor(private k = 0.1) {} add(x: number) { this.v = this.v === null ? x : this.v + this.k * (x - this.v); return this.v; } reset() { this.v = null; } }

/** Events per second over a sliding window. */
export class Rate {
  private t: number[] = [];
  constructor(private span = 2000) {}
  tick(now: number) { this.t.push(now); this.trim(now); }
  private trim(now: number) { while (this.t.length && now - this.t[0] > this.span) this.t.shift(); }
  value(now: number): number | null { this.trim(now); const n = this.t.length; return n < 3 ? null : ((n - 1) * 1000) / (this.t[n - 1] - this.t[0]); }
  reset() { this.t = []; }
}

/**
 * Picks a level from a quality ladder (0 = best) from a measured cost.
 * Steps down quickly when over budget and up slowly when well under; a level that proved too slow
 * is not retried for a while, which stops the quality from bouncing.
 */
export class Governor {
  level: number; private since = 0; private blockedUntil = 0;
  constructor(readonly levels: number, start: number, private over: number, private under: number, private downAfter = 1500, private upAfter = 12000) { this.level = start; }
  update(cost: number | null, now: number, trouble = false): boolean {
    if (cost === null) return false;
    const dir = cost > this.over || trouble ? 1 : cost < this.under ? -1 : 0;
    if (dir === 0) { this.since = 0; return false; }
    const s = dir * (now || 1);
    if (this.since === 0 || Math.sign(this.since) !== dir) { this.since = s; return false; }
    if (now - Math.abs(this.since) < (dir > 0 ? this.downAfter : this.upAfter)) return false;
    this.since = 0;
    if (dir > 0 && this.level < this.levels - 1) { this.level++; this.blockedUntil = now + 60000; return true; }
    if (dir < 0 && this.level > 0 && now > this.blockedUntil) { this.level--; return true; }
    return false;
  }
}

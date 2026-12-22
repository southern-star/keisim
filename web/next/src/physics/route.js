// The way through the town as a line that grows with the navigator's path (web/src/nav.js): evenly spaced points with
// heading and curvature from 170 m behind the car to 230 m ahead. s is the navigator's own arc length; before the
// start (s < 0) the line goes back along the lanes that lead there. The cameras drive and look along it.
import { clamp, lerp } from './noise.js';

const BACK = 170, AHEAD = 230, DS = 0.5;
const wr = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export class Route {
  constructor() { this.s = 0; this.n = 0; }
  /** nav: the navigator, just set on lane L of its path; the lanes before it are the ones that lead there most directly. */
  begin(nav, L) {
    const tail = [L.pts[0]]; let left = BACK, Q = L; while (left > 0) { const c = Q.pred.slice().sort((a, b) => (b.turn === 'straight') - (a.turn === 'straight') || b.from.len - a.from.len)[0]; if (!c) break; for (const P of [c.pts, c.from.pts]) for (let i = P.length - 1; i >= 0; i--) { const [x, y] = tail[0], d = Math.hypot(P[i][0] - x, P[i][1] - y); if (d > 0.02) { tail.unshift(P[i]); left -= d; } } Q = c.from; }
    this.nav = nav; this.tail = tail; this.s = nav.s; this.build();
  }
  build() {
    const { nav } = this, a = this.s - BACK, from = Math.max(0, a), head = nav.slice(from, this.s + AHEAD), pts = a < 0 ? [...this.tail.slice(0, -1), ...head] : head, cum = [0]; for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    const s0 = a < 0 ? -cum[this.tail.length - 1] : from, i0 = this.i0 = Math.ceil(s0 / DS), n = this.n = Math.floor((s0 + cum.at(-1)) / DS) - i0 + 1, px = new Float64Array(n), py = new Float64Array(n);
    for (let i = 0, k = 1; i < n; i++) { const s = (i0 + i) * DS - s0; while (k < cum.length - 1 && cum[k] < s) k++; const t = clamp((s - cum[k - 1]) / (cum[k] - cum[k - 1] || 1e-9), 0, 1); px[i] = lerp(pts[k - 1][0], pts[k][0], t); py[i] = lerp(pts[k - 1][1], pts[k][1], t); }
    const M = (i) => clamp(i, 0, n - 1), blur = (f, w) => { const o = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0, m = 0; for (let k = -w; k <= w; k++) { if (i + k < 0 || i + k >= n || i - k < 0 || i - k >= n) continue; const c = 0.5 + 0.5 * Math.cos(Math.PI * k / (w + 1)); s += c * f[i + k]; m += c; } o[i] = s / m; } return o; };
    this.px = blur(px, 3); this.py = blur(py, 3); this.th = new Float64Array(n); for (let i = 0; i < n; i++) this.th[i] = Math.atan2(this.py[M(i + 1)] - this.py[M(i - 1)], this.px[M(i + 1)] - this.px[M(i - 1)]);
    this.kappa = blur(Float64Array.from({ length: n }, (_, i) => wr(this.th[M(i + 2)] - this.th[M(i - 2)]) / ((M(i + 2) - M(i - 2)) * DS || 1)), 8); this.built = this.s;
  }
  /** Once a step: where the car is along the line, which is drawn anew every few metres (or when `stale`: another way was chosen). */
  follow(x, y) { this.s = this.project(x, y, this.s)[0]; if (this.stale || Math.abs(this.s - this.built) > 12) { this.stale = false; this.build(); } }
  at(s) {
    const u = s / DS - this.i0, i = clamp(Math.floor(u), 0, this.n - 2), t = u - i, k = clamp(t, 0, 1), th = this.th[i] + wr(this.th[i + 1] - this.th[i]) * k, o = (t - k) * DS;      // o: metres beyond either end, straight on
    return { x: lerp(this.px[i], this.px[i + 1], k) + Math.cos(th) * o, y: lerp(this.py[i], this.py[i + 1], k) + Math.sin(th) * o, th, kappa: lerp(this.kappa[i], this.kappa[i + 1], k), bank: 0 };
  }
  project(x, y, hint = null, out = [0, 0]) {
    if (!this.n) return out;
    const { px, py, n, i0 } = this, c = hint === null ? 0 : Math.round(hint / DS) - i0, a = hint === null ? 0 : clamp(c - 30, 0, n - 1), b = hint === null ? n : clamp(c + 31, 1, n); let best = Infinity, bi = a; for (let i = a; i < b; i++) { const q = (x - px[i]) ** 2 + (y - py[i]) ** 2; if (q < best) { best = q; bi = i; } }
    let s = (bi + i0) * DS; for (let k = 0; k < 3; k++) { const p = this.at(s); s += clamp((x - p.x) * Math.cos(p.th) + (y - p.y) * Math.sin(p.th), -DS, DS); } const p = this.at(s); out[0] = s; out[1] = -(x - p.x) * Math.sin(p.th) + (y - p.y) * Math.cos(p.th); return out;
  }
}

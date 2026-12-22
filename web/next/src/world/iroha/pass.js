// Iroha-zaka as a surface: one closed road, down the First, up the Second and back along the lake, that comes back over
// itself 48 times, so its height belongs to the distance along it and not to a place on the plan. On top of
// physics/road.js: the surveyed height, one lane or two, wider asphalt in the bends (a coach needs it), superelevation,
// bridges and tunnels, everything in (s, d) of the centre line. s runs round the ring; every function takes any s.
import { Road } from '../../physics/road.js';
import { clamp, lerp, noise2, rng, smooth } from '../../physics/noise.js';

export const BASE = 1000;               // m above the sea: the picture's height 0
export const MARGIN = 0.55;             // m from the asphalt's edge to the foot of a wall or the edge of the fill
export const OPEN = 0, TUNNEL = 1, BRIDGE = 2, GALLERY = 3;      // what the road lies in or on
const PAD = 64;                         // m of the ring repeated beyond its seam in the arrays

/** The closed line's points (1 m apart) at every half metre, with PAD m of it again at either end. */
function unroll(C) {
  const n = C.length, out = [], q = (i, k) => C[(i % n + n) % n][k];
  for (let i = -2 * PAD; i <= 2 * (n + PAD); i++) { const j = Math.floor(i / 2); if (i % 2 === 0) out.push([q(j, 0), q(j, 1)]); else out.push([0, 1].map((k) => (9 * (q(j, k) + q(j + 1, k)) - q(j - 1, k) - q(j + 2, k)) / 16)); }
  return out;
}

export class Pass extends Road {
  constructor(T) {
    const r = T.data.roads[0], L = r.center.length; super({ ...T, data: { ...T.data, roads: [{ ...r, center: unroll(r.center), even: true }] } });
    this.T = T; this.tight = true; this.roofs = true; this.closed = true; this.mid = 0; this.len = L; this.N = 2 * L; const I = this.I = T.data.iroha, { n } = this;
    // values every few metres round the ring -> every half metre
    const fine = (Z, base = 0) => { const m = Z.length, step = L / m, o = new Float64Array(n), q = (i) => Z[(i % m + m) % m]; for (let i = 0; i < n; i++) { const u = (i * 0.5 - PAD) / step, k = Math.floor(u), t = u - k, a = q(k - 1), b = q(k), c = q(k + 1), d = q(k + 2); o[i] = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t) - base; } return o; };
    this.z = fine(I.z, BASE); this.w = fine(I.half); this.o = fine(I.off).map((v) => Math.max(0, v));
    this.kind = new Uint8Array(L); this.spans = I.spans.map((q) => ({ ...q, kind: { tunnel: TUNNEL, bridge: BRIDGE, gallery: GALLERY }[q.kind] })); for (const q of this.spans) for (let s = Math.ceil(q.s0); s <= q.s1; s++) this.kind[s % L] = q.kind;
    const rnd = rng(77); this.patches = []; for (let s = 40; s < L - 20; s += 16 + 44 * rnd()) { const h = this.half(s), w = 0.9 + 1.5 * rnd(), c = (rnd() - 0.5) * (2 * h - w - 0.7), len = 1.6 + 7 * rnd() * rnd(), up = 0.004 + 0.004 * rnd(); if (this.at_(s) === OPEN && this.at_(s + len) === OPEN) this.patches.push([s, s + len, c - w / 2, c + w / 2, up]); }
    // where the deck of a bridge or a tunnel's own slab begins there is a joint
    this.joints = []; for (let s = 60; s < L - 30; s += 140 + 240 * rnd()) this.joints.push([s, 0.006 + 0.006 * rnd()]); for (const q of this.spans) if (q.kind !== GALLERY) this.joints.push([q.s0, 0.009], [q.s1, 0.009]); this.joints.sort((a, b) => a[0] - b[0]);
    this.near_ = this.index();
  }
  /** Patches and joints by the 32 m they lie in. */
  index() { const c = new Map(), put = (k, i, q) => { const o = c.get(i) || c.set(i, [[], []]).get(i); o[k].push(q); }; for (const q of this.patches) for (let i = Math.floor((q[0] - 1) / 32); i <= Math.floor((q[1] + 1) / 32); i++) put(0, i, q); for (const q of this.joints) for (let i = Math.floor((q[0] - 1) / 32); i <= Math.floor((q[0] + 1) / 32); i++) put(1, i, q); return c; }
  /** s inside the ring: 0 .. len. */
  wrap(s) { return s - this.len * Math.floor(s / this.len); }
  /** How far a is ahead of b (< 0 behind), the short way round. */
  gap(a, b) { return this.wrap(a - b + this.len / 2) - this.len / 2; }
  at_(s) { return this.kind[Math.floor(this.wrap(s))]; }
  /** The bridge or tunnel at s, or undefined. */
  span(s) { s = this.wrap(s); return this.spans.find((q) => s >= q.s0 && s <= q.s1); }
  /** How far s is inside a tunnel (< 0: how far from the nearest mouth). */
  inside(s) { s = this.wrap(s); let m = -1e9; for (const q of this.spans) if (q.kind === TUNNEL) m = Math.max(m, Math.min(s - q.s0, q.s1 - s)); return m; }

  at(s) {
    const u = (this.wrap(s) + PAD) / this.ds, i = Math.min(this.n - 2, Math.floor(u)), t = u - i, L = (a) => a[i] + (a[i + 1] - a[i]) * t;
    return { x: L(this.px), y: L(this.py), th: L(this.th), kappa: L(this.kappa), bank: L(this.bank) };
  }
  lerpAt(a, s) { const u = (this.wrap(s) + PAD) / this.ds, i = Math.min(this.n - 2, Math.floor(u)); return lerp(a[i], a[i + 1], u - i); }
  project(x, y, hint = null, out = [0, 0]) {
    const { px, py, N, ds } = this, P = PAD / ds, D = (i) => { const k = P + (i % N + N) % N, dx = x - px[k], dy = y - py[k]; return dx * dx + dy * dy; }; let best = Infinity, bi = 0;
    const seek = (a, b, step) => { best = Infinity; for (let i = a; i <= b; i += step) { const q = D(i); if (q < best) { best = q; bi = i; } } };
    if (hint !== null) { const c = Math.round(hint / ds); seek(c - 24, c + 24, 1); } else { seek(0, N - 1, 8); seek(bi - 8, bi + 8, 1); }
    let s = bi * ds; for (let k = 0; k < 3; k++) { const p = this.at(s), c = Math.cos(p.th), q = Math.sin(p.th); s += clamp((x - p.x) * c + (y - p.y) * q, -ds, ds) / Math.max(0.2, 1 - p.kappa * (-(x - p.x) * q + (y - p.y) * c)); }
    const p = this.at(s); out[0] = this.wrap(s); out[1] = -(x - p.x) * Math.sin(p.th) + (y - p.y) * Math.cos(p.th); return out;
  }

  /** Half the asphalt's width at s. */
  half(s) { return this.lerpAt(this.w, s); }
  /** The middle of the lane driven on, m to the left of the centre line (0: a single lane). */
  off(s) { return this.lerpAt(this.o, s); }
  /** Lines on the road: 0 one lane, 1 two lanes one way, 2 one lane each way. */
  lines(s) { s = this.wrap(s); return s > this.I.foot[1] + 4 && s <= this.I.lake ? 1 : s > this.I.lake && s < this.len - 4 ? 2 : 0; }
  /** Height of the centre line. */
  level(s) { return this.lerpAt(this.z, s); }
  grade(s) { return (this.level(s + 1) - this.level(s - 1)) / 2; }
  design(x, y, s, d) {
    const b = this.lerpAt(this.bank, s), hw = this.half(s), a = Math.abs(d), crown = 0.015 * (1 - clamp(Math.abs(b) / 0.03, 0, 1));
    return this.level(s) + b * clamp(d, -hw - 1, hw + 1) - crown * (Math.min(a, hw + 1) - 0.35 * Math.exp(-a / 0.35));
  }
  /** Roughness as on the forest road, the worn wheel tracks in the middle of every lane. */
  rough(s, d) {
    s = this.wrap(s); let h = 0, wl = 14, a = 0.0085; for (let k = 0; k < 6; k++) { h += a * (noise2(s / wl + 31.7 * k, d / (wl * 0.55) + 7.7 * k) - 0.5); wl *= 0.47; a *= 0.66; }
    const ad = Math.abs(d), hw = this.half(s);
    if (ad < hw) {
      const c = this.near_.get(Math.floor(s / 32)); if (c) { for (const [s0, s1, d0, d1, up] of c[0]) if (s > s0 - 0.1 && s < s1 + 0.1 && d >= d0 && d <= d1) h += up * smooth(s0 - 0.05, s0 + 0.05, s) * (1 - smooth(s1 - 0.05, s1 + 0.05, s)); for (const [sj, dep] of c[1]) { const u = (s - sj) / 0.16; if (u > -3 && u < 3) h -= dep * Math.exp(-u * u); } }
      const lane = ad - this.off(s); h -= 0.004 * (Math.exp(-(((lane - 0.75) / 0.28) ** 2)) + Math.exp(-(((lane + 0.75) / 0.28) ** 2)));
    } else { const k = smooth(hw, hw + 0.5, ad); h += k * (0.05 * (noise2(s * 0.9, d * 0.9) - 0.5) + 0.028 * (noise2(s * 3.1, d * 3.1) - 0.5)); }
    return h;
  }
  /** For the tyres the margin goes on a little under the rail and the wall: the body meets those first (rail()). */
  beyond(s, d) { return Math.abs(d) > this.half(s) + MARGIN + 1.4; }
  /** How far to the side of the centre line there is room for a camera car. */
  edge(s) { return this.half(s) + 0.2; }
  mu(s, d) {
    const h = this.half(s), a = Math.abs(d), wet = this.at_(s) === TUNNEL ? 0 : this.wet; if (a > h + 0.05) return lerp(0.55, 0.34, wet);
    return lerp(1.02, 0.62, wet) * (Math.abs(a - h + 0.6) < 0.1 ? lerp(0.92, 0.72, wet) : 1);
  }
  /** Where the car's body meets a rail or a wall: how far (x, y) is past it (< 0: free) and the way back, [depth, nx, ny]. guard: see ground.js edges(). */
  rail(x, y, hint) { const q = this.project(x, y, hint, this._r || (this._r = [0, 0])), p = this.at(q[0]), k = q[1] > 0 ? -1 : 1, E = this.guard && this.guard[q[1] > 0 ? 1 : 0][Math.round(q[0]) % this.len]; return [Math.abs(q[1]) - this.half(q[0]) - MARGIN + (E && (E.h > 0.3 || E.in) ? 0.02 : 0.25), -Math.sin(p.th) * k, Math.cos(p.th) * k]; }
}

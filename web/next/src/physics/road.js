// The road as a surface, from a KeiSim town export with a single scenic road: what the tyres roll on, what the road
// mesh is built from and where the terrain starts. KeiSim plan coordinates (x east, y north) with z up.
//
// KeiSim's own road is a flat ribbon. On top of its centre line and height profile (scenic.levels) this adds what a
// real mountain road has and a suspension feels:
//   - a crown (2 %) that turns into superelevation in the bends (up to 6 %, from the curvature)
//   - roughness with the spectrum of a good asphalt road (ISO 8608 class A-B: displacement PSD ~ n^-2)
//   - repair patches with an 8 mm step, and the transverse joints of culverts
import { clamp, fbm2, hash2, lerp, noise2, rng, smooth } from './noise.js';

export class Road {
  constructor(T) {
    this.T = T;
    const r = T.data.roads[0];
    this.hw = r.half_width ?? T.cfg.road_half_width;
    this.laneW = r.lane_width ?? T.cfg.lane_width;
    this.mid = this.laneW / 2;                      // the middle of a lane, from the centre line
    // even 0.5 m samples, smoothed: the export is quantised to 0.1 mm but its headings are not smooth enough for a tyre
    const raw = r.center, cum = [0];
    for (let i = 1; i < raw.length; i++) cum.push(cum[i - 1] + Math.hypot(raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1]));
    const len = cum[cum.length - 1], n = r.even ? raw.length : Math.floor(len / 0.5) + 1;      // even: the points are half a metre apart already
    const px = new Float64Array(n), py = new Float64Array(n);
    for (let i = 0, k = 1; i < n; i++) {
      if (r.even) { px[i] = raw[i][0]; py[i] = raw[i][1]; continue; }
      const s = Math.min(i * 0.5, len);
      while (k < cum.length - 1 && cum[k] < s) k++;
      const t = (s - cum[k - 1]) / (cum[k] - cum[k - 1] || 1e-9);
      px[i] = lerp(raw[k - 1][0], raw[k][0], t); py[i] = lerp(raw[k - 1][1], raw[k][1], t);
    }
    const blur = (a, w) => {
      const o = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0, m = 0;
        for (let k = -w; k <= w; k++) {
          const c = 0.5 + 0.5 * Math.cos(Math.PI * k / (w + 1)), j = i + k;
          const v = j < 0 ? 2 * a[0] - a[Math.min(n - 1, -j)] : j >= n ? 2 * a[n - 1] - a[Math.max(0, 2 * (n - 1) - j)] : a[j];
          s += c * v; m += c;
        }
        o[i] = s / m;
      }
      return o;
    };
    this.n = n; this.ds = 0.5; this.len = (n - 1) * 0.5;
    this.px = blur(px, 6); this.py = blur(py, 6);
    const th = new Float64Array(n), kp = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
      th[i] = Math.atan2(this.py[b] - this.py[a], this.px[b] - this.px[a]);
      if (i) th[i] -= 2 * Math.PI * Math.round((th[i] - th[i - 1]) / (2 * Math.PI));      // (a road that turns round: no jump at +-180 degrees)
    }
    for (let i = 0; i < n; i++) { const a = Math.max(0, i - 2), b = Math.min(n - 1, i + 2); kp[i] = (th[b] - th[a]) / ((b - a) * 0.5); }
    this.th = th; this.kappa = blur(kp, 16);
    // superelevation: left bends (kappa > 0) lift the right edge. bank = slope dz/dd with d to the left
    this.bank = blur(this.kappa.map((k) => -clamp(k * 3.2, -0.06, 0.06)), 24);
    const rnd = rng(T.data.seed + 5);
    // repair patches [s0, s1, d0, d1, lift] and joints [s, depth]
    this.patches = [];
    for (let s = 24; s < this.len - 20; s += 18 + 46 * rnd()) {
      const L = 1.6 + 7 * rnd() * rnd(), w = 0.9 + 1.7 * rnd(), side = rnd() < 0.5 ? -1 : 1, c = side * (0.45 + (this.laneW - w - 0.5) * rnd() + w / 2);
      this.patches.push([s, s + L, c - w / 2, c + w / 2, 0.005 + 0.005 * rnd()]);
    }
    this.joints = [];
    for (let s = 60; s < this.len - 30; s += 70 + 120 * rnd()) this.joints.push([s, 0.006 + 0.006 * rnd()]);
    this.wet = 0;                                   // 0 dry .. 1 standing water (friction and shading)
  }

  /** Centre line at s: {x, y, th, kappa, bank}. */
  at(s) {
    const u = clamp(s / this.ds, 0, this.n - 1.000001), i = Math.floor(u), t = u - i;
    const ex = s < 0 ? s : s > this.len ? s - this.len : 0;     // straight on beyond the ends
    const th = lerp(this.th[i], this.th[i + 1], t);
    return { x: lerp(this.px[i], this.px[i + 1], t) + ex * Math.cos(th), y: lerp(this.py[i], this.py[i + 1], t) + ex * Math.sin(th), th,
      kappa: ex ? 0 : lerp(this.kappa[i], this.kappa[i + 1], t), bank: lerp(this.bank[i], this.bank[i + 1], t) };
  }

  /** Plan point -> [s, d]: arc length and distance to the left of the centre line. hint: an s nearby. */
  project(x, y, hint = null, out = [0, 0]) {
    const { px, py, n, ds } = this;
    let i0 = 0, i1 = n - 2;
    if (hint !== null) { const c = Math.round(hint / ds); i0 = clamp(c - 24, 0, n - 2); i1 = clamp(c + 24, 0, n - 2); }
    let best = Infinity, bi = i0;
    const step = hint === null ? 8 : 1;
    for (let i = i0; i <= i1; i += step) { const dx = x - px[i], dy = y - py[i], q = dx * dx + dy * dy; if (q < best) { best = q; bi = i; } }
    if (step > 1) { const a = Math.max(0, bi - 8), b = Math.min(n - 2, bi + 8); best = Infinity; for (let i = a; i <= b; i++) { const dx = x - px[i], dy = y - py[i], q = dx * dx + dy * dy; if (q < best) { best = q; bi = i; } } }
    // the foot on the smooth curve: project on the tangent, twice (the headings are interpolated)
    let s = bi * ds;
    for (let k = 0; k < 3; k++) { const p = this.at(s); s += clamp((x - p.x) * Math.cos(p.th) + (y - p.y) * Math.sin(p.th), -ds, ds) / Math.max(0.2, 1 - p.kappa * (-(x - p.x) * Math.sin(p.th) + (y - p.y) * Math.cos(p.th))); }
    const p = this.at(s);
    out[0] = s; out[1] = -(x - p.x) * Math.sin(p.th) + (y - p.y) * Math.cos(p.th);
    return out;
  }

  /** Height of the designed surface (no roughness) at plan (x, y) with road coordinates (s, d). */
  design(x, y, s, d) {
    const { bank } = this.at(s), hw = this.hw, a = Math.abs(d);
    const crown = 0.02 * (1 - clamp(Math.abs(bank) / 0.03, 0, 1));
    const c = clamp(d, -hw - 1, hw + 1);
    return this.T.elevation(this.T.origin[1] - y) + bank * c - crown * (Math.min(a, hw + 1) - 0.35 * Math.exp(-a / 0.35));
  }

  /** Roughness [m] at (s, d): ISO 8608-like octaves (amplitude ~ wavelength), patches and joints. */
  rough(s, d) {
    let h = 0, wl = 14, a = 0.0085;
    for (let k = 0; k < 6; k++) { h += a * (noise2(s / wl + 31.7 * k, d / (wl * 0.55) + 7.7 * k) - 0.5); wl *= 0.47; a *= 0.66; }
    const ad = Math.abs(d);
    if (ad < this.hw) {
      for (const [s0, s1, d0, d1, up] of this.patches) {
        if (s < s0 - 0.1 || s > s1 + 0.1 || d < d0 || d > d1) continue;
        h += up * smooth(s0 - 0.05, s0 + 0.05, s) * (1 - smooth(s1 - 0.05, s1 + 0.05, s));
      }
      for (const [sj, dep] of this.joints) { const u = (s - sj) / 0.16; if (u > -3 && u < 3) h -= dep * Math.exp(-u * u); }
      // the wheel tracks are worn in
      const lane = ad - this.mid; h -= 0.004 * (Math.exp(-(((lane - 0.75) / 0.28) ** 2)) + Math.exp(-(((lane + 0.75) / 0.28) ** 2)));
    } else {                                        // the verge: earth, stones and roots
      const k = smooth(this.hw, this.hw + 0.5, ad);
      h += k * (0.05 * (noise2(s * 0.9, d * 0.9) - 0.5) + 0.028 * (noise2(s * 3.1, d * 3.1) - 0.5));
    }
    return h;
  }

  /** Peak friction coefficient of the ground at (s, d). */
  mu(s, d) {
    if (Math.abs(d) > this.hw + 0.05) return lerp(0.55, 0.34, this.wet);
    const paint = Math.abs(d) < 0.09 || Math.abs(Math.abs(d) - this.laneW - 0.125) < 0.08;
    return lerp(1.02, 0.62, this.wet) * (paint ? lerp(0.92, 0.72, this.wet) : 1);
  }

  /** Off the road for good: from here on the ground is the terrain's. */
  beyond(s, d) { return Math.abs(d) > this.hw + 0.9; }

  /** The ground under a tyre at plan (x, y): fills g = {z, nx, ny, nz, s, d, mu}. */
  contact(x, y, hint, g, terrain = null) {
    this.project(x, y, hint, this._sd || (this._sd = [0, 0]));
    const [s, d] = this._sd, e = 0.06, p = this.at(s), es = this.tight ? e / Math.max(0.3, 1 - p.kappa * d) : e;      // es: how far e metres get along the centre line
    const H = (X, Y, S, D) => (terrain && this.beyond(S, D) ? terrain.heightAt(X, Y) : this.design(X, Y, S, D)) + this.rough(S, D);
    const c = Math.cos(p.th), q = Math.sin(p.th);
    const z = H(x, y, s, d), zf = H(x + e * c, y + e * q, s + es, d), zl = H(x - e * q, y + e * c, s, d + e);
    // enveloping: a tyre's patch averages the texture over about 10 cm
    const zb = H(x - e * c, y - e * q, s - es, d);
    const gs = (zf - zb) / (2 * e), gd = (zl - z) / e;
    let nx = -(gs * c - gd * q), ny = -(gs * q + gd * c); const nl = 1 / Math.sqrt(nx * nx + ny * ny + 1);
    g.z = 0.5 * z + 0.25 * (zf + zb); g.nx = nx * nl; g.ny = ny * nl; g.nz = nl; g.s = s; g.d = d; g.mu = this.mu(s, d);
    return g;
  }
}

/** The land beside the road. Cross-sections leave the road along its normal for the first metre and due east / west
 *  after that, so the hillside cannot fold over on the inside of a bend (the idea of KeiView's scenic/land.js). */
export class Terrain {
  constructor(road) { this.road = road; this.T = road.T; this.edge = road.hw + 1.0; }
  /** Plan point and height at arc length s, side (-1 right, 1 left of the road's direction), out metres off the asphalt. */
  point(s, side, out, o = { x: 0, y: 0, z: 0 }) {
    const R = this.road, p = R.at(s), d = side * Math.min(R.hw + out, this.edge);
    // the road runs north: its left is west (-x)
    o.x = p.x - Math.sin(p.th) * d - side * Math.max(0, R.hw + out - this.edge);
    o.y = p.y + Math.cos(p.th) * d;
    o.z = R.design(o.x, o.y, s, side * (R.hw + Math.min(out, 1))) + this.rise(o.x, o.y, s, side, out);
    return o;
  }
  /** How high the land stands above the road's edge. */
  rise(x, y, s, side, out) {
    const a = noise2(s * 0.011 + (side > 0 ? 0 : 50), 3.3), up = side > 0 ? smooth(0.18, 0.5, a) : -0.35 + 1.05 * smooth(0.45, 0.78, a);
    const o = Math.max(0, out - 0.7);
    const b = fbm2(x * 0.045, y * 0.045, 4), c = fbm2(x * 0.31, y * 0.31, 3);
    // a shallow ditch, then a bank (cut) or a gentle fall (fill), then the wooded slope
    let h = -0.02 - 0.17 * Math.exp(-(((out - 1.05) / 0.45) ** 2)) * smooth(0, 0.6, up + 0.3);
    h += up > 0 ? up * (2.7 * smooth(0.6, 4.6, out) + 0.21 * o) : up * 0.55 * o * Math.exp(-o / 60);
    h += smooth(0.6, 5, out) * ((b - 0.5) * 2.1 + (c - 0.5) * 0.55);
    h += smooth(25, 260, out) * (fbm2(x * 0.0042 + 9, y * 0.0042, 5) - (side > 0 ? 0.2 : 0.36)) * (side > 0 ? 210 : 150);
    return h;
  }
  heightAt(x, y) {
    const R = this.road, sd = R.project(x, y, null, [0, 0]), side = sd[1] >= 0 ? 1 : -1;
    if (Math.abs(sd[1]) <= this.edge) return R.design(x, y, sd[0], sd[1]) + (Math.abs(sd[1]) > R.hw ? this.rise(x, y, sd[0], side, Math.abs(sd[1]) - R.hw) : 0);
    // the row whose end point has this northing
    let lo = Math.max(-400, sd[0] - 200), hi = Math.min(R.len + 400, sd[0] + 200);
    const Y = (s) => { const p = R.at(s); return p.y + Math.cos(p.th) * side * this.edge; };
    for (let k = 0; k < 28; k++) { const m = 0.5 * (lo + hi); if (Y(m) < y) lo = m; else hi = m; }
    const s = 0.5 * (lo + hi), p = R.at(s), ex = p.x - Math.sin(p.th) * side * this.edge;
    const out = 1.0 + Math.max(0, side * (ex - x));
    return R.design(ex, y, s, side * this.edge) + this.rise(x, y, s, side, out);
  }
}
export { hash2 };

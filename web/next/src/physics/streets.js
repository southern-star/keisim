// The streets of a KeiSim town as a surface: what physics/road.js is for the single forest road. The export gives the
// outlines of the roads and of the sidewalks; from them come two signed distance fields on a 0.25 m grid over the whole
// town (to the edge of the asphalt and to the edge of the public ground), and everything that needs to know where it
// stands asks those: the tyres, the gutters and kerbs, the walls of the lots, the cameras. The way the car takes is a
// Route (route.js). KeiSim plan coordinates (x east, y north), z up.
import { clamp, lerp, noise2, rng, smooth } from './noise.js';
import { Land } from './land.js';
import { Route } from './route.js';

export const KERB = 0.15, LIP = 0.055, GUTTER = 0.45, LOT = 0.09;      // m: kerb and gutter-lip heights, gutter width, height of the lots

const Q = 2048, SQUARE = 48;      // the fields are kept as 1/2048 m in 16 bits; the box is a whole number of the builder's squares

/** How flat the ground is made at (x, y): 1 along the lines [x0, y0, x1, y1, half width], where people and cars share one level, 0 away from them. */
export function flushAt(lines, x, y) { let f = 0; for (const [ax, ay, bx, by, half] of lines) { const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1e-9, t = ((x - ax) * dx + (y - ay) * dy) / L, over = Math.max(-t, t - L, 0), d = Math.abs((x - ax) * dy - (y - ay) * dx) / L; if (over < 2.5 && d < half + 1.5) f = Math.max(f, smooth(2.5, 0.3, over) * smooth(half + 1.5, half, d)); } return f; }

export class Streets {
  /** data: the town export; fields: {sd, pub} worked out before (by the builder's thread), else they are made here. */
  constructor(data, fields = null) {
    this.data = data; this.org = data.origin; this.town = true; this.hw = 3.75; this.laneW = 3; this.lane = 0; this.wet = 0; this.route = new Route(); this.bank = data.bank || 0; this.land = data.terrain ? new Land(data.terrain) : null;      // data.terrain: the lie of the land, where a town is not flat; data.pads: paved lots beside the sidewalk, level with it; data.bank: m that the land lies lower than the road; data.river {x, half}: a river from north to south, under bridges; data.flush: streets without a kerb (flushAt)
    const [bx0, by0, bx1, by1] = data.bbox, res = this.res = 0.25, m = 24, size = (a, b) => Math.ceil((b - a + 2 * m) / SQUARE) * SQUARE / res; this.x0 = Math.floor(bx0 - m); this.y0 = Math.floor(by0 - m); this.W = size(bx0, bx1); this.H = size(by0, by1); this.box = [this.x0, this.y0, this.x0 + this.W * res, this.y0 + this.H * res];
    if (fields) { this.sd = fields.sd; this.pub = fields.pub; } else this.measure(); this.flat = data.flush ? this.level(data.flush) : null; this.repairs();
  }
  /** flushAt on a grid of half metres: read by every wheel at every step. */
  level(lines) { const s = 0.5, w = Math.ceil(this.W * this.res / s) + 1, h = Math.ceil(this.H * this.res / s) + 1, a = new Float32Array(w * h); for (const l of lines) { const m = l[4] + 4, i0 = Math.max(0, Math.floor((Math.min(l[0], l[2]) - m - this.x0) / s)), i1 = Math.min(w - 1, Math.ceil((Math.max(l[0], l[2]) + m - this.x0) / s)), j0 = Math.max(0, Math.floor((Math.min(l[1], l[3]) - m - this.y0) / s)), j1 = Math.min(h - 1, Math.ceil((Math.max(l[1], l[3]) + m - this.y0) / s)); for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) { const f = flushAt([l], this.x0 + i * s, this.y0 + j * s); if (f > a[j * w + i]) a[j * w + i] = f; } } return { a, w, h, s }; }
  /** 0 where the kerbs are as everywhere, 1 where the street has none. */
  flush(x, y) { const F = this.flat; if (!F) return 0; const u = clamp((x - this.x0) / F.s, 0, F.w - 1.001), v = clamp((y - this.y0) / F.s, 0, F.h - 1.001), i = Math.floor(u), j = Math.floor(v), p = u - i, q = v - j, o = j * F.w + i, a = F.a; return (a[o] * (1 - p) + a[o + 1] * p) * (1 - q) + (a[o + F.w] * (1 - p) + a[o + F.w + 1] * p) * q; }
  /** Where the roads go over the river: the joints at both ends of each bridge [x, y, heading, half width of the road]. */
  spans() {
    const v = this.data.river, out = []; if (!v) return out; for (const r of this.data.roads) for (let i = 1; i < r.center.length; i++) { const a = r.center[i - 1], b = r.center[i]; for (const e of [-1, 1]) { const x = v.x + e * (v.half + 1), t = (x - a[0]) / (b[0] - a[0] || 1e-9); if (t >= 0 && t < 1) out.push([x, a[1] + (b[1] - a[1]) * t, Math.atan2(b[1] - a[1], b[0] - a[0]), r.half_width]); } } return out;
  }
  measure() {
    const { data, res } = this;
    const rings = (list) => list.flatMap((s) => [s.outer, ...s.holes]), road = rings(data.surfaces.road), pads = rings(data.pads || []), walk = [...rings(data.surfaces.sidewalk), ...pads];
    const inR = this.fill(road), inW = this.fill(pads.length ? walk.slice(0, -pads.length) : walk); if (pads.length) this.fill(pads).forEach((v, i) => { if (v) inW[i] = 1; }); this.sd = this.dist(edges(road), inR);
    // the edge of the public ground: the sidewalk's outer edge, and the road's own where it has no sidewalk
    const near = (x, y) => { const i = Math.floor((x - this.x0) / res), j = Math.floor((y - this.y0) / res); return i >= 0 && j >= 0 && i < this.W && j < this.H ? j * this.W + i : -1; }, pub = [];
    const in0 = inR.map((v, i) => v | inW[i]), w = this.W, inP = in0.map((v, i) => v || ((in0[i - 1] && in0[i + 1]) || (in0[i - w] && in0[i + w]) || (in0[i - w - 1] && in0[i + w + 1]) || (in0[i - w + 1] && in0[i + w - 1]) ? 1 : 0));      // hairline gaps between the outlines closed
    for (const [ring, min] of [[walk, 0.35], [road, -1]]) for (const [a, b] of edges(ring)) { const L = Math.hypot(b[0] - a[0], b[1] - a[1]); if (L < 1e-6) continue; const m = Math.ceil(L), u = [-(b[1] - a[1]) / L * 0.36, (b[0] - a[0]) / L * 0.36]; for (let k = 0; k < m; k++) { const p = [lerp(a[0], b[0], k / m), lerp(a[1], b[1], k / m)], q = [lerp(a[0], b[0], (k + 1) / m), lerp(a[1], b[1], (k + 1) / m)], c = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; if (min > 0 && Math.abs(this.roadSd(...c)) < min) continue; const e = near(c[0] + u[0], c[1] + u[1]), f = near(c[0] - u[0], c[1] - u[1]); if (e >= 0 && f >= 0 && inP[e] !== inP[f]) pub.push([p, q]); } }
    this.pub = this.dist(pub, inP);
  }
  repairs() {
    const { data } = this;
    // ---------------------------------------------------------------- repairs: trenches along the pipes and single patches [x, y, yaw, half length, half width]
    const rnd = rng(data.seed + 77); this.patches = []; for (const r of data.roads) { const c = r.center; for (let i = 1; i < c.length; i++) { const L = Math.hypot(c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]), th = Math.atan2(c[i][1] - c[i - 1][1], c[i][0] - c[i - 1][0]); if (L < 5) continue; const at = (s, d) => [c[i - 1][0] + Math.cos(th) * s - Math.sin(th) * d, c[i - 1][1] + Math.sin(th) * s + Math.cos(th) * d];
      if (!this.inside(...at(L / 2, 0), 4)) continue; const lim = r.half_width - 1.1; let s = 2 + 9 * rnd(); while (s < L - 3) { const k = rnd(), l = k < 0.35 ? 6 + 22 * rnd() : 0.8 + 2.2 * rnd(), w = k < 0.35 ? 0.35 + 0.2 * rnd() : 0.4 + 0.7 * rnd(), across = k > 0.8, e = Math.min(L - 1, s + l); const d = (rnd() * 2 - 1) * Math.max(0, lim - w); const [x, y] = at((s + e) / 2, across ? 0 : d); if (across) this.patches.push([x, y, th + Math.PI / 2, lim + 0.3, 0.32 + 0.12 * rnd()]); else this.patches.push([x, y, th, (e - s) / 2, w]); s = e + 3 + 16 * rnd(); } } }
    this.patchCells = new Map(); this.patches.forEach((p) => { const R = Math.hypot(p[3], p[4]) + 0.2; for (let i = Math.floor((p[0] - R) / 8); i <= Math.floor((p[0] + R) / 8); i++) for (let j = Math.floor((p[1] - R) / 8); j <= Math.floor((p[1] + R) / 8); j++) { const k = i * 4096 + j; if (!this.patchCells.has(k)) this.patchCells.set(k, []); this.patchCells.get(k).push(p); } });
    this.joints = this.spans(); const wet = (x) => data.river && Math.abs(x - data.river.x) < data.river.half + 3;
    // iron covers in the road [x, y, radius]
    this.covers = []; for (const r of data.roads) { const c = r.center, L = r.length; let acc = 6 + 10 * rnd(); for (let i = 1, s = 0; i < c.length; i++) { const l = Math.hypot(c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]); while (acc < s + l && acc < L - 2) { const t = (acc - s) / l, th = Math.atan2(c[i][1] - c[i - 1][1], c[i][0] - c[i - 1][0]), d = (rnd() - 0.5) * 2 * Math.max(0.2, r.half_width - 1.6), x = lerp(c[i - 1][0], c[i][0], t) - Math.sin(th) * d, y = lerp(c[i - 1][1], c[i][1], t) + Math.cos(th) * d; if (this.inside(x, y, 6) && !wet(x)) this.covers.push([x, y, rnd() < 0.62 ? 0.31 : 0.16, rnd() * 6.28, rnd()]); acc += 9 + 18 * rnd(); } s += l; } }
    this.coverCells = new Map(); this.covers.forEach((c) => { for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const k = (Math.floor((c[0] - 0.4) / 4) + i) * 4096 + Math.floor((c[1] - 0.4) / 4) + j; if (!this.coverCells.has(k)) this.coverCells.set(k, []); this.coverCells.get(k).push(c); } });
  }

  inside(x, y, pad = 0) { return x > this.box[0] + pad && y > this.box[1] + pad && x < this.box[2] - pad && y < this.box[3] - pad; }
  /** Cells whose centre is inside the rings (even-odd). */
  fill(rings) {
    const { W, H, res } = this, out = new Uint8Array(W * H), rows = Array.from({ length: H }, () => []);
    for (const [a, b] of edges(rings)) { if (a[1] === b[1]) continue; const [p, q] = a[1] < b[1] ? [a, b] : [b, a], j0 = Math.max(0, Math.ceil((p[1] - this.y0) / res - 0.5)), j1 = Math.min(H - 1, Math.ceil((q[1] - this.y0) / res - 0.5) - 1); for (let j = j0; j <= j1; j++) { const y = this.y0 + (j + 0.5) * res; rows[j].push(p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1])); } }
    rows.forEach((r, j) => { r.sort((a, b) => a - b); for (let k = 0; k + 1 < r.length; k += 2) { const i0 = Math.max(0, Math.ceil((r[k] - this.x0) / res - 0.5)), i1 = Math.min(W - 1, Math.ceil((r[k + 1] - this.x0) / res - 0.5) - 1); if (i1 >= i0) out.fill(1, j * W + i0, j * W + i1 + 1); } });
    return out;
  }
  /** Signed distance (m, + inside) to the edges, exact within 9 m. */
  dist(list, inside, reach = 9) {
    const { W, H, res } = this, D = new Float32Array(W * H).fill(reach * reach);
    for (const [a, b] of list) {
      const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1e-9, n = Math.max(1, Math.ceil(Math.sqrt(L2) / 12));
      for (let k = 0; k < n; k++) {      // long edges piece by piece: smaller boxes to visit
        const ax = a[0] + dx * k / n, ay = a[1] + dy * k / n, bx = a[0] + dx * (k + 1) / n, by = a[1] + dy * (k + 1) / n, i0 = Math.max(0, Math.floor((Math.min(ax, bx) - reach - this.x0) / res)), i1 = Math.min(W - 1, Math.ceil((Math.max(ax, bx) + reach - this.x0) / res)), j0 = Math.max(0, Math.floor((Math.min(ay, by) - reach - this.y0) / res)), j1 = Math.min(H - 1, Math.ceil((Math.max(ay, by) + reach - this.y0) / res));
        for (let j = j0; j <= j1; j++) { const y = this.y0 + (j + 0.5) * res - a[1]; for (let i = i0, o = j * W + i0; i <= i1; i++, o++) { const x = this.x0 + (i + 0.5) * res - a[0]; let t = (x * dx + y * dy) / L2; t = t < 0 ? 0 : t > 1 ? 1 : t; const ex = x - dx * t, ey = y - dy * t, q = ex * ex + ey * ey; if (q < D[o]) D[o] = q; } }
      }
    }
    const o = new Int16Array(D.length); for (let i = 0; i < D.length; i++) o[i] = Math.round((inside[i] ? Q : -Q) * Math.sqrt(D[i])); return o;
  }
  sample(F, x, y) { const { W, H, res } = this, u = clamp((x - this.x0) / res - 0.5, 0, W - 1.001), v = clamp((y - this.y0) / res - 0.5, 0, H - 1.001), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, o = j * W + i; return ((F[o] * (1 - a) + F[o + 1] * a) * (1 - b) + (F[o + W] * (1 - a) + F[o + W + 1] * a) * b) / Q; }
  /** m to the edge of the asphalt (+ on it), m to the edge of the public ground (+ on it). */
  roadSd(x, y) { return this.sample(this.sd, x, y); }
  pubSd(x, y) { return this.sample(this.pub, x, y); }
  grad(F, x, y) { const e = 0.3, a = this.sample(F, x + e, y) - this.sample(F, x - e, y), b = this.sample(F, x, y + e) - this.sample(F, x, y - e), l = Math.hypot(a, b) || 1; return [a / l, b / l]; }

  /** Both fields as half floats, interleaved: the shaders' texture. */
  halves() { const T = new Uint16Array(65536), f = new Float32Array(1), u = new Uint32Array(f.buffer); for (let i = 0; i < 65536; i++) { f[0] = (i - 32768) / Q; const x = u[0], e = ((x >> 23) & 255) - 112; T[i] = e > 0 ? ((x >> 16) & 0x8000) | (((e << 10) | ((x >> 13) & 1023)) + ((x >> 12) & 1)) : 0; } const { sd, pub } = this, o = new Uint16Array(sd.length * 2); for (let i = 0; i < sd.length; i++) { o[2 * i] = T[sd[i] + 32768]; o[2 * i + 1] = T[pub[i] + 32768]; } return o; }

  // ------------------------------------------------------------------ the route as a road
  gap(a, b) { return a - b; }
  at(s) { return this.route.at(s); }
  project(x, y, hint = null, out = [0, 0]) { return this.route.project(x, y, hint, out); }
  /** Distance d (left +) from the route to the edge of the asphalt on that side at s. */
  edge(s, side) { const p = this.at(s); let d = 0; for (; d < 12; d += 0.2) if (this.roadSd(p.x - Math.sin(p.th) * side * d, p.y + Math.cos(p.th) * side * d) < 0.2) break; return d; }

  // ------------------------------------------------------------------ the surface
  /** Height of the designed ground at plan (x, y): asphalt at 0, the gutter's fall, the lip or the kerb, the lots. */
  design(x, y) { return this.flat ? this.relief(x, y) * (1 - this.flush(x, y)) : this.relief(x, y); }
  relief(x, y) {
    const r = this.roadSd(x, y); if (r > GUTTER) return 0; if (r > 0.02) return -0.022 * (GUTTER - r) / GUTTER;
    const p = this.pubSd(x, y), top = p > r + 0.5 ? KERB : LIP, up = smooth(0.02, -0.05, r); if (p > 0 || r > -0.12) return lerp(-0.022, top, up); if (this.bank) return lerp(top - 0.03 * smooth(0, -0.3, p), -this.bank, smooth(-0.55, -2.0, p)); return lerp(top, LOT, smooth(0, -0.4, p));
  }
  /** Height of the ground: design() on the lie of the land. */
  heightAt(x, y) { return this.land ? this.land.at(x, y) + this.design(x, y) : this.design(x, y); }
  /** Roughness [m]: an old town road, patched and sagging a little more than the forest's. (s, d) are any plane coordinates. */
  rough(s, d) { let h = 0, wl = 11, a = 0.0105; for (let k = 0; k < 6; k++) { h += a * (noise2(s / wl + 31.7 * k, d / (wl * 0.7) + 7.7 * k) - 0.5); wl *= 0.47; a *= 0.67; } return h; }
  bumps(x, y) {
    let h = this.rough(x, y); const c = this.patchCells.get(Math.floor(x / 8) * 4096 + Math.floor(y / 8)); if (c) for (const p of c) { const u = (x - p[0]) * Math.cos(p[2]) + (y - p[1]) * Math.sin(p[2]), v = -(x - p[0]) * Math.sin(p[2]) + (y - p[1]) * Math.cos(p[2]), e = Math.min(p[3] - Math.abs(u), p[4] - Math.abs(v)); if (e > -0.03) h += 0.007 * smooth(-0.03, 0.03, e); }
    const q = this.coverCells.get(Math.floor(x / 4) * 4096 + Math.floor(y / 4)); if (q) for (const m of q) { const e = m[2] - Math.hypot(x - m[0], y - m[1]); if (e > -0.05) h -= 0.009 * smooth(-0.05, 0.02, e); }
    // a bridge: steel joints with a gap between them, and the bank behind them has settled a little
    if (this.joints.length && Math.abs(x - this.data.river.x) < this.data.river.half + 10) for (const j of this.joints) { const dx = x - j[0], dy = y - j[1]; if (dx * dx + dy * dy > 260) continue; const u = Math.abs(dx * Math.cos(j[2]) + dy * Math.sin(j[2])), out = (Math.abs(x - this.data.river.x) - this.data.river.half - 1) / Math.max(0.5, Math.abs(Math.cos(j[2]))); h += 0.006 * smooth(0.15, 0.10, u) - 0.018 * smooth(0.05, 0.02, u); if (out > 0) h -= 0.020 * smooth(0.1, 0.7, out) * smooth(8, 1, out); }
    return h;
  }
  mu(x, y) { const r = this.roadSd(x, y); return r < 0 ? lerp(0.6, 0.4, this.wet) : lerp(0.98, 0.6, this.wet); }
  off(g) { return g.off; }
  contact(x, y, hint, g) {
    const e = 0.06, H = (X, Y) => this.heightAt(X, Y) + this.bumps(X, Y), z = H(x, y), a = H(x + e, y), b = H(x - e, y), c = H(x, y + e), d = H(x, y - e), nx = -(a - b) / (2 * e), ny = -(c - d) / (2 * e), l = 1 / Math.sqrt(nx * nx + ny * ny + 1);
    g.z = 0.4 * z + 0.15 * (a + b + c + d); g.nx = nx * l; g.ny = ny * l; g.nz = l; g.s = this.route.s; g.d = 0; g.mu = this.mu(x, y); g.off = this.roadSd(x, y) < -0.1; return g;
  }
  /** Contour lines of a field at a level, each an ordered polyline [[x, y], ...] with the higher side on its left. */
  contours(F, at, step = 1) {
    const level = at * Q;
    const { W, H, res } = this, next = new Map(), pt = (i, j, k, l) => { const a = F[j * W + i] - level, b = F[l * W + k] - level, t = a / (a - b); return [this.x0 + (i + 0.5 + (k - i) * t) * res, this.y0 + (j + 0.5 + (l - j) * t) * res]; }, id = (i, j, h) => (j * W + i) * 2 + h;      // a crossing on the edge from (i, j) to the right (0) or up (1)
    const P = new Map(), put = (k, f) => { if (!P.has(k)) P.set(k, f()); return k; };
    for (let j = 0; j < H - 1; j++) for (let i = 0; i < W - 1; i++) {
      const o = j * W + i, a = F[o] >= level, b = F[o + 1] >= level, c = F[o + W + 1] >= level, d = F[o + W] >= level; const m = a | b << 1 | c << 2 | d << 3; if (m === 0 || m === 15) continue;
      const S = () => put(id(i, j, 0), () => pt(i, j, i + 1, j)), E = () => put(id(i + 1, j, 1), () => pt(i + 1, j, i + 1, j + 1)), N = () => put(id(i, j + 1, 0), () => pt(i, j + 1, i + 1, j + 1)), Q = () => put(id(i, j, 1), () => pt(i, j, i, j + 1)), go = (p, q) => next.set(p, q);
      if (m === 1) go(S(), Q()); else if (m === 2) go(E(), S()); else if (m === 3) go(E(), Q()); else if (m === 4) go(N(), E()); else if (m === 6) go(N(), S()); else if (m === 7) go(N(), Q()); else if (m === 8) go(Q(), N()); else if (m === 9) go(S(), N()); else if (m === 11) go(E(), N()); else if (m === 12) go(Q(), E()); else if (m === 13) go(S(), E()); else if (m === 14) go(Q(), S()); else if (m === 5) { go(S(), Q()); go(N(), E()); } else { go(E(), S()); go(Q(), N()); }
    }
    const out = [], has = new Set(next.values()), used = new Set(), walkFrom = (k0) => { const l = []; let k = k0; while (k !== undefined && !used.has(k)) { used.add(k); l.push(P.get(k)); k = next.get(k); } return [l, k === k0]; };
    for (const k of next.keys()) if (!has.has(k)) out.push(walkFrom(k)); for (const k of next.keys()) if (!used.has(k)) out.push(walkFrom(k));
    return out.map(([l, closed]) => { if (closed) l.push(l[0]); return resample(l, step, closed); }).filter((c) => c.pts.length > 2);
  }
}
/** Even steps along a polyline: {pts, len, closed, step}. */
export function resample(l, step, closed = false) { const cum = [0]; for (let i = 1; i < l.length; i++) cum.push(cum[i - 1] + Math.hypot(l[i][0] - l[i - 1][0], l[i][1] - l[i - 1][1])); const len = cum.at(-1), n = Math.max(1, Math.round(len / step)), pts = []; for (let i = 0, k = 1; i <= n; i++) { const s = len * i / n; while (k < cum.length - 1 && cum[k] < s) k++; const t = clamp((s - cum[k - 1]) / (cum[k] - cum[k - 1] || 1e-9), 0, 1); pts.push([lerp(l[k - 1][0], l[k][0], t), lerp(l[k - 1][1], l[k][1], t)]); } return { pts, len, closed, step: len / n }; }
const edges = (rings) => rings.flatMap((r) => r.map((p, i) => [p, r[(i + 1) % r.length]]));

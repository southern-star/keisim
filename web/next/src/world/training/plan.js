// What stands where in the training town, made up from a number (plain figures, plan coordinates): the tall narrow houses of
// the avenue, of the street of bars and of the streets between, wall to wall along the pavement; behind them and everywhere
// else the houses, walls and poles of town/layout.js. Another number is another town on the same streets.
import { rng } from '../../physics/noise.js';
import { frontRot, layout } from '../town/layout.js';

/** Streets built up with city houses: how wide and deep a plot is, how many storeys, how often one stays open; main: shops and offices of an avenue. */
const PLOTS = {
  avenue: { w: [9, 19], d: [13, 20], n: [5, 12], open: 0.02, main: true },
  dining: { w: [4.6, 8.6], d: [9, 13], n: [3, 7], open: 0.015 },
  bars: { w: [4.6, 8], d: [8, 11], n: [2, 5], open: 0.03 },
  cross: { w: [7, 14], d: [11, 16], n: [3, 9], open: 0.05 },
  school: { w: [6, 11], d: [9, 13], n: [2, 5], open: 0.35, only: [0, 1] },      // only: of its pieces these; further on people live
  west: { w: [6, 11], d: [9, 13], n: [2, 5], open: 0.35, only: [0] },
};
const box = (b, m = 0) => { const c = Math.cos(b.yaw), s = Math.sin(b.yaw), u = b.l / 2 + m, v = b.w / 2 + m; return [[-u, -v], [u, -v], [u, v], [-u, v]].map(([p, q]) => [b.x + c * p - s * q, b.y + s * p + c * q]); };
export const apart = (A, B) => { for (const [P, Q] of [[A, B], [B, A]]) for (let i = 0; i < P.length; i++) { const a = P[i], c = P[(i + 1) % P.length], nx = c[1] - a[1], ny = a[0] - c[0], pr = (r) => r.map((p) => p[0] * nx + p[1] * ny), x = pr(P), y = pr(Q); if (Math.max(...x) <= Math.min(...y) + 1e-6 || Math.max(...y) <= Math.min(...x) + 1e-6) return true; } return false; };

/** A line by its length: at(s) is the place and the heading; before and after its ends it goes on straight. */
export class Way {
  constructor(p) { this.p = p; this.s = [0]; for (let i = 1; i < p.length; i++) this.s.push(this.s[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1])); this.len = this.s.at(-1); }
  at(s, d = 0) { const { p } = this; let i = 1; while (i < p.length - 1 && this.s[i] < s) i++; const a = p[i - 1], b = p[i], l = this.s[i] - this.s[i - 1] || 1, t = (s - this.s[i - 1]) / l, th = Math.atan2(b[1] - a[1], b[0] - a[0]); return [a[0] + (b[0] - a[0]) * t - Math.sin(th) * d, a[1] + (b[1] - a[1]) * t + Math.cos(th) * d, th]; }
}

/** The city houses: [{x, y, yaw (along the street), l, w (depth), h, floors, street, main, side}], fronts towards their street. */
function city(data, S, seed) {
  const r = rng(seed * 7919 + 11), out = [], cells = new Map(), key = (x, y) => `${Math.floor(x / 32)},${Math.floor(y / 32)}`, near = (x, y) => { const o = [], i = Math.floor(x / 32), j = Math.floor(y / 32); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) o.push(...(cells.get(`${i + a},${j + b}`) || [])); return o; }, uni = ([a, b]) => a + (b - a) * r();
  const free = (b) => { const n = Math.ceil(b.l / 0.9), m = Math.ceil(b.w / 0.9), c = Math.cos(b.yaw), s = Math.sin(b.yaw); for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++) { const u = (i / n - 0.5) * b.l, v = (j / m - 0.5) * b.w; if (S.pubSd(b.x + c * u - s * v, b.y + s * u + c * v) > -0.06) return false; } const B = box(b, -0.03); return near(b.x, b.y).every((o) => apart(B, o.box)); };
  for (const street in PLOTS) { const P = PLOTS[street]; data.streets[street].forEach((id, piece) => {
    if (P.only && !P.only.includes(piece)) return; const R = data.roads[id], W = new Way(R.center);
    for (const side of [1, -1]) for (let s = -16; s < W.len + 16;) {
      if (s > 6 && s < W.len - 14 && r() < P.open) { s += 5 + 7 * r(); continue; } let got = null; const w0 = uni(P.w), d0 = uni(P.d);
      for (const [kw, kd] of [[1, 1], [0.75, 0.8], [0.55, 0.62], [0.42, 0.5]]) { const w = w0 * kw, d = d0 * kd; if (w < 3.6 || d < 4.6) break; for (const back of [0.12, 0.5, 1.1, 2.0]) { const a = W.at(s + 0.1, side * (R.walk_outer + back)), c = W.at(s + w, side * (R.walk_outer + back)), th = Math.atan2(c[1] - a[1], c[0] - a[0]), l = Math.hypot(c[0] - a[0], c[1] - a[1]) - 0.14, b = { x: (a[0] + c[0]) / 2 - Math.sin(th) * side * d / 2, y: (a[1] + c[1]) / 2 + Math.cos(th) * side * d / 2, yaw: th, l, w: d }; if (l > 3.2 && free(b)) { got = b; got.s = w; break; } } if (got) break; }
      if (!got) { s += 0.8; continue; }
      const f = Math.max(2, Math.round(P.n[0] + (P.n[1] - P.n[0]) * r() * (0.55 + 0.45 * r()) * Math.min(1, got.l / P.w[0] * 0.9))); Object.assign(got, { floors: f, h: 4.3 + (f - 1) * (P.main ? 3.75 : 3.25) + 0.9, street, main: !!P.main, side, box: box(got) }); out.push(got); const k = key(got.x, got.y); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(got); s += got.s + (r() < 0.12 ? 0.7 : 0);
    } }); }
  return out;
}

/** The outline of a house as ginza/blocks.js body() and ginza/front.js read it. */
function block(b, id, S, near) {
  const q = box(b), sides = q.map((a, i) => { const c = q[(i + 1) % 4], dx = c[0] - a[0], dy = c[1] - a[1], L = Math.hypot(dx, dy), nx = dy / L, ny = -dx / L; let front = false; for (let d = 0.3; d < 6 && !front; d += 0.4) { const x = (a[0] + c[0]) / 2 + nx * d, y = (a[1] + c[1]) / 2 + ny * d; if (S.pubSd(x, y) > 0) front = true; } return { i, a, c, L, ux: dx / L, uy: dy / L, nx, ny, h: b.h, other: 0, front }; });
  // the wall of a neighbour close by hides the side as high as that one stands
  for (const s of sides) if (!s.front) { const hs = [0.15, 0.5, 0.85].map((t) => { const x = s.a[0] + s.ux * s.L * t + s.nx * 0.5, y = s.a[1] + s.uy * s.L * t + s.ny * 0.5, o = near.find((o) => { if (o === b) return false; const c = Math.cos(o.yaw), e = Math.sin(o.yaw), u = (x - o.x) * c + (y - o.y) * e, v = -(x - o.x) * e + (y - o.y) * c; return Math.abs(u) < o.l / 2 && Math.abs(v) < o.w / 2; }); return o ? o.h : 0; }); s.other = Math.min(...hs); }
  const r = rng(id * 53 + 3), c = Math.cos(b.yaw), s = Math.sin(b.yaw), k = 0.16 + 0.14 * r(), o = (r() - 0.5) * b.l * 0.4, up = 2.4 + r(), hut = [[-k, -0.25], [k, -0.25], [k, 0.22], [-k, 0.22]].map(([u, v]) => [b.x + c * (u * b.l + o) - s * v * b.w, b.y + s * (u * b.l + o) + c * v * b.w]);
  return { id, h: b.h, floors: b.floors, sides, roofs: b.floors > 3 && b.l > 5 ? [{ z: b.h + up, p: hut, low: [b.h, b.h, b.h, b.h] }] : [], ring: q, x: b.x, y: b.y, R: Math.hypot(b.l, b.w) / 2, area: b.l * b.w, street: b.street, main: b.main, box: b };
}

/** The whole town: {blocks (city houses), homes: town/layout.js without them}. */
export function plan(data, S, seed) {
  const list = city(data, S, seed), all = list.map((b, i) => block(b, 900 + i + (seed % 97) * 1000, S, list.filter((o) => Math.hypot(o.x - b.x, o.y - b.y) < 32)));
  const lot = (p) => { const dx = Math.cos(p.face), dy = Math.sin(p.face); return box({ x: p.fx - dx * p.d / 2, y: p.fy - dy * p.d / 2, yaw: Math.atan2(dx, -dy), l: p.w, w: p.d }); }, parcels = data.parcels.filter((p) => { const B = lot(p), x = B[0][0], y = B[0][1]; return list.every((b) => Math.hypot(b.x - x, b.y - y) > 45 || apart(B, b.box)); });
  // no poles along the avenue and through the street of bars: their lines lie under the ground
  const bare = new Set([...data.streets.avenue, ...data.streets.dining]), roads = data.roads.filter((R) => !bare.has(R.id)), homes = layout({ ...data, roads, parcels, buildings: list.map((b) => ({ x: b.x, y: b.y, yaw: b.yaw, l: b.l, w: b.w, h: b.h })) }, S, seed + 5);
  homes.houses.forEach((h, i) => { h.city = i < list.length; }); homes.fronts = homes.fronts.filter((f) => !(f.h && f.h.city)); homes.drops = homes.drops.filter(([, h]) => !h.city);
  // people let their house be seen where a shop's neighbour is; a wall of wire netting in the city, no hedge
  for (const f of homes.fronts) if (!f.h && !f.lot && f.kind !== 'none') { const p = f.pts[f.pts.length >> 1]; if (list.some((b) => Math.hypot(b.x - p[0], b.y - p[1]) < 16)) f.kind = 'net'; }
  fill(data, homes, seed); return { blocks: all, homes };
}

/** The inside of the blocks and what lies around the town: houses that are only seen over others, in plain form. */
function fill(data, homes, seed) {
  const r = rng(seed * 577 + 5), cells = new Map(), key = (x, y) => `${Math.floor(x / 24)},${Math.floor(y / 24)}`, put = (B) => { const x = (B[0][0] + B[2][0]) / 2, y = (B[0][1] + B[2][1]) / 2, k = key(x, y); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(B); }, near = (x, y) => { const o = []; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) o.push(...(cells.get(key(x + a * 24, y + b * 24)) || [])); return o; };
  for (const h of homes.houses) put(h.box); for (const q of homes.lots) put(q.box); const segs = data.roads.flatMap((R) => R.center.slice(1).map((b, i) => [...R.center[i], ...b, R.walk_outer])), id0 = 1 + Math.max(...homes.houses.map((h) => h.id));
  const [x0, y0, x1, y1] = data.bbox, E = 70; let n = 0; for (let y = y0 - E; y < y1 + E; y += 10.5) for (let x = x0 - E; x < x1 + E; x += 11) {
    const X = x + 3 * r(), Y = y + 3 * r(), l = 6.6 + 2.6 * r(), t = 6.4 + 2.2 * r(), tall = r() < 0.05, q = r(); let m = 1e9, th = 0; for (const [ax, ay, bx, by, w] of segs) { const dx = bx - ax, dy = by - ay, k = Math.max(0, Math.min(1, ((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy))), d = Math.hypot(X - ax - dx * k, Y - ay - dy * k) - w; if (d < m) { m = d; th = Math.atan2(dy, dx); } }
    if (m < 9 || r() < 0.10) continue; const yaw = th + (q < 0.25 ? 0 : q < 0.5 ? Math.PI : q < 0.75 ? Math.PI / 2 : -Math.PI / 2), b = { x: X, y: Y, yaw, l, w: t }; if (!near(X, Y).every((o) => apart(box(b, 0.4), o))) continue; const fx = Math.sin(yaw), fy = -Math.cos(yaw); put(box(b)); homes.houses.push({ id: id0 + n++, x: X, y: Y, yaw, l, t, w: l, d: t, h: tall ? 9.8 + 6 * r() : 6.2 + 1.6 * r(), rot: frontRot(fx, fy), fx, fy, box: box(b), inner: true });
  }
}

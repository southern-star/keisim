// What stands beside the bypass and across the fields: lamps, the blue guide signs, limits, delineators, guard rails,
// name plates at the signals, the irrigation canal, pylons, and cars as seen from far away. Kit geometry only (bricks.js).
import { rng } from '../../physics/noise.js';
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { ATLAS } from './atlas.js';
import { CANAL } from './plan.js';
import { panel } from './shops.js';

const GALV = [0.56, 0.57, 0.57], WHITE = [0.74, 0.74, 0.72], metal = (K, c = GALV, s = 0.4) => K.mat(M.metal, c, s, 0, 0.7, 0);
const disc = (K, x, y, z, r, name, n = 28) => { const [a, b, c, d] = ATLAS[name], P = [], U = []; for (let i = 0; i < n; i++) { const t = i / n * 6.2832; P.push([x + r * Math.cos(t), y + r * Math.sin(t), z]); U.push([a + (c - a) * (0.5 + 0.5 * Math.cos(t)), b + (d - b) * (0.5 + 0.5 * Math.sin(t))]); } K.mat(M.print, [1, 1, 1], 0.3); K.poly(P, U); metal(K, [0.5, 0.5, 0.49]); K.poly(P.map((p) => [p[0], p[1], z - 0.012]).reverse()); };

/** A street lamp: a tapering steel pole and an arm over the road. */
export function lamp(K, l, P3, g) {
  const [X, Z] = P3(l.x, l.y); K.at(X, 0, Z, frontRot(l.nx, l.ny)); metal(K, GALV, 0.3); K.rod([0, g, 0], [0, g + 0.5, 0], 0.11, undefined, 12, true); K.rod([0, g + 0.5, 0], [0, 8.9, 0], 0.085, 0.055, 12); let p = [0, 8.9, 0]; for (const [y, z] of [[9.35, 0.18], [9.62, 0.55], [9.74, 1.1], [9.80, 1.9]]) { K.rod(p, [0, y, z], 0.052, 0.045, 10); p = [0, y, z]; }
  metal(K, [0.62, 0.63, 0.63]); K.box(-0.15, 0.15, 9.74, 9.84, 1.85, 2.65, 'fblrtd'); K.mat(M.lamp, [1, 0.96, 0.86], 0.3, 0.30, 0, 1); K.poly([[-0.12, 9.735, 2.0], [0.12, 9.735, 2.0], [0.12, 9.735, 2.6], [-0.12, 9.735, 2.6]]); K.mat(M.print, [1, 1, 1], 0.2);
}
/** Signs: s.th is the way the drivers go who read them. */
export function sign(K, s, P3, ground) {
  const [X, Z] = P3(s.x, s.y), g = ground(s.x, s.y); K.at(X, 0, Z, frontRot(-Math.cos(s.th), -Math.sin(s.th)));
  if (s.kind === 'guide') { metal(K, GALV, 0.5); K.rod([0, g - 0.1, 0], [0, 7.35, 0], 0.15, 0.12, 14, true); const w = 3.4, h = 2.44, x = 3.3, y = 4.95; for (const e of [y + 0.45, y + h - 0.45]) K.rod([0, e, 0], [x + w / 2 - 0.2, e, 0], 0.07, undefined, 10, true); metal(K, [0.45, 0.45, 0.44]); K.box(x - w / 2, x + w / 2, y, y + h, 0.07, 0.11, 'blrtd'); panel(K, x, y, 0.112, w, h, s.name, 0.05); K.mat(M.concrete, [0.6, 0.6, 0.58], 0.3); K.box(-0.35, 0.35, g - 0.1, g + 0.14, -0.35, 0.35, 'fblrt'); }
  else if (s.kind === 'limit' || s.kind === 'route') { metal(K, WHITE); K.rod([0, g - 0.1, 0], [0, 2.75, 0], 0.03, undefined, 10, true); if (s.kind === 'limit') disc(K, 0, 2.42, 0.045, 0.31, s.name || 'limit'); else panel(K, 0, 2.1, 0.045, 0.62, 0.62, 'route'); }
  else if (s.kind === 'post') { K.mat(M.plastic, [0.76, 0.76, 0.75], 0.3); K.rod([0, g - 0.1, 0], [0, g + 0.84, 0], 0.036, undefined, 9, true); K.mat(M.plastic, s.off > 0 ? [0.80, 0.30, 0.02] : [0.8, 0.8, 0.78], 0.2); K.rod([0, g + 0.72, 0], [0, g + 0.72, 0.045], 0.04, undefined, 12, true); }
  else if (s.kind === 'bend') { metal(K, WHITE); K.rod([0, -0.4, 0], [0, 1.65, 0], 0.028, undefined, 8, true); panel(K, 0, 0.95, 0.035, 0.45, 0.66, 'bend'); metal(K, [0.5, 0.5, 0.49]); K.box(-0.225, 0.225, 0.95, 1.61, 0.015, 0.03, 'blrtd'); }
}
/** Name plates of the junctions, on the arms of the signals. */
export function plates(K, signals, P3) { for (const s of signals) { if (!(`j${s.junction}` in ATLAS)) continue; const f = 0.42, x = s.pole[0] + (s.head[0] - s.pole[0]) * f, y = s.pole[1] + (s.head[1] - s.pole[1]) * f, [X, Z] = P3(x, y); K.at(X, 0, Z, frontRot(Math.cos(s.yaw), Math.sin(s.yaw))); const h = s.z + 0.27; metal(K, [0.5, 0.5, 0.49]); K.box(-0.95, 0.95, h, h + 0.38, 0.07, 0.10, 'blrtd'); panel(K, 0, h, 0.102, 1.9, 0.38, `j${s.junction}`, 0.04); } }

/** A guard rail of two pipes along a line of plan points 2 m apart. */
export function rail(kit, pts, P3, ground) { pts.forEach((p, i) => { const K = kit(...p), [X, Z] = P3(...p), g = ground(...p), q = pts[i + 1]; K.at(X, 0, Z, 0); K.mat(M.paint, [0.72, 0.71, 0.67], 0.3); K.rod([0, g - 0.4, 0], [0, g + 0.82, 0], 0.057, undefined, 10, true); if (!q) return; const [A, B] = P3(...q), e = ground(...q); for (const h of [0.42, 0.72]) K.rod([0, g + h, 0], [A - X, e + h, B - Z], 0.043, undefined, 9); }); }

/** The canal: a concrete channel from north to south that dives under every road. Returns its water as [x0, y0, x1, y1] strips. */
export function canal(kit, S, P3) {
  const water = [], h = CANAL.half, w = 0.2, top = -0.60, bed = -1.75, step = 4; for (const side of [1, -1]) { let from = null; for (let y = 14; y <= 560; y += step) { const free = [0, -h - 1, h + 1].every((e) => !S.inside(CANAL.x + e, side * y, 9) || S.pubSd(CANAL.x + e, side * y) < -2.35) && y < 560; if (free && from === null) from = y; if (free || from === null) continue; const a = from, b = y; from = null; for (let q = a; q < b; q += 48) { const e = Math.min(b, q + 48), y0 = Math.min(side * q, side * e), y1 = Math.max(side * q, side * e), K = kit(CANAL.x, (y0 + y1) / 2), [X, Z] = P3(CANAL.x, y0), L = y1 - y0; K.at(X, 0, Z, 0); K.mat(M.concrete, [0.56, 0.56, 0.53], 0.4); for (const s of [-1, 1]) { const i = s * h, o = s * (h + w); K.poly(s > 0 ? [[i, bed, 0], [i, bed, -L], [i, top, -L], [i, top, 0]] : [[i, bed, -L], [i, bed, 0], [i, top, 0], [i, top, -L]]); K.poly(s > 0 ? [[i, top, 0], [o, top, 0], [o, top, -L], [i, top, -L]] : [[o, top, 0], [i, top, 0], [i, top, -L], [o, top, -L]]); } K.poly([[-h, bed, 0], [h, bed, 0], [h, bed, -L], [-h, bed, -L]]); for (let t = 6; t < L; t += 12) K.box(-h, h, top - 0.16, top - 0.02, -t - 0.08, -t + 0.08, 'fbtd'); water.push([CANAL.x - h, y0, CANAL.x + h, y1]); }
      for (const [y, f] of [[a, -1], [b - 0, 1]]) { const K = kit(CANAL.x, side * y), [X, Z] = P3(CANAL.x, side * y); void f; K.at(X, 0, Z, 0).mat(M.concrete, [0.60, 0.60, 0.57], 0.6); K.box(-h - 1.1, h + 1.1, bed, -0.12, -0.14, 0.14, 'fblrt'); K.mat(M.paint, [0.72, 0.71, 0.67], 0.3); for (const e of [-h - 0.9, 0, h + 0.9]) K.rod([e, -0.12, 0], [e, 0.85, 0], 0.03, undefined, 7, true); for (const q of [0.4, 0.8]) K.rod([-h - 0.9, q, 0], [h + 0.9, q, 0], 0.024, undefined, 7); K.mat(M.concrete, [0.03, 0.03, 0.03], 0.3); for (const z of [-0.15, 0.15]) K.poly(z > 0 ? [[-h, bed, z], [h, bed, z], [h, -0.75, z], [-h, -0.75, z]] : [[h, bed, z], [-h, bed, z], [-h, -0.75, z], [h, -0.75, z]]); } } }
  return water;
}

/** A lattice tower for high voltage, and the points its wires hang from (three.js coordinates). */
export function pylon(K, p, P3) {
  const [X, Z] = P3(p.x, p.y), H = p.h, rot = frontRot(Math.cos(p.a), Math.sin(p.a)), base = -1.0; K.at(X, 0, Z, rot); metal(K, [0.50, 0.52, 0.52], 0.4);
  const half = (y) => (y < H * 0.62 ? 3.6 + (1.05 - 3.6) * y / (H * 0.62) : 1.05 + (0.45 - 1.05) * (y - H * 0.62) / (H * 0.38)), Y = [0, 7, 13, 18.5, 23.4, H * 0.62, 32.5, 36.5, 40.5, H - 1.5]; const c = (y, a, b) => [a * half(y), y || base, b * half(y)];
  for (let i = 1; i < Y.length; i++) { const y0 = Y[i - 1], y1 = Y[i], r = i < 5 ? 0.10 : 0.07; for (const [a, b] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) K.rod(c(y0, a, b), c(y1, a, b), r, undefined, 4); for (const [p0, p1] of [[[1, 1], [1, -1]], [[1, -1], [-1, -1]], [[-1, -1], [-1, 1]], [[-1, 1], [1, 1]]]) { K.rod(c(y0, ...p0), c(y1, ...p1), 0.045, undefined, 3); K.rod(c(y0, ...p1), c(y1, ...p0), 0.045, undefined, 3); K.rod(c(y1, ...p0), c(y1, ...p1), 0.045, undefined, 3); } }
  K.rod([0, H - 1.5, 0], [0, H + 1, 0], 0.08, 0.03, 5); const hang = []; K.mat(M.concrete, [0.6, 0.6, 0.58], 0.4); for (const [a, b] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) K.box(a * 3.6 - 0.6, a * 3.6 + 0.6, base, -0.45, b * 3.6 - 0.6, b * 3.6 + 0.6, 'fblrt');
  for (const [y, w] of [[H * 0.66, 6.2], [H * 0.77, 5.4], [H * 0.88, 4.7]]) for (const s of [-1, 1]) { metal(K, [0.50, 0.52, 0.52], 0.4); const tip = [s * w, y + 0.6, 0], e = half(y); for (const z of [-e, e]) { K.rod([s * e, y, z], tip, 0.055, 0.04, 4); K.rod([s * half(y + 1.6), y + 1.7, z], tip, 0.045, undefined, 3); } K.mat(M.plastic, [0.62, 0.60, 0.55], 0.4); K.rod([s * w, y + 0.55, 0], [s * w, y - 1.35, 0], 0.09, undefined, 6); hang.push(K.world([s * w, y - 1.4, 0])); }
  hang.push(K.world([0, H + 1, 0])); return hang;
}

/** A car in a few faces, for the ones far away: x ahead, on its wheels at y = 0. */
export function plainCar(K, col, kind) {
  K.at(0, 0, 0, 0); const dark = [0.05, 0.055, 0.06];
  if (kind === 'truck') {      // the proportions of world/truck.js
    const both = (q) => { for (const s of [1, -1]) { const p = q.map(([x, y, z]) => [x, y, s * z]); K.poly(s > 0 ? p : p.reverse()); } };
    K.mat(M.paint, [0.64, 0.64, 0.62], 0.3); K.box(-3.25, 1.40, 1.0, 2.93, -1.04, 1.04, 'fblrtd'); K.mat(M.paint, col, 0.3); K.box(1.56, 3.26, 0.42, 1.26, -0.97, 0.97, 'fblr'); both([[1.56, 1.26, 0.97], [3.24, 1.26, 0.97], [2.96, 2.22, 0.86], [1.56, 2.22, 0.86]]); K.poly([[3.24, 1.26, 0.97], [3.24, 1.26, -0.97], [2.96, 2.22, -0.86], [2.96, 2.22, 0.86]]); K.poly([[1.56, 2.22, 0.86], [2.96, 2.22, 0.86], [2.96, 2.22, -0.86], [1.56, 2.22, -0.86]]); K.poly([[1.56, 1.26, -0.97], [1.56, 1.26, 0.97], [1.56, 2.22, 0.86], [1.56, 2.22, -0.86]]);
    K.mat(M.metal, dark, 0.2, 0, 0, 1); K.poly([[3.236, 1.30, 0.87], [3.236, 1.30, -0.87], [3.018, 2.05, -0.79], [3.018, 2.05, 0.79]]); both([[2.0, 1.34, 0.968], [2.98, 1.30, 0.972], [2.72, 2.02, 0.890], [2.0, 2.02, 0.890]]);
    K.mat(M.plastic, dark, 0.2); K.box(3.0, 3.268, 0.73, 0.875, -0.47, 0.47, 'r'); K.box(1.56, 3.27, 0.34, 0.425, -0.96, 0.96, 'fblr'); K.box(-3.2, 1.56, 0.55, 1.0, -0.42, 0.42, 'fblr'); K.box(0.12, 1.0, 0.42, 0.90, -0.95, 0.95, 'fblr'); for (const s of [-1, 1]) { K.rod([2.2, 0.37, s * 0.72], [2.2, 0.37, s * 0.95], 0.37, undefined, 10, true); K.rod([-1.5, 0.37, s * 0.52], [-1.5, 0.37, s * 0.99], 0.37, undefined, 10, true); }
    K.mat(M.paint, [0.36, 0.010, 0.008], 0.2); for (const s of [-0.80, 0.64]) K.box(-3.24, -3.2, 0.625, 0.745, s, s + 0.16, 'l'); K.mat(M.paint, [0.60, 0.16, 0.010], 0.2); for (const s of [-0.97, 0.81]) K.box(-3.24, -3.2, 0.625, 0.745, s, s + 0.16, 'l'); K.mat(M.paint, [0.40, 0.41, 0.41], 0.2); K.box(-3.235, -3.15, 0.42, 0.53, -0.985, 0.985, 'fblrt'); return;
  }
  const k = kind === 'kei', a = k ? 1.68 : 1.95, w = k ? 0.72 : 0.82, b = k ? 0.98 : 0.84, h = k ? 1.70 : 1.44, f = k ? 1.05 : 0.95, g = k ? 0.62 : 0.05, r0 = k ? -1.55 : -1.45, r1 = k ? -1.62 : -1.85, wt = w - 0.14; K.mat(M.paint, col, 0.3); const P = (x, y, z) => [x, y, z];
  K.box(-a, a, 0.22, b, -w, w, 'fblrt'); K.poly([P(g, h, wt), P(g, h, -wt), P(r0, h, -wt), P(r0, h, wt)]); K.mat(M.metal, dark, 0.2, 0, 0, 1); K.poly([P(f, b, w - 0.05), P(f, b, 0.05 - w), P(g, h, -wt), P(g, h, wt)]); K.poly([P(r1, b, 0.05 - w), P(r1, b, w - 0.05), P(r0, h, wt), P(r0, h, -wt)]); K.poly([P(r1, b, w - 0.05), P(f, b, w - 0.05), P(g, h, wt), P(r0, h, wt)]); K.poly([P(f, b, 0.05 - w), P(r1, b, 0.05 - w), P(r0, h, -wt), P(g, h, -wt)]); K.mat(M.plastic, dark, 0.2); for (const x of [-a + 0.62, a - 0.62]) for (const s of [-1, 1]) K.rod([x, 0.3, s * (w - 0.2)], [x, 0.3, s * (w + 0.01)], 0.3, undefined, 10, true);
}
/** Crowns for the trees that are never seen from near: rough balls, straight into arrays. */
export function groves(list, P3) {
  const n = list.length, A = [], F = [], t = (1 + Math.sqrt(5)) / 2; for (const v of [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]) { const l = Math.hypot(...v); A.push(v.map((x) => x / l)); } let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]; const mid = new Map(), half = (a, b) => { const k = a < b ? `${a},${b}` : `${b},${a}`; if (!mid.has(k)) { const m = A[a].map((x, i) => x + A[b][i]), l = Math.hypot(...m); mid.set(k, A.length); A.push(m.map((x) => x / l)); } return mid.get(k); }; for (const [a, b, c] of f) { const p = half(a, b), q = half(b, c), r = half(c, a); F.push([a, p, r], [p, b, q], [r, q, c], [p, q, r]); } f = F;
  const V = A.length, p = new Float32Array(n * V * 3), nn = new Int8Array(n * V * 4), u = new Float32Array(n * V * 2), I = new Uint32Array(n * f.length * 3); let o = 0, q = 0; list.forEach(([x, y, th, R], k) => { const r = rng(k * 71 + 9), [X, Z] = P3(x, y), cy = th * 0.75 + R * 0.7 - 0.9, sd = r(), sx = 0.9 + 0.5 * r(), v0 = o; for (const a of A) { const b = R * (0.8 + 0.42 * r()), d = [a[0] * b * sx, Math.max(-cy - 0.9, a[1] * b * 1.05), a[2] * b * sx]; p.set([X + d[0], cy + d[1], Z + d[2]], 3 * o); nn.set(a.map((e) => Math.round(127 * e)), 4 * o); u.set([sd, 0.5 + 0.5 * a[1]], 2 * o); o++; } for (const g of f) for (const i of g) I[q++] = v0 + i; }); return n ? { p, n: nn, u, i: I } : null;
}

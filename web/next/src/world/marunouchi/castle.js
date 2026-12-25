// West of 丸の内: the moats of the castle, the stone walls that hold their banks, and on the high one a turret, a gate house and a
// white wall under tiles. Where the water lies is from the map; how high the walls are and what stands on them is made up after
// what the videos show of 大手門.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { LOT } from '../../physics/streets.js';

export const WATER = -2.6;
const PLASTER = [0.66, 0.65, 0.61], TILE = [0.17, 0.175, 0.18], WOOD = [0.055, 0.045, 0.038];

/** A hipped roof over a box 2w x 2d; the ridge runs along x. */
function hip(K, w, d, y, rise, out, ridge = w - d * 0.55) { const W = w + out, D = d + out, r = Math.max(0.3, ridge), t = y + rise; K.mat(M.kawara, TILE, 0.4); K.poly([[-W, y, D], [W, y, D], [r, t, 0], [-r, t, 0]]); K.poly([[W, y, -D], [-W, y, -D], [-r, t, 0], [r, t, 0]]); K.poly([[W, y, D], [W, y, -D], [r, t, 0]]); K.poly([[-W, y, -D], [-W, y, D], [-r, t, 0]]); K.mat(M.paint, PLASTER, 0.3); K.box(-W, W, y - 0.16, y, -D, D, 'fblrd'); K.mat(M.kawara, TILE.map((v) => v * 0.8), 0.2); K.box(-r - 0.3, r + 0.3, t - 0.1, t + 0.45, -0.22, 0.22, 'fblrt'); }
function storey(K, w, d, y0, y1, slits) { K.mat(M.paint, PLASTER, 0.2); K.box(-w, w, y0, y1, -d, d, 'fblr'); K.mat(M.wood, WOOD, 0.3); for (let i = 0; i < slits; i++) { const x = w * (-1 + 2 * (i + 0.5) / slits); for (const s of [1, -1]) { const z = s * (d + 0.01), q = [[x - s * 0.5, y0 + 1.1, z], [x + s * 0.5, y0 + 1.1, z], [x + s * 0.5, y1 - 0.7, z], [x - s * 0.5, y1 - 0.7, z]]; K.poly(q); } } for (const s of [1, -1]) K.poly([[s * (w + 0.01), y0 + 1.1, s * 0.5], [s * (w + 0.01), y0 + 1.1, -s * 0.5], [s * (w + 0.01), y1 - 0.7, -s * 0.5], [s * (w + 0.01), y1 - 0.7, s * 0.5]]); }

/** stone: the kit of what the material of the stone walls is on. */
export function castle({ kit, stone, P3 }, { walls, ground }) {
  const C = walls.castle, n = C.length, h = walls.h, lean = 1.7, side = C.map((a, i) => { const c = C[(i + 1) % n], L = Math.hypot(c[0] - a[0], c[1] - a[1]); return { a, c, L, ux: (c[0] - a[0]) / L, uy: (c[1] - a[1]) / L, nx: (c[1] - a[1]) / L, ny: -(c[0] - a[0]) / L }; }), foot = C.map((a, i) => { const p = side[(i + n - 1) % n], q = side[i], k = lean / Math.max(0.35, 1 + p.nx * q.nx + p.ny * q.ny); return [a[0] + (p.nx + q.nx) * k, a[1] + (p.ny + q.ny) * k]; });
  const near = (x, y, d) => side.some((s) => { const t = (x - s.a[0]) * s.ux + (y - s.a[1]) * s.uy; return t > -d && t < s.L + d && Math.abs((x - s.a[0]) * s.nx + (y - s.a[1]) * s.ny) < d; });
  side.forEach((s, i) => { const m = Math.ceil(s.L / 40), A = foot[i], B = foot[(i + 1) % n]; for (let k = 0; k < m; k++) { const f = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t], t0 = k / m, t1 = (k + 1) / m, P = (p, y) => { const [X, Z] = P3(...p); return [X, y, Z]; }, mid = f(s.a, s.c, (t0 + t1) / 2), K = stone(...mid); K.at(0, 0, 0, 0); K.mat(M.concrete, [0.33, 0.32, 0.29], 0.3); const H = Math.hypot(h - WATER, lean); K.poly([P(f(A, B, t0), WATER - 0.3), P(f(A, B, t1), WATER - 0.3), P(f(s.a, s.c, t1), h), P(f(s.a, s.c, t0), h)], [[t0 * s.L, 0], [t1 * s.L, 0], [t1 * s.L, H], [t0 * s.L, H]]); }
    // the white wall along the edge
    if (i < 1 || i > 9) return; const K = kit((s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2), [X, Z] = P3(...s.a); K.at(X, h, Z, frontRot(s.nx, s.ny)); K.mat(M.paint, PLASTER, 0.3); K.box(0, s.L, 0, 1.75, -0.95, -0.65, 'fb'); K.mat(M.kawara, TILE, 0.3); K.poly([[-0.3, 1.70, -0.35], [s.L + 0.3, 1.70, -0.35], [s.L + 0.3, 2.10, -0.8], [-0.3, 2.10, -0.8]]); K.poly([[s.L + 0.3, 1.70, -1.25], [-0.3, 1.70, -1.25], [-0.3, 2.10, -0.8], [s.L + 0.3, 2.10, -0.8]]); });
  // the banks on the side of the streets: a wall of stone down to the water, a kerb and a low rail on it
  for (const q of [...(ground.moat || []), ...(ground.pool || [])]) { const pool = (ground.pool || []).includes(q), deep = pool ? -0.5 : WATER - 0.3; for (const p of [q.outer, ...q.holes]) p.forEach((c, i) => { const a = p[(i + 1) % p.length], L = Math.hypot(c[0] - a[0], c[1] - a[1]); if (L < 0.05 || (!pool && near((a[0] + c[0]) / 2, (a[1] + c[1]) / 2, 2.6))) return; const [X, Z] = P3(...a), rot = frontRot((c[1] - a[1]) / L, -(c[0] - a[0]) / L), K = (pool ? kit : stone)(...a); K.at(X, 0, Z, rot).mat(M.concrete, pool ? [0.42, 0.41, 0.39] : [0.30, 0.295, 0.27], 0.3); K.poly([[0, deep, 0], [L, deep, 0], [L, LOT + 0.02, 0], [0, LOT + 0.02, 0]]); if (pool) return; const Q = kit(...a); Q.at(X, 0, Z, rot).mat(M.concrete, [0.44, 0.43, 0.41], 0.3); Q.box(0, L, LOT - 0.1, LOT + 0.22, -0.45, 0.06, 'fbt'); }); }
  { const [x, y, th] = walls.turret, [X, Z] = P3(x, y), K = kit(x, y), rot = frontRot(Math.sin(th), -Math.cos(th)); K.at(X, h, Z, rot); storey(K, 7.2, 5.6, 0, 4.4, 4); hip(K, 7.2, 5.6, 4.4, 1.9, 1.2, 5); storey(K, 5.0, 3.6, 5.4, 9.0, 3); hip(K, 5.0, 3.6, 9.0, 2.6, 1.3, 3.2); }
  { const [x, y, th] = walls.gate, [X, Z] = P3(x, y), K = kit(x, y), rot = frontRot(Math.cos(th), Math.sin(th)); K.at(X, 0, Z, rot); K.mat(M.wood, WOOD, 0.4); K.box(-4.2, 4.2, 0, h - 0.4, -2.4, 2.6, 'fblrt'); K.at(X, h - 0.4, Z, rot); storey(K, 13.5, 3.8, 0, 4.6, 7); hip(K, 13.5, 3.8, 4.6, 3.0, 1.4, 11.8); }
}

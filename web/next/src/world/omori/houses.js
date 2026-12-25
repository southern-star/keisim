// The houses of 大森駅前: outlines of the map with what the video shows of them (scripts/omori_survey.py), as the blocks that
// ginza/blocks.js body() builds: sides that know what stands before them.
import { M } from '../town/bricks.js';
import { rng } from '../../physics/noise.js';

const SKINS = [[0.50, 0.47, 0.41], [0.60, 0.59, 0.56], [0.36, 0.35, 0.34], [0.42, 0.33, 0.25], [0.30, 0.20, 0.15], [0.54, 0.52, 0.48], [0.46, 0.40, 0.31], [0.24, 0.23, 0.23], [0.62, 0.60, 0.55]], CLAD = { tile: M.tile, paint: M.paint, conc: M.concrete, metal: M.metal };

/** Which house stands where, on a grid of half metres: at(x, y) is its number or -1. */
export class Grid {
  constructor(list, res = 0.5) {
    const xs = list.flatMap((b) => b.p.map((q) => q[0])), ys = list.flatMap((b) => b.p.map((q) => q[1])); this.res = res; this.x0 = Math.min(...minmax(xs)) - 2; this.y0 = minmax(ys)[0] - 2; this.W = Math.ceil((minmax(xs)[1] + 2 - this.x0) / res); this.H = Math.ceil((minmax(ys)[1] + 2 - this.y0) / res); this.a = new Int16Array(this.W * this.H).fill(-1);
    list.forEach((b, id) => { const p = b.p, [lo, hi] = minmax(p.map((q) => q[1])); for (let j = Math.floor((lo - this.y0) / res); j <= (hi - this.y0) / res; j++) { const y = this.y0 + (j + 0.5) * res, X = []; p.forEach((a, i) => { const c = p[(i + 1) % p.length]; if ((a[1] > y) !== (c[1] > y)) X.push(a[0] + (y - a[1]) / (c[1] - a[1]) * (c[0] - a[0])); }); X.sort((a, c) => a - c); for (let k = 0; k + 1 < X.length; k += 2) for (let i = Math.max(0, Math.ceil((X[k] - this.x0) / res - 0.5)); (i + 0.5) * res + this.x0 <= X[k + 1]; i++) this.a[j * this.W + i] = id; } });
  }
  at(x, y) { const i = Math.floor((x - this.x0) / this.res), j = Math.floor((y - this.y0) / this.res); return i < 0 || j < 0 || i >= this.W || j >= this.H ? -1 : this.a[j * this.W + i]; }
}
const minmax = (a) => { let lo = Infinity, hi = -Infinity; for (const x of a) { if (x < lo) lo = x; if (x > hi) hi = x; } return [lo, hi]; };

export function readHouses(list, S) {
  const grid = new Grid(list);
  const out = list.map((d, id) => {
    const r = rng(d.id % 100003 + 17), n = d.n, h = n === 1 ? d.gf + 0.5 : d.gf + (n - 1) * d.fh + 0.75, p = d.p, k = p.length, b = { ...d, id, key: d.id, h, sides: [], roofs: [], ring: p, paint: d.skin || SKINS[Math.floor(r() * SKINS.length)].map((c) => c * (0.85 + 0.3 * r())), clad: CLAD[d.wall] || (r() < 0.5 ? M.tile : r() < 0.7 ? M.paint : M.concrete), win: d.win || (n <= 3 ? 'punch' : r() < 0.34 ? 'punch' : r() < 0.55 ? 'balcony' : r() < 0.75 ? 'ribbon' : 'punch'), seed: r() };
    b.x = p.reduce((s, a) => s + a[0], 0) / k; b.y = p.reduce((s, a) => s + a[1], 0) / k; b.R = Math.max(...p.map((a) => Math.hypot(a[0] - b.x, a[1] - b.y))); b.area = Math.abs(p.reduce((s, a, i) => { const c = p[(i + 1) % k]; return s + a[0] * c[1] - c[0] * a[1]; }, 0)) / 2;
    p.forEach((a, i) => { const c = p[(i + 1) % k], dx = c[0] - a[0], dy = c[1] - a[1], L = Math.hypot(dx, dy) || 1e-6; b.sides.push({ i, a, c, L, ux: dx / L, uy: dy / L, nx: dy / L, ny: -dx / L, h, other: 0, front: false, gap: 99, reach: 99 }); }); return b;
  });
  around(out, grid, S); return { houses: out, grid };
}
/** What stands before every side: how high the neighbour is there (known: it is told already; all: by their numbers), how far off, how far the public ground. */
export function around(out, grid, S, known = false, all = out) {
  for (const b of out) for (const s of b.sides) {
    if (!known) { const low = [0.2, 0.5, 0.8].map((t) => { const q = [s.a[0] + s.ux * s.L * t + s.nx * 0.55, s.a[1] + s.uy * s.L * t + s.ny * 0.55], o = grid.at(...q); return o >= 0 && o !== b.id ? all[o].h : 0; }); s.other = Math.min(...low); } const mx = (s.a[0] + s.c[0]) / 2, my = (s.a[1] + s.c[1]) / 2;
    for (let d = 0.6; d < 14; d += 0.4) { const x = mx + s.nx * d, y = my + s.ny * d, o = grid.at(x, y); if (o >= 0 && o !== b.id) { s.gap = d; break; } if (!b.far && s.reach > 14 && S.pubSd(x, y) > 0) { s.reach = d; s.front = d < 9; } }
  }
}

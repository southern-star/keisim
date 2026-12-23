// What the car's body runs into: the other cars, and in town the houses and the walls along the lots. Without this a car
// that swings wide would drive through a garden wall and the lap would look clean. Plan coordinates (x east, y north).
const SKIN = 0.22;      // m: how far behind the lot line its wall stands
// The outline of the body seen from above (m ahead of the wheelbase's centre, m to the left): its corners are round.
const BODY = [[2.17, 0.45], [2.0, 0.74], [1.7, 0.87], [-1.7, 0.87], [-1.98, 0.78], [-2.11, 0.5], [-2.11, -0.5], [-1.98, -0.78], [-1.7, -0.87], [1.7, -0.87], [2.0, -0.74], [2.17, -0.45]];
const place = (P, x, y, a) => { const c = Math.cos(a), s = Math.sin(a); return P.map(([u, v]) => [x + u * c - v * s, y + u * s + v * c]); };
const box = (x, y, a, hl, hw) => { const e = Math.min(0.32, hw / 2), f = 0.3; return place([[hl, hw - e], [hl - f, hw], [f - hl, hw], [-hl, hw - e], [-hl, e - hw], [f - hl, -hw], [hl - f, -hw], [hl, e - hw]], x, y, a); };

const disc = (x, y, r) => Array.from({ length: 8 }, (_, i) => [x + r * Math.cos(i * Math.PI / 4), y + r * Math.sin(i * Math.PI / 4)]);

/** Least overlap of two convex outlines along an edge normal: [depth, nx, ny] with n pointing from B to A, or null when they are apart. */
function overlap(A, B) {
  let best = null; for (const Q of [A, B]) for (let i = 0; i < Q.length; i++) {
    const a = Q[i], b = Q[(i + 1) % Q.length], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = (b[1] - a[1]) / l, ny = (a[0] - b[0]) / l, p = A.map((q) => q[0] * nx + q[1] * ny), q = B.map((r) => r[0] * nx + r[1] * ny);
    const up = Math.max(...q) - Math.min(...p), dn = Math.max(...p) - Math.min(...q); if (up <= 0 || dn <= 0) return null; const d = Math.min(up, dn), k = up < dn ? 1 : -1; if (!best || d < best[0]) best = [d, nx * k, ny * k]; }
  return best;
}

const id = (i, j) => (i + 4096) * 8192 + j + 4096;

export class Contact {
  /** town: {streets, layout: {walls: [x, y, how far back]..., houses: [x, y, four corners]...}} or null (the forest: other cars only). pass: the mountain road with its rails and walls (world/iroha/pass.js). */
  constructor(town, pass = null) {
    this.pass = pass; this.hint = null;
    this.S = town && town.streets; this.cell = new Map(); this.log = []; this.houses = new Map(); if (!town) return;
    const { walls: W, houses: H } = town.layout; for (let i = 0; i < W.length; i += 3) this.cell.set(id(Math.round(W[i]), Math.round(W[i + 1])), W[i + 2]);
    for (let i = 0; i < H.length; i += 10) { const k = id(Math.floor(H[i] / 16), Math.floor(H[i + 1] / 16)); if (!this.houses.has(k)) this.houses.set(k, []); this.houses.get(k).push([[H[i + 2], H[i + 3]], [H[i + 4], H[i + 5]], [H[i + 6], H[i + 7]], [H[i + 8], H[i + 9]]]); }
  }
  /** How far behind the edge of the street the wall near (x, y) stands, or null without one. */
  wall(x, y) { const i = Math.round(x), j = Math.round(y); let m = null; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const k = this.cell.get(id(i + a, j + b)); if (k !== undefined && (m === null || k < m)) m = k; } return m; }

  /** c: the car (centre of the wheelbase, yaw); rows: the other cars; people: [{x, y}]. Returns {kind, depth, nx, ny} of the deepest contact, or null. */
  find(c, rows, people = null) {
    const A = place(BODY, c.x, c.y, c.yaw); let hit = null; const take = (kind, o) => { if (o && (!hit || o[0] > hit.depth)) hit = { kind, depth: o[0], nx: o[1], ny: o[2] }; };
    for (const r of rows) if (Math.hypot(r[1] - c.x, r[2] - c.y) < 9) take('car', overlap(A, box(r[1], r[2], r[3], r[4] / 2, r[5] / 2)));
    if (people) for (const p of people) if (Math.abs(p.x - c.x) < 4 && Math.abs(p.y - c.y) < 4) take('person', overlap(A, disc(p.x, p.y, 0.20)));
    if (this.S) {
      const i = Math.floor(c.x / 16), j = Math.floor(c.y / 16); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const B of this.houses.get(id(i + a, j + b)) || []) take('wall', overlap(A, B));
      for (let i = 0; i < A.length; i++) for (const k of i === 2 || i === 8 ? [0, 0.33, 0.67] : [0]) { const a = A[i], b = A[(i + 1) % A.length], x = a[0] + (b[0] - a[0]) * k, y = a[1] + (b[1] - a[1]) * k, d = this.S.pubSd(x, y); const w = d < -SKIN ? this.wall(x, y) : null; if (w !== null && d < -SKIN - w) { const e = 0.3, gx = this.S.pubSd(x + e, y) - this.S.pubSd(x - e, y), gy = this.S.pubSd(x, y + e) - this.S.pubSd(x, y - e), l = Math.hypot(gx, gy) || 1; take('wall', [-SKIN - w - d, gx / l, gy / l]); } }
    }
    if (this.pass) {
      const R = this.pass, q = R.project(c.x, c.y, this.hint, [0, 0]); if (Math.abs(q[1]) > 8) R.project(c.x, c.y, null, q); this.hint = q[0];
      for (let i = 0; i < A.length; i++) for (const k of i === 2 || i === 8 ? [0, 0.33, 0.67] : [0]) { const a = A[i], b = A[(i + 1) % A.length], w = R.rail(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, q[0]); if (w[0] > 0) take('wall', w); }
    }
    return hit;
  }

  /** Stop the body from going further in: a dull hit (almost no rebound) that also rubs off speed along the surface. */
  push(V, o) {
    const v = V.v, into = v[0] * o.nx + v[1] * o.ny; if (into >= 0) return; const tx = v[0] - into * o.nx, ty = v[1] - into * o.ny, k = Math.max(0, 1 - 0.5 * -into / (Math.hypot(tx, ty) + 0.01));
    v[0] = tx * k - 0.12 * into * o.nx; v[1] = ty * k - 0.12 * into * o.ny;
  }
}

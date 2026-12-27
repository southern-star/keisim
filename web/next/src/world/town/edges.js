// The drawn edges of the streets, worked out in the builder's thread: gutters and kerbs swept along the edge of the
// asphalt, the stones along the lots, the iron covers, and the paint and the repairs as small distance fields.
import { GUTTER, KERB, LIP, LOT } from '../../physics/streets.js';
import { clamp, smooth } from '../../physics/noise.js';

/** Paint tiles: TS metres wide, TN texels and one more on every side. */
export const TS = 8, TN = 160, TB = TN + 2;

const normals = (c) => { const p = c.pts, n = p.length; c.nrm = p.map((_, i) => { const a = p[c.closed ? (i - 1 + n - 1) % (n - 1) : Math.max(0, i - 1)], b = p[c.closed ? (i + 1) % (n - 1) : Math.min(n - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]; }); return c; };
/** The edge of the asphalt; c.k: 0 a low lip, 1 a kerb with a sidewalk behind it, smoothed along the line; c.f: how far it lies level with the street (Streets.flush). */
export function kerbLines(S) {
  const lines = S.contours(S.sd, 0, 0.5).filter((c) => c.len > 12).map(normals), kerb = (p, n) => { let k = 0; for (const o of [0.7, 1.2]) if (S.pubSd(p[0] - n[0] * o, p[1] - n[1] * o) > 0.3) k += 0.5; return k; };
  for (const c of lines) { const n = c.pts.length, k = c.pts.map((p, i) => kerb(p, c.nrm[i])); c.k = k.map((_, i) => { let s = 0, m = 0; for (let j = -2; j <= 2; j++) { s += k[c.closed ? (i + j + n - 1) % (n - 1) : clamp(i + j, 0, n - 1)]; m++; } return s / m; }); if (S.flat) c.f = c.pts.map((p) => S.flush(...p)); }
  return lines;
}
export const lotLines = (S) => S.contours(S.pub, -0.15, 0.5).filter((c) => c.len > 12).map(normals);

/** Lines cut where they pass from one square of `size` m to the next: Map 'i,j' -> [[line, first, last point], ...]. */
export function cut(lines, x0, y0, size) {
  const out = new Map(); for (const c of lines) { const n = c.pts.length, key = (i) => `${Math.floor((c.pts[i][0] - x0) / size)},${Math.floor((c.pts[i][1] - y0) / size)}`; let a = 0, k = key(0); for (let i = 1; i < n; i++) { const q = key(i); if (q === k && i < n - 1) continue; if (!out.has(k)) out.set(k, []); out.get(k).push([c, a, i]); a = i; k = q; } } return out;
}
/** A profile swept along pieces of lines. prof(k, f): [[offset to the left, height, along-profile u]...]; uv: (u, metres along). */
export function sweep(pieces, prof, [ox, oy]) {
  const m = prof(0).length, w = 2 * (m - 1); let nv = 0, ni = 0; for (const [, a, b] of pieces) { nv += (b - a + 1) * w; ni += (b - a) * (m - 1) * 6; } const p = new Float32Array(nv * 3), n = new Int8Array(nv * 4), u = new Float32Array(nv * 2), I = new Uint32Array(ni); let v = 0, q = 0;
  for (const [c, a, b] of pieces) for (let i = a; i <= b; i++) {
    const pr = c.f && c.f[i] > 0 ? prof(c.k ? c.k[i] : 0, c.f[i]) : prof(c.k ? c.k[i] : 0), [x, y] = c.pts[i], [nx, ny] = c.nrm[i], v0 = v; for (let j = 0; j < m - 1; j++) { const dx = pr[j + 1][0] - pr[j][0], dz = pr[j + 1][1] - pr[j][1], l = Math.hypot(dx, dz) || 1, nl = dz / l, nz = -dx / l; for (const h of [0, 1]) { const [o, z, t] = pr[j + h]; p[3 * v] = x + nx * o - ox; p[3 * v + 1] = z; p[3 * v + 2] = oy - y - ny * o; n[4 * v] = 127 * nx * nl; n[4 * v + 1] = 127 * nz; n[4 * v + 2] = -127 * ny * nl; u[2 * v] = t; u[2 * v + 1] = i * c.step; v++; } }
    if (i > a) for (let j = 0; j < m - 1; j++) { const e = v0 - w + 2 * j, f = v0 + 2 * j; I[q++] = e; I[q++] = e + 1; I[q++] = f; I[q++] = e + 1; I[q++] = f + 1; I[q++] = f; }
  }
  return nv ? { p, n, u, i: I } : null;
}
/** f: 1 where the street has no kerb: a flat band of pale stone in its place. */
export const GUTTERS = (k, f = 0) => { if (f > 0) { const p = GUTTERS(k), g = f > 0.5; return p.map(([o, z, u]) => [o, z * (1 - f) + 0.003 * f, g ? 3 + GUTTER - o : u]); } const H = LIP + (KERB - LIP) * smooth(0.2, 0.8, k); return [[GUTTER, 0.002, 0.45], [0.10, -0.018, 0.10], [0.035, -0.020, 0.035], [0.012, -0.012, 0.012], [-0.004, H - 0.018, -0.03], [-0.020, H, -0.05], [-0.19, H + 0.001, -0.22]]; };
export const STONES = () => [[0, -0.02, 0.2], [0, LOT + 0.018, 0.1], [-0.008, LOT + 0.026, 0.09], [-0.112, LOT + 0.026, 0], [-0.12, LOT + 0.018, 0]];

/** Iron covers: a ring, a pattern of studs, two keyholes. r: (radius, kind). */
export function covers(list, S, [ox, oy]) {
  const P = [], N = [], U = [], A = [], I = []; let k = 0; for (const [x, y, r, a, q] of list) { if (S.roadSd(x, y) < r + 0.5) continue; const n = 28; P.push(x - ox, 0.0025, oy - y); N.push(0, 127, 0, 0); U.push(0, 0); A.push(r, q); for (let i = 0; i <= n; i++) { const t = i / n * Math.PI * 2, R = r + 0.035; P.push(x - ox + Math.cos(t) * R, 0.0025, oy - y - Math.sin(t) * R); N.push(0, 127, 0, 0); U.push(Math.cos(t + a) * R, Math.sin(t + a) * R); A.push(r, q); if (i) I.push(k, k + i, k + i + 1); } k += n + 2; }
  return k ? { p: Float32Array.from(P), n: Int8Array.from(N), u: Float32Array.from(U), r: Float32Array.from(A), i: Uint32Array.from(I) } : null;
}

/** Paint (r) and repairs (g) as signed distances, ±0.25 m, in the tiles that have any. */
export class Paint {
  constructor(data, S) {
    this.S = S; this.W = Math.round(S.W * S.res / TS); this.H = Math.round(S.H * S.res / TS); this.list = new Map(); const add = (poly, ch) => { let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9; for (const [x, y] of poly) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } const b = [x0 - 0.26, y0 - 0.26, x1 + 0.26, y1 + 0.26], e = TS / TN, [bx, by] = S.box; for (let j = Math.max(0, Math.floor((b[1] - e - by) / TS)); j <= Math.min(this.H - 1, Math.floor((b[3] + e - by) / TS)); j++) for (let i = Math.max(0, Math.floor((b[0] - e - bx) / TS)); i <= Math.min(this.W - 1, Math.floor((b[2] + e - bx) / TS)); i++) { const k = j * this.W + i; if (!this.list.has(k)) this.list.set(k, []); this.list.get(k).push([poly, ch, b]); } };
    // long strips piece by piece (they overlap, so that no seam shows)
    const strip = (m, ch) => { if (m.length === 4) { const L = (i) => Math.hypot(m[(i + 1) % 4][0] - m[i][0], m[(i + 1) % 4][1] - m[i][1]), a = L(0) + L(2) > L(1) + L(3) ? 0 : 1, p = m[a], q = m[a + 1], r = m[(a + 2) % 4], s = m[(a + 3) % 4], len = Math.max(L(a), 0.01), n = Math.ceil(len / 3); if (n > 1) { const at = (t) => [[p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t], [s[0] + (r[0] - s[0]) * t, s[1] + (r[1] - s[1]) * t]]; for (let i = 0; i < n; i++) { const [a0, b0] = at(clamp(i / n - 0.3 / len, 0, 1)), [a1, b1] = at(clamp((i + 1) / n + 0.3 / len, 0, 1)); add([a0, a1, b1, b0], ch); } return; } } add(m, ch); };
    for (const m of data.markings) strip(m, 0); for (const m of data.crosswalks) strip(m, 0);
    for (const [x, y, th, l, w] of S.patches) { const c = Math.cos(th), s = Math.sin(th); strip([[-l, -w], [l, -w], [l, w], [-l, w]].map(([a, b]) => [x + c * a - s * b, y + s * a + c * b]), 1); }
  }
  /** Tile k with its smaller levels, one after the other, or null where nothing is painted. */
  tile(k) {
    const list = this.list.get(k); if (!list) return null; const px = TS / TN, ox = this.S.x0 + (k % this.W) * TS - 0.5 * px, oy = this.S.y0 + Math.floor(k / this.W) * TS - 0.5 * px, t = new Uint8Array(TB * TB * 2); let any = false;
    const X0 = ox - 0.3, Y0 = oy - 0.3, X1 = ox + TB * px + 0.3, Y1 = oy + TB * px + 0.3;
    for (const [poly, ch, [x0, y0, x1, y1]] of list) {
      // of a long outline only the sides that matter here: the ones near by, and the ones level with the tile that tell inside from outside
      const n = poly.length, near = [], level = []; for (let i = 0, l = n - 1; i < n; l = i++) { const p = poly[i], q = poly[l]; if (Math.max(p[1], q[1]) < Y0 || Math.min(p[1], q[1]) > Y1) continue; level.push(p, q); if (Math.max(p[0], q[0]) >= X0 && Math.min(p[0], q[0]) <= X1) near.push(p, q); } const within = (x, y) => { let inn = false; for (let i = 0; i < level.length; i += 2) { const [xk, yk] = level[i], [xl, yl] = level[i + 1]; if ((yk > y) !== (yl > y) && x < (xl - xk) * (y - yk) / (yl - yk) + xk) inn = !inn; } return inn; };
      if (!near.length && !within((X0 + X1) / 2, (Y0 + Y1) / 2)) continue; const a0 = Math.max(0, Math.floor((x0 - ox) / px)), a1 = Math.min(TB - 1, Math.ceil((x1 - ox) / px)), b0 = Math.max(0, Math.floor((y0 - oy) / px)), b1 = Math.min(TB - 1, Math.ceil((y1 - oy) / px));
      for (let b = b0; b <= b1; b++) for (let a = a0; a <= a1; a++) { const x = ox + a * px, y = oy + b * px; let d = 1e9; for (let i = 0; i < near.length; i += 2) { const [xk, yk] = near[i], [xl, yl] = near[i + 1], ex = xl - xk, ey = yl - yk, u = clamp(((x - xk) * ex + (y - yk) * ey) / (ex * ex + ey * ey || 1e-9), 0, 1), qx = x - xk - ex * u, qy = y - yk - ey * u; d = Math.min(d, qx * qx + qy * qy); } if (d >= 0.0625 && !within(x, y)) continue; const s = within(x, y) ? Math.sqrt(d) : -Math.sqrt(d); const o = (b * TB + a) * 2 + ch, q = Math.round(clamp(s / 0.5 + 0.5, 0, 1) * 255); if (q > t[o]) { t[o] = q; any = true; } } }
    if (!any) return null; const out = [t]; for (let w = TB, a = t; w > 1;) { const m = w >> 1, o = new Uint8Array(m * m * 2); for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) for (let c = 0; c < 2; c++) { const i = (2 * y * w + 2 * x) * 2 + c; o[(y * m + x) * 2 + c] = (a[i] + a[i + 2] + a[i + 2 * w] + a[i + 2 * w + 2] + 2) >> 2; } out.push(o); a = o; w = m; } const all = new Uint8Array(out.reduce((n, o) => n + o.length, 0)); let k0 = 0; for (const o of out) { all.set(o, k0); k0 += o.length; } return all;
  }
}

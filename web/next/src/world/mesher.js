// Surface nets over a signed distance function: one vertex per cell on the surface, normals from the function itself,
// ambient occlusion marched along them. Blocks far from the surface are skipped.
import * as THREE from 'three';

export function meshSDF(f, lo, hi, h, { ao = 0.35, attr = null, mirror = false, lip = 1.0 } = {}) {
  const n = [0, 1, 2].map((i) => Math.ceil((hi[i] - lo[i]) / h) + 1), [nx, ny, nz] = n, D = new Float32Array(nx * ny * nz).fill(1e3), B = 6, id = (i, j, k) => (k * ny + j) * nx + i;
  const rad = B * h * 0.87 * lip + h;
  for (let k = 0; k < nz; k += B) for (let j = 0; j < ny; j += B) for (let i = 0; i < nx; i += B) {
    const c = f(lo[0] + (i + (B - 1) / 2) * h, lo[1] + (j + (B - 1) / 2) * h, lo[2] + (k + (B - 1) / 2) * h), far = Math.abs(c) > rad;
    for (let c2 = k; c2 < Math.min(nz, k + B); c2++) for (let b = j; b < Math.min(ny, j + B); b++) for (let a = i; a < Math.min(nx, i + B); a++) D[id(a, b, c2)] = far ? c : f(lo[0] + a * h, lo[1] + b * h, lo[2] + c2 * h);
  }
  const vid = new Int32Array(nx * ny * nz).fill(-1), P = [], N = [], A = [], X = attr ? [] : null, I = [];
  const e = h * 0.35, grad = (x, y, z) => { const a = f(x + e, y - e, z - e), b = f(x - e, y - e, z + e), c = f(x - e, y + e, z - e), d = f(x + e, y + e, z + e); const g = [a - b - c + d, -a - b + c + d, -a + b - c + d], l = Math.hypot(...g) || 1; return [g[0] / l, g[1] / l, g[2] / l]; };
  const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const q = id(i, j, k), v = [D[q], D[q + 1], D[q + nx], D[q + nx + 1], D[q + nx * ny], D[q + nx * ny + 1], D[q + nx * ny + nx], D[q + nx * ny + nx + 1]]; let s = 0; for (let c = 0; c < 8; c++) if (v[c] < 0) s++; if (s === 0 || s === 8) continue;
    let x = 0, y = 0, z = 0, m = 0;
    for (const [a, b] of E) if ((v[a] < 0) !== (v[b] < 0)) { const t = v[a] / (v[a] - v[b]); x += (a & 1) + ((b & 1) - (a & 1)) * t; y += ((a >> 1) & 1) + (((b >> 1) & 1) - ((a >> 1) & 1)) * t; z += (a >> 2) + ((b >> 2) - (a >> 2)) * t; m++; }
    let p = [lo[0] + (i + x / m) * h, lo[1] + (j + y / m) * h, lo[2] + (k + z / m) * h];
    let g = grad(...p); for (let it = 0; it < 2; it++) { const d = Math.max(-h * 0.5, Math.min(h * 0.5, f(...p))); p = p.map((w, c) => w - g[c] * d * 0.8); }      // back onto the surface
    if (mirror && k === 0) p[2] = 0; g = grad(...p); if (mirror && k === 0) { g[2] = 0; }
    let o = 0; if (ao) for (let s2 = 1; s2 <= 4; s2++) { const t = ao * s2 * s2 / 16; o += Math.max(0, t - f(p[0] + g[0] * t, p[1] + g[1] * t, p[2] + g[2] * t)) / t * 0.32; }
    vid[q] = P.length / 3; P.push(...p); N.push(...g); A.push(Math.max(0.04, 1 - o)); if (X) X.push(attr(...p, g));
  }
  const quad = (a, b, c, d, flip) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; if (flip) I.push(a, c, b, b, c, d); else I.push(a, b, c, b, d, c); };
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const q = id(i, j, k), s = D[q] < 0;
    if (i < nx - 1 && j > 0 && k > 0 && s !== (D[q + 1] < 0)) quad(vid[id(i, j - 1, k - 1)], vid[id(i, j, k - 1)], vid[id(i, j - 1, k)], vid[q], !s);
    if (i > 0 && k > 0 && s !== (D[q + nx] < 0)) quad(vid[id(i - 1, j, k - 1)], vid[id(i - 1, j, k)], vid[id(i, j, k - 1)], vid[q], !s);
    if (i > 0 && j > 0 && s !== (D[q + nx * ny] < 0)) quad(vid[id(i - 1, j - 1, k)], vid[id(i, j - 1, k)], vid[id(i - 1, j, k)], vid[q], !s);
  }
  let count = P.length / 3; const info = []; for (let i = 0; i < count; i++) info.push(A[i], X ? X[i] : 0);
  if (mirror) { const c0 = count, m0 = I.length; for (let i = 0; i < c0; i++) { P.push(P[3 * i], P[3 * i + 1], -P[3 * i + 2]); N.push(N[3 * i], N[3 * i + 1], -N[3 * i + 2]); info.push(info[2 * i], info[2 * i + 1]); } for (let i = 0; i < m0; i += 3) I.push(I[i] + c0, I[i + 2] + c0, I[i + 1] + c0); count *= 2; }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('aInfo', new THREE.Float32BufferAttribute(info, 2)); g.setIndex(I); return g;
}
export const smax = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.max(a, b) + h * h * k * 0.25; };
export const smin = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };
export const box = (x, y, z, a, b, c, r = 0) => { const p = Math.abs(x) - a + r, q = Math.abs(y) - b + r, s = Math.abs(z) - c + r, u = Math.max(p, 0), v = Math.max(q, 0), w = Math.max(s, 0); return Math.sqrt(u * u + v * v + w * w) + Math.min(Math.max(p, q, s), 0) - r; };
export const cylZ = (x, y, z, r, h, k = 0) => { const a = Math.hypot(x, y) - r + k, b = Math.abs(z) - h + k; return Math.min(Math.max(a, b), 0) + Math.hypot(Math.max(a, 0), Math.max(b, 0)) - k; };
export const capsule = (x, y, z, a, b, r) => { const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2], t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy + (z - a[2]) * dz) / (dx * dx + dy * dy + dz * dz))); return Math.hypot(x - a[0] - dx * t, y - a[1] - dy * t, z - a[2] - dz * t) - r; };

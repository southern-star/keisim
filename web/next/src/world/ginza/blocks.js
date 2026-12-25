// The houses of Ginza as PLATEAU has them (scripts/export_ginza.py: web/towns/ginza_v1.bin): outline, height, storeys, what
// they are used for, how high they stand at each side and what of that a neighbour hides, and the steps of their roofs.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { rng } from '../../physics/noise.js';

export async function readBlocks(url) {
  const res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const buf = new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()), nl = buf.indexOf(10), head = JSON.parse(new TextDecoder().decode(buf.subarray(0, nl))), v = new Int16Array(buf.slice(nl + 1).buffer), u = head.unit, out = []; let k = 0;
  for (let id = 0; id < head.count; id++) {
    const n = v[k++], b = { id, h: v[k++] * u, floors: v[k++], use: v[k++], sides: [], roofs: [] }, m = v[k++], p = []; for (let i = 0; i < n; i++, k += 5) p.push([v[k] * u, v[k + 1] * u, v[k + 2] * u, v[k + 3] * u, v[k + 4]]);
    p.forEach((a, i) => { const c = p[(i + 1) % n], dx = c[0] - a[0], dy = c[1] - a[1], L = Math.hypot(dx, dy) || 1e-6; b.sides.push({ i, a: [a[0], a[1]], c: [c[0], c[1]], L, ux: dx / L, uy: dy / L, nx: dy / L, ny: -dx / L, h: a[2], other: a[3], front: a[4] === 1 }); });
    for (let j = 0; j < m; j++) { const q = v[k++], r = { z: v[k++] * u, p: [], low: [] }; for (let i = 0; i < q; i++, k += 3) { r.p.push([v[k] * u, v[k + 1] * u]); r.low.push(v[k + 2] * u); } b.roofs.push(r); }
    b.ring = p.map((a) => [a[0], a[1]]); b.x = p.reduce((s, a) => s + a[0], 0) / n; b.y = p.reduce((s, a) => s + a[1], 0) / n; b.R = Math.max(...p.map((a) => Math.hypot(a[0] - b.x, a[1] - b.y))); b.area = Math.abs(p.reduce((s, a, i) => { const c = p[(i + 1) % n]; return s + a[0] * c[1] - c[0] * a[1]; }, 0)) / 2; out.push(b);
  }
  return out;
}

/** Triangles of a simple outline (counter-clockwise): ears cut one by one. */
export function ears(p) {
  const id = p.map((_, i) => i), out = [], cr = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); let guard = 0;
  while (id.length > 3 && guard++ < 4000) { let cut = false; for (let i = 0; i < id.length; i++) { const A = id[(i + id.length - 1) % id.length], B = id[i], C = id[(i + 1) % id.length], a = p[A], b = p[B], c = p[C]; if (cr(a, b, c) <= 1e-9) continue; if (id.some((q) => q !== A && q !== B && q !== C && cr(a, b, p[q]) >= 0 && cr(b, c, p[q]) >= 0 && cr(c, a, p[q]) >= 0)) continue; out.push([A, B, C]); id.splice(i, 1); cut = true; break; } if (!cut) { id.splice(0, 1); } }
  if (id.length === 3) out.push([...id]); return out;
}

const WALLS = [[0.42, 0.40, 0.36], [0.30, 0.29, 0.27], [0.55, 0.53, 0.49], [0.36, 0.30, 0.25], [0.24, 0.25, 0.27], [0.48, 0.44, 0.37], [0.60, 0.60, 0.58], [0.20, 0.17, 0.15]];
/** The plain parts of a house: walls that do not look at a street, what rises over them, the roofs. skip(side): built elsewhere. b.paint, b.clad: its colour and material, if known. */
export function body(K, b, P3, base, skip = () => false) {
  const r = rng(b.id * 131 + 7), own = WALLS[Math.floor(r() * WALLS.length)], tint = b.tint = b.paint || own, seed = r(), q = r(), m = b.skin = b.clad || (q < 0.45 ? M.tile : q < 0.78 ? M.paint : M.concrete), wall = (a, c, lo, hi, dim = 1) => { const [x, z] = P3(...a), L = Math.hypot(c[0] - a[0], c[1] - a[1]); if (L < 0.05 || hi - lo < 0.1) return; const nx = (c[1] - a[1]) / L, ny = -(c[0] - a[0]) / L; K.at(x, 0, z, frontRot(nx, ny)).mat(m, tint.map((t) => t * dim), seed, 0, 0.3, 0.3); K.poly([[0, lo, 0], [L, lo, 0], [L, hi, 0], [0, hi, 0]], [[0, lo], [L, lo], [L, hi], [0, hi]]); };
  for (const s of b.sides) if (!skip(s)) { const lo = s.other > 2 ? Math.max(base, Math.min(s.other - 0.3, s.h)) : base; wall(s.a, s.c, lo, s.h, 0.8); }
  const lid = (p, z) => { K.at(0, 0, 0, 0).mat(M.concrete, [0.34, 0.34, 0.33], seed); for (const t of ears(p)) K.poly(t.map((i) => { const [x, y] = P3(...p[i]); return [x, z, y]; })); };
  const least = Math.min(...b.sides.map((s) => s.h), b.h); lid(b.ring, Math.max(2.5, Math.min(least, ...b.roofs.map((q) => q.z)) - 0.06));
  for (const q of b.roofs) { q.p.forEach((a, i) => { if (q.z - q.low[i] > 0.25) wall(a, q.p[(i + 1) % q.p.length], q.low[i] - 0.1, q.z, 0.75); }); lid(q.p, q.z); }
}

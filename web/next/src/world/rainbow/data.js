// rainbow_v1.bin (scripts/export_rainbow.py): what PLATEAU's 3D city model has round the bridge, and the shapes made of it.
// No three.js materials here: arrays in, geometries out. Plan coordinates are metres, x east, y north; heights are above the sea.
import * as THREE from 'three';
import { fbm2, rng } from '../../physics/noise.js';
import { LAND } from './deck.js';

export const PAD = 3000, YON = 9000;     // m beyond the box of the map: how far the shore is known to go on (made up), and how far it is pushed out

export async function loadBay(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); const buf = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const u8 = new Uint8Array(buf), nl = u8.indexOf(10), head = JSON.parse(new TextDecoder().decode(u8.subarray(0, nl))), out = { cover: head.cover, far: head.far }; let o = nl + 1;
  for (const name in head) {
    const g = head[name]; if (g.n === undefined) continue; const T = { i2: Int16Array, i4: Int32Array, u1: Uint8Array }[g.t], a = new T(buf, o, g.n * g.k), v = g.t === 'i2' || g.q !== 1 ? new Float32Array(g.n * g.k) : new T(g.n * g.k);
    for (let k = 0, i = 0; k < g.k; k++) { const off = g.off[k] || 0; let s = 0; for (let j = 0; j < g.n; j++, i++) { s = g.d ? s + a[i] : a[i]; if (g.t === 'i2') s = (s << 16) >> 16;      /* a difference may be longer than 16 bits: the sum comes round again */ v[j * g.k + k] = s * g.q + off; } }
    out[name] = v; o += a.byteLength; o += (4 - (o - nl - 1) % 4) % 4;
  }
  return out;
}

/** Growing arrays for flat faces: position, normal, uv and four numbers of the house. */
export class Faces {
  constructor() { this.cells = new Map(); }
  cell(x, y, size = 480) { const k = `${Math.floor(x / size)},${Math.floor(y / size)}`; let c = this.cells.get(k); if (!c) this.cells.set(k, c = { p: [], n: [], u: [], h: [] }); return c; }
  /** A triangle in plan coordinates, (x, y, z) each, seen from outside counter-clockwise. h: four numbers. */
  tri(c, a, b, d, h, flat = null) {
    if (flat) { const [nx, ny, nz] = flat.n, m = Math.hypot(nx, ny), tx = m > 0.02 ? -ny / m : 1, ty = m > 0.02 ? nx / m : 0; for (const q of [a, b, d]) { const u = (q[0] - flat.o[0]) * tx + (q[1] - flat.o[1]) * ty; c.p.push(q[0], q[2], -q[1]); c.n.push(nx, nz, -ny); c.u.push(m > 0.7 ? u - flat.u0 : q[0], m > 0.7 ? q[2] : q[1]); c.h.push(...h); } return; }
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2]; let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz); if (l < 1e-9) return; nx /= l; ny /= l; nz /= l;
    const m = Math.hypot(nx, ny), tx = m > 0.02 ? -ny / m : 1, ty = m > 0.02 ? nx / m : 0; for (const q of [a, b, d]) { c.p.push(q[0], q[2], -q[1]); c.n.push(nx, nz, -ny); c.u.push(q[0] * tx + q[1] * ty, m > 0.7 ? q[2] : -q[0] * ty + q[1] * tx); c.h.push(...h); }
  }
  build() { return [...this.cells.values()].map((c) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(c.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(c.n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(c.u, 2)); g.setAttribute('aH', new THREE.Float32BufferAttribute(c.h, 4)); g.computeBoundingSphere(); return g; }); }
}

/** The flat faces the triangles belong to: {n, o, u0}, normal, a point, and where its left end is. Found by growing each from its largest
 *  triangle, by the distance of the corners from its plane: the small triangles know their own direction badly (the corners are rounded
 *  to 5 or 10 cm), and with a direction of its own each would have its windows somewhere else. */
function planes(P, I) {
  const n = I.length / 3, N = P.length / 3, area = new Float32Array(n), nor = new Float64Array(3 * n), near = new Map(), out = new Array(n).fill(null), key = (a, b) => (a < b ? a * N + b : b * N + a);
  for (let t = 0; t < n; t++) {
    const a = 3 * I[3 * t], b = 3 * I[3 * t + 1], c = 3 * I[3 * t + 2], ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx, l = Math.hypot(x, y, z); area[t] = l / 2; if (l > 1e-9) { nor[3 * t] = x / l; nor[3 * t + 1] = y / l; nor[3 * t + 2] = z / l; }
    for (let k = 0; k < 3; k++) { const e = key(I[3 * t + k], I[3 * t + (k + 1) % 3]), l2 = near.get(e); if (l2) l2.push(t); else near.set(e, [t]); }
  }
  const order = Array.from({ length: n }, (_, i) => i).filter((t) => area[t] > 1e-6).sort((a, b) => area[b] - area[a]);
  for (const s of order) {
    if (out[s]) continue; const x = nor[3 * s], y = nor[3 * s + 1], z = nor[3 * s + 2], o = 3 * I[3 * s], ox = P[o], oy = P[o + 1], oz = P[o + 2], m = Math.hypot(x, y) || 1, f = { n: [x, y, z], o: [ox, oy], u0: 0 }, todo = [s]; out[s] = f;
    while (todo.length) { const t = todo.pop(); for (let k = 0; k < 3; k++) { const v = 3 * I[3 * t + k]; f.u0 = Math.min(f.u0, ((P[v] - ox) * -y + (P[v + 1] - oy) * x) / m); for (const q of near.get(key(I[3 * t + k], I[3 * t + (k + 1) % 3]))) { if (out[q] || area[q] <= 1e-6 || (area[q] > 0.5 && nor[3 * q] * x + nor[3 * q + 1] * y + nor[3 * q + 2] * z < 0.7)) continue; let far = 0; for (let j = 0; j < 3; j++) { const w = 3 * I[3 * q + j]; far = Math.max(far, Math.abs((P[w] - ox) * x + (P[w + 1] - oy) * y + (P[w + 2] - oz) * z)); } if (far < 0.22) { out[q] = f; todo.push(q); } } } }
  }
  return out;
}

/** Triangles of the model, in squares of the plan. apart: tell its separate bodies from each other (houses): each gets its own seed and its own top. */
export function solids(F, P, I, { apart = false, base = LAND } = {}) {
  const n = P.length / 3, root = new Int32Array(n), top = new Float32Array(n), find = (i) => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
  if (apart) { for (let i = 0; i < n; i++) root[i] = i; for (let t = 0; t < I.length; t += 3) { const a = find(I[t]); root[find(I[t + 1])] = a; root[find(I[t + 2])] = a; } for (let i = 0; i < n; i++) { const r = find(i); top[r] = Math.max(top[r], P[3 * i + 2]); } }
  const at = (i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]], walls = planes(P, I); for (let t = 0; t < I.length; t += 3) { const a = at(I[t]), b = at(I[t + 1]), c = at(I[t + 2]), r = apart ? find(I[t]) : 0, w = walls[t / 3]; if (w) F.tri(F.cell((a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3), a, b, c, apart ? [(r * 0.61803) % 1, top[r] - base, base, 1] : [0, 0, 0, 0], w); }
}
/** A house as a prism over its outline (counter-clockwise). */
function prism(F, ring, z0, z1, h) {
  const n = ring.length, c = F.cell(ring[0][0], ring[0][1]); let u = 0; for (let i = 0; i < n; i++) { const a = ring[i], b = ring[(i + 1) % n], A = [...a, z0], B = [...b, z0], C = [...b, z1], D = [...a, z1]; F.tri(c, A, B, C, h); F.tri(c, A, C, D, h); u += Math.hypot(b[0] - a[0], b[1] - a[1]); }
  const V = ring.map((p) => new THREE.Vector2(p[0], p[1])); for (const t of THREE.ShapeUtils.triangulateShape(V, [])) { const q = t.map((i) => [...ring[i], z1]); if ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) < 0) q.reverse(); F.tri(c, ...q, h); }
}
export function homes(F, B) { const r = rng(90); for (let k = 0, o = 0; k < B.homeH.length; k++) { const n = B.homeN[k], ring = []; for (let i = 0; i < n; i++, o++) ring.push([B.homeP[2 * o], B.homeP[2 * o + 1]]); const h = [(k * 0.61803) % 1, B.homeH[k] - LAND, LAND, 0]; prism(F, ring, LAND - 0.6, B.homeH[k], h); roof(F, ring, B.homeH[k], h, r); } }
/** What stands on a flat roof: the head of the stairs, tanks, coolers (made up). */
function roof(F, ring, z, h, r) {
  let a = 0, x = 0, y = 0, best = 0, th = 0; for (let i = 0; i < ring.length; i++) { const p = ring[i], q = ring[(i + 1) % ring.length], c = p[0] * q[1] - q[0] * p[1], l = Math.hypot(q[0] - p[0], q[1] - p[1]); a += c / 2; x += (p[0] + q[0]) * c / 6; y += (p[1] + q[1]) * c / 6; if (l > best) { best = l; th = Math.atan2(q[1] - p[1], q[0] - p[0]); } } x /= a; y /= a; if (a < 130) return; const inside = (px, py) => { let k = false; for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) if ((ring[i][1] > py) !== (ring[j][1] > py) && px < (ring[j][0] - ring[i][0]) * (py - ring[i][1]) / (ring[j][1] - ring[i][1]) + ring[i][0]) k = !k; return k; };
  const n = Math.min(9, 1 + Math.floor(a / 260)), R = Math.sqrt(a) * 0.36, co = Math.cos(th), si = Math.sin(th); for (let i = 0; i < n; i++) { const L = i ? 0.9 + 2.2 * r() : 2.4 + 1.6 * r(), W = i ? 0.8 + 1.2 * r() : 1.8 + r(), H = i ? 1.2 + 1.3 * r() : 2.8 + 1.4 * r(), u = (2 * r() - 1) * R, v = (2 * r() - 1) * R * 0.8, q = [[-L, -W], [L, -W], [L, W], [-L, W]].map(([p, s]) => [x + (u + p) * co - (v + s) * si, y + (u + p) * si + (v + s) * co]); if (q.every((p) => inside(...p))) prism(F, q, z, z + H, [h[0], 0.1, z + 900, 0]); }
}

/** Beyond the box of the map: houses made up on what is land there, higher and closer together in some quarters than in others. box: [x0, y0, x1, y1]; free(x, y): may one stand there? */
export function yonder(F, B, box, free = () => true, reach = 2500) {
  const r = rng(4177), { w, h, x0, y1, cell } = B.far; let count = 0;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const x = x0 + (i + 0.5) * cell, y = y1 - (j + 0.5) * cell, a = r(), b = r(), c = r(), e = r(), f = r(); if (!B.farV[j * w + i] || !B.farV[Math.min(w * h - 1, j * w + i + 1)] || !B.farV[Math.max(0, j * w + i - 1)]) continue;
    const out = Math.max(box[0] - x, x - box[2], box[1] - y, y - box[3]); if (out < 26 || out > reach || !free(x, y)) continue; const q = fbm2(x * 0.0016 + 40, y * 0.0016, 3), busy = Math.min(1, Math.max(0, (q - 0.36) / 0.28)); if (a > 0.34 + 0.34 * busy) continue;
    const high = c < 0.03 + 0.16 * busy ? 45 + 120 * e * e * (0.4 + 0.6 * busy) : 9 + 26 * e * (0.5 + 0.8 * busy), L = (high > 45 ? 13 : 8) + 9 * b, W = (high > 45 ? 11 : 7) + 7 * f, th = Math.floor(fbm2(x * 0.0009, y * 0.0009 + 9, 2) * 14) * 0.41, co = Math.cos(th), si = Math.sin(th), px = x + (b - 0.5) * 12, py = y + (f - 0.5) * 12;
    prism(F, [[-L, -W], [L, -W], [L, W], [-L, W]].map(([u, v]) => [px + u * co - v * si, py + u * si + v * co]), LAND - 0.6, LAND + high, [(count * 0.61803) % 1, high, LAND, 0]); if (out < 900 && b > 0.35) { const a = L * (0.3 + 0.3 * f), g = W * (0.35 + 0.3 * e), z = LAND + high; prism(F, [[-a, -g], [a, -g], [a, g], [-a, g]].map(([u, v]) => [px + (u + 0.2 * L) * co - v * si, py + (u + 0.2 * L) * si + v * co]), z, z + 2.5 + 3 * c, [(count * 0.61803) % 1, 0.1, z + 900, 0]); } count++;
  }
  return count;
}

/** The shore: [{outer, holes}] for the ground, with what lies on the edge of what is known pushed out to the horizon. */
export function shores(B, box) {
  const [x0, y0, x1, y1] = [box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD], out = [], holes = [], e = 6; let o = 0;
  const area = (r) => r.reduce((s, p, i) => { const q = r[(i + 1) % r.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0) / 2, inside = (p, r) => { let k = false; for (let i = 0, j = r.length - 1; i < r.length; j = i++) if ((r[i][1] > p[1]) !== (r[j][1] > p[1]) && p[0] < (r[j][0] - r[i][0]) * (p[1] - r[i][1]) / (r[j][1] - r[i][1]) + r[i][0]) k = !k; return k; };
  for (let k = 0; k < B.shoreN.length; k += 2) { const n = B.shoreN[k], r = []; for (let i = 0; i < n; i++, o++) { let x = B.shoreP[2 * o], y = B.shoreP[2 * o + 1]; x = x < x0 + e ? x - YON : x > x1 - e ? x + YON : x; y = y < y0 + e ? y - YON : y > y1 - e ? y + YON : y; r.push([x, y]); } const hole = B.shoreN[k + 1] === 1; if ((area(r) > 0) === hole) r.reverse(); (hole ? holes : out).push(r); }
  const L = out.map((outer) => ({ outer, holes: [], area: area(outer) })).sort((a, b) => a.area - b.area); for (const h of holes) { const p = L.find((q) => inside(h[0], q.outer)); if (p) p.holes.push(h); } return L;
}
/** A trench in the land: ring is its edge. */
export function dig(land, ring) { const inside = (p, r) => { let k = false; for (let i = 0, j = r.length - 1; i < r.length; j = i++) if ((r[i][1] > p[1]) !== (r[j][1] > p[1]) && p[0] < (r[j][0] - r[i][0]) * (p[1] - r[i][1]) / (r[j][1] - r[i][1]) + r[i][0]) k = !k; return k; }, L = land.find((q) => ring.every((p) => inside(p, q.outer))); if (!L) throw new Error('the trench is not on land'); L.holes.push(ring.slice().reverse()); }
/** Walls down into the water along the shore. */
export function quay(F, polys, z0, z1) { for (const { outer, holes } of polys) for (const r of [outer, ...holes]) for (let i = 0; i < r.length; i++) { const a = r[i], b = r[(i + 1) % r.length]; if (Math.max(Math.abs(a[0]), Math.abs(a[1])) > 6000 && Math.max(Math.abs(b[0]), Math.abs(b[1])) > 6000) continue; const c = F.cell(a[0], a[1], 960), h = [0, 0, 0, 0]; F.tri(c, [...a, z0], [...b, z0], [...b, z1], h); F.tri(c, [...a, z0], [...b, z1], [...a, z1], h); } }

/** What covers the ground, as a texture with one channel each for streets, green, sand and trees; and the question whether (x, y) is land. */
export function covers(B) {
  const { w, h, x0, y1, cell } = B.cover, V = B.coverV, D = new Uint8Array(w * h * 4); for (let i = 0; i < w * h; i++) { const c = V[i]; if (c > 1) D[4 * i + c - 2] = 255; }
  // cells of 2 m, softened: else an edge that runs across them is a row of steps
  for (const [n, m, step] of [[h, w, 4], [w, h, 4 * w]]) for (let j = 0; j < n; j++) for (let c = 0; c < 4; c++) { let i = (n === h ? 4 * w * j : 4 * j) + c, a = D[i], b = a; for (let k = 0; k < m; k++, i += step) { const d = k < m - 1 ? D[i + step] : b; D[i] = (a + 2 * b + d) >> 2; a = b; b = d; } }
  const t = new THREE.DataTexture(D, w, h, THREE.RGBAFormat); t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  const f = B.far, at = (x, y) => { const i = Math.floor((x - x0) / cell), j = Math.floor((y1 - y) / cell); if (i >= 0 && j >= 0 && i < w && j < h) return V[j * w + i]; const a = Math.min(f.w - 1, Math.max(0, Math.floor((x - f.x0) / f.cell))), b = Math.min(f.h - 1, Math.max(0, Math.floor((f.y1 - y) / f.cell))); return B.farV[b * f.w + a]; };
  return { tex: t, rect: [x0, -y1, 1 / (w * cell), 1 / (h * cell)], at };
}

// The meshes of the pass: the asphalt, its margins with the gutter, the retaining walls, all in slices along the road, and
// the mountain: fine squares along the road, coarse ones between them, two wide rings round them.
// The hill's 1 m grid runs on under the road; every point knows how far it is from the edge of the bench, and what is
// nearer than that edge is not drawn. So the hill ends exactly along the margin or on top of the wall.
import * as THREE from 'three';
import { Geo } from '../plants.js';
import { clamp, noise2, smooth } from '../../physics/noise.js';
import { BRIDGE, GALLERY, MARGIN, OPEN, TUNNEL } from './pass.js';
import { CHUNK } from './land.js';

export const LEAN = 0.22;               // how far a wall leans back per metre of its height
export const SLICE = 96;                 // m of road in one mesh
/** [from, to] of every slice of the ring. */
export const slices = (road) => { const n = Math.round(road.len / SLICE), out = []; for (let i = 0; i < n; i++) out.push([Math.round(i * road.len / n), Math.round((i + 1) * road.len / n)]); return out; };

/** Point at (s, d) on the road's surface, three.js axes. */
const onRoad = (road, s, d, up = 0) => { const p = road.at(s), x = p.x - Math.sin(p.th) * d, y = p.y + Math.cos(p.th) * d; return [x, road.design(x, y, s, d) + up, -y]; };

/** The asphalt from s0 to s1. aRoad: half its width, the bend, the lane's middle, the lines (0 none, 1 between two lanes, 2 between two directions). */
export function roadMesh(road, s0, s1) {
  const G = new Geo(2), cols = [-1, -0.86, -0.72, -0.56, -0.4, -0.2, 0, 0.2, 0.4, 0.56, 0.72, 0.86, 1], w = cols.length, step = 0.5, rows = Math.round((s1 - s0) / step) + 1;
  for (let j = 0; j < rows; j++) { const s = s0 + j * step, h = road.half(s), p = road.at(s), c = Math.cos(p.th), q = Math.sin(p.th), slope = road.grade(s), off = road.off(s), kind = road.lines(s);
    for (const u of cols) { const d = u * h, P = onRoad(road, s, d), b = (road.design(0, 0, s, d + 0.2) - road.design(0, 0, s, d - 0.2)) / 0.4, a = slope / Math.max(0.35, 1 - p.kappa * d), nx = -(a * c - b * q), ny = -(a * q + b * c), l = Math.hypot(nx, ny, 1); G.v(P, [nx / l, 1 / l, -ny / l], [d, s], [h, p.kappa, off, kind]); } }
  for (let j = 0; j < rows - 1; j++) for (let i = 0; i < w - 1; i++) { const a = j * w + i, b = a + w; G.tri(a, b, a + 1); G.tri(a + 1, b, b + 1); }
  return G.build('aRoad', 4);
}

/** What stands between the asphalt and the hill on one side: every metre round the ring {s, z: the margin's edge, h: how high the hill begins above it, on: what the road lies on, in: under a roof}. */
export function edges(road, land) {
  const out = [[], []];
  for (const q of [0, 1]) { const k = q ? 1 : -1; for (let s = 0; s < road.len; s++) {
    const p = road.at(s), e = road.half(s) + MARGIN, on = road.kind[s], own = on === TUNNEL || on === BRIDGE; if (own) { out[q].push({ s, z: road.design(0, 0, s, k * e), h: 0, o: 0, e, p, k, on, in: on === TUNNEL }); continue; } const at = (o) => [p.x - Math.sin(p.th) * k * (e + o), p.y + Math.cos(p.th) * k * (e + o)], z = road.design(0, 0, s, k * e); let h = land.open(...at(0.05)) - z, o = 0;
    for (let i = 0; i < 4; i++) { o = Math.max(0, h) * LEAN; h = land.open(...at(o + 0.05)) - z; } out[q].push({ s, z, h, o: Math.abs(h) * LEAN, e, p, k, on, in: false }); }
    // right before a tunnel's mouth the wall goes on as it was: the hill over the mouth is not its business
    { const L = out[q], n = L.length; L.forEach((c, s) => { if (c.on === TUNNEL || c.on === BRIDGE) return; for (const d of [1, -1]) for (let k = 1; k <= 3; k++) if (L[(s + d * k + n) % n].on === TUNNEL) { const o = L[(s - d * (4 - k) + n) % n]; c.h = o.h; c.o = o.o; return; } }); }
    // an even line along the top (a little over the hill's own edge) and along the foot
    const L = out[q], n = L.length, at = (i) => { const c = L[(i + n) % n]; return c.on === OPEN || c.on === GALLERY ? c : null; }, w = L.map((c, i) => { if (!at(i)) return 0; const N = [-1, 0, 1].map((j) => (at(i + j) || c).h); return c.h >= 0 ? Math.max(...N) : Math.min(...N); }); L.forEach((c, i) => { if (!at(i)) return; let m = 0, g = 0; for (let j = -3; j <= 3; j++) { if (!at(i + j)) continue; const v = w[(i + j + n) % n]; if (v * c.h < 0) continue; const b = 4 - Math.abs(j); m += b * v; g += b; } c.h = c.h >= 0 ? Math.max(c.h, m / g) : Math.min(c.h, m / g); }); }
  return out;
}
const at = (E, o, z) => [E.p.x - Math.sin(E.p.th) * E.k * (E.e + o), z, -(E.p.y + Math.cos(E.p.th) * E.k * (E.e + o))];

/** The rows of E from s0 to s1 (both included), round the seam. */
const part = (L, s0, s1) => { const out = []; for (let s = s0; s <= s1; s++) { const e = L[s % L.length]; out.push(s < L.length ? e : { ...e, s }); } return out; };

/** Margin: from the asphalt's edge to the bench's edge and a hand's breadth under the wall or the hill. aSide: m from the asphalt, cut (1), fill (0) or concrete (2, in tunnels and on bridges). */
export function marginMesh(E, s0, s1) {
  const G = new Geo(1), cols = [-MARGIN - 0.02, -0.40, -0.30, -0.14, 0.0, 0.14], w = cols.length;
  for (const q of [0, 1]) { const base = G.k, L = part(E[q], s0, s1);
    for (const e of L) for (const o of cols) { const d = o + MARGIN, solid = e.on === TUNNEL || e.on === BRIDGE, cut = solid ? 2 : clamp(e.h * 2 + 0.3, 0, 1), dip = solid ? (d < 0 ? -0.004 : d < 0.2 ? 0.02 : 0.17) : -0.045 * cut * Math.exp(-(((d - 0.25) / 0.10) ** 2)) + (d < 0 ? -0.004 : 0.012 * (d > 0.42 ? 1 : 0)); G.v(at(e, solid && o === -0.40 ? -0.35 : solid && o === -0.30 ? -0.345 : o, e.z + dip), [0, 1, 0], [e.k * d, e.s], [d, cut]); }
    for (let j = 0; j < L.length - 1; j++) for (let i = 0; i < w - 1; i++) { const a = base + j * w + i, b = a + w; if (q) { G.tri(a, b, a + 1); G.tri(a + 1, b, b + 1); } else { G.tri(a, a + 1, b); G.tri(a + 1, b + 1, b); } } }
  const g = G.build('aSide', 2); g.computeVertexNormals(); return g;
}

/** Walls: faces between the margin and the hill, above it (cut) or below it (fill), with a coping. uv: m along, m up from the foot; aWall: height, kind of stone. */
export function wallMesh(E, s0, s1) {
  const G = new Geo(1);
  for (const q of [0, 1]) { let last = null;
    for (const e of part(E[q], s0, s1)) {
      if (e.on === TUNNEL || e.on === BRIDGE) { last = null; continue; }
      const cut = e.h >= 0, H = Math.abs(e.h), low = cut ? e.z - 0.12 : e.z + e.h - 0.5, top = cut ? e.z + e.h + 0.04 + 0.06 * smooth(0.5, 0.9, H) : e.z + 0.02, foot = cut ? 0 : (e.z - low) * LEAN, head = cut ? (top - e.z) * LEAN : 0, kind = noise2(e.s * 0.006 + q * 17, 3.1), n = [Math.sin(e.p.th) * e.k, LEAN, Math.cos(e.p.th) * e.k], ids = [];
      for (const u of [0, 0.25, 0.5, 0.75, 1]) { const z = low + (top - low) * u; ids.push(G.v(at(e, foot + (head - foot) * u, z), n, [e.s, z - low], [H, kind])); }
      const c = cut ? 0.32 + 0.06 * smooth(0.5, 0.9, H) : 0.12; ids.push(G.v(at(e, head, top), [0, 1, 0], [e.s, top - low], [H, kind]), G.v(at(e, head + c, top), [0, 1, 0], [e.s, top - low + c], [H, kind]));
      if (last) for (let i = 0; i < ids.length - 1; i++) { if (i === 4) continue; const [a, b, c1, d] = [last[i], last[i + 1], ids[i], ids[i + 1]]; if (q) { G.tri(a, b, c1); G.tri(b, d, c1); } else { G.tri(a, c1, b); G.tri(b, c1, d); } }
      last = ids;
    } }
  return G.k ? G.build('aWall', 2) : null;
}

/** The near map: squares of CHUNK m along the road, of 4 x 4 of those where no road is near. aLand: m from the edge of the bench, m the hill begins behind it (on top of a leaning wall). */
export function landChunks(land) {
  const { x0, y0, H, D, S, B, cw, ch, road, E: edge } = land, list = [], M = CHUNK + 1, MM = M * M;
  const make = (m) => { const I = [], id = (i, j) => j * m + i; for (let j = 0; j < m - 1; j++) for (let i = 0; i < m - 1; i++) { const a = id(i, j), b = a + 1, c = a + m, d = c + 1; if ((i + j) & 1) I.push(a, b, d, a, d, c); else I.push(a, b, c, b, d, c); }
    // a skirt hides the seams between squares of different fineness
    const ring = []; for (let i = 0; i < m; i++) ring.push(id(i, 0)); for (let j = 1; j < m; j++) ring.push(id(m - 1, j)); for (let i = m - 2; i >= 0; i--) ring.push(id(i, m - 1)); for (let j = m - 2; j > 0; j--) ring.push(id(0, j)); ring.forEach((a, k) => { const b = ring[(k + 1) % ring.length], A = m * m + k, C = m * m + (k + 1) % ring.length; I.push(a, A, b, b, A, C); }); 
    // and half as fine on the same points, for squares far from the camera
    const R = I.slice(6 * (m - 1) * (m - 1)), C = []; for (let j = 0; j < m - 1; j += 2) for (let i = 0; i < m - 1; i += 2) { const a = id(i, j), b = id(i + 2, j), c = id(i, j + 2), d = id(i + 2, j + 2); C.push(a, b, d, a, d, c); }
    return { I: new THREE.BufferAttribute(new Uint16Array(I), 1), J: new THREE.BufferAttribute(new Uint16Array(C.concat(R)), 1), ring, m }; };
  const kinds = new Map(), kind = (m) => kinds.get(m) || kinds.set(m, make(m)).get(m);
  /** m x m points st metres apart from (X, Y) on; at(i, j): [height, slope east, slope north, aLand]. */
  const mesh = (X, Y, m, st, at, near) => {
    const { I, J, ring } = kind(m), N = m * m + ring.length, P = new Float32Array(3 * N), Q = new Float32Array(3 * N), A = new Float32Array(2 * N);
    for (let j = 0, k = 0; j < m; j++) for (let i = 0; i < m; i++, k++) { const [z, gx, gy, a, b] = at(i, j), q = Math.hypot(gx, 1, gy); P[3 * k] = X + i * st; P[3 * k + 1] = z; P[3 * k + 2] = -(Y + j * st); Q[3 * k] = -gx / q; Q[3 * k + 1] = 1 / q; Q[3 * k + 2] = gy / q; A[2 * k] = a; A[2 * k + 1] = b; }
    ring.forEach((a, i) => { const k = m * m + i; for (let q = 0; q < 3; q++) { P[3 * k + q] = P[3 * a + q]; Q[3 * k + q] = Q[3 * a + q]; } P[3 * k + 1] -= st * 0.8 + 0.4; A[2 * k] = A[2 * a]; A[2 * k + 1] = A[2 * a + 1]; });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.BufferAttribute(Q, 3)); g.setAttribute('uv', new THREE.BufferAttribute(A, 2)); g.setIndex(I); g.computeBoundingSphere(); const c = g.boundingSphere.center; list.push({ g, near, fine: st === 1 ? [I, J] : null, mouth: land.mouths.some((q) => Math.hypot(q.x - c.x, q.y + c.z) < 40) });
  };
  land.blocks.forEach(([ci, cj], b) => {
    const o = b * MM, X = x0 + ci * CHUNK, Y = y0 + cj * CHUNK; let near = 99; for (let k = o; k < o + MM; k += 2) near = Math.min(near, D[k]); const st = near < 20 ? 1 : 2, h = (i, j) => H[o + j * M + i];
    mesh(X, Y, CHUNK / st + 1, st, (i, j) => { i *= st; j *= st; const k = o + j * M + i, z = H[k], s = S[k], d = D[k], i0 = Math.max(0, i - 1), i1 = Math.min(CHUNK, i + 1), j0 = Math.max(0, j - 1), j1 = Math.min(CHUNK, j + 1), gx = (h(i1, j) - h(i0, j)) / (i1 - i0), gy = (h(i, j1) - h(i, j0)) / (j1 - j0);
      if (s < 0) return [z, gx, gy, d, d]; const on = road.kind[s]; if (on === TUNNEL || on === BRIDGE) return [z, gx, gy, Math.max(6, d), on === TUNNEL && road.inside(s) < 3 ? 0.06 : 6];
      const p = road.at(s), q = Math.cos(p.th) * (Y + j - p.y) - Math.sin(p.th) * (X + i - p.x) > 0 ? 1 : 0, e = edge[q][s]; return [z, gx, gy, d, d < 12 ? d - Math.max(0, z - e) * LEAN - 0.12 * smooth(0, 0.3, z - e) : d]; }, near); });
  // away from the road: large squares, and small ones where a large one does not fit
  const done = new Uint8Array(cw * ch), F = 4, rough = (ci, cj, n) => { const st = 8, X = x0 + ci * CHUNK, Y = y0 + cj * CHUNK, m = n * CHUNK / st + 1, Z = new Float32Array((m + 2) * (m + 2)); for (let j = -1; j <= m; j++) for (let i = -1; i <= m; i++) Z[(j + 1) * (m + 2) + i + 1] = land.open(X + i * st, Y + j * st); const h = (i, j) => Z[(j + 1) * (m + 2) + i + 1]; mesh(X, Y, m, st, (i, j) => [h(i, j), (h(i + 1, j) - h(i - 1, j)) / (2 * st), (h(i, j + 1) - h(i, j - 1)) / (2 * st), 99, 99], 99); };
  for (let j = 0; j + F <= ch; j += F) for (let i = 0; i + F <= cw; i += F) { let ok = true; for (let b = 0; b < F && ok; b++) for (let a = 0; a < F; a++) if (B[(j + b) * cw + i + a] >= 0) ok = false; if (!ok) continue; rough(i, j, F); for (let b = 0; b < F; b++) for (let a = 0; a < F; a++) done[(j + b) * cw + i + a] = 1; }
  for (let j = 0; j < ch; j++) for (let i = 0; i < cw; i++) if (B[j * cw + i] < 0 && !done[j * cw + i]) rough(i, j, 1);
  return list;
}

/** A coarser ring round the hole (in plan coordinates): the cells wholly inside it are left out. */
export function ringMesh(grid, hole, sink = 0) {
  const { w, h, step } = grid, P = new Float32Array(3 * w * h), Q = new Float32Array(3 * w * h), U = new Float32Array(2 * w * h).fill(99), I = [], inside = (x, y, m) => x > hole.x0 + m && x < hole.x1 - m && y > hole.y0 + m && y < hole.y1 - m;
  for (let j = 0, k = 0; j < h; j++) for (let i = 0; i < w; i++, k++) { const x = grid.x0 + i * step, y = grid.y1 - j * step, dx = (grid.get(i - 1, j) - grid.get(i + 1, j)) / (2 * step), dz = (grid.get(i, j - 1) - grid.get(i, j + 1)) / (2 * step), q = Math.hypot(dx, 1, dz); P[3 * k] = x; P[3 * k + 1] = grid.v[k] - (inside(x, y, 0.01) ? sink : 0); P[3 * k + 2] = -y; Q[3 * k] = dx / q; Q[3 * k + 1] = 1 / q; Q[3 * k + 2] = dz / q; }
  for (let j = 0; j < h - 1; j++) for (let i = 0; i < w - 1; i++) { const x = grid.x0 + i * step, y = grid.y1 - j * step; if (inside(x, y, step) && inside(x + step, y - step, step)) continue; const a = j * w + i, b = a + 1, c = a + w, d = c + 1; I.push(a, c, b, b, c, d); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.BufferAttribute(Q, 3)); g.setAttribute('uv', new THREE.BufferAttribute(U, 2)); g.setIndex(I); return g;
}

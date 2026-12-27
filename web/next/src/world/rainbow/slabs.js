// The decks as solids: asphalt, walls, the girders under them, the toothed joints. All of it follows the strips of deck.js.
import * as THREE from 'three';
import { M } from '../town/bricks.js';
import { HALF, LAND } from './deck.js';

export const CHUNK = 160;               // m of road in one mesh
class Mesh { constructor(extra = 0) { this.p = []; this.n = []; this.u = []; this.e = []; this.i = []; this.k = 0; this.extra = extra; }
  v(p, n, u, e) { this.p.push(...p); this.n.push(...n); this.u.push(...u); if (this.extra) this.e.push(...e); return this.k++; }
  build(name) { if (!this.i.length) return null; const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(this.u, 2)); if (this.extra) g.setAttribute(name, new THREE.Float32BufferAttribute(this.e, this.extra)); g.setIndex(this.i); g.computeBoundingSphere(); return g; } }
export function* chunks(a, b, size = CHUNK) { for (let s = Math.floor(a / size) * size; s < b; s += size) yield [Math.max(a, s), Math.min(b, s + size)]; }
const stations = (a, b, step) => { const n = Math.max(1, Math.ceil((b - a) / step)); return Array.from({ length: n + 1 }, (_, i) => a + (b - a) * i / n); };

/** The asphalt of a strip from s = a to b, wall to wall. aRoad: (0 ours, 1 the other way's, 2 the ramp of the entrance, 3 a side road; to the wall on
 *  the left; the middle of the entrance's lane or -99; curvature). aSide: on ours (the line left of the middle lane of the 湾岸線; the middle of the
 *  lane from the east), on a side road (its lanes, 0). */
export function asphalt(road, S, a, b) {
  const G = new Mesh(6), T = road.strips, kind = road.kind || (S === T.main ? 0 : S === T.other ? 1 : 2), R = T.ramp, B = road.B, wide = kind === 0 && a < B.merge2[1] + 70, ss = stations(a, b, 1), half = kind === 3 ? S.n * 1.75 : HALF;
  const inner = kind === 2 ? [-1.75, -0.9, 0, 0.9, 1.75] : kind === 3 ? Array.from({ length: S.n * 2 + 1 }, (_, i) => -half + i * 1.75) : [-HALF, -2.6, -1.75, -0.9, 0, 0.9, 1.75, 2.6, HALF], far = wide ? [0.78, 0.56, 0.34, 0.14] : [];
  for (const s of ss) { const L = S.k > 0 ? S.l(s) : S.r(s), Q = S.k > 0 ? S.r(s) : S.l(s), p = road.at(s), bump = (e) => road.rough(s, S.c(s) + e), near = kind === 0 && s < B.merge[1] + 20 && s > road.nose - 30 ? R.c(Math.min(s, B.ramp[1])) : -99, low = kind === 3 && road.starts && s < road.starts ? -0.02 : kind === 3 && road.ends && s > road.ends ? -0.02 : 0;
    const x = kind === 0 ? [road.eo(s), road.jo(s)] : kind === 3 ? [S.n, 0] : [0, 0]; for (const e of [-Q - 0.06, ...far.map((k) => -HALF - (Q - HALF) * k), ...inner, (half + Math.max(L, half + 0.5)) / 2, L + 0.06]) { const P = road.point(S, s, e, bump(e) + low), A = road.point(S, s + 0.5, e), C0 = road.point(S, s - 0.5, e), C = road.point(S, s, e + 0.5), D = road.point(S, s, e - 0.5), f = [A[0] - C0[0], A[1] - C0[1], A[2] - C0[2]], l = [C[0] - D[0], C[1] - D[1], C[2] - D[2]], n = [f[1] * l[2] - f[2] * l[1], f[2] * l[0] - f[0] * l[2], f[0] * l[1] - f[1] * l[0]], q = Math.hypot(...n) * (n[1] < 0 ? -1 : 1); G.v(P, n.map((v) => v / q), [e, s], [kind, L, near, p.kappa, ...x]); } }
  const w = inner.length + far.length + 3; for (let j = 0; j < ss.length - 1; j++) for (let i = 0; i < w - 1; i++) { const k = j * w + i; G.i.push(k, k + w, k + 1, k + 1, k + w, k + w + 1); }
  const g = G.build('aAll'), A = g.getAttribute('aAll').array, n = A.length / 6, u = new Float32Array(4 * n), v = new Float32Array(2 * n); for (let i = 0; i < n; i++) { for (let k = 0; k < 4; k++) u[4 * i + k] = A[6 * i + k]; v[2 * i] = A[6 * i + 4]; v[2 * i + 1] = A[6 * i + 5]; } g.deleteAttribute('aAll'); g.setAttribute('aRoad', new THREE.BufferAttribute(u, 4)); g.setAttribute('aSide', new THREE.BufferAttribute(v, 2)); return g;
}

/** What a profile leaves behind along the road: prof(s) -> [[e, h]...], seen from outside in that order (to the left of the order's direction, looking along s). */
export function sweep(G, road, S, a, b, prof, step = 2) {
  const ss = stations(a, b, step), rows = ss.map((s) => ({ s, q: prof(s).map(([e, h]) => [e, h, road.point(S, s, e, h)]) })), n = rows[0].q.length;
  let v0 = 0; for (let i = 0; i < n - 1; i++) { const at = rows.map(({ s, q }) => { const [e0, h0, P] = q[i], [e1, h1, Q] = q[i + 1], th = road.at(s).th, de = e1 - e0, dh = h1 - h0, l = Math.hypot(de, dh) || 1, N = [-Math.sin(th) * -dh / l, de / l, -(Math.cos(th) * -dh / l)]; return [G.v(P, N, [s, v0]), G.v(Q, N, [s, v0 + l])]; }); v0 += Math.hypot(rows[0].q[i + 1][0] - rows[0].q[i][0], rows[0].q[i + 1][1] - rows[0].q[i][1]); for (let j = 0; j < at.length - 1; j++) G.i.push(at[j][0], at[j][1], at[j + 1][0], at[j][1], at[j + 1][1], at[j + 1][0]); }
}
/** A strip's end, closed. */
export const shape = () => new Mesh();

/** All walls: [{S, side (1: to the left of our direction), a, b, rail (low, with pipes on it), w(s)}]. */
export function walls(road) {
  const out = [], full = () => 0.4, put = (S, side, a, b, w, j0 = 1e9, j1 = 1e9) => { for (const [p, q, rail] of [[a, Math.min(b, j0), false], [Math.max(a, j0), Math.min(b, j1), true], [Math.max(a, j1), b, false]]) if (q > p + 0.5) out.push({ S, side, a: p, b: q, rail, w, e: side > 0 ? (S.k > 0 ? S.l : S.r) : S.k > 0 ? S.r : S.l }); };
  if (road.kind === 3) { const S = road.strips.main, c = [0, ...(road.cut || []), road.len]; for (let i = 0; i < c.length; i += 2) put(S, 1, c[i], c[i + 1], full); put(S, -1, road.shut || 0, road.name === 'K' ? road.ends : road.len, full); return out; }
  const { main, other, ramp } = road.strips, B = road.B, [j0, j1] = [B.joint, B.bridge[1]], gap = (s) => -other.c(s) - main.r(s) - other.r(s), half = (s) => (s < other.s0 || s > other.s1 || gap(s) < 0.2 ? 0.4 : Math.min(0.4, gap(s) / 2));
  const n = road.nose; put(main, 1, 0, n - 3, full, j0, j1); put(main, 1, n + 1, road.len, full, j0, j1); put(main, -1, 0, B.nose - 0.1, full); put(main, -1, B.nose + 5.1, B.nose2 - 5.1, full); put(main, -1, B.nose2 + 0.1, road.len, half, j0, j1); put(other, -1, other.s0, other.s1, full, j0, j1); put(other, 1, other.s0, other.s1, half, j0, j1); put(ramp, 1, ramp.s0, n + 1, full, j0, j1);
  let c = ramp.s1 - 2; while (ramp.c(c) - 2.35 < main.l(c) + 0.85 && c > ramp.s0) c -= 1; put(ramp, -1, ramp.s0, c, full, j0, j1); return out;
}
/** A wall's concrete between a and b. */
export function wall(G, road, W, a, b) {
  const H = W.rail ? 0.30 : road.B.wall[1], k = W.side, P = (s) => { const e = W.e(s), w = W.w(s); return [[e, -0.03], [e + Math.min(0.09, w * 0.3), H * 0.9], [e + Math.min(0.12, w * 0.35), H], [e + w, H], [e + w, -0.6]].map(([x, h]) => [k * x, h]); };
  sweep(G, road, W.S, a, b, k > 0 ? P : (s) => P(s).reverse());
}
/** The girder under a strip: a box with wings. */
export function girder(G, road, S, a, b) {
  const [j0, j1] = road.kind === 3 ? [1e9, 1e9] : road.B.bridge, P = (s) => { const l = (S.k > 0 ? S.l : S.r)(s) + 0.4, r = (S.k > 0 ? S.r : S.l)(s) + 0.4, w = l + r, on = s > j0 - 1 && s < j1 + 1, D = on ? 1.5 : 2.6; return [[l, -0.55], [l - 0.05, -0.85], [l - 0.24 * w, -1.15], [l - 0.28 * w, -D], [-r + 0.28 * w, -D], [-r + 0.24 * w, -1.15], [-r + 0.05, -0.85], [-r, -0.55]]; }; sweep(G, road, S, a, b, P, 4);
}

/** The steel of the joints, for the kit K (axes of the world). */
export function joints(K, road) {
  for (const S of Object.values(road.strips)) for (const [s, deep] of road.joints) {
    if (s < S.s0 + 1 || s > S.s1 - 1) continue; const L = (S.k > 0 ? S.l : S.r)(s), R = (S.k > 0 ? S.r : S.l)(s), big = road.big.includes(s), H = 0.012, at = (ds, e) => road.point(S, s + ds, e, road.rough(s + ds, S.c(s) + e) + H + (big ? 0 : 0)); void deep;
    const bar = (a, b, m) => { m(); for (let e = -R; e < L - 0.01; e += 1) { const f = Math.min(L, e + 1); K.poly([at(a, f), at(a, e), at(b, e), at(b, f)], [[f, a], [e, a], [e, b], [f, b]]); } };
    const steel = () => K.mat(M.metal, [0.34, 0.33, 0.31], 0.3, 0.9, 0.2, 0), dark = () => K.mat(M.plastic, [0.018, 0.018, 0.018], 0.3), tar = () => K.mat(M.mortar, [0.05, 0.05, 0.05], 0.5), dull = () => K.mat(M.mortar, [0.085, 0.082, 0.078], 0.5);      // the small ones: steel under dust and rubber
    if (!big) { bar(-0.26, -0.07, tar); bar(-0.07, -0.03, dull); bar(-0.03, 0.03, dark); bar(0.03, 0.07, dull); bar(0.07, 0.26, tar); continue; }
    bar(-0.62, -0.17, steel); bar(0.17, 0.62, steel); bar(-0.17, 0.17, dark); const t = 0.16, up = (ds, e) => { const p = at(ds, e); p[1] += 0.006; return p; }; steel(); for (let e = -R + t; e < L - t; e += 2 * t) { K.poly([up(-0.17, e + t * 0.8), up(-0.17, e - t * 0.8), up(0.13, e - 0.03), up(0.13, e + 0.03)]); K.poly([up(-0.13, e + t + 0.03), up(-0.13, e + t - 0.03), up(0.17, e + t * 0.2), up(0.17, e + t * 1.8)]); }
  }
}

// ------------------------------------------------------------------ the trench of the 湾岸線 and its tunnel
/** The faces of a trench, or of the bank under a road just above the ground, behind the wall W between a and b. free: there is another road beyond it, not the city. */
export function bank(G, road, W, a, b, free) {
  const k = W.side, S = W.S, cut = (s) => !free && S.z(s) < LAND + 0.3, P = (s) => { const e = W.e(s) + 0.4, up = LAND + 1.0 - S.z(s); return (cut(s) ? [[e, 0.9], [e + 0.12, Math.max(0.96, up)], [e + 0.6, Math.max(0.96, up)], [e + 0.6, LAND - S.z(s) - 0.4]] : [[e, -0.5], [e, -0.5], [e, -0.5], [e, Math.min(-0.5, LAND - 5 - S.z(s))]]).map(([x, h]) => [k * x, h]); };
  let p = a; while (p < b) { const c = cut(p); let q = p; while (q < b && cut(q) === c) q += 2; q = Math.min(q, b); if (q > p + 0.5 && S.z(p) < LAND + 3.6) sweep(G, road, S, p, q, c ? (k > 0 ? P : (s) => P(s).reverse()) : (k > 0 ? (s) => P(s).slice(2) : (s) => P(s).slice(2).reverse())); p = q; }
}
/** The strip between two roads: from the wall on the right of S, w(s) wide, h above it at its two edges. */
export function median(G, road, S, a, b, w, h0 = () => 0.42, h1 = h0) { if (b > a + 1) sweep(G, road, S, a, b, (s) => { const e = -S.r(s) - 0.36; return [[e - w(s) - 0.08, h1(s)], [e, h0(s)]]; }, 4); }
export const ROOM = 5.6;               // m: from the asphalt to the ceiling
/** The inside of a tunnel between a and b: up the left wall, along the ceiling and down the right one. */
export function tube(G, road, S, a, b) { sweep(G, road, S, a, b, (s) => { const l = S.l(s) + 0.38, r = S.r(s) + 0.38; return [[l, 0.5], [l, ROOM - 0.7], [l - 0.7, ROOM], [-r + 0.7, ROOM], [-r, ROOM - 0.7], [-r, 0.5]]; }, 6); }

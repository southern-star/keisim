// The hanging part of レインボーブリッジ: two towers, two main cables, the hangers and the stiffening truss with the lower deck in it.
// Where it stands and what it measures is read from PLATEAU's model of the bridge (towers 128 m high, 570 m apart, cables 28.9 m
// apart, hangers every 10 m), its lattice and its details are built from what is generally known of it. The upper deck itself is
// slabs.js. t: metres along the axis of the bridge from its middle, n: metres to the left of it.
import * as THREE from 'three';
import { M } from '../town/bricks.js';

export const TOWERS = [-279.3, 290.5], TOP = 128, CABLE = 14.45, ENDS = [-396, 401], LOW = 9.2;       // LOW: the lower deck lies so far below the upper one
const STEEL = [0.80, 0.80, 0.775], GREY = [0.58, 0.59, 0.58];
// the cables as measured: [t, height]
const SAG = [[-404, 46], [-380, 61.5], [-360, 75.3], [-340, 88.7], [-320, 102.7], [-300, 115], [-279.3, 127.2], null, [290.5, 127.2], [320, 108.8], [340, 94.3], [360, 81], [380, 68.6], [409, 51]];
/** Height of the main cables. */
export function cable(t) { if (t > TOWERS[0] && t < TOWERS[1]) { const m = (TOWERS[0] + TOWERS[1]) / 2, h = (TOWERS[1] - TOWERS[0]) / 2; return 69.7 + 57.5 * ((t - m) / h) ** 2; } for (let i = 1; i < SAG.length; i++) { const a = SAG[i - 1], b = SAG[i]; if (a && b && t >= a[0] && t <= b[0]) return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]); } return t < 0 ? 46 : 51; }

export class Axis {
  constructor(road) {
    const [cx, cy, ux, uy] = road.B.axis; Object.assign(this, { cx, cy, ux, uy, road }); this.S = [];
    // where along the road each t lies, and how high the deck is there
    let hint = null; for (let t = -430; t <= 430; t += 5) { const [x, y] = this.xy(t, -6.5 * 0); const q = road.project(x, y, hint, [0, 0]); hint = q[0]; this.S.push([q[0], road.level(q[0])]); }
  }
  xy(t, n) { return [this.cx + this.ux * t - this.uy * n, this.cy + this.uy * t + this.ux * n]; }
  at(t, n, y) { const [a, b] = this.xy(t, n); return [a, y, -b]; }
  look(t, k) { const u = Math.min(this.S.length - 1.001, Math.max(0, (t + 430) / 5)), i = Math.floor(u), f = u - i; return this.S[i][k] + (this.S[i + 1][k] - this.S[i][k]) * f; }
  s(t) { return this.look(t, 0); }
  z(t) { return this.look(t, 1); }
}

/** A bar with a rectangular section from a to b (world axes): w across, h upright. */
export function beam(K, a, b, w, h) {
  const d = b.map((x, i) => x - a[i]), L = Math.hypot(...d) || 1, D = d.map((x) => x / L), side = Math.abs(D[1]) > 0.98 ? (K.side || [1, 0, 0]) : (() => { const q = [-D[2], 0, D[0]], l = Math.hypot(...q); return q.map((x) => x / l); })(), up = [side[1] * D[2] - side[2] * D[1], side[2] * D[0] - side[0] * D[2], side[0] * D[1] - side[1] * D[0]];
  const P = (o, u, v) => o.map((x, i) => x + side[i] * u * w / 2 + up[i] * v * h / 2), c = [[-1, -1], [1, -1], [1, 1], [-1, 1]]; for (let i = 0; i < 4; i++) { const p = c[i], q = c[(i + 1) % 4], n = [0, 1, 2].map((k) => side[k] * (p[0] + q[0]) / 2 + up[k] * (p[1] + q[1]) / 2), f = [P(a, ...p), P(a, ...q), P(b, ...q), P(b, ...p)], e = f[1].map((x, k) => x - f[0][k]), g = f[3].map((x, k) => x - f[0][k]), m = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]]; K.poly(m[0] * n[0] + m[1] * n[1] + m[2] * n[2] > 0 ? f : f.reverse()); }
}

/** An upright shaft with rounded corners: rings of [y, half along, half across, middle n]. */
function shaft(K, A, t, rings, r = 0.9, seg = 4) {
  const C = []; for (let q = 0; q < 4; q++) for (let i = 0; i <= seg; i++) { const a = (q + i / seg) * Math.PI / 2; C.push([Math.cos(a), Math.sin(a), q]); } const sx = [1, -1, -1, 1], sy = [1, 1, -1, -1], n = C.length; let last = null;
  for (const [y, ht, hn, mid] of rings) { let u = 0, p0 = null; const ids = []; for (let i = 0; i <= n; i++) { const [c, s, q] = C[i % n], a = sx[q] * (ht - r) + c * r, b = sy[q] * (hn - r) + s * r, P = A.at(t + a, mid + b, y), N = [A.ux * c - A.uy * s, 0, -(A.uy * c + A.ux * s)]; if (p0) u += Math.hypot(a - p0[0], b - p0[1]); p0 = [a, b]; ids.push(K.vert(P, N, [u, y])); } if (last) for (let i = 0; i < n; i++) { K.tri(last[i], last[i + 1], ids[i + 1]); K.tri(last[i], ids[i + 1], ids[i]); } last = ids; }
  const [y, ht, hn, mid] = rings.at(-1); K.poly(C.map(([c, s, q]) => A.at(t + sx[q] * (ht - r) + c * r, mid + sy[q] * (hn - r) + s * r, y)));
}
/** A beam between the legs of a tower: from y0 to y1, its lower (and upper) inner corners rounded by R. */
function portal(K, A, t, y0, y1, n, half, R, both) {
  const low = (x) => { const o = Math.abs(x) - (n - R); return y0 - (o > 0 ? R - Math.sqrt(Math.max(0, R * R - o * o)) : 0); }, high = (x) => { if (!both) return y1; const o = Math.abs(x) - (n - R); return y1 + (o > 0 ? R - Math.sqrt(Math.max(0, R * R - o * o)) : 0); }, xs = []; for (let i = 0; i <= 8; i++) xs.push(-n + R * (1 - Math.cos(i * Math.PI / 16))); const all = [...xs, ...xs.map((x) => -x).reverse()];
  for (let i = 0; i < all.length - 1; i++) { const [a, b] = [all[i], all[i + 1]]; if (b - a < 1e-3) continue; for (const e of [1, -1]) { const q = [A.at(t + e * half, a, low(a)), A.at(t + e * half, b, low(b)), A.at(t + e * half, b, high(b)), A.at(t + e * half, a, high(a))]; K.poly(e > 0 ? q : q.reverse()); }
    K.poly([A.at(t - half, a, low(a)), A.at(t - half, b, low(b)), A.at(t + half, b, low(b)), A.at(t + half, a, low(a))]); K.poly([A.at(t + half, a, high(a)), A.at(t + half, b, high(b)), A.at(t - half, b, high(b)), A.at(t - half, a, high(a))]); }
}

/** kit(name): the kit something is put into; wires: [a, b, radius, grey]. */
export function hanging(kit, A, wires) {
  const paint = (K, c = STEEL, s = 0.4) => K.mat(M.paint, c, s);
  // ------------------------------------------------------------------ the towers
  for (const t of TOWERS) {
    const K = kit(`tower${t}`), z = A.z(t); K.side = [A.ux, 0, -A.uy]; paint(K); for (const e of [1, -1]) shaft(K, A, t, [[5.5, 3.3, 3.1, e * 15.7], [30, 3.0, 2.95, e * 15.62], [z + 6, 2.8, 2.8, e * 15.5], [TOP, 2.55, 2.6, e * 15.35]]);
    portal(K, A, t, 117.2, TOP - 0.2, 12.8, 2.1, 5.2, false); portal(K, A, t, z - LOW - 8.2, z - LOW - 3.4, 12.8, 2.3, 3.0, true);
    for (const e of [1, -1]) { paint(K, GREY); for (const [y, w] of [[42, 2.95], [84, 2.75], [106, 2.66]]) void y, void w; paint(K); K.at(...A.at(t, e * 14.6, TOP), Math.atan2(A.uy, A.ux)); K.box(-2.2, 2.2, 0, 1.5, -1.3, 1.3); K.box(-1.4, 1.4, 1.5, 2.3, -0.9, 0.9); K.mat(M.lamp, [1, 0.10, 0.05], 0.4, 0.02, 0, 1); K.rod([0, 2.3, 0], [0, 2.75, 0], 0.16, 0.16, 8, true); K.at(0, 0, 0, 0); }
    // handrails round the top, a ladder door in each leg above the deck
    paint(K, GREY); for (const n of [-12.6, 12.6]) void n; for (const e of [1, -1]) for (const h of [0.55, 1.1]) K.rod(A.at(t + e * 2.0, -12.6, TOP - 0.2 + h), A.at(t + e * 2.0, 12.6, TOP - 0.2 + h), 0.04, undefined, 5);
    // the foot in the water
    K.mat(M.concrete, [0.40, 0.39, 0.36], 0.4); shaft(K, A, t, [[-3, 11, 25, 0], [3.2, 11, 25, 0]], 4.5, 5); for (const e of [1, -1]) shaft(K, A, t, [[3.2, 6.2, 6.2, e * 15.7], [5.6, 5.0, 5.0, e * 15.7]], 1.2, 3);
  }
  // ------------------------------------------------------------------ the cables and what hangs on them
  const K = kit('cables'), foot = (t) => A.z(t) - 0.55; for (const e of [1, -1]) {
    const n = e * CABLE, pts = []; for (let t = ENDS[0]; t < ENDS[1]; t += 8) pts.push(t); for (const t of TOWERS) pts.push(t); pts.push(ENDS[1]); pts.sort((a, b) => a - b); paint(K, STEEL, 0.6); for (let i = 1; i < pts.length; i++) if (pts[i] - pts[i - 1] > 0.05) K.rod(A.at(pts[i - 1], n, cable(pts[i - 1])), A.at(pts[i], n, cable(pts[i])), 0.40, undefined, 10);
    for (let t = Math.ceil(ENDS[0] / 10) * 10; t <= ENDS[1]; t += 10) { if (TOWERS.some((q) => Math.abs(q - t) < 5)) continue; const c = cable(t), f = foot(t); if (c < f + 1.2) continue; paint(K, GREY, 0.6); const c1 = cable(t + 0.5), c0 = cable(t - 0.5); K.rod(A.at(t - 0.5, n, c0), A.at(t + 0.5, n, c1), 0.52, undefined, 10, true); for (const d of [-0.22, 0.22]) wires.push([A.at(t + d, n, c), A.at(t + d, n, f), 0.045, 0.52]); }
    for (const h of [0.45, 1.15]) for (let i = 1; i < pts.length; i++) if (h > 1) for (const d of [-0.32, 0.32]) wires.push([A.at(pts[i - 1], n + d, cable(pts[i - 1]) + h), A.at(pts[i], n + d, cable(pts[i]) + h), 0.012, 0.45]);      // the hand ropes along the cable
  }
  // ------------------------------------------------------------------ the truss, ten metres to a panel, and the lower deck
  const T0 = -390, T1 = 400; for (let t = T0; t < T1; t += 10) {
    const Q = kit(`truss${Math.floor((t - T0) / 160)}`), b = t + 10, za = A.z(t), zb = A.z(b), i = (t - T0) / 10; Q.side = [A.ux, 0, -A.uy]; for (const e of [1, -1]) {
      const n = e * CABLE, U = (q, z) => A.at(q, n, z - 0.95), D = (q, z) => A.at(q, n, z - LOW - 0.9); paint(Q); beam(Q, U(t, za), U(b, zb), 0.62, 0.80); beam(Q, D(t, za), D(b, zb), 0.62, 0.80); beam(Q, A.at(t, n, za - 1.3), A.at(t, n, za - LOW - 0.6), 0.42, 0.42); const [p, q] = i % 2 ? [U(t, za), D(b, zb)] : [D(t, za), U(b, zb)]; beam(Q, p, q, 0.46, 0.52);
    }
    paint(Q, GREY); beam(Q, A.at(t, -CABLE, za - 1.9), A.at(t, CABLE, za - 1.9), 0.5, 1.1); beam(Q, A.at(t, -CABLE, za - LOW - 1.3), A.at(t, CABLE, za - LOW - 1.3), 0.5, 1.3);
    // the lower deck: a street on either side, the track of the ゆりかもめ in the middle, a footpath at each edge
    const slab = (n0, n1, h, m) => { m(); Q.poly([A.at(t, n1, za - LOW + h), A.at(t, n0, za - LOW + h), A.at(b, n0, zb - LOW + h), A.at(b, n1, zb - LOW + h)]); }, tar = () => Q.mat(M.mortar, [0.075, 0.075, 0.078], 0.4), grey = () => Q.mat(M.concrete, [0.42, 0.41, 0.39], 0.4); for (const e of [1, -1]) { const o = (a, c, h, m) => slab(Math.min(e * a, e * c), Math.max(e * a, e * c), h, m); o(4.4, 11.6, 0, tar); o(11.6, 13.9, 0.2, grey); }
    slab(-4.4, 4.4, 0.35, () => Q.mat(M.concrete, [0.24, 0.238, 0.23], 0.4)); for (const n of [-2.6, 2.6]) { Q.mat(M.mortar, [0.10, 0.10, 0.10], 0.5); for (const e of [-1.1, 1.1]) beam(Q, A.at(t, n + e, za - LOW + 0.6), A.at(b, n + e, zb - LOW + 0.6), 0.22, 0.5); } for (const e of [1, -1]) { grey(); for (const a of [4.4, 11.5]) beam(Q, A.at(t, e * a, za - LOW + 0.45), A.at(b, e * a, zb - LOW + 0.45), 0.25, 0.9); paint(Q, GREY); for (const h of [0.7, 1.35]) beam(Q, A.at(t, e * 13.8, za - LOW + h), A.at(b, e * 13.8, zb - LOW + h), 0.06, 0.06); }
    Q.mat(M.paint, GREY, 0.4); Q.poly([A.at(t, -13.9, za - LOW - 0.7), A.at(t, 13.9, za - LOW - 0.7), A.at(b, 13.9, zb - LOW - 0.7), A.at(b, -13.9, zb - LOW - 0.7)]);
  }
}
/** Ropes as ribbons for wireMaterial(). */
export function ropes(list) {
  const p = [], n = [], u = [], c = [], I = []; for (const [a, b, r, grey] of list) { const d = b.map((x, i) => x - a[i]), l = Math.hypot(...d), T = d.map((x) => x / l), m = Math.max(1, Math.ceil(l / 12)); let k = p.length / 3; for (let i = 0; i <= m; i++) for (const e of [-1, 1]) { p.push(...a.map((x, q) => x + d[q] * i / m)); n.push(...T); u.push(e, r); c.push(grey); } for (let i = 0; i < m; i++, k += 2) I.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(u, 2)); g.setAttribute('aC', new THREE.Float32BufferAttribute(c, 1)); g.setIndex(I); g.computeBoundingSphere(); return g;
}

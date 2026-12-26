// The building kit of the town: boxes, prisms and panels in an object's own frame, gathered into one set of arrays.
// Every face carries its material, its tint and a few parameters in its vertices. No three.js here: this runs in the
// builder's thread (builder.js); kit.js holds the material the arrays are drawn with.
export const M = { mortar: 0, lap: 1, brick: 2, block: 3, concrete: 4, wood: 5, slate: 6, kawara: 7, gravel: 8, grass: 9, paint: 16, metal: 17, glass: 18, seam: 19, plastic: 20, cloth: 21, print: 22, tile: 23, lamp: 24, bark: 25, soil: 26 };
export const CELL = 48;      // m: the town is built and dropped in squares of this size
const enc = (c) => c.map((x) => Math.round(255 * Math.sqrt(Math.min(1, Math.max(0, x)))));

class Buf { constructor(T, k) { this.T = T; this.k = k; this.a = new T(k * 4096); this.n = 0; } push(...v) { if (this.n + v.length > this.a.length) { const b = new this.T(this.a.length * 2); b.set(this.a); this.a = b; } for (const x of v) this.a[this.n++] = x; } done() { return this.a.slice(0, this.n); } }
class Chunk { constructor() { this.p = new Buf(Float32Array, 3); this.nn = new Buf(Int8Array, 4); this.u = new Buf(Float32Array, 2); this.A = new Buf(Uint8Array, 4); this.B = new Buf(Uint8Array, 4); this.i = new Buf(Uint32Array, 3); this.k = 0; } }

export class Kit {
  constructor() { this.ch = new Chunk(); this.at(0, 0, 0, 0); }
  /** Frame of what follows: origin (three.js x, y, z) and the direction its front (+z) faces, as rotation.y. */
  at(x, y, z, rot) { this.x = x; this.y = y; this.z = z; this.c = Math.cos(rot); this.s = Math.sin(rot); this.rot = rot; return this; }
  /** lift(x, z): how much higher the land is there, in a town with slopes; what is built follows it. */
  world(p) { const x = this.x + this.c * p[0] + this.s * p[2], z = this.z - this.s * p[0] + this.c * p[2]; return [x, this.y + p[1] + (this.lift ? this.lift(x, z) : 0), z]; }
  /** Set the look: material, tint (linear), seed 0..1 and three parameters 0..1. */
  mat(m, tint = [0.5, 0.5, 0.5], seed = 0, a = 0, b = 0, c = 0) { this.ma = [...enc(tint), m]; this.mb = [seed, a, b, c].map((x) => Math.max(0, Math.min(255, Math.round(255 * x)))); return this; }
  vert(p, n, u) { const C = this.ch, w = this.world(p); C.p.push(...w); C.nn.push(Math.round(127 * (this.c * n[0] + this.s * n[2])), Math.round(127 * n[1]), Math.round(127 * (-this.s * n[0] + this.c * n[2])), 0); C.u.push(u[0], u[1]); C.A.push(...this.ma); C.B.push(...this.mb); return C.k++; }
  tri(a, b, c) { this.ch.i.push(a, b, c); }
  /** A flat polygon, counter-clockwise seen from outside; uv: metres on the face (u to the right, v up) unless given. */
  poly(ps, uv = null, nor = null) {
    const [a, b, c] = ps, e = b.map((x, i) => x - a[i]), f = c.map((x, i) => x - a[i]); let n = nor || [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]; const l = Math.hypot(...n) || 1; n = n.map((x) => x / l);
    let T = Math.abs(n[1]) > 0.98 ? [1, 0, 0] : [n[2], 0, -n[0]]; const tl = Math.hypot(...T); T = T.map((x) => x / tl); const B = [n[1] * T[2] - n[2] * T[1], n[2] * T[0] - n[0] * T[2], n[0] * T[1] - n[1] * T[0]], dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    const id = ps.map((p, i) => this.vert(p, n, uv ? uv[i] : [dot(p, T), dot(p, B)])); for (let i = 1; i < ps.length - 1; i++) this.tri(id[0], id[i], id[i + 1]);
  }
  /** faces: any of 'f' front +z, 'b' back, 'l' left -x, 'r' right, 't' top, 'd' bottom. */
  box(x0, x1, y0, y1, z0, z1, faces = 'fblrt') {
    const P = (x, y, z) => [x, y, z];
    for (const f of faces) {
      if (f === 'f') this.poly([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)]); else if (f === 'b') this.poly([P(x1, y0, z0), P(x0, y0, z0), P(x0, y1, z0), P(x1, y1, z0)]);
      else if (f === 'l') this.poly([P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1), P(x0, y1, z0)]); else if (f === 'r') this.poly([P(x1, y0, z1), P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1)]);
      else if (f === 't') this.poly([P(x0, y1, z1), P(x1, y1, z1), P(x1, y1, z0), P(x0, y1, z0)]); else this.poly([P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)]);
    }
  }
  /** A round bar from a to b (radius r0 -> r1), smooth shaded. */
  rod(a, b, r0, r1 = r0, seg = 8, caps = false) {
    const d = b.map((x, i) => x - a[i]), L = Math.hypot(...d) || 1, D = d.map((x) => x / L), q = Math.abs(D[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]; let X = [D[1] * q[2] - D[2] * q[1], D[2] * q[0] - D[0] * q[2], D[0] * q[1] - D[1] * q[0]]; const l = Math.hypot(...X); X = X.map((x) => x / l); const Y = [D[1] * X[2] - D[2] * X[1], D[2] * X[0] - D[0] * X[2], D[0] * X[1] - D[1] * X[0]], ids = [];
    for (let i = 0; i <= seg; i++) { const t = i / seg * Math.PI * 2, n = X.map((x, k) => x * Math.cos(t) + Y[k] * Math.sin(t)); ids.push(this.vert(a.map((x, k) => x + n[k] * r0), n, [t * r0, 0]), this.vert(b.map((x, k) => x + n[k] * r1), n, [t * r0, L])); }
    for (let i = 0; i < seg; i++) { const k = 2 * i; this.tri(ids[k], ids[k + 2], ids[k + 1]); this.tri(ids[k + 1], ids[k + 2], ids[k + 3]); }
    if (caps) { const ring = (c, r, s) => Array.from({ length: seg }, (_, i) => { const t = s * i / seg * Math.PI * 2; return c.map((x, k) => x + (X[k] * Math.cos(t) + Y[k] * Math.sin(t)) * r); }); this.poly(ring(b, r1, 1)); this.poly(ring(a, r0, -1)); }
  }
  /** The arrays of what was built: {p, n, u, A, B, i}, or null when there is nothing. */
  take() { const C = this.ch; this.ch = new Chunk(); return C.k ? { p: C.p.done(), n: C.nn.done(), u: C.u.done(), A: C.A.done(), B: C.B.done(), i: C.i.done() } : null; }
}
/** A kit that builds nothing: what is written to it costs little and is forgotten. */
export class Sink extends Kit { vert() { return 0; } tri() {} poly() {} box() {} rod() {} }

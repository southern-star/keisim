// The lie of the land under a town with slopes: heights on a coarse grid (the export's `terrain`, metres above its `low`),
// made smooth once and then read by straight lines between points a metre apart. What stands or drives there adds it to the
// heights that streets.js knows: asphalt, kerbs and lots keep their own as in a flat town. No three.js here: the builder's
// thread uses it too. KeiSim plan coordinates (x east, y north), z up.
const SUB = 4;

export class Land {
  /** t: {x0, y0, step, w, h, z: base64 of int16 row by row from the south, unit (m, 1 mm if not told)}; fine: smoothed, else as it is. */
  constructor(t, fine = true) {
    const raw = atob(t.z), n = t.w * t.h, u = t.unit || 0.001, a = new Float32Array(n), b = Uint8Array.from(raw, (c) => c.charCodeAt(0)), v = new DataView(b.buffer); for (let i = 0; i < n; i++) a[i] = v.getInt16(2 * i, true) * u;
    this.x0 = t.x0; this.y0 = t.y0; this.low = t.low; if (!fine) { this.step = t.step; this.w = t.w; this.h = t.h; this.a = a; return; }
    // Catmull-Rom between the points, first along the rows, then between them
    const W = (t.w - 1) * SUB + 1, H = (t.h - 1) * SUB + 1, K = Array.from({ length: SUB }, (_, i) => { const s = i / SUB; return [(-s + 2 * s * s - s * s * s) / 2, (2 - 5 * s * s + 3 * s * s * s) / 2, (s + 4 * s * s - 3 * s * s * s) / 2, (-s * s + s * s * s) / 2]; });
    const c = (i, m) => (i < 0 ? 0 : i > m ? m : i), row = new Float32Array(W * t.h), o = new Float32Array(W * H);
    for (let j = 0; j < t.h; j++) for (let i = 0; i < W; i++) { const q = Math.floor(i / SUB), k = K[i % SUB], r = j * t.w, m = t.w - 1; row[j * W + i] = k[0] * a[r + c(q - 1, m)] + k[1] * a[r + c(q, m)] + k[2] * a[r + c(q + 1, m)] + k[3] * a[r + c(q + 2, m)]; }
    for (let j = 0; j < H; j++) { const q = Math.floor(j / SUB), k = K[j % SUB], m = t.h - 1, r0 = c(q - 1, m) * W, r1 = c(q, m) * W, r2 = c(q + 1, m) * W, r3 = c(q + 2, m) * W; for (let i = 0; i < W; i++) o[j * W + i] = k[0] * row[r0 + i] + k[1] * row[r1 + i] + k[2] * row[r2 + i] + k[3] * row[r3 + i]; }
    this.step = t.step / SUB; this.w = W; this.h = H; this.a = o;
  }
  /** Height of the land at plan (x, y). */
  at(x, y) {
    const { a, w, h } = this; let u = (x - this.x0) / this.step, v = (y - this.y0) / this.step; u = u < 0 ? 0 : u > w - 1.001 ? w - 1.001 : u; v = v < 0 ? 0 : v > h - 1.001 ? h - 1.001 : v;
    const i = Math.floor(u), j = Math.floor(v), s = u - i, t = v - j, o = j * w + i; return (a[o] * (1 - s) + a[o + 1] * s) * (1 - t) + (a[o + w] * (1 - s) + a[o + w + 1] * s) * t;
  }
  /** How steep it is there, towards the east and towards the north. */
  slope(x, y, e = 1.5) { return [(this.at(x + e, y) - this.at(x - e, y)) / (2 * e), (this.at(x, y + e) - this.at(x, y - e)) / (2 * e)]; }
  /** Lifts a set of arrays that was built as if the town were flat (three.js x, y, z from org), and tilts what faces upwards. */
  lift(g, [ox, oy]) { const { p, n } = g; for (let i = 0, k = 0; i < p.length; i += 3, k += 4) { const x = p[i] + ox, y = oy - p[i + 2]; p[i + 1] += this.at(x, y); if (n && n[k + 1] > 60) { const [gx, gy] = this.slope(x, y), a = n[k] - gx * n[k + 1], c = n[k + 2] + gy * n[k + 1], l = 127 / Math.hypot(a, n[k + 1], c); n[k] = a * l; n[k + 1] *= l; n[k + 2] = c * l; } } return g; }
  /** Ground as a sheet of squares of `step` metres that follows the land, h above it (or h(x, y)), wherever want(x, y) (asked at the middle of a square) says so: {position, normal, uv, index}. */
  sheet([x0, y0, x1, y1], step, h, want, [ox, oy]) {
    const W = Math.ceil((x1 - x0) / step), H = Math.ceil((y1 - y0) / step), id = new Int32Array((W + 1) * (H + 1)).fill(-1), P = [], N = [], I = [];
    const at = (i, j) => { const k = j * (W + 1) + i; if (id[k] >= 0) return id[k]; const x = x0 + i * step, y = y0 + j * step, [gx, gy] = this.slope(x, y), l = 1 / Math.hypot(gx, gy, 1); P.push(x - ox, this.at(x, y) + (typeof h === 'function' ? h(x, y) : h), oy - y); N.push(-gx * l, l, gy * l); return (id[k] = P.length / 3 - 1); };
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) if (want(x0 + (i + 0.5) * step, y0 + (j + 0.5) * step)) { const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1); I.push(a, b, c, a, c, d); }
    return { position: Float32Array.from(P), normal: Float32Array.from(N), uv: new Float32Array(P.length / 3 * 2), index: Uint32Array.from(I) };
  }
}

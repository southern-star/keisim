// The road as a surface: one line, 6 km, one way, with everything in (s, d) of the line between its two lanes (s along it, d to
// its left): out of the tunnel of the 湾岸線, up the ramp at 有明 and over the bridge. Beside it lie two more strips of asphalt that
// the other cars use: the other carriageway (d < 0) and the ramp of the entrance that comes in from the left. The other roads of the
// junction (the 湾岸線 both ways, two ramps) have lines of their own. To whoever asks, a place on one of them is (s, d) as well, with
// s beyond SIDE: SIDE for the first, twice that for the second. Heights, middles and how far the walls stand from these are in the
// export every few metres (scripts/export_rainbow.py).
import { Road } from '../../physics/road.js';
import { clamp, lerp, noise2, rng, smooth } from '../../physics/noise.js';

export const HALF = 3.5;                // m: from the line between the lanes to the lines at the edges
const FALL = 0.015;                     // the asphalt falls to the outer wall where the road is straight
export const LAND = 3.4;                // m above the sea: the ground of the city

/** Values every `step` metres from s0 on -> a smooth function of s (held at its ends). */
export function curve(A, s0, step) {
  const n = A.length, q = (i) => A[i < 0 ? 0 : i >= n ? n - 1 : i];
  return (s) => { const u = clamp((s - s0) / step, 0, n - 1), i = Math.min(n - 2, Math.floor(u)), t = u - i, a = q(i - 1), b = q(i), c = q(i + 1), d = q(i + 2); return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t); };
}
/** The same without overshoot, for edges with a step in them. */
const line = (A, s0, step) => (s) => { const u = clamp((s - s0) / step, 0, A.length - 1), i = Math.min(A.length - 2, Math.floor(u)); return lerp(A[i], A[i + 1], u - i); };

export const SIDE = 10000;              // the first s of the first side road

/** What our road and the others have in common: strips with a middle, a height and walls. */
class Slab extends Road {
  constructor(T) { super(T); this.B = T.data.bay; this.tight = true; this.mid = 0; this.big = []; }
  /** The patches and the joints are looked up by the 32 m they lie in. */
  file() { this.near_ = new Map(); const put = (k, s, q) => { const i = Math.floor(s / 32), o = this.near_.get(i) || this.near_.set(i, [[], []]).get(i); if (!o[k].includes(q)) o[k].push(q); }; for (const q of this.patches) for (let s = q[0] - 1; s < q[1] + 9; s += 8) put(0, Math.min(s, q[1] + 1), q); for (const q of this.joints) { put(1, q[0] - 1, q); put(1, q[0] + 1, q); } }
  grade(s) { return (this.level(s + 1) - this.level(s - 1)) / 2; }
  /** Height of a strip e metres to the left (in our direction) of its middle. */
  top(S, s, e) { const b = this.at(clamp(s, 0, this.len)).bank, slope = b - S.k * FALL * (1 - clamp(Math.abs(b) / 0.03, 0, 1)); return S.z(s) + slope * clamp(e, -11, 11); }
  rough(s, d) {
    let h = 0, wl = 14, a = 0.0068; for (let k = 0; k < 6; k++) { h += a * (noise2(s / wl + 31.7 * k, d / (wl * 0.55) + 7.7 * k) - 0.5); wl *= 0.47; a *= 0.64; }
    const c = this.near_.get(Math.floor(s / 32)); if (c) { for (const [s0, s1, d0, d1, up] of c[0]) if (s > s0 - 0.1 && s < s1 + 0.1 && d >= d0 && d <= d1) h += up * smooth(s0 - 0.05, s0 + 0.05, s) * (1 - smooth(s1 - 0.05, s1 + 0.05, s)); for (const [sj, dep] of c[1]) { const u = (s - sj) / 0.16; if (u > -3 && u < 3) h -= dep * Math.exp(-u * u); } }
    const lane = Math.abs(d) - HALF / 2; return h - 0.003 * (Math.exp(-(((lane - 0.75) / 0.28) ** 2)) + Math.exp(-(((lane + 0.75) / 0.28) ** 2)));
  }
  /** Point of a strip: m along the road, e to the left of its middle, h above it, in three.js axes. */
  point(S, s, e, h = 0) { const p = this.at(s), d = S.c(s) + e; return [p.x - Math.sin(p.th) * d, this.top(S, s, e) + h, -(p.y + Math.cos(p.th) * d)]; }
}

/** Another road of the junction, with a line of its own through the middle of its lanes. q: its part of the export; base: what is added to its s. */
export class Side extends Slab {
  constructor(T, q, base) {
    super({ ...T, data: { ...T.data, seed: T.data.seed + base, roads: [{ ...T.data.roads[0], center: q.center }] } }); const st = this.B.step; this.base = base; this.name = q.name; this.n_ = q.lanes; this.kind = 3;
    this.level = curve(q.z, 0, st); this.left = line(q.l, 0, st); this.right = line(q.r, 0, st); this.fill = q.fill ? line(q.fill, 0, st) : null; this.strips = { main: { s0: 0, s1: this.len, c: () => 0, z: this.level, l: this.left, r: this.right, k: 1, n: q.lanes } };
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; for (const [x, y] of q.center) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } this.box = [x0 - 16, y0 - 16, x1 + 16, y1 + 16];
    const rnd = rng(77 + base); this.patches = []; this.joints = []; for (let s = 22; s < this.len - 10; s += 38 + 26 * rnd()) if (this.level(s) > LAND + 2) this.joints.push([s, 0.006 + 0.004 * rnd()]); this.file();
  }
  design(x, y, s, d) { return this.top(this.strips.main, s, d); }
  /** Is (x, y) on it? Then [s, d] in out. */
  on(x, y, hint, out) { const b = this.box; if (x < b[0] || y < b[1] || x > b[2] || y > b[3]) return false; this.project(x, y, hint, out); const [s, d] = out; return s > 0.3 && s < this.len - 0.3 && d < this.left(s) + 2.5 && d > -this.right(s) - 2.5; }
}

export class Deck extends Slab {
  constructor(T) {
    super(T); const B = this.B, st = B.step; this.roofs = true; this.kind = 0;
    this.level = curve(B.z, 0, st); this.left = line(B.left, 0, st); this.right = line(B.right, 0, st); this.od = curve(B.od, 0, st);
    const oz = curve(B.oz, B.other[0], st), rd = curve(B.rd, B.ramp[0], st), rz = curve(B.rz, B.ramp[0], st); this.nose = B.zebra[0] + 1;
    /** The strips: s0..s1, c(s) their middle, z(s), l(s) and r(s) from there to the walls on the driver's left and right, k: 1 our way, -1 the other. */
    this.strips = {
      main: { s0: 0, s1: this.len, c: () => 0, z: this.level, l: this.left, r: this.right, k: 1 },
      other: { s0: B.other[0], s1: B.other[1], c: this.od, z: oz, l: (s) => (s > this.nose && s < B.merge[1] + 55 ? this.left(s) : s > B.bridge[0] - 40 && s < B.bridge[1] + 60 ? this.left(s) : HALF + 0.75), r: this.right, k: -1 },
      ramp: { s0: B.ramp[0], s1: this.nose, c: rd, z: rz, l: () => 2.95, r: () => 2.35, k: 1 },
    };
    this.eo = line(B.eo, 0, st); this.jo = line(B.jo, B.nose2, st); this.fill = line(B.fill, 0, st); this.sides = B.sides.map((q, i) => new Side(T, q, SIDE * (i + 1))); const free = this.free = this.crest(LAND + 2);
    const rnd = rng(77); this.patches = []; for (let s = 40; s < this.len - 20; s += 34 + 90 * rnd()) { const w = 0.9 + 1.5 * rnd(), c = (rnd() - 0.5) * 5.4; this.patches.push([s, s + 1.6 + 7 * rnd() * rnd(), c - w / 2, c + w / 2, 0.003 + 0.003 * rnd()]); }
    // the joints of the viaduct: every span of it, and the wide toothed ones where the hanging part begins and ends
    this.big = [B.joint, B.bridge[1]]; this.joints = []; for (let s = free; s < this.len - 10; s += 38 + 26 * rnd()) if (s < B.bridge[0] - 20 || s > B.bridge[1] + 20) this.joints.push([s, 0.006 + 0.004 * rnd()]); for (const s of this.big) this.joints.push([s, 0.011]); this.joints.sort((a, b) => a[0] - b[0]);
    this.file();
  }
  /** Where the road, coming up out of the trench, is z high. */
  crest(z) { let s = this.B.nose - 200; while (this.level(s) < z) s += 1; return s; }
  side(s) { return this.sides[Math.floor(s / SIDE) - 1]; }
  at(s) { if (s >= SIDE) { const q = this.side(s); return q.at(s - q.base); } return super.at(s); }
  /** (s, d) of a plan point: on our road wherever that is, else on one of the others. yaw: the way it goes, where one passes over another. */
  project(x, y, hint = null, out = [0, 0], yaw = null) {
    if (hint !== null && hint >= SIDE) { const q = this.side(hint); if (q.on(x, y, hint - q.base, out)) { out[0] += q.base; return out; } hint = null; }
    super.project(x, y, hint, out); if (!this.sides || this.ours(out[0], out[1])) return out;
    const o = this._o || (this._o = [0, 0]); let best = null, least = 9; for (const q of this.sides) if (q.on(x, y, null, o)) { const w = yaw === null ? 0 : 1 - Math.cos(q.at(o[0]).th - yaw); if (w < least - 1e-6) { least = w; best = [o[0] + q.base, o[1]]; } }
    if (best) { out[0] = best[0]; out[1] = best[1]; } return out;
  }
  /** Is (s, d) on our road, the other carriageway or the ramp of the entrance? */
  ours(s, d) { if (s < -20 || s > this.len + 20) return false; const { other: O, ramp: R } = this.strips; return (d < this.left(s) + 2.5 && d > -this.right(s) - 2.5) || (s > O.s0 && s < O.s1 && Math.abs(d - O.c(s)) < 14) || (s > R.s0 && s < R.s1 && Math.abs(d - R.c(s)) < 5); }
  wrap(s) { return s >= SIDE ? s : clamp(s, 0, this.len); }
  gap(a, b) { return a - b; }
  /** How far inside the tunnel: metres from its mouth (< 0: outside). */
  inside(s) { return s >= SIDE ? -1e9 : this.B.mouth - s; }
  /** The middle of the lane driven on (a wheel's ground, asked for in the same way, is never off the road). */
  off(s) { return typeof s === 'number' ? HALF / 2 : 0; }
  /** Where a camera can stand on either side: just inside the walls. */
  half(s) { return Math.min(this.left(s), this.right(s)) - 0.4; }
  edge(s, k) { return (k > 0 ? this.left(s) : this.right(s)) - 0.25; }
  grade(s) { if (s >= SIDE) { const q = this.side(s); return q.grade(s - q.base); } return super.grade(s); }

  /** Which strip lies under (s, d). */
  strip(s, d) {
    const S = this.strips; if (d > 4.4 && s > S.ramp.s0 - 4 && s < S.ramp.s1 && d > (this.left(s) + S.ramp.c(s) - 2.35) / 2) return S.ramp;
    return d < -4.4 && s > S.other.s0 - 4 && s < S.other.s1 + 4 && d < (S.other.c(s) + S.other.r(s) - this.right(s)) / 2 ? S.other : S.main;
  }
  design(x, y, s, d) { if (s >= SIDE) { const q = this.side(s); return q.design(x, y, s - q.base, d); } const S = this.strip(s, d); return this.top(S, s, d - S.c(s)); }
  rough(s, d) { if (s >= SIDE) { const q = this.side(s); return q.rough(s - q.base, d); } return super.rough(s, d); }

  beyond() { return false; }
  mu(s, d) { if (s >= SIDE) return lerp(1.02, 0.62, this.wet); const a = Math.abs(d), steel = this.big.some((q) => Math.abs(s - q) < 0.45); return lerp(1.02, 0.62, this.wet) * (steel ? lerp(0.8, 0.5, this.wet) : a < 0.08 || Math.abs(a - HALF) < 0.08 ? lerp(0.92, 0.72, this.wet) : 1); }
  /** Where the car's body meets a wall: how far (x, y) is past it (< 0: free) and the way back, [depth, nx, ny]. */
  rail(x, y, hint) { const q = this.project(x, y, hint, this._r || (this._r = [0, 0])), p = this.at(q[0]), k = q[1] > 0 ? -1 : 1; if (q[0] >= SIDE) return [-1, 0, 0]; return [q[1] > 0 ? q[1] - this.left(q[0]) : -q[1] - this.right(q[0]), -Math.sin(p.th) * k, Math.cos(p.th) * k]; }
}

/** What the cameras ask for the ground: the decks where they are, else the city or the sea. */
export class Shore {
  constructor(road, cover) { this.road = road; this.cover = cover; this.hint = null; }
  heightAt(x, y) {
    const R = this.road, O = R.strips.other, q = R.project(x, y, null, [0, 0]), [s, d] = q; if (s >= SIDE) return R.design(x, y, s, d); const S = R.strip(s, d), e = d - S.c(s), l = S.k > 0 ? S.l(s) : S.r(s), r = S.k > 0 ? S.r(s) : S.l(s);
    if (e < l + 1 && e > -r - 1) return R.top(S, s, e); if (d < 0 && s > O.s0 && s < O.s1 && d > O.c(s) && O.c(s) > -16) return R.level(s);      // on a deck, or over the slot between the two
    if (s < R.free && s > -20 && d < 0 && d > -R.right(s) - 4.5) return R.level(s);      // the strip in the middle of the trench
    return this.cover(x, y) ? LAND : 0; }
}

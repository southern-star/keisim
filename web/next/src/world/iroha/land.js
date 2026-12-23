// The mountain: three nested height grids of the survey (5 m on the slope itself, 25 m round it, 125 m to the horizon),
// and in the squares along the road a 1 m grid in which the road has its bench: cut into the hill above it, filled up
// below it, with retaining walls where the hill is too steep for that. Over a tunnel the hill stays, under a bridge the
// valley does. The tyres, the plants, the cameras and the mesh all ask here.
import { clamp, fbm2, lerp, noise2, smooth } from '../../physics/noise.js';
import { BASE, BRIDGE, GALLERY, MARGIN, OPEN, TUNNEL } from './pass.js';

export class Grid {
  constructor(o, h) { Object.assign(this, o); this.v = h; }
  get(i, j) { return this.v[clamp(j, 0, this.h - 1) * this.w + clamp(i, 0, this.w - 1)]; }
  at(x, y) { const u = clamp((x - this.x0) / this.step, 0, this.w - 1.001), v = clamp((this.y1 - y) / this.step, 0, this.h - 1.001), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, k = j * this.w + i, V = this.v; return (V[k] * (1 - a) + V[k + 1] * a) * (1 - b) + (V[k + this.w] * (1 - a) + V[k + this.w + 1] * a) * b; }
  /** Smooth (a uniform cubic B-spline: the survey's own noise goes with it). */
  soft(x, y) {
    const u = (x - this.x0) / this.step, v = (this.y1 - y) / this.step, i = Math.floor(u), j = Math.floor(v), B = (t) => [(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6], a = B(u - i), b = B(v - j); let s = 0;
    for (let q = 0; q < 4; q++) for (let p = 0; p < 4; p++) s += a[p] * b[q] * this.get(i + p - 1, j + q - 1); return s;
  }
}

/** The .bin of scripts/export_irohazaka.py: gzip, a JSON line about the grids, then their int16 row differences. */
export async function loadGrids(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return readGrids(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}
export function readGrids(buf) {
  const u8 = new Uint8Array(buf), nl = u8.indexOf(10), head = JSON.parse(new TextDecoder().decode(u8.subarray(0, nl))), out = {}; let o = nl + 1;
  for (const k in head) { const g = head[k], n = g.w * g.h, d = new Int16Array(buf, o, n), h = new Float32Array(n); for (let j = 0, i = 0; j < g.h; j++) { let s = 0; for (let e = i + g.w; i < e; i++) { s += d[i]; h[i] = s * g.q - BASE; } } out[k] = new Grid(g, h); o += 2 * n; }
  return out;
}

export const CHUNK = 40;                // m: the squares the mesh is made of
const M = CHUNK + 1, MM = M * M;        // points of a square (its neighbours have the ones on its edge too)
const REACH = 26;                       // m from the road: how far the bench is felt
const UP = 1.15, DOWN = 0.95;           // the steepest cut and fill
export const LAKE = 1269 - BASE;        // the level of 中禅寺湖, west of the road's end
export const ROOF = 7.6;                // m from the road up to the hill over a tunnel, at least

export class Land {
  constructor(road, grids) {
    this.road = road; this.G = grids; let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let s = 0; s < road.len; s += 2) { const p = road.at(s); x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    const lo = (v) => Math.floor((v - 130) / CHUNK) * CHUNK, hi = (v) => Math.ceil((v + 130) / CHUNK) * CHUNK; this.x0 = lo(x0); this.x1 = hi(x1); this.y0 = lo(y0); this.y1 = hi(y1);
    this.cw = (this.x1 - this.x0) / CHUNK; this.ch = (this.y1 - this.y0) / CHUNK; this.build();
  }
  /** The hill as it was before the road: the survey, with the unevenness a 5 m grid does not know. */
  free(x, y) { const z = this.G.near.soft(x, y) + 1.5 * (fbm2(x * 0.085, y * 0.085, 3) - 0.5) + 0.35 * (noise2(x * 0.6, y * 0.6) - 0.5), rim = Math.min(x - this.x0, this.x1 - x, y - this.y0, this.y1 - y); return rim < 60 ? lerp(this.wide(x, y), z, smooth(0, 60, rim)) : z; }
  build() {
    const { cw, ch, x0, y0, road } = this, B = this.B = new Int32Array(cw * ch).fill(-1), L = this.blocks = [], n = road.len, soft = (x, y) => this.G.near.soft(x, y);
    for (let s = 0; s < n; s += 4) { const p = road.at(s), R = REACH + 5; for (let j = Math.floor((p.y - R - y0) / CHUNK); j <= Math.floor((p.y + R - y0) / CHUNK); j++) for (let i = Math.floor((p.x - R - x0) / CHUNK); i <= Math.floor((p.x + R - x0) / CHUNK); i++) if (B[j * cw + i] < 0) { B[j * cw + i] = L.length; L.push([i, j]); } }
    const N = L.length * MM, H = this.H = new Float32Array(N), D = this.D = new Float32Array(N).fill(99), S = this.S = new Float32Array(N).fill(-1), hi = new Float32Array(N).fill(1e9), lo = new Float32Array(N).fill(-1e9), near = new Float32Array(N).fill(1e9);
    L.forEach(([ci, cj], b) => { for (let j = 0, k = b * MM; j < M; j++) for (let i = 0; i < M; i++, k++) H[k] = soft(x0 + ci * CHUNK + i, y0 + cj * CHUNK + j); });
    // how high the walls are, every metre and on either side (0 right, 1 left): what a slope of its own cannot take up within a few metres
    const wall = this.wall = [new Float32Array(n), new Float32Array(n)], E = this.E = [new Float32Array(n), new Float32Array(n)], P = [];
    for (let s = 0; s < n; s++) { const p = road.at(s), e = road.half(s) + MARGIN; P.push(p); for (const q of [0, 1]) { const k = q ? 1 : -1, x = p.x - Math.sin(p.th) * k * (e + 5.5), y = p.y + Math.cos(p.th) * k * (e + 5.5), z = E[q][s] = road.design(0, 0, s, k * e), r = soft(x, y) - z, own = noise2(s * 0.013 + q * 31, 7.7), kind = smooth(0.30, 0.45, own); wall[q][s] = road.kind[s] !== OPEN && road.kind[s] !== GALLERY ? 0 : r > 0 ? clamp((r - 1.6) * 0.62, 0, 4.6) * kind : -clamp((-r - 1.4) * 0.62, 0, 5.5) * lerp(0.35, 1, kind); } }
    for (const q of [0, 1]) { const a = wall[q].slice(); for (let s = 0; s < n; s++) { let m = 0, c = 0; for (let k = -7; k <= 7; k++) { const g = 8 - Math.abs(k); m += g * a[(s + k + n) % n]; c += g; } wall[q][s] = road.kind[s] !== OPEN && road.kind[s] !== GALLERY || Math.abs(m / c) < 0.5 ? 0 : m / c; } }
    // the mouths of the tunnels: {x, y, c, q: into the hill, w: half the opening}
    this.mouths = []; for (const t of road.spans) if (t.kind === TUNNEL) for (const [s, k] of [[t.s0, 1], [t.s1, -1]]) { const p = road.at(s); this.mouths.push({ s, k, t, x: p.x, y: p.y, z: road.level(s), c: Math.cos(p.th) * k, q: Math.sin(p.th) * k, w: road.half(s) + MARGIN }); }
    // the room between the steepest cut and the steepest fill of every metre of road
    for (let s = 0; s < n; s++) {
      const p = P[s], fx = Math.cos(p.th), fy = Math.sin(p.th), e = road.half(s) + MARGIN, K = road.kind[s], X = p.x - x0, Y = p.y - y0, z0 = [E[0][s], E[1][s]], w0 = [wall[0][s], wall[1][s]], doors = this.mouths.filter((m) => (m.x - p.x) ** 2 + (m.y - p.y) ** 2 < 1600 && (K !== TUNNEL || (s >= m.t.s0 && s <= m.t.s1))), deep = K === TUNNEL ? road.inside(s) : 0;
      for (let cj = Math.ceil((Y - REACH) / CHUNK) - 1; cj <= Math.floor((Y + REACH) / CHUNK); cj++) for (let ci = Math.ceil((X - REACH) / CHUNK) - 1; ci <= Math.floor((X + REACH) / CHUNK); ci++) {
        const b = B[cj * cw + ci]; if (b < 0) continue; const ox = ci * CHUNK - X, oy = cj * CHUNK - Y, i0 = Math.max(0, Math.ceil(-ox - REACH)), i1 = Math.min(CHUNK, Math.floor(REACH - ox)), j0 = Math.max(0, Math.ceil(-oy - REACH)), j1 = Math.min(CHUNK, Math.floor(REACH - oy));
        for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
          const dx = ox + i, dy = oy + j, d2 = dx * dx + dy * dy; if (d2 > REACH * REACH) continue; const k = b * MM + j * M + i, d = Math.sqrt(d2), q = fx * dy - fy * dx > 0 ? 1 : 0, t = Math.max(0, d - e), z = z0[q];
          // what lies over a tunnel does not belong to the cut before it
          if (K === TUNNEL || K === BRIDGE) { if (Math.abs(dx * fx + dy * fy) > 1.5) continue; }
          let out = false; for (const m of doors) { const mx = p.x + dx - m.x, my = p.y + dy - m.y, u = mx * m.c + my * m.q; if (K === TUNNEL ? u < 0.3 : u > 0.3 && u < m.t.s1 - m.t.s0 - 0.3 && Math.abs(my * m.c - mx * m.q) < m.w + 6) out = true; } if (out) continue;
          if (K === TUNNEL) { if (deep < 12) { const l = z + ROOF - 1.1 * Math.max(0, d - e - 1); if (d < e + 7 && l > lo[k]) lo[k] = l; } }
          else if (K === BRIDGE) { const a = z - 1.7 + 0.8 * Math.max(0, t - 1); if (a < hi[k]) hi[k] = a; }
          else { const a = z + Math.max(0, w0[q]) + 0.12 + UP * t, l = z + Math.min(0, w0[q]) - 0.10 - DOWN * t; if (a < hi[k]) hi[k] = a; if (l > lo[k]) lo[k] = l; }
          if (d < near[k]) { near[k] = d; D[k] = d - e; S[k] = s; }
        }
      }
    }
    L.forEach(([ci, cj], b) => { for (let j = 0, k = b * MM; j < M; j++) for (let i = 0; i < M; i++, k++) {
      const x = x0 + ci * CHUNK + i, y = y0 + cj * CHUNK + j, away = S[k] >= 0 && road.kind[S[k]] === TUNNEL ? 99 : D[k], rest = smooth(0.5, 9, away); let z = H[k] + rest * (1.5 * (fbm2(x * 0.085, y * 0.085, 3) - 0.5)) + smooth(0, 2, away) * 0.35 * (noise2(x * 0.6, y * 0.6) - 0.5);
      const rim = Math.min(x - x0, this.x1 - x, y - y0, this.y1 - y); if (rim < 60) z = lerp(this.wide(x, y), z, smooth(0, 60, rim));
      if (lo[k] > hi[k]) z = 0.5 * (lo[k] + hi[k]); else z = clamp(z, lo[k], hi[k]); H[k] = z;
    } });
    for (const m of this.mouths) m.side = this.sides(m);
  }
  /** How high the ground stands right in front of the wall round a tunnel's mouth, [right, left]. */
  sides(m) { return [-1, 1].map((k) => { let h = -9; for (const u of [-1.9, -1.5]) for (const v of [0.6, 1.6, 2.8, 4.2]) h = Math.max(h, this.open(m.x + m.c * u - m.q * k * (m.w + v), m.y + m.q * u + m.c * k * (m.w + v)) - m.z); return h + 0.35; }); }
  inside(x, y, m = 0) { return x > this.x0 + m && x < this.x1 - m && y > this.y0 + m && y < this.y1 - m; }
  /** The square with the 1 m grid at (x, y), or -1. */
  block(x, y) { return this.inside(x, y) ? this.B[Math.floor((y - this.y0) / CHUNK) * this.cw + Math.floor((x - this.x0) / CHUNK)] : -1; }
  bil(A, b, x, y) { const u = (x - this.x0) % CHUNK, v = (y - this.y0) % CHUNK, i = Math.floor(u), j = Math.floor(v), a = u - i, c = v - j, k = b * MM + j * M + i; return (A[k] * (1 - a) + A[k + 1] * a) * (1 - c) + (A[k + M] * (1 - a) + A[k + M + 1] * a) * c; }
  /** Metres from the edge of the bench, the bridge or the tunnel (< 0: on it or over it; large far from it). */
  away(x, y) { const b = this.block(x, y); return b < 0 ? 99 : this.bil(this.D, b, x, y); }
  /** The land at (x, y): beside the road, over a tunnel, under a bridge. */
  open(x, y) { const b = this.block(x, y); return b >= 0 ? this.bil(this.H, b, x, y) : this.inside(x, y) ? this.free(x, y) : this.wide(x, y); }
  wide(x, y) { const m = this.G.mid; return x > m.x0 && y < m.y1 && x < m.x0 + (m.w - 1) * m.step && y > m.y1 - (m.h - 1) * m.step ? m.at(x, y) : this.G.far.at(x, y); }
  /** How bare the ground is: 1 on the lake, less on its flat shore. */
  shore(x, y) { if (x > -1380) return 0; const z = this.open(x, y) - LAKE; return z < 0.6 && z > -2 ? 1 : z > 0 && x < -1402 && y > -335 && y < -185 ? 0.93 : z < 7 && z > 0 && x < -1440 && y > -420 ? 0.82 : 0; }
  /** The metre of road next to (x, y), or null away from it. */
  near(x, y) { const b = this.block(x, y); if (b < 0) return null; const s = this.S[b * MM + Math.round((y - this.y0) % CHUNK) * M + Math.round((x - this.x0) % CHUNK)]; return s < 0 ? null : s; }
  /** What one stands on: the road (also in a tunnel and on a bridge) or the land. */
  heightAt(x, y) { const s = this.near(x, y); if (s !== null) { const q = this.road.project(x, y, s, this._q || (this._q = [0, 0])); if (Math.abs(q[1]) < this.road.half(q[0]) + MARGIN + 0.6) return this.road.design(x, y, q[0], q[1]); } return this.open(x, y); }
}

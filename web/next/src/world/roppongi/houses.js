// The houses of 六本木: outlines, heights, storeys and the steps of the roofs from PLATEAU (web/towns/roppongi_v1.bin), looks from
// the survey of driving videos (scripts/roppongi_survey.py). Most are built like those of 赤坂 (omori/front.js), the large ones
// like the offices of 丸の内 (marunouchi/offices.js). None stands on flat ground: every house gets a level of its own (lift), its
// doors where the street passes it, and a base of concrete that goes down as far as the slope does. What nobody tells is made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { clamp, rng } from '../../physics/noise.js';
import { KERB, LOT } from '../../physics/streets.js';
import { dress, readAll as shops, top } from '../akasaka/houses.js';
import { build as shop } from '../omori/front.js';
import { build as office, invent, measure } from '../marunouchi/offices.js';
import { Grid } from '../omori/houses.js';

/** What nobody tells of is plaster, tile or concrete in quiet colours. */
const QUIET = [[0.56, 0.55, 0.52], [0.50, 0.485, 0.45], [0.42, 0.415, 0.40], [0.33, 0.325, 0.315], [0.52, 0.47, 0.39], [0.40, 0.345, 0.28], [0.29, 0.215, 0.165], [0.24, 0.24, 0.245], [0.47, 0.46, 0.44], [0.35, 0.25, 0.19], [0.60, 0.59, 0.56]];
const area = (p) => Math.abs(p.reduce((s, a, i) => { const c = p[(i + 1) % p.length]; return s + a[0] * c[1] - c[0] * a[1]; }, 0)) / 2;

/** The land before a side: its lowest and highest level, and one that three quarters of it do not reach. */
function before(s, land) { const n = Math.max(2, Math.ceil(s.L / 2)), t = Array.from({ length: n + 1 }, (_, i) => land.at(s.a[0] + s.ux * s.L * i / n + s.nx * 0.4, s.a[1] + s.uy * s.L * i / n + s.ny * 0.4)).sort((a, b) => a - b); return [t[0], t[n], t[Math.round(n * 0.75)]]; }

export function readAll(blocks, O, S, land) {
  const grid0 = new Grid(blocks.map((b) => ({ p: b.ring })));
  blocks.forEach((b, i) => {
    const look = O.looks[b.id] || {}, z0 = O.z0[i]; b.z0 = z0; b.big = !!look.pod || (!look.wall && !look.drum && (area(b.ring) > 650 || b.h > 48)); let high = -1e9; for (const s of b.sides) { [s.lo, s.hi, s.q] = before(s, land); if (s.front && s.L > 1.5 && s.other < 2) high = Math.max(high, s.q); }
    b.lift = b.big ? z0 : high > -1e8 ? high : Math.max(z0, b.sides.reduce((m, s) => m + s.q, 0) / b.sides.length);      // (one off the street: about where the land is on average)
    const d = b.big ? 0 : Math.min(b.lift - z0, b.h * 0.4); b.sunk = d; if (d) { b.h = Math.max(2.4, b.h - d); for (const s of b.sides) s.h = Math.max(2.2, s.h - d); for (const q of b.roofs) { q.z -= d; q.low = q.low.map((v) => v - d); } }
  });
  blocks.forEach((b) => { for (const s of b.sides) { if (s.other > 0.5) { let o = -1; for (const t of [0.5, 0.2, 0.8]) { const k = grid0.at(s.a[0] + s.ux * s.L * t + s.nx * 0.9, s.a[1] + s.uy * s.L * t + s.ny * 0.9); if (k >= 0 && k !== b.id) { o = k; break; } } if (o >= 0) s.other = Math.max(0, s.other + blocks[o].z0 - b.lift); } } });
  const { houses, grid } = shops(blocks, { ...O, extra: [] }, S);
  for (const b of houses) if (!b.far && !b.look.skin) { const r = rng(b.id * 131 + 7), k = 0.88 + 0.2 * r(); b.paint = QUIET[Math.floor(r() * QUIET.length)].map((c) => c * k); }
  O.towers.forEach((t, i) => { houses[blocks.length + i].lift = t.z0; });
  for (const b of houses) { if (!b.big) continue; const r = rng(b.id * 77 + 13); b.known = !!b.look.pod; if (!b.known) b.look = invent(b, r); if (b.look.base === 'colonnade' && !b.known) b.look.base = 'stone'; measure(b); b.sides = b.sides.flatMap((s) => steps(s, land)); for (const s of b.sides) s.up = s.q - b.lift; }
  return { houses, grid };
}
/** A long side on a slope, in pieces with ground floors of their own. */
function steps(s, land) { const n = s.other < 2 && s.L > 9 ? Math.min(Math.floor(s.L / 5.5), Math.ceil((s.hi - s.lo) / 0.55)) : 1; if (n < 2) return [s]; return Array.from({ length: n }, (_, i) => { const at = (k) => [s.a[0] + s.ux * s.L * k / n, s.a[1] + s.uy * s.L * k / n], q = { ...s, i: s.i + 100 * i, a: at(i), c: at(i + 1), L: s.L / n }; [q.lo, q.hi, q.q] = before(q, land); return q; }); }

/** How high the street or the lot before a side is, from the house's own zero. */
const base = (S, b) => (s) => { const x = (s.a[0] + s.c[0]) / 2 + s.nx * 0.4, y = (s.a[1] + s.c[1]) / 2 + s.ny * 0.4, h = S.pubSd(x, y) > 0 ? S.design(x, y) : LOT; return h + (b.big ? s.up : clamp(s.q - b.lift, -1.5, 0.3)); };

/** X: {K, F, G, P3, grid}; the kits lift what is built by b.lift. */
export function house(X, b, S) {
  X.base = b.far ? () => LOT : base(S, b); if (b.big) office(X, b); else { shop(X, b, top); if (!b.far) dress(X, b); } if (b.far) return; const { K, P3 } = X;
  for (const s of b.sides) {      // down to the ground
    if (s.other >= 2 || s.L < 0.05) continue; const y0 = s.lo - b.lift - 0.5, y1 = Math.min(X.base(s) - 0.08, s.h); if (y1 - y0 < 0.05) continue; const [x, z] = P3(...s.a); K.at(x, 0, z, frontRot(s.nx, s.ny)); if (s.lo - b.lift > X.base(s) - KERB - 0.12) continue;
    if (b.seed < 0.5) K.mat(M.concrete, [0.36, 0.355, 0.34], b.seed); else K.mat(M.tile, (b.big ? b.look.pod[2] : b.paint).map((c) => c * 0.62), b.seed, 0, 0.6, 0.7); K.poly([[0, y0, 0.012], [s.L, y0, 0.012], [s.L, y1, 0.012], [0, y1, 0.012]]); K.poly([[0, y1, 0.012], [s.L, y1, 0.012], [s.L, y1, -0.05], [0, y1, -0.05]]);
  }
  if (b.look.screen) { const s = b.sides.filter((q) => q.front && q.other < 2).sort((p, q) => q.L - p.L)[0]; if (s) { const [x, z] = P3(...s.a), w = Math.min(s.L - 0.8, 9.6), h = w * 250 / 560, y = b.gf + 1.2; K.at(x, 0, z, frontRot(s.nx, s.ny)); X.screen(K, s.L / 2 - w / 2, s.L / 2 + w / 2, y, y + h); } }
}

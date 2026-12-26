// What the houses of 浅草 have beyond those of the other towns: signs dealt out in the order in which the houses stand along a
// street, so that neighbours never wear the same ones; what an old town hangs on its walls (sills, rails before the windows,
// units of the air conditioning on brackets, hoods, ducts); and the two rows of 仲見世. All of it is made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { outdoor } from '../town/houses.js';
import { rng } from '../../physics/noise.js';
import { LOT } from '../../physics/streets.js';
import { CAFE, MODE } from '../ginza/kinds.js';
import { ATLAS, PLATES } from '../omori/atlas.js';
import { quad } from '../omori/front.js';
import { eaves, hip } from './works.js';

// which bands and tall signs of print.js are for places to eat, and which for shops; v6 is the name of オレンジ通り and hangs only there
const FOOD = [0, 1, 3, 4, 6, 8, 10, 12, 14, 16, 18], SHOP = [2, 5, 7, 9, 11, 13, 15, 17, 19], TALL = [2, 9, 4, 0, 7, 3, 10, 5, 1, 8], EAT = new Set(['food', 'wood']);
const RED = [0.40, 0.050, 0.028], PLASTER = [0.62, 0.61, 0.57], GOLD = [0.52, 0.36, 0.09], NEAR = new Set(['kaminari', 'orange', 'denpo', 'central', 'umamichi']);
const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0);

/** Before the houses are built: who stands next to whom, and what hangs before them. */
export function names(houses, ways, covers) {
  const slabs = covers.filter((c) => c.roofs.length < 6).map((c) => c.p), under = (x, y) => slabs.some((p) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; });
  const rows = new Map(); for (const b of houses) {
    if (b.far) continue; b.neat = true; let d = 1e9, k = '', i = 0; for (const w in ways) ways[w].forEach((p, j) => { const e = Math.hypot(p[0] - b.x, p[1] - b.y); if (e < d) { d = e; k = w; i = j; } });
    const w = ways[k], p = w[Math.min(i, w.length - 2)], q = w[Math.min(i, w.length - 2) + 1], key = k + ((q[0] - p[0]) * (b.y - p[1]) - (q[1] - p[1]) * (b.x - p[0]) > 0); b.lively = NEAR.has(k) && d - b.R < 16; b.roofed = b.lively && b.sides.some((s) => s.front && s.L > 1.5 && [0.2, 0.5, 0.8].some((t) => under(s.a[0] + s.ux * s.L * t + s.nx, s.a[1] + s.uy * s.L * t + s.ny))); if (!rows.has(key)) rows.set(key, []); rows.get(key).push([i, b]);
  }
  let f = 0, s = 0, v = 0, t = 0; for (const list of rows.values()) for (const [, b] of list.sort((a, c) => a[0] - c[0])) { if (!b.lively) continue; let x = f, y = s; f += 3; s += 2; b.bands = (k) => `b${EAT.has(k) ? FOOD[x++ % FOOD.length] : SHOP[y++ % SHOP.length]}`; b.tall = `v${TALL[v++ % TALL.length]}`; b.plates = t; t = (t + 7) % PLATES; }
}

/** On brackets at the wall: x its middle, y its foot; a pipe goes up beside it. */
function unit(K, r, x, y) { outdoor(K, K, r, x, y, 0.10, ATLAS); coat(K, [0.42, 0.42, 0.41]); for (const e of [-0.27, 0.27]) { K.box(x + e - 0.02, x + e + 0.02, y - 0.03, y, 0, 0.42, 'flrtd'); K.rod([x + e, y - 0.30, 0.01], [x + e, y - 0.02, 0.36], 0.013, undefined, 4); } K.mat(M.plastic, [0.60, 0.58, 0.52], r()); K.rod([x + 0.46, y + 0.2, 0.05], [x + 0.46, y + 1.15, 0.05], 0.035, undefined, 5); K.rod([x + 0.39, y + 0.2, 0.12], [x + 0.46, y + 0.2, 0.05], 0.035, undefined, 5); }

/** What hangs on the walls above the shops. The windows are where ginza/facade.js draws them. */
export function lively({ K, P3 }, b) {
  if (!b.lively || b.big || b.look.stacked || b.win === 'net') return; const r = rng(b.id * 191 + 29), rails = r() < 0.42, hoods = !rails && r() < 0.4, sash = [[0.09, 0.09, 0.095], [0.50, 0.50, 0.49], [0.17, 0.12, 0.085]][Math.floor(r() * 3)], stone = r() < 0.5 ? [0.50, 0.49, 0.46] : b.paint.map((c) => Math.min(0.7, c * 1.12 + 0.03));
  for (const s of b.sides) {
    const n = s.own.n - 1, L = s.L; if (n < 1 || s.other >= 2 || L < 1.8 || !(s.front || s.gap > 1.5)) continue; const [X, Z] = P3(...s.a); K.at(X, 0, Z, frontRot(s.nx, s.ny));
    const kind = !s.front ? (b.win === 'blank' || L < 2.2 ? '' : 'side') : b.face || (b.win === 'balcony' || b.win === 'slab') && L > 4.5 ? '' : ['punch', 'ribbon', 'slit'].includes(b.win) ? b.win : '', bay = kind === 'side' ? (s.gap > 4 ? 3.3 : 5.4) : { punch: 2.2, ribbon: 1.7, slit: 4.6 }[kind], m = Math.max(1, Math.round(L / bay)), w = L / m, [p, q] = kind === 'slit' ? [0.38, 0.62] : [0.2, 0.8];
    if (!kind) { if (s.front && L > 3 && b.win !== 'blank') { K.mat(M.concrete, stone, 0.4); for (let i = 1; i < n; i++) K.box(0, L, b.gf + i * b.fh - 0.05, b.gf + i * b.fh + 0.05, 0, 0.08, 'ftd'); } continue; }
    for (let i = 0; i < n; i++) {
      const y = b.gf + i * b.fh; if (kind === 'ribbon' && L > 1.8) { K.mat(M.concrete, stone, 0.4); K.box(0, L, y + 0.90, y + 1.0, 0, 0.11, 'flrtd'); K.box(0, L, y + b.fh - 0.75, y + b.fh - 0.68, 0, 0.08, 'flrtd'); if (i && r() < 0.25) unit(K, r, L * (0.2 + 0.6 * r()), y + 0.16); continue; }
      for (let j = 0; j < m; j++) {
        const a = w * (j + p), c = w * (j + q), lo = y + (kind === 'slit' ? 0.25 : 0.85), hi = y + b.fh - (kind === 'slit' ? 0.25 : 0.62), x = (a + c) / 2, t = r(); if (hi - lo < 0.5) continue;
        K.mat(M.concrete, stone, 0.4); K.box(a - 0.06, c + 0.06, lo - 0.08, lo, 0, 0.10, 'flrtd'); coat(K, sash, 0.8); K.box(a - 0.03, c + 0.03, hi, hi + 0.05, 0, 0.06, 'fd'); for (const u of [a - 0.04, c]) K.box(u, u + 0.04, lo, hi, 0, 0.05, 'flr');
        if (rails && s.front && c - a > 0.8) { for (const h of [0.10, 0.34, 0.58, 0.82]) K.box(a - 0.05, c + 0.05, lo + h, lo + h + 0.03, 0.10, 0.13, 'ftd'); for (const u of [a - 0.05, x - 0.015, c + 0.02]) K.box(u, u + 0.03, lo - 0.02, lo + 0.86, 0.09, 0.12, 'flr'); } else if (hoods) { K.mat(M.plastic, [0.42, 0.44, 0.44], 0.4); K.poly([[a - 0.10, hi + 0.08, 0.42], [c + 0.10, hi + 0.08, 0.42], [c + 0.10, hi + 0.26, 0], [a - 0.10, hi + 0.26, 0]]); K.box(a - 0.10, c + 0.10, hi + 0.04, hi + 0.08, 0.38, 0.42, 'fbd'); }
        if (kind !== 'slit' && t < (s.front ? 0.13 : 0.30) && (i || !s.front) && c - a > 0.7) unit(K, r, x - 0.1, lo - 0.98); else if (t > 0.78) { coat(K, [0.50, 0.50, 0.49]); K.rod([c + w * 0.14, hi - 0.15, 0], [c + w * 0.14, hi - 0.15, 0.13], 0.085, undefined, 10, true); K.box(c + w * 0.14 - 0.10, c + w * 0.14 + 0.10, hi - 0.07, hi - 0.04, 0, 0.17, 'flrt'); }
      }
    }
    // the duct of a kitchen, all the way up beside the windows
    if (s.front && kind === 'punch' && m > 1 && L > 5 && (b.shops === 'food' || (b.ground || []).some((g) => EAT.has(g[4]))) && r() < 0.5) { const x = b.seed < 0.5 ? L - w : w; coat(K, [0.46, 0.47, 0.47], 0); K.box(x - 0.17, x + 0.17, b.gf - 0.1, s.h + 1.1, 0.10, 0.38, 'fblrt'); coat(K, [0.34, 0.35, 0.35], 0); for (let y = b.gf + 0.9; y < s.h + 1; y += 1.25) K.box(x - 0.19, x + 0.19, y, y + 0.05, 0.0, 0.40, 'flrtd'); K.rod([x, s.h + 1.1, 0.24], [x, s.h + 1.5, 0.24], 0.14, undefined, 10, true); K.rod([x, s.h + 1.55, 0.24], [x, s.h + 1.75, 0.24], 0.26, 0.03, 10, true); }
  }
}

/** One side of a house of 仲見世, L metres long; kind: 'shop' (towards the street between the rows), 'end' or 'back'. */
function side(K, F, L, h, kind, r, i0) {
  const shop = kind === 'shop', m = Math.max(1, Math.round(L / (shop ? 3.3 : 3.0))), w = L / m, y1 = 2.42, flat = (a, c, y, z, d) => K.poly([[a, y, d], [c, y, d], [c, z, d], [a, z, d]]);
  K.mat(M.paint, PLASTER, 0.4); flat(0, L, shop ? 3.0 : y1, h, 0); K.mat(M.concrete, [0.44, 0.43, 0.40], 0.4); K.box(0, L, -0.2, 0.12, 0, 0.13, 'flrt');
  for (let j = 0; j < m; j++) {
    const a = w * j + 0.11, c = w * (j + 1) - 0.11, x = (a + c) / 2, open = r() < (shop ? 0.88 : kind === 'end' ? 0.5 : 0);
    if (open) {      // a niche full of things, a light under its ceiling
      const d = 1.0, near = kind === 'end' || j < 3 || j > m - 4, C = [[0.45, 0.10, 0.07], [0.52, 0.40, 0.16], [0.13, 0.20, 0.34], [0.56, 0.52, 0.44], [0.16, 0.26, 0.16], [0.46, 0.24, 0.27]], cloth = C[Math.floor(r() * 6)];
      K.mat(M.wood, [0.27, 0.17, 0.10], r()); K.poly([[a, 0.1, 0], [a, 0.1, -d], [a, y1, -d], [a, y1, 0]]); K.poly([[c, 0.1, -d], [c, 0.1, 0], [c, y1, 0], [c, y1, -d]]); K.poly([[a, y1, -d], [c, y1, -d], [c, y1, 0], [a, y1, 0]]); K.poly([[a, 0.11, 0], [c, 0.11, 0], [c, 0.11, -d], [a, 0.11, -d]]);
      F.mat(r() < 0.75 ? MODE : CAFE, [1, 1, 1], r(), (y1 - 0.1) / 6, (c - a) / 25.5, 0.9); F.poly([[a, 0.1, -d], [c, 0.1, -d], [c, y1, -d], [a, y1, -d]], [[0, 0], [c - a, 0], [c - a, y1 - 0.1], [0, y1 - 0.1]]); K.mat(M.lamp, [1, 0.92, 0.78], 0.3, 0.10); K.box(a + 0.3, c - 0.3, y1 - 0.09, y1 - 0.04, -0.42, -0.34, 'fd');
      K.mat(M.cloth, cloth, r()); K.box(a + 0.06, c - 0.06, 0.1, 0.74, -0.78, -0.10, 'flrt'); if (!near) continue; for (let u = a + 0.12; u < c - 0.24; u += 0.21 + 0.06 * r()) for (const z of [-0.62, -0.32]) { const q = C[Math.floor(r() * 6)]; K.mat(M.plastic, q.map((v) => v * (0.8 + 0.5 * r())), r()); K.box(u, u + 0.17, 0.74, 0.80 + 0.16 * r() + (z < -0.5 ? 0.12 : 0), z, z + 0.2, 'flrt'); }
      for (let u = a + 0.2; u < c - 0.1; u += 0.30) if (r() < 0.7) { K.mat(M.cloth, C[Math.floor(r() * 6)], r()); const l = 0.28 + 0.28 * r(); K.box(u - 0.09, u + 0.09, y1 - 0.12 - l, y1 - 0.12, -0.22, -0.19, 'fblr'); }
    } else if (kind === 'back' && (j * 7 + i0) % 3) { K.mat(M.paint, PLASTER.map((v) => v * 0.92), r()); flat(a, c, 0, y1, 0); K.mat(M.wood, [0.20, 0.12, 0.075], r()); K.box(x - 0.42, x + 0.42, 0.1, 2.05, 0, 0.04, 'flrt'); } else { K.mat(M.glass, [0.47, 0.46, 0.43], r(), 3.2 / 255, Math.min(1, (c - a) / 4), 0.61); K.poly([[a, 0.1, 0.01], [c, 0.1, 0.01], [c, y1, 0.01], [a, y1, 0.01]], [[0, 0], [c - a, 0], [c - a, y1 - 0.1], [0, y1 - 0.1]]); if (r() < 0.6) quad(K, x - 0.2, x + 0.2, 1.1, 1.66, 0.02, 'p4'); }
    if (shop || kind === 'end') { K.mat(M.paint, [0.55, 0.52, 0.45], 0.3); K.box(a, c, 2.62, 3.04, 0, 0.13, 'flrtd'); const W = Math.min(c - a - 0.06, 3.0), l = W / 8.2; quad(K, x - W / 2, x + W / 2, 2.83 - l / 2, 2.83 + l / 2, 0.135, `b${SHOP[(i0 + j * 2) % SHOP.length]}`, 0.02); }
    // a window with a lattice above
    const o = Math.min(0.85, (c - a) * 0.3), lo = 3.95, hi = h - 0.62; K.mat(M.glass, [0.5, 0.5, 0.5], r(), 0.2 / 255, o / 2, (hi - lo) / 4); K.poly([[x - o, lo, 0.02], [x + o, lo, 0.02], [x + o, hi, 0.02], [x - o, hi, 0.02]], [[0, 0], [2 * o, 0], [2 * o, hi - lo], [0, hi - lo]]); K.mat(M.paint, RED, 0.4); for (let u = -o; u <= o + 0.01; u += o / 3) K.box(x + u - 0.022, x + u + 0.022, lo, hi, 0.02, 0.06, 'flr'); for (const y of [lo - 0.05, (lo + hi) / 2 - 0.02, hi]) K.box(x - o - 0.05, x + o + 0.05, y, y + 0.05, 0, 0.07, 'flrtd');
  }
  K.mat(M.paint, RED, 0.4); for (let j = 0; j <= m; j++) K.box(w * j - 0.11, w * j + 0.11, 0.1, h, 0, 0.12, 'flr'); K.box(0, L, y1, y1 + 0.18, 0, 0.14, 'flrtd'); K.box(0, L, 3.08, 3.24, 0, 0.12, 'ftd'); K.box(0, L, h - 0.34, h - 0.04, 0, 0.16, 'ftd'); coat(K, GOLD, 0); for (let j = 0; j <= m; j++) K.box(w * j - 0.12, w * j + 0.12, h - 0.44, h - 0.36, 0, 0.13, 'flrd');
  if (kind !== 'back') eaves(K, L, 3.34, 3.72, 0.85);
}
/** A house of 仲見世: shops between red posts, white walls, a tiled roof. b.look.row: 1 if they look to the east, -1 to the west. */
export function nakamise({ K, F, P3 }, b) {
  const l = b.sides.reduce((p, s) => (s.L > p.L ? s : p)), e = l.nx * b.look.row < 0 ? -1 : 1, nx = l.nx * e, ny = l.ny * e, ux = -ny, uy = nx, ext = (x, y) => { const t = b.ring.map((p) => p[0] * x + p[1] * y); return [Math.min(...t), Math.max(...t)]; }, [u0, u1] = ext(ux, uy), [n0, n1] = ext(nx, ny), W = (u1 - u0) / 2, D = (n1 - n0) / 2, h = b.h, r = rng(b.id * 7 + 3);
  const at = (u, n, x, y) => { const [X, Z] = P3(ux * ((u0 + u1) / 2 + u) + nx * ((n0 + n1) / 2 + n), uy * ((u0 + u1) / 2 + u) + ny * ((n0 + n1) / 2 + n)); for (const k of [K, F]) k.at(X, LOT, Z, frontRot(x, y)); };
  at(-W, D, nx, ny); side(K, F, 2 * W, h, 'shop', r, b.id % 9); at(W, -D, -nx, -ny); side(K, F, 2 * W, h, 'back', r, b.id % 9); at(W, D, ux, uy); side(K, F, 2 * D, h, 'end', r, (b.id + 3) % 9); at(-W, -D, -ux, -uy); side(K, F, 2 * D, h, 'end', r, (b.id + 6) % 9);
  at(0, 0, nx, ny); hip(K, W + 0.6, D + 0.6, h, 1.25, W - D * 0.7, undefined, RED);
}

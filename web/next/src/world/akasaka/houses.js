// The houses of 赤坂: outlines, heights, storeys and the steps of the roofs from PLATEAU (web/towns/akasaka_v1.bin), looks from
// the survey of a driving video (scripts/akasaka_survey.py), made ready for omori/front.js; what neither tells is made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { clamp, rng } from '../../physics/noise.js';
import { Grid, around } from '../omori/houses.js';
import { FOOD, SHOP } from './names.js';

const CLAD = { tile: M.tile, paint: M.paint, conc: M.concrete, metal: M.metal }, SKINS = [[0.50, 0.46, 0.39], [0.55, 0.54, 0.51], [0.34, 0.33, 0.32], [0.40, 0.30, 0.22], [0.27, 0.16, 0.11], [0.52, 0.50, 0.46], [0.44, 0.38, 0.29], [0.16, 0.16, 0.17], [0.57, 0.55, 0.50], [0.09, 0.09, 0.10], [0.36, 0.20, 0.14]];
const SHOPS = new Set(['market', 'store', 'glass', 'shop', 'food', 'wood']);
const ring = (p) => { const k = p.length, b = {}; b.ring = p; b.x = p.reduce((s, a) => s + a[0], 0) / k; b.y = p.reduce((s, a) => s + a[1], 0) / k; b.R = Math.max(...p.map((a) => Math.hypot(a[0] - b.x, a[1] - b.y))); b.area = Math.abs(p.reduce((s, a, i) => { const c = p[(i + 1) % k]; return s + a[0] * c[1] - c[0] * a[1]; }, 0)) / 2; return b; };
const walls = (p, h) => p.map((a, i) => { const c = p[(i + 1) % p.length], dx = c[0] - a[0], dy = c[1] - a[1], L = Math.hypot(dx, dy) || 1e-6; return { i, a, c, L, ux: dx / L, uy: dy / L, nx: dy / L, ny: -dx / L, h, other: 0, front: false }; });

/** Storeys of a house h metres high: how many, and how high each is above the ground floor. */
function storeys(h, floors, gf) { if (h < 5.4) return [1, 3.2]; let n = floors > 0 ? floors : Math.round((h - gf - 0.6) / 3.4) + 1, fh = n > 1 ? (h - gf - 0.6) / (n - 1) : 9; if (fh < 2.7 || fh > 4.5) { n = Math.max(2, Math.round((h - gf - 0.6) / 3.4) + 1); fh = (h - gf - 0.6) / (n - 1); } return [n, Math.min(5.8, fh)]; }

export function readAll(blocks, O, S) {
  const list = [];
  const add = (b, look) => {
    const id = list.length, r = rng(id * 77 + 13); Object.assign(b, { id, key: id, seed: r() }); for (const q of b.sides) { q.gap ??= 99; q.reach ??= 99; } const known = !!look.wall, q = r(); b.gf = b.h < 5.4 ? b.h - 0.1 : clamp(b.h * 0.3, 3.2, known ? 3.6 : 3.4); [b.n, b.fh] = b.n ? [b.n, b.fh] : storeys(b.h, b.floors, b.gf);
    b.paint = look.skin || SKINS[Math.floor(r() * SKINS.length)].map((c) => c * (0.85 + 0.3 * r())); b.clad = CLAD[look.wall] ?? (q < 0.55 ? M.tile : q < 0.75 ? M.paint : q < 0.88 ? M.concrete : M.metal); const w = r(); b.win = look.win || (b.n <= 2 ? 'punch' : w < 0.30 ? 'punch' : w < 0.52 ? 'ribbon' : w < 0.66 ? 'balcony' : w < 0.80 ? 'slit' : 'curtain'); if (['bars', 'lattice', 'diamond'].includes(b.win)) { b.face = b.win; b.win = 'curtain'; }
    if (look.net) b.net = look.net; b.look = look; if (b.n === 1 && !look.wall) b.clad = M.paint; b.edge = 0.3; if (look.ground) b.ground = look.ground; const s = r(); if (!look.ground && !b.far && b.n > 1) b.shops = s < 0.55 ? 'food' : s < 0.78 ? 'shop' : s < 0.86 ? 'glass' : s < 0.93 ? 'lobby' : undefined;
    const from = Math.floor(r() * 16); b.bands = (k, i) => { const l = k === 'food' || k === 'wood' ? FOOD : SHOP; return `b${l[(from + i * 3) % l.length]}`; }; list.push(b); return b;
  };
  for (const b of blocks) add(b, O.looks[b.id] || {});
  for (const e of O.extra) { const h = 3.5 + (e.n - 1) * e.fh + 0.6; add({ ...ring(e.p), h, n: e.n, fh: e.fh, roofs: [], sides: walls(e.p, h), use: 0, fresh: true }, e); }
  for (const t of O.towers) add({ ...ring(t.p), h: t.h, floors: t.floors, far: true, roofs: [], sides: walls(t.p, t.h).map((s) => ({ ...s, gap: 99, reach: 99 })), use: 0 }, { win: ['curtain', 'ribbon', 'punch', 'curtain'][Math.floor(t.h * 7) % 4], wall: 'metal', skin: [[0.20, 0.25, 0.30], [0.42, 0.43, 0.43], [0.46, 0.42, 0.36], [0.26, 0.30, 0.33], [0.36, 0.38, 0.40]][Math.floor(t.h * 3) % 5] });
  const here = list.filter((b) => !b.far), grid = new Grid(here.map((b) => ({ p: b.ring }))); around(here.filter((b) => b.fresh), { at: (x, y) => grid.at(x, y) }, S, false, here); around(here.filter((b) => !b.fresh), grid, S, true, here);
  for (const b of here) sides(b); return { houses: list, grid };
}

/** Every side by itself: as many storeys as it is high, its own ground floor, the signs on the one that the survey tells of. */
function sides(b) {
  const L0 = b.look, t = (s, x, y) => (x - s.a[0]) * s.ux + (y - s.a[1]) * s.uy, e = (s, x, y) => (x - s.a[0]) * s.nx + (y - s.a[1]) * s.ny; let main = null, best = 0;
  for (const s of b.sides) {
    const n = b.n === 1 || s.h < b.gf + 2.2 ? 1 : clamp(Math.floor((s.h - b.gf - 0.2) / b.fh + 1e-3) + 1, 1, b.n); s.own = { n }; if (n === 1) s.own.gf = s.h; if (n === 1 && s.h < 2.9) s.own.ground = [];
    if (!s.front || !L0.ground) continue; let on = 0; for (const [x0, y0, x1, y1] of L0.ground) { const a = Math.max(0, t(s, x0, y0)), c = Math.min(s.L, t(s, x1, y1)), d = e(s, (x0 + x1) / 2, (y0 + y1) / 2); if (c - a > 0.45 && d > -1.5 && d < 8) on += c - a; }
    if (on > 0.4) { s.main = true; if (on > best) { best = on; main = s; } } else s.own.ground = L0.corner && L0.corner !== 'wall' && s.L > 2.6 && s.reach < 6 ? [[...s.a, ...s.c, L0.corner]] : [];
  }
  if (!main) return; const at = (u) => [main.a[0] + main.ux * u, main.a[1] + main.uy * u], L = main.L, left = b.seed < 0.5;
  if (L0.flag) b.flag = [L0.flag, ...at(left ? 0.5 : L - 0.5)]; if (L0.stack) b.stack = [...at(left ? L - 0.6 : 0.6), Math.min(L0.stack, b.n + 1)];
  if (L0.board && b.n > 1) { const w = Math.min(L - 0.8, 8.4), h = w * 220 / 900, y = b.gf + 0.25; if (w > 2.5) b.board = [L0.board === 'blue' ? 'r0' : 'r1', ...at(L / 2 - w / 2), ...at(L / 2 + w / 2), y, y + h]; }
}

/** Straight lines of slope k across a rectangle, step metres apart. */
function slanted(L, y0, y1, k, step, f) { const H = y1 - y0; for (let c = -H; c < L + H; c += step) { let a = c, b = c + H, p = y0, q = y1; if (a < 0) { p = y0 - a; a = 0; } if (b > L) { q = y0 + (L - c); b = L; } if (b - a < 0.15) continue; f(k > 0 ? [a, p] : [L - a, p], k > 0 ? [b, q] : [L - b, q]); } }

/** What some of them wear before their walls: panels, lattices, awnings, bands of colour. */
export function dress({ K, P3 }, b) {
  const L0 = b.look; for (const s of b.sides) {
    if (!s.front || s.other >= 2 || s.L < 1.2) continue; const [x, z] = P3(...s.a), n = s.own.n - 1, y0 = b.gf, y1 = b.gf + n * b.fh, L = s.L; K.at(x, 0, z, frontRot(s.nx, s.ny));
    if (n > 0 && b.face === 'bars') { const m = Math.max(1, Math.round(L / 1.15)), w = L / m; for (let i = 0; i < m; i++) { K.mat(b.clad, b.paint, b.seed, 0, 0.5, 0); K.box(w * i + 0.05, w * i + w * 0.58, y0 + 0.05, y1 + 0.4, 0.02, 0.24, 'flrtd'); } K.mat(M.metal, [0.03, 0.03, 0.032], 0.4, 0, 0.7, 0); for (let i = 0; i <= n; i++) K.box(0, L, y0 + i * b.fh - 0.06, y0 + i * b.fh + 0.06, 0, 0.12, 'ftd'); }
    if (n > 0 && b.face === 'lattice') { K.mat(M.wood, [0.42, 0.22, 0.07], b.seed); for (const k of [1, -1]) slanted(L, y0 + 0.1, y1, k, 0.95, (p, q) => K.rod([...p, k > 0 ? 0.16 : 0.24], [...q, k > 0 ? 0.16 : 0.24], 0.055, undefined, 4)); K.box(0, L, y1 - 0.05, y1 + 0.2, 0, 0.34, 'flrtd'); K.box(0, L, y0 - 0.1, y0 + 0.12, 0, 0.34, 'flrtd'); }
    if (n > 0 && b.face === 'diamond') { K.mat(M.metal, [0.62, 0.63, 0.63], 0.3, 0, 0.7, 0); for (const k of [1, -1]) slanted(L, y0 - 0.1, y1, k, 2.6, (p, q) => K.rod([...p, 0.12], [...q, 0.12], 0.065, undefined, 5)); }
    if (L0.trim && (s.main || L0.corner)) { K.mat(M.metal, L0.trim, 0.4, 0, 0.6, 0); K.box(0, L, b.gf - 0.32, b.gf + 0.30, 0, 0.17, 'flrtd'); }
    if (L0.awning && s.main) { const D = Math.min(L0.awn || 0.75, 1.3); for (const [x0, w0, x1, w1, k] of L0.ground) { if (!SHOPS.has(k)) continue; const a = Math.max(0.05, (x0 - s.a[0]) * s.ux + (w0 - s.a[1]) * s.uy), c = Math.min(L - 0.05, (x1 - s.a[0]) * s.ux + (w1 - s.a[1]) * s.uy); if (c - a < 0.8) continue; const t = Math.min(b.gf - 0.05, 3.3), y = t - 0.62; K.mat(M.cloth, L0.awning, b.seed); K.poly([[a, y, D], [c, y, D], [c, t, 0.14], [a, t, 0.14]]); K.poly([[c, y, D - 0.01], [a, y, D - 0.01], [a, t, 0.13], [c, t, 0.13]]); K.poly([[a, y - 0.2, D], [c, y - 0.2, D], [c, y, D], [a, y, D]]); K.poly([[c, y - 0.2, D - 0.01], [a, y - 0.2, D - 0.01], [a, y, D - 0.01], [c, y, D - 0.01]]); K.poly([[a, y, D], [a, t, 0.14], [a, y, 0.14]]); K.poly([[c, y, D], [c, y, 0.14], [c, t, 0.14]]); } }
  }
}

/** Parapets as high as each side, and on the highest flat part what stands on such roofs. */
export function top({ K, P3 }, b) {
  if (b.n < 2) return; const r = rng(b.id * 53 + 9), skin = (d) => K.mat(b.clad, b.paint.map((c) => c * d), b.seed, 0, 0.3, b.clad === M.tile ? 0.55 : 0), long = b.sides.reduce((p, s) => (s.L > p.L ? s : p));
  for (const s of b.sides) { if (s.other > s.h - 0.3 || s.L < 0.6) continue; const [x, z] = P3(...s.a), L = s.L, h = s.h, e = 0.5; K.at(x, 0, z, frontRot(s.nx, s.ny)); skin(0.9); K.poly([[L, h - 0.1, -0.16], [0, h - 0.1, -0.16], [0, h + e, -0.16], [L, h + e, -0.16]]); K.poly([[0, h - 0.02, 0], [L, h - 0.02, 0], [L, h + e, 0], [0, h + e, 0]]); K.mat(M.concrete, [0.5, 0.5, 0.48], 0.3); K.poly([[0, h + e, 0], [L, h + e, 0], [L, h + e, -0.16], [0, h + e, -0.16]]); }
  const flat = b.roofs.map((q) => ({ z: q.z, ...ring(q.p) })).filter((q) => q.area > 30).sort((p, q) => q.z - p.z)[0] || (b.roofs.length ? null : { ...b, z: Math.min(...b.sides.map((s) => s.h)) }); if (!flat) return; const p = flat.ring, inside = (x, y) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; }, rot = frontRot(long.nx, long.ny);
  const put = (m, f) => { for (let k = 0; k < 10; k++) { const x = flat.x + (r() - 0.5) * flat.R * 1.3, y = flat.y + (r() - 0.5) * flat.R * 1.3; if (![[m, 0], [-m, 0], [0, m], [0, -m]].every(([u, v]) => inside(x + u, y + v))) continue; const [X, Z] = P3(x, y); K.at(X, flat.z, Z, rot); f(); return; } };
  if (b.n > 4 && flat.area > 60) put(2.2, () => { skin(0.95); const w = 1.5 + r(), h = 2.5 + r(); K.box(-w, w, 0, h, -1.4, 1.4, 'fblrt'); }); if (b.n > 4 && flat.area > 110) put(1.8, () => { K.mat(M.plastic, [0.52, 0.55, 0.55], 0.4); K.box(-1.1, 1.1, 0.9, 2.7, -1, 1, 'fblrtd'); K.mat(M.metal, [0.4, 0.4, 0.4], 0.3); for (const x of [-1, 0.9]) for (const z of [-0.9, 0.8]) K.box(x, x + 0.1, 0, 0.9, z, z + 0.1, 'fblr'); });
  for (let i = 0; i < Math.min(6, flat.area / 60); i++) put(1.1, () => { K.mat(M.plastic, [0.60, 0.59, 0.55], r()); K.box(-0.9, 0.9, 0.15, 1.3, -0.4, 0.4, 'fblrt'); });
}

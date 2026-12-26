// What stands along the slopes of 六本木, where the survey has it (scripts/roppongi_survey.py THINGS, ROWS): rails, lamps with dark
// banners, zelkovas in their last leaves, low walls, a fence. What 大森駅前 has too is built by omori/things.js. Everything is
// built here as if the ground were level; the kits lift it onto the slope.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { rng } from '../../physics/noise.js';
import { H, R, W } from '../omori/atlas.js';
import { quad } from '../omori/front.js';
import { things } from '../omori/things.js';
import { lamp } from '../marunouchi/street.js';
import { bough, plant, unit } from '../marunouchi/trees.js';

const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0), WHITE = [0.62, 0.62, 0.60], BLACK = [0.024, 0.024, 0.026], BROWN = [0.085, 0.060, 0.045];
/** A banner on both faces, x0..x1 beside the post; i: which of three. */
function banner(K, i, x0, x1, y0, y1) { const [x, y, , h] = R.guide, u0 = (x + i * 160 + 2) / W, u1 = (x + i * 160 + 158) / W, v0 = 1 - (y + h - 2) / H, v1 = 1 - (y + 2) / H, u = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]; K.mat(M.print, [1, 1, 1], 0.3); K.poly([[x0, y0, 0.006], [x1, y0, 0.006], [x1, y1, 0.006], [x0, y1, 0.006]], u); K.poly([[x1, y0, -0.006], [x0, y0, -0.006], [x0, y1, -0.006], [x1, y1, -0.006]], u); coat(K, BLACK); for (const v of [y0 - 0.02, y1 + 0.02]) K.rod([Math.sign(x0) * 0.04, v, 0], [Math.abs(x0) > Math.abs(x1) ? x0 : x1, v, 0], 0.012, undefined, 6); }
/** The slim lamps of けやき坂: two arms at different heights. */
function slim(K, i) { coat(K, BLACK); K.rod([0, 0, 0], [0, 0.45, 0], 0.10, 0.08, 14, true); K.rod([0, 0.45, 0], [0, 6.4, 0], 0.062, 0.045, 12, true); for (const [y, z] of [[6.3, 1.25], [4.1, -0.9]]) { K.rod([0, y, 0], [0, y + 0.12, z], 0.028, undefined, 8, true); K.rod([0, y + 0.02, z], [0, y + 0.13, z], 0.23, 0.12, 18, true); K.mat(M.lamp, [0.9, 0.86, 0.76], 0.3, 0.004); K.rod([0, y + 0.01, z], [0, y + 0.02, z], 0.19, undefined, 18, true); coat(K, BLACK); } if (i >= 0) { banner(K, i, 0.09, 0.60, 2.5, 3.8); banner(K, i, -0.60, -0.09, 2.5, 3.8); } }
/** A round tub with low green in it. */
function tub(K, X, g, Z, r, out) { K.mat(M.concrete, [0.43, 0.42, 0.39], r()); K.rod([0, 0, 0], [0, 0.52, 0], 0.46, 0.58, 22); K.mat(M.soil, [0.09, 0.07, 0.05], 0.3); K.rod([0, 0.45, 0], [0, 0.47, 0], 0.55, undefined, 22, true); for (let i = 0; i < 4; i++) { const a = i * 1.57 + r(), q = 0.25 + 0.12 * r(); out.shrubs.push(X + Math.cos(a) * 0.24, g + 0.52 + q * 0.6, Z + Math.sin(a) * 0.24, q, r() * 6.28, 0, 0, r()); } }
/** A zelkova in December: boughs that spread like a fan, thin rust leaves on them. */
function zelkova(kit, P3, [x, y, , h], ground, out) { const r = rng(Math.floor(Math.abs(x * 97 + y * 31)) + 5), [X, Z] = P3(x, y), z = ground(x, y), K = kit(x, y), w = 0.06 + h * 0.011, t = h * 0.27; K.at(X, z, Z, r() * 6.28); K.mat(M.bark, [0.155, 0.14, 0.12], r()); K.rod([0, -0.1, 0], [0, t, 0], w * 1.3, w, 11); const m = 5, a0 = r() * 6.28; for (let i = 0; i < m; i++) { const a = a0 + i * 6.283 / m + 0.4 * r(), s = i ? 0.5 + 0.2 * r() : 0.12; bough(K, [0, t * (0.86 + 0.14 * r()), 0], unit([Math.cos(a) * s, 1, Math.sin(a) * s]), h * 0.26, w * 0.62, 2, r, 0.5); } const R0 = h * (0.31 + 0.04 * r()); out.zelkova.push(X, z + h - R0 * 0.86, Z, R0, r() * 6.283, 0, 0, r()); }

/** Pieces along a row of points, x along the piece, the front to the street. */
function pieces(p, side, kit, P3, f) { for (let i = 0; i + 1 < p.length; i++) { const [a, b] = side > 0 ? [p[i], p[i + 1]] : [p[i + 1], p[i]], L = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, [X, Z] = P3(...a), K = kit(...a); K.at(X, 0, Z, frontRot(uy, -ux)); f(K, L, i, a, b); } }

export function furniture({ kit, P3, S, O, grid, out }) {
  const old = [], ground = (x, y) => S.heightAt(x, y), slab = (a, b, w) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / L * w, ny = (b[0] - a[0]) / L * w; out.slabs.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[0] + nx, a[1] + ny, b[0] + nx, b[1] + ny, b[0] - nx, b[1] - ny, a[0] - nx, a[1] - ny]); };
  for (const [x0, y0, x1, y1, side, st] of O.rows.rails) pieces([[x0, y0], [x1, y1]], side, kit, P3, (K, L, i, a, b) => { const y = ground(...a), dark = st === 'gaien' || st === 'tv'; coat(K, dark ? BLACK : WHITE); if (st === 'roppongi' || st.startsWith('kan3')) { for (const x of [0.02, L - 0.02]) K.rod([x, y, -0.05], [x, y + 0.80, -0.05], 0.057, undefined, 10, true); K.box(0, L, y + 0.50, y + 0.80, -0.03, 0.03, 'fbtd'); K.box(0, L, y + 0.62, y + 0.68, 0.03, 0.045, 'ftd'); } else { for (const x of [0.04, L - 0.04]) K.rod([x, y, 0], [x, y + 0.84, 0], 0.040, undefined, 10, true); for (const h of [0.28, 0.54, 0.80]) K.rod([0.04, y + h, 0], [L - 0.04, y + h, 0], h > 0.7 ? 0.030 : 0.020, undefined, 7); } slab(a, b, 0.05); });
  for (const t of O.rows.trees) if (S.roadSd(t[0], t[1]) < -0.3 && grid.at(t[0], t[1]) < 0) { (t[2] === 'zelkova' ? zelkova : plant)(kit, P3, t, ground, out); out.posts.push([t[0], t[1]]); }
  for (const t of O.trees) if (S.roadSd(t[0], t[1]) < -0.5 && grid.at(t[0], t[1]) < 0) { plant(kit, P3, t, ground, out); out.posts.push([t[0], t[1]]); }
  let lamps = 0; for (const t of [...O.rows.things, ...O.things]) {
    if (t.k === 'van') { old.push({ ...t, k: 'car', v: ['van', t.v[0], 1] }); continue; } if (t.k === 'planter') { old.push({ ...t, v: [0.45, 0.9] }); continue; } if (t.k === 'hedge' || t.p && t.k === 'bikes') { old.push(t); continue; }
    if (t.k === 'hoarding') { pieces(t.p, t.s, kit, P3, (K, L, i, a, b) => { coat(K, [0.64, 0.64, 0.63]); const n = Math.max(1, Math.round(L / 0.5)); for (let j = 0; j < n; j++) K.box(L * j / n + 0.02, L * (j + 1) / n - 0.02, 0, 3, -0.03, 0.02, 'flr'); K.box(0, L, 0, 3.03, -0.06, -0.01, 'fbt'); K.box(0, L, 2.95, 3.06, -0.05, 0.05); if (i % 3 === 1 && L > 1.9) quad(K, L / 2 - 0.9, L / 2 + 0.9, 1.35, 1.35 + 1.8 * 220 / 900, 0.03, 'r2'); slab(a, b, 0.1); }); continue; }
    if (t.k === 'rail') { pieces(t.p, t.s, kit, P3, (K, L, i, a, b) => { const y = ground(...a); coat(K, [0.50, 0.50, 0.49]); for (const x of [0.04, L - 0.04]) K.rod([x, y, 0], [x, y + 0.82, 0], 0.040, undefined, 10, true); for (const h of [0.36, 0.80]) K.rod([0.04, y + h, 0], [L - 0.04, y + h, 0], 0.028, undefined, 8); slab(a, b, 0.05); }); continue; }
    if (t.k === 'wall') { const h = t.v[0]; pieces(t.p, t.s, kit, P3, (K, L, i, a, b) => { K.mat(M.tile, [0.40, 0.36, 0.30], 0.3, 0, 0.6, 0.7); K.box(0, L, -0.3, h, -0.22, 0, 'fblr'); K.mat(M.concrete, [0.46, 0.45, 0.42], 0.4); K.box(0, L, h, h + 0.07, -0.25, 0.03, 'fbtd'); slab(a, b, 0.12); }); continue; }
    if (t.k === 'fence') { pieces(t.p, t.s, kit, P3, (K, L, i, a, b) => { coat(K, [0.05, 0.16, 0.09]); for (const x of [0, L]) K.rod([x, 0, 0], [x, 1.8, 0], 0.03, undefined, 8, true); for (const y of [0.25, 1.75]) K.rod([0, y, 0], [L, y, 0], 0.018, undefined, 6); for (let x = 0.12; x < L; x += 0.12) K.rod([x, 0.25, 0], [x, 1.75, 0], 0.006, undefined, 3); slab(a, b, 0.05); }); continue; }
    if (grid.at(t.x, t.y) >= 0) continue; if (['vending', 'cone', 'truck', 'aboard', 'letterbox'].includes(t.k)) { old.push(t); continue; }
    const r = rng(Math.floor(Math.abs(t.x * 91 + t.y * 17)) + 5); if (t.k === 'tree') { if (S.roadSd(t.x, t.y) > -0.3) continue; plant(kit, P3, [t.x, t.y, r() < 0.7 ? 'ever' : 'bare', 5.6 + 1.8 * r()], ground, out); out.posts.push([t.x, t.y]); continue; }
    const [X, Z] = P3(t.x, t.y), K = kit(t.x, t.y), g = ground(t.x, t.y), c = Math.cos(t.th), s = Math.sin(t.th); K.at(X, g, Z, frontRot(s, -c));
    if (t.k === 'lamp' && t.st !== 'keyaki') lamp(K); else if (t.k === 'lamp' || t.k === 'banner') slim(K, t.k === 'banner' ? lamps++ % 3 : -1); else if (t.k === 'tub') tub(K, X, g, Z, r, out); out.posts.push([t.x, t.y]);
  }
  // tubs between the zelkovas
  O.rows.trees.filter((t) => t[2] === 'zelkova').forEach((t, i, L) => { const u = L[i + 1]; if (!u || i % 2 || Math.hypot(u[0] - t[0], u[1] - t[1]) > 12) return; const x = (t[0] + u[0]) / 2, y = (t[1] + u[1]) / 2; if (S.roadSd(x, y) > -0.9 || grid.at(x, y) >= 0) return; const [X, Z] = P3(x, y), K = kit(x, y), g = ground(x, y); K.at(X, g, Z, 0); tub(K, X, g, Z, rng(i + 9), out); out.posts.push([x, y]); });
  things({ kit, P3, S, list: old, out });
}

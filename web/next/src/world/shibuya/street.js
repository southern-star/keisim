// What stands along the streets of 渋谷, where the survey has it (scripts/shibuya_survey.py THINGS, ROWS): the white posts of センター街 with
// their pairs of round lanterns, rails, lamps, zelkovas with the last of their leaves. What 大森駅前 has too is built by omori/things.js.
// Everything is built here as if the ground were level; the kits lift it onto the slope.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { rng } from '../../physics/noise.js';
import { H, R, W } from '../omori/atlas.js';
import { things } from '../omori/things.js';
import { lamp } from '../marunouchi/street.js';
import { bough, plant, unit } from '../marunouchi/trees.js';

const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0), CREAM = [0.62, 0.60, 0.54], STEEL = [0.46, 0.47, 0.47], DARK = [0.05, 0.05, 0.055];
/** A banner on both faces, x0..x1 beside the post; i: which of three. */
function banner(K, i, x0, x1, y0, y1) { const [x, y, , h] = R.guide, u0 = (x + i * 160 + 2) / W, u1 = (x + i * 160 + 158) / W, v0 = 1 - (y + h - 2) / H, v1 = 1 - (y + 2) / H, u = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]; K.mat(M.print, [1, 1, 1], 0.3); K.poly([[x0, y0, 0.006], [x1, y0, 0.006], [x1, y1, 0.006], [x0, y1, 0.006]], u); K.poly([[x1, y0, -0.006], [x0, y0, -0.006], [x0, y1, -0.006], [x1, y1, -0.006]], u); coat(K, CREAM); for (const v of [y0 - 0.02, y1 + 0.02]) K.rod([0, v, 0], [Math.abs(x0) > Math.abs(x1) ? x0 : x1, v, 0], 0.012, undefined, 6); }
/** z: towards the road. Two pairs of round lanterns, one above the other, a dark oval with the street's name, banners, a drum for posters round the foot. */
function globe(K, i) {
  coat(K, CREAM); K.rod([0, 0, 0], [0, 0.25, 0], 0.15, 0.13, 14, true); K.rod([0, 0.25, 0], [0, 4.9, 0], 0.062, 0.050, 12, true);
  for (const [y, l] of [[4.55, 0.52], [3.85, 0.40]]) for (const e of [1, -1]) { coat(K, CREAM); K.rod([0, y - 0.18, 0], [0, y, e * l], 0.020, undefined, 7); K.rod([0, y, e * l], [0, y + 0.08, e * l], 0.075, undefined, 10, true); K.mat(M.lamp, [0.80, 0.78, 0.70], 0.3, 0.005); const r = 0.17, n = 5; for (let k = -n; k < n; k++) { const a = k / n * 1.5708, b = (k + 1) / n * 1.5708; K.rod([0, y + 0.23 + Math.sin(a) * r, e * l], [0, y + 0.23 + Math.sin(b) * r, e * l], Math.cos(a) * r, Math.max(0.001, Math.cos(b) * r), 12); } }
  coat(K, DARK); K.rod([0, 3.35, 0.06], [0, 3.35, 0.085], 0.24, undefined, 22, true); K.rod([0, 3.35, -0.085], [0, 3.35, -0.06], 0.24, undefined, 22, true); banner(K, i % 3, 0.09, 0.55, 1.95, 3.05); banner(K, (i + 1) % 3, -0.55, -0.09, 1.95, 3.05); K.mat(M.paint, [[0.30, 0.42, 0.52], [0.56, 0.50, 0.36], [0.42, 0.30, 0.44]][i % 3], 0.4); K.rod([0, 0.75, 0], [0, 1.65, 0], 0.17, undefined, 16, true);
}
/** A zelkova in December: boughs that spread like a fan, thin rust leaves on them. */
function zelkova(kit, P3, [x, y, , h], ground, out) { const r = rng(Math.floor(Math.abs(x * 97 + y * 31)) + 5), [X, Z] = P3(x, y), z = ground(x, y), K = kit(x, y), w = 0.06 + h * 0.011, t = h * 0.27; K.at(X, z, Z, r() * 6.28); K.mat(M.bark, [0.155, 0.14, 0.12], r()); K.rod([0, -0.1, 0], [0, t, 0], w * 1.3, w, 11); const m = 5, a0 = r() * 6.28; for (let i = 0; i < m; i++) { const a = a0 + i * 6.283 / m + 0.4 * r(), s = i ? 0.5 + 0.2 * r() : 0.12; bough(K, [0, t * (0.86 + 0.14 * r()), 0], unit([Math.cos(a) * s, 1, Math.sin(a) * s]), h * 0.26, w * 0.62, 2, r, 0.5); } const R0 = h * (0.31 + 0.04 * r()); out.zelkova.push(X, z + h - R0 * 0.86, Z, R0, r() * 6.283, 0, 0, r()); }
/** A round bed with a rim to sit on. */
function bed(K, X, g, Z, r, out) { K.mat(M.tile, [0.40, 0.385, 0.36], 0.4, 0, 0.6, 0.7); K.rod([0, 0, 0], [0, 0.42, 0], 1.25, undefined, 26); K.mat(M.concrete, [0.50, 0.49, 0.46], 0.3); K.rod([0, 0.42, 0], [0, 0.47, 0], 1.32, undefined, 26, true); K.mat(M.soil, [0.09, 0.07, 0.05], 0.3); K.rod([0, 0.47, 0], [0, 0.48, 0], 1.0, undefined, 26, true); for (let i = 0; i < 9; i++) { const a = i * 0.7 + r(), q = 0.24 + 0.12 * r(); out.shrubs.push(X + Math.cos(a) * 0.68, g + 0.5 + q * 0.5, Z + Math.sin(a) * 0.68, q, r() * 6.28, 0, 0, r()); } }
function pieces(p, side, kit, P3, f) { for (let i = 0; i + 1 < p.length; i++) { const [a, b] = side > 0 ? [p[i], p[i + 1]] : [p[i + 1], p[i]], L = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, [X, Z] = P3(...a), K = kit(...a); K.at(X, 0, Z, frontRot(uy, -ux)); f(K, L, i, a, b); } }

export function furniture({ kit, P3, S, O, grid, out }) {
  const old = [], ground = (x, y) => S.heightAt(x, y), slab = (a, b, w) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / L * w, ny = (b[0] - a[0]) / L * w; out.slabs.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[0] + nx, a[1] + ny, b[0] + nx, b[1] + ny, b[0] - nx, b[1] - ny, a[0] - nx, a[1] - ny]); };
  for (const [x0, y0, x1, y1, side, st] of O.rows.rails) pieces([[x0, y0], [x1, y1]], side, kit, P3, (K, L, i, a, b) => { const y = ground(...a); coat(K, st === 'jingu' ? DARK : STEEL); for (const x of [0.04, L - 0.04]) K.rod([x, y, 0], [x, y + 0.84, 0], 0.040, undefined, 10, true); for (const h of [0.28, 0.54, 0.80]) K.rod([0.04, y + h, 0], [L - 0.04, y + h, 0], h > 0.7 ? 0.030 : 0.020, undefined, 7); slab(a, b, 0.05); });
  const square = O.plaza[0], within = (x, y) => { let c = false; for (let i = 0, j = square.length - 1; i < square.length; j = i++) if ((square[i][1] > y) !== (square[j][1] > y) && x < (square[j][0] - square[i][0]) * (y - square[i][1]) / (square[j][1] - square[i][1]) + square[i][0]) c = !c; return c; };
  for (const t of [...O.rows.trees, ...O.trees]) if (S.roadSd(t[0], t[1]) < -0.4 && grid.at(t[0], t[1]) < 0) { (t[2] === 'zelkova' ? zelkova : plant)(kit, P3, t, ground, out); if (within(t[0], t[1])) { const [X, Z] = P3(t[0], t[1]), K = kit(t[0], t[1]), g = ground(t[0], t[1]); K.at(X, g, Z, 0); bed(K, X, g, Z, rng(Math.floor(t[0] * 7)), out); out.wide.push([t[0], t[1], 1.35]); const q = [45, 135, 225, 315].flatMap((a) => [t[0] + 1.7 * Math.cos(a / 57.3), t[1] + 1.7 * Math.sin(a / 57.3)]); out.slabs.push([t[0], t[1], ...q]); } else out.posts.push([t[0], t[1]]); }
  // the islands: low green
  for (const p of O.isles) { const r = rng(17), b = [0, 1].map((k) => [Math.min(...p.map((q) => q[k])), Math.max(...p.map((q) => q[k]))]); for (let i = 0; i < 260; i++) { const x = b[0][0] + (b[0][1] - b[0][0]) * r(), y = b[1][0] + (b[1][1] - b[1][0]) * r(); if (S.roadSd(x, y) > -1.5 || S.roadSd(x, y) < -4.5 && r() < 0.4 || grid.at(x, y) >= 0) continue; let c = false; for (let k = 0, j = p.length - 1; k < p.length; j = k++) if ((p[k][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[k][0]) * (y - p[k][1]) / (p[j][1] - p[k][1]) + p[k][0]) c = !c; if (!c) continue; const [X, Z] = P3(x, y), q = 0.35 + 0.2 * r(); out.shrubs.push(X, 0.12 + q * 0.6, Z, q, r() * 6.28, 0, 0, r()); } }
  for (const [x, y] of O.green) { const r = rng(5); for (let i = 0; i < 60; i++) { const a = r() * 6.28, d = 1 + 6 * r(), u = x + Math.cos(a) * d, v = y + Math.sin(a) * d; if (S.roadSd(u, v) > -0.9 || grid.at(u, v) >= 0) continue; const [X, Z] = P3(u, v), q = 0.28 + 0.16 * r(); out.shrubs.push(X, 0.12 + q * 0.6, Z, q, r() * 6.28, 0, 0, r()); } }
  // a board with a menu keeps clear of the houses: out towards the street until all of it stands free
  const free = (t) => { const c = Math.cos(t.th), s = Math.sin(t.th), hit = (x, y) => [[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5], [0, 0]].some(([p, q]) => grid.at(x + p, y + q) >= 0); let { x, y } = t; for (let i = 0; i < 8 && hit(x, y); i++) { x += s * t.s * 0.15; y -= c * t.s * 0.15; } return hit(x, y) || S.roadSd(x, y) > -0.4 ? null : { ...t, x, y }; };
  let n = 0; for (let t of [...O.rows.things, ...O.things]) {
    if (t.k === 'aboard' && !(t = free(t))) continue; if (t.k === 'car') { old.push({ ...t, v: [t.v[0], t.v[1], 1] }); continue; } if (t.p || !['lamp', 'globe'].includes(t.k)) { if (t.p || grid.at(t.x, t.y) < 0) old.push(t); continue; } if (grid.at(t.x, t.y) >= 0) continue;
    const [X, Z] = P3(t.x, t.y), K = kit(t.x, t.y), g = ground(t.x, t.y), c = Math.cos(t.th), s = Math.sin(t.th), e = t.s || 1; K.at(X, g, Z, t.k === 'lamp' ? frontRot(s, -c) : frontRot(s * e, -c * e)); if (t.k === 'lamp') lamp(K); else globe(K, n++); out.posts.push([t.x, t.y]);
  }
  things({ kit, P3, S, list: old, out });
}

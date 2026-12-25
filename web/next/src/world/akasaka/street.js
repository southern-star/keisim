// What stands along the streets of 赤坂, where the survey has it (scripts/akasaka_survey.py THINGS): lamps with a flat disc and
// banners, an arch, stumps of stone, rails, hoardings, trees. What 大森駅前 has too is built by omori/things.js.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { rng } from '../../physics/noise.js';
import { ATLAS, H, R, W } from '../omori/atlas.js';
import { quad } from '../omori/front.js';
import { things } from '../omori/things.js';

const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0), NAVY = [0.018, 0.026, 0.055], BLACK = [0.022, 0.022, 0.024], STONE = [0.44, 0.40, 0.34];
/** A banner on both faces, x0..x1 before the post; i: which street. */
function banner(K, i, x0, x1, y0, y1) { const [x, y, , h] = R.guide, u0 = (x + i * 160 + 2) / W, u1 = (x + i * 160 + 158) / W, v0 = 1 - (y + h - 2) / H, v1 = 1 - (y + 2) / H, u = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]; K.mat(M.print, [1, 1, 1], 0.3); K.poly([[x0, y0, 0.006], [x1, y0, 0.006], [x1, y1, 0.006], [x0, y1, 0.006]], u); K.poly([[x1, y0, -0.006], [x0, y0, -0.006], [x0, y1, -0.006], [x1, y1, -0.006]], u); coat(K, BLACK); for (const v of [y0 - 0.02, y1 + 0.02]) K.rod([Math.sign(x0) * 0.04, v, 0], [Math.abs(x0) > Math.abs(x1) ? x0 : x1, v, 0], 0.012, undefined, 6); }

function lamp(K, big) {
  const h = big ? 4.7 : 3.9, c = big ? NAVY : BLACK; coat(K, c); K.rod([0, 0, 0], [0, h, 0], big ? 0.062 : 0.045, big ? 0.045 : 0.038, 12);
  if (big) { K.rod([0, 0, 0], [0, 0.16, 0], 0.17, 0.15, 16, true); K.rod([0, 0.16, 0], [0, 0.75, 0], 0.115, 0.085, 14, true); for (const y of [0.75, 1.15, 3.55]) K.rod([0, y, 0], [0, y + 0.06, 0], 0.088, undefined, 14, true); } else K.rod([0, 0, 0], [0, 0.35, 0], 0.075, undefined, 12, true);
  const r = big ? 0.46 : 0.40; K.rod([0, h, 0], [0, h + 0.10, 0], r, r * 0.35, 28, true); K.rod([0, h - 0.045, 0], [0, h, 0], r, undefined, 28, true); K.mat(M.lamp, [0.92, 0.90, 0.82], 0.3, 0.004); K.rod([0, h - 0.17, 0], [0, h - 0.05, 0], 0.10, 0.15, 14, true);
  if (big) { banner(K, 1, 0.09, 0.57, 2.25, 3.40); banner(K, 1, -0.57, -0.09, 2.25, 3.40); } else banner(K, 0, 0.07, 0.49, 2.2, 3.2);
}
function lantern(K) { coat(K, BLACK); K.rod([0, 0, 0], [0, 0.55, 0], 0.10, 0.075, 12, true); K.rod([0, 0.5, 0], [0, 4.1, 0], 0.05, 0.042, 12); K.box(-0.17, 0.17, 4.1, 4.15, -0.17, 0.17); K.box(-0.24, 0.24, 4.60, 4.66, -0.24, 0.24); K.rod([0, 4.66, 0], [0, 4.86, 0], 0.17, 0.02, 4); for (const x of [-0.17, 0.15]) for (const z of [-0.17, 0.15]) K.box(x, x + 0.02, 4.15, 4.6, z, z + 0.02, 'fblr'); K.mat(M.lamp, [0.95, 0.92, 0.82], 0.3, 0.004); K.box(-0.14, 0.14, 4.16, 4.58, -0.14, 0.14, 'fblr'); banner(K, 2, 0.08, 0.60, 2.45, 3.70); banner(K, 2, -0.60, -0.08, 2.45, 3.70); }
/** The arch over 一ツ木通り: dark steel, a silver tube bent over the street, the name on a plate. */
function arch(K, w) { for (const s of [-1, 1]) { coat(K, NAVY); K.box(s * w - 0.16, s * w + 0.16, 0, 0.5, -0.16, 0.16, 'fblrt'); K.rod([s * w, 0.5, 0], [s * w, 5.2, 0], 0.09, 0.075, 14); } const n = 18, P = (r0, h) => Array.from({ length: n + 1 }, (_, i) => { const u = -1 + 2 * i / n; return [u * w, r0 + h * (1 - u * u), 0]; }), bar = (l, r) => { for (let i = 0; i < n; i++) K.rod(l[i], l[i + 1], r, undefined, 10); }; coat(K, NAVY); bar(P(5.15, 0.55), 0.065); K.mat(M.metal, [0.66, 0.67, 0.68], 0.2, 0, 0.2, 0); bar(P(5.45, 0.75), 0.13); coat(K, NAVY); K.box(-2.05, 2.05, 5.02, 5.60, -0.055, 0.055); quad(K, -2.0, 2.0, 5.05, 5.57, 0.06, 'station'); const [a, b, c, d] = ATLAS.station; K.mat(M.print, [1, 1, 1], 0.3); K.poly([[2, 5.05, -0.06], [-2, 5.05, -0.06], [-2, 5.57, -0.06], [2, 5.57, -0.06]], [[a, b], [c, b], [c, d], [a, d]]); }

/** Pieces along a row of points, x along the piece, the front to the street. */
function pieces(t, kit, P3, f) { for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = t.s > 0 ? [t.p[i], t.p[i + 1]] : [t.p[i + 1], t.p[i]], L = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, [X, Z] = P3(...a), K = kit(...a); K.at(X, 0, Z, frontRot(uy, -ux)); f(K, L, i, a, b); } }

export function furniture({ kit, P3, S, list, grid, out }) {
  const old = [], slab = (a, b, w) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / L * w, ny = (b[0] - a[0]) / L * w; out.slabs.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[0] + nx, a[1] + ny, b[0] + nx, b[1] + ny, b[0] - nx, b[1] - ny, a[0] - nx, a[1] - ny]); };
  for (const t of list) {
    if (t.k === 'van') { old.push({ ...t, k: 'car', v: ['van', t.v[0], 1] }); continue; } if (t.k === 'planter') { old.push({ ...t, v: [0.45, 0.9] }); continue; } if (['vending', 'cone', 'truck', 'bikes', 'aboard', 'letterbox'].includes(t.k)) { if (t.p || grid.at(t.x, t.y) < 0) old.push(t); continue; }
    if (t.k === 'hoarding') { pieces(t, kit, P3, (K, L, i, a, b) => { coat(K, [0.66, 0.66, 0.65]); const n = Math.max(1, Math.round(L / 0.5)); for (let j = 0; j < n; j++) K.box(L * j / n + 0.02, L * (j + 1) / n - 0.02, 0, 3, -0.03, 0.02, 'flr'); K.box(0, L, 0, 3.03, -0.06, -0.01, 'fbt'); K.box(0, L, 2.95, 3.06, -0.05, 0.05); if (i % 3 === 1 && L > 1.9) quad(K, L / 2 - 0.9, L / 2 + 0.9, 1.35, 1.35 + 1.8 * 220 / 900, 0.03, 'r2'); slab(a, b, 0.1); }); continue; }
    if (t.k === 'rail') { pieces(t, kit, P3, (K, L, i, a, b) => { const y = S.heightAt(...a); coat(K, BLACK); for (const x of [0.04, L - 0.04]) { K.rod([x, y, 0], [x, y + 0.86, 0], 0.045, undefined, 10, true); } for (const h of [0.34, 0.70]) K.rod([0.04, y + h, 0], [L - 0.04, y + h, 0], 0.024, undefined, 8); slab(a, b, 0.05); }); continue; }
    const r = rng(Math.floor(Math.abs(t.x * 91 + t.y * 17)) + 5), inHouse = grid.at(t.x, t.y) >= 0; if (inHouse && t.k !== 'arch') continue;
    if (t.k === 'maple') { out.cherries.push([t.x, t.y, 2.3 + 0.3 * r(), 1.25 + 0.35 * r()]); continue; } if (t.k === 'tree') { out.trees.push([t.x, t.y, 3.2 + 1.2 * r(), 2.4 + 0.9 * r()]); continue; } if (t.k === 'camphor') { out.trees.push([t.x, t.y, 2.9 + 0.5 * r(), 1.7 + 0.4 * r()]); continue; }
    const [X, Z] = P3(t.x, t.y), K = kit(t.x, t.y), g = S.heightAt(t.x, t.y); K.at(X, g, Z, frontRot(-Math.cos(t.th), -Math.sin(t.th)));
    if (t.k === 'disc') lamp(K, t.v[0] === 1); else if (t.k === 'lantern') lantern(K);
    else if (t.k === 'stump') { K.mat(M.concrete, STONE, r()); K.rod([0, 0, 0], [0, 0.52, 0], 0.15, 0.135, 16); K.rod([0, 0.52, 0], [0, 0.60, 0], 0.135, 0.06, 16, true); }
    else if (t.k === 'tub') { K.mat(M.concrete, [0.42, 0.40, 0.37], r()); K.rod([0, 0, 0], [0, 0.55, 0], 0.48, 0.60, 22); K.mat(M.soil, [0.09, 0.07, 0.05], 0.3); K.rod([0, 0.48, 0], [0, 0.50, 0], 0.57, undefined, 22, true); for (let i = 0; i < 4; i++) { const a = i * 1.57 + r(), q = 0.26 + 0.12 * r(); out.shrubs.push(X + Math.cos(a) * 0.24, g + 0.55 + q * 0.6, Z + Math.sin(a) * 0.24, q, r() * 6.28, 0, 0, r()); } }
    else if (t.k === 'arch') { let w = 3; const c = Math.cos(t.th), s = Math.sin(t.th); for (let d = 2.4; d < 5.5; d += 0.1) if (S.roadSd(t.x - s * d, t.y + c * d) < -0.35 && S.roadSd(t.x + s * d, t.y - c * d) < -0.35) { w = d; break; } arch(K, w); out.posts.push([t.x - s * w, t.y + c * w], [t.x + s * w, t.y - c * w]); continue; }
    else if (t.k === 'bin') { coat(K, [0.12, 0.13, 0.13]); K.box(-0.4, 0.4, 0, 1.05, -0.3, 0.3, 'fblrt'); }
    out.posts.push([t.x, t.y]);
  }
  things({ kit, P3, S, list: old, out });
}

// What stands along the streets of 丸の内 (scripts/marunouchi_survey.py ROWS, MIDDLE, THINGS): lamps, the lanterns of 行幸通り, high
// masts and clipped bushes in the middle of 内堀通り, blue signs over 永代通り, bus shelters.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { quad } from '../omori/front.js';
import { ATLAS } from '../omori/atlas.js';

const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0), DARK = [0.045, 0.045, 0.048], BRONZE = [0.06, 0.05, 0.036], GREY = [0.40, 0.41, 0.41];
/** z: towards the road. */
export function lamp(K) { coat(K, DARK); K.rod([0, 0, 0], [0, 0.9, 0], 0.115, 0.095, 12, true); K.rod([0, 0.9, 0], [0, 8.4, 0], 0.085, 0.055, 12, true); K.rod([0, 8.25, 0], [0, 8.65, 2.3], 0.045, 0.035, 8, true); K.box(-0.17, 0.17, 8.60, 8.70, 1.75, 2.65); K.rod([0, 5.0, 0], [0, 5.15, -1.0], 0.035, undefined, 8, true); K.box(-0.13, 0.13, 5.12, 5.20, -1.35, -0.85); K.mat(M.lamp, [0.8, 0.8, 0.76], 0.3, 0.004); K.poly([[-0.13, 8.595, 1.8], [0.13, 8.595, 1.8], [0.13, 8.595, 2.6], [-0.13, 8.595, 2.6]]); }
function lantern(K) { coat(K, BRONZE); K.box(-0.24, 0.24, 0, 0.55, -0.24, 0.24, 'fblrt'); K.rod([0, 0.55, 0], [0, 0.95, 0], 0.15, 0.09, 12); K.rod([0, 0.95, 0], [0, 4.0, 0], 0.075, 0.055, 12); for (const y of [1.4, 3.3]) K.rod([0, y, 0], [0, y + 0.08, 0], 0.11, undefined, 12, true); K.rod([-0.62, 3.75, 0], [0.62, 3.75, 0], 0.035, undefined, 8, true); for (const x of [-0.62, 0, 0.62]) { const y = x ? 3.80 : 4.05; coat(K, BRONZE); K.rod([x, y, 0], [x, y + 0.10, 0], 0.13, 0.15, 8, true); K.rod([x, y + 0.62, 0], [x, y + 0.86, 0], 0.23, 0.03, 8, true); K.mat(M.lamp, [0.82, 0.79, 0.70], 0.3, 0.004); K.rod([x, y + 0.10, 0], [x, y + 0.62, 0], 0.14, 0.20, 8); } }
function mast(K) { coat(K, GREY); K.rod([0, 0, 0], [0, 1.2, 0], 0.17, 0.14, 14, true); K.rod([0, 1.2, 0], [0, 14, 0], 0.13, 0.07, 14, true); for (const a of [0, 1.571, 3.142, 4.712]) { const x = Math.cos(a), z = Math.sin(a); K.rod([0, 13.7, 0], [x * 0.9, 14.0, z * 0.9], 0.04, undefined, 6); K.box(x * 1.05 - 0.28, x * 1.05 + 0.28, 13.93, 14.10, z * 1.05 - 0.28, z * 1.05 + 0.28); } }
function gantry(K, w) { coat(K, GREY); K.rod([-w, 0, 0], [-w, 7.2, 0], 0.16, 0.13, 14, true); for (const y of [6.1, 6.9]) K.rod([-w, y, 0], [-1.2, y, 0], 0.07, undefined, 8, true); for (let x = -w + 0.8; x < -1.6; x += 1.3) K.rod([x, 6.1, 0], [x + 0.65, 6.9, 0], 0.03, undefined, 5); for (const [x, n, a, b] of [[-w + 3.3, 'guide', 1.52, 1.2], [-w + 7.4, 's0', 1.92, 1.05]]) { quad(K, x - a, x + a, 5.55, 5.55 + 2 * b, 0.14, n); coat(K, GREY); K.poly([[x + a, 5.55, 0.10], [x - a, 5.55, 0.10], [x - a, 5.55 + 2 * b, 0.10], [x + a, 5.55 + 2 * b, 0.10]]); } }
function shelter(K) { coat(K, [0.16, 0.165, 0.17]); for (const x of [-3.2, 0, 3.2]) K.box(x - 0.05, x + 0.05, 0, 2.55, -0.72, -0.62, 'fblr'); K.box(-3.5, 3.5, 2.55, 2.66, -0.85, 0.85); K.mat(M.glass, [0.5, 0.52, 0.52], 0.4, 2 / 255, 0.75, 0.5); for (const a of [-3.15, 0.05]) K.poly([[a, 0.35, -0.66], [a + 3.1, 0.35, -0.66], [a + 3.1, 2.3, -0.66], [a, 2.3, -0.66]]); K.mat(M.wood, [0.30, 0.19, 0.11], 0.3); K.box(-2.6, 0.6, 0.42, 0.48, -0.5, -0.12); coat(K, GREY); for (const x of [-2.4, 0.4]) K.box(x, x + 0.06, 0, 0.42, -0.4, -0.2, 'fblr'); K.rod([3.9, 0, 0.3], [3.9, 2.6, 0.3], 0.04, undefined, 8, true); quad(K, 3.6, 4.2, 1.95, 2.5, 0.345, 'stopname'); quad(K, 3.68, 4.12, 1.2, 1.8, 0.345, 'stoptable'); const [a, b, c, d] = ATLAS.p4; K.mat(M.print, [1, 1, 1], 0.3); K.poly([[1.4, 0.7, -0.6], [2.6, 0.7, -0.6], [2.6, 2.3, -0.6], [1.4, 2.3, -0.6]], [[a, b], [c, b], [c, d], [a, d]]); }

export function furniture({ kit, P3, S, list, grid, out }) {
  for (const t of list) {
    if (grid.at(t.x, t.y) >= 0) continue; const [X, Z] = P3(t.x, t.y), K = kit(t.x, t.y), g = S.heightAt(t.x, t.y), c = Math.cos(t.th), s = Math.sin(t.th); K.at(X, g, Z, frontRot(s, -c));
    if (t.k === 'bush') { const k = Math.abs(t.x * 13 + t.y * 7) % 1; out.shrubs.push(X, g + 0.42, Z, 0.62 + 0.14 * k, k * 6.28, 0, 0, k); continue; }
    if (t.k === 'bench') { K.mat(M.concrete, [0.50, 0.49, 0.46], 0.4); K.box(-1.6, 1.6, 0.30, 0.44, -0.26, 0.26); K.mat(M.concrete, [0.34, 0.335, 0.32], 0.4); K.box(-1.4, 1.4, 0, 0.30, -0.18, 0.18, 'fblr'); out.slabs.push([t.x, t.y, ...[[-1.6, -0.26], [1.6, -0.26], [1.6, 0.26], [-1.6, 0.26]].flatMap(([u, v]) => [t.x + c * u - s * v, t.y + s * u + c * v])]); continue; }
    if (t.k === 'lamp') lamp(K); else if (t.k === 'lantern') lantern(K); else if (t.k === 'mast') mast(K);
    else if (t.k === 'shelter') { K.at(X, g, Z, frontRot(t.s > 0 ? s : -s, t.s > 0 ? -c : c)); shelter(K); const n = [[-3.2, -0.7], [3.2, -0.7]].map(([u]) => [t.x + c * u, t.y + s * u]); out.slabs.push([t.x, t.y, ...n[0], ...n[1], n[1][0] - s * 0.3, n[1][1] + c * 0.3, n[0][0] - s * 0.3, n[0][1] + c * 0.3]); continue; }
    else if (t.k === 'gantry') { let w = 0; for (let d = 4; d < 22 && !w; d += 0.1) if (S.roadSd(t.x - s * d, t.y + c * d) < -0.6) w = d; if (!w) continue; K.at(X, 0, Z, frontRot(-c, -s)); gantry(K, w); out.posts.push([t.x - s * w, t.y + c * w]); continue; }
    out.posts.push([t.x, t.y]);
  }
}

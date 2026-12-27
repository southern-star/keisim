// What stands along the road: lamps, the pipes on the low walls of the bridge, wire fences, gantries, signs, posts at the nose of
// the entrance. Most of it as the driving video shows it (scripts/rainbow_survey.py), past the first tower made up.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { M } from '../town/bricks.js';
import { AT, RATIO } from './print.js';

const PALE = [0.60, 0.605, 0.60], ZINC = [0.47, 0.48, 0.48], BACK = [0.17, 0.18, 0.185];
const steel = (K, c = ZINC, s = 0.4) => K.mat(M.paint, c, s), quad = ([a, b, c, d]) => [[a, b], [c, b], [c, d], [a, d]];
/** A printed plate w wide, standing on y with its middle at x, facing the reader; z: how far towards them. */
function plate(K, key, x, y, w, z = 0, glow = 0) { const h = w / RATIO[key]; K.mat(M.print, [1, 1, 1], 0.4, glow); K.poly([[x - w / 2, y, z], [x + w / 2, y, z], [x + w / 2, y + h, z], [x - w / 2, y + h, z]], quad(AT[key])); steel(K, BACK); K.box(x - w / 2, x + w / 2, y, y + h, z - 0.06, z - 0.004, 'blrtd'); return h; }

/** The mesh of the fences: a lattice of thin wires that thins out to a veil. uv in metres. */
export const veil = () => makeMaterial({ name: 'veil', side: THREE.DoubleSide, alpha: 'vec2 q = mat2(.7071, .7071, -.7071, .7071) * vUv / .05, w = fwidth(q) + 1e-3, f = abs(fract(q) - .5); vec2 k = smoothstep(vec2(.5) - .035 - w, vec2(.5) - .035 + w * .2, f); float on = mix(max(k.x, k.y), .16, smoothstep(.25, .9, max(w.x, w.y))); if (on <= dither) discard;', frag: 's.albedo = vec3(.42, .43, .42); s.rough = .5; s.envK = .5;' });

/** kit(s): the kit for what stands at s (axes of the world until at() is called). */
export function furniture(road, kit) {
  const B = road.B, { main, other, ramp } = road.strips, [STEPL, HIGH, ARM] = B.lamps, [j0, j1] = [B.joint, B.bridge[1]], hung = (s) => s > j0 && s < j1, top = (s) => (hung(s) ? 0.30 : B.wall[1]);
  /** The frame of a sign for those who come along the strip S at s: x to their right, z towards them, y up from the asphalt; e: metres to their left of the strip's middle. */
  const frame = (S, s, e) => { const K = kit(s), p = road.at(s), th = p.th + (S.k > 0 ? 0 : Math.PI), P = road.point(S, s, S.k * e); K.at(P[0], P[1], P[2], th - Math.PI / 2); return K; };
  const posts = [];
  // ------------------------------------------------------------------ lamps on both outer walls
  const mast = (S, s) => { const e = S.l(s) + 0.22, K = frame(S, s, e), h = top(s); steel(K, PALE); K.box(-0.17, 0.17, h - 0.02, h + 0.05, -0.2, 0.2); K.rod([0, h, 0], [0, HIGH - 0.9, 0], 0.105, 0.065, 10); let a = [0, HIGH - 0.9, 0]; for (let i = 1; i <= 6; i++) { const u = i / 6, b = [ARM * (1 - Math.cos(u * 1.45)) / (1 - Math.cos(1.45)), HIGH - 0.9 + 0.85 * Math.sin(u * 1.45), 0]; K.rod(a, b, 0.06, 0.05, 8); a = b; } K.box(ARM - 0.12, ARM + 0.58, HIGH - 0.10, HIGH + 0.02, -0.15, 0.15, 'fblrt'); K.mat(M.lamp, [1, 0.88, 0.70], 0.4, 0.5, 0, 1); K.poly([[ARM - 0.08, HIGH - 0.102, -0.12], [ARM + 0.54, HIGH - 0.102, -0.12], [ARM + 0.54, HIGH - 0.102, 0.12], [ARM - 0.08, HIGH - 0.102, 0.12]]); };
  const clear = (s) => s > B.mouth + 8 && ![road.nose, B.nose, B.nose2].some((q) => Math.abs(s - q) < 9) && B.gantries.every((q) => Math.abs(q[0] - s) > 6); for (let s = 22; s < road.len - 10; s += STEPL) { if (clear(s)) mast(main, s); const o = s + STEPL / 2; if (o > other.s0 + 4 && o < other.s1 - 4 && clear(o)) mast(other, o); }
  // in the trench and along the 湾岸線 beyond it: masts between the two ways, with an arm over either
  const twin = (R, s) => { const K0 = R === road ? 'main' : 'E', S = R.strips.main, w = R.fill(s); if (w < 0.7) return; const e = -S.r(s) - 0.4 - w / 2, p = R.at(s), P = R.point(S, s, e), K = kit(R === road ? s : s + 20000); void K0; K.at(P[0], P[1], P[2], p.th - Math.PI / 2); steel(K, PALE); K.box(-0.2, 0.2, 0.3, 0.7, -0.2, 0.2); K.rod([0, 0.5, 0], [0, HIGH, 0], 0.115, 0.075, 10); for (const k of [1, -1]) { K.rod([0, HIGH - 0.35, 0], [k * 2.1, HIGH + 0.05, 0], 0.055, 0.045, 8); K.box(Math.min(k * 1.9, k * 2.65), Math.max(k * 1.9, k * 2.65), HIGH, HIGH + 0.12, -0.15, 0.15, 'fblrt'); } };
  for (let s = B.mouth + 30; s < B.nose - 5; s += STEPL) twin(road, s); { const E = road.sides.find((q) => q.name === 'E'); for (let s = 25; s < E.len - 5; s += STEPL) twin(E, s); }
  // green plates that point to the way out, on every third mast from the first one on
  const flee = B.signs.find((q) => q[1] === 'exit')[0]; for (let s = 32; s < B.mouth; s += 48) plate(frame(main, s, main.l(s) + 0.05), 'flee', 0, 1.7, 0.5, 0.12, 0.7); for (let s = 22; s < j1; s += STEPL) if (s > flee - 20 && Math.round((s - 22) / STEPL) % 3 === 0) plate(frame(main, s, main.l(s) + 0.22), 'flee', 0, 2.3, 0.42, 0.12);
  // ------------------------------------------------------------------ pipes on the low walls of the hanging part
  for (const [S, e] of [[main, (s) => main.l(s) + 0.2], [main, (s) => -main.r(s) - 0.2], [other, (s) => other.r(s) + 0.2], [other, (s) => -other.l(s) - 0.2]]) for (let s = j0 + 1; s < j1 - 1; s += 10) { const K = kit(s); K.at(0, 0, 0, 0); steel(K, PALE); const b = Math.min(j1 - 1, s + 10); for (const [h, r] of [[0.55, 0.045], [0.83, 0.045], [1.12, 0.06]]) K.rod(road.point(S, s, e(s), h), road.point(S, b, e(b), h), r, undefined, 7); for (let q = s; q < b - 0.1; q += 2) { const p = road.at(q), P = road.point(S, q, e(q)); K.at(P[0], P[1], P[2], p.th - Math.PI / 2); K.box(-0.055, 0.055, 0.28, 1.12, -0.04, 0.04, 'fblr'); } }
  // ------------------------------------------------------------------ the fences on the left wall
  const nets = { p: [], n: [], u: [], i: [] }, [FH, FS] = B.fence; for (const [a, b] of B.fences) for (let s = a; s < b; s += FS) {
    if (Math.abs(s - road.nose) < 7) continue; const q = Math.min(b, s + FS), e = (x) => main.l(x) + 0.24, h = B.wall[1], K = frame(main, s, e(s)); steel(K, PALE); K.box(-0.04, 0.04, h, h + FH, -0.04, 0.04, 'fblrt'); K.at(0, 0, 0, 0); if (Math.abs(q - road.nose) < 7) continue; for (const y of [h + 0.12, h + FH - 0.03]) K.rod(road.point(main, s, e(s), y), road.point(main, q, e(q), y), 0.024, undefined, 5);
    const k = nets.p.length / 3, th = road.at(s).th; for (const [x, y] of [[s, h + 0.1], [q, h + 0.1], [q, h + FH], [s, h + FH]]) { nets.p.push(...road.point(main, x, e(x), y)); nets.n.push(Math.sin(th), 0, Math.cos(th)); nets.u.push(x, y); } nets.i.push(k, k + 1, k + 2, k, k + 2, k + 3); }
  // ------------------------------------------------------------------ gantries
  for (const [s, what] of B.ahead) {      // over the trench: which lane goes where
    const L = main.l(s) + 0.75, R = main.r(s) + 0.2, K = frame(main, s, 0), Y = 6.6; steel(K, PALE); for (const x of [-L, R + 0.6]) K.rod([x, 0, 0], [x, Y + 0.95, 0], 0.19, 0.17, 12, true); for (const y of [0, 0.9]) for (const z of [0.3, -0.3]) K.rod([-L, Y + y, z], [R + 0.6, Y + y, z], 0.075, undefined, 8, true); const n = Math.round((L + R) / 1.2); for (let i = 0; i < n; i++) { const a = -L + (L + R + 0.6) * i / n, b = -L + (L + R + 0.6) * (i + 1) / n; for (const z of [0.3, -0.3]) K.rod(i % 2 ? [a, Y, z] : [a, Y + 0.9, z], i % 2 ? [b, Y + 0.9, z] : [b, Y, z], 0.035, undefined, 5); }
    plate(K, what === 'soon' ? 'exit1' : 'exit2', what === 'soon' ? -2.6 : -1.2, Y - 0.85, 4.6, 0.46); plate(K, 'coast', what === 'soon' ? 3.9 : R - 5.2, Y - 0.85, 4.6, 0.46); }
  for (const [s, side, what] of B.gantries) {
    const L = main.l(s) + 0.75, R = main.r(s) + 0.2, o = other.c(s) - other.l(s) - 0.75; const truss = (K, x0, x1, y) => { steel(K, PALE); for (const [h, z] of [[0, 0.35], [0, -0.35], [0.9, 0.35], [0.9, -0.35]]) K.rod([x0, y + h, z], [x1, y + h, z], 0.075, undefined, 8, true); const n = Math.round((x1 - x0) / 1.1); for (let i = 0; i < n; i++) { const a = x0 + (x1 - x0) * i / n, b = x0 + (x1 - x0) * (i + 1) / n; for (const z of [0.35, -0.35]) K.rod(i % 2 ? [a, y, z] : [a, y + 0.9, z], i % 2 ? [b, y + 0.9, z] : [b, y, z], 0.035, undefined, 5); K.rod([a, y + 0.9, i % 2 ? 0.35 : -0.35], [b, y + 0.9, i % 2 ? -0.35 : 0.35], 0.03, undefined, 5); } };
    // a leg of two raking posts, as wide as an A along the road
    const leg = (K, x, y, y0 = -1.2) => { steel(K, PALE); for (const z of [1.5, -1.5]) K.rod([x, y0, z], [x, y + 0.9, z * 0.24], 0.15, 0.13, 12); for (const h of [1.8, 3.6]) { const z = 1.5 - (1.5 * 0.76) * (h - y0) / (y + 0.9 - y0); K.rod([x, h, z], [x, h, -z], 0.07, undefined, 7); } }, post = (K, x, y) => { steel(K, PALE); K.rod([x, 0.2, 0], [x, y + 0.9, 0], 0.17, 0.15, 12, true); };
    // the frame of our own way: x to the right, so the other carriageway lies at x > 0
    const K = frame(main, s, 0), Y = 6.5, dark = (x, w, h) => { steel(K, BACK); K.box(x - w / 2, x + w / 2, Y - h * 0.35, Y + h * 0.65, -0.62, -0.5, 'fblrtd'); steel(K, ZINC); for (const a of [-0.32, 0, 0.32]) K.box(x + a * w - 0.05, x + a * w + 0.05, Y - h * 0.35, Y + h * 0.65, -0.5, -0.42, 'flr'); for (const b of [0.1, 0.5]) K.box(x - w / 2, x + w / 2, Y - h * 0.35 + b * h, Y - h * 0.35 + b * h + 0.06, -0.5, -0.44, 'ftd'); };
    if (side === 'both') { leg(K, -L, Y); leg(K, -o, Y); truss(K, -L, -o, Y); dark(-other.c(s) + 0.3, 5.2, 2.5); }
    else if (side === 'opp') { leg(K, -o, Y); post(K, (R - other.c(s) - other.r(s)) / 2 + 0.05, Y); truss(K, R, -o, Y); if (what === 'back') { dark(-other.c(s) - 1.7, 2.9, 2.1); dark(-other.c(s) + 1.9, 3.0, 2.1); } }
    else { leg(K, -L, Y); post(K, R, Y); truss(K, -L, R, Y); const near = s < 3440 - B.s0; plate(K, 'guide', near ? 0.6 : 1.7, Y - 0.75, near ? 4.8 : 3.3, 0.5); if (!near) plate(K, 'park', -1.9, Y - 0.75, 2.9, 0.5); }
  }
  // ------------------------------------------------------------------ signs on poles at the left wall
  for (const [s, what] of B.signs) { if (what === 'exit') continue; const K = frame(main, s, main.l(s) + 0.25), h = B.wall[1], pole = (y, r = 0.05) => { steel(K, PALE); K.rod([0, h, -0.06], [0, y, -0.06], r, undefined, 9, true); }; if (what === 'panel') { pole(3.6); plate(K, 'route', 0, 2.5, 1.15); }
    else if (what === 'warn') { pole(4.3); const c = 3.55, r = 0.64, [a, b, d, f] = AT.warn, m = [(a + d) / 2, (b + f) / 2]; K.mat(M.print, [1, 1, 1], 0.4); K.poly([[0, c - r, 0], [r, c, 0], [0, c + r, 0], [-r, c, 0]], [[m[0], b], [d, m[1]], [m[0], f], [a, m[1]]]); steel(K, BACK); K.poly([[0, c + r, -0.01], [r, c, -0.01], [0, c - r, -0.01], [-r, c, -0.01]]); plate(K, 'side', 0, 2.2, 1.0); }
    else if (what === 'board') { for (const x of [-1.1, 1.1]) { steel(K, PALE); K.rod([x, h, -0.1], [x, 4.6, -0.1], 0.07, undefined, 9, true); } plate(K, 'board', 0, 3.1, 3.6, 0.1, 0.16); steel(K, BACK); K.box(-1.86, 1.86, 3.04, 4.28, -0.16, 0.04, 'blrtd'); }
    else if (what === 'speed') { pole(3.9, 0.07); plate(K, 'speed', 0, 2.75, 1.0, 0.08, 0.2); } }
  // the name of the bridge at its two ends, posts with the distance, the telephones
  for (const [S, s] of [[main, j0 - 14], [other, j1 + 24]]) { const K = frame(S, s, S.l(s) + 0.25); steel(K, PALE); for (const x of [-0.75, 0.75]) K.rod([x, 0.9, -0.06], [x, 3.0, -0.06], 0.045, undefined, 8, true); plate(K, 'bridge', 0, 2.2, 2.6); }
  for (let s = 130; s < road.len; s += 200) { if (!clear(s)) continue; const K = frame(main, s, main.l(s) + 0.24); steel(K, PALE); K.rod([0, 0.3, -0.05], [0, 1.9, -0.05], 0.03, undefined, 7); plate(K, 'km', 0, 1.45, 0.30); }
  for (let s = 300; s < road.len; s += 500) { if (!clear(s)) continue; const K = frame(main, s, main.l(s) + 0.62), h = top(s); K.mat(M.paint, [0.05, 0.30, 0.17], 0.4); K.box(-0.28, 0.28, h - 0.5, h + 1.15, -0.25, 0.25); steel(K, PALE); K.rod([0, h + 1.1, 0], [0, h + 1.8, 0], 0.03, undefined, 7); plate(K, 'phone', 0, h + 1.55, 0.42, 0.05); }
  // ------------------------------------------------------------------ the nose of the entrance: orange posts in the hatching, a cushion before the end of the walls
  { const n = road.nose; for (let s = n + 3; s < B.zebra[1] - 3; s += 3) { const e = (3.75 + ramp.c(Math.min(s, B.ramp[1])) - 1.95) / 2, K = frame(main, s, e); K.mat(M.plastic, [0.62, 0.17, 0.03], 0.4); K.rod([0, 0, 0], [0, 0.05, 0], 0.12, 0.10, 12, true); K.rod([0, 0.05, 0], [0, 0.80, 0], 0.045, undefined, 10, true); K.mat(M.plastic, [0.75, 0.75, 0.72], 0.4); for (const y of [0.45, 0.62]) K.rod([0, y, 0], [0, y + 0.08, 0], 0.047, undefined, 10); posts.push([s, e]); }
    const e = (main.l(n - 5) + 0.4 + ramp.c(n - 5) - 2.75) / 2, K = frame(main, n - 3, e); for (let i = 0; i < 3; i++) { K.mat(M.plastic, i % 2 ? [0.70, 0.52, 0.04] : [0.035, 0.035, 0.035], 0.4); K.rod([0, 0, -1.6 * i], [0, 1.05, -1.6 * i], 0.62, undefined, 20, true); } }
  // the two noses of the junction: a row of grey boxes that would take up a blow, with a yellow face. (Drums and orange posts, as at the entrance, KeiPilot takes for people here, on a road that
  // rises to eye level: it braked ten times on the ramp.)
  for (const [n, e, back] of [[B.nose, (-main.r(B.nose + 6) + road.eo(B.nose) + 4.4) / 2, 1], [B.nose2, (-main.r(B.nose2 - 6) + road.jo(B.nose2) + 3.8) / 2, -1]]) {
    const K = frame(main, n - 2 * back + (back < 0 ? 3 : 0), e), z = (a, b) => [Math.min(-a * back, -b * back), Math.max(-a * back, -b * back)]; K.mat(M.plastic, [0.42, 0.42, 0.40], 0.5); for (let i = 0; i < 4; i++) K.box(-0.42, 0.42, 0.1, 0.75, ...z(i * 1.1, i * 1.1 + 0.95)); K.mat(M.plastic, [0.70, 0.52, 0.04], 0.4); K.box(-0.43, 0.43, 0.15, 0.7, ...z(-0.06, 0)); }
  return { nets, posts };
}

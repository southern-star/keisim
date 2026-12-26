// What was built over the streets of 六本木 and between them: the expressway on its pillars, the round tower at 六丁目, a white tent of
// folded planes, a footbridge over けやき坂. None of them is in the open data as it looks (the lines and the plan of the tower are):
// their shapes are made up after the videos of scripts/roppongi_survey.py. Heights are metres above the plan's zero here, not
// above the street: the kits these go into do not follow the land.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { LOBBY } from '../ginza/kinds.js';
import { rng } from '../../physics/noise.js';

const PALE = [0.50, 0.485, 0.445], GREY = [0.40, 0.40, 0.39], coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0);
export const CLEAR = 6.4;      // m under the beams
const DECK = CLEAR + 2.35;

/** The line of the expressway, on beyond the plan, with the level of its carriageway: [[x, y, z, heading], ...] every 6 m. */
export function lineOf(line, land) {
  const out = line.map((p) => p.slice()), on = (a, b, n) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]); return Array.from({ length: n }, (_, i) => [b[0] + (b[0] - a[0]) / L * 6 * (i + 1), b[1] + (b[1] - a[1]) / L * 6 * (i + 1)]); };
  const P = [...on(out[6], out[0], 60).reverse(), ...out, ...on(out.at(-7), out.at(-1), 60)], z = P.map((p) => land.at(p[0], p[1])), R = 9; return P.map((p, i) => { let s = 0, m = 0, top = -1e9; for (let k = -R; k <= R; k++) { const j = i + k; if (j < 0 || j >= P.length) continue; const w = 1 - Math.abs(k) / (R + 1); s += w * z[j]; m += w; if (Math.abs(k) < 3) top = Math.max(top, z[j]); } const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)]; return [p[0], p[1], Math.max(s / m, top - 0.4) + DECK, Math.atan2(b[1] - a[1], b[0] - a[0])]; });
}
const HALF = 8.7;
export function viaduct({ kit, P3, S, land, out }, line) {
  const L = lineOf(line, land), at = (p, d, z) => { const [x, y] = P3(p[0] - Math.sin(p[3]) * d, p[1] + Math.cos(p[3]) * d); return [x, p[2] + z, y]; }, prof = [[HALF, 1.15], [HALF, -0.42], [6.9, -0.62], [3.7, -0.80], [3.3, -2.3], [-3.3, -2.3], [-3.7, -0.80], [-6.9, -0.62], [-HALF, -0.42], [-HALF, 1.15], [-HALF + 0.25, 1.15], [-HALF + 0.25, 0], [HALF - 0.25, 0], [HALF - 0.25, 1.15], [HALF, 1.15]];
  for (let i = 0; i + 1 < L.length; i++) {
    const a = L[i], b = L[i + 1], K = kit((a[0] + b[0]) / 2, (a[1] + b[1]) / 2); K.at(0, 0, 0, 0); prof.forEach(([d, z], j) => { const q = prof[j + 1]; if (!q) return; if (j === 11) K.mat(M.concrete, [0.10, 0.10, 0.105], 0.4); else if (j === 3 || j === 4 || j === 5) K.mat(M.paint, PALE.map((c) => c * 0.94), 0.45, 0, 0.3, 0); else K.mat(M.paint, PALE, 0.4, 0, 0.3, 0); K.poly([at(a, d, z), at(a, q[0], q[1]), at(b, q[0], q[1]), at(b, d, z)]); });
    // ribs under the wings, a rail and a pipe along them
    for (const e of [1, -1]) { K.mat(M.paint, PALE.map((c) => c * 0.9), 0.4, 0, 0.3, 0); const r = [at(a, e * 3.5, -1.5), at(a, e * 8.3, -0.55), at(a, e * 3.5, -0.75)], q = r.map((p) => p.slice()); K.poly(r); K.poly(q.reverse()); coat(K, [0.44, 0.44, 0.43]); K.rod(at(a, e * 3.55, -1.9), at(b, e * 3.55, -1.9), 0.09, undefined, 6); K.rod(at(a, e * HALF, 1.3), at(b, e * HALF, 1.3), 0.035, undefined, 5); K.rod(at(a, e * HALF, 1.1), at(a, e * HALF, 1.32), 0.03, undefined, 4); }
  }
  // the pillars, where the strip in the middle of the street has room for them
  let last = null; for (let i = 0; i < L.length; i++) {
    const p = L[i]; if (last && Math.hypot(p[0] - last[0], p[1] - last[1]) < 34) continue; const inn = S.inside(p[0], p[1], 6); let d = null; if (inn) { for (let o = 0; o < 4 && d === null; o += 0.25) for (const e of [1, -1]) { const x = p[0] - Math.sin(p[3]) * o * e, y = p[1] + Math.cos(p[3]) * o * e; if (S.roadSd(x, y) < -1.25 && Math.hypot(p[0], p[1]) > 0) { d = o * e; break; } } if (d === null) continue; } else d = 0;
    last = p; const x = p[0] - Math.sin(p[3]) * d, y = p[1] + Math.cos(p[3]) * d, [X, Z] = P3(x, y), K = kit(x, y), g = land.at(x, y) - 0.4, u = p[2] - 2.3; K.at(X, 0, Z, frontRot(Math.cos(p[3]), Math.sin(p[3]))); K.mat(M.concrete, GREY, 0.3 + 0.4 * ((i * 0.37) % 1)); K.box(-1.0, 1.0, g, u - 0.2, -1.05, 1.05, 'fblr'); K.mat(M.concrete, GREY.map((c) => c * 0.8), 0.5); K.box(-1.12, 1.12, g, g + 1.35, -1.17, 1.17, 'fblrt');
    // the beam it carries: from side to side, lower in the middle (x runs across the street here, mirrored to the line's left)
    K.mat(M.paint, PALE, 0.5, 0, 0.3, 0); const w = 6.6; for (const z of [0.95, -0.95]) { const q = [[-w, u + 1.35, z], [-1.4, u - 0.65, z], [1.4, u - 0.65, z], [w, u + 1.35, z], [w, u + 1.75, z], [-w, u + 1.75, z]]; K.poly(z > 0 ? q : q.reverse()); } K.poly([[-w, u + 1.35, -0.95], [-1.4, u - 0.65, -0.95], [-1.4, u - 0.65, 0.95], [-w, u + 1.35, 0.95]]); K.poly([[1.4, u - 0.65, -0.95], [w, u + 1.35, -0.95], [w, u + 1.35, 0.95], [1.4, u - 0.65, 0.95]]); K.poly([[-1.4, u - 0.65, -0.95], [1.4, u - 0.65, -0.95], [1.4, u - 0.65, 0.95], [-1.4, u - 0.65, 0.95]]);
    if (inn) { const c = Math.cos(p[3]), s = Math.sin(p[3]), q = (a, b) => [x + c * a - s * b, y + s * a + c * b]; out.slabs.push([x, y, ...q(1.1, 1.05), ...q(-1.1, 1.05), ...q(-1.1, -1.05), ...q(1.1, -1.05)]); out.posts.push([x, y]); }
  }
  // low white rails on both edges of that strip
  return L;
}

/** The round tower: glass at its foot, pale curved panels, a wide dark brim. b: the house whose place it takes. */
export function drum({ K, F, P3, land, out }, b) {
  const cx = b.x, cy = b.y, R = Math.sqrt(b.area / Math.PI), [X, Z] = P3(cx, cy), g = Math.max(...Array.from({ length: 8 }, (_, i) => land.at(cx + Math.cos(i * 0.785) * R, cy + Math.sin(i * 0.785) * R))), low = g - 2.2, n = 40; K.at(X, g, Z, 0); F.at(X, g, Z, 0);
  const P = (i, r = R) => [Math.cos(i / n * 6.2832) * r, -Math.sin(i / n * 6.2832) * r], ring = (y0, y1, r) => { for (let i = 0; i < n; i++) { const a = P(i, r), c = P(i + 1, r); K.poly([[a[0], y0, a[1]], [c[0], y0, c[1]], [c[0], y1, c[1]], [a[0], y1, a[1]]]); } }, w = 6.2832 * R / n;
  K.mat(M.concrete, [0.40, 0.395, 0.38], 0.4); ring(low - g, 0.35, R + 0.05); for (let i = 0; i < n; i++) { const a = P(i), c = P(i + 1); F.mat(LOBBY, [1, 1, 1], (i * 0.37) % 1, 4.6 / 6, w / 25.5, 0.55); F.poly([[a[0], 0.35, a[1]], [c[0], 0.35, c[1]], [c[0], 4.9, c[1]], [a[0], 4.9, a[1]]], [[i * w, 0], [(i + 1) * w, 0], [(i + 1) * w, 4.6], [i * w, 4.6]]); }
  coat(K, [0.10, 0.10, 0.105]); for (let i = 0; i < n; i++) { const a = P(i, R + 0.04); K.rod([a[0], 0.3, a[1]], [a[0], 4.9, a[1]], 0.045, undefined, 5); } K.rod([0, 4.8, 0], [0, 5.3, 0], R + 0.5, undefined, n, true);
  // panels: sage and cream in broad slanting fields (made up)
  const m = 4, h = (17.4 - 5.3) / m; for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { const a = P(i), c = P(i + 1), y = 5.3 + j * h, f = Math.sin((i + j * 2.6) / n * 6.2832 * 3) > 0.15; K.mat(M.paint, f ? [0.34, 0.47, 0.38] : [0.62, 0.62, 0.56], 0.3 + 0.02 * ((i * 7 + j * 3) % 5), 0, 0.4, 0); K.poly([[a[0], y + 0.02, a[1]], [c[0], y + 0.02, c[1]], [c[0], y + h - 0.02, c[1]], [a[0], y + h - 0.02, a[1]]]); }
  coat(K, [0.16, 0.165, 0.17]); ring(5.3, 17.4, R - 0.03); K.rod([0, 17.4, 0], [0, 18.0, 0], R + 0.3, R + 1.7, 48, true); K.rod([0, 18.0, 0], [0, 19.3, 0], R + 1.7, undefined, 48, true); K.mat(M.lamp, [1, 0.92, 0.78], 0.3, 0.02); for (let i = 0; i < n; i += 2) { const a = P(i, R + 0.2); K.rod([a[0], 5.28, a[1]], [a[0], 5.31, a[1]], 0.09, undefined, 8, true); }
  for (let i = 0; i < 16; i++) { const a = i / 16 * 6.2832, b1 = (i + 1) / 16 * 6.2832, q = (t, r) => [cx + Math.cos(t) * r, cy + Math.sin(t) * r]; out.slabs.push([...q((a + b1) / 2, R), ...q(a, R), ...q(b1, R), ...q(b1, R - 0.8), ...q(a, R - 0.8)]); }
}

/** A white roof of folded planes, glass in its gables. p: front left, front right, back right, back left as one stands before it (plan). */
export function tent({ K, P3, land, out }, p) {
  const m = 3, mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], g = Math.max(...p.map((q) => land.at(...q))), at = (q, y) => { const [x, z] = P3(...q); return [x, g + y, z]; }, both = (q) => { K.poly(q); K.poly(q.slice().reverse()); }; K.at(0, 0, 0, 0);
  for (let i = 0; i < m; i++) { const a = mix(p[0], p[1], i / m), c = mix(p[0], p[1], (i + 1) / m), b = mix(p[3], p[2], i / m), d = mix(p[3], p[2], (i + 1) / m), t = mix(a, c, 0.5), u = mix(b, d, 0.5), h = [9.5, 12.5, 8.5][i], back = h * 0.55; K.mat(M.paint, [0.70, 0.70, 0.68], 0.3 + 0.2 * i, 0, 0.3, 0); both([at(a, 0.6), at(t, h), at(u, back), at(b, 0.5)]); both([at(t, h), at(c, 0.6), at(d, 0.5), at(u, back)]); K.mat(M.glass, [0.34, 0.42, 0.44], 0.2 + 0.3 * i, 2 / 255, 0.7, 0.4); const f = (q, y) => { const e = mix(q, mix(p[3], p[2], 0.5), 0.05); return at(e, y); }; K.poly([f(a, 0.2), f(c, 0.2), f(t, h - 0.5)], [[0, 0], [5, 0], [2.5, 8]]); coat(K, [0.5, 0.5, 0.49]); for (const s of [0.3, 0.5, 0.7]) { const q = mix(a, c, s); K.rod(f(q, 0.1), f(q, (h - 0.6) * (1 - Math.abs(s - 0.5) * 2)), 0.05, undefined, 6); } }
  K.mat(M.concrete, [0.44, 0.43, 0.41], 0.3); for (let i = 0; i < 4; i++) { const a = p[i], b = p[(i + 1) % 4]; both([at(a, -1), at(b, -1), at(b, 0.6), at(a, 0.6)]); } out.slabs.push([(p[0][0] + p[2][0]) / 2, (p[0][1] + p[2][1]) / 2, ...p[0], ...p[1], ...p[2], ...p[3]]);
}

/** The mouth of the tunnel under ヒルズ, across all the lanes that lead into it: concrete, dark inside. p: a point on its line, th: the way out. */
export function portal({ kit, P3, S, land, out }, [x, y, th]) {
  const c = Math.cos(th), s = Math.sin(th), at = (a, d) => [x + c * a - s * d, y + s * a + c * d], open = []; let a = null; for (let d = -30; d <= 30; d += 0.2) { const on = S.roadSd(...at(2.5, d)) > 0.1; if (on && a === null) a = d; if (!on && a !== null) { if (d - a > 2.5) open.push([a - 0.5, d + 0.3]); a = null; } } if (!open.length) return;
  const [X, Z] = P3(x, y), K = kit(x, y), g = land.at(...at(2, 0)), L = open[0][0] - 1.6, R = open.at(-1)[1] + 1.6, H = 5.3, T = 7.6, low = -1.5, conc = (k = 1) => K.mat(M.concrete, [0.43 * k, 0.425 * k, 0.40 * k], 0.4); K.at(X, g, Z, frontRot(c, s)); conc(); K.box(L, R, H, T, -34, 0, 'fblrt'); conc(0.9); K.box(L - 0.3, R + 0.3, T, T + 0.9, -0.5, 0.25, 'fbt');
  let x0 = L; for (const [p, q] of [...open, [R, R]]) { conc(); K.box(x0, p, low, H, -34, 0, 'flr'); x0 = q; } for (const [p, q] of open) { K.mat(M.concrete, [0.10, 0.10, 0.10], 0.5); K.poly([[p, low, -12], [q, low, -12], [q, H, -12], [p, H, -12]]); K.poly([[p, H - 0.01, -12], [q, H - 0.01, -12], [q, H - 0.01, 0], [p, H - 0.01, 0]]); K.mat(M.lamp, [1, 0.82, 0.55], 0.3, 0.03); for (const z of [-3, -7]) K.box((p + q) / 2 - 0.5, (p + q) / 2 + 0.5, H - 0.1, H - 0.05, z, z + 0.25, 'fd'); }
  const r = rng(31); for (let d = L; d < R; d += 0.7) { const q = at(-0.9, d), [x1, z1] = P3(...q); out.high.push(x1, g + T + 0.7, z1, 0.45 + 0.2 * r(), r() * 6.28, 0, 0, r()); }
}

/** The footbridge: a slab from side to side, green hanging over its edges, on two thick columns that widen at the top. */
export function footbridge({ kit, P3, S, land, out }, [x, y, th]) {
  const [X, Z] = P3(x, y), K = kit(x, y), z = land.at(x, y) + 5.3, W = 3.6, r = rng(77), along = frontRot(Math.cos(th), Math.sin(th)), P = (a, d) => [x + Math.cos(th) * a - Math.sin(th) * d, y + Math.sin(th) * a + Math.cos(th) * d]; K.at(X, z, Z, along);      // the front looks down the street, x across it
  K.mat(M.concrete, [0.50, 0.48, 0.44], 0.4); K.box(-26, 26, 0, 0.9, -W, W, 'fblrtd'); K.box(-26, 26, 0.9, 1.45, W - 0.7, W, 'fbt'); K.box(-26, 26, 0.9, 1.45, -W, -W + 0.7, 'fbt'); coat(K, [0.42, 0.43, 0.43]); for (const e of [1, -1]) { K.rod([-26, 2.35, e * (W - 0.75)], [26, 2.35, e * (W - 0.75)], 0.03, undefined, 6); for (let u = -26; u <= 26; u += 1.6) K.rod([u, 1.4, e * (W - 0.75)], [u, 2.35, e * (W - 0.75)], 0.022, undefined, 5); }
  for (const e of [1, -1]) for (let u = -25.6; u < 26; u += 0.62) { const c = Math.cos(along), s = Math.sin(along), f = e * (W - 0.1), q = 0.34 + 0.2 * r(); out.high.push(X + c * u + s * f, z + 1.35 - 0.35 * r(), Z - s * u + c * f, q, r() * 6.28, 0, 0, r()); }
  for (const e of [1, -1]) { let d = 0; for (let o = 6; o < 14 && !d; o += 0.2) { const q = P(0, e * o); if (S.roadSd(...q) < -1.5) d = o; } if (!d) continue; const q = P(0, e * d), [x1, z1] = P3(...q), g = land.at(...q), k = kit(...q); k.at(x1, 0, z1, 0).mat(M.concrete, [0.42, 0.41, 0.385], 0.5); k.rod([0, g - 0.3, 0], [0, z - 0.7, 0], 0.72, 0.66, 22); k.rod([0, z - 0.7, 0], [0, z + 0.05, 0], 0.66, 1.7, 22); for (let i = 0; i < 26; i++) { const a = r() * 6.28, h = g + 0.3 + (z - g - 1.6) * r(); out.high.push(x1 + Math.cos(a) * 0.7, h, z1 + Math.sin(a) * 0.7, 0.30 + 0.14 * r(), r() * 6.28, 0, 0, r()); } out.posts.push(q); const b = [0.75, 0.75, -0.75, -0.75].map((v, i) => [q[0] + v, q[1] + (i % 3 ? -0.75 : 0.75)]).flat(); out.slabs.push([...q, ...b]); }
}

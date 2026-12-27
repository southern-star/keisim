// What makes 渋谷 渋谷, and is no plain house: the corner houses round the scramble crossing with their screens, the fashion house with
// its silver cylinder at 道玄坂下, the viaduct of the railway, the bridge between the halves of the department store, the dog on the
// station square. Outlines, heights and bridges are the 3D city model's; what they look like is made up from what everybody knows
// of the place, not after photographs. Names and pictures on them are invented.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { quad } from '../omori/front.js';
import { ATLAS } from '../omori/atlas.js';

const coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0), DARK = [0.035, 0.035, 0.038], SILVER = [0.60, 0.61, 0.62];
/** The side of a house that looks most towards (x, y), long ones first. */
const towards = (b, [x, y], least = 5) => b.sides.filter((s) => s.L > least && s.other < 2).map((s) => { const mx = (s.a[0] + s.c[0]) / 2, my = (s.a[1] + s.c[1]) / 2, d = Math.hypot(x - mx, y - my); return [((x - mx) * s.nx + (y - my) * s.ny) / d * Math.min(1, 0.4 + s.L / 20), s]; }).sort((p, q) => q[0] - p[0]).map((q) => q[1]);

/** X: the kit of this house and `screen`. at: the middle of the crossing it looks at. */
export function tower({ K, P3, screen }, b, at) {
  const face = (s) => { const [x, z] = P3(...s.a); K.at(x, 0, z, frontRot(s.nx, s.ny)); return s; }, frame = (x0, x1, y0, y1, z = 0.5) => { coat(K, DARK); K.box(x0 - 0.25, x1 + 0.25, y0 - 0.25, y1 + 0.25, 0, z, 'flrtd'); }, name = (x0, x1, y, k) => { const [u0, v0, u1, v1] = ATLAS[k], w = x1 - x0, h = w / 8; coat(K, DARK); K.box(x0 - 0.1, x1 + 0.1, y - 0.1, y + h + 0.1, 0, 0.26, 'flrtd'); quad(K, x0, x1, y, y + h, 0.27, k, 0.05); };
  const [s, s2] = towards(b, at), k = b.look.tower; if (!s) return; const L = s.L;
  if (k === 'gate') {      // glass all over, a screen as wide as the house, fins of glass before the rest
    face(s); const w = L - 1.6, h = Math.min(w * 1.2, 19), y0 = 9.6; frame(0.8, L - 0.8, y0, y0 + h, 0.6); screen(0.8, L - 0.8, y0, y0 + h, 0.62, 0); name(L * 0.15, L * 0.85, 7.4, 'b2'); coat(K, [0.5, 0.52, 0.53]); for (let x = 0.4; x < L; x += 1.6) K.box(x - 0.03, x + 0.03, y0 + h + 1.2, s.h - 0.5, 0, 0.5, 'flrtd'); K.box(0, L, s.h - 1.1, s.h + 0.9, 0.05, 0.35, 'fblrtd');
    if (s2) { face(s2); name(s2.L * 0.2, s2.L * 0.8, 8.2, 'b2'); frame(s2.L * 0.62, s2.L * 0.62 + 3.0, 12, 20, 0.4); screen(s2.L * 0.62, s2.L * 0.62 + 3.0, 12, 20, 0.42, 3); }
  } else if (k === 'long') {      // three screens one beside and over the other
    face(s); const w = Math.min(L - 1.2, 11), x = L / 2; frame(x - w / 2, x + w / 2, 13.5, 13.5 + w * 0.58); screen(x - w / 2, x + w / 2, 13.5, 13.5 + w * 0.58, 0.52, 1); name(x - w / 2, x + w / 2, 9.6, 'b7'); if (s2 && s2.L > 9) { face(s2); frame(3, 11, 14, 20); screen(3, 11, 14, 20, 0.52, 4); name(13, Math.min(s2.L - 1, 24), 15.5, 'b7'); }
  } else if (k === 'corner') {
    face(s); const w = Math.min(L - 0.8, 9.5), x = L / 2, h = Math.min(w * 1.15, s.h - 15); frame(x - w / 2, x + w / 2, 11.5, 11.5 + h); screen(x - w / 2, x + w / 2, 11.5, 11.5 + h, 0.52, 2); name(x - w / 2, x + w / 2, 7.6, 'b5'); if (s2 && s2.L > 8) { face(s2); frame(s2.L / 2 - 4, s2.L / 2 + 4, 18, 22.5); screen(s2.L / 2 - 4, s2.L / 2 + 4, 18, 22.5, 0.52, 1); }
  } else if (k === 'round') {      // the cylinder stands round the corner that looks down the street to the crossing
    let c = b.ring[0], best = -1e9; const dx = at[0] - b.x, dy = at[1] - b.y; for (const p of b.ring) { const v = p[0] * dx + p[1] * dy; if (v > best) { best = v; c = p; } } const d = Math.hypot(dx, dy), R = 6.6, cx = c[0] - dx / d * (R - 0.9), cy = c[1] - dy / d * (R - 0.9), [X, Z] = P3(cx, cy), H = b.h + 5.5, n = 48; K.at(X, 0, Z, 0);
    const ring = (y0, y1, r) => K.rod([0, y0, 0], [0, y1, 0], r, undefined, n); K.mat(M.glass, [0.5, 0.5, 0.5], 0.4, 4.3 / 255, 1, 0.66); K.rod([0, 0, 0], [0, 4.4, 0], R - 0.5, undefined, n); coat(K, [0.30, 0.31, 0.31]); ring(4.4, 5.6, R + 0.25); K.rod([0, 4.38, 0], [0, 4.4, 0], R + 0.25, undefined, n, true); K.rod([0, 5.6, 0], [0, 5.62, 0], R + 0.25, undefined, n, true); coat(K, SILVER); ring(5.6, H, R); K.rod([0, H - 0.02, 0], [0, H, 0], R, undefined, n, true); coat(K, [0.34, 0.345, 0.35]); for (let y = 7.8; y < H; y += 2.2) K.rod([0, y, 0], [0, y + 0.05, 0], R + 0.012, undefined, n); for (let i = 0; i < 24; i++) { const a = i / 24 * 6.2832; K.rod([Math.cos(a) * R, 5.6, Math.sin(a) * R], [Math.cos(a) * R, H, Math.sin(a) * R], 0.022, undefined, 4); }
    K.at(X, 0, Z, frontRot(dx / d, dy / d)); const w = 4.4; K.mat(M.paint, [0.66, 0.655, 0.64], 0.4); K.box(-w / 2 - 0.3, w / 2 + 0.3, H - 9.4, H - 3.4, R - 1.2, R + 0.35, 'flrtd'); quad(K, -w / 2, w / 2, H - 9.0, H - 3.8, R + 0.36, 'kei'); frame2(K, R); const y0 = 9; screen(-3.2, 3.2, y0, y0 + 9.5, R + 0.52, 3);
  }
}
const frame2 = (K, R) => { coat(K, DARK); K.box(-3.45, 3.45, 8.75, 18.75, R - 1.4, R + 0.5, 'flrtd'); };

/** Boards on the houses round the crossing, on the side that looks at it: pictures of light on some, printed ones on the others. n: which. */
export function board({ K, P3, grid, screen }, b, at, n) {
  const s = towards(b, at, 5)[0]; if (!s || s.h < 11) return; const mx = (s.a[0] + s.c[0]) / 2, my = (s.a[1] + s.c[1]) / 2, dx = at[0] - mx, dy = at[1] - my, d = Math.hypot(dx, dy); if (d > 100 || (dx * s.nx + dy * s.ny) / d < 0.45) return; for (let t = 3; t < d - 4; t += 2) if (grid.at(mx + dx / d * t, my + dy / d * t) >= 0) return;
  const [X, Z] = P3(...s.a), w = Math.min(s.L - 1, 11), slim = w < 7, k = slim ? 2 + n % 3 : n % 5, asp = slim ? 0.66 : [1.78, 1.78, 1.03, 1.03, 0.91][k], top = s.h - 0.7, h = Math.min(w / asp, top - 8.5), v = h * asp, x = s.L / 2, y = Math.max(8.5, top - h - (n * 0.37 % 1) * Math.max(0, top - h - 9)); if (h < 3) return; K.at(X, 0, Z, frontRot(s.nx, s.ny)); coat(K, DARK); K.box(x - v / 2 - 0.2, x + v / 2 + 0.2, y - 0.2, y + h + 0.2, 0, 0.40, 'flrtd'); if (slim || n % 3) screen(x - v / 2, x + v / 2, y, y + h, 0.42, k); else quad(K, x - v / 2, x + v / 2, y, y + h, 0.42, `ad${k}`, 0.04);
}

/** The bridges of the model, triangle by triangle. link: the one between the halves of the department store, in their colours. */
export function bridges({ kit, P3 }, list, link) {
  for (const tris of list) {
    const c = [0, 1].map((k) => tris.reduce((s, t) => s + t[0][k] + t[1][k] + t[2][k], 0) / tris.length / 3), store = Math.hypot(c[0] - link[0], c[1] - link[1]) < 12;
    for (const t of tris) { const K = kit(t[0][0], t[0][1]), p = t.map(([x, y, z]) => { const [X, Z] = P3(x, y); return [X, z, Z]; }), a = p[1].map((v, i) => v - p[0][i]), b = p[2].map((v, i) => v - p[0][i]), n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], l = Math.hypot(...n); if (l < 1e-4) continue; const up = n[1] / l; K.at(0, 0, 0, 0); if (store) K.mat(M.paint, up < -0.5 ? [0.40, 0.39, 0.37] : [0.62, 0.61, 0.57], 0.4, 0, 0.3, 0); else if (up > 0.7) K.mat(M.concrete, [0.36, 0.355, 0.34], 0.4); else if (up < -0.5) K.mat(M.metal, [0.25, 0.30, 0.29], 0.4, 0, 0.7, 0); else K.mat(M.concrete, [0.46, 0.455, 0.43], 0.5); K.poly(p); }
  }
}
/** Bands of windows in the three storeys of the link; [x, y] its middle, the street runs across it. */
export function link({ kit, P3 }, [x, y], g) {
  const [X, Z] = P3(x, y), K = kit(x, y); for (const e of [1, -1]) { K.at(X, g, Z, e > 0 ? Math.PI / 2 : -Math.PI / 2); for (const [a, b] of [[3.9, 7.9], [11.4, 15.4], [26.8, 29.8]]) for (let u = -9; u < 9; u += 3) { K.mat(M.glass, [0.5, 0.5, 0.5], 0.3, 0.2 / 255, 0.7, 0.5); K.poly([[u + 0.08, a + 0.9, 6.16], [u + 2.92, a + 0.9, 6.16], [u + 2.92, b - 0.7, 6.16], [u + 0.08, b - 0.7, 6.16]], [[0, 0], [2.8, 0], [2.8, 2], [0, 2]]); } }
}

/** A dog of bronze that sits and waits, on a pedestal of granite as high as a man's chest. th: where it looks. */
export function dog({ kit, P3, out }, [x, y, th], g) {
  const [X, Z] = P3(x, y), K = kit(x, y), at = (dy) => K.at(X, g + dy, Z, th); at(0); K.mat(M.tile, [0.34, 0.33, 0.32], 0.4, 0, 1, 0.9); K.box(-1.05, 1.05, 0, 0.35, -0.85, 0.85, 'fblrt'); K.box(-0.62, 0.62, 0.35, 1.55, -0.46, 0.46, 'fblrt'); K.box(-0.72, 0.72, 1.55, 1.66, -0.54, 0.54); quadPlate(K);
  const B = [0.085, 0.062, 0.040], ball = (p, r, q = 1) => { const n = 5; for (let i = -n; i < n; i++) { const a = i / n * 1.5708, b = (i + 1) / n * 1.5708; K.rod([p[0], p[1] + Math.sin(a) * r * q, p[2]], [p[0], p[1] + Math.sin(b) * r * q, p[2]], Math.cos(a) * r, Math.max(0.001, Math.cos(b) * r), 14); } }; at(1.66); K.mat(M.metal, B, 0.4, 0, 0, 0);
  K.rod([-0.26, 0.20, 0], [0.12, 0.62, 0], 0.22, 0.175, 14, true); ball([-0.24, 0.20, 0], 0.235); ball([0.10, 0.60, 0], 0.19); K.rod([0.10, 0.62, 0], [0.20, 0.82, 0], 0.15, 0.125, 12); ball([0.22, 0.88, 0], 0.145); K.rod([0.28, 0.87, 0], [0.45, 0.83, 0], 0.085, 0.052, 10, true); ball([0.45, 0.835, 0], 0.052);
  for (const e of [1, -1]) { K.rod([0.17, 0.56, e * 0.10], [0.22, 0.05, e * 0.11], 0.066, 0.046, 9); ball([0.25, 0.04, e * 0.11], 0.062, 0.7); K.rod([-0.18, 0.16, e * 0.19], [0.06, 0.07, e * 0.21], 0.10, 0.06, 9, true); ball([-0.16, 0.18, e * 0.17], 0.15); } K.rod([0.17, 0.98, 0.085], [0.15, 1.12, 0.10], 0.050, 0.008, 6); K.rod([0.17, 0.96, -0.085], [0.12, 1.03, -0.15], 0.050, 0.012, 6); K.rod([-0.42, 0.10, 0], [-0.52, 0.30, 0.08], 0.065, 0.05, 8, true); K.rod([-0.52, 0.30, 0.08], [-0.40, 0.40, 0.12], 0.05, 0.03, 8, true);
  out.posts.push([x, y]); const c = Math.cos(th), s = Math.sin(th), q = (u, v) => [x + c * u - s * v, y + s * u + c * v]; out.slabs.push([x, y, ...q(1.05, 0.85), ...q(-1.05, 0.85), ...q(-1.05, -0.85), ...q(1.05, -0.85)]);
}
const quadPlate = (K) => { coat(K, [0.16, 0.12, 0.07], 0); K.box(0.62, 0.635, 0.75, 1.15, -0.28, 0.28, 'rtb'); };

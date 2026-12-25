// 東京駅 seen from 丸の内: its outline and every slope of its roofs from PLATEAU (data.marunouchi.station), dressed as the videos show
// it: red brick with bands and window frames of white stone, three storeys, slate roofs, two domes. How the windows are spaced,
// the dormers, doors and clocks are made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { rng } from '../../physics/noise.js';

const BRICK = [0.30, 0.118, 0.078], STONE = [0.60, 0.575, 0.52], SLATE = [0.105, 0.112, 0.125], COPPER = [0.16, 0.20, 0.185];
const white = (K, d = 1, s = 0.3) => K.mat(M.paint, STONE.map((v) => v * d), s);
const FLOORS = [[1.45, 4.7], [6.5, 9.9], [11.3, 14.2]];      // from sill to lintel, m

const plane = (q) => { let n = [0, 0, 0]; const m = q.length, c = [0, 1, 2].map((k) => q.reduce((s, p) => s + p[k], 0) / m); q.forEach((a, i) => { const b = q[(i + 1) % m], u = a.map((v, k) => v - c[k]), v = b.map((w, k) => w - c[k]); n = [n[0] + u[1] * v[2] - u[2] * v[1], n[1] + u[2] * v[0] - u[0] * v[2], n[2] + u[0] * v[1] - u[1] * v[0]]; }); const l = Math.hypot(...n) || 1; n = n.map((v) => v / l); return { n, c, z: (x, y) => c[2] - (n[0] * (x - c[0]) + n[1] * (y - c[1])) / (Math.abs(n[2]) < 0.05 ? 0.05 * Math.sign(n[2] || 1) : n[2]) }; };
const within = (p, x, y) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; };

export function station({ kit, P3, slabs }, { p: ring, roofs }) {
  const R = roofs.filter((q) => q.length > 2).map((q) => ({ q, ...plane(q) })), over = (x, y) => { let z = 0; for (const r of R) if (within(r.q, x, y)) z = Math.max(z, r.z(x, y)); return z; }, r0 = rng(77);
  // ------------------------------------------------------------------ the roofs, and what closes them where one steps down to the next
  const once = new Map(), key = (a) => a.map((v) => v.toFixed(1)).join(); for (const r of R) r.q.forEach((a, i) => { const k = [key(a), key(r.q[(i + 1) % r.q.length])].sort().join('|'); once.set(k, (once.get(k) || 0) + 1); });
  const tops = [];
  for (const { q, n, c } of R) {
    const K = kit(c[0], c[1]); K.at(0, 0, 0, 0); const flat = Math.abs(n[2]) > 0.97, l = (n[2] > 0 ? q : [...q].reverse()).map(([x, y, z]) => { const [X, Z] = P3(x, y); return [X, z, Z]; }); if (flat) K.mat(M.concrete, [0.36, 0.36, 0.35], 0.3); else K.mat(M.slate, c[2] > 32 ? SLATE.map((v) => v * 0.85) : SLATE, 0.4); K.poly(l);
    q.forEach((a, i) => { const b = q[(i + 1) % q.length], L = Math.hypot(b[0] - a[0], b[1] - a[1]); if (L < 0.1 || once.get([key(a), key(b)].sort().join('|')) > 1) return; const top = Math.min(a[2], b[2]); if (top < 12) return; const s = n[2] > 0 ? 1 : -1, [p, t] = s > 0 ? [a, b] : [b, a], nx = (t[1] - p[1]) / L, ny = -(t[0] - p[0]) / L, [X, Z] = P3(p[0], p[1]); K.at(X, 0, Z, frontRot(nx, ny)); const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2; if (top < 19.5) { if (L > 1 && within(ring, mx + nx * 0.4, my + ny * 0.4) && over(mx + nx * 0.4, my + ny * 0.4) < top - 2.5) wall(K, L, top, nx < 0.35 || ny < -0.8, false, 0.4); return; } const lo = top > 26 ? top - 7.5 : 17.5; K.mat(M.brick, BRICK, 0.2); K.poly([[0, lo, 0], [L, lo, 0], [L, t[2], 0], [0, p[2], 0]]);
      if (top > 26 && L > 2) { white(K); K.box(-0.1, L + 0.1, top - 0.5, top + 0.1, -0.2, 0.35, 'flrtd'); K.box(0, L, top - 3.9, top - 3.6, 0, 0.12, 'ftd'); for (const e of [0, L - 0.5]) K.box(e, e + 0.5, lo, top - 0.5, 0, 0.16, 'flr'); const w = Math.min(1.1, L * 0.28), x = L / 2; K.rod([x, top - 2.1, 0.01], [x, top - 2.1, 0.12], w, w, 20, true); if (nx < -0.75) { K.mat(M.paint, [0.72, 0.71, 0.66], 0.3); K.rod([x, top - 2.1, 0.12], [x, top - 2.1, 0.15], w * 0.84, undefined, 24, true); K.mat(M.metal, [0.03, 0.03, 0.03], 0.3); K.box(x - 0.03, x + 0.03, top - 2.1, top - 1.45, 0.15, 0.17, 'f'); K.box(x - 0.45, x, top - 2.13, top - 2.07, 0.15, 0.17, 'f'); } else { K.mat(M.metal, [0.035, 0.042, 0.048], 0.2, 0, 0, 1); K.rod([x, top - 2.1, 0.12], [x, top - 2.1, 0.14], w * 0.8, undefined, 20, true); } } });
    for (const a of q) if (a[2] > 37.5 && !tops.some((t) => Math.hypot(t[0] - a[0], t[1] - a[1]) < 6)) tops.push(a);
  }
  for (const [x, y, z] of tops) { const [X, Z] = P3(x, y), K = kit(x, y); K.at(X, z - 0.4, Z, 0); white(K); K.rod([0, 0, 0], [0, 0.9, 0], 1.3, 1.1, 8, true); K.mat(M.metal, COPPER, 0.4, 0, 0.7, 0); K.rod([0, 0.9, 0], [0, 2.4, 0], 0.9, 0.18, 8); K.rod([0, 2.4, 0], [0, 5.2, 0], 0.09, 0.03, 6, true); }
  // ------------------------------------------------------------------ the walls
  ring.forEach((a0, i) => {
    const c0 = ring[(i + 1) % ring.length], L0 = Math.hypot(c0[0] - a0[0], c0[1] - a0[1]); if (L0 < 0.05) return; const ux = (c0[0] - a0[0]) / L0, uy = (c0[1] - a0[1]) / L0, nx = uy, ny = -ux, at = (t) => over(a0[0] + ux * t - nx * 0.25, a0[1] + uy * t - ny * 0.25) || 18;
    // a side is as high as the roof behind it; where that steps, a new piece begins
    const cuts = [0]; let h0 = at(Math.min(0.3, L0 / 2)); for (let t = 0.6; t < L0 - 0.3; t += 0.3) { const h = at(t); if (Math.abs(h - h0) > 2.5) cuts.push(t); h0 = h; } cuts.push(L0);
    for (let k = 0; k + 1 < cuts.length; k++) {
      const t0 = cuts[k], L = cuts[k + 1] - t0, a = [a0[0] + ux * t0, a0[1] + uy * t0], c = [a[0] + ux * L, a[1] + uy * L], mx = (a[0] + c[0]) / 2, my = (a[1] + c[1]) / 2; if (L < 0.05) continue; const h = Math.max(4, Math.min(24, at(t0 + L * 0.12), at(t0 + L * 0.5), at(t0 + L * 0.88))), K = kit(mx, my), [X, Z] = P3(...a); K.at(X, 0, Z, frontRot(nx, ny));
      slabs.push([mx, my, ...a, ...c, c[0] - nx * 0.8, c[1] - ny * 0.8, a[0] - nx * 0.8, a[1] - ny * 0.8]);
      wall(K, L, h, nx < 0.35 || ny < -0.8, tops.some((t) => Math.hypot(t[0] - mx, t[1] - my) < 20) && nx < -0.8 && L > 7 && L < 15, r0());
      if (nx < -0.6 && L > 9 && h > 14) for (let t = 3.4; t < L - 2.4; t += 6.6) dormer(K, t, over(a[0] + ux * t - nx * 2.6, a[1] + uy * t - ny * 2.6), over(a[0] + ux * t - nx * 5, a[1] + uy * t - ny * 5));
    }
  });
}

function dormer(K, x, z, z2) { if (z < 15 || z2 < z + 0.4) return; const y0 = z - 0.4, y1 = z + 1.7, w = 0.85, d = -4.6; white(K); K.box(x - w, x + w, y0, y1, d, -2.5, 'flr'); K.mat(M.metal, [0.035, 0.042, 0.048], 0.2, 0, 0, 1); K.poly([[x - 0.5, y0 + 0.45, -2.38], [x + 0.5, y0 + 0.45, -2.38], [x + 0.5, y1 - 0.25, -2.38], [x - 0.5, y1 - 0.25, -2.38]]); K.mat(M.slate, SLATE, 0.4); const e = w + 0.2, t = y1 + 0.85; K.poly([[x - e, y1 - 0.05, -2.3], [x + e, y1 - 0.05, -2.3], [x, t, -2.7]]); K.poly([[x + e, y1 - 0.05, -2.3], [x + e, y1 - 0.05, d], [x, t, d], [x, t, -2.7]]); K.poly([[x - e, y1 - 0.05, d], [x - e, y1 - 0.05, -2.3], [x, t, -2.7], [x, t, d]]); }

/** One side: rich = seen from the square, with everything that stands out from it. */
function wall(K, L, h, rich, door, seed) {
  const brick = () => K.mat(M.brick, BRICK, seed), stone = (d = 1) => white(K, d, seed), k = Math.min(1.12, h / 17.8), n = h > 14 ? 3 : h > 9 ? 2 : 1; brick(); K.poly([[0, 0, 0], [L, 0, 0], [L, h, 0], [0, h, 0]]);
  stone(0.85); K.box(0, L, 0, 1.0, 0, 0.14, 'flrt'); stone(); if (n > 1) K.box(0, L, 5.35 * k, 5.85 * k, 0, 0.26, 'flrtd'); if (n > 2) K.box(0, L, 10.45 * k, 10.75 * k, 0, 0.16, 'flrtd'); K.box(-0.1, L + 0.1, h - 2.6 * k, h - 2.0 * k, 0, 0.55, 'flrtd'); K.box(-0.05, L + 0.05, h - 0.25, h + 0.15, -0.35, 0.12, 'fblrtd');
  if (rich) for (const y of [6.9, 8.2, 9.5, 11.7, 13.4]) if (y * k < h - 3) K.box(0, L, y * k, y * k + 0.15, 0, 0.035, 'ftd');
  if (L < 1.7) return; const m = Math.max(1, Math.round(L / 3.35)), w = L / m;
  for (let i = 0; i < m; i++) for (let f = 0; f < n; f++) {
    const x = w * (i + 0.5), e = Math.min(0.62, w * 0.25), y0 = FLOORS[f][0] * k, y1 = FLOORS[f][1] * k; if (y1 > h - 2.4 * k) continue; if (door && f === 0 && Math.abs(x - L / 2) < 3.2) continue;
    stone(); if (rich) { for (const s of [-1, 1]) K.box(Math.min(x + s * e, x + s * (e + 0.14)), Math.max(x + s * e, x + s * (e + 0.14)), y0 - 0.12, y1 + 0.26, 0, 0.18, 'flrtd'); K.box(x - e, x + e, y1, y1 + 0.26, 0, 0.18, 'ftd'); K.box(x - e - 0.24, x + e + 0.24, y0 - 0.26, y0, 0, 0.26, 'flrtd'); if (f < 2) K.box(x - e - 0.22, x + e + 0.22, y1 + 0.20, y1 + 0.36, 0, 0.28, 'flrtd'); } else K.poly([[x - e - 0.2, y0 - 0.2, 0.05], [x + e + 0.2, y0 - 0.2, 0.05], [x + e + 0.2, y1 + 0.25, 0.05], [x - e - 0.2, y1 + 0.25, 0.05]]);
    const z = rich ? 0.07 : 0.12; const yc = (i * 7 + f * 3) % 5 < 2 ? y0 + (y1 - y0) * 0.62 : y1; K.mat(M.plastic, [0.028, 0.034, 0.040], 0.2); K.poly([[x - e, y0, z], [x + e, y0, z], [x + e, yc, z], [x - e, yc, z]]); if (yc < y1) { K.mat(M.cloth, [0.22, 0.21, 0.18], seed); K.poly([[x - e, yc, z], [x + e, yc, z], [x + e, y1, z], [x - e, y1, z]]); } K.mat(M.paint, [0.55, 0.54, 0.50], 0.3); K.box(x - 0.035, x + 0.035, y0, y1, z, z + 0.06, 'flr'); const c = y0 + (y1 - y0) * 0.62; K.box(x - e, x + e, c - 0.04, c + 0.04, z, z + 0.06, 'ftd');
  }
  if (rich && n > 2) { stone(); for (let i = 0; i <= m; i += m > 5 ? 3 : m) { const x = Math.min(L - 0.28, Math.max(0.28, w * i)); K.box(x - 0.28, x + 0.28, 5.85 * k, h - 2.6 * k, 0, 0.17, 'flr'); K.box(x - 0.36, x + 0.36, h - 3.2 * k, h - 2.6 * k, 0, 0.27, 'flrd'); } }
  if (door) { const x = L / 2; stone(); K.box(x - 3.2, x + 3.2, 0, 5.2 * k, 0, 0.35, 'flrt'); K.mat(M.metal, [0.03, 0.034, 0.038], 0.2, 0, 0.7, 0); K.poly([[x - 2.5, 0.02, 0.36], [x + 2.5, 0.02, 0.36], [x + 2.5, 4.5 * k, 0.36], [x - 2.5, 4.5 * k, 0.36]]); K.mat(M.metal, [0.12, 0.10, 0.07], 0.3, 0, 0.7, 0); for (const u of [-2.5, -0.87, 0.80, 2.43]) K.box(x + u, x + u + 0.07, 0, 4.5 * k, 0.36, 0.44, 'flr'); K.box(x - 2.5, x + 2.5, 2.9, 3.0, 0.36, 0.44, 'ftd'); K.box(x - 3.4, x + 3.4, 3.35, 3.6, 0.35, 3.2, 'flrtd'); }
}

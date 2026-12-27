// What the houses of 渋谷 have beyond those of the other towns: signs dealt out in the order in which the houses stand along a street,
// so that neighbours never wear the same ones; screens, big round signs, neon tubes, a wall of waves. Which house has what is told
// by scripts/shibuya_survey.py (led, disc, neon, waves), the pictures on the screens and the words on the signs are made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { PLATES } from '../omori/atlas.js';

const FOOD = [0, 1, 3, 4, 6, 8, 10, 16], SHOP = [2, 5, 7, 9, 11, 17], TALL = [2, 9, 4, 0, 7, 3, 5, 1, 8, 6], EAT = new Set(['food', 'wood']), NEAR = new Set(['center', 'ikea', 'yoko', 'center_w', 'uda_s']);
const TUBE = { blue: [0.10, 0.30, 1.0], green: [0.12, 0.9, 0.35], red: [0.95, 0.16, 0.30] }, coat = (K, c, g = 0.7) => K.mat(M.metal, c, 0.4, 0, g, 0);

/** Before the houses are built: who stands next to whom, and what hangs before them. b.lively: its walls are seen from close by. */
export function names(houses, ways) {
  const rows = new Map(); for (const b of houses) {
    if (b.far) continue; b.neat = true; let d = 1e9, k = '', i = 0; for (const w in ways) ways[w].forEach((p, j) => { const e = Math.hypot(p[0] - b.x, p[1] - b.y); if (e < d) { d = e; k = w; i = j; } });
    const w = ways[k], p = w[Math.min(i, w.length - 2)], q = w[Math.min(i, w.length - 2) + 1], key = k + ((q[0] - p[0]) * (b.y - p[1]) - (q[1] - p[1]) * (b.x - p[0]) > 0); b.lively = NEAR.has(k) && d - b.R < 14; if (!rows.has(key)) rows.set(key, []); rows.get(key).push([i, b]);
  }
  let f = 0, s = 0, v = 0, t = 0; for (const list of rows.values()) for (const [, b] of list.sort((a, c) => a[0] - c[0])) { let x = f, y = s; f += 3; s += 2; b.bands = (k) => `b${EAT.has(k) ? FOOD[x++ % FOOD.length] : SHOP[y++ % SHOP.length]}`; b.tall = `v${TALL[v++ % TALL.length]}`; b.plates = t; t = (t + 7) % PLATES; }
}

/** A round bar of light along the wall. */
const tube = (K, c, a, b, r = 0.022) => { K.mat(M.lamp, c, 0.3, 0.05); K.rod(a, b, r, undefined, 6); };
/** screen(x0, x1, y0, y1, z, which): a screen in the frame the kit has just now. */
export function adorn({ K, P3, screen }, b) {
  const L0 = b.look, s = b.sides.filter((q) => q.front && q.other < 2 && q.L > 1.5).sort((p, q) => (q.main ? 100 : 0) + q.L - (p.main ? 100 : 0) - p.L)[0]; if (!s || !(L0.led || L0.disc || L0.neon || L0.waves)) return; const [X, Z] = P3(...s.a), L = s.L; K.at(X, 0, Z, frontRot(s.nx, s.ny));
  if (L0.led) { const [, a, c, y0, y1, k] = L0.led, x0 = Math.max(0.15, L * a), x1 = Math.min(L - 0.15, L * c), t = Math.min(y1, s.h - 0.4); if (x1 - x0 > 1 && t - y0 > 1) { coat(K, [0.035, 0.035, 0.038]); K.box(x0 - 0.12, x1 + 0.12, y0 - 0.12, t + 0.12, 0, 0.30, 'flrtd'); screen(x0, x1, y0, t, 0.31, Number(k.slice(2))); } }
  if (L0.disc) { const R = Math.min(1.9, L * 0.32, (s.h - b.gf) * 0.3), x = L * 0.5, y = b.gf + R + 0.9, [p, q] = L0.disc === 'orange' ? [[0.60, 0.21, 0.02], [0.05, 0.045, 0.045]] : [[0.05, 0.16, 0.44], [0.60, 0.26, 0.03]]; for (const [r, z, c] of [[1, 0.24, p], [0.80, 0.27, [0.66, 0.655, 0.63]], [0.58, 0.30, q], [0.30, 0.33, [0.66, 0.655, 0.63]]]) { K.mat(M.plastic, c, 0.4); K.rod([x, y, 0], [x, y, z], R * r, undefined, 36, true); } }
  if (L0.waves) { const y0 = b.gf + 0.4, y1 = s.h - 0.5, n = Math.floor((y1 - y0) / 1.3), m = Math.max(6, Math.round(L / 0.5)), w = (x, i) => y0 + (i + 0.5 * Math.sin(x * 1.15 + i * 0.5) * 0.9 + 0.5) * (y1 - y0) / (n + 1); for (let i = 0; i < n; i++) { K.mat(M.plastic, i % 2 ? [0.66, 0.65, 0.63] : [0.50, 0.15, 0.13], 0.4); for (let j = 0; j < m; j++) { const a = L * j / m, c = L * (j + 1) / m; K.poly([[a, w(a, i), 0.10], [c, w(c, i), 0.10], [c, w(c, i + 1), 0.10], [a, w(a, i + 1), 0.10]]); } } }
  if (L0.neon) { const c = TUBE[L0.neon], y = b.gf + 0.42; tube(K, c, [0.2, y, 0.24], [L - 0.2, y, 0.24]); tube(K, c, [0.2, y + 0.16, 0.24], [L - 0.2, y + 0.16, 0.24]); const t = Math.min(s.h - 0.6, y + 5); for (const x of [0.2, L - 0.2]) tube(K, c, [x, y, 0.24], [x, t, 0.24]); }
}

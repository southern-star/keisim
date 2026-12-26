// The office houses of 丸の内: outlines, heights and the steps of the roofs from PLATEAU (web/towns/marunouchi_v1.bin), looks from
// the survey of driving videos (scripts/marunouchi_survey.py). Most are an old, low front with a tower set back behind it: every
// wall, also those that rise from a roof, gets storeys of its own, below and above that line. What neither tells is made up.
import { M } from '../town/bricks.js';
import { frontRot } from '../town/layout.js';
import { clamp, rng } from '../../physics/noise.js';
import { ears } from '../ginza/blocks.js';
import { CAFE, CURTAIN, GALLERY, GRID, LOBBY, MODE, PIERS, PUNCHED, RIBBON } from '../ginza/kinds.js';
import { Grid, around } from '../omori/houses.js';

const CLAD = { tile: M.tile, conc: M.paint, metal: M.metal }, WIN = { piers: [PIERS, 3.4], punch: [PUNCHED, 2.7], ribbon: [RIBBON, 3.2], curtain: [CURTAIN, 1.6], grid: [GRID, 3.0] }, FH = 4.2;
const STONES = [[0.52, 0.49, 0.43], [0.58, 0.56, 0.52], [0.44, 0.42, 0.39], [0.50, 0.43, 0.34], [0.36, 0.27, 0.19], [0.62, 0.60, 0.56]], METAL = [[0.24, 0.25, 0.26], [0.38, 0.40, 0.42], [0.12, 0.13, 0.14], [0.45, 0.46, 0.46]], PANE = [[0.075, 0.085, 0.095], [0.10, 0.145, 0.16], [0.13, 0.19, 0.24], [0.06, 0.065, 0.07]];
const pick = (l, r) => l[Math.floor(r() * l.length)];

/** Looks for a house that no video shows. */
export function invent(b, r) {
  const stone = () => [pick(['piers', 'punch', 'ribbon', 'grid'], r), r() < 0.5 ? 'tile' : 'conc', pick(STONES, r), pick(PANE, r)], glass = () => [pick(['curtain', 'ribbon', 'curtain', 'grid'], r), 'metal', pick(METAL, r), pick(PANE, r)];
  if (b.h > 75) { const t = r() < 0.7 ? glass() : stone(); return { pod: r() < 0.6 ? stone() : t, top: t, cut: r() < 0.6 ? 30 : 0, base: pick(['colonnade', 'glass', 'stone'], r), gf: 6 }; }
  const t = stone(); return { pod: t, top: t, cut: 0, base: b.h < 9 ? 'glass' : pick(['stone', 'stone', 'glass'], r), gf: 5 };
}

export function readAll(blocks, O, S) {
  const list = blocks.map((b, id) => { for (const s of b.sides) { s.gap ??= 99; s.reach ??= 99; } const r = rng(id * 77 + 13); return Object.assign(b, { id, seed: r(), known: !!O.looks[id], look: O.looks[id] || invent(b, r) }); }), grid = new Grid(list.map((b) => ({ p: b.ring }))); around(list, grid, S, true, list);
  for (const t of O.towers) { const p = t.p, k = p.length, id = list.length, r = rng(id * 77 + 13), b = { id, seed: r(), h: t.h, far: true, roofs: [], ring: p, x: p.reduce((s, a) => s + a[0], 0) / k, y: p.reduce((s, a) => s + a[1], 0) / k }; b.sides = p.map((a, i) => { const c = p[(i + 1) % k], dx = c[0] - a[0], dy = c[1] - a[1], L = Math.hypot(dx, dy) || 1e-6; return { i, a, c, L, ux: dx / L, uy: dy / L, nx: dy / L, ny: -dx / L, h: t.h, other: 0, front: false, gap: 99, reach: 99 }; }); b.look = invent(b, r); list.push(b); }
  list.forEach(measure); return { houses: list, grid };
}
/** How high its ground floor and its storeys are. */
export function measure(b) { const l = b.look; b.gf = b.h < 7 ? b.h : Math.min(l.gf, b.h * 0.55); b.cut = l.cut > b.gf + 4 ? l.cut : 0; const span = (b.cut || b.h) - b.gf; b.fp = b.cut || span < 9 ? span / Math.max(1, Math.round(span / FH)) : FH; if (b.fp > 5.9) b.fp = FH; b.ft = FH; }

const skin = (K, b, [, wall, col], dim = 1) => K.mat(CLAD[wall], col.map((c) => c * dim), b.seed, 0, wall === 'metal' ? 0.7 : 1, wall === 'tile' ? 0.8 : 0);
const face = (K, x0, x1, y0, y1, z = 0) => { if (x1 - x0 > 0.02 && y1 - y0 > 0.02) K.poly([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]); };

/** Storeys on the wall between lo and hi; they are counted from the same line all round the house. */
function storeys({ K, F }, b, L, lo, hi) {
  const part = (l, y0, y1, from, fh) => {
    if (y1 - y0 < 0.15) return; const [win, , col, pane] = l; if (L < 1.4 || win === 'blank' || y1 - y0 < 1.5) { skin(K, b, l, 0.9); face(K, 0, L, y0, y1); return; }
    const [k, bay] = WIN[win], m = Math.max(1, Math.round(L / bay)); F.mat(k, k === CURTAIN ? pane : col, b.seed, fh / 6, Math.min(1, L / m / 6), 0.5); F.poly([[0, y0, 0], [L, y0, 0], [L, y1, 0], [0, y1, 0]], [[0, y0 - from], [L, y0 - from], [L, y1 - from], [0, y1 - from]]);
    // what stands out from the wall, as far as one passes close by it
    if (b.far || y0 > 40 || L < 5) return; const top = Math.min(y1, 45), w = L / m;
    if (win === 'piers' || win === 'grid') { skin(K, b, l); const e = win === 'piers' ? 0.42 : 0.30, d = win === 'piers' ? 0.38 : 0.22; for (let i = 0; i <= m; i++) { const a = Math.max(0, w * i - e), c = Math.min(L, w * i + e); K.box(a, c, y0, top, 0, d, 'flr'); } if (win === 'grid') for (let y = from + Math.ceil((y0 - from) / fh) * fh; y < top; y += fh) K.box(0, L, y - 0.34, y + 0.34, 0, 0.17, 'ftd'); }
    else if (win === 'ribbon') { skin(K, b, l); for (let y = from + Math.ceil((y0 - from) / fh) * fh; y < top; y += fh) K.box(0, L, y - 0.62, y - 0.50, 0, 0.12, 'ftd'); }
  };
  const { pod, top } = b.look, g = b.gf; if (b.cut) { part(pod, Math.max(lo, 0), Math.min(hi, b.cut), g, b.fp); part(top, Math.max(lo, b.cut), hi, b.cut, b.ft); } else part(pod, lo, hi, g, b.fp);
}

/** The upper edge of a wall: a band of its own stuff, and the parapet behind it. */
function crown(K, b, L, h) { if (L < 1) return; const l = b.cut && h > b.cut + 1 ? b.look.top : b.look.pod; skin(K, b, l, 0.95); K.box(-0.05, L + 0.05, h - 0.55, h + 0.75, -0.3, 0.14, 'fbtd'); }

/** What is hardly higher than a man between the houses: stairs down to the underground, the glass over them. */
function kiosk({ K, P3, base }, b) {
  for (const s of b.sides) { if (s.L < 0.05 || s.other > 2) continue; const [x, z] = P3(...s.a), y = base(s), h = Math.max(b.h, 2.3), L = s.L; K.at(x, 0, z, frontRot(s.nx, s.ny)); K.mat(M.paint, [0.42, 0.41, 0.385], b.seed); K.box(0, L, y - 0.1, y + 0.95, -0.12, 0, 'fbt'); K.mat(M.glass, [0.42, 0.47, 0.47], b.seed, 2 / 255, 0.6, 0.3); K.poly([[0, y + 0.95, -0.06], [L, y + 0.95, -0.06], [L, h - 0.2, -0.06], [0, h - 0.2, -0.06]], [[0, 0], [2.4, 0], [2.4, 1], [0, 1]]); K.mat(M.metal, [0.14, 0.145, 0.15], 0.4, 0, 0.7, 0); const m = Math.max(1, Math.round(L / 1.8)); for (let i = 0; i <= m; i++) { const u = (L - 0.06) * i / m; K.box(u, u + 0.06, y + 0.9, h - 0.15, -0.1, 0, 'fblr'); } K.box(-0.2, L + 0.2, h - 0.2, h, -0.5, 0.25, 'fbtd'); }
}

/** A roof on posts over the stops of buses and taxis. */
function canopy({ K, P3 }, b) {
  const h = b.h, T = ears(b.ring), at = (i, y) => { const [x, z] = P3(...b.ring[i]); return [x, y, z]; };
  K.at(0, 0, 0, 0).mat(M.metal, [0.46, 0.47, 0.47], b.seed, 0, 0.7, 0); for (const t of T) { K.poly(t.map((i) => at(i, h))); K.poly([...t].reverse().map((i) => at(i, h - 0.32))); }
  for (const s of b.sides) { if (s.L < 0.05) continue; const [x, z] = P3(...s.a); K.at(x, 0, z, frontRot(s.nx, s.ny)).mat(M.paint, [0.62, 0.61, 0.58], b.seed); face(K, 0, s.L, h - 0.42, h + 0.05); K.mat(M.metal, [0.30, 0.31, 0.32], 0.4, 0, 0.7, 0); const m = Math.floor(s.L / 7.5); for (let i = 0; i < m; i++) { const u = s.L * (i + 0.5) / m; K.rod([u, 0.05, -0.7], [u, h - 0.3, -0.7], 0.11, 0.09, 10); } }
}

/** The porch before the station's middle: brick, white stone, an arch on every side. */
function porch({ K, P3 }, b) {
  const h = b.h, col = b.look.pod[2], stone = () => K.mat(M.paint, [0.60, 0.575, 0.52], b.seed), brick = () => K.mat(M.tile, col, b.seed, 0, 1, 0.8);
  for (const s of b.sides) {
    if (s.L < 0.05) continue; const [x, z] = P3(...s.a), L = s.L, e = Math.min(1.3, L * 0.2), r = Math.min((L - 2 * e) / 2, 2.2), c = L / 2, sp = h - 2.0 - r * 0.55, arc = (t, k = 1) => [c - r * k * Math.cos(t), sp + r * 0.55 * k * Math.sin(t)]; K.at(x, 0, z, frontRot(s.nx, s.ny)); brick();
    face(K, 0, c - r, 0, h); face(K, c + r, L, 0, h); const n = 14; for (let i = 0; i < n; i++) { const p = arc(Math.PI * i / n), q = arc(Math.PI * (i + 1) / n); brick(); K.poly([[p[0], p[1], 0], [q[0], q[1], 0], [q[0], h, 0], [p[0], h, 0]]); stone(); const P = arc(Math.PI * i / n, 1.16), Q = arc(Math.PI * (i + 1) / n, 1.16); K.poly([[p[0], p[1], 0.08], [q[0], q[1], 0.08], [Q[0], Q[1], 0.08], [P[0], P[1], 0.08]]); K.poly([[q[0], q[1], 0.08], [p[0], p[1], 0.08], [p[0], p[1], -0.7], [q[0], q[1], -0.7]]); }
    stone(); K.box(0, c - r, 0, 0.7, 0, 0.1, 'flrt'); K.box(c + r, L, 0, 0.7, 0, 0.1, 'flrt'); for (const u of [c - r - 0.28, c + r]) K.box(u, u + 0.28, 0.7, sp, 0, 0.1, 'flrt'); for (const u of [0, L - 0.45]) K.box(u, u + 0.45, 0.7, h - 0.9, 0, 0.14, 'flrt'); K.box(-0.1, L + 0.1, h - 0.9, h - 0.55, 0, 0.3, 'flrtd'); K.box(-0.05, L + 0.05, h - 0.1, h + 0.25, -0.3, 0.12, 'fblrtd');
    for (const [u, w] of [[c - r, 1], [c + r, -1]]) K.poly(w > 0 ? [[u, 0, -0.7], [u, 0, 0.08], [u, sp, 0.08], [u, sp, -0.7]] : [[u, 0, 0.08], [u, 0, -0.7], [u, sp, -0.7], [u, sp, 0.08]]);
    K.mat(M.metal, [0.03, 0.034, 0.038], 0.2, 0, 0.7, 0); K.poly([[c - r, 0, -0.7], [c + r, 0, -0.7], [c + r, h - 1.4, -0.7], [c - r, h - 1.4, -0.7]]); K.mat(M.metal, [0.15, 0.12, 0.08], 0.3, 0, 0.7, 0); for (let i = 0; i <= 4; i++) { const u = c - r + (2 * r - 0.08) * i / 4; K.box(u, u + 0.08, 0, h - 1.5, -0.7, -0.62, 'flr'); } K.box(c - r, c + r, 2.5, 2.6, -0.7, -0.62, 'ftd');
  }
  K.at(0, 0, 0, 0).mat(M.slate, [0.105, 0.112, 0.125], 0.4); const cx = b.ring.reduce((s, p) => s + p[0], 0) / b.ring.length, cy = b.ring.reduce((s, p) => s + p[1], 0) / b.ring.length, [tx, tz] = P3(cx, cy); b.ring.forEach((p, i) => { const q = b.ring[(i + 1) % b.ring.length], [x0, z0] = P3(...p), [x1, z1] = P3(...q); K.poly([[x0, h + 0.1, z0], [x1, h + 0.1, z1], [tx, h + 1.5, tz]]); });
}

/** s.up: how much higher than the house's own zero the ground before a side lies, in a town with slopes. */
export function build(X, b) {
  const { K, F, P3 } = X, low = !b.far && b.h < 4.6 && b.area < 300 && !b.known, on = (a, nx, ny) => { const [x, z] = P3(...a), rot = frontRot(nx, ny); K.at(x, 0, z, rot); F.at(x, 0, z, rot); };
  if (b.look.base === 'canopy' || b.look.base === 'porch') { (b.look.base === 'porch' ? porch : canopy)(X, b); return; }
  if (low) kiosk(X, b); else for (const s of b.sides) {
    if (s.L < 0.05) continue; on(s.a, s.nx, s.ny); const open = s.other < 2 && s.gap > 2.5 && s.L > 2.4 && !b.far, lo = s.other > 2 ? Math.min(s.other - 0.2, s.h) : 0;
    if (open) { const g = Math.min(b.gf + (s.up || 0), s.h - 0.1); ground(X, s, b, g); storeys(X, b, s.L, g, s.h); } else if (lo > b.gf || b.far) storeys(X, b, s.L, Math.max(lo, b.far ? 0 : lo), s.h); else { skin(K, b, b.look.pod, 0.85); face(K, 0, s.L, lo, Math.min(b.gf, s.h)); storeys(X, b, s.L, Math.min(b.gf, s.h), s.h); }
    if (s.h > 4) crown(K, b, s.L, s.h);
  }
  const lid = (p, z) => { K.at(0, 0, 0, 0).mat(M.concrete, [0.33, 0.33, 0.32], b.seed); for (const t of ears(p)) K.poly(t.map((i) => { const [x, y] = P3(...p[i]); return [x, z, y]; })); }, least = Math.min(...b.sides.map((s) => s.h), b.h); lid(b.ring, low ? Math.max(b.h, 2.3) - 0.01 : Math.max(2.5, Math.min(least, ...b.roofs.map((q) => q.z)) - 0.06));
  const flats = []; for (const q of b.roofs) { q.p.forEach((a, i) => { if (q.z - q.low[i] < 0.25) return; const c = q.p[(i + 1) % q.p.length], L = Math.hypot(c[0] - a[0], c[1] - a[1]); if (L < 0.05) return; on(a, (c[1] - a[1]) / L, -(c[0] - a[0]) / L); if (q.z - q.low[i] > 2.6) storeys(X, b, L, q.low[i] - 0.1, q.z); else { skin(K, b, b.look.top, 0.8); face(K, 0, L, q.low[i] - 0.1, q.z); } if (q.z - q.low[i] > 6) crown(K, b, L, q.z); }); lid(q.p, q.z); const A = Math.abs(q.p.reduce((s, a, i) => { const c = q.p[(i + 1) % q.p.length]; return s + a[0] * c[1] - c[0] * a[1]; }, 0)) / 2; if (A > 260) flats.push([q.p, q.z, A]); }
  if (!b.far && !low) roof(X, b, flats.length ? flats : b.roofs.length ? [] : [[b.ring, least, 400]]);
}

/** Machines on the flat roofs: boxes with louvres, in rows with the house. */
function roof({ K, P3 }, b, flats) {
  const long = b.sides.reduce((p, s) => (s.L > p.L ? s : p)), rot = frontRot(long.nx, long.ny), r = rng(b.id * 53 + 9);
  for (const [p, z, A] of flats.sort((a, c) => c[1] - a[1]).slice(0, 3)) { const inside = (x, y) => { let c = false; for (let i = 0, j = p.length - 1; i < p.length; j = i++) if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c; return c; }, cx = p.reduce((s, a) => s + a[0], 0) / p.length, cy = p.reduce((s, a) => s + a[1], 0) / p.length, R = Math.sqrt(A);
    for (let i = 0; i < Math.min(5, A / 220); i++) for (let k = 0; k < 8; k++) { const x = cx + (r() - 0.5) * R, y = cy + (r() - 0.5) * R, w = 2 + 2.5 * r(), d = 1.4 + r(), h = 1.8 + 1.6 * r(), m = w + 1.5; if (![[m, 0], [-m, 0], [0, m], [0, -m]].every(([u, v]) => inside(x + u, y + v))) continue; const [X, Z] = P3(x, y); K.at(X, z, Z, rot).mat(M.metal, [0.42, 0.43, 0.43], r(), 0, 0.7, 0); K.box(-w, w, 0.2, h, -d, d, 'fblrt'); K.mat(M.metal, [0.20, 0.21, 0.21], 0.3, 0, 0.7, 0); for (let y1 = 0.5; y1 < h - 0.3; y1 += 0.4) K.box(-w + 0.2, w - 0.2, y1, y1 + 0.16, d, d + 0.06, 'ftd'); break; } }
}

// ---------------------------------------------------------------------- the ground floors
function ground(X, s, b, gf) {
  const { K, F } = X, L = s.L, y0 = X.base(s), up = s.up || 0, r = rng(b.id * 311 + s.i * 17 + 5), l = b.look.pod, kind = L < 7 && b.look.base !== 'glass' ? 'stone' : b.look.base, wall = (d = 1) => skin(K, b, l, d), metal = (c = [0.07, 0.07, 0.073]) => K.mat(M.metal, c, 0.4, 0, 0.7, 0), hh = Math.min(gf - (gf - up > 5 ? 0.9 : 0.5), 5.8 + up), H = hh - y0 - 0.06;
  const room = (k, a, c, back, bright) => { if (c - a < 0.3) return; F.mat(k, [1, 1, 1], r(), H / 6, Math.min(1, (c - a) / 25.5), bright); F.poly([[a, y0 + 0.06, -back], [c, y0 + 0.06, -back], [c, hh, -back], [a, hh, -back]], [[0, 0], [c - a, 0], [c - a, H], [0, H]]); }, bars = (a, c, back, step, rail = 2.5 + up) => { metal(); const m = Math.max(1, Math.round((c - a) / step)); for (let i = 0; i <= m; i++) { const x = a + (c - a - 0.07) * i / m; K.box(x, x + 0.07, y0, hh, -back, -back + 0.10, 'flr'); } K.box(a, c, y0, y0 + 0.14, -back, -back + 0.10, 'ft'); if (hh > rail + 0.6) K.box(a, c, rail, rail + 0.08, -back, -back + 0.09, 'ftd'); };
  const cheeks = (a, c, d) => { K.poly([[a, y0, 0], [a, y0, -d], [a, hh, -d], [a, hh, 0]]); K.poly([[c, y0, -d], [c, y0, 0], [c, hh, 0], [c, hh, -d]]); };
  if (gf - up < 3) { wall(0.9); face(K, 0, L, y0 - 0.1, gf); return; }
  if (kind === 'colonnade' || kind === 'arcade') {      // pillars before a deep porch, all glass at its back
    const D = kind === 'arcade' ? 3.0 : 2.4, w = kind === 'arcade' ? 1.1 : 0.95, m = Math.max(1, Math.round((L - w) / (kind === 'arcade' ? 5.2 : 6.8))); wall(); face(K, 0, L, hh, gf); K.box(0, L, gf - 0.32, gf + 0.10, 0, 0.20, 'flrtd'); cheeks(w / 2, L - w / 2, D); room(LOBBY, w / 2, L - w / 2, D, 0.5); bars(w / 2, L - w / 2, D, 1.7);
    wall(0.75); K.poly([[0, hh, -D], [L, hh, -D], [L, hh, 0], [0, hh, 0]]); K.mat(M.tile, [0.42, 0.41, 0.385], b.seed, 0, 1, 0.7); K.poly([[0, y0 + 0.02, 0.05], [L, y0 + 0.02, 0.05], [L, y0 + 0.02, -D], [0, y0 + 0.02, -D]]); K.mat(M.lamp, [1, 0.92, 0.80], 0.3, 0.05); for (let i = 0; i < m; i++) { const x = w / 2 + (L - w) * (i + 0.5) / m; K.poly([[x - 0.14, hh - 0.012, -D / 2 - 0.14], [x + 0.14, hh - 0.012, -D / 2 - 0.14], [x + 0.14, hh - 0.012, -D / 2 + 0.14], [x - 0.14, hh - 0.012, -D / 2 + 0.14]]); }
    wall(); for (let i = 0; i <= m; i++) { const x = (L - w) * i / m; K.box(x, x + w, y0 - 0.1, hh, -w, 0, 'fblr'); K.box(x - 0.05, x + w + 0.05, y0 - 0.1, y0 + 0.35, -w, 0.05, 'fblrt'); if (kind === 'arcade') for (const e of [0, 1]) { const u = e ? x - 0.7 : x + w + 0.7, v = e ? x : x + w; if (u < 0.2 || u > L - 0.2) continue; const t = [[v, hh - 0.75, -0.02], [u, hh, -0.02], [v, hh, -0.02]]; K.poly(e ? t.reverse() : t); } } return;
  }
  if (kind === 'glass') { room(LOBBY, 0, L, 0.10, 0.55); wall(); face(K, 0, L, hh, gf); face(K, 0, L, y0 - 0.1, y0 + 0.06); metal([0.16, 0.165, 0.17]); K.box(0, L, hh - 0.05, hh + 0.30, -0.1, 0.16, 'flrtd'); bars(0, L, 0.05, 1.9, 2.6 + up); if (L > 14 && s.reach > 3 && s.reach < 14) { const x = L * (0.35 + 0.3 * r()); metal([0.10, 0.10, 0.105]); K.box(x - 3.2, x + 3.2, up + 3.5, up + 3.72, 0, 2.2, 'flrtd'); K.mat(M.lamp, [1, 0.93, 0.82], 0.3, 0.05); for (const u of [-1.8, 0, 1.8]) K.poly([[x + u - 0.1, up + 3.49, 1.0], [x + u + 0.1, up + 3.49, 1.0], [x + u + 0.1, up + 3.49, 1.2], [x + u - 0.1, up + 3.49, 1.2]]); } return; }
  // stone: broad piers with show windows between them
  const m = Math.max(1, Math.round(L / 5.6)), w = L / m, e = Math.min(0.75, w * 0.2), y1 = Math.min(hh, 4.6 + up), sill = 0.45; wall(); face(K, 0, L, y1, gf); K.box(0, L, gf - 0.28, gf + 0.12, 0, 0.16, 'flrtd'); wall(0.8); K.box(0, L, y0 - 0.1, y0 + sill, -0.02, 0.05, 'flrt');
  for (let i = 0; i < m; i++) { const a = w * i, c = a + w, q = r(), k = s.reach > 12 ? LOBBY : q < 0.32 ? LOBBY : q < 0.55 ? MODE : q < 0.75 ? GALLERY : q < 0.92 ? CAFE : 0; wall(); face(K, a, a + e, y0 + sill, y1); face(K, c - e, c, y0 + sill, y1); if (!k) { wall(0.6); face(K, a + e, c - e, y0 + sill, y1, -0.05); continue; } const h = y1 - y0 - sill, p = a + e, o = c - e; F.mat(k, [1, 1, 1], r(), h / 6, Math.min(1, (o - p) / 25.5), 0.5); F.poly([[p, y0 + sill, -0.32], [o, y0 + sill, -0.32], [o, y1, -0.32], [p, y1, -0.32]], [[0, 0], [o - p, 0], [o - p, h], [0, h]]); wall(0.85); K.poly([[p, y0, 0], [p, y0, -0.32], [p, y1, -0.32], [p, y1, 0]]); K.poly([[o, y0, -0.32], [o, y0, 0], [o, y1, 0], [o, y1, -0.32]]); K.poly([[p, y1, -0.32], [o, y1, -0.32], [o, y1, 0], [p, y1, 0]]); K.poly([[p, y0 + sill, 0], [o, y0 + sill, 0], [o, y0 + sill, -0.32], [p, y0 + sill, -0.32]]); metal(); for (const x of [p, (p + o) / 2 - 0.03, o - 0.06]) K.box(x, x + 0.06, y0 + sill, y1, -0.32, -0.25, 'flr'); K.box(p, o, y1 - 0.9, y1 - 0.83, -0.32, -0.25, 'ftd'); }
}

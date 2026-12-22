// The builder's thread. It measures the town once (distance fields, what stands where), hands over what is always there
// (kerbs, the houses as seen from afar, the light between them) and then builds single squares on request, near to far.
import { buildLanes } from '../../../../src/nav.js';
import { Streets } from '../../physics/streets.js';
import { rng } from '../../physics/noise.js';
import { ATLAS } from './atlas.js';
import { CELL, Kit, Sink } from './bricks.js';
import { GUTTERS, Paint, STONES, covers, cut, kerbLines, lotLines, sweep } from './edges.js';
import { block, house } from './houses.js';
import { layout } from './layout.js';
import { Wires, frontage, signs, trees, utilities } from './props.js';

let S, L, org, data, lanes, paint, squares; const post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
const P3 = (x, y) => [x - org[0], org[1] - y], key = (x, y) => `${Math.floor((x - S.x0) / CELL)},${Math.floor((y - S.y0) / CELL)}`;

/** What a mesh needs besides its arrays: its box, so that nobody has to look at every corner again. */
function pack(g, move) { if (!g) return null; let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
function build(K, D, h, far = false) { const [x, z] = P3(h.x, h.y), b = { x, z, rot: h.rot, w: h.w, d: h.d, h: h.h, tight: h.tight }; (h.h > 9.5 || h.w * h.d > 230 ? block : house)(K, D, b, rng(h.id * 53 + 9), { far, atlas: ATLAS }); h.door = b.door; h.eave = b.eave; h.col = b.col; h.top = (b.eave || h.h) + 1; }

/** How much of the sky the houses leave open, on a 2 m plan grid (r), for the light in the lanes. */
function skyMap() {
  const cs = 2, [x0, y0, x1, y1] = S.box, W = Math.ceil((x1 - x0) / cs), H = Math.ceil((y1 - y0) / cs), h = new Float32Array(W * H), D = new Float32Array(W * H * 4), dir = Array.from({ length: 8 }, (_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]), far = [1.5, 3, 5, 7.5, 11, 16, 24];
  for (const b of L.houses) { const c = Math.cos(b.yaw), s = Math.sin(b.yaw), R = Math.hypot(b.l, b.t) / 2; for (let j = Math.max(0, Math.floor((b.y - R - y0) / cs)); j <= Math.min(H - 1, Math.floor((b.y + R - y0) / cs)); j++) for (let i = Math.max(0, Math.floor((b.x - R - x0) / cs)); i <= Math.min(W - 1, Math.floor((b.x + R - x0) / cs)); i++) { const dx = x0 + (i + 0.5) * cs - b.x, dy = y0 + (j + 0.5) * cs - b.y; if (Math.abs(dx * c + dy * s) < b.l / 2 && Math.abs(-dx * s + dy * c) < b.t / 2) h[j * W + i] = Math.max(h[j * W + i], b.top); } }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let open = 0; for (const [ca, sa] of dir) { let t = 0; for (const d of far) { const q = Math.floor(i + ca * d / cs + 0.5), w = Math.floor(j + sa * d / cs + 0.5); if (q < 0 || w < 0 || q >= W || w >= H) break; t = Math.max(t, (h[w * W + q] - 0.8) / d); } open += 1 / (1 + t * t); } const o = ((H - 1 - j) * W + i) * 4; D[o] = h[j * W + i] ? 0.55 : 0.12 + 0.88 * open / 8; D[o + 2] = 0.10; D[o + 3] = 1; }
  post({ type: 'sky', D, W, H, rect: [x0 - org[0], org[1] - (y0 + H * cs), 1 / (W * cs), 1 / (H * cs)] }, [D.buffer]);
}

/** Everything of the layout, sorted into squares. */
function sort() {
  squares = new Map(); const sq = (k) => { let q = squares.get(k); if (!q) squares.set(k, q = { houses: [], fronts: [], poles: [], spans: [], drops: [], stops: [], ones: [], trees: [], covers: [] }); return q; }, add = (what, x, y, o) => sq(key(x, y))[what].push(o);
  for (const h of L.houses) add('houses', h.x, h.y, h); for (const f of L.fronts) { const p = f.h ? [f.h.x, f.h.y] : f.pts[f.pts.length >> 1]; add('fronts', p[0], p[1], f); }
  for (const p of L.poles) add('poles', p.x, p.y, p); for (const s of L.spans) add('spans', s[0].x, s[0].y, s); for (const d of L.drops) add('drops', d[1].x, d[1].y, d); for (const s of data.stop_signs) add('stops', ...s.pole, s);
  for (const A of lanes) if (A.kind === 'road' && data.roads[A.road].oneway) add('ones', ...A.pts[0], A); for (const t of data.trees) add('trees', t.x, t.y, [t.x, t.y, t.trunk_h, t.r]); for (const c of S.covers) add('covers', c[0], c[1], c);
}

async function open({ url }) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); data = await r.json(); org = data.origin; post({ type: 'data', data }); S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); } lanes = buildLanes(data); L = layout(data, S); lap('layout'); sort(); paint = new Paint(data, S);
  // where a car would run into something: the footprints, and the walls along the lots with how far back they stand
  const W = []; for (const f of L.fronts) if (f.kind && f.kind !== 'none') for (const p of f.pts) W.push(p[0], p[1], f.back || 0); const walls = Float32Array.from(W), H = new Float32Array(L.houses.length * 10); L.houses.forEach((h, i) => H.set([h.x, h.y, ...h.box.flat()], i * 10)); post({ type: 'layout', walls, houses: H }, [walls.buffer, H.buffer]);
  const BIG = 2 * CELL, a = cut(kerbLines(S), S.x0, S.y0, BIG), b = cut(lotLines(S), S.x0, S.y0, BIG); for (const k of new Set([...a.keys(), ...b.keys()])) { const move = []; post({ type: 'edges', gutter: pack(a.has(k) && sweep(a.get(k), GUTTERS, org), move), stones: pack(b.has(k) && sweep(b.get(k), STONES, org), move) }, move); } lap('edges');
  const none = new Sink(); for (const [k, q] of squares) { if (!q.houses.length) continue; const K = new Kit(), move = []; for (const h of q.houses) build(K, none, h, true); const far = pack(K.take(), move); post({ type: 'far', key: k, far }, move); } lap('far'); skyMap(); lap('sky');
  post({ type: 'open', ms, count: { houses: L.houses.length, added: L.houses.filter((h) => !h.real).length, poles: L.poles.length, fronts: L.fronts.length, squares: squares.size } });
}

/** One square. fine: what only shows near by (frames, pipes, lattices); otherwise all the rest. */
function square(k, fine) {
  const q = squares.get(k), move = [], t = performance.now(), none = new Sink(), K = fine ? none : new Kit(), D = fine ? new Kit() : none, wires = new Wires(), cars = [], garden = [], green = {}, G = {}; if (!q) { post({ type: 'square', key: k, fine, empty: true }); return; }
  for (const s of ['tree', 'bush', 'shrub', 'hedge', 'weed']) { green[s] = []; G[s] = { add: (...a) => { green[s].push(...a); } }; }
  for (const h of q.houses) build(K, D, h); const [ci, cj] = k.split(',').map(Number), poles = []; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) poles.push(...(squares.get(`${ci + a},${cj + b}`) || { poles: [] }).poles);
  utilities({ K, D, wires, poles: q.poles, spans: q.spans, drops: q.drops, P3, roadY: (x, y) => S.heightAt(x, y) }); frontage({ K, D, G, fronts: q.fronts, poles, garden, P3, cars });
  if (fine) { const fine = pack(D.take(), move); post({ type: 'square', key: k, fine, ms: performance.now() - t }, move); return; }
  signs({ K, stops: q.stops, ones: q.ones, lanes, streets: S, P3 }); trees({ K, G, list: [...q.trees, ...garden], P3, ground: (x, y) => S.heightAt(x, y) });
  const tiles = []; for (let j = 0; j < CELL / 8; j++) for (let i = 0; i < CELL / 8; i++) { const n = (cj * CELL / 8 + j) * paint.W + ci * CELL / 8 + i, t = paint.tile(n); if (t) { tiles.push([n, t]); move.push(t.buffer); } }
  for (const s in green) { green[s] = Float32Array.from(green[s]); move.push(green[s].buffer); }
  const base = pack(K.take(), move), w = pack(wires.take(), move), iron = pack(covers(q.covers, S, org), move); post({ type: 'square', key: k, fine: false, base, wires: w, covers: iron, tiles, green, cars, ms: performance.now() - t }, move);
}

self.onmessage = async ({ data: m }) => { try { if (m.type === 'open') await open(m); else square(m.key, m.fine); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };


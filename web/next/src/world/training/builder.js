// The builder's thread for the training town: measures the streets, makes up the houses from the number of the town (plan.js), builds
// the city houses with the parts of 銀座, the dwelling houses with those of 西大井, what stands along the streets, and works out
// how the light of the evening falls into them.
import { Streets } from '../../physics/streets.js';
import { rng } from '../../physics/noise.js';
import { buildLanes } from '../../../../src/nav.js';
import { body } from '../ginza/blocks.js';
import { front } from '../ginza/front.js';
import { volume } from '../ginza/light.js';
import { plant } from '../marunouchi/trees.js';
import { ATLAS } from '../town/atlas.js';
import { Kit, Sink } from '../town/bricks.js';
import { GUTTERS, Paint, STONES, covers, cut, kerbLines, lotLines, sweep } from '../town/edges.js';
import { block, house } from '../town/houses.js';
import { Wires, frontage, signs, trees, utilities } from '../town/props.js';
import { skyMap } from '../town/sky.js';
import { look } from './looks.js';
import { plan } from './plan.js';
import { dress, furniture } from './street.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const count = {}, send = (what, g, o = {}) => { if (!g) return; const move = []; count[what] = (count[what] || 0) + g.i.length / 3; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };
const squares = () => { const m = new Map(), f = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) m.set(k, new Kit()); return m.get(k); }; f.all = m; return f; };

async function open({ url }) {
  const seed = Number(new URL(url).searchParams.get('seed')) || 1, res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(); org = data.origin; data.seed = seed; post({ type: 'data', data }); const S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const { blocks, homes } = plan(data, S, seed), own = homes.houses.filter((h) => !h.city), lanes = buildLanes(data), lights = [], out = { plants: [], posts: [], shrub: [], ginkgo: [], cars: [] }; lap('plan');
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', sweep(v, GUTTERS, org)); for (const [, v] of cut(lotLines(S), S.x0, S.y0, 2 * SIZE)) send('stones', sweep(v, STONES, org)); lap('edges');
  // what a car would run into: walls along the streets as slabs, dwelling houses, the walls of their lots
  { const slab = blocks.flatMap((b) => b.sides.filter((s) => s.front && s.L > 0.4).map((s) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; return [(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)]; })), H = Float32Array.from([...slab, ...own.filter((h) => !h.inner).map((h) => [h.x, h.y, ...h.box.flat()])].flat()), W = []; for (const f of homes.fronts) if (f.kind && f.kind !== 'none') for (const p of f.pts) W.push(p[0], p[1], f.back || 0); const walls = Float32Array.from(W); post({ type: 'layout', walls, houses: H, solid: slab.length }, [walls.buffer, H.buffer]); }
  // ------------------------------------------------------------------ the city houses (their yards: bare concrete)
  const kit = squares(), panel = squares();
  for (const b of blocks) { look(b); const K = kit(b.x, b.y), F = panel(b.x, b.y), base = 0.05, faces = b.sides.filter((s) => s.front && s.L > 0.9 && s.other < 2), on = new Set(faces); body(K, b, P3, base, (s) => on.has(s)); for (const s of faces) { const x = (s.a[0] + s.c[0]) / 2 + s.nx, y = (s.a[1] + s.c[1]) / 2 + s.ny, g = Math.max(0.05, S.heightAt(x, y)); front({ K, F, lights, P3 }, s, b, { base: g, near: true, main: b.main }); if (b.night) dress({ K, lights, P3, S }, s, b, g); } }
  post({ type: 'yards', polys: blocks.flatMap((b) => { const q = b.box, c = Math.cos(q.yaw), s = Math.sin(q.yaw), at = (u, v) => [q.x + c * u - s * v * q.side, q.y + s * u + c * v * q.side], p = [at(-q.l / 2 - 0.7, -q.w / 2), at(q.l / 2 + 0.7, -q.w / 2), at(q.l / 2 + 0.7, q.w / 2 + 2.6), at(-q.l / 2 - 0.7, q.w / 2 + 2.6)]; return p.some((o) => S.pubSd(...o) > -0.1) ? [] : [{ outer: q.side > 0 ? p : p.reverse(), holes: [] }]; }) }); lap('blocks');
  // ------------------------------------------------------------------ the dwelling houses, their walls, poles and lines; those of the second row in plain form
  const home = squares(), fine = squares(), pole = squares(), fit = squares(), none = new Sink(), garden = [], green = {}, G = {}; for (const s of ['tree', 'bush', 'shrub', 'hedge', 'weed']) { green[s] = []; G[s] = { add: (...a) => { green[s].push(...a); } }; }
  for (const h of own) { const [x, z] = P3(h.x, h.y), b = { x, z, rot: h.rot, w: h.w, d: h.d, h: h.h, tight: h.tight }, far = h.inner || S.pubSd(h.x, h.y) < -Math.max(h.l, h.t) / 2 - 7; (h.h > 9.5 || h.w * h.d > 230 ? block : house)(home(h.x, h.y), far ? none : fine(h.x, h.y), b, rng(h.id * 53 + 9 + seed * 7919), { far, atlas: ATLAS }); h.door = b.door; h.eave = b.eave; h.col = b.col; h.top = (b.eave || h.h) + 1; }
  { const by = (list, at, f, big = home, small = fine) => { const m = new Map(); for (const o of list) { const [x, y] = at(o), k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) m.set(k, [x, y, []]); m.get(k)[2].push(o); } for (const [x, y, l] of m.values()) f(big(x, y), small(x, y), l); }, wires = new Wires(), xy = (p) => [p.x, p.y], roadY = (x, y) => S.heightAt(x, y);
    by(homes.poles, xy, (K, D, poles) => utilities({ K, D, wires, poles, spans: [], drops: [], P3, roadY }), pole, fit); by(homes.spans, (s) => xy(s[0]), (K, D, spans) => utilities({ K, D, wires, poles: [], spans, drops: [], P3, roadY }), pole, fit); by(homes.drops, (d) => xy(d[1]), (K, D, drops) => utilities({ K, D, wires, poles: [], spans: [], drops, P3, roadY }), pole, fit);
    by(homes.fronts, (f) => (f.h ? xy(f.h) : f.pts[f.pts.length >> 1]), (K, D, fronts) => frontage({ K, D, G, fronts, poles: homes.poles, garden, P3, cars: out.cars })); by(data.stop_signs, (s) => s.pole, (K, D, stops) => signs({ K, stops, ones: [], lanes, streets: S, P3 }), pole, fit); by(lanes.filter((A) => A.kind === 'road' && data.roads[A.road].oneway), (A) => A.pts[0], (K, D, ones) => signs({ K, stops: [], ones, lanes, streets: S, P3 }), pole, fit);
    by(garden, (t) => t, (K, D, list) => trees({ K, G, list, P3, ground: roadY })); send('wires', wires.take()); }
  lap('homes');
  // ------------------------------------------------------------------ along the streets
  const some = squares(); furniture({ kit: some, P3, S, data, lights, poles: homes.poles, out, seed }); for (const t of out.plants) plant(some, P3, t, (x, y) => S.heightAt(x, y), out);
  { const sets = { ...green, shrub: [...green.shrub, ...out.shrub], ginkgo: out.ginkgo }; for (const k in sets) sets[k] = Float32Array.from(sets[k]); post({ type: 'green', green: sets }, Object.values(sets).map((a) => a.buffer)); }
  for (const [what, f, o] of [['kit', kit], ['front', panel], ['kit', some, { label: 7 }], ['home', home], ['home', pole, { label: 7 }], ['fine', fine], ['fine', fit, { label: 7 }]]) for (const K of f.all.values()) send(what, K.take(), o);      // label: poles, lamps and signs, for the label pictures of teach.js post({ type: 'posts', list: [...out.posts, ...homes.poles.map((p) => [p.x, p.y])] }); post({ type: 'cars', cars: out.cars }); lap('street');
  { const m = skyMap([...own, ...blocks.map((b) => ({ ...b.box, t: b.box.w, top: b.h }))], S.box, org); post({ type: 'sky', ...m }, [m.D.buffer]); }
  { const [x0, y0, x1, y1] = data.bbox, tall = [...blocks, ...own.map((h) => ({ x: h.x, y: h.y, h: h.top, ring: h.box, R: Math.hypot(h.l, h.t) / 2 }))], v = volume(lights, S, tall, [x0 + 4, y0 + 4, x1 - 4, y1 - 4]); v.rect = [v.rect[0] - org[0], org[1] - v.rect[1], 1 / v.rect[2], 1 / v.rect[3]]; post({ type: 'light', ...v }, [v.data.buffer]); } lap('light');
  send('covers', covers(S.covers, S, org)); const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { seed, houses: own.length, blocks: blocks.length, tiles: laid, lights: lights.length, trees: out.plants.length, cars: out.cars.length, ...count } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

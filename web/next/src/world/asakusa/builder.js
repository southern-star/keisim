// The builder's thread for 浅草: measures the streets, reads the houses of the 3D city model and what the survey of the video says
// of them, and builds the lot, square by square. The land is flat, so the houses of 六本木 stand here without a slope.
import { LOT, Streets } from '../../physics/streets.js';
import { Kit } from '../town/bricks.js';
import { GUTTERS, Paint, covers as lids, cut, kerbLines, sweep } from '../town/edges.js';
import { Wires, utilities } from '../town/props.js';
import { readBlocks } from '../ginza/blocks.js';
import { house, readAll } from '../roppongi/houses.js';
import { lively, names, nakamise } from './houses.js';
import { furniture } from './street.js';
import { bridge, cones, covers, denpoin, kaminarimon, piled, skytree, stones, temple } from './works.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const send = (what, g, o = {}) => { if (!g) return; const move = []; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };

async function open({ url }) {
  const blocks = readBlocks(url.replace('town_asakusa', 'asakusa').replace('.json', '.bin')), res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(), O = data.asakusa; org = data.origin; post({ type: 'data', data }); const S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const squares = () => { const m = new Map(), f = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) m.set(k, new Kit()); return m.get(k); }; f.all = m; return f; };
  const kit = squares(), panel = squares(), office = squares(), tower = squares(), list = await blocks, { houses, grid } = readAll(list, { ...O, z0: list.map(() => 0), towers: O.towers.map((t) => ({ ...t, z0: 0 })) }, S, { at: () => 0 }), out = { ginkgo: [], tree: [], pine: [], hedges: [], shrubs: [], slabs: [], posts: [], cherries: [], trees: [] };
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', sweep(v, GUTTERS, org)); lap('edges');
  names(houses, O.ways, O.covers); for (const b of houses) { const K = kit(b.x, b.y), F = (b.big ? office : panel)(b.x, b.y); if (b.look.stacked) { piled({ K, F, P3 }, b); continue; } if (b.look.row) { nakamise({ K, F, P3 }, b); continue; } house({ K, F, G: { shrub: { push: (...a) => out.shrubs.push(...a) } }, P3, grid, screen: () => {} }, b, S); lively({ K, P3 }, b); } lap('houses');
  const X = { kit, P3, S, out }; temple(X, O.shapes); kaminarimon(X, O.gate); denpoin(X, [-41.2, 98.75]); for (const l of O.wall) stones(X, l); for (const l of O.cones) cones(X, l); covers(X, O.covers, O.ways); bridge(X, O.ways.azuma, O.river); skytree({ kit: tower, P3 }, O.tower); lap('works');
  const { poles, spans } = furniture({ kit, P3, S, O, grid, out });
  { const wires = new Wires(), K = { at(x, y, z, rot) { this.k = kit(x + org[0], org[1] - z); this.k.at(x, y, z, rot); return this; }, mat(...a) { this.k.mat(...a); return this; }, rod(...a) { this.k.rod(...a); }, box(...a) { this.k.box(...a); }, poly(...a) { this.k.poly(...a); } }; utilities({ K, D: K, wires, poles, spans, drops: [], P3, roadY: (x, y) => S.heightAt(x, y), prints: false }); const g = wires.take(); if (g) send('wires', g); }
  { const green = { ginkgo: out.ginkgo, tree: out.tree, hedge: out.hedges, shrub: out.shrubs }; for (const k in green) green[k] = Float32Array.from(green[k]); post({ type: 'green', green }, Object.values(green).map((a) => a.buffer)); }
  // what a car would run into: the walls along the streets, rails, pillars, parked cars, as slabs
  { const walls = houses.flatMap((b) => (b.far ? [] : b.sides).filter((s) => s.front && s.L > 0.4 && s.other < 2).map((s) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; return [(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)]; })), H = Float32Array.from([...walls, ...out.slabs].flat()); post({ type: 'layout', walls: new Float32Array(0), houses: H }, [H.buffer]); }
  for (const [what, f] of [['kit', kit], ['kit', tower], ['front', panel], ['office', office]]) for (const K of f.all.values()) send(what, K.take()); post({ type: 'posts', list: out.posts }); lap('street');
  send('covers', lids(S.covers, S, org)); const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { houses: houses.length, tiles: laid, trees: out.posts.length, slabs: out.slabs.length } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

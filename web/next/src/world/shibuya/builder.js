// The builder's thread for 渋谷: measures the streets, reads the houses of the 3D city model and what the survey of the video says of
// them, and builds the lot, square by square, on the lie of the land. The heights of streets.js stay those of a flat town here;
// every kit adds the land to what is built with it, a house as a whole, everything else point by point.
import { Land } from '../../physics/land.js';
import { Streets } from '../../physics/streets.js';
import { Kit, M } from '../town/bricks.js';
import { GUTTERS, Paint, covers, cut, kerbLines, sweep } from '../town/edges.js';
import { readBlocks } from '../ginza/blocks.js';
import { house, readAll } from '../roppongi/houses.js';
import { lively } from '../asakusa/houses.js';
import { adorn, names } from './houses.js';
import { furniture } from './street.js';
import { board, bridges, dog, link, tower } from './works.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const send = (what, g, o = {}) => { if (!g) return; const move = []; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };

async function open({ url }) {
  const blocks = readBlocks(url.replace('town_shibuya', 'shibuya').replace('.json', '.bin')), res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(), O = data.shibuya; org = data.origin; post({ type: 'data', data }); const S = new Streets({ ...data, terrain: null }), land = new Land(data.terrain); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const T = (X, Z) => land.at(X + org[0], org[1] - Z), squares = (lift = null) => { const m = new Map(), f = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) { const K = new Kit(); K.lift = lift; m.set(k, K); } return m.get(k); }; f.all = m; return f; };
  const kit = squares(T), panel = squares(), office = squares(), solid = squares(), lit = squares(), { houses, grid } = readAll(await blocks, O, S, land), out = { ginkgo: [], zelkova: [], tree: [], pine: [], hedges: [], shrubs: [], high: [], slabs: [], posts: [], wide: [], cherries: [], trees: [] };
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', land.lift(sweep(v, GUTTERS, org), org)); lap('edges');
  // a screen: uv from corner to corner, its picture and its shape go along in the vertices
  const cross = data.junctions[data.nodes.X].pos, down = data.junctions[data.nodes.D].pos; names(houses, O.ways); let boards = 0;
  for (const b of houses) {
    const K = kit(b.x, b.y), F = (b.big ? office : panel)(b.x, b.y), Q = lit(b.x, b.y), up = b.lift; K.lift = F.lift = Q.lift = () => up; const screen = (x0, x1, y0, y1, z, i) => { Q.at(K.x, K.y, K.z, K.rot); Q.mat(M.print, [1, 1, 1], (b.id * 0.37) % 1, i / 255, Math.min(1, (x1 - x0) / (y1 - y0) / 4), 0); Q.poly([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], [[0, 0], [1, 0], [1, 1], [0, 1]]); }, X = { K, F, G: { shrub: { push: (x, y, ...a) => out.high.push(x, y + up, ...a) } }, P3, grid, screen };
    house(X, b, S); if (!b.far) { lively(X, b); adorn(X, b); if (b.look.tower) tower(X, b, b.look.tower === 'round' ? [down[0] + 60, down[1]] : cross); else if (!b.look.led && !b.look.disc && Math.hypot(b.x - cross[0], b.y - cross[1]) < 105) board(X, b, cross, boards++); } K.lift = T;
  } lap('houses');
  { const X = { kit: solid, P3, out }; bridges(X, O.bridges, [122.5, 32]); link(X, [122.5, 32.5], land.at(122.5, 32.5)); dog({ kit, P3, out }, O.dog, S.design(O.dog[0], O.dog[1])); } lap('works');
  furniture({ kit, P3, S, O, grid, out });
  { const up = (a) => { for (let i = 0; i < a.length; i += 8) a[i + 1] += T(a[i], a[i + 2]); return a; }, green = { zelkova: up(out.zelkova), tree: up(out.tree), hedge: up(out.hedges), shrub: [...up(out.shrubs), ...out.high] }; for (const k in green) green[k] = Float32Array.from(green[k]); post({ type: 'green', green }, Object.values(green).map((a) => a.buffer)); }
  // what a car would run into: the walls along the streets, rails, pillars, parked cars, as slabs
  { const walls = houses.flatMap((b) => (b.far ? [] : b.sides).filter((s) => s.front && s.L > 0.4 && s.other < 2).map((s) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; return [(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)]; })), H = Float32Array.from([...walls, ...out.slabs].flat()); post({ type: 'layout', walls: new Float32Array(0), houses: H }, [H.buffer]); }
  for (const [what, f] of [['kit', kit], ['kit', solid], ['front', panel], ['office', office], ['screen', lit]]) for (const K of f.all.values()) send(what, K.take()); post({ type: 'posts', list: [...out.posts, ...out.wide] }); lap('street');
  { const c = covers(S.covers, S, org); if (c) send('covers', land.lift(c, org)); } const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { houses: houses.length, tiles: laid, trees: out.posts.length, slabs: out.slabs.length } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

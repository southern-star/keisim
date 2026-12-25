// The builder's thread for 丸の内: measures the streets, reads the houses of the 3D city model and what the survey of the videos
// says of them, and builds the lot, square by square.
import { LOT, Streets } from '../../physics/streets.js';
import { Kit } from '../town/bricks.js';
import { GUTTERS, Paint, covers, cut, kerbLines, sweep } from '../town/edges.js';
import { readBlocks } from '../ginza/blocks.js';
import { castle } from './castle.js';
import { build, readAll } from './offices.js';
import { station } from './station.js';
import { furniture } from './street.js';
import { plant } from './trees.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const send = (what, g, o = {}) => { if (!g) return; const move = []; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };

async function open({ url }) {
  const blocks = readBlocks(url.replace('town_marunouchi', 'marunouchi').replace('.json', '.bin')), res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(), O = data.marunouchi; org = data.origin; post({ type: 'data', data }); const S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const squares = () => { const m = new Map(), f = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) m.set(k, new Kit()); return m.get(k); }; f.all = m; return f; }, kit = squares(), panel = squares(), stone = squares(), { houses, grid } = readAll(await blocks, O, S);
  const out = { ginkgo: [], pine: [], tree: [], hedges: [], shrubs: [], slabs: [], posts: [] }, ground = (x, y) => S.heightAt(x, y);
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', sweep(v, GUTTERS, org)); lap('edges');
  for (const b of houses) build({ K: kit(b.x, b.y), F: panel(b.x, b.y), P3, base: (s) => { const x = (s.a[0] + s.c[0]) / 2 + s.nx * 0.4, y = (s.a[1] + s.c[1]) / 2 + s.ny * 0.4; return S.pubSd(x, y) > 0 ? S.heightAt(x, y) : LOT; } }, b); lap('houses');
  station({ kit, P3, slabs: out.slabs }, O.station); castle({ kit, stone, P3 }, O); lap('station');
  for (const t of [...O.trees, ...O.rows.trees]) { if (!t[4] && (S.roadSd(t[0], t[1]) > -0.4 || grid.at(t[0], t[1]) >= 0)) continue; plant(kit, P3, t, ground, out); if (!t[4]) out.posts.push([t[0], t[1]]); }
  for (const [x, y, th, h] of O.rows.hedges) { const [X, Z] = P3(x, y), q = Math.abs(x * 17 + y * 5) % 1; out.hedges.push(X, ground(x, y) - 0.02, Z, h * (0.95 + 0.1 * q), th + (q < 0.5 ? Math.PI : 0), 0, 0, q); } furniture({ kit, P3, S, list: O.rows.things, grid, out });
  { const green = { ginkgo: out.ginkgo, pine: out.pine, tree: out.tree, hedge: out.hedges, shrub: out.shrubs }; for (const k in green) green[k] = Float32Array.from(green[k]); post({ type: 'green', green }, Object.values(green).map((a) => a.buffer)); }
  // what a car would run into: the walls along the streets, the station, shelters
  { const walls = houses.flatMap((b) => (b.far ? [] : b.sides).filter((s) => s.other < 2 && s.reach < 12 && s.L > 0.4).map((s) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; return [(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)]; })), H = Float32Array.from([...walls, ...out.slabs].flat()); post({ type: 'layout', walls: new Float32Array(0), houses: H }, [H.buffer]); }
  for (const K of kit.all.values()) send('kit', K.take()); for (const K of panel.all.values()) send('front', K.take()); for (const K of stone.all.values()) send('stone', K.take()); post({ type: 'posts', list: out.posts }); lap('street');
  send('covers', covers(S.covers, S, org)); const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { houses: houses.length, tiles: laid, trees: O.trees.length + O.rows.trees.length, slabs: out.slabs.length } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

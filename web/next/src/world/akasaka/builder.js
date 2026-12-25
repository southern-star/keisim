// The builder's thread for 赤坂: measures the streets, reads the houses of the 3D city model and what the survey of the video
// says of them, and builds the lot, square by square.
import { LOT, Streets } from '../../physics/streets.js';
import { rng } from '../../physics/noise.js';
import { Kit } from '../town/bricks.js';
import { GUTTERS, Paint, covers, cut, kerbLines, sweep } from '../town/edges.js';
import { trees as trunks } from '../town/props.js';
import { readBlocks } from '../ginza/blocks.js';
import { build } from '../omori/front.js';
import { cherry } from '../omori/green.js';
import { dress, readAll, top } from './houses.js';
import { furniture } from './street.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const send = (what, g, o = {}) => { if (!g) return; const move = []; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };

async function open({ url }) {
  const blocks = readBlocks(url.replace('town_akasaka', 'akasaka').replace('.json', '.bin')), res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(), O = data.akasaka; org = data.origin; post({ type: 'data', data }); const S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const squares = () => { const m = new Map(), f = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!m.has(k)) m.set(k, new Kit()); return m.get(k); }; f.all = m; return f; }, kit = squares(), panel = squares(), { houses, grid } = readAll(await blocks, O, S);
  const out = { trees: [], cherries: [], hedges: [], shrubs: [], slabs: [], posts: [] };
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', sweep(v, GUTTERS, org)); lap('edges');
  for (const b of houses) { const X = { K: kit(b.x, b.y), F: panel(b.x, b.y), G: { shrub: { push: (...a) => out.shrubs.push(...a) } }, P3, grid, base: (s) => { const x = (s.a[0] + s.c[0]) / 2 + s.nx * 0.4, y = (s.a[1] + s.c[1]) / 2 + s.ny * 0.4; return S.pubSd(x, y) > 0 ? S.heightAt(x, y) : LOT; } }; build(X, b, top); if (!b.far) dress(X, b); } lap('houses');
  furniture({ kit, P3, S, list: O.things, grid, out });
  { const r = rng(41); for (const [x, y] of O.trees) if (S.roadSd(x, y) < -0.5 && grid.at(x, y) < 0 && !out.trees.some((t) => Math.hypot(t[0] - x, t[1] - y) < 3)) out.trees.push([x, y, 2.9 + r(), 1.6 + 0.7 * r()]); }
  { const crowns = { tree: [], cherry: [] }, K = { at(...a) { this.k = kit(a[0] + org[0], org[1] - a[2]); this.k.at(...a); return this; }, mat(...a) { this.k.mat(...a); return this; }, rod(...a) { this.k.rod(...a); } }; trunks({ K, G: { tree: { add: (...a) => crowns.tree.push(...a) } }, list: out.trees, P3, ground: (x, y) => S.heightAt(x, y) }); for (const q of out.cherries) cherry(K, q, P3, S.heightAt(q[0], q[1]), crowns.cherry); const green = { ...Object.fromEntries(Object.entries(crowns).map(([k, a]) => [k, Float32Array.from(a)])), hedge: Float32Array.from(out.hedges), shrub: Float32Array.from(out.shrubs) }; post({ type: 'green', green }, Object.values(green).map((a) => a.buffer)); }
  // what a car would run into: the walls along the streets, hoardings, rails, parked cars, as slabs
  { const walls = houses.flatMap((b) => (b.far ? [] : b.sides).filter((s) => s.front && s.L > 0.4 && s.other < 2).map((s) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; return [(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)]; })), H = Float32Array.from([...walls, ...out.slabs].flat()); post({ type: 'layout', walls: new Float32Array(0), houses: H }, [H.buffer]); }
  for (const K of kit.all.values()) send('kit', K.take()); for (const K of panel.all.values()) send('front', K.take()); post({ type: 'posts', list: [...out.posts, ...[...out.trees, ...out.cherries].map((t) => [t[0], t[1]])] }); lap('street');
  send('covers', covers(S.covers, S, org)); const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { houses: houses.length, tiles: laid, trees: out.trees.length + out.cherries.length, slabs: out.slabs.length } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

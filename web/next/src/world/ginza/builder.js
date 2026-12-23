// The builder's thread for Ginza: measures the streets, reads the houses, decides what stands where, builds all of it and
// works out how the light of the shops, the signs and the lamps falls into the streets (light.js).
import { Streets } from '../../physics/streets.js';
import { Kit } from '../town/bricks.js';
import { GUTTERS, Paint, TS, covers, cut, kerbLines, sweep } from '../town/edges.js';
import { buildLanes } from '../../../../src/nav.js';
import { trees as trunks } from '../town/props.js';
import { body, readBlocks } from './blocks.js';
import { front } from './front.js';
import { volume } from './light.js';
import { furniture, hoardings } from './street.js';

const SIZE = 64, post = (m, move = []) => self.postMessage(m, move), t0 = performance.now(), ms = {}, lap = (k) => { ms[k] = Math.round(performance.now() - t0); };
let org; const P3 = (x, y) => [x - org[0], org[1] - y];
function pack(g, move) { let a = 1e9, b = 1e9, c = 1e9, d = -1e9, e = -1e9, f = -1e9; const p = g.p; for (let i = 0; i < p.length; i += 3) { a = Math.min(a, p[i]); d = Math.max(d, p[i]); b = Math.min(b, p[i + 1]); e = Math.max(e, p[i + 1]); c = Math.min(c, p[i + 2]); f = Math.max(f, p[i + 2]); } g.box = [a, b, c, d, e, f]; for (const k in g) if (g[k].buffer) move.push(g[k].buffer); return g; }
const send = (what, g, o = {}) => { if (!g) return; const move = []; post({ type: 'mesh', what, g: pack(g, move), ...o }, move); };

async function open({ url }) {
  const blocks = readBlocks(url.replace('town_ginza', 'ginza').replace('.json', '.bin')), res = await fetch(url); if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`); const data = await res.json(); org = data.origin; post({ type: 'data', data }); const S = new Streets(data); lap('fields');
  { const sd = S.sd.slice(), pub = S.pub.slice(), tex = S.halves(); post({ type: 'fields', sd, pub, tex }, [sd.buffer, pub.buffer, tex.buffer]); }
  const houses = await blocks, kits = new Map(), kit = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!kits.has(k)) kits.set(k, new Kit()); return kits.get(k); };
  // what a car would run into: the walls along the streets, as slabs
  { const near = houses.flatMap((b) => b.sides.filter((s) => s.front && s.L > 0.4)), H = new Float32Array(near.length * 10); near.forEach((s, i) => { const d = Math.min(0.8, s.L), q = (p) => [p[0] - s.nx * d, p[1] - s.ny * d]; H.set([(s.a[0] + s.c[0]) / 2, (s.a[1] + s.c[1]) / 2, ...s.a, ...s.c, ...q(s.c), ...q(s.a)], i * 10); }); post({ type: 'layout', walls: new Float32Array(0), houses: H }, [H.buffer]); }
  for (const [, v] of cut(kerbLines(S), S.x0, S.y0, 2 * SIZE)) send('gutter', sweep(v, GUTTERS, org)); lap('edges');
  // ------------------------------------------------------------------ the houses: what looks at a street, and the rest
  const lanes = buildLanes(data), lights = [], panels = new Map(), panel = (x, y) => { const k = `${Math.floor(x / SIZE)},${Math.floor(y / SIZE)}`; if (!panels.has(k)) panels.set(k, new Kit()); return panels.get(k); }, main = new Set(data.streets.chuo), segs = data.roads.map((R, i) => [...R.center[0], ...R.center.at(-1), R.half_width, main.has(i)]);
  const toRoad = (x, y) => { let m = 1e9, on = false; for (const [ax, ay, bx, by, w, c] of segs) { const dx = bx - ax, dy = by - ay, t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy))), d = Math.hypot(x - ax - dx * t, y - ay - dy * t) - w; if (d < m) { m = d; on = c; } } return [m, on]; };
  for (const b of houses) {
    const K = kit(b.x, b.y), F = panel(b.x, b.y), faces = new Set(); body(K, b, P3, 0.05, (s) => s.front && s.L > 0.9 && (faces.add(s), true));
    b.main = b.sides.some((s) => { if (!s.front || s.L < 4) return false; const [d, on] = toRoad((s.a[0] + s.c[0]) / 2 + s.nx, (s.a[1] + s.c[1]) / 2 + s.ny); return on && d < 9; });
    for (const s of faces) { const x = (s.a[0] + s.c[0]) / 2 + s.nx, y = (s.a[1] + s.c[1]) / 2 + s.ny, [d, on] = toRoad(x, y); front({ K, F, lights, P3 }, s, b, { base: Math.max(0.05, S.heightAt(x, y)), near: d < 14, main: on && d < 9 }); }
  }
  lap('houses'); const plots = hoardings({ kit, P3, S, data, houses, lights }), sites = [], out = furniture({ kit, P3, S, data, lanes, lights, sites });
  { const crowns = []; trunks({ K: { at(...a) { this.k = kit(a[0] + org[0], org[1] - a[2]); this.k.at(...a); return this; }, mat(...a) { this.k.mat(...a); return this; }, rod(...a) { this.k.rod(...a); } }, G: { tree: { add: (...a) => crowns.push(...a) } }, list: out.trees, P3, ground: (x, y) => S.heightAt(x, y) }); const tree = Float32Array.from(crowns); post({ type: 'green', green: { tree } }, [tree.buffer]); }
  for (const K of kits.values()) send('kit', K.take()); for (const K of panels.values()) send('front', K.take()); post({ type: 'posts', list: [...out.lamps, ...out.trees.map((t) => [t[0], t[1]]), ...sites.map((q) => [q[0], q[1]])] }); lap('street');
  { const x = data.roads.flatMap((R) => R.center.map((p) => p[0])), y = data.roads.flatMap((R) => R.center.map((p) => p[1])), box = [Math.min(...x) - 40, Math.min(...y) - 40, Math.max(...x) + 40, Math.max(...y) + 40], v = volume(lights, S, houses, box); v.rect = [v.rect[0] - org[0], org[1] - v.rect[1], 1 / v.rect[2], 1 / v.rect[3]]; post({ type: 'light', ...v }, [v.data.buffer]); } lap('light');
  send('covers', covers(S.covers, S, org)); const paint = new Paint(data, S); let tiles = [], move = [], laid = 0; const flush = () => { if (tiles.length) post({ type: 'tiles', tiles }, move); tiles = []; move = []; }; for (const k of paint.list.keys()) { const t = paint.tile(k); if (t) { laid++; tiles.push([k, t]); move.push(t.buffer); if (tiles.length >= 24) flush(); } } flush(); lap('paint');
  post({ type: 'open', ms, count: { houses: houses.length, tiles: laid, lights: lights.length, trees: out.trees.length, plots } });
}
self.onmessage = async ({ data: m }) => { try { await open(m); } catch (e) { post({ type: 'error', message: e.stack || String(e) }); } };

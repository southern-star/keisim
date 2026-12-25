// 西大井・二葉 (Shinagawa, Tokyo): KeiSim's town of real streets (OpenStreetMap), 12.5 km of them, all open to the car.
// The builder's thread (builder.js) measures it and builds it in squares of 48 m; here they are asked for as the car and
// the camera come near, shown, and given back. Beyond them stand the same houses in plain form.
import * as THREE from 'three';
import { F } from '../../engine/core.js';
import { TILE } from '../../engine/bake.js';
import { Streets } from '../../physics/streets.js';
import { Car } from '../car.js';
import { CELL } from './bricks.js';
import { buildGreen } from './green.js';
import { buildGround, coverMaterial } from './ground.js';
import { kitMaterial, mesh, townTextures, wireMaterial } from './kit.js';
import { printAtlas } from './print.js';
import { Signals } from './signals.js';

export const URL_TOWN = '../towns/town_osm_nishioi.json';
export const LOOP = [27, 35, 45, 88, 89, 120, 122, 121, 72];      // nine lanes that make a block; every drive begins on the first
// 瑞江・南篠崎 (Edogawa, Tokyo), ?place=mizue: a second town of the same kind, from the map alone (scripts/import_osm.py,
// docs/other_city.md); its drives begin on lane `first`, a street of houses in the middle of the box
export const MIZUE_TOWN = { url: '../towns/town_osm_mizue.json', first: 286, addr: ['瑞江', '二丁目', '8'] };
const NEAR = 165, KEEP = 235, FINE = 84, FINE_KEEP = 130;      // m from the car or the camera to a square's middle: build it, drop it

/** Start the builder; ready as soon as the town can be stood on. */
export async function openTown(buildLanes, { worker: w = new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url = URL_TOWN, addr } = {}) {
  const box = [], wait = {}; const need = (type) => new Promise((res, rej) => { wait[type] = res; wait.fail = rej; });
  const inbox = { list: box, fail: null }; w.onerror = (e) => { inbox.fail = new Error(e.message || '町を作るスレッドが起動しません'); if (wait.fail) wait.fail(inbox.fail); }; w.onmessage = ({ data: m }) => { if (m.type === 'error') { inbox.fail = new Error(m.message); console.error('[builder]', m.message); if (wait.fail) wait.fail(inbox.fail); } else if (wait[m.type]) { const f = wait[m.type]; delete wait[m.type]; f(m); } else box.push(m); };
  const first = need('data'), second = need('fields'); w.postMessage({ type: 'open', url: new URL(url, location.href).href }); const { data } = await first, fields = await second, lanes = passable(buildLanes(data)); return { T: { data, origin: data.origin, cfg: data.cfg }, lanes, streets: new Streets(data, fields), tex: fields.tex, worker: w, inbox, addr };
}
/** The navigator of web/src/nav.js picks its way at random; for a measured lap, the lanes of the loop only lead on along it. */
/** Without the double bends that fold back within a few metres (left at once followed by right, or the reverse, over 90
 *  degrees in all): KeiPilot misses them, in the original KeiSim too. There are two; every street stays within reach. */
export function passable(lanes) {
  const turn = (a, b) => Math.abs(Math.atan2(Math.sin(b.h0 - a.h1), Math.cos(b.h0 - a.h1)));
  for (const a of lanes) for (const o of [...a.next]) { const b = o.lane; if (b.len > 9 || o.turn === 'straight') continue; const bad = b.next.filter((q) => q.turn !== 'straight' && q.turn !== o.turn && turn(a, q.lane) > Math.PI / 2); if (!bad.length) continue; if (bad.length < b.next.length) b.next = b.next.filter((q) => !bad.includes(q)); else if (a.next.length > 1) a.next = a.next.filter((q) => q !== o); }
  return lanes;
}
export function guide(nav, loop) {
  const only = loop.map((L, i) => L.next.filter((o) => o.lane === loop[(i + 1) % loop.length])), all = loop.map((L) => L.next), links = loop.map((L) => L.links), none = new Map();      // links: the lanes beside it, from which other turns could be made
  const on = (f) => (...a) => { loop.forEach((L, i) => { L.next = only[i]; L.links = none; }); try { return f(...a); } finally { loop.forEach((L, i) => { L.next = all[i]; L.links = links[i]; }); } };
  return Object.assign(Object.create(nav), { reset: on(nav.reset), track: on(nav.track) });
}

/** Parked cars: a handful of models that stand in for the ones that are near. */
export class Parked {
  constructor(world, org, n = 16, reach = 85) { this.reach = reach; const names = ['white', 'silver', 'black', 'navy', 'white', 'beige', 'silver', 'green', 'blue', 'black']; this.org = org; this.list = new Map(); this.pool = Array.from({ length: n }, (_, i) => { const m = new Car(world, { type: i % 3 === 0 ? 'kei' : 'hatch', paint: names[(i * 7) % names.length], detail: 0.04, hero: false }); m.root.traverse((o) => { if (o.isMesh) o.frustumCulled = true; }); m.lights({ on: 0 }); m.root.visible = false; m.kei = i % 3 === 0; return m; }); }
  put(key, cars) { const [ox, oy] = this.org; this.list.set(key, cars.map((c) => ({ ...c, X: c.x - ox, Z: oy - c.y, tone: Math.floor(Math.abs(c.x * 7 + c.y * 13)) }))); }
  drop(key) { for (const c of this.list.get(key) || []) this.leave(c); this.list.delete(key); }
  leave(c) { if (c.m) { c.m.root.visible = false; c.m.on = null; c.m = null; } }
  update(cam, ego) {
    const near = []; for (const l of this.list.values()) for (const c of l) { c.d = Math.min(Math.hypot(c.X - cam.x, c.Z - cam.z), Math.hypot(c.X - ego.x, c.Z - ego.z)); if (!this.off && c.d < (c.m ? this.reach + 7 : this.reach)) near.push(c); else this.leave(c); } near.sort((a, b) => a.d - b.d); for (const c of near.slice(this.pool.length)) this.leave(c);
    for (const c of near.slice(0, this.pool.length)) { if (c.m) continue; const free = this.pool.filter((m) => !m.on), kind = free.filter((m) => m.kei === !!c.kei), m = (kind.length ? kind : c.kei ? [] : free)[c.tone % Math.max(1, kind.length || free.length)]; if (!m) continue; m.on = c; c.m = m; m.place(new THREE.Vector3(c.X, c.z, c.Z), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), c.yaw), c.tone, 0); m.root.visible = true; m.cut(); }
  }
}

export async function buildTown({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { worker, inbox } = open, data = open.T.data, org = data.origin; progress(0.05, '外壁と屋根の質感'); await pause(); const Z = townTextures(baker, TILE); progress(0.35, '道路と標示'); await pause();
  const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z }); open.tex = null; progress(0.5, '草木'); await pause(); const mat = kitMaterial(Z, printAtlas(8, open.addr)), wire = wireMaterial(), iron = coverMaterial(), green = buildGreen(world, baker), parked = new Parked(world, org), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y));
  // ---------------------------------------------------------------- squares: {x, z, far, base: [meshes], fine, asked, tiles}
  const all = new Map(), sq = (k) => { let q = all.get(k); if (!q) { const [i, j] = k.split(',').map(Number); all.set(k, q = { k, x: streets.x0 + (i + 0.5) * CELL - org[0], z: org[1] - streets.y0 - (j + 0.5) * CELL, far: null, base: null, fine: null, asked: 0, tiles: [] }); } return q; };
  const info = { base: 0, fine: 0, built: 0, dropped: 0, worst: 0 }, api = { parked, signals, U: G.U, trees: [], bushes: [], info, layout: null }; let open1 = false, busy = 0, at = null;
  const take = (m) => {
    if (m.type === 'edges') { if (m.gutter) mesh(world, m.gutter, G.gutter, { shadow: false }); if (m.stones) mesh(world, m.stones, G.stones, { shadow: false }); }
    else if (m.type === 'far') { const q = sq(m.key); q.far = m.far && mesh(world, m.far, mat, { minCascade: 2 }); q.any = true; }
    else if (m.type === 'sky') { const t = new THREE.DataTexture(m.D, m.W, m.H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(...m.rect); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'open') { open1 = true; Object.assign(info, { ms: m.ms }, m.count); }
    else if (m.type === 'square') {
      const q = sq(m.key); busy--; q.asked &= m.fine ? 1 : 2; if (m.empty) { q.void = true; q.base = q.base || []; q.fine = q.fine || []; return; } info.built++; info.worst = Math.max(info.worst, m.ms); if (m.fine) { q.fine = m.fine.p ? [mesh(world, m.fine, mat, { maxCascade: 1 })] : []; info.fine++; return; }
      q.base = []; if (m.base) q.base.push(mesh(world, m.base, mat)); if (m.wires) q.base.push(mesh(world, m.wires, wire, { shadow: false })); if (m.covers) q.base.push(mesh(world, m.covers, iron, { shadow: false })); for (const [k, t] of m.tiles) { G.tiles.put(k, t); q.tiles.push(k); } for (const s in m.green) green[s].put(m.key, q.x, q.z, CELL + 12, m.green[s]); parked.put(m.key, m.cars); info.base++; }
  };
  const drop = (q, fine) => { for (const m of fine ? q.fine : q.base) world.remove(m); if (fine) { q.fine = null; info.fine--; return; } q.base = null; info.base--; info.dropped++; for (const k of q.tiles) G.tiles.drop(k); q.tiles = []; for (const s of green.all) s.drop(q.k); parked.drop(q.k); };
  const dist = (q) => (at ? Math.min(Math.hypot(q.x - at[0], q.z - at[1]), Math.hypot(q.x - at[2], q.z - at[3])) : 1e9);
  /** Ask for what is missing, the nearest first, never more than a few at a time so that the order can still change. */
  const ask = () => { if (!open1) return; const want = []; for (const q of all.values()) { if (q.void) continue; const d = q.d = dist(q); if (!q.base && !(q.asked & 1) && d < NEAR) want.push([d, q, false]); if (!q.fine && !(q.asked & 2) && d < FINE) want.push([d + 30, q, true]); if (q.base && d > KEEP) drop(q, false); if (q.fine && d > FINE_KEEP) drop(q, true); } want.sort((a, b) => a[0] - b[0]); for (const [, q, fine] of want) { if (busy >= 4) break; busy++; q.asked |= fine ? 2 : 1; worker.postMessage({ type: 'square', key: q.k, fine }); } };
  /** Is everything there that a camera near the car could look at closely? */
  api.ready = (r = 110) => open1 && !!at && ![...all.values()].some((q) => { const d = dist(q); return !q.void && ((!q.base && d < r) || (!q.fine && d < Math.min(r, FINE - 24))); });
  api.focus = (x, z) => { at = [x, z, x, z]; ask(); };
  api.settle = async (r = NEAR) => { while (!api.ready(r)) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); ask(); await new Promise((f) => setTimeout(f, 2)); } };
  api.update = (cam, ego, force) => {
    F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); at = [cam.x, cam.z, ego.x, ego.z]; for (let i = 0; inbox.list.length && (i < 1 || force || !api.ready(60)); i++) take(inbox.list.shift()); ask(); for (const s of green.all) s.update(cam, ego, force); parked.update(cam, ego);
    for (const q of all.values()) { if (q.far) q.far.visible = !(q.base && q.base.length); if (q.fine) for (const m of q.fine) { const { center, radius } = m.geometry.boundingSphere; m.visible = Math.min(center.distanceTo(cam), center.distanceTo(ego)) - radius < 42; } }
  };
  progress(0.6, '町並み'); while (!open1) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); } return api;
}

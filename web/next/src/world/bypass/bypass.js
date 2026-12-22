// A bypass outside the town (made up: keisim/bypass.py): two lanes each way between rice fields and roadside shops, five
// signals with right-turn arrows, a ramp, an old road back through the fields, a farm road and a country road round the
// whole, bridges over a river. Its builder (builder.js) works everything out once; here it is put on the screen.
import * as THREE from 'three';
import { F, rollPrev, trackPrev } from '../../engine/core.js';
import { TILE } from '../../engine/bake.js';
import { Kit } from '../town/bricks.js';
import { buildGreen } from '../town/green.js';
import { buildGround, coverMaterial, flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures, wireMaterial } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { crops, landMaterials, mountains, plain } from './fields.js';
import { printAtlas } from './print.js';
import { FIRST, NEAR } from './plan.js';
import { plainCar, truck, truckLamps, truckWheel } from './things.js';

const TEST = new URLSearchParams(location.search).has('test');      // pictures and measurements wait until all is there
export const START = 5;                             // the lane every drive begins on: eastwards, the inner lane, from the first signal
export const openBypass = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_bypass_v1.json' });

/** A navigator that may also change into the lanes for turning right (to the original's they are not beside the others): the
 *  lanes know them while it works, and only then. make: () => navigator. */
export function turning(make, lanes) {
  const beside = lanes.map((L) => L.siblings), more = lanes.map((L) => [...L.siblings, ...[...L.links.values()].map((k) => k.lane).filter((o) => o.kind === 'pocket')]); let busy = false;
  const on = (f) => (...a) => { if (busy) return f(...a); busy = true; lanes.forEach((L, i) => { L.siblings = more[i]; }); try { return f(...a); } finally { lanes.forEach((L, i) => { L.siblings = beside[i]; }); busy = false; } };
  const nav = make(), o = Object.create(nav); for (const k of Object.keys(nav)) { const d = Object.getOwnPropertyDescriptor(nav, k); if (typeof d.value === 'function') o[k] = on(d.value); } return o;
}

const box = (g) => { const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; for (let i = 0; i < g.p.length; i++) { b[i % 3] = Math.min(b[i % 3], g.p[i]); b[3 + i % 3] = Math.max(b[3 + i % 3], g.p[i]); } g.box = b; return g; };
const geometry = (world, build, mat) => { const K = new Kit(); build(K); const m = mesh(world, box(K.take()), mat, { shadow: false }); world.scene.remove(m); return m.geometry; };
const COLORS = { white: [0.62, 0.62, 0.60], silver: [0.36, 0.37, 0.38], grey: [0.10, 0.10, 0.105], navy: [0.016, 0.036, 0.095], beige: [0.42, 0.36, 0.26], red: [0.30, 0.012, 0.012] }, NAMES = Object.keys(COLORS);
/** How a truck or a car of these looks in the traffic: its class. r: a row of traffic.drawList(). */
export const kindOf = (r) => (r[4] > 5.8 ? 'truck' : r[4] < 3.5 ? 'kei' : 'hatch');

/** A box truck for the traffic, with the interface of world/car.js. */
export class Truck {
  constructor(world, mat, col) {
    const add = (p, g) => { const m = new THREE.Mesh(g, mat); m.frustumCulled = false; p.add(m); return m; }, G = (f) => geometry(world, f, mat); this.C = { R: 0.375, xf: 3.3, ax: [2.32, -2.05], track: 0.80 }; this.root = new THREE.Group(); this.body = new THREE.Group(); this.root.add(this.body); add(this.body, G((K) => truck(K, col))); const w = G(truckWheel);
    this.wheels = [0, 1, 2, 3].map((i) => { const k = new THREE.Group(), s = new THREE.Group(); k.add(s); this.root.add(k); add(s, w); return { knuckle: k, spin: s, out: i % 2 ? 1 : -1 }; }); this.stop = add(this.body, G((K) => truckLamps(K, 'brake'))); this.head = add(this.body, G((K) => truckLamps(K, 'head')));
    world.scene.add(this.root); this.root.updateMatrixWorld(true); trackPrev(this.root); this.root.traverse((m) => { if (m.isMesh && m !== this.stop && m !== this.head) world.cast(m, null, 0, 2); }); this.kind = 'truck';
  }
  lights({ brake = 0 }) { this.stop.visible = brake > 0; this.head.visible = F.uSunE.value.y < 34 || F.uRain.value > 0.3; }
  place(pos, q, spin, steer = 0) { this.body.position.copy(pos); this.body.quaternion.copy(q); const C = this.C; this.wheels.forEach((k, i) => { k.knuckle.position.set(C.ax[i < 2 ? 0 : 1], C.R - 0.01, k.out * C.track).applyQuaternion(q).add(pos); k.knuckle.quaternion.copy(q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), i < 2 ? steer : 0)); k.spin.rotation.z = -spin; }); }
  roll() { rollPrev(this.root); }
  cut() { this.root.updateMatrixWorld(true); this.root.traverse((m) => { if (m.userData.prev) { m.userData.prev.copy(m.matrixWorld); m.userData.cur.copy(m.matrixWorld); } }); }
}

export async function buildBypass({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { worker, inbox } = open, data = open.T.data, org = data.origin; void worker; progress(0.05, '草と外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), wire = wireMaterial(), iron = coverMaterial();
  const until = async (type) => { for (;;) { if (inbox.fail) throw inbox.fail; const i = inbox.list.findIndex((m) => m.type === type); if (i >= 0) return inbox.list.splice(i, 1)[0]; await new Promise((r) => setTimeout(r, 4)); } };
  progress(0.3, '道路と標示'); const lay = await until('layout'), G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, wide: true, gates: lay.gates.map((g) => [g[0], g[1] + 0.02 * g[3], g[2]]) }); open.tex = null; G.U.uGate = undefined; delete G.U.uGate; const M = landMaterials({ U: G.U, textures, town: Z, org });
  plain(world, M.land); const still = (g, m) => { const q = new THREE.Mesh(g, m); q.matrixAutoUpdate = false; return world.add(q, { shadow: false }); }; still(flat(data.pads, 0.152, org), M.yard); still(flat(lay.lines.map((outer) => ({ outer, holes: [] })), 0.155, org), M.white); still(flat(data.markings_yellow.map((outer) => ({ outer, holes: [] })), 0.004, org), M.yellow);
  // the bridges' joints: steel on both sides of a gap, across the whole road
  { const bars = (a, b) => streets.joints.map(([x, y, th, w]) => { const c = Math.cos(th), s = Math.sin(th), P = (u, v) => [x + c * u - s * v, y + s * u + c * v]; return { outer: [P(a, -w), P(b, -w), P(b, w), P(a, w)], holes: [] }; }); still(flat([...bars(-0.11, -0.03), ...bars(0.03, 0.11)], 0.007, org), M.steel); still(flat(bars(-0.03, 0.03), 0.005, org), M.gap); }
  progress(0.5, '田んぼと草'); await pause(); const green = buildGreen(world, baker, { far: 950, trees: 900, weeds: [40, 4200], hedges: [520, 1500] }), field = crops(world, green.sprays.grass), scatters = { ...green, ...field }, list = [...green.all, field.rice, field.ears, field.sward]; progress(0.6, '山なみ'); await pause(); const hills = mountains(world), parked = new Parked(world, org, 16, 80), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 56);
  // the light: open sky everywhere
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  // cars far away: plain bodies, for the traffic and for the car parks
  const bodies = new Map(), body = (kind, name) => { const k = kind === 'truck' ? 'truck' : `${kind} ${name}`; if (!bodies.has(k)) bodies.set(k, geometry(world, (K) => plainCar(K, COLORS[name], kind), mat)); return bodies.get(k); }, far = Array.from({ length: 90 }, () => { const m = new THREE.Mesh(body('hatch', 'white'), mat); m.visible = false; m.matrixAutoUpdate = false; return world.add(m, { maxCascade: 3, minCascade: 2 }); }), Y = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(1, 1, 1), qq = new THREE.Quaternion(), vv = new THREE.Vector3();
  const lot = lay.cars.map((c, i) => { const m = new THREE.Mesh(body(c.kei ? 'kei' : 'hatch', NAMES[(i * 5 + (i >> 2)) % 5]), mat); m.matrixAutoUpdate = false; m.matrix.compose(new THREE.Vector3(c.x - org[0], c.z, org[1] - c.y), new THREE.Quaternion().setFromAxisAngle(Y, c.yaw), one); return world.add(m, { minCascade: 1 }); }); parked.put('all', lay.cars); const cars = parked.list.get('all');
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: lay.posts.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.35 })), info, hills, moving, mat, layout: { walls: lay.walls, houses: lay.houses } }; let done = false, whole = false;
  const take = (m) => { if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'verge') mesh(world, m.g, M.grass, { maxCascade: 2 }); else if (m.what === 'barley') mesh(world, m.g, M.barley, { maxCascade: 2 }); else if (m.what === 'water') mesh(world, m.g, M.land, { shadow: false }); else if (m.what === 'wires') mesh(world, m.g, wire, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else if (m.what === 'groves') mesh(world, m.g, M.grove, { minCascade: 2 }); else mesh(world, m.g, mat); }
    else if (m.type === 'crops') { M.tCrop.image.data.set(m.map); M.tCrop.needsUpdate = true; } else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'green') for (const k in m.green) { const a = m.green[k], S = scatters[k]; for (let i = 0; i < a.length; i += 8) S.add(...a.subarray(i, i + 8)); S.freeze(); }
    else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } else if (m.type === 'painted') { Object.assign(info, { ms: m.ms }, m.count); whole = true; } };
  progress(0.75, '店と街灯'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  // the road far from the start is still being painted: a drive that begins there waits for it
  let here = [0, 0]; api.focus = (x, z) => { here = [x + org[0], org[1] - z]; }; api.ready = () => { while (inbox.list.length) take(inbox.list.shift()); if (inbox.fail) throw inbox.fail; return whole || Math.hypot(here[0] - FIRST[0], here[1] - FIRST[1]) < NEAR - 160; }; api.settle = async () => { while (!api.ready() || !whole && TEST) { await new Promise((r) => setTimeout(r, 4)); } };
  api.update = (cam, ego, force) => { here = [ego.x + org[0], org[1] - ego.z]; F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of list) s.update(cam, ego, force); parked.update(cam, ego); cars.forEach((c, i) => { lot[i].visible = !c.m; }); const e = F.uSunE.value.y; mat.uniforms.uDusk.value = moving.uniforms.uDusk.value = Math.max(0.8 * F.uRain.value, Math.min(1, Math.max(0, (40 - e) / 14))); };
  /** The other cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { let n = 0; for (const r of rows) { if (shown.has(r[0]) || n >= far.length) continue; const m = far[n++]; m.geometry = body(kindOf(r), NAMES[(r[0] * 7) % 5]); m.matrix.compose(vv.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]), qq.setFromAxisAngle(Y, r[3]), one); m.visible = true; } for (; n < far.length; n++) far[n].visible = false; };
  return api;
}

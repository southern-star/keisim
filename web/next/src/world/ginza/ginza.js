// 銀座 (Chuo, Tokyo): the back streets on both sides of 中央通り, real streets (OpenStreetMap) between real outlines and
// houses (PLATEAU), with made-up shops and signs, at night. Its builder (builder.js) works everything out once; here it is
// put on the screen.
import * as THREE from 'three';
import { F, cityLight, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { gap } from '../../gaps.js';
import { Atmosphere, sunAt } from '../../engine/atmosphere.js';
import { Kit, M } from '../town/bricks.js';
import { plainCar } from '../bypass/things.js';
import { ATLAS } from './atlas.js';
import { TILE } from '../../engine/bake.js';
import { LOT } from '../../physics/streets.js';
import { buildGreen } from '../town/green.js';
import { buildGround, coverMaterial, flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { facadeMaterial } from './facade.js';
import { printAtlas } from './print.js';
import { crowd } from './crowd.js';
import { People } from './figures.js';

export const START = 6;                              // the lane every drive begins on: 並木通り, between its trees
export const openGinza = (buildLanes) => { cityLight(); return openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_ginza_v1.json' }); };

/** The lanes the car itself may take: not along 中央通り (it is only crossed) and not out of the quarter, where the streets end. */
export function own(build, all, data) {
  const main = new Set(data.streets.chuo), own2 = build(data), alive = new Set(own2.filter((L) => !main.has(L.road)));
  // what leads out of the quarter only is no way on, nor is a street that ends in one
  for (let n = -1; n !== alive.size;) { n = alive.size; for (const L of [...alive]) if (!L.next.some((o) => alive.has(o.lane))) alive.delete(L); }
  own2.forEach((L) => { if (L.next.some((o) => alive.has(o.lane))) L.next = L.next.filter((o) => alive.has(o.lane)); });
  const pairs = own2.graph && new Map(own2.graph.conns.map((c, i) => [c, all.graph.conns[i]])), twin = (c) => (pairs ? pairs.get(c) : c && (all[c.from.id].next.find((o) => o.lane.id === c.to.id) || {}).conn); own2.same = (d) => d && { ...d, lane: all[d.lane.id], conn: twin(d.conn) }; return own2;
}

// KeiPilot never learnt the night. Its cameras opened up so far that every lamp of a signal burnt out to the same white disc, red
// or green, and it mostly took that for green. With the lamps in their colours it still braked too late between lit windows under
// a black sky, and drove on over the line. So at night, from 80 m before a light it faces, its cameras see the street under the
// clouds of a dull noon. Only there: at a corner without lights it stood still for longer in that picture than in the night's.
export function dullNoon(signals) {
  const noon = new Atmosphere().compute(sunAt(12.2, 285, 35.6), 3.7, 0.86), U = ['uSH', 'uGround', 'uFogSky', 'tSky', 'uEnvOn'], day = [noon.sh, noon.mean.clone().multiplyScalar(0.10), noon.mean.clone().multiplyScalar(0.62), noon.tex, 0]; let near = false, night = null, E = 0;
  const faces = ({ x, y, yaw }) => signals.heads.some(({ s }) => { const dx = s.head[0] - x, dy = s.head[1] - y, c = Math.cos(yaw), q = Math.sin(yaw), d = dx * c + dy * q; return d > 0 && d < 80 && Math.abs(dy * c - dx * q) < 12 && Math.cos(yaw - s.yaw) < -0.5; });
  signals.look = (on) => { const P = signals.pilot; if (!P || !gap('night')) return;
    if (on && P.stage1.i === 0) { const dark = F.uSH.value[0].y < 0.01, now = dark && faces(P.V.car); if (now && !near) { E = P.E; P.E = 0.1; } else if (near && !now && dark) P.E = E; near = now; }      // all pictures of one answer alike, and the exposure to go with them
    if (on && near) { night = U.map((k) => F[k].value); U.forEach((k, i) => { F[k].value = day[i]; }); } else if (!on && night) { U.forEach((k, i) => { F[k].value = night[i]; }); night = null; } };
}

export async function buildGinza({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, org = data.origin; streets.lamplit = true; progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z), iron = coverMaterial();
  const until = async (type) => { for (;;) { if (inbox.fail) throw inbox.fail; const i = inbox.list.findIndex((m) => m.type === type); if (i >= 0) return inbox.list.splice(i, 1)[0]; await new Promise((r) => setTimeout(r, 4)); } };
  progress(0.3, '道路と標示'); const lay = await until('layout'), G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, wide: true, city: true }); open.tex = null;
  // between the houses: bare concrete
  { const R = data.surfaces.road, m = makeMaterial({ name: 'yard', paved: true, shadow: false, uniforms: { tTA: { value: Z.a } }, fragPars: 'uniform mediump sampler2DArray tTA;', frag: 'vec4 a = texture(tTA, vec3(vW.xz * .59, 4.)); s.albedo = a.rgb * a.rgb * (.6 + .5 * fbm(vW.xz * .5)) * mix(1., .5, uWet); s.rough = mix(.9, .3, uWet);' }), q = new THREE.Mesh(flat(R.flatMap((r) => r.holes.map((o) => ({ outer: o, holes: [] }))), LOT, org), m); world.add(q, { shadow: false }); }
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 420, trees: 200 }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 40);
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  dullNoon(signals);
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: { walls: lay.walls, houses: lay.houses } }; let done = false;
  const take = (m) => { if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : mat); }
    else if (m.type === 'light') { const t = new THREE.Data3DTexture(m.data, m.W, m.H, m.D); t.format = THREE.RGBAFormat; t.type = THREE.HalfFloatType; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true; F.tCity.value = t; F.uCityR.value.set(...m.rect); F.uCityK.value = 1; }
    else if (m.type === 'green') { const a = m.green.tree; for (let i = 0; i < a.length; i += 8) green.tree.add(...a.subarray(i, i + 8)); green.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  // ------------------------------------------------------------------ the other cars: taxis, and plain bodies for those far off
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const sign = (K, x, h) => { K.at(0, 0, 0, 0); K.mat(M.plastic, [0.03, 0.03, 0.03], 0.3); K.box(x - 0.07, x + 0.07, h - 0.02, h + 0.02, -0.17, 0.17); const u = ATLAS.taxi; for (const d of [1, -1]) { K.mat(M.print, [1, 1, 1], 0.3, 0.17); K.poly([[x + d * 0.06, h + 0.02, d * 0.16], [x + d * 0.06, h + 0.02, -d * 0.16], [x + d * 0.04, h + 0.145, -d * 0.14], [x + d * 0.04, h + 0.145, d * 0.14]], [[u[0], u[1]], [u[2], u[1]], [u[2], u[3]], [u[0], u[3]]]); } K.mat(M.print, [1, 1, 1], 0.3, 0.17); const w = [u[0] + 0.002, u[1] + 0.001]; K.poly([[x - 0.04, h + 0.145, 0.14], [x + 0.04, h + 0.145, 0.14], [x + 0.04, h + 0.145, -0.14], [x - 0.04, h + 0.145, -0.14]], [w, w, w, w]); };
  const COLORS = [[[0.66, 0.66, 0.64], 1], [[0.36, 0.37, 0.38], 0], [[0.36, 0.37, 0.38], 1], [[0.62, 0.62, 0.60], 0], [[0.42, 0.36, 0.26], 0]], shape = COLORS.map(([col, taxi]) => make((K) => { plainCar(K, col, 'hatch'); K.at(0, 0, 0, 0); for (const s of [1, -1]) { K.mat(M.lamp, [1, 0.04, 0.02], 0.3, 0.006); K.box(-1.965, -1.95, 0.60, 0.72, s * 0.62 - 0.16, s * 0.62 + 0.16, 'l'); K.mat(M.lamp, [1, 0.95, 0.86], 0.3, 0.11); K.poly([[1.955, 0.58, s * 0.62 + 0.10], [1.955, 0.58, s * 0.62 - 0.10], [1.955, 0.68, s * 0.62 - 0.10], [1.955, 0.68, s * 0.62 + 0.10]]); } if (taxi) sign(K, -0.55, 1.45); }));
  const far = Array.from({ length: 26 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; }), Y = new THREE.Vector3(0, 1, 0);
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); o.quaternion.setFromAxisAngle(Y, r[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  /** The people in the streets (busy: 1 = an evening in the week): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const near = (l, r) => l.map((b) => [b.x + org[0], org[1] - b.z, r]); return (api.folk = crowd(data, streets, { seed, busy, posts: near(api.bushes, 0.22) })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y)); await api.people.ready; };
  /** Every second car of the others is a taxi. */
  api.taxis = (cars) => { const g = make((K) => sign(K, -0.30, 1.485)); cars.forEach((c, i) => { if (i % 2 || c.kind !== 'hatch') return; const m = new THREE.Mesh(g, moving); m.frustumCulled = false; c.body.add(m); c.root.updateMatrixWorld(true); trackPrev(c.root); }); };
  return api;
}

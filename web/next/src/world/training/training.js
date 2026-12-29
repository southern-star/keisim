// トレーニングタウン「灯り町」: a town that does not exist, with the places at which KeiPilot did badly in the towns of KeiSim Next, one
// behind the other on one round (keisim/training_town.py): a street of bars with red signs at night, a crossing of five streets, an
// avenue of ginkgos, dwelling houses with 止まれ at the corner. ?seed= gives the number of the town: other houses, signs, shops, leaves
// and people on the same streets; and every time round the hour and the weather are others (moods).
// Its cameras see what the screen shows (gaps.js): here nothing is made easier for them.
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, cityLight, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { rng } from '../../physics/noise.js';
import { LOT } from '../../physics/streets.js';
import { plainCar } from '../bypass/things.js';
import { crowd } from '../ginza/crowd.js';
import { facadeMaterial } from '../ginza/facade.js';
import { People } from '../ginza/figures.js';
import { dullNoon } from '../ginza/ginza.js';
import { plainAutumn } from '../marunouchi/marunouchi.js';
import { leafMaterial } from '../plants.js';
import { Scatter } from '../scatter.js';
import { Kit, M } from '../town/bricks.js';
import { buildGreen, crownBall } from '../town/green.js';
import { buildGround, coverMaterial, flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures, wireMaterial } from '../town/kit.js';
import { printAtlas as homePrints } from '../town/print.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';

export const openTraining = (seed) => (buildLanes) => { cityLight(); return openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: `../towns/town_training_v1.json?seed=${seed}` }); };

/** The way round, as lanes that lead into each other: the bars, the crossing of five streets, the avenue, past the school to the houses, back. */
export function round(lanes, data) {
  const on = data.training.round, go = (list) => { const L = list.at(-1), i = list.length; if (i === on.length) return L.next.some((o) => o.lane === list[0]) ? list : null; for (const o of L.next) if (o.lane.road === on[i]) { const w = go([...list, o.lane]); if (w) return w; } return null; };
  for (const L of lanes) if (L.road === on[0]) { const w = go([L]); if (w) return w; } throw new Error('一周する車線がありません');
}

/** Hour and road of the n-th round: the first at night after the rain, then all others once in an order that belongs to the number of the town. */
export function mood(seed, n) {
  const rest = [['noon', 'dry'], ['dusk', 'dry'], ['morning', 'rain'], ['night', 'dry'], ['dusk', 'wet'], ['morning', 'dry'], ['night', 'rain'], ['noon', 'wet'], ['dawn', 'dry']], r = rng(seed * 7919 + 1); for (let i = rest.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [rest[i], rest[j]] = [rest[j], rest[i]]; } return [['night', 'wet'], ...rest][n % (rest.length + 1)];
}
/** The quarters of the town: {name, roads or circle}, for the screen and the measurement (tools/training.mjs). */
export const QUARTERS = { dining: '夜の飲食街', five: '五差路', avenue: '銀杏並木の大通り', homes: '住宅街' };
/** In which quarter a car on lane L at plan point (x, y) is. The crossing counts from 30 m before its middle. */
export function quarter(data, road, x, y) { const [a, b, R] = data.training.five; if (Math.hypot(x - a, y - b) < R + 14) return 'five'; for (const k in data.training.districts) if (data.training.districts[k].includes(road)) return k; return null; }

/** The leaves of the ginkgos: which of these a town has comes from its number. */
const LEAVES = [{ tint: [9.6, 3.2, 0.55], tint2: [8.0, 2.35, 0.50], full: 1 }, { tint: [9.6, 3.2, 0.55], tint2: [8.0, 2.35, 0.50], full: 0.86 }, { tint: [6.4, 3.0, 0.60], tint2: [9.2, 3.0, 0.55], full: 1 }, { tint: [2.2, 1.9, 0.60], tint2: [7.2, 2.8, 0.55], full: 1.04 }];
// The lamps of the traffic lights, kcd/m2. KeiPilot is to see here what people see. As bright as in the other towns (25) red, yellow and green
// all burnt out to white in its cameras, at night altogether, while people's picture kept the colours. So they are weaker, and at night
// weaker still; in the picture for people that makes no difference.
const LIT = { value: 4 };
const GLOWS = 34;      // klx: with less sun than this the lamps come on, as in bypass.js

export async function buildTraining({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, seed = data.seed, org = data.origin, r = rng(seed * 131 + 7); streets.lamplit = true; progress(0.05, '外壁の質感'); await pause();
  const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas(seed), { rooms: true }), own = kitMaterial(Z, homePrints(8, ['灯り町', ['一丁目', '二丁目', '三丁目', '五丁目'][seed % 4], String(3 + seed % 17)]), { rooms: true }), faces = facadeMaterial(Z, { day: true }), iron = coverMaterial(), wire = wireMaterial(), shine = [mat, own].map((m) => m.uniforms.uDusk);
  progress(0.3, '道路と標示'); const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, wide: true, city: true }); open.tex = null;
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker), parked = new Parked(world, org, 14), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 48, 0.30, (col) => makeMaterial({ name: 'light', shadow: false, uniforms: { uLit: LIT, uHue: { value: new THREE.Vector3(...col) } }, fragPars: 'uniform float uLit; uniform vec3 uHue;', frag: 's.albedo = uHue * .05; s.emissive = uHue * uLit; s.rough = .3;' }));
  // for the comparison only (?same=none): what the real towns do for the eyes of KeiPilot
  dullNoon(signals); const uDull = plainAutumn(signals, org);
  { const L = LEAVES[Math.floor(r() * LEAVES.length)], leaf = (name) => leafMaterial(name, green.sprays.leaves, { ...L, trans: 'mix(vec3(1.05, .72, .5), vec3(.4), uDull)', uniforms: { uDull }, pars: 'uniform float uDull;', tone: ' alb = mix(alb, vec3(dot(alb, vec3(.35, .55, .1))) * vec3(.85, 1., .75), uDull);' }), tall = (n, s) => crownBall(11, Math.round(n * L.full ** 3), s, 13).scale(L.full, 1.62 * L.full, L.full);
    green.ginkgo = new Scatter(world, [{ to: 40, max: 40, geometry: tall(620, 0.30), material: leaf('ginkgo'), shadowGeometry: tall(260, 0.44) }, { to: 130, max: 130, geometry: tall(240, 0.48), material: leaf('ginkgo1') }, { to: 700, max: 200, geometry: tall(80, 0.82), material: leaf('ginkgo2'), cast: false }]); green.all.push(green.ginkgo); }
  const concrete = (name) => makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a } }, fragPars: 'uniform mediump sampler2DArray tTA;', frag: 'vec4 a = texture(tTA, vec3(vW.xz * .59, 4.)); s.albedo = a.rgb * a.rgb * (.6 + .5 * fbm(vW.xz * .5)) * mix(1., .5, uWet); s.rough = mix(.9, .3, uWet);' }), slab = (polys, y, name) => { const q = new THREE.Mesh(flat(polys, y, org), concrete(name)); q.frustumCulled = false; world.add(q, { shadow: false }); };
  // under it all: between the kerb and the stones of a lot there are cracks here and there, and the sky shone through them as bright as paint
  { const [x0, y0, x1, y1] = data.bbox; slab([{ outer: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], holes: [] }], -0.06, 'under'); }
  const info = {}, near = [], api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null, seed }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { const o = { shadow: false }, w = m.what; if (w === 'gutter') mesh(world, m.g, G.gutter, o); else if (w === 'stones') mesh(world, m.g, G.stones, o); else if (w === 'covers') mesh(world, m.g, iron, o); else if (w === 'wires') mesh(world, m.g, wire, o); else { const q = mesh(world, m.g, w === 'front' ? faces : w === 'home' || w === 'fine' ? own : mat, w === 'fine' ? { maxCascade: 1 } : {}); if (w === 'fine') near.push(q); q.userData.label = m.label; } }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'cars') parked.put('all', m.cars); else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'yards') slab(m.polys, LOT + 0.01, 'yard');
    else if (m.type === 'sky') { const t = new THREE.DataTexture(m.D, m.W, m.H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(...m.rect); }
    else if (m.type === 'light') { const t = new THREE.Data3DTexture(m.data, m.W, m.H, m.D); t.format = THREE.RGBAFormat; t.type = THREE.HalfFloatType; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true; F.tCity.value = t; F.uCityR.value.set(...m.rect); }
    else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); }
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((q) => setTimeout(q, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => {
    F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); parked.update(cam, ego); for (const m of near) { const { center, radius } = m.geometry.boundingSphere; m.visible = Math.min(center.distanceTo(cam), center.distanceTo(ego)) - radius < 42; }
    const k = Math.max(0.8 * F.uRain.value, Math.min(1, Math.max(0, (GLOWS - F.uSunE.value.y) / 14))); for (const u of shine) u.value = k; F.uCityK.value = k; LIT.value = Math.min(4, 0.06 + 8 * F.uSH.value[0].y); F.uEnvReach.value = F.uSunE.value.y < 0.01 ? 12 : 0; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies with their lamps on
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; }; shine.push(moving.uniforms.uDusk);
  const shape = [[0.66, 0.66, 0.64], [0.36, 0.37, 0.38], [0.02, 0.02, 0.022], [0.42, 0.36, 0.26], [0.03, 0.05, 0.11]].map((col) => make((K) => { plainCar(K, col, 'hatch'); K.at(0, 0, 0, 0); for (const s of [1, -1]) { K.mat(M.lamp, [1, 0.04, 0.02], 0.3, 0.006, 0, 1); K.box(-1.965, -1.95, 0.60, 0.72, s * 0.62 - 0.16, s * 0.62 + 0.16, 'l'); K.mat(M.lamp, [1, 0.95, 0.86], 0.3, 0.11, 0, 1); K.poly([[1.955, 0.58, s * 0.62 + 0.10], [1.955, 0.58, s * 0.62 - 0.10], [1.955, 0.68, s * 0.62 - 0.10], [1.955, 0.68, s * 0.62 + 0.10]]); } }));
  const plain = () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; m.userData.label = 11; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; }, far = Array.from({ length: 22 }, plain), Y = new THREE.Vector3(0, 1, 0);
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((q) => !shown.has(q[0])), ids = new Set(L.map((q) => q[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } while (far.length < L.length) far.push(plain()); /* more of them only in the traffic of KeiSim's simulator (teach.js) */ for (const q of L) { let o = far.find((e) => e.id0 === q[0]); const fresh = !o; if (fresh) { o = far.find((e) => e.id0 === -1); o.id0 = q[0]; o.visible = true; o.children[0].geometry = shape[(q[0] * 7) % shape.length]; } o.position.set(q[1] - org[0], streets.heightAt(q[1], q[2]), org[1] - q[2]); o.quaternion.setFromAxisAngle(Y, q[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  /** The people in the streets (busy: 1 = an ordinary evening): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => () => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, 0.22]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses, seed), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 0.1 } }); await api.people.ready; };
  return api;
}

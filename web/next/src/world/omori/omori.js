// 大森駅前 (Omori, Tokyo): the narrow street beside the station and the block it runs round, rebuilt from a driving video. The
// map gives the streets and the outlines of the houses, the video what they look like (scripts/omori_survey.py); names are
// made up. Its builder (builder.js) works everything out once; here it is put on the screen, in the sun of an early afternoon
// in December.
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { LOT } from '../../physics/streets.js';
import { crowd } from '../ginza/crowd.js';
import { facadeMaterial } from '../ginza/facade.js';
import { People } from '../ginza/figures.js';
import { leafMaterial } from '../plants.js';
import { Scatter } from '../scatter.js';
import { Kit } from '../town/bricks.js';
import { buildGreen, crownBall } from '../town/green.js';
import { buildGround, coverMaterial, flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures, wireMaterial } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { car } from './cars.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';

export const openOmori = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_omori_v1.json' });

/** The way of the video and on round the block, always to the left: down the street beside the station, along the bus terminal,
 *  back on 桜新道. As lanes, the first where the video begins. */
export function round(lanes, data) { const R = data.streets, on = [R.street[2], R.street[3], R.bay[0], ...R.sakura.slice(1), R.link[0], R.street[1]]; return on.map((r, i) => { const L = lanes.filter((l) => l.road === r), next = on[(i + 1) % on.length]; return L.find((l) => l.next.some((o) => o.lane.road === next)) || L[0]; }); }

export async function buildOmori({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, org = data.origin; progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z, { day: true }), iron = coverMaterial(), wire = wireMaterial();
  const until = async (type) => { for (;;) { if (inbox.fail) throw inbox.fail; const i = inbox.list.findIndex((m) => m.type === type); if (i >= 0) return inbox.list.splice(i, 1)[0]; await new Promise((r) => setTimeout(r, 4)); } };
  progress(0.3, '道路と標示'); const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, seams: '.88', cool: true }); open.tex = null;
  // ------------------------------------------------------------------ the ground between the houses, the lots, the park, the railway's bed
  { const ground = (name, polys, y, frag) => { if (!polys.length) return; const m = makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a }, tTN: { value: Z.n }, tAs: { value: textures.asphalt.a } }, fragPars: 'uniform mediump sampler2DArray tTA, tTN; uniform sampler2D tAs;', frag: `vec2 g = vW.xz; float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); ${frag} s.albedo *= mix(1., .55, uWet); s.rough = mix(s.rough, .3, uWet * .7);` }), q = new THREE.Mesh(flat(polys, y, org), m); q.frustumCulled = false; world.add(q, { shadow: false }); };
    const O = data.omori.ground, [x0, y0, x1, y1] = data.bbox, E = 2600, yard = 'vec4 a = texture(tTA, vec3(g * .59, 4.)); s.albedo = a.rgb * a.rgb * (.62 + .5 * big) * mix(vec3(1.), vec3(.9, .92, .84), mid); s.rough = .9;';
    { const own = data.omori.own, at = (s, d) => { const i = Math.min(own.length - 2, s / 2 | 0), a = own[i], b = own[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]); return [a[0] - Math.sin(th) * d, a[1] + Math.cos(th) * d]; }, P = []; for (let s = 196; s <= 336; s += 4) P.push(at(s, -8.7)); for (let s = 336; s >= 196; s -= 4) P.push(at(s, s < 256 ? -23 : s < 290 ? -22.5 : -19)); ground('plaza', [{ outer: P.reverse(), holes: [] }], LOT + 0.03, 'vec2 q = g * mat2(.7, .7, -.7, .7) / vec2(.21, .105), id = floor(q); q.x += .5 * mod(id.y, 2.); id = floor(q); vec2 f = abs(fract(q) - .5); float pw = fwidth(g.x) + fwidth(g.y), j = mix(smoothstep(.5, .44, f.x) * smoothstep(.5, .40, f.y), .9, smoothstep(.02, .08, pw)); s.albedo = mix(vec3(.34, .27, .20), vec3(.40, .34, .26), hash12(id)) * mix(.45, 1., j) * (.75 + .45 * big); s.rough = .85;'); }
    ground('yard', O.yard, LOT, yard); ground('yonder', [{ outer: [[x0 - E, y0 - E], [x1 + E, y0 - E], [x1 + E, y1 + E], [x0 - E, y1 + E]], holes: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]] }], LOT - 0.03, yard);
    ground('lot', O.lot, LOT + 0.004, 'vec4 a = texture(tAs, g * 1.45); s.albedo = a.rgb * a.rgb * 1.5 * (.75 + .5 * big); s.rough = .85;'); ground('bed', O.ballast, LOT + 0.02, 'vec4 a = texture(tTA, vec3(g * 1.25, 8.)); s.albedo = a.rgb * a.rgb * vec3(.72, .62, .54) * (.8 + .4 * big); s.rough = .95;');
    ground('park', O.green, LOT + 0.01, 'vec4 a = texture(tTA, vec3(g * 1.25, 8.)), w = texture(tTA, vec3(g * .95, 9.)); vec3 soil = mix(vec3(.10, .078, .052), vec3(.17, .135, .095), mid) * (.7 + .6 * a.a); float gr = smoothstep(.45, .62, fbm(g * .33 + 11.) + .3 * (w.a - .5)); s.albedo = mix(soil, w.rgb * w.rgb * vec3(1., .95, .7), gr); vec2 q = g / .13, id = floor(q); vec3 h = hash32(id); vec2 f = fract(q) - .25 - .5 * h.xy; float lf = step(length(f * vec2(1., 1.6)), .23) * step(h.z, .5); s.albedo = mix(s.albedo, mix(vec3(.30, .11, .025), vec3(.36, .22, .05), h.x), lf * smoothstep(60., 15., distance(uCam, vW))); s.rough = .95; s.envK = .5;'); }
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 420, trees: 260, hedges: [420, 900] }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 40);
  // cherries in December: a thin crown, orange and yellow
  const leaves = green.sprays.leaves, fall = (name, o) => leafMaterial(name, leaves, { trans: '1.1', ...o }), CH = { tint: [4.0, 0.80, 0.40], tint2: [3.2, 1.05, 0.42] };
  green.cherry = new Scatter(world, [{ to: 34, max: 60, geometry: crownBall(7, 120, 0.27, 12), material: fall('cherry', CH), shadowGeometry: crownBall(7, 120, 0.27, 12) }, { to: 120, max: 160, geometry: crownBall(7, 60, 0.38, 12), material: fall('cherry1', CH) }, { to: 420, max: 200, geometry: crownBall(7, 26, 0.60, 12), material: fall('cherry2', CH), cast: false }]); green.all.push(green.cherry);
  // a canopy map is not needed: the street is open to the sky
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else if (m.what === 'wires') mesh(world, m.g, wire, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : mat); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  /** The people on foot (walk.js says where; busy: 1 = as in the video): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, b.r]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 0, suit: 0.5, trench: 0.6, coat: 0.7, office: 0.7, down: 1.9, parka: 2.2, jacket: 1.5, knit: 1.7, elder: 1.6 } }); await api.people.ready; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const shape = [['van', 'white'], ['hatch', 'silver'], ['kei', 'beige'], ['sedan', 'black', { taxi: true }], ['van', 'navy'], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), Y = new THREE.Vector3(0, 1, 0), far = Array.from({ length: 16 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; });
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); o.quaternion.setFromAxisAngle(Y, r[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  return api;
}

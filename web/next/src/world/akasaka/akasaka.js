// 赤坂 (Minato, Tokyo): みすじ通り with its stone setts, 一ツ木通り and 赤坂通り, rebuilt from a driving video between the houses and
// kerbs of PLATEAU's 3D city model. The map gives the streets, the model the outlines and heights, the video what the houses
// look like (scripts/akasaka_survey.py); names are made up. Its builder (builder.js) works everything out once; here it is
// put on the screen, on a clear day in December.
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { gap } from '../../gaps.js';
import { LOT } from '../../physics/streets.js';
import { crowd } from '../ginza/crowd.js';
import { facadeMaterial } from '../ginza/facade.js';
import { People } from '../ginza/figures.js';
import { car } from '../omori/cars.js';
import { leafMaterial } from '../plants.js';
import { Scatter } from '../scatter.js';
import { Kit } from '../town/bricks.js';
import { buildGreen, crownBall } from '../town/green.js';
import { buildGround, coverMaterial, flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';

export const openAkasaka = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_akasaka_v1.json' });

/** The way round, always to the left: up みすじ通り, across, down 一ツ木通り, and back along 赤坂通り. As lanes. */
export function round(lanes, data) { const R = data.streets, on = [R.misuji[2], R.north[2], R.hitotsugi[1], R.biz[0], R.akasaka[1], R.misuji[1]]; return on.map((r, i) => { const L = lanes.filter((l) => l.road === r), next = on[(i + 1) % on.length]; return L.find((l) => l.next.some((o) => o.lane.road === next)) || L[0]; }); }

export async function buildAkasaka({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, O = data.akasaka, org = data.origin; progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z, { day: true }), iron = coverMaterial();
  const way = O.ways.misuji, [p, q] = [way[4], way.at(-4)]; progress(0.3, '道路と標示'); const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, seams: '.88', cool: true, setts: { polys: O.setts, th: Math.atan2(q[1] - p[1], q[0] - p[0]) } }); open.tex = null;
  // ------------------------------------------------------------------ the ground between the houses, the plaza
  { const ground = (name, polys, y, frag) => { const m = makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a } }, fragPars: 'uniform mediump sampler2DArray tTA;', frag: `vec2 g = vW.xz; float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); ${frag} s.albedo *= mix(1., .55, uWet); s.rough = mix(s.rough, .3, uWet * .7);` }), o = new THREE.Mesh(flat(polys, y, org), m); o.frustumCulled = false; world.add(o, { shadow: false }); };
    const [x0, y0, x1, y1] = [data.bbox[0] - 2, data.bbox[1] - 2, data.bbox[2] + 2, data.bbox[3] + 2], E = 2600, R = data.surfaces.road, box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], yard = 'vec4 a = texture(tTA, vec3(g * .59, 4.)); s.albedo = a.rgb * a.rgb * (.62 + .5 * big) * mix(vec3(1.), vec3(.95, .94, .90), mid); s.rough = .9;';
    ground('yard', [{ outer: box, holes: R.map((r) => r.outer) }, ...R.flatMap((r) => r.holes.map((o) => ({ outer: o, holes: [] })))], LOT, yard); ground('yonder', [{ outer: [[x0 - E, y0 - E], [x1 + E, y0 - E], [x1 + E, y1 + E], [x0 - E, y1 + E]], holes: [box] }], LOT - 0.03, yard);
    const along = (k, s0, s1, d0, d1) => { const w = O.ways[k], at = (s, d) => { const i = Math.min(w.length - 2, s / 2 | 0), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]); return [a[0] - Math.sin(th) * d, a[1] + Math.cos(th) * d]; }, P = []; for (let s = s0; s <= s1; s += 4) P.push(at(s, d0)); for (let s = s1; s >= s0; s -= 4) P.push(at(s, d1)); return { outer: P.reverse(), holes: [] }; };
    ground('plaza', [along('hitotsugi', 60, 96, -4.6, -20), along('biz', 56, 132, -7, -24)], LOT + 0.03, 'vec2 q = g * mat2(.94, .34, -.34, .94) / .6, id = floor(q), f = abs(fract(q) - .5); float pw = fwidth(g.x) + fwidth(g.y), j = mix(smoothstep(.5, .485, f.x) * smoothstep(.5, .485, f.y), .96, smoothstep(.02, .10, pw)); s.albedo = mix(vec3(.40, .37, .32), vec3(.47, .44, .385), hash12(id)) * mix(.5, 1., j) * (.8 + .35 * big); s.rough = .8;'); }
  // The green lamp is 0.3 times as bright for KeiPilot as in the other towns. Before a light its cameras see little of the sun and
  // open up; at 0.30 the green burnt out towards white, it took it for yellow and stood through the whole of it. Red and yellow
  // stay as they are: with all three dimmed it read the red but no longer braked for it in time.
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 420, trees: 200, hedges: [60, 60] }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 40, gap('green') ? 0.09 : 0.30);
  // small maples in December: a thin crown, red
  const leaves = green.sprays.leaves, fall = (name, o) => leafMaterial(name, leaves, { trans: '1.1', ...o }), RED = { tint: [3.4, 0.34, 0.22], tint2: [3.0, 0.62, 0.26] };
  green.cherry = new Scatter(world, [{ to: 34, max: 30, geometry: crownBall(7, 120, 0.27, 12), material: fall('maple', RED), shadowGeometry: crownBall(7, 120, 0.27, 12) }, { to: 120, max: 60, geometry: crownBall(7, 60, 0.38, 12), material: fall('maple1', RED) }, { to: 420, max: 60, geometry: crownBall(7, 26, 0.60, 12), material: fall('maple2', RED), cast: false }]); green.all.push(green.cherry);
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : mat); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  /** The people on foot (walk.js says where; busy: 1 = as in the video): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, 0.22]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 0, suit: 1.6, trench: 1.0, coat: 1.2, office: 1.3, down: 1.2, parka: 1.1, jacket: 1.3, knit: 1.1, elder: 0.6 } }); await api.people.ready; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const shape = [['van', 'white'], ['sedan', 'black', { taxi: true }], ['hatch', 'silver'], ['van', 'black'], ['hatch', 'navy', { taxi: true }], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), Y = new THREE.Vector3(0, 1, 0), far = Array.from({ length: 16 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; });
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); o.quaternion.setFromAxisAngle(Y, r[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  return api;
}

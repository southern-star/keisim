// 丸の内 (Chiyoda, Tokyo): from the square before 東京駅 up 大名小路, along 永代通り under its ginkgos to the moat, down 内堀通り and back
// along 行幸通り towards the red brick of the station. The map gives the streets, PLATEAU's 3D city model the outlines, heights and
// kerbs, driving videos what the houses look like (scripts/marunouchi_survey.py). Its builder (builder.js) works everything out
// once; here it is put on the screen, on a clear day in December.
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { gap } from '../../gaps.js';
import { LOT } from '../../physics/streets.js';
import { SSR } from '../forest.js';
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
import { WATER } from './castle.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';

export const openMarunouchi = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_marunouchi_v1.json' });

/** The way round, always to the left: 大名小路, 永代通り, 内堀通り, 行幸通り. As lanes that lead into each other. */
export function round(lanes, data) {
  const R = data.streets, on = [R.daimyo[2], R.daimyo[3], R.eitai[1], R.eitai[2], R.eitai[3], R.uchibori[1], ...R.east], go = (list) => { const L = list.at(-1), i = list.length; if (i === on.length) return L.next.some((o) => o.lane === list[0]) ? list : null; for (const o of L.next) if (o.lane.road === on[i]) { const w = go([...list, o.lane]); if (w) return w; } return null; };
  for (const L of lanes) if (L.road === on[0]) { const w = go([L]); if (w) return w; } throw new Error('丸の内を一周する車線がありません');
}

/** The colours of the ground between the streets; g: metres, big and mid: noise. */
const SOIL = {
  paved: 'vec2 q = g * mat2(.966, .259, -.259, .966) / vec2(.9, .6), id = floor(q), f = abs(fract(q) - .5); float pw = fwidth(g.x) + fwidth(g.y), j = mix(smoothstep(.5, .488, f.x) * smoothstep(.5, .482, f.y), .97, smoothstep(.02, .12, pw)); s.albedo = mix(vec3(.33, .32, .30), vec3(.40, .385, .36), hash12(id)) * mix(.55, 1., j) * (.74 + .28 * big); vec2 bd = abs(fract(q * vec2(.9, .6) / 8.1) - .5) * 8.1; s.albedo *= mix(1., .74, max(smoothstep(.62, .56, bd.x), smoothstep(.62, .56, bd.y)) * smoothstep(1.6, .4, pw)); s.rough = .75;',
  gravel: 'vec4 a = texture(tTA, vec3(g * 1.25, 8.)); s.albedo = a.rgb * a.rgb * vec3(1.45, 1.36, 1.18) * (.75 + .4 * big); s.rough = .92;',
  lawn: 'vec4 a = texture(tTA, vec3(g * .95, 9.)); float l = dot(a.rgb * a.rgb, vec3(.5)); s.albedo = mix(vec3(.285, .250, .115), vec3(.180, .190, .070), smoothstep(.35, .7, big + .3 * mid)) * (.45 + 3.2 * l); s.rough = .95; s.envK = .4;',
  wood: 'vec4 a = texture(tTA, vec3(g * .95, 9.)); s.albedo = mix(vec3(.075, .058, .036), a.rgb * a.rgb * vec3(.9, .85, .6), smoothstep(.35, .65, mid)) * (.7 + .5 * big); s.rough = .95; s.envK = .35;',
};
SOIL.castle = SOIL.wood;
// beyond the plan: lawns, bare earth under the trees of the park, the two avenues going on, grey blocks behind (made up)
SOIL.yonder = `{ ${SOIL.lawn} } vec2 q = vec2(g.x, -g.y); float away = dot(q - vec2(-400., -585.), vec2(-.25, -.97)); s.albedo = mix(s.albedo, vec3(.055, .048, .032) * (.7 + .6 * mid), smoothstep(-6., 4., away)); s.albedo = mix(s.albedo, vec3(.17, .165, .155) * (.7 + .5 * big), smoothstep(60., 75., away));
  float e = 1e3; for (int i = 0; i < 2; i++) { vec2 a = i == 0 ? vec2(-355., -85.) : vec2(-103., -154.), c = i == 0 ? vec2(-555., -460.) : vec2(-206., -520.), u = normalize(c - a), d = q - a; if (dot(d, u) > -20. && away < 0.) e = min(e, abs(d.x * u.y - d.y * u.x)); } s.albedo = mix(vec3(.30, .29, .27) * (.8 + .3 * big), s.albedo, smoothstep(16.6, 17., e)); s.albedo = mix(vec3(.062, .063, .066) * (.8 + .4 * big), s.albedo, smoothstep(12.9, 13.1, e));`;
/** Leaves without a shine: the low sun behind them made white flecks of the glossy ones, like snow. */
const MATT = { rough: '.86', env: '.12' };

// KeiPilot has never seen an avenue in autumn: next to so much yellow it took a green light for an amber one and stood. Its cameras see the leaves of the ginkgos nearly grey; the screen shows them as they are
// Over so wide a junction its own light is 42 m off and small, while the red one of the side street hangs at the near corner: seen from 55 degrees aside it shone as brightly as from the front, and it was taken for its own.
// The hood and the narrow beam of a real lamp leave next to nothing of it there, so to its cameras a lamp seen from more than 40 degrees aside is dark
export function plainAutumn(signals, org) { const uDull = { value: 0 }, view = signals.view.bind(signals), e = F.uLodEgo.value; signals.view = (on) => { view(on); uDull.value = on && gap('leaves') ? 0.85 : 0; if (on && gap('aside')) for (const h of signals.heads) { const x = e.x + org[0] - h.s.head[0], y = org[1] - e.z - h.s.head[1]; if (x * Math.cos(h.s.yaw) + y * Math.sin(h.s.yaw) < 0.77 * Math.hypot(x, y)) signals.shown(h).forEach((m, i) => { if (i) m.visible = false; }); } }; return uDull; }

export async function buildMarunouchi({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, O = data.marunouchi, org = data.origin; streets.lamplit = true; progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z, { day: true, office: true }), iron = coverMaterial();
  progress(0.3, '道路と標示'); const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, seams: '.88', cool: true, wide: true, tracks: '.05' }); open.tex = null;
  // ------------------------------------------------------------------ the ground between the streets, the water, the walls of the castle
  { const ground = (name, polys, y, frag) => { const m = makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a } }, fragPars: 'uniform mediump sampler2DArray tTA;', frag: `vec2 g = vW.xz; float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); ${frag} s.albedo *= mix(1., .55, uWet); s.rough = mix(s.rough, .3, uWet * .7);` }), o = new THREE.Mesh(flat(polys, y, org), m); o.frustumCulled = false; world.add(o, { shadow: false }); };
    const [x0, y0, x1, y1] = data.bbox, E = 2600, box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], hill = [{ outer: O.walls.castle, holes: [] }]; for (const k of ['paved', 'gravel', 'lawn', 'wood']) if (O.ground[k]) ground(k, O.ground[k], LOT, SOIL[k]); ground('castle', hill, O.walls.h, SOIL.castle); ground('yonder', [{ outer: [[x0 - E, y0 - E], [x1 + E, y0 - E], [x1 + E, y1 + E], [x0 - E, y1 + E]], holes: [box] }], LOT - 0.03, SOIL.yonder);
    const water = (deep) => makeMaterial({ name: 'moat', shadow: false, uniforms: G.U, fragPars: SSR, frag: `vec2 g = vW.xz; float d = distance(uCam, vW), k = 1. / (1. + d * .02), t = uTime * .35; vec2 n = vec2(vnoise(g * 1.7 + t) + .5 * vnoise(g * 4.3 - t * 1.6), vnoise(g * 1.7 + 31. - t) + .5 * vnoise(g * 4.3 + 17. + t * 1.4)) - .75; s.N = normalize(vec3(n.x * .035 * k, 1., n.y * .035 * k)); s.albedo = ${deep ? 'vec3(.020, .030, .018)' : 'vec3(.05, .07, .07)'} * (.8 + .4 * fbm(g * .1)); s.rough = .05; s.f0 = .02; s.envK = 1.;`, fragEnd: 'vec3 V = normalize(uCam - vW), R = reflect(-V, s.N); vec4 rr = ssr(vW + N * .02, normalize(R), dither); col = max(vec3(0.), col + (rr.rgb - envRadiance(R, s.rough)) * envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * rr.a);' });
    for (const [k, y, deep] of [['moat', WATER, true], ['pool', -0.12, false]]) if (O.ground[k]) { const o = new THREE.Mesh(flat(O.ground[k], y, org), water(deep)); o.frustumCulled = false; world.add(o, { shadow: false }); } }
  // stones fitted without mortar: large and pale, dark joints, moss near the water
  const stones = makeMaterial({ name: 'ishigaki', side: THREE.DoubleSide, vertPars: 'in vec4 aA; out vec3 vT;', vertWorld: 'vT = aA.rgb * aA.rgb;', fragPars: 'in vec3 vT;', frag: /* glsl */`
    vec2 q = vUv / vec2(.95, .70); q += .22 * (vec2(vnoise(q * 1.3), vnoise(q * 1.3 + 9.)) - .5); vec2 ip = floor(q), fp = fract(q), mr = vec2(0.); float a = 9., b = 9., id = 0.; for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 e = vec2(i, j); vec3 h = hash32(ip + e); vec2 r = e + .22 + .56 * h.xy - fp; float d = dot(r, r); if (d < a) { b = a; a = d; mr = r; id = h.z; } else b = min(b, d); }
    float gap = sqrt(b) - sqrt(a), w = fwidth(q.x) + fwidth(q.y), joint = mix(smoothstep(.02, .11, gap), .86, smoothstep(.25, .9, w)), near = 1. - smoothstep(.1, .5, w); vec3 T = normalize(vec3(N.z, 0., -N.x)), B = cross(N, T); float m = fbm(vUv * .5), low = smoothstep(1.6, .2, vUv.y + m);
    s.albedo = vT * mix(vec3(1.), mix(vec3(1.25, 1.18, 1.05), vec3(.62, .62, .60), id), .8) * (.75 + .5 * fbm(vUv * 5.)) * mix(.16, 1., joint); s.albedo = mix(s.albedo, vec3(.055, .065, .028), .55 * smoothstep(.45, .7, m) + .3 * low); s.rough = .9; s.ao = mix(.5, 1., joint); s.N = normalize(N + (T * -mr.x + B * -mr.y) * .55 * near * smoothstep(.0, .3, .35 - gap)); s.albedo *= mix(1., .6, uWet);` });
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 1000, trees: 900, hedges: [420, 1500], matt: MATT }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 54);
  // ginkgos in full yellow, tall and pointed; the clouds of the pines
  const leaves = green.sprays.leaves, leaf = (name, o) => leafMaterial(name, leaves, o), uDull = plainAutumn(signals, org), GOLD = { tint: [9.6, 3.2, 0.55], tint2: [8.0, 2.35, 0.50], trans: 'mix(vec3(1.05, .72, .5), vec3(.4), uDull)', uniforms: { uDull }, pars: 'uniform float uDull;', tone: ' alb = mix(alb, vec3(dot(alb, vec3(.35, .55, .1))) * vec3(.85, 1., .75), uDull);' }, PINE = { tint: [0.30, 0.42, 0.34], tint2: [0.46, 0.52, 0.32], trans: '.4', ...MATT }, tall = (n, s) => crownBall(11, n, s, 13).scale(1, 1.62, 1), pad = (n, s) => crownBall(5, n, s, 7).scale(1.12, 0.40, 1.12);
  green.ginkgo = new Scatter(world, [{ to: 40, max: 40, geometry: tall(620, 0.30), material: leaf('ginkgo', GOLD), shadowGeometry: tall(260, 0.44) }, { to: 130, max: 130, geometry: tall(240, 0.48), material: leaf('ginkgo1', GOLD) }, { to: 1000, max: 360, geometry: tall(80, 0.82), material: leaf('ginkgo2', GOLD), cast: false }]);
  green.pine = new Scatter(world, [{ to: 40, max: 140, geometry: pad(190, 0.34), material: leaf('pine', PINE), shadowGeometry: pad(90, 0.5) }, { to: 130, max: 500, geometry: pad(70, 0.56), material: leaf('pine1', PINE) }, { to: 620, max: 1800, geometry: pad(26, 0.90), material: leaf('pine2', PINE), cast: false }]); green.all.push(green.ginkgo, green.pine);
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : m.what === 'stone' ? stones : mat); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); green.ginkgo.freeze(); green.pine.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  /** The people on foot (walk.js says where; busy: 1 = an ordinary day): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, 0.25]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 0, suit: 2.2, trench: 1.3, coat: 1.6, office: 1.6, down: 1.0, parka: 0.8, jacket: 1.1, knit: 0.9, elder: 0.7 } }); await api.people.ready; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const shape = [['sedan', 'black', { taxi: true }], ['van', 'white'], ['sedan', 'black'], ['hatch', 'silver'], ['van', 'black'], ['hatch', 'navy', { taxi: true }], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), Y = new THREE.Vector3(0, 1, 0), far = Array.from({ length: 24 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; });
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); o.quaternion.setFromAxisAngle(Y, r[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  return api;
}

// 浅草 (Taito, Tokyo): 雷門通り with its gate, オレンジ通り, 伝法院通り along the wall of the temple, 浅草中央通り and 馬道通り. The map
// gives the streets, PLATEAU's 3D city model the outlines, heights and kerbs and the roofs of the temple, a driving video what
// オレンジ通り, the first block of 伝法院通り and 浅草中央通り look like (scripts/asakusa_survey.py); the rest is made up around the plan,
// as are the names of the shops. Its builder (builder.js) works everything out once; here it is put on the screen, on a clear
// day in December.
import * as THREE from 'three';
import { CMD } from '../../../../src/nav.js';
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
import { kitMaterial, mesh, townTextures, wireMaterial } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';
import { WATER } from './works.js';

export const openAsakusa = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_asakusa_v1.json' });

/**
 * The way round, a figure of eight, always to the right: up オレンジ通り, along 伝法院通り, down 浅草中央通り as the car of the video went,
 * back past 雷門通り, then the same again but on along 伝法院通り to 馬道通り and past 雷門. As lanes that lead into each other; a lane that
 * is driven twice stands in the list as a twin of its own the second time, so that each has one way on.
 */
/** All KeiPilot is told of a turn is that it goes right and one point beyond it, not the curve. Four of the lap's turns, and one way
 *  straight on, needed that told in another way:
 *  - Over the wide junction before the bridge it swung out by up to 6 m, came into the left lane of 雷門通り and could not turn into
 *    オレンジ通り from there. With the point IN metres further inside it comes out in the right lane.
 *  - Towards オレンジ通り it kept to the right from afar, as into a lane for turning right, which there is not: it stood across the
 *    middle of the road, face to face with a car that came. It is told so from LATE metres before the turn on. Until
 *    then: straight, to a point ASIDE metres to the right, or it keeps to the left and grazes a car that waits at the light.
 *  - On 馬道通り, where people had made it stop at the end of the turn, it went on standing for a minute: turning right, it let the car
 *    go first that waited at red on the other side. Over the last REST metres of the turn it is told that it goes straight on.
 *  - At the sharp corner into 浅草中央通り it stood before the house across, half willing to go (stop 50 to 60 %), with nobody there. With
 *    the point IN metres further outside it goes on.
 *  - Straight on along 雷門通り, in the lane next to the middle, it moved over into the left lane before the light, on an empty road,
 *    and lost the lap there. With the point AHEAD metres further on and HOLD metres to the right it stays where it is. */
const IN = 3, LATE = 22, ASIDE = 6, REST = 5, AHEAD = 30, HOLD = 4;
export function inward(nav, data) {
  const { umamichi, kaminari, orange, denpo, central } = data.streets, G = data.lane_graph, unit = (p, q) => { const n = Math.hypot(q[0] - p[0], q[1] - p[1]); return [(q[0] - p[0]) / n, (q[1] - p[1]) / n]; };
  const turns = (from, to, way = 'right') => G.conns.filter((c) => c.turn === way && from.includes(G.lanes[c.from].road) && to.includes(G.lanes[c.to].road)).map((c) => { const a = G.lanes[c.from].pts, p = c.pts.at(-1); return { p, len: c.pts.reduce((n, q, i) => (i ? n + Math.hypot(q[0] - c.pts[i - 1][0], q[1] - c.pts[i - 1][1]) : 0), 0), u: unit(p, G.lanes[c.to].pts[1]), a: a.at(-1), v: unit(a.at(-2), a.at(-1)) }; });
  const wide = turns(umamichi, kaminari), late = turns(kaminari, orange), done = turns(denpo, umamichi), sharp = turns(denpo, central), along = turns(kaminari, kaminari, 'straight'), at = (list, a) => list.find((o) => Math.hypot(a.tp[0] - o.p[0], a.tp[1] - o.p[1]) < 6);
  return Object.assign(Object.create(nav), { inputs() {
    const a = nav.inputs(); let o = a.turn !== 'right' && a.turn !== 'left' && at(along, a); if (o) return { ...a, tp: [a.tp[0] + o.u[0] * AHEAD + o.u[1] * HOLD, a.tp[1] + o.u[1] * AHEAD - o.u[0] * HOLD] };
    if (a.turn !== 'right') return a; o = at(wide, a); if (o) return { ...a, tp: [a.tp[0] + o.u[1] * IN, a.tp[1] - o.u[0] * IN] };
    if ((o = at(sharp, a))) return { ...a, tp: [a.tp[0] - o.u[1] * IN, a.tp[1] + o.u[0] * IN] };
    o = at(done, a); if (o && a.dist < REST - o.len) return { ...a, cmd: CMD.straight, tp: [o.p[0] + o.u[0] * 40, o.p[1] + o.u[1] * 40] };
    o = a.dist > LATE && at(late, a); return o ? { ...a, cmd: CMD.straight, tp: [o.a[0] + o.v[0] * 30 + o.v[1] * ASIDE, o.a[1] + o.v[1] * 30 - o.v[0] * ASIDE] } : a;
  } });
}
export function round(lanes, data) {
  const R = data.streets, on = [R.orange[0], R.denpo[1], R.central[0], R.kaminari[1], R.orange[0], R.denpo[1], R.denpo[2], R.umamichi[1], R.kaminari[3], R.kaminari[2], R.kaminari[1]], go = (list) => { const L = list.at(-1), i = list.length; if (i === on.length) return L.next.some((o) => o.lane === list[0]) ? list : null; for (const o of L.next) if (o.lane.road === on[i]) { const w = go([...list, o.lane]); if (w) return w; } return null; };
  let way = null; for (const L of lanes) if (L.road === on[0] && !way) way = go([L]); if (!way) throw new Error('浅草を一周する車線がありません');
  const list = way.map((L, i) => (way.indexOf(L) < i ? { ...L, base: L, links: new Map() } : L)), leads = way.map((L, i) => L.next.find((o) => o.lane === way[(i + 1) % way.length]));
  list.forEach((L, i) => { const to = list[(i + 1) % list.length], o = leads[i]; if (!L.base && !to.base) return; const conn = { ...o.conn, from: L, to, base: o.conn }, n = { ...o, lane: to, conn }; L.next = L.base ? [n] : [...L.next, n]; });
  const same = lanes.same; lanes.same = (d) => same(d && { ...d, lane: d.lane.base || d.lane, conn: d.conn && (d.conn.base || d.conn) }); return list;
}

/** A function of the shader: is the plan point p within one of these outlines? */
const zone = (name, polys) => `bool ${name}(vec2 p){ bool q = false; vec2 a, b; ${polys.map((r) => r.map((p, i) => { const n = r[(i + 1) % r.length], v = (k) => `vec2(${k[0].toFixed(2)}, ${k[1].toFixed(2)})`; return `a = ${v(p)}; b = ${v(n)}; if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) q = !q;`; }).join(' ')).join(' ')} return q; }`;
/** Leaves without a shine: the low sun behind them made white flecks of the glossy ones, like snow. */
const MATT = { rough: '.86', env: '.12' }, EVER = { ...MATT, tint: [0.44, 0.47, 0.42], tint2: [0.62, 0.55, 0.38] };


export async function buildAsakusa({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, O = data.asakusa, org = data.origin; streets.lamplit = true;
  progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z, { day: true, calm: true }), offices = facadeMaterial(Z, { day: true, office: true, calm: true }), iron = coverMaterial();
  progress(0.3, '道路と標示'); await pause(); const G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, seams: '.88', cool: true, wide: true, tracks: '.05', red: { polys: O.red } }); open.tex = null;
  // ------------------------------------------------------------------ the ground between the houses, the temple's, the river (beyond the plan it goes straight on: made up)
  { const [a, b, c, d] = O.river, l = Math.hypot(a[0] - d[0], a[1] - d[1]), u = [(a[0] - d[0]) / l * 1500, (a[1] - d[1]) / l * 1500], river = [[a[0] + u[0], a[1] + u[1]], [b[0] + u[0], b[1] + u[1]], [c[0] - u[0], c[1] - u[1]], [d[0] - u[0], d[1] - u[1]]];
    const ground = (name, polys, y, frag, pars = '') => { const m = makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a }, uOrg: G.U.uOrg }, fragPars: `uniform mediump sampler2DArray tTA; uniform vec2 uOrg; ${pars}`, frag: `vec2 g = vW.xz, P2 = vec2(vW.x, -vW.z) + uOrg; float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); ${frag} s.albedo *= mix(1., .55, uWet); s.rough = mix(s.rough, .3, uWet * .7);` }), o = new THREE.Mesh(flat(polys, y, org), m); o.frustumCulled = false; world.add(o, { shadow: false }); };
    const [x0, y0, x1, y1] = [data.bbox[0] - 2, data.bbox[1] - 2, data.bbox[2] + 2, data.bbox[3] + 2], E = 2600, R = data.surfaces.road, box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], yard = 'if (river(P2)) discard; vec4 a = texture(tTA, vec3(g * .59, 4.)); s.albedo = a.rgb * a.rgb * (.62 + .5 * big) * mix(vec3(1.), vec3(.95, .94, .90), mid); s.rough = .9;', at = zone('river', [river]);
    ground('yard', [{ outer: box, holes: R.map((r) => r.outer) }, ...R.flatMap((r) => r.holes.map((o) => ({ outer: o, holes: [] })))], LOT, `${yard} if (temple(P2)) { vec4 k = texture(tTA, vec3(g * .8, 8.)); s.albedo = mix(k.rgb * k.rgb * vec3(.95, .90, .80), vec3(.27, .245, .20) * (.7 + .5 * mid), .45) * (.75 + .4 * big); s.rough = .95; }`, at + zone('temple', [O.precinct]));
    ground('yonder', [{ outer: [[x0 - E, y0 - E], [x1 + E, y0 - E], [x1 + E, y1 + E], [x0 - E, y1 + E]], holes: [box] }], LOT - 0.03, yard, at);
    const water = (deep) => makeMaterial({ name: 'moat', shadow: false, uniforms: G.U, fragPars: SSR, frag: `vec2 g = vW.xz; float d = distance(uCam, vW), k = 1. / (1. + d * .02), t = uTime * .35; vec2 n = vec2(vnoise(g * 1.7 + t) + .5 * vnoise(g * 4.3 - t * 1.6), vnoise(g * 1.7 + 31. - t) + .5 * vnoise(g * 4.3 + 17. + t * 1.4)) - .75; s.N = normalize(vec3(n.x * .035 * k, 1., n.y * .035 * k)); s.albedo = ${deep ? 'vec3(.020, .030, .018)' : 'vec3(.05, .07, .07)'} * (.8 + .4 * fbm(g * .1)); s.rough = .05; s.f0 = .02; s.envK = 1.;`, fragEnd: 'vec3 V = normalize(uCam - vW), R = reflect(-V, s.N); vec4 rr = ssr(vW + N * .02, normalize(R), dither); col = max(vec3(0.), col + (rr.rgb - envRadiance(R, s.rough)) * envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * rr.a);' });
    const o = new THREE.Mesh(flat([{ outer: river, holes: [] }], WATER, org), water(false)); o.frustumCulled = false; world.add(o, { shadow: false }); }
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 700, trees: 260, hedges: [160, 420], matt: EVER }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 68);
  // ginkgos with the last of their yellow leaves
  const leaves = green.sprays.leaves, leaf = (name, o) => leafMaterial(name, leaves, o), uDull = { value: 0 }, dull = { uniforms: { uDull }, pars: 'uniform float uDull;', tone: ' alb = mix(alb, vec3(dot(alb, vec3(.35, .55, .1))) * vec3(.85, 1., .75), uDull);' }, GOLD = { ...MATT, tint: [6.2, 2.35, 0.42], tint2: [4.9, 1.9, 0.38], trans: 'mix(vec3(.62, .44, .30), vec3(.4), uDull)', ...dull }, RUST = { tint: [4.6, 1.25, 0.42], tint2: [3.2, 0.95, 0.36], trans: 'mix(vec3(.9, .55, .35), vec3(.4), uDull)', ...dull }, tall = (n, s) => crownBall(11, n, s, 13).scale(1, 1.62, 1), fan = (n, s) => crownBall(23, n, s, 14).scale(1.12, 0.92, 1.12);
  // As in 丸の内, KeiPilot's cameras see yellow leaves nearly grey, and a lamp more than 40 degrees aside is dark to them. The red paving of
  // オレンジ通り is asphalt to them: beside a car that waits on the other half of the street it stood there three times as long on red
  { const red = world.scene.children.find((m) => m.isMesh && m.material.name === 'red'), view = signals.view.bind(signals), e = F.uLodEgo.value, H = signals.heads, twin = new Map(H.map((h) => [h, H.find((o) => o !== h && o.s.junction === h.s.junction && Math.hypot(o.s.head[0] - h.s.head[0], o.s.head[1] - h.s.head[1]) < 20)]));
    /** How squarely a light faces the car (1: it looks into it). Of two near each other for two streets KeiPilot sees the one that faces it, as through a visor. */
    const square = (h) => { const x = e.x + org[0] - h.s.head[0], y = org[1] - e.z - h.s.head[1]; return (x * Math.cos(h.s.yaw) + y * Math.sin(h.s.yaw)) / Math.hypot(x, y); };
    signals.view = (on) => { view(on); uDull.value = on && gap('leaves') ? 0.85 : 0; red.visible = !(on && gap('setts')); if (on && gap('aside')) for (const h of H) { const q = square(h), o = twin.get(h); if (q < 0.77 || o && square(o) > q) signals.shown(h).forEach((m, i) => { if (i) m.visible = false; }); } }; }
  green.ginkgo = new Scatter(world, [{ to: 40, max: 40, geometry: tall(560, 0.26), material: leaf('ginkgo', GOLD), shadowGeometry: tall(240, 0.40) }, { to: 130, max: 90, geometry: tall(220, 0.42), material: leaf('ginkgo1', GOLD) }, { to: 800, max: 160, geometry: tall(76, 0.74), material: leaf('ginkgo2', GOLD), cast: false }]); green.all.push(green.ginkgo);
  { const D = Float32Array.from([1, 0, 0.1, 1]), t = new THREE.DataTexture(D, 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(-5000, -5000, 1e-4, 1e-4); }
  const info = {}, wire = wireMaterial(), api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else if (m.what === 'wires') mesh(world, m.g, wire, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : m.what === 'office' ? offices : mat); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); green.ginkgo.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  /** The people on foot (walk.js says where; busy: 1 = an ordinary day): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, 0.22]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 5, suit: 0.5, trench: 0.9, coat: 1.2, office: 0.6, down: 1.6, parka: 1.5, jacket: 1.4, knit: 1.2, elder: 0.9 } }); await api.people.ready; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const shape = [['van', 'white'], ['sedan', 'black', { taxi: true }], ['hatch', 'silver'], ['van', 'black'], ['hatch', 'navy', { taxi: true }], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), Y = new THREE.Vector3(0, 1, 0), far = Array.from({ length: 16 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; });
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); o.quaternion.setFromAxisAngle(Y, r[3]); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  return api;
}

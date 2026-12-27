// 六本木 (Minato, Tokyo), a town of slopes: from the big crossing under the expressway to 六本木ヒルズ, down けやき坂 under its zelkovas, up
// 芋洗坂 and 饂飩坂 and back along 外苑東通り. The map gives the streets, PLATEAU's 3D city model the outlines, heights and kerbs, the
// elevation tiles of 国土地理院 the lie of the land (physics/land.js), driving videos what the houses look like
// (scripts/roppongi_survey.py). Its builder (builder.js) works everything out once; here it is put on the screen, on a clear day
// in December.
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { gap } from '../../gaps.js';
import { Land } from '../../physics/land.js';
import { LOT, KERB } from '../../physics/streets.js';
import { crowd } from '../ginza/crowd.js';
import { facadeMaterial } from '../ginza/facade.js';
import { People } from '../ginza/figures.js';
import { car } from '../omori/cars.js';
import { leafMaterial } from '../plants.js';
import { Scatter } from '../scatter.js';
import { Kit } from '../town/bricks.js';
import { buildGreen, crownBall } from '../town/green.js';
import { FIELD, buildGround, coverMaterial } from '../town/ground.js';
import { kitMaterial, mesh, townTextures } from '../town/kit.js';
import { Signals } from '../town/signals.js';
import { Parked, openTown } from '../town/town.js';
import { printAtlas } from './print.js';
import { walkways } from './walk.js';
import { lineOf } from './works.js';

export const openRoppongi = (buildLanes) => openTown(buildLanes, { worker: new Worker(new URL('./builder.js', import.meta.url), { type: 'module' }), url: '../towns/town_roppongi_v1.json' });

/** The way round, always to the left: 六本木通り, テレビ朝日通り, けやき坂, 芋洗坂, 饂飩坂, 外苑東通り. As lanes that lead into each other. */
export function round(lanes, data) {
  const R = data.streets, on = [R.roppongi[1], R.roppongi[2], R.tv[0], R.keyaki[0], R.keyaki[1], R.imoarai[0], R.udon[0], R.gaien[1]], go = (list) => { const L = list.at(-1), i = list.length; if (i === on.length) return L.next.some((o) => o.lane === list[0]) ? list : null; for (const o of L.next) if (o.lane.road === on[i]) { const w = go([...list, o.lane]); if (w) return w; } return null; };
  for (const L of lanes) if (L.road === on[0]) { const w = go([L]); if (w) return w; } throw new Error('六本木を一周する車線がありません');
}

/** The lanes of the other cars: none comes down 饂飩坂 or along the street behind the hills from the far end, where two cars hardly get past each other and KeiPilot and they would wait for one another without end (made up: the map has both open both ways). */
export function others(buildLanes, data) {
  const lanes = buildLanes(data), one = [...data.streets.udon, ...data.streets.back], shut = new Set(lanes.filter((L) => one.includes(L.road) && L.from === data.roads[L.road].b)); for (const L of lanes) L.next = L.next.filter((o) => !shut.has(o.lane));
  return Object.assign(lanes.filter((L) => !shut.has(L)), { graph: lanes.graph });
}

const inside = (polys, x, y) => polys.some(({ outer, holes }) => { const odd = (r) => { let q = false; for (let i = 0, j = r.length - 1; i < r.length; j = i++) if ((r[i][1] > y) !== (r[j][1] > y) && x < (r[j][0] - r[i][0]) * (y - r[i][1]) / (r[j][1] - r[i][1]) + r[i][0]) q = !q; return q; }; return odd(outer) && !holes.some(odd); });
/** The ground as sheets of squares that follow the land. */
function sheets(streets, data, org) {
  const O = data.roppongi, land = streets.land, S = streets, B = data.bbox, geo = (g) => { const o = new THREE.BufferGeometry(); o.setAttribute('position', new THREE.BufferAttribute(g.position, 3)); o.setAttribute('normal', new THREE.BufferAttribute(g.normal, 3)); o.setAttribute('uv', new THREE.BufferAttribute(g.uv, 2)); o.setIndex(new THREE.BufferAttribute(g.index, 1)); return o; }, make = (step, h, want) => geo(land.sheet(B, step, h, want, org));
  const near = (polys) => { const b = [1e9, 1e9, -1e9, -1e9]; for (const { outer } of polys) for (const [x, y] of outer) { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); } return (x, y) => x > b[0] - 2 && x < b[2] + 2 && y > b[1] - 2 && y < b[3] + 2 && [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]].some(([u, v]) => inside(polys, x + u, y + v)); };
  const end = (k, s, turn) => { const w = O.ways[k], i = Math.min(w.length - 2, s / 2 | 0), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, th + (turn ? Math.PI : 0)]; }, setts = near(O.setts), red = near(O.red);
  return { geo, road: make(1, 0, (x, y) => S.roadSd(x, y) > -0.8), walk: make(1, KERB, (x, y) => S.roadSd(x, y) < 0.7 && S.pubSd(x, y) > -0.8), yard: make(2, LOT, (x, y) => S.roadSd(x, y) < 1.5 && S.pubSd(x, y) < 1.6), setts: { g: make(1, 0.002, (x, y) => S.roadSd(x, y) > -0.8 && setts(x, y)), ends: [end('keyaki', 208, 0), end('keyaki', 388, 1)] }, red: { g: make(1, 0.001, (x, y) => S.roadSd(x, y) > -0.8 && red(x, y)), ends: [end('back', 289, 0), end('foot', 18, 1)] } };
}

/** How much of the sky is open over each place: little under the expressway, less than all under the zelkovas. */
function shade(streets, data, org) {
  const O = data.roppongi, land = streets.land, cs = 4, [x0, y0, x1, y1] = [data.bbox[0] - 600, data.bbox[1] - 600, data.bbox[2] + 600, data.bbox[3] + 600], W = Math.ceil((x1 - x0) / cs), H = Math.ceil((y1 - y0) / cs), D = new Float32Array(W * H * 4), L = lineOf(O.viaduct, land);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const o = (j * W + i) * 4, z = land.at(x0 + (i + 0.5) * cs, y1 - (j + 0.5) * cs); D[o] = 1; D[o + 1] = z / 100; D[o + 2] = (z + 10) / 100; D[o + 3] = 1; }
  const put = (x, y, R, f) => { for (let j = Math.max(0, Math.floor((y1 - y - R) / cs)); j <= Math.min(H - 1, (y1 - y + R) / cs); j++) for (let i = Math.max(0, Math.floor((x - x0 - R) / cs)); i <= Math.min(W - 1, (x - x0 + R) / cs); i++) { const o = (j * W + i) * 4; f(o, Math.hypot(x0 + (i + 0.5) * cs - x, y1 - (j + 0.5) * cs - y)); } };
  for (const p of L) put(p[0], p[1], 22, (o, d) => { D[o] = Math.min(D[o], 0.42 + 0.58 * Math.min(1, Math.max(0, (d - 5) / 15)) ** 1.2); D[o + 2] = p[2] / 100; }); for (const t of O.rows.trees) if (t[2] === 'zelkova') put(t[0], t[1], 9, (o, d) => { D[o] *= 1 - 0.16 * Math.exp(-d * d / 24); });
  const t = new THREE.DataTexture(D, W, H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(x0 - org[0], org[1] - y1, 1 / (W * cs), 1 / (H * cs));
}

/** The colours of the ground between the streets; g: metres, big and mid: noise. */
const PAVED = 'vec2 q = g * mat2(.90, .436, -.436, .90) / vec2(.9, .6), id = floor(q), f = abs(fract(q) - .5); float pw = fwidth(g.x) + fwidth(g.y), j = mix(smoothstep(.5, .488, f.x) * smoothstep(.5, .482, f.y), .97, smoothstep(.02, .12, pw)); vec3 P = mix(vec3(.34, .32, .29), vec3(.42, .39, .34), hash12(id)) * mix(.55, 1., j) * (.74 + .28 * big);';
const YARD = 'vec4 a = texture(tTA, vec3(g * .59, 4.)); s.albedo = a.rgb * a.rgb * (.62 + .5 * big) * mix(vec3(1.), vec3(.95, .94, .90), mid); s.rough = .9;', WOOD = 'vec4 l = texture(tTA, vec3(g * .95, 9.)); vec3 Q = mix(vec3(.075, .058, .036), l.rgb * l.rgb * vec3(.9, .85, .6), smoothstep(.35, .65, mid)) * (.7 + .5 * big);';
/** A function of the shader: is the plan point p within one of these outlines? */
const zone = (name, polys) => `bool ${name}(vec2 p){ bool q = false; vec2 a, b; ${polys.map((r) => r.map((p, i) => { const n = r[(i + 1) % r.length], v = (k) => `vec2(${k[0].toFixed(2)}, ${k[1].toFixed(2)})`; return `a = ${v(p)}; b = ${v(n)}; if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) q = !q;`; }).join(' ')).join(' ')} return q; }`;
/** Leaves without a shine: the low sun behind them made white flecks of the glossy ones, like snow. */
const MATT = { rough: '.86', env: '.12' }, EVER = { ...MATT, tint: [0.44, 0.47, 0.42], tint2: [0.62, 0.55, 0.38] };

export async function buildRoppongi({ world, streets, open, renderer, baker, textures, progress = () => {} }) {
  const pause = () => new Promise((r) => setTimeout(r, 0)), { inbox } = open, data = open.T.data, O = data.roppongi, org = data.origin; streets.lamplit = true; for (const s of data.signals) s.z += streets.land.at(...s.pole);
  progress(0.05, '外壁の質感'); await pause(); const Z = townTextures(baker, TILE), mat = kitMaterial(Z, printAtlas()), faces = facadeMaterial(Z, { day: true }), offices = facadeMaterial(Z, { day: true, office: true }), iron = coverMaterial();
  progress(0.3, '坂と道路'); await pause(); const G0 = sheets(streets, data, org), k0 = O.ways.keyaki[110], k1 = O.ways.keyaki[180], G = buildGround({ world, renderer, data, streets, fieldTex: open.tex, tex: textures, town: Z, tiles: 2048, land: false, seams: '.88', cool: true, wide: true, tracks: '.05', setts: { th: Math.atan2(k1[1] - k0[1], k1[0] - k0[0]) }, sheets: G0 }); open.tex = null;
  // ------------------------------------------------------------------ the ground between the houses, the land around
  { const ground = (name, g, frag, pars = '') => { const m = makeMaterial({ name, paved: true, shadow: false, uniforms: { tTA: { value: Z.a }, ...G.U }, fragPars: 'uniform mediump sampler2DArray tTA;' + FIELD + pars, frag: `vec2 g = vW.xz; float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); ${frag} s.albedo *= mix(1., .55, uWet); s.rough = mix(s.rough, .3, uWet * .7);` }), o = new THREE.Mesh(g, m); o.frustumCulled = false; world.add(o, { shadow: false }); };
    ground('yard', G0.yard, `vec2 fd = fieldAt(vW), P2 = vec2(vW.x, -vW.z) + uOrg; if (inField(vW) && fd.x > -.1) discard; ${YARD} { ${WOOD} if (grove(P2)) { s.albedo = Q; s.envK = .35; } } if (plaza(P2)) { ${PAVED} s.albedo = P; s.rough = .75; }`, zone('grove', O.groves) + zone('plaza', O.plaza.map((p) => p.outer)));
    // beyond the plan: the coarse heights, joined to the edge of the fine ones; the streets go on as strips of grey (made up)
    const [x0, y0, x1, y1] = data.bbox, far = new Land(O.far, false), near = streets.land, hold = (v, a, b) => Math.max(a, Math.min(b, v)), at = (x, y) => { const u = hold(x, x0, x1), v = hold(y, y0, y1), d = Math.hypot(x - u, y - v), h = far.at(x, y); return d > 90 ? h : h + (near.at(u, v) - far.at(u, v)) * (1 - d / 90) ** 2; }, all = { at, slope: (x, y) => [(at(x + 4, y) - at(x - 4, y)) / 8, (at(x, y + 4) - at(x, y - 4)) / 8], sheet: near.sheet };
    const lead = (a, b, half) => { const l = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l], v = (x, y) => `vec2(${x.toFixed(4)}, ${y.toFixed(4)})`; return `{ vec2 k = q - ${v(...b)}; if (dot(k, ${v(...u)}) > -8.) e = min(e, abs(dot(k, ${v(-u[1], u[0])})) - ${half.toFixed(1)}); }`; }, frag = `vec2 q = vec2(vW.x, -vW.z) + uOrg; if (q.x > ${x0.toFixed(1)} && q.x < ${x1.toFixed(1)} && q.y > ${y0.toFixed(1)} && q.y < ${y1.toFixed(1)}) discard; ${YARD} float e = 1e3; ${Object.entries(O.ways).flatMap(([k, w]) => [w, w.slice().reverse()].filter((r) => Math.min(r[0][0] - x0, x1 - r[0][0], r[0][1] - y0, y1 - r[0][1]) < 45).map((r) => lead(r[6], r[0], Math.max(...data.streets[k].map((i) => data.roads[i].half_width))))).join(' ')} s.albedo = mix(s.albedo, vec3(.33, .32, .30) * (.8 + .3 * big), smoothstep(3.8, 3.6, e)); s.albedo = mix(s.albedo, vec3(.062, .063, .066) * (.8 + .4 * big), smoothstep(.1, -.1, e));`;
    const X0 = x0 - 560, Y0 = y0 - 600, X1 = x1 + 560, Y1 = y1 + 560; ground('yonder', G0.geo(all.sheet([X0, Y0, X1, Y1], 10, LOT - 0.03, (x, y) => !(x > x0 + 6 && x < x1 - 6 && y > y0 + 6 && y < y1 - 6), org)), frag); ground('beyond', G0.geo(all.sheet([X0 - 2500, Y0 - 2500, X1 + 2500, Y1 + 2500], 100, LOT - 1.2, (x, y) => !(x > X0 + 60 && x < X1 - 60 && y > Y0 + 60 && y < Y1 - 60), org)), YARD); }
  progress(0.5, '草木'); await pause(); const green = buildGreen(world, baker, { far: 700, trees: 260, hedges: [160, 420], matt: EVER }), parked = new Parked(world, org, 0), signals = new Signals(world, data, mat, org, (x, y) => streets.heightAt(x, y), 54);
  // young ginkgos, still yellow; zelkovas with their last leaves, rust and gold, thin enough to see the boughs
  const leaves = green.sprays.leaves, leaf = (name, o) => leafMaterial(name, leaves, o), uDull = { value: 0 }, dull = { uniforms: { uDull }, pars: 'uniform float uDull;', tone: ' alb = mix(alb, vec3(dot(alb, vec3(.35, .55, .1))) * vec3(.85, 1., .75), uDull);' }, GOLD = { tint: [8.6, 3.2, 0.60], tint2: [7.0, 2.6, 0.55], trans: 'mix(vec3(1.05, .72, .5), vec3(.4), uDull)', ...dull }, RUST = { tint: [4.6, 1.25, 0.42], tint2: [3.2, 0.95, 0.36], trans: 'mix(vec3(.9, .55, .35), vec3(.4), uDull)', ...dull }, tall = (n, s) => crownBall(11, n, s, 13).scale(1, 1.62, 1), fan = (n, s) => crownBall(23, n, s, 14).scale(1.12, 0.92, 1.12);
  // As in 丸の内, KeiPilot's cameras see yellow leaves nearly grey (next to so much of it a green light looked amber to it), and a lamp more than 40 degrees aside is dark to them
  { const setts = world.scene.children.find((m) => m.isMesh && m.material.name === 'setts'); /* before the stone setts at the foot of けやき坂 KeiPilot stood through a whole green (stop 80 %): its cameras see asphalt there */ const view = signals.view.bind(signals), e = F.uLodEgo.value; signals.view = (on) => { view(on); uDull.value = on && gap('leaves') ? 0.85 : 0; if (setts) setts.visible = !(on && gap('setts')); if (on && gap('aside')) for (const h of signals.heads) { const x = e.x + org[0] - h.s.head[0], y = org[1] - e.z - h.s.head[1]; if (x * Math.cos(h.s.yaw) + y * Math.sin(h.s.yaw) < 0.77 * Math.hypot(x, y)) signals.shown(h).forEach((m, i) => { if (i) m.visible = false; }); } }; }
  green.ginkgo = new Scatter(world, [{ to: 40, max: 40, geometry: tall(560, 0.26), material: leaf('ginkgo', GOLD), shadowGeometry: tall(240, 0.40) }, { to: 130, max: 90, geometry: tall(220, 0.42), material: leaf('ginkgo1', GOLD) }, { to: 800, max: 160, geometry: tall(76, 0.74), material: leaf('ginkgo2', GOLD), cast: false }]);
  green.zelkova = new Scatter(world, [{ to: 40, max: 40, geometry: fan(420, 0.15), material: leaf('zelkova', RUST), shadowGeometry: fan(220, 0.21) }, { to: 130, max: 90, geometry: fan(220, 0.22), material: leaf('zelkova1', RUST) }, { to: 800, max: 160, geometry: fan(90, 0.38), material: leaf('zelkova2', RUST), cast: false }]); green.all.push(green.ginkgo, green.zelkova);
shade(streets, data, org);
  const info = {}, api = { parked, signals, U: G.U, trees: [], bushes: [], info, mat, layout: null }; let done = false;
  const take = (m) => {
    if (m.type === 'mesh') { if (m.what === 'gutter') mesh(world, m.g, G.gutter, { shadow: false }); else if (m.what === 'covers') mesh(world, m.g, iron, { shadow: false }); else mesh(world, m.g, m.what === 'front' ? faces : m.what === 'office' ? offices : mat); }
    else if (m.type === 'layout') api.layout = { walls: m.walls, houses: m.houses }; else if (m.type === 'green') { for (const k in m.green) { const a = m.green[k]; for (let i = 0; i < a.length; i += 8) green[k].add(...a.subarray(i, i + 8)); } green.freeze(); green.ginkgo.freeze(); green.zelkova.freeze(); } else if (m.type === 'posts') api.bushes.push(...m.list.map(([x, y]) => ({ x: x - org[0], z: org[1] - y, r: 0.3 })));
    else if (m.type === 'tiles') for (const [k, t] of m.tiles) G.tiles.put(k, t); else if (m.type === 'open') { Object.assign(info, { ms: m.ms }, m.count); done = true; } };
  progress(0.75, '街並み'); while (!done) { if (inbox.fail) throw inbox.fail; while (inbox.list.length) take(inbox.list.shift()); await new Promise((r) => setTimeout(r, 4)); }
  api.focus = () => {}; api.ready = () => true; api.settle = async () => {}; api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const s of green.all) s.update(cam, ego, force); };
  /** The people on foot (walk.js says where; busy: 1 = an ordinary day): the traffic steps them, show() puts them on the screen. */
  api.crowd = (busy) => (seed) => { const posts = api.bushes.map((b) => [b.x + org[0], org[1] - b.z, 0.25]); return (api.folk = crowd(walkways(data, open.lanes, streets, posts, api.layout.houses), streets, { seed, busy, posts })); };
  api.show = async () => { api.people = new People(world, api.folk, org, (x, y) => streets.heightAt(x, y), { mix: { kimono: 0, suit: 1.4, trench: 1.2, coat: 1.5, office: 1.2, down: 1.2, parka: 1.1, jacket: 1.4, knit: 1.1, elder: 0.5 } }); await api.people.ready; };
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const moving = kitMaterial(Z, mat.uniforms.tAtlas.value, { dynamic: true }), make = (build) => { const K = new Kit(); build(K); const g = K.take(), b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; const m = mesh(world, g, moving, { shadow: false }); world.scene.remove(m); return m.geometry; };
  const shape = [['sedan', 'black', { taxi: true }], ['van', 'white'], ['sedan', 'black'], ['hatch', 'silver'], ['van', 'black'], ['hatch', 'navy', { taxi: true }], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), far = Array.from({ length: 24 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(shape[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); o.id0 = -1; return o; });
  /** The cars that have no model of their own just now (shown: ids that have one). */
  api.traffic = (rows, shown) => { const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; } for (const r of L) { let o = far.find((q) => q.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((q) => q.id0 === -1); o.id0 = r[0]; o.visible = true; o.children[0].geometry = shape[(r[0] * 7) % shape.length]; } o.position.set(r[1] - org[0], streets.heightAt(r[1], r[2]), org[1] - r[2]); { const [gx, gy] = streets.land.slope(r[1], r[2], 1.4); o.rotation.set(0, r[3], Math.atan(gx * Math.cos(r[3]) + gy * Math.sin(r[3])), 'YZX'); } if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  return api;
}

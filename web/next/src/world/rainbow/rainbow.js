// レインボーブリッジ (Tokyo), 5.5 km one way: out of the tunnel under the harbour on the 湾岸線, along its trench, up the ramp of the
// junction at 有明 to the 首都高 11号台場線, round the north of お台場, past the entrance of 台場, over the bay and down to 芝浦. The map
// gives the course of the road, PLATEAU's 3D city model its height, the towers and the cables and the houses on the shores, a driving
// video how the road looks before the bridge (scripts/rainbow_survey.py). The bridge itself is built anew here from the measures of
// the model (bridge.js), so are the roads of the junction (slabs.js); the inside of the tunnel is made up (tunnel.js).
import * as THREE from 'three';
import { TILE } from '../../engine/bake.js';
import { F, SWITCHES, makeMaterial, rollPrev, trackPrev } from '../../engine/core.js';
import { rng } from '../../physics/noise.js';
import { COLORS, car } from '../omori/cars.js';
import { plainCar } from '../bypass/things.js';
import { Scatter, scatterMaterial } from '../scatter.js';
import { Kit } from '../town/bricks.js';
import { flat } from '../town/ground.js';
import { kitMaterial, mesh, townTextures, wireMaterial } from '../town/kit.js';
import { Axis, hanging, ropes } from './bridge.js';
import { Faces, covers, dig, homes, loadBay, quay, shores, solids, yonder } from './data.js';
import { Deck, LAND, Shore } from './deck.js';
import { furniture, veil } from './furniture.js';
import { TEXTURES, concreteLook, groundLook, houseLook, roadLook, seaLook } from './looks.js';
import { CARRIER, printAtlas } from './print.js';
import { asphalt, bank, chunks, girder, joints, median, shape, wall, walls } from './slabs.js';
import { dim, tunnel } from './tunnel.js';

const pause = () => new Promise((r) => setTimeout(r)), BOX = [-1230, -1340, 2040, 1560];

export async function openBay() {
  SWITCHES.BAY = 1;      // the shadows of the long decks, and an open sky beyond the grid of the tunnel's light (glsl.js)
  const url = '../towns/town_rainbow_v1.json', json = fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); });
  const [data, bin] = await Promise.all([json, loadBay('../towns/rainbow_v1.bin')]), T = { data, cfg: data.cfg, origin: data.origin }, road = new Deck(T), C = covers(bin), B = data.bay;
  return { T, road, land: new Shore(road, C.at), bin, C, finish: B.finish, START: { down: B.start, up: B.start },
    /** The place on the left lane at s along the road: [lane, m along it]. */
    spot(s) { const L = data.lane_graph.lanes, [id, a, b] = B.lanes.find((q) => s < q[2] - 6) || B.lanes.at(-1); return [id, Math.max(2, (s - a) * L[id].len0 / (b - a))]; },
    /** The lanes KeiPilot drives: it keeps to the left one of two, the others change lanes and pass. */
    keepLeft(build, all) { const g = data.lane_graph, L = g.lanes; for (const l of all) L[l.id].len0 = l.len; const conns = g.conns.map((c, i) => ({ ...c, i })).filter((c) => L[c.to].index === 0 && L[c.from].index === 0), own = build({ ...data, lane_graph: { lanes: L.map((l) => ({ ...l, sib: [], links: [] })), conns: conns.map((c) => ({ ...c, yields: [] })) } }); own.graph.conns.forEach((c, k) => { c.twin = all.graph.conns[conns[k].i]; }); own.all = all; this.own = own; return own; },
    gates: { ...B.gates },      // where the other cars come in: the beginnings of the trench, of the entrance, of the other way and of the 湾岸線 towards us
    /** Behind us nobody comes out of the end of the tunnel while one can still see it. */
    tide(s) { const p = road.at(0), L = data.lane_graph.lanes; this.tube = this.tube || Object.keys(B.gates).filter((i) => Math.hypot(L[i].pts[0][0] - p.x, L[i].pts[0][1] - p.y) < 20); for (const i of this.tube) this.gates[i] = s < 330 ? 0 : B.gates[i]; },
    same(d) { return d && { ...d, lane: this.own.all[d.lane.id], conn: d.conn.twin }; } };
}

/** A round crown seen from far: a lumpy ball. */
function blob() { const g = new THREE.IcosahedronGeometry(1, 2), p = g.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), k = 1 + 0.16 * Math.sin(x * 5.1 + y * 3.7) * Math.cos(z * 4.3 - y * 2.9) + 0.08 * Math.sin(x * 11 + z * 9 + y * 13); p.setXYZ(i, x * k, y * k * 0.85, z * k); } g.computeVertexNormals(); return g; }

export async function buildBay({ world, road, baker, textures: X, progress = () => {}, bay }) {
  const { bin: B, C } = bay, U = TEXTURES(X), uLit = { value: 0 }, add = (g, m, o = {}, cull = true) => { if (!g) return null; const q = new THREE.Mesh(g, m); q.matrixAutoUpdate = false; q.frustumCulled = cull; return world.add(q, o); };
  // ------------------------------------------------------------------ the decks
  progress(0.05, '路面と壁'); await pause(); const S = road.strips, look = roadLook(road, U), sides = road.sides, by = Object.fromEntries(sides.map((q) => [q.name, q])), E = by.E, mouth = road.B.mouth; by.J.shut = 6; by.K.ends = by.K.len - 18; by.W.cut = [23.6, 30.4, 865.5, 876.5].map((m) => road.B.wcut + m); E.starts = by.J.starts = 6; by.J.ends = by.J.len - 6;
  for (const s of Object.values(S)) for (const [a, b] of chunks(s.s0, s.s1)) add(asphalt(road, s, a, b), look, { shadow: false }).userData.road = true; await pause(); for (const q of sides) for (const [a, b] of chunks(0, q.len)) add(asphalt(q, q.strips.main, a, b), look, { shadow: false }).userData.road = true; await pause();
  const pale = concreteLook(U, { name: 'barrier', tint: [0.50, 0.475, 0.42], joint: 10, streak: 0.5 }), grey = concreteLook(U, { name: 'girder', tint: [0.37, 0.375, 0.36], joint: 20, streak: 0.35 }), rough = concreteLook(U, { name: 'trench', tint: [0.43, 0.42, 0.385], joint: 12, streak: 0.6 });
  { const m = road.at(mouth); by.W.out = by.W.project(m.x, m.y, null, [0, 0])[0]; }
  for (const q of [road, ...sides]) { const W = walls(q), T = q.strips; for (const [a, b] of chunks(0, q.len)) { const G = shape(), H = shape(), D = shape();
    for (const w of W) { const p = Math.max(a, w.a), e = Math.min(b, w.b), left = w.side > 0; if (e <= p + 0.2) continue; wall(G, q, w, p, e); if (w.S !== T.main || q.name === 'J' || !(q === road ? p < road.free + 60 && (left || w.a > road.B.nose) : left || q.name === 'K')) continue;
      bank(D, q, w, q === road && left ? Math.max(p, mouth) : p, q === by.W ? Math.min(e, by.W.out) : e, !(q === road ? left : q === by.W ? w.a > by.W.cut[2] : q.name === 'K' && left)); }
    add(G.build(), pale); add(D.build(), rough); for (const s of Object.values(T)) { const p = Math.max(a, s.s0), e = Math.min(b, s.s1); if (e > p + 0.2 && s.z(e) > LAND + 0.6) girder(H, q, s, p, e); } add(H.build(), grey); } }
  // the ground between two roads that lie lower than the city: between the two ways of the 湾岸線, between it and our ramp until that is up on its deck, and beside the ramp that comes down from 台場
  { const G = shape(), n = road.B.nose, W = by.W, K = by.K, slot = (A, B2, a, b) => { const S2 = A.strips.main, gap = (s) => { const p = A.point(S2, s, -S2.r(s) - 0.4), q = B2.project(p[0], -p[2], null, [0, 0]); return [Math.max(0.1, q[1] - B2.left(q[0]) - 0.4), Math.min(0.4, B2.level(q[0]) + 0.4 - A.level(s))]; }; median(G, A, S2, a, b, (s) => gap(s)[0], (s) => gap(s)[1]); };
    median(G, road, S.main, mouth, n, road.fill); median(G, E, E.strips.main, 0, E.len, E.fill); slot(road, E, n + 6, n + 150); slot(K, W, 240, K.len - 1); add(G.build(), rough, { shadow: false }); }
  tunnel({ road, W: by.W, U, add, grey: rough }); dim(road);
  // ------------------------------------------------------------------ what stands on them, and the bridge
  progress(0.2, '橋を架ける'); await pause(); const Z = townTextures(baker, TILE), atlas = printAtlas(), mat = kitMaterial(Z, atlas), moving = kitMaterial(Z, atlas, { dynamic: true }), kits = new Map(), kit = (k) => { if (!kits.has(k)) kits.set(k, new Kit()); return kits.get(k); }, wires = []; let steel = null;
  const stuff = furniture(road, (s) => kit(`s${Math.floor(s / 240)}`)); for (const [k, K] of kits) if (k[0] === 's') K.at(0, 0, 0, 0); { const K = kit('joints'); for (const q of [road, ...sides]) joints(K, q); } hanging(kit, new Axis(road), wires);
  const box = (g) => { const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; g.p.forEach((v, i) => { b[i % 3] = Math.min(b[i % 3], v); b[3 + i % 3] = Math.max(b[3 + i % 3], v); }); g.box = b; return g; }; for (const [k, K] of kits) { const g = K.take(); if (g) { const m = mesh(world, box(g), mat, k === 'joints' ? { shadow: false } : {}); m.name = k; if (k === 'joints') steel = m; } }
  add(ropes(wires), wireMaterial(), { shadow: false }, false); { const g = new THREE.BufferGeometry(), n = stuff.nets; g.setAttribute('position', new THREE.Float32BufferAttribute(n.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(n.n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(n.u, 2)); g.setIndex(n.i); add(g, veil(), { shadow: false }, false); }
  // ------------------------------------------------------------------ the city and the bay
  progress(0.45, '岸と街並み'); await pause(); const put = (f, m, o) => { for (const g of f.build()) add(g, m, o); }, stone = concreteLook(U, { name: 'viaduct', tint: [0.36, 0.352, 0.33], joint: 12, deck: true }); { const f = new Faces(); solids(f, B.structP, B.structI); put(f, stone); } await pause();
  const houses = houseLook(uLit); { const f = new Faces(); solids(f, B.highP, B.highI, { apart: true }); homes(f, B); put(f, houses); } await pause(); const info = {}; { const f = new Faces(); const ways = [road, ...sides].flatMap((q) => Array.from({ length: Math.ceil(q.len / 20) }, (_, i) => { const p = q.at(i * 20); return [p.x, p.y]; })).filter(([x, y]) => x < BOX[0] + 60 || x > BOX[2] - 60 || y < BOX[1] + 60); info.yonder = yonder(f, B, BOX, (x, y) => ways.every(([a, b]) => Math.hypot(a - x, b - y) > 62)); put(f, houses, { shadow: false }); } await pause();
  const land = shores(B, BOX); { const f = new Faces(); quay(f, land, -2, LAND); put(f, stone, { shadow: false }); } dig(land, road.B.hole); add(flat(land, LAND, [0, 0]), groundLook(U, C), { shadow: false }, false);
  { const g = new THREE.PlaneGeometry(36000, 36000, 24, 24); g.rotateX(-Math.PI / 2); add(g, seaLook(U, [mouth, mouth + 510, road.free].map((s) => { const p = road.point(S.main, s, -15); return [p[0], p[2]]; })), { shadow: false }, false); }
  // ------------------------------------------------------------------ trees of the parks and of the two old forts
  progress(0.7, '公園の木'); await pause(); const leaf = scatterMaterial({ name: 'grove', frag: 'vec3 h = hash32(vec2(vSeed * 91., 4.)); float n = vnoise(vW.xz * 2.2 + vW.y * 1.7), m = vnoise(vW.xz * 7. + vW.y * 5.); s.albedo = mix(vec3(.045, .066, .024), vec3(.100, .098, .034), h.x * h.x) * (.45 + .9 * n) * (.7 + .6 * m); s.rough = .9; s.envK = .3; s.ao = smoothstep(-1.1, .7, N.y) * .7 + .3; s.N = normalize(N + (vec3(n, m, vnoise(vW.zy * 6.)) - .5) * 1.1);' }), wood = new Scatter(world, [{ to: 3200, max: 9000, geometry: blob(), material: leaf }], { maxCascade: 3 });
  { const r = rng(611), { w, h, x0, y1, cell } = B.cover, V = B.coverV; for (let j = 0; j < h; j += 3) for (let i = 0; i < w; i += 3) { const c = V[j * w + i], a = r(), b = r(), d = r(); if (!(c === 5 && a < 0.62) && !(c === 3 && a < 0.055)) continue; const x = x0 + (i + 3 * b) * cell, y = y1 - (j + 3 * d) * cell, s = 2.4 + 2.2 * r(); if (C.at(x, y) !== c) continue; wood.add(x, LAND + s * 0.9 + 1.2, -y, s, r() * 6.283, 0, 0, r()); } wood.freeze(); info.trees = wood.count; }
  // ------------------------------------------------------------------ the other cars far off: plain bodies
  const make = (build) => { const K = new Kit(); build(K); const m = mesh(world, box(K.take()), moving, { shadow: false }); world.scene.remove(m); return m.geometry; }, kinds = { hatch: [['van', 'white'], ['hatch', 'silver'], ['sedan', 'black', { taxi: true }], ['hatch', 'navy'], ['van', 'black'], ['sedan', 'silver'], ['hatch', 'white']].map((a) => make((K) => car(K, ...a))), kei: ['white', 'beige', 'silver'].map((c) => make((K) => car(K, 'kei', c))), truck: [[0.62, 0.62, 0.60], [0.03, 0.10, 0.30], [0.55, 0.56, 0.55], [0.10, 0.22, 0.16]].map((c) => make((K) => plainCar(K, c, 'truck'))) }; void COLORS;
  const far = Array.from({ length: 110 }, () => { const o = new THREE.Group(), m = new THREE.Mesh(kinds.hatch[0], moving); o.add(m); o.visible = false; m.frustumCulled = false; world.scene.add(o); o.updateMatrixWorld(true); trackPrev(o); world.cast(m, null, 2, 3); o.id0 = -1; o.hint = null; return o; });
  const kindOf = (r) => (r[4] > 5.8 ? 'truck' : r[4] < 3.5 ? 'kei' : 'hatch'), M4 = new THREE.Matrix4(), f = new THREE.Vector3(), l = new THREE.Vector3(), up = new THREE.Vector3(), q = [0, 0];
  const api = { U, joints: steel, trees: [], bushes: [], info, mat, kindOf, layout: null, wood, carrier: CARRIER };
  api.traffic = (rows, shown) => {
    const L = rows.filter((r) => !shown.has(r[0])).slice(0, far.length), ids = new Set(L.map((r) => r[0])); for (const o of far) if (!ids.has(o.id0)) { o.id0 = -1; o.visible = false; }
    for (const r of L) { let o = far.find((p) => p.id0 === r[0]); const fresh = !o; if (fresh) { o = far.find((p) => p.id0 === -1); o.id0 = r[0]; o.visible = true; o.hint = null; const g = kinds[kindOf(r)]; o.children[0].geometry = g[(r[0] * 7) % g.length]; world.pairs.find(([m]) => m === o.children[0])[1].geometry = o.children[0].geometry; }
      road.project(r[1], r[2], o.hint, q, r[3]); o.hint = q[0]; const y = road.design(0, 0, q[0], q[1]), c = Math.cos(r[3]), z = Math.sin(r[3]), k = road.grade(q[0]) * Math.cos(r[3] - road.at(q[0]).th); f.set(c, k, -z).normalize(); l.set(z, 0, c); up.crossVectors(l, f).normalize(); o.position.set(r[1], y, -r[2]); o.quaternion.setFromRotationMatrix(M4.makeBasis(f, up, l)); if (fresh) { o.updateMatrixWorld(true); rollPrev(o); } } };
  api.roll = () => { for (const o of far) if (o.visible) rollPrev(o); };
  api.update = (cam, ego, force) => { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); wood.update(cam, ego, force); const low = F.uSunDir.value.y; uLit.value = low < 0.16 ? 0.30 : 0; mat.uniforms.uDusk.value = low < 0.09 || F.uRain.value > 0.3 ? 1 : 0; };
  void makeMaterial; return api;
}

// いろは坂 (Nikko) in autumn: the real pair of one-way roads as one ring of 15.8 km. Down the First, 28 hairpin bends from
// 中禅寺湖 to 馬返し; up the Second, 20 of them to 明智平; through the 明智 tunnels and along the lake to the top again.
import * as THREE from 'three';
import { F } from '../../engine/core.js';
import { SPRAYS } from '../../engine/bake.js';
import { clamp, fbm2, noise2, rng, smooth } from '../../physics/noise.js';
import { barkMaterial, boulder, crown, fern, leafMaterial, sapling, trunk, tuft } from '../plants.js';
import { Scatter } from '../scatter.js';
import { stoneMaterial } from '../forest.js';
import { Pass } from './pass.js';
import { Land, loadGrids } from './land.js';
import { edges, landChunks, marginMesh, ringMesh, roadMesh, slices, wallMesh } from './ground.js';
import { TEXTURES, landLook, marginLook, roadLook, tone, wallLook } from './looks.js';
import { FIR, KINDS, bakeTrees, barkLook, fallLeaves, farTrees, foliage, leafSpray, limbs, sasaSpray } from './trees.js';
import { furniture } from './furniture.js';
import { darken, works } from './works.js';
import { BRIDGE, GALLERY, TUNNEL } from './pass.js';

const pause = () => new Promise((r) => setTimeout(r)), NEAR = 48, REAL = 135, FAR = 1050;      // m: fine trees, plain trees, pictures of them

export async function openPass() {
  const url = '../towns/town_irohazaka_v1.json', json = fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); });
  const [data, G] = await Promise.all([json, loadGrids('../towns/irohazaka_v1.bin')]), T = { data, cfg: data.cfg, origin: data.origin }, road = new Pass(T), land = new Land(road, G), { lanes: where, foot } = data.iroha;
  return { T, road, land, START: { down: 26, up: foot[1] + 60 },
    /** The place on the (left) lane at s along the ring: [lane, m along it]. */
    spot(s) { s = road.wrap(s); const L = data.lane_graph.lanes; let i = where.findIndex(([a, b], k) => L[k].index === 0 && s < b - 6); if (i < 0) { i = 0; s = 0; } const [a, b] = where[i]; return [i, Math.max(2, (s - a) * L[i].len0 / (b - a))]; },
    /** The lanes KeiPilot drives: it keeps to the left one of two, the others change lanes and pass. */
    keepLeft(build, all) { const g = data.lane_graph, L = g.lanes; for (const l of all) L[l.id].len0 = l.len; const conns = g.conns.map((c, i) => ({ ...c, i })).filter((c) => L[c.to].index === 0 && L[c.from].index === 0), own = build({ ...data, lane_graph: { lanes: L.map((l) => ({ ...l, sib: [], links: [] })), conns: conns.map((c) => ({ ...c, yields: [] })) } }); own.graph.conns.forEach((c, k) => { c.twin = all.graph.conns[conns[k].i]; }); own.all = all; this.own = own; return own; },
    /** A decision of its navigator in the lanes the others know. */
    same(d) { return d && { ...d, lane: this.own.all[d.lane.id], conn: d.conn.twin }; } };
}

/** Every tree of the mountainside: {x, y, z (three.js), sc, yaw, k, c (its colour), away, wide}. */
function plantAll(land, rnd) {
  const list = [], add = (x, y, sc, away, wide) => {
    const bare = land.shore(x, y); if (bare && (bare === 1 || rnd() < bare)) return; const z = land.open(x, y), e = 1.2, nz = 1 / Math.hypot((land.open(x + e, y) - land.open(x - e, y)) / (2 * e), (land.open(x, y + e) - land.open(x, y - e)) / (2 * e), 1); if (nz < 0.52 && rnd() < 0.85) return;
    const grove = fbm2(x * 0.011 + 50, y * 0.011, 3), h = clamp((z + 150) / 450, 0, 1), r = rnd(), firs = 0.05 + 0.30 * smooth(0.56, 0.72, fbm2(x * 0.009, y * 0.009 + 30, 3)), k = r < firs ? 3 : r < firs + (0.10 + 0.34 * h * smooth(0.35, 0.65, grove)) ? 2 : rnd() < 0.40 ? 0 : 1, s = sc * (0.68 + 0.50 * rnd()) * (k === 3 ? 1.05 : 1);
    list.push({ x, y: z - 0.15, z: -y, sc: s, yaw: rnd() * 6.283, k, c: k === 3 ? rnd() * 0.999 : k === 2 ? 0.34 + 0.24 * rnd() + (rnd() < 0.2 * h ? 0.36 : 0) : tone(z, rnd(), rnd(), grove), away, wide }); };
  // how far the road is, on 40 m squares (in steps of 40 m): dense planting where one can walk, larger and fewer trees beyond, none out of sight
  const C = 40, X0 = land.x0 - FAR, Y0 = land.y0 - FAR, cw = Math.ceil((land.x1 - land.x0 + 2 * FAR) / C), ch = Math.ceil((land.y1 - land.y0 + 2 * FAR) / C), far = new Uint8Array(cw * ch).fill(255), q = []; for (let s = 0; s < land.road.len; s += 10) { const p = land.road.at(s), k = Math.floor((p.y - Y0) / C) * cw + Math.floor((p.x - X0) / C); if (far[k]) { far[k] = 0; q.push(k); } } for (let i = 0; i < q.length; i++) { const k = q[i], x = k % cw, y = (k - x) / cw; if (far[k] > 30) continue; for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const X = x + a, Y = y + b, m = Y * cw + X; if (X < 0 || Y < 0 || X >= cw || Y >= ch || far[m] <= far[k] + 1) continue; far[m] = far[k] + 1; q.push(m); } } const reach = (x, y) => far[Math.floor((y - Y0) / C) * cw + Math.floor((x - X0) / C)], DENSE = 3;
  const g = 5.4; for (let y = land.y0 + 2; y < land.y1 - 2; y += g) for (let x = land.x0 + 2; x < land.x1 - 2; x += g) {
    if (reach(x, y) > DENSE) continue; const X = x + g * rnd(), Y = y + g * rnd(), a = land.away(X, Y); if (a < 1.6) continue; const near = a < 60, open = smooth(0.24, 0.46, fbm2(X * 0.03, Y * 0.03, 3)); if (rnd() > (near ? 0.76 : 0.80) * (0.45 + 0.55 * open)) continue; add(X, Y, a < 5 ? 0.62 + 0.4 * rnd() : near ? 1 : 1.12, a, false); }
  // the slopes round it, thinner and a little larger
  const b = 10.5, R = FAR - 120; for (let y = land.y0 - R; y < land.y1 + R; y += b) for (let x = land.x0 - R; x < land.x1 + R; x += b) { const X = x + b * rnd(), Y = y + b * rnd(), n = reach(X, Y); if (n <= DENSE || n > 24 || (land.inside(x, y) && reach(x, y) <= DENSE)) continue; if (rnd() > 0.86) continue; add(X, Y, 1.35, 99, true); }
  return list;
}

const TUNNEL_LIGHT = [0.62, 0.50, 0.36];        // the lamps' light on the walls (radiance of white): far more than real lamps give, a tenth of the shade outside
/** How much sky the crowns leave open, on a grid over the near map. */
function canopy(land, trees) {
  const cs = 4, W = Math.ceil((land.x1 - land.x0) / cs), H = Math.ceil((land.y1 - land.y0) / cs), den = new Float32Array(W * H), D = new Float32Array(W * H * 4), x0 = land.x0, z0 = -land.y1;
  for (const t of trees) { if (t.wide) continue; const R = (KINDS[t.k].fir ? 2.6 : KINDS[t.k].rx) * t.sc, i0 = Math.max(0, Math.floor((t.x - x0 - 2.4 * R) / cs)), i1 = Math.min(W - 1, Math.ceil((t.x - x0 + 2.4 * R) / cs)), j0 = Math.max(0, Math.floor((t.z - z0 - 2.4 * R) / cs)), j1 = Math.min(H - 1, Math.ceil((t.z - z0 + 2.4 * R) / cs)); for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) den[j * W + i] += 0.75 * Math.exp(-0.9 * ((x0 + (i + 0.5) * cs - t.x) ** 2 + (z0 + (j + 0.5) * cs - t.z) ** 2) / (R * R)); }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const o = (j * W + i) * 4, h = land.open(x0 + (i + 0.5) * cs, -(z0 + (j + 0.5) * cs)); D[o] = Math.max(0.24, Math.exp(-0.95 * den[j * W + i])); D[o + 1] = h / 100; D[o + 2] = (h + 14) / 100; D[o + 3] = 1; }
  darken(land.road, D, W, H, cs, x0, z0); F.uTunnel.value.set(...TUNNEL_LIGHT, 1);
  const t = new THREE.DataTexture(D, W, H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(x0, z0, 1 / (W * cs), 1 / (H * cs));
}

export async function buildPass({ world, road, terrain: land, baker, textures: X, progress = () => {} }) {
  const rnd = rng(7401), len = road.len, add = (g, m, o = {}, cull = false) => { const q = new THREE.Mesh(g, m); q.frustumCulled = cull; return world.add(q, o); };
  X.fallen = baker.tile('fallen'); const U = TEXTURES(X);
  progress(0.05, '路面と擁壁'); await pause();
  const E = road.guard = edges(road, land), M = [roadLook(road, U), marginLook(U), wallLook(U)], put3 = (g, m, o) => { if (!g) return null; g.computeBoundingSphere(); return add(g, m, o, true); }; for (const [a, b] of slices(road)) { put3(roadMesh(road, a, b), M[0], { shadow: false }).userData.road = true; put3(marginMesh(E, a, b), M[1], { shadow: false }); put3(wallMesh(E, a, b), M[2]); }
  const built = works({ world, road, land, U });
  progress(0.15, '山の斜面'); await pause();
  const hill = landLook(U), hillM = landLook(U, { mouths: land.mouths }), squares = []; for (const { g, fine, mouth } of landChunks(land)) { add(g, mouth ? hillM : hill, {}, true).userData.land = true; if (fine) squares.push({ g, fine, c: g.boundingSphere.center, k: 0 }); }
  progress(0.3, '遠くの山'); await pause();
  const range = landLook(U, { cut: false }); add(ringMesh(land.G.mid, land, 3), range, { shadow: false }); { const m = land.G.mid; add(ringMesh(land.G.far, { x0: m.x0, x1: m.x0 + (m.w - 1) * m.step, y1: m.y1, y0: m.y1 - (m.h - 1) * m.step }, 60), range, { shadow: false }); }

  // ------------------------------------------------------------------ sprays and trees
  progress(0.4, '紅葉の枝葉を焼き込み'); await pause();
  const r0 = rng(23), mean = [0.42, 0.40, 0.36], sprays = [baker.spray(leafSpray(r0, true), 1024, 1024, mean), baker.spray(leafSpray(r0, false), 1024, 1024, mean)]; await pause();
  const bough = baker.spray(SPRAYS.bough(r0), 512, 768, [0.035, 0.07, 0.02]), dead = baker.spray(SPRAYS.bough(r0, { sparse: 0.62 }), 256, 512, [0.06, 0.05, 0.03]), grass = baker.spray(SPRAYS.grass(r0), 512, 512, [0.08, 0.10, 0.03]), sasa = baker.spray(sasaSpray(r0), 512, 512, [0.07, 0.12, 0.03]), frond = baker.spray(SPRAYS.frond(r0), 256, 512, [0.055, 0.12, 0.022]); await pause();
  const atlas = bakeTrees(baker, sprays, bough, dead, X); progress(0.5, '木を植える'); await pause();
  const trees = plantAll(land, rnd); canopy(land, trees); await pause(); const woods = farTrees(world, atlas, trees, { from: REAL - 26, to: REAL, end: FAR });
  const line = []; for (let s = 0; s < len; s += 24) { const p = road.at(s); line.push(p.x, -p.y); } const scat = [], reach = (REAL + 60) ** 2, close = trees.filter((t) => { if (t.wide) return false; for (let i = 0; i < line.length; i += 2) if ((line[i] - t.x) ** 2 + (line[i + 1] - t.z) ** 2 < reach) return true; return false; }); KINDS.forEach((K, k) => {
    const fir = !!K.fir, t0 = fir ? trunk(1, 0.62, 20, 0) : limbs(k, 14, true), t1 = fir ? trunk(1, 0.62, 8, 1) : limbs(k, 6, false), c0 = fir ? crown(1, 0) : foliage(k, 760, 1.18), c1 = fir ? crown(1, 1) : foliage(k, 210, 2.05, 1), c2 = fir ? c1 : foliage(k, 64, 3.5, 1), stem = fir ? t1 : limbs(k, 5, 'stem'), spray = fir ? bough : sprays[k === 0 ? 0 : 1];
    if (fir) for (const g of [t0, t1, c0, c1]) g.scale(FIR, FIR, FIR);
    const bark = () => (fir ? barkMaterial(X.bark, X.moss) : barkLook(X, k)), leaf = (n) => (fir ? leafMaterial(n, bough, { tint: [0.62, 0.74, 0.70], tint2: [0.95, 0.95, 0.75], bend: '.0009 * P.y', trans: '.85', alt: dead }) : fallLeaves(n, spray));
    const S = new Scatter(world, [
      { to: NEAR, max: 700, fade: 10, parts: [{ geometry: t0, material: bark(), shadowGeometry: t1 }, { geometry: c0, material: leaf('leaves0'), shadowGeometry: c1 }] },
      { to: REAL, max: 3200, fade: 26, parts: [{ geometry: t1, material: bark(), shadowGeometry: stem, minCascade: 2 }, { geometry: c1, material: leaf('leaves1'), shadowGeometry: c2, minCascade: 2 }] }], {});
    for (const t of close) if (t.k === k) S.add(t.x, t.y, t.z, t.sc, t.yaw, (rnd() - 0.5) * 0.10, (rnd() - 0.5) * 0.10, t.c); scat.push(S);
  });
  progress(0.7, '笹と下草'); await pause();

  // ------------------------------------------------------------------ under the trees
  const sasaO = { tint: [0.80, 0.90, 0.80], tint2: [1.25, 1.10, 0.85], trans: '.8' }, sasaS = new Scatter(world, [{ to: 30, max: 5200, geometry: tuft(3, 5), material: leafMaterial('sasa', sasa, sasaO), maxCascade: 1 }, { to: 95, max: 15000, geometry: tuft(4, 2), material: leafMaterial('sasa1', sasa, sasaO), cast: false }], { maxCascade: 1 });
  const grassS = new Scatter(world, [{ to: 42, max: 4200, geometry: tuft(1), material: leafMaterial('grass', grass, { tint: [1.0, 0.92, 0.70], tint2: [1.75, 1.25, 0.85], trans: '.9' }), cast: false }]);
  const bushS = new Scatter(world, [{ to: 34, max: 700, geometry: sapling(1, 30), material: fallLeaves('bush', sprays[1]), maxCascade: 1 }, { to: 110, max: 3200, geometry: sapling(1, 12), material: fallLeaves('bush1', sprays[1]), cast: false }], { maxCascade: 1 });
  const fernS = new Scatter(world, [{ to: 34, max: 1800, geometry: fern(2, 11, 4), material: leafMaterial('fern', frond, { tint: [1.0, 0.85, 0.65], tint2: [2.2, 1.05, 0.6], trans: '1.1' }), cast: false }]);
  const rock = stoneMaterial(U), stoneS = new Scatter(world, [{ to: 30, max: 500, geometry: boulder(1, 4), material: rock(), shadowGeometry: boulder(1, 2) }, { to: 150, max: 2400, geometry: boulder(1, 2), material: rock(), minCascade: 1 }], {});
  const bushes = [], put = (S, X, Y, sc, sink = 0, lean = 0.12, seed = rnd()) => { const z = land.open(X, Y); if (S === bushS) bushes.push({ x: X, z: -Y, r: 0.5 * sc }); S.add(X, z - sink * sc, -Y, sc, rnd() * 6.283, (rnd() - 0.5) * lean, (rnd() - 0.5) * lean, seed); };
  for (let s = 0; s < len; s += 0.5) { const p = road.at(s), si = Math.sin(p.th), co = Math.cos(p.th); for (const q of [0, 1]) { const k = q ? 1 : -1, e0 = E[q][Math.round(s) % len]; if (e0.on === TUNNEL || e0.on === BRIDGE || e0.on === GALLERY) continue; const back = Math.max(0, e0.h) * 0.22, spot = (o) => { const d = k * (e0.e + o); return [p.x - si * d, p.y + co * d]; }, free = (o, m) => { const [X, Y] = spot(o), a = land.away(X, Y); return a > m + (a < 3 ? back : 0) ? [X, Y] : null; };
    for (let i = 0; i < 2; i++) { const u = back + 0.12 + 1.6 * rnd() ** 1.5, c = free(u, 0.05); if (c && rnd() < 0.7) put(grassS, ...c, 0.18 + 0.30 * rnd()); }
    for (let i = 0; i < 7; i++) { const u = back + 0.5 + 24 * rnd() ** 1.25, c = free(u, 0.45); if (c && rnd() < smooth(0.40, 0.58, fbm2(c[0] * 0.05 + 9, c[1] * 0.05, 3) + (e0.h > -0.2 ? 0.10 * Math.exp(-u / 6) : 0))) put(sasaS, ...c, 0.36 + 0.34 * rnd(), 0, 0.3); }
    if (rnd() < 0.30) { const c = free(back + 0.9 + 16 * rnd() ** 1.3, 0.8); if (c) put(bushS, ...c, 0.8 + 1.9 * rnd() ** 1.6, 0, 0.2, tone(land.open(...c), rnd(), rnd(), 0.5)); }
    if (rnd() < 0.30) { const c = free(back + 0.5 + 12 * rnd(), 0.4); if (c) put(fernS, ...c, 0.4 + 0.5 * rnd()); }
    if (rnd() < 0.05) { const c = free(back + 0.8 + 16 * rnd() ** 1.4, 0.6); if (c) put(stoneS, ...c, 0.12 + 0.8 * rnd() ** 3, 0.12, 0.6); }
  } }
  const all = [...scat, sasaS, grassS, bushS, fernS, stoneS]; all.forEach((S) => S.freeze());
  progress(0.88, 'ガードレールと標識'); await pause(); const info = { ...built, ...furniture({ world, road, land, E }) }; void noise2;
  return { U, trees: trees.filter((t) => t.away < 26).map((t) => ({ x: t.x, z: t.z, sc: 0.36 * t.sc })), bushes, edges: E, info: { trees: trees.length, near: close.length, ...info }, count: all.reduce((a, S) => a + (S.count || 0), 0), update(cam, ego, force) { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const q of squares) { const d = Math.min(q.c.distanceTo(cam), q.c.distanceTo(ego)), k = d > (q.k ? 160 : 175) ? 1 : 0; if (k !== q.k) { q.k = k; q.g.setIndex(q.fine[k]); } } for (const w of woods) { const b = w.geometry.boundingSphere, r = (FAR + b.radius) ** 2; w.visible = b.center.distanceToSquared(cam) < r || b.center.distanceToSquared(ego) < r; } for (const S of all) S.update(cam, ego, force); } };
}

// Headless (node) build check for KeiView modules — no GPU, no browser. Adapted from Sakuragaoka
// Station tools/check.mjs (MIT): stubbed DOM/canvas, builds the modules for a town, runs update()
// for a while and prints errors, triangles, meshes, materials and build time per module, and fails if a utility
// pole stands on the road surface.
//   node tools/check.mjs [--town 1000] [--tdir .towns] [module ...]   (default: every module in src/main.js order)
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const ti = argv.indexOf('--town'); const seed = ti >= 0 ? argv[ti + 1] : '1000';
const di = argv.indexOf('--tdir'); const tdir = di >= 0 ? argv[di + 1].replace(/[^\w.-]/g, '') : 'towns';
const names = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--town' && argv[i - 1] !== '--tdir');

// ---------------------------------------------------------------- DOM stubs (as upstream)
class Ctx2D {
  constructor(c) { this.canvas = c; this.font = '10px sans-serif'; }
  measureText(t) { const m = /(\d+(?:\.\d+)?)px/.exec(this.font); const s = m ? Number(m[1]) : 10; return { width: [...String(t)].length * s * 0.92, actualBoundingBoxAscent: s * 0.8, actualBoundingBoxDescent: s * 0.2 }; }
  createLinearGradient() { return { addColorStop() {} }; }
  createRadialGradient() { return { addColorStop() {} }; }
  createConicGradient() { return { addColorStop() {} }; }
  createPattern() { return {}; }
  getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h }; }
  createImageData(w, h) { return { data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h }; }
  putImageData() {} getTransform() { return { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 }; }
  isPointInPath() { return false; }
  getLineDash() { return []; }
}
const ctxProxy = (c) => new Proxy(new Ctx2D(c), { get(t, k) { if (k in t) return t[k]; return () => {}; }, set(t, k, v) { t[k] = v; return true; } });
class FakeCanvas {
  constructor() { this.width = 300; this.height = 150; this.style = {}; this._ctx = null; }
  getContext(type) { if (type !== '2d') return null; return this._ctx || (this._ctx = ctxProxy(this)); }
  toDataURL() { return 'data:,'; } addEventListener() {} removeEventListener() {}
}
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.document = {
  createElement: (t) => (t === 'canvas' ? new FakeCanvas() : { style: {}, addEventListener() {}, appendChild() {}, setAttribute() {} }),
  createElementNS: (ns, t) => (t === 'canvas' ? new FakeCanvas() : { style: {} }),
  fonts: { load: async () => [] }, body: { appendChild() {} }, addEventListener() {},
};
globalThis.Image = class { constructor() { this.width = 1; this.height = 1; } addEventListener() {} };
globalThis.HTMLCanvasElement = FakeCanvas; globalThis.OffscreenCanvas = FakeCanvas;
globalThis.requestAnimationFrame = (f) => setTimeout(() => f(Date.now()), 16);
globalThis.addEventListener = () => {};
globalThis.innerWidth = 1280; globalThis.innerHeight = 720; globalThis.devicePixelRatio = 1;
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
const quietWarn = console.warn; console.warn = (...a) => { const s = String(a[0]); if (!/ImageUtils|toNonIndexed/.test(s)) quietWarn(...a); };
const quietLog = console.log; const log = (...a) => quietLog(...a); console.log = (...a) => { const s = String(a[0]); if (!/ImageUtils|toNonIndexed/.test(s)) quietLog(...a); };

// ---------------------------------------------------------------- build
const imp = (p) => import(pathToFileURL(path.join(root, p)).href);
const THREE = await import('three');
const L = await imp('vendor/sakuragaoka/world/layout.js');
const { createContext } = await imp('vendor/sakuragaoka/core/ctx.js');
const { batchStatic } = await imp('vendor/sakuragaoka/core/batch2.js');
const { HILLS_MODULES, STATION_MODULES, prepareTown } = await imp('src/town.js');
const { farCut, isWide, WIDE_CELL } = await imp('src/wide.js');
// module order as in src/main.js (not imported: main.js needs a real browser)
const MODULES = JSON.parse(/export const MODULES = (\[[^\]]*\])/.exec(fs.readFileSync(path.join(root, 'src/main.js'), 'utf8'))[1].replace(/'/g, '"'));

const town = prepareTown(JSON.parse(fs.readFileSync(path.join(root, `${tdir}/town_${seed}.json`), 'utf8')));
L.configureWorld({ play: town.play, heightAt: town.heightAt, farTown: town.farTown, farSkip: town.farSkip });
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.1, 2500);
const audio = { start() {}, update() {}, loop: () => ({ setVolume() {}, setParam() {}, setPosition() {}, stop() {} }), play() {} };
const quality = { name: 'high', pixelRatio: 1, msaa: 4, shadowMap: 4096, shadowSize: 75, petals: 1 };
const ctx = createContext({ scene, camera, renderer: null, audio, quality, sunDir: new THREE.Vector3(...L.SUN_DIR).normalize() });
const { createSky } = await imp('vendor/sakuragaoka/core/sky.js');
ctx.sky = createSky(scene, ctx.sunDir, quality);
ctx.town = town;
ctx.wide = isWide(town);                                    // as src/main.js builds a real town

const triCount = (o) => { const g = o.geometry; if (!g || !g.attributes.position) return 0; return (g.index ? g.index.count / 3 : g.attributes.position.count / 3) * (o.isInstancedMesh ? o.count : 1); };
let failed = false, total = 0;
if (town.data.hills) {
  const { default: assert } = await import('node:assert/strict');
  const { createNavigator } = await imp('src/nav.js');
  const nav = createNavigator(town.data), start = nav.start();
  const [x, z] = town.P([start.x, start.y]);
  assert(town.onRoad(x, z) && town.gradeAngle(z) > 0, 'Hills must start on the uphill road');
  for (const [north, height] of town.data.hills.levels) {
    const [, Z] = town.P([0, north]);
    assert(Math.abs(town.elevation(Z) - height) < 1e-6);
    assert(Math.abs(town.gradeAngle(Z)) < 1e-6, 'level cross street');
  }
  for (const [east, turn] of [[-63, 'left'], [63, 'right']]) {
    assert(nav.setGoal([east, 12], () => {}));
    assert.equal(nav.nextDecision().turn, turn);
  }
  log('Hills: uphill start, level junctions and both routes at the T OK');
  if (town.data.hills.homes) {
    const original = JSON.parse(fs.readFileSync(path.join(root, tdir, 'town_hills.json'), 'utf8'));
    for (const key of ['origin', 'roads', 'junctions', 'surfaces', 'walk', 'stop_signs', 'markings']) {
      assert.deepEqual(town.data[key], original[key], 'Hills 2 must preserve ' + key);
    }
    const types = new Set(town.buildings.map((b) => b.home || 'terrace'));
    for (const type of ['terrace', 'garden', 'carport', 'drive', 'timber', 'cottage']) assert(types.has(type), type);
    for (const b of town.buildings) {
      assert(b.w > 0 && b.l > 0 && b.h > 0);
      if (b.home === 'drive' || b.home === 'carport') assert(b.setback >= 5.3 && b.w >= 4.5);   // room for the car, and no slab of a house
    }
  }
}
log(`town ${seed}: ${town.data.summary}  (surface grid ${town.grid.ok ? 'rasterised' : 'stubbed: no canvas in node'})`);
if (town.data.station) {
  const { default: assert } = await import('node:assert/strict');
  const { createNavigator, buildLanes } = await imp('src/nav.js');
  const lanes = buildLanes(town.data), nav = createNavigator(town.data, lanes);
  const { entry, goal, busy } = town.data.station;
  const { createTraffic } = await imp('src/traffic.js');
  const west = nav.start();
  const westLane = nav.planner.snap([west.x, west.y])[0].lane;
  assert.equal(nav.setGoal(goal).lane, westLane.id);
  assert(Math.abs(nav.goalInfo().left - 64.76) < .01);
  const south = lanes.find(lane => lane.id === entry.lane);
  const southStart = nav.reset(south, entry.s);
  nav.setGoal(goal);
  const decision = nav.nextDecision();
  assert.equal(decision.lane.id, south.id);
  assert.equal(decision.turn, 'left');
  assert.equal(decision.junction, 3);
  assert(town.stopSigns.some(sign => sign.lane === south.id));
  assert(Math.abs(nav.goalInfo().left - 184.51) < .01);
  for (const [start, count, expected] of [[west, busy.westCars, 19], [southStart, busy.cars, 21]]) {
    const traffic = createTraffic(town.data, lanes, {count, seed:7, walkerCount:busy.walkers, bikes:busy.bikes});
    traffic.reset({...start, v:0});
    assert.deepEqual([traffic.n, traffic.peds, traffic.bikes], [expected, 40, 16]);
  }
}
if (town.data.scenic) {
  const { default: assert } = await import('node:assert/strict');
  const { createNavigator, buildLanes } = await imp('src/nav.js');
  const { lanePoint } = await imp('src/lanes.js');
  const lanes = buildLanes(town.data);
  const start = createNavigator(town.data, lanes).start();
  assert.equal(lanes.length, 2);
  assert(town.hasGrade);
  const [x0,y0] = lanePoint(lanes[0], 12);
  assert(Math.hypot(start.x-x0,start.y-y0) < .01, 'northbound start at 12 m');
  for (const [north,height] of town.data.scenic.levels) {
    assert(Math.abs(town.elevation(town.P([0,north])[1]) - height) < 1e-6);
  }
  for (const lane of lanes) for (let s=12; s<lane.len-12; s+=2) {
    const [x,z] = town.P(lanePoint(lane, s));
    assert(town.onRoad(x,z), 'route outside the road');
    assert(Math.abs(Math.tan(town.gradeAngle(z))) < .10, 'grade over 10%');
  }
}
const modules = town.data.station ? [...STATION_MODULES, 'actors'] : town.data.scenic ? ['scenic'] : town.data.hills?.homes ? [...HILLS_MODULES, 'actors', 'homes'] : town.data.hills ? HILLS_MODULES : MODULES;
for (const name of names.length ? names : modules) {
  const before = new Set(); scene.traverse(o => before.add(o));
  const upd0 = ctx._updates.length, t0 = Date.now();
  let err = null;
  try { const mod = await imp(`src/world/${name}.js`); await mod.build(ctx); } catch (e) { err = e; failed = true; }
  const ms = Date.now() - t0;
  let tris = 0, meshes = 0, nan = 0; const mats = new Set();
  scene.updateMatrixWorld(true);
  scene.traverse(o => {
    if (before.has(o) || !(o.isMesh || o.isLine || o.isPoints)) return;
    meshes++; tris += triCount(o); (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m && mats.add(m));
    const a = o.geometry?.attributes?.position?.array; if (a) for (let i = 0; i < a.length; i += 97) if (!Number.isFinite(a[i])) { nan++; break; }
  });
  let updErr = null;
  try { for (let i = 0, t = 0; i < 300; i++, t += 1 / 30) for (const f of ctx._updates.slice(upd0)) f(1 / 30, t); } catch (e) { updErr = e; failed = true; }
  total += tris;
  log(`${err || updErr ? 'FAIL' : 'ok  '} ${name.padEnd(10)} ${String(ms).padStart(5)} ms  ${String(Math.round(tris)).padStart(8)} tris  ${String(meshes).padStart(4)} meshes  ${String(mats.size).padStart(3)} mats${nan ? `  NaN in ${nan} meshes!` : ''}`);
  if (err) log('   build error:', err.stack.split('\n').slice(0, 6).join('\n   '));
  if (updErr) log('   update error:', updErr.stack.split('\n').slice(0, 6).join('\n   '));
  if (nan) failed = true;
}
if (ctx.services.homes && !ctx.services.actors) log('Hills 2: homes built without the actors module, no parked cars to check');
else if (ctx.services.homes) {
  const { default: assert } = await import('node:assert/strict');
  const { parked, bicycles } = ctx.services.homes;
  assert(parked.length && bicycles.length, 'Hills 2 needs parked cars and bicycles');
  const boxes = [];
  for (const group of [...parked, ...bicycles]) {
    group.traverse((o) => { if (o.isMesh) assert.equal(o.userData.semClass, 11, 'parked vehicle label'); });
    const box = new THREE.Box3().setFromObject(group, true);
    const { min, max } = box;
    for (const x of [min.x, max.x]) for (const z of [min.z, max.z]) {
      assert(!town.onRoad(x, z), 'parked vehicle extends onto the road');
    }
    assert(!boxes.some((other) => box.intersectsBox(other)), 'parked vehicles overlap');
    boxes.push(box);
    // ... nor into what else stands on its lot (walls, posts, the house's fittings): boxes more than 3 cm into each other
    for (const part of group.parent.children) {
      if (part === group || parked.includes(part) || bicycles.includes(part)) continue;
      const other = new THREE.Box3().setFromObject(part, true);
      if (other.isEmpty() || other.max.y < min.y + .15) continue;        // the pad, its lines, the wheel stops
      const cut = box.clone().intersect(other).getSize(new THREE.Vector3());
      assert(Math.min(cut.x, cut.y, cut.z) <= .03, 'a parked vehicle stands in another part of its lot');
    }
  }
  log(`Hills 2: ${parked.length} parked cars, ${bicycles.length} bicycles, labels and clearance OK`);
}
try { const b = batchStatic(ctx.staticRoot, { mat: ctx.mat, ...(ctx.wide ? { farCell: WIDE_CELL } : {}) }); log(`batch: ${b.sources} static meshes -> ${b.merged}`); } catch (e) { failed = true; log('batch error:', e.stack.split('\n').slice(0, 4).join('\n  ')); }
log(`total ${Math.round(total)} tris, colliders ${ctx.physics.count}`);
// a real town's houses lie in meshes a view can leave out (src/wide.js): what is as wide as the town is drawn whole every time
if (ctx.wide) {
  let all = 0;
  ctx.staticRoot.traverse((m) => { if (m.isMesh && !m.isInstancedMesh) all += (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3; });
  const cells = farCut(ctx.staticRoot).items.reduce((n, { m }) => n + (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3, 0);
  log(`wide town: ${Math.round(all)} static tris, ${(100 * cells / all).toFixed(1)} % of them in meshes up to 500 m wide`);
  if (cells < 0.85 * all) failed = true;
}
// utility poles (KeiView's own, src/world/poles.js) stand off the road surface, also beside KeiSim's ramps
if (ctx.services.poles) {
  const bad = ctx.services.poles.poles.filter((p) => town.onRoad(p.x, p.z));
  log(`poles on the road surface: ${bad.length}${bad.length ? ` (${bad.map((p) => p.id).join(', ')})` : ''}`);
  if (bad.length) failed = true;
}
log(failed ? 'RESULT: FAIL' : 'RESULT: OK');
process.exit(failed ? 1 : 0);

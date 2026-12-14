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
globalThis.Path2D = class {};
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
const { HILLS_MODULES, NEON_MODULES, NEON_TOWN, prepareTown } = await imp('src/town.js');
// module order as in src/main.js (not imported: main.js needs a real browser)
const MODULES = JSON.parse(/export const MODULES = (\[[^\]]*\])/.exec(fs.readFileSync(path.join(root, 'src/main.js'), 'utf8'))[1].replace(/'/g, '"'));

const townID = seed === 'neon' ? NEON_TOWN : seed;
const town = prepareTown(JSON.parse(fs.readFileSync(path.join(root, `${tdir}/town_${townID}.json`), 'utf8')));
L.configureWorld({ play: town.play, heightAt: town.heightAt, farTown: town.farTown, farSkip: town.farSkip });
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.1, 2500);
const audio = { start() {}, update() {}, loop: () => ({ setVolume() {}, setParam() {}, setPosition() {}, stop() {} }), play() {} };
const quality = { name: 'high', pixelRatio: 1, msaa: 4, shadowMap: 4096, shadowSize: 75, petals: 1 };
const ctx = createContext({ scene, camera, renderer: null, audio, quality, sunDir: new THREE.Vector3(...L.SUN_DIR).normalize() });
const { createSky } = await imp('vendor/sakuragaoka/core/sky.js');
ctx.sky = createSky(scene, ctx.sunDir, quality);
ctx.town = town;
if (seed === 'neon') {
  const { createRenderPipeline } = await imp('vendor/sakuragaoka/core/renderer.js');
  // Includes a stop at the entrance to a 229 m lane. Reaching a goal does
  // not itself imply that the model's 50 m route preview ended there.
  const { checkStops } = await imp('tools/nav_check.mjs');
  const stops = checkStops(town.data, 8, 2);
  if (stops.failures.length || stops.worstPtsM > .05 || stops.worstGoalM > .05)
    throw new Error('Stop preview disagrees with navigation: ' + JSON.stringify(stops));
  log('neon: destination preview',stops.arrived,'stops, max error',stops.worstPtsM.toFixed(3),'m');
  ctx.neon = { wet: true, walk:true, traffic: false, pipeline: createRenderPipeline(null, quality) };
}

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
const modules = seed === 'neon' ? NEON_MODULES : town.data.scenic ? ['scenic'] : town.data.hills?.homes ? [...HILLS_MODULES, 'actors', 'homes'] : town.data.hills ? HILLS_MODULES : MODULES;
for (const name of names.length ? names : modules) {
  const before = new Set(); scene.traverse(o => before.add(o));
  const upd0 = ctx._updates.length, t0 = Date.now();
  const colliderStart = ctx.physics.items.length;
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
  if (name === 'roaddeco' && !err && town.data.lane_graph) {
    // Compare the rendered speed quads with the exported driving paths, independently of road widths.
    const { measure, projectOn } = await imp('src/lanes.js');
    const pos = scene.getObjectByName('road-markings')?.geometry.getAttribute('position');
    const numbers = [];
    for (let i = 0; i < (pos?.count ?? 0); i += 4) {
      const q = [0, 1, 2, 3].map(j => [pos.getX(i+j), pos.getZ(i+j)]);
      if (Math.abs(Math.hypot(q[3][0]-q[0][0], q[3][1]-q[0][1]) - 4.5) > .01) continue;
      numbers.push({ q, centre: [(q[0][0]+q[2][0])/2, (q[0][1]+q[2][1])/2] });
    }
    const roads = new Set(town.roads.filter(r => r.len > 45).map(r => r.id));
    const lanes = town.data.lane_graph.lanes.filter(l => l.kind === 'road' && l.index === 0 && roads.has(l.road));
    const bad = lanes.filter(l => {
      const lane = measure({ pts: l.pts.map(town.P) });
      return !numbers.some(({ q, centre }) => {
        const { s, lat } = projectOn(lane, centre);
        // Lane and road arc lengths differ on curves. Check centring, all four corners and travel direction.
        return Math.abs(s - 14.5) < 1 && Math.abs(lat) < .05 &&
          q.every(p => Math.abs(projectOn(lane, p).lat) < l.width / 2) &&
          projectOn(lane, q[3]).s > projectOn(lane, q[0]).s;
      });
    });
    if (bad.length || numbers.length !== lanes.length) failed = true;
    log('roaddeco: speed markings', numbers.length, 'expected', lanes.length, 'misaligned lanes', bad.map(l => l.id));
  }
  if (name === 'neon' && !err) {
    // This headless build has no canvas raster. Probe the road centre, both
    // edges and sidewalks against *new* building and viaduct footprints.
    const added = new Set(ctx.physics.items.slice(colliderStart)), blocked = new Set();
    for (const r of town.roads) for (let s = 0; s <= r.len; s += .5) {
      const { x, z, nx, nz } = r.at(s);
      for (const side of [-1, 1]) for (const w of [0, r.hw-.08, (r.hw+r.wo)/2, r.wo-.23]) {
        const u = x + nx*side*w, v = z + nz*side*w;
        for (const item of ctx.physics._query(u,v,.01)) {
          if (!added.has(item)) continue;
          if (item.type === 'cyl') {
            if (w > r.hw && item.r < .5) continue; // streetlights beside the kerb
            if (Math.hypot(u-item.cx,v-item.cz) > item.r) continue;
          } else {
            const [dx,dz] = ctx.physics._local(item,u,v);
            if (Math.abs(dx) >= item.hw || Math.abs(dz) >= item.hd) continue;
          }
          blocked.add(r.id);
        }
      }
    }
    if (blocked.size) failed = true;
    log('neon: blocked roads / sidewalks', [...blocked]);
    const {tour,blocks} = ctx.neon;
    const hits = new Set();
    let maxTurn=0, maxTilt=0;
    let [, ,lastYaw,lastPitch]=tour.pose(-.25*tour.duration/tour.length);
    const [ox,oz] = town.junctions[12].p;
    // Traverse the full camera rail in 25 cm increments, including the
    // ascending turns, testing real collider heights rather than the 2-D map.
    for(let s=0; s<tour.length; s+=.25) {
      const [x,z,yaw,pitch,y]=tour.pose(s*tour.duration/tour.length);
      maxTurn=Math.max(maxTurn,Math.abs(THREE.MathUtils.euclideanModulo(yaw-lastYaw+180,360)-180));
      maxTilt=Math.max(maxTilt,Math.abs(pitch-lastPitch));
      lastYaw=yaw; lastPitch=pitch;
      for(const item of ctx.physics._query(x,z,.16)) {
        if(y>item.y1+.16 || y<item.y0-.16) continue;
        const [u,v]=item.type==='cyl' ? [x-item.cx,z-item.cz] : ctx.physics._local(item,x,z);
        if(item.type==='cyl' ? Math.hypot(u,v)>item.r+.16 : Math.abs(u)>item.hw+.16 || Math.abs(v)>item.hd+.16) continue;
        hits.add([Math.round(item.cx-ox),Math.round(item.cz-oz),Math.round(item.y1)].join('/'));
      }
    }
    log('neon: tour', Math.round(tour.length), 'm, hit boxes', [...hits]);
    if (!(maxTurn<3 && maxTilt<1.5)) failed=true;
    log('neon: peak yaw / pitch change per 25 cm',maxTurn.toFixed(2),maxTilt.toFixed(2),'degrees');
    if(hits.size || town.views.length!==10 || !blocks.levels.every(n=>n>0)) failed=true;
    const road=town.roads[30];
    for(const p of ctx.neon.guests) {
      if(town.onRoad(p.x,p.z)) throw new Error('Diner on road '+road.id);
    }
    log('neon: diners clear of traffic',ctx.neon.guests.length);
    log('neon: infill lots',blocks.lots,'cells by level',blocks.levels);
  }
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
try { const b = batchStatic(ctx.staticRoot, { mat: ctx.mat }); log(`batch: ${b.sources} static meshes -> ${b.merged}`); } catch (e) { failed = true; log('batch error:', e.stack.split('\n').slice(0, 4).join('\n  ')); }
log(`total ${Math.round(total)} tris, colliders ${ctx.physics.count}`);
// utility poles (KeiView's own, src/world/poles.js) stand off the road surface, also beside KeiSim's ramps
if (ctx.services.poles) {
  const bad = ctx.services.poles.poles.filter((p) => town.onRoad(p.x, p.z));
  log(`poles on the road surface: ${bad.length}${bad.length ? ` (${bad.map((p) => p.id).join(', ')})` : ''}`);
  if (bad.length) failed = true;
}
log(failed ? 'RESULT: FAIL' : 'RESULT: OK');
process.exit(failed ? 1 : 0);

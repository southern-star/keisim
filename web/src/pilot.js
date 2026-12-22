// KeiPilot in the browser (index.html?pilot=1): KeiSim's closed loop, with the town drawn by KeiView. Ten times a
// second the car camera is rendered at the model's 320x160 exactly as in ego mode (src/ego.js), the driving model
// (scripts/export_onnx.py -> models/keipilot.onnx, run by onnxruntime-web on WebGPU or WASM in a worker,
// src/infer_worker.js; ?infer=main: on the page's main thread as before) plans a path and a
// target speed from that frame, and the car follows the plan with KeiSim's controllers and vehicle model
// (keisim/control.py, keisim/vehicle.py) behind the two safety layers of keipilot/agent.py. The route and the
// model's route inputs (next turn, target point) come from src/nav.js; route-input models (the ONNX has a 'route'
// input, navigation P3) also get the route ahead and the distance to the destination, and stop there (src/nav.js
// routeInput, setGoal with stop; the destination stays once the car stands at it). Signals switch with KeiSim's timing (split
// phases, or two-phase signals with right turns that wait for oncoming gaps in the two-phase towns); other cars
// (src/traffic.js) drive around the town unless switched off (?traffic=0, the HUD button or T, remembered).
// Towns with 片側2車線 roads and ramps (KeiSim's lane graph, src/lanes.js): the route changes lanes for its next turn,
// the left turn at a junction with a ramp goes by the ramp, and the drive starts before a ramp (?ramp=N: which one,
// ?ramp=-1: the usual start); the other cars change lanes and take the ramps too.
// Multi-camera models (index.html?pilot=mc, models/keipilot_mc.onnx, whose image input scripts/export_onnx.py names
// 'imgs'): the model sees KeiSim's wide_narrow rig as KeiView draws it for training (src/rig.js), a cylindrical 180 deg
// wide camera stitched from three pinhole faces and a 50 deg narrow one, both 320x160, while the main view stays the
// 100 deg car camera of ?pilot=1. Models with the yield head also get keipilot/agent.py's YieldHold, set as in the
// multi-camera evaluations.
// Over the main view, the model's plan is drawn as a band of the car's width (1.85 m), as long as the car gets in
// 3 s with that plan, cyan while the car drives by the model's own target speed and red while a safety layer holds
// the target lower (?overlay=swept: also the ground the car's body passes over in those 3 s; ?overlay=line: the
// path as a line, as before the band). The geometry is src/overlay.js.
// At the right edge, above the model's views: the controls the car is given, a steering wheel (virtual: turned as a
// small car's would be for that steer), bars for the throttle and the brake, and the brake's last 20 s as a graph.
// ?recon=oracle (multi-camera only; src/recon.js, loaded only then): a second view at the lower left, the town put
// together in 3D from the model's two input images and their depth, drawn from behind and above the car (ReconView).
// ?recon=model: the same from the model's own depth output (then the default model is models/keipilot_mc_depth.onnx).
// &fill=oracle (with ?recon; src/fill.js, loaded only then; docs/recon_fill.md): what that view leaves dark is filled in
// from the town itself, drawn from the view's camera with the model frame (development and measurements).
// &fill=model: filled in by a small model of its own (models/reconfill_gen.onnx, or &fillmodel=; WebGPU only), a second
// session in the driving model's worker, or with &fillworker=own in a worker of its own.
// &layout=split: the main view from the same camera behind the car, with the car's body, beside the reconstruction;
// the model's frames are drawn as before (the body is hidden and the camera back in the car while they are drawn).
// Keys: ← ↑ → turn at the next junction, Space pause, R back to the start, T other cars (or the buttons).
import * as THREE from 'three';
import { buildLanes, createNavigator, routeFeatures } from './nav.js';
import { createNavMap } from './navmap.js';
import { bandEdges, densify, locate, splitAt, sweptHulls } from './overlay.js';
import { CROSS_RATE } from './pedestrians.js';
import { makeRemap, rigShots, shotPose } from './rig.js';
import { createTraffic } from './traffic.js';

const ORT_VERSION = '1.20.1';
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
// keisim CameraConfig: 0.6 m ahead of the car centre, 1.55 m up, pitched 8 deg down, 100 deg wide, 320x160
const CAM = { ahead: 0.6, height: 1.55, pitch: 8 * Math.PI / 180, hfov: 100 * Math.PI / 180, W: 320, H: 160 };
const VFOV = 2 * Math.atan(Math.tan(CAM.hfov / 2) * CAM.H / CAM.W) * 180 / Math.PI;
const DT = 0.05, CONTROL_EVERY = 2, CONTROL_DT = DT * CONTROL_EVERY;   // keisim EnvConfig: 20 Hz physics, 10 Hz control
const ROUTE_DEVIATION = 6.0, BLOCKED_TIMEOUT = 90.0;                    // keisim EnvConfig terminations
const TURN_JA = { left: '左折', straight: '直進', right: '右折' };
// light classes of the model's tl_probs: 4 (up to mc15), or 5 with round 15's visible-only labels (index 4: red with a
// lit right arrow; "none" is then also a light the cameras do not show)
const TL_NAMES = ['赤', '黄', '青', 'なし', '赤＋右矢印'];
const TL_CSS = ['#ff5a4e', '#ffc93c', '#4fd18b', '#c8c6d0', '#4fd18b'];
// keisim/config.py SEM_COLORS (BGR there) as RGB
const SEM_RGB = [[70, 130, 180], [128, 64, 128], [255, 255, 255], [244, 35, 232], [152, 251, 152], [70, 70, 70],
  [107, 142, 35], [153, 153, 153], [255, 0, 0], [255, 220, 0], [0, 255, 0], [0, 0, 142], [220, 20, 60]];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ------------------------------------------------------------------ model inputs (keipilot/model.py)
function condFeatures(cmd, tp) {
  const d = Math.hypot(tp[0], tp[1]);
  return Float32Array.from([cmd === 0 ? 1 : 0, cmd === 1 ? 1 : 0, cmd === 2 ? 1 : 0, clamp(tp[0] / 40, -3, 3),
    clamp(tp[1] / 40, -3, 3), Math.log1p(d) / 4, Math.atan2(tp[1], tp[0]) / 3.1416]);
}
function speedFeatures(v) {
  v = clamp(v, 0, 20);
  return Float32Array.from([v / 10, (v / 10) ** 2, Math.log1p(v) / 2.5]);
}
// memory-input models (the ONNX has a 'stand' input): metres driven since the car last stood, counted every control
// step as keipilot/data.py stand_update does (0 while standing, saturating at STAND_CAP)
const STAND_V = 0.05, STAND_CAP = 10;
function standFeatures(m) {
  m = clamp(m, 0, 10);
  return Float32Array.from([m / 10, Math.exp(-m / 1.5), Math.exp(-m / 5)]);
}

// ------------------------------------------------------------------ vehicle and controllers (keisim)
const VEH = { L: 2.7, LF: 1.35, LR: 1.35, MAX_STEER: 0.6, STEER_TAU: 0.12, A_MAX: 3.5, B_MAX: 8.0, LENGTH: 4.5, WIDTH: 1.85 };
const maxAccel = (v) => VEH.A_MAX * Math.max(0.25, 1 - v / 25);
const resistance = (v) => (v > 0.05 ? 0.12 : 0) + 0.02 * v + 0.0015 * v * v;
// the HUD's steering wheel (not KeiSim's): full steer turns it this far, 2.5 turns lock to lock as in a small car
const WHEEL_LOCK = 450;
const LOG_S = 20, LOG_N = Math.round(LOG_S / CONTROL_DT);     // the HUD's brake graph: the last 20 s of control steps

/** keisim EgoVehicle.step: kinematic bicycle with steering lag and a simple powertrain. */
function stepVehicle(car, [steer, throttle, brake], dt) {
  car.steer += (steer * VEH.MAX_STEER - car.steer) * Math.min(1, dt / VEH.STEER_TAU);
  const a = throttle * maxAccel(car.v) - brake * VEH.B_MAX - resistance(car.v);
  const v = Math.max(0, car.v + a * dt), vm = 0.5 * (car.v + v);
  const beta = Math.atan(VEH.LR / (VEH.LF + VEH.LR) * Math.tan(car.steer));
  car.x += vm * Math.cos(car.yaw + beta) * dt;
  car.y += vm * Math.sin(car.yaw + beta) * dt;
  car.yaw += vm / VEH.LR * Math.sin(beta) * dt;
  car.v = v;
}

/** keisim PurePursuit; path: ego-frame points of the car centre. */
function purePursuit(path, v) {
  const ld = clamp(3.5 + 0.45 * v, 3.5, 11);
  let ax = 0, ay = 0, da = 0, tx = null, ty = 0;
  for (const [px, py] of path) {
    const bx = px + VEH.LR, by = py;                       // reference: rear axle
    if (bx <= 0) continue;                                 // behind it (the plan is a few frames old)
    const db = Math.hypot(bx, by);
    if (db >= ld) {
      const t = clamp((ld - da) / Math.max(db - da, 1e-6), 0, 1);
      tx = ax + (bx - ax) * t; ty = ay + (by - ay) * t;
      break;
    }
    ax = bx; ay = by; da = db;
  }
  if (tx === null) { tx = ax; ty = ay; }
  const curv = 2 * ty / Math.max(tx * tx + ty * ty, 1e-3);
  return clamp(Math.atan(curv * VEH.L) / VEH.MAX_STEER, -1, 1);
}

/** keisim SpeedController: inverse-dynamics feed-forward + PI feedback. Returns [throttle, brake]. */
function createSpeedController() {
  let i = 0;
  return {
    reset() { i = 0; },
    control(target, v, dt) {
      let aDes;
      if (target < 0.05) {
        i = 0;
        if (v < 0.3) return [0, 1];
        aDes = -Math.min(6.5, Math.max(4, 2 * v));
      } else {
        const e = target - v;
        i = clamp(i + e * dt, -2, 2);
        aDes = clamp((e > 0 ? 1.5 : 3.0) * e + 0.3 * i, -6.5, 2.5);
      }
      const need = aDes + resistance(v);
      return need >= 0 ? [clamp(need / maxAccel(v), 0, 1), 0] : [0, clamp(-need / VEH.B_MAX, 0, 1)];
    },
  };
}

/** Where the car goes if it follows a plan for T s: the controllers and the vehicle model above on a copy of the
 *  car {x, y, yaw, v, steer}, the path (KeiSim points [[x, y], ...]) and the target speed fixed, no new model frames.
 *  Returns the poses [[x, y, yaw], ...] every dt and the distance driven: the band's length (?overlay) and the
 *  ground the body passes over. */
export function rollout(car, path, target, T = 3.0, dt = DT) {
  const c = { x: car.x, y: car.y, yaw: car.yaw, v: car.v, steer: car.steer }, speed = createSpeedController();
  const poses = [[c.x, c.y, c.yaw]];
  let dist = 0;
  for (let k = Math.round(T / dt); k > 0; k--) {
    const co = Math.cos(c.yaw), si = Math.sin(c.yaw), x0 = c.x, y0 = c.y;
    const ego = path.map(([x, y]) => [co * (x - x0) + si * (y - y0), -si * (x - x0) + co * (y - y0)]);
    stepVehicle(c, [purePursuit(ego, c.v), ...speed.control(target, c.v, dt)], dt);
    dist += Math.hypot(c.x - x0, c.y - y0);
    poses.push([c.x, c.y, c.yaw]);
  }
  return { poses, dist };
}

/** keipilot/agent.py BrakeHold (no throttle burst right after firm braking) and RedHold. start: RedHold(start=True)
 *  (evaluate.py --start_hold, the camera rigs' standard since 12-03): while standing on a confident red/yellow reading,
 *  any target is held, not only a creep; red with a right arrow (class 4) counts as red unless the car turns right. */
function createSafety({ start = false } = {}) {
  let left = 0, cap = null;
  return {
    reset() { left = 0; cap = null; },
    apply(raw, v, dt, tl, cmd) {
      if (raw < v - 1.5) { left = 1.5; cap = cap === null ? raw : Math.min(cap, raw); }
      else if (left > 0) { left -= dt; cap += 0.5 * dt; }
      let t = raw;
      if (left <= 0) cap = null; else t = Math.min(raw, cap);
      let stopP = tl[0] + tl[1];
      if (start && tl.length > 4 && cmd !== 2) stopP += tl[4];
      if (v < 1.0 && (start || raw < 1.0) && stopP >= 0.8) t = 0;     // RedHold, judged on the model's own target
      return t;
    },
  };
}

/** keipilot/agent.py YieldHold as the multi-camera models are evaluated (--yield_hold 4 1 3.5 4 0.5 0.5 10): while the
 *  car is slow and the model's yield head reads a car with priority arriving within `on` s, the target is held at 0
 *  until that arrival plus `margin` s. A hold starts only while the model itself slows or stands, where its light head
 *  sees no light, within `afterM` m of the last stand (moving off after a 止まれ or a give-way stop). */
function createYieldHold({ on = 4, margin = 1, v = 3.5, stand = 4, brake = 0.5, noneP = 0.5, afterM = 10 } = {}) {
  let t = 0, until = -1, stood = 0;
  return {
    reset() { t = 0; until = -1; stood = 0; },
    holding: () => t < until,
    apply(raw, speed, tta, dt, tl, standM) {
      t += dt;
      stood = speed < 0.1 ? stood + dt : 0;
      if (speed < v && tta < on) {
        const end = t + Math.max(tta, 0) + margin;
        if (t < until) until = Math.min(until, end);
        else if (stood <= stand && raw < Math.max(speed - brake, brake) && tl[3] >= noneP && standM < afterM) until = end;
      }
      return t < until ? 0 : raw;
    },
  };
}

// ------------------------------------------------------------------ loading
async function fetchModel(url, progress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const total = Number(res.headers.get('Content-Length')) || 0;
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    progress(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

/** A hardware WebGPU adapter, or null. Software ones (SwiftShader) are skipped: WASM is far faster than those. */
async function gpuAdapter() {
  if (!navigator.gpu) return null;
  for (const opt of [{ powerPreference: 'high-performance' }, {}, { powerPreference: 'low-power' }]) {
    try {
      const a = await navigator.gpu.requestAdapter(opt);
      const info = (a && a.info) || {};
      if (a && !a.isFallbackAdapter && !info.isFallbackAdapter && !/swiftshader/i.test(`${info.vendor} ${info.architecture}`)) return a;
    } catch (e) { /* try the next preference */ }
  }
  return null;
}

/** The model in a worker (src/infer_worker.js), off the main thread: {backend, adapter, inputNames, outputNames,
 *  run(feeds)} with feeds {name: {data: Float32Array, dims}} (the buffers are handed over) and outputs {name: {data}}. */
function workerSession(ort, gpu, force, bytes) {
  return new Promise((resolve, reject) => {
    let w;
    try { w = new Worker(new URL('./infer_worker.js', import.meta.url), { type: 'module' }); } catch (e) { reject(e); return; }
    const pending = new Map();
    let next = 0;
    const fail = (e) => { clearTimeout(timer); w.terminate(); reject(e); };
    const timer = setTimeout(() => fail(new Error('the worker did not start the model')), 120000);
    w.onerror = (e) => fail(new Error(e.message || 'worker error'));
    w.onmessage = ({ data: m }) => {
      if (m.type === 'ready') {
        clearTimeout(timer);
        resolve({ backend: m.backend, adapter: m.adapter, inputNames: m.inputNames, outputNames: m.outputNames, where: 'worker',
          run: (feeds, key) => new Promise((res, rej) => {
            const id = next++;
            pending.set(id, { res, rej });
            w.postMessage(key ? { type: 'run', id, feeds, key } : { type: 'run', id, feeds }, Object.values(feeds).map((f) => f.data.buffer));
          }),
          // a second model in the same worker (src/fill.js): its runs are run(feeds, key)
          load: (key, model) => new Promise((res, rej) => {
            const id = next++;
            pending.set(id, { res, rej });
            w.postMessage({ type: 'load', id, key, bytes: model });
          }) });
      } else if (m.id === undefined) fail(new Error(m.message));
      else {
        const p = pending.get(m.id);
        pending.delete(m.id);
        if (p) { if (m.type === 'out') p.res(m.out); else if (m.type === 'loaded') p.res(m); else p.rej(new Error(m.message)); }
      }
    };
    w.postMessage({ type: 'init', ort, gpu, force, bytes });
  });
}

/** The model on the main thread (?infer=main, or browsers without the worker): the same interface. */
async function mainSession(ortDir, gpu, adapter, bytes) {
  const ort = await import(`${ortDir}${gpu ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'}`);
  ort.env.wasm.wasmPaths = ortDir;
  if (adapter) ort.env.webgpu.adapter = adapter;
  if (!gpu) ort.env.wasm.proxy = true;                      // CPU inference in a worker, off the render loop
  for (const ep of gpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try {
      const s = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      const extra = new Map();                               // more sessions (src/fill.js): then one run at a time
      let chain = Promise.resolve();
      return { backend: ep, adapter: ep === 'webgpu' && adapter && adapter.info ? `${adapter.info.vendor} ${adapter.info.architecture}`.trim() : '',
        inputNames: s.inputNames, outputNames: s.outputNames, where: 'main',
        run: (feeds, key) => {
          const t = {};
          for (const [k, f] of Object.entries(feeds)) t[k] = new ort.Tensor('float32', f.data, f.dims);
          if (!extra.size) return s.run(t);
          const job = chain.then(() => (key ? extra.get(key) : s).run(t));
          chain = job.catch(() => {});
          return job;
        },
        load: async (key, model) => {
          const s2 = await ort.InferenceSession.create(model, { executionProviders: [ep] });
          extra.set(key, s2);
          return { inputNames: s2.inputNames, outputNames: s2.outputNames };
        } };
    } catch (e) { console.warn(`[pilot] ${ep} unavailable`, e); }
  }
  throw new Error('推論エンジンを起動できませんでした');
}

export async function installPilot({ ctx, scene, renderer, camera, sunDir, modelPipeline, mainSize, renderMain, needBuffer, params, status, progress = () => {} }) {
  const T = ctx.town;
  const lanes = buildLanes(T.data);
  const nav = createNavigator(T.data, lanes);
  const entry = params.get('stationRoute') === 'entry' && T.data.station?.entry;
  const entryLane = entry && lanes.find(l => l.id === entry.lane);
  // surrounding traffic (src/traffic.js): on by default, off with ?traffic=0 or the HUD button / T (the choice is
  // remembered in this browser); ?cars=N cars; ?bikes=N bicycles per road km (src/bicycles.js; none without it);
  // ?parked=N parked cars per km of the kerbs they may stand at (src/parked.js; none without it; they go with the cars);
  // ?sweep=0: the cars do not place their body along a sharp turn (src/traffic.js leader; on by default); ?axles=0: the
  // cars' bodies turn about their centre on the path (axlesPose); ?boxfix=0: a car standing past its stop line does not
  // count as inside the junction; ?bikedefer=0: a car in a junction and a rider crossing its way wait for each other's
  // future as before (deferred, bicycles.js TURN_AHEAD) (all three on by default)
  const roadKm = lanes.reduce((a, l) => a + l.len, 0) / 1000;
  const crossArg = params.get('cross'), crossX = crossArg !== null && crossArg !== '' && Number(crossArg) >= 0 ? Math.min(Number(crossArg), 10) : null;
  const stationTraffic = T.data.station?.[params.get('crowd') === 'busy' ? 'busy' : 'quiet'];
  const stationCars = (!entryLane && stationTraffic?.westCars) || stationTraffic?.cars;
  const traffic = createTraffic(T.data, lanes, { count: Number(params.get('cars')) || stationCars || Math.min(40, Math.round(roadKm * 12)), seed: 7,
    bikes: Math.max(0, Math.min(Number(params.get('bikes') ?? stationTraffic?.bikes) || 0, 30)),
    walkerCount: stationTraffic?.walkers,
    parked: Math.max(0, Math.min(Number(params.get('parked')) || 0, 20)), sweep: params.get('sweep') !== '0',
    axles: params.get('axles') !== '0', boxFix: params.get('boxfix') !== '0', bikeDefer: params.get('bikedefer') !== '0',
    peds: params.get('peds') !== '0',                        // ?peds=0: nobody on the sidewalks (towns with walkways)
    // ?cross=X: people walk over the road away from a zebra X times as often as by default (0: nobody does, 0.5: half)
    ...(crossX === null ? {} : { crossRate: CROSS_RATE * crossX }) });
  const drawActors = () => ctx.services.actors.update(traffic.drawList(car.x, car.y), traffic.pedList(car.x, car.y), traffic.bikeList(car.x, car.y));
  const TRAFFIC_KEY = 'keipilot.traffic';
  let stored = null;
  try { stored = localStorage.getItem(TRAFFIC_KEY); } catch (e) { /* storage blocked: default on */ }
  let trafficOn = (params.get('traffic') ?? stored) !== '0';
  const want = params.get('ep');                            // force 'wasm' or 'webgpu'
  // ?ort=node_modules/onnxruntime-web/dist/: onnxruntime-web from this site instead of the CDN (offline tests,
  // tools/pilot_check.mjs --ort); a relative path only, never another origin
  const ortDir = params.get('ort');
  const ORT = ortDir && /^[\w-]+(\/[\w.-]+)*\/$/.test(ortDir) && !ortDir.includes('..') ? new URL(ortDir, location.href).href : ORT_URL;
  const adapter = want === 'wasm' ? null : await gpuAdapter();
  const gpu = want === 'webgpu' || !!adapter;
  const MB = (n) => (n / 1e6).toFixed(0);
  const mc = params.get('pilot') === 'mc';                  // the multi-camera demo
  // Resolve ReconView before choosing the model: Hills needs no depth weights even with ?recon=model.
  let reconMode = ['oracle', 'model'].includes(params.get('recon')) ? params.get('recon') : null;
  if (reconMode && T.hasGrade) {
    console.warn('[pilot] ?recon is not available on graded roads: it assumes level ground');
    reconMode = null;
  }
  const bytes = await fetchModel(params.get('model') || (mc ? (reconMode === 'model' ? 'models/keipilot_mc_depth.onnx' : 'models/keipilot_mc.onnx') : 'models/keipilot.onnx'),
    (got, total) => { status(`運転モデルを読み込み中… ${MB(got)}${total >= got ? ` / ${MB(total)}` : ''} MB`); if (total) progress(0.9 * got / total); });
  status('運転モデルを準備中…');
  // the model runs in a worker unless ?infer=main or the worker cannot start it
  const session = (params.get('infer') !== 'main' && await workerSession(ORT, gpu, want === 'webgpu', bytes)
    .catch((e) => { console.warn('[pilot] no inference worker, the model runs on the main thread', e); return null; }))
    || await mainSession(ORT, gpu, adapter, bytes);
  const backend = session.backend;
  const useStand = session.inputNames.includes('stand');
  const useRoute = session.inputNames.includes('route');   // route-input models: the route ahead, and a destination they stop at
  // camera-rig models: what the rig draws for each model frame (src/rig.js), one image per camera
  const rig = session.inputNames.includes('imgs') ? rigShots(params.get('rig') || 'wide_narrow') : null;
  const K = rig ? rig.length : 1;
  const yieldHold = session.outputNames.includes('yield_tta') ? createYieldHold() : null;

  // ---------------------------------------------------------------- page elements
  // ?overlay=band (the default): the model's plan as a band of the car's width; swept: also the ground the car's
  // body passes over; line: the path as a line, as before the band (drawOverlay below)
  const OVERLAYS = ['line', 'band', 'swept'];
  let overlayMode = OVERLAYS.includes(params.get('overlay')) ? params.get('overlay') : 'band';
  const LEGEND = { line: 'ピンク: モデルが描いた走行経路　水色: ナビの経路',
    band: '水色の帯: モデルの計画（3 秒先まで）　赤: 安全層が減速　緑: ナビの経路',
    swept: '水色の帯: モデルの計画（3 秒先まで）　赤: 安全層が減速<br>橙: その 3 秒に車体が通る範囲　緑: ナビの経路' };
  const overlay = document.createElement('canvas');
  overlay.id = 'pilot-overlay';
  document.body.appendChild(overlay);
  const o2d = overlay.getContext('2d');
  const hud = document.createElement('div');
  hud.id = 'pilot-hud';
  hud.innerHTML = `<div><b>KeiPilot</b> <span class="cams">${rig ? 'Mc · 広角 180° + 望遠 50°' : '単眼 100°'}</span> <span class="ep" data-k="ep"></span></div>
    <div class="switch"><span data-k="switch"></span><a href="${document.getElementById('tonext')?.href || './next/'}">KeiSim Nextで走る →</a></div>
    <div>速度 <b data-k="v">0</b> km/h　目標 <b data-k="t">–</b> km/h <span class="hold" data-k="hold"></span></div>
    <div class="signal">信号 <b data-k="tl">–</b> <span data-k="tlp"></span></div>
    <div>次の交差点 <b data-k="cmd">–</b> <span data-k="dist"></span></div>
    <div class="lc" data-k="lc"></div>
    <div class="goal" data-k="goal"></div>
    <div class="btns"><button data-turn="left">← 左折</button><button data-turn="straight">↑ 直進</button><button data-turn="right">右折 →</button><button data-act="pause">一時停止</button><button data-act="reset">最初から</button><button data-act="traffic">周りの車</button></div>
    <div class="traffic" data-k="traffic"></div>
    <div class="msg" data-k="msg"></div>
    <div class="keys"><span data-k="legend">${LEGEND[overlayMode]}</span><br>キー ← ↑ →: 次の交差点で曲がる方向 · Space: 一時停止 · R: 最初から · T: 周りの車 · 左下の地図: 目的地</div>`;
  document.body.appendChild(hud);
  const el = {};
  for (const e of hud.querySelectorAll('[data-k]')) el[e.dataset.k] = e;
  // the other demo (single camera <-> multi-camera) with the same town, if this site has its model
  if (!T.data.hills) {
    const other = new URL(location.href);
    other.searchParams.set('pilot', rig ? '1' : 'mc');
    other.searchParams.delete('model');
    fetch(rig ? 'models/keipilot.onnx' : 'models/keipilot_mc.onnx', { method: 'HEAD' }).then((r) => {
      if (r.ok) el.switch.innerHTML = `<a href="${other.href}">${rig ? '単眼 100° 版で走る' : 'マルチカメラ（Mc）版で走る'} →</a>　`;
    }).catch(() => {});
  }
  const side = document.createElement('div');
  side.id = 'pilot-side';
  const CAMS_JA = { wide: '広角 180°（円筒）', narrow: '望遠 50°' };
  const names = rig ? rig.map((r) => CAMS_JA[r.cam.name] || r.cam.name) : null;
  side.innerHTML = !rig
    ? '<figure><canvas width="320" height="160"></canvas><figcaption>モデルへの入力 320×160</figcaption></figure>' +
      '<figure><canvas width="80" height="40"></canvas><figcaption>モデルの領域分割</figcaption></figure>'
    : names.map((n) => `<figure><canvas width="320" height="160"></canvas><figcaption>${n} 320×160</figcaption></figure>`).join('') +
      names.map((n) => `<figure><canvas width="80" height="40"></canvas><figcaption>${n}の領域分割</figcaption></figure>`).join('');
  if (rig) side.classList.add('rig');
  if (T.data.hills) {
    // Keep the navigation, both camera views and pause available while driving.
    // Only the presentation changes. Both cameras and inference run in either view.
    const details = document.createElement('button');
    details.setAttribute('aria-controls', 'pilot-hud pilot-side');
    const expand = (open) => {
      document.body.classList.toggle('hills-compact', !open);
      details.setAttribute('aria-expanded', String(open));
      details.textContent = open ? '詳細を閉じる' : '運転の詳細';
    };
    expand(false);
    details.addEventListener('click', () => expand(details.getAttribute('aria-expanded') !== 'true'));
    hud.querySelector('.btns').appendChild(details);
    for (const c of [...side.children].slice(K)) c.classList.add('segmentation');
  }
  document.body.appendChild(side);
  // the controls the car is given (action: steer, throttle, brake) at the right edge, above the model's views: a
  // steering wheel turned as a car's would be and two bars for the pedals
  const ctl = document.createElement('div');
  ctl.id = 'pilot-ctl';
  ctl.innerHTML = `<figure class="graph" title="ブレーキの指示の推移（0.1 秒ごと、町の時間で直近 ${LOG_S} 秒、縦の線は 5 秒ごと）。右端が今です">
      <canvas data-c="graph"></canvas><figcaption>ブレーキの推移 ${LOG_S} 秒<span>最大 <b data-c="brkMax">0%</b></span></figcaption></figure>
    <div class="ctls"><figure class="steer" title="ステアの指示（左右とも最大 ${(VEH.MAX_STEER * 180 / Math.PI).toFixed(0)}° のタイヤ角に対する割合）。ハンドルは仮想で、最大で ${WHEEL_LOCK}° 回します">
      <svg viewBox="-50 -50 100 100" aria-hidden="true"><g data-c="wheel">
        <circle r="41" fill="none" stroke="#e8e9f2" stroke-width="8"/>
        <path d="M-37 4 L-11 1 M11 1 L37 4 M0 10 V37" stroke="#c9cbe0" stroke-width="8" stroke-linecap="round"/>
        <circle r="12" fill="#c9cbe0"/><circle r="5" fill="#2a2d3e"/>
        <rect x="-3.5" y="-46" width="7" height="10" rx="1.5" fill="#ff4fd8"/></g></svg>
      <figcaption>ステア <b data-c="steer">0%</b></figcaption></figure>
    <figure class="pedal thr" title="アクセルの指示（0〜100%）"><div class="track"><div class="fill" data-c="thrBar"></div></div><figcaption>アクセル<br><b data-c="thr">0%</b></figcaption></figure>
    <figure class="pedal brk" title="ブレーキの指示（0〜100%、100% で ${VEH.B_MAX} m/s² の減速）"><div class="track"><div class="fill" data-c="brkBar"></div></div><figcaption>ブレーキ<br><b data-c="brk">0%</b></figcaption></figure></div>`;
  document.body.appendChild(ctl);
  const ce = {};
  for (const e of ctl.querySelectorAll('[data-c]')) ce[e.dataset.c] = e;
  // the brake command of every control step (town time), the last LOG_S s, for the panel's graph
  const brakeLog = new Float32Array(LOG_N);
  let logN = 0, logHead = 0, logDirty = true;
  function logCtl() {
    brakeLog[logHead] = action[2];
    logHead = (logHead + 1) % LOG_N; logN = Math.min(logN + 1, LOG_N); logDirty = true;
  }
  const loggedBrake = () => Array.from({ length: logN }, (_, j) => brakeLog[(logHead - logN + j + LOG_N) % LOG_N]);   // oldest first
  // just above the model's views, however high the window's layout makes them
  const placeCtl = () => { ctl.style.bottom = `${Math.max(12, innerHeight - side.getBoundingClientRect().top + 10)}px`; };
  new ResizeObserver(placeCtl).observe(side);
  addEventListener('resize', placeCtl);
  const canvases = [...side.querySelectorAll('canvas')];
  const ins = canvases.slice(0, K).map((c) => { const g = c.getContext('2d'); return { g, img: g.createImageData(CAM.W, CAM.H) }; });
  const segs = canvases.slice(K).map((c) => { const g = c.getContext('2d'); return { g, img: g.createImageData(80, 40) }; });

  // ---------------------------------------------------------------- state
  const car = { x: 0, y: 0, yaw: 0, v: 0, steer: 0 };
  const speedCtl = createSpeedController(), safety = createSafety({ start: !!rig && params.get('starthold') !== '0' });
  let plan = null, action = [0, 0, 1], tick = 0, acc = 0, stillT = 0, gen = 0, standM = STAND_CAP;
  let busy = false, sinceModel = CONTROL_DT, paused = false, inferMs = 0, nInfer = 0, captureMs = 0, captured = null, msg = '', msgT = 0, deviation = 0, resets = 0;

  // lane graph towns with ramps: start before one (keisim route.ramp_route), unless ?ramp=-1
  const rampStart = nav.ramps && Number(params.get('ramp') ?? 0) >= 0 ? Number(params.get('ramp') ?? 0) : null;
  function reset(why) {
    const p = entryLane ? nav.reset(entryLane, entry.s) : nav.start(rampStart);
    Object.assign(car, { x: p.x, y: p.y, yaw: p.yaw, v: 0, steer: 0 });
    plan = null; action = [0, 0, 1]; tick = 0; acc = 0; stillT = 0; gen++; standM = STAND_CAP;
    logN = 0; logHead = 0; logDirty = true;
    speedCtl.reset(); safety.reset();
    if (yieldHold) yieldHold.reset();
    if (trafficOn) traffic.reset(car);
    if (recon) recon.reset();
    if (why) { resets++; flash(`${why} — 最初から走り直します`); console.warn(`[pilot] ${why}`); }
  }
  function flash(text) { msg = text; msgT = 4; }
  // the destination (src/nav.js setGoal): a click on the town map (src/navmap.js), or ?goal=x,y (KeiSim metres).
  // Route-input models stop there; one that drives GOAL.PAST m past it gets the way back to it (again).
  // The Hills town menu keeps the last successful pick even after arrival or a rejected click.
  // Only a new destination or an explicit clear on the map changes it.
  let picked = null;
  function goTo(xy, again = false) {
    const over = () => { if (!goTo(xy, true)) flash('目的地を通り過ぎました'); };
    const onArrive = () => flash(!useRoute && T.data.station ? '目的地点を通過しました' : '目的地に着きました');
    if (!nav.setGoal(xy, onArrive, { stop: useRoute, onOvershoot: over })) {
      if (!again) flash('そこへ行ける道がありません');
      return false;
    }
    picked = [xy[0], xy[1]];
    const gi = nav.goalInfo();
    const what = gi && gi.left != null ? `目的地まで ${gi.left.toFixed(0)} m の道を選びました` : '目的地を決めました';
    flash(again ? `目的地を通り過ぎました — もう一度、${what}` : what);
    return true;
  }
  const navMap = createNavMap(lanes, { onPick: goTo, onClear: () => { picked = null; if (nav.goalInfo()) { nav.clearGoal(); flash('目的地を消しました'); } } });
  document.body.appendChild(navMap.el);
  function ask(turn) {
    if (!nav.request(turn)) flash(`次の交差点は${TURN_JA[turn]}できません`);
  }
  function togglePause() { paused = !paused; }
  function setTraffic(on) {
    trafficOn = on;
    try { localStorage.setItem(TRAFFIC_KEY, on ? '1' : '0'); } catch (e) { /* not remembered */ }
    if (on) traffic.reset(car);
    if (ctx.services.actors) { if (on) drawActors(); else ctx.services.actors.update([], []); }
  }

  addEventListener('keydown', (e) => {
    const turn = { ArrowLeft: 'left', ArrowUp: 'straight', ArrowRight: 'right' }[e.code];
    if (turn) { ask(turn); e.preventDefault(); }
    else if (e.code === 'Space') { togglePause(); e.preventDefault(); }
    else if (e.code === 'KeyR') reset();
    else if (e.code === 'KeyT') setTraffic(!trafficOn);
  });
  hud.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.turn) ask(b.dataset.turn);
    else if (b.dataset.act === 'pause') togglePause();
    else if (b.dataset.act === 'reset') reset();
    else if (b.dataset.act === 'traffic') setTraffic(!trafficOn);
    b.blur();
  });

  // ---------------------------------------------------------------- camera
  function placeCamera() {
    const c = Math.cos(car.yaw), s = Math.sin(car.yaw);
    const [X, Z] = T.P([car.x + c * CAM.ahead, car.y + s * CAM.ahead]);
    const fx = c * Math.cos(CAM.pitch), fy = s * Math.cos(CAM.pitch), fz = -Math.sin(CAM.pitch);
    camera.fov = VFOV; camera.aspect = CAM.W / CAM.H; camera.near = 0.1; camera.far = 2500;
    camera.updateProjectionMatrix();
    camera.position.set(X, CAM.height, Z);
    camera.up.set(0, 1, 0);
    camera.lookAt(X + fx, CAM.height + fz, Z - fy);
    alignWithRoad(Z);
    ctx.player.position.set(X, T.elevation(Z), Z);
  }

  // Rotate all faces of the wide camera together, including their up vectors.
  // Tilting each face about its own right axis would leave seams in the panorama.
  const east = new THREE.Vector3(1, 0, 0);
  function alignWithRoad(z) {
    if (T.hasGrade) {
      camera.position.y += T.elevation(z);
      camera.rotateOnWorldAxis(east, T.gradeAngle(z));
    }
    camera.updateMatrixWorld();
  }

  // ---------------------------------------------------------------- closed loop
  /** The plan's path (ego frame of the pose its frame was taken at) in the car's current ego frame. */
  function egoPath(p) {
    const c0 = Math.cos(p.pose.yaw), s0 = Math.sin(p.pose.yaw), c = Math.cos(car.yaw), s = Math.sin(car.yaw);
    const out = [];
    for (let i = 0; i < p.path.length; i += 2) {
      const wx = p.pose.x + c0 * p.path[i] - s0 * p.path[i + 1] - car.x, wy = p.pose.y + s0 * p.path[i] + c0 * p.path[i + 1] - car.y;
      out.push([c * wx + s * wy, -s * wx + c * wy]);
    }
    return out;
  }

  function controlStep() {
    standM = car.v < STAND_V ? 0 : Math.min(standM + car.v * CONTROL_DT, STAND_CAP);
    if (!plan) { action = [0, 0, 1]; return; }
    plan.target = safety.apply(plan.raw, car.v, CONTROL_DT, plan.tl, plan.inp.cmd);
    if (yieldHold && plan.tta !== undefined) plan.target = Math.min(plan.target, yieldHold.apply(plan.raw, car.v, plan.tta, CONTROL_DT, plan.tl, standM));
    plan.held = plan.target < plan.raw - 1e-3;              // a safety layer holds the target below the model's own (the band turns red)
    action = [purePursuit(egoPath(plan), car.v), ...speedCtl.control(plan.target, car.v, CONTROL_DT)];
  }

  function physicsStep() {
    if (tick++ % CONTROL_EVERY === 0) { controlStep(); logCtl(); }
    stepVehicle(car, action, DT);
    if (trafficOn) traffic.step(DT, worldT, car, { s: nav.s, decision: nav.nextDecision() });
    const dev = nav.track(car.x, car.y, car.v);
    deviation = dev;
    stillT = car.v < 0.1 ? stillT + DT : 0;
    if (dev > ROUTE_DEVIATION) reset('ルートから外れました');
    else if (stillT > BLOCKED_TIMEOUT && !nav.goalInfo()?.reached) reset('90 秒動けませんでした');   // (not standing at the destination)
  }

  /** Before the frame is rendered: advance the car (and the traffic) in fixed physics steps, pose the other cars
   *  and put the camera on the ego. t: the town's time (signals). */
  let worldT = 0;
  function update(dt, t = worldT + dt) {
    worldT = t;
    if (!paused) {
      acc += dt;
      while (acc >= DT) { acc -= DT; physicsStep(); }
    }
    if (trafficOn && ctx.services.actors) drawActors();
    msgT -= dt;
    placeCamera();
  }

  // ---------------------------------------------------------------- the model's view and inference
  const gl = renderer.getContext();
  const modelPipe = modelPipeline();
  modelPipe.setSize(CAM.W, CAM.H, 1);
  const img = new Float32Array(K * 3 * CAM.W * CAM.H);
  const syncRead = params.get('readback') === 'sync';      // ?readback=sync: wait for the GPU as before (tests, A/B)
  // ?hz=N: at most N model calls a second in real time (default 10, KeiSim's control rate): in towns where the GPU is the
  // limit (Sapporo), fewer model frames leave more of it to the view
  const hz = Number(params.get('hz'));
  const MODEL_DT = hz > 0 ? Math.max(CONTROL_DT, 1 / hz) : CONTROL_DT;
  const calls = [];                                         // when the last model calls finished (the HUD's rate)
  // The town waits for the model. KeiSim decides every 0.1 s without delay; in real time the decision for a frame
  // lands when the car has driven on: with WASM (0.45 s for the multi-camera model) 4.5 m on at 36 km/h, so the
  // model's braking for a red light came a stop line's distance late and it went through. The town (car, traffic,
  // signals) therefore runs at most PACE_LAG s past the model frame being decided on (?pace=S; ?pace=0: no waiting):
  // slow motion where the model takes longer.
  const PACE_LAG = params.has('pace') ? Math.max(0, Number(params.get('pace')) || 0) : 0.25;
  const pacing = PACE_LAG > 0;
  let flightT = null, slow = 1;                             // town time of the frame in flight; town s per real s
  const paceAcc = { town: 0, real: 0 };

  /** Real time (main.js, before the town advances by dt): how much of it the town may advance now. */
  function pace(dt) {
    const d = pacing && flightT !== null ? Math.min(dt, Math.max(0, flightT + PACE_LAG - worldT)) : dt;
    paceAcc.town += d; paceAcc.real += dt;
    if (paceAcc.real >= 1) { slow = paceAcc.town / paceAcc.real; paceAcc.town = 0; paceAcc.real = 0; }
    return d;
  }

  /** n read-backs of w x h RGBA from the canvas' lower left corner: at once (sync), or into pixel buffers that
   *  fetch() copies out once the GPU has drawn them (WebGL2 PIXEL_PACK_BUFFER; the caller polls a fence), so the
   *  main thread does not stop to wait for the GPU in the middle of a frame. */
  function pixelReader(w, h, n) {
    const bufs = Array.from({ length: n }, () => new Uint8Array(w * h * 4));
    const pbos = bufs.map(() => gl.createBuffer());
    return {
      bufs,
      read(j, sync) {
        if (sync) { gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bufs[j]); return; }
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbos[j]);
        // fresh storage every time: written again into the old storage, Chrome drops the copy it makes for the
        // read-back at the fence (with this page's antialias: false / alpha: false context) and warns every frame
        gl.bufferData(gl.PIXEL_PACK_BUFFER, w * h * 4, gl.STREAM_READ);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      },
      fetch() {
        pbos.forEach((b, j) => { gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, bufs[j]); });
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      },
    };
  }
  const single = rig ? null : pixelReader(CAM.W, CAM.H, 1);
  const vp = new THREE.Vector4(), buf = new THREE.Vector2();

  /** 320x160 RGB (top row first, 3 bytes per pixel) into camera k's planes of the model input and its side image. */
  function putImage(k, rgb) {
    const n = CAM.W * CAM.H, o = k * 3 * n, d = ins[k].img.data;
    for (let j = 0; j < n; j++) {
      img[o + j] = rgb[3 * j]; img[o + n + j] = rgb[3 * j + 1]; img[o + 2 * n + j] = rgb[3 * j + 2];
      d[4 * j] = rgb[3 * j]; d[4 * j + 1] = rgb[3 * j + 1]; d[4 * j + 2] = rgb[3 * j + 2]; d[4 * j + 3] = 255;
    }
    ins[k].g.putImageData(ins[k].img, 0, 0);
  }

  // camera rigs: each camera's shots with one pipeline per image size, the faces of the cylinder without the vignette
  // and the light leak (screen-space, they would show the seams), as src/ego.js draws them for KeiView
  const views = rig ? rig.map(({ cam, shots, cyl }) => {
    const w = shots[0].width, h = shots[0].height, pipe = modelPipeline();
    pipe.setSize(w, h, 1);
    pipe.compMat.uniforms.uExposure.value = modelPipe.compMat.uniforms.uExposure.value;
    if (cyl) pipe.compMat.uniforms.uVignette.value = 0;
    return { cam, shots, w, h, face: !!cyl, pipe, reader: pixelReader(w, h, shots.length), atlas: new Uint8Array(shots.length * w * h * 3),
      rgb: new Uint8Array(cam.width * cam.height * 3), remap: cyl ? makeRemap(shots.length * w, h, cyl.mapX, cyl.mapY) : null };
  }) : null;
  const rigW = rig ? Math.max(...views.map((v) => v.w)) : CAM.W, rigH = rig ? Math.max(...views.map((v) => v.h)) : CAM.H;
  if (needBuffer) needBuffer(rigW, rigH);                   // the camera images are drawn into the canvas: it must hold them
  // ReconView (?recon=oracle): with every model frame the same shots' depth, and from both a 3D view of its own
  if (reconMode && !rig) console.warn('[pilot] ?recon needs the multi-camera model (?pilot=mc)');
  if (reconMode === 'model' && !session.outputNames.includes('depth')) {
    console.warn('[pilot] ?recon=model needs a model with a depth output (models/keipilot_mc_depth.onnx)');
    reconMode = null;
  }
  const split = !!reconMode && !!rig && params.get('layout') === 'split';
  // ReconFill (&fill=oracle): the view's holes filled in from a third image, the town from the view's chase camera
  let createFill = null, fillSession = null;
  if (params.has('fill')) {
    const want = params.get('fill');
    if (!(reconMode && rig && ['oracle', 'model'].includes(want))) console.warn('[pilot] ?fill=oracle|model needs ?pilot=mc and ?recon');
    else if (want === 'model' && backend !== 'webgpu') console.warn('[pilot] ?fill=model needs WebGPU: no fill');
    else {
      if (want === 'model') {
        try {
          status('補完のモデルを読み込み中…');
          const model = await fetchModel(params.get('fillmodel') || 'models/reconfill_gen.onnx', () => {});
          if (params.get('fillworker') === 'own' || !session.load) {
            const own = await workerSession(ORT, gpu, false, model);
            fillSession = { inputNames: own.inputNames, where: 'own worker', run: (feeds) => own.run(feeds) };
          } else {
            const info = await session.load('fill', model);
            fillSession = { inputNames: info.inputNames, where: `the driving model's ${session.where}`, run: (feeds) => session.run(feeds, 'fill') };
          }
        } catch (e) { console.warn('[pilot] ?fill=model: the fill model did not load, no fill', e); }
      }
      if (want === 'oracle' || fillSession) createFill = (await import('./fill.js')).createFill;
    }
  }
  const recon = reconMode && rig ? (await import('./recon.js')).createRecon({ ctx, scene, renderer, rig, views, T, mode: reconMode, split, renderMain, params, createFill, fillSession }) : null;
  // the fill's colours: one more shot with the model frame, by the model frames' pipeline (as a cylinder's face:
  // without the vignette and the light leak, which belong to a camera's own image)
  const chase = recon && recon.fill ? (() => {
    const cam = recon.fill.camera, pipe = modelPipeline();
    pipe.setSize(cam.width, cam.height, 1);
    pipe.compMat.uniforms.uExposure.value = modelPipe.compMat.uniforms.uExposure.value;
    pipe.compMat.uniforms.uVignette.value = 0;
    return { cam, w: cam.width, h: cam.height, face: true, pipe, reader: pixelReader(cam.width, cam.height, 1) };
  })() : null;
  /** The chase camera's shot as RGB, top row first. */
  function chaseRgb() {
    const { w, h } = chase, rgba = chase.reader.bufs[0], out = new Uint8Array(3 * w * h);
    for (let y = 0, o = 0; y < h; y++) for (let x = 0, i = (h - 1 - y) * w * 4; x < w; x++, i += 4, o += 3) { out[o] = rgba[i]; out[o + 1] = rgba[i + 1]; out[o + 2] = rgba[i + 2]; }
    return out;
  }
  // split: the car's own body for the main view (a detailed car of src/world/actors.js), never in a model frame
  let body = null;
  if (split && ctx.services.actors && ctx.services.actors.detail) {
    body = ctx.services.actors.detail(0, VEH.LENGTH, VEH.WIDTH, 1.5, [236, 238, 242]);
    body.visible = false;
    scene.add(body);
  }
  /** split, between the model frame and the main view: the camera behind the car, the body shown. */
  function mainView() {
    recon.mainCamera(camera, car);
    if (body) {
      const [X, Z] = T.P([car.x, car.y]);
      body.position.set(X, 0, Z); body.rotation.y = T.rotYOf(car.yaw);
      body.visible = true;
    }
  }

  /** Render one pinhole shot of a rig (src/rig.js) at the car into the canvas' lower left corner and read it back
   *  (shot j of camera v). */
  function shoot(v, s, j, first, t, pr, sync) {
    const p = shotPose(s, car.x, car.y, car.yaw);
    const [X, Z] = T.P([p.pos[0], p.pos[1]]);
    camera.fov = p.vfov; camera.aspect = v.w / v.h; camera.near = 0.1; camera.far = 2500;
    camera.updateProjectionMatrix();
    camera.position.set(X, p.pos[2], Z);
    camera.up.set(0, 1, 0);
    camera.lookAt(X + p.fwd[0], p.pos[2] + p.fwd[2], Z - p.fwd[1]);
    alignWithRoad(Z);
    renderer.setViewport(0, 0, v.w / pr, v.h / pr);
    if (ctx.wires) ctx.wires.setResolution(v.w, v.h);
    v.pipe.render(scene, camera, sunDir, t, { shadows: first, leak: !v.face });
    v.reader.read(j, sync);
  }

  /** Every camera of the rig in the same scene state, each shot read back (stitchRig puts them together). */
  function drawRig(t, pr, sync) {
    let first = true;
    views.forEach((v) => v.shots.forEach((s, j) => { shoot(v, s, j, first, t, pr, sync); first = false; }));
    if (ctx.wires && mainSize) { const m = mainSize(); ctx.wires.setResolution(m.x, m.y); }
    placeCamera();                                          // back to the main view's camera
  }

  /** The rig's images from its shots: the faces side by side (top row first) stitched into the cylinder, the
   *  pinhole cameras as they are. */
  function stitchRig() {
    views.forEach((v, k) => {
      const out = v.face ? v.atlas : v.rgb, aw = v.shots.length * v.w;
      v.reader.bufs.forEach((rgba, j) => {
        for (let y = 0; y < v.h; y++) {                     // GL rows are bottom-up
          for (let x = 0, i = (v.h - 1 - y) * v.w * 4, o = 3 * (y * aw + j * v.w); x < v.w; x++, i += 4, o += 3) {
            out[o] = rgba[i]; out[o + 1] = rgba[i + 1]; out[o + 2] = rgba[i + 2];
          }
        }
      });
      if (v.face) v.remap(v.atlas, v.rgb);
      putImage(k, v.rgb);
    });
  }

  /** Before the main view is drawn (same scene state and camera): render the 320x160 model frame, or every camera of
   *  the rig, and read it back when the GPU has drawn it, a frame or two later (the model then sees the frame of the
   *  car state it was drawn at, as before); sync (window.__pilotRun, ?readback=sync): read it at once. */
  const rgb1 = new Uint8Array(CAM.W * CAM.H * 3);
  let pending = null, drawMs = 0, readMs = 0;
  function capture(t, dt, sync = false) {
    captureModel(t, dt, sync);
    if (split) mainView();
  }
  function captureModel(t, dt, sync) {
    sinceModel += dt;
    if (pending) {
      if (!sync) { collect(); return; }
      gl.deleteSync(pending.fence);                         // a test takes over (window.__pilotRun): draw its frame now
      pending = null;
    }
    if (paused || busy || sinceModel < (sync ? CONTROL_DT : MODEL_DT) - 1e-6) return;
    sinceModel = 0;
    const t0 = performance.now();
    renderer.getViewport(vp);
    const pr = renderer.getPixelRatio();
    renderer.getDrawingBufferSize(buf);
    if (buf.x < rigW || buf.y < rigH) { flash('画面が小さすぎてカメラ画像を描けません（ウィンドウを広げてください）'); return; }
    const actors = ctx.services.actors;
    if (actors && actors.view) actors.view('model');             // the model sees the plain cars it was trained on
    sync = sync || syncRead;
    if (rig) drawRig(t, pr, sync);
    else {
      renderer.setViewport(0, 0, CAM.W / pr, CAM.H / pr);
      modelPipe.render(scene, camera, sunDir, t);
      single.read(0, sync);
    }
    // a fill's turn (&fill); when it needs the town itself: from the view's chase camera too, in the same scene state
    const fillTurn = chase ? recon.fillTurn() : null;
    if (fillTurn && fillTurn.truth) {
      shoot(chase, chase.cam, 0, false, t, pr, sync);
      if (ctx.wires && mainSize) { const m = mainSize(); ctx.wires.setResolution(m.x, m.y); }
      placeCamera();
    }
    // the same shots' depth, in the same scene state; and where the cars and riders are now (its keyframes' ghost count)
    const shot = recon ? recon.capture(car.x, car.y, car.yaw, trafficOn ? [
      ...traffic.drawList(car.x, car.y, 40).map((v) => [v[1], v[2], v[3], v[4], v[5], v[6]]),
      ...traffic.bikeList(car.x, car.y, 40).map((b) => [b[1], b[2], b[3], 1.8, 0.6, b[5]])] : [], fillTurn) : null;
    if (actors && actors.view) actors.view('main');
    renderer.setViewport(vp);
    const at = { pose: { x: car.x, y: car.y, yaw: car.yaw }, v: car.v, inp: { ...nav.inputs(), route: useRoute ? nav.routeInput() : null },
      stand: standM, t, g: gen, t1: performance.now(), shot };
    drawMs = at.t1 - t0;
    flightT = t;
    if (sync) { readMs = 0; finish(at); return; }
    at.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    pending = at;
  }

  /** Every frame while a model frame is being read back: once the GPU is done, copy it out and run the model. */
  function collect() {
    if (gl.clientWaitSync(pending.fence, 0, 0) === gl.TIMEOUT_EXPIRED) return;
    const at = pending;
    pending = null;
    gl.deleteSync(at.fence);
    (rig ? views.map((v) => v.reader) : [single]).forEach((r) => r.fetch());
    if (at.shot && at.shot.truth) chase.reader.fetch();
    readMs = performance.now() - at.t1;
    if (at.g === gen) finish(at);                           // not after a reset
    else flightT = null;
  }

  function finish(at) {
    const t0 = performance.now();
    if (at.shot && at.shot.truth) at.shot.fillRgb = chaseRgb();
    if (rig) stitchRig();
    else {
      const rgba = single.bufs[0];
      for (let y = 0; y < CAM.H; y++) {                     // GL rows are bottom-up
        for (let x = 0, i = (CAM.H - 1 - y) * CAM.W * 4, j = 3 * y * CAM.W; x < CAM.W; x++, i += 4, j += 3) {
          rgb1[j] = rgba[i]; rgb1[j + 1] = rgba[i + 1]; rgb1[j + 2] = rgba[i + 2];
        }
      }
      putImage(0, rgb1);
    }
    captureMs = drawMs + performance.now() - t0;            // the main thread's share of the model frame
    captured = { ...at.pose, t: at.t };
    runModel(at.pose, at.v, at.inp, at.stand, at.shot);
  }

  let inflight = null, routeIn = null;                      // routeIn: the route input last given (car frame; tests)
  function runModel(pose, v, inp, stand, shot) {
    inflight = infer(pose, v, inp, stand, shot);
    return inflight;
  }

  async function infer(pose, v, inp, stand, shot) {
    busy = true;
    const g = gen;
    const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
    const ego = (p) => { const dx = p[0] - pose.x, dy = p[1] - pose.y; return [c * dx + s * dy, -s * dx + c * dy]; };   // keisim world_to_local
    const tp = ego(inp.tp);
    const t0 = performance.now();
    try {
      const feeds = {                                       // fresh buffers: the worker takes them over
        [rig ? 'imgs' : 'img']: { data: img.slice(), dims: rig ? [1, K, 3, CAM.H, CAM.W] : [1, 3, CAM.H, CAM.W] },
        cond: { data: condFeatures(inp.cmd, tp), dims: [1, 7] },
        speed: { data: speedFeatures(v), dims: [1, 3] },
      };
      if (useStand) feeds.stand = { data: standFeatures(stand), dims: [1, 3] };
      if (useRoute) {
        routeIn = { pts: inp.route.pts.map(ego), goalD: inp.route.goalD };
        feeds.route = { data: routeFeatures(routeIn.pts, routeIn.goalD), dims: [1, 24] };
      }
      const out = await session.run(feeds);
      inferMs = performance.now() - t0;
      nInfer++;
      calls.push(performance.now());
      while (calls.length && calls[0] < calls[calls.length - 1] - 2000) calls.shift();
      const sp = out.speed_probs.data;
      let raw = 0;
      for (let i = 0; i < sp.length; i++) raw += sp[i] * i;     // expectation over the 0..11 m/s bins
      if (sp[0] > 0.5) raw = 0;
      if (g === gen) {
        // target and held: the last plan's until the next control step (a new raw target against the old target is no hold)
        plan = { path: Array.from(out.path.data), raw, target: plan ? plan.target : raw, held: !!plan && plan.held, tl: Array.from(out.tl_probs.data), pose, inp,
          tta: out.yield_tta ? out.yield_tta.data[0] : undefined };
        drawSeg(out.seg.data);
        // no new frame is drawn while this one is in flight
        if (recon) {
          const measuring = recon.frame(pose, shot, views.map((w) => w.rgb), out.seg.data, out.depth ? out.depth.data : null);
          if (measuring) await measuring;                   // a measurement that waits for the fill's own model
        }
      }
    } catch (e) { console.error('[pilot] inference failed', e); }
    busy = false;
    flightT = null;
  }

  /** The model's segmentation of each camera (seg: K x 40 x 80 class ids). */
  function drawSeg(seg) {
    segs.forEach(({ g, img: si }, k) => {
      for (let i = 0, o = k * 80 * 40; i < 80 * 40; i++) {
        const c = SEM_RGB[Number(seg[o + i])] || [0, 0, 0];
        si.data[4 * i] = c[0]; si.data[4 * i + 1] = c[1]; si.data[4 * i + 2] = c[2]; si.data[4 * i + 3] = 255;
      }
      g.putImageData(si, 0, 0);
    });
  }

  // ---------------------------------------------------------------- overlay
  const NEAR = 0.5;
  const camPt = (x, y, h) => { const [X, Z] = T.P([x, y]); return new THREE.Vector3(X, h + T.elevation(Z), Z).applyMatrix4(camera.matrixWorldInverse); };
  const toPx = (p) => {
    const q = p.clone().applyMatrix4(camera.projectionMatrix);
    return [(q.x + 1) / 2 * overlay.width, (1 - q.y) / 2 * overlay.height];
  };
  /** Polyline on the ground (KeiSim points), clipped just in front of the camera. */
  function drawGround(points, h, style, width) {
    const cam = points.map(([x, y]) => camPt(x, y, h));
    o2d.beginPath();
    let open = false;
    for (let i = 1; i < cam.length; i++) {
      let p = cam[i - 1], q = cam[i];
      const pin = p.z <= -NEAR, qin = q.z <= -NEAR;
      if (!pin && !qin) { open = false; continue; }
      if (!pin) { p = p.clone().lerp(q, (p.z + NEAR) / (p.z - q.z)); open = false; }
      if (!qin) q = p.clone().lerp(q, (p.z + NEAR) / (p.z - q.z));
      if (!open) { o2d.moveTo(...toPx(p)); open = true; }
      o2d.lineTo(...toPx(q));
      if (!qin) open = false;
    }
    o2d.strokeStyle = style; o2d.lineWidth = width; o2d.lineJoin = 'round'; o2d.lineCap = 'round';
    o2d.stroke();
  }
  /** A polygon on the ground (KeiSim points) in overlay pixels, cut off just in front of the camera. */
  function groundPoly(points, h) {
    const cam = points.map(([x, y]) => camPt(x, y, h)), out = [];
    for (let i = 0; i < cam.length; i++) {
      const p = cam[i], q = cam[(i + 1) % cam.length], pin = p.z <= -NEAR;
      if (pin) out.push(toPx(p));
      if (pin !== (q.z <= -NEAR)) out.push(toPx(p.clone().lerp(q, (p.z + NEAR) / (p.z - q.z))));
    }
    return out;
  }
  const addPoly = (path, px) => { px.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y))); if (px.length) path.closePath(); };

  // the band: as wide as the car, as long as the car gets in HORIZON s; it fades in between FADE m ahead of the car's
  // centre (the road comes into view about 2.5 m ahead); colours RGB
  const HORIZON = 3.0, FADE = [2.5, 4.0], PLAN_H = 0.04;
  const BAND = { model: [40, 220, 255], held: [255, 60, 60], swept: [255, 170, 0], edge: [255, 255, 255] };
  const rgba = ([r, g, b], a) => `rgba(${r}, ${g}, ${b}, ${a})`;
  const drawn = { horizon: null, held: false, ms: 0 };       // the last overlay (tests)
  let scratch = null;

  /** The plan's path, KeiSim points from the pose its frame was taken at on. */
  function planPoints() {
    const { pose } = plan, c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
    const pts = [[pose.x, pose.y]];
    for (let i = 0; i < plan.path.length; i += 2) pts.push([pose.x + c * plan.path[i] - s * plan.path[i + 1], pose.y + s * plan.path[i] + c * plan.path[i + 1]]);
    return pts;
  }

  /** The plan as a band of the car's width. Its length is how far the car gets in 3 s if it follows this plan (path
   *  and target speed, after the safety layers) with its controllers: the band shrinks before a stop, and beyond its
   *  end only the edges go on to the end of the path. Cyan: the model's own target speed; red: a safety layer holds
   *  the target lower (then the edges are red too: a car held at a stand has no band left). The path is smoothed and
   *  the edges are made on the ground, before the camera; the band is filled as one shape (pieces filled one by one
   *  show their seams). swept: under it, the ground the car's body passes over in those 3 s, which leaves the band in
   *  turns (the front swings out, the rear cuts in). */
  function drawPlan(swept) {
    const pts = planPoints();
    const roll = rollout(car, pts.slice(1), plan.target, HORIZON), held = plan.held;
    const line = densify(pts);
    const k = splitAt(line, locate(line, car.x, car.y) + roll.dist);     // the car is on the path already (the plan is a few frames old)
    const { L, R } = bandEdges(line.P, VEH.WIDTH / 2);
    const cy = Math.cos(car.yaw), sy = Math.sin(car.yaw);
    const row = (d) => toPx(camPt(car.x + cy * d, car.y + sy * d, PLAN_H))[1];
    const y0 = row(FADE[0]), y1 = row(FADE[1]);
    const fade = (rgb, a) => {                              // the ground's rows are its distances ahead: a gradient down the screen
      const g = o2d.createLinearGradient(0, y1, 0, y0);
      g.addColorStop(0, rgba(rgb, a)); g.addColorStop(1, rgba(rgb, 0));
      return g;
    };
    const lw = Math.max(1, overlay.width / 640);
    if (swept) {
      // the pieces all turn the same way: filled as one path they are their union
      const area = new Path2D();
      for (const h of sweptHulls(roll.poses, VEH.LENGTH, VEH.WIDTH)) addPoly(area, groundPoly(h, PLAN_H));
      o2d.fillStyle = rgba(BAND.swept, 0.18);
      o2d.fill(area);
      // the union's outline: the outlines of the pieces, with everything inside the union taken out again
      if (!scratch) scratch = document.createElement('canvas');
      if (scratch.width !== overlay.width || scratch.height !== overlay.height) { scratch.width = overlay.width; scratch.height = overlay.height; }
      const g = scratch.getContext('2d');
      g.globalCompositeOperation = 'source-over';
      g.clearRect(0, 0, scratch.width, scratch.height);
      g.strokeStyle = rgba(BAND.swept, 0.95); g.lineWidth = 3 * lw; g.lineJoin = 'round';
      g.stroke(area);
      g.globalCompositeOperation = 'destination-out';
      g.fill(area);
      o2d.drawImage(scratch, 0, 0);
    }
    if (k > 0) {
      const band = new Path2D();
      addPoly(band, groundPoly([...L.slice(0, k + 1), ...R.slice(0, k + 1).reverse()], PLAN_H));
      o2d.fillStyle = fade(held ? BAND.held : BAND.model, 0.38);
      o2d.fill(band);
      drawGround(line.P.slice(0, k + 1), PLAN_H, fade(BAND.edge, 0.9), lw);
    }
    if (k < line.P.length - 1) for (const e of [L, R]) drawGround(e.slice(k), PLAN_H, fade(held ? BAND.held : BAND.edge, held ? 0.85 : 0.6), held ? 1.5 * lw : lw);
    drawn.horizon = roll.dist; drawn.held = held;
    if (recon) recon.band(k > 0 ? [L.slice(0, k + 1), R.slice(0, k + 1)] : null, held);
  }

  function drawOverlay() {
    const t0 = performance.now();
    const r = renderer.domElement.getBoundingClientRect();
    if (overlay.width !== Math.round(r.width) || overlay.height !== Math.round(r.height)) {
      overlay.width = Math.round(r.width); overlay.height = Math.round(r.height);
    }
    overlay.style.left = `${r.left}px`; overlay.style.top = `${r.top}px`;
    overlay.style.width = `${r.width}px`; overlay.style.height = `${r.height}px`;
    o2d.clearRect(0, 0, overlay.width, overlay.height);
    const w = Math.max(2, overlay.width / 320);
    if (overlayMode === 'line') {
      drawGround(nav.slice(nav.s, nav.s + 80), 0.02, 'rgba(110, 200, 255, 0.55)', w);
      if (plan) drawGround(planPoints(), PLAN_H, '#ff4fd8', 1.5 * w);
      drawn.horizon = null; drawn.held = false;
    } else {
      drawGround(nav.slice(nav.s, nav.s + 80), 0.02, 'rgba(110, 255, 140, 0.55)', 0.75 * w);   // green (the band is cyan), under the band's white centre line
      if (plan) drawPlan(overlayMode === 'swept');
    }
    drawn.ms = performance.now() - t0;
  }

  function drawHud() {
    const tl = plan ? plan.tl : null;
    const k = tl ? tl.indexOf(Math.max(...tl)) : -1;
    const inp = nav.inputs(), j = nav.nextDecision();
    const now = performance.now(), rate = calls.filter((c) => c > now - 2000).length / 2;
    const ep = [backend, `判断 ${rate.toFixed(1)} 回/秒`, `推論 ${inferMs.toFixed(0)} ms`, `描画 ${captureMs.toFixed(0)} ms`];
    if (slow < 0.95) ep.push(`スロー ×${slow.toFixed(2)}`);
    el.ep.innerHTML = ep.map((s) => `<span>${s}</span>`).join(' · ');   // a narrow HUD wraps between the items only
    el.ep.title = slow < 0.95 ? `モデルの判断に ${PACE_LAG} 秒より長くかかるので、町の時間をゆっくり進めています（?pace=0 で待たない）` : '';
    el.v.textContent = (car.v * 3.6).toFixed(0);
    el.t.textContent = plan ? (plan.target * 3.6).toFixed(0) : '–';
    el.hold.textContent = yieldHold && yieldHold.holding() ? '（譲り待ち）' : '';
    el.tl.textContent = k < 0 ? '–' : `● ${TL_NAMES[k]}`;
    el.tl.style.color = k < 0 ? '' : TL_CSS[k];
    el.tlp.textContent = k < 0 ? '' : `${(tl[k] * 100).toFixed(0)}%`;
    el.cmd.textContent = j ? `${TURN_JA[j.turn]}${j.ramp ? '（ランプ）' : ''}` : '直進';
    // the route's next lane change (lane graph towns): how far, or under way
    const ch = nav.changes ? nav.changes().find((c) => c.s1 > nav.s && !c.ramp) : null;
    el.lc.textContent = !ch || ch.s0 - nav.s > 80 ? '' : ch.s0 > nav.s ? `車線変更 あと ${(ch.s0 - nav.s).toFixed(0)} m` : '車線変更中';
    el.dist.textContent = !j ? '' : inp.dist > 0 ? `あと ${inp.dist.toFixed(0)} m` : '(交差点内)';
    const gi = nav.goalInfo();
    el.goal.textContent = !gi ? '' : gi.reached ? '目的地に着きました' : gi.left != null ? `目的地まで あと ${Math.max(0, gi.left).toFixed(0)} m` : '目的地へ';
    navMap.draw(car, nav.slice(nav.s, nav.s + 250), gi);
    el.msg.textContent = paused ? '一時停止中' : msgT > 0 ? msg : '';
    for (const b of hud.querySelectorAll('[data-turn]')) b.classList.toggle('on', !!j && b.dataset.turn === j.turn);
    hud.querySelector('[data-act="pause"]').classList.toggle('on', paused);
    hud.querySelector('[data-act="traffic"]').classList.toggle('on', trafficOn);
    const hits = traffic.contacts + traffic.bikeContacts + traffic.parkedContacts;
    el.traffic.textContent = trafficOn ? `周りの車 ${traffic.n} 台${traffic.bikes ? ` · 自転車 ${traffic.bikes} 台` : ''}${traffic.peds ? ` · 歩行者 ${traffic.peds} 人` : ''}` +
      `${traffic.parked ? ` · 駐車 ${traffic.parked} 台` : ''}${hits ? ` · 接触 ${hits} 回` : ''}` +
      `${traffic.pedContacts ? ` · 人との接触 ${traffic.pedContacts} 回` : ''}` : '周りの車なし';
    drawCtl();
  }

  /** The controls the car was last given: the wheel turned (left: anticlockwise), the pedals' bars. */
  function drawCtl() {
    const [st, th, br] = action, pct = (x) => `${Math.round(100 * x)}%`;
    ce.wheel.setAttribute('transform', `rotate(${(-st * WHEEL_LOCK).toFixed(1)})`);
    ce.steer.textContent = Math.round(100 * st) === 0 ? '0%' : `${st > 0 ? '左' : '右'} ${pct(Math.abs(st))}`;
    ce.thrBar.style.height = pct(th); ce.thr.textContent = pct(th);
    ce.brkBar.style.height = pct(br); ce.brk.textContent = pct(br);
    drawBrakeGraph();
  }

  /** The brake command's last LOG_S s as a graph, now at the right; drawn again only after a new control step. */
  const graph = ce.graph.getContext('2d');
  function drawBrakeGraph() {
    const c = ce.graph, dpr = devicePixelRatio || 1, w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; logDirty = true; }
    if (!logDirty) return;
    logDirty = false;
    const g = graph, top = 2 * dpr, bot = h - 2 * dpr, ys = (b) => bot - b * (bot - top);
    const xs = (i) => w * (LOG_N - logN + i + 1) / LOG_N;   // the right end of step i (0: the oldest logged; the newest ends at w)
    g.clearRect(0, 0, w, h);
    g.lineWidth = dpr; g.strokeStyle = 'rgba(255, 255, 255, .16)';
    g.beginPath();
    for (const b of [0.5, 1]) { g.moveTo(0, Math.round(ys(b)) + 0.5); g.lineTo(w, Math.round(ys(b)) + 0.5); }
    for (let k = 5; k < LOG_S; k += 5) { const x = Math.round(w * (1 - k / LOG_S)) + 0.5; g.moveTo(x, top); g.lineTo(x, bot); }
    g.stroke();
    g.fillStyle = 'rgba(255, 255, 255, .45)'; g.font = `${9 * dpr}px sans-serif`; g.textBaseline = 'top';
    g.fillText('100%', 3 * dpr, ys(1) + 2 * dpr); g.fillText('50%', 3 * dpr, ys(0.5) + 2 * dpr);
    const vals = loggedBrake();
    ce.brkMax.textContent = `${Math.round(100 * Math.max(0, ...vals))}%`;
    if (!vals.length) return;
    g.beginPath();                                          // each command holds for its control step: steps, not slopes
    g.moveTo(xs(0) - w / LOG_N, ys(0));
    vals.forEach((b, i) => { g.lineTo(xs(i) - w / LOG_N, ys(b)); g.lineTo(xs(i), ys(b)); });
    g.lineTo(xs(vals.length - 1), ys(0));
    g.closePath();
    g.fillStyle = 'rgba(255, 90, 78, .3)'; g.fill();
    g.beginPath();
    vals.forEach((b, i) => { if (i) g.lineTo(xs(i) - w / LOG_N, ys(b)); else g.moveTo(xs(i) - w / LOG_N, ys(b)); g.lineTo(xs(i), ys(b)); });
    g.lineWidth = 1.5 * dpr; g.strokeStyle = '#ff5a4e'; g.lineJoin = 'round'; g.stroke();
  }

  /** After the main view is drawn. */
  function after() {
    drawOverlay();
    drawHud();
    if (recon) recon.render(car);
    if (split) {                                            // back as every frame begins without the split view
      if (body) body.visible = false;
      placeCamera();
    }
  }

  reset();
  const goalParam = params.has('goal') ? params.get('goal').split(',').map(Number) : T.data.station?.goal || [];
  if (goalParam.length === 2 && goalParam.every(Number.isFinite)) goTo(goalParam);
  placeCamera();
  status('');
  return {
    update, pace, capture, after, backend, reset,
    adapter: session.adapter, inferIn: session.where,      // 'worker' or 'main' (?infer=main)
    // the inference in flight, and then the fill's (tests: window.__pilotRun)
    idle: () => (recon && recon.fill ? (inflight || Promise.resolve()).then(() => recon.fill.idle()) : inflight || Promise.resolve()),
    traffic, lanes, nav,                                    // for tests (tools/pilot_check.mjs --yields)
    rig: rig ? rig.map((r) => r.cam.name) : null,
    recon,                                                  // ReconView (?recon; tests: tools/recon_check.mjs), or null
    images: () => ins.map((i) => i.img),                   // the model's last input images (tests: tools/pilot_check.mjs)
    // the overlay's kind, or another one from now on ('line', 'band', 'swept': tests compare them in the same frame)
    overlay: (mode) => { if (OVERLAYS.includes(mode)) { overlayMode = mode; el.legend.innerHTML = LEGEND[mode]; } return overlayMode; },
    goTo,                                                   // a destination, as a click on the map (tests)
    picked: () => picked,                                   // the last destination chosen, or null once cleared
    brakeLog: loggedBrake,                                  // the brake graph's commands, oldest first (every control step, the last 20 s)
    state: () => ({ car: { ...car }, plan, action: [...action], s: nav.s, inputs: nav.inputs(), goal: nav.goalInfo(), inferMs, nInfer, captureMs, readMs, captured, deviation, resets, t: ctx.time, standM, useStand,
      useRoute, routeIn,
      cams: K, yieldHold: !!yieldHold, holding: !!yieldHold && yieldHold.holding(), slow, pacing,
      overlay: { mode: overlayMode, ...drawn },             // band: how far the car gets in 3 s (m), held by a safety layer, ms to draw
      traffic: trafficOn ? { n: traffic.n, contacts: traffic.contacts, npcContacts: traffic.npcContacts, twoPhase: traffic.twoPhase,
        stopSignStops: traffic.stopSignStops, laneChanges: traffic.laneChanges, rampPassages: traffic.rampPassages,
        ...(traffic.peds ? { peds: { n: traffic.peds, contacts: traffic.pedContacts, carContacts: traffic.carPedContacts,
          cwYields: traffic.cwYields, ...traffic.pedStats } } : {}),
        ...(traffic.bikes ? { bikes: { n: traffic.bikes, contacts: traffic.bikeContacts, carContacts: traffic.carBikeContacts,
          near: Math.min(...traffic.riders.map((r) => Math.hypot(r.x - car.x, r.y - car.y))) } } : {}),
        ...(traffic.parked ? { parked: { n: traffic.parked, contacts: traffic.parkedContacts, carContacts: traffic.npcParkedContacts,
          passes: traffic.pkPasses, follows: traffic.pkFollows,
          near: Math.min(...traffic.parkedCars.map((c) => Math.hypot(c.x - car.x, c.y - car.y))) } } : {}) } : null }),
  };
}

// KeiPilot Mc at the wheel of the physical car: the wide and the narrow camera hang on the simulated body (they pitch
// and roll with it) and look at the physically lit world; the model runs in the existing worker (web/src/infer_worker.js),
// and KeiSim's controllers and safety layers (ported in web/src/pilot.js, repeated here because that file does not
// export them) turn its plan into a steering angle and an asked acceleration for the vehicle model.
import * as THREE from 'three';
import { CMD, routeFeatures } from '../../src/nav.js';
import { makeRemap, rigShots } from '../../src/rig.js';
import { F } from './engine/core.js';
import { clamp } from './physics/noise.js';

const CDT = 0.1, W = 320, H = 160, L = 2.7, LR = 1.35, MAX_STEER = 0.6, B_MAX = 8, STAND_CAP = 10, PACE_LAG = 0.25, SOFT = -2, LEAD = 0.14;      // LEAD, s: what the filter below, the steering gear and the tyres add to the 0.10 s of KeiSim's car
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
export const SEM_RGB = [[70, 130, 180], [128, 64, 128], [255, 255, 255], [244, 35, 232], [152, 251, 152], [70, 70, 70], [107, 142, 35], [153, 153, 153], [255, 0, 0], [255, 220, 0], [0, 255, 0], [0, 0, 142], [220, 20, 60]];
const maxAccel = (v) => 3.5 * Math.max(0.25, 1 - v / 25), resistance = (v) => (v > 0.05 ? 0.12 : 0) + 0.02 * v + 0.0015 * v * v;
const condFeatures = (cmd, tp) => Float32Array.from([cmd === 0 ? 1 : 0, cmd === 1 ? 1 : 0, cmd === 2 ? 1 : 0, clamp(tp[0] / 40, -3, 3), clamp(tp[1] / 40, -3, 3), Math.log1p(Math.hypot(tp[0], tp[1])) / 4, Math.atan2(tp[1], tp[0]) / 3.1416]);
const speedFeatures = (v) => { v = clamp(v, 0, 20); return Float32Array.from([v / 10, (v / 10) ** 2, Math.log1p(v) / 2.5]); };
const standFeatures = (m) => { m = clamp(m, 0, 10); return Float32Array.from([m / 10, Math.exp(-m / 1.5), Math.exp(-m / 5)]); };

/** keisim PurePursuit: ego-frame points -> road-wheel angle [rad]. */
export function purePursuit(path, v) {
  const ld = clamp(3.5 + 0.45 * v, 3.5, 11); let ax = 0, ay = 0, da = 0, tx = null, ty = 0;
  for (const [px, py] of path) {
    const bx = px + LR, by = py; if (bx <= 0) continue; const db = Math.hypot(bx, by);
    if (db >= ld) { const t = clamp((ld - da) / Math.max(db - da, 1e-6), 0, 1); tx = ax + (bx - ax) * t; ty = ay + (by - ay) * t; break; }
    ax = bx; ay = by; da = db;
  }
  if (tx === null) { tx = ax; ty = ay; }
  return clamp(Math.atan(2 * ty / Math.max(tx * tx + ty * ty, 1e-3) * L), -MAX_STEER, MAX_STEER);
}
/** keisim SpeedController: [throttle, brake]. */
function speedController() {
  let i = 0;
  return { reset() { i = 0; }, control(target, v, dt) {
    let a; if (target < 0.05) { i = 0; if (v < 0.3) return [0, 1]; a = -Math.min(6.5, Math.max(4, 2 * v)); } else { const e = target - v; i = clamp(i + e * dt, -2, 2); a = clamp((e > 0 ? 1.5 : 3) * e + 0.3 * i, -6.5, 2.5); }
    const need = a + resistance(v); return need >= 0 ? [clamp(need / maxAccel(v), 0, 1), 0] : [0, clamp(-need / B_MAX, 0, 1)];
  } };
}
/** BrakeHold and RedHold(start) of keipilot/agent.py. */
function safetyLayers() {
  let left = 0, cap = null;
  return { reset() { left = 0; cap = null; }, apply(raw, v, dt, tl, cmd, light) {
    if (raw < v - 1.5) { left = 1.5; cap = cap === null ? raw : Math.min(cap, raw); } else if (left > 0) { left -= dt; cap += 0.5 * dt; }
    let t = raw; if (left <= 0) cap = null; else t = Math.min(raw, cap); let p = tl[0] + tl[1]; if (tl.length > 4 && cmd !== 2) p += tl[4]; if (light && v < 1 && p >= 0.8) t = 0; return t;      // light: the map has a signal ahead. Without one a red thing across the street would hold the car for good
  } };
}
/** YieldHold(4, 1, 3.5, 4, .5, .5, 10) of keipilot/agent.py. */
function yieldHold({ on = 4, margin = 1, v = 3.5, stand = 4, brake = 0.5, noneP = 0.5, afterM = 10 } = {}) {
  let t = 0, until = -1, stood = 0;
  return { reset() { t = 0; until = -1; stood = 0; }, holding: () => t < until, apply(raw, speed, tta, dt, tl, standM) {
    t += dt; stood = speed < 0.1 ? stood + dt : 0;
    if (speed < v && tta < on) { const end = t + Math.max(tta, 0) + margin; if (t < until) until = Math.min(until, end); else if (stood <= stand && raw < Math.max(speed - brake, brake) && tl[3] >= noneP && standM < afterM) until = end; }
    return t < until ? 0 : raw;
  } };
}
async function fetchBytes(url, progress) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); const total = Number(r.headers.get('Content-Length')) || 30321209, rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; progress(Math.min(1, got / total)); }
  const o = new Uint8Array(got); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o;
}
function startWorker(bytes, ort, gpu) {
  return new Promise((res, rej) => {
    const w = new Worker(new URL('../../src/infer_worker.js', import.meta.url), { type: 'module' }), wait = new Map(); let n = 0; const timer = setTimeout(() => rej(new Error('モデルが起動しません')), 60000);
    w.onerror = (e) => { clearTimeout(timer); rej(new Error(e.message || 'worker error')); };
    w.onmessage = ({ data: m }) => {
      if (m.type === 'ready') { clearTimeout(timer); res({ ...m, end: () => w.terminate(), run: (feeds) => new Promise((a, b) => { const id = n++; wait.set(id, [a, b]); w.postMessage({ type: 'run', id, feeds }, Object.values(feeds).map((f) => f.data.buffer)); }) }); return; }
      if (m.id === undefined) { clearTimeout(timer); rej(new Error(m.message)); return; } const p = wait.get(m.id); wait.delete(m.id); if (m.type === 'out') p[0](m.out); else p[1](new Error(m.message));
    };
    w.postMessage({ type: 'init', ort, gpu, force: false, bytes });
  });
}

export class Pilot {
  /** hide: objects that no camera of the model may see (the car itself, overlays). */
  constructor({ stage, T, road, vehicle, nav, hide, params }) {
    Object.assign(this, { stage, T, road, V: vehicle, nav, hide, params }); this.rig = rigShots('wide_narrow'); this.K = this.rig.length; const SS = this.SS = 2;
    let x = 0; this.shots = []; this.rig.forEach((r, k) => r.shots.forEach((s) => { this.shots.push({ s, k, x, w: s.width, h: s.height }); x += s.width; })); this.aw = x; this.ah = Math.max(...this.shots.map((q) => q.h));
    this.remap = this.rig.map((r) => (r.cyl ? makeRemap(r.shots.length * r.shots[0].width, r.shots[0].height, r.cyl.mapX, r.cyl.mapY) : null));
    const lin = { type: THREE.HalfFloatType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true, generateMipmaps: true };
    this.hdr = this.shots.map((q) => new THREE.WebGLRenderTarget(q.w * SS, q.h * SS, lin)); this.atlas = new THREE.WebGLRenderTarget(this.aw, this.ah, { type: THREE.UnsignedByteType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    this.cam = new THREE.PerspectiveCamera(50, 1, 0.1, 2800); this.px = new Uint8Array(this.aw * this.ah * 4); this.img = new Float32Array(this.K * 3 * W * H); this.views = this.rig.map(() => new ImageData(W, H)); this.segs = this.rig.map(() => new ImageData(80, 40)); this.rgb = this.rig.map(() => new Uint8Array(W * H * 3)); this.face = this.rig.map((r) => new Uint8Array(r.shots.length * r.shots[0].width * r.shots[0].height * 3));
    this.sensor = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, uniforms: { t: { value: null }, E: { value: 1 }, uLocal: { value: 0.4 }, uSat: { value: 1 }, uGam: { value: 0.4545 }, uLift: { value: 0 } }, vertexShader: 'out vec2 u; void main(){ u = position.xy*.5+.5; gl_Position = vec4(position.xy,0.,1.); }',
      fragmentShader: `precision highp float; in vec2 u; layout(location=0) out vec4 o; uniform sampler2D t; uniform float E, uLocal, uSat, uGam, uLift;
        float Y(vec3 c) { return dot(c, vec3(.25, .6, .15)); }
        void main() { vec2 px = 1. / vec2(textureSize(t, 0)); vec3 c = vec3(0.); for (int i = 0; i < 4; i++) c += min(texture(t, u + (vec2(i & 1, i >> 1) - .5) * px).rgb * E, vec3(24.)) * .25;
          // the local tone mapping of an automotive HDR camera: large bright and dark areas are brought together
          float b = 0.; for (int i = 0; i < 9; i++) { vec2 d = vec2(i % 3, i / 3) - 1.; b += log(max(Y(textureLod(t, u + d * px * 20., 4.).rgb) * E, 1e-3)) * (1. / 9.); } c *= exp(-(b - log(.35)) * uLocal);
          c = 1. - exp(-c * 1.25); c = pow(c, vec3(uGam)); float y = Y(c); c = mix(vec3(y), c, uSat); o = vec4(clamp(c * (1. - uLift) + uLift, 0., 1.), 1.); }` });
    // KeiPilot was trained on KeiSim's soft light: bars of sun on the asphalt read as painted lines and it brakes for them.
    // Its cameras therefore see the scene with the direct sun held down (what a shadow-removing camera pipeline does).
    // Not in the town: with so little sun it still knew a crossing car for a car but no longer gave way to it. There the sun
    // stays, and only its shadows on paved ground are drawn at half depth (a pole's full shadow made it stand for good).
    // Before a traffic light it is held down again: in full sun the car did not leave at green (see capture).
    // On the pass in rain: without the haze and half as wet. In the haze, over a road that mirrors the sky, it saw something
    // ahead that was not there and stood for good above 馬返し.
    // In 銀座: a wet street full of lights stopped it within 100 m, so its cameras see it a third as wet (a filter before the
    // lens does much the same). And at night its own headlamps burnt out the back of a car standing before it: it took the white for
    // paint on the road, stopped late or set off again into that car. Its cameras see the light of the headlamps at a fifth.
    this.lowSun = { sun: 0.1, fog: 1 }; this.clear = { sun: 0.1, fog: 0, wet: 0.5 }; this.day = road.town ? { sun: 1, fog: 1, paved: [1, 0.5] } : this.lowSun; if (road.lamplit) for (const q of [this.day, this.lowSun]) Object.assign(q, { wet: 0.3, lamp: 0.2 }); stage.sensorLight = this.day; this.E = 0.6; this.speed = speedController(); this.safety = safetyLayers(); this.mode = 'pilot'; this.guard = params.get('safety') !== '0'; this.calls = []; this.gen = 0; this.frameDt = 1 / 60; this.reset(); stage.r.domElement.addEventListener('webglcontextrestored', () => this.revive());
  }
  async load(progress = () => {}) {
    const n = this.loads = (this.loads || 0) + 1, dir = this.params.get('ort') ? new URL(this.params.get('ort'), location.href).href : ORT; const bytes = await fetchBytes(this.params.get('model') || '../models/keipilot_mc.onnx', progress);
    const s = await startWorker(bytes, dir, this.params.get('ep') !== 'wasm'); if (n !== this.loads) { s.end(); return this; } this.session = s; this.useStand = this.session.inputNames.includes('stand'); this.useRoute = this.session.inputNames.includes('route'); this.yield = this.session.outputNames.includes('yield_tta') ? this.yield || yieldHold() : null; return this;
  }
  /** The graphics card was taken away and given back (stage.js). The picture that was being drawn for the model is gone, and a model that ran on the card is dead as well: it is
   *  loaded once more. The world waits for it (pace), and the plan stays as it is. */
  revive() {
    if (this.stage1) { this.stage1 = this.flightT = null; this.lastT = undefined; } const s = this.session; if (s === undefined || (s && s.backend !== 'webgpu')) return;      // null: it was being loaded already
    if (s) s.end(); this.session = this.flightT = null; this.busy = false; this.lastT = undefined; this.done = this.load().catch((e) => console.error('[pilot]', e));
  }
  winds = false;
  goal = Infinity;      // m along the way to the place asked for
  reset() { this.gen++; this.plan = null; this.last5 = []; this.ask = -1; this.standM = 0; this.clock = 0; this.target = 0; this.stage1 = null; this.flightT = null; this.accel = -1; this.steer = 0; this.held = false; this.speed.reset(); this.safety.reset(); if (this.yield) this.yield.reset(); }

  /** The rule-based layer over the model (brake hold, red-light hold, yield hold). Off: the plan's own speed is driven,
   *  and a lower target is approached at 2 m/s2 at most; only a plan to stop (below 1 m/s) may brake hard. */
  setGuard(on) { this.guard = on; this.held = false; this.safety.reset(); if (this.yield) this.yield.reset(); }

  /** The model is told where the next choice of the way lies, as a point. Where the way first bends round a block that point
   *  is behind the car, often on the other side than the street goes, and the model steers for it (in the original KeiSim
   *  too). Such a point is given where it would be if the way went on straight: in the direction of the way 10 m ahead.
   *  winds: on the mountain pass always so. There the point (the end of the way) came to lie on the outside of a hairpin. */
  ahead(inp, car) {
    if (this.winds && inp.dist !== null) { if (inp.dist < 60) return inp; inp = { ...inp, cmd: CMD.straight }; }      // there is one junction on it
    const c = Math.cos(car.yaw), s = Math.sin(car.yaw), dx = inp.tp[0] - car.x, dy = inp.tp[1] - car.y; if (!this.winds && c * dx + s * dy >= 0) return inp;
    const way = this.nav.slice(this.nav.s, this.nav.s + 30), p = way.find((q) => Math.hypot(q[0] - car.x, q[1] - car.y) >= 10); if (!p) return inp;
    const ux = p[0] - car.x, uy = p[1] - car.y, d = (this.winds ? 120 : Math.max(Math.hypot(dx, dy), inp.dist || 0)) / Math.hypot(ux, uy); return { ...inp, tp: [car.x + ux * d, car.y + uy * d] };
  }
  /** Pose of shot s on the body: position and axes in three.js world space. */
  aim(s, pose) {
    const { p, q } = pose, yaw = s.yaw * Math.PI / 180, pit = s.pitch * Math.PI / 180, c = this.cam, f = new THREE.Vector3(Math.cos(yaw) * Math.cos(pit), -Math.sin(pit), -Math.sin(yaw) * Math.cos(pit)).applyQuaternion(q);
    c.fov = 2 * Math.atan(Math.tan(s.fov * Math.PI / 360) * s.height / s.width) * 180 / Math.PI; c.aspect = s.width / s.height; c.updateProjectionMatrix(); c.position.set(s.x, s.z, -s.y).applyQuaternion(q).add(p); c.up.set(0, 1, 0).applyQuaternion(q); c.lookAt(c.position.x + f.x, c.position.y + f.y, c.position.z + f.z);
  }
  /** What only the screen shows goes, what is meant for these cameras comes (on), and back again. */
  eyes(on) { if (on) this.vis = this.hide.map((o) => o.visible); this.hide.forEach((o, i) => { o.visible = on ? false : this.vis[i]; }); if (this.signals) this.signals.view(on); }
  /** The scene as shot i of the rig sees it from the body, before the sensor. */
  shoot(i, s, body) { this.aim(s, body); this.stage.sensorMax = 1.2 / this.E; /* glints clip like a camera's, before they are averaged into a pixel */ this.stage.sensor(this.cam, this.hdr[i]); }
  /** The light under which these cameras see a place where a town has its own for them (gaps.js). */
  daylight(car) { if (this.signals) this.stage.sensorLight = this.signals.ahead(car.x, car.y, car.yaw) ? this.lowSun : this.day; else if (this.winds) this.stage.sensorLight = F.uRain.value > 0 ? this.clear : this.day; }
  /** The sensor: all shots, side by side in the atlas. */
  develop() {
    const P = this.stage.post, r = this.stage.r; this.sensor.uniforms.E.value = this.E; P.quad.material = this.sensor;
    this.shots.forEach((q, i) => { this.sensor.uniforms.t.value = this.hdr[i].texture; this.atlas.viewport.set(q.x, 0, q.w, q.h); r.setRenderTarget(this.atlas); r.render(P.qs, P.cam); }); r.setRenderTarget(null);
  }
  /** Once per drawn frame, after stage.prepare(): takes the model's pictures, one shot per frame (all: at once). When the
   *  frames come slowly, several: at 30 fps with one each the answers were 0.27 s old (at 60 fps 0.14 s), and the car no
   *  longer came to a stand before a red light. */
  capture(time, body, all = false) {
    if (!this.session || this.mode === 'off') return;
    const dt = time - (this.drawnT ?? time); this.drawnT = time; if (dt > 4e-3 && dt < 0.2) this.frameDt += (dt - this.frameDt) * 0.15; const n = all || this.frameDt > 0.037 ? this.shots.length : Math.max(1, Math.ceil(this.frameDt * 60 - 0.3));
    if (!this.stage1) {
      if (this.busy || (this.lastT !== undefined && time - this.lastT < CDT - 1e-3 && time >= this.lastT)) return; const car = this.V.car; this.daylight(car);
      this.lastT = time; this.flightT = time; this.stage1 = { i: 0, gen: this.gen, t: time, v: car.v, stand: this.standM, pose: { x: car.x, y: car.y, yaw: car.yaw }, body: { p: body.position.clone(), q: body.quaternion.clone() }, inp: { ...this.ahead(this.nav.inputs(), car), route: this.useRoute ? this.nav.routeInput() : null } };
    }
    const S = this.stage1, r = this.stage.r; this.eyes(true);
    let taken = 0; do { this.shoot(S.i, this.shots[S.i].s, S.body); S.i++; } while (++taken < n && S.i < this.shots.length); this.eyes(false);
    if (S.i < this.shots.length) return; this.stage1 = null; this.busy = true; this.develop();
    if (all) { r.readRenderTargetPixels(this.atlas, 0, 0, this.aw, this.ah, this.px); this.done = this.infer(S); } else this.done = r.readRenderTargetPixelsAsync(this.atlas, 0, 0, this.aw, this.ah, this.px).then(() => this.infer(S)).catch((e) => { console.error('[pilot]', e); this.busy = false; this.flightT = null; });
    return this.done;
  }
  assemble() {
    const { px, aw } = this; let sum = 0, cnt = 0;
    this.rig.forEach((r, k) => {
      const list = this.shots.filter((q) => q.k === k), out = r.cyl ? this.face[k] : this.rgb[k], fw = list.reduce((a, q) => a + q.w, 0); let x0 = 0;
      for (const q of list) { for (let y = 0; y < q.h; y++) for (let x = 0, i = ((q.h - 1 - y) * aw + q.x) * 4, o = 3 * (y * fw + x0); x < q.w; x++, i += 4, o += 3) { out[o] = px[i]; out[o + 1] = px[i + 1]; out[o + 2] = px[i + 2]; } x0 += q.w; }
      if (r.cyl) this.remap[k](this.face[k], this.rgb[k]); const rgb = this.rgb[k], n = W * H, o = k * 3 * n, d = this.views[k].data;
      for (let j = 0; j < n; j++) { const a = rgb[3 * j], b = rgb[3 * j + 1], c = rgb[3 * j + 2]; this.img[o + j] = a; this.img[o + n + j] = b; this.img[o + 2 * n + j] = c; d[4 * j] = a; d[4 * j + 1] = b; d[4 * j + 2] = c; d[4 * j + 3] = 255; if (j > n * 0.3) { sum += (a + b + c) / 3; cnt++; } }
    });
    const m = sum / cnt; this.mean = m; this.E *= clamp((108 / Math.max(4, m)) ** 1.2, 0.6, 1.7);        // the cameras' own auto exposure
  }
  async infer(S) {
    this.assemble(); const { x, y, yaw } = S.pose, c = Math.cos(yaw), s = Math.sin(yaw), ego = (p) => { const dx = p[0] - x, dy = p[1] - y; return [c * dx + s * dy, -s * dx + c * dy]; }, t0 = performance.now();
    try {
      const feeds = { imgs: { data: this.img.slice(), dims: [1, this.K, 3, H, W] }, cond: { data: condFeatures(S.inp.cmd, ego(S.inp.tp)), dims: [1, 7] }, speed: { data: speedFeatures(S.v), dims: [1, 3] } };
      if (this.useStand) feeds.stand = { data: standFeatures(S.stand), dims: [1, 3] }; if (this.useRoute) feeds.route = { data: routeFeatures(S.inp.route.pts.map(ego), S.inp.route.goalD), dims: [1, 24] };
      const out = await this.session.run(feeds); this.inferMs = performance.now() - t0; this.calls.push(performance.now()); while (this.calls[0] < performance.now() - 2000) this.calls.shift();
      if (S.gen === this.gen) {
        const sp = out.speed_probs.data; let raw = 0; for (let i = 0; i < sp.length; i++) raw += sp[i] * i; if (sp[0] > 0.5) raw = 0; this.last5.push(raw); if (this.last5.length > 5) this.last5.shift(); const one = raw; raw = [...this.last5].sort((a, b) => a - b)[this.last5.length >> 1];      // a glint seen in one picture is no reason to brake
        const pt = out.path.data, path = [];
        for (let i = 0; i < pt.length; i += 2) path.push([x + c * pt[i] - s * pt[i + 1], y + s * pt[i] + c * pt[i + 1]]);
        this.plan = { path, raw, one, probs: Array.from(sp), tl: Array.from(out.tl_probs.data), tta: out.yield_tta ? out.yield_tta.data[0] : undefined, inp: S.inp, t: S.t }; this.nInfer = (this.nInfer || 0) + 1; const seg = out.seg.data;
        this.segs.forEach((im, k) => { for (let i = 0, o = k * 3200; i < 3200; i++) { const q = SEM_RGB[Number(seg[o + i])] || [0, 0, 0]; im.data[4 * i] = q[0]; im.data[4 * i + 1] = q[1]; im.data[4 * i + 2] = q[2]; im.data[4 * i + 3] = 255; } }); this.fresh = true;
      }
    } catch (e) { console.error('[pilot] inference failed', e); }
    this.busy = false; this.flightT = null;
  }
  /** How much of dt the world may advance: it waits when the model takes longer than PACE_LAG. */
  pace(time, dt) { return this.mode !== 'pilot' ? dt : !this.session ? 0 : this.flightT === null ? dt : Math.min(dt, Math.max(0, this.flightT + PACE_LAG - time)); }

  /** The plan in the car's current frame, steering every step, speed at KeiSim's 10 Hz. Returns the vehicle's command. */
  control(dt) {
    const car = this.V.car, v = car.v, P = this.plan; this.clock += dt;
    // The steering is decided for where the car will be when the wheels have followed: this car answers later than KeiSim's.
    if (P) { const w = v * Math.tan(car.steer) / L, a = car.yaw + w * LEAD, m = car.yaw + w * LEAD / 2, X = car.x + v * LEAD * Math.cos(m), Y = car.y + v * LEAD * Math.sin(m), c = Math.cos(a), s = Math.sin(a); this.ego = P.path.map(([x, y]) => { const dx = x - X, dy = y - Y; return [c * dx + s * dy, -s * dx + c * dy]; }); const st = purePursuit(this.ego, v); this.steer += (st - this.steer) * Math.min(1, dt / 0.08); }
    while (this.clock >= CDT) {
      this.clock -= CDT; this.standM = v < 0.05 ? 0 : Math.min(this.standM + v * CDT, STAND_CAP); if (!P) { this.ask = -2; continue; }
      let t = P.raw; if (this.guard) { t = this.safety.apply(P.raw, v, CDT, P.tl, P.inp.cmd, !!this.signals && this.signals.ahead(car.x, car.y, car.yaw)); if (this.yield && P.tta !== undefined) { this.yield.apply(P.one, v, P.tta, CDT, P.tl, this.standM); if (this.yield.holding()) t = 0; } }      // it goes by the newest answer: a car on the priority road may show in a single one, which the median drops
      this.held = t < P.raw - 1e-3; const near = this.goal < 70, need = near ? v * v / (2 * Math.max(0.15, this.goal - 0.2)) : 0;      // this model is not told of a destination: the simulator brings the car to a gentle stop there
      if (near) t = this.goal < 0.6 && v < 0.6 || this.goal < 0.1 ? 0 : Math.min(t, Math.sqrt(1.6 * this.goal) + 0.4);
      this.target = t;
      const [th, br] = this.speed.control(t, v, CDT); this.ask = clamp(th * maxAccel(v) - br * B_MAX - resistance(v), this.guard || t < 1 ? -7 : (this.soft ?? SOFT), 1.9); if (need > 0.7) this.ask = Math.min(this.ask, -1.04 * need);
    }
    // a chauffeur's foot: gentle changes, quick only when it has to be
    const j = this.ask < -3.5 ? 22 : this.ask < this.accel ? 5 : 3.2; this.accel += clamp(this.ask - this.accel, -j * dt, Math.max(j, this.accel < -0.5 ? 7 : 0) * dt);
    return { steer: this.steer, accel: this.accel, hold: !P || this.target < 0.05, hard: this.accel < -5.5 };
  }
}

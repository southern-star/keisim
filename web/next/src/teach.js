// Teaching material for KeiPilot: the pictures its cameras take in KeiSim Next and, pixel for pixel, what is to be seen in them.
// Who drives, where the other cars and the people are and what the lights show is decided elsewhere, by KeiSim's own simulator
// (keisim/render/next.py), with its expert at the wheel. Here a moment of that world is put up and looked at, with the very steps
// that take the pictures when the model drives (pilot.js: eyes, shoot, develop, assemble). Opened with ?teach=1 by tools/teach_server.mjs.
import { labelMaterial } from './engine/core.js';
import { clamp } from './physics/noise.js';

/** KeiSim's classes (keisim/config.py SEM). */
export const SEM = { sky: 0, road: 1, marking: 2, sidewalk: 3, terrain: 4, building: 5, vegetation: 6, pole: 7, red: 8, yellow: 9, green: 10, vehicle: 11, person: 12 };
// What a surface is, by the name of its material: a class, GLSL for one (a surface of several), or null: not to be seen in the
// labels (the sky is what is left; mist, rain and wires finer than a pixel hide nothing). A mesh may say otherwise (userData.label).
const CLASS = {
  sky: null, band: null, motes: null, falling: null, rain: null, spray: null, wire: null,
  street: `clamp(pq.x / aaP + .5, 0., 1.) > .4 ? ${SEM.marking} : ${SEM.road}`, cover: SEM.road, gutter: `vUv.x > -.02 ? ${SEM.road} : ${SEM.sidewalk}`, sidewalk: SEM.sidewalk, edging: SEM.sidewalk, lots: SEM.terrain, yard: SEM.terrain, under: SEM.sidewalk,
  facade: SEM.building, people: SEM.person, umbrella: SEM.person,
};
for (const k of ['crown', 'bush', 'shrub', 'hedge', 'weed', 'ginkgo']) for (const n of ['', '1', '2']) CLASS[k + n] = SEM.vegetation;
for (const k of ['paint', 'cabin', 'glass', 'plate', 'rim', 'tyre', 'wheel', 'disc', 'dark', 'caliper', 'spring', 'steel']) CLASS[k] = SEM.vehicle;
/** The parts kit (town/kit.js) builds houses, poles and lamps: what it is goes by the mesh, but trunks and beds stand among them. */
const kit = (label) => (label >= 8 ? String(label) : `m == 25 ? ${SEM.vegetation} : m == 26 ? ${SEM.terrain} : ${label}`);

/** The scene once more, every surface as its class, twice as fine as the picture and then put together by fours, as the picture is. */
class Labels {
  constructor({ stage, THREE, pilot }) {
    Object.assign(this, { stage, pilot, seen: new Map() }); const { aw, ah } = pilot; this.rt = new THREE.WebGLRenderTarget(2 * aw, 2 * ah, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, type: THREE.UnsignedByteType, depthBuffer: true }); this.px = new Uint8Array(16 * aw * ah); this.map = new Uint8Array(aw * ah);
  }
  /** The label material of a mesh, or null. */
  of(o) {
    const m = o.material, name = m.name, own = o.userData.label; let by = this.seen.get(m); if (!by) this.seen.set(m, by = new Map()); if (by.has(own)) return by.get(own);
    let c = name === 'town' ? kit(own ?? SEM.building) : own !== undefined ? own : CLASS[name]; if (c === undefined || !m.userData.opts) throw new Error(`teach.js: 「${name}」という材質に分類がありません`);
    const q = c === null ? null : labelMaterial(m, String(c)); by.set(own, q); return q;
  }
  /** Four to one: what most of them are; a lit lamp shines through however little of it there is. */
  vote() {
    const { px, map, pilot: { aw, ah } } = this, W = 8 * aw; for (let y = 0, i = 0; y < ah; y++) for (let x = 0, o = 2 * y * W; x < aw; x++, i++, o += 8) {
      const a = px[o], b = px[o + 4], c = px[o + W], d = px[o + W + 4]; if (a === b && b === c && c === d) { map[i] = a; continue; } const lamp = [a, b, c, d].find((k) => k >= SEM.red && k <= SEM.green); map[i] = lamp !== undefined ? lamp : a === b || a === c || a === d ? a : b === c || b === d ? b : c === d ? c : a; }
  }
  /** shots: as Pilot.shoot takes them; body: where they hang. */
  take(shots, body) {
    const { stage, rt, pilot } = this, r = stage.r, back = []; stage.world.scene.traverse((o) => { if (!o.isMesh || !o.visible) return; const q = this.of(o); back.push([o, o.material]); if (q) o.material = q; else o.visible = false; });
    rt.viewport.set(0, 0, rt.width, rt.height); r.setRenderTarget(rt); r.clear(); pilot.shots.forEach((q, i) => { pilot.aim(shots[i], body); rt.viewport.set(2 * q.x, 0, 2 * q.w, 2 * q.h); r.setRenderTarget(rt); stage.view(pilot.cam, 2 * q.w, 2 * q.h); r.render(stage.world.scene, pilot.cam); }); r.setRenderTarget(null);
    for (const [o, m] of back) { o.material = m; o.visible = true; } r.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, this.px); this.vote();
    return pilot.rig.map((g, k) => {
      const list = pilot.shots.filter((q) => q.k === k), W = 320, H = 160, out = new Uint8Array(W * H), at = (q, x, y) => this.map[(q.h - 1 - y) * pilot.aw + q.x + x];
      if (!g.cyl) { const [q] = list; for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) out[i] = at(q, x, y); return out; }
      const w = list[0].w, h = list[0].h; for (let i = 0; i < out.length; i++) { const x = clamp(Math.round(g.cyl.mapX[i]), 0, list.length * w - 1), y = clamp(Math.round(g.cyl.mapY[i]), 0, h - 1), n = Math.floor(x / w); out[i] = at(list[n], x - n * w, y); } return out;
    });
  }
}
const b64 = (a) => { let s = ''; for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode.apply(null, a.subarray(i, i + 0x8000)); return btoa(s); };
// how far the car of physics/vehicle.js leans, once it has settled, for each m/s2 forwards (nose up) and to the left (measured at -5 to 1.5 and at 1 to 1.6 m/s2)
const LEAN = { pitch: 0.0036, roll: 0.0077 }, STILL = 0.12, FAR = 1e5;

/** KS: main.js. Answers {town(junctions), frame(q)}. */
export async function teacher(KS) {
  const { stage, F, THREE, T, forest, car, V, pilot, others, air, lens, state, band } = KS, org = T.origin, cam = new THREE.PerspectiveCamera(62, 2, 0.1, 2800), labels = new Labels(KS), folk = forest.folk ? forest.folk.people : [];
  let last = null, turn = 0; others.slot.clear(); for (const c of others.cars) c.root.visible = false; for (const p of folk) p.x = p.x0 = FAR;
  /** A new drive: hour and road, and other people behind the numbers. */
  function begin({ sky, road, hour, folk: n = 0 } = {}) { if (sky) state.sky = sky; if (road) state.road = road; state.hour = hour || undefined; KS.light(); turn = n; last = null; pilot.E = 0.6; for (const p of folk) p.x = p.x0 = FAR; for (const [, c] of others.slot) c.root.visible = false; others.slot.clear(); }
  /** ped: [id, x, y, yaw, height, phase, speed] each. */
  function people(ped) {
    if (!folk.length) return; const n = folk.length, on = new Set();
    for (const [id, x, y, yaw, height, phase, speed] of ped.slice(0, n)) { const k = (id * 7 + turn) % n, p = folk[n % 7 ? k : (id + turn) % n]; on.add(p); Object.assign(p, { x, y, yaw, height, phase, vel: speed, speed: Math.max(speed, 1), rest: speed < 0.1 ? 1 : 0, x0: x, y0: y, yaw0: yaw, phase0: phase, jump: true }); } for (const p of folk) if (!on.has(p)) p.x = p.x0 = FAR;
  }
  /** Puts up the moment q: ego [x, y, yaw, v, acceleration, sideways acceleration], veh rows as traffic.drawList(), ped as above, t. */
  function put(q) {
    const [x, y, yaw, v, a = 0, w = 0] = q.ego, t = q.t, dt = last === null ? 0.1 : clamp(t - last, 1e-3, 1); V.reset({ x, y, yaw }, v); V.steer = 0; car.fromVehicle(V, org);
    car.body.quaternion.multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(clamp(w, -6, 6) * LEAN.roll, 0, clamp(a, -7, 3) * LEAN.pitch))); car.cut();
    if (forest.signals) forest.signals.update(t); others.update(q.veh, { x, y }, last === null ? 0 : dt, true); if (forest.traffic) forest.traffic(q.veh, others.slot); if (forest.roll) forest.roll(); people(q.ped || []);
    const night = state.sky === 'night', p = car.body.position, fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(car.body.quaternion); car.lights({ brake: a < -0.4 || v < 0.2 ? 1 : 0, on: night ? 0.3 : 1 }); KS.under(); KS.lamps(); band.mesh.visible = false;
    cam.position.set(p.x, p.y + 1.55, p.z).addScaledVector(fwd, 0.6); cam.up.set(0, 1, 0); cam.lookAt(cam.position.x + fwd.x, cam.position.y - 0.05, cam.position.z + fwd.z); cam.updateMatrixWorld(); air.update(Math.min(dt, 0.2), V, car, fwd.clone().multiplyScalar(v), lens);
    stage.fog.floor = p.y - 5; forest.update(cam.position, p, true); if (forest.people) { forest.people.rain = state.road === 'rain'; forest.people.update(cam, p, fwd, 1, t, night); }
    stage.prepare(cam, p, { time: t, prev: t - 1 / 30, hide: [car.root, band.mesh, air.motes, air.rain, air.spray, air.leaves], cut: true }); last = t;
  }
  /** The cameras where a car displaced by offset (m to the left, rad to the left, rad down) would have them: [body, shots]. */
  function moved([dl, dyaw, dpitch] = [0, 0, 0]) {
    const p = car.body.position.clone(), q = car.body.quaternion.clone(), yaw = V.car.yaw; p.x -= Math.sin(yaw) * dl; p.z -= Math.cos(yaw) * dl; q.premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), dyaw)); return [{ p, q }, pilot.shots.map(({ s }) => (dpitch ? { ...s, pitch: s.pitch + dpitch * 180 / Math.PI } : s))];
  }
  /** One frame: {views: [{rgb, sem}] of every camera, 320 x 160, top row first}. The exposure goes on from the last one, as in a car that drives; after a jump it settles first. */
  function frame(q) {
    const t0 = performance.now(); if (stage.lost) throw new Error('グラフィックスが止まりました'); if (q.reset) begin(q.light || {}); put(q); const [body, shots] = moved(q.offset || undefined), r = stage.r; pilot.daylight(V.car); pilot.eyes(true); let n = 0, e;
    do { pilot.shots.forEach((_, i) => pilot.shoot(i, shots[i], body)); pilot.develop(); r.readRenderTargetPixels(pilot.atlas, 0, 0, pilot.aw, pilot.ah, pilot.px); e = pilot.E; pilot.assemble(); } while (Math.abs(Math.log(pilot.E / e)) > STILL && ++n < 16);
    const sem = q.labels === false ? null : labels.take(shots, body); pilot.eyes(false); return { views: pilot.rgb.map((a, k) => ({ w: 320, h: 160, rgb: b64(a), ...(sem ? { sem: b64(sem[k]) } : {}) })), lights: forest.signals.heads.map((h) => h.state), E: e, mean: pilot.mean, tries: n + 1, ms: performance.now() - t0 };
  }
  /** Takes over the timing of the lights; what the simulator has to know of the town: its houses, for who can see whom. */
  const town = (junctions = []) => { for (const j of junctions) for (const h of forest.signals.heads) if (h.s.junction === j.id) Object.assign(h.J, j); return { seed: KS.api.seed, houses: Array.from(forest.layout.houses, (v) => Math.round(v * 100) / 100), people: folk.length, heads: forest.signals.heads.map((h) => [h.s.junction, h.s.phase]) }; };
  return { town, frame };
}

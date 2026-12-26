// Where the picture is taken from. Each view is a real way of filming a car: a mount bolted to the body (its vibration
// is the suspension's), a head on a neck, a camera car on an elastic arm, a drone, an operator with a long lens at the
// roadside who follows by hand and is always a little late. The opening is one continuous push from above the crowns
// down to the tyre's contact patch.
import * as THREE from 'three';
import { SENSOR } from './lens.js';
import { clamp, lerp, noise2, smooth } from '../physics/noise.js';

const V3 = THREE.Vector3, Q4 = THREE.Quaternion, DEG = Math.PI / 180;
const base = { sensor: SENSOR.full, blades: 9, straight: 0.35, squeeze: 1, k1: 0, k2: 0, ca: 0.0045, vignette: 0.8, flare: 1, bloom: 0.06, grain: 0.020, readout: 0.008, shutter: 1 / 96, nearest: 2, comp: 0, look: 1, sharp: 0.35, bars: 0, near: 0.05, af: 6 };
export const VIEWS = {
  chase: { name: '追走', en: 'CHASE CAR', lens: { ...base, f: 35, N: 2.8, squeeze: 0.82 } },
  driver: { name: '運転席', en: 'DRIVER', lens: { ...base, f: 24, N: 4, nearest: 0.5, grain: 0.016, k1: -0.02, comp: 0.1 } },
  dash: { name: 'ドラレコ', en: 'DASHCAM', lens: { ...base, sensor: SENSOR.phone, f: 3.3, N: 1.8, k1: -0.42, k2: 0.10, readout: 0.026, ca: 0.009, vignette: 1.0, grain: 0.045, sharp: 1.1, shutter: 1 / 120, look: 0.25, flare: 1.4, near: 0.08 } },
  wheel: { name: '足まわり', en: 'WHEEL', lens: { ...base, sensor: SENSOR.half, f: 7.4, N: 4, k1: -0.12, readout: 0.016, nearest: 0.5, grain: 0.03, shutter: 1 / 240, near: 0.03 } },
  tele: { name: '沿道', en: 'ROADSIDE 300mm', lens: { ...base, f: 200, N: 2.8, blades: 9, straight: 0.15, af: 4.5, shutter: 1 / 125, nearest: 4, flare: 1.2 } },
  lead: { name: '先導', en: 'LEAD CAR', lens: { ...base, f: 85, N: 2, straight: 0.2, squeeze: 0.8, nearest: 2.5 } },
  drone: { name: 'ドローン', en: 'DRONE', lens: { ...base, f: 24, N: 4, k1: -0.02, nearest: 5 } },
  orbit: { name: '自由', en: 'ORBIT', lens: { ...base, f: 50, N: 2.8 } },
};
export const ORDER = ['auto', 'chase', 'driver', 'dash', 'wheel', 'tele', 'lead', 'drone', 'orbit'];

/** Critically damped-ish spring on a vector. */
class Spring { constructor(f, z = 1) { this.w = 2 * Math.PI * f; this.z = z; this.x = new V3(); this.v = new V3(); this.t = new V3(); } set(p) { this.x.copy(p); this.v.set(0, 0, 0); return this; } to(goal, dt, feed = null) { const n = Math.max(1, Math.ceil(dt * this.w / 0.4)), h = dt / n; for (let i = 0; i < n; i++) { this.t.copy(goal).sub(this.x).multiplyScalar(this.w * this.w).addScaledVector(this.v, -2 * this.z * this.w); if (feed) this.t.addScaledVector(feed, 2 * this.z * this.w); this.v.addScaledVector(this.t, h); this.x.addScaledVector(this.v, h); } return this.x; } }
const wob = (t, s) => noise2(t, s * 7.3) - 0.5;

export class Director {
  constructor({ road, terrain, trees, bushes = [], org, lens }) {
    Object.assign(this, { road, terrain, org, lens }); this.cam = new THREE.PerspectiveCamera(40, 16 / 9, 0.05, 3000); this.mode = 'auto'; this.view = null; this.t = 0; this.orbit = { yaw: 2.6, pitch: 0.22, dist: 7 }; this.zoom = 1; this.look = [0, 0];
    this.far = 3200; this.lanes = road.town || road.tight;      // lanes: a following camera drives the road, not the straight line behind the car
    this.off0 = road.lane ?? 1.7; this.arm = new Spring(0.55, 0.95); this.aimS = new Spring(1.6, 0.9); this.head = new Spring(2.1, 0.42); this.mount = new Spring(19, 0.10); this.hand = new Spring(1.25, 0.75); this.dr = new Spring(0.35, 1); this.yaw = 0; this.cuts = 0; this.fade = 1; this.shake = 0; this.prevQ = new Q4(); this.vel = [0, 0];
    this.grid = new Map(); for (const t of trees) { const k = `${Math.floor(t.x / 10)},${Math.floor(t.z / 10)}`; if (!this.grid.has(k)) this.grid.set(k, []); this.grid.get(k).push([t.x, t.z, 0.85 * t.sc]); }
    this.bush = new Map(); for (const t of bushes) { const k = `${Math.floor(t.x / 10)},${Math.floor(t.z / 10)}`; if (!this.bush.has(k)) this.bush.set(k, []); this.bush.get(k).push([t.x, t.z, t.r]); }
  }
  /** Is a trunk between a and b (plan)? */
  blocked(a, b, extra = 0.4, low = false) {
    const dx = b.x - a.x, dz = b.z - a.z, L = Math.hypot(dx, dz) || 1, seen = new Set();
    for (let s = 0; s <= L; s += 5) { const x = a.x + dx * s / L, z = a.z + dz * s / L; for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) { const k = `${Math.floor(x / 10) + i},${Math.floor(z / 10) + j}`; if (seen.has(k)) continue; seen.add(k); for (const [tx, tz, r] of [...(this.grid.get(k) || []), ...(low ? this.bush.get(k) || [] : [])]) { const u = clamp(((tx - a.x) * dx + (tz - a.z) * dz) / (L * L), 0, 1); if (Math.hypot(a.x + dx * u - tx, a.z + dz * u - tz) < r + extra) return true; } } }
    return false;
  }
  ground(x, z) { return this.terrain.heightAt(x + this.org[0], this.org[1] - z); }
  /** Point beside the road: s, d (left +), h above the ground there. */
  at(s, d, h) { const p = this.road.at(s), x = p.x - Math.sin(p.th) * d, y = p.y + Math.cos(p.th) * d; return new V3(x - this.org[0], this.terrain.heightAt(x, y) + h, this.org[1] - y); }
  /** The middle of the lane at s. */
  lane(s, dir = 1) { return this.road.tight ? this.road.off(s) : -dir * this.off0; }
  /** In a tunnel: keep a camera off its lining. */
  within(e, c) { const R = this.road, q = R.project(e.x + this.org[0], this.org[1] - e.z, c.s, [0, 0]); if (R.inside(q[0]) < -1) return e; const p = R.at(q[0]), w = R.half(q[0]) - 0.1, d = clamp(q[1], -w, w), z = R.level(q[0]); e.x = p.x - Math.sin(p.th) * d - this.org[0]; e.z = this.org[1] - p.y - Math.cos(p.th) * d; e.y = clamp(e.y, z + 0.12, z + 4.6); return e; }
  /** Distance along the road from s = b to s = a (a town's route is a ring). */
  along(a, b) { return this.road.gap ? this.road.gap(a, b) : a - b; }
  /** In town: keep a camera out of the houses and off the garden walls, over ground that belongs to the street. */
  free(e, m = 0.4, low = 7.5) { const R = this.road; if (!R.town || (R.land ? e.y - this.ground(e.x, e.z) : e.y) > low) return e; for (let i = 0; i < 4; i++) { const x = e.x + this.org[0], y = this.org[1] - e.z, d = R.pubSd(x, y); if (d >= m) break; const [gx, gy] = R.grad(R.pub, x, y), l = Math.hypot(gx, gy); if (l < 0.05) break; e.x += gx / l * (m - d); e.z -= gy / l * (m - d); } return e; }
  setMode(m) { this.mode = m; if (m === 'auto') this.next = 0; else this.view = null; }      // the next update cuts to it

  cut(name, c = this.last) {
    this.view = name; this.lens.set({ drops: this.lens.drops, manualEV: undefined, ...VIEWS[name].lens }); this.t = 0; this.hard = true; this.cuts++; this.zoom = name === 'orbit' ? this.zoom : 1; if (!c) return;
    const f = c.fwd, up = new V3(0, 1, 0), side = new V3().crossVectors(f, up); this.yaw = Math.atan2(f.x, f.z);
    if (name === 'chase') { this.off = [-7.4, 1.75, (this.cuts % 2 ? 0.9 : -0.6)]; this.arm.set(this.chaseAt(c)); this.arm.v.copy(c.vel); this.aimS.set(c.p.clone().addScaledVector(f, 4).add(new V3(0, 0.9, 0))); this.aimS.v.copy(c.vel); }
    if (name === 'lead') { this.off = [7.2 + 3 * (this.cuts % 3) * 0.5, 0.75, this.cuts % 2 ? 1.5 : -1.2]; this.arm.set(this.chaseAt(c)); this.arm.v.copy(c.vel); this.aimS.set(c.p.clone().add(new V3(0, 0.72, 0))); this.aimS.v.copy(c.vel); }
    if (name === 'drone') { this.off = this.road.tight ? (this.cave || this.cuts % 3 === 1 ? [-10, 4.4, 0] : [-15, 43, this.cuts % 2 ? 6 : -6]) : this.road.bank ? [-17 - 6 * (this.cuts % 2), 8 + 5 * (this.cuts % 2), this.cuts % 2 ? 7 : -6] : this.road.town ? [-9.5 - 2 * (this.cuts % 2), 4.3, 0] : [-11, 6.5 + 3 * (this.cuts % 2), this.cuts % 2 ? 4 : -3.5]; this.dr.set(this.chaseAt(c)); this.dr.v.copy(c.vel); this.aimS.set(c.p.clone().addScaledVector(f, 7)); this.aimS.v.copy(c.vel); }
    if (name === 'tele') this.post(c);
    this.head.set(new V3()); this.mount.set(new V3()); void side;
  }
  chaseAt(c) {
    // in town the camera car drives the same lanes: it is so many metres behind or ahead along the route
    if (this.road.town || (this.lanes && this.off[1] < 9)) { const [a, h, r] = this.off, s = c.s + a, room = (k) => Math.max(0, this.road.edge(s, k) - 0.7), g = this.at(s, clamp((this.road.tight ? this.road.off(s) : 0) - r, -room(-1), room(1)), 0); g.y = Math.max(g.y, c.p.y - 0.1) + h; return g; }
    const [a, h, r] = this.off, f = new V3(Math.sin(this.yaw), 0, Math.cos(this.yaw)), s = new V3(-f.z, 0, f.x), g = c.p.clone().addScaledVector(f, a).addScaledVector(s, r); const road = c.p.y + (g.clone().sub(c.p).dot(c.fwd)) * c.fwd.y / Math.max(0.5, Math.hypot(c.fwd.x, c.fwd.z)); g.y = Math.max(road + h, this.ground(g.x, g.z) + (h > 20 ? 25 : 0.35)); return g; }
  /** How fast the goal of a following camera moves. */
  pace(g, dt, hard, c) { if (!this.lanes || (this.off[1] > 9 && !this.road.town)) return c.vel; if (hard || !this.g0) { this.g0 = g.clone(); return c.vel; } const v = g.clone().sub(this.g0).divideScalar(Math.max(dt, 1e-3)); this.g0.copy(g); return v.length() > 30 ? c.vel : v; }
  /** A place at the roadside ahead with a free line of sight to where the car will be. */
  post(c) {
    let best = null; for (let k = 0; k < (this.lanes ? 44 : 26); k++) { const town = this.road.town, ahead = this.lanes ? 24 + 5 * (k % 11) : 48 + 5 * (k % 9), s = c.s + c.dir * ahead, side = k % 2 ? 1 : -1, d = side * (town ? this.road.edge(s, side) + 0.15 * ((k * 0.618) % 1) : (this.road.tight ? this.road.half(s) : this.road.hw) + 0.05 + 0.25 * ((k * 0.618) % 1)), e = this.at(s, d, 0.55 + 1.1 * ((k * 0.381) % 1)); let free = 0; for (let q = 0; q < 8; q++) { const t = c.s + c.dir * (6 + q * (ahead + 14) / 8), p = this.at(t, this.lane(t, c.dir), 0.7); let ok = !this.blocked(e, p, 0.2, true); for (let m = 1; m < 7 && ok; m++) { const x = e.x + (p.x - e.x) * m / 7, z = e.z + (p.z - e.z) * m / 7; if (this.ground(x, z) + 0.12 > e.y + (p.y - 0.35 - e.y) * m / 7 || (town && this.road.pubSd(x + this.org[0], this.org[1] - z) < 0.35)) ok = false; } if (ok) free++; } let near = 9; for (const [k2, a] of this.grid) { void k2; for (const [x, z, r] of a) near = Math.min(near, Math.hypot(x - e.x, z - e.z) - r); } const score = free + (near < 0.6 ? -20 : 0) + 0.02 * k; if (!best || score > best.score) best = { score, e, s }; }
    this.stand = best; this.hand.set(c.p.clone().add(new V3(0, 0.7, 0))); this.hand.v.copy(c.vel);
  }
  /** The auto director: holds a view as long as it works, cuts on something happening. */
  choose(c, dt) {
    this.hold = (this.hold ?? 0) + dt; const v = c.v, need = this.next ?? 0; let out = this.hold > need;
    if (this.view === 'tele' && this.stand) { const past = this.along(c.s, this.stand.s) * c.dir; if (past > 16 || (past > -4 && this.hold > 3 && this.stand.e.distanceTo(c.p) > 60)) out = true; else if (past < 10) out = false; if (this.hold > 14) out = true; }
    if (!out) return; const list = this.cave ? ['chase', 'driver', 'lead', 'dash', 'wheel'] : v < 2 ? ['lead', 'chase', 'wheel'] : ['chase', 'tele', 'driver', 'lead', 'wheel', 'drone', 'tele', 'dash', 'chase', 'tele']; this.idx = ((this.idx ?? -1) + 1) % list.length; let n = list[this.idx]; if (n === this.view) n = list[(this.idx + 1) % list.length]; this.hold = 0; this.next = { chase: 9, tele: 12, driver: 8, lead: 7, wheel: 5, drone: 8, dash: 6 }[n]; this.cut(n, c); if (n === 'tele' && this.lanes && this.stand.score < 4) { this.next = 9; this.cut(this.cuts % 2 ? 'chase' : 'lead', c); }      // no clear view from the kerb here
  }

  /** c: {p, q, vel, fwd, v, accF, s, dir, steer, kappa}; returns the camera, posed. */
  update(dt, c, aspect) {
    this.last = c; this.t += dt; const L = this.lens, cam = this.cam, up = new V3(0, 1, 0);
    if (this.intro) return this.push(dt, c, aspect);
    if (this.road.roofs) { const k = this.road.inside(c.s) > -22; if (k !== !!this.cave) { this.cave = k; if (this.view === 'drone' || (this.view === 'tele' && k)) { if (this.mode === 'auto') this.next = this.hold = 0; else if (this.view === 'drone') this.cut('drone', c); if (this.mode === 'auto') this.view = 'none'; } } }
    if (this.mode === 'auto') this.choose(c, dt); else if (this.view !== this.mode) this.cut(this.mode, c); const hard = this.hard; this.hard = false;
    let eye = null, aim = null, roll = 0, focus = null, T = this.t, hh = 0; const on = (a) => new V3(...a).applyQuaternion(c.q).add(c.p), yawTo = Math.atan2(c.fwd.x, c.fwd.z);
    let dy = yawTo - this.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); this.yaw += dy * (1 - Math.exp(-dt * (this.view === 'drone' ? 0.9 : 2.4)));
    if (this.view === 'chase' || this.view === 'lead') {
      const g = this.chaseAt(c); eye = this.free(this.arm.to(g, dt, this.pace(g, dt, hard, c)).clone()); const lead = this.view === 'chase'; aim = this.aimS.to(lead ? c.p.clone().addScaledVector(c.fwd, 3.4).add(new V3(0, 0.95, 0)) : c.p.clone().add(new V3(0, 0.66, 0)).addScaledVector(c.fwd, 0.7), dt, c.vel).clone(); focus = eye.distanceTo(on(lead ? [-2.1, 0.9, 0] : [1.9, 0.7, 0])); hh = 0.0016; const rg = this.road.rough(c.s - c.dir * 7, 1.7) - this.road.rough(c.s, 1.7); eye.y += rg * 0.5;
    } else if (this.view === 'drone') { { const g = this.chaseAt(c); eye = this.free(this.dr.to(g, dt, this.pace(g, dt, hard, c)).clone()); } aim = this.aimS.to(c.p.clone().addScaledVector(c.fwd, 9), dt, c.vel).clone(); focus = eye.distanceTo(c.p); hh = 0.0008; roll = -c.kappa * c.v * c.v * 0.012; }
    else if (this.view === 'tele') {
      eye = this.stand.e.clone(); const tgt = on([0.9, 0.72, 0]), react = new V3(wob(T * 0.7, 3) * 0.7, wob(T * 0.9, 5) * 0.22, wob(T * 0.6, 9) * 0.7); aim = this.hand.to(tgt.clone().add(react), dt, c.vel).clone(); const d = eye.distanceTo(c.p); L.f = clamp(this.zoomT ?? 200, 70, 300); this.zoomT = lerp(this.zoomT ?? 200, clamp(d * 5.2, 70, 300), hard ? 1 : 1 - Math.exp(-dt * 0.9)); if (hard) { this.zoomT = clamp(d * 5.2, 70, 300); L.f = this.zoomT; } focus = eye.distanceTo(on([1.8, 0.7, 0])); hh = 0.0009 * 85 / L.f + 0.00025;
    } else if (this.view === 'driver') {
      // the head: thrown by the body's accelerations on a neck, the eyes steadied against the road
      const a = c.accF, h = this.head.to(new V3(clamp(-a[0] * 0.0085, -0.09, 0.09), clamp(-(a[2] - 9.81) * 0.0045, -0.05, 0.05), clamp(a[1] * 0.0095, -0.09, 0.09)), dt); eye = on([-0.14 + h.x, 1.205 + h.y, 0.365 + h.z]); const w = 1.0 + c.v * 1.3, gaze = this.at(c.s + c.dir * (w + 6), this.lane(c.s + c.dir * (w + 6), c.dir) * 0.91, 1.15), str = on([12, 1.12, 0.365]); aim = str.lerp(gaze.sub(eye).normalize().multiplyScalar(12).add(eye), 0.62); up.set(0, 1, 0).applyQuaternion(c.q).lerp(new V3(0, 1, 0), 0.6).normalize(); focus = clamp(8 + c.v * 1.6, 6, 40); if (hard) this.ga = aim.clone(); aim = this.ga.lerp(aim, 1 - Math.exp(-dt * 7)).clone(); this.ga.copy(aim);
    } else if (this.view === 'dash') { const a = c.accF, m = this.mount.to(new V3(0, -(a[2] - 9.81) * 0.00030, a[1] * 0.0002), dt); eye = on([0.40, 1.315 + m.y, 0.05 + m.z]); aim = on([6, 0.93 + m.y * 26, 0.05 + m.z * 20]); up.applyQuaternion(c.q); focus = 6; }
    else if (this.view === 'wheel') { const m = this.mount.to(new V3(0, -(c.accF[2] - 9.81) * 0.0005, 0), dt), alt = this.cuts % 2; eye = on(alt ? [0.05, 0.40 + m.y, 1.24] : [2.55, 0.33 + m.y, 1.30]); aim = on(alt ? [1.55, 0.27 - m.y * 6, 0.86] : [1.0, 0.33 - m.y * 6, 0.80]); up.applyQuaternion(c.q); focus = 1.2; }
    else { const o = this.orbit, cp = Math.cos(o.pitch), dir = new V3(Math.cos(o.yaw) * cp, Math.sin(o.pitch), Math.sin(o.yaw) * cp); if (hard) this.aimS.set(c.p).v.copy(c.vel); const ctr = this.aimS.to(c.p.clone().add(new V3(0, 0.65, 0)), dt, c.vel).clone(); const yq = new Q4().setFromAxisAngle(new V3(0, 1, 0), this.yaw - Math.PI / 2); eye = dir.applyQuaternion(yq).multiplyScalar(o.dist).add(ctr); eye.y = Math.max(eye.y, this.ground(eye.x, eye.z) + 0.15); aim = ctr; focus = Math.max(0.2, eye.distanceTo(ctr) - 0.8); }
    if (this.cave && ['chase', 'lead', 'drone', 'orbit'].includes(this.view)) this.within(eye, c);
    // hands: slow drift and a fast tremor
    if (hh) { const d = eye.distanceTo(aim); aim.x += d * hh * (9 * wob(T * 0.8, 1) + 2.2 * wob(T * 6.1, 2)); aim.y += d * hh * (7 * wob(T * 0.7, 4) + 2.2 * wob(T * 6.7, 5)); aim.z += d * hh * (9 * wob(T * 0.9, 6) + 2.2 * wob(T * 5.7, 7)); }
    cam.position.copy(eye); cam.up.copy(up); cam.lookAt(aim); if (roll) cam.rotateZ(roll); if (this.zoom !== 1 && this.view !== 'orbit') { this.f0 = VIEWS[this.view].lens.f; if (this.view !== 'tele') L.f = this.f0 * this.zoom; }
    return this.finish(dt, aspect, focus, hard);
  }
  finish(dt, aspect, focus, hard, sharp = hard) {
    const cam = this.cam, L = this.lens; cam.aspect = aspect; cam.fov = L.fov(aspect); cam.near = L.near; cam.far = this.far; cam.updateProjectionMatrix(); cam.updateMatrixWorld(); L.focusOn(focus, dt, sharp);
    const q = cam.quaternion, d = this.prevQ.clone().invert().multiply(q), k = 2 / Math.max(dt, 1e-3) * Math.sign(d.w || 1); this.vel = hard ? [0, 0] : [clamp(d.y * k, -3, 3), clamp(d.x * k, -3, 3)]; this.prevQ.copy(q); this.wasCut = hard; return cam;
  }

  /** The opening: one push over four orders of magnitude, from above the crowns to the rubber on the asphalt. */
  startIntro(c, sec = 15) { this.intro = { t: 0, sec }; this.last = c; this.lens.set({ ...VIEWS.orbit.lens, f: 28, N: 5.6, nearest: 1.5, near: 0.05 }); this.hard = true; this.view = 'intro'; }
  push(dt, c, aspect) {
    const I = this.intro, L = this.lens, hard = this.hard; this.hard = false; I.t += dt; const u = clamp(I.t / I.sec, 0, 1), e = u * u * (3 - 2 * u) * 0.35 + u * 0.65, on = (a) => new V3(...a).applyQuaternion(c.q).add(c.p);
    const d = 150 * (0.27 / 150) ** e, patch = on([1.44, 0.035 + 0.05 * smooth(0.3, 2, 150 * (0.27 / 150) ** e), 0.86]), body = on([0.0, 0.9, 0]), far = smooth(2.5, 60, d);
    // along the road where the crowns leave a gap, turning down to the front left wheel
    const az = lerp(0.62, 2.75, smooth(0.15, 0.85, e)), el = lerp(0.055, 0.30, smooth(3, 22, d)) + 0.13 * smooth(1.6, 0.4, d) + 0.30 * smooth(30, 130, d), dir = new V3(-Math.cos(az) * Math.cos(el), Math.sin(el), Math.sin(az) * Math.cos(el)).normalize(), rd = new V3(-Math.cos(el * 1.6), Math.sin(el * 1.6), 0.02 + 0.05 * Math.sin(e * 6)); dir.lerp(rd, smooth(7, 26, d)).normalize().applyQuaternion(c.q); const ctr = patch.clone().lerp(body, smooth(0.8, 6, d)).lerp(on([14, 1.5, 0]), smooth(20, 120, d) * 0.6), eye = ctr.clone().addScaledVector(dir, d);
    if (d > 5) { const back = (eye.clone().sub(c.p)).dot(c.fwd), rp = this.at(c.s + c.dir * back, -c.dir * this.off0 * lerp(1, 0.12, far), 0), k = smooth(6, 28, d); eye.x = lerp(eye.x, rp.x, k); eye.z = lerp(eye.z, rp.z, k); }
    this.free(eye, Math.min(0.5, d * 0.2), 12);
    eye.y = Math.max(eye.y, (d > 1.5 ? this.ground(eye.x, eye.z) + 0.25 : c.p.y + 0.02)); L.f = lerp(50, 24, far); L.N = lerp(lerp(9, 3.2, smooth(0.3, 1.2, d)), 6.3, smooth(0.6, 6, d)); L.near = Math.min(0.05, d * 0.12); L.nearest = Math.max(0.05, d * 0.5); L.minF = 0.03; L.grain = 0.018; this.scale = d; const cam = this.cam; cam.position.copy(eye); cam.up.set(0, 1, 0); cam.lookAt(ctr); if (I.t > I.sec + 1.6) { this.intro = null; this.view = null; this.next = 0; this.scale = 0; L.minF = 0.3; } return this.finish(dt, aspect, d * 0.985, hard, true);
  }
  /** Metres that `px` pixels cover at the focus plane (the scale bar). */
  span(px, h) { return 2 * Math.tan(this.cam.fov * DEG / 2) * (this.scale || 1) * px / h; }
}

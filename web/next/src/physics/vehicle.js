// The car as a machine: a 14 degree-of-freedom vehicle model, integrated at 1 kHz.
//
//   sprung mass          6   a rigid body on its springs: heave, pitch, roll as well as the plan motion
//   unsprung masses      4   each hub moves on its own between the spring and the tyre's vertical stiffness
//   wheel spin           4   driven by the half shafts, slowed by the brakes and the road
//
// Tyres: magic formula with load sensitivity, combined slip by similarity, relaxation lengths (which also make them hold
// the car on a slope at a standstill). Driveline: torque curve, converter with creep and lock-up, six-speed automatic
// with shift times, front-wheel drive through an open differential. Brakes: pressure lag, front bias, per-wheel ABS.
// Nothing here animates the body: dive, squat, roll, wheel hop and the nod after a stop come out of the forces.
//
// Frame: KeiSim's (x east, y north, z up); body x forward, y left, z up. Wheels: 0 FL, 1 FR, 2 RL, 3 RR.
import { clamp, lerp, smooth } from './noise.js';

export const G = 9.81;
export const SPEC = {
  mass: 1280, mu: [38, 38, 36, 36], Ixx: 520, Iyy: 1720, Izz: 1950,
  L: 2.7, cgAhead: 0.27, cgH: 0.53, track: 1.56, R: 0.318, Iw: 1.15,
  k: [20800, 20800, 18200, 18200], arb: [13500, 8500],
  cBump: [1250, 1250, 1050, 1050], cReb: [2350, 2350, 1950, 1950], vKnee: 0.22, blow: 0.42,
  travel: 0.062, kStop: 1.9e5, hrc: [0.09, 0.16], anti: [0.13, 0.24],
  kt: 215000, ct: 900,
  cAlpha: [72000, 4600], cKappa: 24, relax: [0.16, 0.38], crr: 0.0115, CdA: 0.66,
  gears: [3.82, 2.19, 1.49, 1.09, 0.84, 0.68], final: 3.87, Ie: 0.16, eta: 0.92,
  torque: [[0, 0], [700, 95], [1200, 160], [1700, 200], [4400, 202], [5400, 178], [6300, 140], [6900, 0]],
  brake: [2350, 960], maxSteer: 0.6,
};
const curve = (tab, x) => { for (let i = 1; i < tab.length; i++) if (x <= tab[i][0]) return lerp(tab[i - 1][1], tab[i][1], (x - tab[i - 1][0]) / (tab[i][0] - tab[i - 1][0])); return tab[tab.length - 1][1]; };
const RPM = 30 / Math.PI;

/** Magic formula with unit initial slope and unit peak: grip used (0..1) for a normalised slip s. */
const MF = (s) => { const C = 1.42, B = 1 / C, E = -0.35, x = B * s; return Math.sin(C * Math.atan(x - E * (x - Math.atan(x)))); };

export class Vehicle {
  constructor(road, terrain = null, spec = {}) {
    this.S = { ...SPEC, ...spec }; this.road = road; this.terrain = terrain;
    const S = this.S, a = S.L / 2 - S.cgAhead, b = S.L / 2 + S.cgAhead, t = S.track / 2;
    this.ms = S.mass - S.mu.reduce((p, c) => p + c, 0);
    // hub positions from the centre of gravity at rest
    this.r = [[a, t], [a, -t], [-b, t], [-b, -t]].map(([x, y]) => [x, y, S.R - S.cgH]);
    this.Fs0 = [b, b, a, a].map((l) => this.ms * G * l / S.L / 2);
    this.wheels = this.r.map(() => ({ z: 0, vz: 0, w: 0, spin: 0, kap: 0, tal: 0, steer: 0, Fx: 0, Fy: 0, Fz: 0, c: 0, vc: 0, abs: 1, absOn: false, slip: 0, use: 0,
      g: { z: 0, nx: 0, ny: 0, nz: 1, s: 0, d: 0, mu: 1 }, temp: 40, sv: 0, hub: [0, 0, 0] }));
    this.p = [0, 0, 0]; this.v = [0, 0, 0]; this.q = [1, 0, 0, 0]; this.w = [0, 0, 0]; this.R = new Float64Array(9);
    this.acc = [0, 0, 0]; this.cmd = { steer: 0, accel: -3, hold: true };
    this.reset({ x: 0, y: 0, yaw: 0 }, 0);
  }

  reset({ x, y, yaw }, v = 0) {
    const S = this.S, c = Math.cos(yaw), s = Math.sin(yaw);
    this.hint = this.road.project(x, y)[0];
    const g = {}; const z = [1, -1].map((k) => this.road.contact(x + k * c * S.L / 2, y + k * s * S.L / 2, this.hint, { ...g }, this.terrain).z);
    const pitch = -Math.atan2(z[0] - z[1], S.L);
    this.p = [x + c * S.cgAhead, y + s * S.cgAhead, lerp(z[1], z[0], 0.5 + S.cgAhead / S.L) + S.cgH];
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    this.q = [cy * cp, -sy * sp, cy * sp, sy * cp];
    this.rot();
    this.v = [this.R[0] * v, this.R[3] * v, this.R[6] * v]; this.w = [0, 0, 0];
    this.wheels.forEach((o, i) => {
      const P = this.toWorld(this.r[i]);
      this.road.contact(P[0], P[1], this.hint, o.g, this.terrain);
      Object.assign(o, { z: o.g.z + S.R - (this.Fs0[i] + S.mu[i] * G) / S.kt, vz: this.v[2], w: v / S.R, kap: 0, tal: 0, steer: 0, abs: 1, absOn: false, temp: 40, c: 0, vc: 0 });
    });
    this.gear = 1; this.shiftT = 0; this.we = 80; this.throttle = 0; this.press = 0; this.steer = 0; this.steerV = 0; this.aI = 0; this.aReq = 0; this.odo = 0;
    this.steerTq = 0; this.tDrive = 0; this.lock = 0; this.time = 0; this.acc = [0, 0, 0]; this.accF = [0, 0, G];
    this.cmd = { steer: 0, accel: -3, hold: v < 0.1 };
    for (let k = 0; k < 900 && v < 0.1; k++) this.sub(0.001);       // settle on the springs
    this.odo = 0; this.time = 0;
  }

  rot() {
    const [w, x, y, z] = this.q, R = this.R;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
  }
  toWorld(b) { const R = this.R, p = this.p; return [p[0] + R[0] * b[0] + R[1] * b[1] + R[2] * b[2], p[1] + R[3] * b[0] + R[4] * b[1] + R[5] * b[2], p[2] + R[6] * b[0] + R[7] * b[1] + R[8] * b[2]]; }

  /** Forward speed [m/s], and the car as KeiSim knows it: the wheelbase's centre, heading, speed, steer. */
  get speed() { return this.R[0] * this.v[0] + this.R[3] * this.v[1] + this.R[6] * this.v[2]; }
  get car() {
    const c = this.toWorld([-this.S.cgAhead, 0, 0]);
    return { x: c[0], y: c[1], z: c[2], yaw: Math.atan2(this.R[3], this.R[0]), v: Math.max(0, this.speed), steer: this.steer };
  }

  /** cmd: {steer: road-wheel angle [rad], accel: asked acceleration [m/s2], hold: stand still}. */
  step(dt, cmd) { if (cmd) this.cmd = cmd; const n = Math.max(1, Math.round(dt * 1000)); for (let i = 0; i < n; i++) this.sub(dt / n); }

  /** The driver's feet and hands: turn an asked acceleration into throttle and brake pressure. */
  driver(dt) {
    const S = this.S, v = this.speed, hold = this.cmd.hold && v < 0.35;
    let a = this.cmd.accel;
    if (a < 0 && v < 1.4 && !this.cmd.hard) a = Math.max(a, -0.75 - 1.6 * Math.max(0, v));      // ease off just before the stop
    // jerk: gentle on the throttle, quick on the brake when it matters
    const j = a < this.aReq ? (this.cmd.hard ? 70 : a < -4.5 ? 28 : 7) : this.aReq < -1 ? 9 : 4.5;
    this.aReq += clamp(a - this.aReq, -j * dt, j * dt);
    const along = this.accF[0];                                      // body-frame specific force: includes the slope
    this.aI = hold ? 0 : clamp(this.aI + (this.aReq + this.R[6] * G - along) * 0.9 * dt, -0.7, 0.7);
    let F = S.mass * (this.aReq + this.R[6] * G + this.aI) + 0.6 * S.CdA * v * v + S.crr * S.mass * G;   // (R[6] = sin of the slope)
    if (hold && a <= 0) { this.throttle += (0 - this.throttle) * 20 * dt; this.pedal(0.17, dt); return; }
    const ratio = S.gears[this.gear - 1] * S.final, eng = -0.11 * 200 * ratio * S.eta / S.R;    // engine braking available
    if (F > eng) {
      const Tw = F * S.R, Tmax = curve(S.torque, clamp(this.we * RPM, 900, 6500)) * ratio * S.eta * this.tr;
      const u = clamp((Tw - eng * S.R) / (Tmax - eng * S.R), 0, 1) * this.tc;
      this.throttle += (u - this.throttle) * Math.min(1, dt / 0.09); this.pedal(0, dt);
    } else {
      this.throttle += (0 - this.throttle) * Math.min(1, dt / 0.05);
      this.pedal(clamp((eng - F) * S.R / (2 * (S.brake[0] + S.brake[1])), 0, 1), dt);
    }
  }
  pedal(p, dt) { this.press += (p - this.press) * Math.min(1, dt / (p > this.press ? 0.06 : 0.04)); }

  /** Engine, converter and gearbox: returns the torque on the differential [Nm] for its speed wd [rad/s]. */
  driveline(wd, dt) {
    const S = this.S, ratio = S.gears[this.gear - 1] * S.final, wt = Math.max(0, wd * ratio), v = this.speed;
    // shift: up by speed and throttle, down likewise, 0.35 s with the torque eased
    if (this.shiftT > 0) this.shiftT -= dt;
    else {
      const rpm = wt * RPM, up = 1750 + 3400 * this.throttle ** 1.5, dn = 1080 + 1500 * this.throttle ** 1.5;
      if (rpm > up && this.gear < 6) { this.gear++; this.shiftT = 0.38; } else if (rpm < dn && this.gear > 1 && wt * S.gears[this.gear - 2] / S.gears[this.gear - 1] * RPM < up * 0.93) { this.gear--; this.shiftT = 0.3; }
    }
    const rpm = this.we * RPM, drag = 9 + 0.0042 * rpm;
    const idle = clamp((78 - this.we) * 4, 0, 60);
    const ease = this.shiftT > 0 ? 0.35 + 0.65 * Math.abs(1 - this.shiftT / 0.19) : 1;
    const Te = Math.max(this.throttle * curve(S.torque, rpm), idle) * Math.min(1, ease) - drag;
    // converter: capacity ~ speed^2, up to 1.9x torque at stall; locks up once the speeds are close
    const sr = clamp(wt / Math.max(this.we, 1), 0, 1.4), K = 0.0019 * (v < 1 && this.press > 0.02 ? 0.45 : 1);
    this.lock += ((sr > 0.86 && v > 3.5 && this.shiftT <= 0 ? 1 : 0) - this.lock) * Math.min(1, dt / 0.12);
    this.tr = 1 + 0.85 * clamp(1 - sr / 0.86, 0, 1);
    const slip = this.we - wt, Tc = K * this.we * this.we * clamp(slip / Math.max(this.we, 20) * 5, -1, 1) + this.lock * clamp(slip * 14, -260, 260);
    this.we = clamp(this.we + (Te - Tc) / S.Ie * dt, 55, 720);
    this.engineTq = Te;
    return Tc * this.tr * ratio * S.eta;
  }

  sub(dt) {
    const S = this.S, R = this.R, W = this.wheels, p = this.p, v = this.v, w = this.w;
    this.time += dt;
    // ---- steering: power assist with a rate limit, the column's give under the tyres' aligning torque
    const want = clamp(this.cmd.steer, -S.maxSteer, S.maxSteer);
    const sa = clamp(190 * (want - this.steer) - 26 * this.steerV, -60, 60);
    this.steerV = clamp(this.steerV + sa * dt, -0.95, 0.95); this.steer += this.steerV * dt;
    this.driver(dt);
    const tw = [w[0] * R[0] + w[1] * R[1] + w[2] * R[2], w[0] * R[3] + w[1] * R[4] + w[2] * R[5], w[0] * R[6] + w[1] * R[7] + w[2] * R[8]];   // world spin
    const cur = Math.tan(this.steer) / S.L, give = this.steerTq * 5e-5;
    const Tdiff = this.driveline((W[0].w + W[1].w) / 2, dt);
    this.tDrive = Tdiff;
    let Fx = 0, Fy = 0, Fz = -this.ms * G, Mx = 0, My = 0, Mz = 0, colTq = 0, tcs = 1;
    const comp = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {                                     // spring travel first: the anti-roll bars couple the sides
      const b = this.r[i], az = p[2] + R[6] * b[0] + R[7] * b[1] + R[8] * b[2];
      comp[i] = (W[i].z - az) / R[8];
    }
    for (let i = 0; i < 4; i++) {
      const o = W[i], b = this.r[i], front = i < 2, left = i % 2 === 0;
      const rx = R[0] * b[0] + R[1] * b[1] + R[2] * b[2], ry = R[3] * b[0] + R[4] * b[1] + R[5] * b[2];
      const hx = p[0] + rx, hy = p[1] + ry;
      o.hub[0] = hx; o.hub[1] = hy; o.hub[2] = o.z;
      this.road.contact(hx, hy, this.hint, o.g, this.terrain);
      const g = o.g;
      // ---- suspension
      const rz = R[6] * b[0] + R[7] * b[1] + R[8] * b[2];
      const vaz = v[2] + tw[0] * ry - tw[1] * rx, c = comp[i], vc = (o.vz - vaz) / R[8];
      const cb = vc > 0 ? S.cBump[i] : S.cReb[i], av = Math.abs(vc);
      const Fd = Math.sign(vc) * cb * (av < S.vKnee ? av : S.vKnee + (av - S.vKnee) * S.blow);
      let Fs = this.Fs0[i] + S.k[i] * c + Fd + S.arb[front ? 0 : 1] * (c - comp[i ^ 1]) * 0.5;
      if (c > S.travel) Fs += S.kStop * (c - S.travel) * (1 + 14 * (c - S.travel)); else if (c < -S.travel) Fs += S.kStop * 0.7 * (c + S.travel);
      o.c = c; o.vc = vc;
      // ---- tyre: vertical
      const defl = S.R - (o.z - g.z) * g.nz, N = defl > 0 ? Math.max(0, S.kt * defl - S.ct * (o.vz - (g.nx * v[0] + g.ny * v[1]) * -1)) : 0;
      // ---- tyre: directions on the ground, contact point velocity
      const ack = front ? Math.atan(cur * S.L / (1 - cur * b[1])) + give : 0;
      o.steer = ack;
      const ca = Math.cos(ack), sn = Math.sin(ack);
      let fx = R[0] * ca + R[1] * sn, fy = R[3] * ca + R[4] * sn, fz = R[6] * ca + R[7] * sn;
      const dn = fx * g.nx + fy * g.ny + fz * g.nz; fx -= dn * g.nx; fy -= dn * g.ny; fz -= dn * g.nz;
      const fl = 1 / Math.hypot(fx, fy, fz); fx *= fl; fy *= fl; fz *= fl;
      const lx = g.ny * fz - g.nz * fy, ly = g.nz * fx - g.nx * fz, lz = g.nx * fy - g.ny * fx;
      const cz = g.z - p[2], vx = v[0] + tw[1] * cz - tw[2] * ry, vy = v[1] + tw[2] * rx - tw[0] * cz;
      const vlong = vx * fx + vy * fy + vaz * fz, vlat = vx * lx + vy * ly + vaz * lz;
      const Re = S.R - 0.35 * Math.max(0, defl), vs = o.w * Re - vlong, av2 = Math.abs(vlong);
      // relaxation (implicit): the slip builds up over the first decimetres of rolling
      o.kap = clamp((o.kap + dt * vs / S.relax[0]) / (1 + dt * av2 / S.relax[0]), -1.4, 1.4);
      o.tal = clamp((o.tal - dt * vlat / S.relax[1]) / (1 + dt * av2 / S.relax[1]), -1.6, 1.6);
      let X = 0, Y = 0;
      if (N > 1) {
        const mu = g.mu * (1 - 0.07 * (N - 3100) / 3100), cap = mu * N;
        const sx = S.cKappa * N * o.kap / cap, sy = S.cAlpha[0] * Math.sin(2 * Math.atan(N / S.cAlpha[1])) * o.tal / cap, s = Math.hypot(sx, sy);
        const f = cap * MF(s);
        o.use = MF(s); o.slip = s;
        if (s > 1e-6) { X = f * sx / s; Y = f * sy / s; }
        if (s > 6) { const k = 6 / s; o.kap *= k; o.tal *= k; }          // sliding: the carcass winds up no further
        const lo = 1 - smooth(0.4, 2.4, av2);                          // damping of the standing carcass
        if (lo > 0) { X += clamp(lo * 2600 * vs, -cap, cap); Y -= clamp(lo * 5200 * vlat, -cap, cap); const m = Math.hypot(X, Y); if (m > cap) { X *= cap / m; Y *= cap / m; } }
        if (front) colTq += -Y * (0.034 * Math.max(0, 1 - s / 2.6) + 0.016);
      } else { o.use = 0; o.slip = 0; }
      o.sv = Math.hypot(vs, vlat);
      // ---- wheel spin
      if (front && o.kap > 0.12 && this.throttle > 0.05) tcs = Math.min(tcs, 1 - smooth(0.12, 0.35, o.kap));
      // ABS: the valves aim for the torque that keeps the slip near the tyre's peak, as fast as they can move
      if (av2 > 1.2 && this.press > 0.02) {
        const full = this.press * S.brake[front ? 0 : 1], goal = clamp((Math.max(0, -X) * Re + 5200 * (o.kap + 0.105)) / full, 0.05, 1);
        o.absOn = goal < 0.97;
        o.abs = clamp(o.abs + clamp(goal - o.abs, -30 * dt, 11 * dt), 0.05, 1);
      } else { o.absOn = false; o.abs = Math.min(1, o.abs + 8 * dt); }
      const Tb = this.press * o.abs * S.brake[front ? 0 : 1], Td = front ? Tdiff / 2 : 0;
      const free = Td - X * Re - S.crr * N * Re * clamp(o.w * 4, -1, 1);
      const wn = o.w + free / S.Iw * dt, br = Tb / S.Iw * dt;
      o.w = Math.abs(wn) <= br ? 0 : wn - Math.sign(wn) * br;
      o.spin = (o.spin + o.w * dt) % (2 * Math.PI);
      o.temp += (Tb * Math.abs(o.w) / 2900 - (o.temp - 20) * (0.006 + 0.0011 * av2)) * dt;
      // ---- links: what the roll centre and the anti-dive geometry carry past the springs
      const V = -Y * S.hrc[front ? 0 : 1] / b[1] + (front ? -X : X) * S.anti[front ? 0 : 1];
      const up = Fs + V;
      o.vz += ((N * g.nz - Fs * R[8] - V) / S.mu[i] - G) * dt; o.z += o.vz * dt;
      o.Fx = X; o.Fy = Y; o.Fz = N;
      // ---- on the body: the tyre's plan forces at the patch, the spring and link force along the body's z
      const ax = X * fx + Y * lx + N * g.nx, ay = X * fy + Y * ly + N * g.ny, az = X * fz + Y * lz;
      Fx += ax + up * R[2]; Fy += ay + up * R[5]; Fz += az + up * R[8];
      Mx += ry * az - cz * ay + ry * up * R[8] - rz * up * R[5]; My += cz * ax - rx * az + rz * up * R[2] - rx * up * R[8]; Mz += rx * ay - ry * ax;
    }
    this.tc = this.tc === undefined ? 1 : this.tc + (tcs - this.tc) * Math.min(1, dt / 0.03);
    this.steerTq += (colTq - this.steerTq) * Math.min(1, dt / 0.01);
    // ---- air
    const sp = Math.hypot(v[0], v[1], v[2]), D = 0.6 * S.CdA * sp;
    Fx -= D * v[0]; Fy -= D * v[1]; Fz -= D * v[2];
    // ---- rigid body (the plan motion carries the hubs' mass along)
    const ax = Fx / S.mass, ay = Fy / S.mass, az = Fz / this.ms;
    v[0] += ax * dt; v[1] += ay * dt; v[2] += az * dt;
    p[0] += v[0] * dt; p[1] += v[1] * dt; p[2] += v[2] * dt;
    const T = [Mx * R[0] + My * R[3] + Mz * R[6], Mx * R[1] + My * R[4] + Mz * R[7], Mx * R[2] + My * R[5] + Mz * R[8]];
    w[0] += (T[0] - (S.Izz - S.Iyy) * w[1] * w[2]) / S.Ixx * dt;
    w[1] += (T[1] - (S.Ixx - S.Izz) * w[2] * w[0]) / S.Iyy * dt;
    w[2] += (T[2] - (S.Iyy - S.Ixx) * w[0] * w[1]) / S.Izz * dt;
    const [q0, q1, q2, q3] = this.q, h = dt / 2;
    this.q = [q0 - h * (w[0] * q1 + w[1] * q2 + w[2] * q3), q1 + h * (w[0] * q0 + w[2] * q2 - w[1] * q3), q2 + h * (w[1] * q0 - w[2] * q1 + w[0] * q3), q3 + h * (w[2] * q0 + w[1] * q1 - w[0] * q2)];
    const m = 1 / Math.hypot(...this.q); this.q = this.q.map((x) => x * m);
    this.rot();
    this.hint = W[0].g.s; this.odo += sp * dt;
    // specific force in the body frame (what an accelerometer and a neck feel)
    const gx = ax, gy = ay, gz = az + G, k = Math.min(1, dt / 0.012), A = this.accF;
    A[0] += (gx * R[0] + gy * R[3] + gz * R[6] - A[0]) * k; A[1] += (gx * R[1] + gy * R[4] + gz * R[7] - A[1]) * k; A[2] += (gx * R[2] + gy * R[5] + gz * R[8] - A[2]) * k;
  }

  /** Body attitude against the road plane [rad]: pitch (nose up +) and roll (left side up +), from the spring travel. */
  attitude() { const c = this.wheels.map((o) => o.c), S = this.S; return { pitch: (c[2] + c[3] - c[0] - c[1]) / 2 / S.L, roll: (c[1] + c[3] - c[0] - c[2]) / 2 / S.track }; }
}

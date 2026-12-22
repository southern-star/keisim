// Checks of the vehicle model without a browser:  node web/next/tools/physics_check.mjs
// Each line compares a manoeuvre with what a real compact car does.
import fs from 'node:fs';
import { prepareTown } from '../../src/town.js';
import { Road, Terrain } from '../src/physics/road.js';
import { G, Vehicle } from '../src/physics/vehicle.js';

const T = prepareTown(JSON.parse(fs.readFileSync(new URL('../../towns/town_scenic_forest_v1.json', import.meta.url))));
const road = new Road(T), terrain = new Terrain(road);
// a flat, smooth proving ground with the same interface
const pad = (mu = 1.02, grade = 0) => ({ project: (x, y) => [x, y], contact: (x, y, h, g) => Object.assign(g, { z: grade * x, nx: -grade / Math.hypot(1, grade), ny: 0, nz: 1 / Math.hypot(1, grade), s: x, d: y, mu }) });
let bad = 0;
const check = (name, val, lo, hi, unit = '') => { const ok = val >= lo && val <= hi && Number.isFinite(val); if (!ok) bad++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(56)} ${val.toFixed(3)} ${unit}  (${lo} .. ${hi})`); };
const deg = 180 / Math.PI;

{ const c = new Vehicle(pad()); c.step(2, { steer: 0, accel: -3, hold: true });
  check('static: sum of wheel loads / weight', c.wheels.reduce((a, o) => a + o.Fz, 0) / (c.S.mass * G), 0.995, 1.005);
  check('static: front axle share', (c.wheels[0].Fz + c.wheels[1].Fz) / (c.S.mass * G), 0.58, 0.62);
  check('static: ride height error', (c.p[2] - c.S.cgH) * 1000, -20, 8, 'mm');
  const z0 = c.p[2]; c.v[2] = -0.5; let zc = [], last = c.p[2] - z0; for (let i = 0; i < 3000; i++) { c.sub(0.001); const u = c.p[2] - z0; if (u * last < 0) zc.push(i); last = u; }
  check('heave: natural frequency', 500 / (zc[1] - zc[0]), 0.9, 1.9, 'Hz'); }
{ const c = new Vehicle(pad()); let t = 0; while (c.speed < 100 / 3.6 && t < 40) { c.step(0.01, { steer: 0, accel: 9 }); t += 0.01; } check('0-100 km/h, full throttle', t, 7.5, 13, 's');
  for (let i = 0; i < 200; i++) c.step(0.01, { steer: 0, accel: (100 / 3.6 - c.speed) * 2 });
  const x0 = c.p[0]; let m = 0, tm = 0; t = 0; let pm = 0; while (c.speed > 0.05 && t < 9) { c.step(0.01, { steer: 0, accel: -12, hard: true }); t += 0.01; pm = Math.min(pm, c.attitude().pitch); if (t > 0.5 && t < 2) { m -= c.accF[0]; tm++; } }
  check('100-0 km/h, dry, ABS', c.p[0] - x0, 34, 46, 'm'); check('  mean deceleration', m / tm / G, 0.88, 1.08, 'g'); check('  dive', -pm * deg, 0.7, 2.8, 'deg'); check('  brake disc after it', c.wheels[0].temp, 70, 260, 'C'); }
{ const c = new Vehicle(pad(0.62)); while (c.speed < 60 / 3.6) c.step(0.01, { steer: 0, accel: 4 }); const x0 = c.p[0]; let t = 0; while (c.speed > 0.05 && t < 12) { c.step(0.01, { steer: 0, accel: -12, hard: true }); t += 0.01; } check('60-0 km/h, wet', c.p[0] - x0, 21, 31, 'm'); check('  heading kept', Math.abs(c.car.yaw) * deg, 0, 1.5, 'deg'); }
{ const c = new Vehicle(pad(1.02, 0.12)); c.step(1, { steer: 0, accel: -3, hold: true }); const x0 = c.p[0]; c.step(8, { steer: 0, accel: -3, hold: true }); check('12 % hill, standing 8 s: creep', Math.abs(c.p[0] - x0) * 1000, 0, 3, 'mm'); }
{ const c = new Vehicle(pad()); while (c.speed < 60 / 3.6) c.step(0.01, { steer: 0, accel: 3 }); const V = 60 / 3.6; let st = 0.05; for (let i = 0; i < 900; i++) c.step(0.01, { steer: st, accel: (V - c.speed) * 2 });
  const ay = c.accF[1], yr = c.w[2], K = (st - 2.7 * yr / c.speed) / (ay / G) * deg; check('steady cornering at 60 km/h: lateral acceleration', ay / G, 0.35, 0.75, 'g'); check('  roll per g (outside down)', -c.attitude().roll * deg / (ay / G) * -1, 2.2, 6.0, 'deg/g'); check('  understeer gradient', K, 0.8, 6.5, 'deg/g');
  check('  inside / outside front load', c.wheels[0].Fz / c.wheels[1].Fz, 0.2, 0.75); }
{ const c = new Vehicle(pad()); while (c.speed < 80 / 3.6) c.step(0.01, { steer: 0, accel: 3 }); let m = 0; for (let i = 0; i < 500; i++) { c.step(0.01, { steer: 0.4, accel: 0 }); m = Math.max(m, c.accF[1]); } check('limit cornering, dry', m / G, 0.8, 1.05, 'g'); }
{ const p = road.at(30), c = new Vehicle(road, terrain); const d = road.laneW / 2; c.reset({ x: p.x - Math.sin(p.th) * d, y: p.y + Math.cos(p.th) * d, yaw: p.th });
  // the exported road, driven by a simple path follower: the suspension must work without hitting its stops
  let mx = 0, dev = 0, n = 0, az = 0, t0 = performance.now(), sim = 0;
  while (c.hint < road.len - 60 && sim < 200) { const k = c.car, s = road.project(k.x, k.y, c.hint)[0], q = road.at(s + 8), X = q.x - Math.sin(q.th) * d - k.x, Y = q.y + Math.cos(q.th) * d - k.y, lx = X * Math.cos(k.yaw) + Y * Math.sin(k.yaw), ly = -X * Math.sin(k.yaw) + Y * Math.cos(k.yaw);
    c.step(0.05, { steer: Math.atan(2 * ly / (lx * lx + ly * ly) * 2.7), accel: (12 - k.v) * 1.2 }); sim += 0.05; if (sim > 5) { for (const o of c.wheels) mx = Math.max(mx, Math.abs(o.c)); dev = Math.max(dev, Math.abs(road.project(k.x, k.y, s)[1] - d)); az += (c.accF[2] - G) ** 2; n++; } }
  check('forest road at 43 km/h: distance reached', c.hint, road.len - 70, road.len); check('  largest spring travel', mx * 1000, 6, 62, 'mm'); check('  vertical acceleration (rms)', Math.sqrt(az / n), 0.15, 1.2, 'm/s2'); check('  off the lane centre', dev, 0, 0.6, 'm');
  check('  cost of 1 s of driving', (performance.now() - t0) / sim, 0, 60, 'ms'); }
process.exit(bad ? 1 : 0);

// A lens and a body: focal length, f-number, shutter and ISO with their real consequences. The picture is exposed for
// the scene's luminance (EV100, metered on the GPU), blurred by the aperture's diameter over the distance, smeared over
// the shutter time, and falls off towards the corners as cos^4.
import * as THREE from 'three';
import { clamp } from '../physics/noise.js';

export const SENSOR = { full: [36, 20.25], s35: [24.9, 14.0], half: [12.8, 7.2], phone: [7.6, 4.3] };     // 16:9 crops, mm
export class Lens {
  constructor(o = {}) {
    Object.assign(this, { sensor: SENSOR.full, f: 50, N: 2.8, shutter: 1 / 60, comp: 0, focus: 12, af: 6, blades: 9, straight: 0.35, squeeze: 1, k1: 0, k2: 0, ca: 0.004, vignette: 0.8, flare: 1, bloom: 0.055, grain: 0.022, readout: 0.012, nearest: 1, look: 1, sharp: 0.35, drops: 0, bars: 0, fade: 1, minF: 0.3, ev: 12, focusV: 0 }, o);
    this._r = new THREE.Vector2();
  }
  set(o) { Object.assign(this, o); return this; }
  /** Vertical field of view [deg] for a viewport aspect; wide windows crop the height, tall ones the width. */
  fov(aspect) { const [w, h] = this.sensor, H = Math.min(h * 1.7, w / aspect); this.hNow = H; return 2 * Math.atan(H / 2 / this.f) * 180 / Math.PI; }
  /** Autofocus: a servo with a little inertia; hard: jump (cuts). */
  focusOn(d, dt, hard = false) {
    d = clamp(d, this.minF, 2000); if (hard) { this.focus = d; this.focusV = 0; return; }
    const x = 1 / this.focus, w = this.af, a = (1 / d - x) * w * w - 1.7 * w * this.focusV; this.focusV += a * dt; this.focus = 1 / Math.max(1e-4, x + this.focusV * dt);
  }
  iso() { return 100 * this.N ** 2 / this.shutter / 2 ** this.ev; }
  /** What post.js needs; vel: how fast the picture turns (rad/s: yaw, pitch), for the rolling shutter. */
  frame(vel = [0, 0]) {
    const f = this.f, S = Math.max(this.focus * 1000, f * 1.2), H = this.hNow || this.sensor[1], fov = 2 * Math.atan(H / 2 / f);
    this._r.set(-vel[0] * this.readout / (fov * 1.78), vel[1] * this.readout / fov);
    return { ...this, cocK: f * f / (this.N * (S - f)) / H, focus: S / 1000, rolling: this._r, fit: 1 };
  }
}

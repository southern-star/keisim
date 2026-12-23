// The sky from the sun's height and the air: single scattering (Rayleigh, Mie, ozone) through a spherical atmosphere,
// plus an isotropic term for the higher orders, worked out on the CPU into a small table. The same numbers give the
// sun's colour at the ground, the sky's light on the scene (spherical harmonics) and what the camera's meter reads.
import * as THREE from 'three';

const RE = 6360e3, RA = 6440e3, BR = [5.802e-6, 13.558e-6, 33.1e-6], BO = [0.65e-6, 1.881e-6, 0.085e-6];
const E0 = [128, 125.5, 121];                       // klx above the air
export const TW = 128, TH = 128;

/** Sun direction (three.js axes, north = -Z) at latitude lat on day n of the year, local solar time h. */
export function sunAt(h, n = 312, lat = 36.75) {
  const d = 23.44 * Math.PI / 180 * Math.sin(2 * Math.PI * (n - 81) / 365), H = (h - 12) * 15 * Math.PI / 180, p = lat * Math.PI / 180;
  const s = Math.sin(p) * Math.sin(d) + Math.cos(p) * Math.cos(d) * Math.cos(H), el = Math.asin(s);
  const az = Math.atan2(-Math.cos(d) * Math.sin(H), Math.sin(d) * Math.cos(p) - Math.cos(d) * Math.sin(p) * Math.cos(H));   // from north, clockwise
  return new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el));
}

export class Atmosphere {
  constructor() {
    this.data = new Float32Array(TW * TH * 4);
    this.tex = new THREE.DataTexture(this.data, TW, TH, THREE.RGBAFormat, THREE.FloatType);
    this.tex.minFilter = this.tex.magFilter = THREE.LinearFilter;
    this.sh = Array.from({ length: 9 }, () => new THREE.Vector3());
    this.sunE = new THREE.Vector3(); this.mean = new THREE.Vector3();
  }
  /** sun: direction; haze: Mie multiplier (1 clear .. 8 hazy); overcast 0..1 greys the sky and hides the sun. */
  compute(sun, haze = 1.6, overcast = 0) {
    const BM = 3.996e-6 * haze, BMe = BM * 1.11;
    const ext = (h, o) => { const r = Math.exp(-h / 8000), m = Math.exp(-h / 1200), z = Math.max(0, 1 - Math.abs(h - 25e3) / 15e3); for (let c = 0; c < 3; c++) o[c] = BR[c] * r + BMe * m + BO[c] * z; };
    // optical depth towards the sun by height and cosine
    const NH = 40, NM = 80, tab = new Float32Array(NH * NM * 3), e = [0, 0, 0];
    for (let i = 0; i < NH; i++) for (let j = 0; j < NM; j++) {
      const h = (i / (NH - 1)) ** 2 * (RA - RE), mu = -0.25 + 1.25 * j / (NM - 1), r = RE + h, b = r * mu, disc = b * b - r * r + RA * RA, hit = b * b - r * r + RE * RE;
      const blocked = mu < 0 && hit > 0, L = -b + Math.sqrt(disc), n = 24, od = [0, 0, 0];
      for (let k = 0; k < n; k++) { const t = L * ((k + 0.5) / n) ** 2, dt = L * (((k + 1) / n) ** 2 - (k / n) ** 2), H = Math.max(0, Math.sqrt(r * r + t * t + 2 * r * mu * t) - RE); ext(H, e); for (let c = 0; c < 3; c++) od[c] += e[c] * dt; }
      for (let c = 0; c < 3; c++) tab[(i * NM + j) * 3 + c] = blocked ? 1e3 : od[c];
    }
    const sunT = (h, mu, o) => {
      const u = Math.min(NH - 1.001, Math.sqrt(Math.max(0, h) / (RA - RE)) * (NH - 1)), v = Math.max(0, Math.min(NM - 1.001, (mu + 0.25) / 1.25 * (NM - 1)));
      const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j;
      for (let c = 0; c < 3; c++) { const q = (x, y) => Math.exp(-tab[(x * NM + y) * 3 + c]); o[c] = (q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b; }
    };
    const az0 = Math.hypot(sun.x, sun.z) || 1e-6, sx = az0, sy = sun.y, T = [0, 0, 0], Ts = [0, 0, 0];
    const g = 0.78, sky = (dx, dy, dz, out) => {           // d in the frame with the sun in the x-y plane
      const mu = dy, r0 = RE + 400, b = r0 * mu, L = Math.max(0, mu < 0 && b * b - r0 * r0 + RE * RE > 0 ? -b - Math.sqrt(b * b - r0 * r0 + RE * RE) : -b + Math.sqrt(b * b - r0 * r0 + RA * RA));
      const cs = dx * sx + dy * sy, pr = 3 / (16 * Math.PI) * (1 + cs * cs), pm = 3 / (8 * Math.PI) * (1 - g * g) * (1 + cs * cs) / ((2 + g * g) * (1 + g * g - 2 * g * cs) ** 1.5);
      out[0] = out[1] = out[2] = 0; T[0] = T[1] = T[2] = 1;
      const n = 22;
      for (let k = 0; k < n; k++) {
        const t = L * ((k + 0.5) / n) ** 2, dt = L * (((k + 1) / n) ** 2 - (k / n) ** 2);
        const px = dx * t, py = r0 + dy * t, pz = dz * t, r = Math.hypot(px, py, pz), h = Math.max(0, r - RE);
        ext(h, e); sunT(h, (px * sx + py * sy) / r, Ts);
        const dr = Math.exp(-h / 8000), dm = Math.exp(-h / 1200);
        for (let c = 0; c < 3; c++) {
          const st = Math.exp(-e[c] * dt), ms = 0.055 * Math.sqrt(Math.max(Ts[c], 0)) * (0.4 + 0.6 * sat(sy * 4 + 0.3));
          const S = E0[c] * (Ts[c] * (BR[c] * dr * pr + BM * dm * pm) + ms * (BR[c] * dr + BM * dm));
          out[c] += T[c] * S * (1 - st) / Math.max(e[c], 1e-12); T[c] *= st;
        }
      }
    };
    const sat = (x) => Math.max(0, Math.min(1, x));
    const L = [0, 0, 0], D = this.data, grey = overcast;
    for (let j = 0; j < TH; j++) {
      const v = (j + 0.5) / TH * 2 - 1, el = Math.sign(v) * v * v * Math.PI / 2;
      for (let i = 0; i < TW; i++) {
        const az = Math.max(0, Math.min(1, ((i + 0.5) / TW - 0.01) / 0.98)) * Math.PI;
        sky(Math.cos(el) * Math.cos(az), Math.max(Math.sin(el), -0.02), Math.cos(el) * Math.sin(az), L);
        const o = (j * TW + i) * 4;
        for (let c = 0; c < 3; c++) D[o + c] = Math.min(400, L[c]);
        D[o + 3] = 1;
      }
    }
    sunT(400, sy, Ts);
    const up = sat((sy + 0.01) * 30);
    this.sunE.set(E0[0] * Ts[0], E0[1] * Ts[1], E0[2] * Ts[2]).multiplyScalar(up * (1 - overcast) ** 2);
    // the light above a cloud deck comes through it grey
    if (grey > 0) {
      const flux = (E0[0] * Ts[0] + E0[1] * Ts[1] + E0[2] * Ts[2]) / 3 * Math.max(0.05, sy) * 0.42 / Math.PI + 0.35 * sat(sy * 6 + 1);
      for (let j = 0; j < TH; j++) { const v = (j + 0.5) / TH * 2 - 1, k = flux * (0.55 + 0.75 * sat(v)); for (let i = 0; i < TW; i++) for (let c = 0; c < 3; c++) { const o = (j * TW + i) * 4 + c; D[o] += (k * [0.95, 1, 1.06][c] - D[o]) * grey; } }
    }
    // ---- spherical harmonics of the upper half, convolved with the cosine lobe and divided by pi
    const c9 = Array.from({ length: 9 }, () => [0, 0, 0]), sa = Math.atan2(sun.z, sun.x), mean = [0, 0, 0]; let w0 = 0;
    for (let j = TH / 2; j < TH; j++) for (let i = 0; i < 2 * TW; i += 2) {
      const v = (j + 0.5) / TH * 2 - 1, v0 = j / TH * 2 - 1, v1 = (j + 1) / TH * 2 - 1, el = v * v * Math.PI / 2, k = i < TW ? i : 2 * TW - 1 - i, az = sa + (i + 0.5) / TW * Math.PI;
      const w = (Math.sin(v1 * v1 * Math.PI / 2) - Math.sin(v0 * v0 * Math.PI / 2)) * 2 * Math.PI / TW, x = Math.cos(el) * Math.cos(az), y = Math.sin(el), z = Math.cos(el) * Math.sin(az), o = (j * TW + k) * 4;
      const B = [1, y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y]; w0 += w;
      for (let c = 0; c < 3; c++) { const l = Math.min(D[o + c], 60) * w; mean[c] += l; for (let q = 0; q < 9; q++) c9[q][c] += l * B[q]; }
    }
    const N = [0.282095 ** 2, 0.488603 ** 2 * 2 / 3, 0.488603 ** 2 * 2 / 3, 0.488603 ** 2 * 2 / 3, 1.092548 ** 2 / 4, 1.092548 ** 2 / 4, 0.315392 ** 2 / 4, 1.092548 ** 2 / 4, 0.546274 ** 2 / 4];
    c9.forEach((q, i) => this.sh[i].set(q[0], q[1], q[2]).multiplyScalar(N[i]));
    this.mean.set(mean[0], mean[1], mean[2]).multiplyScalar(1 / w0);
    this.tex.needsUpdate = true;
    return this;
  }
  /** At night: the glow of the city on the clouds, [r, g, b] kcd/m2 straight above and twice as much along the horizon. */
  glow(col) {
    for (let j = 0; j < TH; j++) { const v = (j + 0.5) / TH * 2 - 1, k = 1 + 1.4 * Math.exp(-Math.max(0, v) * 3.2); for (let i = 0; i < TW; i++) for (let c = 0; c < 3; c++) this.data[(j * TW + i) * 4 + c] += col[c] * k; }
    this.sh[0].add(new THREE.Vector3(...col).multiplyScalar(0.78)); this.sh[1].add(new THREE.Vector3(...col).multiplyScalar(0.68)); this.mean.add(new THREE.Vector3(...col).multiplyScalar(1.5)); this.tex.needsUpdate = true; return this;
  }
}

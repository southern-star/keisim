// Instanced plants and stones in distance bands. Every kind keeps all its instances in arrays; a few times a second the
// ones within reach go into the instance buffers of the band they are in. Neighbouring bands overlap and cross-fade
// with a dither pattern that the temporal anti-aliasing turns into a blend.
import * as THREE from 'three';
import { F, makeMaterial } from '../engine/core.js';

F.uLodCam = { value: new THREE.Vector3() }; F.uLodEgo = { value: new THREE.Vector3() };
const PLACE = (sway) => /* glsl */`
  vec3 q = P * iPos.w; float cy = cos(iRot.x), sy = sin(iRot.x);
  mat3 RY = mat3(cy, 0., -sy, 0., 1., 0., sy, 0., cy);
  vec3 T = normalize(vec3(iRot.y, 1., iRot.z)), X = normalize(cross(T, vec3(0., 0., 1.))); mat3 TL = mat3(X, T, cross(X, T));
  mat3 M3 = TL * RY; q = M3 * q; N = normalize(M3 * N);
  W = iPos.xyz + q; Wp = W;
  ${sway ? `{ float hh = ${sway}; W += swayAt(iPos.xyz, iRot.w, uTime) * hh; Wp += swayAt(iPos.xyz, iRot.w, uTimePrev) * hh; }` : ''}
  float dl = min(distance(iPos.xyz, uLodCam), distance(iPos.xyz, uLodEgo) + 6.);
  vLod = vec2(uBand.x < 0. ? 1. : smoothstep(uBand.x, uBand.y, dl), smoothstep(uBand.z, uBand.w, dl)); vSeed = iRot.w;`;

/** A material for scattered instances. o as makeMaterial; sway: GLSL expression, how far the wind moves a vertex. */
export function scatterMaterial(o) {
  return makeMaterial({
    sunTaps: 5,
    ...o, place: PLACE(o.sway),
    vertPars: `in vec4 iPos, iRot; uniform vec4 uBand; uniform vec3 uLodCam, uLodEgo; out vec2 vLod; flat out float vSeed; ${o.vertPars || ''}`,
    fragPars: `in vec2 vLod; flat in float vSeed; ${o.fragPars || ''}`,
    alpha: `if (vLod.x <= dither || vLod.y > dither) discard; ${o.alpha || ''}`,
    uniforms: { uBand: { value: new THREE.Vector4(-1, 0, 1e6, 1e6 + 1) }, ...(o.uniforms || {}) },
  });
}

export class Scatter {
  /** bands: [{geometry, material, shadowGeometry, to, fade}] near to far; max: instances per band. */
  constructor(world, bands, { max = 4000, cast = true, maxCascade = 3 } = {}) {
    this.items = []; this.cells = new Map(); this.size = 24; this.max = max; this.last = new THREE.Vector3(1e9, 0, 0); this.lastE = new THREE.Vector3(1e9, 0, 0);
    let from = 0;
    this.bands = bands.map((b, k) => {
      const pos = new THREE.InstancedBufferAttribute(new Float32Array(4 * (b.max || max)), 4), rot = new THREE.InstancedBufferAttribute(new Float32Array(4 * (b.max || max)), 4);
      pos.setUsage(THREE.DynamicDrawUsage); rot.setUsage(THREE.DynamicDrawUsage);
      const inst = (g) => { const q = new THREE.InstancedBufferGeometry(); q.index = g.index; for (const n in g.attributes) q.setAttribute(n, g.attributes[n]); q.setAttribute('iPos', pos); q.setAttribute('iRot', rot); q.instanceCount = 0; return q; };
      const fade = b.fade ?? b.to * 0.14, prev = k ? bands[k - 1] : null, pf = prev ? prev.fade ?? prev.to * 0.14 : 0;
      const parts = b.parts || [{ geometry: b.geometry, material: b.material, shadowGeometry: b.shadowGeometry, cast: b.cast }], geos = [];
      for (const p of parts) {
        const g = inst(p.geometry); p.material.uniforms.uBand.value.set(prev ? prev.to - pf : -1, prev ? prev.to : 0, b.to - fade, b.to); if (p.material.userData.depth) p.material.userData.depth.uniforms.uBand = p.material.uniforms.uBand;
        const m = new THREE.Mesh(g, p.material); m.frustumCulled = false; geos.push(g);
        const sg = p.shadowGeometry ? inst(p.shadowGeometry) : null; if (sg) geos.push(sg);
        world.add(m, { shadow: (p.cast ?? cast), shadowGeometry: sg, maxCascade: p.maxCascade ?? maxCascade, minCascade: p.minCascade ?? 0 });
      }
      const o = { pos, rot, geos, from: prev ? prev.to - pf : 0, to: b.to, max: b.max || max, n: 0 }; from = b.to; return o;
    });
    this.reach = from;
  }
  /** x, y, z (three.js), scale, yaw, lean (x, z), seed */
  add(x, y, z, s, yaw, lx = 0, lz = 0, seed = Math.random()) {
    const k = `${Math.floor(x / this.size)},${Math.floor(z / this.size)}`; let c = this.cells.get(k);
    if (!c) this.cells.set(k, c = { x: (Math.floor(x / this.size) + 0.5) * this.size, z: (Math.floor(z / this.size) + 0.5) * this.size, a: [] });
    c.a.push(x, y, z, s, yaw, lx, lz, seed); this.count = (this.count || 0) + 1;
  }
  /** A square of instances at once (8 numbers each, as add() keeps them), centred at (x, z). */
  put(key, x, z, size, a) { if (a.length) this.cells.set(key, { x, z, size, a }); this.last.x = 1e9; }
  drop(key) { if (this.cells.delete(key)) this.last.x = 1e9; }
  freeze() { for (const c of this.cells.values()) c.a = Float32Array.from(c.a); }
  update(cam, ego, force = false) {
    if (!force && cam.distanceToSquared(this.last) < 2.2 && ego.distanceToSquared(this.lastE) < 2.2) return;
    this.last.copy(cam); this.lastE.copy(ego); const pad = 2.5;
    for (const b of this.bands) b.n = 0;
    for (const c of this.cells.values()) {
      const dc = Math.min(Math.hypot(c.x - cam.x, c.z - cam.z), Math.hypot(c.x - ego.x, c.z - ego.z) + 6) - (c.size || this.size) * 0.71;
      if (Math.max(0, dc) > this.reach + pad) continue;
      const a = c.a;
      for (let i = 0; i < a.length; i += 8) {
        const X = a[i], Y = a[i + 1], Z = a[i + 2], d = Math.min(Math.sqrt((X - cam.x) ** 2 + (Y - cam.y) ** 2 + (Z - cam.z) ** 2), Math.sqrt((X - ego.x) ** 2 + (Y - ego.y) ** 2 + (Z - ego.z) ** 2) + 6);
        for (const b of this.bands) {
          if (d < b.from - pad || d > b.to + pad || b.n >= b.max) continue;
          const o = 4 * b.n++, P = b.pos.array, R = b.rot.array; P[o] = X; P[o + 1] = Y; P[o + 2] = Z; P[o + 3] = a[i + 3]; R[o] = a[i + 4]; R[o + 1] = a[i + 5]; R[o + 2] = a[i + 6]; R[o + 3] = a[i + 7];
        }
      }
    }
    for (const b of this.bands) { for (const g of b.geos) g.instanceCount = b.n; b.pos.clearUpdateRanges(); b.rot.clearUpdateRanges(); b.pos.addUpdateRange(0, 4 * b.n); b.rot.addUpdateRange(0, 4 * b.n); b.pos.needsUpdate = b.rot.needsUpdate = true; }
  }
}

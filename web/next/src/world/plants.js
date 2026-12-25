// The plants of a cedar (sugi) forest: tall straight trees with fibrous bark and drooping boughs, ferns, saplings with
// broad leaves, grass at the verge. Geometry in metres, y up, origin at the ground.
import * as THREE from 'three';
import { noise2, rng } from '../physics/noise.js';
import { SPRAYS } from '../engine/bake.js';
import { scatterMaterial } from './scatter.js';

export class Geo {
  constructor(extra = 0) { this.p = []; this.n = []; this.u = []; this.i = []; this.e = extra ? [] : null; this.k = 0; }
  v(p, n, u, e) { this.p.push(p[0], p[1], p[2]); this.n.push(n[0], n[1], n[2]); this.u.push(u[0], u[1]); if (this.e) this.e.push(...e); return this.k++; }
  tri(a, b, c) { this.i.push(a, b, c); }
  build(name = 'aInfo', size = 4) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(this.u, 2)); if (this.e) g.setAttribute(name, new THREE.Float32BufferAttribute(this.e, size)); g.setIndex(this.i); return g; }
}
const V = (x, y, z) => new THREE.Vector3(x, y, z);

export const TREE_H = 36;
/** Trunk of a 36 m tree with radius R0 at breast height; seg around, ring heights by lod. */
export function trunk(seed, R0, seg, lod) {
  const G = new Geo(), rep = Math.max(2, Math.round(2 * Math.PI * R0 / 1.25)), ys = lod === 0 ? [-2.2, -0.6, 0, 0.12, 0.28, 0.5, 0.8, 1.2, 1.7, 2.4, 3.2, 4.2, 5.4, 7, 9, 12, 16, 21, 27, 33, TREE_H] : [-2.2, 0, 0.4, 1.1, 2.6, 6, 13, 24, TREE_H];
  const rad = (y, a) => {
    const t = Math.min(1, Math.max(0, y) / TREE_H), base = R0 * (0.06 + 0.94 * (1 - t) ** 0.85), fl = Math.exp(-Math.max(-1, y) / (0.55 + R0 * 0.5));
    const lobes = 0.5 + 0.5 * Math.cos(a * 5 + seed * 3 + 0.8 * Math.sin(a * 2 + seed)), l2 = 0.5 + 0.5 * Math.cos(a * 9 + seed * 7);
    const ring = noise2(Math.cos(a) * 1.7 + 5 + seed * 11, Math.sin(a) * 1.7 + 5) - 0.5;
    return base * (1 + fl * (0.22 + 0.5 * lobes * lobes + 0.12 * l2) + 0.09 * ring + (lod === 0 ? 0.035 * (noise2(a * 6.4 + seed * 9, y * 0.45) - 0.5) : 0));
  };
  const cx = (y) => [0.12 * Math.sin(y * 0.11 + seed * 5), 0.12 * Math.cos(y * 0.09 + seed * 8)];
  ys.forEach((y) => { const c = cx(y); for (let i = 0; i <= seg; i++) { const a = i / seg * Math.PI * 2, r = rad(y, a), e = 0.05, dr = (rad(y, a + e) - rad(y, a - e)) / (2 * e), dy = (rad(y + 0.05, a) - rad(y - 0.05, a)) / 0.1; const n = V(Math.cos(a) * r + Math.sin(a) * dr, -dy * r, Math.sin(a) * r - Math.cos(a) * dr).normalize(); G.v([c[0] + Math.cos(a) * r, y, c[1] + Math.sin(a) * r], [n.x, n.y, n.z], [i / seg * rep, y / 2.5]); } });
  for (let j = 0; j < ys.length - 1; j++) for (let i = 0; i < seg; i++) { const a = j * (seg + 1) + i, b = a + seg + 1; G.tri(a, b, a + 1); G.tri(a + 1, b, b + 1); }
  // stubs of dead lower branches
  if (lod === 0) { const r = rng(seed * 991 + 7); for (let k = 0; k < 26; k++) { const y = 3.5 + 13 * r(), a = r() * 6.283, L = 0.3 + 1.5 * r() * r(), R = rad(y, a) * 0.96, c = cx(y), d = V(Math.cos(a), -0.12 - 0.35 * r(), Math.sin(a)), w = 0.012 + 0.012 * r(), s = V(-Math.sin(a), 0, Math.cos(a)); const o = V(c[0] + Math.cos(a) * R, y, c[1] + Math.sin(a) * R), e = o.clone().addScaledVector(d, L); const q = []; for (let m = 0; m < 3; m++) { const b = m * 2.094, n = s.clone().multiplyScalar(Math.cos(b)).add(V(0, Math.sin(b), 0)); q.push(G.v([o.x + n.x * w, o.y + n.y * w, o.z + n.z * w], [n.x, n.y, n.z], [0.1 * m, 0]), G.v([e.x + n.x * w * 0.3, e.y + n.y * w * 0.3, e.z + n.z * w * 0.3], [n.x, n.y, n.z], [0.1 * m, L / 2.5])); } for (let m = 0; m < 3; m++) { const a0 = q[2 * m], b0 = q[2 * m + 1], a1 = q[(2 * m + 2) % 6], b1 = q[(2 * m + 3) % 6]; G.tri(a0, b0, a1); G.tri(a1, b0, b1); } } }
  return G.build();
}

/** The crown as folded cards of boughs. aInfo: phase, inner shade, how far it swings, card kind. */
export function crown(seed, lod) {
  const G = new Geo(1), r = rng(seed * 77 + 13 + lod), y0 = 11.5, n = lod === 0 ? 250 : 74, big = lod === 0 ? 1 : 1.55;
  for (let k = 0; k < n; k++) {
    const t = ((k + r() * 0.8) / n) ** 0.92, y = y0 + (TREE_H + 0.6 - y0) * t, a = k * 2.39996 + r() * 0.7;
    const L = (4.3 * (1 - t) ** 0.62 * (0.35 + 0.65 * Math.min(1, t * 5 + 0.35)) + 0.55) * (0.72 + 0.5 * r()), w = L * 0.36 * big + 0.12;
    const el = -0.42 + 0.95 * t + (r() - 0.5) * 0.35, d = V(Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)), side = V(-Math.sin(a), 0, Math.cos(a)).applyAxisAngle(d, (r() - 0.5) * 0.9), up = side.clone().cross(d).multiplyScalar(-1); if (up.y < 0) up.negate();
    const o = V(Math.cos(a) * 0.16, y, Math.sin(a) * 0.16), segs = lod === 0 ? 3 : 1, ph = r(), kind = r() < 0.16 && t < 0.4 ? 1 : 0, ids = [], start = lod === 0 ? L * 0.1 : 0;
    const out = V(Math.cos(a), 0, Math.sin(a));
    for (let j = 0; j <= segs; j++) {
      const u = j / segs, c = o.clone().addScaledVector(d, start + L * u).add(V(0, 0.16 * L * u * u - 0.05 * L * Math.sin(u * 3.1), 0));
      for (const s of [-1, 0, 1]) {
        const p = c.clone().addScaledVector(side, s * w).addScaledVector(up, s === 0 ? 0.13 * w : -0.13 * w);
        const nn = up.clone().multiplyScalar(0.75).addScaledVector(out, 0.55 * u + 0.15).addScaledVector(side, s * 0.4).normalize();
        ids.push(G.v([p.x, p.y, p.z], [nn.x, nn.y, nn.z], [0.5 + s * 0.5, u], [ph, 0.36 + 0.64 * Math.min(1, u * 0.85 + t * 0.35), u * 0.045 * L, kind]));
      }
    }
    for (let j = 0; j < segs; j++) for (let s = 0; s < 2; s++) { const q = j * 3 + s; G.tri(ids[q], ids[q + 1], ids[q + 3]); G.tri(ids[q + 1], ids[q + 4], ids[q + 3]); }
  }
  return G.build();
}

/** A rosette of arching fronds. */
export function fern(seed, n, segs) {
  const G = new Geo(1), r = rng(seed * 31 + 3);
  for (let k = 0; k < n; k++) {
    const a = k / n * 6.283 + r() * 0.5, L = 0.62 + 0.42 * r(), w = L * 0.17, out = V(Math.cos(a), 0, Math.sin(a)), side = V(-Math.sin(a), 0, Math.cos(a)), e0 = 1.12 - 0.35 * r(), droop = 1.5 + 0.7 * r(), ph = r(); let c = V(0, 0.02, 0), e = e0; const ids = [];
    for (let j = 0; j <= segs; j++) {
      const u = j / segs, d = out.clone().multiplyScalar(Math.cos(e)).add(V(0, Math.sin(e), 0)), up = side.clone().cross(d); if (up.y < 0) up.negate();
      for (const s of [-1, 0, 1]) { const p = c.clone().addScaledVector(side, s * w).addScaledVector(up, s ? 0.11 * w * 2 : 0), nn = up.clone().addScaledVector(side, -s * 0.35).normalize(); ids.push(G.v([p.x, p.y, p.z], [nn.x, nn.y, nn.z], [0.5 + s * 0.5, u], [ph, 0.35 + 0.65 * u, u * u * 0.05, 0])); }
      c = c.clone().addScaledVector(d, L / segs); e -= droop / segs * (0.5 + u);
    }
    for (let j = 0; j < segs; j++) for (let s = 0; s < 2; s++) { const q = j * 3 + s; G.tri(ids[q], ids[q + 3], ids[q + 1]); G.tri(ids[q + 1], ids[q + 3], ids[q + 4]); }
  }
  return G.build();
}

/** A young broad-leaved tree or shrub (height about 1 at scale 1): a few stems with leafy twigs in layers. */
export function sapling(seed, cards) {
  const G = new Geo(1), r = rng(seed * 57 + 11);
  const stem = (p, q, w) => { const d = q.clone().sub(p), s = V(d.z, 0, -d.x).normalize(), f = s.clone().cross(d).normalize(), ids = []; for (const [c, k] of [[p, 1], [q, 0.5]]) for (let m = 0; m < 4; m++) { const n = s.clone().multiplyScalar(Math.cos(m * 1.571)).addScaledVector(f, Math.sin(m * 1.571)); ids.push(G.v([c.x + n.x * w * k, c.y + n.y * w * k, c.z + n.z * w * k], [n.x, n.y, n.z], [0.5, 0.004], [0, 0.7, c.y * c.y * 0.02, 2])); } for (let m = 0; m < 4; m++) { const b = (m + 1) % 4; G.tri(ids[m], ids[4 + m], ids[b]); G.tri(ids[b], ids[4 + m], ids[4 + b]); } };
  let c = V(0, -0.05, 0); const pts = [c]; for (let k = 0; k < 5; k++) { const q = c.clone().add(V((r() - 0.5) * 0.12, 0.2, (r() - 0.5) * 0.12)); stem(c, q, 0.011 * (1 - k * 0.15)); c = q; pts.push(c); }
  for (let k = 0; k < cards; k++) {
    const t = 0.25 + 0.75 * (k + r()) / cards, i = Math.min(4, Math.floor(t * 5)), o = pts[i].clone().lerp(pts[i + 1], t * 5 - i), a = k * 2.4 + r(), L = (0.52 - 0.24 * t) * (0.8 + 0.5 * r()), w = L * 0.5, el = 0.1 + 0.35 * t + 0.25 * (r() - 0.5), d = V(Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)), side = V(-Math.sin(a), 0, Math.cos(a)).applyAxisAngle(d, (r() - 0.5) * 0.7), up = side.clone().cross(d); if (up.y < 0) up.negate(); const ph = r(), ids = [];
    for (let j = 0; j <= 2; j++) { const u = j / 2, q = o.clone().addScaledVector(d, L * u).add(V(0, -0.12 * L * u * u, 0)); for (const s of [-1, 1]) { const p = q.clone().addScaledVector(side, s * w); ids.push(G.v([p.x, p.y, p.z], [up.x, up.y, up.z], [0.5 + s * 0.5, u], [ph, 0.5 + 0.5 * u, 0.02 + 0.05 * u + t * t * 0.02, 0])); } }
    for (let j = 0; j < 2; j++) { const q = 2 * j; G.tri(ids[q], ids[q + 1], ids[q + 2]); G.tri(ids[q + 1], ids[q + 3], ids[q + 2]); }
  }
  return G.build();
}

export function tuft(seed, n = 3) {
  const G = new Geo(1), r = rng(seed + 5);
  for (let k = 0; k < n; k++) { const a = k / n * Math.PI + r() * 0.4, w = 0.5, s = V(Math.cos(a), 0, Math.sin(a)), f = V(-Math.sin(a), 0, Math.cos(a)), ids = []; for (let j = 0; j <= 2; j++) for (const e of [-1, 1]) { const u = j / 2, p = s.clone().multiplyScalar(e * w * (1 + 0.15 * u)).add(V(0, u, 0)).addScaledVector(f, u * u * 0.22 + (r() - 0.5) * 0.04); ids.push(G.v([p.x, p.y - 0.03, p.z], [f.x * 0.3, 0.95, f.z * 0.3], [0.5 + e * 0.5, u], [r(), 0.3 + 0.7 * u, u * u * 0.09, 0])); } for (let j = 0; j < 2; j++) { const q = 2 * j; G.tri(ids[q], ids[q + 1], ids[q + 2]); G.tri(ids[q + 1], ids[q + 3], ids[q + 2]); } }
  return G.build();
}

export function boulder(seed, detail) {
  const g = new THREE.IcosahedronGeometry(1, detail), p = g.attributes.position, uv = [], N = [];
  const f = (x, y, z) => { let s = 0, a = 0.5, q = 1.1; for (let k = 0; k < 4; k++) { s += a * (noise2(x * q + seed * 7.3 + 20, y * q + z * q * 0.73 + 20) + noise2(z * q + 9 + seed, x * q * 0.6 - y * q + 40) - 1); a *= 0.5; q *= 2.1; } return 1 + s * 0.75; };
  const P = (v) => { const k = f(v.x, v.y, v.z); return V(v.x * k * 1.1, Math.max(-0.6, v.y * k * 0.72), v.z * k); };
  for (let i = 0; i < p.count; i++) { const v = V(p.getX(i), p.getY(i), p.getZ(i)).normalize(), q = P(v), t = V(v.z + 0.01, 0.3, -v.x).cross(v).normalize(), b = v.clone().cross(t), e = 0.05; const n = P(v.clone().addScaledVector(t, e).normalize()).sub(q).cross(P(v.clone().addScaledVector(b, e).normalize()).sub(q)).normalize(); if (n.dot(v) < 0) n.negate(); p.setXYZ(i, q.x, q.y, q.z); N.push(n.x, n.y, n.z); uv.push(q.x, q.z); }
  g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); return g;
}

// ---------------------------------------------------------------------- materials
const tex = (value) => ({ value });
export const NMAP = /* glsl */`
mat3 cotan(vec3 N, vec3 p, vec2 uv){ vec3 a = dFdx(p), b = dFdy(p); vec2 c = dFdx(uv), d = dFdy(uv); vec3 x = cross(b, N), y = cross(N, a); vec3 T = x * c.x + y * d.x, B = x * c.y + y * d.y; float m = inversesqrt(max(1e-20, max(dot(T, T), dot(B, B)))); return mat3(T * m, B * m, N); }
vec3 unpackN(vec4 t, float k){ vec2 n = (t.xy * 2. - 1.) * k; return vec3(n, sqrt(max(.05, 1. - dot(n, n)))); }
`;
/** Cut-out leaves: light passes through them, the normal map gives every needle its own facet. */
export function leafMaterial(name, sprayTex, o = {}) {
  return scatterMaterial({
    name, side: THREE.DoubleSide, sway: 'aInfo.z * iPos.w * 6. + max(0., P.y - 1.) * ' + (o.bend || '0.'),
    uniforms: { tA: tex(sprayTex.a), tN: tex(sprayTex.n), tA2: tex((o.alt || sprayTex).a), uTintA: tex(new THREE.Vector3(...(o.tint || [1, 1, 1]))), uTintB: tex(new THREE.Vector3(...(o.tint2 || o.tint || [1, 1, 1]))), ...o.uniforms },
    vertPars: 'in vec4 aInfo; out vec4 vInfo;', vertWorld: `vInfo = aInfo; { float f = sin(uTime * (5. + 3. * aInfo.x) + aInfo.x * 40. + W.x) , g = sin(uTimePrev * (5. + 3. * aInfo.x) + aInfo.x * 40. + W.x); W += N * f * aInfo.z * .12 * uWind.z; Wp += N * g * aInfo.z * .12 * uWind.z; }`,
    fragPars: 'in vec4 vInfo; uniform sampler2D tA, tN, tA2; uniform vec3 uTintA, uTintB;' + (o.pars || '') + NMAP,
    alpha: `vec4 ta = vInfo.w > .5 && vInfo.w < 1.5 ? texture(tA2, vUv) : texture(tA, vUv); if (vInfo.w < 1.5) { vec2 ts = vec2(textureSize(tA, 0)); vec2 gx = dFdx(vUv) * ts, gy = dFdy(vUv) * ts; float lod = max(0., .5 * log2(max(dot(gx, gx), dot(gy, gy)))); alpha = (ta.a * (1. + lod * .22) - mix(.28, .62, dither)) * 8. + .5; }`,
    frag: `if (vInfo.w < 1.5) { vec3 alb = ta.rgb * ta.rgb; float r1 = fract(vSeed * 13.7 + vInfo.x * .37); alb *= mix(uTintA, uTintB, smoothstep(.2, .9, fract(vSeed * 7.31))) * (.78 + .5 * r1);${o.tone || ''} vec3 n = unpackN(texture(tN, vUv), .8);
      s.N = normalize(cotan(N, vW, vUv) * n); s.albedo = alb; s.trans = alb * vec3(1.35, 1.5, .55) * ${o.trans || '1.0'}; s.rough = ${o.rough || '.52'}; s.ao = vInfo.y; s.f0 = .035; s.envK = ${o.env || '.35'}; }
      else { s.albedo = vec3(.07, .052, .038); s.rough = .8; s.ao = .8; }`,
  });
}
export function barkMaterial(bark, moss, o = {}) {
  return scatterMaterial({
    name: 'bark', uniforms: { tA: tex(bark.a), tN: tex(bark.n), tMA: tex(moss.a), tMN: tex(moss.n) }, sway: 'P.y * P.y * .00022',
    vertPars: 'out float vH;', vertWorld: 'vH = P.y;',
    fragPars: 'in float vH; uniform sampler2D tA, tN, tMA, tMN;' + NMAP,
    frag: `vec2 uv = vec2(vUv.x, vUv.y); vec4 a = texture(tA, uv), n = texture(tN, uv); vec3 alb = a.rgb * a.rgb; vec4 a2 = texture(tA, uv * vec2(1., .37) + vSeed); alb *= .62 + .9 * a2.a; vec3 tn = unpackN(n, 1.25); mat3 T = cotan(N, vW, vUv);
      float mn = vnoise(vW.xz * 2.1 + vW.y * .7) * .6 + vnoise(vec2(vUv.x * 7., vH * 2.3)) * .4; float ms = smoothstep(.42, .72, mn + .42 * exp(-vH * .55) + .16 * dot(N, normalize(vec3(-.4, .2, -.8))) - .16 - .012 * vH); vec2 mu = vec2(vUv.x * 1.9, vUv.y * 3.8); vec4 ma = texture(tMA, mu), mt = texture(tMN, mu); ms *= smoothstep(.2, .7, a.a + ms * .6);
      alb = mix(alb, ma.rgb * ma.rgb * .9, ms); tn = normalize(mix(tn, unpackN(mt, 1.), ms)); s.N = normalize(T * tn); s.albedo = alb * mix(1., .72, uWet); s.rough = mix(mix(n.z, .94, ms), .5, uWet * .5); s.ao = mix(n.w, 1., .25) * mix(.6, 1., smoothstep(-.3, .9, vH)); s.f0 = .03; s.envK = .6;`,
  });
}
export { SPRAYS };

// The people of crowd.js on the screen: a dozen figures (figure.js) in three sizes, drawn many at a time; the bones of
// everybody lie in a texture (gait.js writes them), this picture's and the last one's, so that their limbs blur as they move.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { BONES, FIGURES, HAND, SIZES } from './figure.js';
import { pose } from './gait.js';
import { stride } from './crowd.js';

const W = BONES * 3, LOOK = 10, clamp = (x, a, b) => Math.max(a, Math.min(b, x)), lin = (h) => [1, 3, 5].map((i) => (parseInt(h.slice(i, i + 2), 16) / 255) ** 2.2);
// what a part is made of: the second number of a colour
const WOOL = 0, SMOOTH = 1, LEATHER = 2, SKIN = 3, HAIR = 4, KNIT = 5, PAPER = 6, DENIM = 7;
const DARK = ['#22242a', '#1d2433', '#2b2826', '#34363b'], COATS = ['#1f2530', '#2a2a2d', '#8d7c62', '#5d5f63', '#3a3530', '#a3937a'], LADY = ['#b59f7d', '#cfc4b0', '#2a2b30', '#8f8f8d', '#d9d4ca', '#5b5046', '#39475a'], DOWNS = ['#1e2126', '#2c3a52', '#575c4a', '#8b8d8f', '#c9c5ba'], KNITS = ['#d8d0c2', '#8c8f94', '#4c5a56', '#b79a72', '#2d3340'], TROUSERS = ['#24262c', '#2b303c', '#3b3a3a', '#6d6458'], JEANS = ['#2a3850', '#394c66', '#1f2632'], SKIRTS = ['#2b2c31', '#8a7a63', '#44505a', '#c4b9a5', '#4d463d'], SHOE = ['#17171a', '#2b211b', '#3a2c22'], SNEAKER = ['#dcdad4', '#2a2b2f', '#8d9094'], BAGS = ['#1c1c1f', '#3a2a20', '#7a6448', '#2b3340', '#b7aa94'], SHIRT = ['#e6e6e2', '#d3dbe4', '#e9e5dc', '#2b2d33'], SCARF = ['#d6cdbd', '#7e8286', '#9b8a6c', '#33425a', '#57665c'], HAIRS = ['#14110f', '#1b1613', '#2a1e17', '#3a281c'], GREY = ['#8f8d89', '#6a6866', '#b9b6b0'], TONE = ['#e8c4a6', '#dfb795', '#d3a785', '#eccfb6'], KIMONO = ['#7f9a94', '#a9a28e', '#5f7288', '#b9ad93'];
const HOW = { coat: { item: true }, suit: { item: true }, down: { puff: true }, parka: { puff: true }, jacket: { item: true, brolly: true }, elder: { item: true, brolly: true, stoop: 0.07 }, long: { strap: true, woman: true }, trench: { item: true, woman: true }, short: { item: true, woman: true }, knit: { strap: true, woman: true }, office: { strap: true, woman: true }, kimono: { obi: true, narrow: true, woman: true } };

/** What somebody looks like: figure, colours by part, and what is painted on them. */
function lookOf(p, seed, share) {
  let a = (Math.imul(p.id + 1, 0x9E3779B1) ^ seed) >>> 0; const rnd = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }, of = (l) => l[Math.floor(rnd() * l.length)], c = (h, m, k = 1) => [...lin(h).map((v) => v * k), m]; rnd();
  let r = rnd() * FIGURES.reduce((s, f) => s + share(f), 0), i = 0; while ((r -= share(FIGURES[i])) > 0) i++; const F = FIGURES[i], K = F.key, top = { coat: c(of(COATS), WOOL), suit: c(of(DARK), WOOL), down: c(of(DOWNS), SMOOTH), parka: c(of(DOWNS), SMOOTH), jacket: c(of([...DARK, ...COATS]), WOOL), elder: c(of(COATS), WOOL), long: c(of(LADY), WOOL), trench: c(of(LADY), SMOOTH), short: c(of(LADY), WOOL), knit: c(of(KNITS), KNIT), office: c(of(DARK), WOOL), kimono: c(of(KIMONO), SMOOTH) }[K];
  const legs = { coat: c(of(TROUSERS), WOOL), suit: [...top.slice(0, 3), WOOL], down: c(of(JEANS), DENIM), parka: c(of(JEANS), DENIM), jacket: c(of(TROUSERS), DENIM), elder: c(of(TROUSERS), WOOL), long: c('#1d1d20', SMOOTH), trench: c(of(['#1d1d20', '#c7a287']), SMOOTH), short: c(of(SKIRTS), WOOL), knit: c(of(TROUSERS.concat(SKIRTS)), WOOL), office: [...top.slice(0, 3), WOOL], kimono: [...top.slice(0, 3), SMOOTH] }[K];
  const tone = of(TONE), hair = K === 'elder' ? c(of(GREY), HAIR) : c(F.woman ? of(HAIRS) : of(HAIRS.slice(0, 3)), HAIR), inner = F.scarf ? c(of(SCARF), KNIT) : c(K === 'kimono' ? '#e9e4d8' : of(K === 'suit' || K === 'coat' || K === 'office' ? SHIRT.slice(0, 3) : SHIRT), WOOL), shoes = K === 'down' || K === 'parka' || K === 'knit' ? c(of(SNEAKER), LEATHER) : c(of(SHOE), LEATHER), bag = K === 'short' ? c(of(['#e9e6de', '#23303c', '#c9b48c', '#1c1c1e', '#dfe6e4']), PAPER) : c(of(BAGS), LEATHER), trim = K === 'kimono' ? c(of(['#c9b57d', '#d8d2c0', '#2e3c4e']), SMOOTH) : F.hat ? c(of(['#24262b', '#6b6152', '#343d4a']), WOOL) : c(of(['#1c1d20', '#3a2a20', '#28384a']), LEATHER);
  const phone = !HOW[K].item && K !== 'kimono' && rnd() < 0.24; return { i, k: { ...HOW[K], phone }, row: [c(tone, SKIN), hair, top, inner, legs, shoes, bag, trim, [rnd() < 0.27 ? 1 : 0, F.woman ? 1 : 0, ['coat', 'long', 'trench', 'short', 'elder', 'suit', 'office'].includes(K) ? 1 : 0, rnd()], [phone ? 1 : 0, rnd() < 0.62 ? 1 : 0, F.bag === 'back' ? 1 : 0, (K === 'suit' || K === 'coat') && rnd() < 0.7 ? 1 : 0]] };
}

const PLACE = /* glsl */`
  vec4 r0 = vec4(0.), r1 = vec4(0.), r2 = vec4(0.), q0 = vec4(0.), q1 = vec4(0.), q2 = vec4(0.); int row = int(aRow + .5);
  for (int i = 0; i < 3; i++) { float w = aW[i]; if (w <= 0.) continue; int b = int(aB[i] + .5) * 3; r0 += w * texelFetch(tNow, ivec2(b, row), 0); r1 += w * texelFetch(tNow, ivec2(b + 1, row), 0); r2 += w * texelFetch(tNow, ivec2(b + 2, row), 0); q0 += w * texelFetch(tLast, ivec2(b, row), 0); q1 += w * texelFetch(tLast, ivec2(b + 1, row), 0); q2 += w * texelFetch(tLast, ivec2(b + 2, row), 0); }
  { vec4 h = vec4(P, 1.); W = vec3(dot(r0, h), dot(r1, h), dot(r2, h)); Wp = vec3(dot(q0, h), dot(q1, h), dot(q2, h)); N = normalize(vec3(dot(r0.xyz, N), dot(r1.xyz, N), dot(r2.xyz, N))); } vR = P; vA = aP0; vB = aP1; vRow = row;`;
const SKINNED = 'uniform sampler2D tNow, tLast; in vec4 aB, aW, aP0, aP1; in float aRow; out vec3 vR; out vec4 vA, vB; flat out int vRow;', FRAGS = 'uniform sampler2D tLook; uniform float uNight; in vec3 vR; in vec4 vA, vB; flat in int vRow;';

export class People {
  /** crowd: crowd.js; ground(x, y): height of the street at plan (x, y); mix: how much more often than in Ginza a kind is seen. */
  constructor(world, crowd, org, ground, { seed = 11, mix = {} } = {}) {
    this.crowd = crowd; this.org = org; this.ground = ground; this.rain = false; const n = this.n = crowd.people.length; this.last = new Int32Array(n).fill(-9); this.tick = 0; this.shown = 0; this.look = crowd.people.map((p) => lookOf(p, seed, (f) => f.p * (mix[f.key] ?? 1)));
    const tex = (w, h, data) => { const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; return t; }; this.bones = [0, 1].map(() => tex(W, Math.max(1, n), new Float32Array(W * Math.max(1, n) * 4))); const L = new Float32Array(LOOK * Math.max(1, n) * 4); this.look.forEach((q, i) => q.row.forEach((c, k) => L.set(c, (i * LOOK + k) * 4)));
    this.U = { tNow: { value: this.bones[0] }, tLast: { value: this.bones[1] }, tLook: { value: tex(LOOK, Math.max(1, n), L) }, uNight: { value: 0 } }; this.world = world; this.sets = FIGURES.map(() => []);
    this.mat = makeMaterial({ name: 'people', noUv: true, uniforms: this.U, vertPars: SKINNED, place: PLACE, fragPars: FRAGS + PAINT[0], frag: PAINT[1] });
    this.wet = makeMaterial({ name: 'umbrella', noUv: true, side: THREE.DoubleSide, uniforms: this.U, vertPars: SKINNED, place: PLACE, fragPars: FRAGS, alpha: 'float vinyl = texelFetch(tLook, ivec2(9, vRow), 0).g; if (vinyl > .5 && vA.r > .5) alpha = ign(px + 5.588 * mod(uFrame, 64.)) < .16 + .75 * pow(1. - abs(dot(N, normalize(uCam - vW))), 3.) ? 1. : 0.;', frag: 'vec3 c = texelFetch(tLook, ivec2(7, vRow), 0).rgb; s.albedo = vA.r > .5 ? mix(c * .6 + .01, vec3(.75), vinyl) : vec3(.10); s.rough = mix(.55, .12, vinyl); s.trans = s.albedo * .5; if (vA.r < .5) { s.metal = .8; s.rough = .35; }' });
    this.phones = this.set({ ...slab(), w1: new Uint8Array(24 * 4) }, this.mat, n, true); this.brollies = this.set(canopy(), this.wet, n, false);
    this.ready = this.build();
  }
  /** One shape for many: rows of everybody drawn with it are filled in for every picture. */
  set(g, mat, n, shadow) {
    const G = new THREE.InstancedBufferGeometry(), a = (k, v, s, norm = false) => G.setAttribute(k, new THREE.BufferAttribute(v, s, norm)); a('position', g.p, 3); a('normal', g.n, 3); a('aP0', g.w0, 4, true); a('aP1', g.w1, 4, true); a('aB', g.bi, 4); a('aW', g.bw, 4, true); G.setIndex(new THREE.BufferAttribute(g.i, 1)); const rows = new THREE.InstancedBufferAttribute(new Float32Array(Math.max(1, n)), 1); rows.setUsage(THREE.DynamicDrawUsage); G.setAttribute('aRow', rows); G.instanceCount = 0;
    const m = new THREE.Mesh(G, mat); m.frustumCulled = false; m.visible = false; this.world.add(m, { shadow, maxCascade: 1 }); return { m, rows, n: 0 };
  }
  async build() {
    const of = 3, count = this.look.reduce((a, q) => { a[q.i] = (a[q.i] || 0) + 1; return a; }, []); await Promise.all(Array.from({ length: of }, (_, part) => new Promise((res, rej) => { const w = new Worker(new URL('./figure.js', import.meta.url), { type: 'module' }); w.onerror = (e) => rej(new Error(e.message || 'figure.js')); w.onmessage = ({ data: d }) => { if (d.error) { rej(new Error(d.error)); w.terminate(); } else if (d.done !== undefined) { this.ms = Math.max(this.ms || 0, d.done); w.terminate(); res(); } else this.sets[d.i][d.l] = this.set(d.g, this.mat, count[d.i] || 1, true); }; w.postMessage({ part, of }); }))); return this;
  }
  /** Before a picture: everybody whom the camera, the car's cameras or the mirrors could see, k of the way between two steps. */
  update(cam, ego, fwd, k, time, night) {
    if (!this.n) return; this.tick++; this.bones.reverse(); const [now, last] = this.bones; this.U.tNow.value = now; this.U.tLast.value = last; this.U.uNight.value = night ? 1 : 0; const all = [this.phones, this.brollies, ...this.sets.flat()]; for (const s of all) s.n = 0; let late = false;
    const e = cam.matrixWorld.elements, cx = e[12], cz = e[14], f = [-e[8], -e[9], -e[10]], th = Math.tan(cam.fov * Math.PI / 360), tx = th * cam.aspect, zoom = th / 0.45, put = (s, i) => { if (s) s.rows.array[s.n++] = i; }; this.shown = 0;
    this.crowd.people.forEach((p, i) => {
      const x = p.x0 + (p.x - p.x0) * k, y = p.y0 + (p.y - p.y0) * k, X = x - this.org[0], Z = this.org[1] - y, dx = X - cx, dz = Z - cz, dy = 1 - e[13], d = Math.hypot(dx, dz), a = dx * f[0] + dy * f[1] + dz * f[2], ex = X - ego.x, ez = Z - ego.z, r = Math.hypot(ex, ez), near = d * zoom, ahead = r < 105 && ex * fwd.x + ez * fwd.z > r * 0.42 || r < 16;
      const seen = a > -1.5 && Math.hypot(dx * dx + dy * dy + dz * dz - a * a) ** 0.5 < Math.max(a, 0) * Math.hypot(tx, th) + 2.2 && near < 260; if (!seen && !ahead) return; this.shown++;
      const q = this.look[i], v = p.vel, w = p.w = p.w === undefined || p.jump ? clamp((v - 0.1) / 0.6, 0, 1) : p.w + (clamp((v - 0.1) / 0.6, 0, 1) - p.w) * 0.14, dyaw = Math.atan2(Math.sin(p.yaw - p.yaw0), Math.cos(p.yaw - p.yaw0)), rain = this.rain && p.look < 0.9 && !q.k.obi;
      ME.x = X; ME.z = Z; ME.y = this.ground(x, y); ME.yaw = p.yaw0 + dyaw * k; ME.phase = p.phase0 + (p.phase - p.phase0) * k; ME.walk = w * w * (3 - 2 * w); ME.reach = stride(p); ME.height = p.height * (q.k.woman ? 0.965 : 1.01); ME.look = p.look; ME.t = time; ME.rain = rain; ME.turn = p.rest > 0 ? 0 : 0.5 * Math.max(0, Math.sin(time * 0.23 + p.look * 40) - 0.6) * (p.look > 0.5 ? 1 : -1);
      const o = i * W * 4; pose(ME, q.k, now.image.data, o); if (this.last[i] !== this.tick - 1 || p.jump) { last.image.data.set(now.image.data.subarray(o, o + W * 4), o); late = true; } this.last[i] = this.tick;
      const size = Math.min(seen ? near : 1e9, ahead ? r * 1.7 : 1e9), L = this.sets[q.i]; put(L[size < 7.5 ? 0 : size < 30 ? 1 : 2] || L[2], i); if (q.k.phone && !q.k.item) put(this.phones, i); if (rain) put(this.brollies, i);
    });
    now.needsUpdate = true; if (late) last.needsUpdate = true; for (const s of all) { s.m.geometry.instanceCount = s.n; s.m.visible = s.n > 0; if (s.n) { s.rows.clearUpdateRanges(); s.rows.addUpdateRange(0, s.n); s.rows.needsUpdate = true; } }
  }
}
const ME = { x: 0, y: 0, z: 0, yaw: 0, phase: 0, walk: 0, reach: 1, height: 1.7, look: 0, t: 0, turn: 0, rain: false };

/** A telephone in the right hand; its lit side (part 3 of the second four) is turned to the face. */
function slab() {
  const c = [HAND[0] + 0.044, 0.748, HAND[2] - 0.004], h = [0.0045, 0.074, 0.036], p = [], n = [], w0 = [], bi = [], bw = [], i = [], w1 = []; for (const [a, e] of [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]]) { const b = (a + 1) % 3, d = (a + 2) % 3, k = p.length / 3; for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const q = [0, 0, 0]; q[a] = c[a] + e * h[a]; q[b] = c[b] + u * h[b] * e; q[d] = c[d] + v * h[d]; p.push(...q); const m = [0, 0, 0]; m[a] = e; n.push(...m); w0.push(0, 0, 0, 0); w1.push(0, 0, 0, 0); bi.push(6, 0, 0, 0); bw.push(255, 0, 0, 0); } i.push(k, k + 1, k + 2, k, k + 2, k + 3); }
  return { p: Float32Array.from(p), n: Float32Array.from(n), w0: Uint8Array.from(w0), bi: Uint8Array.from(bi), bw: Uint8Array.from(bw), i: Uint16Array.from(i) };
}
/** An open umbrella over the hand that holds it: the cover (first part) with eight ribs, the stick. */
function canopy() {
  const p = [], n = [], w0 = [], i = [], R = 0.52, top = 0.80, N = 32, M = 6, add = (P, Q, a) => { p.push(...P); n.push(...Q); w0.push(a, 0, 0, 0); return p.length / 3 - 1; };
  for (let j = 0; j <= M; j++) for (let k = 0; k <= N; k++) { const a = k / N * 6.28318, t = j / M, rib = Math.abs(Math.sin(a * 4)), r = R * t * (1 - 0.05 * t * rib), y = top - 0.24 * t * t - 0.035 * t * t * rib; add([r * Math.cos(a), y, r * Math.sin(a)], [Math.cos(a) * t * 0.9, 1 - 0.35 * t, Math.sin(a) * t * 0.9], 255); if (j && k) { const q = j * (N + 1) + k; i.push(q, q - 1, q - N - 2, q, q - N - 2, q - N - 1); } }
  const rod = (a, b, r) => { const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...d), u = Math.abs(d[1]) > 0.7 * l ? [1, 0, 0] : [0, 1, 0], s = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]], m = Math.hypot(...s), S = s.map((v) => v / m), T = [(d[1] * S[2] - d[2] * S[1]) / l, (d[2] * S[0] - d[0] * S[2]) / l, (d[0] * S[1] - d[1] * S[0]) / l], k = p.length / 3; for (const e of [a, b]) for (let q = 0; q < 6; q++) { const c = Math.cos(q * 1.0472), z = Math.sin(q * 1.0472), o = [0, 1, 2].map((v) => S[v] * c + T[v] * z); add([0, 1, 2].map((v) => e[v] + o[v] * r), o, 0); } for (let q = 0; q < 6; q++) { const r2 = (q + 1) % 6; i.push(k + q, k + r2, k + 6 + q, k + r2, k + 6 + r2, k + 6 + q); } };
  rod([0, -0.10, 0], [0, top + 0.05, 0], 0.006); for (let k = 0; k < 8; k++) { const a = k * 0.785398, c = Math.cos(a), s = Math.sin(a); for (let j = 1; j < 4; j++) { const q = (t) => [R * t * c, top - 0.24 * t * t - 0.004, R * t * s]; rod(q((j - 1) / 3), q(j / 3), 0.0022); } }
  const m = p.length / 3, bi = new Uint8Array(m * 4), bw = new Uint8Array(m * 4); for (let k = 0; k < m; k++) { bi[4 * k] = 14; bw[4 * k] = 255; } return { p: Float32Array.from(p), n: Float32Array.from(n), w0: Uint8Array.from(w0), w1: new Uint8Array(m * 4), bi, bw, i: Uint16Array.from(i) };
}

/** Cloth, skin, hair and faces, painted by where a point lies on the figure at rest (vR). */
const PAINT = [/* glsl */`
float n3(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); vec2 e = vec2(0., 1.); return mix(mix(mix(hash13(i), hash13(i + e.yxx), f.x), mix(hash13(i + e.xyx), hash13(i + e.yyx), f.x), f.y), mix(mix(hash13(i + e.xxy), hash13(i + e.yxy), f.x), mix(hash13(i + e.xyy), hash13(i + e.yyy), f.x), f.y), f.z); }
vec3 bump(vec3 N, float h){ vec3 a = dFdx(vW), b = dFdy(vW), r1 = cross(b, N), r2 = cross(N, a); float d = dot(a, r1); vec3 g = sign(d) * (dFdx(h) * r1 + dFdy(h) * r2); return normalize(max(abs(d), 1e-9) * N - g); }
float el(vec2 p, vec2 c, vec2 r, float soft){ return smoothstep(1. + soft, 1. - soft, length((p - c) / r)); }
`, /* glsl */`
do {
  vec3 R = vR; float az = abs(R.z), top4 = max(max(vA.x, vA.y), max(vA.z, vA.w)), low4 = max(max(vB.x, vB.y), max(vB.z, vB.w));
  if (top4 + low4 < .01) { bool lit = R.x > ${(HAND[0] + 0.0482).toFixed(4)} && abs(R.y - .748) < .070 && abs(R.z - ${(HAND[2] - 0.004).toFixed(4)}) < .033; s.albedo = vec3(.012); s.rough = .15; if (lit) { vec2 q = (R.yz - vec2(.748, .26)) * vec2(1., 2.); float t = step(.5, hash12(floor(q * 90.) + float(vRow))); s.emissive = mix(vec3(.55, .70, .95), vec3(.9, .92, .95), t) * mix(.10, .22, uNight) * (.55 + .45 * step(.3, hash12(floor(q * vec2(36., 12.)) + 7.))); } break; }      // a telephone
  int k = top4 >= low4 ? (vA.x == top4 ? 0 : vA.y == top4 ? 1 : vA.z == top4 ? 2 : 3) : (vB.x == low4 ? 4 : vB.y == low4 ? 5 : vB.z == low4 ? 6 : 7);
  vec4 c = texelFetch(tLook, ivec2(k, vRow), 0), o = texelFetch(tLook, ivec2(8, vRow), 0), q = texelFetch(tLook, ivec2(9, vRow), 0); vec3 al = c.rgb; float m = c.a, sd = o.a * 37., rough = .92, h = 0., far = length(uCam - vW), fine = smoothstep(14., 5., far); vec3 V = normalize(uCam - vW);
  if (m < .5 || abs(m - 1.) < .5 || abs(m - 5.) < .5 || abs(m - 7.) < .5) {      // cloth: folds, the weave, a bright rim of fibres
    vec3 g = R + sd; h = .0055 * n3(g * vec3(13., 7., 13.)) + .0030 * n3(g * vec3(26., 15., 26.) + 3.);
    if (k == 2 && az > .16) h += .0035 * sin(R.y * 95. + 5. * n3(g * 14.)) * smoothstep(.13, .0, abs(R.y - 1.09)); if (k == 4) h += .0040 * sin(R.y * 80. + 6. * n3(g * 12.)) * (smoothstep(.12, 0., abs(R.y - .47)) + smoothstep(.10, 0., abs(R.y - .11)));
    if (abs(m - 5.) < .5) { h += fine * .0012 * sin(R.y * 900.) * sin(atan(R.z, R.x) * 70.); rough = .95; } else h += fine * .00022 * (n3(R * 700.) - .5);
    al *= .82 + .30 * n3(g * vec3(9., 5., 9.) + 9.); if (abs(m - 7.) < .5) al *= .85 + .45 * smoothstep(.10, .0, abs(R.y - .55)) * smoothstep(0., .06, R.x); if (abs(m - 1.) < .5) rough = .58; float nv = sat(dot(s.N, V)); al *= 1. + (abs(m - 1.) < .5 ? .15 : .55) * pow(1. - nv, 3.);
    if (k == 2) {      // the front: an opening with buttons, the lapels, pockets; quilted down
      float edge = R.z - .016, on = step(.02, R.x); if (o.b > .5) { float lap = .058 * sat((R.y - 1.16) / .24) + .002; bool in1 = on > .5 && R.y > 1.162 && az < lap;  al *= 1. - .55 * on * smoothstep(.0035, .0008, abs(edge)) * step(R.y, 1.17); al *= 1. - .45 * on * smoothstep(.004, .001, abs(az - lap - .040 * sat((R.y - 1.17) / .10) * sat((1.44 - R.y) / .16))) * step(1.17, R.y); float by = fract((R.y - .02) / .115) - .5; if (on > .5 && R.y > .80 && R.y < 1.16) al = mix(al, vec3(.02), el(vec2(R.z, by * .115), vec2(.034, 0.), vec2(.0095), .12)); al *= 1. - .4 * on * smoothstep(.003, .0008, abs(R.y - .955)) * step(.075, az) * step(az, .150); if (in1) { al = texelFetch(tLook, ivec2(3, vRow), 0).rgb * (.80 + .25 * smoothstep(0., .02, lap - az)); h *= .4; rough = .8; if (q.a > .5 && az < mix(.020, .011, sat((R.y - 1.20) / .20))) al = vec3(.03, .05, .10) + .05 * vec3(o.a, .5 * o.a, 1. - o.a); } }
      else al *= 1. - .55 * on * smoothstep(.004, .001, az); if (q.b > .5 && R.y > 1.10 && abs(az - .098 + .03 * sat((R.y - 1.30) / .12)) < .019) { al = texelFetch(tLook, ivec2(6, vRow), 0).rgb * (.8 + .3 * step(.013, abs(az - .098 + .03 * sat((R.y - 1.30) / .12)))); h = 0.; rough = .6; } if (q.r > .5 && uNight > .5) s.emissive += al * vec3(.35, .45, .6) * .05 * smoothstep(.5, .0, distance(R, vec3(.25, 1.25, .1))); }
    if (k == 3 && q.a > .5 && R.x > 0. && az < .013) al = vec3(.03, .05, .10) + .05 * vec3(o.a, .5 * o.a, 1. - o.a);      // a tie
    if (k == 4 && m < .5 && R.x > 0.) h += .003 * smoothstep(.010, .0, abs(az - .093));
  } else if (abs(m - 3.) < .5) {      // skin
    rough = .52; al *= .94 + .10 * n3(R * 60. + sd); if (R.y > 1.46) { al *= mix(.82, 1., smoothstep(1.46, 1.505, R.y)); if (R.x > .015) {
      vec2 f = vec2(az, R.y); vec3 rose = al * vec3(1.02, .72, .68); al = mix(al, rose, .30 * el(f, vec2(.040, 1.552), vec2(.026, .020), .8)); al = mix(al, al * vec3(.62, .50, .47), .55 * el(f, vec2(.031, 1.590), vec2(.024, .013), .5));      // cheeks, the sockets
      vec3 hr = texelFetch(tLook, ivec2(1, vRow), 0).rgb; al = mix(al, vec3(.42, .40, .38), el(f, vec2(.0305, 1.5845), vec2(.0125, .0048), .15)); al = mix(al, vec3(.012, .009, .008), el(f, vec2(.0305, 1.5845), vec2(.0056, .0056), .15)); al = mix(al, hr * .5 + .004, .9 * el(f, vec2(.0305, 1.5895), vec2(.0145, .0022 + .001 * o.g), .3)); al = mix(al, hr + .01, .75 * el(f, vec2(.0325, 1.6045 - .12 * max(0., az - .035)), vec2(.0165, .0032), .5));
      al = mix(al, mix(vec3(.36, .17, .14), vec3(.40, .11, .10), o.g), .75 * el(f, vec2(0., 1.5230), vec2(.0215, .0062), .25)); al *= 1. - .5 * smoothstep(.0018, .0004, abs(R.y - 1.5230)) * step(az, .019); al *= 1. - .5 * el(f, vec2(.0065, 1.5495), vec2(.0045, .0025), .4);
      if (o.r > .5 && R.y < 1.566 && R.y > 1.487 && az < .066) { al = vec3(.72, .73, .74); rough = .95; h = .0012 * sin(R.y * 400.); } } }      // a mask
    s.trans = al * vec3(.20, .10, .07); if (q.r > .5 && uNight > .5 && R.y > 1.46) s.emissive += al * vec3(.45, .62, .95) * .06 * sat(R.x * 14.);
  } else if (abs(m - 4.) < .5) { float a = atan(R.z, R.x + .03) * 34.; h = .0016 * n3(vec3(a, R.y * 9., sd)) + fine * .0009 * n3(vec3(a * 5., R.y * 14., sd)); al *= .65 + .8 * n3(vec3(a * 2., R.y * 5., sd + 4.)); rough = .40; s.f0 = .046; }
  else if (abs(m - 2.) < .5) { rough = .34; h = fine * .0004 * n3(R * 260.); al *= .9 + .2 * n3(R * 20. + sd); if (k == 5 && R.y < .018) { al = vec3(.02); rough = .8; } if (k == 6) al *= 1. - .5 * smoothstep(.004, .001, abs(fract(R.y * 6.) - .5) / 6.); }
  else { rough = .62; if (abs(m - 6.) < .5) { vec2 p = vec2(R.x - .012, R.y - .52); al = mix(al, dot(al, vec3(.33)) > .3 ? vec3(.05, .06, .08) : vec3(.62, .56, .42), .85 * (step(abs(p.x), .045) * step(abs(p.y - .012), .010) * step(.3, hash12(floor(vec2(R.x * 160., sd)))) + step(abs(p.x), .030) * step(abs(p.y + .012), .002))); } }      // a paper bag with a name
  s.albedo = min(al, vec3(.82)); s.rough = rough; if (h != 0. && far < 40.) s.N = bump(s.N, h * smoothstep(40., 12., far)); s.ao *= mix(.55, 1., smoothstep(.0, .5, R.y)) * mix(.8, 1., smoothstep(.10, .20, az + step(1.4, R.y)));
} while (false);`];

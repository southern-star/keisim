// The broad-leaved trees of the pass (maple, beech and oak, birch) and the dark firs between them: geometry near the
// road, pictures of the same trees for the whole mountainside, and the dwarf bamboo under them.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { keep, sprayBuilder } from '../../engine/bake.js';
import { noise2, rng } from '../../physics/noise.js';
import { Geo, NMAP, TREE_H, crown, trunk } from '../plants.js';
import { scatterMaterial } from '../scatter.js';
import { FALL } from './looks.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z), tex = (value) => ({ value });
/** The kinds: height of the tree at scale 1, its crown (half width, centre, half height), stem radius, bark. */
export const KINDS = [
  { name: 'maple', h: 13, rx: 4.3, cy: 8.3, ry: 4.4, r0: 0.21, fork: 0.24, bark: [0.085, 0.070, 0.056], pale: 0, lobes: 13 },
  { name: 'beech', h: 17, rx: 4.5, cy: 11.2, ry: 5.6, r0: 0.30, fork: 0.34, bark: [0.125, 0.116, 0.102], pale: 0.35, lobes: 15 },
  { name: 'birch', h: 15, rx: 3.0, cy: 10.0, ry: 4.9, r0: 0.16, fork: 0.42, bark: [0.36, 0.315, 0.26], pale: 1, lobes: 10 },
  { name: 'fir', h: 18, fir: true },
];
export const FIR = 18 / TREE_H;

/** Where the leaves are: balls round the ends of the limbs. */
function lobesOf(k) {
  const K = KINDS[k], r = rng(k * 131 + 17), out = []; for (let i = 0; i < K.lobes; i++) { const u = (i + 0.5) / K.lobes, y = -0.75 + 1.65 * u, w = Math.sqrt(Math.max(0.05, 1 - (y * 0.93) ** 2)), a = i * 2.39996 + r() * 0.6, q = (0.52 + 0.25 * r()) * w; out.push({ c: V(Math.cos(a) * q * K.rx, K.cy + y * 0.72 * K.ry, Math.sin(a) * q * K.rx), r: (0.40 + 0.15 * r()) * Math.min(K.rx, K.ry * 0.9) }); }
  out.push({ c: V(0, K.cy + 0.3 * K.ry, 0), r: 0.5 * K.rx }); return out;
}
export function limbs(k, seg, fine) {
  const K = KINDS[k], G = new Geo(), r = rng(k * 71 + 5), fork = K.h * K.fork;
  const tube = (pts, r0, r1, n, v0 = 0) => { let base = [], len = v0; pts.forEach((p, j) => { const t = j / (pts.length - 1), d = (pts[Math.min(pts.length - 1, j + 1)].clone()).sub(pts[Math.max(0, j - 1)]).normalize(), s = V(d.y, -d.x, 0.01).cross(d).normalize(), f = s.clone().cross(d), R = r0 + (r1 - r0) * t; if (j) len += p.distanceTo(pts[j - 1]); const ids = []; for (let i = 0; i <= n; i++) { const a = i / n * 6.2832, flare = p.y < 1.2 && v0 === 0 ? 1 + 0.75 * Math.exp(-Math.max(-0.2, p.y) / 0.28) * (0.65 + 0.35 * Math.cos(a * 4 + k)) : 1, q = s.clone().multiplyScalar(Math.cos(a)).addScaledVector(f, Math.sin(a)), R1 = R * flare * (1 + 0.10 * (noise2(a * 1.3 + k * 9, p.y * 0.7) - 0.5)); ids.push(G.v([p.x + q.x * R1, p.y + q.y * R1, p.z + q.z * R1], [q.x, q.y, q.z], [i / n * Math.max(1, Math.round(R * 14)), len / 1.6])); } if (j) for (let i = 0; i < n; i++) { const a = base[i], b = ids[i]; G.tri(a, a + 1, b); G.tri(a + 1, b + 1, b); } base = ids; }); };
  // one stem that goes on into the crown and thins as limbs leave it, at one height after the other
  const bend = V((r() - 0.5) * 0.9, 0, (r() - 0.5) * 0.9), tip = K.cy + 0.35 * K.ry, axis = (y) => { const t = Math.max(0, y) / tip; return V(bend.x * t * t + 0.10 * Math.sin(t * 7 + k), y, bend.z * t * t + 0.10 * Math.cos(t * 6 + k) - 0.10); }, thick = (y) => K.r0 * (1.08 - 0.86 * (Math.max(0, y) / tip) ** 0.85), ys = fine === true ? [-1.6, 0, 0.35, 1.2, fork * 0.6, fork, 0.5 * (fork + K.cy), K.cy, tip] : [-1.6, 0, 1.0, fork, K.cy, tip]; tube(ys.map(axis), K.r0 * 1.12, K.r0 * 0.24, seg);
  if (fine === 'stem') return G.build(); const L = lobesOf(k); L.forEach((o, i) => { if (i === L.length - 1) return; const main = i % 3 === 0, y0 = Math.min(fork * (0.92 + 0.12 * r()) + (tip * 0.92 - fork) * (i / L.length) ** 1.15, o.c.y - 0.12 * K.ry), from = axis(Math.max(fork * 0.85, y0)), mid = from.clone().lerp(o.c, 0.5).add(V(0, -0.10 * o.c.distanceTo(from) * (0.5 + r()), 0)), a = thick(from.y) * (main ? 0.52 : 0.40), pts = [from.clone().add(V(0, -0.15, 0)), from.clone().lerp(mid, 0.5).add(V((r() - 0.5) * 0.3, 0.1, (r() - 0.5) * 0.3)), mid, o.c.clone().lerp(mid, 0.3), o.c]; tube(fine ? pts : [pts[0], pts[2], pts[4]], a, a * 0.28, Math.max(3, main ? seg >> 1 : seg >> 2), 1);
    if (fine) for (let b = 0; b < 3; b++) { const d = V(r() - 0.5, r() * 0.8 - 0.1, r() - 0.5).normalize(), p = mid.clone().lerp(o.c, 0.3 + 0.3 * b); tube([p, p.clone().addScaledVector(d, o.r * 0.5).add(V(0, 0.1, 0)), p.clone().addScaledVector(d, o.r * 0.95)], a * 0.32, a * 0.08, 3, 1); } });
  return G.build();
}
/** Cards of twigs over the balls. aInfo as in plants.js leafMaterial(): phase, shade inside, how far it swings, kind. */
export function foliage(k, cards, size, segs = 2) {
  const K = KINDS[k], G = new Geo(1), r = rng(k * 53 + cards), L = lobesOf(k), mid = V(0, K.cy - 0.1 * K.ry, 0); let sum = 0; for (const o of L) sum += o.r * o.r;
  for (const o of L) { const n = Math.max(3, Math.round(cards * o.r * o.r / sum)); for (let i = 0; i < n; i++) {
    const y = 1 - 1.75 * ((i + r()) / n), a = i * 2.39996 + r(), w = Math.sqrt(Math.max(0, 1 - y * y)), out = V(Math.cos(a) * w, y, Math.sin(a) * w), c = o.c.clone().addScaledVector(out, o.r * (0.62 + 0.42 * r())), S = size * (0.78 + 0.5 * r());
    // twigs reach outward and hang a little; the card lies roughly level, as leaves turn to the light
    const d = V(out.x + (r() - 0.5) * 0.7, out.y * 0.45 - 0.10 + (r() - 0.5) * 0.5, out.z + (r() - 0.5) * 0.7).normalize(), up0 = V((r() - 0.5) * 0.9 + out.x * 0.5, 1, (r() - 0.5) * 0.9 + out.z * 0.5), side = d.clone().cross(up0).normalize(), up = side.clone().cross(d).normalize(), ph = r(), away = c.clone().sub(mid), deep = Math.min(1, Math.hypot(away.x / K.rx, away.y / K.ry, away.z / K.rx)), sh = (0.34 + 0.66 * deep ** 1.5) * (0.70 + 0.30 * Math.min(1, Math.max(0, (c.y - K.cy + K.ry) / (1.5 * K.ry)))), ids = [];
    for (let j = 0; j <= segs; j++) { const u = j / segs, q = c.clone().addScaledVector(d, S * (u - 0.45)).add(V(0, -0.14 * S * u * u, 0)); for (const s of [-1, 1]) { const p = q.clone().addScaledVector(side, s * S * 0.5).addScaledVector(up, -0.08 * S), nn = out.clone().multiplyScalar(0.75).addScaledVector(away.clone().normalize(), 0.55).addScaledVector(up, 0.35).normalize(); ids.push(G.v([p.x, p.y, p.z], [nn.x, nn.y, nn.z], [0.5 + s * 0.5, u], [ph, sh, 0.012 + 0.03 * u, 0])); } }
    for (let j = 0; j < segs; j++) { const q = 2 * j; G.tri(ids[q], ids[q + 1], ids[q + 2]); G.tri(ids[q + 1], ids[q + 3], ids[q + 2]); }
  } }
  return G.build();
}

/** Leaves without a colour of their own (grey, each a little different): the tree gives them its colour. lobed: maple. */
export function leafSpray(rnd, lobed) {
  const S = sprayBuilder(rnd), bark = [0.20, 0.15, 0.12];
  const leaf = (p, a, L) => { const d = [Math.cos(a), Math.sin(a)], q = [-d[1], d[0]], z = 0.02 + rnd() * 0.3, l0 = 0.62 + 0.55 * rnd(), gr = 0.80 + 0.42 * rnd(), c = [l0, l0 * gr, l0 * (0.8 + 0.4 * rnd())], tl = [(rnd() - 0.5) * 0.9, (rnd() - 0.5) * 0.9], N = (s) => { const v = [tl[0] + q[0] * s, tl[1] + q[1] * s, 1], l = Math.hypot(...v); return v.map((x) => x / l); }, P = (u, o) => [p[0] + d[0] * L * u + q[0] * L * o, p[1] + d[1] * L * u + q[1] * L * o, z], dim = c.map((x) => x * 0.72);
    if (lobed) { const o = P(0.32, 0); for (let i = -2; i <= 2; i++) { const b = i * 0.62, l = [0.74, 0.62, 0.42][Math.abs(i)], w = 0.105, e = (r1, x) => { const cs = Math.cos(b), sn = Math.sin(b); return P(0.32 + r1 * cs - x * sn, r1 * sn + x * cs); }; S.tri(o, e(l * 0.45, -w), e(l, 0), [dim, c, c], N(-0.2 + i * 0.1)); S.tri(o, e(l, 0), e(l * 0.45, w), [dim, c, c], N(0.2 + i * 0.1)); } S.line(p, o, L * 0.02, L * 0.015, bark, z); }
    else for (const s of [-1, 1]) { const n = 5, f = (u) => Math.sin(Math.PI * u ** 0.75) * 0.30; for (let k = 0; k < n; k++) { const u0 = k / n, u1 = (k + 1) / n; S.tri(P(u0, 0), P(u1, 0), P(u1, s * f(u1)), [dim, dim, c], N(s * 0.32)); S.tri(P(u0, 0), P(u1, s * f(u1)), P(u0, s * f(u0)), [dim, c, c], N(s * 0.32)); } } };
  const grow = (p, a, L, depth) => { const n = depth > 1 ? 12 : 9; let q = p.slice(), an = a; for (let i = 0; i < n; i++) { const t = [q[0] + Math.cos(an) * L / n, q[1] + Math.sin(an) * L / n]; S.line(q, t, 0.0032 * (1 - i / n) * depth, 0.0032 * (1 - (i + 1) / n) * depth, bark, 0.01); const s = i % 2 ? 1 : -1; if (depth > 1 && i > 0) grow(t, an + s * (0.7 + 0.35 * rnd()), L * (0.56 - 0.032 * i), depth - 1); if (depth === 1 || i > 2) for (const e of [1, -1]) if (e === s || rnd() < 0.55) leaf(t, an + e * (0.65 + 0.6 * rnd()), (lobed ? 0.082 : 0.068) * (0.75 + 0.5 * rnd())); q = t; an += (rnd() - 0.5) * 0.4; } leaf(q, an, 0.075); };
  grow([0.5, 0.02], Math.PI / 2, 0.84, 2); grow([0.5, 0.25], Math.PI / 2 + 0.75, 0.56, 2); grow([0.5, 0.25], Math.PI / 2 - 0.8, 0.56, 2); return S;
}
/** Dwarf bamboo: broad blades with pale edges, as they are from autumn on. */
export function sasaSpray(rnd) {
  const S = sprayBuilder(rnd); for (let i = 0; i < 5; i++) { let p = [0.5 + (rnd() - 0.5) * 0.3, 0], a = Math.PI / 2 + (rnd() - 0.5) * 0.7; const n = 6, L = 0.55 + 0.25 * rnd(); for (let k = 0; k < n; k++) { const q = [p[0] + Math.cos(a) * L / n, p[1] + Math.sin(a) * L / n]; S.line(p, q, 0.005, 0.004, [0.14, 0.14, 0.05], 0.01); if (k > 1) for (const s of [-1, 1]) if (rnd() < 0.85) { const b = a + s * (0.7 + 0.5 * rnd()), l = 0.21 + 0.09 * rnd(), w = 0.034 + 0.010 * rnd(), z = 0.03 + 0.3 * rnd(), g = 0.75 + 0.5 * rnd(); S.blade(q, b, l, w, [0.20, 0.185, 0.10], [0.23, 0.20, 0.11], z, 0.2, s * 0.3); S.blade([q[0] + Math.cos(b) * 0.012, q[1] + Math.sin(b) * 0.012], b, l * 0.88, w * 0.72, [0.036 * g, 0.070 * g, 0.018], [0.052 * g, 0.092 * g, 0.023], z + 0.012, 0.2, s * 0.3); } p = q; a += (rnd() - 0.5) * 0.3; } } return S;
}

// ---------------------------------------------------------------------- materials
/** Leaves coloured by the tree's own number (iRot.w). */
export const fallLeaves = (name, spray, o = {}) => scatterMaterial({
  name, side: THREE.DoubleSide, sway: 'aInfo.z * iPos.w * 6. + max(0., P.y - 1.) * .0014 * P.y', uniforms: { tA: tex(spray.a), tN: tex(spray.n), ...(o.uniforms || {}) },
  vertPars: 'in vec4 aInfo; out vec4 vInfo;', vertWorld: `vInfo = aInfo; { float f = sin(uTime * (5. + 3. * aInfo.x) + aInfo.x * 40. + W.x) , g = sin(uTimePrev * (5. + 3. * aInfo.x) + aInfo.x * 40. + W.x); W += N * f * aInfo.z * .16 * uWind.z; Wp += N * g * aInfo.z * .16 * uWind.z; }`,
  fragPars: 'in vec4 vInfo; uniform sampler2D tA, tN;' + NMAP + FALL,
  alpha: 'vec4 ta = texture(tA, vUv); { vec2 ts = vec2(textureSize(tA, 0)); vec2 gx = dFdx(vUv) * ts, gy = dFdy(vUv) * ts; float lod = max(0., .5 * log2(max(dot(gx, gx), dot(gy, gy)))); alpha = (ta.a * (1. + lod * .22) - mix(.28, .62, dither)) * 8. + .5; }',
  frag: `vec3 q = ta.rgb * ta.rgb; float c = clamp(vSeed + (vInfo.x - .5) * .09 + (q.g - q.r) * -.10, 0., 1.); vec3 alb = fall(c) * q.r * (.80 + .4 * fract(vInfo.x * 7.3)) * 1.1; vec3 n = unpackN(texture(tN, vUv), .8); s.N = normalize(cotan(N, vW, vUv) * n); s.albedo = alb; s.trans = alb * vec3(1.25, 1.15, .55); s.rough = .55; s.ao = vInfo.y; s.f0 = .035; s.envK = .35;` });
export const barkLook = (X, k) => scatterMaterial({ name: 'bark-' + KINDS[k].name, uniforms: { tRA: tex(X.rock.a), tRN: tex(X.rock.n), tMA: tex(X.moss.a), uBark: tex(V(...KINDS[k].bark)), uPale: tex(KINDS[k].pale) }, sway: 'max(0., P.y - 1.) * .0014 * P.y',
  vertPars: 'out float vH;', vertWorld: 'vH = P.y;', fragPars: 'in float vH; uniform sampler2D tRA, tRN, tMA; uniform vec3 uBark; uniform float uPale;' + NMAP,
  frag: `vec4 a = texture(tRA, vUv * vec2(1., .5) + vSeed), n = texture(tRN, vUv * vec2(1., .5) + vSeed); vec3 alb = uBark * (.55 + .8 * a.a); float bl = smoothstep(.52, .66, fbm(vec2(vUv.x * 2.2, vUv.y * 1.6) + vSeed * 40.)); alb = mix(alb, alb * vec3(.55, .62, .52), bl * (1. - uPale) + .4 * bl * uPale); float scar = uPale * smoothstep(.62, .72, fbm(vec2(vUv.x * 2., vUv.y * 11.) + vSeed * 90.)); alb = mix(alb, vec3(.045, .036, .03), scar * .8);
    float ms = smoothstep(.50, .75, fbm(vW.xz * 2.3 + vW.y * .8) + .40 * exp(-max(0., vH) * .8) - .06 * uPale) * (1. - .6 * uPale); vec4 ma = texture(tMA, vUv * vec2(1.5, 3.)); alb = mix(alb, ma.rgb * ma.rgb, ms * .9); s.N = normalize(cotan(N, vW, vUv) * unpackN(n, .7)); s.albedo = alb * mix(1., .65, uWet); s.rough = .85; s.ao = mix(.6, 1., smoothstep(-.2, .8, vH)); s.f0 = .03; s.envK = .5;` });

// ---------------------------------------------------------------------- the same trees from afar
const AZ = 8, EL = 3, ELS = [0, 0.55, 1.1], W = 13, H = 19.5;
/** One picture atlas of every kind from 8 sides and 3 heights; n.a: 1 where there are leaves. */
export function bakeTrees(baker, sprays, bough, dead, X) {
  const r = baker.r, tw = 112, th = 168, rows = EL * KINDS.length, sheet = () => baker.target(tw * AZ, th * rows, { depthBuffer: true, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, samples: 4 }), out = { a: sheet(), n: sheet() };
  const mk = (leafy, spray, body) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms: { tA: tex(spray.a), tD: tex(dead.a), tB: tex(leafy === 'fir' ? X.bark.a : X.rock.a), uB: tex(V(1, 1, 1)) }, vertexShader: `${leafy ? 'in vec4 aInfo;' : ''} out vec2 u; out vec3 n; out vec4 f; void main(){ u = uv; n = normal; f = ${leafy ? 'aInfo' : 'vec4(0.)'}; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
    fragmentShader: `precision highp float; in vec2 u; in vec3 n; in vec4 f; layout(location=0) out vec4 o; uniform sampler2D tA, tD, tB; uniform vec3 uB; void main(){ vec3 c; float leaf = ${leafy ? '1.' : '0.'}; ${leafy ? 'vec4 t = f.w > .5 ? texture(tD, u) : texture(tA, u); if (t.a < .3) discard; c = t.rgb * t.rgb * f.y;' : 'vec4 t = texture(tB, u); c = uB * (.55 + .8 * t.a);'} vec3 N = normalize(n); ${body} }` });
  keep(() => { const cam = new THREE.OrthographicCamera(-W / 2, W / 2, H / 2, -H / 2, 0, 200), cc = new THREE.Color(), ca = r.getClearAlpha(); r.getClearColor(cc); const scenes = KINDS.map((K, k) => { const s = new THREE.Scene(), a = new THREE.Mesh(K.fir ? trunk(1, 0.62, 12, 1) : limbs(k, 8, true)), b = new THREE.Mesh(K.fir ? crown(1, 0) : foliage(k, 520, 1.45)); for (const m of [a, b]) { m.frustumCulled = false; if (K.fir) m.scale.setScalar(FIR); s.add(m); } return { s, a, b, K, spray: K.fir ? bough : sprays[k === 0 ? 0 : 1] }; });
  for (const [key, body, clear] of [['a', 'o = vec4(sqrt(c), 1.);', [0.42, 0.42, 0.40]], ['n', 'o = vec4(N * .5 + .5, leaf);', [0.5, 0.75, 0.5]]]) {
    const t = out[key]; t.scissorTest = false; r.setRenderTarget(t); r.setClearColor(new THREE.Color().setRGB(...clear, THREE.LinearSRGBColorSpace), 0); r.clear();
    scenes.forEach((o, k) => { o.a.material = mk(false, o.spray, body); o.a.material.uniforms.uB.value.set(...(o.K.bark || [0.10, 0.07, 0.05])); o.b.material = mk(o.K.fir ? 'fir' : 'leaf', o.spray, body);
      for (let e = 0; e < EL; e++) for (let i = 0; i < AZ; i++) { const az = i / AZ * Math.PI * 2, el = ELS[e]; cam.position.set(0, H / 2 - 0.6, 0).add(V(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(100)); cam.up.set(0, 1, 0); cam.lookAt(0, H / 2 - 0.6, 0); cam.updateMatrixWorld(); t.viewport.set(i * tw, (k * EL + e) * th, tw, th); r.setRenderTarget(t); r.render(o.s, cam); } });
  }
  r.setRenderTarget(null); r.setClearColor(cc, ca); }); return { a: out.a.texture, n: out.n.texture };
}
/** Static squares of pictures; list: [{x, y, z, sc, k, c, yaw}]. from, to: where the real tree hands over to its picture. */
export function farTrees(world, atlas, list, { from, to, cell = 200, end = 1050, fadeEnd = 160 }) {
  const mat = makeMaterial({ name: 'far-tree', side: THREE.DoubleSide, shadow: false, uniforms: { tA: tex(atlas.a), tN: tex(atlas.n), uBand: tex(new THREE.Vector4(from, to, end - fadeEnd, end)) },
    vertPars: 'in vec4 iPos, iRot; uniform vec4 uBand; uniform vec3 uLodCam, uLodEgo; out vec2 vLod; flat out vec4 vI; flat out float vCell;',
    place: /* glsl */`
      float dl = min(distance(iPos.xyz, uLodCam), distance(iPos.xyz, uLodEgo) + 6.); vLod = vec2(smoothstep(uBand.x, uBand.y, dl), smoothstep(uBand.z, uBand.w, dl)); vI = iRot;
      vec3 C = iPos.xyz + vec3(0., ${(H / 2 - 0.6).toFixed(2)} * iPos.w, 0.), D = normalize(uCam - C); float el = asin(clamp(D.y, -1., 1.)), az = atan(D.x, D.z) - iRot.x, e = el < .27 ? 0. : el < .82 ? 1. : 2., i = mod(floor(az / 6.283185 * ${AZ}. + .5 + (fract(iRot.x * 9.7) - .5) * .8), ${AZ}.); vCell = (iRot.y * ${EL}. + e) * ${AZ}. + i;
      vec3 R = normalize(cross(vec3(0., 1., 0.), D)), Up = cross(D, R); W = C + (R * P.x * ${(W / 2).toFixed(2)} + Up * P.y * ${(H / 2).toFixed(2)}) * iPos.w * (vLod.x > 0. && vLod.y < 1. ? 1. : 0.); Wp = W; N = D;`,
    fragPars: 'in vec2 vLod; flat in vec4 vI; flat in float vCell; uniform sampler2D tA, tN;' + FALL,
    alpha: `if (vLod.x <= dither || vLod.y > dither) discard; vec2 cu = (vec2(mod(vCell, ${AZ}.), floor(vCell / ${AZ}.)) + clamp(vUv, .006, .994)) / vec2(${AZ}., ${EL * KINDS.length}.); vec4 ta = texture(tA, cu); alpha = (ta.a - mix(.22, .55, dither)) * 6. + .5;`,
    frag: `vec4 tn = texture(tN, cu); vec3 q = tn.xyz * 2. - 1.; float c1 = cos(vI.x), s1 = sin(vI.x); q = vec3(c1 * q.x + s1 * q.z, q.y, -s1 * q.x + c1 * q.z); s.N = normalize(q + vec3(0., .15, 0.)); s.Ng = normalize(mix(N, s.N, .6)); vec3 c = ta.rgb * ta.rgb; bool fir = vI.y > 2.5; vec3 leaf = fir ? c * mix(vec3(.62, .74, .70), vec3(.95, .95, .75), fract(vI.w * 7.3)) : fall(clamp(vI.w + (vUv.y - .5) * .05, 0., 1.)) * c.r * 1.15; s.albedo = mix(c, leaf, smoothstep(.1, .6, tn.a / max(.2, ta.a))) * (.84 + .32 * fract(vI.x * 3.7)); s.trans = s.albedo * (fir ? vec3(1.2, 1.3, .55) * .8 : vec3(1.2, 1.1, .55)); s.rough = .7; s.ao = .40 + .60 * smoothstep(0., .75, vUv.y);` });
  const q = new Geo(); for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) q.v([x, y, 0], [0, 0, 1], [x * 0.5 + 0.5, y * 0.5 + 0.5]); q.tri(0, 1, 2); q.tri(0, 2, 3); const base = q.build(), cells = new Map(), out = [];
  for (const t of list) { const size = t.wide ? 2 * cell : cell, k = `${size},${Math.floor(t.x / size)},${Math.floor(t.z / size)}`; let c = cells.get(k); if (!c) cells.set(k, c = []); c.push(t); }
  for (const c of cells.values()) { const g = new THREE.InstancedBufferGeometry(); g.index = base.index; for (const n in base.attributes) g.setAttribute(n, base.attributes[n]); const P = new Float32Array(4 * c.length), R = new Float32Array(4 * c.length), box = new THREE.Box3(); c.forEach((t, i) => { P.set([t.x, t.y, t.z, t.sc], 4 * i); R.set([t.yaw, t.k, 0, t.c], 4 * i); box.expandByPoint(V(t.x, t.y, t.z)); }); g.setAttribute('iPos', new THREE.InstancedBufferAttribute(P, 4)); g.setAttribute('iRot', new THREE.InstancedBufferAttribute(R, 4)); g.instanceCount = c.length; g.boundingSphere = box.getBoundingSphere(new THREE.Sphere()); g.boundingSphere.radius += 26; const m = new THREE.Mesh(g, mat); world.add(m, { shadow: false }); out.push(m); }
  return out;
}

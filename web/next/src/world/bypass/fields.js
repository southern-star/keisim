// The land round the bypass: rice fields that mirror the sky (water, mud and the green of the seedlings in one shader;
// near by the seedlings are real blades), barley ready to cut, the grass of banks and ridges, the shops' paved lots,
// and the mountains around the plain.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { fbm2, noise2, rng } from '../../physics/noise.js';
import { Geo, leafMaterial } from '../plants.js';
import { Scatter } from '../scatter.js';
import { SSR } from '../forest.js';
import { CANAL, FIELD, LEVEL, RIVER } from './plan.js';

const v = (value) => ({ value }), V = (x, y, z) => new THREE.Vector3(x, y, z);
const UNP = 'vec3 unpackN(vec4 t, float k){ vec2 n = (t.xy * 2. - 1.) * k; return vec3(n, sqrt(max(.05, 1. - dot(n, n)))); }';
/** What a smooth surface mirrors: the screen's last picture, near by along the ray and, for all that is far away, by direction. */
const MIRROR = /* glsl */`
vec4 mirror(vec3 P, vec3 R, float j){
  vec4 a = ssr(P, R, j); if (a.a > .98 || uSSR < .5) return a; vec4 q = uPrevVP * vec4(P + R * 1500., 1.); if (q.w < 1.) return a; vec2 uv = q.xy / q.w * .5 + .5; if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) return a;
  vec4 t = textureLod(tPrev, uv, 0.); float k = smoothstep(130., 260., t.a); vec2 e = smoothstep(vec2(0.), vec2(.07), uv) * smoothstep(vec2(1.), vec2(.94), uv); k *= e.x * e.y; return vec4(mix(min(t.rgb, vec3(400.)), a.rgb, a.a), a.a + (1. - a.a) * k);
}`;

export function landMaterials({ U, textures: X, town: Z, org }) {
  const { x0, w, y0, h, n, m } = FIELD, tCrop = new THREE.DataTexture(new Uint8Array(n * m * 4), n, m, THREE.RGBAFormat, THREE.UnsignedByteType); tCrop.minFilter = tCrop.magFilter = THREE.NearestFilter; tCrop.needsUpdate = true;
  const G = { ...U, tCrop: v(tCrop), uOrg: v(new THREE.Vector2(...org)), tA: v(X.asphalt.a), tN: v(X.asphalt.n) };
  const TT = 'uniform mediump sampler2DArray tTA, tTN;';
  const land = makeMaterial({ name: 'paddy', paved: true, shadow: false, uniforms: G, sunTaps: 5, fragPars: TT + 'uniform sampler2D tCrop; uniform vec2 uOrg; uniform vec3 uWind;' + UNP + SSR + MIRROR, frag: /* glsl */`
      vec2 p = vec2(vW.x, -vW.z) + uOrg; bool strip = vUv.x > .5; if (!strip && abs(p.x - (${CANAL.x.toFixed(1)})) < ${(CANAL.half + 0.1).toFixed(2)} && abs(p.y) < 560. || !strip && abs(p.x - ${RIVER.x.toFixed(1)}) < ${(RIVER.half - 0.4).toFixed(2)} && abs(p.y) < ${RIVER.reach.toFixed(1)}) discard;
      vec3 V = normalize(uCam - vW); float dist = distance(uCam, vW), ay = abs(p.y) - ${y0.toFixed(1)}; vec2 c = vec2((p.x - (${x0.toFixed(1)})) / ${w.toFixed(1)}, ay / ${h.toFixed(1)}), id = floor(c), f = (c - id) * vec2(${w.toFixed(1)}, ${h.toFixed(1)}); float e = min(min(f.x, ${w.toFixed(1)} - f.x), min(f.y, ${h.toFixed(1)} - f.y));
      int kind = 1; float seed = hash12(id + step(0., p.y) * 77.); { ivec2 t = ivec2(int(id.x) + ${n / 2}, p.y > 0. ? ${m / 2} + int(id.y) : ${m / 2 - 1} - int(id.y)); if (t.x >= 0 && t.y >= 0 && t.x < ${n} && t.y < ${m}) { vec4 q = texelFetch(tCrop, t, 0); kind = int(q.r * 255. + .5); seed = q.g; } } if (ay < 0.) kind = 4; if (strip) kind = 0;
      // the water: a few centimetres over brown mud, wrinkled where the wind touches it
      float patch_ = smoothstep(.42, .72, fbm(p * .018 + uTime * .012)), far = 1. / (1. + dist * .02); vec2 r1 = p * 2.1 + uTime * vec2(.35, .22), r2 = p * 5.3 - uTime * vec2(.28, .5); vec2 rip = vec2(vnoise(r1) - vnoise(r1 + vec2(.35, 0.)), vnoise(r1) - vnoise(r1 + vec2(0., .35))) * .8 + vec2(vnoise(r2) - vnoise(r2 + vec2(.4, 0.)), vnoise(r2) - vnoise(r2 + vec2(0., .4))) * .6; rip *= (strip ? .10 : .012 + .10 * patch_ * (.4 + uWind.z)) * far;
      if (uRain > .01) { vec2 q = p * 5., i2 = floor(q); for (int i = 0; i < 2; i++) { vec3 hh = hash32(i2 + float(i) * 31.); vec2 g = fract(q) - .2 - .6 * hh.xy; float age = fract(uTime * (1.1 + hh.z) + hh.x * 9.), rr = length(g); rip += normalize(g + 1e-4) * sin((rr - age * .45) * 55.) * exp(-abs(rr - age * .45) * 22.) * (1. - age) * .22 * uRain * smoothstep(60., 12., dist); } }
      float m1 = fbm(p * .35 + seed * 9.), m2 = fbm(p * 3.1), clod = smoothstep(.60, .74, m1 + .22 * m2) * (strip ? 0. : kind == 0 ? 1. : .35); vec3 mud = mix(vec3(.125, .098, .066), vec3(.19, .155, .108), m2) * (.7 + .5 * m1);
      s.N = normalize(vec3(rip.x, 1., -rip.y)); s.albedo = strip ? vec3(.035, .045, .030) : mud * .55; s.rough = mix(.015, .05 + .05 * patch_, 1. - far); s.f0 = .021; float shiny = 1.; { float F = pow(1. - sat(V.y), 5.); s.albedo *= (1. - F) * mix(1., .55, F); }
      { float k = clod * smoothstep(.0, .5, m2 - .25) * .8; s.albedo = mix(s.albedo, mud, k); s.rough = mix(s.rough, .55, k); shiny *= 1. - k; } s.envK = 1. - shiny;
      vec3 leaf = mix(vec3(.105, .185, .030), vec3(.075, .150, .028), seed) * (.8 + .4 * m1); float grow = kind == 1 ? .085 : kind == 2 ? .34 : 0., near_ = smoothstep(${'34., 58.'}, dist), rows = .75 + .5 * smoothstep(.15, .5, abs(fract(p.x / .3) - .5)) * smoothstep(60., 25., dist);
      float cover = 1. - exp(-grow * mix(.30, 1.05, near_) * rows / max(V.y, .025)); if (kind > 3) cover = 1.; float rim = smoothstep(.95, .45, e) * step(${(4 * h - 2).toFixed(1)}, ay) + (kind < 4 ? smoothstep(.62, .30, e) : 0.); cover = max(cover, sat(rim)); if (strip) cover = 0.;
      if (kind > 3 || rim > .4) { vec4 wa = texture(tTA, vec3(p * .8, 9.)); leaf = wa.rgb * wa.rgb * vec3(.95, 1.15, .75) * (.7 + .6 * m1); if (kind == 5) { float l = abs(fract(p.x / .9) - .5); leaf = mix(leaf, vec3(.15, .115, .075) * (.7 + .5 * m2), smoothstep(.22, .30, l)); } }`, fragEnd: /* glsl */`
      if (shiny > .02 && cover < .985) { vec3 R = reflect(-V, s.N); R.y = max(R.y, .006); R = normalize(R); vec4 rr = mirror(vW + vec3(0., .02, 0.), R, dither); col += mix(envRadiance(R, s.rough), rr.rgb, rr.a) * envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * shiny; }
      if (cover > .01) { Surf q = newSurf(N); q.N = normalize(vec3(0., 1., 0.) + V * .55 + vec3(m2 - .5, 0., m1 - .5) * .5); q.albedo = leaf; q.trans = leaf * .7; q.rough = .62; q.f0 = .03; q.envK = .25; q.ao = .85; col = mix(col, shade(q, vW, px, prevUV), cover); }` });

  const grass = makeMaterial({ name: 'verge', uniforms: G, sunTaps: 6, fragPars: TT + UNP, frag: /* glsl */`
      float dist = distance(uCam, vW); vec2 g = vW.xz + vW.y * .6; vec4 a = texture(tTA, vec3(g * .95, 9.)), n = texture(tTN, vec3(g * .95, 9.)), b = texture(tTA, vec3(mat2(.8, .6, -.6, .8) * g * .41, 9.)); float f1 = fbm(vW.xz * .23), f2 = fbm(vW.xz * 1.7 + 3.); vec3 c = mix(a.rgb * a.rgb, b.rgb * b.rgb, .45) * mix(vec3(.90, 1.22, .70), vec3(1.35, 1.25, .80), smoothstep(.40, .68, f1)) * (.75 + .5 * f2);
      vec3 soil = mix(vec3(.105, .082, .055), vec3(.17, .14, .10), f2); float dike = step(9., vUv.x), wl = dike > .5 && vUv.x > 15. ? ${RIVER.water.toFixed(2)} : ${LEVEL.water.toFixed(2)}, bare = smoothstep(.60, .74, fbm(vW.xz * .6 + 8.) + .1 * f2) * .8, foot = smoothstep(wl + .10, wl + .01, vW.y + .05 * (f2 - .5)); bare = max(bare, dike * smoothstep(.34, .16, abs(abs(vUv.x - 13.45) - .72) + .16 * (f2 - .5)) * .92);      // a dike's crest carries a farm track
      c = mix(c, soil * (.6 + .6 * a.a), bare); c = mix(c, vec3(.060, .046, .030), foot);
      s.albedo = c * mix(1., .72, uWet); s.rough = mix(.88, .35, max(foot, uWet * .35)); s.ao = n.w; s.trans = c * .45 * (1. - foot) * (1. - bare); s.envK = .35; vec3 tn = unpackN(n, .9 / (1. + dist * .04)); vec3 T = normalize(vec3(1., 0., 0.) - N * N.x), B = cross(N, T); s.N = normalize(T * tn.x + B * tn.y + N * tn.z);` });

  const barley = makeMaterial({ name: 'barley', uniforms: G, sunTaps: 5, side: THREE.DoubleSide, fragPars: 'uniform vec3 uWind;', frag: /* glsl */`
      float dist = distance(uCam, vW), top = step(.5, N.y); vec2 p = vW.xz; float f1 = fbm(p * .11), f2 = fbm(p * 1.9), f3 = vnoise(p * vec2(23., 17.)), lod = 1. / (1. + dist * .025); float g = sin(uTime * 1.1 + dot(p, uWind.xy) * .30 + 3. * f1) * sin(uTime * .37 + p.x * .05 + p.y * .03); vec3 ripe = mix(vec3(.46, .315, .100), vec3(.54, .40, .165), f2) * (.80 + .4 * f1);
      float drill = .5 + .5 * sin(vW.x * 20.9); ripe *= mix(1., .72 + .5 * f3, lod) * mix(1., .80 + .28 * drill, lod); if (top < .5) { float st = vnoise(vec2((vW.x + vW.z) * 60., vW.y * 5.)); ripe *= (.34 + .75 * vUv.y) * (.55 + .9 * st); }
      s.albedo = ripe * (1. + .13 * g * top); s.trans = ripe * .5; s.rough = .66; s.f0 = .04; s.envK = .35; s.ao = mix(.75 + .25 * f3, 1., 1. - lod); s.N = normalize(N + vec3((f3 - .5) * 1.1 * lod + g * .10, 0., (vnoise(p * 19. + 7.) - .5) * 1.1 * lod));` });

  const yard = makeMaterial({ name: 'yard', paved: true, shadow: false, uniforms: G, fragPars: 'uniform sampler2D tA, tN;' + UNP + SSR + MIRROR, frag: /* glsl */`
      vec2 g = vW.xz; float dist = distance(uCam, vW); vec4 a = texture(tA, g * 1.45), t = texture(tN, g * 1.45), a2 = texture(tA, mat2(.8, .6, -.6, .8) * g * 1.09), t2 = texture(tN, mat2(.8, .6, -.6, .8) * g * 1.09); float m1 = smoothstep(.35, .65, vnoise(g * .8)), big = fbm(g * .13 + 5.), mid = fbm(g * 1.3 + 9.); vec3 alb = mix(a.rgb * a.rgb, a2.rgb * a2.rgb, m1) * 2.05 * vec3(.91, .96, 1.05) * (.76 + .45 * big); vec3 tn = unpackN(mix(t, t2, m1), 1.); float rough = mix(t.z, t2.z, m1), oil = smoothstep(.70, .82, vnoise(g * .42 + 13.)) * smoothstep(.45, .7, mid); alb *= 1. - .35 * oil; rough -= .12 * oil;
      float damp = sat(uWet * 1.4 - .3), pud = smoothstep(.62, .95, uWet * 1.2 - .5 + .9 * (fbm(g * .2 + 31.) - .3)); alb *= mix(1., .48, damp); rough = mix(rough, mix(.42, .22, uWet), damp * .85); rough = mix(rough, .035, pud); tn = normalize(mix(tn, vec3(0., 0., 1.), max(pud * .97, damp * .45)));
      float fl = 1. / (1. + dist * .03); s.N = normalize(vec3(tn.x * fl, tn.z, tn.y * fl)); s.albedo = alb; s.rough = clamp(rough + (1. - fl) * .06, .03, 1.); s.f0 = mix(.030, .022, pud); s.envK = mix(.7, 1., max(damp, pud)); float gloss = 1. - smoothstep(.12, .5, s.rough);`, fragEnd: `
      if (gloss > .02) { vec3 V = normalize(uCam - vW), R = reflect(-V, normalize(mix(s.N, N, .5))); R += (hash32(px + uFrame) - .5) * s.rough * .5; R = normalize(R); vec4 rr = mirror(vW + N * .02, R, dither); col += (rr.rgb - envRadiance(R, s.rough)) * envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * rr.a * gloss; col = max(col, 0.); }` });
  const paint = (name, c) => makeMaterial({ name, paved: true, shadow: false, polygonOffset: -2, frag: `float w = fbm(vW.xz * 2.3), q = fbm(vW.xz * 21.); s.albedo = vec3(${c}) * (.74 + .34 * w) * mix(1., .62, smoothstep(.52, .72, q + .25 * w)) * mix(1., .75, uWet); s.rough = mix(.55, .22, uWet);` });
  const grove = makeMaterial({ name: 'grove', uniforms: {}, sunTaps: 5, frag: /* glsl */`
      vec3 q = vW * .9; float a = fbm(q.xy * .8 + q.z), b = vnoise(q.xz * 2.3 + q.y * 1.7), c = vnoise(q.zy * 3.1 + 5.); vec3 k = mix(mix(vec3(.036, .070, .018), vec3(.060, .098, .024), vUv.x), vec3(.028, .050, .024), step(.72, fract(vUv.x * 7.7))); s.albedo = k * (.55 + .9 * a) * (.55 + .6 * vUv.y); s.trans = s.albedo * .5; s.rough = .8; s.envK = .25; s.ao = .55 + .45 * vUv.y; s.N = normalize(N + (vec3(b, a, c) - .5) * 1.5);` });
  return { land, grass, barley, yard, white: paint('white', '.70, .69, .655'), yellow: paint('yellow', '.62, .36, .035'), steel: paint('steel', '.105, .102, .10'), gap: paint('gap', '.012, .012, .012'), grove, tCrop };
}

/** The ground of the whole plain, one flat sheet at the level of the water. */
export function plain(world, mat, R = 3150) { const g = new THREE.PlaneGeometry(2 * R, 2 * R).rotateX(-Math.PI / 2).translate(0, LEVEL.water, 0); g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(8), 2)); const m = new THREE.Mesh(g, mat); m.frustumCulled = false; return world.add(m, { shadow: false }); }

/** Three rows of mountains, each lighter than the one before it. */
export function mountains(world) {
  const rows = [{ R: 1250, D: 330, H: 95, k: 0.20, s: 3 }, { R: 1950, D: 420, H: 250, k: 0.46, s: 11 }, { R: 2850, D: 380, H: 560, k: 0.68, s: 23 }], out = []; for (const { R, D, H, k, s } of rows) {
    const N = 900, M = 12, P = new Float32Array((N + 1) * (M + 1) * 3), U = new Float32Array((N + 1) * (M + 1) * 2), I = [], put = (i, j) => { const a = i / N * 2 * Math.PI, t = j / M, cs = Math.cos(a), sn = Math.sin(a), east = Math.max(0, Math.cos(a - 0.35)), r = R - D * (1 - t), px = cs * 5 + 40 + s, py = sn * 5 + 40 + s, ridge = 1 - Math.abs(2 * fbm2(px * 1.3, py * 1.3, 5) - 1), body = noise2(px * 0.55, py * 0.55), h = H * (0.25 + 0.95 * body) * (0.45 + 0.75 * ridge) * (1 - 0.80 * east ** 3), x = cs * r, z = sn * r, spur = fbm2(x * 0.0065 + s, z * 0.0065, 5); return [x, -1.5 + h * Math.pow(t, 0.95) * (0.42 + 1.05 * (spur * (1 - t) + 0.55 * t)), z]; };
    for (let j = 0; j <= M; j++) for (let i = 0; i <= N; i++) { const o = j * (N + 1) + i; P.set(put(i % N, j), 3 * o); U.set([k, j / M], 2 * o); if (i < N && j < M) { const a = o, b = o + 1, c = o + N + 1, d = c + 1; I.push(a, b, c, b, d, c); } }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.BufferAttribute(U, 2)); g.setIndex(I); g.computeVertexNormals();
    const m = new THREE.Mesh(g, out[0] ? out[0].material : makeMaterial({ name: 'mountain', shadow: false, side: THREE.DoubleSide, sunTaps: 3, frag: /* glsl */`
      if (N.y < 0.) N = -N; float a = fbm(vW.xz * .012 + vW.y * .01), b = fbm(vW.xz * .055 + vW.y * .05), c = vnoise(vW.xz * .21 + vW.y * .2); vec3 k = mix(vec3(.030, .055, .018), vec3(.055, .080, .024), smoothstep(.4, .65, a)); k = mix(k, vec3(.018, .036, .017), smoothstep(.50, .62, b)); s.albedo = k * (.6 + .8 * c); s.rough = .9; s.envK = .15; s.ao = .8; s.N = normalize(N + vec3(b - .5, 0., c - .5) * .9); s.Ng = N;`, fragEnd: 'vec3 D = normalize(vW - uCam); vec3 air = mix(skyRadiance(normalize(vec3(D.x, .05, D.z))), skyRadiance(normalize(vec3(D.x, .45, D.z))) * 1.35, .62); col = mix(col, air * vec3(.90, .94, 1.04), vUv.x * mix(1., .88, sat(vW.y / 500.)));' })); m.frustumCulled = false; world.add(m, { shadow: false }); out.push(m); }
  return out;
}

/** 1.5 m square of a planted field: hills of a few blades in rows 30 cm apart. */
function planted(seed, hills, n) {
  const G = new Geo(1), r = rng(seed * 71 + 3), step = 1.5 / hills; for (let a = 0; a < 5; a++) for (let b = 0; b < hills; b++) { const x = -0.6 + a * 0.3 + (r() - 0.5) * 0.03, z = -0.75 + (b + 0.5) * step + (r() - 0.5) * 0.04, t0 = r() * 3.14, ph = r(); for (let k = 0; k < n; k++) { const t = t0 + k / n * Math.PI + r() * 0.5, h = 0.20 + 0.08 * r(), w = 0.034 + 0.014 * r(), s = V(Math.cos(t), 0, Math.sin(t)), f = V(-Math.sin(t), 0, Math.cos(t)), ids = []; for (let j = 0; j <= 1; j++) for (const e of [-1, 1]) { const p = s.clone().multiplyScalar(e * w * (0.75 + 0.35 * j)).addScaledVector(f, j * 0.05); ids.push(G.v([x + p.x, j * h, z + p.z], [f.x * 0.3, 0.95, f.z * 0.3], [0.5 + e * 0.5, j], [ph, 0.7 + 0.3 * j, 0.012 * j, 0])); } G.tri(ids[0], ids[1], ids[2]); G.tri(ids[1], ids[3], ids[2]); } } return G.build();
}
/** A patch of rough grass, about 0.8 m across. */
function sward(seed, n, w0) { const G = new Geo(1), r = rng(seed * 31 + 7); for (let k = 0; k < n; k++) { const x = (r() - 0.5) * 0.95, z = (r() - 0.5) * 0.95, t = r() * 6.28, h = 0.10 + 0.20 * r() * r() + 0.05 * r(), w = w0 * (0.7 + 0.6 * r()), s = V(Math.cos(t), 0, Math.sin(t)), f = V(-Math.sin(t), 0, Math.cos(t)), ids = [], ph = r(), lean = (r() - 0.3) * 0.12; for (let j = 0; j <= 1; j++) for (const e of [-1, 1]) { const p = s.clone().multiplyScalar(e * w * (0.85 + 0.3 * j)).addScaledVector(f, j * lean); ids.push(G.v([x + p.x, j * h - 0.015, z + p.z], [f.x * 0.25, 0.97, f.z * 0.25], [0.5 + e * 0.5, j], [ph, 0.55 + 0.45 * j, 0.012 * j, 0])); } G.tri(ids[0], ids[1], ids[2]); G.tri(ids[1], ids[3], ids[2]); } return G.build(); }
/** The seedlings and the ears along the edge of the barley. */
export function crops(world, grass) {
  const young = { tint: [1.9, 3.0, 0.75], tint2: [2.4, 3.2, 0.9], trans: '1.5', env: '.5' }, ripe = { tint: [6.4, 4.0, 2.1], tint2: [7.4, 5.0, 2.9], trans: '.9', env: '.4' };
  const spike = (seed, n) => { const G = new Geo(1), r = rng(seed); for (let k = 0; k < n; k++) { const a = k / n * Math.PI + r(), s = V(Math.cos(a), 0, Math.sin(a)), f = V(-Math.sin(a), 0, Math.cos(a)), ids = []; for (let j = 0; j <= 2; j++) for (const e of [-1, 1]) { const u = j / 2, p = s.clone().multiplyScalar(e * 0.26 * (0.8 + 0.4 * u)).addScaledVector(f, u * u * 0.12); ids.push(G.v([p.x, u, p.z], [f.x * 0.4, 0.9, f.z * 0.4], [0.5 + e * 0.5, u], [r(), 0.35 + 0.65 * u, 0.02 * u * u, 0])); } for (let j = 0; j < 2; j++) { const q = 2 * j; G.tri(ids[q], ids[q + 1], ids[q + 2]); G.tri(ids[q + 1], ids[q + 3], ids[q + 2]); } } return G.build(); };
  const wild = { tint: [1.7, 2.1, 0.95], tint2: [2.6, 2.5, 1.35], trans: '1.2', env: '.4' };
  return { sward: new Scatter(world, [{ to: 17, max: 1600, geometry: sward(1, 46, 0.055), material: leafMaterial('sward', grass, wild), cast: false }, { to: 52, max: 7000, geometry: sward(2, 15, 0.085), material: leafMaterial('sward1', grass, wild), cast: false }]), rice: new Scatter(world, [{ to: 20, max: 900, geometry: planted(1, 9, 4), material: leafMaterial('rice', grass, young), cast: false }, { to: 62, max: 5200, geometry: planted(2, 6, 3), material: leafMaterial('rice1', grass, young), cast: false }]), ears: new Scatter(world, [{ to: 50, max: 12000, geometry: spike(5, 3), material: leafMaterial('ears', grass, ripe), cast: false }]) };
}

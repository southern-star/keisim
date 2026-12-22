// The cedar forest around a KeiSim road: land, asphalt with its paint and repairs, guardrails and markers, trees near and
// far, undergrowth. Everything stands on src/physics/road.js, the surface the tyres roll on.
import * as THREE from 'three';
import { F, makeMaterial } from '../engine/core.js';
import { SPRAYS } from '../engine/bake.js';
import { clamp, fbm2, noise2, rng, smooth } from '../physics/noise.js';
import { Geo, NMAP, TREE_H, barkMaterial, boulder, crown, fern, leafMaterial, sapling, trunk, tuft } from './plants.js';
import { Scatter, scatterMaterial } from './scatter.js';

const tex = (value) => ({ value });

/** In-material screen-space reflections against the last frame (post.js fogged: colour, linear depth in alpha). */
export const SSR = /* glsl */`
uniform sampler2D tPrev; uniform float uSSR;
vec4 ssr(vec3 P, vec3 R, float j){
  if (uSSR < .5) return vec4(0.);
  float t = .12 + .1 * j, st = .16; vec2 uv = vec2(0.); float hit = 0.;
  for (int i = 0; i < 26; i++) {
    vec4 q = uPrevVP * vec4(P + R * t, 1.); if (q.w < .1) break; uv = q.xy / q.w * .5 + .5; if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) break;
    float z = textureLod(tPrev, uv, 0.).a; if (q.w > z && q.w - z < st * 2.2 + .12 * q.w * .2) { hit = 1.; break; } t += st; st *= 1.23;
  }
  if (hit > .5) { float a = t - st / 1.23, b = t; for (int i = 0; i < 5; i++) { float m = .5 * (a + b); vec4 q = uPrevVP * vec4(P + R * m, 1.); uv = q.xy / q.w * .5 + .5; if (q.w > textureLod(tPrev, uv, 0.).a) b = m; else a = m; } vec2 e = smoothstep(vec2(0.), vec2(.09), uv) * smoothstep(vec2(1.), vec2(.91), uv); hit *= e.x * e.y; }
  return vec4(min(textureLod(tPrev, uv, 0.).rgb, vec3(200.)), hit);
}`;

export function groundTextures(baker) { const t = {}; for (const k of ['asphalt', 'litter', 'moss', 'bark', 'rock']) t[k] = baker.tile(k); return t; }

export async function buildForest({ world, road, terrain, baker, textures: X, progress = () => {}, density = 1 }) {
  const T = road.T, [ox, oy] = T.origin, rnd = rng(T.data.seed);
  const P3 = (p) => [p.x - ox, p.z, oy - p.y];
  const pause = () => new Promise((r) => setTimeout(r, 0));
  const U = { tA: tex(X.asphalt.a), tN: tex(X.asphalt.n), tLA: tex(X.litter.a), tLN: tex(X.litter.n), tMA: tex(X.moss.a), tMN: tex(X.moss.n), tRA: tex(X.rock.a), tRN: tex(X.rock.n), tPrev: tex(null), uSSR: tex(1) };

  // ------------------------------------------------------------------ the road
  progress(0.05, '路面');
  const n = Math.floor(road.len) + 1, cols = [-road.hw, -3.35, -2.4, -1.7, -0.9, -0.3, 0, 0.3, 0.9, 1.7, 2.4, 3.35, road.hw];
  { const G = new Geo(), rows = Math.ceil((road.len + 120) / 1) + 1;
    for (let j = 0; j < rows; j++) { const s = -60 + j, p = road.at(s); for (const d of cols) { const x = p.x - Math.sin(p.th) * d, y = p.y + Math.cos(p.th) * d, z = road.design(x, y, s, d), e = 0.4; const zx = road.design(x + Math.cos(p.th) * e, y + Math.sin(p.th) * e, s + e, d), zd = road.design(x - Math.sin(p.th) * e, y + Math.cos(p.th) * e, s, d + e); const a = (zx - z) / e, b = (zd - z) / e, nx = -(a * Math.cos(p.th) - b * Math.sin(p.th)), ny = -(a * Math.sin(p.th) + b * Math.cos(p.th)), l = Math.hypot(nx, ny, 1); G.v([x - ox, z, oy - y], [nx / l, 1 / l, -ny / l], [d, s]); } }
    const w = cols.length; for (let j = 0; j < rows - 1; j++) for (let i = 0; i < w - 1; i++) { const a = j * w + i, b = a + w; G.tri(a, b, a + 1); G.tri(a + 1, b, b + 1); }
    // repairs along the road, one at most at any s: [s0, s1, d0, d1]
    const N = Math.ceil(road.len / 0.5), pd = new Float32Array(N * 4).fill(-99); for (const [s0, s1, d0, d1] of road.patches) for (let i = Math.max(0, Math.floor(s0 / 0.5) - 1); i <= Math.min(N - 1, Math.ceil(s1 / 0.5)); i++) pd.set([s0, s1, d0, d1], 4 * i);
    const tP = new THREE.DataTexture(pd, N, 1, THREE.RGBAFormat, THREE.FloatType); tP.needsUpdate = true;
    const mat = makeMaterial({ name: 'road', shadow: false, uniforms: { ...U, tPatch: tex(tP), uLaneW: tex(road.laneW), uHw: tex(road.hw), uLen: tex(road.len) }, fragPars: 'uniform sampler2D tA, tN, tLA, tLN, tPatch; uniform float uLaneW, uHw, uLen;' + NMAP + SSR, frag: /* glsl */`
      float d = vUv.x, S = vUv.y, ad = abs(d); vec2 g = vUv; float dist = distance(uCam, vW);
      vec4 a = texture(tA, g * 1.55), t = texture(tN, g * 1.55), a2 = texture(tA, mat2(.8, .6, -.6, .8) * g * 1.13 + .37), t2 = texture(tN, mat2(.8, .6, -.6, .8) * g * 1.13 + .37);
      float m1 = smoothstep(.35, .65, vnoise(g * vec2(.9, .5))); vec3 alb = mix(a.rgb * a.rgb, a2.rgb * a2.rgb, m1); vec3 tn = unpackN(mix(t, t2, m1), 1.); float h = mix(a.a, a2.a, m1), rough = mix(t.z, t2.z, m1), cav = mix(t.w, t2.w, m1);
      float big = fbm(g * vec2(.55, .13)), mid = fbm(g * vec2(2.2, .7) + 9.);
      alb *= .74 + .5 * big; alb = mix(alb, alb * vec3(1.05, 1., .93), mid);
      float lane = ad - uLaneW * .5, track = exp(-pow((lane - .75) / .30, 2.)) + exp(-pow((lane + .75) / .30, 2.));      // the wheel tracks: polished, a little darker
      alb *= 1. - .15 * track * (.6 + .6 * mid); rough -= .07 * track; alb *= 1. - .10 * exp(-pow(lane / .32, 2.)) * mid;      // oil in the middle of the lane
      vec4 pt = texelFetch(tPatch, ivec2(clamp(int(S * 2.), 0, textureSize(tPatch, 0).x - 1), 0), 0); float inP = 0., seam = 0.;
      if (pt.x > -50.) { vec2 q0 = vec2(S - pt.x, pt.y - S), q1 = vec2(d - pt.z, pt.w - d); float e = min(min(q0.x, q0.y), min(q1.x, q1.y)) + (vnoise(g * 9.) - .5) * .03; inP = smoothstep(-.005, .01, e); seam = smoothstep(.028, .012, abs(e)); alb = mix(alb, alb * .84 + .002, inP); alb = mix(alb, vec3(.016), seam * .5); rough = mix(rough, .55, seam); }
      { vec2 q = g * vec2(.55, .42); vec2 wv = vec2(fbm(q * 1.7) - .5, fbm(q * 1.7 + 7.) - .5) * 1.5; float c1 = abs(vnoise(q + wv) - .5), wd = fwidth(c1) + .0035, on = smoothstep(.50, .80, vnoise(g * .11 + 3.)); float cr = smoothstep(wd * 1.6, wd * .4, c1) * on * (1. - inP) * clamp(.0045 / wd, .12, 1.); alb *= 1. - .46 * cr; cav *= 1. - .6 * cr; }      // cracks
      if (dist < 3.) { float nk = smoothstep(3., .5, dist); vec2 q = g * 125., ip = floor(q), fp = fract(q), mr = vec2(0.); float md = 9., d2 = 9., id = 0.;      // close by: the stones themselves
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 e = vec2(i, j); vec3 hh = hash32(ip + e); vec2 r = e + .15 + .7 * hh.xy - fp; float dd = dot(r, r) * (.7 + .7 * hh.z); if (dd < md) { d2 = md; md = dd; mr = r; id = hh.z; } else d2 = min(d2, dd); }
        float gap = smoothstep(.02, .22, sqrt(d2) - sqrt(md)); tn = normalize(tn + vec3(-mr * 1.1 * gap * nk, 0.) + vec3((vnoise(g * 900.) - .5), (vnoise(g * 900. + 50.) - .5), 0.) * .35 * nk); alb *= mix(1., (.68 + .62 * id * id) * mix(.62, 1.05, gap), nk); cav *= mix(1., .45 + .55 * gap, nk); rough = mix(rough, .62 + .25 * id, nk * .6); }
      // paint: the yellow line on the centre and the white edge lines, worn by the stones that stand out
      float aa = fwidth(d) * .75 + .0015, wear = smoothstep(.25, .8, h * .55 + .55 * mid + .25 * big), ye = 1. - smoothstep(.075 - aa, .075 + aa, ad), wh = 1. - smoothstep(.075 - aa, .075 + aa, abs(ad - uLaneW - .125)); float in01 = step(0., S) * step(S, uLen); ye *= in01; wh *= in01;
      float keep = mix(1., .70, wear); vec3 paint = ye * vec3(.70, .36, .035) + wh * vec3(.66, .655, .62); float pm = max(ye, wh) * keep * (1. - inP * .55); alb = mix(alb, paint * (.78 + .3 * mid), pm); rough = mix(rough, .52, pm); tn = mix(tn, vec3(0., 0., 1.), pm * .55); cav = mix(cav, 1., pm * .6);
      // needles and leaves blown to the edges, a few on the lane
      vec4 la = texture(tLA, g * .62), ln = texture(tLN, g * .62); float lm = smoothstep(uLaneW - .25, uHw + .25, ad + (fbm(g * vec2(1.7, .6)) - .5) * 1.5) + .16 * exp(-pow(d / .38, 2.)) * smoothstep(.4, .7, mid) + .05 * smoothstep(.55, .8, fbm(g * .8 + 4.)); lm *= 1. - .55 * track; float lk = smoothstep(1. - lm, 1.12 - lm, la.a * .75 + .25 * vnoise(g * 40.)) * smoothstep(0., .2, lm);
      alb = mix(alb, la.rgb * la.rgb * 1.25, lk); tn = normalize(mix(tn, unpackN(ln, 1.), lk)); rough = mix(rough, .8, lk);
      // water: a damp skin first, then puddles in the tracks and at the edge
      float low = .5 * track + .5 * smoothstep(uLaneW - .3, uHw, ad) + 1.1 * (fbm(g * vec2(.8, .22) + 20.) - .45); float damp = sat(uWet * 1.5 - .35 * (1. - low)), pud = smoothstep(.62, .95, uWet * 1.25 - .55 + low * .55 - h * .12) * (1. - lk * .6);
      alb *= mix(1., .46, damp * (1. - pm * .6)); rough = mix(rough, mix(.42, .22, uWet), damp * .85); rough = mix(rough, .035, pud); tn = normalize(mix(tn, vec3(0., 0., 1.), max(pud * .97, damp * .45)));
      if (uRain > .01 && pud > .05) { vec2 q = g * 7., id = floor(q); for (int i = 0; i < 2; i++) { vec3 hh = hash32(id + float(i) * 31.); vec2 f = fract(q) - .2 - .6 * hh.xy; float age = fract(uTime * (1.1 + hh.z) + hh.x * 9.), r = length(f), w = sin((r - age * .42) * 60.) * exp(-abs(r - age * .42) * 26.) * (1. - age); tn.xy += normalize(f + 1e-4) * w * .22 * uRain * pud; } tn = normalize(tn); }
      vec3 TX = normalize(vec3(dFdx(vW) * dFdy(vUv.y) - dFdy(vW) * dFdx(vUv.y))); TX = normalize(TX - N * dot(TX, N)); { float sg = dFdx(vUv.x) * dFdy(vUv.y) - dFdy(vUv.x) * dFdx(vUv.y); TX *= sign(sg); } vec3 TS = cross(TX, N) * -1.; if (dot(TS, dFdy(vW)) * dFdy(vUv.y) + dot(TS, dFdx(vW)) * dFdx(vUv.y) < 0.) TS = -TS;
      float fl = 1. / (1. + dist * .03); s.N = normalize(TX * tn.x * fl + TS * tn.y * fl + N * tn.z);
      s.albedo = alb; s.rough = clamp(rough + (1. - fl) * .06, .03, 1.); s.ao = mix(cav, 1., .25); s.f0 = mix(.030, .022, pud); s.envK = mix(.7, 1., max(damp, pud));
      float gloss = 1. - smoothstep(.12, .5, s.rough);`, fragEnd: /* glsl */`
      if (gloss > .02) { vec3 V = normalize(uCam - vW), R = reflect(-V, normalize(mix(s.N, N, .5))); R += (hash32(px + uFrame) - .5) * s.rough * .5; vec4 r = ssr(vW + N * .02, normalize(R), dither); vec3 Fr = envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * s.ao; col += (r.rgb - envRadiance(R, s.rough)) * Fr * r.a * gloss; col = max(col, 0.); }` });
    const m = new THREE.Mesh(G.build(), mat); m.frustumCulled = false; world.add(m, { shadow: false }); m.userData.road = true; }

  // ------------------------------------------------------------------ the land
  progress(0.12, '地形'); await pause();
  const out = [-0.12, 0.05, 0.22, 0.42, 0.65, 0.9, 1.2, 1.5, 1.9, 2.4, 3, 3.7, 4.5, 5.5, 6.6, 8, 9.5, 11, 13, 15, 17.5, 20, 23, 26, 30, 34, 39, 45, 52, 60, 70, 82, 96, 112, 132, 156, 185, 220, 262, 312, 372, 445, 530, 640, 780, 950, 1200, 1500, 1900];
  const rows = []; for (let s = -900; s < road.len + 900;) { rows.push(s); s += s < -60 || s > road.len + 60 ? 9 : 1.6; }
  const landMat = makeMaterial({ name: 'land', shadowSide: THREE.DoubleSide, uniforms: U, vertPars: 'in float aOut; out float vOut;', vertWorld: 'vOut = aOut;', fragPars: 'in float vOut; uniform sampler2D tA, tN, tLA, tLN, tMA, tMN, tRA, tRN;' + NMAP, frag: /* glsl */`
    float dist = distance(uCam, vW); vec2 g = vW.xz; float lodf = smoothstep(30., 140., dist);
    mat2 R1 = mat2(.8, .6, -.6, .8); vec4 l1 = texture(tLA, g * .58), n1 = texture(tLN, g * .58), l2 = texture(tLA, R1 * g * .37 + .3), n2 = texture(tLN, R1 * g * .37 + .3); float k = smoothstep(.4, .6, vnoise(g * .8)); vec4 la = mix(l1, l2, k), ln = mix(n1, n2, k);
    vec4 ma = texture(tMA, g * .72), mn = texture(tMN, g * .72); float ny = N.y, f1 = fbm(g * .23), f2 = fbm(g * 1.3 + 5.);
    vec3 alb = la.rgb * la.rgb * 1.15; vec3 tn = unpackN(ln, 1.15); float rough = ln.z, ao = ln.w;
    float moss = smoothstep(.40, .62, f1 * .75 + f2 * .42 + .10 * smoothstep(.75, .97, ny) + .10 * exp(-pow((vOut - 1.3) / 1.2, 2.))) * smoothstep(.45, .7, ny); float mk = smoothstep(.25, .6, moss + (ma.a - la.a) * .45);
    alb = mix(alb, ma.rgb * ma.rgb, mk); tn = normalize(mix(tn, unpackN(mn, 1.1), mk)); ao = mix(ao, mn.w, mk); rough = mix(rough, .93, mk);
    // bare earth and rock on the steep cut
    float steep = smoothstep(.80, .62, ny + (f2 - .5) * .22); if (steep > .01 && dist < 400.) { vec3 b = abs(N); b = pow(b, vec3(4.)); b /= b.x + b.y + b.z; vec4 rx = texture(tRA, vW.zy * .33), rz = texture(tRA, vW.xy * .33), nx = texture(tRN, vW.zy * .33), nz = texture(tRN, vW.xy * .33); float bx = b.x / (b.x + b.z + 1e-4); vec4 ra = mix(rz, rx, bx), rn = mix(nz, nx, bx); vec3 earth = vec3(.10, .068, .042) * (.6 + .8 * ra.a); vec3 rc = mix(ra.rgb * ra.rgb * .8, earth, smoothstep(.35, .6, f1)); alb = mix(alb, rc, steep); tn = normalize(mix(tn, unpackN(rn, 1.), steep)); ao = mix(ao, rn.w, steep); }
    float grit = smoothstep(.75, .1, vOut) * step(vOut, 30.); vec4 aa = texture(tA, g * 1.3); alb = mix(alb, mix(vec3(.075, .058, .042), aa.rgb * aa.rgb * 1.1, .45) * (.6 + .8 * aa.a), grit * smoothstep(.3, .6, f2 + .15) * .8);
    // the far slopes stand for their own forest
    vec3 far = mix(vec3(.020, .034, .014), vec3(.040, .052, .020), f1) * (.6 + .9 * vnoise(g * .19) * vnoise(g * .31 + 4.)); float ff = smoothstep(420., 800., dist + vOut * .4); alb = mix(alb, far, ff); N = normalize(N + ff * vec3(vnoise(g * .17) - .5, 0., vnoise(g * .17 + 9.) - .5) * 1.6);
    vec3 TX = normalize(vec3(1., 0., 0.) - N * N.x), TZ = cross(TX, N); float fl = 1. - .6 * lodf; s.N = normalize(TX * tn.x * fl + TZ * tn.y * fl + N * tn.z);
    s.albedo = alb * mix(1., .62, uWet); s.rough = mix(rough, .55, uWet * .7); s.ao = ao; s.f0 = .03;` });
  for (const side of [-1, 1]) {
    const G = new Geo(1), w = out.length, q = { x: 0, y: 0, z: 0 };
    for (const s of rows) for (const o of out) { terrain.point(s, side, Math.max(o, 0), q); if (o < 0) { const p = road.at(s), d = side * (road.hw + o); q.x = p.x - Math.sin(p.th) * d; q.y = p.y + Math.cos(p.th) * d; q.z = road.design(q.x, q.y, s, d) - 0.035; } G.v(P3(q), [0, 1, 0], [q.x - ox, oy - q.y], [Math.max(o, 0)]); }
    for (let j = 0; j < rows.length - 1; j++) for (let i = 0; i < w - 1; i++) { const a = j * w + i, b = a + w; if (side > 0) { G.tri(a, b, a + 1); G.tri(a + 1, b, b + 1); } else { G.tri(a, a + 1, b); G.tri(a + 1, b + 1, b); } }
    const g = G.build('aOut', 1); g.computeVertexNormals(); const m = new THREE.Mesh(g, landMat); m.frustumCulled = false; world.add(m); m.userData.land = true;
    if (side > 0) await pause();
  }
  // close the land under the road beyond both ends
  // ------------------------------------------------------------------ sprays
  progress(0.3, '枝葉を焼き込み'); await pause();
  const r0 = rng(11), bough = baker.spray(SPRAYS.bough(r0), 768, 1024, [0.035, 0.07, 0.02]); await pause();
  const dead = baker.spray(SPRAYS.bough(r0, { sparse: 0.62 }), 512, 1024, [0.06, 0.05, 0.03]), frond = baker.spray(SPRAYS.frond(r0), 512, 1024, [0.055, 0.12, 0.022]); await pause();
  const leaves = baker.spray(SPRAYS.leaves(r0), 1024, 1024, [0.07, 0.14, 0.025]), grass = baker.spray(SPRAYS.grass(r0), 512, 512, [0.08, 0.10, 0.03]);
  progress(0.4, '杉の木'); await pause();

  // ------------------------------------------------------------------ trees
  const trees = [], kinds = 3, spots = new Map(), key = (x, z) => `${Math.floor(x / 8)},${Math.floor(z / 8)}`;
  const free = (x, z, r) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const t of spots.get(`${Math.floor(x / 8) + a},${Math.floor(z / 8) + b}`) || []) if (Math.hypot(t[0] - x, t[1] - z) < r + t[2]) return false; return true; };
  const q = { x: 0, y: 0, z: 0 };
  const plant = (s, side, o, big) => {
    terrain.point(s, side, o, q); const [x, y, z] = P3(q), R = big ? 1.05 + 0.35 * rnd() : 0.55 + 0.5 * rnd() ** 1.6, need = big ? 2.6 : 1.5 + R; if (!free(x, z, need)) return;
    const k = key(x, z); if (!spots.has(k)) spots.set(k, []); spots.get(k).push([x, z, need]);
    trees.push({ x, y, z, sc: clamp(0.74 + 0.42 * R + 0.12 * (rnd() - 0.5), 0.72, 1.34), yaw: rnd() * 6.283, lx: (rnd() - 0.5) * 0.045, lz: (rnd() - 0.5) * 0.045, k: Math.floor(rnd() * kinds), seed: rnd(), out: o });
  };
  for (const side of [-1, 1]) {
    for (let s = -50 + 9 * rnd(); s < road.len + 50; s += 10 + 17 * rnd()) plant(s, side, 2.1 + 1.7 * rnd(), rnd() < 0.72);     // the old avenue
    for (let s = -140; s < road.len + 140; s += 4.6) for (let o = 4.2; o < 170; o += o < 60 ? 4.7 : 6.4) { if (rnd() > (o < 60 ? 0.86 : 0.75) * density * smooth(0.12, 0.42, fbm2(s * 0.021 + side * 40, o * 0.03, 3))) continue; plant(s + 4.4 * rnd(), side, o + 4.2 * rnd(), false); }
  }
  // how much sky the crowns leave open, on a plan grid
  { let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (let s = -200; s <= road.len + 200; s += 20) { const p = road.at(s); x0 = Math.min(x0, p.x - ox - 230); x1 = Math.max(x1, p.x - ox + 230); z0 = Math.min(z0, oy - p.y); z1 = Math.max(z1, oy - p.y); }
    const cs = 3.2, W = Math.ceil((x1 - x0) / cs), H = Math.ceil((z1 - z0) / cs), den = new Float32Array(W * H), D = new Float32Array(W * H * 4);
    for (const t of trees) { const R = 4.6 * t.sc, i0 = Math.floor((t.x - x0 - 3 * R) / cs), i1 = Math.ceil((t.x - x0 + 3 * R) / cs), j0 = Math.floor((t.z - z0 - 3 * R) / cs), j1 = Math.ceil((t.z - z0 + 3 * R) / cs); for (let j = Math.max(0, j0); j <= Math.min(H - 1, j1); j++) for (let i = Math.max(0, i0); i <= Math.min(W - 1, i1); i++) { const d2 = ((x0 + (i + 0.5) * cs - t.x) ** 2 + (z0 + (j + 0.5) * cs - t.z) ** 2) / (R * R); den[j * W + i] += 0.95 * Math.exp(-d2 * 0.8); } }
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const o = (j * W + i) * 4, x = x0 + (i + 0.5) * cs, z = z0 + (j + 0.5) * cs, far = Math.min(i, W - 1 - i) * cs; const h = terrain.heightAt(x + ox, oy - z); D[o] = Math.max(0.14, Math.exp(-1.35 * den[j * W + i])) * smooth(0, 1, 1) + (far < 60 ? 0 : 0); D[o + 1] = h / 100; D[o + 2] = (h + 34) / 100; D[o + 3] = 1; }
    const t = new THREE.DataTexture(D, W, H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(x0, z0, 1 / (W * cs), 1 / (H * cs)); }
  progress(0.55, '森を植える'); await pause();
  const scat = [];
  const leafO = { tint: [0.78, 0.86, 0.8], tint2: [1.12, 1.02, 0.85], bend: '.0009 * P.y', trans: '.85' };
  const imp = bakeImpostors(baker, kinds, bough, dead, X);
  for (let k = 0; k < kinds; k++) {
    const R0 = [0.62, 0.74, 0.56][k], t0 = trunk(k + 1, R0, 40, 0), t1 = trunk(k + 1, R0, 12, 1), c0 = crown(k + 1, 0), c1 = crown(k + 1, 1);
    const S = new Scatter(world, [
      { to: 62, max: 420, parts: [{ geometry: t0, material: barkMaterial(X.bark, X.moss), shadowGeometry: t1 }, { geometry: c0, material: leafMaterial('crown0', bough, { ...leafO, alt: dead }), shadowGeometry: c1 }] },
      { to: 215, max: 2600, fade: 34, parts: [{ geometry: t1, material: barkMaterial(X.bark, X.moss), minCascade: 1 }, { geometry: c1, material: leafMaterial('crown1', bough, { ...leafO, alt: dead }), minCascade: 1 }] },
      { to: 1500, max: 16000, fade: 200, parts: [{ geometry: imp.geometry, material: imp.material(k), cast: false }] },
    ], {});
    for (const t of trees) if (t.k === k) S.add(t.x, t.y - 0.12, t.z, t.sc, t.yaw, t.lx, t.lz, t.seed);
    scat.push(S);
  }
  // the woods on the far slopes
  for (const side of [-1, 1]) for (let s = -820; s < road.len + 820; s += 11) for (let o = 100; o < 900; o += 10 + o * 0.012) {
    if (o < 176 && s > -140 && s < road.len + 140) continue; if (rnd() > 0.72) continue;
    terrain.point(s + 10 * rnd(), side, o + 10 * rnd(), q); const [x, y, z] = P3(q); scat[Math.floor(rnd() * kinds)].add(x, y - 0.4, z, 0.62 + 0.55 * rnd(), rnd() * 6.283, 0, 0, rnd());
  }
  progress(0.7, '下草'); await pause();

  // ------------------------------------------------------------------ undergrowth
  const near = (o) => ({ frag: o }); void near;
  const fernS = new Scatter(world, [
    { to: 17, max: 1500, geometry: fern(1, 15, 7), material: leafMaterial('fern', frond, { tint: [0.8, 0.95, 0.75], tint2: [1.25, 1.12, 0.8], trans: '1.1' }), maxCascade: 1 },
    { to: 62, max: 9000, geometry: fern(2, 10, 3), material: leafMaterial('fern1', frond, { tint: [0.8, 0.95, 0.75], tint2: [1.25, 1.12, 0.8], trans: '1.1' }), maxCascade: 1, cast: false }], { maxCascade: 1 });
  const sapT = { tint: [0.85, 1, 0.8], tint2: [1.35, 1.12, 0.7], bend: '.05', trans: '1.25', rough: '.42' }, red = { tint: [2.9, 0.62, 0.35], tint2: [3.4, 1.25, 0.4], bend: '.05', trans: '1.5', rough: '.45' };
  const mk = (o, id) => new Scatter(world, [{ to: 34, max: 500, geometry: sapling(id, 30), material: leafMaterial('sap', leaves, o) }, { to: 105, max: 1900, geometry: sapling(id, 12), material: leafMaterial('sap1', leaves, o), cast: false }], { maxCascade: 1 });
  const sapS = mk(sapT, 1), redS = mk(red, 2);
  const coverS = new Scatter(world, [{ to: 26, max: 900, geometry: sapling(5, 16), material: leafMaterial('cover', leaves, { ...sapT, tint: [0.7, 0.85, 0.7], tint2: [1.2, 1.1, 0.7] }), cast: false }, { to: 60, max: 2600, geometry: sapling(5, 7), material: leafMaterial('cover1', leaves, { ...sapT, tint: [0.7, 0.85, 0.7], tint2: [1.2, 1.1, 0.7] }), cast: false }]);
  const grassS = new Scatter(world, [{ to: 46, max: 5200, geometry: tuft(1), material: leafMaterial('grass', grass, { tint: [0.85, 0.95, 0.8], tint2: [1.35, 1.15, 0.85], trans: '.9' }), cast: false }]);
  const rockMat = scatterMaterial({ name: 'boulder', uniforms: U, vertPars: 'out vec3 vL; out vec3 vLN;', vertWorld: 'vL = P * iPos.w; vLN = normalize(normal);', fragPars: 'in vec3 vL, vLN; uniform sampler2D tRA, tRN, tMA, tMN;' + NMAP, frag: /* glsl */`
    vec3 b = pow(abs(vLN), vec3(4.)); b /= b.x + b.y + b.z; vec2 ux = vL.zy * .7 + vSeed, uy = vL.xz * .7, uz = vL.xy * .7; vec4 ra = texture(tRA, ux) * b.x + texture(tRA, uy) * b.y + texture(tRA, uz) * b.z, rn = texture(tRN, ux) * b.x + texture(tRN, uy) * b.y + texture(tRN, uz) * b.z;
    vec4 ma = texture(tMA, vW.xz * .9), mn = texture(tMN, vW.xz * .9); float ms = smoothstep(.35, .7, N.y * .75 + fbm(vW.xz * 1.6 + vSeed * 30.) * .7 - .25 + (ma.a - .5) * .3); vec3 TX = normalize(vec3(1., 0., 0.) - N * N.x), TZ = cross(TX, N); vec3 tn = normalize(mix(unpackN(rn, 1.), unpackN(mn, 1.), ms));
    s.albedo = mix(ra.rgb * ra.rgb, ma.rgb * ma.rgb, ms) * mix(1., .6, uWet); s.N = normalize(TX * tn.x + TZ * tn.y + N * tn.z); s.rough = mix(mix(.75, .35, uWet), .93, ms); s.ao = mix(rn.w, mn.w, ms) * smoothstep(-.45, .25, vL.y / max(.2, length(vL)));` });
  const stoneS = new Scatter(world, [{ to: 30, max: 500, geometry: boulder(1, 5), material: rockMat, shadowGeometry: boulder(1, 2) }, { to: 160, max: 1800, geometry: boulder(1, 2), material: rockMat.clone ? cloneScatter(rockMat) : rockMat, minCascade: 1 }], {});
  const bushes = []; const at = (S, s, side, o, sc, sink = 0, lean = 0.12) => { terrain.point(s, side, o, q); const [x, y, z] = P3(q); if (S === sapS || S === redS) bushes.push({ x, z, r: (S === sapS ? 0.55 : 0.4) * sc }); S.add(x, y - sink * sc, z, sc, rnd() * 6.283, (rnd() - 0.5) * lean, (rnd() - 0.5) * lean, rnd()); };
  for (const side of [-1, 1]) for (let s = -30; s < road.len + 30; s += 0.62) {
    const p = noise2(s * 0.07 + side * 9, 2.2), wild = noise2(s * 0.03, side * 5 + 9);
    for (let k = 0; k < 2; k++) if (rnd() < 0.55 * density) at(grassS, s + rnd(), side, 0.32 + 1.5 * rnd() ** 1.6, 0.16 + 0.26 * rnd());
    const fo = 1.4 + 22 * rnd() ** 1.45; for (let k = 0; k < 4; k++) { const f2 = 1.3 + 26 * rnd() ** 1.35, u = s + 0.6 * rnd(); if (rnd() < 0.95 * density * smooth(0.30, 0.58, noise2(u * 0.13 + side * 3, f2 * 0.19) + 0.06)) at(fernS, u, side, f2, 0.45 + 0.8 * rnd()); } void fo;
    if (rnd() < 0.5 * density) at(fernS, s, side, 2 + 9 * rnd(), 0.45 + 0.5 * rnd());
    if (rnd() < 0.34 * smooth(0.25, 0.6, p)) at(sapS, s, side, 1.7 + 15 * rnd() ** 1.3, 0.7 + 2.3 * rnd() ** 1.8); for (let k = 0; k < 2; k++) if (rnd() < 0.8 * density * smooth(0.35, 0.6, noise2(s * 0.17 + 77, side * 9 + k))) at(coverS, s + rnd(), side, 0.9 + 14 * rnd() ** 1.4, 0.35 + 0.5 * rnd(), 0, 0.3);
    if (rnd() < 0.030 * smooth(0.45, 0.62, wild)) at(redS, s, side, 1.8 + 8 * rnd(), 1.5 + 2.4 * rnd());
    if (rnd() < 0.055) at(stoneS, s, side, 1.1 + 18 * rnd() ** 1.5, 0.12 + 0.75 * rnd() ** 3.2, 0.12, 0.6);
  }
  const all = [...scat, fernS, sapS, redS, coverS, grassS, stoneS]; all.forEach((S) => S.freeze());
  progress(0.85, '道路の付属物'); await pause();
  furniture({ world, road, terrain, P3, rnd });
  const api = { update(cam, ego, force) { F.uLodCam.value.copy(cam); F.uLodEgo.value.copy(ego); for (const S of all) S.update(cam, ego, force); }, U, trees, bushes, count: all.reduce((a, S) => a + (S.count || 0), 0), n };
  return api;
}
const cloneScatter = (m) => scatterMaterial({ ...m.userData.opts, place: undefined, vertPars: 'out vec3 vL; out vec3 vLN;', fragPars: m.userData.opts.fragPars.replace('in vec2 vLod; flat in float vSeed; ', ''), alpha: '', uniforms: Object.fromEntries(Object.entries(m.userData.opts.uniforms).filter(([k]) => k !== 'uBand')) });

// ---------------------------------------------------------------------- far trees: pictures of the near ones, relit
const AZ = 8, EL = 3, ELS = [0, 0.6, 1.15];
function bakeImpostors(baker, kinds, bough, dead, X) {
  const r = baker.r, tw = 128, th = 384, W = 15, H = TREE_H + 2, atlas = [];
  const mk = (body, leafy) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms: { tA: { value: bough.a }, tN: { value: bough.n }, tD: { value: dead.a }, tB: { value: X.bark.a } }, vertexShader: `${leafy ? 'in vec4 aInfo;' : ''} out vec2 u; out vec3 n; out vec4 f; void main(){ u = uv; n = normal; f = ${leafy ? 'aInfo' : 'vec4(0.)'}; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.); }`,
    fragmentShader: `precision highp float; in vec2 u; in vec3 n; in vec4 f; layout(location=0) out vec4 o; uniform sampler2D tA, tN, tD, tB; void main(){ vec3 c; ${leafy ? 'vec4 t = f.w > .5 ? texture(tD, u) : texture(tA, u); if (t.a < .3) discard; c = t.rgb * t.rgb * f.y * 1.05;' : 'vec4 t = texture(tB, u); c = t.rgb * t.rgb;'} vec3 N = normalize(n); ${body} }` });
  const sets = { a: ['o = vec4(sqrt(c), 1.);'], n: ['o = vec4(N * .5 + .5, 1.);'] };
  for (let k = 0; k < kinds; k++) {
    const scene = new THREE.Scene(), g0 = trunk(k + 1, [0.62, 0.74, 0.56][k], 12, 1), g1 = crown(k + 1, 0), a = new THREE.Mesh(g0), b = new THREE.Mesh(g1); a.frustumCulled = b.frustumCulled = false; scene.add(a, b);
    const cam = new THREE.OrthographicCamera(-W / 2, W / 2, H / 2, -H / 2, 0, 200), res = {};
    for (const key of ['a', 'n']) {
      a.material = mk(sets[key][0], false); b.material = mk(sets[key][0], true);
      const t = baker.target(tw * AZ, th * EL, { depthBuffer: true, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, samples: 4 }); r.setRenderTarget(t); const cc = new THREE.Color(); r.getClearColor(cc); const ca = r.getClearAlpha();
      r.setClearColor(new THREE.Color().setRGB(...(key === 'a' ? [0.17, 0.24, 0.13] : [0.5, 0.75, 0.5]), THREE.LinearSRGBColorSpace), 0); t.scissorTest = false; t.viewport.set(0, 0, tw * AZ, th * EL); r.setRenderTarget(t); r.clear();
      for (let e = 0; e < EL; e++) for (let i = 0; i < AZ; i++) { const az = i / AZ * Math.PI * 2, el = ELS[e], d = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)); cam.position.set(0, TREE_H / 2, 0).addScaledVector(d, 100); cam.up.set(0, 1, 0); cam.lookAt(0, TREE_H / 2, 0); cam.updateMatrixWorld(); t.viewport.set(i * tw, e * th, tw, th); r.setRenderTarget(t); r.render(scene, cam); }
      r.setRenderTarget(null); r.setClearColor(cc, ca); res[key] = t.texture;
    }
    atlas.push(res);
  }
  const G = new Geo(); for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) G.v([x, y, 0], [0, 0, 1], [x * 0.5 + 0.5, y * 0.5 + 0.5]); G.tri(0, 1, 2); G.tri(0, 2, 3);
  return { geometry: G.build(), material: (k) => makeMaterial({
    name: 'impostor', side: THREE.DoubleSide, shadow: false, uniforms: { tA: tex(atlas[k].a), tN: tex(atlas[k].n), uBand: { value: new THREE.Vector4() } },
    vertPars: 'in vec4 iPos, iRot; uniform vec4 uBand; uniform vec3 uLodCam, uLodEgo; out vec2 vLod; flat out vec4 vI; flat out float vCell;',
    place: /* glsl */`
      vec3 C = iPos.xyz + vec3(0., ${(TREE_H / 2).toFixed(1)} * iPos.w, 0.), D = normalize(uCam - C); float el = asin(clamp(D.y, -1., 1.)), az = atan(D.x, D.z) - iRot.x;
      float e = el < .3 ? 0. : el < .875 ? 1. : 2., i = mod(floor(az / 6.283185 * ${AZ}. + .5 + (iRot.w - .5) * .8), ${AZ}.); vCell = e * ${AZ}. + i;
      vec3 R = normalize(cross(vec3(0., 1., 0.), D)), Up = cross(D, R); W = C + (R * P.x * ${(W / 2).toFixed(2)} + Up * P.y * ${(H / 2).toFixed(2)}) * iPos.w; Wp = W; N = D;
      float dl = min(distance(iPos.xyz, uLodCam), distance(iPos.xyz, uLodEgo) + 6.); vLod = vec2(smoothstep(uBand.x, uBand.y, dl), smoothstep(uBand.z, uBand.w, dl)); vI = vec4(iRot.x, iRot.w, 0., 0.);`,
    fragPars: 'in vec2 vLod; flat in vec4 vI; flat in float vCell; uniform sampler2D tA, tN;',
    alpha: `if (vLod.x <= dither || vLod.y > dither) discard; vec2 cu = (vec2(mod(vCell, ${AZ}.), floor(vCell / ${AZ}.)) + clamp(vUv, .004, .996)) / vec2(${AZ}., ${EL}.); vec4 ta = texture(tA, cu); alpha = (ta.a - mix(.25, .6, dither)) * 6. + .5;`,
    frag: `vec3 q = texture(tN, cu).xyz * 2. - 1.; float c1 = cos(vI.x), s1 = sin(vI.x); q = vec3(c1 * q.x + s1 * q.z, q.y, -s1 * q.x + c1 * q.z); s.N = normalize(q + vec3(0., .15, 0.)); s.Ng = normalize(mix(N, s.N, .6)); s.albedo = ta.rgb * ta.rgb * mix(vec3(.78, .86, .8), vec3(1.12, 1.02, .85), smoothstep(.2, .9, fract(vI.y * 7.31))) * (.8 + .45 * fract(vI.y * 13.7)); s.trans = s.albedo * vec3(1.2, 1.3, .55) * .8; s.rough = .7; s.ao = .35 + .65 * smoothstep(0., .8, vUv.y);`,
  }) };
}

// ---------------------------------------------------------------------- guardrails, posts, markers
function furniture({ world, road, terrain, P3, rnd }) {
  const steel = makeMaterial({ name: 'rail', side: THREE.DoubleSide, uniforms: {}, frag: /* glsl */`
    float g = fbm(vUv * vec2(3., 1.1)), st = fbm(vec2(vUv.x * 9., vUv.y * .35) + 5.); vec3 c = vec3(.62, .62, .59); c *= .80 + .26 * g; float ru = smoothstep(.60, .76, st * .75 + .32 * smoothstep(.65, 1., abs(vUv.x * 2. - 1.))); c = mix(c, vec3(.17, .075, .03), ru * .75); c = mix(c, vec3(.07, .085, .04), smoothstep(.50, .8, fbm(vUv * vec2(5., .7) + 11.)) * .45);
    s.albedo = c; s.rough = mix(.42, .8, ru); s.f0 = .045;` });
  const box = (name, col, rough, emis = '') => makeMaterial({ name, frag: `s.albedo = vec3(${col}); s.albedo *= .75 + .4 * fbm(vW.xz * 3. + vW.y * 5.); s.rough = ${rough}; ${emis}` });
  const post = box('post', '.55,.55,.52', '.5'), white = box('white', '.72,.72,.69', '.45'), dark = box('dark', '.02,.02,.022', '.6'), refl = makeMaterial({ name: 'reflector', frag: `s.albedo = vec3(.75, .28, .02); s.rough = .12; { vec3 V = normalize(uCam - vW); for (int i = 0; i < uLampN; i++) { vec3 L; vec3 E = lampLight(i, vW, L); s.emissive += E * vec3(1., .45, .05) * 60. * pow(sat(dot(L, V)), 400.); } }` });
  const G = new Geo(), posts = [], marks = [], refs = [];
  const seg = []; for (const side of [-1, 1]) { let a = null; for (let s = 4; s < road.len - 4; s += 4) { const drop = terrain.point(s, side, 7).z - terrain.point(s, side, 0).z, out = road.at(s).kappa * side < -0.004; const want = drop < -0.75 || (out && drop < 0.6); if (want && a === null) a = s; if ((!want || s + 4 >= road.len - 4) && a !== null) { if (s - a > 24) seg.push([side, a - 4, s + 4]); a = null; } } }
  // the W-section of a Japanese guardrail (white, 35 cm high, its centre 60 cm above the road)
  const prof = []; for (let i = 0; i <= 14; i++) { const u = i / 14; prof.push([0.045 * (1 - Math.cos(u * Math.PI * 4)) * 0.5 * (u > 0.02 && u < 0.98 ? 1 : 0.4) + 0.012, 0.44 + 0.35 * u]); }
  const O = road.hw + 0.42, pt = (s, side, o, h) => { const p = road.at(s), d = side * o, x = p.x - Math.sin(p.th) * d, y = p.y + Math.cos(p.th) * d; return P3({ x, y, z: road.design(x, y, s, side * road.hw) + h }); };
  for (const [side, a, b] of seg) {
    const rowsN = Math.ceil((b - a) / 1), base = G.k;
    for (let j = 0; j <= rowsN; j++) { const s = Math.min(b, a + j), en = Math.min(j, rowsN - j), fl = en < 2 ? 0.25 * (1 - en / 2) : 0, th = road.at(s).th, nx = Math.sin(th) * side, nz = Math.cos(th) * side; prof.forEach(([dx, h], i) => { const p = pt(s, side, O + fl - dx, h), u = i / 14, tl = Math.sin(u * Math.PI * 4) * 0.8; G.v(p, [nx * 0.8, -tl * 0.6, nz * 0.8], [u, s]); }); }
    for (let j = 0; j < rowsN; j++) for (let i = 0; i < 14; i++) { const q = base + j * 15 + i; G.tri(q, q + 15, q + 1); G.tri(q + 1, q + 15, q + 16); }
    for (let s = a + 1; s < b; s += 4) { posts.push([pt(s, side, O + 0.10, 0.36), road.at(s).th, [0.114, 0.92, 0.114]]); if (Math.round(s - a) % 12 < 4) { refs.push([pt(s, side, O + 0.03, 0.865), road.at(s).th, [0.02, 0.10, 0.09]]); posts.push([pt(s, side, O + 0.045, 0.82), road.at(s).th, [0.03, 0.14, 0.03]]); } }
  }
  if (G.k) { const g = G.build(); g.computeVertexNormals(); const m = new THREE.Mesh(g, steel); m.frustumCulled = false; world.add(m); }
  for (let s = 14; s < road.len; s += 40) for (const side of [-1, 1]) { if (seg.some(([a, b, c]) => a === side && s > b - 2 && s < c + 2)) continue; const th = road.at(s).th; marks.push([pt(s, side, road.hw + 0.5, 0.40), th, [0.089, 0.86, 0.089]]); refs.push([pt(s, side, road.hw + 0.455, 0.74), th, [0.03, 0.10, 0.10]]); }
  const inst = (list, geo, mat) => { if (!list.length) return; const parts = []; const o = new THREE.Object3D(); for (const [p, th, sc] of list) { o.position.set(...p); o.rotation.set(0, th, 0); o.scale.set(...sc); o.updateMatrix(); const g = geo.clone().applyMatrix4(o.matrix); parts.push(g); } const m = new THREE.Mesh(mergeGeos(parts), mat); m.frustumCulled = false; world.add(m); };
  const cyl = new THREE.CylinderGeometry(0.5, 0.5, 1, 14), cube = new THREE.BoxGeometry(1, 1, 1);
  inst(posts, cyl, post); inst(marks, cyl, white); inst(refs, cube, refl); void dark; void rnd;
}
export function mergeGeos(list) {
  const p = [], n = [], u = [], ix = []; let k = 0;
  for (const g of list) { p.push(g.attributes.position.array); n.push(g.attributes.normal.array); u.push(g.attributes.uv ? g.attributes.uv.array : new Float32Array(g.attributes.position.count * 2)); const c = g.attributes.position.count; if (g.index) for (const i of g.index.array) ix.push(i + k); else for (let i = 0; i < c; i++) ix.push(i + k); k += c; }
  const cat = (a, s) => { const o = new Float32Array(k * s); let q = 0; for (const x of a) { o.set(x, q); q += x.length; } return o; };
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(cat(p, 3), 3)); g.setAttribute('normal', new THREE.BufferAttribute(cat(n, 3), 3)); g.setAttribute('uv', new THREE.BufferAttribute(cat(u, 2), 2)); g.setIndex(ix); return g;
}

// What the bridge and the bay are made of, as shaders: asphalt with its lines, pale concrete, painted steel, houses with their
// windows, the ground of the city and the sea.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { SSR } from '../forest.js';
import { NMAP } from '../plants.js';
import { POOL } from '../iroha/looks.js';

const tex = (value) => ({ value }), num = (x) => Number(x).toFixed(4);
export const TEXTURES = (X) => ({ tA: tex(X.asphalt.a), tN: tex(X.asphalt.n), tRA: tex(X.rock.a), tRN: tex(X.rock.n), tPrev: tex(null), uSSR: tex(1) });

/** The share of a pixel (w wide, in periods) that a stripe from a to b of every period covers: patterns that go grey in the distance and do not flicker. */
const BARS = 'float bars(float x, float w, float a, float b){ w = max(w, 1e-4); vec2 q = vec2(x - .5 * w, x + .5 * w), i = floor(q), f = clamp(q - i - a, 0., b - a) + i * (b - a); return clamp((f.y - f.x) / w, 0., 1.); }';

/** Asphalt with lines. uv: (metres to the left of the strip's middle, metres along); aRoad and aSide: see asphalt() in slabs.js. */
export function roadLook(road, U) {
  const B = road.B, N = Math.ceil(road.len / 0.5), W = 4096, rows = Math.ceil(N / W), full = new Float32Array(W * rows * 4).fill(-99); for (const [s0, s1, d0, d1] of road.patches) for (let i = Math.max(0, Math.floor(s0 / 0.5) - 1); i <= Math.min(N - 1, Math.ceil(s1 / 0.5)); i++) full.set([s0, s1, d0, d1], 4 * i);
  const tP = new THREE.DataTexture(full, W, rows, THREE.RGBAFormat, THREE.FloatType); tP.needsUpdate = true; const [L, G] = B.dash, [ml, mg, mw] = B.mdash, [m0, m1] = B.merge2, one = (x) => `(1. - smoothstep(.075 - wd, .075 + wd, abs(${x})))`;
  return makeMaterial({ name: 'road', shadow: false, uniforms: { ...U, tPatch: tex(tP) }, vertPars: 'in vec4 aRoad; in vec2 aSide; out vec4 vR; out vec2 vS;', vertWorld: 'vR = aRoad; vS = aSide;', fragPars: `in vec4 vR; in vec2 vS; uniform sampler2D tA, tN, tPatch;${BARS}${POOL}${NMAP}${SSR}`, frag: /* glsl */`
      float e = vUv.x, S = vUv.y, kind = vR.x, d = e; vec2 g = vec2(e + kind * 31., S); float dist = distance(uCam, vW), roof = roofed(vW); bool side = kind > 2.5, own = kind < .5;
      vec4 a = texture(tA, g * 1.55), t = texture(tN, g * 1.55), a2 = texture(tA, mat2(.8, .6, -.6, .8) * g * 1.13 + .37), t2 = texture(tN, mat2(.8, .6, -.6, .8) * g * 1.13 + .37);
      float m1 = smoothstep(.35, .65, vnoise(g * vec2(.9, .5))); vec3 alb = mix(a.rgb * a.rgb, a2.rgb * a2.rgb, m1); vec3 tn = unpackN(mix(t, t2, m1), 1.); float h = mix(a.a, a2.a, m1), rough = mix(t.z, t2.z, m1), cav = mix(t.w, t2.w, m1);
      float big = fbm(g * vec2(.40, .06)), mid = fbm(g * vec2(2.2, .5) + 9.), l = dot(alb, vec3(.33)); alb = mix(vec3(l), alb, .3) * (.80 + .40 * big) * 1.30 * vec3(1.02, 1., .985);
      // the wheels run in two tracks of each lane, polished and darker; oil between them
      float lane = side ? abs(fract(e / 3.5 + vS.x * .5) * 3.5 - 1.75) : kind > 1.5 ? abs(e) : abs(abs(e) - 1.75); if (own && e < -3.6) lane = S < ${num(B.nose + 5)} ? abs(fract((e - vS.x) / 3.5) * 3.5 - 1.75) : S > ${num(B.nose2 - 6)} && S < ${num(m1)} ? abs(e - vS.y) : lane;
      float track = exp(-pow((lane - .78) / .33, 2.)) * step(lane, 1.8); alb *= 1. - .17 * track * (.6 + .6 * mid); rough -= .09 * track; alb *= 1. - .12 * exp(-pow(lane / .30, 2.)) * mid;
      float inP = 0., seam = 0.; if (kind < .5) { int pi = clamp(int(S * 2.), 0, textureSize(tPatch, 0).x * textureSize(tPatch, 0).y - 1); vec4 pt = texelFetch(tPatch, ivec2(pi % 4096, pi / 4096), 0);
        if (pt.x > -50.) { vec2 q0 = vec2(S - pt.x, pt.y - S), q1 = vec2(d - pt.z, pt.w - d); float q = min(min(q0.x, q0.y), min(q1.x, q1.y)) + (vnoise(g * 9.) - .5) * .03; inP = smoothstep(-.005, .01, q); seam = smoothstep(.028, .012, abs(q)); alb = mix(alb, alb * .80 + .002, inP); alb = mix(alb, vec3(.016), seam * .5); rough = mix(rough, .55, seam); } }
      { vec2 q = g * vec2(.55, .42), wv = vec2(fbm(q * 1.7) - .5, fbm(q * 1.7 + 7.) - .5) * 1.5; float c1 = abs(vnoise(q + wv) - .5), wd = fwidth(c1) + .0035, on = smoothstep(.55, .8, vnoise(g * .07 + 3.)), cr = smoothstep(wd * 1.6, wd * .4, c1) * on * (1. - inP) * clamp(.0045 / wd, .12, 1.); alb *= 1. - .30 * cr; cav *= 1. - .4 * cr; }
      if (dist < 3.) { float nk = smoothstep(3., .5, dist); vec2 q = g * 125., ip = floor(q), fp = fract(q), mr = vec2(0.); float md = 9., d2 = 9., id = 0.;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 o = vec2(i, j); vec3 hh = hash32(ip + o); vec2 r = o + .15 + .7 * hh.xy - fp; float dd = dot(r, r) * (.7 + .7 * hh.z); if (dd < md) { d2 = md; md = dd; mr = r; id = hh.z; } else d2 = min(d2, dd); }
        float gap = smoothstep(.02, .22, sqrt(d2) - sqrt(md)); tn = normalize(tn + vec3(-mr * 1.1 * gap * nk, 0.) + vec3((vnoise(g * 900.) - .5), (vnoise(g * 900. + 50.) - .5), 0.) * .35 * nk); alb *= mix(1., (.68 + .62 * id * id) * mix(.62, 1.05, gap), nk); cav *= mix(1., .45 + .55 * gap, nk); rough = mix(rough, .62 + .25 * id, nk * .6); }
      // grit along the walls
      float gr = smoothstep(1.0, .1, min(vR.y - e, 9.)) ; if (kind > .5 && kind < 1.5) gr = smoothstep(1.0, .1, vR.y + e); if (side) gr = smoothstep(1.5, .3, vR.y - abs(e)); alb = mix(alb, vec3(.10, .095, .085), gr * .55 * smoothstep(.3, .7, mid + .3 * big));
      // the lines: solid ones on either side of the two lanes, short dashes between them; broad and close ones along the lane of the entrance, hatching at its nose
      float wd = fwidth(e) * .75 + .0015, ws = fwidth(S) * .75 + .002, wh = 0.;
      if (side) { float n = vS.x, p = e / 3.5 + n * .5, k = floor(p + .5); wh = max(max(${one('e + n * 1.75')}, n > 2.5 && vR.y > n * 1.75 + 2.2 ? max(${one('e - vR.y + .95')}, (1. - smoothstep(${num(mw / 2)} - wd, ${num(mw / 2)} + wd, abs(e - n * 1.75))) * bars(S / ${num(ml + mg)}, fwidth(S) / ${num(ml + mg)}, 0., ${num(ml / (ml + mg))})) : ${one('e - n * 1.75')}), k > .5 && k < n - .5 ? (1. - smoothstep(.075 - wd, .075 + wd, abs(p - k) * 3.5)) * bars(S / ${num(L + G)}, fwidth(S) / ${num(L + G)}, 0., ${num(L / (L + G))}) : 0.); }
      else if (kind < 1.5) {
        float in0 = own ? smoothstep(${num(B.merge[0] - 14)}, ${num(B.merge[0] - 13.9)}, S) * smoothstep(${num(B.merge[1])}, ${num(B.merge[1] - 0.1)}, S) : 0.; if (own) in0 = max(in0, smoothstep(6.8, 7.1, vR.y) * step(${num(3540 - B.s0)}, S));      // (there: the lane to and from 芝浦PA)
        float right = ${one('e + 3.5')}, left = ${one('e - 3.5')}, dash = bars(S / ${num(L + G)}, fwidth(S) / ${num(L + G)}, 0., ${num(L / (L + G))}), wide = bars(S / ${num(ml + mg)}, fwidth(S) / ${num(ml + mg)}, 0., ${num(ml / (ml + mg))}), mid0 = ${one('e')} * dash;
        #define BROAD(x) (1. - smoothstep(${num(mw / 2)} - wd, ${num(mw / 2)} + wd, abs(x)))
        if (own && S < ${num(B.nose + 6)}) {      // the three lanes of the trench: the left one is for the ramp alone, a second one opens beside it, and the others go on along their own line
          float eo = vS.x, q = e - eo, apart = smoothstep(-6.9, -7.1, eo); right *= apart; if (S > ${num(B.nose - 440)} && eo > -7.) mid0 = BROAD(e) * wide;
          wh = max(max(${one('q + 7.')}, ${one('q + 3.5')} * dash), max(${one('q')} * dash * smoothstep(-2.4, -2.6, eo), ${one('q - 3.5')} * apart));
          { float z = min(-3.75 - e, e - eo - 3.75); wh = max(wh, smoothstep(0., .05, z) * apart * bars((S + e * 1.3) / 2.2, fwidth(S + e * 1.3) / 2.2, 0., .32)); } }
        else if (own && S > ${num(B.nose2 - 6)} && S < ${num(m1 + 12)}) {      // the lane from the east on our right, until it is over
          float jl = vS.y + 1.75, jr = mix(vS.y - 1.75, -3.5, smoothstep(${num(m0)}, ${num(m1 + 8)}, S)), beside = step(-3.95, jl); if (S < ${num(m0 + 55)}) right = mix(right, BROAD(e + 3.5) * wide, beside);
          wh = max(${one('e - jr')} * step(${num(B.nose2 - 1)}, S), ${one('e - jl')} * (1. - beside) * step(${num(B.nose2 - 1)}, S)); { float z = min(-3.75 - e, e - jl - .25); wh = max(wh, smoothstep(0., .05, z) * step(${num(B.nose2 - 5)}, S) * bars((S + e * 1.3) / 2.2, fwidth(S + e * 1.3) / 2.2, 0., .32)); } }
        wh = max(wh, max(right, mix(left, BROAD(e - 3.5) * wide, in0))); wh = max(wh, mid0);
        if (own && vR.y > 5.95 && S > ${num(B.ramp[0])}) wh = max(wh, 1. - smoothstep(.075 - wd, .075 + wd, abs(mix(3.5, vR.y - .75, smoothstep(5.95, 7.3, vR.y)) - e)));      // the outer line, where there are more than two lanes: it leaves the edge line and comes back to it
        if (own && vR.z > -50.) { float z = min(e - 3.75, vR.z - 1.95 - e), on = smoothstep(0., .05, z) * step(${num(B.zebra[0] + 1)}, S) * smoothstep(${num(B.zebra[1] + 40)}, ${num(B.zebra[1])}, S); wh = max(wh, on * bars((S - e * 1.3) / 2.2, fwidth(S - e * 1.3) / 2.2, 0., .32)); wh = max(wh, (1. - smoothstep(.075 - wd, .075 + wd, abs(e - vR.z + 1.75))) * smoothstep(0., .1, vR.z - 5.45)); }
      } else wh = 1. - smoothstep(.075 - wd, .075 + wd, abs(abs(e) - 1.75));
      float wear = smoothstep(.25, .8, h * .55 + .55 * mid + .25 * big), pm = wh * mix(1., .72, wear) * (1. - inP * .55); alb = mix(alb, vec3(.64, .635, .60) * (.80 + .25 * mid), pm); rough = mix(rough, .52, pm); tn = mix(tn, vec3(0., 0., 1.), pm * .55); cav = mix(cav, 1., pm * .6);
      float low = .5 * track + .5 * gr + 1.1 * (fbm(g * vec2(.8, .22) + 20.) - .45), wetl = uWet * (1. - roof), damp = sat(wetl * 1.5 - .35 * (1. - low)), pud = smoothstep(.70, 1., wetl * 1.25 - .60 + low * .5 - h * .12);
      alb *= mix(1., .46, damp * (1. - pm * .6)); rough = mix(rough, mix(.42, .22, uWet), damp * .85); rough = mix(rough, .035, pud); tn = normalize(mix(tn, vec3(0., 0., 1.), max(pud * .97, damp * .45)));
      if (uRain > .01 && pud > .05) { vec2 q = g * 7., id = floor(q); for (int i = 0; i < 2; i++) { vec3 hh = hash32(id + float(i) * 31.); vec2 f = fract(q) - .2 - .6 * hh.xy; float age = fract(uTime * (1.1 + hh.z) + hh.x * 9.), r = length(f), w = sin((r - age * .42) * 60.) * exp(-abs(r - age * .42) * 26.) * (1. - age); tn.xy += normalize(f + 1e-4) * w * .22 * uRain * pud; } tn = normalize(tn); }
      mat3 TB = cotan(N, vW, vUv); float fl = 1. / (1. + dist * .03); s.N = normalize(TB * vec3(tn.xy * fl, tn.z));
      s.albedo = alb; s.rough = clamp(rough + (1. - fl) * .06, .03, 1.); s.ao = mix(cav, 1., .25); s.f0 = mix(.030, .022, pud); s.envK = mix(.55, 1., max(damp, pud)); if (roof > 0.) s.emissive += alb * uTunnel.rgb * roof * (pool(S) - 1.) * .9; float gloss = 1. - smoothstep(.12, .5, s.rough);`, fragEnd: /* glsl */`
      if (gloss > .02) { vec3 V = normalize(uCam - vW), R = reflect(-V, normalize(mix(s.N, N, .5))); R += (hash32(px + uFrame) - .5) * s.rough * .5; vec4 r = ssr(vW + N * .02, normalize(R), dither); vec3 Fr = envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * s.ao; col += (r.rgb - envRadiance(R, s.rough)) * Fr * r.a * gloss; col = max(col, 0.); }` });
}

/** Concrete: uv in metres (along, up). tint, how far apart the joints are, how dark the streaks. */
export const concreteLook = (U, { name = 'concrete', tint = [0.36, 0.35, 0.325], joint = 9, streak = 0.55, deck = false, side = THREE.DoubleSide, shadow = true } = {}) => makeMaterial({ name, side, shadow, shadowSide: THREE.DoubleSide, uniforms: U, fragPars: `uniform sampler2D tRA, tRN;${NMAP}`, frag: /* glsl */`
    vec2 g = vUv; float dist = distance(uCam, vW), wall = 1. - smoothstep(.5, .8, abs(N.y)); vec4 ra = texture(tRA, g * .55), rn = texture(tRN, g * .55); float wx = fwidth(g.x) + 1e-3, dirt = fbm(vec2(g.x * .9, g.y * .16) + 3.), drip = smoothstep(.46, .78, fbm(vec2(g.x * 2.6, g.y * .11) + 20.)) * wall, big = fbm(g * .13 + 5.);
    vec3 alb = vec3(${tint.map(num).join(', ')}) * (.80 + .30 * dirt) * (.90 + .22 * ra.a) * (.82 + .36 * big); alb *= 1. - ${num(streak)} * drip * (.5 + .5 * dirt);
    ${deck ? 'if (N.y > .8 && vW.y > 7.) alb = vec3(.085, .084, .082) * (.7 + .3 * dirt) * (.8 + .4 * big);      /* the top of another viaduct: a road */' : ''}
    float j = abs(fract(g.x / ${num(joint)} + .5) - .5) * ${num(joint)}, k = smoothstep(.02 + wx, .008, j) * clamp(.03 / wx, 0., 1.) * wall; alb *= 1. - .55 * k;
    float bug = smoothstep(.70, .82, vnoise(g * 34.)) * smoothstep(.05, .01, wx); alb *= 1. - .18 * bug;
    mat3 TB = cotan(N, vW, vUv); float fl = 1. / (1. + dist * .03); vec3 tn = unpackN(rn, .35); s.N = normalize(TB * vec3(tn.xy * fl, tn.z)); s.albedo = alb * mix(1., .58, uWet); s.rough = mix(.88, .45, uWet * .8); s.ao = 1. - .4 * k; s.f0 = .032; s.envK = .6;` });

/** The inside of the tunnel. uv: metres along, metres round from the foot of the left wall: pale panels on the walls, grey concrete above them, soot; the lamps' light on it. */
export const liningLook = (U) => makeMaterial({ name: 'lining', side: THREE.DoubleSide, shadowSide: THREE.DoubleSide, uniforms: U, fragPars: `uniform sampler2D tRA, tRN;${POOL}${NMAP}`, frag: /* glsl */`
    vec2 g = vUv; float roof = roofed(vW), up = 1. - abs(N.y), dist = distance(uCam, vW), n1 = fbm(g * vec2(.35, .8)), run = smoothstep(.55, .85, fbm(vec2(g.x * 1.8, g.y * .2) + 11.)); vec4 ra = texture(tRA, g * .5), rn = texture(tRN, g * .5); vec2 w = fwidth(g) + 1e-3;
    float wall = smoothstep(.80, .95, up), v = vUv.y; vec3 grey = vec3(.30, .295, .28) * (.62 + .55 * n1) * (.88 + .22 * ra.a) * (1. - .30 * run); float seam = max(smoothstep(.02 + w.x, .008, abs(fract(g.x / 1.2) - .5) * 1.2) * clamp(.03 / w.x, 0., 1.), .0), block = smoothstep(.06, .02, abs(fract(g.x / 20.) - .5) * 20.);
    vec3 panel = vec3(.60, .60, .56) * (.82 + .25 * n1) * (1. - .35 * seam); s.albedo = mix(grey, panel, wall) * (1. - .55 * block); vec3 tn = unpackN(rn, mix(.18, .025, wall)); s.N = normalize(cotan(N, vW, vUv) * vec3(tn.xy / (1. + dist * .03), tn.z)); s.rough = mix(.82, .36, wall); s.f0 = .04; s.ao = .95;
    s.emissive += s.albedo * uTunnel.rgb * roof * ((pool(g.x) - 1.) * mix(.35, .9, wall) + .15 * wall);` });

/** Houses. aH: (seed, height of its top above the ground, height of the ground, 1: of the model's high ones). */
export const houseLook = (uLit) => makeMaterial({ name: 'houses', side: THREE.DoubleSide, shadowSide: THREE.DoubleSide, uniforms: { uLit }, vertPars: 'in vec4 aH; flat out vec4 vH;', vertWorld: 'vH = aH;', fragPars: `flat in vec4 vH; uniform float uLit;${BARS}`, frag: /* glsl */`
    float seed = vH.x, top = vH.y, dist = distance(uCam, vW); vec3 hs = hash32(vec2(seed * 917., 3.)), hk = hash32(vec2(seed * 533., 8.));
    if (abs(N.y) > .5) { float n = fbm(vW.xz * .12), m = vnoise(vW.xz * vec2(.9, .9) + seed * 40.); vec2 p = vW.xz / 2.7, pw = fwidth(p); float seam = max(bars(p.x, pw.x, 0., .03), bars(p.y, pw.y, 0., .03)); s.albedo = mix(vec3(.15, .155, .155), vec3(.33, .32, .30), hs.x) * mix(vec3(1.), vec3(.62, .78, .66), step(.78, hk.x)) * (.7 + .5 * n) * (.85 + .25 * m) * (1. - .35 * seam); s.rough = .9; s.envK = .5; }
    else {
      float up = vW.y - vH.z; vec2 g = vec2(vUv.x + seed * 77., up), w = fwidth(g) + 1e-3; bool tower = top > 42.; float kind = tower ? hs.y * 3. : hs.y * 4.;      // 0: flats, 1: bands of windows, 2: glass all over, 3: windows one by one
      vec3 pale = mix(vec3(.60, .59, .56), vec3(.50, .45, .37), hs.x), dark = mix(vec3(.26, .27, .285), vec3(.36, .22, .155), hk.x), wall = mix(pale, dark, step(.66, hk.y)); wall *= .84 + .20 * fbm(vec2(g.x * .3, g.y * .06) + seed * 9.);
      float fh = kind < 1. ? 2.95 : kind < 3. ? 3.9 : 3.3, bw = kind < 1. ? 6.4 : kind < 2. ? 1.55 : kind < 3. ? 1.5 : 2.5; vec2 q = g / vec2(bw, fh), id = floor(q), qw = w / vec2(bw, fh); float gl = 0., shade = 1.; vec3 pane = hash32(id + seed * 311.), wide = hash32(vec2(floor(g.x / 3.1), id.y) + seed * 77.);
      if (kind < 1.) {      // balconies: a bright front, the shade behind it, a wall between two flats, now and then washing
        float front = bars(q.y, qw.y, .0, .37), side = bars(q.x, qw.x, .0, .03), rail = bars(q.y, qw.y, .37, .40); gl = (1. - front) * (1. - side) * .60 * bars(q.x, qw.x, .10, .86); shade = mix(.27, 1., max(front, side)); wall = mix(wall, pale, .5) * (1. - .3 * rail); if (hk.z > .55) wall = mix(wall, mix(vec3(.16, .20, .22), vec3(.34, .37, .38), hk.x), front * .75);
        wall = mix(wall, wall * mix(vec3(.6), vec3(1.4), mix(pane.xxx, pane, .25)), (1. - front) * step(.80, pane.z) * bars(q.x, qw.x, .3, .5)); }
      else if (kind < 2.) { float band = bars(q.y, qw.y, .33, .78), col6 = bars(g.x / 6.2, w.x / 6.2, 0., .085); gl = band * (1. - bars(q.x, qw.x, .0, .045)) * (1. - col6 * step(.4, hk.z)); wall *= 1. - .22 * bars(q.y, qw.y, .80, .83) - .22 * bars(q.y, qw.y, .29, .32) - .10 * bars(q.x, qw.x, .0, .03); }
      else if (kind < 3.) { gl = 1. - max(bars(q.y, qw.y, .0, .20) * .85, bars(q.x, qw.x, .0, .05)); wall = mix(vec3(.12, .14, .16), vec3(.40, .41, .41), hk.z); }
      else { gl = bars(q.y, qw.y, .30, .74) * bars(q.x, qw.x, .22, .78); wall *= 1. - .3 * bars(q.y, qw.y, .26, .30) * bars(q.x, qw.x, .2, .8); }
      float roof = smoothstep(top - 1.5, top - 1.2, up), foot = smoothstep(4.2, 3.8, up); gl *= 1. - roof; wall *= 1. - .25 * smoothstep(.12 + w.y, .02, abs(up - top + 1.2)); if (kind >= 1.) gl = mix(gl, .8 * (1. - bars(g.x / 3.1, w.x / 3.1, 0., .12)), foot); float far = smoothstep(.35, 1.2, max(qw.x, qw.y));
      vec3 blind = mix(vec3(.30, .29, .26), vec3(.42, .42, .40), wide.y), glass = mix(vec3(.018, .024, .030), vec3(.045, .058, .066), hk.z) * mix(.4 + 1.2 * pane.x, 1., far); glass = mix(glass, blind * .20, kind < 3. && kind >= 1. ? mix(step(.70, wide.x) * step(fract(q.y), .78) * step(.42 + .3 * wide.z, fract(q.y)), .10, far) : 0.);
      s.albedo = mix(wall * shade, glass, gl); s.rough = mix(.8, mix(.09, .20, far), gl); s.f0 = mix(.035, kind >= 2. && kind < 3. ? .11 : .06, gl); s.envK = mix(.5, 1., gl); s.ao = mix(1., .75, foot);
      vec2 tilt = (hash32(floor(g / vec2(bw * 2., fh)) + seed * 99.).xy - .5) * .02 * gl * (1. - far); s.N = normalize(N + vec3(tilt.x * N.z, tilt.y, -tilt.x * N.x));
      s.emissive = uLit * gl * mix(vec3(1., .72, .40), vec3(.80, .92, 1.), step(.6, hk.x)) * mix(step(.72, pane.y) * (.4 + pane.z), .22, far); }
    s.albedo *= mix(1., .75, uWet);` });

/** The ground of the city. C: covers(). Within the map its streets, lawns and sand; beyond it a pattern that only looks like a city from afar. */
export const groundLook = (U, C) => makeMaterial({ name: 'city', shadow: false, uniforms: { ...U, tCover: tex(C.tex), uRect: tex(new THREE.Vector4(...C.rect)) }, fragPars: `uniform sampler2D tCover, tRA; uniform vec4 uRect;${BARS}`, frag: /* glsl */`
    vec2 g = vW.xz, c = (g - uRect.xy) * uRect.zw; bool in0 = c.x > 0. && c.y > 0. && c.x < 1. && c.y < 1.; vec4 k = in0 ? texture(tCover, c) : vec4(0.); float big = fbm(g * .02), mid = fbm(g * .21 + 9.), fine = vnoise(g * 2.3), dist = distance(uCam, vW), near = smoothstep(90., 20., dist);
    vec3 yard = mix(vec3(.20, .195, .185), vec3(.30, .285, .26), big) * (.80 + .35 * mid), street = vec3(.085, .086, .09) * (.8 + .4 * mid), lawn = mix(vec3(.13, .13, .055), vec3(.075, .095, .032), mid) * (.7 + .6 * fine), sand = vec3(.46, .40, .30) * (.8 + .3 * mid), wood = vec3(.040, .048, .022) * (.6 + .8 * mid);
    if (!in0) { vec2 q = mat2(.94, .34, -.34, .94) * g / vec2(92., 58.); vec2 w = fwidth(q); float st = max(bars(q.x, w.x, 0., .13), bars(q.y, w.y, 0., .16)); k.r = st; }
    s.albedo = yard; s.albedo = mix(s.albedo, lawn, smoothstep(.3, .7, k.g)); s.albedo = mix(s.albedo, sand, smoothstep(.3, .7, k.b)); s.albedo = mix(s.albedo, wood, smoothstep(.3, .7, k.a)); s.albedo = mix(s.albedo, street, smoothstep(.35, .65, k.r)); s.albedo *= mix(1., .7 + .6 * texture(tRA, g * .3).a, near); s.albedo *= mix(1., .6, uWet); s.rough = .93; s.envK = .4;` });

/** The bay under a light wind. cut: three points of the trench, which lies lower than the sea: there is none there. What a pixel cannot show of the waves makes it rougher, so the sun's path keeps its width. */
export const seaLook = (U, cut) => makeMaterial({ name: 'sea', shadow: false, uniforms: { ...U, uCut: tex(cut.map((q) => new THREE.Vector2(...q))) }, alpha: '{ float m = 1e9; for (int i = 0; i < 2; i++) { vec2 a = vW.xz - uCut[i], b = uCut[i + 1] - uCut[i]; m = min(m, length(a - b * clamp(dot(a, b) / dot(b, b), 0., 1.))); } if (m < 30.) discard; }', fragPars: `uniform vec2 uCut[3];${SSR}
    vec2 slope(vec2 p){ vec2 i = floor(p), f = p - i, u = f * f * (3. - 2. * f), du = 6. * f * (1. - f); float a = hash12(i), b = hash12(i + vec2(1., 0.)), c = hash12(i + vec2(0., 1.)), d = hash12(i + vec2(1., 1.)); return du * (vec2(b, c) - a + (a - b - c + d) * u.yx); }`, frag: /* glsl */`
    vec3 V = normalize(uCam - vW); float d = distance(uCam, vW), along = max(length(dFdx(vW.xz)), length(dFdy(vW.xz))); vec2 g = vW.xz, wind = normalize(vec2(.86, .52)), n = vec2(0.); float lost = 0., L = 17., amp = .050, a = .3;
    float gust = smoothstep(.30, .72, fbm(g * .0032 + uTime * .004));
    for (int i = 0; i < 7; i++) { float c = cos(a), z = sin(a); mat2 R = mat2(c, z, -z, c); vec2 q = R * g / L; q.x *= 1.6; q += (R * wind) * uTime * .55 / sqrt(L) + float(i) * 19.; float keep = 1. / (1. + pow(along / (L * .42), 2.)), k = amp * mix(.55, 1.25, gust); vec2 h = slope(q); h.x *= 1.6; n += (h * R) * k * keep; lost += k * k * .55 * (1. - keep * keep); L *= .52; amp *= 1.10; a += 1.9; }
    s.N = normalize(vec3(-n.x, 1., -n.y)); if (dot(s.N, V) < .02) s.N = normalize(s.N + V * (.02 - dot(s.N, V))); s.rough = clamp(pow(2. * lost + .0009, .25), .06, .62); float muddy = fbm(g * .0018 + 7.); s.albedo = mix(vec3(.006, .013, .014), vec3(.013, .021, .018), muddy); s.f0 = .021; s.envK = 0.;`, fragEnd: /* glsl */`
    // the sky in it. Seen at a low angle a rough sea shows the sides of its waves that lean towards the eye: less of a mirror than still water, more than a rough stone
    { float c = sat(dot(s.N, V)), q = min(1., sqrt(c * c + 1.3 * lost + .004)), Fr = .021 + .979 * pow(1. - q, 5.); vec3 R = reflect(-V, s.N); R.y = abs(R.y) + .55 * sqrt(lost); col += envRadiance(normalize(R), s.rough * .8) * Fr; }` });

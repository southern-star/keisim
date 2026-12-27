// From the lit scene to the picture a camera would have taken: ambient occlusion, light scattered in the mist (with the
// sun's shadows in it), temporal anti-aliasing, then the lens and the sensor: defocus with the aperture's shape, motion
// blur over the shutter time, bloom, ghosts and the sun's star, metering, distortion, rolling shutter, film response, grain.
import * as THREE from 'three';
import { FRAME, NOISE, SHADOW, SKY } from './glsl.js';
import { F, SWITCHES } from './core.js';

const HF = THREE.HalfFloatType, V2 = THREE.Vector2, V3 = THREE.Vector3, V4 = THREE.Vector4, M4 = THREE.Matrix4;
const v = (value) => ({ value });
const rt = (o = {}) => new THREE.WebGLRenderTarget(4, 4, { type: HF, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, ...o });

const HEAD = `precision highp float; precision highp int; in vec2 vUv; layout(location=0) out vec4 o;\n`;
const DEPTH = /* glsl */`
uniform sampler2D tDepth; uniform mat4 uInvVP; uniform vec2 uNF; uniform vec3 uFwd;
float linZ(float d){ return uNF.x * uNF.y / (uNF.y - d * (uNF.y - uNF.x)); }
vec3 worldAt(vec2 uv, float d){ vec4 p = uInvVP * vec4(vec3(uv, d) * 2. - 1., 1.); return p.xyz / p.w; }
`;

export class Post {
  constructor(renderer) {
    this.r = renderer;
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)));
    this.quad.frustumCulled = false; this.qs = new THREE.Scene(); this.qs.add(this.quad);
    this.scene = new THREE.WebGLRenderTarget(4, 4, { count: 2, type: HF, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthTexture: new THREE.DepthTexture(4, 4, THREE.FloatType) });
    this.scene.depthTexture.minFilter = this.scene.depthTexture.magFilter = THREE.NearestFilter;
    this.ao = [rt(), rt()]; this.aob = rt(); this.vol = [rt(), rt()]; this.fogged = rt({ minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.hist = [rt(), rt()]; this.half = rt(); this.dof = rt(); this.full = rt(); this.full2 = rt();
    this.tile = [rt({ minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), rt({ minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })];
    this.down = Array.from({ length: 7 }, () => rt()); this.upc = Array.from({ length: 6 }, () => rt());
    this.meter = rt({ generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.meter.setSize(128, 128);
    this.exp = [rt(), rt()]; this.exp.forEach((e) => e.setSize(1, 1));
    this.U = {
      tScene: v(null), tAux: v(null), tDepth: v(null), tVol: v(null), tVolPrev: v(null), tHist: v(null), tExp: v(null), tIn: v(null), tHalf: v(null), tDof: v(null), tTile: v(null), tBloom: v(null), tLow: v(null), tHigh: v(null), tMeter: v(null), tFlare: v(null),
      uInvVP: v(new M4()), uNF: v(new V2(0.1, 3000)), uFwd: v(new V3()), uProj: v(new V2(1, 1)), uJit: v(new V2()), uPx: v(new V2()), uReset: v(1), tVox: v(null), uDt: v(0.016), uGoalEV: v(0), uComp: v(0), uManual: v(-1), uSpeed: v(1),
      uK: v(0), uS: v(10), uMaxC: v(18), uBlades: v(new V3(7, 0.3, 0.75)), uShut: v(1), uAsp: v(1), uSoft: v(0), uBloomR: v(1), uFlat: v(0),
      uLens: v(new V4(0, 0, 0, 0)), uVig: v(1), uGrain: v(1), uRS: v(new V2()), uBloomK: v(0.05), uFlareK: v(1), uSun: v(new V4()), uLook: v(0), uFade: v(1), uSensor: v(new V2(1, 1)), uDrops: v(0), uBars: v(0), uSharp: v(0.25), uCosFov: v(0),
    };
    const P = (name, frag, vert = '') => { const m = new THREE.ShaderMaterial({ name, glslVersion: THREE.GLSL3, defines: { ...SWITCHES }, uniforms: { ...F, ...this.U }, depthTest: false, depthWrite: false, vertexShader: vert || 'out vec2 vUv; void main(){ vUv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: HEAD + frag }); return m; };
    this.m = {
      ao: P('ao', NOISE + FRAME + DEPTH + /* glsl */`
        uniform sampler2D tAux, tHist; uniform vec2 uProj; uniform float uReset;
        void main(){
          float d = texture(tDepth, vUv).r; if (d >= 1.) { o = vec4(1.); return; }
          vec3 W = worldAt(vUv, d), N = octDec(texture(tAux, vUv).zw), V = normalize(uCam - W); float z = linZ(d);
          float R = min(1.5, .06 + z * .16), rp = clamp(R * uProj.y * .5 / z, 0., .24), occ = 0.; float r0 = ign(gl_FragCoord.xy + 5.588238 * mod(uFrame, 32.)), r1 = fract(r0 * 7.31 + uFrame * .618);
          for (int s = 0; s < 2; s++) {
            float a = (float(s) + r0) * PI * .5; vec2 dir = vec2(cos(a), sin(a)) * vec2(uProj.x / uProj.y, 1.);
            for (int k = 0; k < 2; k++) {
              float h = 0.; vec2 q = k == 0 ? dir : -dir;
              for (int i = 0; i < 5; i++) {
                float t = (float(i) + r1) / 5.; vec2 uv = vUv + q * rp * (t * t + .004); float dd = textureLod(tDepth, uv, 0.).r;
                vec3 S = worldAt(uv, dd) - W; float l = length(S);
                float e = dot(S, N) / max(l, 1e-4) - .06; h = max(h, e * sat(1.4 - l / R * 1.4));
              }
              occ += h;
            }
          }
          float ao = sat(1. - occ * .25 * 1.35); ao = ao * ao * (1.4 - .4 * ao);
          vec4 pp = uPrevVP * vec4(W, 1.); vec2 pu = pp.xy / pp.w * .5 + .5; vec4 hq = texture(tHist, pu);
          float ok = step(0., pu.x) * step(pu.x, 1.) * step(0., pu.y) * step(pu.y, 1.) * (1. - uReset) * step(abs(hq.g - z), .06 * z + .05);
          o = vec4(mix(ao, hq.r, .86 * ok), z, 0., 1.);
        }`),
      aob: P('aob', /* glsl */`uniform sampler2D tIn; uniform vec2 uPx; void main(){ vec4 c = texture(tIn, vUv); float s = 0., w = 0.; for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) { vec4 q = texture(tIn, vUv + vec2(x, y) * uPx); float k = exp(-abs(q.g - c.g) / (.02 * c.g + .02)); s += q.r * k; w += k; } o = vec4(s / w, c.g, 0., 1.); }`),
      vol: P('vol', NOISE + FRAME + SKY + SHADOW + DEPTH + /* glsl */`
        uniform sampler2D tVolPrev; uniform highp sampler3D tVox; uniform float uReset;
        uniform vec4 uLampP[6]; uniform vec4 uLampD[6]; uniform vec3 uLampC[6]; uniform int uLampN; uniform vec3 uWind;
        void main(){
          float d = texture(tDepth, vUv).r; vec3 W = worldAt(vUv, min(d, .99999)); vec3 D = W - uCam; float L = length(D); D /= L; if (d >= 1.) L = 2600.;
          float reach = min(L, 210.), j = fract(ign(gl_FragCoord.xy) + uFrame * .61803399), T = 1., mid = 0., mw = 0.; vec3 S = vec3(0.);
          float ph = fogPhase(dot(D, uSunDir)), t0 = 0.; const int N = 30;
          for (int i = 0; i < N; i++) {
            float u = (float(i) + 1.) / float(N), t1 = reach * pow(u, 1.7), t = mix(t0, t1, j), dt = t1 - t0; t0 = t1; vec3 P = uCam + D * t;
            float n = texture(tVox, (P + vec3(uTime * uWind.x, uTime * .06, uTime * uWind.y) * .7) * vec3(.017, .034, .017)).r * .68 + texture(tVox, (P - vec3(uTime * .3)) * .071).r * .32;
            float dn = fogDensity(P.y) * mix(1., smoothstep(.22, .85, n) * 2.1, uFog.w) + 1.6e-5;
            float op = canopyOpen(P); vec3 li = uSunE * ph * sunVis1(P) + uFogSky * mix(.22, 1., op);
            for (int k = 0; k < uLampN; k++) { vec3 q = P - uLampP[k].xyz; float r2 = dot(q, q), f = dot(q, uLampD[k].xyz) / sqrt(r2); if (r2 < 1600.) li += uLampC[k] * smoothstep(.86, .995, f) * smoothstep(.06, -.05, (q / sqrt(r2)).y - uLampD[k].y) * hg(dot(D, normalize(q)), .55) / max(r2, 1.); }
            float a = 1. - exp(-dn * dt); S += T * a * li; mid += T * a * t; mw += T * a; T *= 1. - a;
          }
          if (L > reach) { vec4 f = fogBetween(uCam + D * reach, uCam + D * L, .55); S += T * f.rgb; T *= f.a; }
          vec4 c = vec4(S, T);
          vec3 M = uCam + D * min(L, max(mid / max(mw, 1e-5), 4.)); vec4 pp = uPrevVP * vec4(M, 1.); vec2 pu = pp.xy / pp.w * .5 + .5;
          float ok = step(0., pu.x) * step(pu.x, 1.) * step(0., pu.y) * step(pu.y, 1.) * (1. - uReset);
          vec4 h = texture(tVolPrev, pu); { float d = abs(h.a - T); ok *= smoothstep(.35, .08, d) * smoothstep(.75, .45, d / (.01 + 1. - min(T, h.a))) * step(3.2, L); }      // what is this near moves with the camera (a dashboard): no history
          o = mix(c, h, .9 * ok);
        }`),
      fog: P('fog', NOISE + DEPTH + /* glsl */`
        uniform sampler2D tScene, tVol; uniform vec2 uPx;
        void main(){
          float z = linZ(texelFetch(tDepth, ivec2(gl_FragCoord.xy), 0).r); vec4 s = vec4(0.); float w = 0.;
          for (int i = 0; i < 4; i++) { vec2 uv = vUv + (vec2(i & 1, i >> 1) * 2. - 1.) * uPx * .9; float zz = linZ(texture(tDepth, uv).r), k = 1. / (.02 + abs(zz - z) / z); s += texture(tVol, uv) * k; w += k; }
          s /= w; o = vec4(texelFetch(tScene, ivec2(gl_FragCoord.xy), 0).rgb * s.a + s.rgb, z);
        }`),
      taa: P('taa', NOISE + DEPTH + /* glsl */`
        uniform sampler2D tIn, tAux, tHist, tExp; uniform vec2 uPx, uJit; uniform float uReset;
        vec3 Y(vec3 c){ return vec3(dot(c, vec3(.25,.5,.25)), dot(c, vec3(.5,0.,-.5)), dot(c, vec3(-.25,.5,-.25))); }
        vec3 R(vec3 c){ return vec3(c.x+c.y-c.z, c.x+c.z, c.x-c.y-c.z); }
        float E; vec3 tm(vec3 c){ c *= E; return c / (1. + max(c.r, max(c.g, c.b))); } vec3 it(vec3 c){ return c / max(1e-3, 1. - max(c.r, max(c.g, c.b))) / E; }
        vec3 cat(sampler2D t, vec2 uv){
          vec2 sz = 1. / uPx, p = uv * sz, c = floor(p - .5) + .5, f = p - c, w0 = f*(-.5+f*(1.-.5*f)), w1 = 1.+f*f*(-2.5+1.5*f), w2 = f*(.5+f*(2.-1.5*f)), w3 = f*f*(-.5+.5*f), w12 = w1+w2;
          vec2 t0 = (c-1.)*uPx, t3 = (c+2.)*uPx, t12 = (c+w2/w12)*uPx; vec3 s = texture(t, vec2(t12.x,t0.y)).rgb*w12.x*w0.y + texture(t, vec2(t0.x,t12.y)).rgb*w0.x*w12.y + texture(t, t12).rgb*w12.x*w12.y + texture(t, vec2(t3.x,t12.y)).rgb*w3.x*w12.y + texture(t, vec2(t12.x,t3.y)).rgb*w12.x*w3.y;
          return max(vec3(0.), s / (w12.x*w0.y + w0.x*w12.y + w12.x*w12.y + w3.x*w12.y + w12.x*w3.y));
        }
        void main(){
          E = max(texture(tExp, vec2(.5)).r, 1e-3); ivec2 p = ivec2(gl_FragCoord.xy), lim = textureSize(tIn, 0) - 1; vec3 m1 = vec3(0.), m2 = vec3(0.), cur = vec3(0.); float w = 0., best = 2.; ivec2 bp = p;
          for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { ivec2 q = clamp(p + ivec2(x, y), ivec2(0), lim); vec3 c = Y(tm(texelFetch(tIn, q, 0).rgb)); m1 += c; m2 += c*c; vec2 f = vec2(x, y) - uJit; float k = exp(-2.29 * dot(f, f)); cur += c * k; w += k; float d = texelFetch(tDepth, q, 0).r; if (d < best) { best = d; bp = q; } }
          cur /= w; m1 /= 9.; vec3 sg = sqrt(max(vec3(0.), m2 / 9. - m1*m1));
          vec2 vel = texelFetch(tAux, bp, 0).xy, pu = vUv - vel; float sp = length(vel / uPx);
          vec3 h = Y(tm(cat(tHist, pu))), e = sg * mix(2.1, 1., sat(sp * .06)) + 1e-4, dl = h - m1; float k = max(abs(dl.x / e.x), max(abs(dl.y / e.y), abs(dl.z / e.z))); if (k > 1.) h = m1 + dl / k;
          float a = pu.x < 0. || pu.y < 0. || pu.x > 1. || pu.y > 1. ? 1. : mix(.055, .13, sat(sp * .03)); a = max(a, uReset);
          // what something near was hiding a frame ago has no history (its alpha: how far away it was)
          float was = texture(tHist, pu).a; for (int i = 0; i < 4; i++) was = max(was, texture(tHist, pu + (vec2(i & 1, i >> 1) * 2. - 1.) * uPx).a); a = max(a, smoothstep(.75, .5, was / linZ(best)));
          o = vec4(it(clamp(R(mix(h, cur, a)), 0., .9985)), linZ(texelFetch(tDepth, p, 0).r));
        }`),
      half: P('half', NOISE + DEPTH + /* glsl */`
        uniform sampler2D tIn; uniform vec2 uPx; uniform float uK, uS, uMaxC;
        float coc(float z){ return clamp(uK * (z - uS) / z, -uMaxC, uMaxC); }
        void main(){ vec3 c = vec3(0.); float w = 0., n = 1e3, m = 0.; for (int i = 0; i < 4; i++) { vec2 uv = vUv + (vec2(i & 1, i >> 1) - .5) * uPx; vec3 s = texture(tIn, uv).rgb; float z = linZ(texture(tDepth, uv).r), q = coc(z), k = 1. / (1. + max(s.r, max(s.g, s.b)) * .02); c += s * k; w += k; m += q; n = min(n, q); } o = vec4(c / w, n < 0. ? n : m * .25); }`),
      dof: P('dof', NOISE + /* glsl */`
        uniform sampler2D tHalf; uniform vec2 uPx; uniform float uMaxC, uFrame, uAsp; uniform vec3 uBlades;
        void main(){
          vec4 c0 = texture(tHalf, vUv); float cc = abs(c0.a), R = uMaxC; vec3 col = c0.rgb; float tot = 1., near = 0.; float rad = .7, a = ign(gl_FragCoord.xy + 5.588238 * mod(uFrame, 32.)) * 6.283;
          for (int i = 0; i < 96; i++) {
            if (rad >= R) break; a += 2.39996323;
            float seg = 6.283185 / uBlades.x, th = mod(a - uBlades.y, seg) - seg * .5, sh = mix(1., cos(seg * .5) / cos(th), uBlades.z);     // the iris: blades, their rotation, how straight
            vec2 of = vec2(cos(a) * uAsp, sin(a)) * rad * sh; vec4 s = textureLod(tHalf, vUv + of * uPx, 0.); float ss = abs(s.a);
            if (s.a > c0.a) ss = clamp(ss, 0., max(cc, .01) * 2.);
            if (s.a < 0.) near += smoothstep(rad - .7, rad + .7, abs(s.a));
            float m = smoothstep(rad - .7, rad + .7, ss); col += mix(col / tot, s.rgb, m); tot += 1.; rad += .92 / rad * 1.35;
          }
          o = vec4(col / tot, max(smoothstep(.35, 1.1, cc), sat(near / tot * 2.6)));
        }`),
      dofc: P('dofc', `uniform sampler2D tIn, tDof; uniform vec2 uPx; uniform float uSoft; void main(){ vec4 b = texture(tDof, vUv);
          if (uSoft > .5 && b.a > .02) { vec4 q = vec4(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec4 t = texture(tDof, vUv + vec2(x, y) * 2. * uPx); q += vec4(t.rgb * t.a, t.a); } b = vec4(q.rgb / max(q.a, 1e-4), min(b.a, q.a / 4.)); }      // lamps at night: what the few rays leave uneven at the edges of their discs is spread over its neighbours
          o = vec4(mix(texture(tIn, vUv).rgb, b.rgb, b.a), 1.); }`),
      tile0: P('tile0', /* glsl */`uniform sampler2D tAux; uniform float uShut; uniform vec2 uPx; void main(){ vec2 b = vec2(0.); float m = 0.; for (int y = 0; y < 5; y++) for (int x = 0; x < 5; x++) { vec2 q = texture(tAux, vUv + (vec2(x, y) - 2.) * 4. * uPx).xy * uShut / uPx; float l = dot(q, q); if (l > m) { m = l; b = q; } } float l = sqrt(m); o = vec4(l > 60. ? b * 60. / l : b, 0., 1.); }`),
      tile1: P('tile1', `uniform sampler2D tTile; void main(){ ivec2 p = ivec2(gl_FragCoord.xy), L = textureSize(tTile, 0) - 1; vec2 b = vec2(0.); float m = -1.; for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 q = texelFetch(tTile, clamp(p + ivec2(x, y), ivec2(0), L), 0).xy; float l = dot(q, q); if (l > m) { m = l; b = q; } } o = vec4(b, 0., 1.); }`),
      mb: P('mb', NOISE + DEPTH + /* glsl */`
        uniform sampler2D tIn, tAux, tTile; uniform vec2 uPx; uniform float uShut, uFrame;
        void main(){
          vec3 c = texture(tIn, vUv).rgb; vec2 vm = texture(tTile, vUv + (vec2(ign(gl_FragCoord.xy), ign(gl_FragCoord.yx + 9.)) - .5) * 16. * uPx).xy; float lm = length(vm); if (lm < .8) { o = vec4(c, 1.); return; }
          vec2 v0 = texture(tAux, vUv).xy * uShut / uPx; float l0 = max(length(v0), .5), z0 = linZ(texture(tDepth, vUv).r), j = ign(gl_FragCoord.xy + 5.588238 * mod(uFrame, 32.)) - .5; const int N = 14; float w = 1. / l0 * 1.2; vec3 s = c * w;
          for (int i = 0; i < N; i++) {
            float t = (float(i) + .5 + j) / float(N) * 2. - 1.; t *= .5; vec2 d = (i & 1) == 0 ? vm : (l0 > 2. ? v0 : vm); vec2 of = d * t, uv = vUv + of * uPx; float dist = length(of);
            vec2 vs = texture(tAux, uv).xy * uShut / uPx; float ls = max(length(vs), .5), zs = linZ(texture(tDepth, uv).r), rel = (zs - z0) / min(zs, z0) * 8.;
            float fg = sat(.5 - rel), bg = sat(.5 + rel), k = fg * sat(1.5 - dist * 2. / ls) + bg * sat(1.5 - dist * 2. / l0) + sat(2. - dist * 2. / ls) * sat(2. - dist * 2. / l0) * 1.5; k /= max(1., min(ls, l0) * .1) * 1.; s += texture(tIn, uv).rgb * k; w += k;
          }
          o = vec4(s / w, 1.);
        }`),
      down: P('down', /* glsl */`uniform sampler2D tIn; uniform vec2 uPx; uniform float uFlat; void main(){ vec3 s = vec3(0.); float w = 0.; for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec3 c = texture(tIn, vUv + vec2(x, y) * uPx * 1.35).rgb; float k = (x == 0 ? 2. : 1.) * (y == 0 ? 2. : 1.); if (uFlat > .5) k /= 1. + max(c.r, max(c.g, c.b)) * .03; s += c * k; w += k; } o = vec4(s / w, 1.); }`),
      up: P('up', /* glsl */`uniform sampler2D tLow, tHigh; uniform vec2 uPx; uniform float uBloomR; void main(){ vec3 s = vec3(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) s += texture(tLow, vUv + vec2(x, y) * uPx).rgb * (x == 0 ? 2. : 1.) * (y == 0 ? 2. : 1.); o = vec4(mix(texture(tHigh, vUv).rgb, s / 16., uBloomR), 1.); }`),
      meter: P('meter', /* glsl */`uniform sampler2D tIn; void main(){ vec3 c = texture(tIn, vUv).rgb; float l = max(1e-5, dot(c, vec3(.2126, .7152, .0722))); vec2 q = (vUv - vec2(.5, .42)) * vec2(1.6, 1.9); float w = .12 + exp(-dot(q, q) * 1.8); o = vec4(clamp(log2(l), -14., 5.5) * w, w, 0., 1.); }`),
      expo: P('expo', /* glsl */`uniform sampler2D tMeter, tHist; uniform float uDt, uReset, uComp, uManual, uSpeed;
        void main(){ vec4 m = textureLod(tMeter, vec2(.5), 7.); float ev = m.r / m.g + 3. ;            // EV100 = log2(L[cd/m2] * 100 / 12.5); L in kcd: + log2(1000)
          ev += 9.96578; float t = uManual > -50. ? uManual : ev - uComp - .45 - .10 * (ev - 12.);              // dark scenes are left a little dark
          float p = texture(tHist, vec2(.5)).g; float k = uReset > .5 ? 1. : 1. - exp(-uDt * uSpeed * (t > p ? 3.2 : 1.6)); float e = mix(p, t, k); o = vec4(1000. / (1.2 * exp2(e)), e, ev, 1.); }`),
      final: P('final', NOISE + /* glsl */`
        uniform sampler2D tIn, tBloom, tFlare, tExp, tDepth; uniform vec4 uLens, uSun; uniform vec2 uPx, uRS, uSensor; uniform float uVig, uGrain, uBloomK, uFlareK, uFade, uDrops, uTime, uFrame, uBars, uSharp, uAsp, uLook, uCosFov; uniform vec3 uBlades; uniform vec2 uNF;
        flat in float vSun;
        vec3 agx(vec3 x){ const mat3 M = mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,.0792237451477643,.0791661274605434,.879142973793104), I = mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,-.0990297440797205,-.0989611768448433,1.15107367264116);
          x = clamp((log2(max(M * x, 1e-10)) + 12.47393) / 16.5, 0., 1.); vec3 a = x*x, b = a*a; x = 15.5*b*a - 40.14*b*x + 31.96*b - 6.868*a*x + .4298*a + .1191*x - .00232;
          vec3 slope = vec3(1.03, 1.0, .97), pw = vec3(1.38); x = pow(max(x * slope, 0.), pw); float l = dot(x, vec3(.2126, .7152, .0722)); x = l + 1.28 * (x - l); return clamp(I * x, 0., 1.); }
        vec2 warp(vec2 uv){ vec2 q = (uv - .5) * vec2(uPx.y / uPx.x, 1.); float r2 = dot(q, q); q *= 1. + uLens.x * r2 + uLens.y * r2 * r2; q /= 1. + uLens.x * .25 * uLens.w + uLens.y * .0625 * uLens.w; uv = q * vec2(uPx.x / uPx.y, 1.) + .5; return uv + uRS * (uv.y - .5); }
        vec3 bright(vec2 uv){ vec2 e = smoothstep(vec2(0.), vec2(.08), uv) * smoothstep(vec2(1.), vec2(.92), uv); return min(texture(tFlare, uv).rgb, vec3(400.)) * e.x * e.y; }
        void main(){
          vec2 uv = warp(vUv), c = uv - .5; float drop = 0.;
          // rain on the front element; below 0 on the windscreen: only what is seen through it
          float drops = uDrops; if (drops < 0.) { float dz = texture(tDepth, uv).r; drops = uNF.x * uNF.y / (uNF.y - dz * (uNF.y - uNF.x)) > 1.3 ? -drops : 0.; }
          if (drops > .01) { for (int k = 0; k < 3; k++) { float s = 9. + 13. * float(k); vec2 g = uv * vec2(uPx.y / uPx.x, 1.) * s, id = floor(g), f = fract(g) - .5; vec3 h = hash32(id + 91.7 * float(k)); float age = fract(h.x * 7. + uTime * (.05 + .11 * h.y)); vec2 p = (h.yz - .5) * .6; p.y -= age * age * .25; vec2 q = f - p; q.y *= .8; float r = (.05 + .22 * h.x * h.x) * smoothstep(1., .75, age) * step(h.z, drops), l = length(q); if (l < r) { vec2 n = q / r; uv -= n * (1. - sqrt(max(0., 1. - dot(n, n) * .92))) * .11 * vec2(uPx.x / uPx.y, 1.); drop = max(drop, smoothstep(r, r * .7, l)); } } }
          float ca = uLens.z; vec3 col; vec2 d = c * dot(c, c) * ca;
          col.r = texture(tIn, uv - d).r; col.g = texture(tIn, uv).g; col.b = texture(tIn, uv + d).b;
          if (drop > 0.) col = mix(col, texture(tFlare, uv).rgb, drop * .55);
          else { vec3 n4 = (texture(tIn, uv + vec2(uPx.x, 0.)).rgb + texture(tIn, uv - vec2(uPx.x, 0.)).rgb + texture(tIn, uv + vec2(0., uPx.y)).rgb + texture(tIn, uv - vec2(0., uPx.y)).rgb) * .25; vec3 dlt = (col - n4) * uSharp; col = max(col + clamp(dlt, -col * .35, col * .35), 0.); }
          vec3 bl = texture(tBloom, uv).rgb; col = mix(col, bl, uBloomK);
          float E = texture(tExp, vec2(.5)).r;
          // ghosts between the lens elements, and the star the iris makes of the sun
          vec3 gh = vec3(0.); vec2 m = 1. - uv; for (int i = 0; i < 5; i++) { float k = float[5](-.62, -.28, .36, .85, 1.5)[i]; vec2 g = (m - .5) * k + .5; vec3 tint = vec3[5](vec3(.5,.8,1.), vec3(1.,.55,.3), vec3(.35,1.,.6), vec3(.5,.5,1.), vec3(1.,.7,.4))[i]; gh += bright(g) * tint * float[5](.5, .8, .6, .35, .3)[i]; }
          vec2 hv = normalize((.5 - uv) * vec2(uPx.y / uPx.x, 1.)) * .42; gh += bright(uv + hv * vec2(uPx.x / uPx.y, 1.)) * vec3(.9, .5, 1.) * .22;
          col += gh * .0016 * uFlareK;
          if (vSun > 0.) { vec2 q = (uv - uSun.xy) * vec2(uPx.y / uPx.x, 1.); float r = length(q) + 1e-4, a = atan(q.y, q.x) - uBlades.y, nb = uBlades.x * (mod(uBlades.x, 2.) > .5 ? 1. : .5); float st = pow(abs(cos(a * nb)), 90.) * .7 + pow(abs(cos(a * nb + .13 * sin(a * 3.))), 700.); col += uSunC() * vSun * uFlareK * (st * exp(-r * 9.) * .010 / (r + .02) + .0026 * exp(-r * 3.2)); }
          col *= E;
          vec2 vq = c * uSensor; float cs = 1. / (1. + dot(vq, vq)); col *= mix(1., cs * cs, uVig);          // cos^4 falloff
          col *= mix(vec3(1.), vec3(1.085, 1., .87), uLook);
          col = agx(col);
          float l = dot(col, vec3(.3, .6, .1)); col = mix(col, col * mix(vec3(.93, 1.0, 1.05), vec3(1.05, 1., .93), smoothstep(.12, .8, l)), uLook * .7);
          float g = hash12(gl_FragCoord.xy + 71. * fract(uFrame * .137)) + hash12(gl_FragCoord.yx * 1.31 + 37. * fract(uFrame * .271)) - 1.; col += g * uGrain * (.55 + 1.5 * l * (1. - l)) * vec3(1., .94, 1.08);
          col *= uFade; if (uBars > 0.) col *= step(uBars, vUv.y) * step(vUv.y, 1. - uBars);
          o = vec4(col + (hash12(gl_FragCoord.xy + uFrame) - .5) / 255., 1.);
        }`.replace('uSunC()', 'uSun.www').replace('uniform vec4 uLens, uSun;', 'uniform vec4 uLens, uSun;'), /* glsl */`
        precision highp float; uniform sampler2D tDepth; uniform vec4 uSun; uniform vec2 uPx; out vec2 vUv; flat out float vSun;
        void main(){ vUv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); vSun = 0.; if (uSun.z > 0.) { for (int i = 0; i < 24; i++) { float a = float(i) * 2.4, r = sqrt(float(i) / 24.) * .008; vec2 q = uSun.xy + r * vec2(cos(a) * uPx.x / uPx.y, sin(a)); if (q.x > 0. && q.y > 0. && q.x < 1. && q.y < 1.) vSun += step(1., texture(tDepth, q).r) / 24.; } } }`),
    };
    this.n = 0; this.reset = true;
  }

  setSize(w, h) {
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h; const c = (x) => Math.max(1, Math.ceil(x));
    this.scene.setSize(w, h); this.fogged.setSize(w, h); this.hist.forEach((t) => t.setSize(w, h)); this.full.setSize(w, h); this.full2.setSize(w, h);
    for (const t of [...this.ao, this.aob, ...this.vol, this.half, this.dof]) t.setSize(c(w / 2), c(h / 2));
    this.tile.forEach((t) => t.setSize(c(w / 20), c(h / 20)));
    this.down.forEach((t, i) => t.setSize(c(w / 2 ** (i + 1)), c(h / 2 ** (i + 1)))); this.upc.forEach((t, i) => t.setSize(c(w / 2 ** (i + 1)), c(h / 2 ** (i + 1))));
    this.reset = true;
  }
  pass(m, target) { this.quad.material = this.m[m]; this.r.setRenderTarget(target); this.r.render(this.qs, this.cam); }

  /** cam: the view's camera (unjittered matrices in F); lens: src/camera/lens.js frame(). Draws to target (null: canvas). */
  run(cam, lens, dt, target = null) {
    const U = this.U, S = this.scene, a = this.n & 1, b = 1 - a, px = U.uPx.value; this.n++;
    U.uReset.value = this.reset ? 1 : 0; U.uDt.value = dt;
    U.tScene.value = S.textures[0]; U.tAux.value = S.textures[1]; U.tDepth.value = S.depthTexture;
    U.uInvVP.value.copy(F.uVP.value).invert(); U.uNF.value.set(cam.near, cam.far);
    const e = cam.projectionMatrix.elements; U.uProj.value.set(e[0], e[5]);
    // occlusion: read by the next frame's lighting
    U.tHist.value = this.ao[a].texture; this.pass('ao', this.ao[b]); U.tIn.value = this.ao[b].texture; px.set(2 / this.w, 2 / this.h); this.pass('aob', this.aob); F.tAO.value = this.aob.texture; F.uAOOn.value = 1;
    U.tVolPrev.value = this.vol[a].texture; this.pass('vol', this.vol[b]);
    px.set(1 / this.w, 1 / this.h); U.tVol.value = this.vol[b].texture; this.pass('fog', this.fogged);
    U.tIn.value = this.fogged.texture; U.tHist.value = this.hist[a].texture; U.tExp.value = this.exp[a].texture; this.pass('taa', this.hist[b]);
    let img = this.hist[b].texture; this.last = img;
    // ---- metering
    U.tIn.value = this.fogged.texture; this.pass('meter', this.meter); U.tMeter.value = this.meter.texture; U.tHist.value = this.exp[a].texture;
    U.uComp.value = lens.comp; U.uManual.value = lens.manualEV ?? -99; U.uSpeed.value = lens.meterSpeed ?? 1; this.pass('expo', this.exp[b]); U.tExp.value = this.exp[b].texture;
    // ---- defocus: K = full-size blur radius in half-size pixels at infinity
    const K = lens.cocK * this.h / 4;
    if (K > 0.35) {
      U.uK.value = K; U.uS.value = lens.focus; U.uMaxC.value = Math.min(22, Math.max(3, K * 1.2, K * (lens.focus / Math.max(lens.nearest, 0.3) - 1))); U.uBlades.value.set(lens.blades, 0.3, lens.straight); U.uAsp.value = lens.squeeze || 1;
      U.tIn.value = img; this.pass('half', this.half); px.set(2 / this.w, 2 / this.h); U.tHalf.value = this.half.texture; this.pass('dof', this.dof);
      px.set(1 / this.w, 1 / this.h); U.tDof.value = this.dof.texture; this.pass('dofc', this.full); img = this.full.texture;
    }
    // ---- motion blur over the shutter time
    if (lens.shutter > 0 && !this.reset) {
      U.uShut.value = Math.min(4, lens.shutter / Math.max(dt, 1 / 240)); this.pass('tile0', this.tile[0]); U.tTile.value = this.tile[0].texture; this.pass('tile1', this.tile[1]); U.tTile.value = this.tile[1].texture;
      U.tIn.value = img; this.pass('mb', this.full2); img = this.full2.texture;
    }
    // ---- glare
    let src = img; for (let i = 0; i < 7; i++) { const q = this.down[i]; U.tIn.value = src; px.set(2 ** i / this.w, 2 ** i / this.h); U.uFlat.value = i === 0 ? 1 : 0; this.pass('down', q); src = q.texture; }
    U.uBloomR.value = 0.72; let low = this.down[6].texture;
    for (let i = 5; i >= 0; i--) { px.set(2 ** (i + 2) / this.w, 2 ** (i + 2) / this.h); U.tLow.value = low; U.tHigh.value = this.down[i].texture; this.pass('up', this.upc[i]); low = this.upc[i].texture; }
    px.set(1 / this.w, 1 / this.h); U.tIn.value = img; U.tBloom.value = low; U.tFlare.value = this.upc[2].texture;
    U.uLens.value.set(lens.k1, lens.k2, lens.ca, lens.fit ?? 1); U.uVig.value = lens.vignette; U.uGrain.value = lens.grain; U.uRS.value.copy(lens.rolling); U.uBloomK.value = lens.bloom; U.uFlareK.value = lens.flare; U.uFade.value = lens.fade; U.uDrops.value = lens.drops; U.uBars.value = lens.bars; U.uLook.value = lens.look; U.uSharp.value = lens.sharp;
    U.uSensor.value.set(2 / e[0], 2 / e[5]);
    const q = new V4(F.uSunDir.value.x * 2000 + F.uCam.value.x, F.uSunDir.value.y * 2000 + F.uCam.value.y, F.uSunDir.value.z * 2000 + F.uCam.value.z, 1).applyMatrix4(F.uVP.value);
    U.uSun.value.set(q.x / q.w * 0.5 + 0.5, q.y / q.w * 0.5 + 0.5, q.w > 0 && F.uSunE.value.y > 0.01 ? 1 : 0, F.uSunE.value.y * 0.9);
    this.pass('final', target);
    this.reset = false; this.r.setRenderTarget(null);
  }
  /** The metered exposure value, read back now and then without stalling. */
  async readEV() { const t = this.exp[this.n & 1], buf = new Uint16Array(4); try { await this.r.readRenderTargetPixelsAsync(t, 0, 0, 1, 1, buf); return THREE.DataUtils.fromHalfFloat(buf[1]); } catch (e) { return null; } }
}

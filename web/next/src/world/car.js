// The car: a body carved out of a signed distance function (own design, no maker's), glass you can see through, a cabin,
// wheels that hang on their hubs. All sizes in metres. Axes: x forward, y up, z right; origin under the middle of the
// wheelbase on the road at rest. The pose comes from the vehicle model: the body on its springs, each wheel on its hub.
import * as THREE from 'three';
import { F, makeMaterial, rollPrev, trackPrev } from '../engine/core.js';
import { NMAP } from './plants.js';
import { box, capsule, cylZ, meshSDF, smax, smin } from './mesher.js';

/** Shape parameters: the hatchback, and a boxy kei wagon for the traffic. */
export const SHAPES = {
  hatch: { xf: 2.18, xr: -2.12, W: 0.895, H: 1.485, belt: 0.985, bs: 0.018, hx: 0.92, hd: 0.055, hc: 0.095, wx: 1.10, ws: 1.72, rx: -2.02, rs: 0.62, gw: 0.795, gs: 0.30, gc: 0.42, rl: -0.2, rf: 0.17, rb: 0.036, ax: [1.35, -1.35], R: 0.318, arch: 0.372, by: 0.175, track: 0.78, bx: -0.30, dx: 0.80, plan: 0.20 },
  kei: { xf: 1.66, xr: -1.68, W: 0.735, H: 1.76, belt: 1.02, bs: 0.0, hx: 0.94, hd: 0.10, hc: 0.30, wx: 1.12, ws: 0.92, rx: -1.62, rs: 0.13, gw: 0.70, gs: 0.13, gc: 0.05, rl: -0.3, rf: 0.07, rb: 0.012, ax: [1.24, -1.24], R: 0.275, arch: 0.33, by: 0.165, track: 0.655, bx: -0.10, dx: 0.88, plan: 0.10 },
};
const sq = (x) => x * x;
export function carField(C) {
  const roof = (x) => C.H - (x > C.rl ? C.rf : C.rb) * sq(x - C.rl), ws = (y) => C.wx - (y - 0.98) * C.ws, rg = (y) => C.rx + (y - 0.98) * C.rs, gw = (x, y) => (C.gw - (y - 0.98) * C.gs - C.gc * sq(Math.max(0, y - 0.98)) * (y > 0.98 ? 1 : 0)) * (1 - 0.045 * sq((x + 0.3) / 1.6));
  const top = (x) => { const u = x - C.hx; return C.belt - C.bs * Math.min(x, C.hx) - (u > 0 ? C.hd * u + C.hc * u * u : 0); };
  const cl = 1 / Math.sqrt(1 + C.ws * C.ws), cr = 1 / Math.sqrt(1 + C.rs * C.rs);
  const lower = (x, y, z) => {
    const az = Math.abs(z), t = top(x) - 0.042 * sq(az / C.W) + (x > C.hx ? 0.016 * Math.exp(-sq((az - 0.60) / 0.12)) * Math.min(1, (x - C.hx) * 3) : 0);
    // section: widest at 0.60, tumblehome above a crease, tucked under at the sill
    const cy = 0.80 - 0.012 * x; let hw = C.W * (1 - 0.030 * sq(x / 1.9) * sq(x / 1.9)) - 0.20 * sq(Math.max(0, y - cy)) - 0.085 * Math.max(0, y - cy) - 0.13 * sq(Math.max(0, 0.50 - y)) * 2.2;
    if (Math.abs(x) < 1.25) hw -= 0.022 * Math.exp(-sq((y - 0.44 - 0.05 * x) / 0.10)) * (1 - sq(sq(x / 1.25)));               // the hollow above the sill
    for (const a of C.ax) { const r = Math.hypot(x - a, y - C.R); hw += 0.020 * Math.exp(-sq((r - C.arch) / 0.075)) * (y < 0.8 ? 1 : Math.exp(-sq((y - 0.8) / 0.07))); }
    const side = (az - hw) * 0.97, p6 = sq(az / C.W), xf = C.xf - C.plan * 0.75 * p6 - C.plan * 0.7 * p6 * p6 - 0.42 * sq(Math.max(0, y - 0.55)) - 0.30 * sq(Math.max(0, 0.44 - y)) * 2, xr = C.xr + C.plan * 0.5 * p6 + C.plan * 0.45 * p6 * p6 + 0.35 * sq(Math.max(0, y - 0.72)) + 0.42 * sq(Math.max(0, 0.42 - y)) * 1.6;
    let d = smax(side, (y - t) * 0.985, 0.10); d = smax(d, (x - xf) * 0.95, 0.16); d = smax(d, (xr - x) * 0.95, 0.16); return smax(d, C.by - y + 0.012 * Math.abs(x) * 0, 0.06);
  };
  const cabin = (x, y, z, o = 0) => { const az = Math.abs(z); let d = smax((az - gw(x, y)) * 0.95 + o, (y - roof(x) + 0.055 * sq(az / 0.62)) + o, 0.10); d = smax(d, (x - ws(y) + 0.13 * sq(az)) * cl + o, 0.075); d = smax(d, (rg(y) + 0.10 * sq(az) - x) * cr + o, 0.085); return Math.max(d, 0.80 - y); };
  const outer = (x, y, z) => smin(lower(x, y, z), cabin(x, y, z), 0.055);
  const f = (x, y, z) => {
    const az = Math.abs(z); let d = outer(x, y, z);
    if (d > 0.35) return d;
    // hollow cabin
    const room = Math.min(cabin(x, y, z, 0.042), Math.max(box(x + 0.32, y - 0.72, z, 1.26, 0.33, C.gw - 0.045, 0.08), -1)); d = smax(d, -room, 0.012);
    for (const a of C.ax) { const r = Math.hypot(x - a, y - C.R); d = smax(d, -Math.max(r - C.arch, C.track - 0.17 - az, y - 0.80), 0.014); }
    // mouth, air curtains, plate recess
    d = smax(d, -box(x - C.xf, y - 0.335, z, 0.16 - 0.05 * sq(az / 0.6), 0.062, 0.52, 0.03), 0.026);
    d = smax(d, -box(x - C.xf + 0.14, y - 0.40, az - C.W * 0.80, 0.13, 0.085, 0.018, 0.012), 0.01);
    d = smax(d, -box(x - C.xr, y - 0.60, z, 0.035, 0.085, 0.20, 0.02), 0.01);
    // rear diffuser
    d = smax(d, -box(x - C.xr, y - 0.20, z, 0.20, 0.06, 0.45, 0.02), 0.012);
    // spoiler lip over the rear glass
    d = smin(d, box(x - (C.rx + 0.40 * C.rs) + 0.03, y - roof(C.rx + 0.4 * C.rs) + 0.028 + 0.055 * sq(az / 0.62), z, 0.10, 0.012, C.gw * 0.70, 0.011), 0.02);
    // mirrors
    const mx = C.wx - 0.30, my = C.belt + 0.045, mz = C.W + 0.075; let m = box(x - mx, y - my, az - mz, 0.055, 0.058, 0.095, 0.045); m = smin(m, capsule(x, y, az, [mx + 0.01, my - 0.06, C.gw - 0.02], [mx, my - 0.035, mz - 0.03], 0.016), 0.03); d = smin(d, m, 0.015);
    return d;
  };
  return { f, outer, roof, ws, rg, gw, top };
}
const U = (C) => ({ uA: { value: new THREE.Vector4(C.H, C.rl, C.rf, C.rb) }, uB: { value: new THREE.Vector4(C.wx, C.ws, C.rx, C.rs) }, uC: { value: new THREE.Vector4(C.gw, C.gs, C.gc, C.belt) }, uD: { value: new THREE.Vector4(C.xf, C.xr, C.W, C.arch) }, uE: { value: new THREE.Vector4(C.ax[0], C.ax[1], C.R, C.track) }, uG: { value: new THREE.Vector4(C.bx, C.dx, C.hx, C.bs) } });
/** The regions of the body in its own coordinates: where the glass, trims, gaps and lamps are. */
const REGION = /* glsl */`
uniform vec4 uA, uB, uC, uD, uE, uG;
float roofY(float x){ return uA.x - (x > uA.y ? uA.z : uA.w) * (x - uA.y) * (x - uA.y); }
float gwAt(float x, float y){ float t = max(0., y - .98); return (uC.x - (y - .98) * uC.y - uC.z * t * t) * (1. - .045 * (x + .3) * (x + .3) / 2.56); }
float topY(float x){ return uC.w - uG.w * min(x, uG.z); }
/** signed distance (m) into the windows: < 0 inside. kind: 1 side, 2 windscreen, 3 rear */
float glassD(vec3 L, vec3 n, out float kind){
  float az = abs(L.z), wsx = uB.x - (L.y - .98) * uB.y - .13 * az * az, rgx = uB.z + (L.y - .98) * uB.w + .10 * az * az; kind = 0.;
  float side = max(max(topY(L.x) + .030 - L.y, L.y - roofY(L.x) + .088), max(L.x - wsx + .13 + .02 * step(1., uB.y), rgx + .20 - L.x)); side = max(side, .030 - abs(L.x - uG.x + .05 * (L.y - .98))); side = side + .03 * smoothstep(-.03, 0., side);
  float g = gwAt(L.x, L.y), wd = max(max(az - g + .062, L.y - roofY(L.x) + .085), topY(uB.x) + .012 - L.y), rd = max(max(az - g + .085, L.y - roofY(L.x) + .095), topY(uB.z) + .065 - L.y);
  float ds = abs(az - g), dw = abs(L.x - wsx) / sqrt(1. + uB.y * uB.y), dr = abs(L.x - rgx) / sqrt(1. + uB.w * uB.w), m = min(ds, min(dw, dr));
  if (L.y < topY(L.x) - .02) return 1.;
  if (m == dw) { kind = 2.; return wd; } if (m == dr) { kind = 3.; return rd; } if (m == ds) { kind = 1.; return side; } return 1.;
}
float ln(float d, float w){ float a = fwidth(d) * .8 + 1e-4; return (1. - smoothstep(w - a, w + a, abs(d))) * min(1., w / a * 1.4); }
`;
const LOCAL = { vertPars: 'in vec2 aInfo; out vec2 vInfo; out vec3 vL, vNL;', vertLocal: 'vInfo = aInfo; vL = P; vNL = N;' };
const FL = 'in vec2 vInfo; in vec3 vL, vNL;';
export const PAINTS = { red: [[0.30, 0.006, 0.010], 0.72], white: [[0.70, 0.70, 0.68], 0.0], silver: [[0.42, 0.43, 0.44], 0.75], navy: [[0.012, 0.028, 0.075], 0.55], green: [[0.022, 0.060, 0.042], 0.55], black: [[0.010, 0.010, 0.012], 0.4], beige: [[0.45, 0.38, 0.27], 0.1], blue: [[0.05, 0.16, 0.30], 0.5] };

function bodyMaterial(C, paint) {
  return makeMaterial({
    name: 'paint', dynamic: true, noUv: true, sunTaps: 20, uniforms: { ...U(C), uPaint: { value: new THREE.Vector3(...paint[0]) }, uMetal: { value: paint[1] }, uBrake: { value: 0 }, uLights: { value: 1 }, uInd: { value: new THREE.Vector2() }, uDirt: { value: 0.35 } },
    ...LOCAL, fragPars: FL + REGION + 'uniform vec3 uPaint; uniform float uMetal, uBrake, uLights, uDirt; uniform vec2 uInd;',
    alpha: /* glsl */`{ float k; if (vL.y > uC.w - .06 && abs(vL.z) < uD.z) { float gd = glassD(vL, vNL, k); if (gd < 0.) alpha = 0.; } }`,
    frag: /* glsl */`
      vec3 L = vL, nl = normalize(vNL); float az = abs(L.z), inner = vInfo.y, kind; float gd = L.y > uC.w - .08 && az < uD.z ? glassD(L, nl, kind) : 1.;
      s.Ng = N; s.ao = vInfo.x;
      if (inner > .5) { s.albedo = L.y > uC.w + .18 ? vec3(.20, .19, .175) : vec3(.030, .030, .032); s.rough = .85; s.ao *= .7; s.envK = .3; }          // cabin lining
      else {
        float under = smoothstep(-.35, -.7, nl.y) * smoothstep(.45, .3, L.y), ra = min(length(L.xy - vec2(uE.x, uE.z)), length(L.xy - vec2(uE.y, uE.z)));
        float liner = step(ra, uD.w + .004) * step(az, uD.z - .012 + .03 * step(ra, uD.w - .004)) * step(L.y, .8); float clad = max(smoothstep(.270, .262, L.y + .012 * smoothstep(1.0, 1.3, abs(L.x))), step(ra, uD.w + .026) * step(.6, az) * step(L.y, uE.z + uD.w + .03));
        bool front = L.x > uE.x + .30, rear = L.x < uE.y - .28;
        // paint: flakes under a clear coat
        vec3 fl = hash32(floor(L.xy * 900.) + floor(L.zx * 900.) * 1.37) - .5; float far = smoothstep(6., 2., distance(uCam, vW)); s.albedo = uPaint * (1. - .15 * uMetal); s.metal = uMetal * .85; s.rough = mix(.45, .36, uMetal); s.N = normalize(N + fl * .10 * uMetal * far); s.coat = 1.; s.coatRough = .014; s.f0 = .04;
        // shut lines
        float gap = 0., sideMask = step(.55, az) * step(abs(nl.y), .72) * step(.27, L.y);
        if (az > .5 && L.y > .27) {
          float yb = L.y - .285, d1 = L.x - (uG.y + .10 * smoothstep(.95, .3, L.y)), d2 = L.x - uG.x, rr = length(L.xy - vec2(uE.y, uE.z)) - (uD.w + .095), d3 = L.y < uE.z + .30 ? rr : L.x - (uE.y + .26 - .10 * smoothstep(.6, 1.0, L.y)); float in1 = step(L.x, uG.y + .12) * step(uE.y + .02, L.x);
          float upk = step(L.y, topY(L.x) + .02);
          gap = max(gap, ln(d1, .0021) * upk); gap = max(gap, ln(d2, .0021) * upk); if (L.x < uG.x && rr > -.004) gap = max(gap, ln(d3, .0021) * upk); if (in1 > .5 && rr > 0.) gap = max(gap, ln(yb, .0021));
          for (int i = 0; i < 2; i++) { vec2 h = L.xy - vec2(i == 0 ? uG.x + .16 : uE.y + .40, uC.w - .135); float hd = length(max(abs(h) - vec2(.085, .006), 0.)) - .008; gap = max(gap, ln(hd, .0012) * .8); }      // flush door handles
          if (L.z < 0.) { vec2 q = abs(L.xy - vec2(uE.y - .10, uC.w - .19)) - .055; gap = max(gap, ln(length(max(q, 0.)) - .02, .0015)); }      // fuel flap
        }
        if (L.y > .74 && L.x > uG.z - .02 && nl.y > .2) { float ha = az - .69 + .05 * smoothstep(1., 2., L.x), hf = L.x - uD.x + .115 + .16 * az * az; gap = max(gap, max(ln(ha, .0022) * step(hf, .003), ln(hf, .0022) * step(ha, .003))); }
        if (front && L.y > .27) gap = max(gap, ln(L.y - .640 + .10 * (L.x - uE.x - .37), .0018) * step(.66, az) * step(L.x, uD.x - .30));
        if (rear) { gap = max(gap, ln(az - .60, .0022) * step(.50, L.y)); gap = max(gap, ln(L.y - .50, .0022) * step(az, .60)); gap = max(gap, ln(L.y - .66, .0018) * step(.60, az) * step(uD.y + .22, L.x)); }
        s.albedo = mix(s.albedo, vec3(.004), gap); s.metal *= 1. - gap; s.coat *= 1. - gap; s.ao *= 1. - .85 * gap;
        // black trims
        bool cabinZone = L.y > uC.w - .08; float frit = cabinZone ? smoothstep(.002, -.002, gd - (kind < 1.5 ? .061 : .032)) * step(.5, kind) : 0.; if (kind > 2.5) frit *= step(L.y, roofY(L.x) - .06);
        float gl = max(frit, step(L.y, .0)); if (gl > 0.) { s.albedo = mix(s.albedo, vec3(.008), gl); s.metal *= 1. - gl; s.coatRough = mix(s.coatRough, .03, gl); s.N = normalize(mix(s.N, N, gl)); }
        float black = max(max(clad, under), liner); vec2 gr = L.zy * vec2(1., 1.);
        if (front) { float mouth = step(abs(L.y - .335), .070) * step(az, .53) * step(L.x, uD.x - .022 - .150 * az * az / .8 - .14 * pow(az / uD.z, 4.)); float slot = step(abs(az - uD.z * .80), .02) * step(abs(L.y - .40), .082) * step(L.x, uD.x - .12); black = max(black, max(mouth, slot)); if (mouth > .5) { vec2 m = fract(L.zy * vec2(28., 60.) + vec2(.5 * mod(floor(L.y * 60.), 2.), 0.)) - .5; s.ao *= .35 + .65 * step(.30, max(abs(m.x) * 1., abs(m.y))); } }
        if (rear) black = max(black, step(L.y, .365));
        if (black > 0.) { float gn = hash12(floor(L.xz * 700.) + floor(L.y * 700.)); s.albedo = mix(s.albedo, vec3(.022) + .010 * gn, black); s.metal *= 1. - black; s.coat *= 1. - black; s.rough = mix(s.rough, .62, black); s.N = normalize(mix(s.N, N, black)); }
        if (max(under, liner) > .5) { s.envK = .25; s.ao *= .55; }
        if (az > uD.z + .005 && L.y > uC.w - .04 && nl.x < -.8 && L.x < uB.x - .33) { s.albedo = vec3(.9); s.metal = 1.; s.rough = .03; s.coat = 0.; s.N = N; }      // mirror glass
        // lamps: a thin light line around the nose with projectors below it, a bar across the tail
        if (front) {
          float yl = .705 - .035 * (az - .3), dy = L.y - yl, on = step(.30, az) * step(L.x, uD.x + .1) * step(nl.y, .85), lens = on * smoothstep(.0255, .0245, abs(dy + .010)), bar = on * smoothstep(.0065, .0055, abs(dy - .004)) * step(.32, az);
          if (lens > .5) { s.albedo = vec3(.012); s.metal = 0.; s.coat = 1.; s.coatRough = .02; float cell = abs(fract(az * 14.) - .5); s.N = N; if (az > .50 && az < .80) { vec2 c = vec2((fract((az - .50) / .10) - .5) * .10, dy + .012); float r = length(c / vec2(1., .62)); if (r < .026) { s.albedo = vec3(.55); s.metal = 1.; s.rough = .15; s.emissive += vec3(1., .96, .88) * 260. * uLights * smoothstep(.024, .006, r); } } }
          s.emissive += bar * vec3(.93, .97, 1.) * (4. + 22. * uLights) * mix(vec3(1.), vec3(1.3, .5, .03), max(step(0., L.z) * uInd.y, step(L.z, 0.) * uInd.x));
          vec2 em = vec2(L.z, L.y - .705); float er = length(em); if (er < .042 && L.x > 1.) { float k = step(.030, er) + step(abs(em.x + .010), .005) * step(abs(em.y), .021) + step(abs(abs(em.y) - (em.x + .008) * 1.1), .0055) * step(-.008, em.x) * step(em.x, .018); if (k > .5) { s.albedo = vec3(.8); s.metal = 1.; s.rough = .16; } }      // a K for KeiSim
        }
        if (rear) {
          float y0 = uC.w - .125, d = L.y - y0, on = step(abs(d), .021), tb = step(abs(d), .0075);
          if (on > .5) { s.albedo = vec3(.05, .002, .002); s.metal = 0.; s.coat = 1.; s.coatRough = .02; s.N = N; float seg = smoothstep(.0, .12, abs(fract(az * 30.) - .5)); s.emissive += vec3(1., .022, .008) * (tb * (1.2 + 3.2 * uLights) + step(.42, az) * uBrake * 34. * (.55 + .45 * seg)); s.emissive += vec3(1., .36, .02) * 26. * step(.62, az) * step(0., d) * (L.z > 0. ? uInd.y : uInd.x); }
          float cb = step(abs(L.y - roofY(L.x) + .035), .008) * step(az, .16) * step(L.x, uB.z + .25); s.emissive += cb * vec3(1., .02, .008) * 30. * uBrake * step(nl.x, -.3);
        }
        // dust thrown up from the road
        float dn = fbm(L.xy * 7. + az * 3.), dust = uDirt * smoothstep(.75, .18, L.y + .25 * dn) * (.4 + .9 * dn) * (.6 + .4 * smoothstep(.8, .4, ra)); s.albedo = mix(s.albedo, vec3(.13, .105, .08), dust * .65); s.metal *= 1. - dust; s.coat *= 1. - .8 * dust; s.rough = mix(s.rough, .8, dust);
      }
      if (uWet > .3 && inner < .5) { vec2 g = (abs(nl.y) > .6 ? L.xz : abs(nl.x) > .6 ? L.zy : L.xy) * 90.; vec2 id = floor(g), f = fract(g) - .5; vec3 h = hash32(id); vec2 o2 = f - (h.xy - .5) * .5; float r = .12 + .26 * h.z * h.z, l = length(o2); if (l < r && h.x < uWet * .8) { vec3 tq = normalize(cross(N, vec3(.31, .5, .8))), bq = cross(N, tq); s.Ng = normalize(N + (tq * o2.x + bq * o2.y) / r * .8); } }`,
  });
}
function glassMaterial(C) {
  return makeMaterial({
    name: 'glass', dynamic: true, noUv: true, transparent: true, uniforms: U(C), ...LOCAL, fragPars: FL + REGION, polygonOffset: 0,
    alpha: `{ float k; if (vL.y < uC.w - .02 || vInfo.y > .5 || glassD(vL, vNL, k) > .004) discard; }`,
    frag: 's.albedo = vec3(0.); s.rough = .02; s.f0 = 0.; s.ao = 1.;', fragEnd: /* glsl */`
      vec3 V = normalize(uCam - vW), Nn = normalize(vN); float nv = abs(dot(Nn, V)); if (dot(Nn, V) < 0.) Nn = -Nn; float Fr = .045 + .955 * pow(1. - nv, 5.), T = .74 * (1. - Fr); float open = canopyOpen(vW); vec3 rr = envRadiance(reflect(-V, Nn), .02) * Fr * (gl_FrontFacing ? 1. : .25);
      float sh = sunShadow(vW, Nn, px, 5); vec3 H = normalize(V + uSunDir); rr += uSunE * sh * min(60., D_GGX(sat(dot(Nn, H)), .004)) * Fr * .25 * step(0., dot(Nn, uSunDir)); float opacity = 1. - T; col = (rr + vec3(.004, .006, .005) * uSH[0]) / opacity;`, side: THREE.DoubleSide,
  });
}

// ---------------------------------------------------------------------- the cabin
function cabinField(C) {
  const seat = (x, y, z) => { let d = box(x, y - 0.40, z, 0.26, 0.085, 0.245, 0.07); const a = 0.36, c = Math.cos(a), s = Math.sin(a), u = x + 0.24, v = y - 0.44, X = u * c + v * s, Y = -u * s + v * c; d = smin(d, box(X, Y - 0.30, z, 0.065, 0.33, 0.235 - 0.06 * Math.max(0, Y - 0.35), 0.06), 0.05); d = smin(d, box(X + 0.01, Y - 0.74, z, 0.045, 0.085, 0.125, 0.045), 0.02); return d; };
  return (x, y, z) => {
    const az = Math.abs(z); let d = Math.min(seat(x + 0.08, y, az - 0.365), seat(x + 0.92, y + 0.0, az - 0.33));
    d = Math.min(d, box(x - 1.13 + 0.13 * sq(az), y - 0.952, z, 0.13, 0.014, C.gw - 0.10, 0.012));      // the cowl under the foot of the windscreen
    // dashboard: a slim shelf with a screen on it, the console between the seats
    const dy = y - 0.895 + 0.05 * sq((x - 0.85) / 0.3); let k = box(x - 0.86, dy, z, 0.30, 0.055, C.gw - 0.055, 0.045); k = smin(k, box(x - 0.86, y - 0.66, z, 0.16, 0.22, C.gw - 0.06, 0.05), 0.05); d = Math.min(d, k);
    d = Math.min(d, box(x - 0.18, y - 0.46, z, 0.52, 0.13, 0.115, 0.04)); d = Math.min(d, box(x + 0.32, y - 0.235, z, 1.27, 0.03, C.gw - 0.05, 0.02));
    const u = x - 0.655, v = y - 1.005; d = Math.min(d, box(u * 0.97 + v * 0.25, -u * 0.25 + v * 0.97, z, 0.012, 0.082, 0.165, 0.010));             // centre screen
    d = Math.min(d, box(x - 0.70, y - 0.985, z - 0.365, 0.03, 0.045, 0.14, 0.02));                                                             // instrument panel
    d = Math.min(d, box(x - 0.44, y - C.H + 0.165, z, 0.018, 0.032, 0.118, 0.018)); d = Math.min(d, capsule(x, y, z, [0.44, C.H - 0.16, 0], [0.50, C.H - 0.07, 0], 0.012));     // rear-view mirror
    d = Math.min(d, box(x + 0.75, y - 0.62, az - (C.gw - 0.030), 0.95, 0.30, 0.016, 0.012)); return d;
  };
}
const cabinMaterial = () => makeMaterial({ name: 'cabin', dynamic: true, noUv: true, uniforms: { uSpeedo: { value: 0 }, uAuto: { value: 1 } }, ...LOCAL, fragPars: FL + 'uniform float uSpeedo, uAuto;', frag: /* glsl */`
  vec3 L = vL, nl = normalize(vNL); s.ao = vInfo.x * .8; s.envK = .35; s.albedo = vec3(.024, .024, .026); s.rough = .8;
  bool seatZ = L.x < .22 && L.y > .28 && abs(L.z) > .1 && abs(L.z) < .64; if (seatZ) { vec2 q = abs(nl.x) > .6 ? L.zy : L.zx; float st = smoothstep(.004, .002, abs(abs(abs(L.z) - .36) - .13)); s.albedo = mix(vec3(.085, .058, .042), vec3(.16, .14, .11), st); s.albedo *= .8 + .3 * vnoise(q * 260.); s.rough = .62; }
  vec2 sc = vec2(L.z, L.y - 1.005); if (nl.x < -.8 && L.x > .62 && L.x < .68 && abs(sc.x) < .155 && abs(sc.y) < .072) { s.albedo = vec3(.006); s.rough = .12; vec2 g = sc / vec2(.155, .072); float road = smoothstep(.02, .0, abs(abs(g.x + .25 + .18 * sin(g.y * 2. + uTime * .3)) - .10)); s.emissive = vec3(.012, .02, .03) + vec3(.10, .34, .42) * road * .6 + vec3(.05, .5, .3) * step(.55, g.x) * step(abs(fract(g.y * 3.) - .5), .12) * .4; }
  vec2 ip = vec2(L.z - .365, L.y - .985); if (nl.x < -.7 && abs(ip.x) < .13 && abs(ip.y) < .036 && L.x < .70) { s.albedo = vec3(.004); s.rough = .15; float a = (ip.x + .12) / .24; s.emissive = vec3(.12, .55, .62) * step(abs(ip.y + .02), .004) * step(a, uSpeedo) + vec3(.9) * .25 * step(abs(ip.x), .02) * step(abs(ip.y - .008), .011) + vec3(.02, .5, .38) * uAuto * step(abs(abs(ip.x) - .08), .012) * step(abs(ip.y - .01), .006); }
  #ifdef CITY
  s.emissive *= mix(.10, 1., clamp(uSunE.y * 20., 0., 1.));      // the screens dim themselves at night
  #endif
  if (L.y > 1.2 && L.x > .38 && nl.x < -.8) { s.albedo = vec3(.85); s.metal = 1.; s.rough = .04; s.envK = 1.; }` });

// ---------------------------------------------------------------------- wheels
function wheelField(R) {
  const rr = R * 0.655; return (x, y, z) => {                             // z outwards
    const r = Math.hypot(x, y), rim = Math.max(Math.abs(r - rr * 0.965) - 0.011, Math.abs(z) - 0.098), lip = Math.hypot(r - rr, Math.abs(z) - 0.097) - 0.010; let d = Math.min(rim, lip);
    const n = 5, a = Math.atan2(y, x), sec = 2 * Math.PI / n, b = ((a % sec) + 1.5 * sec) % sec - sec / 2, sx = r * Math.cos(b), sy = Math.abs(r * Math.sin(b)), t = Math.min(1, sx / rr);
    const dish = 0.078 - 0.030 * Math.pow(1 - t, 1.6) + 0.004, wd = 0.026 + 0.010 * t; const sp = Math.max(smax((Math.abs(sy - (0.024 + 0.040 * t)) - wd * 0.42) * 0.92, (Math.abs(z - dish + 0.018) - 0.017 - 0.008 * (1 - t)) * 0.95, 0.008), r - rr * 0.965, 0.02 - sx);
    d = smin(d, sp, 0.012); d = smin(d, cylZ(x, y, z - 0.034, 0.062, 0.022, 0.008), 0.014); d = Math.max(d, -cylZ(x, y, z - 0.062, 0.028, 0.012, 0.002));
    for (let k = 0; k < 5; k++) { const q = k * sec + sec / 2; d = Math.max(d, -cylZ(x - 0.045 * Math.cos(q), y - 0.045 * Math.sin(q), z - 0.060, 0.0085, 0.014)); } return d;
  };
}
function tyreGeometry(R, w = 0.205, seg = 96) {
  const rr = R * 0.655, h = w / 2, pr = [[rr - 0.004, -h * 0.86], [rr + 0.012, -h * 0.97], [rr + 0.045, -h * 1.09], [R - 0.045, -h * 1.10], [R - 0.018, -h * 1.02], [R - 0.005, -h * 0.90], [R, -h * 0.72], [R + 0.001, -h * 0.4], [R + 0.0015, 0], [R + 0.001, h * 0.4], [R, h * 0.72], [R - 0.005, h * 0.90], [R - 0.018, h * 1.02], [R - 0.045, h * 1.10], [rr + 0.045, h * 1.09], [rr + 0.012, h * 0.97], [rr - 0.004, h * 0.86]];
  const P = [], N = [], T = [], I = [], m = pr.length; for (let i = 0; i <= seg; i++) { const a = i / seg * Math.PI * 2, c = Math.cos(a), s = Math.sin(a); pr.forEach(([r, z], j) => { const p = pr[Math.max(0, j - 1)], q = pr[Math.min(m - 1, j + 1)], tr = q[0] - p[0], tz = q[1] - p[1], l = Math.hypot(tr, tz); P.push(c * r, s * r, z); N.push(c * tz / l, s * tz / l, -tr / l); T.push(i / seg, z); }); }
  for (let i = 0; i < seg; i++) for (let j = 0; j < m - 1; j++) { const a = i * m + j, b = a + m; I.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T, 2)); g.setIndex(I); return g;
}
/** Rubber: tread blocks, sidewall; the carcass flattens on the road (uPatch: a plane, world space) and bulges beside it. */
const tyreMaterial = (R) => makeMaterial({
  name: 'tyre', dynamic: true, uniforms: { uPatch: { value: new THREE.Vector4(0, 1, 0, 1e3) }, uR: { value: R }, uSlide: { value: 0 } }, vertPars: 'uniform vec4 uPatch; out vec3 vL;', vertLocal: 'vL = P;',
  vertWorld: '{ float h = dot(W, uPatch.xyz) + uPatch.w; vec3 ax = normalize(mat3(modelMatrix) * vec3(0., 0., 1.)); float sd = P.z / .10, b = smoothstep(.075, .0, h); W += ax * sd * b * .010; Wp += ax * sd * b * .010; h = max(0., -(dot(W, uPatch.xyz) + uPatch.w - .001)); W += uPatch.xyz * h; Wp += uPatch.xyz * h; }',
  fragPars: 'in vec3 vL; uniform float uR, uSlide;', frag: /* glsl */`
    float r = length(vL.xy), a = vUv.x * 6.283185 * uR, z = vUv.y; s.albedo = vec3(.013, .0125, .0125); s.rough = .82; s.f0 = .032; s.envK = .6; vec3 T = normalize(cross(vec3(0., 0., 1.), vec3(vL.xy / r, 0.)));
    if (r > uR - .0185) { float g = 0.; for (int i = 0; i < 4; i++) { float c = float[4](-.050, -.018, .018, .050)[i]; g = max(g, smoothstep(.0052, .0040, abs(z - c))); } float sh = abs(z) > .055 ? fract(a / .031 + abs(z) * 9.) : fract(a / .026 + z * 14. * sign(z)); float si = smoothstep(.055, .035, min(sh, 1. - sh)) * step(.022, abs(z)); g = max(g, si * (abs(z) > .055 ? 1. : .75)); s.ao = 1. - .88 * g; s.albedo *= 1. - .5 * g; s.albedo += (1. - g) * vec3(.012, .011, .0095); s.rough = .86; }
    else { float q = (r - uR * .655) / (uR * .345), rib = sin(r * 900.); s.rough = .68; s.N = normalize(N + .05 * rib * smoothstep(.75, .85, q) * vec3(0., 1., 0.)); float t = vUv.x * 2., tx = fract(t * 1.) ; vec2 c = vec2((tx - .5) * 3.14159 * r, r - uR * .83); float lt = step(abs(c.y), .010) * step(abs(c.x), .085) * step(.35, fract(c.x * 85.)) * step(.3, abs(fract(c.x * 85.) - .65) * 6. + step(.005, abs(c.y))); s.albedo += lt * .018; s.albedo += vec3(.020, .017, .013) * smoothstep(.3, .75, fbm(vL.xy * 14.)) * .6; }
    s.rough = mix(s.rough, .35, uWet * .7);`,
});
const metal = (name, col, rough, m, extra = '') => makeMaterial({ name, dynamic: true, noUv: true, ...LOCAL, fragPars: FL + 'uniform float uHeat;', uniforms: { uHeat: { value: 0 } }, frag: `s.albedo = vec3(${col}); s.rough = ${rough}; s.metal = ${m.toFixed(2)}; s.ao = vInfo.x; ${extra}` });
const plain = (g) => { const n = g.attributes.position.count; if (!g.attributes.aInfo) { const a = new Float32Array(2 * n); for (let i = 0; i < n; i++) a[2 * i] = 1; g.setAttribute('aInfo', new THREE.BufferAttribute(a, 2)); } return g; };

const cache = new Map();
/** Geometry of a shape, shared by all cars of it. h: grid size of the body (m). */
export function carGeometry(type, h) {
  const key = `${type}:${h}`; if (cache.has(key)) return cache.get(key); const C = SHAPES[type], S = carField(C);
  const lo = [C.xr - 0.12, 0.08, 0], hi = [C.xf + 0.12, C.H + 0.08, C.W + 0.24];
  const o = { C, body: meshSDF(S.f, lo, hi, h, { mirror: true, ao: 0.42, lip: 1.25, attr: (x, y, z, n) => (S.outer(x, y, z) < -0.022 && x < C.wx && y > 0.36 && x > C.rx - 0.1 && Math.abs(z) < C.gw - 0.02 ? 1 : 0) }) };
  if (type === 'hatch' && h < 0.03) o.cabin = meshSDF(cabinField(C), [C.rx + 0.1, 0.18, -0.80], [1.29, C.H, 0.80], 0.0165, { ao: 0.3 }); else o.cabin = meshSDF(cabinField(C), [C.rx + 0.1, 0.18, -0.80], [1.29, C.H, 0.80], 0.04, { ao: 0.3 });
  const wh = h < 0.03 ? 0.0052 : 0.018; o.rim = meshSDF(wheelField(C.R), [-C.R * 0.72, -C.R * 0.72, -0.12], [C.R * 0.72, C.R * 0.72, 0.12], wh, { ao: 0.08 }); o.tyre = tyreGeometry(C.R, 0.205, h < 0.03 ? 128 : 48);
  o.disc = plain(new THREE.CylinderGeometry(0.142, 0.142, 0.022, 48).rotateX(Math.PI / 2)); o.hub = plain(new THREE.CylinderGeometry(0.075, 0.075, 0.09, 24).rotateX(Math.PI / 2)); o.caliper = meshSDF((x, y, z) => Math.max(box(x - 0.118, y, z, 0.050, 0.085, 0.042, 0.012), -(Math.hypot(x, y) - 0.085)), [0.04, -0.12, -0.06], [0.2, 0.12, 0.06], 0.009, { ao: 0.05 });
  o.plate = new THREE.PlaneGeometry(0.33, 0.165); cache.set(key, o); return o;
}
let plateTex = null;
function plateMaterial() {
  if (!plateTex) { const c = document.createElement('canvas'); c.width = 512; c.height = 256; const g = c.getContext('2d'); g.fillStyle = '#eeeee8'; g.fillRect(0, 0, 512, 256); g.strokeStyle = '#1c5a3c'; g.lineWidth = 5; g.strokeRect(8, 8, 496, 240); g.fillStyle = '#1c5a3c'; g.textAlign = 'center'; g.font = '600 52px "Hiragino Sans", sans-serif'; g.fillText('けいしむ 500', 256, 72); g.font = '700 128px "Helvetica Neue", Arial, sans-serif'; g.fillText('20-26', 282, 204); g.font = '600 56px "Hiragino Sans", sans-serif'; g.fillText('ぴ', 66, 180); plateTex = new THREE.CanvasTexture(c); plateTex.generateMipmaps = true; plateTex.anisotropy = 8; }
  return makeMaterial({ name: 'plate', dynamic: true, uniforms: { tP: { value: plateTex } }, fragPars: 'uniform sampler2D tP;', frag: 'vec3 t = texture(tP, vUv).rgb; s.albedo = t * t * .82; s.rough = .4; s.coat = .4;' });
}
function helix(R, L, turns, r) { const P = [], N = [], I = [], n = turns * 24, m = 8; for (let i = 0; i <= n; i++) { const a = i / 24 * Math.PI * 2, y = i / n * L, c = Math.cos(a), s = Math.sin(a); for (let j = 0; j < m; j++) { const b = j / m * Math.PI * 2, u = Math.cos(b), v = Math.sin(b); P.push(c * (R + r * u), y + r * v, s * (R + r * u)); N.push(c * u, v, s * u); } } for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = i * m + j, b = i * m + (j + 1) % m; I.push(a, b, a + m, b, b + m, a + m); } const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setIndex(I); return plain(g); }

export class Car {
  constructor(world, { type = 'hatch', paint = 'red', detail = 0.0165, hero = true } = {}) {
    const G = this.G = carGeometry(type, detail), C = this.C = G.C; this.root = new THREE.Group(); this.body = new THREE.Group(); this.root.add(this.body); this.hero = hero; this.mats = {};
    const M = this.mats; M.paint = bodyMaterial(C, PAINTS[paint]); M.glass = glassMaterial(C); M.cabin = cabinMaterial(); M.tyre = tyreMaterial(C.R);
    const add = (p, g, m) => { const o = new THREE.Mesh(g, m); o.frustumCulled = false; p.add(o); return o; };
    add(this.body, G.body, M.paint); add(this.body, G.cabin, M.cabin); this.glass = add(this.body, G.body, M.glass); this.glass.renderOrder = 60;
    const rim = metal('rim', '.74,.745,.75', '.30', 1), disc = metal('disc', '.33,.32,.31', '.32', 1, 'float r = length(vL.xy); s.rough += .12 * sin(r * 900.) ; if (r < .075) { s.albedo = vec3(.05); s.rough = .6; } s.emissive = vec3(1., .16, .02) * uHeat * 6.;'), dark = metal('dark', '.03,.03,.032', '.6', 0), cal = metal('caliper', '.42,.02,.015', '.4', 0);
    const pl = plateMaterial(); const p1 = add(this.body, G.plate, pl); p1.position.set(C.xr - 0.004 + 0.035, 0.60, 0); p1.rotation.y = -Math.PI / 2; const p2 = add(this.body, G.plate, pl); p2.position.set(C.xf + 0.008, 0.50, 0); p2.rotation.y = Math.PI / 2; p2.scale.set(1, 0.9, 1);
    this.wheels = [0, 1, 2, 3].map((i) => {
      const knuckle = new THREE.Group(), spin = new THREE.Group(), out = i % 2 ? 1 : -1; this.root.add(knuckle); knuckle.add(spin); const face = new THREE.Group(); if (out < 0) face.rotation.y = Math.PI; spin.add(face);
      const tm = tyreMaterial(C.R), dm = i < 2 && hero ? disc.clone() : disc; if (dm !== disc) { dm.uniforms = { ...disc.uniforms, uHeat: { value: 0 }, uPrevModel: { value: new THREE.Matrix4() } }; dm.userData = disc.userData; } add(face, G.rim, rim); add(face, G.tyre, tm); if (hero) { const d = add(spin, G.disc, dm); d.position.z = -0.02 * out; add(spin, G.hub, dark); const c = add(knuckle, G.caliper, cal); c.rotation.z = i < 2 ? Math.PI : 0; c.position.z = -0.02 * out; }
      return { knuckle, spin, out, tyre: tm, disc: dm };
    });
    if (hero) {
      // strut, spring and arm of each corner, drawn between the body's mount and the hub
      const coil = helix(0.052, 1, 6, 0.0065), rod = plain(new THREE.CylinderGeometry(0.016, 0.016, 1, 12).translate(0, 0.5, 0)), tube = plain(new THREE.CylinderGeometry(0.026, 0.026, 1, 16).translate(0, 0.5, 0)), arm = plain(new THREE.CylinderGeometry(0.018, 0.024, 1, 10).translate(0, 0.5, 0)), sm = metal('steel', '.55,.55,.56', '.3', 1), ym = metal('spring', '.55,.36,.03', '.45', 0);
      this.links = this.wheels.map((w, i) => ({ coil: add(this.root, coil, ym), rod: add(this.root, rod, sm), tube: add(this.root, tube, dark), arm: add(this.root, arm, dark), arm2: add(this.root, arm, dark) }));
      const tor = meshSDF((x, y, z) => { const r = Math.hypot(x, y * (y < 0 ? 1.08 : 1)); let d = Math.hypot(r - 0.178, z) - 0.0165; d = smin(d, box(x, y + 0.01, z + 0.03, 0.07, 0.05, 0.022, 0.02), 0.01); d = smin(d, box(x, y, z + 0.018, 0.17, 0.016, 0.008, 0.006), 0.012); return smin(d, box(x, y + 0.10, z + 0.018, 0.018, 0.075, 0.007, 0.005), 0.012); }, [-0.21, -0.21, -0.07], [0.21, 0.21, 0.04], 0.009, { ao: 0.06 });
      this.wheelTilt = new THREE.Group(); this.wheelTilt.position.set(0.50, 0.935, 0.365); this.wheelTilt.rotation.set(0, -Math.PI / 2, 0); const t2 = new THREE.Group(); t2.rotation.x = -0.42; this.wheelTilt.add(t2); this.hand = add(t2, tor, metal('wheel', '.026,.026,.028', '.55', 0)); this.body.add(this.wheelTilt);
    }
    world.scene.add(this.root); this.root.updateMatrixWorld(true); trackPrev(this.root); this.root.traverse((m) => { if (m.isMesh && m !== this.glass) world.cast(m, null, 0, hero ? 2 : 2); });
    this.M = new THREE.Matrix4(); this.vq = new THREE.Quaternion(); this.root.matrixAutoUpdate = true;
  }
  set paint(name) { const p = PAINTS[name]; this.mats.paint.uniforms.uPaint.value.set(...p[0]); this.mats.paint.uniforms.uMetal.value = p[1]; }
  lights({ brake = 0, on = 1, left = 0, right = 0 }) { const u = this.mats.paint.uniforms; u.uBrake.value = brake; u.uLights.value = on; u.uInd.value.set(left, right); }

  /** Pose from the vehicle model (src/physics/vehicle.js). org: the town's origin. */
  fromVehicle(V, org) {
    const S = V.S, [w, a, b, c] = V.q, q = this.vq.set(a, c, -b, w), p = V.toWorld([-S.cgAhead, 0, -S.cgH]), P3 = (x, y, z, o) => o.set(x - org[0], z, org[1] - y);
    this.body.quaternion.copy(q); P3(...p, this.body.position); const e = new THREE.Euler(), tmp = new THREE.Vector3();
    this.wheels.forEach((k, i) => {
      const o = V.wheels[i], h = V.toWorld(V.r[i]), up = [V.R[2], V.R[5], V.R[8]], dz = o.z - h[2]; P3(h[0] + up[0] * dz, h[1] + up[1] * dz, h[2] + up[2] * dz, k.knuckle.position);
      const camber = -0.35 * Math.max(-0.08, Math.min(0.08, o.c)) - 0.014; k.knuckle.quaternion.copy(q).multiply(new THREE.Quaternion().setFromEuler(e.set(k.out * camber, o.steer, 0, 'YXZ'))); k.spin.rotation.z = -o.spin;
      const g = o.g; k.tyre.uniforms.uPatch.value.set(g.nx, g.nz, -g.ny, -((h[0] - org[0]) * g.nx + g.z * g.nz - (org[1] - h[1]) * g.ny)); k.disc.uniforms.uHeat.value = Math.max(0, (o.temp - 430) / 300) ** 2;
    });
    if (this.links) this.links.forEach((l, i) => {
      const k = this.wheels[i], fr = i < 2, o = k.out, hub = tmp.copy(k.knuckle.position), at = (x, y, z) => new THREE.Vector3(x, y, z).applyQuaternion(q).add(this.body.position), ax = this.C.ax[fr ? 0 : 1], T = this.C.track; const inn = new THREE.Vector3(0, 0, -o).applyQuaternion(q), low = hub.clone().addScaledVector(inn, 0.12), topP = at(ax - 0.02, 0.78, o * (T - 0.20)), base = low.clone().lerp(topP, 0.1);
      const span = (m, A, B, s = 1) => { const d = B.clone().sub(A), L = d.length(); m.position.copy(A); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); m.scale.set(s, L, s); };
      span(l.tube, base, base.clone().lerp(topP, 0.45)); span(l.rod, base.clone().lerp(topP, 0.4), topP); span(l.coil, base.clone().lerp(topP, 0.42), topP); const hb = hub.clone().addScaledVector(inn, 0.07); hb.y -= 0.07; span(l.arm, hb, at(ax + 0.16, 0.20, o * 0.34)); span(l.arm2, hb, at(ax - 0.20, 0.20, o * 0.34));
    });
    if (this.hand) this.hand.rotation.z = V.steer * 14.8; this.mats.cabin.uniforms.uSpeedo.value = Math.min(1, V.speed * 3.6 / 100);
  }
  /** Pose of a car that only follows the road (traffic): position, heading and the attitude the surface gives. */
  place(pos, q, spin, steer = 0) { this.body.position.copy(pos); this.body.quaternion.copy(q); const C = this.C; this.wheels.forEach((k, i) => { k.knuckle.position.set(C.ax[i < 2 ? 0 : 1], C.R - 0.008, k.out * C.track).applyQuaternion(q).add(pos); k.knuckle.quaternion.copy(q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), i < 2 ? steer : 0)); k.spin.rotation.z = -spin; }); }
  roll() { rollPrev(this.root); }
  cut() { this.root.updateMatrixWorld(true); this.root.traverse((m) => { if (m.userData.prev) { m.userData.prev.copy(m.matrixWorld); m.userData.cur.copy(m.matrixWorld); } }); }
}
void F; void NMAP;

// The light truck of the traffic: a cab over the engine and a box body, as trucks for 2 to 3 t are on Japan's roads. Own design, no
// maker's; its sizes follow the tables of wide cabs with a long body, its lamps the safety standards (which colours, how high, how
// far apart). It is made like the car (car.js): the cab is carved out of a signed distance function, with glass one can see through
// and seats behind it; the box, the frame under it and the small parts are put together from boxes, rods and bent plates.
// All sizes in metres. Axes: x forward, y up, z right; origin on the road under the middle of its length.
import * as THREE from 'three';
import { F, makeMaterial, rollPrev, trackPrev } from '../engine/core.js';
import { printed } from '../engine/bake.js';
import { FL, LOCAL, metal, tyreGeometry, tyreMaterial } from './car.js';
import { box, cylZ, meshSDF, smax, smin } from './mesher.js';

const C = { xf: 3.30, xr: -3.28, ax: [2.20, -1.50], R: 0.372, rim: 0.605, track: [0.84, 0.765], pair: 0.125 };      // axles, tyres, track in front and behind, half of what the tyres of a pair stand apart
export const PAINTS = { white: [0.66, 0.66, 0.64], blue: [0.03, 0.10, 0.30] };
/** Whose truck it is: the name on it, the same in Latin letters, the colour of the letters, of the two parts of the sign, and of the two stripes along the box (linear). Made up. */
const MIZUSAWA = { name: 'みずさわ運輸', latin: 'MIZUSAWA  TRANSPORT', ink: '#1b4a8c', sign: ['#e06b1f', '#1b5fae'], bands: [[0.012, 0.115, 0.42], [0.62, 0.13, 0.012]] };
const sq = (x) => x * x, up = (x) => Math.max(0, x);

// ---------------------------------------------------------------------- the cab
// its outline: half the width at a height, the front in the middle at a height, how far the front falls back towards the sides, the roof
const half = (y) => 0.975 - 0.10 * sq(up(0.80 - y)) - 0.085 * up(y - 1.24) - 0.055 * sq(up(y - 1.24)), nose = (y) => 3.262 - 0.09 * sq(up(Math.min(y, 1.2) - 0.86)) - 0.30 * up(y - 1.2) - 0.06 * sq(up(y - 1.2));
const bow = (z) => { const p = sq(z / 0.975); return 0.08 * p + 0.05 * p * p * p; }, roof = (x, z) => 2.245 - 0.03 * sq(z / 0.86) - 0.035 * sq(up(x - 2.3) / 0.6) - 0.02 * sq(up(1.9 - x) / 0.34);
/** The same for the shaders, with the regions of the cab: signed distance (m) into its windows, < 0 inside; kind: 1 door, 2 windscreen, 3 back. */
const REGION = /* glsl */`
float halfY(float y){ float a = max(0., .80 - y), b = max(0., y - 1.24); return .975 - .10 * a * a - .085 * b - .055 * b * b; }
float frontX(float y, float z){ float a = max(0., min(y, 1.2) - .86), b = max(0., y - 1.2), p = z * z / .950625; return 3.262 - .09 * a * a - .30 * b - .06 * b * b - .08 * p - .05 * p * p * p; }
float corner(vec2 q, float r){ q += r; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r; }      // two edges that meet in a round corner
float ln(float d, float w){ float a = fwidth(d) * .8 + 1e-4; return (1. - smoothstep(w - a, w + a, abs(d))) * min(1., w / a * 1.4); }
float pillar(float y){ return 3.035 - .335 * max(0., y - 1.2); }                                          // the front edge of the doors
float glassD(vec3 L, out float kind){
  float az = abs(L.z), ds = abs(az - halfY(L.y)), dw = abs(L.x - frontX(L.y, L.z)), db = abs(L.x - 1.56), m = min(ds, min(dw, db)); kind = 0.; if (L.y < 1.15) return 1.;
  if (m == dw) { kind = 2.; return corner(vec2(az - halfY(L.y) + .105, max(1.292 - L.y, L.y - 2.045 + .03 * az * az)), .05); }
  if (m == db) { kind = 3.; return corner(vec2(az - .52, abs(L.y - 1.70) - .22), .05); }
  kind = 1.; return corner(vec2(max(2.0 - L.x, L.x - pillar(L.y) + .085), max(L.y - 2.02, 1.345 - .095 * smoothstep(2.30, 2.85, L.x) - L.y)), .045);
}`;
function cabField() {
  const shell = (x, y, z, o = 0) => { let d = smax(Math.abs(z) - half(y) + o, (x - nose(y) + bow(z)) * 0.95 + o, 0.24); d = smax(d, y - roof(x, z) + o, 0.16); return smax(d, 1.56 - x + o, 0.06); };
  const make = (solid) => (x, y, z) => {
    const az = Math.abs(z); let d = shell(x, y, z); if (d > 0.3) return d;
    d = Math.min(d, smax(smax(shell(x - 0.034, y, z), y - 0.685, 0.03), 2.70 - x, 0.03)); d = smax(d, 0.345 - y, 0.05);                               // the bumper stands out a little
    const r = Math.hypot(x - C.ax[0], y - C.R); d = smax(d, -Math.max(Math.min(r - 0.455, Math.max(x - C.ax[0], y - C.R - 0.455)), 0.52 - az), 0.02); if (solid) return d + 0.012;      // room for the wheels, open to the back; for the shadow the cab stays full, and a little smaller
    d = smax(d, -Math.max(shell(x, y, z, 0.045), 0.96 - y), 0.012);                                                                                      // hollow
    return smax(d, -box(x - 2.845, y - 0.585, az - 0.99, 0.095, 0.075, 0.12, 0.015), 0.008);                                                             // the step into it
  };
  return { f: make(false), full: make(true), shell };
}
/** What stands in the cab: a seat for the driver, on the right, a bench for two, the dashboard with the hood over the dials. */
function seatField(x, y, z) {
  const seat = (z0, w) => { const X = x - 2.05, Z = z - z0; let d = box(X, y - 1.12, Z, 0.24, 0.075, w, 0.05); const u = X + 0.22, v = y - 1.15, a = u * 0.985 + v * 0.17, b = -u * 0.17 + v * 0.985; d = smin(d, box(a, b - 0.30, Z, 0.055, 0.31, w - 0.02, 0.05), 0.04); return Math.min(d, box(a - 0.01, b - 0.70, Math.abs(Z) - Math.max(0, w - 0.24), 0.045, 0.085, 0.125, 0.04)); };
  let d = Math.min(seat(0.52, 0.235), seat(-0.33, 0.43)); let k = box(x - 2.95, y - 1.12, z, 0.19, 0.11, 0.84, 0.06); k = smin(k, box(x - 2.80, y - 1.25, z - 0.52, 0.09, 0.05, 0.20, 0.035), 0.05); k = smin(k, box(x - 2.80, y - 1.02, z, 0.11, 0.22, 0.17, 0.04), 0.05);
  return Math.min(d, k, box(x - 2.78, y - 2.09, z, 0.11, 0.025, 0.74, 0.02));
}
function cabMaterial(paint, owner) {
  return makeMaterial({
    name: 'truck-cab', dynamic: true, noUv: true, sunTaps: 20, uniforms: { uPaint: { value: new THREE.Vector3(...paint) }, uBrake: { value: 0 }, uLights: { value: 0 }, uInd: { value: new THREE.Vector2() }, tPrint: { value: print(owner) } },
    ...LOCAL, vertPars: LOCAL.vertPars + 'out vec3 vY, vZ;', vertLocal: LOCAL.vertLocal + 'vY = mat3(modelMatrix) * vec3(0., 1., 0.); vZ = mat3(modelMatrix) * vec3(0., 0., 1.);',
    fragPars: FL + REGION + 'in vec3 vY, vZ; uniform vec3 uPaint; uniform float uBrake, uLights; uniform vec2 uInd; uniform sampler2D tPrint;',
    alpha: '{ float k; if (glassD(vL, k) < 0.) alpha = 0.; }',
    frag: /* glsl */`
      vec3 L = vL, nl = normalize(vNL); float az = abs(L.z), kind, gd = glassD(L, kind); s.Ng = N; s.ao = vInfo.x;
      if (vInfo.y > .5) { s.albedo = L.y < .92 ? vec3(.014) : L.y > 1.45 ? vec3(.20, .195, .18) : vec3(.045, .045, .048); s.rough = .85; s.ao *= L.y < .92 ? .4 : .7; s.envK = .3; }      // its lining; under it the wheel houses
      else {
        float ra = length(L.xy - vec2(${C.ax[0].toFixed(2)}, ${C.R})), df = abs(L.x - frontX(L.y, L.z)), ds = abs(az - halfY(L.y)); bool face = L.x > 2.72 && (df < ds + .03 || L.y < .69), side = !face && nl.y < .7 && L.x > 1.60;
        s.albedo = uPaint; s.rough = .42; s.coat = 1.; s.coatRough = .025; s.f0 = .04;
        // where sheets meet: the bumper, the lid in the front, the doors
        float gap = 0., black = 0., door = 1.; if (L.x > 2.70) gap = max(ln(L.y - .688, .0035), ln(L.x - 2.712, .003) * step(L.y, .69));
        if (face) gap = max(gap, ln(corner(vec2(az - .80, abs(L.y - 1.04) - .118), .03), .003));
        if (side || L.x < 3.05 && az > .86) { door = corner(vec2(max(L.x - pillar(L.y) + .012, 1.925 - L.x), max(L.y - 2.085, max(.72 - L.y, .512 - ra))), .04); gap = max(gap, ln(door, .0032) * step(.80, az)); }
        // black: round the glass, under the windscreen, the grille, the mouth and the lip of the bumper, the edge of the wheel house, the step
        if (kind > .5) black = smoothstep(.002, -.002, gd - (kind > 1.5 ? .034 : .026)); if (face) black = max(black, step(1.180, L.y) * step(L.y, 1.31) * step(az, .93));
        float grille = face ? smoothstep(.001, -.001, corner(vec2(az - .47, abs(L.y - .803) - .072), .03)) : 0., mouth = face ? smoothstep(.001, -.001, corner(vec2(az - .42, abs(L.y - .617) - .036), .02)) : 0.; black = max(black, max(grille, mouth)); black = max(black, max(step(L.y, .425), step(ra, .480) * step(.5, az) * step(L.y, .86)));
        if (az < halfY(L.y) - .02 && abs(L.x - 2.845) < .11 && abs(L.y - .585) < .09) { black = 1.; s.ao *= .6; }
        s.albedo = mix(s.albedo, vec3(.004), gap); s.coat *= 1. - gap; s.ao *= 1. - .85 * gap;
        if (black > 0.) { s.albedo = mix(s.albedo, vec3(.016), black); s.coat *= 1. - .85 * black; s.rough = mix(s.rough, .5, black); }
        if (grille > .5) { float row = abs(fract((L.y - .803) / .036 + .5) - .5); s.ao *= .30 + .70 * smoothstep(.20, .30, row); if (abs(L.y - .803) < .008) { s.albedo = vec3(.62); s.metal = 1.; s.rough = .22; s.ao = 1.; } } if (mouth > .5) s.ao *= .35;
        // door handles: a lever over a hollow
        if (side) { vec2 q = L.xy - vec2(2.045, 1.17); float h = corner(abs(q) - vec2(.088, .027), .02); if (h < 0.) { bool lever = abs(q.y - .004) < .011 && abs(q.x) < .075; s.albedo = lever ? vec3(.05) : vec3(.010); s.coat = lever ? .6 : 0.; s.ao *= lever ? 1. : .4; }
          vec2 u = vec2(sign(L.z) * (L.x - 2.47) / .62 + .5, (L.y - 1.04) / .10 + .5); if (all(lessThan(abs(u - .5), vec2(.5)))) { vec3 t = texture(tPrint, vec2(u.x * .5, .455 + u.y * .125)).rgb; float ink = 1. - min(t.r, min(t.g, t.b)); s.albedo = mix(s.albedo, dot(uPaint, vec3(.33)) > .3 ? t * t * .66 : vec3(.66), ink); } }      // the owner's name
        // lamps: two bowls behind clear glass, the amber one round the corner, one for fog in the bumper
        if (face || L.x > 2.98 && az > .86) {
          float hl = corner(vec2(abs(az - .705) - .195, abs(L.y - .803) - .083), .03), tl = max(abs(L.y - .803) - .078, .912 - az);
          if (hl < 0. && az < .90) { s.coat = 1.; s.coatRough = .02; s.metal = 0.; s.rough = .4; s.albedo = vec3(.035); s.ao = 1.; vec2 c = vec2(az - (az < .70 ? .612 : .788), L.y - .803) / .076; float r = length(c); if (r < 1.) { s.albedo = vec3(.86); s.metal = 1.; s.rough = .10; s.N = normalize(N - (c.y * vY + c.x * sign(L.z) * vZ) * .95); if (r < .22) { s.albedo = vec3(.9); s.metal = 0.; s.N = N; s.emissive += vec3(1., .95, .86) * 240. * uLights; } } if (hl > -.007) { s.albedo = vec3(.01); s.metal = 0.; } }
          else if (tl < 0. && L.x > 2.985) { float rib = abs(fract(L.y * 62.) - .5); s.albedo = vec3(.62, .17, .012) * (.75 + .5 * rib); s.metal = 0.; s.coat = 1.; s.coatRough = .02; s.ao = 1.; s.emissive += vec3(1., .36, .02) * 26. * (L.z > 0. ? uInd.y : uInd.x); }
          float fog = length(vec2(az - .735, L.y - .525)) - .050; if (face && fog < 0.) { s.albedo = vec3(.75); s.metal = fog < -.007 ? 1. : 0.; s.rough = .15; s.coat = 1.; s.N = normalize(N - ((L.y - .525) * vY + (az - .735) * sign(L.z) * vZ) * 14.); if (fog > -.007) s.albedo = vec3(.012); }
          vec2 em = vec2(-L.z, L.y - 1.04) / 1.35; float er = length(em); if (er < .042 && face) { float k = step(.030, er) + step(abs(em.x + .010), .005) * step(abs(em.y), .021) + step(abs(abs(em.y) - (em.x + .008) * 1.1), .0055) * step(-.008, em.x) * step(em.x, .018); if (k > .5) { s.albedo = vec3(.8); s.metal = 1.; s.rough = .16; } }      // a K for KeiSim
        }
        // dust thrown up from the road
        float dn = fbm(L.xy * 7. + az * 3.), dust = .35 * smoothstep(.80, .30, L.y + .25 * dn) * (.4 + .9 * dn); s.albedo = mix(s.albedo, vec3(.13, .105, .08), dust * .6); s.metal *= 1. - dust; s.coat *= 1. - .7 * dust; s.rough = mix(s.rough, .8, dust);
      }`,
  });
}
const glassMaterial = () => makeMaterial({
  name: 'truck-glass', dynamic: true, noUv: true, transparent: true, ...LOCAL, fragPars: FL + REGION, alpha: '{ float k; if (vInfo.y > .5 || glassD(vL, k) > .004) discard; }', side: THREE.DoubleSide,
  frag: 's.albedo = vec3(0.); s.rough = .02; s.f0 = 0.; s.ao = 1.;', fragEnd: /* glsl */`
    vec3 V = normalize(uCam - vW), Nn = normalize(vN); float nv = abs(dot(Nn, V)); if (dot(Nn, V) < 0.) Nn = -Nn; float Fr = .045 + .955 * pow(1. - nv, 5.), T = .74 * (1. - Fr); vec3 rr = envRadiance(reflect(-V, Nn), .02) * Fr * (gl_FrontFacing ? 1. : .25);
    float sh = sunShadow(vW, Nn, px, 5); vec3 H = normalize(V + uSunDir); rr += uSunE * sh * min(60., D_GGX(sat(dot(Nn, H)), .004)) * Fr * .25 * step(0., dot(Nn, uSunDir)); float opacity = 1. - T; col = (rr + vec3(.004, .006, .005) * uSH[0]) / opacity;`,
});
const seatMaterial = () => makeMaterial({ name: 'truck-seats', dynamic: true, noUv: true, ...LOCAL, fragPars: FL, frag: /* glsl */`
  vec3 L = vL, nl = normalize(vNL); s.ao = vInfo.x * .85; s.envK = .35; s.albedo = vec3(.028, .028, .030); s.rough = .8; if (L.x < 2.36 && L.y < 2.0) { vec2 q = abs(nl.x) > .6 ? L.zy : L.zx; s.albedo = mix(vec3(.052, .057, .068), vec3(.070, .075, .088), step(.5, fract(L.z * 9.))) * (.8 + .3 * vnoise(q * 240.)); s.rough = .9; }` });

// ---------------------------------------------------------------------- the box, the frame, the small parts
// what a part is made of, and which lamp it is: the number goes with every corner of it
const SKIN = 0, ALU = 1, STEEL = 2, BLACK = 3, FRAME = 4, ZINC = 5, RED = 6, AMBER = 7, CLEAR = 8, REFLECTOR = 9, TANK = 10, MIRROR = 11;
/** The bulk of it all, which keeps the light of the sky from what lies under and between. */
const bulk = (x, y, z) => { const az = Math.abs(z); return Math.min(y, box(x + 0.92, y - 1.965, z, 2.31, 0.965, 1.04, 0.04), box(x - 2.42, y - 1.30, z, 0.86, 0.94, 0.97, 0.2), box(x + 0.3, y - 0.72, z, 2.9, 0.12, 0.41), box(x - 0.55, y - 0.63, az - 0.72, 0.42, 0.21, 0.23), cylZ(x - C.ax[1], y - C.R, az - C.track[1], C.R, 0.24), cylZ(x - C.ax[0], y - C.R, az - C.track[0], C.R, 0.11)); };
class Parts {
  constructor() { this.P = []; this.N = []; this.K = []; this.I = []; }
  as(kind) { this.kind = kind; return this; }
  v(p, n) { this.P.push(...p); this.N.push(...n); this.K.push(this.kind); return this.K.length - 1; }
  /** A sheet of n x m pieces: at(i, j) -> [point, normal] for i, j from 0 to 1; turn: seen from its other side. */
  quads(n, m, at, turn = false) { const o = this.K.length; for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++) this.v(...at(i / n, j / m)); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = o + i * (m + 1) + j, b = a + m + 1; if (turn) this.I.push(a, b + 1, b, a, a + 1, b + 1); else this.I.push(a, b, b + 1, a, b + 1, a + 1); } return this; }
  /** A box with round edges, r; its faces are cut into pieces no longer than `cut`, so that shade can lie on a part of them. */
  box(x0, x1, y0, y1, z0, z1, r = 0.006, cut = 0.4) {
    if (z0 > z1) [z0, z1] = [z1, z0]; const lo = [x0, y0, z0], hi = [x1, y1, z1], q = Math.min(r, ...lo.map((a, i) => (hi[i] - a) / 2.001));
    const lines = lo.map((a, i) => { const b = hi[i], n = Math.max(1, Math.ceil((b - a - 2 * q) / cut)), L = q > 0.015 ? [a, a + q * 0.4, a + q] : [a, a + q]; for (let k = 1; k < n; k++) L.push(a + q + (b - a - 2 * q) * k / n); return q > 0.015 ? [...L, b - q, b - q * 0.4, b] : [...L, b - q, b]; });
    for (let a = 0; a < 3; a++) for (const s of [0, 1]) { const u = (a + 1) % 3, w = (a + 2) % 3, U = lines[u], W = lines[w], o = this.K.length; for (const cu of U) for (const cw of W) { const p = []; p[a] = s ? hi[a] : lo[a]; p[u] = cu; p[w] = cw; const c = p.map((x, i) => Math.max(lo[i] + q, Math.min(hi[i] - q, x))), n = p.map((x, i) => x - c[i]), l = Math.hypot(...n); this.v(c.map((x, i) => x + n[i] / l * q), n.map((x) => x / l)); }
      for (let i = 0; i < U.length - 1; i++) for (let j = 0; j < W.length - 1; j++) { const e = o + i * W.length + j, f = e + W.length; if (s) this.I.push(e, f, f + 1, e, f + 1, e + 1); else this.I.push(e, f + 1, f, e, e + 1, f + 1); } }
    return this;
  }
  rod(a, b, r, n = 10) {
    const d = b.map((x, i) => x - a[i]), l = Math.hypot(...d), t = d.map((x) => x / l), e = Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], X = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]], u0 = X(e, t), ul = Math.hypot(...u0), u = u0.map((x) => x / ul), w = X(t, u), ring = (k) => { const g = k / n * 2 * Math.PI, c = Math.cos(g), s = Math.sin(g); return u.map((x, i) => x * c + w[i] * s); };
    this.quads(Math.max(1, Math.ceil(l / 0.5)), n, (i, j) => { const m = ring(j * n); return [a.map((x, q) => x + d[q] * i + m[q] * r), m]; }, true);
    for (const [p, s] of [[a, -1], [b, 1]]) { const m = t.map((x) => x * s), c = this.v(p, m); for (let k = 0; k <= n; k++) this.v(ring(k).map((x, i) => p[i] + x * r), m); for (let k = 1; k <= n; k++) if (s > 0) this.I.push(c, c + k, c + k + 1); else this.I.push(c, c + k + 1, c + k); } return this;
  }
  /** A bent plate round the z axis through (x, y), from angle a to b, t thick. */
  bend(x, y, r, a, b, z0, z1, t = 0.006, n = 18) {
    if (z0 > z1) [z0, z1] = [z1, z0]; const at = (g, q, z) => [x + q * Math.cos(g), y + q * Math.sin(g), z], g = (i) => a + (b - a) * i; this.quads(n, 1, (i, j) => [at(g(i), r + t, z0 + (z1 - z0) * j), [Math.cos(g(i)), Math.sin(g(i)), 0]]); this.quads(n, 1, (i, j) => [at(g(i), r, z1 + (z0 - z1) * j), [-Math.cos(g(i)), -Math.sin(g(i)), 0]]);
    this.quads(n, 1, (i, j) => [at(g(i), r + t * (1 - j), z1), [0, 0, 1]]); this.quads(n, 1, (i, j) => [at(g(i), r + t * j, z0), [0, 0, -1]]); return this;
  }
  /** A ring about an axis of the xy plane that leans by `lean` from the vertical. */
  ring(x, y, z, R, r, lean, n = 36, m = 8) { const c = Math.cos(lean), s = Math.sin(lean), at = (a, b, k) => { const e = R * k + r * Math.cos(b), h = r * Math.sin(b), X = e * Math.cos(a), Z = e * Math.sin(a); return [X * c - h * s, X * s + h * c, Z]; }; return this.quads(n, m, (i, j) => { const a = -i * 2 * Math.PI, b = j * 2 * Math.PI, p = at(a, b, 1); return [[x + p[0], y + p[1], z + p[2]], at(a, b, 0).map((q) => q / r)]; }); }
  geometry() {
    const n = this.K.length, info = new Float32Array(2 * n), { P, N } = this; for (let i = 0; i < n; i++) { let o = 0; for (let k = 1; k <= 5; k++) { const t = 0.5 * k * k / 25; o += up(t - bulk(P[3 * i] + N[3 * i] * t, P[3 * i + 1] + N[3 * i + 1] * t, P[3 * i + 2] + N[3 * i + 2] * t)) / t * 0.28; } info[2 * i] = Math.max(0.06, 1 - o); info[2 * i + 1] = this.K[i]; }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('aInfo', new THREE.BufferAttribute(info, 2)); g.setIndex(this.I); return g;
  }
}
/** Everything but the cab and the wheels. */
function parts() {
  const K = new Parts(), both = (f) => { f(-1); f(1); }, [xa, xb] = C.ax, R = C.R;
  // the box: sheets between rails of aluminium, behind a steel frame with two doors
  K.as(SKIN).box(-3.21, 1.392, 1.02, 2.918, -1.036, 1.036, 0.04); K.as(ALU).box(1.34, 1.402, 2.86, 2.932, -0.99, 0.99, 0.028).box(1.35, 1.402, 1.0, 1.10, -0.99, 0.99, 0.01);
  both((s) => { K.as(ALU).box(-3.2, 1.36, 1.0, 1.115, s * 0.99, s * 1.049, 0.008).box(-3.2, 1.36, 2.855, 2.932, s * 0.975, s * 1.047, 0.028).box(1.312, 1.402, 1.0, 2.93, s * 0.97, s * 1.047, 0.03); K.as(STEEL).box(-3.262, -3.165, 1.0, 2.935, s * 0.952, s * 1.05, 0.010); K.as(SKIN).box(-3.250, -3.20, 1.075, 2.836, s * 0.007, s * 0.944, 0.006); });
  K.as(STEEL).box(-3.262, -3.165, 2.842, 2.935, -0.96, 0.96, 0.010).box(-3.276, -3.165, 0.985, 1.066, -1.05, 1.05, 0.008);
  both((s) => {
    for (const z of [0.17, 0.66]) { K.as(ZINC).rod([-3.276, 1.03, s * z], [-3.276, 2.885, s * z], 0.0125, 8); for (const y of [1.12, 1.62, 2.24, 2.76]) K.box(-3.290, -3.246, y - 0.03, y + 0.03, s * (z - 0.034), s * (z + 0.034), 0.004); for (const y of [1.045, 2.868]) K.box(-3.294, -3.258, y - 0.022, y + 0.022, s * (z - 0.026), s * (z + 0.026), 0.004); }
    K.box(-3.306, -3.290, 1.392, 1.420, s * 0.155, s * 0.47, 0.005).box(-3.306, -3.248, 1.375, 1.437, s * 0.43, s * 0.475, 0.004); for (const y of [1.24, 1.72, 2.20, 2.68]) K.box(-3.266, -3.246, y - 0.036, y + 0.036, s * 0.85, s * 0.985, 0.004).rod([-3.272, y - 0.05, s * 0.985], [-3.272, y + 0.05, s * 0.985], 0.012, 8);
    K.as(BLACK).box(-3.318, -3.27, 0.90, 1.0, s * 0.70, s * 0.84, 0.012); K.as(AMBER); for (const x of [0.95, -0.95, -2.75]) K.box(x - 0.045, x + 0.045, 1.036, 1.078, s * 1.044, s * 1.066, 0.008); K.as(RED).box(-3.274, -3.258, 2.868, 2.908, s * 0.89, s * 0.975, 0.006); K.as(CLEAR).box(1.398, 1.414, 2.868, 2.908, s * 0.89, s * 0.965, 0.006);
  });
  // under it: beams across and along, the frame, engine and gears, the shaft to the axle, springs
  K.as(FRAME); for (let i = 0; i < 11; i++) K.box(-3.05 + 0.42 * i, -3.01 + 0.42 * i, 0.925, 1.0, -0.955, 0.955, 0.004); both((s) => { K.box(-3.2, 1.36, 0.80, 0.908, s * 0.32, s * 0.40, 0.006).box(-3.2, 2.55, 0.60, 0.80, s * 0.33, s * 0.41, 0.010); for (const [a, b] of [[[xb - 0.66, 0.60], [xb, 0.47]], [[xb, 0.47], [xb + 0.66, 0.60]]]) K.rod([a[0], a[1], s * 0.45], [b[0], b[1], s * 0.45], 0.032, 6); });
  K.box(-3.20, -3.10, 0.60, 0.80, -0.41, 0.41, 0.01).box(0.85, 2.05, 0.38, 0.86, -0.29, 0.29, 0.07).box(xb - 0.18, xb + 0.18, R - 0.15, R + 0.15, -0.17, 0.17, 0.12).rod([0.85, 0.56, 0], [xb + 0.1, R + 0.03, 0], 0.04).rod([xb, R, -0.62], [xb, R, 0.62], 0.062).rod([xa, R - 0.03, -0.72], [xa, R - 0.03, 0.72], 0.045);
  // beside the frame: the tank on the left, batteries and a smaller tank on the right, rails that keep a cyclist from under the wheels
  K.as(TANK).box(0.14, 0.97, 0.42, 0.84, -0.965, -0.50, 0.06).rod([0.86, 0.78, -0.86], [0.86, 0.865, -0.965], 0.036); K.as(FRAME).box(0.31, 0.35, 0.415, 0.846, -0.970, -0.495, 0.055).box(0.76, 0.80, 0.415, 0.846, -0.970, -0.495, 0.055); K.as(BLACK).box(0.56, 0.98, 0.45, 0.82, 0.52, 0.955, 0.02).box(0.10, 0.50, 0.47, 0.80, 0.55, 0.94, 0.06); K.as(ZINC).rod([-0.3, 0.50, 0.50], [-0.86, 0.50, 0.50], 0.075, 14);
  both((s) => { K.as(ZINC); for (const y of [0.49, 0.75]) K.rod([-0.98, y, s * 0.975], [0.03, y, s * 0.975], 0.021); for (const x of [-0.84, -0.12]) K.box(x - 0.018, x + 0.018, 0.45, 0.93, s * 0.925, s * 0.955, 0.005); });
  // over the wheels: bent plates, and flaps behind them; at the end a beam that nobody gets under, the lamps, the plate
  both((s) => { K.as(BLACK).bend(xb, R, 0.452, 0.42, 2.72, s * 0.52, s * 1.02).box(xb - 0.562, xb - 0.550, 0.17, 0.74, s * 0.55, s * 1.02, 0.003).box(1.69, 1.702, 0.20, 0.80, s * 0.70, s * 0.965, 0.003).box(-3.225, -3.14, 0.612, 0.758, s * 0.465, s * 0.985, 0.012);
    K.as(AMBER).box(-3.236, -3.215, 0.626, 0.744, s * 0.812, s * 0.972, 0.008); K.as(RED).box(-3.236, -3.215, 0.626, 0.744, s * 0.638, s * 0.804, 0.008); K.as(CLEAR).box(-3.236, -3.215, 0.626, 0.744, s * 0.478, s * 0.630, 0.008); K.as(FRAME).box(-3.17, -3.10, 0.44, 0.70, s * 0.33, s * 0.41, 0.008); K.as(REFLECTOR).rod([-3.225, 0.475, s * 0.82], [-3.246, 0.475, s * 0.82], 0.038, 20); });
  K.as(ZINC).box(-3.235, -3.15, 0.42, 0.53, -0.985, 0.985, 0.012); K.as(FRAME).box(-3.205, -3.13, 0.625, 0.745, -0.47, 0.47, 0.006).box(-3.222, -3.19, 0.592, 0.778, -0.175, 0.175, 0.006); K.as(BLACK).box(-3.262, -3.19, 0.786, 0.818, -0.075, 0.075, 0.012); K.as(CLEAR).box(-3.256, -3.236, 0.780, 0.790, -0.055, 0.055, 0.003);
  // the mirrors: a large one and a wide one on each side, and on the left one that shows what stands right before the bumper
  both((s) => { K.as(BLACK).box(3.015, 3.105, 1.475, 1.865, s * 1.075, s * 1.275, 0.032).box(3.02, 3.095, 1.305, 1.430, s * 1.085, s * 1.265, 0.03).rod([2.90, 2.04, s * 0.87], [3.065, 2.0, s * 1.17], 0.012).rod([3.065, 2.005, s * 1.17], [3.065, 1.235, s * 1.17], 0.012).rod([3.065, 1.24, s * 1.17], [3.03, 1.21, s * 0.95], 0.012); K.as(MIRROR).box(3.009, 3.018, 1.505, 1.835, s * 1.10, s * 1.25, 0.002).box(3.014, 3.023, 1.33, 1.405, s * 1.11, s * 1.24, 0.002); });
  K.as(BLACK).box(3.31, 3.395, 1.925, 2.05, -0.80, -0.60, 0.035).rod([2.88, 2.15, -0.70], [3.35, 2.06, -0.70], 0.011); K.as(MIRROR).box(3.303, 3.313, 1.945, 2.03, -0.78, -0.62, 0.002);
  // wipers, the steering wheel
  const on = (y, z, d = 0.014) => [nose(y) - bow(z) + d, y, z]; K.as(BLACK); for (const z of [-0.84, 0.0]) K.rod(on(1.300, z), on(1.330, z + 0.62), 0.007, 6).rod(on(1.215, z + 0.62, 0.02), on(1.318, z + 0.30, 0.022), 0.008, 6);
  K.ring(2.545, 1.30, 0.52, 0.205, 0.015, 0.50).rod([2.545, 1.30, 0.52], [2.66, 1.08, 0.52], 0.03).rod([2.545, 1.295, 0.33], [2.545, 1.295, 0.71], 0.011, 6); return K.geometry();
}
/** What is printed on it, on white: the owner's name for the sides, the same small for the doors, what stands on the doors behind. */
const sheets = new Map(); function print(owner) {
  if (sheets.has(owner)) return sheets.get(owner); const { name, latin, ink, sign } = owner, tex = printed(2048, 1024, (g) => { const JP = '"Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", "Noto Sans CJK JP", sans-serif', text = (s, x, y, px, col, bold, align, max) => { g.font = `${bold} ${px}px ${JP}`; g.textAlign = align; g.textBaseline = 'middle'; g.fillStyle = col; g.fillText(s, x, y, max); };
  g.fillStyle = '#fff'; g.fillRect(0, 0, 2048, 1024); g.fillStyle = sign[0]; g.beginPath(); g.moveTo(70, 300); g.lineTo(190, 70); g.lineTo(250, 185); g.lineTo(190, 300); g.closePath(); g.fill(); g.fillStyle = sign[1]; g.beginPath(); g.moveTo(215, 300); g.lineTo(290, 156); g.lineTo(365, 300); g.closePath(); g.fill();
  text(name, 1200, 170, 262, ink, 800, 'center', 1560); text(latin, 1200, 356, 74, ink, 600, 'center', 1240); text(name, 512, 494, 104, ink, 700, 'center', 960); text(name, 512, 650, 150, ink, 800, 'center', 980); text('最大積載量  2,000 kg', 512, 800, 82, '#26262a', 600, 'center', 980); text('急ブレーキに注意', 512, 920, 96, '#b5190f', 700, 'center', 980); });
  sheets.set(owner, tex); return tex;
}
const trimMaterial = (owner) => makeMaterial({
  name: 'truck-parts', dynamic: true, noUv: true, sunTaps: 20, uniforms: { uBrake: { value: 0 }, uLights: { value: 0 }, uInd: { value: new THREE.Vector2() }, tPrint: { value: print(owner) }, uBand: { value: owner.bands.map((c) => new THREE.Vector3(...c)) } },
  ...LOCAL, vertPars: LOCAL.vertPars + 'out vec3 vX, vY, vZ;', vertLocal: LOCAL.vertLocal + 'vX = mat3(modelMatrix) * vec3(1., 0., 0.); vY = mat3(modelMatrix) * vec3(0., 1., 0.); vZ = mat3(modelMatrix) * vec3(0., 0., 1.);',
  fragPars: FL + 'in vec3 vX, vY, vZ; uniform float uBrake, uLights; uniform vec2 uInd; uniform vec3 uBand[2]; uniform sampler2D tPrint; float ln(float d, float w){ float a = fwidth(d) * .8 + 1e-4; return (1. - smoothstep(w - a, w + a, abs(d))) * min(1., w / a * 1.4); } float strip(float y, float a, float b){ float e = fwidth(y) * .7 + 1e-4; return smoothstep(a - e, a + e, y) * smoothstep(b + e, b - e, y); }',
  frag: /* glsl */`
    int k = int(vInfo.y + .5); vec3 L = vL, nl = normalize(vNL); float az = abs(L.z); s.ao = vInfo.x; s.Ng = N; s.f0 = .04; float low = smoothstep(1.7, .4, L.y);
    if (k == ${SKIN}) {
      bool side = abs(nl.z) > .7 && az > 1., back = nl.x < -.7, lid = nl.y > .7; vec2 q = side ? L.xy : lid ? L.xz : L.zy; s.albedo = vec3(.66, .66, .645); s.rough = .40; s.coat = .55; s.coatRough = .09;
      // sheets are never quite flat
      vec2 p = q * vec2(1.5, 1.9) + (side ? step(0., L.z) * 7. : 3.); float h = vnoise(p), e = .06; vec2 dn = vec2(vnoise(p + vec2(e, 0.)) - h, vnoise(p + vec2(0., e)) - h) / e * .010; vec3 T = side || lid ? vX : vZ, B = lid ? vZ : vY; s.N = normalize(N - T * dn.x - B * dn.y);
      float gap = 0.;
      if (side) {
        float sx = (fract((L.x + 3.21) / 1.15 + .5) - .5) * 1.15; gap = max(ln(abs(sx) - .017, .0012) * .55, ln(sx, .0008) * .3); vec2 rv = abs(sx) < .03 ? vec2(abs(sx) - .010, (fract(L.y / .07) - .5) * .07) : vec2((fract(L.x / .07) - .5) * .07, min(abs(L.y - 1.135), abs(L.y - 2.835))); float r = length(rv); if (r < .0065) { s.N = normalize(s.N + (T * rv.x * sign(L.x) + B * rv.y) * 60.); s.coat *= .4; }      // joints with their rivets
        s.albedo = mix(s.albedo, uBand[0], strip(L.y, 1.335, 1.455)); s.albedo = mix(s.albedo, uBand[1], strip(L.y, 1.255, 1.305));
        vec2 u = vec2(sign(L.z) * (L.x + .92) / 3.75 + .5, (L.y - 2.06) / .75 + .5); if (all(lessThan(abs(u - .5), vec2(.5)))) { vec3 t = textureLod(tPrint, vec2(u.x, 1. - (1. - u.y) * .4), max(0., log2(max(length(fwidth(u) * vec2(2048., 410.)), 1.)) - .5)).rgb; s.albedo *= t * t; }
      } else if (back) {
        float edge = min(min(az - .007, .944 - az), min(L.y - 1.075, 2.836 - L.y)); if (L.x < -3.22) { float seal = smoothstep(.020, .018, edge); s.albedo = mix(s.albedo, vec3(.012), seal); s.coat *= 1. - seal; s.rough = mix(s.rough, .7, seal); }
        vec2 a = vec2((L.z + .42) / .50 + .5, (L.y - 1.97) / .125 + .5), b = vec2((L.z - .42) / .44 + .5, (L.y - 1.24) / .065 + .5), c = vec2((L.z + .42) / .40 + .5, (L.y - 1.24) / .065 + .5); vec3 t = vec3(1.); if (all(lessThan(abs(a - .5), vec2(.5)))) t = texture(tPrint, vec2(a.x * .5, .290 + a.y * .150)).rgb; else if (all(lessThan(abs(b - .5), vec2(.5)))) t = texture(tPrint, vec2(b.x * .5, .170 + b.y * .098)).rgb; else if (all(lessThan(abs(c - .5), vec2(.5)))) t = texture(tPrint, vec2(c.x * .5, .050 + c.y * .100)).rgb; s.albedo *= t * t;
      }
      s.albedo = mix(s.albedo, vec3(.05), gap); s.ao *= 1. - .5 * gap; float rain = fbm(vec2(q.x * 7., q.y * .35 + 5.)), dirt = fbm(q * 2.3 + 3.); if (!lid) s.albedo *= 1. - .16 * smoothstep(.45, .8, rain) * (.4 + dirt); s.albedo = mix(s.albedo, vec3(.24, .21, .17), low * low * (.15 + .55 * dirt) * (back ? .75 : .45)); s.coat *= 1. - .6 * low * dirt;
    }
    else if (k == ${ALU} || k == ${TANK} || k == ${ZINC} || k == ${STEEL}) { float g = fbm(vec2(L.y + L.z, L.x) * vec2(160., 1.4)), d = fbm(L.xy * 5. + L.z * 3.); s.albedo = k == ${STEEL} ? vec3(.60, .60, .59) : k == ${ZINC} ? vec3(.40, .41, .41) : vec3(.56, .56, .555); s.albedo *= .86 + .2 * g; s.metal = k == ${STEEL} ? .95 : k == ${ZINC} ? .6 : .85; s.rough = (k == ${STEEL} ? .30 : .42) + .14 * g; float w = low * (.25 + .6 * d) * .6; s.albedo = mix(s.albedo, vec3(.12, .10, .08), w); s.metal *= 1. - w; s.rough = mix(s.rough, .8, w); }
    else if (k == ${BLACK} || k == ${FRAME}) { float d = fbm(L.xy * 6. + L.z * 4.); s.albedo = k == ${BLACK} ? vec3(.017) : vec3(.020, .020, .022); s.rough = k == ${BLACK} ? .52 : .55; s.coat = k == ${BLACK} && L.y > 1.2 ? .35 : .08; s.coatRough = .25; s.albedo = mix(s.albedo, vec3(.11, .09, .07), low * (.15 + .5 * d) * .55); s.envK = L.y < 1. ? .5 : 1.; }
    else if (k == ${MIRROR}) { s.albedo = vec3(.9); s.metal = 1.; s.rough = .03; }
    else {                                      // lamps: lenses with ribs; lit at dusk, the inner ones behind when it brakes
      float rib = abs(fract((L.z + L.y * .5) * 70.) - .5); s.coat = 1.; s.coatRough = .02; s.rough = .35; bool top = L.y > 1.; vec3 red = vec3(1., .022, .008), amber = vec3(1., .36, .02);
      if (k == ${RED}) { s.albedo = vec3(.36, .010, .008) * (.7 + .6 * rib); s.emissive = red * (uLights * 4.4 + (top ? 0. : uBrake * 34. * (.55 + .9 * rib))); }
      else if (k == ${AMBER}) { s.albedo = vec3(.60, .16, .010) * (.7 + .6 * rib); s.emissive = amber * (top ? uLights * 5. : 26. * (L.z > 0. ? uInd.y : uInd.x)); }
      else if (k == ${CLEAR}) { s.albedo = vec3(.55) * (.6 + .7 * rib); s.metal = .4; s.emissive = vec3(1., .95, .86) * (top ? uLights * 5. : 0.); }
      else { s.albedo = vec3(.42, .010, .010) * (.8 + .5 * hash12(floor(L.zy * 260.))); }
    }`,
});

// ---------------------------------------------------------------------- wheels and plates
/** A steel wheel, z outwards. In front its disc curves out to the hub, on the outer one of a pair it lies deep inside. */
const wheelField = (front) => {
  const R = C.R * C.rim, n = 8; return (x, y, z) => {
    const r = Math.hypot(x, y); let d = Math.min(Math.max(Math.abs(r - R + 0.004) - 0.007, Math.abs(z) - 0.100), Math.hypot(r - R - 0.004, Math.abs(z) - 0.098) - 0.010); const t = Math.max(0, Math.min(1, (r - 0.095) / 0.115)), s = t * t * (3 - 2 * t), mid = front ? 0.098 - 0.078 * s : -0.050 + 0.035 * s;
    let disc = Math.max((Math.abs(z - mid) - 0.007) * 0.82, r - R); const a = Math.atan2(y, x), w = 2 * Math.PI / n, b = ((a % w) + 1.5 * w) % w - w / 2, hx = r * Math.cos(b) - 0.172, hy = r * Math.sin(b); disc = smax(disc, 0.021 - Math.hypot(hx, hy * 0.78), 0.008); d = smin(d, disc, 0.010);
    d = smin(d, cylZ(x, y, z - (front ? 0.118 : 0.000), front ? 0.064 : 0.080, front ? 0.032 : 0.062, 0.012), 0.012); const w6 = Math.PI / 3, c = ((a % w6) + 1.5 * w6) % w6 - w6 / 2; return smin(d, cylZ(r * Math.cos(c) - 0.108, r * Math.sin(c), z - (front ? 0.106 : -0.040), 0.0135, 0.018, 0.003), 0.004);
  };
};
let plate = null; function plateMaterial() {      // green with white letters: a truck that carries for others
  if (!plate) { plate = printed(512, 256, (g) => { const JP = '"Hiragino Sans", "Noto Sans JP", "Noto Sans CJK JP", sans-serif'; g.fillStyle = '#0f6b42'; g.fillRect(0, 0, 512, 256); g.strokeStyle = '#eef2ea'; g.lineWidth = 5; g.strokeRect(8, 8, 496, 240); g.fillStyle = '#f2f5ee'; g.textAlign = 'center'; g.font = `600 52px ${JP}`; g.fillText('けいしむ 100', 256, 72); g.font = '700 128px "Helvetica Neue", Arial, sans-serif'; g.fillText('20-27', 282, 204); g.font = `600 56px ${JP}`; g.fillText('か', 66, 180); }); }
  return makeMaterial({ name: 'truck-plate', dynamic: true, uniforms: { tP: { value: plate } }, fragPars: 'uniform sampler2D tP;', frag: 'vec3 t = texture(tP, vUv).rgb; s.albedo = t * t * .82; s.rough = .4; s.coat = .4;' });
}

/** Only the triangles of a shape with a corner that keep() wants, on the same corners. */
const some = (g, keep) => { const P = g.attributes.position.array, A = g.attributes.aInfo.array, I = g.index.array, L = [], on = (i) => keep(P[3 * i], P[3 * i + 1], P[3 * i + 2], A[2 * i + 1]); for (let i = 0; i < I.length; i += 3) if (on(I[i]) || on(I[i + 1]) || on(I[i + 2])) L.push(I[i], I[i + 1], I[i + 2]); const o = new THREE.BufferGeometry(); for (const k in g.attributes) o.setAttribute(k, g.attributes[k]); o.setIndex(L); return o; };
let shapes = null;
/** Its shapes, the same for all of them; dark: simpler ones that only throw shadows. */
export function truckGeometry() {
  if (shapes) return shapes; const { f, full, shell } = cabField(), rim = (front) => meshSDF(wheelField(front), [-0.25, -0.25, -0.12], [0.25, 0.25, 0.17], 0.0145, { ao: 0.08 }), lo = [1.50, 0.29, 0], hi = [3.38, 2.30, 1.04];
  const cab = meshSDF(f, lo, hi, 0.027, { mirror: true, ao: 0.42, lip: 1.25, attr: (x, y, z) => (shell(x, y, z) < -0.022 && (y > 0.9 || Math.abs(z) < 0.95 && x < 2.68) ? 1 : 0) });
  return (shapes = {
    cab, glass: some(cab, (x, y, z, inside) => !inside && y > 1.22 && y < 2.10), seats: meshSDF(seatField, [1.70, 0.76, -0.90], [3.18, 2.14, 0.90], 0.04, { ao: 0.3 }),
    parts: parts(), front: rim(true), rear: rim(false), tyre: tyreGeometry(C.R, 0.205, 64, C.rim), plate: new THREE.PlaneGeometry(0.33, 0.165),
    dark: { cab: meshSDF(full, lo, hi, 0.06, { mirror: true, ao: 0 }), tyre: new Parts().as(BLACK).rod([0, 0, -0.094], [0, 0, 0.094], C.R - 0.012, 28).geometry() },
  });
}
/** For the traffic, with the interface of the car. */
export class Truck {
  constructor(world, { paint = 'white', owner = MIZUSAWA } = {}) {
    const G = truckGeometry(); this.C = C; this.kind = 'truck'; this.root = new THREE.Group(); this.body = new THREE.Group(); this.root.add(this.body); const M = this.mats = { cab: cabMaterial(PAINTS[paint], owner), parts: trimMaterial(owner) }, add = (p, g, m) => { const o = new THREE.Mesh(g, m); p.add(o); return o; };
    add(this.body, G.cab, M.cab); add(this.body, G.seats, seatMaterial()); add(this.body, G.parts, M.parts); this.glass = add(this.body, G.glass, glassMaterial()); this.glass.renderOrder = 60; const pl = plateMaterial(), a = add(this.body, G.plate, pl), b = add(this.body, G.plate, pl); a.position.set(nose(0.5) + 0.039, 0.488, 0); a.rotation.y = Math.PI / 2; b.position.set(-3.2235, 0.685, 0); b.rotation.y = -Math.PI / 2;
    const rim = metal('truck-rim', '.60,.60,.59', '.40', 0.55), tyre = tyreMaterial(C.R, C.rim);
    this.wheels = [0, 1, 2, 3].map((i) => {      // front left, front right, and a pair on each side behind
      const knuckle = new THREE.Group(), spin = new THREE.Group(), face = new THREE.Group(), out = i % 2 ? 1 : -1; this.root.add(knuckle); knuckle.add(spin); spin.add(face); if (out < 0) face.rotation.y = Math.PI;
      if (i < 2) { add(face, G.front, rim); add(face, G.tyre, tyre); } else { add(face, G.rear, rim).position.z = C.pair; add(face, G.tyre, tyre).position.z = C.pair; add(face, G.tyre, tyre).position.z = -C.pair; } return { knuckle, spin, out };
    });
    world.scene.add(this.root); this.root.updateMatrixWorld(true); trackPrev(this.root); this.root.traverse((m) => { const g = m.isMesh && { [G.cab.uuid]: G.dark.cab, [G.parts.uuid]: G.parts, [G.tyre.uuid]: G.dark.tyre }[m.geometry.uuid]; if (g) world.cast(m, g, 0, 2); });      // seats, rims and plates throw none that one would see
  }
  lights({ brake = 0, left = 0, right = 0 }) { const on = F.uSunE.value.y < 34 || F.uRain.value > 0.3 ? 1 : 0; for (const { uniforms: u } of Object.values(this.mats)) { u.uBrake.value = brake; u.uLights.value = on; u.uInd.value.set(left, right); } }
  place(pos, q, spin, steer = 0) { this.body.position.copy(pos); this.body.quaternion.copy(q); this.wheels.forEach((k, i) => { const e = i < 2 ? 0 : 1; k.knuckle.position.set(C.ax[e], C.R - 0.008, k.out * C.track[e]).applyQuaternion(q).add(pos); k.knuckle.quaternion.copy(q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), e ? 0 : steer)); k.spin.rotation.z = -spin; }); }
  roll() { rollPrev(this.root); }
  cut() { this.root.updateMatrixWorld(true); this.root.traverse((m) => { if (m.userData.prev) { m.userData.prev.copy(m.matrixWorld); m.userData.cur.copy(m.matrixWorld); } }); }
}

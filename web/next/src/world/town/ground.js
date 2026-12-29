// The ground of the town: asphalt with its paint, repairs and iron covers, sidewalks and the earth of the lots, and the
// materials of the gutters and stones along them. The outlines are KeiSim's; what lies between them is told by the
// distance fields of physics/streets.js, which the shaders read too. Paint and repairs are distance fields of their own,
// in 8 m tiles that come and go with the builder's squares.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { keep } from '../../engine/bake.js';
import { SSR } from '../forest.js';
import { GUTTER, KERB, LOT } from '../../physics/streets.js';
import { Paint, TB, TS } from './edges.js';

const v = (value) => ({ value });
/** At night a wet street draws the lights out into long streaks: the ray goes off a facet that leans as the roughness lets it. */
const SPREAD = /* glsl */`
#ifdef CITY
vec3 spread(vec3 V, vec3 n, float rough, vec2 px){ vec3 h = hash32(px + uFrame * 1.618); float a = rough * rough, t = h.x * .88, c = sqrt((1. - t) / (1. + (a * a - 1.) * t)), s = sqrt(max(0., 1. - c * c)), f = 6.2832 * h.y; vec3 H = normalize(n * c + vec3(cos(f), 0., sin(f)) * s), R = reflect(-V, H); return R.y < .004 ? normalize(vec3(R.x, .004, R.z)) : R; }
#endif
`;
export const FIELD = /* glsl */`uniform sampler2D tField; uniform vec4 uField; uniform vec2 uOrg;
vec2 fieldAt(vec3 W){ vec2 q = (vec2(W.x, -W.z) + uOrg - uField.xy) * uField.zw; if (q.x < 0. || q.y < 0. || q.x > 1. || q.y > 1.) return vec2(9., 9.) * 1.1; return texture(tField, q).rg; }
bool inField(vec3 W){ vec2 q = (vec2(W.x, -W.z) + uOrg - uField.xy) * uField.zw; return q.x > .001 && q.y > .001 && q.x < .999 && q.y < .999; }
`;

/** The paint tiles that are near: layers of one array texture, filled and given back square by square, and a plan of which
 *  tile lies in which layer. */
export class Tiles {
  constructor(renderer, streets, want = 1280) {
    const gl = this.gl = renderer.getContext(), n = this.n = Math.min(want, gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS) || want /* the card is away just now */); this.r = renderer; this.W = Math.round(streets.W * streets.res / TS); this.H = Math.round(streets.H * streets.res / TS); this.free = Array.from({ length: n }, (_, i) => n - 1 - i);
    this.rt = new THREE.WebGLArrayRenderTarget(TB, TB, n, { depthBuffer: false }); this.tex = this.rt.texture; Object.assign(this.tex, { format: THREE.RGFormat, type: THREE.UnsignedByteType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, anisotropy: 4 }); this.room();
    this.plan = new Float32Array(this.W * this.H).fill(-1); this.idx = new THREE.DataTexture(this.plan, this.W, this.H, THREE.RedFormat, THREE.FloatType); this.idx.needsUpdate = true;
  }
  /** Room for all of them on the graphics card, at every level. */
  room() { this.tex.generateMipmaps = true; this.r.initRenderTarget(this.rt); this.tex.generateMipmaps = false; }
  /** t: all levels of tile k (edges.js Paint.tile). */
  put(k, t) { if (!this.free.length || this.plan[k] >= 0) return; this.plan[k] = this.free.pop(); this.fill(k, t); this.idx.needsUpdate = true; }
  fill(k, t) {
    const { gl } = this, l = this.plan[k], tex = this.r.properties.get(this.tex).__webglTexture; if (!tex) return; /* the card has just come back: again() does this one too */ this.r.state.bindTexture(gl.TEXTURE_2D_ARRAY, tex); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    for (let w = TB, o = 0, i = 0; w >= 1; w >>= 1, i++) { gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, i, 0, 0, l, w, w, 1, gl.RG, gl.UNSIGNED_BYTE, t, o); o += w * w * 2; }
  }
  /** The graphics card has lost them (stage.js): paint every tile in use once more, into the layer it had. Their data were not kept (120 MB on the bypass); the builder
   *  paints the same. on(): is the card still there? */
  async again(data, streets, on) {
    this.room(); const paint = new Paint(data, streets); let t0 = performance.now();
    for (let k = 0; k < this.plan.length; k++) { if (this.plan[k] < 0) continue; this.fill(k, paint.tile(k)); if (performance.now() - t0 > 40) { await new Promise((r) => setTimeout(r)); if (!on()) return; t0 = performance.now(); } }
  }
  drop(k) { if (this.plan[k] >= 0) { this.free.push(this.plan[k]); this.plan[k] = -1; this.idx.needsUpdate = true; } }
}

export const flat = (polys, y, [ox, oy]) => { const P = [], I = []; for (const { outer, holes } of polys) { const cl = (r) => { const q = r.map((p) => new THREE.Vector2(p[0], p[1])); return q; }; let o = cl(outer); const h = holes.map(cl); if (THREE.ShapeUtils.area(o) < 0) o = o.reverse(); h.forEach((r, i) => { if (THREE.ShapeUtils.area(r) > 0) h[i] = r.reverse(); }); const k = P.length / 3; for (const p of [o, ...h].flat()) P.push(p.x - ox, y, oy - p.y); for (const t of THREE.ShapeUtils.triangulateShape(o, h)) I.push(...t.map((i) => i + k)); } const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(P.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(P.length / 3 * 2), 2)); g.setIndex(I); return g; };

/** Grey stone setts in a running bond along the heading th, a drain and broader, paler slabs before the houses. */
const SETT = (th) => /* glsl */`{ vec2 p = mat2(${Math.cos(th).toFixed(4)}, ${(-Math.sin(th)).toFixed(4)}, ${(-Math.sin(th)).toFixed(4)}, ${(-Math.cos(th)).toFixed(4)}) * g; bool side = inn && r < 1.02; vec2 z = side ? vec2(.60, .30) : vec2(.24, .12), q = p / z; q.x += .5 * mod(floor(q.y), 2.); vec2 id = floor(q), f = fract(q), w = fwidth(p) / z + .012, k = smoothstep(vec2(.004) / z, vec2(.004) / z + w, min(f, 1. - f)); float lod = smoothstep(.12, .7, max(w.x, w.y)), j = mix(k.x * k.y, .90, lod); vec3 hh = hash32(id + (side ? 71. : 0.));
      vec3 st = side ? mix(vec3(.30, .285, .255), vec3(.37, .352, .318), hh.x) : mix(vec3(.170, .167, .162), vec3(.268, .262, .252), mix(hh.x, .5, lod * .7)) * mix(vec3(1.), vec3(1.05, .99, .92), hh.y); alb = st * mix(.40, 1., j) * (.80 + .40 * big) * (.90 + .20 * a.a) * (1. - .10 * track); rough = mix(.92, mix(.60, .74, hh.z), j); cav = mix(.55, 1., j); h = mix(.1, .5 + .3 * hh.y, j); tn = normalize(vec3(tn.xy * .35 + (hh.xy - .5) * .05 * (1. - lod), 1.)); inP = 0.;
      if (inn) { float d = abs(r - 1.08), aw = fwidth(r) + .004; alb = mix(alb, vec3(.075), smoothstep(.055 + aw, .055, d)); } }
    `;
/** What lies flat and is always there, and the materials of the edges (edges.js) that the builder sends. */
/** o: tiles (how many paint tiles at most), land (false: what lies beyond the public ground is built elsewhere), wide (wheel tracks of roads with two lanes each way), gates (driveways over the sidewalk: [x, y, half width]), city (a wet sidewalk mirrors too), setts ({polys, th}: where the carriageway is laid with stone, along that heading; look: GLSL of its own in place of SETT), paving (GLSL that changes the sidewalk's colour c), band (the same for the edge of the asphalt, u > 2.5 where there is no kerb: edges.js GUTTERS), sheets ({road, walk, setts, red}: the ground of a town with slopes, squares that follow the land in place of the flat outlines; red: where the asphalt is painted, both cut off at `ends`: [x, y, direction in which they go on]), red ({polys}: painted asphalt of a flat town). */
export function buildGround({ world, renderer, data, streets, fieldTex, tex: X, town: Z, tiles = 1280, land: withLand = true, wide = false, gates = [], city = false, seams = '.55', cool = false, setts = null, tracks = '.13', sheets = null, red = null, paving = '', band = '' }) {
  const org = data.origin, tField = new THREE.DataTexture(fieldTex, streets.W, streets.H, THREE.RGFormat, THREE.HalfFloatType); tField.minFilter = tField.magFilter = THREE.LinearFilter; tField.needsUpdate = true; const drop = tField.onUpdate = () => { tField.image.data = null; tField.onUpdate = null; };      // 100 MB: only the card needs it
  const T = new Tiles(renderer, streets, tiles), w = streets.W * streets.res, h = streets.H * streets.res; keep(() => { tField.image.data = streets.halves(); tField.needsUpdate = true; tField.onUpdate = drop; }, true); keep((on) => T.again(data, streets, on), true);
  const U = { tField: v(tField), uField: v(new THREE.Vector4(streets.x0, streets.y0, 1 / w, 1 / h)), uOrg: v(new THREE.Vector2(...org)), tPaint: v(T.tex), tIdx: v(T.idx), tA: v(X.asphalt.a), tN: v(X.asphalt.n), tPrev: v(null), uSSR: v(1), tTA: v(Z.a), tTN: v(Z.n), ...(gates.length ? { uGate: v(gates.map((g) => new THREE.Vector3(...g))) } : {}) };
  const UNP = 'vec3 unpackN(vec4 t, float k){ vec2 n = (t.xy * 2. - 1.) * k; return vec3(n, sqrt(max(.05, 1. - dot(n, n)))); }';
  const street = (sett = '', o = {}) => makeMaterial({ name: 'street', paved: true, shadow: false, uniforms: U, ...o, fragPars: 'uniform sampler2D tA, tN, tIdx; uniform mediump sampler2DArray tPaint;' + FIELD + UNP + SSR + SPREAD, frag: /* glsl */`
    vec2 fd = fieldAt(vW); float r = fd.x; bool inn = inField(vW); if (inn && r < ${(GUTTER - 0.012).toFixed(3)}) discard;
    vec2 g = vW.xz; float dist = distance(uCam, vW); vec4 a = texture(tA, g * 1.45), t = texture(tN, g * 1.45), a2 = texture(tA, mat2(.8, .6, -.6, .8) * g * 1.09 + .37), t2 = texture(tN, mat2(.8, .6, -.6, .8) * g * 1.09 + .37);
    float m1 = smoothstep(.35, .65, vnoise(g * .8)); vec3 alb = mix(a.rgb * a.rgb, a2.rgb * a2.rgb, m1); vec3 tn = unpackN(mix(t, t2, m1), 1.); float h = mix(a.a, a2.a, m1), rough = mix(t.z, t2.z, m1), cav = mix(t.w, t2.w, m1);
    float big = fbm(g * .16), mid = fbm(g * 1.3 + 9.); alb *= 1.75 * (.74 + .5 * big); alb = mix(alb, alb * vec3(1.05, 1., .93), mid)${wide || cool ? ' * vec3(.90, .96, 1.06)' : ''};
    float track = 0.; if (inn) { ${wide ? 'float far = max(r, max(max(fieldAt(vW + vec3(3.5, 0., 0.)).x, fieldAt(vW - vec3(3.5, 0., 0.)).x), max(fieldAt(vW + vec3(0., 0., 3.5)).x, fieldAt(vW - vec3(0., 0., 3.5)).x))); if (far > 4.6) { float c = min(abs(abs(r - 2.5) - .75), abs(abs(r - 6.) - .75)); track = exp(-pow(c / .32, 2.)); } else' : ''} track = exp(-pow((r - 1.5) / .30, 2.)) + exp(-pow((r - 3.0) / .30, 2.)); } alb *= 1. - ${tracks} * track * (.6 + .6 * mid); rough -= ${tracks === '.13' ? '.06' : '.01'} * track;
    vec2 pq = vec2(-1.); { vec2 q = (vec2(vW.x, -vW.z) + uOrg - uField.xy) / 8.; ivec2 c = ivec2(floor(q)); if (inn) { float id = texelFetch(tIdx, c, 0).r; if (id > -.5) { vec2 f = (fract(q) * 160. + 1.) / 162.; pq = (textureGrad(tPaint, vec3(f, id), dFdx(q) * .9877, dFdy(q) * .9877).rg - .5) * .5; } else pq = vec2(-.25); } }
    float px1 = max(length(dFdx(g)), length(dFdy(g))), aaP = max(.004, fwidth(pq.x) * .7);
    float e = pq.y + (vnoise(g * 9.) - .5) * .02, inP = smoothstep(-.005, .008, e), seam = smoothstep(.026, .010, abs(e)) * smoothstep(.4, .02, px1); { float tone = vnoise(floor(g / 7.) * 3.7); alb = mix(alb, alb * mix(.70, 1.22, tone) + .002, inP); alb = mix(alb, vec3(.016), seam * .6); rough = mix(rough, ${seams}, seam); }
    { vec2 q = g * .5; vec2 wv = vec2(fbm(q * 1.7) - .5, fbm(q * 1.7 + 7.) - .5) * 1.5; float c1 = abs(vnoise(q + wv) - .5), wd = fwidth(c1) + .0035, on = smoothstep(.48, .78, vnoise(g * .11 + 3.)); float cr = smoothstep(wd * 1.6, wd * .4, c1) * on * (1. - inP) * clamp(.0045 / wd, .12, 1.); alb *= 1. - .46 * cr; cav *= 1. - .6 * cr; }
    if (dist < 3.) { float nk = smoothstep(3., .5, dist); vec2 q = g * 125., ip = floor(q), fp = fract(q), mr = vec2(0.); float md = 9., d2 = 9., id = 0.; for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 e2 = vec2(i, j); vec3 hh = hash32(ip + e2); vec2 rr = e2 + .15 + .7 * hh.xy - fp; float dd = dot(rr, rr) * (.7 + .7 * hh.z); if (dd < md) { d2 = md; md = dd; mr = rr; id = hh.z; } else d2 = min(d2, dd); }
      float gap = smoothstep(.02, .22, sqrt(d2) - sqrt(md)); tn = normalize(tn + vec3(-mr * 1.1 * gap * nk, 0.)); alb *= mix(1., (.68 + .62 * id * id) * mix(.62, 1.05, gap), nk); cav *= mix(1., .45 + .55 * gap, nk); rough = mix(rough, .62 + .25 * id, nk * .6); }
    ${sett}// thermoplastic paint: worn where the stones stand out and where the tyres run
    float wear = smoothstep(.25, .8, h * .55 + .55 * mid + .25 * big), pm = clamp(pq.x / aaP + .5, 0., 1.) * mix(1., .66, wear) * (1. - inP * .35) * (1. - .22 * track * mid); alb = mix(alb, vec3(.70, .69, .655) * (.78 + .3 * mid), pm); rough = mix(rough, .52, pm); tn = mix(tn, vec3(0., 0., 1.), pm * .5); cav = mix(cav, 1., pm * .6);
    // sand and leaves gather along the gutter
    float edge = smoothstep(1.1, .45, r + (fbm(g * .9) - .5) * .9) * step(0., r) * (inn ? 1. : 0.); alb = mix(alb, vec3(.105, .088, .066) * (.7 + .6 * a.a), edge * .38);
    float low = .55 * track + 1.1 * smoothstep(1.3, .45, r) + 1.2 * (fbm(g * .32 + 20.) - .46), damp = sat(uWet * 1.5 - .35 * (1. - low)), pud = smoothstep(.62, .95, uWet * 1.25 - .55 + low * .5 - h * .12);
    alb *= mix(1., .46, damp * (1. - pm * .6)); rough = mix(rough, mix(.42, .22, uWet), damp * .85); rough = mix(rough, .035, pud); tn = normalize(mix(tn, vec3(0., 0., 1.), max(pud * .97, damp * .45)));
    if (uRain > .01 && pud > .05) { vec2 q = g * 7., id = floor(q); for (int i = 0; i < 2; i++) { vec3 hh = hash32(id + float(i) * 31.); vec2 f = fract(q) - .2 - .6 * hh.xy; float age = fract(uTime * (1.1 + hh.z) + hh.x * 9.), rr = length(f), w = sin((rr - age * .42) * 60.) * exp(-abs(rr - age * .42) * 26.) * (1. - age); tn.xy += normalize(f + 1e-4) * w * .22 * uRain * pud; } tn = normalize(tn); }
    float fl = 1. / (1. + dist * .03); s.N = normalize(vec3(tn.x * fl, tn.z, tn.y * fl)); s.albedo = alb; s.rough = clamp(rough + (1. - fl) * .06, .03, 1.); s.ao = mix(cav, 1., .25); ${sheets ? 's.N = normalize(s.N + vec3(N.x / N.y, 0., N.z / N.y)); ' : ''}s.f0 = mix(.030, .022, pud); s.envK = mix(.7, 1., max(damp, pud)); float gloss = 1. - smoothstep(.12, .5, s.rough);`, fragEnd: /* glsl */`
    if (gloss > .02) { vec3 V = normalize(uCam - vW), R = reflect(-V, normalize(mix(s.N, N, .5))); R += (hash32(px + uFrame) - .5) * s.rough * .5;
      #ifdef CITY
      R = spread(V, normalize(mix(s.N, N, .55)), s.rough, px);
      #endif
      vec4 rr = ssr(vW + N * .02, normalize(R), dither);
      #ifdef CITY
      rr.rgb = min(rr.rgb, vec3(.9));
      #endif
      vec3 Fr = envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * s.ao; col += (rr.rgb - envRadiance(R, s.rough)) * Fr * rr.a * gloss; col = max(col, 0.); }` });
  const add = (g, m, o = {}) => { const q = new THREE.Mesh(g, m); q.frustumCulled = false; world.add(q, { shadow: false, ...o }); return q; };
  const ends = (list) => `{ vec2 p = vec2(vW.x, -vW.z) + uOrg; ${list.map(([x, y, th]) => `if (dot(p - vec2(${x.toFixed(2)}, ${y.toFixed(2)}), vec2(${Math.cos(th).toFixed(4)}, ${Math.sin(th).toFixed(4)})) < 0.) discard;`).join(' ')} }`;
  add(sheets ? sheets.road : flat(data.surfaces.road, 0, org), street());
  if (setts) add(sheets ? sheets.setts.g : flat(setts.polys, 0.002, org), street((setts.look || SETT(setts.th)) + (sheets ? ends(sheets.setts.ends) : ''), { name: 'setts', polygonOffset: -2 }));
  const RED = ' alb = mix(alb, vec3(dot(alb, vec3(.34))), .5) * vec3(2.15, .80, .62);'; if (red) add(flat(red.polys, 0.001, org), street(RED, { name: 'red', polygonOffset: -1 }));
  if (sheets && sheets.red) add(sheets.red.g, street(ends(sheets.red.ends) + RED, { name: 'red', polygonOffset: -1 }));

  const CON = `vec4 a = texture(tTA, vec3(q, 4.)), n = texture(tTN, vec3(q, 4.)); vec3 c = a.rgb * a.rgb; vec3 tn = unpackN(n, .9);`;
  // (the 1e-4: a kerb that looks exactly along the axis would divide by nothing)
  const conc = (name, body, o = {}) => makeMaterial({ name, paved: true, uniforms: U, vertPars: '', fragPars: 'uniform mediump sampler2DArray tTA, tTN;' + FIELD + UNP, frag: `float dist = distance(uCam, vW); vec2 q = vW.xz * .59 + vW.y * .8; ${CON} vec3 T = normalize(vec3(1., 0., 1e-4) - N * N.x), B = cross(N, T); s.rough = n.z; s.ao = n.w; ${body} float dw = uWet * (.5 + .5 * smoothstep(.5, .9, N.y)); s.albedo = c * mix(1., .55, dw); s.rough = mix(s.rough, .22, dw * .8); s.N = normalize(T * tn.x + B * tn.y + N * tn.z);`, ...o });
  const gut = conc('gutter', /* glsl */`
      float u = vUv.x, S = vUv.y, d = max(fwidth(S), .004), j = 1. - smoothstep(.006, .006 + d, abs(fract(S / .6 + .5) - .5) * .6) ; c *= 1.12 * (.85 + .3 * fbm(vec2(S * .7, u * 3.))); c *= 1. - .55 * j * smoothstep(3., 1., d * 60.); c = mix(c, vec3(.05, .05, .045), .45 * smoothstep(.30, .05, abs(u - .10)) * (.4 + .8 * fbm(vec2(S * 1.6, u * 9.)))); c = mix(c, vec3(.045, .065, .025), smoothstep(.52, .70, fbm(vec2(S * 1.1, u * 7.) + 4.)) * .5);
      float G = mod(S, 17.), on = step(8., G) * step(G, 8.52) * step(u, .42) * step(.015, u); if (on > .5) { float b = abs(fract((G - 8.) / .04) - .5), rim = step(G, 8.03) + step(8.49, G) + step(.39, u) + step(u, .04), bar = max(smoothstep(.30, .24, b), max(rim, smoothstep(.02, .012, abs(u - .21)))); c = mix(vec3(.004), vec3(.105, .098, .09), bar); s.rough = .62; tn = vec3(0., 0., 1.); }${band}`);

  // ------------------------------------------------------------------ sidewalks: 30 cm slabs
  const walk = conc('sidewalk', /* glsl */`
      vec2 fd = fieldAt(vW); if (inField(vW) && (fd.x > -.175${sheets ? ' || fd.y < -.02' : ''})) discard; ${gates.length ? `{ vec2 p = vec2(vW.x, -vW.z) + uOrg; for (int i = 0; i < ${gates.length}; i++) if (abs(p.x - uGate[i].x) < uGate[i].z && abs(p.y - uGate[i].y) < .9) discard; }` : ''} float e = 1e3; { vec2 p = vW.xz / .30, f = fract(p + .5 * vec2(floor(mod(p.y, 2.)), 0.)), w = fwidth(p) + .01; vec2 k = smoothstep(vec2(.010), vec2(.010) + w, min(f, 1. - f)); float j = k.x * k.y; c *= mix(.62, 1.05 + .16 * (hash12(floor(p + .5 * vec2(floor(mod(p.y, 2.)), 0.))) - .5), mix(j, 1., smoothstep(.15, .5, max(w.x, w.y)))); s.ao *= mix(.8, 1., j); } c *= vec3(1.04, 1., .94) * (.85 + .3 * fbm(vW.xz * .6));${paving}`, { vertPars: 'out float vK;', vertWorld: 'vK = 0.;', ...(gates.length ? { fragPars: 'uniform mediump sampler2DArray tTA, tTN; uniform vec3 uGate[' + gates.length + '];' + FIELD + UNP } : {}), ...(city ? { fragPars: 'uniform mediump sampler2DArray tTA, tTN;' + FIELD + UNP + SSR + SPREAD, fragEnd: 'if (uWet > .02 && N.y > .5) { vec3 V = normalize(uCam - vW), R = spread(V, normalize(mix(s.N, N, .5)), s.rough, px); vec4 rr = ssr(vW + N * .02, R, dither); vec3 Fr = envBRDF(vec3(s.f0), s.rough, sat(dot(s.N, V))) * s.ao; col = max(vec3(0.), col + (min(rr.rgb, vec3(.9)) - envRadiance(R, s.rough)) * Fr * rr.a * uWet); }' } : {}) });
  add(sheets ? sheets.walk : flat(data.surfaces.sidewalk.filter((s) => Math.abs(THREE.ShapeUtils.area(s.outer.map((p) => ({ x: p[0], y: p[1] })))) > 4), KERB, org), walk);

  // ------------------------------------------------------------------ the lots: earth, gravel and weeds, cut at the edge of the public ground
  const land = conc('lots', /* glsl */`
      vec2 fd = fieldAt(vW); if (inField(vW) && fd.y > -.19) discard; vec2 g = vW.xz; float f1 = fbm(g * .21), f2 = fbm(g * 1.4 + 3.), lod = smoothstep(20., 90., dist);
      vec4 ga = texture(tTA, vec3(g * 1.25, 8.)), gn = texture(tTN, vec3(g * 1.25, 8.)), wa = texture(tTA, vec3(g * .95, 9.)), wn = texture(tTN, vec3(g * .95, 9.)); vec3 soil = mix(vec3(.105, .082, .055), vec3(.17, .14, .10), f2) * (.7 + .6 * ga.a);
      c = mix(soil, ga.rgb * ga.rgb * vec3(.80, .76, .70), smoothstep(.42, .56, f1 + .15 * f2)); tn = unpackN(gn, .9); s.rough = .9; s.ao = gn.w; float wk = smoothstep(.40, .62, fbm(g * .33 + 11.) * .8 + .28 * f2); wk = smoothstep(.2, .6, wk + (wa.a - .5) * .5); c = mix(c, wa.rgb * wa.rgb, wk); tn = normalize(mix(tn, unpackN(wn, 1.), wk)); s.ao = mix(s.ao, wn.w, wk); s.envK = .4;`, { vertPars: 'out float vK;', vertWorld: 'vK = 0.;' });
  const [x0, y0, x1, y1] = data.bbox, E = 2600, R = data.surfaces.road[0]; if (withLand) add(flat([{ outer: [[x0 - E, y0 - E], [x1 + E, y0 - E], [x1 + E, y1 + E], [x0 - E, y1 + E]], holes: [R.outer] }, ...R.holes.map((o) => ({ outer: o, holes: [] }))], LOT, org), land);
  // the stones that mark the line between the street and the lots
  const stones = conc('edging', `float S = vUv.y, d = max(fwidth(S), .004), j = 1. - smoothstep(.004, .004 + d, abs(fract(S / .6 + .5) - .5) * .6); c *= .92 * (1. - .5 * j * smoothstep(3., 1., d * 60.)); c = mix(c, c * vec3(.55, .66, .4), smoothstep(.45, .7, fbm(vW.xz * 1.7)) * .7);`);
  return { U, tiles: T, gutter: gut, stones };
}

/** Iron covers: a ring, a pattern of studs, two keyholes. */
export const coverMaterial = () => makeMaterial({ name: 'cover', paved: true, shadow: false, polygonOffset: -2, vertPars: 'in vec2 aR; out vec2 vR;', vertWorld: 'vR = aR;', fragPars: 'in vec2 vR;', frag: /* glsl */`
    float R = vR.x, r = length(vUv), a = atan(vUv.y, vUv.x), w = fwidth(r) + .0008; vec3 c = vec3(.10, .095, .088) * (.8 + .4 * fbm(vUv * 30. + vR.y * 9.)); float rim = smoothstep(R + w, R - w, r), h = 0.;
    if (vR.y < .6) { vec2 p = vUv / .034, f = abs(fract(p) - .5); h = smoothstep(.36, .30, max(f.x, f.y)); } else { float ring = r / .055, n = 6. + 6. * floor(ring), f = abs(fract(a / 6.2832 * n + .5 * mod(floor(ring), 2.)) - .5), g = abs(fract(ring) - .5); h = smoothstep(.40, .33, max(f, g)); }
    float groove = smoothstep(.004 + w, .004, abs(r - R + .012)); c *= mix(.55, 1.25, h) * (1. - .8 * groove); c = mix(vec3(.21, .205, .19) * (.8 + .4 * fbm(vUv * 40.)), c, rim); s.albedo = c * mix(1., .6, uWet); s.metal = rim * .55; s.rough = mix(.85, mix(.62, .42, h), rim); s.rough = mix(s.rough, .2, uWet * .7); s.ao = mix(1., mix(.7, 1., h), rim);` });

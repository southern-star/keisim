// What was built to get the road through: tunnels with their mouths, bridges, and the gallery that keeps falling stones
// off the road. Their places and names are the map's, their shapes are my own after the usual ones.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { Geo, NMAP } from '../plants.js';
import { mergeGeos } from '../forest.js';
import { BRIDGE, GALLERY, MARGIN, TUNNEL } from './pass.js';
import { ROOF } from './land.js';
import { LAMPS, POOL } from './looks.js';

const WALL = 2.4, CROWN = 6.5;          // m: the straight part of a tunnel's wall, the top of its vault
const vault = (w, u) => { if (u < 0.2) return [w, WALL * u / 0.2]; if (u > 0.8) return [-w, WALL * (1 - u) / 0.2]; const a = Math.PI * (u - 0.2) / 0.6; return [w * Math.cos(a), WALL + (CROWN - WALL) * Math.sin(a)]; };

/** Weathered concrete. uv: m along, m up. */
const concrete = (U, o = {}) => makeMaterial({ name: 'concrete', side: THREE.DoubleSide, uniforms: U, fragPars: 'uniform sampler2D tMA, tMN, tRA, tRN;' + POOL + NMAP + (o.pars || ''), alpha: o.alpha, frag: /* glsl */`
    vec2 g = vUv; float dist = distance(uCam, vW), dirt = fbm(vec2(g.x * .9, g.y * .25) + 3.), drip = smoothstep(.48, .82, fbm(vec2(g.x * 2.6, g.y * .14) + 20.)), wear = fbm(g * .5 + 40.); vec4 ra = texture(tRA, g * .55), rn = texture(tRN, g * .55);
    float seam = smoothstep(.014, .004, abs(fract(g.y / 1.2 + .5) - .5) * 1.2) * .6 + smoothstep(.014, .004, abs(fract(g.x / 1.8) - .5) * 1.8) * .5; vec3 alb = vec3(.30, .29, .265) * (.58 + .6 * dirt) * (.84 + .32 * ra.a) * (1. - .45 * seam) * (1. - .5 * drip);
    vec3 tn = unpackN(rn, .3); float up = smoothstep(.5, .8, N.y), moss = smoothstep(.60, .84, wear * .8 + .25 * dirt + .28 * up); vec4 ma = texture(tMA, vW.xz * .8 + vW.y * .3); alb = mix(alb, ma.rgb * ma.rgb * .85, moss * .75);
    float fl = 1. / (1. + dist * .02); s.N = normalize(cotan(N, vW, vUv) * vec3(tn.xy * fl, tn.z)); s.albedo = alb * mix(1., .6, uWet); s.rough = mix(.88, .5, uWet * .7); s.f0 = .032; ${o.frag || ''}` });

export function works({ world, road, land, U }) {
  const add = (g, m, o = {}) => { const q = new THREE.Mesh(g, m); g.computeBoundingSphere(); q.frustumCulled = true; world.add(q, o); return q; };
  const info = { tunnels: 0, bridges: 0 }, on = (s, d, h) => { const p = road.at(s); return [p.x - Math.sin(p.th) * d, road.level(s) + h, -(p.y + Math.cos(p.th) * d)]; };
  /** A section [[d, h], ..] (d may depend on s) drawn along the road; uv: m along, m along the section. */
  const loft = (s0, s1, sect, step = 1, flat = false) => { const G = new Geo(), n = Math.max(1, Math.ceil((s1 - s0) / step)); let m = 0; for (let j = 0; j <= n; j++) { const s = s0 + (s1 - s0) * j / n, P = sect(s), Q = []; for (let i = 0; i < P.length; i++) { if (i && flat) Q.push([...P[i], i]); if (i < P.length - 1 || !flat) Q.push([...P[i], i]); } m = Q.length; let l = 0; Q.forEach(([d, h, i], k) => { if (k) l += Math.hypot(d - Q[k - 1][0], h - Q[k - 1][1]); G.v(on(s, d, h), [0, 1, 0], [s, l]); }); } for (let j = 0; j < n; j++) for (let i = 0; i < m - 1; i += flat ? 2 : 1) { const a = j * m + i, b = a + m; G.tri(a, a + 1, b); G.tri(a + 1, b + 1, b); } const g = G.build(); g.computeVertexNormals(); return g; };
  const boxes = (list, mat, o) => { if (!list.length) return; const t = new THREE.Object3D(), cube = new THREE.BoxGeometry(1, 1, 1), parts = list.map(([p, yaw, sc, roll = 0]) => { t.position.set(...p); t.rotation.set(0, yaw, 0); t.rotateX(roll); t.scale.set(...sc); t.updateMatrix(); return cube.clone().applyMatrix4(t.matrix); }); add(mergeGeos(parts), mat, o); };
  const grey = concrete(U), brown = makeMaterial({ name: 'rail2', side: THREE.DoubleSide, frag: 'float g = fbm(vUv * vec2(3., 1.1) + vW.xz * .7), ru = smoothstep(.64, .80, fbm(vW.xz * 2.3 + vW.y * 3.)); s.albedo = mix(vec3(.105, .062, .036) * (.75 + .45 * g), vec3(.11, .05, .022), ru * .5); s.rough = mix(.45, .85, ru); s.f0 = .04;' });

  // ------------------------------------------------------------------ tunnels
  // inside: the lining in blocks of 10.5 m, painted light up to 2.6 m, dark with soot under the vault
  const lining = makeMaterial({ name: 'lining', side: THREE.DoubleSide, uniforms: U, vertPars: 'in vec2 aTube; out vec2 vT;', vertWorld: 'vT = aTube;', fragPars: 'in vec2 vT; uniform sampler2D tRA, tRN;' + POOL + NMAP, frag: /* glsl */`
    vec2 g = vUv; float roof = roofed(vW), dist = distance(uCam, vW), n1 = fbm(g * vec2(.35, .8)), run = smoothstep(.55, .85, fbm(vec2(g.x * 1.8, g.y * .2) + 11.)), joint = smoothstep(.05, .015, abs(fract(g.x / 10.5) - .5) * 10.5); vec4 ra = texture(tRA, g * .5), rn = texture(tRN, g * .5);
    vec3 alb = vec3(.34, .325, .29) * (.62 + .55 * n1) * (.88 + .22 * ra.a); float paint = smoothstep(2.62, 2.58, vT.x), band = smoothstep(.05, .03, abs(vT.x - 2.66)); alb = mix(alb, vec3(.56, .55, .50) * (.80 + .3 * n1), paint * .85); alb = mix(alb, vec3(.07, .16, .13), band * .8); alb *= mix(1., .62, smoothstep(3.2, 6., vT.x)) * (1. - .35 * run) * (1. - .6 * joint) * mix(.55, 1., smoothstep(.0, .9, vT.x));
    vec3 tn = unpackN(rn, .22); s.N = normalize(cotan(N, vW, vUv) * vec3(tn.xy / (1. + dist * .03), tn.z)); s.albedo = alb; s.rough = mix(.80, .42, paint * .7); s.f0 = .035; s.ao = mix(.7, 1., smoothstep(0., .5, vT.x));
    float hl = exp(-pow((vT.x - 4.6) / 1.9, 2.)); s.emissive += alb * uTunnel.rgb * roof * ((pool(g.x) - 1.) * (.5 + hl) + .55 * hl);` });
  const lamp = makeMaterial({ name: 'tunnel-lamp', shadow: false, frag: 's.albedo = vec3(.2); s.emissive = uTunnel.rgb * 34.;' }), case_ = makeMaterial({ name: 'lamp-case', shadow: false, frag: 's.albedo = vec3(.10, .10, .095); s.rough = .5;' });
  for (const t of road.spans.filter((q) => q.kind === TUNNEL)) {
    info.tunnels++; const wide = (s) => road.half(s) + MARGIN + 0.10, a = t.s0 - 0.5, b = t.s1 + 0.5, n = Math.max(1, Math.round((b - a) / 48)), R = 24;
    for (let i = 0; i < n; i++) { const G = new Geo(1), s0 = a + (b - a) * i / n, s1 = a + (b - a) * (i + 1) / n, m = Math.ceil((s1 - s0) / 2); for (let j = 0; j <= m; j++) { const s = s0 + (s1 - s0) * j / m, w = wide(s), p = road.at(s); let l = 0, q = null; for (let k = 0; k <= R; k++) { const [d, h] = vault(w, k / R), e = vault(w, Math.min(1, k / R + 0.01)), f = vault(w, Math.max(0, k / R - 0.01)), td = e[0] - f[0], tk = e[1] - f[1], r = Math.hypot(td, tk), nd = -tk / r, nh = td / r, k1 = nh > 0 || (Math.abs(nh) < 1e-6 && nd * d > 0) ? -1 : 1; if (q) l += Math.hypot(d - q[0], h - q[1]); q = [d, h]; G.v(on(s, d, h - 0.05), [-Math.sin(p.th) * nd * k1, nh * k1, -Math.cos(p.th) * nd * k1], [s, l], [h, 0]); } }
      for (let j = 0; j < m; j++) for (let k = 0; k < R; k++) { const c = j * (R + 1) + k, d = c + R + 1; G.tri(c, c + 1, d); G.tri(c + 1, d + 1, d); } add(G.build('aTube', 2), lining, { minCascade: 0 }); }
    const L = [], C = []; for (let k = Math.ceil(t.s0 / LAMPS); (k + 0.5) * LAMPS < t.s1; k++) { const s = (k + 0.5) * LAMPS, th = road.at(s).th; for (const q of [1, -1]) { const w = wide(s), h = 5.0, d = q * (w * Math.sqrt(1 - ((h - WALL) / (CROWN - WALL)) ** 2) - 0.16); L.push([on(s, d - q * 0.05, h - 0.09), th, [1.05, 0.03, 0.20], q * 0.75]); C.push([on(s, d, h), th, [1.15, 0.14, 0.30], q * 0.75]); } } boxes(L, lamp, { shadow: false }); boxes(C, case_, { shadow: false });
  }
  // their mouths: a wall with the opening cut out of it
  land.mouths.forEach((m) => {
    // its top is level over the opening and follows the hill to either side
    const W = m.w + 5, T = ROOF + 1.3, G = new Geo(), left = [-m.q, m.c], P = (u, v, h) => [m.x + m.c * u + left[0] * v, m.z + h, -(m.y + m.q * u + left[1] * v)], n = [-m.c, 0, m.q], w = m.w + 0.03, f = (x) => x.toFixed(3);
    const side = [-1, 1].map((k) => { const v = k * (m.w + 4), z = Math.max(...[1.2, 2.2].map((u) => land.open(m.x + m.c * u + left[0] * v, m.y + m.q * u + left[1] * v))) - m.z; return (T - Math.min(T + 2, Math.max(T - 3.6, z + 0.8))) / 3.2; }), hi = T + Math.max(0, ...side.map((k) => -k * 4.2));
    const shape = `float v = vUv.x - 20., h = vUv.y, top = ${f(T)} - max(0., abs(v) - ${f(m.w + 0.8)}) * (v < 0. ? ${f(side[0])} : ${f(side[1])}), el = length(vec2(v / ${f(w)}, (h - ${f(WALL - 0.1)}) / ${f(CROWN - WALL)}));`;
    const front = concrete(U, { alpha: `${shape} float e = h < ${f(WALL - 0.1)} ? ${f(w)} - abs(v) : 1. - el; alpha = e > 0. || h > top ? 0. : 1.;`, frag: `{ ${shape} float r = h < ${f(WALL - 0.1)} ? abs(v) - ${f(w)} : (el - 1.) * ${f(m.w)}, ring = smoothstep(.62, .60, r), cop = smoothstep(.36, .33, top - h); s.albedo *= mix(1., 1.35, max(ring, cop)) * (1. - .55 * smoothstep(.03, .0, abs(r - .61))) * (1. - .5 * smoothstep(.03, .0, abs(top - h - .35))); s.rough = .85; }` });
    const q = []; for (const [v, h] of [[-W, -1.6], [W, -1.6], [W, hi], [-W, hi]]) q.push(G.v(P(-0.5, v, h), n, [v + 20, h])); G.tri(q[0], q[1], q[2]); G.tri(q[0], q[2], q[3]); add(G.build(), front);
    if (!m.t.name) return; const cv = document.createElement('canvas'); cv.width = 768; cv.height = 128; const c = cv.getContext('2d'); c.fillStyle = '#1b1a18'; c.fillRect(0, 0, 768, 128); c.fillStyle = '#d8d2c2'; c.font = '700 84px "Hiragino Mincho ProN","Yu Mincho","Noto Serif JP",serif'; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(m.t.name.replace('１', '一').replace('２', '二'), 384, 68, 720);
    const tx = new THREE.CanvasTexture(cv); tx.anisotropy = 8; tx.colorSpace = THREE.NoColorSpace; const B = new Geo(), r = []; for (const [v, h, x, y] of [[1.7, 7.05, 0, 0], [-1.7, 7.05, 1, 0], [-1.7, 7.62, 1, 1], [1.7, 7.62, 0, 1]]) r.push(B.v(P(-0.54, v, h), n, [x, y])); B.tri(r[0], r[1], r[2]); B.tri(r[0], r[2], r[3]); add(B.build(), makeMaterial({ name: 'plate', side: THREE.DoubleSide, shadow: false, uniforms: { tB: { value: tx } }, fragPars: 'uniform sampler2D tB;', frag: 'vec3 c = texture(tB, vUv).rgb; s.albedo = c * c * .75; s.rough = .5;' }), { shadow: false });
  });

  // ------------------------------------------------------------------ bridges
  const rails = [], posts = [], blocks = [];
  for (const b of road.spans.filter((q) => q.kind === BRIDGE)) {
    info.bridges++; const e = (s) => road.half(s) + MARGIN, a = b.s0 - 0.8, z = b.s1 + 0.8; add(loft(a, z, (s) => { const w = e(s) + 0.34, k = road.design(0, 0, s, e(s)) - road.level(s), r = road.design(0, 0, s, -e(s)) - road.level(s); return [[e(s) + 0.1, k + 0.165], [w, k + 0.165], [w, k - 0.45], [w - 0.75, k - 0.62], [w - 0.95, -1.55], [-w + 0.95, -1.55], [-w + 0.75, r - 0.62], [-w, r - 0.45], [-w, r + 0.165], [-e(s) - 0.1, r + 0.165]]; }, 2, true), grey);
    for (const k of [1, -1]) { const top = (s) => road.design(0, 0, s, k * e(s)) - road.level(s) + 0.16, d = (s) => k * (e(s) + 0.2); for (const [h, r] of [[0.36, 0.035], [0.68, 0.035], [1.02, 0.055]]) rails.push(loft(a, z, (s) => [[-r, -r], [r, -r], [r, r], [-r, r], [-r, -r]].map(([x, y]) => [d(s) + x, top(s) + h + y]), 2, true)); for (let s = a + 0.4; s < z; s += 2) posts.push([on(s, d(s), top(s) + 0.5), road.at(s).th, [0.09, 1.04, 0.09]]); }
    const len = z - a, drop = (s) => road.level(s) - land.open(road.at(s).x, road.at(s).y); for (const s of [b.s0, b.s1]) { const h = Math.max(1.5, drop(s + (s === b.s0 ? 1.5 : -1.5)) + 1.2); blocks.push([on(s, 0, -1.2 - h / 2), road.at(s).th, [1.4, h, 2 * e(s) - 0.4]]); }
    const n = Math.floor(len / 26); for (let i = 1; i <= n; i++) { const s = a + len * i / (n + 1), h = drop(s) + 1.2; if (h < 3.5) continue; const th = road.at(s).th, w = 2 * road.half(s) - 0.6; blocks.push([on(s, 0, -2.0), th, [1.7, 0.95, w + 1.0]], [on(s, 0, -1.6 - h / 2), th, [1.15, h, w * 0.62]]); }
  }
  if (rails.length) add(mergeGeos(rails), brown).frustumCulled = false; boxes(posts, brown); boxes(blocks, grey);

  // ------------------------------------------------------------------ the gallery: a slab from the hill over the road onto columns
  for (const g of road.spans.filter((q) => q.kind === GALLERY)) {
    const s = (g.s0 + g.s1) / 2, e = (x) => road.half(x) + MARGIN, h = [1, -1].map((k) => { const p = road.at(s), d = k * (e(s) + 9); return land.open(p.x - Math.sin(p.th) * d, p.y + Math.cos(p.th) * d); }), k = h[0] > h[1] ? 1 : -1, H = 5.2, C = []; g.hill = k;
    add(loft(g.s0, g.s1, (x) => [[k * (e(x) + 3.2), H + 0.95], [-k * (e(x) + 0.9), H + 0.75], [-k * (e(x) + 0.9), H - 0.25], [-k * (e(x) + 0.1), H - 0.25], [-k * (e(x) + 0.1), H], [k * (e(x) + 0.25), H], [k * (e(x) + 0.25), -0.3]], 2, true), grey);
    for (const x of [g.s0, g.s1]) { const w = e(x) + 2; C.push([on(x, k * 1.15, H + 0.42), road.at(x).th, [0.35, 1.25, 2 * w]]); }
    for (let x = g.s0 + 0.5; x <= g.s1 - 0.3; x += 4.2) C.push([on(x, -k * (e(x) + 0.5), H / 2 - 0.6), road.at(x).th, [0.55, H + 1.0, 0.55]]); boxes(C, grey);
  }
  return info;
}

/** What the tunnels do to the light, on the grid of the crowns' shade (see roofed() in engine/glsl.js): dark inside, a few metres of daylight at the mouths. */
export function darken(road, D, W, H, cs, x0, z0) {
  const best = new Float32Array(W * H).fill(1e9);
  for (const t of road.spans) if (t.kind === TUNNEL) for (let s = t.s0 - 2; s <= t.s1 + 2; s += 2) { const p = road.at(s), z = road.level(s), i0 = Math.floor((p.x - x0) / cs), j0 = Math.floor((-p.y - z0) / cs), r = Math.ceil(30 / cs); for (let j = Math.max(0, j0 - r); j <= Math.min(H - 1, j0 + r); j++) for (let i = Math.max(0, i0 - r); i <= Math.min(W - 1, i0 + r); i++) { const d = Math.hypot(x0 + (i + 0.5) * cs - p.x, z0 + (j + 0.5) * cs + p.y), o = (j * W + i) * 4; if (d > 30 || d >= best[j * W + i]) continue; best[j * W + i] = d; D[o + 1] = z / 100; const u = Math.min(1, Math.max(0, (Math.min(s - t.s0, t.s1 - s) + 1) / 14)); D[o + 3] = d < 12.5 ? 1 - u * u * (3 - 2 * u) : 1; } }
}

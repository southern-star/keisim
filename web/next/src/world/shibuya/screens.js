// The screens round the scramble crossing: panels of light-emitting diodes that show one made-up picture after the other. A vertex
// says which picture comes first (aB.y) and how wide the screen is against its height (aB.z, a quarter of it).
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { ATLAS, R } from '../omori/atlas.js';

const PICTURES = ['ad0', 'ad1', 'ad2', 'ad3', 'ad4'];
export const screenMaterial = (atlas) => makeMaterial({ name: 'screen', shadow: false, uniforms: { tAtlas: { value: atlas }, uPic: { value: PICTURES.map((k) => new THREE.Vector4(...ATLAS[k])) }, uAsp: { value: PICTURES.map((k) => R[k][2] / R[k][3]) } }, vertPars: 'in vec4 aB; out vec4 vB;', vertWorld: 'vB = aB;',
  fragPars: /* glsl */`in vec4 vB; uniform sampler2D tAtlas; uniform vec4 uPic[5]; uniform float uAsp[5];
    /** Picture i at uv of a screen of this shape: as large as fits, the colour of its edge beside it, gliding a little. */
    vec3 pic(int i, vec2 uv, float asp, float t, vec2 dx, vec2 dy){ vec2 q = uv - .5; float k = asp / uAsp[i], z = 1.04 - .02 * t; if (k > 1.) q.x *= k; else q.y /= k; q = clamp(q * z + .5, .012, .988); vec4 r = uPic[i]; vec2 s = r.zw - r.xy; vec3 c = textureGrad(tAtlas, r.xy + q * s, dx * s, dy * s).rgb; return c * c; }`,
  frag: /* glsl */`float asp = vB.z * 4., T = uTime / 9. + vB.x * 7., f = fract(T); int n = int(floor(T)) + int(vB.y * 255. + .5), a = n % 5, b = (n + 1) % 5; vec2 dx = dFdx(vUv), dy = dFdy(vUv); float w = smoothstep(.93, .98, f); vec3 c = mix(pic(a, vUv, asp, f, dx, dy), pic(b, vUv, asp, 0., dx, dy), step(1. - w, 1. - vUv.x) * step(.001, w));
    float pw = max(length(dFdx(vUv)), length(dFdy(vUv))) * 90.; vec2 m = abs(fract(vUv * vec2(asp, 1.) * 12.) - .5); c *= mix(1. - .10 * smoothstep(.485, .495, max(m.x, m.y)), 1., smoothstep(.2, 1., pw)); s.albedo = vec3(.012); s.rough = .6; s.f0 = .012; s.envK = .4; s.emissive = c * 3.2;` });

// Materials, the render registry and the sun's shadow cascades.
import * as THREE from 'three';
import { BRDF, FRAME, NOISE, SHADE, SHADOW, SKY } from './glsl.js';

const V2 = THREE.Vector2, V3 = THREE.Vector3, V4 = THREE.Vector4, M4 = THREE.Matrix4;
const v = (value) => ({ value });
let city = false;
/** From now on every material is lit by the light volume of a town at night too (F.tCity). */
export const cityLight = () => { city = true; };
/** Uniforms every material shares (the same objects: set once per view). */
export const F = {
  uTime: v(0), uTimePrev: v(0), uFrame: v(0), uForwardFog: v(0), uRes: v(new V2(1, 1)), uVP: v(new M4()), uPrevVP: v(new M4()), uCam: v(new V3()),
  uSunDir: v(new V3(0, 1, 0)), uSunE: v(new V3()), uPaved: v(new THREE.Vector2(1, 1)), uSH: v(Array.from({ length: 9 }, () => new V3())), uGround: v(new V3()),
  uFog: v(new V4(0.002, 30, 40, 0.5)), uFogSky: v(new V3()), uFogG: v(0.72), tCanopy: v(null), uCanopyRect: v(new V4(0, 0, 1, 1)), tSky: v(null),
  tShadow: v(null), uShadowM: v(Array.from({ length: 4 }, () => new M4())), uShadowI: v(Array.from({ length: 4 }, () => new V4(1, 1, 1, 0))),
  tEnv: v(null), uEnvMips: v(6), uEnvOn: v(0), tAO: v(null), uAOOn: v(0),
  uLampP: v(Array.from({ length: 6 }, () => new V4())), uLampD: v(Array.from({ length: 6 }, () => new V4())), uLampC: v(Array.from({ length: 6 }, () => new V3())), uLampN: v(0),
  uTunnel: v(new V4(0, 0, 0, 0)), uShade: v(new V3(0.115, 0.140, 0.062)), uWind: v(new V3(1, 0, 0.6)), uWet: v(0), uRain: v(0), uMaxL: v(6000), tNoise: v(null),
  tCity: v(null), uCityR: v(new V4(0, 0, 1, 1)), uCityC: v(Array.from({ length: 7 }, () => new V4())), uCityK: v(0), uEnvReach: v(0),
};

const WIND = /* glsl */`
uniform vec3 uWind;                    // direction (x, z) and strength
vec3 swayAt(vec3 W, float phase, float t){
  float g = .5 + .5 * sin(t * .37 + dot(W.xz, uWind.xy) * .045) * sin(t * .23 + W.x * .02);
  float a = t * 1.35 + phase * 6.28 + dot(W.xz, uWind.xy) * .22;
  return vec3(uWind.x, 0., uWind.y) * uWind.z * (g * .8 + (.35 + g) * .5 * sin(a)) + vec3(uWind.y, .3, -uWind.x) * uWind.z * .35 * sin(a * 1.9 + phase * 20.);
}
`;

const VERT = (o, depth) => /* glsl */`
precision highp float;
${NOISE}${FRAME}${WIND}
uniform sampler2D tNoise;
${o.pars || ''}
${o.vertPars || ''}
#ifdef DYNAMIC
uniform mat4 uPrevModel;
#endif
out vec3 vW, vN; out vec2 vUv; out vec4 vCur, vPrev;
void main(){
  vec3 P = position, N = normal; vec2 UV = ${o.noUv ? 'vec2(0.)' : 'uv'};
  vec3 W, Wp;
  ${o.place || `
  vec3 P0 = P;
  ${o.vertLocal || ''}
  W = (modelMatrix * vec4(P, 1.)).xyz;
  #ifdef DYNAMIC
  Wp = (uPrevModel * vec4(P, 1.)).xyz;
  #else
  Wp = W;
  #endif
  N = normalize(mat3(modelMatrix) * N);`}
  ${o.vertWorld || ''}
  vW = W; vN = N; vUv = UV;
  vCur = uVP * vec4(W, 1.); vPrev = uPrevVP * vec4(Wp, 1.);
  gl_Position = projectionMatrix * viewMatrix * vec4(W, 1.);
  ${depth ? '' : (o.vertEnd || '')}
}`;

const FRAG = (o) => /* glsl */`
precision highp float; precision highp int;
${city ? '#define CITY' : ''}
#define SUN_TAPS ${o.sunTaps || 9}
${o.paved ? '#define PAVED' : ''}
#define SUN_SRCH ${o.sunTaps < 6 ? 3 : 6}
uniform float uMaxL; in vec3 vW, vN; in vec2 vUv; in vec4 vCur, vPrev;
layout(location = 0) out vec4 oColor; layout(location = 1) out vec4 oAux;
${NOISE}${FRAME}${SKY}${SHADOW}${BRDF}${SHADE}
uniform sampler2D tNoise; uniform float uWet, uRain;
${o.pars || ''}
${o.fragPars || ''}
void main(){
  vec2 px = gl_FragCoord.xy, prevUV = vPrev.xy / vPrev.w * .5 + .5;
  vec2 vel = vCur.xy / vCur.w * .5 + .5 - prevUV;
  vec3 N = normalize(vN);
  ${o.side === THREE.DoubleSide ? 'if (!gl_FrontFacing) N = -N;' : ''}
  float dither = fract(ign(px) + uFrame * .61803399);
  ${o.alpha ? `float alpha = 1.; ${o.alpha} if (alpha < .5) discard;` : ''}
  Surf s = newSurf(N);
  ${o.frag || ''}
  ${o.unlit ? 'vec3 col = s.emissive;' : 'vec3 col = shade(s, vW, px, prevUV);'}
  ${o.fragEnd || ''}
  ${o.transparent ? 'oColor = vec4(col, opacity); oAux = vec4(0.);' : 'oColor = vec4(min(col, vec3(uMaxL)), 1.); oAux = vec4(vel, octEnc(s.Ng));'}
}`;

const FRAG_DEPTH = (o) => /* glsl */`
precision highp float; precision highp int;
#define SUN_TAPS ${o.sunTaps || 9}
${o.paved ? '#define PAVED' : ''}
#define SUN_SRCH ${o.sunTaps < 6 ? 3 : 6}
in vec3 vW, vN; in vec2 vUv; in vec4 vCur, vPrev; out vec4 oColor;
${NOISE}${FRAME}
uniform sampler2D tNoise; uniform float uWet, uRain;
${o.pars || ''}
${o.fragPars || ''}
void main(){
  float dither = .5; vec2 px = gl_FragCoord.xy;
  ${o.alpha ? `float alpha = 1.; ${o.alpha} if (alpha < .5) discard;` : ''}
  oColor = vec4(1.);
}`;

/** The same surface as FRAG, cut the same way, but what comes out is the number of its class (labelMaterial). */
const FRAG_LABEL = (o, expr) => /* glsl */`
precision highp float; precision highp int;
${city ? '#define CITY' : ''}
#define SUN_TAPS ${o.sunTaps || 9}
${o.paved ? '#define PAVED' : ''}
#define SUN_SRCH ${o.sunTaps < 6 ? 3 : 6}
uniform float uMaxL; in vec3 vW, vN; in vec2 vUv; in vec4 vCur, vPrev; out vec4 oColor;
${NOISE}${FRAME}${SKY}${SHADOW}${BRDF}${SHADE}
uniform sampler2D tNoise; uniform float uWet, uRain;
${o.pars || ''}
${o.fragPars || ''}
void main(){
  vec2 px = gl_FragCoord.xy; vec3 N = normalize(vN);
  ${o.side === THREE.DoubleSide ? 'if (!gl_FrontFacing) N = -N;' : ''}
  float dither = .5;
  ${o.alpha ? `float alpha = 1.; ${o.alpha} if (alpha < .5) discard;` : ''}
  Surf s = newSurf(N);
  ${o.transparent ? '' : o.frag || ''}
  int label = ${expr};
  oColor = vec4(float(label) / 255., 0., 0., 1.);
}`;

/** For the label pictures of teach.js: m's surface drawn as a class number. expr: GLSL for an int, with everything in reach that m's own `frag` has declared. */
export function labelMaterial(m, expr) {
  const o = m.userData.opts, q = new THREE.ShaderMaterial({ uniforms: m.uniforms, defines: m.defines, glslVersion: THREE.GLSL3, side: m.side, name: `${o.name || ''}-label`, vertexShader: VERT(o, true), fragmentShader: FRAG_LABEL(o, expr) });
  if (o.polygonOffset) { q.polygonOffset = true; q.polygonOffsetFactor = o.polygonOffset; q.polygonOffsetUnits = o.polygonOffset; } return q;
}

/** #defines for every shader of the scene, set by a place before the first of them is made. A place that sets none runs the
 *  very same shaders as before: an added branch alone changes the rounding, and with it KeiPilot's drive. */
export const SWITCHES = {};

/**
 * o: { name, uniforms, defines, pars (both stages), vertPars, vertLocal (changes P, N in model space), place (replaces
 *      the whole placement: must set W, Wp, N), vertWorld (moves W and Wp), fragPars, alpha (sets alpha; < .5 is cut),
 *      frag (fills the Surf s), fragEnd, unlit, transparent (sets opacity), side, dynamic, noUv }
 * The same source gives the shadow pass (material.userData.depth).
 */
export function makeMaterial(o) {
  const uniforms = { ...F, ...(o.uniforms || {}) }, defines = { ...SWITCHES, ...(o.defines || {}) };
  if (o.dynamic) { defines.DYNAMIC = 1; uniforms.uPrevModel = v(new M4()); }
  const base = { uniforms, defines, glslVersion: THREE.GLSL3, side: o.side ?? THREE.FrontSide };
  const m = new THREE.ShaderMaterial({ ...base, name: o.name || '', vertexShader: VERT(o, false), fragmentShader: FRAG(o), transparent: !!o.transparent, depthWrite: !o.transparent });
  if (o.transparent) { m.blending = THREE.CustomBlending; m.blendSrc = THREE.SrcAlphaFactor; m.blendDst = THREE.OneMinusSrcAlphaFactor; m.blendSrcAlpha = THREE.OneFactor; m.blendDstAlpha = THREE.OneMinusSrcAlphaFactor; }
  if (o.polygonOffset) { m.polygonOffset = true; m.polygonOffsetFactor = o.polygonOffset; m.polygonOffsetUnits = o.polygonOffset; }
  if (!o.transparent && o.shadow !== false) m.userData.depth = new THREE.ShaderMaterial({ ...base, name: `${o.name || ''}-depth`, vertexShader: VERT(o, true), fragmentShader: FRAG_DEPTH(o), side: o.shadowSide ?? (o.side === THREE.DoubleSide || o.alpha ? THREE.DoubleSide : THREE.FrontSide) });
  m.userData.opts = o;
  return m;
}

/** Previous model matrices for DYNAMIC materials: call before and after a frame's draws. */
export function trackPrev(obj) {
  obj.traverse((m) => {
    if (!m.isMesh || !m.material.defines?.DYNAMIC) return;
    m.userData.prev = m.matrixWorld.clone(); m.userData.cur = m.matrixWorld.clone();
    const set = function () { const mat = this.isDepth ? m.material.userData.depth : m.material; mat.uniforms.uPrevModel.value.copy(m.userData.prev); mat.uniformsNeedUpdate = true; };
    m.onBeforeRender = set;
  });
}
export function rollPrev(obj) { obj.traverse((m) => { if (m.userData.prev) m.userData.prev.copy(m.matrixWorld); }); }

/** The scene and a second one with the shadow casters (sharing geometry; a caster may use a lighter one). */
export class World {
  constructor() { this.scene = new THREE.Scene(); this.casters = new THREE.Scene(); this.casters.matrixWorldAutoUpdate = false; this.pairs = []; this.updaters = []; }
  add(mesh, { shadow = true, shadowGeometry = null, minCascade = 0, maxCascade = 3 } = {}) {
    this.scene.add(mesh);
    if (shadow) this.cast(mesh, shadowGeometry, minCascade, maxCascade);
    return mesh;
  }
  /** Takes a mesh made for this place only out again, with its geometry. */
  remove(mesh) { this.scene.remove(mesh); this.pairs = this.pairs.filter(([m, c]) => { if (m !== mesh) return true; this.casters.remove(c); return false; }); mesh.geometry.dispose(); }
  cast(root, geometry = null, minCascade = 0, maxCascade = 3) {
    root.traverse((m) => {
      const mat = m.isMesh && m.material.userData.depth;
      if (!mat) return;
      const c = new THREE.Mesh(geometry || m.geometry, mat);
      c.matrixAutoUpdate = false; c.matrixWorldAutoUpdate = false; c.frustumCulled = m.frustumCulled;
      for (let i = minCascade; i <= maxCascade; i++) c.layers.enable(10 + i); c.layers.disable(0);
      this.casters.add(c); this.pairs.push([m, c]);
    });
  }
  sync() {
    this.scene.updateMatrixWorld();
    for (const [m, c] of this.pairs) { c.matrixWorld.copy(m.matrixWorld); let on = m.visible; for (let p = m.parent; on && p; p = p.parent) on = p.visible; c.visible = on || !!m.userData.castHidden; }
  }
}

export class Shadows {
  constructor(renderer, size = 2048) {
    this.r = renderer; this.size = size; this.half = [9, 34, 120, 380]; this.depth = [260, 320, 520, 1100]; this.every = [1, 2, 4, 8]; this.phase = [0, 0, 1, 3];
    this.rt = new THREE.WebGLRenderTarget(2 * size, 2 * size, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthTexture: new THREE.DepthTexture(2 * size, 2 * size, THREE.UnsignedIntType) });
    this.rt.depthTexture.minFilter = this.rt.depthTexture.magFilter = THREE.NearestFilter;
    F.tShadow.value = this.rt.depthTexture;
    this.cams = this.half.map((h, i) => { const c = new THREE.OrthographicCamera(-h, h, h, -h, 0, this.depth[i]); c.layers.set(10 + i); return c; });
    this.n = 0;
  }
  /** Centres: one point per cascade that has to be covered. */
  render(casters, centres, sun, force = false) {
    if (F.uSunE.value.y < 1e-4) return;
    const r = this.r, S = this.size, X = new V3(), Y = new V3(), Z = sun.clone().normalize();
    X.crossVectors(Math.abs(Z.y) > 0.99 ? new V3(1, 0, 0) : new V3(0, 1, 0), Z).normalize(); Y.crossVectors(Z, X);
    r.setRenderTarget(this.rt);
    for (let i = 0; i < 4; i++) {
      if (!force && this.n % this.every[i] !== this.phase[i]) continue;
      const cam = this.cams[i], tex = 2 * this.half[i] / S, c = centres[i];
      const a = Math.round(c.dot(X) / tex) * tex, b = Math.round(c.dot(Y) / tex) * tex, d = c.dot(Z);
      cam.position.copy(X).multiplyScalar(a).addScaledVector(Y, b).addScaledVector(Z, d + this.depth[i] * 0.62);
      cam.up.copy(Y); cam.lookAt(cam.position.x - Z.x, cam.position.y - Z.y, cam.position.z - Z.z); cam.updateMatrixWorld();
      F.uShadowM.value[i].multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse.copy(cam.matrixWorld).invert());
      F.uShadowI.value[i].set(this.half[i], this.depth[i], tex, 0);
      const x = (i & 1) * S, y = (i >> 1) * S;
      this.rt.viewport.set(x, y, S, S); this.rt.scissor.set(x, y, S, S); this.rt.scissorTest = true;
      r.setRenderTarget(this.rt); r.clear(true, true, false);
      r.render(casters, cam);
    }
    this.n++;
    r.setRenderTarget(null);
  }
}

// One renderer for every view: the picture on the screen (full pipeline) and the cameras KeiPilot sees through (the
// same scene, light and shadows, analytic mist, a plain sensor).
import * as THREE from 'three';
import { F, Shadows, World } from './core.js';
import { Atmosphere } from './atmosphere.js';
import { Post } from './post.js';
import { Baker, again } from './bake.js';
import { seen } from '../gaps.js';

const V3 = THREE.Vector3;
const HALTON = Array.from({ length: 16 }, (_, i) => [[2, i + 1], [3, i + 1]].map(([b, k]) => { let f = 1, r = 0; while (k > 0) { f /= b; r += f * (k % b); k = Math.floor(k / b); } return r - 0.5; }));

export class Stage {
  constructor(canvas) {
    this.r = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, stencil: false, depth: false, powerPreference: 'high-performance' });
    this.r.autoClear = false; this.r.outputColorSpace = THREE.LinearSRGBColorSpace; this.r.toneMapping = THREE.NoToneMapping; this.r.shadowMap.enabled = false; this.r.info.autoReset = false; this.r.setClearColor(0x000000, 1);
    this.world = new World(); this.post = new Post(this.r); this.baker = new Baker(this.r); this.shadows = new Shadows(this.r, 2048); this.air = new Atmosphere(); this.post.U.tVox.value = this.baker.volume(48);
    F.tSky.value = this.air.tex; this.jcam = new THREE.PerspectiveCamera(); this.frameNo = 0; this.time = 0;
    this.env = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true });
    const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], ups = [[0, -1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0], [0, -1, 0]];
    this.envCams = dirs.map((d, i) => { const c = new THREE.PerspectiveCamera(90, 1, 0.3, 3000); c.userData.d = new V3(...d); c.up.set(...ups[i]); return c; }); F.uEnvMips.value = 7;
    this.fog = { density: 0.006, height: 22, noise: 0.65, g: 0.72 };
    this.renderFrame = 0; this.envEvery = 2; this.tmp = { m: new THREE.Matrix4() }; this.lost = false; this.watch(canvas);
  }
  /** The browser may take the graphics card away from the page at any moment (its driver starts again, the computer sleeps, others need the memory) and give it back. three.js
   *  then brings back all that it has the data of. What was on the card only is made once more (bake.js, keep). Until that is done `lost` is true: nothing is to be drawn, time stands still. */
  watch(canvas) {
    // three.js reads the log of every new program, and stumbles where there is none because the card has gone in the middle of a picture
    const gl = this.r.getContext(); for (const k of ['getProgramInfoLog', 'getShaderInfoLog']) { const log = gl[k]; gl[k] = (o) => log.call(gl, o) || ''; }
    let turn = 0; canvas.addEventListener('webglcontextlost', () => { turn++; this.lost = true; canvas.style.visibility = 'hidden'; });      // Chrome shows it white meanwhile
    canvas.addEventListener('webglcontextrestored', async () => { const n = turn; if (await again(() => n === turn)) { this.cut = this.post.reset = this.envDirty = true; this.face = -1; this.lost = false; canvas.style.visibility = ''; } });
  }
  /** Sun direction and air -> every light in the scene. */
  setLight({ sun, haze = 1.6, overcast = 0, glow = null, plain = null }) {
    const A = this.air.compute(sun, haze, overcast); if (glow) A.glow(glow); this.sun = sun.clone(); F.uSunDir.value.copy(sun); F.uSunE.value.copy(A.sunE); A.sh.forEach((q, i) => F.uSH.value[i].copy(q));
    F.uGround.value.copy(A.mean).multiplyScalar(0.10).addScaledVector(A.sunE, 0.09 * Math.max(0.05, sun.y) / Math.PI * 0.5); F.uFogSky.value.copy(A.mean).multiplyScalar(0.62); this.envDirty = true;
    // plain: [sky, sun], how far their light on things is brought towards white: between tall houses much of the shade's light comes off their walls, and a camera sets its white by what it sees
    if (plain) { const grey = (v, k) => { const l = v.x * 0.3 + v.y * 0.6 + v.z * 0.1; v.set(v.x + (l - v.x) * k, v.y + (l - v.y) * k, v.z + (l - v.z) * k); }; F.uSH.value.forEach((v) => grey(v, plain[0])); grey(F.uSunE.value, plain[1]); }
  }
  setSize(w, h) { this.r.setSize(w, h, false); this.post.setSize(w, h); }

  /** Upload a camera into the shared uniforms (without jitter). */
  view(cam, w, h) { cam.updateMatrixWorld(); this.tmp.m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse.copy(cam.matrixWorld).invert()); F.uVP.value.copy(this.tmp.m); F.uCam.value.setFromMatrixPosition(cam.matrixWorld); F.uRes.value.set(w, h); }

  centres(cam, ego) {
    const f = new V3(0, 0, -1).transformDirection(cam.matrixWorld); f.y *= 0.3; f.normalize(); const p = new V3().setFromMatrixPosition(cam.matrixWorld), near = p.distanceTo(ego) < 60, c0 = near ? ego.clone().addScaledVector(f, 1.5) : p.clone().addScaledVector(f, 6);
    return [c0, (near ? ego.clone().lerp(p, 0.35) : p.clone()).addScaledVector(f, 20), p.clone().addScaledVector(f, 84), p.clone().addScaledVector(f, 240)];
  }
  probe(at, all = false) {
    const keep = [F.uForwardFog.value, F.uAOOn.value]; F.uForwardFog.value = 1; F.uAOOn.value = 0; F.uEnvOn.value = 0; F.tEnv.value = null; if (this.ssr) this.ssr.uSSR.value = 0;
    for (let k = 0; k < (all ? 6 : 1); k++) {
      const i = this.face = ((this.face ?? -1) + 1) % 6, c = this.envCams[i]; c.position.copy(at); c.lookAt(at.x + c.userData.d.x, at.y + c.userData.d.y, at.z + c.userData.d.z); this.view(c, 256, 256);
      this.env.texture.generateMipmaps = i === 5; this.r.setRenderTarget(this.env, i); this.r.clear(); this.r.render(this.world.scene, c); this.r.setRenderTarget(null); if (i === 5) this.envOk = true;
    }
    [F.uForwardFog.value, F.uAOOn.value] = keep; F.uEnvOn.value = this.envOk ? 1 : 0; F.tEnv.value = this.envOk ? this.env.texture : null; if (this.ssr) this.ssr.uSSR.value = this.ssrOn === false ? 0 : 1;
  }
  /** Shadows and reflections for this moment. Call once before the views of a frame. hide: objects the probe skips. */
  prepare(cam, ego, { time, prev, hide = [], cut = false }) {
    F.uTime.value = time; F.uTimePrev.value = prev; F.uFrame.value = this.frameNo++ % 1024; const f = this.fog; F.uFog.value.set(f.density, f.height, f.floor ?? 0, f.noise); F.uFogG.value = f.g;
    this.world.sync(); this.shadows.render(this.world.casters, this.centres(cam, ego), this.sun, cut);
    if (cut || this.envDirty || this.frameNo % this.envEvery === 0) { const vis = hide.map((o) => o.visible); hide.forEach((o) => { o.visible = false; }); this.probe(ego.clone().add(new V3(0, 1.1, 0)), cut || this.envDirty); hide.forEach((o, i) => { o.visible = vis[i]; }); this.envDirty = false; }
  }
  /** The screen picture. */
  render(cam, lens, dt, target = null) {
    const P = this.post, w = P.w, h = P.h; this.view(cam, w, h); if (P.reset || !this.prevVP) { this.prevVP = F.uVP.value.clone(); } F.uPrevVP.value.copy(this.prevVP); F.uForwardFog.value = 0;
    const j = HALTON[this.renderFrame++ % 16]; P.U.uJit.value.set(j[0], j[1]); const J = this.jcam; J.copy(cam, false); J.projectionMatrix.copy(cam.projectionMatrix); J.projectionMatrix.elements[8] += -2 * j[0] / w; J.projectionMatrix.elements[9] += -2 * j[1] / h; J.projectionMatrixInverse.copy(J.projectionMatrix).invert(); J.matrixAutoUpdate = false; J.matrixWorldAutoUpdate = false; J.matrixWorld.copy(cam.matrixWorld); J.matrixWorldInverse.copy(cam.matrixWorldInverse);
    if (this.ssr) this.ssr.tPrev.value = P.fogged.texture;
    this.r.setRenderTarget(P.scene); this.r.setClearColor(0x000000, 0); this.r.clear(); this.r.render(this.world.scene, J); P.run(cam, lens, dt, target); this.prevVP.copy(F.uVP.value);
  }
  /** A plain view (model cameras): linear HDR into a render target. */
  sensor(cam, target) {
    const keep = [F.uForwardFog.value, F.uAOOn.value]; F.uForwardFog.value = 1; F.uAOOn.value = 0; if (this.ssr) this.ssr.uSSR.value = 0; this.view(cam, target.width, target.height);
    const { sun = 1, fog = 1, paved = [1, 1], wet = 1, lamp = 1, haze = 0 } = seen(this.sensorLight) || {}, lit = F.uLampC.value.map((c) => c.clone()), e = F.uSunE.value.clone(), d = F.uFog.value.x, w = F.uWet.value; F.uWet.value = Math.min(w, wet); F.uMaxL.value = this.sensorMax || 6000; F.uSunE.value.multiplyScalar(sun); F.uPaved.value.set(...paved); F.uFog.value.x = Math.max(d * fog, haze); F.uLampC.value.forEach((c) => c.multiplyScalar(lamp));
    this.r.setRenderTarget(target); this.r.clear(); this.r.render(this.world.scene, cam); this.r.setRenderTarget(null); F.uMaxL.value = 6000; F.uSunE.value.copy(e); F.uPaved.value.set(1, 1); F.uFog.value.x = d; F.uWet.value = w; F.uLampC.value.forEach((c, i) => c.copy(lit[i])); [F.uForwardFog.value, F.uAOOn.value] = keep; if (this.ssr) this.ssr.uSSR.value = this.ssrOn === false ? 0 : 1;
  }
}

// Ego-camera mode (KeiSim driving data and closed-loop evaluation).
//   index.html?shot=1&ego=1&town=<seed>&w=320&h=160
// window.__ego(request) renders one KeiSim camera frame, or one frame of every camera of a rig, on demand (there is no
// animation loop):
// the anime-styled RGB image through the normal pipeline, plus an optional pixel-exact semantic
// label image with the same classes as KeiSim's own renderer (keisim/config.py SEM_NAMES), and an optional depth
// image of the same pixels (src/depth.js: 16 bit codes of the distance from the camera centre).
import * as THREE from 'three';

export const SEM = {
  sky: 0, road: 1, marking: 2, sidewalk: 3, terrain: 4, building: 5, vegetation: 6, pole: 7,
  tl_red: 8, tl_yellow: 9, tl_green: 10, vehicle: 11, pedestrian: 12,
};

// roads.js materials (sRGB hex) -> class. Anything else in that module counts as road.
const ROAD_COLORS = { '6f7176': SEM.road, 'b9b8b1': SEM.road, 'd5d0c5': SEM.sidewalk, 'c7c5bd': SEM.sidewalk, 'f2f0ea': SEM.marking,
  'f0b52e': SEM.marking };
const MODULE_SEM = { ground: SEM.terrain, roads: SEM.road, houses: SEM.building, trees: SEM.vegetation,
  signals: SEM.pole, poles: SEM.pole, guardrails: SEM.pole };

const _box = new THREE.Box3();

/** Resolve every static mesh's class before static batching (batch2 keeps userData.sem in its merge key). */
export function tagSemantics(ctx) {
  ctx.staticRoot.updateMatrixWorld(true);
  const moduleOf = (o) => { for (let p = o; p; p = p.parent) if (p.userData.module) return p.userData.module; return null; };
  ctx.staticRoot.traverse((o) => {
    if (!o.isMesh) return;
    if (o.userData.semClass !== undefined) { o.userData.sem = o.userData.semClass; return; }   // set by the module
    const mod = moduleOf(o);
    let sem = MODULE_SEM[mod] ?? SEM.building;
    const m = Array.isArray(o.material) ? o.material[0] : o.material;
    const hex = m && m.color ? m.color.getHexString() : '';
    if (mod === 'roads') sem = ROAD_COLORS[hex] ?? SEM.road;
    else if (mod === 'houses') {
      if (o.geometry) {
        if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
        _box.copy(o.geometry.boundingBox).applyMatrix4(o.matrixWorld);
        if (_box.max.y - _box.min.y < 0.35 && _box.max.y < 0.8) sem = SEM.terrain;   // lots, fields, car parks, paths
      }
      if (m && m.color && sem === SEM.building) {
        const c = m.color.clone().convertLinearToSRGB();
        if (c.g > c.r * 1.08 && c.g > c.b * 1.05) sem = SEM.vegetation;            // hedges, gardens, crops
      }
    }
    o.userData.sem = sem;
  });
  // dynamic objects (never batched): keep explicit classes (actors), else use the module's class
  ctx.dynamicRoot.traverse((o) => {
    if (!o.isMesh || o.userData.labelColors) return;
    let has = false; for (let p = o; p; p = p.parent) if (p.userData.sem !== undefined) { has = true; break; }
    if (!has) o.userData.sem = MODULE_SEM[moduleOf(o)] ?? SEM.building;
  });
}

// ---------------------------------------------------------------------- shared by the label and the depth pass
/** The glass materials (core/materials.js): the shader materials the label and depth passes draw. */
export function glassMaterials(ctx) {
  const out = new Set();
  for (const [k, m] of ctx.mat.cache) if (k.startsWith('glass|')) out.add(m);
  return out;
}

/** What the label and depth passes draw of the visible scene, and what they hide. */
export function passObjects(scene, glassMats) {
  const draw = [], hidden = [];
  scene.traverseVisible((o) => {
    if (!(o.isMesh || o.isPoints || o.isLine || o.isSprite)) return;
    const src = Array.isArray(o.material) ? o.material[0] : o.material;
    if (o.name === 'sky' || o.userData.labelSkip || !o.isMesh) { hidden.push(o); return; }
    // Solid surfaces with a custom shader (the night road) keep their geometry in both passes.
    if (!o.userData.labelColors && !o.userData.solidSurface && src && (src.isShaderMaterial || src.isRawShaderMaterial) && !glassMats.has(src)) { hidden.push(o); return; }
    draw.push(o);
  });
  return { draw, hidden };
}

const cutOf = (src) => (src && src.alphaTest > 0 && (src.map || src.alphaMap) ? (src.alphaMap || src.map) : null);

/** Materials that cover the same pixels share this key. */
export function flatKey(src) {
  const cut = cutOf(src);
  const po = src && src.polygonOffset ? `${src.polygonOffsetFactor},${src.polygonOffsetUnits}` : '';
  return `${cut ? cut.uuid + '@' + src.alphaTest : ''}|${po}|${src ? src.side : THREE.FrontSide}|${src ? src.depthWrite : true}`;
}

/** An unlit material that covers the pixels src covers: its cut-out, polygon offset, side and depth write.
 *  userData.alphaInMap: the cut-out is the alpha channel of src's colour map (ALPHA_IN_MAP in the fragment shader). */
export function flatLike(src) {
  const cut = cutOf(src);
  const m = new THREE.MeshBasicMaterial({ side: src ? src.side : THREE.FrontSide, toneMapped: false, fog: false, depthWrite: src ? src.depthWrite : true });
  if (src && src.polygonOffset) { m.polygonOffset = true; m.polygonOffsetFactor = src.polygonOffsetFactor; m.polygonOffsetUnits = src.polygonOffsetUnits; }
  if (cut) {
    m.alphaMap = cut; m.alphaTest = src.alphaTest;
    if (!src.alphaMap) m.userData.alphaInMap = true;
  }
  return m;
}
export const ALPHA_IN_MAP = ['#include <alphamap_fragment>', 'diffuseColor.a *= texture2D( alphaMap, vAlphaMapUv ).a;'];

function b64(u8) {
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

export function installEgo({ ctx, renderer, scene, camera, pipeline, sky, sunDir, W, H, makePipeline }) {
  const T = ctx.town;
  const [ox, oy] = T.origin;
  const gl = renderer.getContext();
  const labelTarget = (w, h) => new THREE.WebGLRenderTarget(w, h, { type: THREE.UnsignedByteType, samples: 0,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
  // a view: an image size with its pipeline, label target and readback buffers. `main` is the canvas-sized camera of
  // q.cam; the cameras of a rig (q.cams) get one view per image size (viewOf below)
  const main = { w: W, h: H, face: false, pipe: pipeline, rt: labelTarget(W, H),
    rgba: new Uint8Array(W * H * 4), rgb: new Uint8Array(W * H * 3), sem: new Uint8Array(W * H) };
  const pipes = [pipeline];
  const glassMats = glassMaterials(ctx);

  // ---------------------------------------------------------------- label materials
  const labelMats = new Map();
  const white = new THREE.MeshBasicMaterial({ toneMapped: false, fog: false });
  white.color.setRGB(1, 1, 1, THREE.LinearSRGBColorSpace);
  function labelMaterial(id, src) {
    const key = `${id}|${flatKey(src)}`;
    let m = labelMats.get(key);
    if (m) return m;
    m = flatLike(src);                                       // src's cut-out, polygon offset, side and depth write
    m.color.setRGB(id / 255, 0, 0, THREE.LinearSRGBColorSpace);
    if (m.userData.alphaInMap) {   // cut-out lives in the colour map's alpha channel
      m.onBeforeCompile = (sh) => { sh.fragmentShader = sh.fragmentShader.replace(...ALPHA_IN_MAP); };
      m.customProgramCacheKey = () => 'label-alpha-a';
    }
    labelMats.set(key, m);
    return m;
  }
  const semOf = (o) => { for (let p = o; p; p = p.parent) if (p.userData.sem !== undefined) return p.userData.sem; return undefined; };

  /** Class ids (base64) of each shot [view, cam] (cam null: the camera as it is), with the materials swapped once. */
  function renderLabels(shots) {
    const { draw, hidden } = passObjects(scene, glassMats);     // the depth pass draws the same objects
    const swaps = draw.map((o) => (o.userData.labelColors ? [o, o.material, o.instanceColor]
      : [o, o.material, o.instanceColor, semOf(o) ?? SEM.building]));
    for (const o of hidden) o.visible = false;
    for (const [o, mat, ic, id] of swaps) {
      if (o.userData.labelColors) { o.material = white; o.instanceColor = o.userData.labelColors; continue; }
      o.material = labelMaterial(id, Array.isArray(mat) ? mat[0] : mat);
      if (o.isInstancedMesh) o.instanceColor = null;
    }
    const bg = scene.background, fog = scene.fog;
    scene.background = null; scene.fog = null;
    renderer.shadowMap.needsUpdate = false;
    camera.layers.enableAll();
    const out = [];
    for (const [v, cam] of shots) {
      if (cam) placeCamera(cam, v.w, v.h);
      renderer.setRenderTarget(v.rt);
      renderer.setClearColor(0x000000, 1.0);
      renderer.clear();
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(v.rt, 0, 0, v.w, v.h, v.rgba);
      for (let i = 0, k = 0; k < v.sem.length; i += 4, k++) v.sem[k] = v.rgba[i];
      out.push(b64(v.sem));
    }
    renderer.setRenderTarget(null);
    scene.background = bg; scene.fog = fog;
    for (const [o, mat, ic] of swaps) { o.material = mat; o.instanceColor = ic; }
    for (const o of hidden) o.visible = true;
    return out;
  }

  // ---------------------------------------------------------------- depth
  let depthPass = null;                                      // src/depth.js, loaded with the first q.depth
  /** Depth codes (base64, uint16 little-endian) of each shot [view, cam], as renderLabels gives the class ids. */
  function renderDepth(shots) {
    depthPass.begin();
    const out = shots.map(([v, cam]) => {
      if (cam) placeCamera(cam, v.w, v.h);
      if (!v.dep) { v.dep = new Uint16Array(v.w * v.h); v.dep8 = new Uint8Array(2 * v.w * v.h); }
      depthPass.draw(camera, v.rt, v.w, v.h, v.rgba, v.dep);
      for (let k = 0; k < v.dep.length; k++) { v.dep8[2 * k] = v.dep[k] & 255; v.dep8[2 * k + 1] = v.dep[k] >> 8; }
      return b64(v.dep8);
    });
    depthPass.end();
    return out;
  }

  // ---------------------------------------------------------------- lighting (per episode)
  const base = { sun: sunDir.clone(), exposure: pipeline.compMat.uniforms.uExposure.value,
    fog: scene.fog ? scene.fog.density : 0 };
  const setExposure = (e) => { for (const p of pipes) p.compMat.uniforms.uExposure.value = e; };
  /** light: {az, el} sun azimuth / elevation (deg, azimuth CCW from KeiSim +x), exposure, fog density. */
  function setLighting(light) {
    if (!light) { sunDir.copy(base.sun); setExposure(base.exposure); if (scene.fog) scene.fog.density = base.fog; }
    else {
      if (light.el !== undefined) {
        const az = light.az * Math.PI / 180, el = light.el * Math.PI / 180;
        sunDir.set(Math.cos(el) * Math.cos(az), Math.sin(el), -Math.cos(el) * Math.sin(az)).normalize();
      }
      if (light.exposure !== undefined) setExposure(light.exposure);
      if (light.fog !== undefined && scene.fog) scene.fog.density = light.fog;
    }
    ctx.shared.uSunDir.value.copy(sunDir);
    if (sky.uniforms && sky.uniforms.uSun) sky.uniforms.uSun.value.copy(sunDir);
  }

  // ---------------------------------------------------------------- cameras
  /** Put cam ({pos, fwd, vfov} in KeiSim's world) on the three.js camera, for a w x h image. */
  function placeCamera(cam, w, h) {
    // KeiSim world (x east, y north, z up) -> three.js (X = x - ox, Y = z, Z = -(y - oy))
    const [cx, cy, cz] = cam.pos, [fx, fy, fz] = cam.fwd;
    camera.fov = cam.vfov; camera.aspect = w / h; camera.near = 0.1; camera.far = 2500;
    camera.updateProjectionMatrix();
    camera.position.set(cx - ox, cz, -(cy - oy));
    camera.up.set(0, 1, 0);
    camera.lookAt(camera.position.x + fx, camera.position.y + fz, camera.position.z - fy);
    if (T.data.hills) {
      camera.position.y += T.elevation(camera.position.z);
      camera.rotateOnWorldAxis(new THREE.Vector3(1, 0, 0), T.gradeAngle(camera.position.z));
    }
    camera.updateMatrixWorld();
  }

  /** The view of a rig camera's image size. The faces of a stitched cylindrical camera (keisim/render/keiview.py) get
   *  their own, without the vignette and the light leak: both are screen-space and would show the seams. */
  const views = new Map();
  function viewOf(w, h, face) {
    const key = `${w}x${h}${face ? ' face' : ''}`;
    let v = views.get(key);
    if (!v) {
      const pipe = makePipeline();
      pipe.setSize(w, h, 1);
      pipe.compMat.uniforms.uExposure.value = pipeline.compMat.uniforms.uExposure.value;
      if (face) pipe.compMat.uniforms.uVignette.value = 0;
      pipes.push(pipe);
      v = { w, h, face, pipe, rt: labelTarget(w, h),
        rgba: new Uint8Array(w * h * 4), rgb: new Uint8Array(w * h * 3), sem: new Uint8Array(w * h) };
      views.set(key, v);
    }
    return v;
  }

  /** RGB (base64) of the w x h image just drawn to the canvas. */
  function readRGB(v) {
    const { rgba, rgb } = v;
    gl.readPixels(0, 0, v.w, v.h, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
    return b64(rgb);
  }

  // ---------------------------------------------------------------- per-frame state
  function setState(q) {
    if (q.light !== undefined) setLighting(q.light);
    const t = q.t || 0;
    ctx.time = t; ctx.shared.uTime.value = t;
    ctx.shared.uGust.value = 0.5 + 0.28 * Math.sin(t * 0.37) + 0.14 * Math.sin(t * 1.13 + 1.7) + 0.08 * Math.sin(t * 2.9 + 0.4);
    placeCamera(q.cam, W, H);
    ctx.player.position.set(camera.position.x, 0, camera.position.z);
    if (ctx.services.actors) ctx.services.actors.update(q.veh || [], q.ped || [], q.bike || []);
    for (const fn of ctx._updates) { try { fn(0, t); } catch (e) { console.error('update error', e); } }
    sky.update(t, camera);            // the sky dome and the sun's shadow box follow q.cam
  }

  /** Render one ego frame: the image of q.cam ({w, h, rgb, sem}), or with q.cams ([{pos, fwd, vfov, w, h, face}])
   *  one image of each camera of a rig ({views: [{w, h, rgb, sem}]}), all in the scene state, sky and shadows of
   *  q.cam. Images are bottom-up rows (OpenGL order), RGB / class id. q.depth: every image also gets dep, its depth
   *  codes (uint16 little-endian); without q.depth the reply is what it was before the depth pass existed, and
   *  nothing of the depth pass is loaded. */
  function render(q) {
    const t0 = performance.now();
    if (q.reset && ctx.services.actors) ctx.services.actors.reset();
    setState(q);
    renderer.info.reset();
    let out;
    if (!q.cams) {
      pipeline.render(scene, camera, sunDir, q.t || 0);
      out = { w: W, h: H, rgb: readRGB(main), sem: null, calls: renderer.info.render.calls };
      if (q.labels) out.sem = renderLabels([[main, null]])[0];
      if (q.depth) out.dep = renderDepth([[main, null]])[0];
    } else {
      const shots = q.cams.map((c) => [viewOf(c.w, c.h, !!c.face), c]);
      const imgs = shots.map(([v, c], i) => {
        placeCamera(c, v.w, v.h);
        renderer.setViewport(0, 0, v.w, v.h);            // the canvas is at least as large as every camera
        ctx.wires.setResolution(v.w, v.h);
        v.pipe.render(scene, camera, sunDir, q.t || 0, { shadows: i === 0, leak: !v.face });
        return { w: v.w, h: v.h, rgb: readRGB(v), sem: null };
      });
      renderer.setViewport(0, 0, W, H);
      ctx.wires.setResolution(pipeline.size.x, pipeline.size.y);
      out = { views: imgs, calls: renderer.info.render.calls };
      if (q.labels) renderLabels(shots).forEach((s, i) => { imgs[i].sem = s; });
      if (q.depth) renderDepth(shots).forEach((s, i) => { imgs[i].dep = s; });
    }
    out.ms = +(performance.now() - t0).toFixed(2);
    return out;
  }
  window.__ego = (q) => {
    if (!q.depth || depthPass) return render(q);
    // the first depth image: load the depth pass, then answer (a promise this once; tools/ego_server.mjs awaits it)
    return import('./depth.js').then(({ createDepthPass }) => { depthPass = createDepthPass({ renderer, scene, glassMats }); return render(q); });
  };
  window.__egoWarmup = () => {          // compile every program variant once (both passes)
    const c = T.views && T.views[0] ? T.views[0] : { x: 0, z: 0, yaw: 0 };
    const x = c.x + ox, y = oy - c.z;
    window.__ego({ cam: { pos: [x, y, 1.55], fwd: [1, 0, -0.1], vfov: 61.6 }, t: 0, labels: true });
    return true;
  };
}

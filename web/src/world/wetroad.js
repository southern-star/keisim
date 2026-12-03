// 雨上がりの濡れた路面 — opt-in (?wet=1), on top of roads.js (and roaddeco.js with ?roads=detail): the road darkens
// and mirrors the painted sky by a Fresnel term, the sun glints off it in a streak, puddles lie along the kerbs, in
// the wheel paths and at junction corners, and the sidewalks are darker. The sky and the light stay as they are
// (after the rain). Nothing is moved or added that stands up: KeiSim's geometry is unchanged, and without ?wet the
// module is not loaded at all (the look the KeiView-trained driving models know).
import * as THREE from 'three';
import { SIDEWALK_Y } from '../town.js';
import { flatShapes } from '../lib/rings.js';
import { SEM } from '../ego.js';

const TAU = Math.PI * 2;

const VERT = /* glsl */`
  #include <common>
  #include <fog_pars_vertex>
  varying vec3 vW;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec4 w = modelMatrix * vec4(position, 1.0);
    vW = w.xyz;
    vec4 mvPosition = viewMatrix * w;
    gl_Position = projectionMatrix * mvPosition;
    #include <fog_vertex>
  }`;

const FRAG = /* glsl */`
  #include <common>
  #include <fog_pars_fragment>
  uniform vec3 uSun, uZenith, uMid, uHorizon, uDark, uSunCol;
  uniform float uDarkA, uRefl, uPuddle, uRough;
  uniform sampler2D uMask;
  varying vec3 vW;
  varying vec2 vUv;
  float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  vec3 sky(vec3 r) {                     // the dome's gradient (core/sky.js), seen in the water
    float h = max(r.y, 0.0);
    vec3 c = mix(uHorizon, uMid, smoothstep(0.0, 0.22, h));
    return mix(c, uZenith, smoothstep(0.22, 0.75, h));
  }
  void main() {
    float m = uPuddle > 0.5 ? texture2D(uMask, vUv).r : 1.0;
    float mask = uPuddle > 0.5 ? smoothstep(0.32, 0.5, m) : 1.0;      // a crisp, cel-like water edge
    if (mask < 0.02) discard;
    float rim = uPuddle > 0.5 ? smoothstep(0.32, 0.42, m) * (1.0 - smoothstep(0.42, 0.6, m)) : 0.0;
    // how wet: patches where the surface is only damp (not for puddles)
    float wet = uPuddle > 0.5 ? 1.0 : smoothstep(0.25, 0.75, n2(vW.xz * 0.11) * 0.7 + n2(vW.xz * 0.6) * 0.3);
    // a rough surface: the normal wobbles (more along the road's grain than across), puddles are flat
    vec2 g = vec2(n2(vW.xz * vec2(3.1, 0.9)) - 0.5, n2(vW.xz * vec2(0.9, 3.1) + 7.0) - 0.5) * uRough * (1.0 - uPuddle);
    vec3 N = normalize(vec3(g.x, 1.0, g.y));
    vec3 V = normalize(cameraPosition - vW);
    vec3 R = reflect(-V, N);
    float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    float k = uRefl * mix(0.35 + 0.65 * wet, 1.0, uPuddle);
    float refl = clamp(fres * k * mix(1.0, 1.6, uPuddle), 0.0, 1.0);   // still water mirrors more at grazing angles
    float s = max(dot(R, uSun), 0.0);
    // the sun: a sharp spot in the still water of a puddle, a spread-out glare on the rough road
    vec3 glint = uSunCol * (pow(s, mix(400.0, 3000.0, uPuddle)) * 2.5 + (1.0 - uPuddle) * pow(s, 40.0) * 0.3) * (0.4 + 0.6 * wet);
    vec3 col = mix(uDark, sky(R), refl) + glint + vec3(0.85, 0.9, 0.95) * rim * 0.45;   // the bright rim of a puddle
    float a = clamp(uDarkA * (0.45 + 0.55 * wet) + refl * 0.85 + dot(glint, vec3(0.33)), 0.0, 0.97) * mask;
    gl_FragColor = vec4(col, a);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    #include <fog_fragment>
  }`;

function seeded(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** Puddle shapes: four irregular blobs in a 2 x 2 atlas (opaque canvas, white = water; soft rim). */
function puddleMask(ctx) {
  const R = seeded(9157);
  return ctx.tex.draw(512, 512, (g, w) => {
    g.fillStyle = '#000000'; g.fillRect(0, 0, w, w);
    const c = w / 2;
    for (let k = 0; k < 4; k++) {
      const ox = (k % 2) * c, oy = Math.floor(k / 2) * c;
      g.save(); g.filter = 'blur(5px)';
      for (let b = 0; b < 5 + k; b++) {           // overlapping lobes
        const x = ox + c * (0.3 + R() * 0.4), y = oy + c * (0.3 + R() * 0.4);
        g.fillStyle = '#ffffff'; g.beginPath();
        g.ellipse(x, y, c * (0.1 + R() * 0.16), c * (0.08 + R() * 0.12), R() * Math.PI, 0, TAU); g.fill();
      }
      g.restore();
    }
  }, { key: 'kv_wet_puddles', srgb: false });
}

export function build(ctx) {
  const T = ctx.town;
  const R = ctx.rng('kv-wet:' + T.data.seed + ':' + (T.data.style || ''));
  const LH = T.cfg.left_hand_traffic === false ? -1 : 1;
  const sky = (ctx.sky && ctx.sky.uniforms) || {};                 // core/sky.js (absent in the node check)
  const skyCol = (k, c) => (sky[k] ? sky[k].value.clone() : new THREE.Color(c));
  const sunDir = (sky.uSun && sky.uSun.value) || ctx.sunDir || new THREE.Vector3(0.4, 0.8, 0.3).normalize();
  const mask = puddleMask(ctx);
  const stats = {};
  const count = (k, n = 1) => { stats[k] = (stats[k] || 0) + n; };

  const material = (o) => new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, {
      uSun: { value: sunDir.clone() },
      uZenith: { value: skyCol('uZenith', '#4f8fd6') },
      uMid: { value: skyCol('uMid', '#8fbde9') },
      uHorizon: { value: skyCol('uHorizon', '#dfe9f2') },
      uSunCol: { value: new THREE.Color('#fff0dc') },
      uDark: { value: new THREE.Color(o.dark) },
      uDarkA: { value: o.darkA }, uRefl: { value: o.refl }, uPuddle: { value: o.puddle ? 1 : 0 }, uRough: { value: o.rough },
      uMask: { value: mask },
    }]),
    vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, fog: true, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: o.offset, polygonOffsetUnits: o.offset * 2,
  });
  const add = (geo, mat, name, sem, order) => {
    const m = new THREE.Mesh(geo, mat);
    m.name = name; m.renderOrder = order; m.receiveShadow = false; m.castShadow = false; m.userData.semClass = sem;
    ctx.noOutline(m); ctx.noBatch(m); ctx.addStatic(m);
    return m;
  };
  const merged = (geos) => { const g = ctx.geo.mergeGeometries(geos, false); geos.forEach((x) => x.dispose()); return g; };

  // ---------------------------------------------------------------- the wet film over the road and the sidewalks
  const svc = ctx.services.roads || {};
  if (svc.roadShapes && svc.roadShapes.length) {
    add(merged(flatShapes(svc.roadShapes, 0.0047, 1)),
      material({ dark: '#26282e', darkA: 0.42, refl: 0.9, rough: 0.35, offset: -1 }), 'wet-road', SEM.road, 2);
    count('wet road');
  }
  if (svc.walkShapes && svc.walkShapes.length) {
    add(merged(flatShapes(svc.walkShapes, SIDEWALK_Y + 0.006, 1)),
      material({ dark: '#5a5650', darkA: 0.22, refl: 0.35, rough: 0.6, offset: -1 }), 'wet-sidewalk', SEM.sidewalk, 2);
    count('wet sidewalks');
  }

  // ---------------------------------------------------------------- puddles
  const P = [], U = [], I = [];
  const quad = (x, z, fx, fz, w, l, k) => {          // flat quad (x, z), forward (fx, fz); atlas cell k
    const rx = -fz, rz = fx, a = w / 2, b = l / 2, n = P.length / 3, u0 = (k % 2) * 0.5, v0 = 0.5 - Math.floor(k / 2) * 0.5;
    for (const [s, t, u, v] of [[-a, -b, u0, v0], [a, -b, u0 + 0.5, v0], [a, b, u0 + 0.5, v0 + 0.5], [-a, b, u0, v0 + 0.5]]) {
      P.push(x + rx * s + fx * t, 0.0095, z + rz * s + fz * t); U.push(u, v);
    }
    I.push(n, n + 1, n + 2, n, n + 2, n + 3);
  };
  const puddle = (x, z, fx, fz, w, l) => { quad(x, z, fx, fz, w, l, Math.floor(R() * 4)); count('puddles'); };
  for (const r of T.roads) {
    if (r.len < 8) continue;
    const laneOut = r.oneway ? r.laneW / 2 : r.laneW;
    // along the kerbs, where the water runs to the gutters
    for (const sg of [1, -1]) {
      for (let s = 4 + R() * 10; s < r.len - 4; s += 9 + R() * 22) {
        if (R() < 0.35) continue;
        const w = 0.8 + R() * 0.9, f = r.at(s), lat = sg * (r.hw - 0.08 - w / 2 - R() * 0.3);   // inside the road edge
        puddle(f.x + f.nx * lat, f.z + f.nz * lat, f.tx, f.tz, w, 1.6 + R() * 3.2);
      }
    }
    // in the wheel paths of worn roads, now and then
    if (r.kind !== 'main') {
      for (let s = 6 + R() * 15; s < r.len - 6; s += 14 + R() * 30) {
        const f = r.at(s), dir = R() < 0.5 ? 1 : -1;
        const lat = r.oneway ? (R() - 0.5) * 1.6 : dir * LH * (laneOut / 2 + (R() < 0.5 ? -1 : 1) * laneOut * 0.23);
        puddle(f.x + f.nx * lat, f.z + f.nz * lat, f.tx, f.tz, 0.5 + R() * 0.5, 1.2 + R() * 2.4);
      }
    }
  }
  // at the kerbs where the roads meet the junctions
  for (const j of T.junctions) {
    const arms = T.roads.filter((r) => r.a === j.id || r.b === j.id);
    for (const r of arms) {
      if (R() < 0.45) continue;
      const w = 1.0 + R() * 0.8, atA = r.a === j.id, f = r.at(atA ? 2.5 : r.len - 2.5), sg = R() < 0.5 ? 1 : -1;
      const lat = sg * (r.hw - 0.1 - w / 2);          // at the kerb, just before the junction mouth
      puddle(f.x + f.nx * lat, f.z + f.nz * lat, f.tx, f.tz, w, 1.6 + R() * 1.8);
    }
  }
  if (I.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(P.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2));
    g.setIndex(I);
    add(g, material({ dark: '#262a33', darkA: 0.78, refl: 1.0, rough: 0, puddle: true, offset: -1 }), 'puddles', SEM.road, 3);
  }
  ctx.services.wetroad = stats;
}

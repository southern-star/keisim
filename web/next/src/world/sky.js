// The sky dome: the atmosphere table, thin morning cloud and the sun's disc.
import * as THREE from 'three';
import { makeMaterial } from '../engine/core.js';

/** clouds: how much of the thin cloud there is (1: as over the forest). */
export function buildSky(world, clouds = 1) {
  const m = makeMaterial({
    name: 'sky', unlit: true, shadow: false, noUv: true, side: THREE.DoubleSide,
    place: 'vec3 D0 = normalize(P); W = uCam + D0 * 2600.; Wp = W; N = -D0;', vertEnd: 'gl_Position.z = gl_Position.w;',
    frag: /* glsl */`
      vec3 D = normalize(vW - uCam); vec3 c = skyRadiance(vec3(D.x, max(D.y, -.02), D.z));
      if (D.y > .01) {
        vec2 q = D.xz / (D.y + .12) * 1.15 + uTime * .0006; float n = fbm(q * vec2(1.1, 2.4) + 3.) * .65 + fbm(q * 3.7) * .35, k = smoothstep(.47, .78, n) * smoothstep(.02, .22, D.y);
        float sc = dot(D, uSunDir); vec3 lit = uSunE * (.045 + .20 * pow(sat(sc), 14.)) + uSH[0] * 1.05; c = mix(c, lit, k * ${(0.62 * clouds).toFixed(3)});
      }
      float a = acos(clamp(dot(D, uSunDir), -1., 1.)); c += uSunE * 60. * smoothstep(.0050, .0042, a) * step(uForwardFog, .5) + uSunE * .35 * exp(-a * 26.);
      if (uForwardFog > .5) { vec4 f = fogBetween(uCam, uCam + D * 2600., .6); c = c * f.a + f.rgb; }
      s.emissive = c; s.Ng = vec3(0., 1., 0.);`,
  });
  const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 2), m); mesh.frustumCulled = false; mesh.renderOrder = 50; world.add(mesh, { shadow: false }); return mesh;
}

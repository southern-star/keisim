// The exported road union stays the mirror's only footprint. Kerbs, the raised
// sidewalk, stop bars and the six crossings keep their original geometry.
import * as THREE from 'three';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { SEM } from '../ego.js';

const asphalt = {
  name: 'Yoimachi asphalt',
  uniforms: {
    ...Reflector.ReflectorShader.uniforms,
    wet: { value: true }, origin: { value: new THREE.Vector2() },
  },
  vertexShader: `
    uniform mat4 textureMatrix;
    varying vec3 world;
    varying vec4 mirror;
    void main() {
      world = (modelMatrix * vec4(position, 1.)).xyz;
      mirror = textureMatrix * vec4(position, 1.);
      gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.);
    }`,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform bool wet;
    uniform vec2 origin;
    varying vec3 world;
    varying vec4 mirror;
    float hash(vec2 p) {
      vec3 q = fract(vec3(p.xyx) * vec3(.1031,.11369,.13787));
      q += dot(q, q.yzx + 19.19);
      return fract((q.x + q.y) * q.z);
    }
    float noise(vec2 p) {
      vec2 i = floor(p), f = fract(p);
      f = f*f*(3.-2.*f);
      return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
                 mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
    }
    void main() {
      vec2 p = world.xz - origin;
      float dist = distance(world,cameraPosition);
      vec3 V = normalize(cameraPosition - world);
      float grain = (noise(p*83.)-.5)*.69 + (noise(p*29.)-.5)*.48;
      grain *= 1.-smoothstep(10.,64.,dist);
      float aggregate = .68*noise(p*2.2) + .32*noise(p*8.);
      float patches = noise(p*.62)*.55 + noise(p*.17)*.45;
      float pools = smoothstep(.45,.66, patches + .20*(aggregate-.5));
      vec3 albedo = vec3(.048,.063,.103)*(.52 + .50*aggregate + .45*patches + grain);
      // Broad spill around the two electronic billboards at the main junction.
      albedo += vec3(.095,.002,.032)*exp(-length(p-vec2(-13.,-12.))*.092);
      albedo += vec3(.004,.068,.115)*exp(-length(p-vec2(14.,-10.))*.092);
      albedo += vec3(.071,.013,.006)*exp(-length(p-vec2(16.,14.))*.12);
      albedo += vec3(.004,.066,.049)*exp(-length(p-vec2(-16.,14.))*.12);
      // Storefront light pools continue down the two lanes beyond the central screen.
      float east = p.x-101.;
      float lane = exp(-.078*abs(east))*(.6+.4*cos(.67*p.y));
      albedo += lane*vec3(.094,.009,.06)*smoothstep(12.,25.,-p.y)*(1.-smoothstep(146.,180.,-p.y));
      albedo += lane*vec3(.126,.038,.005)*smoothstep(12.,25.,p.y)*(1.-smoothstep(131.,153.,p.y));
      vec3 col = albedo;
      if (wet) {
        // A rough, anisotropic reflection broken up by stones and shallow puddles.
        vec2 uv = mirror.xy/mirror.w;
        float spread = (.014-.011*pools) * (.32+.68*smoothstep(0.,.35,V.y));
        float ripple = (noise(p*vec2(3.,6.))-.5)*.65 + (noise(p*16.)-.5)*.62 + grain;
        uv += vec2((aggregate-.5)*.38+grain*.46, ripple*2.4)*spread;
        vec2 blur = vec2(.0015,spread*(1.15+grain));
        vec3 glow = texture2D(tDiffuse,uv).rgb*.27;
        for (int i=1; i<=3; i++) {
          vec2 offset = blur * float(i) * .55;
          glow += (texture2D(tDiffuse,uv+offset).rgb + texture2D(tDiffuse,uv-offset).rgb)
                  * (.195 - .037*float(i));
        }
        float fresnel = pow(1.-clamp(V.y,0.,1.),3.);
        col = albedo*.46 + glow * (.13+.22*fresnel+.19*pools) * (.84+grain*.52);
      }
      gl_FragColor = vec4(mix(col, vec3(.086,.077,.21),smoothstep(65.,285.,dist)),1.);
    }`,
};

export function layAsphalt(ctx, center) {
  const get = name => ctx.staticRoot.getObjectByName(name);
  // The optional red junction fills have their own depth bias and obscure
  // diagonal crossings as well as the asphalt underneath them.
  get('coloured-pavement')?.removeFromParent();
  const road = get('road');
  if (!road) return; // --only neon
  // Reflector uses local +Z as its normal and includes the model transform
  // in textureMatrix. Compensate in the mesh, preserving the world vertices.
  const width = ctx.quality.name === 'ultra' ? 2560 : 1536;
  const surface = new Reflector(road.geometry.rotateX(Math.PI / 2), {
    shader: asphalt, textureWidth: width, textureHeight: width*9/16, multisample: 0,
  });
  surface.rotation.x = -Math.PI / 2;
  surface.name = 'road';
  surface.userData.semClass = SEM.road;
  surface.userData.solidSurface = true;
  surface.camera.layers.enableAll();
  const reflect = surface.onBeforeRender, asphaltMaterial = surface.material;
  surface.material.uniforms.origin.value.set(...center);
  surface.material.uniforms.wet.value = ctx.neon.wet;
  surface.onBeforeRender = (renderer, scene, camera) => {
    if (ctx.neon.wet && !scene.overrideMaterial && surface.material === asphaltMaterial) {
      reflect(renderer, scene, camera);
    }
  };
  road.removeFromParent();
  ctx.addStatic(ctx.noOutline(ctx.noBatch(surface)));

  for (const [name, color, opacity] of [
    ['paint', '#bdc9e3', .74], ['paint-yellow', '#ffae39', .89],
    ['gutter', '#404768', 1], ['kerb-top', '#9598af', 1], ['kerb-face', '#555978', 1],
    ['sidewalk', '#676789', 1],
  ]) {
    const o = get(name);
    if (!o) continue;
    o.userData.semClass = name.startsWith('paint') ? SEM.marking : name === 'gutter' ? SEM.road : SEM.sidewalk;
    o.material = new THREE.MeshBasicMaterial({
      color, map: o.material.map, transparent: opacity < 1, opacity, polygonOffset: true, polygonOffsetFactor: -1,
    });
  }
  ctx.neon.setWet = wet => {
    ctx.neon.wet = wet;
    surface.material.uniforms.wet.value = wet;
  };
}

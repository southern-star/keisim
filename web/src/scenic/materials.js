// World-space textures for the scenic drives. One seamless noise atlas for the
// rock faces, asphalt, sea and sky. The red channel has relief at every scale,
// green has soft grain, blue is the aggregate. No image or tile downloads.
import * as THREE from 'three';

export function noiseAtlas(random) {
  const n = 512, pixels = new Uint8Array(n * n * 4);
  const noise = new Float32Array(n * n);
  const lerp = (a, b, f) => a + (b - a) * f;
  const smooth = x => x * x * (3 - 2 * x);
  for (let step = 64; step >= 1; step /= 2) {
    const size = n / step;
    const tile = Float32Array.from({ length: size * size }, () => random() - .5);
    const at = (x, y) => tile[(y % size) * size + x % size];
    for (let y = 0, i = 0; y < n; y++) {
      const b = Math.floor(y / step), v = smooth(y / step - b);
      for (let x = 0; x < n; x++, i++) {
        const a = Math.floor(x / step), u = smooth(x / step - a);
        const val = lerp(lerp(at(a,b), at(a+1,b), u), lerp(at(a,b+1), at(a+1,b+1), u), v);
        noise[i] += val * Math.pow(step / 64, .58);
        if (step === 8) pixels[i * 4 + 1] = 255 * (val + .5);
        if (step === 1) {
          pixels[i * 4] = Math.max(0, Math.min(255, 128 + noise[i] * 180));
          pixels[i * 4 + 2] = 255 * (val + .5);
          pixels[i * 4 + 3] = 255;
        }
      }
    }
  }
  const tex = new THREE.DataTexture(pixels, n, n);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

// Keep ordinary three.js materials for lighting, shadows and the KeiView
// class/depth passes. UVs carry distances in metres, not tile coordinates.
function detail(mat, uniforms, shader) {
  mat.customProgramCacheKey = () => shader;
  mat.onBeforeCompile = s => {
    Object.assign(s.uniforms, uniforms);
    const vars = 'varying vec3 scPos; varying vec2 scUV;\n';
    s.vertexShader = vars + s.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      #ifdef USE_INSTANCING
        scPos = (modelMatrix * instanceMatrix * vec4(position, 1.)).xyz;
      #else
        scPos = (modelMatrix * vec4(position, 1.)).xyz;
      #endif
      scUV = uv;
    `);
    s.fragmentShader = vars + `
      uniform sampler2D atlas;
      uniform vec3 tint, stone, grass, solar, skyColor;
      uniform float snow, gravel, time, dusk, lane;
      vec3 tex(vec2 p) { return texture2D(atlas, p).rgb; }
    ` + s.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n' + shader);
  };
  return mat;
}

export function materials(atlas, T, sunDir, time, palette) {
  const name = T.data.scenic.theme;
  const c = hex => ({ value: new THREE.Color(hex) });
  const uniforms = {
    atlas: {value:atlas}, solar: {value:sunDir}, time, lane: {value:T.roads[0].laneW},
    stone: c(palette.rock), grass: c(palette.green), skyColor: c(palette.haze), tint: c(palette.water),
    snow: {value:+(name === 'alpine')}, gravel: {value:+(name === 'lake')}, dusk: {value:+(name === 'sunset')},
  };
  const road = detail(new THREE.MeshStandardMaterial({ color: palette.asphalt, roughness: .86 }), uniforms, `
    vec2 st = scUV;
    vec3 grit = tex(st * .116);
    vec3 wear = tex(st * vec2(.124,.014));
    float offset = abs(st.x) - lane * .5 + (wear.r - .5)*.06;
    float track = abs(abs(offset) - .86);
    float rubber = 1. - smoothstep(.02,.52,track);
    float dust = smoothstep(lane-.06, lane+.56,abs(st.x) + grit.g*.1);
    float chips = tex(st*.059).b;
    float joint = abs(fract((st.y + grit.r * .44 + grit.g * .09 + st.x*.21) / 14.) - .5);
    float crack = 1. - smoothstep(.0007,.002+fwidth(joint),joint);
    float rough = .95 + (wear.r-.5)*.19 + (grit.b-.5)*.52 + (grit.r-.5)*.18 + (grit.g-.5)*.10;
    rough += gravel * (.85*(chips-.5) + .27*(grit.g-.5));
    rough *= 1.-rubber*(.14+.06*wear.g) - crack*(.2+.18*grit.r)*(1.-gravel);
    diffuseColor.rgb = mix(diffuseColor.rgb * rough, stone * (.6 + grit.r), dust * .48);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.71,.77,.84), snow * dust * (.35 + .55*grit.g));
  `);
  const paint = color => detail(new THREE.MeshLambertMaterial({color, polygonOffset:true, polygonOffsetFactor:-1,
    polygonOffsetUnits:-2}), uniforms, `
    vec3 n = tex(scPos.xz * .2);
    diffuseColor.rgb *= .76 + .16*n.g + .16*n.b - .45*smoothstep(.76,.99,n.r);
  `);
  const ground = detail(new THREE.MeshLambertMaterial({side:THREE.DoubleSide}), uniforms, `
    vec3 p = scPos;
    vec2 plane = p.xz + p.y*vec2(.33,.21);
    vec2 face = vec2(p.z*.92+p.x*.27,p.y*.95-p.z*.14);
    float steep = 1. - smoothstep(.4,.9,abs(inverseTransformDirection(normalize(vNormal),viewMatrix).y));
    vec3 a = mix(tex(plane*.021),tex(face*.021),steep);
    vec3 b = mix(tex(plane*.16),tex(face*.16),steep);
    vec3 grain = mix(tex(plane*.082),tex(face*.082),steep);
    float strata = p.y + p.x*.29 + p.z*.14 + a.r*1.9 + b.r*.18;
    vec2 uvRock = vec2((p.x*.4+p.z)*.27, strata*.72);
    vec3 fissure = tex(uvRock*.38);
    vec2 folds = vec2(strata*.55 + a.r*1.3, p.z*.16 + a.r*.36);
    float pocket = tex(folds*.31+fissure.r*.06).r;
    float occlusion = smoothstep(.13,.52,pocket*.52+fissure.g*.22+grain.r*.26);
    float bands = .62 + .45*smoothstep(.09,.55,fract(strata*.32+fissure.g*.048));
    vec3 seam = tex(vec2((p.x + p.z)*.038, strata * .24));
    float layer = smoothstep(.35,.62,seam.r);
    float cleft = smoothstep(.32,.7,abs(a.r-.51)+.33*grain.r);
    float relief = .60+.5*a.r + .36*(b.r-.5) + .21*layer + .19*(grain.g-.5) - .25*cleft;
    vec3 rock = stone * vec3(1.04,.98,.91) * relief;
    rock *= mix(vec3(.73,.70,.70),vec3(1.26,1.23,1.17),seam.g*.47+grain.r*.53);
    rock *= mix(.27,1.14,occlusion)*(.87+.29*fissure.g + .19*(grain.b-.5));
    rock *= mix(bands,1.,.32+.6*smoothstep(.3,.58,scUV.y));
    rock *= .55+.71*smoothstep(.14,.8,tex(plane*.008).g);
    rock *= mix(1.,.74 + .45*grain.g + .26*(b.b-.5),steep);
    float growth = smoothstep(.45,.62,scUV.y + (a.r-.5)*.62 + (b.g-.5)*.23 + (b.b-.5)*.1);
    vec3 plants = grass * (.41 + .66*a.g + .31*grain.r + .33*(b.g-.5));
    plants *= mix(vec3(.70,1.,.86),vec3(1.26,1.06,.88),b.r);
    vec3 base = mix(rock,plants,growth);
    base = mix(base, stone*(.55+.6*b.r), .62*(1.-smoothstep(.08,.72,scUV.x)));
    base *= .84 + .31*b.b;
    base *= 1. - .22*steep;
    base *= 1.-.21*(1.-smoothstep(0.,1.5,scUV.x));
    base *= .58+.42*smoothstep(-.5,4.,p.y);
    diffuseColor.rgb = mix(base, vec3(.79,.84,.91)*(.88+.18*a.r), snow*smoothstep(.19,.36,scUV.y+.35*(a.r-.5)+.15*(b.g-.5)));
  `);
  const sea = detail(new THREE.MeshBasicMaterial({side:THREE.DoubleSide}), uniforms, `
    vec2 p = scPos.xz;
    vec2 drift = vec2(time*.005,time*-.003);
    vec3 swell = tex(p * .009 + drift);
    vec3 wave = tex(p * vec2(.028,.053) - drift*2.);
    vec3 fine = tex(p * vec2(.022,.093) + drift*2. + swell.rr*.04);
    vec3 view = normalize(cameraPosition - scPos);
    vec2 slope = vec2(wave.r+fine.g*.45, fine.r+wave.g*.35)-vec2(.725,.675);
    vec3 norm = normalize(vec3(slope.x*.18,1.,slope.y*.21));
    vec3 refl = reflect(-view,norm);
    float fres = pow(1. - max(dot(norm,view),0.),4.);
    float shine = max(dot(refl,solar),0.);
    float glint = pow(shine,380.)*2.2 + .4*pow(shine,38.);
    float shore = max(0.,scUV.x + swell.r*7. + wave.g*2. - 4.);
    vec3 reef = mix(vec3(.032,.44,.41),tint,smoothstep(1.,48.,shore));
    float s = smoothstep(.25,.9,swell.r*.69+wave.g*.31);
    vec3 water = mix(reef,tint,.38*s + gravel*.88)*(.72 + s*.48 + .22*(fine.g-.5));
    float foam = (1. - smoothstep(.2, 10., shore - 1.5*sin(shore*1.6-time*1.4+swell.r*5.)));
    foam *= smoothstep(.2,.64,wave.g*.32+fine.r*.4+fine.g*.33+foam*.3);
    foam += .55*smoothstep(.79,.99,wave.g*.34+fine.g*.42+fine.r*.29);
    water = mix(water,skyColor,.04+fres*.68);
    water += glint*mix(vec3(1.,.94,.8),vec3(1.,.59,.26),dusk);
    diffuseColor.rgb = mix(water,vec3(.86,.93,.93),clamp(foam,0.,1.)*(1.-gravel*.88));
  `);
  const ridge=detail(new THREE.MeshLambertMaterial({vertexColors:true,side:THREE.DoubleSide}),uniforms,`
    vec3 c=tex((scPos.xz+scPos.y*vec2(.32,.81))*.005);
    diffuseColor.rgb*=.66+.47*c.r+.23*c.g;
  `);
  const rock=detail(new THREE.MeshLambertMaterial(),uniforms,`
    vec2 st=scPos.xz+scPos.y*vec2(.6,.51);
    vec3 chips=tex(st*.42);
    float mottled=.58+.77*tex(st*.095).r+.36*(chips.g-.5)+.22*(chips.b-.5);
    diffuseColor.rgb*=mottled;
    diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.65,.71,.81),snow*smoothstep(.42,.91,inverseTransformDirection(normalize(vNormal),viewMatrix).y+chips.r*.27));
  `);
  return { road, rock, ridge, white:paint('#f4f0d9'), yellow:paint('#ecac39'), ground, sea };
}

// Replace the spring dome's sky colour only. Its shadow box, sun & clock are
// still updated by KeiView, including when KeiEnv supplies its own light.
export function skyColors(sky, atlas, palette) {
  const u = sky.uniforms;
  u.uFog.value.set(palette.haze);
  u.uZenith.value.set(palette.top);
  u.uMid.value.set(palette.low);
  u.uWarm.value.set(palette.sun);
  u.atlas = {value:atlas};
  sky.mesh.material.fragmentShader = `
    varying vec3 vDir;
    uniform sampler2D atlas;
    uniform vec3 uSun,uFog,uMid,uZenith,uWarm;
    uniform float uTime;
    float body(vec2 p) {
      float a = texture2D(atlas,p*.133).r;
      return a*.68 + texture2D(atlas,p*.31+vec2(.18,.4)).r*.23
        + texture2D(atlas,p*1.22).r*.09;
    }
    void main() {
      vec3 d=normalize(vDir);
      float h=max(0., d.y), sd=max(0.,dot(d,uSun));
      vec3 col=mix(uFog,uMid,1.-exp(-h*7.));
      col=mix(col,uZenith,smoothstep(.035,.72,h));
      col+=uWarm*(pow(sd,7.)*.32+pow(sd,72.)*.44+pow(sd,670.)*.65);
      vec2 p=d.xz/(h+.07)*vec2(.54,1.1)+vec2(.002*uTime,.0);
      float n=body(p);
      float cloud=smoothstep(.48,.67,n)*smoothstep(.0,.12,h);
      float core=smoothstep(.46,.70,n+body(p+uSun.xz*.08)*.12);
      float edge=clamp(.54+(n-body(p+uSun.xz*.058))*3.6,0.,1.);
      vec3 clouds=mix(uFog*.60, uWarm*(1.04+pow(sd,9.)), edge*.52+core*.48);
      col=mix(col,clouds,cloud*.93);
      col+=uWarm*(2.5*smoothstep(.99986,.99996,sd));
      gl_FragColor=vec4(col,1.);
      #include <colorspace_fragment>
    }`;
}

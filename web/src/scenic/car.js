// Use KeiView's lofted sedan. Unlike the small traffic models it is always
// close to the camera, so its wheels turn and the windows reflect the sky.
import * as THREE from 'three';
import {buildCar2} from '../world/cars2.js';

export function tourCar(sky) {
  const car=new THREE.Group(), angle={value:0};
  const paint=new THREE.MeshPhysicalMaterial({color:'#f5f5f3',metalness:.16,roughness:.22,clearcoat:.75});
  const glass=new THREE.MeshStandardMaterial({color:'#102031',roughness:.12,metalness:.5});
  for(const [mat,strength] of [[glass,.52],[paint,.18]]) {
    mat.customProgramCacheKey=()=>String(strength);
    mat.onBeforeCompile=s=>{
      s.uniforms.skyTint=sky.uniforms.uMid;
      s.uniforms.scenery=sky.uniforms.atlas;
      s.uniforms.sunDir=sky.uniforms.uSun;
      s.fragmentShader='uniform vec3 skyTint,sunDir;uniform sampler2D scenery;\n'+s.fragmentShader.replace('#include <opaque_fragment>',`
        vec3 R=inverseTransformDirection(reflect(-normalize(vViewPosition),normal),viewMatrix);
        float f=pow(1.-max(0.,dot(normal,normalize(vViewPosition))),3.);
        vec2 sampleAt=R.xz/(.24+abs(R.y));
        float cloud=smoothstep(.45,.77,texture2D(scenery,sampleAt*.27).r);
        float skyLine=smoothstep(.10,.16,R.y+.12*cos(R.x*9.)+.07*cloud);
        float lit=pow(max(0.,dot(R,sunDir)),48.);
        vec3 reflection=mix(skyTint,vec3(.92),.66*cloud+pow(1.-abs(R.y),4.)*.3);
        outgoingLight += ${strength}*(.58+1.2*f)*skyLine*reflection + vec3(lit);
        outgoingLight += .035*smoothstep(.1,.5,R.y)*(1.-smoothstep(.5,.86,R.y));
        #include <opaque_fragment>`);
    };
  }
  const colors={trim:'#262830',interior:'#151519',seat:'#393a42',plateW:'#ecede6',tire:'#19191a',hub:'#c1c6cf',head:'#ebf0f8'};
  const mats={body:paint,glass,tail:new THREE.MeshStandardMaterial({color:'#ad1010',emissive:'#770708'})};
  for(const [key,color] of Object.entries(colors)){
    const m=new THREE.MeshStandardMaterial({color,roughness:key==='hub'?.3:.65,metalness:key==='hub'?.48:0});
    if(['hub','trim','tire'].includes(key)) {
      // The 4.62 m sedan's axles and tyre radius in cars2.js. Restrict
      // rotation to the rims and tread, leaving the wheel arches untouched.
      m.onBeforeCompile=s=>{
        s.uniforms.spin=angle;
        s.vertexShader='uniform float spin;\n'+s.vertexShader.replace('#include <begin_vertex>',`
          #include <begin_vertex>
          vec2 axle=vec2(.31,position.z>0.?1.46:-1.36);
          vec2 v=position.yz-axle;
          if (abs(position.x)>.65 && length(v)<.315)
            transformed.yz=axle+mat2(cos(spin),sin(spin),-sin(spin),cos(spin))*v;`);
      };
    }
    mats[key]=m;
  }
  const {parts,tails}=buildCar2(0,4.62,1.9,1.34,[236,237,240],4,{type:'sedan',work:null,wheel:'spoke5',driver:false});
  for(const [geo,key] of [...parts,...tails.map(g=>[g,'tail'])]) {
    const mesh=new THREE.Mesh(geo,mats[key] || mats.trim);
    mesh.castShadow=mesh.receiveShadow=true;
    car.add(mesh);
  }
  const shadow=new THREE.Mesh(new THREE.PlaneGeometry(3,6),new THREE.ShaderMaterial({
    transparent:true,depthWrite:false,
    vertexShader:'varying vec2 v;void main(){v=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:'varying vec2 v;void main(){gl_FragColor=vec4(.006,.009,.018,(1.-smoothstep(.46,1.,length(v*v)))*.63);}'
  }));
  shadow.rotation.x=-Math.PI/2;shadow.position.y=.024;car.add(shadow);
  return {car,angle};
}

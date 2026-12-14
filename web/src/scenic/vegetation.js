import * as THREE from 'three';
import {instances} from './road.js';
import {SEM} from '../ego.js';

// A cluster of crossed boughs, each with a different tilt. The cut-out
// branches cast broken shadows and carry through to the semantic pass.
function foliage(rnd, conifer) {
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=256;
  const g=canvas.getContext('2d');
  function twig(x,y,a,len,depth) {
    const X=x+Math.sin(a)*len, Y=y-Math.cos(a)*len;
    const tone=Math.floor(146+rnd()*109);
    g.lineWidth=depth?depth*1.3:1.8;
    g.strokeStyle='rgb('+tone+','+tone+','+tone+')';
    g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke();
    if(!depth) {
      g.fillStyle=g.strokeStyle;
      g.beginPath();g.ellipse(X,Y,2+rnd()*2,5+rnd()*4,a,0,Math.PI*2);g.fill();
      return;
    }
    for(let i=0;i<7;i++) {
      const t=.23+i*.122;
      const branch=a+(i%2?-1:1)*(.27+.63*rnd());
      twig(x+t*(X-x),y+t*(Y-y),branch,len*(.32+rnd()*.33)*(1-.5*t),depth-1);
    }
  }
  for(let i=0;i<11;i++)twig(128,254,(i/10-.5)*(conifer?1.58:2.32),87+rnd()*59,3);
  const map=new THREE.CanvasTexture(canvas);
  // The painted values modulate diffuse light, so they stay linear.
  map.anisotropy=4;
  return new THREE.MeshLambertMaterial({vertexColors:true,map,alphaTest:.43,
    side:THREE.DoubleSide,shadowSide:THREE.DoubleSide});
}

function crown(rnd, conifer) {
  const p=[],c=[],uv=[];
  function branch(angle,base,reach,width,rise) {
    const dx=Math.cos(angle),dz=Math.sin(angle), tilt=(rnd()-.5)*.21;
    const k=.82+rnd()*.54;
    for (const [u,v] of [[-1,0],[1,0],[1,1],[-1,0],[1,1],[-1,1]]) {
      const w=u*width*(.47+v*.53);
      p.push(dx*reach*v-dz*w,base+rise*v+w*tilt,dz*reach*v+dx*w);
      const value=(v?1.28:.54)*k;
      c.push(value,value,value);uv.push(.5+u*.5,v);
    }
  }
  if (conifer) {
    for(let j=0;j<11;j++)for(let i=0;i<7;i++){
      const f=j/11,w=(1-f*.78);
      branch(2*Math.PI*(i/7+j*.236),.18+.76*f,w*(.85+rnd()*.6),.88*w,(rnd()-.41)*.17);
    }
    for(let i=0;i<6;i++)branch(i*1.047,.76,.15,.36,.23);
  } else {
    for(let i=0;i<7;i++)branch(i*.899,-.08,.37+rnd()*.62,.96,.58+rnd()*.54);
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(p,3));
  geo.setAttribute('color',new THREE.Float32BufferAttribute(c,3));
  geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
  geo.computeVertexNormals();
  return geo;
}

// Fractured slabs. Perturb a shared position consistently across all faces
// of the non-indexed geometry so the faceted edges stay closed.
function boulder(){
  const g=new THREE.IcosahedronGeometry(1,1), p=g.attributes.position;
  for(let i=0;i<p.count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
    const k=.88+.19*Math.sin(11*x+2*y+7*z)+.1*Math.cos(x-6*y+4*z);
    p.setXYZ(i,x*k,Math.min(.61,y*k)+x*.16,z*k);
  }
  g.computeVertexNormals();
  return g;
}

export function vegetation(T,line,ground,rnd,palette,put,stone) {
  const theme=T.data.scenic.theme;
  const snowy=theme==='alpine', forest=theme==='forest', desert=theme==='desert', lake=theme==='lake';
  const rock=boulder(), bush=crown(rnd,false);
  const pine=forest?crown(rnd,true):null, trunk=new THREE.CylinderGeometry(.36,1,1,6);

  const leaf=snowy?null:foliage(rnd,false), needles=forest?foliage(rnd,true):null;
  const bark=new THREE.MeshLambertMaterial({color:'#564135'});
  bark.onBeforeCompile=s=>{
    s.vertexShader='varying vec2 barkUV;\n'+s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nbarkUV=uv;');
    s.fragmentShader='varying vec2 barkUV;\n'+s.fragmentShader.replace('#include <color_fragment>',
      'diffuseColor.rgb *= .7+.21*sin(barkUV.x*226.+cos(barkUV.y*35.))+.14*cos(barkUV.x*79.+barkUV.y*42.);');
  };
  const color=(base,scale)=>new THREE.Color(base).multiplyScalar(scale);
  // Split into blocks so that the shadow camera can cull distant vegetation.
  for(let start=-110;start<line.len+110;start+=110){
    const rocks=[], shrubs=[], trees=[], wood=[];
    for(let i=0;i<(snowy?268:730);i++){
      const r=line.at(start+rnd()*110), side=rnd()<.5?-1:1;
      const d=.7+rnd()**2*(desert||lake?69:28);
      const [x,y,z,,growth]=ground(r,side,d);
      if(y<=0) continue;
      const scale=Math.min(d*.54,(.065+rnd()**3*(desert?.37:snowy?.85:1.07)));
      const rot=rnd()*6.28;
      if(!snowy && (growth>.40 || desert || rnd()<.25) && rnd()<.91){
        const radius=Math.min(1.02,d*.56,.19+rnd()*.9);
        const tint=desert?'#91916a':forest?'#779338':lake?'#839343':'#828646';
        shrubs.push({p:[x,y,z],scale:[radius,radius*(.7+rnd()*.67),radius*.91],
          rotation:[.45*(rnd()-.5),rot,.49*(rnd()-.5)],color:color(tint,1.05+rnd()*1.25)});
      } else {
        if(rnd() < (snowy?.61:.47))continue;
        const tint=color(palette.rock,.5+rnd()*.60);
        for(let n=0;n<3;n++){
          const size=scale*(n? .26+rnd()*.46 : 1);
          const off=n?(rnd()-.5)*2*scale:0;
          rocks.push({p:[x,y-.27*size,z+off],scale:[size*1.13,size*(.59+rnd()*.48),size*(1+rnd()*.77)],
            rotation:[.18*rnd(),rot,.54*side],color:tint});
        }
      }
    }
    if(forest) for(let i=0;i<218;i++) {
      const r=line.at(start+rnd()*110), side=rnd()<.5?-1:1;
      const d=2.2+rnd()**1.4*48;
      const [x,y,z]=ground(r,side,d);
      const h=8+rnd()*14, rad=h*(.082+rnd()*.089), yaw=rnd()*6.28;
      const tilt=(rnd()-.5)*.06;
      wood.push({p:[x,y+h*.31,z],scale:[h*.014,h*.82,h*.014],rotation:[0,yaw,tilt]});
      trees.push({p:[x,y,z],scale:[rad,h,rad],rotation:[0,yaw,tilt],
        color:color(rnd()<.55?'#6d8639':'#507448',.95+rnd()*1.15)});
    }
    instances(put,rock,stone,SEM.terrain,rocks);
    instances(put,bush,leaf,SEM.vegetation,shrubs);
    instances(put,trunk,bark,SEM.vegetation,wood);
    instances(put,pine,needles,SEM.vegetation,trees);
  }
}

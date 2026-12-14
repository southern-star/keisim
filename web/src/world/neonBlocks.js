// Low-rise infill and street furniture. A single shared atlas for all loaded
// blocks. Only the skyline is resident across the whole city.
import * as THREE from 'three';
import { SEM } from '../ego.js';

const CELL = 64;
function atlas(art) {
  const page = document.createElement('canvas');
  page.width = page.height = 2048;
  const g = page.getContext('2d'), tiles = new Map();
  function pack(m,x,y,w,h) {
    g.drawImage(m.map.image,x,y,w,h);
    tiles.set(m, [(x+1)/2048,1-(y+h-1)/2048,(x+w-1)/2048,1-(y+1)/2048]);
  }
  art.windows.forEach((m,i)=>pack(m,i%5*400,Math.floor(i/5)*675,400,675));
  art.shops.forEach((s,i)=>{
    pack(s.fascia,i%4*448,1350+Math.floor(i/4)*80,448,80);
    pack(s.blade,1800+i%4*62,1350+Math.floor(i/4)*172,62,172);
  });
  art.interiors.forEach((m,i)=>pack(m,i%3*600,1670+Math.floor(i/3)*188,600,188));
  g.fillStyle = '#fff'; g.fillRect(2004,0,44,64);
  const map = new THREE.CanvasTexture(page);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  return { tiles, material:new THREE.MeshBasicMaterial({map,vertexColors:true}) };
}

// Emit directly to a cell buffer. Local +Z faces the street, +X runs across
// the storefront. Mesh bounds let Three cull each block in both mirror and main views.
function buildLayer(lots, level, sheet, art) {
  const p=[], c=[], uv=[], ix=[];
  const tint = new THREE.Color();
  for (const b of lots) {
    const {x,z,w,h,d,cs,sn,shop,window,room,accent} = b;
    function face(m,l,y,f,width,height,angle=0,k=1) {
      const i=p.length/3, co=Math.cos(angle)*width/2, si=Math.sin(angle)*width/2;
      const [u,v,U,V]=sheet.tiles.get(m) || [.987,.985,.993,.99];
      if(typeof m==='string') tint.set(m); else tint.copy(m.color);
      tint.multiplyScalar(k);
      for(const [a,t] of [[-1,0],[1,0],[1,1],[-1,1]]) {
        const X=l+co*a, Z=f-si*a;
        p.push(x+cs*X+sn*Z,y+height*t,z-sn*X+cs*Z);
        c.push(tint.r,tint.g,tint.b);
        uv.push(a<0?u:U,t?V:v);
      }
      ix.push(i,i+1,i+2,i,i+2,i+3);
    }
    if (level===0) {
      for (const side of [-1,1]) {
        face(window,0,0,(side-1)*d/2,w,h,side<0?Math.PI:0,side>0?.72:.36);
        face(window,side*w/2,0,-d/2,d,h,side*Math.PI/2,.45);
      }
      if (h>41) face(accent,0,h-1.25,.08,w,.25,0,2);
      if (h>24 && b.i%3===0) face(shop.fascia,0,h-4,.14,w*.88,2.5);
      const i=p.length/3;
      for(const [a,t] of [[-1,0],[1,0],[1,1],[-1,1]]) {
        p.push(x+cs*w*a/2-sn*d*t,h,z-sn*w*a/2-cs*d*t);
        c.push(.047,.05,.104); uv.push(.987,.985);
      }
      ix.push(i,i+1,i+2,i,i+2,i+3);
    } else if(level===1) {
      face(shop.fascia,0,3.1,.12,w,1.55);
      if (h>18) face(shop.blade,-w*.36,5,.14,Math.min(3,w*.24),Math.min(14,h-6));
      if (h>30) face(accent,0,h-.56,.07,w,.24,0,2.5);
    } else if(level===2) {
      const n=Math.ceil(w/9);
      for(let j=0;j<n;j++) {
        const u=((j+.5)/n-.5)*w;
        face(room,u,.08,.08,w/n-.18,3);
        face('#282337',u-w/n*.5+.08,0,.13,.18,3.13);
      }
      face(accent,0,3.06,.19,w,.085,0,3);
      if(h>14) {
        face(shop.blade,w*.39,5,.95,1.85,7,Math.PI/2);
        face(shop.blade,w*.39,5,.95,1.85,7,-Math.PI/2);
        face(accent,w*.39,5,1.89,.1,7,0,2.4);
      }
      if (h>20) face(art.shops[(b.i+5)%art.shops.length].fascia,w*.08,6.1,.16,.54*w,1.7);
    }
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.Float32BufferAttribute(p,3));
  g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
  g.setAttribute('color',new THREE.Float32BufferAttribute(c,3));
  g.setIndex(ix);
  g.computeBoundingSphere();
  const mesh=new THREE.Mesh(g,sheet.material);
  mesh.userData.semClass=mesh.userData.sem=SEM.building;
  return mesh;
}

export function cityBlocks(ctx,art,lots) {
  const cells=new Map(), R=ctx.rng('yoi-lots'), sheet=atlas(art);
  const root=ctx.addStatic(new THREE.Group());
  root.name='yoimachi-blocks'; root.userData.noBatch=true;
  const far=new THREE.InstancedMesh(new THREE.BoxGeometry(),new THREE.MeshBasicMaterial({color:'#ededff'}),lots.length);
  far.userData.semClass=far.userData.sem=SEM.building;
  const mat=new THREE.Matrix4(), dummy=new THREE.Object3D();
  for(const [index,b] of lots.entries()) {
    b.cs=Math.cos(b.a); b.sn=Math.sin(b.a);
    b.window=R.pick(art.windows); b.shop=R.pick(art.shops); b.room=R.pick(art.interiors);
    b.accent=R.pick(['#57b8ff','#ff5498','#ffc370','#8d69ff','#30f9cb']);
    const {x,z,w,d,h,cs,sn}=b;
    const X=x-sn*d/2, Z=z-cs*d/2;
    ctx.physics.addBox(X,Z,w,d,b.a,0,h);
    const u=Math.floor(X/CELL),v=Math.floor(Z/CELL),key=u+64*v;
    if(!cells.has(key)) cells.set(key,{x:(u+.5)*CELL,z:(v+.5)*CELL,lots:[],layers:[],level:-1});
    cells.get(key).lots.push(b);
    b.index=index;
    dummy.position.set(X,h/2,Z); dummy.rotation.y=b.a; dummy.scale.set(w,h,d); dummy.updateMatrix();
    b.matrix=dummy.matrix.clone();
    far.setMatrixAt(b.index,b.matrix);
    far.setColorAt(b.index,new THREE.Color(R.pick(['#20203b','#27274b','#343365'])));
  }
  far.frustumCulled=false;
  root.add(far);
  const hidden=mat.makeScale(0,0,0);
  const state=ctx.neon.blocks={lots:lots.length,total:cells.size,levels:[]};
  const [near,mid,farLimit]=ctx.quality.name==='ultra' ? [125,300,700] : [80,200,500];
  let lx=Infinity,lz=Infinity;
  ctx.onUpdate(()=>{
    const {x,z}=ctx.camera.position;
    if(Math.hypot(x-lx,z-lz)<1) return;
    lx=x; lz=z;
    const levels=[0,0,0,0];
    for (const cell of cells.values()) {
      const d=Math.hypot(Math.max(0,Math.abs(x-cell.x)-CELL/2),Math.max(0,Math.abs(z-cell.z)-CELL/2));
      const level=d<near?3:d<mid?2:d<farLimit?1:0;
      levels[level]++;
      if (level===cell.level) continue;
      if(!level||cell.level<1) {
        for(const lot of cell.lots) far.setMatrixAt(lot.index,level?hidden:lot.matrix);
        far.instanceMatrix.needsUpdate=true;
      }
      cell.level=level;
      while(cell.layers.length>level) {
        const m=cell.layers.pop();
        root.remove(m); m.geometry.dispose();
      }
      while(cell.layers.length<level) {
        const m=buildLayer(cell.lots,cell.layers.length,sheet,art);
        cell.layers.push(m); root.add(m);
      }
    }
    state.levels=levels;
  });
}

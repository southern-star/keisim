import * as THREE from 'three';
import {grid} from './land.js';
import {SEM} from '../ego.js';

export function instances(add,geometry,material,semantic,items,cast=true) {
  if(!items.length) return;
  const mesh=new THREE.InstancedMesh(geometry,material,items.length);
  const pose=new THREE.Object3D();
  items.forEach(({p,scale,rotation,color},i)=>{
    pose.position.fromArray(p);
    pose.scale.fromArray(scale);
    pose.rotation.set(...rotation);
    pose.updateMatrix();
    mesh.setMatrixAt(i,pose.matrix);
    if(color) mesh.setColorAt(i,color);
  });
  mesh.userData.sem=semantic;
  mesh.castShadow=cast;
  mesh.receiveShadow=true;
  mesh.computeBoundingSphere();
  add(mesh);
}

export function pavement(T,line,mats,add,put) {
  const road=T.roads[0], {hw,len,at}=line;
  const rows=line.rows(.5);
  // All surfaces use the same cross sections. Height at each vertex depends
  // on northing, not distance along a displaced lane.
  function strip(cols, material, lift, sem=SEM.road, path=rows) {
    add(grid(path,cols,(r,x)=>[...r.point(x,lift),x,r.s]),material,sem);
  }
  strip([-hw,-road.laneW,-1.6,0,1.6,road.laneW,hw],mats.road,0);
  if(road.edge_line==='lane') for(const side of [-1,1]) {
    const x=side*(road.laneW+.125);
    strip([x-.075,x+.075],mats.white,.006,SEM.marking);
  }
  if(road.center_line==='yellow') strip([-.075,.075],mats.yellow,.006,SEM.marking);
  if(road.center_line==='dashed') {
    // KeiSim's paint is five metres on, five off, starting at s=2.
    const dashes=[];
    for(let s=2; s<len-2; s+=10) dashes.push(...rows.slice(2*s,2*Math.min(len-2,s+5)+1));
    const g=grid(dashes,[-.075,.075],(r,x)=>[...r.point(x,.006),x,r.s]);
    const idx=[];
    for(let j=1;j<dashes.length;j++) if(dashes[j].s-dashes[j-1].s<1) {
      const i=j*2; idx.push(i-2,i-1,i+1,i-2,i+1,i);
    }
    g.setIndex(idx); add(g,mats.white,SEM.marking);
  }

  const steel=new THREE.MeshStandardMaterial({color:'#adb5bb',roughness:.43,metalness:.31,side:THREE.DoubleSide});
  const posts=[], tabs=[], stakes=[], caps=[];
  // The rail follows the collision line specified by KeiSim. Its W section,
  // turned lips, dark posts and retroreflectors all share the road's grade.
  for(const rail of T.data.guardrails || []) {
    const pts=rail.pts.map(T.P);
    const [low,high]=rail.beam || [.45,.80];
    const profile=[[.01,-.03],[.09,0],[.115,.16],[.045,.5],[.115,.84],[.09,1],[.01,1.03]];
    const beam=grid(pts,profile,([x,z],[dx,u],i)=>{
      const a=pts[Math.max(0,i-1)],b=pts[Math.min(pts.length-1,i+1)];
      const theta=Math.atan2(b[0]-a[0],a[1]-b[1]);
      const X=x+rail.side*Math.cos(theta)*dx,Z=z+rail.side*Math.sin(theta)*dx;
      return [X,T.elevation(Z)+low+u*(high-low),Z,0,0];
    });
    add(beam,steel,SEM.pole,true);                  // guardrails are poles, as in the towns (ego.js MODULE_SEM)
    for(let s=0;s<len;s+=4) {
      const r=at(s), x=-rail.side*(hw+.30);
      posts.push({p:r.point(x,(high-.12)/2),scale:[.105,high+.10,.12],rotation:[0,-r.theta,0]});
      if(s%16===0) tabs.push({p:r.point(x+rail.side*.124,high-.075),scale:[.043,.085,.14],rotation:[0,-r.theta,0]});
    }
  }
  if(T.data.scenic.theme!=='lake') for (let s=8;s<len;s+=32) for (const side of [-1,1]) {
    if((T.data.guardrails||[]).some(g=>g.side===-side)) continue;
    const r=at(s), x=side*(hw+.42), h=T.data.scenic.theme==='alpine'?1.8:.82;
    for(const [list,y,H] of [[stakes,h/2-.085,h+.16],[caps,h-.15,.16],[tabs,h-.14,.064]]) {
      list.push({p:r.point(x,y),scale:[.105+(list===stakes?0:.004),H,list===tabs?.116:.105],rotation:[0,-r.theta,0]});
    }
  }
  const boxes=(list,color)=>instances(put,new THREE.BoxGeometry(),new THREE.MeshLambertMaterial({color}),SEM.pole,list);
  boxes(posts,'#626569'); boxes(stakes,'#ebe7da'); boxes(caps,'#282930'); boxes(tabs,'#ffae36');
}

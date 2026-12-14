// A continuous fly-through following the real street curves, independent of pilot or training.
import * as THREE from 'three';

export function makeTour(ctx) {
  const T=ctx.town, [x,z]=T.junctions[12].p;
  const pts=[];
  const add=(dx,dz,h)=>pts.push(new THREE.Vector3(x+dx,h,z+dz));
  const road=(id,reverse,h,lo=0,hi=1)=>{
    const r=T.roads[id];
    for(let k=0;k<=10;k++) {
      const u=lo+(hi-lo)*k/10, f=r.at(r.len*(reverse?1-u:u));
      pts.push(new THREE.Vector3(f.x,h,f.z));
    }
  };
  // Start on the crosswalk, run north up the sign street and back down
  // the alley, pass through the station plaza and circle the west towers.
  add(2,11,2.2);add(6,3,2.7);add(12,.2,3.2);road(22,false,3.2);
  add(101,-2,3.1);add(104,-8,3.2);road(32,false,3.25);
  add(110,-188,5);add(110,-196,6);add(103,-199,7);add(101,-190,6);
  road(32,true,3,.025,.99);add(105,0,3);road(30,true,2.5);
  add(103,156,2.5);road(20,true,3.7);add(6,140,5);road(11,true,5,0,.42);
  add(-97,124,5);add(-95,106,5);add(-87,83,6);add(-77,67,9);
  add(-61,46,36);add(-54,26,58);add(-56,9,53);add(-66,-2,28);
  road(13,true,5,.38,1);road(4,true,5);add(-336,4,5);
  road(101,true,5,0,.64);add(-481,0,18);add(-507,10,53);
  add(-539,-4,113);add(-532,-55,181);add(-465,-86,247);
  add(-357,-47,174);add(-284,-8,105);add(-218,-7,41);
  road(13,false,8,.03,.99);add(-4,-4,5);add(2,-15,5);
  road(23,false,5,.06,.92);add(-6,-206,12);add(-16,-211,16);
  add(-24,-206,17);add(-14,-197,11);road(23,true,5,.03,.95);
  add(-3,-10,4);add(-6,2,3);add(-5,11,2.3);
  const path=new THREE.CatmullRomCurve3(pts,true);
  path.arcLengthDivisions=4000;
  const length=path.getLength(), duration=length/11;
  const tour={duration,length,active:false,elapsed:0};
  // Precompute a damped look direction. Unwrap yaw before filtering so the
  // U-turns and the last-to-first frame cannot flip the camera at +/-180°.
  const N=Math.ceil(length*2), {smoothstep,lerp,euclideanModulo}=THREE.MathUtils;
  const wrap=degrees=>euclideanModulo(degrees+180,360)-180;
  const raw=[];
  for (let i=0;i<N;i++) {
    const u=i/N, p=path.getPointAt(u);
    const sky=smoothstep(p.y,9,50);
    const dir=path.getPointAt((u+(6+sky*14)/length)%1).sub(p);
    let yaw=Math.atan2(-dir.x,-dir.z)*180/Math.PI;
    let pitch=THREE.MathUtils.clamp(Math.atan2(dir.y,Math.hypot(dir.x,dir.z))*180/Math.PI,-34,11);
    pitch+=6-11*sky;
    // Turn towards the glass towers as the camera climbs above the west plaza.
    if (p.x<x-300) {
      const weight=smoothstep(p.y,44,147)*(1-smoothstep(p.y,176,248))*(1-smoothstep(p.x,x-495,x-443));
      yaw+=weight*wrap(Math.atan2(p.x-x+447,p.z-z+63)*180/Math.PI-yaw);
      pitch=lerp(pitch,-9,weight);
    }
    raw.push({yaw,pitch});
  }
  const head=raw.map((centre,i)=>{
    let yaw=0,pitch=0,sum=0;
    for(let j=-34;j<=34;j++) {
      const p=raw[(i+j+N)%N], w=1+Math.cos(j*Math.PI/35);
      yaw+=wrap(p.yaw-centre.yaw)*w; pitch+=p.pitch*w; sum+=w;
    }
    return {yaw:centre.yaw+yaw/sum,pitch:pitch/sum};
  });
  tour.pose=sec=>{
    const u=euclideanModulo(sec/duration,1), p=path.getPointAt(u);
    const i=Math.floor(u*N), f=u*N-i, a=head[i%N], b=head[(i+1)%N];
    return [p.x,p.z,a.yaw+f*wrap(b.yaw-a.yaw),lerp(a.pitch,b.pitch,f),p.y];
  };
  tour.installMap=(controls,selectView)=>installDistrictMap(ctx, controls, selectView);
  return tour;
}

// North-up district map for the walk. Cache the road network and route once,
// then scroll under the camera and move the five destination buttons.
function installDistrictMap(ctx, controls, selectView) {
  const {town:T, camera, neon:{tour}}=ctx;
  const toggle=document.createElement('button');
  toggle.id='nightMap';toggle.className='chip';toggle.textContent='地図';
  toggle.setAttribute('aria-controls','districtMap');
  controls.append(toggle);
  const panel=document.createElement('aside');
  panel.id='districtMap';panel.className='hud';
  panel.setAttribute('aria-label','宵街の地区案内');
  const map=document.createElement('canvas');
  panel.append(map);document.body.append(panel);
  const W=360,H=204,scale=.39,pr=2;
  map.width=W*pr; map.height=H*pr;
  const g=map.getContext('2d');
  g.scale(pr,pr);
  const base=document.createElement('canvas');
  const {x0,x1,z0,z1}=T.bounds;
  const X=x=>(x-x0)*scale, Y=z=>(z-z0)*scale;
  base.width=Math.ceil(X(x1)*pr);base.height=Math.ceil(Y(z1)*pr);
  const b=base.getContext('2d');b.scale(pr,pr);
  b.lineCap=b.lineJoin='round';
  for (const r of T.roads) {
    b.beginPath();
    const a=T.junctions[r.a].p, end=T.junctions[r.b].p;
    b.moveTo(X(a[0]),Y(a[1]));
    for(const [x,z] of r.pts) b.lineTo(X(x),Y(z));
    b.lineTo(X(end[0]),Y(end[1]));
    b.strokeStyle=r.kind==='main'?'#526885':'#313e61';b.lineWidth=Math.max(1.4,r.hw*.57);b.stroke();
  }
  b.beginPath();
  for(let i=0;i<=800;i++){
    const [x,z]=tour.pose(tour.duration*i/800);
    b.lineTo(X(x),Y(z));
  }
  b.strokeStyle='#ff5d98';b.lineWidth=2;b.stroke();
  const points=[
    [1,'中央',-20,-28],[6,'一番街',35,-47],[7,'西口',-21,-29],
    [8,'南口',-18,28],[9,'横丁',27,13]
  ].map(([id,label,dx,dy])=>{
    const v=T.views[id-1];
    const button=document.createElement('button');
    button.textContent=id+' '+label;
    button.setAttribute('aria-label',v.label+'へ移動');
    button.onclick=()=>{selectView(id-1);ctx.renderer.domElement.focus();};
    panel.append(button);
    return {button,u:X(v.x),v:Y(v.z),dx,dy};
  });
  let pinned=null, showing=false;
  function show(on){
    showing=on;panel.hidden=!on;
    toggle.setAttribute('aria-pressed',String(on));
  }
  show(false);
  toggle.onclick=()=>{
    pinned=panel.hidden;show(pinned);
    ctx.renderer.domElement.focus();
  };
  let lastX,lastY,lastAngle;
  ctx.onUpdate(()=>{
    if (pinned===null && showing!==tour.active) show(tour.active);
    if(panel.hidden) return;
    const x=X(camera.position.x),y=Y(camera.position.z),a=-camera.rotation.y;
    if(lastX===x && lastY===y && lastAngle===a) return;
    lastX=x;lastY=y;lastAngle=a;
    // The whole tour fits inside one frame. Pan only outside the centre.
    const track=(u,home,w,size)=>Math.max(w-size,Math.min(0,
      w/2-Math.max(u-w*.4,Math.min(u+w*.4,home))));
    const ox=track(x,X(-166),W,base.width/pr);
    const oy=track(y,Y(-24),H,base.height/pr);
    g.clearRect(0,0,W,H);
    g.drawImage(base,ox,oy,base.width/pr,base.height/pr);
    for (const {button,u,v,dx,dy} of points) {
      const x=u+ox,y=v+oy;
      button.hidden=x<0||y<0||x>W||y>H;
      if(button.hidden) continue;
      const cx=Math.max(32,Math.min(W-32,x+dx)),cy=Math.max(16,Math.min(H-16,y+dy));
      button.style.left=(100*cx/W)+'%'; button.style.top=(100*cy/H)+'%';
      g.beginPath();g.moveTo(cx,cy);g.lineTo(x,y);
      g.lineWidth=1;g.strokeStyle='#ffd1de';g.stroke();
      g.fillStyle='#ffe9f3';g.beginPath();g.arc(x,y,2.7,0,Math.PI*2);g.fill();
    }
    g.fillStyle='#f0faff';g.font='bold 11px sans-serif';g.fillText('↑ N',9,18);
    g.fillRect(10,H-12,100*scale,1.75);g.fillText('100 m',10,H-17);
    g.save();g.translate(x+ox,y+oy);g.rotate(a);
    g.beginPath();g.moveTo(0,-11);g.lineTo(7,7);g.lineTo(0,4);g.lineTo(-7,7);g.closePath();
    g.strokeStyle='#071331';g.lineWidth=3;g.stroke();g.fillStyle='#75fff4';g.fill();g.restore();
  });
}

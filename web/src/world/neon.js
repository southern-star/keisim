// 宵街 — five connected districts around the original 3008 scramble.
// Coordinates of the four custom landmark blocks are relative to junction 12.
import * as THREE from 'three';
import { SEM } from '../ego.js';
import { layAsphalt } from './neonRoad.js';
import { makeArt } from './neonArt.js';
import { cityBlocks } from './neonBlocks.js';
import { buildDistricts, reserved } from './neonDistricts.js';
import { makeTour } from './neonTour.js';

const PI = Math.PI;

function afterDark({ sky, scene, neon }) {
  sky.sun.castShadow = false;
  sky.sun.color.set('#94b7ff'); sky.sun.intensity = 1.15;
  sky.hemi.color.set('#acbbff'); sky.hemi.groundColor.set('#ff89ba'); sky.hemi.intensity = 1.05;
  scene.fog.color.set('#383665'); scene.fog.density = .0032;
  sky.mesh.material.fragmentShader = `
    varying vec3 vDir;
    void main() {
      vec3 d = normalize(vDir);
      float h = max(d.y, 0.);
      vec3 color = mix(vec3(.148,.042,.175),vec3(.042,.05,.20),smoothstep(0.,.26,h));
      color = mix(color,vec3(.003,.006,.042),smoothstep(.16,.68,h));
      color += vec3(.12,.018,.05)*exp(-h*8.)*max(0.,d.x);
      float moon = distance(d, normalize(vec3(-.36,.38,-1.)));
      color = mix(vec3(.043,.038,.13),color,smoothstep(-.12,.08,d.y));
      color += vec3(.7,.76,1.0)*(.22*exp(-moon*14.) + 1.4*(1.-smoothstep(.034,.035,moon)));
      vec2 p = d.xz/(.28+h)*310.;
      float star = fract(sin(dot(floor(p),vec2(47.1,263.61)))*765.92);
      color += .54*step(.995,star)*smoothstep(.15,.48,h)*(1.-smoothstep(.0,.31,length(fract(p)-.5)));
      gl_FragColor = vec4(color,1.);
    }`;
  neon.configurePipeline = nightPipeline;
  nightPipeline(neon.pipeline);
}

// The walk, multi-camera rig and the model each create their own pipeline.
function nightPipeline(pipeline) {
  const u = pipeline.compMat.uniforms;
  u.uBloom.value = .46; u.uGlow.value = .34; u.uOutline.value = .32;
  u.uVignette.value = .28;
  const render = pipeline.render;
  pipeline.render = (scene, camera, sun, t, options) => render(scene, camera, sun, t, { ...options, leak: false });
  return pipeline;
}

export async function build(ctx) {
  const T = ctx.town, junction = T.junctions.find(j => j.id === 12);
  const [ox,oz] = junction.p;
  const R = ctx.rng('yoimachi-blocks'), art = makeArt(ctx);
  afterDark(ctx);
  layAsphalt(ctx, junction.p);
  const city = ctx.addStatic(new THREE.Group());
  city.position.set(ox,0,oz);
  const cube = new THREE.BoxGeometry(), quad = new THREE.PlaneGeometry();
  const steel = '#1c2035', trim = '#464968', panel = '#11142a';
  const palette = new Map();
  function color(hex, intensity = 1) {
    const key = hex + '/' + intensity;
    if (!palette.has(key)) palette.set(key, new THREE.MeshBasicMaterial({
      color: new THREE.Color(hex).multiplyScalar(intensity),
    }));
    return palette.get(key);
  }
  function place(parent, obj, x, y, z, yaw = 0) {
    obj.position.set(x,y,z); obj.rotation.y = yaw; parent.add(obj);
    return obj;
  }
  function block(x, z, yaw = 0) {
    return place(city, new THREE.Group(), x,0,z,yaw);
  }
  function part(g, geometry, mat, x, y, z, yaw) {
    const m = typeof mat === 'string' ? color(mat) : mat;
    return place(g, new THREE.Mesh(geometry,m),x,y,z,yaw);
  }
  function box(g, mat, x,y,z, w,h,d) {
    const o = part(g,cube,mat,x,y,z,0);
    o.scale.set(w,h,d); return o;
  }
  // At yaw zero a sign faces south (+Z) and a building extends north.
  function sign(g, mat, x,y,z,w,h,yaw = 0) {
    const o = part(g,quad,mat,x,y,z,yaw);
    o.scale.set(w,h,1); return o;
  }
  function walls(g, w,d,h,mat) {
    box(g,steel,0,h/2,-d/2,w,h,d);
    for (const s of [-1,1]) {
      sign(g,mat,s*(w/2+.012),h/2,-d/2,d,h,s*PI/2);
      sign(g,mat,0,h/2,-d/2+s*(d/2+.012),w,h,s<0 ? PI : 0);
    }
    const {x,z} = g.position, a = g.rotation.y;
    ctx.physics.addBox(ox+x-Math.sin(a)*d/2,oz+z-Math.cos(a)*d/2,w,d,a,0,h);
  }
  function roof(g,w,d,h) {
    box(g,trim,0,h,-d*.5,w+.16,.38,d+.16);
    box(g,steel,0,h+1.25,-d*.53,w*.55,2.4,d*.53);
    if (h>36) {
      const y = h+R.range(5,10);
      box(g,trim,0,(h+y)/2,-d*.5,.14,y-h,.14);
      box(g,color('#ff193a',7),0,y,-d*.5,.27,.28,.27);
    }
  }
  function blade(g,x,y,h,shop) {
    box(g,panel,x,y,1.09,.32,h+.2,2);
    for (const s of [-1,1]) sign(g,shop.blade,x+s*.17,y,1.09,1.95,h,s*PI/2);
    box(g,color(shop.fg,2),x,y,2.11,.14,h,.035);
  }
  function store(g,x,z,w,shop,interior,fascia) {
    sign(g,interior ?? R.pick(art.interiors),x,1.66,z+.035,w-.18,3.02);
    box(g,steel,x,3.8,z+.25,w,1.51,.59);
    sign(g,fascia ?? shop.fascia,x,3.8,z+.56,w-.12,1.39);
    box(g,color(shop.fg,2.6),x,3.03,z+.54,w-.22,.065,.075);
    for (const s of [-1,1]) box(g,trim,x+s*(w/2-.09),1.65,z+.11,.18,3.03,.23);
  }
  // Buildings use the native lot frames outside the four central avenues.
  function building(x,z,a,w,d,frontRow) {
    const h = R.int(frontRow ? 6 : 3, frontRow ? 16 : 12)*3.42;
    const g = block(x,z,a);
    walls(g,w,d,h,R.pick(art.windows));
    roof(g,w,d,h);
    const shop = R.pick(art.shops);
    const n = Math.max(1,Math.round(w/9));
    for (let i=0;i<n;i++) store(g,w*((i+.5)/n-.5),0,w/n,i ? R.pick(art.shops) : shop);
    if (!frontRow && !R.chance(.62)) return;
    blade(g,w/2-.52,R.range(9,13),R.range(7.4,11),shop);
    const width = Math.min(w*.27,3.45);
    if (R.chance(.69)) {
      const bh = width*R.range(3.6,4.65), bx = -w/2+width/2+.18;
      box(g,panel,bx,bh/2+4.8,.21,width+.16,bh+.1,.37);
      sign(g,R.pick(art.shops).blade,bx,bh/2+4.8,.41,width,bh);
    }
    if (frontRow) {
      const sx = w*.15, sw = w*.61;
      const floors = R.int(2,4);
      for (let i=0;i<floors;i++) sign(g,R.pick(art.shops).fascia,sx,6+i*2.23,.24,sw,1.85);
      const hue = R.pick(['#ff2976','#40d5ff','#ffa923','#8a57ff']);
      for (let i=0;i<3;i++) box(g,color(hue,2.5),0,h-1-i*.46,.075,w,.13,.12);
      if (R.chance(.35)) sign(g,R.pick(art.posters),0,h-6,.091,w*.86,w*.5);
      if (R.chance(.47)) {
        box(g,panel,0,h+1.4,-.3,w*.94,2.67,.75);
        sign(g,R.pick(art.shops).fascia,0,h+1.4,.09,w*.91,2.52);
      }
    }
  }

  // Beacons above the skyline down the avenue. The glass crowns sit in
  // the deep blocks behind the first row of shops, clear of the lane graph.
  function highrise(x,z,w,h,c) {
    const g = block(x,z);
    for (let i=0;i<3;i++) {
      const width = w-i*2.25, y = i*h/3;
      box(g,panel,0,y+h/6,0,width,h/3,width);
      for (const s of [-1,1]) {
        const offset = s*(width/2+.05);
        sign(g,art.windows[9-i],0,y+h/6,offset,width,h/3,s<0 ? PI : 0);
        sign(g,art.windows[9-i],offset,y+h/6,0,width,h/3,s*PI/2);
        box(g,color(c,1.6),offset,y+h/6,offset,.24,h/3,.24);
        box(g,color(c,1.6),offset,y+h/6,-offset,.24,h/3,.24);
      }
      box(g,color(c,1.8),0,y+h/3,0,width+.16,.31,width+.16);
    }
    ctx.physics.addBox(x+ox,z+oz,w,w,0,0,h);
    box(g,trim,0,h+6,0,.36,13,.36);
    box(g,color('#ff1956',6),0,h+12.6,0,.67,.62,.67);
  }
  const towers = [[-59,-142,24,125,'#588aff'],[49,-151,21,107,'#d45dff'],
    [56,-98,24,77,'#629bff'],[-36,97,22,103,'#4fcafc'],[55,88,19,68,'#ff7b88'],
    [-138,-57,25,88,'#ce67ff'],[-154,81,26,121,'#3bdcff']];
  for (const tower of towers) highrise(...tower);

  // A broadcast tower beyond the northern terminus, framed by the boulevard.
  // Its obstruction lights remain visible through the night haze.
  function skyline() {
    const g = block(-12,-402);
    const steelwork = hex => new THREE.MeshBasicMaterial({color:hex, fog:false});
    const red = steelwork('#ef395b'), rose = steelwork('#ff775d');
    const violet = steelwork('#583974'), glass = steelwork('#5ca0f6');
    const white = steelwork('#ffd9bb');
    const beam = (from,to,w,m) => {
      const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to);
      const mid = a.clone().lerp(b,.5);
      const obj = box(g,m,mid.x,mid.y,mid.z,w,a.distanceTo(b),w);
      obj.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),b.sub(a).normalize());
    };
    const widths = [25,19,14,11,8,6.4,5.5,5.1,4.8,4.5,4,3.2,2.5];
    for (let i=1;i<widths.length;i++) {
      const y = i*10, a = widths[i-1], b = widths[i];
      for (const s of [-1,1]) {
        beam([s*a,y-10,0],[s*b,y,0],1.42,i%4===0 ? white : red);
        if(i>1) beam([s*a,y-10,0],[-s*b,y,0],.76,rose);
        else ctx.physics.addBox(ox-12+24*s,oz-402,2,2,0,0,5);
      }
      box(g,red,0,y,0,2*b+1,1.1,1.4);
      for(const k of [-1,1]) {
        beam([k*a,y-10,-a],[k*b,y,-b],1.25,red);
        beam([k*a,y-10,a],[k*b,y,b],1.25,red);
        box(g,rose,k*b,y,0,1.25,.85,2*b+1);
        for(const s of [-1,1]) {
          if (k===1) box(g,red,0,y,s*b,2*b+1,.88,.92);
          if (i===1) ctx.physics.addBox(ox-12+24*k,oz-402+24*s,2,2,0,0,5);
          beam([k*a,y-10,s*a],[k*b,y,-s*b],.49,rose);
        }
      }
    }
    for (const [y,w] of [[69,24],[117,13]]) {
      box(g,violet,0,y,0,w,8,w);
      for (const s of [-1,1]) box(g,white,0,y+3*s,0,w+.1,1.2,w+.1);
      box(g,glass,0,y,0,w+.3,3,w+.3);
    }
    for (let i=0;i<8;i++) box(g,i%2 ? white : red,0,122+4*i,0,3.1-i*.26,4,2.7);
    const beacon = box(g,color('#ff214b',8),0,153,0,2.3,2.7,2.3);
    beacon.material.fog = false;
    ctx.onUpdate((dt,t)=>{ beacon.visible = t%2<1.45; });
    ctx.noBatch(beacon);
  }
  skyline();

  // Traditional double lanterns below white lights along the broad sidewalks.
  const post = new THREE.CylinderGeometry(.074,.112,6.25,10);
  const lantern = new THREE.SphereGeometry(1,14,10);
  const bloom = new THREE.MeshBasicMaterial({map:art.glow,transparent:true,depthWrite:false,
    blending:THREE.AdditiveBlending,color:0xffb875,opacity:.31});
  const lamp = color('#fff3c8',4.6), shade = color('#ff4624',3.2);
  const street = ctx.addStatic(new THREE.Group());
  street.position.set(ox,0,oz);
  for (const r of T.roads) {
    if (r.wo<10) continue;
    for (const s of [-1,1]) for (let d=10;d<r.len-5;d+=20.5) {
      const {x,z,nx,nz} = r.at(d);
      const px=x-ox+nx*s*(r.hw+.87), pz=z-oz+nz*s*(r.hw+.87);
      if (Math.abs(pz-46)<4 && Math.abs(px)<208) continue;
      if (Math.abs(pz+402)<5 && Math.abs(px+12)<30) continue;
      const g = place(street,new THREE.Group(),px,0,pz,Math.atan2(-nx*s,-nz*s));
      part(g,post,trim,0,3.25,0,0);
      ctx.physics.addCylinder(ox+px,oz+pz,.125,0,6.4);
      box(g,steel,0,.51,0,.29,.82,.29);
      box(g,trim,0,6.3,.83,.128,.16,1.8);
      box(g,steel,0,6.32,1.67,.54,.2,1.35);
      box(g,lamp,0,6.19,1.67,.48,.094,1.24);
      if (Math.hypot(px,pz)>130) continue;
      box(g,steel,0,4.85,0,2.12,.094,.1);
      for (const side of [-1,1]) {
        const a = side*.71;
        part(g,lantern,shade,a,4.32,0,0).scale.set(.258,.447,.258);
        for (const y of [3.9,4.76]) box(g,steel,a,y,0,.34,.155,.34);
        box(g,lamp,a,4.31,.252,.095,.31,.02);
      }
      for (const side of [-1,1]) {
        const halo = sign(g,bloom,side*.29,5.55,.96,4.9,5.45,side*PI/2);
        ctx.noOutline(halo); halo.userData.labelSkip = true;
        ctx.noBatch(halo);
      }
    }
  }
  street.traverse(o=>{ if (o.isMesh) o.userData.semClass = SEM.pole; });
  const signals = ctx.dynamicRoot.getObjectByName('signal-lamps');
  if (signals) signals.material.color.multiplyScalar(1.48);

  // Keep ground triangles local. One city-sized quad can win the depth test
  // against the road at low camera angles on software WebGL.
  const ground = part(city,new THREE.PlaneGeometry(3400,3400,100,100),'#31304b',0,-.105,0);
  ground.rotation.x=-PI/2;
  ground.userData.semClass=SEM.terrain;
  const lots=[];
  for (const {lot,setback,h} of T.buildings) {
    const {x,z,rotY,w,depth} = lot, u = Math.abs(x-ox), v = Math.abs(z-oz);
    if (towers.some(([tx,tz,w]) => Math.hypot(x-ox-tx,z-oz-tz) < w*.65+depth*.5)) continue;
    if ((u<43 && v<126) || (v<42 && u<117) || (u<224 && Math.abs(z-oz-46)<14)) continue;
    // The lot starts on the tangent to a bend. Respect the exported
    // setback so a long shopfront cannot cut a corner on a narrow street.
    if(reserved(x-ox,z-oz)) continue;
    lots.push({x:x-setback*Math.sin(rotY),z:z-setback*Math.cos(rotY),a:rotY,
      w:w-.18,d:depth-setback-.1,h:Math.round((h+6)/3.4)*3.4,i:lots.length});

  }
  cityBlocks(ctx,art,lots);
  for (const r of T.roads.filter(r=>[13,21,22,23].includes(r.id))) {
    const fromEnd = r.b === junction.id;
    for (const side of [-1,1]) {
      let s = r.id === 21 ? 41 : 20;
      const end = Math.min(r.len-2, r.id===23 ? 104 : 96);
      while (s<end-6) {
        const w = Math.min(end-s,R.range(8.4,15));
        const a = s+w*.5;
        const {x,z,nx,nz} = r.at(fromEnd ? r.len-a : a);
        const off = side*(r.wo+.18);
        building(x-ox+off*nx,z-oz+off*nz,Math.atan2(-nx*side,-nz*side),w-.21,R.range(12,19),true);
        s += w;
      }
    }
  }

  // Northwest: a curved LED screen wrapping a glass drum.
  function vision() {
    const g = block(-24.9,-24.5,PI/4);
    function arc(mat,r,y,h,angle=2*PI) {
      part(g,new THREE.CylinderGeometry(r,r,h,72,1,true,-angle/2,angle),mat,0,y,0,0);
    }
    arc(art.windows[4],10.94,15,30);
    part(g,new THREE.CylinderGeometry(10.93,10.93,.22,64),steel,0,30,0,0);
    ctx.physics.addCylinder(ox-24.9,oz-24.5,11,0,31);
    for (let i=-3;i<=3;i++) {
      const a = i*.52;
      const unit = place(g,new THREE.Group(),10.85*Math.sin(a),0,10.85*Math.cos(a),a);
      store(unit,0,.16,5.68,art.shops[4],art.interiors[0],i%2 ? art.cafe : null);
    }
    arc(panel,11.06,13.6,15.5,2.34);
    arc(art.posters[0],11.13,14.05,12.9,2.22);
    arc(art.tower,11.12,6.6,1.46,1.22);
    // A live ribbon underneath the crown. The same clock drives the train
    // and the traffic, including when paused for headless screenshots.
    art.ticker.map.wrapS = THREE.RepeatWrapping;
    art.ticker.map.repeat.x = 3;
    const ribbon = part(g,new THREE.CylinderGeometry(11.08,11.08,1.52,80,1,true),art.ticker,0,22.75,0,0);
    ctx.noBatch(ribbon);
    ctx.onUpdate((dt,t)=>{ art.ticker.map.offset.x = (t*.084)%1; });
    arc(art.mall,11.06,26.13,2.47,1.81);
    for (const y of [4.8,5.13,7.46,20.75,21.09,24.75,27.52,29.85])
      arc(color(y<22 ? '#ff287f' : '#5bdefd',3.1),11.15,y,.13);
    const tower = block(-26,-35.9,PI/4);
    walls(tower,17,15,65,art.windows[5]);
    roof(tower,17,15,65);
    for (const x of [-8.52,8.52]) box(tower,color('#24dfff',2.4),x,45,.055,.14,40,.14);
  }

  // A chamfered building on the corner with two busy side elevations.
  function plaza(south) {
    const cx = south ? 26 : 24, cz = south ? 25 : -25, dir = south ? -1 : 1;
    const base = block(cx,cz,south ? -3*PI/4 : -PI/4);
    const h = south ? 38 : 33, face = 8.5;
    const corners = [[-6,face],[6,face],[14,.5],[0,-13.5],[-14,.5]];
    const shape = new THREE.Shape(corners.map(([x,z])=>new THREE.Vector2(x,-z)));
    const lid = new THREE.ShapeGeometry(shape);
    part(base,lid,steel,0,h,0,0).rotation.x = -PI/2;
    for (let i=0;i<corners.length;i++) {
      const [x,z] = corners[i], [u,v] = corners[(i+1)%corners.length];
      const w = Math.hypot(u-x,v-z);
      const g = place(base,new THREE.Group(),(x+u)/2,0,(z+v)/2,Math.atan2(z-v,u-x));
      const pos = g.getWorldPosition(new THREE.Vector3());
      ctx.physics.addBox(pos.x,pos.z,w,.2,base.rotation.y+g.rotation.y,0,h);
      sign(g,art.windows[south ? 6 : 1],0,h/2,0,w,h);
      store(g,0,0,w,art.shops[south ? 8 : 9]);
      if (i===1 || i===4) {
        for (let j=0;j<3;j++) sign(g,art.shops[(south*4+i*2+j)%art.shops.length].blade,(j-1)*3.35,13,.035,3,15.52);
        sign(g,art.shops[south ? 12 : 2].fascia,0,23,.06,10.6,2.1);
        blade(g,(i===1 ? 1 : -1)*5,18,11,R.pick(art.shops));
      }
    }
    const f = place(base,new THREE.Group(),0,0,face,0);
    box(f,steel,0,14,.19,17.5,11.6,.85);
    sign(f,art.posters[south ? 2 : 1],0,14,.64,17.1,10.9);
    sign(f,south ? art.tower : art.roof,0,6.43,.13,11.7,2.72);
    const accent = color(south ? '#ffae19' : '#14e5ff',3.4);
    for (const x of [-8.77,8.77]) box(f,accent,x,14,.59,.15,11.4,.12);
    for (const y of [8.22,19.75,20.13]) box(f,accent,0,y,.62,17.6,.14,.12);
    for (const x of [-5.94,5.94]) box(f,accent,x,(h+20)/2,.05,.14,h-20,.1);
    box(f,steel,0,h+.9,0,14,3,.7);
    sign(f,art.shops[south ? 3 : 0].fascia,0,h+.9,.37,13.77,2.8);
    const back = block(cx+4,cz-dir*13,south ? PI : 0);
    walls(back,16,11,h+16,art.windows[2]);
    roof(back,16,11,h+16);
  }
  vision(); plaza(false); plaza(true);

  // Southwest station, with a viaduct crossing the boulevard.
  const station = block(-26,15,PI);
  walls(station,25,23,18,art.windows[7]);
  roof(station,25,23,18);
  sign(station,art.station,0,9,.19,24.2,3.5);
  sign(station,art.stationExit,0,5.02,.19,18.6,1.55);
  for (const x of [-8,0,8]) store(station,x,0,8,art.shops[1]);
  for (const y of [6.3,11,17.8]) box(station,color('#00ffb4',2.3),0,y,.15,25,.19,.33);
  sign(station,art.station,-12.53,9,-12.5,21,3,-PI/2);
  for (let i=0;i<3;i++) sign(station,R.pick(art.interiors),-12.52,2.16,-4-i*7.5,7.44,4,-PI/2);
  const bridge = block(0,46);
  box(bridge,steel,0,7.37,0,416,1.9,6);
  box(bridge,'#327778',0,7.56,-3.02,416,1.17,.18);
  box(bridge,color('#6effce',1.7),0,6.9,-3.04,416,.11,.15);
  for (const x of [-165,-133,-100,-66,-41,-16,17,44,69,121,152,183]) {
    box(bridge,trim,x,3.5,0,2.3,7,4.6);
    box(bridge,steel,x,6.27,0,6.4,.8,5.65);
    ctx.physics.addBox(ox+x,oz+46,2.3,4.6,0,0,7);
  }
  const train = new THREE.Group();
  for (let i=-2;i<=2;i++) {
    const x = i*17.65;
    box(train,trim,x,10.03,0,17.47,3.4,3.12);
    for (const s of [-1,1]) sign(train,art.train,x,10.03,s*1.57,17.46,3.36,s>0?0:PI);
    box(train,steel,x,11.85,0,8.5,.39,2.32);
  }
  train.userData.sem = SEM.vehicle;
  ctx.add(train);
  // Reverse behind the covered ends of the line instead of jumping at a wrap point.
  ctx.onUpdate((dt,t) => train.position.set(ox+161*Math.sin((t-36)*.064),0,oz+46));

  const places = buildDistricts({ctx,ox,oz,art,city,place,block,box,part,color,sign,walls,roof,store,blade,steel,trim,panel});
  if (ctx.neon.traffic) {
    const { startNightTraffic } = await import('./neonTraffic.js');
    startNightTraffic(ctx, junction);
  }
  T.views = [
    {x: ox+.7, z: oz+15, yaw: 2, pitch: 7, label: '中央交差点'},
    {x: ox+12, z: oz+10, yaw: 41, pitch: 10, label: 'ビジョン前'},
    {x: ox-4, z: oz-13, yaw: -173, pitch: 7, label: '駅と高架'},
    {x: ox-6, z: oz+24, y: 22, fly: true, yaw: -12, pitch: -29, label: '空中回廊'},
    {x: ox+1, z: oz+6, y: .4, fly: true, yaw: 20, pitch: 5, label: '路面カメラ'},
    ...places,
  ];
  if (ctx.neon.walk) ctx.neon.tour = makeTour(ctx);
}

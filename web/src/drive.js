// A no-model tracking shot through the same two lane polylines used in nav.js.
// Distances, speeds and the ego heading all come from the KeiSim export.
import * as THREE from 'three';
import {createSky} from '../vendor/sakuragaoka/core/sky.js';
import {prepareTown} from './town.js';
import {buildGraph,lanePoint,projectOn} from './lanes.js';
import {build} from './world/scenic.js';
import {tourCar} from './scenic/car.js';

const routes={
  coast:['海岸の断崖','COASTAL CLIFFS'],
  forest:['針葉樹の森','EVERGREEN FOREST'],
  alpine:['雪の峠','ALPINE PASS'],
  desert:['赤い砂漠','RED DESERT'],
  lake:['湖畔の砂利道','LAKESIDE TRACK'],
  sunset:['夕暮れの岬','SUNSET HEADLAND'],
};
const $=id=>document.getElementById(id);
const canvas=$('scene'), route=$('route'), cameraMenu=$('camera'), seek=$('seek');
const embedded=$('towns') ? JSON.parse($('towns').textContent) : null;
const params=new URLSearchParams(location.search);
const clamp=THREE.MathUtils.clamp;
const num=(key,fallback)=>params.has(key)&&Number.isFinite(+params.get(key)) ? +params.get(key) : fallback;
const pathFor=key=>'scenic_'+key+'_v1';
const themes=Object.keys(routes);
for(const key of themes) route.add(new Option(routes[key][0],key));
const selected=themes.find(key=>[key,pathFor(key)].includes(params.get('town'))) || 'coast';
route.value=selected;
cameraMenu.selectedIndex=clamp(Math.floor(num('cam',0)),0,3);
let paused=params.has('pause') || matchMedia('(prefers-reduced-motion: reduce)').matches;
let reverse=params.has('reverse'), clock=0, pace=1, shareURL, active=0;
let renderer,scene,camera,sky,car,angle,T,lanes,lane,s,orbit=0,tilt=0,dirty=true;
let drag=null;
const margin=12;
const sunDir=new THREE.Vector3(),time={value:0};


function size(){
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.6,2200/Math.max(innerWidth,innerHeight)));
  renderer.setSize(innerWidth,innerHeight,false);
  camera.aspect=innerWidth/innerHeight;
  dirty=true;
}
function release(){
  if(!scene)return;
  const geos=new Set(),mats=new Set();
  scene.traverse(o=>{
    if(o.geometry)geos.add(o.geometry);
    if(o.material)mats.add(o.material);
    if(o.isInstancedMesh)o.dispose();
  });
  for(const g of geos)g.dispose();
  for(const m of mats){m.map?.dispose();m.dispose();}
  sky.uniforms.atlas?.value.dispose();
  sky.sun.shadow.dispose();
  URL.revokeObjectURL(shareURL);
}
function urlState(){
  const u=new URL(location.href);
  u.searchParams.set('town',route.value);
  u.searchParams.set('cam',cameraMenu.selectedIndex);
  for(const k of ['s','pause','reverse'])u.searchParams.delete(k);
  if(reverse)u.searchParams.set('reverse','1');
  if(paused)u.searchParams.set('pause','1');
  if(u.protocol!=='file:')history.replaceState(null,'',u);
}
async function load(key,start=margin){
  const id=++active;
  const name=pathFor(key);
  const data=embedded ? embedded[key] : await fetch('./towns/town_'+name+'.json').then(r=>{
    if(!r.ok)throw Error('道路データが見つかりません。'+name);
    return r.json();
  });
  if(id!==active)return;
  release();
  T=prepareTown(data);
  lanes=buildGraph(data);
  scene=new THREE.Scene();
  sky=createSky(scene,sunDir,{shadowMap:innerWidth<800?1024:2048,shadowSize:42});
  build({scene,sky,sunDir,town:T,shared:{uTime:time,uSunDir:{value:sunDir}},add:o=>scene.add(o)});
  ({car,angle}=tourCar(sky));
  scene.add(car);
  lane=lanes.find(l=>l.from===(reverse?1:0));
  s=clamp(start,margin,lane.len-margin);
  orbit=tilt=0;
  $('kicker').textContent='0'+(themes.indexOf(key)+1)+'  /  '+routes[key][1];
  document.title='KeiView · '+($('title').textContent=routes[key][0]);
  $('save').href=shareURL=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
  $('save').download='town_'+name+'.json';
  $('status').textContent='';
  dirty=true;
}
function pose(d){
  const [x,z]=T.P(lanePoint(lane,d));
  return new THREE.Vector3(x,T.elevation(z),z);
}
function turn(){
  const pos=lanePoint(lane,s);
  reverse=!reverse;
  lane=lanes.find(l=>l.from===(reverse?1:0));
  s=clamp(projectOn(lane,pos).s,margin,lane.len-margin);
  orbit=tilt=0;
  urlState();dirty=true;
}
function draw() {
  const mode=cameraMenu.selectedIndex;
  const p=pose(s), nose=pose(s+2.4).sub(pose(s-2.4));
  const yaw=Math.atan2(nose.x,nose.z);
  const pitch=T.gradeAngle(p.z);
  car.position.copy(p);
  car.position.y+=.009;
  car.rotation.set(pitch,yaw,0,'XYZ');
  angle.value=s/.31;
  car.visible=mode!==1;
  const forward=pose(s+6).sub(pose(s-6));forward.y=0;forward.normalize();
  const vertical=new THREE.Vector3(0,1,0);
  const right=new THREE.Vector3().crossVectors(forward,vertical);
  const portrait=camera.aspect<1;
  const fov=[portrait?61:48,portrait?73:63,51,39][mode];
  camera.fov=fov;
  camera.updateProjectionMatrix();
  const target=p.clone();
  if(mode===1){
    camera.position.copy(p); camera.position.y+=1.38;
    const look=nose.clone().normalize().applyAxisAngle(vertical,orbit);
    target.copy(camera.position).add(look);target.y+=tilt-.045;
  } else {
    const distance=[12,0,29,5.0][mode]*(portrait?1.23:1);
    const sideways=[1.5,0,7,-9][mode]*(portrait?.6:1);
    const height=[5.4,0,22,2.6][mode];
    const arm=forward.clone().multiplyScalar(-distance).addScaledVector(right,sideways*(reverse?-1:1));
    arm.applyAxisAngle(vertical,orbit);
    camera.position.copy(p).add(arm);
    camera.position.y=T.elevation(camera.position.z)+height+tilt*distance;
    // Looking slightly through the bend keeps the lane in the frame without
    // yawing the camera abruptly at a change of heading.
    const lead=[8.7,0,19,2][mode];
    const aim=pose(Math.min(lane.len,s+lead)).sub(p);
    const sight=forward.clone().multiplyScalar(lead).lerp(aim,.42);
    sight.addScaledVector(right,(reverse?1:-1)*(mode===0&&!portrait?2.65:mode===2?13:0));
    target.add(sight.applyAxisAngle(vertical,orbit));target.y+=mode===3?.9:.35;
  }
  camera.lookAt(target);
  time.value=clock;
  sky.update(clock,camera);
  renderer.render(scene,camera);
  const progress=(s-margin)/(lane.len-2*margin);
  seek.value=progress*10000;
  seek.style.setProperty('--progress',100*progress+'%');
  $('distance').innerHTML=((s-margin)/1000).toFixed(2)+' <span>/ '+((lane.len-2*margin)/1000).toFixed(2)+'</span> km';
  $('speed').textContent=Math.round(lane.speed*3.6);
  const grade=100*nose.y/Math.hypot(nose.x,nose.z);
  $('alt').textContent='標高 '+Math.round(p.y)+' m　'+(grade>=0?'+':'−')+Math.abs(grade).toFixed(1)+'%';
  dirty=false;
}
let last=0;
function frame(now) {
  const dt=last?Math.min(.10,(now-last)/1000):0;
  last=now;
  if(!paused&&!drag&&!document.hidden) {
    clock+=dt*pace;
    s+=lane.speed*dt*pace;
    if(s>=lane.len-margin)turn();
    dirty=true;
  }
  if(dirty)draw();
  requestAnimationFrame(frame);
}
function toggle(){
  paused=!paused;sync();urlState();
}
function sync(){
  $('symbol').setAttribute('d',paused?'M5 3 21 12 5 21Z':'M5 3h5v18H5zm9 0h5v18h-5z');
  $('play').setAttribute('aria-label',paused?'再生':'一時停止');
  $('pace').textContent=pace+'×';
}
function hide(on){
  document.body.classList.toggle('clean',on);
  $('reveal').hidden=!on;
}
function fail(e){
  $('status').textContent='3D表示を開始できませんでした。WebGL 2 対応のブラウザでお試しください。 '+e.message;
  console.error(e);
}
function install(){
  renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'});
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  camera=new THREE.PerspectiveCamera(48,1,.16,2500);
  camera.layers.enableAll();
  size();addEventListener('resize',size);
  $('play').onclick=toggle; $('reverse').onclick=turn;
  $('hide').onclick=()=>hide(true);$('reveal').onclick=()=>hide(false);
  $('pace').onclick=()=>{pace=pace===2?.5:pace*2;sync();};
  const full=$('full');
  full.hidden=!document.fullscreenEnabled;
  full.onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
  seek.oninput=()=>{s=margin+(lane.len-2*margin)*Number(seek.value)/10000;dirty=true;};
  route.onchange=()=>{reverse=false;load(route.value).then(urlState).catch(fail);};
  cameraMenu.onchange=()=>{orbit=tilt=0;dirty=true;urlState();};
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,orbit,tilt];};
  canvas.onpointermove=e=>{
    if(!drag)return;
    orbit=drag[2]+(e.clientX-drag[0])*.005;
    tilt=clamp(drag[3]+(e.clientY-drag[1])*.003,-.25,.86);
    dirty=true;
  };
  canvas.onpointerup=e=>{
    if(drag&&Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<4){
      if(document.body.classList.contains('clean'))hide(false);
      else if(Math.abs(orbit)+Math.abs(tilt)>.005){orbit=tilt=0;dirty=true;}
      else toggle();
    }
    drag=null;
  };
  canvas.onpointercancel=()=>{drag=null;};
  addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.target.tagName==='SELECT'&&['ArrowLeft','ArrowRight','Space'].includes(e.code))return;
    switch(e.code){
      case 'Space':toggle();break;
      case 'KeyR':turn();break;
      case 'KeyF':full.click();break;
      case 'KeyH':hide(!document.body.classList.contains('clean'));break;
      case 'KeyC':cameraMenu.selectedIndex=(cameraMenu.selectedIndex+1)%4;cameraMenu.onchange();break;
      case 'ArrowLeft':case 'ArrowRight':
        s=clamp(s+(e.code==='ArrowLeft'?-30:30),margin,lane.len-margin);dirty=true;break;
      case 'Escape':orbit=tilt=0;hide(false);dirty=true;break;
      default:return;
    }
    e.preventDefault();
  });
  sync();hide(params.has('clean'));
  return load(selected,num('s',margin)).then(()=>{
    if(!params.has('shot'))return requestAnimationFrame(frame);
    draw();
    // Frame-based export using the actual drive renderer, independent of wall time.
    const output=document.createElement('canvas');
    output.width=canvas.width;output.height=canvas.height;
    const g=output.getContext('2d');
    window.__driveFrame=async (theme,mode,from,seconds,caption=false)=>{
      if(theme!==T.data.scenic.theme)await load(theme);
      cameraMenu.selectedIndex=mode;
      clock=seconds;
      s=clamp(from+seconds*lane.speed,margin,lane.len-margin);
      draw();
      if(!caption)return canvas.toDataURL('image/jpeg',.95);
      g.save();
      g.drawImage(canvas,0,0);
      g.scale(output.width/1600,output.height/900);
      const fade=g.createLinearGradient(0,665,0,900);
      fade.addColorStop(0,'rgba(6,16,26,0)');
      fade.addColorStop(1,'rgba(6,16,26,.56)');
      g.fillStyle=fade;g.fillRect(0,665,1600,235);
      g.fillStyle='#ffdc82';g.fillRect(74,760,34,3);
      g.fillStyle='white';g.font='600 15px Helvetica, sans-serif';g.letterSpacing='3px';
      g.fillText('KEIVIEW    /    '+routes[theme][1],124,767);
      g.font='600 40px sans-serif';g.fillText(routes[theme][0],71,827);
      g.restore();
      return output.toDataURL('image/jpeg',.95);
    };
  });
}
try{install().catch(fail);}catch(e){fail(e);}

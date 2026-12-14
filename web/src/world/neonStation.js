import * as THREE from 'three';
import { canvas, lettering } from './neonArt.js';
import { SEM } from '../ego.js';

const PI=Math.PI, sides=[-1,1];

// A beam with its long axis between two local coordinates.
function strut(A,g,m,a,b,w) {
  const v=new THREE.Vector3(...a), d=new THREE.Vector3(...b).sub(v);
  v.addScaledVector(d,.5);
  const o=A.box(g,m,v.x,v.y,v.z,w,d.length(),w);
  o.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),d.normalize());
}

export function westSide(A) {
  const {ctx,ox,oz,art,block,box,part,color,sign,steel,trim,panel}=A;
  const R=ctx.rng('nishi'), ice=color('#74f1ff',2.25), warm=color('#ffe1a4',2.05);
  const red=color('#ff355c',5), pale=color('#a9c4e3',1.4);
  const name=lettering('宵 街 西 口    WEST  GATE','#11182e','#92e7ff');
  const glass=canvas(512,640,1.13,(g,w,h)=>{
    const sky=g.createLinearGradient(0,0,w,h);
    sky.addColorStop(0,'#09132c');sky.addColorStop(.33,'#344773');sky.addColorStop(.68,'#171b41');sky.addColorStop(1,'#23537b');
    g.fillStyle=sky; g.fillRect(0,0,w,h);
    for(let i=0;i<13;i++) for(let j=0;j<10;j++) {
      const x=i*40,y=j*64;
      if(R.chance(.45)){
        g.fillStyle=R.pick(['#f7d99d','#a0e8f7','#6783be','#ffeac6']);g.fillRect(x,y,39,44);
        g.fillStyle='#3020349e';g.fillRect(x,y+9,39,35);
        g.fillStyle='#202038';g.fillRect(x+6,y+22,9,16);
      }
      g.fillStyle='#0c1433';g.fillRect(x,y+45,40,18);g.fillRect(x,y,3,64);
      g.fillStyle='#6370a3';g.fillRect(x,y+47,39,2);
    }
  });
  // Recessed vertical ribs, crowns, plant rooms and occupied floors.
  function office(x,z,w,d,h,hue,twin=false) {
    const g=block(x,z), accent=color(hue,2);
    ctx.physics.addBox(ox+x,oz+z,w,d,0,0,h);
    const n=Math.ceil(h/36);
    box(g,steel,0,h*.5,0,w,h,d);
    for(const i of sides) {
      for(let j=0;j<n;j++) {
        const y=(j+.5)*h/n;
        sign(g,j%3===1?art.windows[5]:glass,0,y,i*(d/2+.02),w,h/n,i<0?PI:0);
        sign(g,j%2===1?glass:art.windows[9],i*(w/2+.02),y,0,d,h/n,i*PI/2);
        if (i===1) box(g,trim,0,j*h/n,0,w+.35,.55,d+.35);
      }
      for(let k=-4;k<=4;k++) {
        box(g,'#596282',k*w*.122,h/2,i*(d/2+.16),.36,h,.57);
        box(g,trim,i*(w/2+.16),h/2,k*d*.122,.57,h,.36);
      }
      for(const j of sides) box(g,accent,i*w*.504,h*.55,j*d*.505,.29,h*.9,.29);
      sign(g,name,0,8.8,i*(d/2+.7),w*.73,3,i<0?PI:0);
      for(let k=-2;k<=2;k++) {
        sign(g,art.interiors[1],k*w*.193,3.6,i*(d/2+.68),w*.185,6.4,i<0?PI:0);
        box(g,pale,k*w*.194,i===1?h-.87:h-.63,i*(d/2+.41),w*.18,.26,.15);
      }
      box(g,panel,0,6.8,i*(d/2+1.3),w,.45,3.3);
      box(g,warm,0,6.6,i*(d/2+2.97),w,.15,.15);
    }
    for(let j=0;j<4;j++) box(g,accent,0,h+j*1.4,0,w+.6-j*1.4,.45,d+.6-j*1.4);
    box(g,steel,0,h+2.26,0,w-5,4.62,d-5);
    for(const k of sides) {
      box(g,trim,k*w*.37,h+7,0,.38,11,.38);
      box(g,red,k*w*.37,h+12.5,0,.7,.9,.7);
    }
    if(twin) for(const s of sides) {
      const x=s*w*.255;
      box(g,trim,x,h+28,0,w*.39,53,d*.8);
      for(const k of sides) {
        sign(g,glass,x,h+28,k*d*.405,w*.38,52,k<0?PI:0);
        sign(g,glass,x+k*w*.196,h+28,0,d*.79,52,k*PI/2);
        box(g,accent,x+k*w*.199,h+54,0,.46,.7,d*.79);
        box(g,accent,x,h+55,k*d*.394,w*.41,1.3,1.18);
        box(g,accent,x+s*w*.18,h+28,k*d*.405,.52,54,.55);
      }
      box(g,panel,x,h+58,0,w*.28,7,d*.61);
      box(g,red,x,h+62,0,.83,.92,.83);
    }
  }
  office(-495,-97,63,54,161,'#789eff',true);
  office(-400,-140,42,46,113,'#ffcd90');
  office(-507,81,38,54,137,'#70eedc');
  office(-390,82,41,53,92,'#8c73ff');
  office(-463,90,32,44,76,'#ffac86');
  // Low public podiums, stone-paved forecourts and a pair of reflecting pools.
  const plaza=canvas(512,512,.91,(g,w,h)=>{
    for(let u=0;u<16;u++) for(let v=0;v<16;v++){
      g.fillStyle=R.pick(['#555575','#4d5176','#5f617d','#464666']);
      g.fillRect(u*32,v*32,32,32);
      g.fillStyle='#313455';g.fillRect(u*32,v*32,31,1);
    }
    g.strokeStyle='#aa955c';g.lineWidth=2;g.strokeRect(9,9,494,494);
  });
  for(const [x,z,w,d] of [[-445,-108,164,160],[-445,77,161,112]]) {
    const court=block(x,z);
    for(let i=0;i<5;i++) for(let j=0;j<4;j++) {
      const tile=sign(court,plaza,((i+.5)/5-.5)*w,.01,((j+.5)/4-.5)*d,w/5,d/4);
      tile.rotation.x=-PI/2;tile.userData.semClass=SEM.terrain;
    }
    for(let i=0;i<3;i++) {
      box(court,'#8a88ab',0,.04,(-.38+i*.36)*d,w,.05,.3);
      box(court,'#8a88ab',(-.39+i*.39)*w,.04,0,.3,.05,d);
    }
  }
  for(const [x,z] of [[-490,-44],[-407,39]]) {
    const g=block(x,z);
    box(g,'#0b4970',0,.15,0,47,.26,13);
    for(const s of sides) {
      box(g,ice,0,.32,s*6.5,47,.09,.17);
      box(g,warm,s*23.5,.32,0,.17,.09,13);
    }
    for(let i=-4;i<=4;i++) {
      for(let j=0;j<3;j++) {
        const obj=part(g,new THREE.TorusGeometry(1.36+j*.47,.042,5,24),ice,i*5,.312,0);
        obj.rotation.x=PI/2;
      }
      for(let k=-1;k<=1;k++) {
        const water=box(g,ice,i*5+.23*k,1.14,0,.063,1.8,.068);
        ctx.noBatch(water);
        ctx.onUpdate((_,t)=>{
          water.scale.y=1.6+.93*Math.sin(t*1.74+i*.6)-.32*Math.abs(k);
          water.position.y=.29+water.scale.y/2;
        });
      }
    }
  }
  // A tapered spindle with crossed helical structural ribbons.
  const tower=block(-414,-54), radius=y=>12.8+7.4*Math.sin((y+10)*PI/178);
  ctx.physics.addCylinder(ox-414,oz-54,20,0,165);
  for(let i=0;i<11;i++) {
    const y=i*15;
    part(tower,new THREE.CylinderGeometry(radius(y+15),radius(y),15,48,1,true),i%3?glass:art.windows[4],0,y+7.5,0);
    part(tower,new THREE.CylinderGeometry(radius(y)+.25,radius(y)+.25,.34,48,1,true),ice,0,y,0);
  }
  for(let j=0;j<12;j++) for(const side of sides) {
    const pt=y=>{
      const theta=j*PI/6+side*y*.039, r=radius(y)+.55;
      return [r*Math.cos(theta),y,r*Math.sin(theta)];
    };
    for(let i=0;i<33;i++) strut(A,tower,pale,pt(i*5),pt(i*5+5),.4);
  }
  part(tower,new THREE.SphereGeometry(12.8,28,16),glass,0,165,0).scale.y=.45;
  for(let i=0;i<24;i++){
    const angle=i*PI/12;
    sign(tower,art.interiors[1],15.2*Math.sin(angle),2.8,15.2*Math.cos(angle),3.96,5.5,angle);
    box(tower,ice,14.37*Math.sin(angle),6,14.37*Math.cos(angle),.14,11,.14);
  }
  box(tower,red,0,172,0,.67,1.28,.67);
  // An enclosed pedestrian bridge over the west boulevard.
  const rd=ctx.town.roads[101], f=rd.at(80);
  const skyway=block(f.x-ox,f.z-oz,Math.atan2(-f.tz,f.tx));
  for(const y of [7.8,12.3]) {
    box(skyway,steel,0,y,0,6,.48,50);
    box(skyway,ice,0,y+.33,0,6.08,.14,50);
  }
  for(const side of sides) {
    box(skyway,'#121b38',0,10,side*23,6.8,20,6.5);
    ctx.physics.addBox(f.x+f.nx*side*23,f.z+f.nz*side*23,6.8,6.5,skyway.rotation.y,0,20);
    for(let k=-3;k<3;k++){
      sign(skyway,art.interiors[1],side*2.86,10,(k+.5)*6.9,6.88,3.88,side*PI/2);
      strut(A,skyway,trim,[side*3,7.9,k*6.9],[side*3,12.1,(k+1)*6.9],.28);
    }
    sign(skyway,name,side*3.03,10.1,0,16.9,2.75,side*PI/2);
  }
  // Planted avenue and amber winter lights. The lamp geometry stays off the lanes.
  const crown=new THREE.IcosahedronGeometry(1,1), bulb=new THREE.IcosahedronGeometry(.069,0);
  for(const side of sides) for(let s=8;s<rd.len-1;s+=10) {
    if(Math.abs(s-80)<6) continue;
    const p=rd.at(s), x=p.x-ox+p.nx*side*14.5, z=p.z-oz+p.nz*side*14.5;
    const g=block(x,z);
    box(g,'#565471',0,.3,0,2.1,.6,2.1);
    box(g,'#382532',0,2.28,0,.26,4,.26);
    ctx.physics.addCylinder(ox+x,oz+z,.26,0,5);
    for(const k of sides) {
      strut(A,g,'#392639',[0,2.1,0],[k*1.55,4.46,.41],.19);
      const leaves=R.pick(['#076561','#124953','#2a5964']);
      for (let j=0;j<7;j++) {
        const a=j*2.4, r=j===6?0:.96;
        const b=part(g,crown,leaves,k*.94+r*Math.sin(a),4.23+.38*(j%3)+(j===6?1.61:0),r*Math.cos(a));
        b.scale.set(1.05,1.04+j*.05,1.05);
        b.userData.semClass=SEM.vegetation;
        const light=part(g,bulb,warm,k*.97+1.84*Math.sin(a),4.41+.41*(j%3),1.84*Math.cos(a));
        light.scale.setScalar(1.24);
      }
      for(let j=0;j<10;j++) part(g,bulb,warm,k*(j*.14+.13),2.3+j*.22,.23);
    }
    for(let j=0;j<18;j++) {
      const a=j*1.7;
      part(g,bulb,warm,Math.sin(a)*.177,.6+j*.135,Math.cos(a)*.177);
    }
  }
  return {x:ox-350,z:oz+3,y:2.1,fly:true,yaw:75,pitch:19,label:'西口高層街'};
}

function coach(A,g,paint,title) {
  const {box,sign,color,part,steel,trim}=A;
  const rubber='#101122', lamp=color('#fff2bb',3.2);
  const sideWindows=canvas(768,128,1.16,(g,w,h)=>{
    g.fillStyle='#162338';g.fillRect(0,0,w,h);
    for(let k=0;k<9;k++) {
      const x=9+84*k;
      const gradient=g.createLinearGradient(0,5,0,110);
      gradient.addColorStop(0,'#ffe9bf');gradient.addColorStop(.51,'#b4bcc9');gradient.addColorStop(1,'#635c76');
      g.fillStyle=gradient;g.fillRect(x,9,79,105);
      g.fillStyle='#fffbe3';g.fillRect(x+2,17,71,6);
      for(let i=0;i<3;i++) {
        g.fillStyle='#303855';g.fillRect(x+3+i*25,68,17,47);
        if((k+i)%3) {g.fillStyle='#442432';g.beginPath();g.arc(x+11+i*25,62,9,0,2*PI);g.fill();}
      }
      g.fillStyle='#3d4455';g.fillRect(x,36,79,4);
      g.fillStyle='#faf6ef44';g.fillRect(x+9,9,21,104);
    }
  });
  const wheel=new THREE.CylinderGeometry(.475,.475,.36,24),hub=new THREE.CylinderGeometry(.259,.259,.38,20);
  box(g,rubber,0,.54,0,2.34,.41,10.64);
  box(g,'#dfdce3',0,1.73,0,2.49,2.61,10.79);
  box(g,paint,0,.75,0,2.52,.58,10.85);
  box(g,paint,0,2.96,0,2.54,.21,10.83);
  box(g,trim,0,3.24,-.6,1.85,.37,4.9);
  for(const s of sides){
    sign(g,sideWindows,s*1.263,2.15,0,10.71,1.45,s*PI/2);
    box(g,paint,s*1.269,1.32,0,.039,.14,10.75);
    box(g,steel,s*1.277,1.62,4.48,.064,2.34,1.12);
    for(const z of [4.22,4.75]) box(g,'#485473',s*1.32,1.7,z,.05,1.91,.435);
    for(let j=0;j<4;j++) box(g,trim,s*1.286,.64+j*.13,-4.59,.052,.063,1.09);
    for(const z of [-3.35,3.4]) {
      part(g,wheel,rubber,s*1.145,.52,z).rotation.z=PI/2;
      part(g,hub,'#9394a2',s*1.152,.52,z).rotation.z=PI/2;
    }
    box(g,steel,s*1.18,2.6,5.63,.14,.11,.73);
    box(g,rubber,s*1.37,2.37,5.98,.22,.52,.18);
    box(g,lamp,s*.91,.84,5.444,.4,.23,.09);
    box(g,'#ffc144',s*.88,.59,5.45,.54,.065,.09);
    box(g,'#ff313d',s*1,.97,-5.434,.27,.54,.09);
    box(g,steel,s*1.246,2,1.3,.055,1.83,.1);
  }
  box(g,'#16213c',0,2.07,5.408,2.34,1.76,.11);
  for(let i=-1;i<=1;i++) box(g,steel,0,.93+i*.1,5.461,1,.041,.03);
  box(g,'#39537a',0,2.06,5.469,2.21,1.09,.018);
  box(g,'#192639',0,1.75,5.49,2.2,.48,.013);
  for(const s of sides) {
    box(g,trim,s*.58,1.89,5.5,.79,.053,.023).rotation.z=.25;
    box(g,'#11142a',s*.73,2.15,5.504,.28,.35,.03);
    box(g,'#f3b28e',s*.73,2.12,5.53,.206,.19,.03);
    box(g,'#1a2141',s*.73,1.85,5.505,.45,.31,.043);
  }
  box(g,steel,0,2.06,5.48,.058,1.19,.04);
  box(g,'#0b694e',0,.604,5.474,.45,.21,.03);
  sign(g,title,0,2.772,5.478,2.25,.296);
  sign(g,title,0,2.416,-5.41,1.99,.38,PI);
  g.traverse(o=>{ if(o.isMesh) o.userData.semClass=SEM.vehicle; });
}

export function terminal(A) {
  const {ctx,ox,oz,art,place,block,box,part,color,sign,steel,trim,panel}=A;
  // Blue and jade departure concourse under the station viaduct.
  const g=block(-88,47), tile='#394157',light=color('#d5fff5',2.7),jade=color('#17ffb5',2.6);
  const title=lettering('宵街駅　高速バスターミナル','#062937','#d1fff8',2);
  const subtitle=lettering('S O U T H    E X I T      |      B U S    T E R M I N A L','#113449','#75f9cc',2);
  const labels=['01   西口中央公園','02   北町・空港','03   星見台駅','04   湾岸循環'].map(s=>lettering(s,'#0a1020','#ffb34a',2.24));
  box(g,tile,0,.001,36,83,.04,74).userData.semClass=SEM.terrain;
  box(g,panel,0,3.1,-6.7,78,6.4,6.48);
  ctx.physics.addBox(ox-88,oz+40.3,78,6.48,0,0,6.4);
  // The tracks run behind the signs. Raise the fascia above the trains.
  box(g,steel,0,14.67,3.53,80,5.3,1.2);
  for(const x of [-37,-20,19,36]) box(g,trim,x,8.8,3.54,.45,16,.61);
  sign(g,title,0,15.68,4.18,43,3.82);
  sign(g,subtitle,0,12.91,4.18,37,1.31);
  for(const y of [6,11.98,17.6]) box(g,jade,0,y,4.25,79,.16,.16);
  const concourse=canvas(672,320,1.36,(c,w,h)=>{
    const fill=(m,x,y,W,H)=>{c.fillStyle=m;c.fillRect(x,y,W,H);};
    fill('#384257',0,0,w,h);fill('#7a8592',0,90,w,230);
    for(let i=0;i<6;i++){
      const x=i*112;
      fill('#fff7d2',x+6,20,100,9);fill('#121c31',x+5,105,102,207);
      fill('#9dcedd',x+8,108,95,140);fill('#07294c',x+8,163,95,10);
      fill('#12ceaa',x+8,174,95,6);fill('#172631',x+54,105,4,170);
      fill('#ecfcff',x+13,244,82,3);
    }
    fill('#102335',79,46,516,44);c.font='bold 31px sans-serif';c.fillStyle='#edfff6';
    c.fillText('↑   南改札      South Gate      きっぷ',336,65,496);
  });
  for(let k=-5;k<=5;k++) {
    sign(g,concourse,k*7,2.61,-3.43,6.88,4.86);
    box(g,light,k*7,5.85,1.75,.27,.17,11);
  }
  const timetable=canvas(768,256,1.85,(c,w,h)=>{
    c.fillStyle='#09192e';c.fillRect(0,0,w,h);
    c.textAlign='left';c.font='bold 30px "Hiragino Sans",sans-serif';
    for(const [i,s] of ['発車時刻   行先             のりば','21:05   西口中央公園       1','21:12   北町・空港         2','21:15   星見台駅           3','21:20   湾岸循環           4'].entries()){
      c.fillStyle=i===0?'#dafbff':i===2?'#ffce57':'#58ffc6';c.fillText(s,44,25+50*i,674);
    }
  });
  for(const x of [-27,27]) sign(g,timetable,x,3.79,2.05,9.3,3.12);
  const colours=['#18aaa7','#ea6836','#5251da','#cf2b5f'];
  for(let i=0;i<4;i++) {
    const x=-24+i*14;
    const canopy=place(g,new THREE.Group(),x,0,8);
    box(canopy,trim,0,.11,8,4.44,.22,21);
    box(canopy,steel,0,4.76,7,5.28,.53,23);
    for(const s of sides) {
      box(canopy,light,2.5*s,4.5,7,.17,.14,23);
      box(canopy,'#ffbf3c',1.84*s,.235,8,.216,.03,20.83);
      for(let j=0;j<6;j++) box(canopy,'#ffeadb',s*1.9,.034,19.5+j*.7,.31,.021,.38);
    }
    const tag=lettering('のりば   '+(i+1)+'    BUS','#084a4f','#ecffff',1.82);
    sign(canopy,tag,0,4.55,18.59,5.17,.97);
    for (const q of [0,8,16]) {
      box(canopy,trim,0,2.42,q,.43,4.77,.53);
      box(canopy,jade,0,3.53,q+.28,.23,1.88,.036);
      box(canopy,'#735046',.44,.73,q,1,.21,2.45);
      ctx.physics.addCylinder(ox-88+x,oz+8+47+q,.37,0,4.88);
    }
    for (const u of [2.59,7.5]) box(canopy,'#ebe6ce',u,.037,8,.106,.02,20);
    const bus=place(g,new THREE.Group(),x+5,0,19);
    coach(A,bus,colours[i],labels[i]);
    ctx.physics.addBox(ox-88+x+5,oz+66,2.55,10.89,0,0,3.15);
  }
  // A circulating shuttle in its own loop behind the four stands.
  if(ctx.neon.traffic){
    const shuttle=ctx.add(new THREE.Group());shuttle.userData.sem=SEM.vehicle;
    coach(A,shuttle,'#1575c0',labels[3]);
    const loop=new THREE.CatmullRomCurve3([[-30,40],[-18,37],[25,37],[34,41],[34,55],[21,62],[-20,62],[-32,56]].map(([x,z])=>new THREE.Vector3(ox-88+x,0,oz+47+z)),true);
    ctx.onUpdate((_,t)=>{
      const u=(t/48+.22)%1, d=loop.getTangentAt(u);
      shuttle.position.copy(loop.getPointAt(u)); shuttle.rotation.y=Math.atan2(d.x,d.z);
    });
    ctx.physics.addDynamic(()=>[{cx:shuttle.position.x,cz:shuttle.position.z,w:2.54,d:10.86,rotY:shuttle.rotation.y,y0:0,y1:3.24}]);
  }
  for(let i=-4;i<=4;i++) box(g,'#dad9cf',i*.72,.042,30,.424,.02,7.2);
  for(let i=-3;i<=3;i++) {
    const x=i*11;
    box(g,'#f3eedf',x,.043,65,6,.02,.16);
    box(g,'#f3eedf',x+3,.043,62,.16,.02,6.15);
  }
  for(let i=-198;i<202;i+=8) {
    const rail=block(i,46);
    for(const s of sides) box(rail,trim,0,8.33,.92*s,8,.14,.16);
    box(rail,light,0,6.31,0,3.36,.091,.49);
    box(rail,'#222638',0,9.65,2.64,.082,3.13,.082);
    box(rail,trim,0,9.45,2.64,8,.1,.1);
  }
  for(const x of [-192,188]) {
    const shelter=block(x,46);
    for(const s of sides) box(shelter,steel,0,10.69,s*2.77,30,4.61,.27);
    box(shelter,trim,0,13,0,30,.25,5.8);
  }
  return {x:ox-76,z:oz+82,y:2.38,fly:true,yaw:28,pitch:8,label:'南口バスターミナル'};
}

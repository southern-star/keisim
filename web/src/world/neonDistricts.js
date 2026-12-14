// The landmarks use the same street tangent frames, materials and clock as the scramble.
import * as THREE from 'three';
import { canvas, shop, lettering } from './neonArt.js';
import { westSide, terminal } from './neonStation.js';

const PI=Math.PI, sides=[-1,1];
// The stations, shop rows and office plazas replace ordinary frontage lots.
export function reserved(x,z) {
  return (x>72 && x<133 && z>-186 && z<144) ||
    (x>-556 && x< -337 && z>-182 && z<135) ||
    (x>-151 && x< -45 && z>40 && z<126) ||
    (Math.abs(x+12)<37 && Math.abs(z+402)<38);
}

function marquee(title,sub,red) {
  return canvas(1024,256,2.15,(g,w,h)=>{
    g.fillStyle=red?'#5a051a':'#211424'; g.fillRect(0,0,w,h);
    for (const [i,c] of [[4,'#ff2e3e'],[16,'#ffb45c'],[23,'#fe4748']]) {
      g.strokeStyle=c; g.lineWidth=5; g.strokeRect(i,i,w-2*i,h-2*i);
    }
    g.shadowColor='#ff2700'; g.shadowBlur=15;
    g.fillStyle='#fff5bc';
    g.font='900 135px "Hiragino Sans","Noto Sans CJK JP",sans-serif';
    g.fillText(title,512,100,906);
    g.font='bold 35px sans-serif'; g.fillStyle='#ffbf77'; g.fillText(sub,512,198,820);
    for(const u of [55,969]){
      g.fillStyle='#ff4556';g.beginPath();g.arc(u,120,24,0,2*PI);g.fill();
      g.fillStyle='#fff8dc';g.beginPath();g.arc(u,120,12,0,2*PI);g.fill();
    }
  });
}

function nightRow(A) {
  const {ctx,ox,oz,art,place,block,box,part,color,sign,walls,roof,store,blade,steel,panel,trim}=A;
  const r=ctx.town.roads[32], R=ctx.rng('ichibangai');
  const shops=[
    ['星座劇場','STAR  THEATRE','#14143a','#ffb348'],['夜光百貨','N E O N','#db1363','#fff8bd'],
    ['音楽喫茶','45 RPM','#250d25','#77ffef'],['麻雀','東西南北','#0f7c64','#fff574'],
    ['焼肉横丁','炭 火','#270e13','#ff5240'],['ボウリング','BOWL ★','#174ac4','#fbffff'],
    ['夜桜座','SHOW TIME','#441063','#ff64c0'],['天文館','COSMO','#060c2d','#b2cbff'],
    ['猫カフェ','M O C H I','#ffe048','#d7194d'],['ダーツ','BULL  01','#121432','#97ff63'],
  ].map(shop);
  // Street-level theatre foyers: ticket windows, a row of backlit movie
  // posters, and pools of light falling on the pavement.
  const foyers=shops.map(({bg,fg},i)=>canvas(768,256,1.2,(g,w,h)=>{
    const fill=(c,x,y,W,H)=>{g.fillStyle=c;g.fillRect(x,y,W,H);};
    fill('#101326',0,0,w,h);fill(bg,0,5,w,22);fill(fg,0,13,w,4);
    for (let j=0;j<3;j++) {
      const x=15+j*145;
      fill('#f7c384',x,34,139,188);
      g.drawImage(art.posters[(i+j)%3].map.image,x+5,39,129,110);
      fill('#16142a',x+5,151,129,66);
      g.fillStyle='#ffdea1';g.font='bold 22px sans-serif';
      g.fillText(['19:30','21:00','22:45'][j],x+70,173);
      g.font='bold 15px sans-serif';g.fillText('SCREEN  0'+(j+1),x+70,201);
    }
    const glow=g.createLinearGradient(0,31,0,236);
    glow.addColorStop(0,'#fff1a6');glow.addColorStop(.27,'#e2796c');glow.addColorStop(1,'#572549');
    fill(glow,465,29,282,207);
    for(let k=0;k<5;k++) fill('#22182d',465+k*70,30,6,206);
    for(let k=0;k<9;k++) fill('#fff7a2',25+81*k,5,10,10);
    fill('#140f35',465,104,282,31);
    g.fillStyle='#fff3d1';g.font='bold 21px sans-serif';g.fillText('T I C K E T S   /   入口',604,120);
    fill('#9b3446',447,236,321,20);
  }));
  const frame=s=>{
    const f=r.at(s);
    return block(f.x-ox,f.z-oz,Math.atan2(-f.tx,-f.tz));
  };
  const neon=['#ff1243','#f93dc8','#4be9fa','#ffca38','#947bff','#5effb9'];
  const ruby=color('#ff153a',4), ivory=color('#fff1a6',4), bulb=new THREE.SphereGeometry(1,7,5);
  const gold=color('#ffbb35',2.2);
  const entrance=marquee('宵街一番街','Y O I M A C H I     •     I C H I B A N G A I',true);
  const exit=marquee('宵街北通り','N O R T H    A V E N U E',false);
  for(const s of [18,139]) {
    const g=frame(s);
    for(const side of sides) {
      const x=side*5.48;
      box(g,'#520d27',x,4,0,.55,8,1);
      for(const dx of [-.21,0,.21]) box(g,ruby,x+dx,4,.53,.085,7.8,.07);
      box(g,steel,x,.52,0,.81,1.04,1.13);
      box(g,ruby,x,8.15,0,1.05,.6,1.24);
      for(let j=0;j<3;j++) part(g,bulb,j===1?ivory:ruby,x,8.72+j*.47,0).scale.setScalar(.29-j*.035);
      for(let j=0;j<17;j++) part(g,bulb,ivory,x,1.3+.36*j,.61).scale.setScalar(.063);
      const p=g.localToWorld(new THREE.Vector3(x,0,0));
      ctx.physics.addCylinder(p.x,p.z,.38,0,8);
      sign(g,s<30?entrance:exit,0,7.52,.48*side,10.52,2.61,side<0?PI:0);
    }
    box(g,'#9c1620',0,7.53,0,10.66,2.71,.84);
    for(const y of [5.82,6.06,8.94,9.18]) box(g,ruby,0,y,0,11.32,.125,1.13);
    for(let i=-19;i<=19;i++) {
      const y=9.64+.79*(1-Math.abs(i/19)**2);
      box(g,gold,i*.266,y,0,.23,.16,.4);
      part(g,bulb,ivory,i*.266,5.86,.63).scale.setScalar(.068);
    }
    for(let k=0;k<3;k++) {
      const bulbs=new THREE.Group();
      for(let i=-18+k;i<=18;i+=3) {
        part(bulbs,bulb,ivory,i*.273,9.33,.55).scale.setScalar(.082);
        part(bulbs,bulb,ruby,i*.273,9.07,.55).scale.setScalar(.071);
      }
      g.add(bulbs); ctx.noBatch(bulbs);
      ctx.onUpdate((_,t)=>{ bulbs.visible=Math.floor(t*4)%3!==k; });
    }
  }
  for(const side of sides) {
    let s=5, last=-1;
    while(s<r.len-10) {
      const w=Math.min(R.range(7,11.4),r.len-5-s);
      const f=r.at(s+w/2);
      const yaw=Math.atan2(-side*f.nx,-side*f.nz);
      const g=block(f.x-ox+side*7.1*f.nx,f.z-oz+side*7.1*f.nz,yaw);
      const h=R.int(7,13)*3.25, d=R.range(10,15);
      walls(g,w-.36,d,h,R.pick(art.windows));roof(g,w-.36,d,h);
      let n=R.int(0,shops.length-1);
      if(n===last) n=(n+1)%shops.length;last=n;
      const brand=shops[n], accent=color(R.pick(neon),3);
      const room=R.pick([art.interiors[0],art.interiors[3],art.interiors[2],art.interiors[5]]);
      store(g,0,0,w-.3,brand,[0,6,7].includes(n)?foyers[n]:[2,4,8].includes(n)?art.interiors[0]:room);
      blade(g,w*.36,10.3,10.6,brand);
      blade(g,-w*.35,16,13.5,R.pick(art.shops));
      for(let i=0;i<3;i++) {
        const m=R.pick([...shops,...art.shops]);
        sign(g,m.blade,(i-1)*w*.307,11,.28,w*.282,12.2);
      }
      for(let i=0;i<3;i++) sign(g,R.pick(shops).fascia,0,18.45+i*1.81,.16,w-.7,1.59);
      for(let i=0;i<3;i++) box(g,accent,0,h-i*.48,.17,w-.3,.1,.16);
      if (h>30) {
        sign(g,R.pick(art.posters),0,h-5.3,.29,w-.52,6.2);
        for(const a of sides) box(g,accent,a*(w/2-.21),h-5.3,.28,.1,6.3,.08);
      }
      if(R.chance(.58)) {
        box(g,panel,0,h+1.28,-.6,w,2.53,1.36);
        sign(g,brand.fascia,0,h+1.28,.105,w-.13,2.39);
      }
      // Pavement vending machines with a lit selection window and return slot.
      if(Math.abs(s+w/2-18)>4 && Math.abs(s+w/2-139)>4 && R.chance(.42)) {
        const x=-w*.36;
        box(g,trim,x,1.04,.61,1.06,1.86,.76);
        sign(g,art.interiors[3],x,1.37,1.002,.93,.81);
        box(g,accent,x,.91,1.014,.9,.04,.05);
        box(g,steel,x,.49,1.01,.69,.21,.03);
        for(const s of sides) {
          sign(g,art.shops[9].blade,x+s*.54,1.04,.63,.73,1.78,s*PI/2);
          box(g,accent,x+s*.48,1.02,1.02,.024,1.62,.04);
        }
      }
      s+=w;
    }
  }
  for(let s=28;s<140;s+=14) {
    const g=frame(s);
    for(let i=-12;i<=12;i++) {
      const y=7.2+1.7*(i/12)**2;
      box(g,steel,i*.536,y,0,.58,.052,.07).rotation.z=.53*i/12;
      part(g,bulb,i%2?ivory:ruby,i*.536,y-.155,0).scale.setScalar(.093);
    }
  }
  const f=r.at(1.5);
  return {x:f.x,z:f.z,y:1.7,fly:true,yaw:6.6,pitch:12,label:'宵街一番街'};
}

function yokocho(A) {
  const {ctx,ox,oz,art,block,box,part,color,sign,walls,steel,trim}=A;
  const r=ctx.town.roads[30], R=ctx.rng('lantern-shops');
  const guests=ctx.neon.guests=[];
  const silk=new THREE.SphereGeometry(1,16,10), lid=new THREE.CylinderGeometry(.13,.13,.09,12);
  const red=color('#ff3616',2.2), amber=color('#ffba46',2.5), cream=color('#ffdb8a',2);
  const wood=['#63293a','#853919','#412332','#592634','#72311f'];
  const menu=['やきとり','おでん','焼ぎょうざ','炭火焼','串かつ','煮こみ','たこ焼','魚と酒','天ぷら','小料理','うなぎ','手打蕎麦'];
  const boards=menu.map((name,i)=>lettering(name+'  '+['千鳥','ふくろう','与市','ひさご','山猫'][i%5],i%2?'#501319':'#ffcf86',i%2?'#fff1c1':'#331722',1.4));
  const flags=menu.map((text,i)=>canvas(400,140,1.22,(g,w,h)=>{
    g.fillStyle=['#231943','#a51d16','#442522','#151f3d'][i%4];g.fillRect(0,0,w,h);
    g.fillStyle='#fff4ce';g.font='800 72px "Hiragino Mincho ProN",serif';g.fillText(text,200,65,362);
    for(let j=1;j<5;j++){g.fillStyle='#160c20';g.fillRect(j*80,32,4,110);}
  }));
  const lamp=(g,x,y,z,m)=>{
    part(g,silk,m,x,y,z).scale.set(.192,.305,.192);
    for(const s of sides) part(g,lid,steel,x,y+s*.28,z);
    for(let j=-2;j<=2;j++) box(g,'#a13c2a',x,y+.06*j,z+.182,.113,.012,.013);
  };
  const drinks=['#a1cc89','#904133','#f29b25','#4d7b59','#392737'];
  const kitchens=Array.from({length:5},(_,n)=>canvas(640,320,1.36,(g,w,h)=>{
    const fill=(c,x,y,W,H)=>{g.fillStyle=c;g.fillRect(x,y,W,H);};
    const grad=g.createLinearGradient(0,0,0,h);
    grad.addColorStop(0,'#622534');grad.addColorStop(.36,n%2?'#ffb84e':'#ffda9f');grad.addColorStop(1,'#471926');
    fill(grad,0,0,w,h);
    for(let j=0;j<14;j++) {
      const x=j*46;
      fill('#401120',x,0,4,310);fill('#ffefd2',x+8,37,31,102);
      g.fillStyle='#281534';g.font='bold 21px serif';
      [...R.pick(menu)].forEach((c,i)=>g.fillText(c,x+24,51+i*20));
    }
    for(let j=0;j<32;j++) {
      const x=j*20,y=R.range(159,185),m=R.pick(drinks);
      fill(m,x+3,y,15,217-y);fill(m,x+7,y-15,7,16);
      fill('#fff1cb',x+4,189,12,17);
    }
    fill('#34111f',0,214,w,16);fill('#ea9144',0,230,w,6);
    for(let j=0;j<6;j++) {
      const x=20+j*109;
      fill('#371a20',x,0,7,56);fill('#ffd786',x-18,46,42,23);
      fill('#fff3c2',x-15,66,36,6);fill('#220b16',x,258,78,47);
    }
  }));
  for(const side of sides) {
    let s=5, last=-1;
    while(s<r.len-13) {
      const w=R.range(4,6.7), f=r.at(s+w/2);
      if(Math.abs(f.z-oz-46)<7) { s+=w; continue; }
      const g=block(f.x-ox+f.nx*side*4.5,f.z-oz+f.nz*side*4.5,Math.atan2(-f.nx*side,-f.nz*side));
      const h=R.range(5.7,8.2),pick=R.int(0,menu.length-1), wall=R.pick(wood);
      const k=last===pick?(pick+1)%menu.length:pick;
      last=k;
      walls(g,w-.15,8,h,art.windows[0]);
      box(g,wall,0,h/2,.1,w-.13,h,.27);
      for (let j=0;j<w/.38;j++) box(g,'#2a1c29',-.5*w+.21+j*.38,h/2,.26,.04,h,.04);
      for(const y of [3.42,h]) {
        box(g,'#232033',0,y,.55,w+.16,.29,1.95).rotation.x=.17;
        box(g,'#604139',0,y-.15,1.5,w+.2,.135,.15);
      }
      sign(g,boards[k],0,4.19,.3,w-.4,1.22);
      sign(g,R.pick(kitchens),0,1.53,.31,w-.48,2.74);
      for(const x of [-.425,0,.425]) box(g,wall,w*x,1.45,.42,.134,2.9,.26);
      for(const x of [-.4,.4]) lamp(g,w*x,2.37,1.21,x<0?red:cream);
      const flag=box(g,wall,w*.37,3.8,.95,.08,1.34,1.42);
      for(const d of sides) sign(g,flags[k],flag.position.x+d*.05,3.79,.97,1.37,1.24,d*PI/2);
      box(g,amber,0,3.04,1.08,w-.33,.05,.056);
      sign(g,flags[k],0,2.4,.82,w*.62,.97);
      box(g,'#9b522c',0,1.07,.65,w*.74,.14,.75);
      for(let i=0;i<6;i++) {
        const x=w*.31-i*.16,m=R.pick(drinks);
        box(g,m,x,1.34,.79,.112,.38,.11);
        box(g,m,x,1.57,.79,.052,.12,.054);
        box(g,'#ffe498',x,1.34,.854,.095,.135,.01);
      }
      if (k%3!==1) {
        part(g,new THREE.CylinderGeometry(.225,.13,.15,13),'#ece0b3',-.33,1.2,.78);
        part(g,lid,'#b44120',-.33,1.25,.78).scale.set(1.52,.63,1.52);
        box(g,steel,-.36,1.315,.69,.48,.027,.029).rotation.y=.21;
        box(g,steel,-.36,1.315,.76,.48,.027,.029).rotation.y=.21;
      }
      // Some diners stand at the counter in place of a stool. The model
      // gets only the street geometry. Walking-mode people use these anchors.
      const occupied=s>11 && (k%2===0 || s<26);
      const stools=R.chance(.77);
      for(let i=-1;i<=1;i++){
        if (occupied && (i===0 || (i===-1 && k%3===1))) {
          const p=g.localToWorld(new THREE.Vector3(i*w/4,0,1.17));
          guests.push({x:p.x,z:p.z,yaw:Math.atan2(-side*f.nz,side*f.nx)});
          continue;
        }
        if (!stools) continue;
        box(g,'#2b1721',i*w/4,.38,1.22,.16,.7,.16);
        box(g,'#b42f21',i*w/4,.74,1.22,.44,.09,.38);
      }
      // Exterior flue, air conditioner and shuttered second-floor window.
      box(g,trim,w*.42,h-1,.42,.23,2,.24);
      sign(g,art.interiors[0],-.31,5.35,.33,w*.51,.7);
      if(h>6.7) {
        box(g,'#988986',-1.2,6.14,.47,1,.64,.45);
        for(let j=0;j<5;j++) box(g,steel,-1.2,5.95+.08*j,.707,.8,.034,.03);
      }
      s+=w;
    }
  }
  const entrance=marquee('灯 り 横 丁','A K A R I     A L L E Y',false);
  for(let s=7;s<93;s+=8.8) {
    const f=r.at(s), g=block(f.x-ox,f.z-oz,Math.atan2(-f.tx,-f.tz));
    if(s===7) {
      for(const d of sides) {
        box(g,'#700f1a',3.36*d,3.1,0,.245,6.2,.35);
        const pos=g.localToWorld(new THREE.Vector3(3.36*d,0,0));
        ctx.physics.addCylinder(pos.x,pos.z,.14,0,6.2);
        sign(g,entrance,0,5.66,d*.24,6.7,1.55,d<0?PI:0);
      }
      box(g,steel,0,5.69,0,6.94,1.79,.39);
      box(g,red,0,6.64,0,7.3,.15,.8);
    }
    for(let i=-5;i<=5;i++) {
      const y=4.95+.038*i*i;
      box(g,steel,i*.68,y,0,.72,.038,.05).rotation.z=.11*i;
      lamp(g,i*.68,y-.34,0,(i+Math.round(s))%3===0?cream:red);
    }
    for(let i=0;i<3;i++) box(g,steel,2.84+.18*i,6.8+.34*i,0,.032,.032,9.3);
  }
  const f=r.at(0);
  return {x:f.x-f.tx*2.7,z:f.z-f.tz*2.7,y:1.58,fly:true,yaw:6.35,pitch:10,label:'灯り横丁'};
}

export function buildDistricts(A) {
  const {ox,oz}=A;
  return [nightRow(A),westSide(A),terminal(A),yokocho(A),
    {x:ox-265,z:oz+94,y:156,fly:true,yaw:54,pitch:-13,label:'西口の夜景'}];
}

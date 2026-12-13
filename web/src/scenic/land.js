// The world is in the same frame as town.js. Use the actual centre line and its
// normals for the road and the first metre of verge. Extend each section due
// east/west after that so the hillside can't double back on a tight inside bend.
import * as THREE from 'three';
import {SEM} from '../ego.js';

const {clamp, lerp, smoothstep} = THREE.MathUtils;
const {sin, cos} = Math;

function hash(x,y) {
  let h = Math.imul(x, 1619) ^ Math.imul(y, 31337);
  h = Math.imul(h ^ (h >>> 15), 0x1b873593);
  return ((h ^ h >>> 13) >>> 0) / 4294967296;
}
function noise(x,y) {
  const i=Math.floor(x), j=Math.floor(y), u=smoothstep(x-i,0,1), v=smoothstep(y-j,0,1);
  return lerp(lerp(hash(i,j),hash(i+1,j),u),lerp(hash(i,j+1),hash(i+1,j+1),u),v);
}
const ridge = (x,z) => .54*noise(x,z)+.26*noise(x*2.3,z*2.3)+.13*noise(x*5.8,z*5.8)+.07*noise(x*13,z*13);

// Loft a strip. In all strips, columns run west to east and rows run north.
export function grid(rows, cols, point) {
  const n=rows.length*cols.length, p=new Float32Array(n*3), uv=new Float32Array(n*2);
  const ix=new (n>65535 ? Uint32Array : Uint16Array)((rows.length-1)*(cols.length-1)*6);
  let i=0, j=0;
  for (let r=0; r<rows.length; r++) for (let c=0; c<cols.length; c++, i++) {
    const [x,y,z,u,v]=point(rows[r],cols[c],r,c);
    p[3*i]=x; p[3*i+1]=y; p[3*i+2]=z; uv[2*i]=u; uv[2*i+1]=v;
    if (r && c) {
      const a=i-cols.length-1;
      ix[j++]=a; ix[j++]=a+1; ix[j++]=i; ix[j++]=a; ix[j++]=i; ix[j++]=i-1;
    }
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(p,3));
  g.setAttribute('uv',new THREE.BufferAttribute(uv,2));
  g.setIndex(new THREE.BufferAttribute(ix,1));
  g.computeVertexNormals();
  return g;
}

export function section(T) {
  const road = T.roads[0], {pts,cum,len,hw}=road;
  // Averaging the tangent either side of a sample removes heading quantisation
  // in the export. Linear continuation is only for the land beyond each end.
  function sample(s) {
    let lo=1, hi=cum.length-1;
    while(lo<hi) { const mid=(lo+hi)>>1; if(cum[mid]<s) lo=mid+1; else hi=mid; }
    const i=lo, a=pts[i-1], b=pts[i], u=(s-cum[i-1])/(cum[i]-cum[i-1]);
    return [lerp(a[0],b[0],u),lerp(a[1],b[1],u)];
  }
  function at(s) {
    const [x,z]=sample(s), a=sample(s-.5), b=sample(s+.5);
    const theta=Math.atan2(b[0]-a[0], a[1]-b[1]);
    const tx=sin(theta), tz=-cos(theta);
    return {x,z,s,tx,tz,theta, point(right, up=0) {
      const d=clamp(right,-hw-1,hw+1);
      const X=x-tz*d+(right-d), Z=z+tx*d;
      return [X,T.elevation(Z)+up,Z];
    }};
  }
  const rows = step => Array.from({length:Math.ceil(len/step)+1},(_,i)=>at(Math.min(i*step,len)));
  return {at,rows,len,hw};
}

export function landscape(T, line, mats, add, palette) {
  const theme=T.data.scenic.theme;
  const cape=theme==='coast', dusk=theme==='sunset', lake=theme==='lake', snow=theme==='alpine';
  const forest=theme==='forest', sand=theme==='desert', water=cape||dusk||lake;
  const {hw,len,at}=line;
  // A coastal shelf, a sharp cut on the uphill side, then the broken ridge.
  // Keep these functions continuous: the same sample places rocks and trees.
  function ground(row, side, d) {
    const [x,h,z]=row.point(side*(hw+d));
    const a=noise(z*.017,d*.019), b=noise(z*.077,d*.103), c=noise(z*.48,d*.50);
    const big=ridge(x*.005+13,z*.005);
    const out=Math.max(0,d-.8);
    const rough=smoothstep(d,.5,4)*(2*(b-.5)+.85*(c-.5));
    let rise=0, plants=.54;
    if (water && side<0) {
      const fall=cape ? 1.1+1.35*noise(z*.009,8) : dusk ? .24+.23*noise(z*.012,7) : .088+.11*noise(z*.008,1);
      rise= -out*fall + rough*(cape?2.1:.42) + (a-.5)*Math.min(out,24)*(cape?.68:.24);
      if(cape){
        const spur=Math.pow(noise(z*.0073,5),3);
        rise+=smoothstep(d,2,34)*(spur*31+12*(big-.42)+6*(b-.5));
      }
      plants=cape?.18+.45*a-.27*b:.46+.51*a;
    } else if(cape) {
      const cut=smoothstep(a+.27*b,.2,.91);
      rise=out*(.28+cut*1.52)*Math.exp(-d/53) + rough*1.68 + smoothstep(d,11,155)*big*150;
      rise+=smoothstep(d,1.2,9)*1.1*sin(1.26*d+z*.085+3*b);
      plants=.29+.45*noise(z*.036,d*.08)-cut*.26;
    } else if (snow) {
      rise=(side===1?.86:-.54)*out*(.54+a*.86)*Math.exp(-d/115) + rough*.47 + smoothstep(d,40,230)*(big-.35)*160;
      plants=.53+.48*(a-.5)-.42*smoothstep(d,18,110)*b;
    } else if(sand) {
      rise=rough*.19+(a-.5)*Math.min(4,out*.16)+smoothstep(d,25,355)*(big-.24)*68;
      plants=.13+.26*a;
    } else {
      const slope=forest ? (side<0?.67:-.23) : dusk ? .55 : .13;
      rise=out*slope*(.52+a)*Math.exp(-d/86)+rough*.46+smoothstep(d,14,260)*(big-.22)*(lake?66:210);
      plants=.58+.35*a-.18*b;
    }
    return [x,h-.045+rise,z,d,plants];
  }
  // Sample the edge every metre. Coarser rows beyond the road occupy very
  // little screen space. Interpolate the shore from the same triangles.
  const rows=line.rows(1.4);
  for (let s=2; s<1250; s+=Math.min(14,2+s*.08)) { rows.unshift(at(-s)); rows.push(at(len+s)); }
  const cols=[-.22,.15,.56,.9,1.3,1.85,2.5,3.25,4,5,6,7,8,9,10,11.5,13,14.5,16,18,20,22,24,26,28,30,33,36,39,42,46,
    50,54,58,62,67,72,78,85,92,100,110,122,135,150,170,190,215,250,290,335,385,450,520,620,750,900,1080,1350,1700];
  const strips=[];
  for (const side of [-1,1]) {
    const mat=grid(rows,side<0?[...cols].reverse():cols,(r,d)=>ground(r,side,d));
    strips.push(mat.attributes.position);
    add(mat,mats.ground,SEM.terrain);
  }
  // Close the floor at both ends of the drive.
  for (const end of [0,len]) {
    const beyond=rows.filter(r=>end ? r.s>=len : r.s<=0);
    add(grid(beyond,[-hw,0,hw],(r,d)=>[...r.point(d,-.065),1,.54]),mats.ground,SEM.terrain);
  }
  if (water) {
    const coast = rows.map(r=>{
      let p=ground(r,-1,0);
      for(const d of cols.slice(1)) {
        const q=ground(r,-1,d);
        if(q[1]<=0) return [lerp(p[0],q[0],p[1]/(p[1]-q[1])),q[2]];
        p=q;
      }
      return [p[0],p[2]];
    });
    // The label set (keisim/config.py SEM_NAMES) has no water class: the sea is terrain, like the far ranges below
    // (ground that is not road and that the car never reaches). A new class would change every model's label head.
    add(grid(coast,[2300,1200,650,260,90,40,18,6,0,-30],([x,z],d)=>[x-d,0,z,d,0]),mats.sea,SEM.terrain);
  }
  // A second shore with jutting headlands, and three staggered mountain ranges
  // beyond the near valley. Coordinates stay fixed as the camera moves.
  const far = mats.ridge;
  const rock=new THREE.Color(palette.far), ice=new THREE.Color('#e3e9ed');
  const scales=lake?[.3,.39,.43]:sand?[.49,.55,.72]:snow?[1.34,1.5,1.65]:[.73,.93,1.12];
  for(let k=0;k<3;k++){
    const colors=[];
    const angles=Array.from({length:501},(_,i)=>i*2*Math.PI/500);
    const rad=875+290*k;
    const g=grid(angles,Array.from({length:22},(_,i)=>i/21),(angle,v)=>{
      const dx=cos(angle), dz=sin(angle), x=dx*rad,z=dz*rad;
      const edge=ridge(x*.004+k*11,z*.004);
      const near=water ? smoothstep(-dx,.11,.91) : 0;
      const coastalGap = water && !lake ? smoothstep(-dx,.0,.48) * (.62 + .26*cos(angle*6)) : 0;
      const top=(72+edge*367+sin(angle*10+k*5)*39)*scales[k]*(1-near*(lake?.28:.39))*(1-coastalGap);
      const dist=rad+v*280+noise(x*.003,z*.003)*160-near*170;
      const n=ridge(x*.009+v*.9,z*.009+v*2)-.5;
      const y=-36+v*(top+36)+n*(47+43*v);
      const high=snow ? .57 : forest ? .76 : 1.5;
      const shade=rock.clone().multiplyScalar(.65+edge*.49+n*.8)
        .lerp(ice,smoothstep(y/Math.max(top,80)+n*.56,high,high+.1));
      colors.push(shade.r,shade.g,shade.b);
      return [dx*dist,y,dz*dist,0,0];
    });
    g.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
    add(g,far,SEM.terrain);
  }
  // Scatter onto the triangulated surface, not the continuous function.
  // On a steep cut the two can differ by a metre even with 1.4 m sampling.
  function bracket(list,x,key) {
    let lo=0,hi=list.length-1;
    while(hi-lo>1) {const i=(lo+hi)>>1; if(key(list[i])<=x) lo=i; else hi=i;}
    return [lo,(x-key(list[lo]))/(key(list[hi])-key(list[lo]))];
  }
  return (row,side,d)=>{
    const [i,t]=bracket(rows,row.s,r=>r.s), [j,u]=bracket(cols,d,v=>v);
    const pos=strips[side>0?1:0], n=cols.length;
    const a=i*n+(side>0?j:n-2-j), b=a+n, f=side>0?u:1-u;
    const xyz=[0,1,2].map(k=>{
      const get=l=>pos.array[l*3+k];
      return t>f ? (1-t)*get(a)+(t-f)*get(b)+f*get(b+1)
                 : (1-f)*get(a)+(f-t)*get(a+1)+t*get(b+1);
    });
    return [...xyz,d,ground(row,side,d)[4]];
  };
}

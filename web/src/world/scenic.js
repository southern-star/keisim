// Optional landscape for a keisim-town export with a scenic profile.
// The same meshes are used by the tour, the walking viewer and __ego.
import * as THREE from 'three';
import {materials,noiseAtlas,skyColors} from '../scenic/materials.js';
import {landscape,section} from '../scenic/land.js';
import {pavement} from '../scenic/road.js';
import {vegetation} from '../scenic/vegetation.js';

const DAY = {
  rock:'#886e5d', green:'#696c39', asphalt:'#777779', water:'#076379', far:'#566577',
  haze:'#c2d6df', top:'#2866a1', low:'#6fa9da', sun:'#fff1d7', ambient:'#ccdef9', dir:[-.82,.82,-.25], fog:.00083,
};
const PALETTES = {
  coast:{},
  forest:{rock:'#938876', green:'#556436', asphalt:'#626363', far:'#455a6a', dir:[-.74,1.04,-.54],fog:.0011},
  alpine:{rock:'#564f49', green:'#575a54', asphalt:'#555250', far:'#585e67', top:'#235795', haze:'#cfdfef',dir:[.61,.78,-.34],fog:.00065},
  desert:{rock:'#c2794e', green:'#a58454', asphalt:'#6a6563', far:'#91624d', haze:'#f6d2ae', sun:'#ffdcaf',
    ambient:'#dddcf3',top:'#547eab',low:'#adbfc8',dir:[-.84,.41,-.91],fog:.00098},
  lake:{rock:'#9d896e',green:'#788140',asphalt:'#9e8c72',water:'#315e73',far:'#51695f',top:'#395f8c',dir:[.53,.84,.35]},
  sunset:{rock:'#995438',green:'#9c7034',asphalt:'#726261',water:'#6c788f',far:'#725668',haze:'#f7b181',top:'#534575',
    low:'#d77c68',sun:'#ffb06a',ambient:'#ac9bb7',dir:[-.59,.145,-1],fog:.00105},
};

export function build(ctx) {
  const {town:T,sky,sunDir,scene}=ctx, palette={...DAY,...PALETTES[T.data.scenic.theme]};
  const dusk=T.data.scenic.theme==='sunset';
  let seed=T.data.seed;
  const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
  const atlas=noiseAtlas(random);
  sunDir.set(...palette.dir).normalize();
  ctx.shared.uSunDir.value.copy(sunDir);
  sky.uniforms.uSun.value.copy(sunDir);
  sky.hemi.color.set(palette.ambient);
  sky.hemi.groundColor.set(dusk?'#80646a':'#947e72');
  sky.hemi.intensity=dusk?1.15:1.38;
  sky.sun.color.set(palette.sun);
  sky.sun.intensity=dusk?4.5:3.04;
  scene.fog.color.set(palette.haze);
  scene.fog.density=palette.fog;
  skyColors(sky,atlas,palette);
  const mats=materials(atlas,T,sunDir,ctx.shared.uTime,palette);
  const root=new THREE.Group();
  root.name='scenic';
  function add(g,m,semantic,casts=false) {
    const mesh=new THREE.Mesh(g,m);
    mesh.userData.sem=semantic;
    mesh.castShadow=casts;
    mesh.receiveShadow=true;
    root.add(mesh);
    return mesh;
  }
  const put=object=>root.add(object);
  const line=section(T);
  const ground=landscape(T,line,mats,add,palette);
  pavement(T,line,mats,add,put);
  vegetation(T,line,ground,random,palette,put,mats.rock);
  ctx.add(root); // these meshes are already batched and carry their own semantic classes
  return line;
}

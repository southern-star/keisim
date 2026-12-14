// Original shop signs, lit interiors and large-format art for the night district.
// Draw once per design. The world's static batcher packs the canvases into atlases.
import * as THREE from 'three';

const jp = '"Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic", sans-serif';
const ink = '#0c1035';

export function canvas(w, h, light, draw) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  g.textBaseline = 'middle';
  g.textAlign = 'center';
  draw(g, w, h);
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  return new THREE.MeshBasicMaterial({ map, color: new THREE.Color().setScalar(light) });
}

function rect(g, fill, x, y, w, h) {
  g.fillStyle = fill; g.fillRect(x, y, w, h);
}
function circle(g, fill, x, y, r) {
  g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fillStyle = fill; g.fill();
}
function label(g, text, x, y, size, color, limit = 1024, family = jp) {
  g.font = '900 ' + size + 'px ' + family;
  g.fillStyle = color; g.fillText(text, x, y, limit);
}
function path(g, d, fill, stroke = null, width = 1) {
  const p = new Path2D(d);
  if (fill) { g.fillStyle = fill; g.fill(p); }
  if (stroke) { g.strokeStyle = stroke; g.lineWidth = width; g.lineJoin = 'round'; g.stroke(p); }
}
function gradient(g, top, bottom, h) {
  const p = g.createLinearGradient(0, 0, 0, h);
  p.addColorStop(0, top); p.addColorStop(1, bottom); return p;
}

function cat(g) {
  // Yoimachi's record-store mascot, set inside a club flyer.
  rect(g, gradient(g, '#ef1244', '#fc00a1', 576), 0, 0, 1024, 576);
  g.save();
  g.translate(305, 288);
  for (let i = 0; i < 28; i++) {
    g.rotate(Math.PI / 14);
    path(g, 'M0 0 L860 -48 L860 48Z', '#ff623555');
  }
  g.restore();
  const yellow = '#fff236', mint = '#2ef4e7';
  circle(g, yellow, 308, 287, 245);
  circle(g, '#f53166', 308, 287, 223);
  circle(g, ink, 308, 287, 214);
  for (let i = 0; i < 14; i++) {
    g.beginPath(); g.arc(308, 287, 203 - 6*i, 0, 7);
    g.strokeStyle = '#333473'; g.lineWidth = 2; g.stroke();
  }
  path(g, 'M144 535 Q130 442 209 397 L393 400 Q468 420 496 580 H132Z', mint, ink, 16);
  path(g, 'M220 435 L313 561 L391 430 Q275 405 220 435', ink);
  path(g, 'M135 250 L138 75 Q141 49 167 70 L257 146 Q300 138 359 146 L447 74 Q463 64 464 92 L474 269 Q501 439 316 456 Q84 448 135 250Z', '#fff3df', ink, 16);
  for (const side of [-1, 1]) {
    g.save(); g.translate(306, 302); g.scale(side, 1);
    path(g, 'M118 -177 L132 -101 L66 -126Z', '#ff427a');
    path(g, 'M34 -52 Q90 -58 113 -37', null, ink, 12);
    circle(g, ink, 75, 0, 47); circle(g, yellow, 76, 1, 37);
    circle(g, ink, 68, 2, 24); circle(g, '#ffffff', 58, -9, 8);
    path(g, 'M0 47 Q27 71 49 44 M113 46 l87 -8 M108 69 l83 21', null, ink, 9);
    path(g, 'M156 -60 Q213 -75 206 -13 L196 40 Q191 63 151 47Z', mint, ink, 14);
    path(g, 'M155 -74 L145 53', null, ink, 22);
    g.restore();
  }
  path(g, 'M288 332 L324 332 L306 351Z', ink, ink, 8);
  path(g, 'M130 221 Q128 112 306 97 Q476 100 487 221', null, ink, 29);
  path(g, 'M130 210 Q145 98 306 97 Q470 105 487 220', null, mint, 12);
  g.translate(770, 268); g.rotate(-.12);
  rect(g, ink, -176, -196, 351, 58);
  label(g, 'YOIMACHI  FM   87.6', 0, -167, 33, '#ffffff', 310);
  for (const [text, y] of [['NEKO', -51], ['BEAT', 87]]) {
    label(g, text, -7, y+12, 151, ink, 415, 'Arial, sans-serif');
    label(g, text, 0, y, 151, yellow, 415, 'Arial, sans-serif');
  }
  label(g, '今夜、街が踊る。', 20, 197, 47, '#ffffff', 375);
}

function soda(g, w, h) {
  rect(g, gradient(g, '#1141f6', '#00dacf', h), 0, 0, w, h);
  for (let i = 0; i < 66; i++) {
    const x = (i * 247) % w, y = (i * 173) % h, r = 3 + i % 13;
    circle(g, '#94ffff88', x, y, r); circle(g, 'white', x - r*.35, y-r*.3, r*.2);
  }
  circle(g, '#d0fd42', 713, 285, 243);
  g.save(); g.translate(702, 302); g.rotate(.32);
  path(g, 'M-93 -214 Q-118 -197 -118 -150 L-118 159 Q-116 201 -90 210 H90 Q116 201 118 159 V-150 Q118 -190 93 -214Z', '#f5fbff', ink, 6);
  rect(g, '#adbbe9', -102, -221, 204, 15);
  rect(g, '#1044da', -117, -130, 234, 255);
  circle(g, '#9ff627', 0, 0, 92);
  path(g, 'M-11 -102 L-64 9 H-12 L-35 106 L65 -23 H18 L53 -102Z', '#0a36d0');
  label(g, 'YUZU', 0, 162, 44, ink);
  const stripe = g.createLinearGradient(-115,0,115,0);
  for (const [x,white] of [[0,'#081e6355'],[.25,'#ffffff08'],[.62,'#ffffff05'],[.78,'#ffffff68'],[1,'#00005355']])
    stripe.addColorStop(x,white);
  rect(g,stripe,-116,-169,232,345);
  g.restore();
  label(g, '弾けろ、', 245, 138, 80, '#ffffff', 385);
  label(g, '東京。', 247, 257, 144, '#ffffff', 390);
  label(g, 'SODA', 229, 410, 148, '#e2ff5a', 390, 'Arial, sans-serif');
  label(g, '天然ゆず  •  強炭酸', 232, 504, 39, '#ffffff', 390);
}

function travel(g, w, h) {
  rect(g, gradient(g, '#342064', '#ff6b6e', 360), 0, 0, w, h);
  circle(g, '#ffe38f', 673, 251, 216);
  path(g, 'M0 411 Q346 366 529 190 L589 190 Q759 359 1024 390 V576 H0Z', '#152166');
  path(g, 'M406 284 L529 190 L589 190 L688 277 L579 235 L569 257 L529 224Z', '#fff9e8');
  rect(g, '#054d9b', 0, 389, w, 187);
  for (let i = 0; i < 45; i++) rect(g, '#71eff2', (i*293)%w, 400+i*4, 20+i*2, 2);
  label(g, '旅に出よう', 234, 135, 79, '#ffffff', 426);
  label(g, 'Y O I   E X P R E S S', 213, 228, 31, '#ffde87', 355);
}

function display(g, w, h, paint) {
  g.save(); paint(g,w,h); g.restore();
  for (let y = 0; y < h; y += 4) rect(g, '#0d18592b', 0, y, w, 1);
}

// [Japanese shop name, lettermark, face, type]
const brands = [
  ['カラオケ', 'KARA! OK', '#e4004c', '#fff8de'], ['青空書店', 'AOZORA BOOKS', '#103cc7', '#c6faff'],
  ['大衆酒場', '一 番 街', '#ffbd17', '#36142a'], ['ゲーム', 'PLAY / 24', '#7123c1', '#ffef44'],
  ['珈琲館', 'KISSA', '#022425', '#83ffd7'], ['牛かつ', '黒　金', '#151024', '#ff9b41'],
  ['ドラッグ', 'PHARMACY +', '#f9f2bc', '#f71947'], ['居酒屋', '串 と 魚', '#e32023', '#ffffbe'],
  ['レコード', 'NEKO BEAT', '#ff1467', '#fff32f'], ['電気館', 'DENKI', '#effcff', '#0b369e'],
  ['夜光ビル', 'YO-KO', '#1c1552', '#ff54de'], ['らあめん', '麺　処', '#ff4322', '#fff9de'],
  ['写真館', 'LIGHTBOX', '#041348', '#20eaff'], ['鮨市場', 'SUSHI', '#fffcee', '#191434'],
  ['青葉薬局', 'AOBA +', '#008b71', '#ffffff'], ['映画館', 'CINEMA', '#321239', '#ff4e62'],
];
export function shop([text, mark, bg, fg]) {
  const blade = canvas(192, 768, 1.85, (g,w,h) => {
    rect(g,bg,0,0,w,h);
    g.strokeStyle=fg; g.lineWidth=6; g.strokeRect(10,10,w-20,h-20);
    rect(g,fg,22,22,w-44,92); label(g,mark,96,69,42,bg,135);
    [...text].forEach((c,i) => label(g,c,w/2,126+(i+.5)*590/text.length,145,fg,152));
  });
  const fascia = canvas(768, 128, 1.45, (g,w,h) => {
    rect(g,bg,0,0,w,h); rect(g,fg,11,11,12,h-22);
    label(g,text,262,56,94,fg,426); label(g,mark,613,62,39,fg,260);
  });
  return { blade, fascia, bg, fg };
}

function windows(R, i) {
  // A 10-floor curtain wall. Vary the mullions, blinds, desk silhouettes and
  // ceiling strips so lit offices read as rooms seen through glass.
  const lit = ['#ffc688','#ffa681','#fff1c4','#9adefa','#a2afff','#ffcfa8'];
  const dark = ['#21294c','#313461','#142740','#293969','#2c2445'];
  return canvas(512,1024,1.05,(g,w,h) => {
    const n = [6,9,4,7][i%4], dx = w/n, dy = h/10;
    rect(g, R.pick(['#101325','#181d2f','#211934']), 0,0,w,h);
    for (let row=0; row<10; row++) {
      const y = row*dy + 5, tone = R.pick(lit), occupied = R.chance(.57), hh = i%3 ? 75 : 56;
      for (let a=0; a<n; a++) {
        const x = a*dx + 2, on = R.chance(occupied ? .77 : .09);
        const tint = on ? tone : R.pick(dark);
        const fill = g.createLinearGradient(x,y,x,y+hh);
        fill.addColorStop(0,tint); fill.addColorStop(1, on ? '#67516c' : '#141c34');
        rect(g,fill,x,y,dx-5,hh);
        if (on) {
          rect(g,'#fffce6',x+8,y+9,dx-21,3);
          for (let j=0;j<3;j++) rect(g,'#16182bba',x+R()*(dx-14),y+hh-13-R()*15,8+R()*4,20);
          if (R.chance(.25)) for (let b=0;b<10;b++) rect(g,'#30234277',x,y+b*4,dx-5,1.5);
        }
        rect(g, '#696e89', x,y+hh,dx-4,1.5);
      }
      rect(g,'#414562',0,y+hh+5,w,2);
      if (i%3===0) rect(g,'#383856',0,y+hh+14,w,12);
    }
  });
}

function interior(R,i) {
  const warm = i%2===0;
  return canvas(768,256,.95,(g,w,h) => {
    rect(g,gradient(g,warm ? '#efa65c' : '#daeafc',warm ? '#732f41' : '#496398',h),0,0,w,h);
    for (let x=0;x<w;x+=96) {
      rect(g,'#fffbe4',x+12,18,72,6);
      if (warm) {
        rect(g,ink,x+43,0,2,50);
        circle(g,'#ff5423',x+44,58,18); circle(g,'#ffdc77',x+44,58,13);
      }
      for (let y=100;y<230;y+=39) {
        rect(g,'#291e38',x,y+28,96,8);
        for (let b=0;b<9;b++)
          rect(g,R.pick(['#ef3342','#dc9c29','#2e3542','#fffbe1','#617cb0']),x+10*b,y+R()*9,8,22);
      }
    }
    rect(g,'#121730',0,222,w,34);
    for (let x=0;x<w;x+=96) {
      rect(g,'#232333',x,0,7,h);
      if (R.chance(.45) && i===3) {
        rect(g,'#fff79e',x+20,70,54,70); circle(g,'#db1242',x+47,100,19);
        label(g,'SALE',x+47,128,14,ink);
      }
    }
    rect(g,ink,0,35,w,5);
    if (i === 0) {
      // Street seating seen through the café glass.
      rect(g,'#522736',0,80,w,176);
      for (let x=20; x<w; x+=113) {
        rect(g,'#653841',x,82,88,101);
        rect(g,'#e28e52',x,116,86,28);
        rect(g,'#331f36',x+10,168,63,75);
        rect(g,ink,x,149,84,8);
        rect(g,'#ffc38e',x,146,84,3);
        rect(g,'#ffedbc',x+20,135,12,11);
        rect(g,ink,x-20,0,10,h);
      }
    }
    path(g,'M0 0 L270 0 L21 256 H0Z M482 0 L537 0 L322 256 H267Z','#ffffff20');
  });
}

export function lettering(text,bg,fg,light=1.7) {
  return canvas(1024,128,light,(g,w,h)=>{
    rect(g,bg,0,0,w,h); label(g,text,w/2,h*.45,96,fg,w-32);
  });
}

export function makeArt(ctx) {
  const R = ctx.rng('yoimachi-art');
  return {
    glow: canvas(128,128,1,g => {
      const grad = g.createRadialGradient(64,64,0,64,64,64);
      grad.addColorStop(0,'white'); grad.addColorStop(.22,'#ffffff66'); grad.addColorStop(1,'#ffffff00');
      rect(g,grad,0,0,128,128);
    }).map,
    shops: brands.map(shop),
    windows: Array.from({length:10},(_,i) => windows(R,i)),
    interiors: Array.from({length:6},(_,i) => interior(R,i)),
    posters: [cat,soda,travel].map(draw => canvas(1024,576,1.75,(g,w,h)=>display(g,w,h,draw))),
    station: lettering('◈  宵街駅    YOIMACHI  STA.', '#082738', '#86ffbf', 2.3),
    stationExit: lettering('中央改札    Central Gate     ↑', '#202037', '#ffeac4'),
    cafe: lettering('☕    YOI   COFFEE    珈琲館', '#122126', '#8fffe4', 1.75),
    ticker: lettering('●    TOKYO   NIGHT   /   宵街音楽祭   ＋   21:00   ON AIR    ', '#090d1e', '#ffbf48', 2.4),
    tower: lettering('Y O I   V I S I O N', '#101128', '#8ffbff', 3.2),
    roof: lettering('宵 街 セ ン タ ー', '#1d1031', '#ff6e90', 3.1),
    mall: lettering('◌   L U N A    0 9', '#070829', '#fffaf9', 2.4),
    train: canvas(1024,160,1.2,(g,w,h) => {
      rect(g,gradient(g,'#d8dcdf','#595a70',h),0,0,w,h);
      rect(g,'#08ad70',0,111,w,21); rect(g,'#c0ff39',0,134,w,6);
      for (let i=0;i<4;i++) {
        const x=12+i*255;
        rect(g,ink,x,34,147,65); rect(g,'#fbecc4',x+4,38,139,57);
        for (let j=0;j<7;j++) {
          const u=x+11+19*j, y=R.range(65,94);
          circle(g,ink,u,y,8); rect(g,ink,u-8,y+6,16,90-y);
        }
        rect(g,ink,x+73,34,4,65);
        rect(g,'#383651',x+163,20,74,137); rect(g,'#838698',x+165,22,70,132);
        rect(g,'#ffefd3',x+171,37,56,58); rect(g,'#242542',x+198,20,4,134);
      }
    }),
  };
}

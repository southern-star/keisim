// Shiomi Station. Coordinates are metres east and north, shared with export_station.py.
import * as THREE from 'three';
import { SEM } from '../ego.js';

export function build(ctx) {
  const root = ctx.addStatic(new THREE.Group()), kit = ctx.kit(root);
  const material = (color) => ctx.mat.toon(color, { paint: .018 });
  const stone = material('#c9c2af'), roof = material('#384e55'), fascia = material('#faf0d8');
  const green = material('#16796d'), glass = material('#42616c'), steel = material('#86999b');
  const wood = material('#9c7052'), bark = material('#68523f'), grass = material('#7e996a');
  const leaves = ['#657e54', '#4e7459', '#778b59'].map(material);
  function at(x, north, height) {
    const [X, Z] = ctx.town.P([x, north]);
    return [X, height, Z];
  }
  function box(x, north, bottom, w, h, d, mat, sem = SEM.building) {
    const mesh = kit.box(w, h, d, mat, at(x, north, bottom + h / 2));
    mesh.userData.semClass = sem;
    return mesh;
  }
  function panel(x, north, y, w, h, top, bottom, bg, facing = 0) {
    const map = ctx.tex.draw(512, 192, (c) => {
      c.fillStyle = bg; c.fillRect(0, 0, 512, 192);
      c.fillStyle = '#fffbeb'; c.textAlign = 'center';
      c.font = 'bold 76px sans-serif'; c.fillText(top, 256, 96, 485);
      c.font = '32px sans-serif'; c.fillText(bottom, 256, 155, 485);
    }, { key: 'station-sign-' + top });
    const mesh = kit.mesh(new THREE.PlaneGeometry(w, h), ctx.mat.toon('#ffffff', { map, side: 'double', paint: 0 }));
    mesh.position.set(...at(x, north, y)); mesh.rotation.y = facing;
    mesh.userData.semClass = SEM.building;
  }

  // Glazed ticket hall, deep eaves and the continuous platform behind it.
  const hall = ctx.town.data.buildings.find(b => b.yaw === 0), front = hall.y - hall.w / 2;
  box(hall.x, hall.y, 0, hall.l, hall.h, hall.w, stone);
  box(0, front - .1, .25, 65, 5.7, .24, glass);
  for (let x = -32; x <= 32; x += 4) {
    box(x, front - .27, .17, .14, 5.87, .18, steel);
    box(x, front - .3, 2.75, 3.95, .075, .11, steel);
  }
  box(0, 42, 7.9, 71, .55, 18, roof);
  box(0, 34.4, 4.4, 69, .32, 4.9, roof);
  box(0, 31.94, 4.35, 69, .38, .12, green);
  box(0, 33.0, .015, 70, .14, 8.2, stone, SEM.sidewalk);
  box(0, 32.65, .161, 66, .018, .42, material('#d8b454'), SEM.sidewalk);
  for (const x of [-30,-18,-6,6,18,30]) box(x, 32.7, .16, .16, 4.24, .16, steel, SEM.pole);
  box(1, front - .25, 5.15, 15, 2.42, .33, green);
  panel(1, front - .43, 6.35, 14.8, 2.35, '汐 見 駅', 'S H I O M I   S T A T I O N', '#186b61');
  box(0, 55, .1, 94, .8, 5, stone);
  box(0, 55, 5.1, 94, .32, 6, roof);
  for (let x = -44; x <= 44; x += 8) box(x, 55, .9, .17, 4.2, .17, steel, SEM.pole);
  for (const y of [59, 63]) {
    box(0, y, .01, 122, .12, 2.5, steel, SEM.terrain);
    for (const dy of [-.55,.55]) box(0, y + dy, .13, 122, .13, .085, roof, SEM.terrain);
  }
  // A small shopping street facing the eastern end of the forecourt.
  const stores = [
    ['喫茶　灯', 'COFFEE', '#8a5746'], ['汐見書房', 'BOOKS', '#446c74'],
    ['花みずき', 'FLOWERS', '#627555'], ['駅前ホテル', 'SHIOMI HOTEL', '#695e68'],
  ];
  const shops = ctx.town.data.buildings.filter(b => b !== hall).sort((a,b) => a.y-b.y);
  shops.forEach((b, i) => {
    const [jp,en,color] = stores[i], west = b.x - b.w/2;
    box(b.x, b.y, 0, b.w, b.h, b.l, i%2 ? fascia : stone);
    box(b.x, b.y, b.h-.12, b.w+.4, .29, b.l+.45, roof);
    box(west-.12, b.y, .23, .25, 2.8, b.l-1.2, glass);
    for (let y=b.y-b.l/2+1.8; y<b.y+b.l/2-.5; y+=3.2) {
      box(west-.28, y, .17, .14, 2.9, .12, steel);
      for (let floor=4.8; floor<b.h-.65; floor+=2.8)
        box(west-.08, y, floor, .18, 1.2, 1.9, glass);
    }
    box(west-.75, b.y, 3.08, 1.6, .25, b.l-.4, material(color));
    box(west-.2, b.y, 3.33, .45, 1.23, b.l-.4, material(color));
    panel(west-.44, b.y, 3.94, 7.5, 1.22, jp, en, color, -Math.PI/2);
  });
  // Frame the forecourt with clipped street trees; keep their trunks off the walkways.
  for (const [i, tree] of ctx.town.trees.entries()) {
    const { x, y: north, trunk_h, r } = tree;
    const island = north === 0;
    box(x, north, .02, 2, .22, 2, stone, SEM.sidewalk);
    box(x, north, .24, .32, trunk_h, .32, bark, SEM.vegetation);
    const crown = kit.sphere(r, leaves[i%3], at(x,north,island ? 4.08 : 3.6), 10);
    crown.scale.x *= island ? 1.1 : .9;
    crown.scale.y *= island ? .77 : 1.25;
    crown.userData.semClass = SEM.vegetation;
  }

  // Numbered stops and benches on the station side of the loop.
  for (const [x, label, en] of [[-17, '1　バス', 'BUS'], [17, '2　タクシー', 'TAXI']]) {
    box(x, 30.7, .15, .14, 3.15, .14, roof, SEM.pole);
    const sign = box(x, 30.7, 2.55, 1.7, .86, .15, green);
    sign.rotation.y = -.65;
    panel(x - .055, 30.63, 2.98, 1.67, .81, label, en, '#245d61', -.65);
    box(x + 2.2, 32.15, .5, 2.6, .13, .52, wood);
    box(x + 2.2, 32.36, .66, 2.6, .44, .1, wood);
    for (const dx of [1.25, 3.15]) box(x + dx, 32.14, .16, .13, .34, .42, steel);
  }
  // Central island gardens and a two-sided station clock visible from the approach.
  box(0, 0, .01, 55, .3, 14, stone, SEM.sidewalk);
  box(0, 0, .31, 54.5, .09, 13.5, grass, SEM.vegetation);
  box(0, 0, .4, .36, 5.25, .36, roof, SEM.pole);
  const dial = ctx.tex.draw(192, 192, (c) => {
    c.fillStyle = '#284a50'; c.fillRect(0, 0, 192, 192);
    c.fillStyle = '#fcf3d8'; c.beginPath(); c.arc(96,96,83,0,2*Math.PI); c.fill();
    c.translate(96,96); c.fillStyle = '#284a50';
    for (let i=0;i<12;i++) { c.fillRect(-2,-76,4,10); c.rotate(Math.PI/6); }
    c.fillRect(-3,-51,6,53); c.rotate(2.12); c.fillRect(-3,-36,6,38);
  }, { key: 'shiomi-clock' });
  box(0, 0, 5.45, .48, 2.1, 2.1, roof);
  for (const side of [-1, 1]) {
    const face = kit.mesh(new THREE.PlaneGeometry(2,2), ctx.mat.toon('#ffffff', { map: dial, paint: 0 }));
    face.position.set(...at(side * .25, 0, 6.5)); face.rotation.y = side * Math.PI / 2;
  }
}

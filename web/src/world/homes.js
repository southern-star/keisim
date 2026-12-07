// Hills 2. Lots use the same frame as hills.js: +Z looks towards the road.
// Keep a separate random stream per address so changing one garden never moves its neighbours.
import * as THREE from 'three';
import { makeBike } from './bikes.js';

export function build(ctx) {
  const T = ctx.town, root = ctx.addStatic(new THREE.Group()), world = ctx.kit(root);
  const paint = (color) => ctx.mat.toon(color, { paint: .028 });
  const plaster = ['#e7e3d9', '#bac7c5', '#cfbcaa', '#b6bec9', '#e4d2be', '#d3d4cd'].map(paint);
  const boards = ['#85634a', '#694c40', '#756052', '#5d4840'].map(paint);
  const tiles = ['#444c59', '#575961', '#6d5149', '#49565a'].map(paint);
  const leaves = ['#58744b', '#3d6448', '#739355', '#598050', '#456f53'].map(paint);
  const glass = ['#435563', '#536573', '#73878e', '#647481'].map(paint);
  const cream = paint('#e6e3d8'), stone = paint('#a5a5a0'), slab = paint('#c6c5be');
  const metal = paint('#555e64'), silver = paint('#a4adaf'), ink = paint('#373a40');
  const lawn = paint('#82935d'), clay = paint('#b16b4c'), bark = paint('#695345');
  const fabric = ['#e3eced', '#86a6bd', '#e1ad98', '#516988', '#e7daae'].map(paint);
  const petals = ['#e2afac', '#f1e5d0', '#c58697', '#a5a3c9'].map(paint);
  const cache = new Map();
  const parked = [], bicycles = [];
  ctx.services.homes = { parked, bicycles };
  const bikeMat = ctx.mat.toon('#ffffff', { vertexColors: true, paint: .02 });
  function bicycle(k, x, y, z, id) {
    const key = 'bike-' + id % 3;
    if (!cache.has(key)) {
      const color = new THREE.Color(['#6a8ea4', '#dde1dc', '#a65f4e'][id % 3]);
      const { g } = makeBike(ctx, bikeMat, 0, 1.64, [color], id, { parked: true });
      g.traverse((o) => { if (o.isMesh) o.userData.semClass = 11; });
      cache.set(key, g);
    }
    const bike = k.group([x, y, z], .27);
    bike.add(cache.get(key).clone());
    const stand = ctx.kit(bike).box(.025, .35, .03, metal, [-.14, .16, -.17], [0, 0, -.49]);
    stand.userData.semClass = 11;
    bicycles.push(bike);
  }

  function foliage(k, pos, r, color, sy = 1) {
    const m = k.sphere(r, color, pos, 7);
    m.scale.y *= sy;
    m.userData.semClass = 6;
  }

  function tree(k, x, y, z, r, pine) {
    const h = r.range(1.7, 2.75);
    k.cyl(.055, .115, h, bark, [x, y + h / 2, z], null, 7).userData.semClass = 6;
    const green = pine ? leaves[1] : r.pick(leaves);
    for (let i = 0; i < 6; i++) {
      const t = i * 2.4, off = i === 5 ? 0 : r.range(.45, .86);
      const dx = off * Math.cos(t), dz = off * Math.sin(t), level = y + h - .73 + i * .26;
      const stem = k.cyl(.025, .057, Math.hypot(off, .65), bark,
        [x + dx / 2, level - .32, z + dz / 2], null, 6);
      stem.userData.semClass = 6;
      stem.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(dx, .65, dz).normalize());
      foliage(k, [x + dx, level, z + dz], r.range(.62, .98), i % 3 ? green : r.pick(leaves), pine ? .48 : .96);
    }
  }

  function pots(k, x, y, z, r) {
    const bloom = r.pick(petals);
    for (const dx of [-.34, 0, .34]) {
      const h = r.range(.17, .31);
      k.cyl(.155, .11, h, r.pick([clay, stone, cream]), [x + dx, y + h / 2, z], null, 7);
      foliage(k, [x + dx, y + h + .08, z], .16, r.pick(leaves));
      for (const s of [-1, 1]) foliage(k, [x + dx + s * .07, y + h + .2, z + s * .043], .066, bloom);
    }
  }

  function window(k, x, y, z, w, h, frame, r, lattice = false) {
    k.box(w + .12, h + .14, .105, frame, [x, y, z]);
    k.box(w, h, .046, r.pick(glass), [x, y, z + .06]);
    const n = lattice ? 6 : 2;
    for (let i = 1; i < n; i++) k.box(.04, h, .04, frame, [x + (i / n - .5) * w, y, z + .10]);
    if (lattice) k.box(w, .046, .04, frame, [x, y - .16, z + .1]);
    k.box(w + .21, .07, .24, frame, [x, y - h / 2 - .04, z + .06]);
  }

  function laundry(k, x, y, z, r) {
    for (const dx of [-1.13, 1.13]) k.box(.034, 1.12, .035, silver, [x + dx, y - .54, z]);
    k.box(2.65, .036, .038, silver, [x, y, z]);
    for (let i = 0; i < 4; i++) {
      const cx = x + (i - 1.5) * .54, color = r.pick(fabric), h = r.range(.5, .91);
      k.box(.42, h, .032, color, [cx, y - h / 2, z + .028], [0, r.range(-.14, .14), 0]);
      if (i % 2) k.box(.42, .045, .016, cream, [cx, y - h + .09, z + .058]);
      for (const dx of [-.14, .14]) k.box(.035, .09, .062, metal, [cx + dx, y, z + .02]);
    }
  }

  function roof(k, w, d, top, z, wall, tile, old) {
    const pitch = old ? .32 : .22, ridge = w / 2 * Math.tan(pitch);
    k.mesh(ctx.geo.extrude([[-w / 2, 0], [w / 2, 0], [0, ridge]], d), wall, [0, top, z]);
    for (const sign of [-1, 1]) {
      const half = w / 2 + .46;
      k.box(half / Math.cos(pitch), .14, d + .92, tile,
        [sign * half / 2, top + ridge - half * Math.tan(pitch) / 2 + .06, z], [0, 0, -sign * pitch]);
      if (old) {
        for (let j = 1; j <= 8; j++) {
          const step = j * half / 8;
          k.box(.08, .055, d + .93, tile, [sign * step, top + ridge - step * Math.tan(pitch) + .14, z]);
        }
      }
    }
    k.cyl(.12, .12, d + 1, tile, [0, top + ridge + .15, z], [Math.PI / 2, 0, 0], 8);
  }

  // A handful of unoccupied cars share geometry. They belong to the lots,
  // not the traffic simulator, and are labelled as vehicles in ego mode.
  // Returns the car's footprint in the lot ({ back, half }: its rear end's z and half its width), null without a car:
  // the car models come from the actors module (src/main.js builds it first; not with ?only=homes).
  function park(k, b, x, y, r) {
    const colors = [[167, 55, 48], [223, 225, 218], [83, 112, 135], [172, 179, 182],
      [215, 194, 156], [56, 65, 76], [136, 164, 150], [227, 226, 224]];
    const id = b.i === 1 ? 0 : r.int(1, colors.length - 1);
    const [L, W, H] = [[3.39, 1.47, 1.61], [3.38, 1.47, 1.77], [4.06, 1.7, 1.53], [4.41, 1.79, 1.5]][id % 4];
    if (!ctx.services.actors) return null;
    if (!cache.has(id)) {
      const model = ctx.services.actors.detailModel(2, 0, L, W, H, colors[id], id,
        { driver: false, glass: 'solid', shine: false, type: id === 0 ? 'keihatch' : null });
      model.g.traverse((o) => { if (o.isMesh) o.userData.semClass = 11; });
      cache.set(id, model.g);
    }
    const z = -.74 - L / 2;
    const car = k.group([x, y, z], r.chance(.77) ? 0 : Math.PI);
    car.add(cache.get(id).clone());
    parked.push(car);
    for (const sign of [-1, 1]) k.box(.5, .105, .14, stone, [x + sign * W * .33, y + .053, z - L * .39]);
    return { back: z - L / 2, half: W / 2 };
  }

  for (const b of T.buildings) {
    if (!b.home) continue;
    const { x, z, rotY } = b.lot, base = T.elevation(z);
    const k = ctx.kit(world.group([x, base, z], rotY)), r = ctx.rng('hills-home-' + b.i);
    const parking = b.home === 'drive' || b.home === 'carport';
    const old = b.home === 'timber' || b.home === 'cottage', single = b.home === 'cottage';
    const width = b.l + .6, w = b.l - r.range(.28, .78), d = b.w, front = -b.setback;
    const edge = (u) => T.elevation(z - Math.sin(rotY) * u) - base;
    const choice = r.pick([-1, 1]);
    const side = parking && Math.abs(edge(1)) > .015 ? -Math.sign(edge(1)) : choice;
    const door = side * w * .275, bay = -side * w * .265;
    const yard = parking ? .06 + Math.max(edge(-width / 2), edge(width / 2)) : r.range(.49, .8);
    const floor = Math.max(.53, yard + (parking ? .33 : .19)), top = floor + b.h;
    const mid = floor + b.h * .5, cz = front - d / 2;
    const wall = r.pick(plaster), beams = r.pick(boards), frame = old ? beams : r.pick([cream, metal, silver]);
    const tile = r.pick(tiles);
    let car = null;                                   // the parked car's footprint (park)

    // A level garden or parking pad with a short ramp following the gutter.
    // Split the first metre into narrow strips so uphill corners meet the road.
    const lip = parking ? .98 : 1.12;
    const ramp = new THREE.PlaneGeometry(width, lip + .12, 10, 1).rotateX(-Math.PI / 2);
    const p = ramp.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const near = p.getZ(i) > 0;
      p.setZ(i, near ? .12 : -lip);
      p.setY(i, near ? edge(p.getX(i)) - .009 : parking ? yard : edge(p.getX(i)));
    }
    ramp.computeVertexNormals();
    const apron = k.mesh(ramp, slab);
    apron.castShadow = false; apron.userData.semClass = 4;
    const pad = k.box(width, yard + .7, b.setback - lip, parking ? slab : stone,
      [0, (yard - .7) / 2, (front - lip) / 2]);
    // label image (src/ego.js SEM): a parking pad, its lines and the paving are terrain, like the lots of src/world/houses.js
    if (parking) pad.userData.semClass = 4;
    k.box(w + .1, floor + .85, d, stone, [0, (floor - .85) / 2, cz]);

    if (parking) {
      for (const s of [-1, 1]) {
        const h = Math.max(yard + .08, edge(s * width / 2) + .08);
        k.box(.13, h + .55, b.setback - .12, stone, [s * (width / 2 - .065), (h - .55) / 2, (front - .12) / 2]);
      }
      for (const s of [-1, 1]) k.box(.036, .012, 4.56, stone, [bay + s * 1.4, yard, -3]).userData.semClass = 4;
      if (b.home === 'carport') {
        const roofY = yard + 2.54;
        for (const dx of [-1.41, 1.41]) {
          for (const dz of [-.88, -4.79]) k.box(.088, 2.51, .088, metal, [bay + dx, yard + 1.255, dz]);
          k.box(.1, .16, 4.83, metal, [bay + dx, roofY - .07, -2.81]);
        }
        k.box(3.13, .064, 4.85, paint('#84969c'), [bay, roofY, -2.81]);
        for (let j = 0; j <= 6; j++) k.box(3.16, .083, .064, metal, [bay, roofY, -.40 - j * .805]);
      }
      if (b.i === 1 || b.i === 11 || r.chance(.67)) {
        car = park(k, b, bay, yard + .012, r);
        if (b.i === 1 || b.i % 4 === 0) bicycle(k, 0, yard, -3.2, b.i);
      } else {
        bicycle(k, bay, yard, -2.63, b.i);
        pots(k, bay, yard, front + .48, r);
      }
      for (const dx of [-.6, .6]) k.box(.38, .016, 3.34, stone, [door + dx, yard, -2.48]).userData.semClass = 4;
      k.box(1.63, .17, .79, stone, [door, yard + .085, front + .49]);
      k.box(1.63, floor - yard, .53, slab, [door, (floor + yard) / 2, front + .24]);
      pots(k, door - side * 1.23, yard, -1.06, r);
    } else {
      // the fence runs from the far end of the frontage and ends short of the stairs (it would reach into them on a
      // plot under 6 m wide)
      const end = Math.min(width * .115, Math.abs(door) - .82), span = end + width * .475, gx = side * (end - width * .475) / 2;
      k.box(width - .06, .044, b.setback - lip, lawn, [0, yard, (front - lip) / 2]).userData.semClass = 6;
      const fenceY = yard + (old ? .34 : .13);
      k.box(span, fenceY + .62, .19, stone, [gx, (fenceY - .62) / 2, -.32]);
      k.box(span + .06, .085, .25, slab, [gx, fenceY, -.32]);
      k.box(span, yard + .62, .77, stone, [gx, (yard - .62) / 2, -.745]);
      k.box(span - .12, .045, .74, lawn, [gx, yard, -.76]).userData.semClass = 6;
      if (old) {
        for (let j = 0; j < 19; j++) k.box(.088, .66, .085, beams,
          [gx + (j - 9) * (span - .19) / 18, fenceY + .34, -.33]);
        k.box(span, .074, .14, beams, [gx, fenceY + .68, -.33]);
      } else {
        for (let j = 0; j < 6; j++) foliage(k, [gx + (j - 2.5) * span / 6, yard + .4, -.83],
          .52, r.pick(leaves), r.range(.95, 1.55));
      }
      tree(k, -side * width * .255, yard, -1.97, r, old);
      pots(k, side * Math.min(side * gx + 1.46, Math.abs(door) - 1.12), yard, -1.44, r);      // clear of the path
      const street = edge(door), count = Math.max(2, Math.ceil((yard - street) / .18));
      for (let j = 0; j < count; j++) {
        const level = street + (yard - street) * (j + 1) / count;
        k.box(1.48, level + .5, 1.04 / count + .01, slab, [door, (level - .5) / 2, -.08 - (j + .5) * 1.04 / count]);
      }
      const step = (b.setback - lip) / 4;
      for (let j = 0; j < 4; j++) k.box(1.14, .068, step - .055, slab, [door, yard + .034, -lip - (j + .5) * step]).userData.semClass = 4;
      k.box(1.54, .19, .58, old ? beams : stone, [door, yard + .095, front + .3]);
    }
    const boxX = door + side * 1.05, mailbox = r.pick([metal, beams, paint('#9d4f40')]);
    k.box(.12, 1.34, .11, metal, [boxX, yard + .65, -1.22]);
    k.box(.42, .32, .22, mailbox, [boxX, yard + 1.18, -1.22]);
    k.box(.32, .044, .026, ink, [boxX, yard + 1.25, -1.10]);
    k.box(.19, .059, .025, cream, [boxX, yard + 1.12, -1.10]);

    // Timber frames, deep tiled eaves and sliding screens on the older houses.
    // Newer houses have recessed upper floors or balconies with exposed rails.
    const upper = parking && b.i % 2 ? r.pick([metal, beams, wall]) : wall;
    k.box(w, single ? b.h : b.h / 2, d, old ? cream : wall,
      [0, single ? floor + b.h / 2 : floor + b.h / 4, cz]);
    if (!single) k.box(w, b.h / 2, d, upper, [0, mid + b.h / 4, cz]);
    if (old || b.home === 'garden') roof(k, w, d, top, cz, upper, tile, old);
    else k.box(w + .44, .19, d + .5, tile, [0, top, cz]);
    if (old) {
      const eaveY = single ? top - .48 : mid - .08;
      k.box(w + .64, .13, 1.09, tile, [0, eaveY, front + .47], [.21, 0, 0]);
      k.box(w + .68, .14, .13, beams, [0, eaveY - .14, front + .98]);
      for (const s of [-1, 0, 1]) k.box(.13, b.h, .14, beams, [s * (w / 2 - .055), floor + b.h / 2, front + .04]);
      for (let j = 0; j < 7; j++) k.box(w, .13, .061, beams, [0, floor + j * .137, front + .034]);
      k.box(w * .52, .15, .82, beams, [bay, floor, front + .37]);
    } else {
      k.box(1.95, .095, .94, metal, [door, floor + 2.49, front + .44]);
      for (let j = 0; j < 6; j++) k.box(.072, 2.48, .11, beams,
        [door + side * (.68 + .117 * j), floor + 1.24, front + .077]);
    }
    k.box(old ? 1.74 : 1.08, 2.22, .125, old ? beams : ink, [door, floor + 1.11, front + .03]);
    k.box(old ? 1.59 : .96, 2.13, .046, old ? glass[1] : beams, [door, floor + 1.08, front + .11]);
    if (old) {
      for (let j = -5; j <= 5; j++) k.box(j ? .035 : .068, 2.13, .055, beams, [door + .145 * j, floor + 1.08, front + .15]);
    } else k.box(.054, .94, .062, silver, [door - side * .32, floor + 1.09, front + .16]);
    window(k, bay, floor + 1.29, front, w * .36, old ? 1.83 : 1.42, frame, r, old);
    if (!single) {
      for (const s of [-1, 1]) window(k, s * w * .244, mid + 1.29, front, w * .31, 1.57, frame, r, old);
      if (old) k.box(w + .12, .135, d + .2, beams, [0, mid + .19, cz]);
      if (!old || r.chance(.48)) {
        const size = w * r.range(.5, .78), center = side * (w - size) * .36;
        k.box(size, .13, 1.04, frame, [center, mid + .02, front + .48]);
        k.box(size, .08, .095, metal, [center, mid + 1.07, front + .95]);
        if (old || b.i % 3 === 0) {
          for (let i = 0; i <= 18; i++) k.box(.04, 1, .04, frame, [center + size * (i / 18 - .5), mid + .55, front + .95]);
        } else {
          for (let j = 0; j < 5; j++) k.box(size, .155, .095, b.i % 2 ? beams : wall, [center, mid + .18 + .19 * j, front + .95]);
        }
        for (const s of [-1, 1]) k.box(.092, 1, .97, frame, [center + s * (size / 2 - .046), mid + .55, front + .49]);
        if (b.i === 1 || r.chance(.45)) laundry(k, center, mid + 1.96, front + .62, r);
      }
    }
    for (const s of [-1, 1]) {
      const end = ctx.kit(k.group([s * w / 2, 0, cz], s * Math.PI / 2));
      window(end, 0, floor + 1.56, 0, 1.28, .78, frame, r);
      if (!single) window(end, 0, mid + 1.38, 0, 1.42, 1.06, frame, r);
      k.cyl(.043, .043, b.h, old ? metal : silver, [s * (w / 2 - .12), floor + b.h / 2, front + .125], null, 6);
    }
    if (r.chance(.55)) {
      const unit = -side * (w / 2 - .54);
      // the outdoor unit stands on the parking side: not where the parked car reaches it (the longest ones end 0.2 m
      // from the wall)
      if (!car || car.back > front + .57 || Math.abs(bay) + car.half < Math.abs(unit) - .47) {
        k.box(.83, .61, .36, cream, [unit, yard + .36, front + .31]);
        k.cyl(.223, .223, .04, metal, [unit, yard + .36, front + .51], [Math.PI / 2, 0, 0], 12);
      }
    }
  }
}

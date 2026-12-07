// Terraced Japanese residential streets. The lot frame has its origin at the
// road edge, +Z towards the street and the house front at -setback.
import * as THREE from 'three';

const walls = ['#dfdcd4', '#cbc9c1', '#e6e3db', '#b4bdc1', '#d9d5ce', '#bbaea4'];
const roofs = ['#4b515b', '#53595e', '#454952', '#58564f'];
const doors = ['#855c47', '#4b5258', '#795343', '#554940'];

export function build(ctx) {
  const T = ctx.town, random = ctx.rng('hills-4701');
  const root = ctx.addStatic(new THREE.Group());
  const kit = ctx.kit(root);
  const mat = (color) => ctx.mat.toon(color, { paint: .023 });
  const concrete = mat('#adaeac'), cap = mat('#c9c8c2'), frame = mat('#d5d7d5');
  const steel = mat('#596169'), trim = mat('#3a444b'), dark = mat('#303940');
  const rail = mat('#879191'), meshPost = mat('#456359'), wood = mat('#836453');
  const windows = ['#485968', '#536578', '#647786', '#748795'].map(mat);
  const foliage = ['#537354', '#6a8254', '#486649'].map(mat);
  const net = ctx.tex.draw(64, 64, (c) => {
    c.strokeStyle = '#ffffff'; c.lineWidth = 3;
    c.beginPath(); c.moveTo(0, 0); c.lineTo(64, 64); c.moveTo(0, 64); c.lineTo(64, 0); c.stroke();
  }, { key: 'hills-fence', repeat: [37, 9] });
  const netMat = ctx.mat.toon('#426353', { map: net, alphaTest: .28, side: 'double', paint: 0 });
  const ground = new THREE.PlaneGeometry(660, 660, 1, 660).rotateX(-Math.PI / 2);
  const p = ground.attributes.position;
  for (let i = 0; i < p.count; i++) p.setY(i, T.elevation(p.getZ(i)) - .025);
  ground.computeVertexNormals();
  const earth = kit.mesh(ground, mat('#82916a'));
  earth.castShadow = false; earth.userData.semClass = 4;
  ctx.sky.uniforms.uMid.value.set('#92aabe');
  ctx.sky.uniforms.uHorizon.value.set('#bfced6');
  ctx.sky.uniforms.uZenith.value.set('#738fa6');
  ctx.sky.sun.color.set('#fff9f1');
  ctx.sky.hemi.color.set('#bdcbdf');
  ctx.sky.hemi.groundColor.set('#c1bfc1');
  ctx.sky.hemi.intensity = 1.74;
  ctx.sky.sun.intensity = 2.32;
  ctx.scene.fog.density = .0042;

  function windowUnit(k, x, y, z, w, h, glass, shade) {
    k.box(w + .12, h + .13, .115, trim, [x, y, z]);
    k.box(w, h, .035, glass, [x, y, z + .064]);
    for (const side of [-1, 1]) {
      k.box(.047, h, .045, frame, [x + side * (w / 2 - .023), y, z + .086]);
      k.box(w + .1, .05, .11, frame, [x, y + side * h / 2, z + .065]);
    }
    k.box(.046, h, .045, frame, [x, y, z + .089]);
    if (shade) k.box(w + .28, .084, .49, steel, [x, y + h / 2 + .155, z + .19]);
  }

  function fence(k, x, y, z, width, kind) {
    k.box(width, .14, .21, cap, [x, y, z]);
    for (const s of [-1, 0, 1]) k.box(.047, .86, .047, meshPost, [x + s * (width / 2 - .025), y + .43, z]);
    if (kind === 0) {
      const panel = k.plane(width, .79, netMat, [x, y + .45, z]);
      ctx.noOutline(panel);
      k.box(width, .035, .04, meshPost, [x, y + .85, z]);
    } else {
      for (let i = 0; i < 4; i++) k.box(width, .135, .043, kind === 1 ? wood : steel, [x, y + .19 + i * .18, z + .045]);
    }
  }

  function house(b) {
    const { x, z, rotY } = b.lot;
    const base = T.elevation(z);
    const lot = kit.group([x, base, z], rotY), k = ctx.kit(lot);
    const w = b.l, d = b.w, h = b.h, front = -b.setback;
    const wall = mat(random.pick(walls)), roof = mat(random.pick(roofs));
    const ledge = random.range(.44, .79);
    const entry = random.pick([-1, 1]) * w * .29;
    const floor = ledge + .11, mid = floor + h * .49, top = floor + h;
    // The paved entrance follows the street even when the house sits level.
    const paving = new THREE.PlaneGeometry(w + .78, b.setback + .16, 10, 1)
      .rotateX(-Math.PI / 2).translate(0, 0, (front + .16) / 2);
    const pos = paving.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const wz = z - Math.sin(rotY) * pos.getX(i) + Math.cos(rotY) * pos.getZ(i);
      pos.setY(i, T.elevation(wz) - base - .003);
    }
    paving.computeVertexNormals();
    const yard = k.mesh(paving, concrete);
    yard.castShadow = false; yard.userData.semClass = 4;
    const apron = Math.abs(entry) + 1.1;
    const sign = Math.sign(entry), gate = -sign * (w + .66 - apron) * .5;
    k.box(apron, ledge + 1, .24, concrete, [gate, (ledge - 1) / 2, -.19]);
    if (b.i % 4 !== 3) fence(k, gate, ledge + .07, -.17, apron, b.i % 3);
    for (let i = 0; i < 2; i++) {
      k.box(apron, .013, .01, steel, [gate, ledge - .19 - i * .20, -.064]);
    }
    const gradeX = T.elevation(z - Math.sin(rotY) * entry) - base;
    const steps = Math.max(2, Math.ceil((floor - gradeX) / .18));
    const run = Math.min(b.setback - .36, steps * .29);
    // Recess the stairwell into the raised lot by building it in front of the plinth.
    const reach = run + .1;
    k.box(w + .66, ledge + 1.1, d + b.setback - reach, concrete,
      [0, (ledge - 1.1) / 2, (front - d - reach) / 2]);
    k.box(apron, ledge + 1, reach - .21, concrete, [gate, (ledge - 1) / 2, -(reach + .21) / 2]);
    const rise = (floor - gradeX) / steps;
    for (let i = 0; i < steps; i++) {
      const y = gradeX + (i + 1) * rise;
      k.box(1.72, y + .55, run / steps + .01, cap, [entry, (y - .55) / 2, -.10 - (i + .5) * run / steps]);
    }
    k.box(1.74, .12, b.setback - reach + .08, cap, [entry, floor - .06, (front - reach) / 2]);
    const barX = entry - sign * .78;
    for (const t of [.12, .92]) k.cyl(.021, .021, .81, rail, [barX, gradeX + .44 + (floor - gradeX) * t, -.1 - run * t], null, 6);
    k.box(.048, .045, Math.hypot(run, floor - gradeX), rail,
      [barX, (floor + gradeX) / 2 + .85, -.10 - run / 2], [Math.atan2(floor - gradeX, run), 0, 0]);
    k.box(w, h + .12, d, wall, [0, floor + h / 2 - .06, front - d / 2]);
    k.box(w + .1, .115, d + .1, frame, [0, mid, front - d / 2]);
    k.box(w + .46, .17, d + .52, roof, [0, top, front - d / 2]);
    if (b.gable || b.i % 4 === 2) {
      const pitch = .22, ridge = (w / 2 + .28) * Math.tan(pitch);
      const gable = ctx.geo.extrude([[-w / 2, 0], [w / 2, 0], [0, ridge]], d);
      k.mesh(gable, wall, [0, top, front - d / 2]);
      for (const s of [-1, 1]) k.box((w / 2 + .36) / Math.cos(pitch), .14, d + .72, roof,
        [s * (w / 4 + .14), top + ridge / 2 + .12, front - d / 2], [0, 0, -s * pitch]);
    }
    if (b.i % 5 === 1 || b.gable) {
      const mast = k.group([w * .26, top, front - d * .58], .38 + b.i % 3);
      const aerial = ctx.kit(mast);
      aerial.cyl(.018, .025, 2.12, steel, [0, 1.06, 0], null, 5);
      aerial.box(1.47, .027, .027, steel, [0, 2.05, 0]);
      for (let i = 0; i < 7; i++) aerial.box(.018, .018, .86 - .067 * i, steel, [i * .215 - .66, 2.08, 0]);
    }
    const panel = mat(random.pick(doors));
    k.box(1.08, 2.28, .11, dark, [entry, floor + 1.14, front]);
    k.box(.946, 2.19, .064, panel, [entry, floor + 1.10, front + .075]);
    k.box(.065, 1.18, .055, frame, [entry + .33, floor + 1.04, front + .133]);
    k.box(1.74, .115, .94, steel, [entry, floor + 2.46, front + .44]);
    k.box(.17, .24, .10, frame, [entry - sign * .72, floor + 1.43, front + .07]);
    const tall = b.i % 3 === 0;
    windowUnit(k, -entry * .68, floor + (tall ? 1.18 : 1.37), front,
      w * (tall ? .42 : .37), tall ? 2.06 : 1.56, random.pick(windows), !tall);
    for (const s of [-1, 1]) {
      windowUnit(k, s * w * .243, mid + 1.39, front, w * .276, 1.54, random.pick(windows), false);
      const side = ctx.kit(k.group([s * w / 2, 0, front - d * .48], s * Math.PI / 2));
      for (const y of [floor + 1.58, mid + 1.42]) windowUnit(side, 0, y, 0, 1.75, .98, random.pick(windows), false);
      k.cyl(.044, .044, h, frame, [s * (w / 2 - .095), floor + h / 2, front + .08], null, 6);
    }
    if (b.gable || b.i % 3 !== 1) {
      const length = w * (b.i % 2 ? .86 : .56), bx = b.i % 2 ? 0 : -entry * .55;
      k.box(length, .16, 1.01, cap, [bx, mid, front + .48]);
      k.box(length, .91, .12, b.gable ? wood : b.i % 3 ? wall : steel, [bx, mid + .52, front + .93]);
      k.box(length + .04, .06, .16, trim, [bx, mid + 1.01, front + .93]);
      for (const s of [-1, 1]) k.box(.12, .94, .94, wall, [bx + s * (length / 2 - .06), mid + .52, front + .47]);
    }
    const post = entry - sign * 1.12;
    k.box(.43, ledge + .6, .24, concrete, [post, (ledge - .6) / 2, -.44]);
    k.box(.49, 1.14, .27, steel, [post, ledge + .56, -.44]);
    k.box(.36, .064, .034, dark, [post, ledge + .93, -.29]);
    k.box(.21, .08, .025, frame, [post, ledge + .76, -.29]);
    for (let i = 0; i < 3; i++) {
      const shrub = k.sphere(random.range(.29, .49), random.pick(foliage),
        [gate + (i - 1) * .76, ledge + .35, -.73], 6);
      shrub.scale.y *= random.range(1, 1.65);
      shrub.userData.semClass = 6;
    }
    if (b.i % 3 === 1) {
      const unit = -sign * (w / 2 - .59);
      k.box(.82, .59, .37, frame, [unit, ledge + .36, front + .27]);
      k.cyl(.223, .223, .03, steel, [unit - .10, ledge + .36, front + .46], [Math.PI / 2, 0, 0], 12);
    }
  }
  for (const b of T.buildings) if (!b.home) house(b);
  for (const r of T.roads) streetFurniture(ctx, kit, r, concrete, trim, steel);

  // Close the sight lines beyond the outer junctions. These distant houses
  // only need a roofline and windows, and stand well outside the road network.
  for (let side = 0; side < 4; side++) {
    const yaw = side * Math.PI / 2, sn = Math.sin(yaw), cs = Math.cos(yaw);
    for (let i = -10; i <= 10; i++) {
      const x = i * 11.4, depth = random.range(116, 126);
      const X = cs * x - sn * depth, Z = -sn * x - cs * depth;
      const k = ctx.kit(kit.group([X, T.elevation(Z), Z], yaw));
      const h = random.range(5.6, 8.4), w = random.range(7.2, 9.1);
      k.box(w, h + 1, 8, mat(random.pick(walls)), [0, h / 2 - .5, 0]);
      k.box(w + .6, .3, 8.6, mat(random.pick(roofs)), [0, h, 0]);
      for (const dx of [-w / 4, w / 4]) {
        for (const y of [1.6, h - 1.65]) k.box(2.3, 1.5, .1, random.pick(windows), [dx, y, 4.05]);
      }
      const tree = k.sphere(random.range(1.7, 2.8), random.pick(foliage), [5.4, 2.6, 3.2], 7);
      tree.scale.y *= random.range(1.65, 2.6);
      tree.userData.semClass = 6;
    }
  }
}

function streetFurniture(ctx, kit, road, concrete, dark, steel) {
  const T = ctx.town;
  const point = (distance, offset, height) => {
    const { x, z, nx, nz } = road.at(distance);
    const Z = z + nz * offset;
    return [x + nx * offset, T.elevation(Z) + height, Z];
  };
  const rot = Math.atan2(road.pts[1][0] - road.pts[0][0], road.pts[1][1] - road.pts[0][1]);
  for (const sign of [-1, 1]) {
    const offset = sign * (road.hw - .14);
    for (let s = .6; s < road.len; s += 1.2) {
      const joint = kit.box(.24, .008, .012, steel, point(s, offset, .012), [0, rot, 0]);
      joint.castShadow = false; joint.userData.semClass = 1;      // label image (src/ego.js SEM): road
      const slot = kit.box(.063, .012, .125, dark, point(s - .12, offset, .016), [0, rot, 0]);
      slot.castShadow = false; slot.userData.semClass = 1;
    }
  }
  // Poles stand clear of the road surface, in line with the front walls, and where one would stand in front of a
  // plot (its wall, or its stairs) it moves to the nearer boundary between that plot and the next.
  const side = road.id % 2 ? -1 : 1, edge = side * (road.hw + .28);
  const count = Math.max(1, Math.round(road.len / 24));
  const plots = T.buildings.filter((b) => b.road === road.id && b.side === side);
  const stand = [];
  for (let i = 0; i <= count; i++) {
    let s = 1 + (road.len - 2) * i / count;
    const b = plots.find((b) => Math.abs(s - b.s) < (b.l + .8) / 2);       // plots are l + 0.8 m apart (export_hills.py)
    if (b) s = Math.min(road.len - 1, Math.max(1, b.s + Math.sign(s - b.s || 1) * (b.l + .8) / 2));
    stand.push(s);
  }
  for (let i = 0; i <= count; i++) {
    const s = stand[i];
    const pole = [kit.cyl(.107, .156, 9.1, concrete, point(s, edge, 4.55), null, 10)];
    for (const y of [6.05, 8.65]) pole.push(kit.box(1.74, .085, .1, steel, point(s, edge, y), [0, rot, 0]));
    pole.push(kit.cyl(.225, .225, .72, steel, point(s, edge + .28, 7.05), null, 10));
    for (const m of pole) m.userData.semClass = 7;                          // label image (src/ego.js SEM): pole
    if (i === count) continue;
    const span = stand[i + 1] - s;
    for (const [across, h] of [[-.70, 8.8], [0, 8.8], [.70, 8.8], [-.49, 6.2], [-.3, 6.13]]) {
      const pts = [];
      for (let j = 0; j <= 12; j++) {
        const t = j / 12;
        pts.push(point(s + span * t, edge + across, h - (h < 7 ? 2.5 : 1.6) * t * (1 - t)));
      }
      ctx.wires.add(pts, { width: h < 7 ? .033 : .021, color: '#33363f' });
    }
    ctx.wires.add([point(s, edge, 6.03), point(s + 2, 0, 5.46), point(s + 5, -edge - side * 1.3, 5.85)],
      { width: .023, color: '#363943' });
  }
}

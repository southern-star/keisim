// Street clothes and a phase-driven walking rig. Dimensions below are metres on a 1.70 m figure.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { collector } from './bikes.js';

const HAIR = ['#29252a', '#403332', '#66544a', '#383033', '#877f79', '#504035'];
const INK = '#383c43', CREAM = '#ece6d8';
const oval = (x, y, z, w, h, d) => new THREE.SphereGeometry(1, 12, 9).scale(w, h, d).translate(x, y, z);
const padded = (x, y, z, w, h, d, r) => new RoundedBoxGeometry(w, h, d, 1, r).translate(x, y, z);

// Elliptical horizontal sections [height, half width, half depth, centre z]. A lathe keeps
// adjacent sections smooth, including the narrower jaw and the transition from waist to shoulder.
function contour(rows, seg = 16) {
  const pos = [], idx = [];
  for (const [y, rx, rz, z = 0] of rows) {
    for (let i = 0; i < seg; i++) {
      const a = i * 2 * Math.PI / seg;
      pos.push(rx * Math.sin(a), y, z + rz * Math.cos(a));
    }
  }
  for (let j = 1; j < rows.length; j++) for (let i = 0; i < seg; i++) {
    const a = (j - 1) * seg + i, b = (j - 1) * seg + (i + 1) % seg;
    idx.push(a, b, b + seg, a, b + seg, a + seg);
  }
  for (let i = 1, top = pos.length / 3 - seg; i < seg - 1; i++) idx.push(0, i + 1, i, top, top + i, top + i + 1);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx); g.computeVertexNormals();
  return g;
}

function addHead(p, skin, id) {
  const hair = HAIR[Math.floor(id / 3) % HAIR.length], style = (id + Math.floor(id / 5)) % 5;
  p.add('head', skin, contour([[0, .039, .048, .02], [.034, .067, .076, .014],
    [.085, .086, .096], [.149, .089, .1], [.193, .079, .086], [.217, .043, .049]]),
    oval(0, .095, .095, .017, .025, .018));
  for (const side of [-1, 1]) {
    p.add('head', skin, oval(side * .085, .10, -.004, .014, .024, .016));
    p.add('head', hair, oval(side * .033, .115, .091, .012, .0034, .005),
      oval(side * .034, .133, .092, .017, .003, .004));
  }
  p.add('head', '#92675d', oval(0, .056, .092, .019, .0028, .003));
  // A continuous hairline cut high over the forehead and low behind the ears.
  const cap = new THREE.SphereGeometry(1, 18, 10, 0, Math.PI * 2, 0, Math.PI / 2);
  const v = cap.attributes.position;
  for (let i = 0; i < v.count; i++) {
    const x = v.getX(i), y = v.getY(i), z = v.getZ(i);
    const azimuth = Math.atan2(x, z), latitude = Math.acos(Math.min(1, y));
    const endAngle = 1.78 - .59 * Math.cos(azimuth) - .12 * Math.sin(azimuth);
    const angle = latitude * endAngle / (Math.PI / 2), radius = Math.sin(angle);
    v.setXYZ(i, .106 * radius * Math.sin(azimuth), .124 + .117 * Math.cos(angle),
      .121 * radius * Math.cos(azimuth) - .002);
  }
  cap.computeVertexNormals();
  p.add('head', hair, cap);
  if (style === 0 || style === 1) {
    const fringe = oval(0, 0, 0, .064, .021, .030).rotateZ(.27).translate(-.028, .16, .069);
    p.add('head', hair, fringe);
  }
  if (style === 1 || style === 3) p.add('head', hair, oval(0, .086, -.056, .09, .094, .068));
  if (style === 1) for (const side of [-1, 1]) {
    p.add('head', hair, oval(side * .077, .092, -.016, .029, .085, .070));
  }
  if (style === 2) p.add('head', hair, oval(0, .131, -.116, .051, .057, .048));
  if (style === 4) p.add('head', INK, oval(0, .185, -.004, .099, .049, .115),
    oval(0, .169, .084, .084, .009, .089));
}

export function makeWalker(mat, height, shirt, pants, skin, id) {
  const p = collector(mat);
  const outfit = ['tee', 'coat', 'backpack', 'hoodie', 'jacket'][id % 5];
  const coat = outfit === 'coat', tee = outfit === 'tee' || outfit === 'backpack';
  const width = [.96, 1.06, .90, 1.10, 1.0, .94, 1.04][id % 7];
  const hem = coat ? .77 : .855;
  const shell = contour([[hem, coat ? .205 : .172, coat ? .155 : .12],
    [hem + .05, coat ? .198 : .16, coat ? .154 : .113], [1.06, .147, .102], [1.25, .174, .114, .008],
    [1.36, .193, .098], [1.402, .16, .073], [1.423, .065, .055]]);
  p.add('torso', shirt, shell);
  p.add('torso', skin, oval(0, 1.443, .003, .051, .065, .048));
  p.add('torso', pants, oval(0, .876, 0, .151, .105, .101));
  if (outfit === 'hoodie') {
    p.add('torso', shirt, oval(0, 1.362, -.067, .113, .082, .084));
    for (const s of [-1, 1]) p.add('torso', CREAM, padded(s * .037, 1.339, .096, .005, .077, .006, .002));
  }
  if (coat || outfit === 'jacket') {
    p.add('torso', CREAM, contour([[1.256, .012, .012, .115], [1.382, .064, .055, .051], [1.413, .05, .047, .028]]));
    for (let i = 0; i < 3; i++) p.add('torso', INK, oval(.012, 1.19 - .087 * i, .11, .009, .009, .008));
    if (coat) {
      const scarf = '#a77052';
      p.add('torso', scarf, oval(0, 1.427, 0, .087, .048, .074),
        padded(-.039, 1.32, .096, .066, .19, .027, .01));
    } else {
      for (const side of [-1, 1]) p.add('torso', shirt, padded(side * .088, 1.276, .109, .072, .051, .014, .006));
    }
  }
  if (outfit === 'backpack') {
    p.add('torso', '#46545a', padded(0, 1.18, -.135, .252, .32, .135, .045));
    p.add('torso', '#99775a', padded(0, 1.115, -.201, .20, .13, .042, .018));
    for (const s of [-1, 1]) p.add('torso', '#46545a', padded(s * .116, 1.284, .085, .032, .196, .021, .009));
  }
  addHead(p, skin, id);
  const g = new THREE.Group(), torso = p.build('torso');
  g.scale.setScalar(height / 1.70);
  torso.scale.x = width;
  g.add(torso);
  const head = p.build('head'); head.position.set(0, 1.471, .008); g.add(head);
  const sides = [];
  for (const s of [-1, 1]) {
    const thigh = 'thigh' + s, calf = 'calf' + s, sleeve = 'sleeve' + s, fore = 'fore' + s;
    p.add(thigh, pants, contour([[-.41, .062, .063], [-.34, .073, .073], [-.13, .085, .09], [0, .077, .08]]));
    p.add(calf, pants, contour([[-.394, .047, .056], [-.23, .057, .069, -.014], [-.12, .067, .075, -.013], [0, .06, .061]]));
    p.add(calf, tee ? '#dad6ca' : '#413c39', padded(0, -.404, .037, .11, .085, .224, .031));
    p.add(calf, tee ? '#9b9890' : '#292b30', padded(0, -.44, .039, .114, .024, .228, .01));
    p.add(sleeve, shirt, oval(0, -.078, 0, .060, .112, .064));
    p.add(sleeve, tee ? skin : shirt, contour([[-.272, .036, .039], [-.15, .049, .050], [-.12, .047, .051]]));
    p.add(fore, tee ? skin : shirt, contour([[-.211, .029, .032], [-.07, .042, .045], [0, .037, .04]]));
    p.add(fore, skin, oval(0, -.239, .004, .033, .058, .027));
    const leg = p.build(thigh), shin = p.build(calf), arm = p.build(sleeve), lower = p.build(fore);
    leg.position.set(s * .086 * width, .862, 0); shin.position.y = -.41; leg.add(shin);
    arm.position.set(s * .186 * width, 1.359, 0); lower.position.y = -.258; arm.add(lower);
    arm.rotation.z = s * .055;
    g.add(leg, arm); sides.push({ s, leg, shin, arm, lower });
  }
  // Positive knee flexion tucks the shoe behind the hip; counter-swing the arms from the shoulder.
  function pose({ phase }) {
    let lowest = Infinity;
    for (const { s, leg, shin, arm, lower } of sides) {
      const swing = s * Math.sin(phase), recovery = Math.max(0, -s * Math.cos(phase));
      leg.rotation.x = .39 * swing - .11 * recovery;
      shin.rotation.x = .66 * recovery;
      arm.rotation.x = -.28 * swing;
      lower.rotation.x = -.16 + .09 * swing;
      const ankle = leg.rotation.x + shin.rotation.x;
      const sole = .862 - .41 * Math.cos(leg.rotation.x) - .452 * Math.cos(ankle)
        - .039 * Math.sin(ankle) - .114 * Math.abs(Math.sin(ankle));
      lowest = Math.min(lowest, sole);
    }
    torso.rotation.y = .045 * Math.sin(phase);
    head.rotation.y = -.025 * Math.sin(phase);
    g.position.y = -lowest * g.scale.y;
  }
  return { g, fine: [], pose };
}

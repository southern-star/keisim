// The green of a dense quarter: street trees, the odd tree behind a wall, hedges, pots on the doorstep, weeds in the seams.
import * as THREE from 'three';
import { SPRAYS } from '../../engine/bake.js';
import { rng } from '../../physics/noise.js';
import { Geo, leafMaterial, sapling, tuft } from '../plants.js';
import { Scatter } from '../scatter.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
/** A crown of radius about 1 around the origin: several leafy heads grown into each other, thinner inside. aInfo as in plants.js. */
export function crownBall(seed, cards, size, heads = 9) {
  const G = new Geo(1), r = rng(seed * 131 + 7), H = [[V(0, 0.05, 0), 0.62]]; for (let i = 1; i < heads; i++) { const a = i * 2.4 + r(), y = -0.35 + 1.0 * ((i - 0.5) / (heads - 1)) + 0.2 * (r() - 0.5), q = Math.sqrt(Math.max(0.05, 1 - y * y)) * (0.48 + 0.2 * r()); H.push([V(Math.cos(a) * q, y, Math.sin(a) * q), 0.34 + 0.18 * r()]); }
  const area = H.reduce((s, h) => s + h[1] ** 2, 0);
  for (const [o, R0] of H) { const m = Math.round(cards * R0 * R0 / area * 1.25); for (let k = 0; k < m; k++) {
    const y = 1 - 1.9 * (k + 0.5) / m, a = k * 2.39996 + r() * 0.8, q = Math.sqrt(Math.max(0, 1 - y * y)), out = V(Math.cos(a) * q, y, Math.sin(a) * q), c = o.clone().addScaledVector(out, R0 * (0.72 + 0.3 * r())); if (H.some(([p, R]) => p !== o && c.distanceTo(p) < R * 0.66)) continue;
    const d = out.clone().add(V((r() - 0.5) * 1.3, 0.1 + (r() - 0.6) * 0.8, (r() - 0.5) * 1.3)).normalize(), s = (Math.abs(d.y) > 0.9 ? V(1, 0, 0).cross(d) : V(d.z, 0, -d.x)).normalize().applyAxisAngle(d, (r() - 0.5) * 2.2), up = s.clone().cross(d).normalize(); if (up.dot(out) < 0) up.negate(); const L = size * (0.75 + 0.55 * r()), w = L * 0.55, ph = r(), ids = [], n = out.clone().multiplyScalar(0.7).addScaledVector(c, 0.35).addScaledVector(up, 0.45).normalize(), sh = Math.min(1, 0.30 + 0.45 * (c.y * 0.5 + 0.5) + 0.4 * Math.max(0, c.length() - 0.45));
    for (let j = 0; j <= 2; j++) for (const e of [-1, 1]) { const u = j / 2, p = c.clone().addScaledVector(d, L * (u - 0.45)).addScaledVector(s, e * w).addScaledVector(up, 0.10 * L * Math.sin(u * 3.14)); ids.push(G.v([p.x, p.y, p.z], [n.x, n.y, n.z], [0.5 + e * 0.5, u], [ph, sh * (0.7 + 0.3 * u), 0.012 * u + 0.006, 0])); }
    for (let j = 0; j < 2; j++) { const i = 2 * j; G.tri(ids[i], ids[i + 1], ids[i + 2]); G.tri(ids[i + 1], ids[i + 3], ids[i + 2]); }
  } }
  return G.build();
}
/** A clipped hedge, 0.5 long (x), 1 high, 0.42 deep: twigs lying in its faces. */
export function hedge(seed, cards) {
  const G = new Geo(1), r = rng(seed * 17 + 3); for (let k = 0; k < cards; k++) { const f = r(), [n, p] = f < 0.4 ? [V(0, 0.1, 1), V(r() - 0.5, r(), 0.4)] : f < 0.8 ? [V(0, 0.1, -1), V(r() - 0.5, r(), -0.4)] : [V(0, 1, 0), V(r() - 0.5, 0.96, 0.8 * (r() - 0.5))]; p.x *= 0.62; p.z *= 0.5; const d = V(r() - 0.5, 0.75 + 0.3 * r(), r() - 0.5).addScaledVector(n, 0.35).normalize(), s = d.clone().cross(n).normalize(), L = 0.30 + 0.12 * r(), ids = [], ph = r(); for (let j = 0; j <= 1; j++) for (const e of [-1, 1]) { const q = p.clone().addScaledVector(d, L * (j - 0.5)).addScaledVector(s, e * L * 0.5).addScaledVector(n, 0.03 * j); ids.push(G.v([q.x, Math.min(1.02, Math.max(0, q.y)), q.z], [n.x, n.y + 0.2, n.z], [0.5 + e * 0.5, j], [ph, 0.35 + 0.6 * Math.min(1, p.y + 0.15), 0.004 * j, 0])); } G.tri(ids[0], ids[1], ids[2]); G.tri(ids[1], ids[3], ids[2]); }
  return G.build();
}

/** o: far (m the round trees are drawn to), trees (how many of the farthest), weeds [m, how many], hedges [near, far]. */
export function buildGreen(world, baker, { far = 420, trees = 300, weeds = [32, 2600], hedges = [260, 700], matt = null } = {}) {
  const r0 = rng(23), leaves = baker.spray(SPRAYS.leaves(r0), 1024, 1024, [0.07, 0.13, 0.03]), grass = baker.spray(SPRAYS.grass(r0), 512, 512, [0.08, 0.10, 0.03]);
  const t = { tint: [0.62, 0.72, 0.60], tint2: [0.95, 0.88, 0.55], trans: '.8' }, s = { tint: [0.60, 0.74, 0.70], tint2: [1.05, 0.95, 0.60] }, h = { tint: [0.52, 0.62, 0.52], tint2: [0.70, 0.72, 0.45] }; if (matt) for (const q of [t, s, h]) Object.assign(q, matt);
  const S = {
    tree: new Scatter(world, [{ to: 34, max: 60, geometry: crownBall(1, 760, 0.36), material: leafMaterial('crown', leaves, t), shadowGeometry: crownBall(1, 300, 0.50) }, { to: 120, max: 160, geometry: crownBall(1, 260, 0.56), material: leafMaterial('crown1', leaves, t) }, { to: far, max: trees, geometry: crownBall(1, 80, 0.92), material: leafMaterial('crown2', leaves, t), cast: false }]),
    bush: new Scatter(world, [{ to: 30, max: 260, geometry: sapling(3, 34), material: leafMaterial('bush', leaves, s) }, { to: 95, max: 700, geometry: sapling(3, 13), material: leafMaterial('bush1', leaves, s), cast: false }], { maxCascade: 1 }),
    shrub: new Scatter(world, [{ to: 30, max: 140, geometry: crownBall(4, 150, 0.52, 6), material: leafMaterial('shrub', leaves, s) }, { to: 110, max: 500, geometry: crownBall(4, 46, 0.86, 6), material: leafMaterial('shrub1', leaves, s), cast: false }], { maxCascade: 2 }),
    hedge: new Scatter(world, [{ to: 34, max: hedges[0], geometry: hedge(1, 72), material: leafMaterial('hedge', leaves, h) }, { to: 130, max: hedges[1], geometry: hedge(1, 24), material: leafMaterial('hedge1', leaves, h), cast: false }], { maxCascade: 2 }),
    weed: new Scatter(world, [{ to: weeds[0], max: weeds[1], geometry: tuft(1), material: leafMaterial('weed', grass, { tint: [1.6, 1.75, 1.3], tint2: [2.5, 2.1, 1.3], trans: '1.2' }), cast: false }]),
  };
  return { ...S, sprays: { leaves, grass }, all: Object.values(S), freeze() { this.all.forEach((q) => q.freeze()); } };
}

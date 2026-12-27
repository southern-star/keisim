// The tunnel under the harbour that the drive begins in: two tubes of concrete with flat ceilings, as the 湾岸線 has them there. How long
// they are, their panels and lamps are made up; the map only says where they come up.
import * as THREE from 'three';
import { F, makeMaterial } from '../../engine/core.js';
import { mergeGeos } from '../forest.js';
import { LAMPS } from '../iroha/looks.js';
import { LAND } from './deck.js';
import { liningLook } from './looks.js';
import { ROOM, chunks, shape, tube } from './slabs.js';

const LIGHT = [0.60, 0.585, 0.53];      // the lamps' light on the walls (radiance of white): far more than real lamps give, a tenth of the shade outside

/** road: ours; W: the way towards us, which runs into the other tube and ends in it. */
export function tunnel({ road, W, U, add, grey }) {
  const lining = liningLook(U), end = road.B.mouth, S = road.strips.main, Q = W.strips.main, m = road.at(end), out = W.out = W.project(m.x, m.y, null, [0, 0])[0], lamps = [], cases = [];
  for (const [r, s, a, b] of [[road, S, 0, end], [W, Q, out, W.len]]) {
    for (const [p, q] of chunks(a, b, 80)) { const G = shape(); tube(G, r, s, p, q); add(G.build(), lining, { minCascade: 0 }); }
    for (let i = Math.ceil(a / LAMPS); (i + 0.5) * LAMPS < b; i++) { const x = (i + 0.5) * LAMPS, th = r.at(x).th; for (const k of [1, -1]) { const e = k > 0 ? s.l(x) - 0.12 : -s.r(x) + 0.12; lamps.push([r.point(s, x, e, ROOM - 0.52), th, [1.5, 0.05, 0.16], k * 0.7]); cases.push([r.point(s, x, e + k * 0.05, ROOM - 0.44), th, [1.6, 0.14, 0.26], k * 0.7]); } }
  }
  const boxes = (list, mat) => { const t = new THREE.Object3D(), cube = new THREE.BoxGeometry(1, 1, 1); add(mergeGeos(list.map(([p, yaw, sc, roll]) => { t.position.set(...p); t.rotation.set(0, yaw, 0); t.rotateX(roll); t.scale.set(...sc); t.updateMatrix(); return cube.clone().applyMatrix4(t.matrix); })), mat, { shadow: false }); };
  boxes(lamps, makeMaterial({ name: 'tunnel-lamp', shadow: false, frag: 's.albedo = vec3(.2); s.emissive = uTunnel.rgb * 30.;' })); boxes(cases, makeMaterial({ name: 'lamp-case', shadow: false, frag: 's.albedo = vec3(.16, .16, .155); s.rough = .5;' }));
  // the front: a wall across the trench with the two openings; at the far ends it is dark
  const G = shape(), D = shape(), quad = (M, a, b, c, d, n) => { const w = Math.hypot(b[0] - a[0], b[2] - a[2]), k = [[a, 0, a[1]], [b, w, b[1]], [c, w, c[1]], [d, 0, d[1]]].map(([p, u, v]) => M.v(p, n, [u, v])); M.i.push(k[0], k[1], k[2], k[0], k[2], k[3]); }, th = m.th, face = [Math.cos(th), 0, -Math.sin(th)];
  const at = (e, y) => { const p = road.point(S, end, e); return [p[0], y ?? p[1], p[2]]; }, wt = (e, y) => { const p = W.point(Q, out, e); return [p[0], y ?? p[1], p[2]]; }, up = LAND + 1.0, l = S.l(end - 6) + 0.38, r = -S.r(end - 6) - 0.38, wl = Q.l(out + 6) + 0.38, wr = -Q.r(out + 6) - 0.38, lid = at(0)[1] + ROOM, lid2 = wt(0)[1] + ROOM;
  quad(G, at(l + 2.6, at(l)[1] - 0.5), at(l, at(l)[1] - 0.5), at(l, up), at(l + 2.6, up), face); quad(G, at(l, lid), at(r, lid), at(r, up), at(l, up), face); quad(G, at(r, at(r)[1] - 0.5), wt(wr, at(r)[1] - 0.5), wt(wr, up), at(r, up), face); quad(G, wt(wr, lid2), wt(wl, lid2), wt(wl, up), wt(wr, up), face); quad(G, wt(wl, lid2 - ROOM - 0.5), wt(wl + 2.6, lid2 - ROOM - 0.5), wt(wl + 2.6, up), wt(wl, up), face);
  add(G.build(), grey); const far = (R, T, s, k) => { const a = T.l(s) + 1, b = -T.r(s) - 1, f = R.at(s).th, n = [Math.cos(f) * k, 0, -Math.sin(f) * k]; quad(D, R.point(T, s, a, -0.5), R.point(T, s, b, -0.5), R.point(T, s, b, ROOM + 1), R.point(T, s, a, ROOM + 1), n); }; far(road, S, 0.5, 1); far(W, Q, W.len - 0.5, -1); add(D.build(), makeMaterial({ name: 'dark', side: THREE.DoubleSide, shadow: false, frag: 's.albedo = vec3(.01); s.rough = 1.; s.envK = 0.;' }), { shadow: false });
}

/** What the tunnel does to the light (see roofed() in engine/glsl.js): a grid with the road's height and how deep inside a place is; the open sky everywhere else. */
export function dim(road) {
  const cs = 3, end = road.B.mouth, a = road.at(0), b = road.at(end), X = [a.x, b.x, a.x, b.x].map((x, i) => x + (i < 2 ? -60 : 60)), Y = [a.y, b.y, a.y, b.y].map((y, i) => y + (i < 2 ? -60 : 60)), x0 = Math.min(...X), z0 = -Math.max(...Y), W = Math.ceil((Math.max(...X) - x0) / cs), H = Math.ceil((Math.max(...Y) - Math.min(...Y)) / cs), D = new Float32Array(W * H * 4), c = Math.cos(b.th), q = Math.sin(b.th);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const x = x0 + (i + 0.5) * cs - b.x, y = -(z0 + (j + 0.5) * cs) - b.y, s = end + x * c + y * q, d = -x * q + y * c, o = (j * W + i) * 4, u = d > -36 && d < 12 ? Math.min(1, Math.max(0, (end - s + 1) / 14)) : 0, z = road.level(Math.min(road.len, Math.max(0, s))); D[o] = 1; D[o + 1] = z / 100; D[o + 2] = (z + 14) / 100; D[o + 3] = i && j && i < W - 1 && j < H - 1 ? 1 - u * u * (3 - 2 * u) : 1; }
  const t = new THREE.DataTexture(D, W, H, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; F.tCanopy.value = t; F.uCanopyRect.value.set(x0, z0, 1 / (W * cs), 1 / (H * cs)); F.uTunnel.value.set(...LIGHT, 2);
}

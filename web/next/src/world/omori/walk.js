// Where people walk in 大森駅前, for crowd.js (ginza/crowd.js, which moves them). How many and where is read off the video:
// few along the hedge, many from the station to the bus terminal, nearly all of them on the station's side of the street;
// at the zebras before the station and before the terminal they cross in twos and threes. The side of the terminal and
// 桜新道, which the video does not show, are filled as such streets are. Nobody in particular is meant.
import { paths } from './paths.js';

const NONE = { flow: 0 };
/** Along the way of the video (its line, one point in 2 m): the place s metres on, d to its left, and the heading. */
export function along(own, s, d = 0) { const i = Math.max(0, Math.min(own.length - 2, Math.floor(s / 2))), a = own[i], b = own[i + 1], u = s / 2 - i, th = Math.atan2(b[1] - a[1], b[0] - a[0]); return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th]; }

/** The station's side of the street, piece by piece [to s, people per metre, from, to: metres from the middle]; the hedge, the
 *  steps to the bridge, the railing and the wall of the car park leave more or less room. The other side is kept clear of
 *  walkers: there the asphalt goes up to the houses. */
const STREET = [[343, 0.03, 3.1, 7.0], [371, 0.09, 3.1, 4.4], [394, 0.13, 3.75, 4.2], [421, 0.15, 4.0, 6.5], [433, 0.15, 3.2, 6.2], [461, 0.17, 2.4, 3.25], [600, 0.15, 2.7, 4.1]];
/** The others: people per metre on the left and on the right (as the road is drawn), 0: nobody walks there. */
const SIDES = { bay: [0.18, 0], low: [0.05, 0], sakura: [0.045, 0.045], link: [0.03, 0.03], side: [0.02, 0.02], cross: [0.07, 0.07], east: [0.04, 0.04], north: [0.04, 0.04] };

/** The streets as crowd.js reads them: straight pieces (a bend is a junction of two), what each side offers, the way to the
 *  islands of the terminal (visits), and those who only stand and wait (idle: [x, y, heading, how many together]). */
export function walkways(data, lanes, S, posts, solid) {
  const own = data.omori.own, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  const roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  const near = (p) => { let b = [1e9, 0]; for (let i = 0; i + 1 < own.length; i++) { const a = own[i], c = own[i + 1], dx = c[0] - a[0], dy = c[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1))), d = Math.hypot(a[0] + dx * t - p[0], a[1] + dy * t - p[1]); if (d < b[0]) b = [d, 2 * (i + t)]; } return b[1]; };
  data.roads.forEach((R, i) => {
    const k = name[i], hw = R.half_width, wo = R.walk_outer; let pts = bends(R.center, k === 'bay' ? 1.2 : 0.45);
    if (k === 'street') { const s0 = near(pts[0]), s1 = near(pts.at(-1)), P = pts.map((p) => [near(p), p]); for (const [s] of STREET) if (s > s0 + 4 && s < s1 - 4) P.push([s, along(own, s).slice(0, 2)]); P.sort((a, b) => a[0] - b[0]); pts = P.filter((q, j) => j === 0 || j === P.length - 1 || STREET.some((r) => r[0] === q[0]) || !STREET.some((r) => Math.abs(r[0] - q[0]) < 6)).map((q) => q[1]); }
    let from = R.a; for (let j = 0; j + 1 < pts.length; j++) {
      const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true });
      let sides; if (k === 'street') { const m = (near(a) + near(b)) / 2, [, flow, lo, hi] = STREET.find((q) => m < q[0]); sides = { 1: { ...NONE, kerb: 3.4, wall: 4.6, lo: 3.75, hi: 4.2 }, [-1]: { flow, lo, hi, kerb: m < 366 ? 2.0 : 2.4, wall: hi + 0.5 } }; if (m < 372) sides[1] = NONE; }
      else { const [l, r] = SIDES[k], w = wo - hw, on = w > 1 ? { kerb: hw, wall: wo, lo: hw + Math.min(1.15, w * 0.32), hi: wo - 0.45 } : { kerb: hw, wall: hw, lo: hw - 0.5, hi: hw - 0.35, road: true }; sides = { 1: { flow: l, ...on }, [-1]: { flow: r, ...on } }; if (k === 'bay') { sides[1] = { flow: l, kerb: 3.2, wall: 12.7, lo: 4.4, hi: 8 }; sides[-1] = { ...NONE, kerb: 2.7, wall: 6, lo: 3.3, hi: 5.4 }; } if (k === 'low') sides[-1] = { ...NONE, kerb: 5, wall: 9, lo: 6, hi: 8 }; }
      const id = roads.length; roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, sides, fence: k === 'street' || k === 'sakura' || k === 'bay' }); (streets[k] ||= []).push(id);
      for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to;
    }
  });
  const piece = (k, node) => streets[k].find((i) => roads[i].a === node || roads[i].b === node), at = (s, d) => along(own, s, d).slice(0, 2), N = data.streets, J = (i, end) => data.roads[i][end];
  const n1 = J(N.street[0], 'b'), n2 = J(N.street[1], 'b'), n4 = J(N.street[2], 'b'), n5 = J(N.street[3], 'b');
  // before the station the way lies between the bollards and the pillar of the bridge
  const turns = [{ node: n4, left: streets.street.find((i) => roads[i].b === n4), pts: [at(371, -2.95), at(371, -3.4)] }, { node: n4, left: piece('cross', n4), pts: [[123.7, 121.0], [124.7, 120.8]] }];
  // over the zebra there: past the bicycles at its far end, into the side road [x, y, how far apart they go]
  const over = [{ node: n4, road: streets.street.find((i) => roads[i].b === n4), ends: [[...at(366.6, -2.6), 0.9], [120.6, 122.9, 0.25]] }];
  // no way over: beside the hedge, and from the terminal's islands (those are visited)
  const closed = [[n1, streets.street.find((i) => roads[i].a === n1)], [n2, streets.street.find((i) => roads[i].a === n2)], [n5, piece('bay', n5)], [n5, piece('low', n5)]];
  // ------------------------------------------------------------------ the terminal: over the zebra to the first island, a while under its roof, and back
  const isles = data.omori.isles, on = (k, s, d) => { const [x0, y0, x1, y1] = isles[k], L = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / L, uy = (y1 - y0) / L; return [x0 + ux * s - uy * d, y0 + uy * s + ux * d, Math.atan2(uy, ux)]; };
  const bay = streets.bay.map((i) => roads[i]).reduce((a, b) => (a.length > b.length ? a : b)), [p, q] = bay.center, u = [(q[0] - p[0]) / bay.length, (q[1] - p[1]) / bay.length], Z = data.crosswalks.map((c) => [0, 1].map((k) => c.reduce((s, v) => s + v[k], 0) / 4)).filter((c) => { const x = c[0] - p[0], y = c[1] - p[1], a = x * u[0] + y * u[1]; return a > -2 && a < 8 && Math.abs(-x * u[1] + y * u[0]) < 4; }), m = Z.reduce((s, c) => [s[0] + c[0] / Z.length, s[1] + c[1] / Z.length], [0, 0]), beside = (d) => [m[0] - u[1] * d, m[1] + u[0] * d];
  const visits = Z.length ? [{ road: bay.id, side: 1, u, a: beside(3.7), b: beside(-3.2), chance: 0.8, stay: [15, 70], spots: Array.from({ length: 16 }, (_, i) => on(0, 1.8 + i * 1.35, i % 2 ? -0.95 : -0.35)), first: 7 }] : [];
  const idle = []; const stand = (P, turn, n = 1) => idle.push([P[0], P[1], P[2] + turn, n]), q2 = (s, d, turn, n) => stand(along(own, s, d), turn, n);
  // in line for the buses, on the islands behind
  [[1, 12, 5], [2, 9, 4], [3, 27, 6], [4, 14, 4], [4, 40, 3]].forEach(([k, s, n]) => { for (let i = 0; i < n; i++) stand(on(k, s - i * 0.85, -0.9 + 0.12 * ((i * 7) % 3)), 0.15 * ((i * 5) % 3 - 1)); });
  // before the station and the café, at the shops over the way, in the open place behind the hedge
  q2(348.5, -4.1, 1.7); q2(356, -3.9, 1.3, 2); q2(352.4, -3.5, 2.8); q2(376.5, -5.9, 2.2, 2); q2(400.5, -6.6, 1.4); q2(412, -6.4, 1.9, 3); q2(391.5, 3.35, 1.5); q2(404, 3.3, 1.7, 2); q2(424.5, 3.4, 1.6); q2(214, -14.5, 0.4, 2); q2(236, -17, 2.6); q2(247, -12.5, 1.2, 2);
  // hedges, railings and what else stands about
  const discs = posts.map((q) => q.slice()), quads = []; for (const t of data.omori.things) if (t.p && ['hedge', 'guard', 'net', 'steelfence', 'louver', 'planter'].includes(t.k)) for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = [t.p[i], t.p[i + 1]], L = Math.hypot(b[0] - a[0], b[1] - a[1]); for (let s = 0; s <= L; s += 0.4) discs.push([a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L, t.k === 'hedge' || t.k === 'planter' ? 0.38 : 0.1]); }
  for (let i = 0; i < solid.length; i += 10) { const q = [2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]); if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push(q); }
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => { const k = Object.keys(streets).find((k) => streets[k].some((i) => roads[i].a === j.id || roads[i].b === j.id)); return [j.id, { low: 0.5, street: 0.07, sakura: 0.16 }[k] ?? 0.12]; }));      // where those who left come in again
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, turns, over, closed, exits, visits, idle };
}

/** A line without the points that lie within tol metres of it (Douglas and Peucker). */
export function bends(pts, tol) {
  if (pts.length < 3) return pts; const a = pts[0], b = pts.at(-1), L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; let k = 0, far = tol; for (let i = 1; i + 1 < pts.length; i++) { const d = Math.abs((pts[i][0] - a[0]) * (b[1] - a[1]) - (pts[i][1] - a[1]) * (b[0] - a[0])) / L; if (d > far) { far = d; k = i; } }
  return k ? [...bends(pts.slice(0, k + 1), tol).slice(0, -1), ...bends(pts.slice(k), tol)] : [a, b];
}

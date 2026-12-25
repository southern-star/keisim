// Where people walk in 赤坂, for crowd.js (ginza/crowd.js, which moves them): on the sidewalks where there are some, along the
// walls where there is only the stone of the street, as in みすじ通り. How many is read off the video (most in 一ツ木通り and
// みすじ通り); エスプラナード赤坂通り and the ends of the streets, which it does not show, are filled as such streets are.
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';

/** People per metre on the left and on the right of the way a street is driven. */
const FLOW = { misuji: [0.075, 0.075], hitotsugi: [0.10, 0.11], north: [0.05, 0.05], middle: [0.045, 0.045], esplanade: [0.04, 0.04], akasaka: [0.07, 0.06], biz: [0.09, 0.05] };
/** Those who stand together before a door: street, metres along it and to its left, how many. */
const IDLE = [['misuji', 20, 3.0, 2], ['misuji', 57, 2.9, 1], ['misuji', 122, -3.0, 2], ['misuji', 175, -3.0, 2], ['misuji', 242, 2.9, 3], ['hitotsugi', 32, 4.3, 2], ['hitotsugi', 58, -4.6, 2], ['hitotsugi', 75, -7.4, 3], ['hitotsugi', 88, -8.2, 2], ['hitotsugi', 143, 4.4, 1], ['hitotsugi', 185, 5.2, 2], ['hitotsugi', 219, -4.4, 2], ['biz', 40, 7.6, 2], ['biz', 75, -9.5, 3], ['akasaka', 24, 6.4, 1], ['akasaka', 95, 6.4, 2], ['north', 30, 2.8, 2]];

export function walkways(data, lanes, S, posts, solid) {
  const O = data.akasaka, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  const roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), [l, r] = FLOW[name[i]], fence = name[i] === 'akasaka'; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, sides: { 1: { flow: l }, [-1]: { flow: r } }, fence }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const at = (k, s, d) => { const w = O.ways[k], i = Math.max(0, Math.min(w.length - 2, Math.floor(s / 2))), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th - Math.sign(d) * Math.PI / 2]; }, idle = IDLE.map(([k, s, d, n]) => stand(k, s, d, n) || stand(k, s, d, 1)).filter(Boolean);
  // (off the carriageway by an arm's length, however wide the side of the street is there; fewer of them, or none, where it is too narrow)
  function stand(k, s, d, n) { const r = n > 1 ? 0.42 + 0.06 * n : 0; for (let o = 0; o < 3; o += 0.1) { const p = at(k, s, d + Math.sign(d) * o); if (S.roadSd(p[0], p[1]) < -r - 0.3 && S.pubSd(p[0], p[1]) > r) return [...p, n]; } return null; }
  const discs = posts.map((q) => q.slice()), quads = []; for (const t of O.things) if (t.p) for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = [t.p[i], t.p[i + 1]], L = Math.hypot(b[0] - a[0], b[1] - a[1]); for (let s = 0; s <= L; s += 0.4) discs.push([a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L, t.k === 'rail' ? 0.08 : 0.35]); }
  for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => [j.id, 0.12]));
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, wide: 8.5, turns: [], over: [], closed: [], exits, visits: [], idle };
}

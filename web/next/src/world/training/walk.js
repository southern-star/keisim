// Where people walk in the training town, for crowd.js (ginza/crowd.js, which moves them): on the sidewalks where there are some, along
// the walls in the back streets. How many is made up, as such streets are; some stand together before the bars.
import { rng } from '../../physics/noise.js';
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';
import { Way } from './plan.js';

/** People per metre on each side. */
const FLOW = { avenue: 0.045, cross: 0.045, dining: 0.075, bars: 0.05, school: 0.028, west: 0.022, homes: 0.010, back: 0.010, lane: 0.008, ring: 0.006 };

export function walkways(data, lanes, S, posts, solid, seed) {
  const name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  const roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), flow = FLOW[name[i]], fence = name[i] === 'avenue'; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, sides: { 1: { flow }, [-1]: { flow } }, fence }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const r = rng(seed * 97 + 3), idle = []; for (const i of [...data.streets.dining, ...data.streets.bars]) { const R = data.roads[i], W = new Way(R.center); for (let s = 14; s < W.len - 14; s += 15 + 16 * r()) { const e = r() < 0.5 ? 1 : -1, n = 1 + Math.floor(3 * r()), q = n > 1 ? 0.42 + 0.06 * n : 0; for (let d = R.half_width + 0.3 + q; d < R.walk_outer; d += 0.1) { const [x, y, th] = W.at(s, e * d); if (S.roadSd(x, y) < -q - 0.3 && S.pubSd(x, y) > q && posts.every((p) => Math.hypot(p[0] - x, p[1] - y) > q + p[2] + 0.3)) { idle.push([x, y, th - e * Math.PI / 2, n]); break; } } } }
  const quads = []; for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  return { paths: paths(S, data.bbox, posts.map((q) => q.slice()), quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, kerbs: 0.4, verge: -0.45 /* who waits for the green stands off the road, in the back streets on the gutter before the shops */, hug: true, wide: 8.5, turns: [], over: [], closed: [], exits: {}, visits: [], idle };
}

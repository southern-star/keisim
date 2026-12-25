// Where people walk in 丸の内, for crowd.js (ginza/crowd.js, which moves them): on the broad sidewalks and over the crossings at
// the lights. How many is made up after the videos: most near the station and in 丸の内仲通り, hardly anyone along the moats.
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';

/** People per metre on the left and on the right of the way a street is listed. */
const FLOW = { daimyo: [0.055, 0.06], eitai: [0.05, 0.035], uchibori: [0.012, 0.018], east: [0.035, 0.03], west: [0.03, 0.03], hibiya: [0.04, 0.04], first: [0.045, 0.045], naka: [0.065, 0.065] };
/** Those who stand together: street, metres along it and to its left, how many. */
const IDLE = [['daimyo', 112, -14, 3], ['daimyo', 122, -19, 2], ['daimyo', 134, -16, 4], ['daimyo', 95, -17, 2], ['daimyo', 330, 12.6, 2], ['daimyo', 390, 12, 2], ['daimyo', 420, -12, 1], ['eitai', 150, 16, 2], ['eitai', 260, 16, 2], ['eitai', 420, 16, 1], ['east', 398, 10, 3], ['east', 300, -14, 2], ['east', 120, -16, 2], ['west', 60, -14, 3], ['naka', 60, 5, 2], ['naka', 150, -5, 3], ['first', 60, 8.5, 2], ['uchibori', 380, 17, 2]];

export function walkways(data, lanes, S, posts, solid) {
  const O = data.marunouchi, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  const roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), [l, r] = FLOW[name[i]], short = R.length < 60; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, from: 0.55 * R.half_width, reach: 24, sides: { 1: { flow: short ? 0 : l }, [-1]: { flow: short ? 0 : r } }, fence: name[i] !== 'naka' }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const at = (k, s, d) => { const w = O.ways[k], i = Math.max(0, Math.min(w.length - 2, Math.floor(s / 2))), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th - Math.sign(d) * Math.PI / 2]; }, idle = IDLE.map(([k, s, d, n]) => stand(k, s, d, n)).filter(Boolean);
  function stand(k, s, d, n) { const r = n > 1 ? 0.42 + 0.06 * n : 0.2; for (let o = 0; o < 4; o += 0.1) { const p = at(k, s, d + Math.sign(d) * o); if (S.roadSd(p[0], p[1]) < -r - 0.4 && S.pubSd(p[0], p[1]) > r) return [...p, n]; } return null; }
  const discs = posts.map((q) => q.slice()), quads = []; for (const [x, y] of O.rows.hedges) discs.push([x, y, 0.3]);
  for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => [j.id, 0.12]));
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, wide: 8.5, turns: [], over: [], closed: [], exits, visits: [], idle };
}

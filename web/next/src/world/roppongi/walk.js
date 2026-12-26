// Where people walk in 六本木, for crowd.js (ginza/crowd.js, which moves them): most at the big crossing and along 外苑東通り, many up
// and down 芋洗坂, few behind the hills. How many is made up after the videos.
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';

/** People per metre on the left and on the right of the way a street is listed. */
const FLOW = { roppongi: [0.05, 0.05], gaien: [0.075, 0.075], tv: [0.025, 0.02], kan3n: [0, 0], keyaki: [0.045, 0.04], sakura: [0.02, 0.02], kan3: [0.012, 0.015], imoarai: [0.04, 0.045], udon: [0.06, 0], upper: [0.02, 0.02], back: [0.03, 0.03], foot: [0.03, 0.03] };
/** Those who stand together: street, metres along it and to its left, how many. */
const IDLE = [['roppongi', 150, 21, 3], ['roppongi', 172, 18, 3], ['roppongi', 178, -18, 2], ['roppongi', 330, 18, 2], ['gaien', 90, 11, 3], ['gaien', 160, 11, 2], ['gaien', 150, -11, 3], ['gaien', 232, 11, 2], ['keyaki', 130, 9, 2], ['keyaki', 250, -9, 2], ['keyaki', 330, 9, 3], ['imoarai', 262, 5, 2], ['imoarai', 120, 5.5, 2], ['udon', 50, 4, 2], ['back', 190, -4, 2], ['back', 126, 4.4, 2], ['tv', 120, 6, 1]];

export function walkways(data, lanes, S, posts, solid) {
  const O = data.roppongi, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  // the share of a piece of street with a pavement on that side (e: 1 left, -1 right); where there is none hardly anybody walks, as they would have to on the road
  const paved = (a, b, e) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = Math.max(1, Math.round(L / 3)); let k = 0; for (let i = 0; i < n; i++) { const u = (i + 0.5) / n, x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u; let w = 0; for (let q = 1; q < 24; q += 0.2) { const X = x - (b[1] - a[1]) / L * e * q, Y = y + (b[0] - a[0]) / L * e * q; if (S.pubSd(X, Y) < 0) break; w = S.roadSd(X, Y) < 0 ? w + 0.2 : 0; } if (w > 1.1) k++; } return k / n; };
  const thin = (k) => (k > 0.6 ? 1 : 0.12), roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), [l, r] = FLOW[name[i]], wide = R.half_width > 5; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, ...(wide ? { from: 0.6 * R.half_width, reach: 24 } : {}), sides: { 1: { flow: l * thin(paved(a, b, 1)) }, [-1]: { flow: r * thin(paved(a, b, -1)) } }, fence: wide }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const at = (k, s, d) => { const w = O.ways[k], i = Math.max(0, Math.min(w.length - 2, Math.floor(s / 2))), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th - Math.sign(d) * Math.PI / 2]; }, idle = IDLE.map(([k, s, d, n]) => stand(k, s, d, n) || stand(k, s, d, 1)).filter(Boolean);
  function stand(k, s, d, n) { const r = n > 1 ? 0.42 + 0.06 * n : 0.2; for (let o = 0; o < 4; o += 0.1) { const p = at(k, s, d + Math.sign(d) * o); if (S.roadSd(p[0], p[1]) < -r - 0.4 && S.pubSd(p[0], p[1]) > r) return [...p, n]; } return null; }
  const discs = posts.map((q) => q.slice()), quads = []; for (const t of O.things) if (t.p) for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = [t.p[i], t.p[i + 1]], L = Math.hypot(b[0] - a[0], b[1] - a[1]); for (let s = 0; s <= L; s += 0.4) discs.push([a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L, t.k === 'rail' || t.k === 'fence' ? 0.08 : 0.35]); }
  for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => [j.id, 0.12]));
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, wide: 8.5, turns: [], over: [], closed: [], exits, visits: [], idle };
}

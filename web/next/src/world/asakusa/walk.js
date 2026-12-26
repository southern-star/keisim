// Where people walk in 浅草, for crowd.js (ginza/crowd.js, which moves them): most before 雷門 and along 伝法院通り, many on
// オレンジ通り, few on 浅草中央通り, which has no sidewalk. How many is made up after the video.
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';

/** People per metre on the left and on the right of the way a street is listed. */
const FLOW = { kaminari: [0.075, 0.05], orange: [0.055, 0.055], naka: [0.02, 0.02], denpo: [0.075, 0.085], central: [0.05, 0.05], umamichi: [0.04, 0.035], namiki: [0.03, 0.03], edo_n: [0.025, 0.025], edo_s: [0.02, 0.02], azuma: [0.03, 0.03] };
/** Those who stand together: street, metres along it and to its left, how many. */
const IDLE = [['kaminari', 336, 11, 4], ['kaminari', 342, 12, 3], ['kaminari', 351, 11, 4], ['kaminari', 346, 14, 3], ['kaminari', 362, -11, 3], ['kaminari', 300, 11, 2], ['kaminari', 230, 11, 2], ['orange', 22, 5.4, 2], ['orange', 68, -5.4, 2], ['orange', 96, 5.4, 3], ['orange', 112, 5.4, 2], ['orange', 150, -5.4, 2], ['orange', 132, 5.4, 2], ['denpo', 44, 4.6, 3], ['denpo', 88, -3, 2], ['denpo', 104, -3, 2], ['denpo', 140, 3, 2], ['denpo', 186, -3, 3], ['denpo', 204, 3, 3], ['denpo', 226, 3, 2], ['umamichi', 300, 9.5, 3], ['umamichi', 330, 9.5, 2]];

/** The middle of 仲見世 from its first shops to its last (NAKAMISE in scripts/asakusa_survey.py). */
const NAKAMISE = [[81.5, -69.0], [96.4, 112.0]];
/** Those who look at 雷門 from the ground before it: m to the right of its middle and before it, how many. */
const LOOK = [[0.2, 8.4, 2], [-5.2, 7.4, 1], [-4.4, 11.6, 3], [4.6, 7.2, 2]];
/** Ways through 雷門 and into 仲見世 and back, for each of a few lanes beside each other: in on the left, out on the right and round those who stand before it. */
function through([x, y, deg], [[ax, ay], [bx, by]]) {
  const th = deg * Math.PI / 180, l = Math.hypot(bx - ax, by - ay), at = (u, f) => [x + Math.cos(th) * u + Math.sin(th) * f, y + Math.sin(th) * u - Math.cos(th) * f], shops = (u, s) => [ax + ((bx - ax) * s + (by - ay) * u) / l, ay + ((by - ay) * s - (bx - ax) * u) / l];
  return [[0.6, 1.0, 13], [1.15, 1.12, 13], [1.7, 1.24, 12]].map(([o, speed, n]) => {
    let P = [shops(o, 78), shops(o, 40), shops(o, 2), at(o, -3.5), at(o, 4), at(1.6 + o, 7.5), at(1.6 + o, 10.5), at(0, 11.5 + 1.6 * o), at(-1.6 - o, 10.5), at(-1.6 - o, 7.5), at(-o, 4), at(-o, -3.5), shops(-o, 2), shops(-o, 40), shops(-o, 78), shops(0, 78 + 1.4 * o)];
    for (let k = 0; k < 3; k++) P = P.flatMap((a, i) => { const b = P[(i + 1) % P.length]; return [[a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25], [a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75]]; });
    const D = [0]; P.forEach((a, i) => { const b = P[(i + 1) % P.length]; D.push(D[i] + Math.hypot(b[0] - a[0], b[1] - a[1])); }); const L = D[P.length], m = Math.round(L / 0.25), pts = []; for (let k = 0, i = 0; k < m; k++) { const s = L * k / m; while (D[i + 1] < s) i++; const a = P[i], b = P[(i + 1) % P.length], u = (s - D[i]) / (D[i + 1] - D[i] || 1); pts.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]); }
    return { pts, step: L / m, L, n, speed };
  });
}

export function walkways(data, lanes, S, posts, solid) {
  const O = data.asakusa, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  // the share of a piece of street with a pavement on that side (e: 1 left, -1 right); where there is none few walk, as they have to on the road
  const paved = (a, b, e) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = Math.max(1, Math.round(L / 3)); let k = 0; for (let i = 0; i < n; i++) { const u = (i + 0.5) / n, x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u; let w = 0; for (let q = 1; q < 24; q += 0.2) { const X = x - (b[1] - a[1]) / L * e * q, Y = y + (b[0] - a[0]) / L * e * q; if (S.pubSd(X, Y) < 0) break; w = S.roadSd(X, Y) < 0 ? w + 0.2 : 0; } if (w > 1.0) k++; } return k / n; };
  const thin = (k) => (k > 0.6 ? 1 : 0.12), roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = []; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), [l, r] = FLOW[name[i]], wide = R.half_width > 5; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, ...(wide ? { from: 0.6 * R.half_width, reach: 24 } : {}), sides: { 1: { flow: l * thin(paved(a, b, 1)) }, [-1]: { flow: r * thin(paved(a, b, -1)) } }, fence: wide }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const at = (k, s, d) => { const w = O.ways[k], i = Math.max(0, Math.min(w.length - 2, Math.floor(s / 2))), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th - Math.sign(d) * Math.PI / 2]; }, idle = IDLE.map(([k, s, d, n]) => stand(k, s, d, n) || stand(k, s, d, 1)).filter(Boolean);
  function stand(k, s, d, n) { const r = n > 1 ? 0.42 + 0.06 * n : 0.2; for (let o = 0; o < 4; o += 0.1) { const p = at(k, s, d + Math.sign(d) * o); if (S.roadSd(p[0], p[1]) < -r - 0.4 && S.pubSd(p[0], p[1]) > r) return [...p, n]; } return null; }
  const g = O.gate, q = g[2] * Math.PI / 180; for (const [u, f, n] of LOOK) idle.push([g[0] + Math.cos(q) * u + Math.sin(q) * f, g[1] + Math.sin(q) * u - Math.cos(q) * f, q + Math.PI / 2, n]);
  const discs = posts.map((q) => q.slice()), quads = []; for (const t of O.things) if (t.p) for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = [t.p[i], t.p[i + 1]], L = Math.hypot(b[0] - a[0], b[1] - a[1]); for (let s = 0; s <= L; s += 0.4) discs.push([a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L, 0.35]); }
  for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => [j.id, 0.12]));
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks: data.crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, kerbs: 0.75, wary: 2.6, wide: 8.5, turns: [], over: [], closed: [], exits, visits: [], idle, tours: through(g, NAKAMISE) };
}

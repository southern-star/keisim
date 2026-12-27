// Where people walk in 渋谷, for crowd.js (ginza/crowd.js, which moves them): most at the scramble crossing and on センター街. How many is
// made up after the video.
import { bends } from '../omori/walk.js';
import { paths } from '../omori/paths.js';

/** People per metre on the left and on the right of the way a street is listed (south_in, south_out: beside the island nobody). */
const FLOW = { jingu: [0.14, 0.12], south_out: [0.18, 0], south_in: [0.05, 0], dogen: [0.10, 0.10], oyama: [0.05, 0.05], bunka: [0.08, 0.08], ino: [0.08, 0.07], ikea: [0.07, 0.07], center: [0.16, 0.16], center_w: [0.05, 0.05], yoko: [0.06, 0.06], udagawa: [0.03, 0.03], uda_s: [0.03, 0.03], koen: [0.07, 0.07] };
/** Blocks nobody walks along: round the corner of 宇田川町 there is no pavement, and who cut it on foot came out right before the car. */
const BARE = ['udagawa0:', 'uda_s0:'];
/** Those who stand together: street, metres along it and to its left, how many. */
const IDLE = [['south_out', 30, 14, 4], ['south_out', 26, 10, 3], ['south_out', 40, 11, 3], ['south_out', 46, 20, 2], ['jingu', 34, 10.5, 2], ['jingu', 88, -10.5, 3], ['center', 48, 5, 2], ['center', 92, -4.6, 2], ['center', 113, 5.6, 2], ['center', 150, -5, 3], ['center', 190, 5, 2], ['yoko', 40, 5, 2], ['ikea', 34, 4.6, 2], ['bunka', 160, 8.5, 2], ['bunka', 226, -8.5, 2], ['dogen', 238, 10.6, 3], ['ino', 120, 7, 2]];
/**
 * The junctions with a phase for those on foot: who crosses where, as the stripes are painted (PAINTED in scripts/shibuya_survey.py).
 * turns: the corners, named by the street on whose left they lie when one leaves the junction: a place near the kerb, one near the
 * houses. over: along the zebra before a street, from its left to its right. jumps: from corner to corner. Where the cars turn
 * left close by, those who wait stand 2.4 m back: KeiPilot gave way to them for more than a minute.
 */
const SCRAMBLE = {
  X: { many: 190, turns: { south_out0: [[152.5, -95.5], [162, -104]], oyama0: [[160, -66.5], [163.4, -62.8]], jingu0: [[131, -59.5], [134, -53]], center0: [[113.5, -62], [109.5, -57]], dogen1: [[112, -90.5], [105, -92]], south_in0: [[126, -112], [122, -125]] },
    over: { dogen1: [[110.5, -88], [113.5, -64], 2.7, 0.75, 2.4], jingu0: [[136.5, -58.6], [157.5, -63], 2.6, 2.4], oyama0: [[158, -70], [156, -93], 2.3] }, jumps: [['dogen1', 'south_out0', [116.5, -89.5], [147.5, -96.5], 2.7], ['south_out0', 'jingu0', [151, -92.5], [130.5, -63.2], 2.4, 0.75, 2.4]], shut: ['south_in0', 'south_out0'] },
  I: { many: 30, turns: { jingu0: [[174.4, 27], [175.4, 27]], jingu1: [[153.5, 38.5], [152, 42]], ino0: [[153, 17.5], [151.8, 14.5]] },
    over: { jingu0: [[174, 13.9], [152, 15.4], 1.8], jingu1: [[154, 44], [174, 44], 1.8], ino0: [[148.4, 20], [149, 35], 1.8] }, jumps: [['jingu1', 'jingu0', [155.5, 36.6], [174.5, 13.4], 1.5], ['ino0', 'jingu0', [153.5, 15.4], [174.5, 38.5], 1.5]], shut: [] },
  N: { many: 30, turns: { jingu1: [[173.8, 103], [175, 103]], jingu2: [[151.5, 118], [150, 121]], koen0: [[150.5, 88], [150, 84.5]] },
    over: { jingu1: [[174, 87.5], [151, 87.5], 1.8], jingu2: [[153, 119.8], [174, 119.4], 1.8], koen0: [[150, 88], [150, 117], 1.8] }, jumps: [['jingu2', 'jingu1', [154, 118], [173.5, 89], 1.5], ['koen0', 'jingu1', [154, 89], [173.5, 118], 1.5]], shut: [] },
  // 道玄坂下: not across the corner, but in a phase of its own too: the cars out of 文化村通り came straight at those who had green
  D: { many: 16, turns: { dogen0: [[29, -91.4], [31, -94]], bunka2: [[21, -73.4], [18.5, -70.5]], dogen1: [[44.6, -62.5], [45, -60]] },
    over: { dogen0: [[28.8, -92], [21.4, -74.4], 1.2], dogen1: [[46, -59], [48.2, -86], 1.8], bunka2: [[21, -73.6], [43, -59.4], 1.2] }, jumps: [], shut: [] },
};

/** Side by side over the stripes from a to b (half: half their width), each from kerb to kerb and a step beyond (back, back2: so many metres). */
function rows(S, [a, b, half, back = 0.75, back2 = 0.75]) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / L, (b[1] - a[1]) / L], m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; return Array.from({ length: 7 }, (_, i) => { const t = half * (i / 3 - 1), end = (e, far = e < 0 ? back : back2) => { for (let s = 0; s < L; s += 0.1) { const x = m[0] - u[1] * t + u[0] * e * s, y = m[1] + u[0] * t + u[1] * e * s; if (S.roadSd(x, y) < -far) return [x, y]; } if (far > 0.8) return end(e, Math.max(0.75, far - 0.4)); throw new Error('渋谷: 横断歩道の端に歩道がありません'); }; return [end(-1), end(1)]; });
}

export function walkways(data, lanes, S, posts, solid) {
  const O = data.shibuya, name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  // the share of a piece of street with a pavement on that side (e: 1 left, -1 right); where there is none hardly anybody walks, as they would have to on the road
  const paved = (a, b, e) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = Math.max(1, Math.round(L / 3)); let k = 0; for (let i = 0; i < n; i++) { const u = (i + 0.5) / n, x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u; let w = 0; for (let q = 1; q < 24; q += 0.2) { const X = x - (b[1] - a[1]) / L * e * q, Y = y + (b[0] - a[0]) / L * e * q; if (S.pubSd(X, Y) < 0) break; w = S.roadSd(X, Y) < 0 ? w + 0.2 : 0; } if (w > 1.1) k++; } return k / n; };
  const thin = (k) => (k > 0.6 ? 1 : 0.12), roads = [], junctions = data.junctions.map((j) => ({ ...j })), streets = {}, graph = [], arm = {} /* the piece of a street at its junction: 'jingu0:1' is the first block of 神宮通り where it meets node 1 */; let fresh = 1000;
  data.roads.forEach((R, i) => { const pts = bends(R.center, 0.45), block = `${name[i]}${data.streets[name[i]].indexOf(i)}:`; arm[block + R.a] = roads.length; arm[block + R.b] = roads.length + pts.length - 2; const [l, r] = BARE.includes(block) ? [0, 0] : FLOW[name[i]], wide = R.half_width > 5; let from = R.a; for (let j = 0; j + 1 < pts.length; j++) { const a = pts[j], b = pts[j + 1], last = j + 2 === pts.length, to = last ? R.b : fresh++, id = roads.length; if (!last) junctions.push({ id: to, pos: b, radius: 0, signalized: false, bend: true }); roads.push({ id, a: from, b: to, center: [a, b], length: Math.hypot(b[0] - a[0], b[1] - a[1]), half_width: R.half_width, ...(wide ? { from: 0.6 * R.half_width, reach: 24 } : {}), sides: { 1: { flow: l * thin(paved(a, b, 1)) }, [-1]: { flow: r * thin(paved(a, b, -1)) } }, fence: wide }); (streets[name[i]] ||= []).push(id); for (const L of lanes) if (L.road === i) graph.push({ id: L.id, road: id, pts: L.pts }); from = to; } });
  const at = (k, s, d) => { const w = O.ways[k], i = Math.max(0, Math.min(w.length - 2, Math.floor(s / 2))), a = w[i], b = w[i + 1], th = Math.atan2(b[1] - a[1], b[0] - a[0]), u = s / 2 - i; return [a[0] + (b[0] - a[0]) * u - Math.sin(th) * d, a[1] + (b[1] - a[1]) * u + Math.cos(th) * d, th - Math.sign(d) * Math.PI / 2]; }, idle = IDLE.map(([k, s, d, n]) => stand(k, s, d, n) || stand(k, s, d, 1)).filter(Boolean);
  function stand(k, s, d, n) { const r = n > 1 ? 0.42 + 0.06 * n : 0.2; for (let o = 0; o < 4; o += 0.1) { const p = at(k, s, d + Math.sign(d) * o); if (S.roadSd(p[0], p[1]) < -r - 0.4 && S.pubSd(p[0], p[1]) > r) return [...p, n]; } return null; }
  const discs = posts.map((q) => q.slice()), quads = []; for (const t of O.things) if (t.p) for (let i = 0; i + 1 < t.p.length; i++) { const [a, b] = [t.p[i], t.p[i + 1]], L = Math.hypot(b[0] - a[0], b[1] - a[1]); for (let s = 0; s <= L; s += 0.4) discs.push([a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L, t.k === 'rail' || t.k === 'fence' ? 0.08 : 0.35]); }
  for (let i = 0; i < solid.length; i += 10) if (S.pubSd(solid[i], solid[i + 1]) > -0.5) quads.push([2, 4, 6, 8].map((k) => [solid[i + k], solid[i + k + 1]]));
  const ends = junctions.filter((j) => !j.bend && roads.filter((R) => R.a === j.id || R.b === j.id).length === 1), exits = Object.fromEntries(ends.map((j) => [j.id, 0.12])); exits[data.roads[data.streets.south_out[0]].b] = 0.7; /* most come from the station */
  const turns = [], scrambles = [], gather = []; for (const k in SCRAMBLE) { const q = SCRAMBLE[k], node = data.nodes[k], at = (b) => arm[`${b}:${node}`]; for (const b in q.turns) turns.push({ node, left: at(b), pts: q.turns[b] }); gather.push([node, q.many]); scrambles.push({ node, over: Object.entries(q.over).map(([b, l]) => ({ road: at(b), rows: rows(S, l) })), jumps: q.jumps.map(([a, b, ...l]) => ({ a: at(a), b: at(b), rows: rows(S, l) })), shut: q.shut.map(at) }); }
  // the stripes of the other zebras: those at the scrambles lie too close together to be told apart
  const crosswalks = data.crosswalks.filter((p) => !Object.keys(SCRAMBLE).some((k) => { const [x, y] = data.junctions[data.nodes[k]].pos; return Math.hypot(p[0][0] - x, p[0][1] - y) < 34; }));
  return { paths: paths(S, data.bbox, discs, quads), streets, roads, junctions, crosswalks, signals: data.signals, lane_graph: { lanes: graph }, sides: true, kerbs: 0.75, wary: 2.6, hug: true, wide: 8.5, turns, over: [], closed: [[data.nodes.C, arm[`ikea0:${data.nodes.C}`]]] /* nobody crosses there: the pavement ends in a tip 1.2 m wide, right beside the way of the cars that turn */, exits, visits: [], idle, scrambles, gather };
}

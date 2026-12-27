// What stands where along the bypass, before any geometry (plain numbers, plan coordinates: x east, y north, metres). The
// roads are KeiSim's (keisim/bypass.py): the bypass runs along y = 0 between its signals at x = -330, 0 and 330, a
// prefectural road crosses it at x = 0 and the old road loops round the fields to the north; from the bypass's ends a farm
// road runs round the south and a country road through the hamlets in the north. Everything else is laid out here: the
// shops on their paved lots, the rice fields, the canal and the river, lamps, signs, a line of pylons, the hamlets, a
// shrine in its grove, greenhouses, the silos of the farmers' cooperative. All names are made up.
import { rng } from '../../physics/noise.js';

export const EDGE = 12.75;                       // the outer edge of the bypass's sidewalks
export const CANAL = { x: -146, half: 1.7 };     // an irrigation canal, from north to south under the roads
export const FIELD = { x0: CANAL.x, w: 30, y0: 15, h: 98, n: 64, m: 32 };      // plots of 30 x 98 m, mirrored at the bypass; the map of what grows is n x m plots
export const FIRST = [-300, 5], NEAR = 420;      // where a drive begins (bypass.js START), and how far round it the road is painted before it does
export const RIVER = { x: 469, half: 15, water: -3.1, crest: -0.22, reach: 1400 };      // the river: a whole column of plots (i = 20) between its banks, to +-reach (keisim/bypass.py RIVER)
export const inRiver = (x, m = 0) => Math.abs(x - RIVER.x) < RIVER.half + m;
export const LEVEL = { water: -0.92, mud: -1.0, ridge: -0.70, ear: -0.30 };      // heights: the water, the ground under it, the ridges, the ears of the barley
export const YARD = -0.34;                       // the raised ground the farmhouses stand on
export const WATER = 0, YOUNG = 1, RICE = 2, BARLEY = 3, GRASS = 4, BEANS = 5;

/** The shops: the paved lot between x0 and x1, d deep, on the north (1) or south (-1) side. `gates`: where one drives in, from the lot's middle. */
export const SHOPS = [
  { kind: 'mart', side: 1, x0: -300, x1: -240, d: 37, gates: [-21, 15] },
  { kind: 'oil', side: 1, x0: -222, x1: -168, d: 33, gates: [-20, 14] },
  { kind: 'ramen', side: 1, x0: 116, x1: 166, d: 31, gates: [14] },
  { kind: 'drug', side: 1, x0: 192, x1: 288, d: 62, gates: [-34, 28] },
  { kind: 'family', side: -1, x0: -262, x1: -196, d: 45, gates: [-20, 22] },
  { kind: 'farm', side: -1, x0: -122, x1: -62, d: 35, gates: [-19, 19] },
  { kind: 'tyre', side: -1, x0: 146, x1: 206, d: 36, gates: [-16, 18] },
].map((s) => ({ ...s, xc: (s.x0 + s.x1) / 2, w: s.x1 - s.x0 }));

/** From a shop's own axes (u to its right as seen by who looks out of it... along the kit's +x, v into the lot from the sidewalk) to the plan. */
export const toPlan = (s, u, v) => [s.xc + s.side * u, s.side * (EDGE + v)];
/** three.js yaw of its front, which looks at the road. */
export const faceRot = (s) => (s.side > 0 ? 0 : Math.PI);

/** Stalls [u, v, turn] (middle, and which way a car's length lies: 0 across the lot's depth, 1 along the road) for each kind. */
const row = (u0, n, v, step = 2.55) => Array.from({ length: n }, (_, i) => [u0 + i * step, v, 0]), col = (u, v0, n, step = 2.55) => Array.from({ length: n }, (_, i) => [u, v0 + i * step, 1]);
export const STALLS = {
  mart: [...row(-7, 11, 17.2), ...col(-26.4, 11, 9)],
  oil: [...row(-23, 4, 27.5)],
  ramen: [...row(5, 7, 24.5), ...row(5, 7, 12)],
  drug: [...row(-42, 14, 26.5), ...row(4, 15, 26.5), ...row(-42, 14, 13.2), ...row(-42, 14, 18.4), ...row(4, 12, 13.2), ...row(4, 12, 18.4)],
  family: [...row(-29, 7, 15.6), ...row(12, 7, 15.6), ...col(-29.5, 24, 6)],
  farm: [...row(-26, 5, 24), ...row(-9, 9, 13.5), ...row(17, 4, 24)],
  tyre: [...row(-25, 5, 26), ...row(-3, 9, 13)],
};
const FULL = { mart: 0.62, oil: 0.5, ramen: 0.7, drug: 0.42, family: 0.5, farm: 0.6, tyre: 0.45 };

/** What the buildings cover, in a shop's own axes: [u, v (middle), width, depth, height]. */
export const HOUSE = {
  mart: [6.5, 27.4, 19, 12.5, 4.4], oil: [-3, 26.6, 15, 6.5, 3.8], ramen: [-10, 19, 14, 11, 5.2], drug: [0, 45.5, 66, 27, 7.4],
  family: [1, 31, 24, 15, 5.4], farm: [-2, 26, 24, 9, 4.6], tyre: [3.5, 26, 26, 13, 5.8],
};

/** What grows on the plot of column i, row j on side sg (1 north). Chosen so that water lies beside the road where the cameras look at it. */
export function crop(i, j, sg) {
  if (j === 0 && (sg > 0 ? i === 2 || i === 3 || i === 15 : i === 5 || i === 6 || i === 11)) return WATER;      // the ones that mirror the sky beside the road
  const r = rng((i + 200) * 92821 + (j + 3) * 6151 + (sg > 0 ? 17 : 0)), q = r(), run = rng(Math.floor((i + 201) / 3) * 7919 + j * 131 + (sg > 0 ? 5 : 0))();
  if (run < 0.20) return BARLEY; if (q < 0.17) return WATER; if (q < 0.74) return YOUNG; if (q < 0.95) return RICE; return q < 0.97 ? GRASS : BEANS;
}
export const plot = (i, j, sg) => { const { x0, w, y0, h } = FIELD, a = y0 + j * h; return sg > 0 ? [x0 + i * w, a, x0 + (i + 1) * w, a + h] : [x0 + i * w, -a - h, x0 + (i + 1) * w, -a]; };

/** The whole scene. S: the streets (physics/streets.js), which know where the public ground ends. */
export function scene(data, S) {
  const r = rng(77), out = { lamps: [], signs: [], cars: [], lines: [], houses: [], trees: [], pylons: [], poles: [], spans: [], gates: [], shrubs: [], flags: [], yards: [], sheds: [], hot: [], ways: [], silos: null, shrine: null, lookout: null, stand: null };
  // ------------------------------------------------------------------ the lots: stalls, cars, planting along the road
  for (const s of SHOPS) {
    const q = rng(Math.round(s.x0) + 991), line = (a, b, w = 0.12) => { const dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1, nx = -dy / l * w / 2, ny = dx / l * w / 2; out.lines.push([[a[0] + nx, a[1] + ny], [b[0] + nx, b[1] + ny], [b[0] - nx, b[1] - ny], [a[0] - nx, a[1] - ny]]); };
    for (const [u, v, turn] of STALLS[s.kind]) {
      for (const e of [-1.275, 1.275]) line(toPlan(s, turn ? u - 2.4 : u + e, turn ? v + e : v - 2.4), toPlan(s, turn ? u + 2.4 : u + e, turn ? v + e : v + 2.4));
      if (q() < FULL[s.kind]) { const [x, y] = toPlan(s, u + (q() - 0.5) * 0.2, v + (q() - 0.5) * 0.4), out0 = q() < 0.7; out.cars.push({ x, y, z: 0.153, yaw: (turn ? 0 : Math.PI / 2) + (out0 ? 0 : Math.PI) + (q() - 0.5) * 0.05, kei: q() < 0.36 }); }
    }
    for (const u of s.gates) out.gates.push({ s, u, w: 8.4 });
    // a strip of low green between the gates
    for (let u = -s.w / 2 + 0.6; u < s.w / 2 - 0.6; u += 0.27) if (s.gates.every((g) => Math.abs(g - u) > 4.9)) for (const v of [0.42, 0.70]) out.shrubs.push([...toPlan(s, u + 0.06 * q(), v), 0.60 + 0.07 * q()]);
    const n = { mart: 6, oil: 5, ramen: 7, drug: 9, family: 3, farm: 9, tyre: 6 }[s.kind]; for (let k = 0; k < n; k++) { const u = -s.w / 2 + 3 + (s.w - 6) * (k + 0.5) / n; if (s.gates.every((g) => Math.abs(g - u) > 5.2)) out.flags.push({ s, u, v: 1.1, k: s.kind, i: k }); }
    const [u, v, w, d, h] = HOUSE[s.kind], c = toPlan(s, u, v); out.houses.push({ shop: s, x: c[0], y: c[1], l: w, t: d, h, yaw: 0 });
  }
  // ------------------------------------------------------------------ lamps: both sides of the bypass in turn, bent over the road
  const by = data.roads.filter((R) => R.kind === 'main'); for (const R of by) for (const side of [1, -1]) for (let s = side > 0 ? 18 : 38; s < R.length - 12; s += 40) { const p = along(R.center, s), nx = -Math.sin(p.th) * side, ny = Math.cos(p.th) * side; let t = R.half_width; while (t < 18 && S.roadSd(p.x + nx * t, p.y + ny * t) > -0.55) t += 0.05; const x = p.x + nx * t, y = p.y + ny * t; if (out.gates.some((g) => { const [a, b] = toPlan(g.s, g.u, 0); return Math.hypot(a - x, b - y) < 7.5; })) continue; out.lamps.push({ x, y, nx: -nx, ny: -ny }); }
  // ------------------------------------------------------------------ the farms, the shrine, the greenhouses
  const open = (x, y, m = 1.2) => (S.pubSd(x, y) < -m || !S.inside(x, y, 9)) && !inRiver(x, 7 + m), tree = (x, y, th, R) => { if (open(x, y)) out.trees.push([x, y, th, R]); }, hut = (x, y, yaw, w, d, h, near) => out.houses.push({ x, y, yaw: yaw + Math.PI, l: w, t: d, h, near }), road = (a, b) => data.roads.find((R) => R.a === a && R.b === b); farms(out, { S, r: rng(1203), cw: road(0, 7), ce: road(7, 4), fw: road(0, 6), fe: road(6, 4), nn: road(5, 7), hut, tree, open });
  // ------------------------------------------------------------------ signs: {x, y, th: the way the drivers go who read it, kind}
  const edge = (R, s, side, out0 = 0.45) => { const p = along(R.center, s), nx = -Math.sin(p.th) * side, ny = Math.cos(p.th) * side; let t = R.half_width - 0.5; while (t < 20 && S.roadSd(p.x + nx * t, p.y + ny * t) > -out0) t += 0.05; return { x: p.x + nx * t, y: p.y + ny * t, th: side > 0 ? p.th : p.th + Math.PI, off: t, half: R.half_width }; };
  const [W, B1, B2, E] = [road(0, 1), road(1, 2), road(2, 3), road(3, 4)], cs = road(2, 6), ow = road(1, 5), oe = road(5, 3), nn = road(5, 7), fw = road(0, 6), fe = road(6, 4), cw = road(0, 7), ce = road(7, 4);
  out.signs.push({ ...edge(W, W.length - 118, 1), kind: 'guide', name: 'g1' }, { ...edge(B1, B1.length - 132, 1), kind: 'guide', name: 'g2' }, { ...edge(B2, B2.length - 150, 1), kind: 'guide', name: 'g1' }, { ...edge(E, 118, -1), kind: 'guide', name: 'g3' }, { ...edge(B2, 132, -1), kind: 'guide', name: 'g4' }, { ...edge(B1, 140, -1), kind: 'guide', name: 'g3' }, { ...edge(W, 112, -1), kind: 'guide', name: 'g5' }, { ...edge(E, E.length - 118, 1), kind: 'guide', name: 'g6' });
  for (const [R, s, side] of [[fw, 46, 1], [fw, fw.length - 40, -1], [fe, 40, 1], [fe, fe.length - 46, -1]]) out.signs.push({ ...edge(R, s, side), kind: 'limit', name: 'limit3' });
  for (const [R, x, side] of [[E, RIVER.x - 25, 1], [E, RIVER.x + 25, -1], [ce, RIVER.x - 24, 1]]) { let s = 0; while (s < R.length && along(R.center, s).x < x) s++; out.signs.push({ ...edge(R, s, side, 0.9), kind: 'river' }); }
  for (const [R, s, side] of [[W, 60, 1], [B1, 34, 1], [B2, 60, 1], [E, E.length - 60, -1], [B2, B2.length - 30, -1], [B1, B1.length - 110, -1]]) out.signs.push({ ...edge(R, s, side), kind: 'limit' });
  out.signs.push({ ...edge(B1, 62, 1), kind: 'route' }, { ...edge(B2, B2.length - 62, -1), kind: 'route' });
  for (const R of [ow, oe, cw, ce, fw, fe]) for (let s = 14; s < R.length - 12; s += R.kind === 'residential' && R.center_line === 'none' ? 36 : 24) for (const e of [1, -1]) { const p = edge(R, s, e, 0.5); if (Math.abs(p.x - CANAL.x) > 5 && !inRiver(p.x, 5)) out.signs.push({ ...p, kind: 'post', side: 1 }); }
  // red and white arrows on the outside of the old road's bends
  for (const [R, from, to, side] of [[ow, 82, 214, 1], [oe, 196, 330, 1]]) for (let s = from; s < to; s += 17) out.signs.push({ ...edge(R, s, side, 1.2), kind: 'bend', left: false });
  // and wherever the new roads bend: arrows and a rail on the outside
  const turn = (R, s) => { const a = along(R.center, Math.max(0, s - 9)), b = along(R.center, Math.min(R.length, s + 9)); return Math.atan2(Math.sin(b.th - a.th), Math.cos(b.th - a.th)) / 18; }, runs = [];
  for (const R of [cw, ce, fw, fe]) { let from = null, sg = 0; for (let s = 24; s < R.length - 18; s += 3) { const k = turn(R, s), p = along(R.center, s), on = Math.abs(k) > 1 / 145 && !inRiver(p.x, 8) && Math.abs(p.x - CANAL.x) > 6; if (on && from === null) { from = s; sg = k > 0 ? -1 : 1; } if ((!on || k * sg > 0) && from !== null) { if (s - from > 24) runs.push([R, from, s, sg]); from = null; } } }
  for (const [R, a, b, side] of runs) for (let s = a + 6; s < b; s += 19) { const p = edge(R, s, side, 1.2); if (!inYard(out.yards, p.x, p.y, 1)) out.signs.push({ ...p, kind: 'bend', left: false }); }
  // rails there, and at both ends of the smaller bridges
  for (const R of [ce, fe]) { let a = 0; while (along(R.center, a).x < RIVER.x - RIVER.half - 2) a += 0.5; let b = a; while (along(R.center, b).x < RIVER.x + RIVER.half + 2) b += 0.5; for (const side of [1, -1]) runs.push([R, a - 16, a, side], [R, b, b + 16, side]); }
  out.rails = [...runs, [ow, 78, 232, 1], [oe, 186, 338, 1]].flatMap(([R, a, b, side]) => { const all = []; let pts = []; for (let s = a; s <= b; s += 2) { const p = edge(R, s, side, 0.62); if (inYard(out.yards, p.x, p.y, 1.6)) { all.push(pts); pts = []; } else pts.push([p.x, p.y]); } return [...all, pts].filter((q) => q.length > 3); });
  // ------------------------------------------------------------------ utility poles along the old road and the road south
  const over = [], poles = (R, side, from, to) => { let last = null, wet = false; const n = Math.round((to - from) / 34); for (let k = 0; k <= n; k++) { const s = from + (to - from) * k / n, e = edge(R, s, side, R.sidewalk ? 0.4 : 0.75), a = along(R.center, s); if (inRiver(e.x, 8)) { wet = true; continue; } const p = { x: e.x, y: e.y, a: a.th, nx: Math.sin(a.th) * side, ny: -Math.cos(a.th) * side, road: R.id, k: out.poles.length, h: 11.4 + 0.6 * r(), tr: r() < 0.3, lamp: r() < 0.4 }; out.poles.push(p); if (last && wet) over.push([R, side, last, p]); else if (last) out.spans.push([last, p, 1]); last = p; wet = false; } return last; };
  const p1 = poles(ow, -1, 40, ow.length - 14), n1 = out.poles.length; poles(oe, -1, 14, oe.length - 40); out.spans.push([p1, out.poles[n1], 0]); poles(cs, 1, 118, cs.length - 14); poles(nn, 1, 14, nn.length - 12); poles(cw, 1, 20, cw.length - 16); poles(ce, 1, 16, ce.length - 20);
  // the river: one more on each bank, behind the rails, so that the wires hang over no more than the water. They come last and take no numbers from r, so that all the rest stands as it did
  for (const [R, side, a, b] of over) { const on = (s) => inRiver(edge(R, s, side, 1.35).x, 5); let s0 = 0; while (!on(s0)) s0 += 0.5; let s1 = s0; while (on(s1)) s1 += 0.5; const [p, q] = [s0, s1].map((s, i) => { const e = edge(R, s, side, 1.35), t = along(R.center, s), o = { x: e.x, y: e.y, a: t.th, nx: Math.sin(t.th) * side, ny: -Math.cos(t.th) * side, road: R.id, k: out.poles.length, h: 12.0 - 0.2 * i, tr: false, lamp: false }; out.poles.push(o); return o; }); out.spans.push([a, p, 1], [p, q, 1, true], [q, b, 1]); }
  // ------------------------------------------------------------------ the hamlets: farmhouses among their trees
  for (const [x, y, face, near] of [[-104, 236, -1, 1], [-68, 240, -1, 1], [-34, 238, -1, 1], [26, 237, -1, 1], [62, 241, -1, 1], [104, 238, -1, 1], [-92, 262, -1, 1], [44, 266, -1, 1], [30, 190, 1, 1], [-352, 118, 0, 1], [-360, 148, 0, 1], [352, 104, 2, 1]]) { const a = face === 0 ? Math.PI / 2 : face === 2 ? -Math.PI / 2 : face > 0 ? Math.PI : 0, yaw = a + (r() - 0.5) * 0.1; hut(x, y, yaw, 10 + 4 * r(), 8 + 2 * r(), 6.6, near); for (let k = 0; k < 6; k++) { const t = r() * 6.28, R = 9.5 + 4 * r(); tree(x + Math.cos(t) * R, y + Math.abs(Math.sin(t)) * R * (face > 0 ? -1 : 1), 1.6 + 2 * r(), 1.5 + 1.6 * r()); } }
  for (const [cx, cy, n, w] of [[-470, 330, 9, 90], [430, 345, 12, 120], [-560, -300, 10, 110], [250, -330, 11, 120], [620, -170, 9, 90], [-760, 160, 10, 120], [780, 260, 12, 140], [60, 560, 16, 220], [-300, 620, 12, 160], [-160, -560, 14, 190], [480, -600, 14, 170], [900, -420, 12, 160], [-900, -160, 12, 150], [-950, 480, 12, 170], [880, 640, 12, 170]]) {
    const q = rng(Math.round(cx * 3 + cy)); for (let k = 0; k < n; k++) { const x = cx + (q() - 0.5) * w * 1.6, y = cy + (q() - 0.5) * w * 0.7; if (out.houses.some((h) => Math.hypot(h.x - x, h.y - y) < 17) || S.inside(x, y, 9) && S.pubSd(x, y) > -8.9 || inRiver(x, 16) || inYard(out.yards, x, y, 9)) continue; hut(x, y, (q() - 0.5) * 0.4 + (q() < 0.5 ? 0 : Math.PI / 2), 9 + 6 * q(), 8 + 3 * q(), 6.5, nearRoad(data, x, y) < 75 ? 1 : 0); }
    for (let k = 0; k < n * 4; k++) { const x = cx + (q() - 0.5) * w * 1.9, y = cy + (q() - 0.5) * w * 0.95, a = 1.8 + 3 * q(), b = 1.8 + 2.4 * q(); if (open(x, y, 3) && !inYard(out.yards, x, y, 0) && out.houses.every((h) => Math.hypot(h.x - x, h.y - y) > 6.5)) out.trees.push([x, y, a, b, 1]); } }
  // the edge of the town in the south-east: a few taller blocks
  for (const [x, y, w, d, h] of [[980, -120, 46, 14, 18], [1040, -60, 24, 16, 27], [1110, -190, 60, 24, 11], [1180, 30, 30, 18, 22], [-1080, 330, 70, 30, 12], [1010, 210, 40, 14, 15]]) out.houses.push({ x, y, yaw: 0.1, l: w, t: d, h, near: 0 });
  // ------------------------------------------------------------------ the power line across the valley
  for (const [x, y] of [[-900, 520], [-620, 350], [-336, 186], [-62, 26 + 74], [214, -128], [524, -312], [790, -470]]) out.pylons.push({ x, y, h: 46, a: Math.atan2(-172, 284) });
  // single trees and bushes on the ridges and by the canal
  for (let k = 0; k < 26; k++) { const a = -640 + 1280 * r(), b = (r() < 0.5 ? 1 : -1) * (30 + 190 * r()); if (S.pubSd(a, b) < -6 && !inRiver(a, 12) && !inYard(out.yards, a, b, 4) && out.houses.every((h) => Math.hypot(h.x - a, h.y - b) > 20)) { const i = Math.round((a - FIELD.x0) / FIELD.w); tree(FIELD.x0 + i * FIELD.w, b, 0.6 + r(), 0.9 + 0.9 * r()); } }
  return out;
}
const nearRoad = (data, x, y) => { let m = 1e9; for (const R of data.roads) for (let i = 0; i < R.center.length; i += 4) { const c = R.center[i]; m = Math.min(m, Math.hypot(c[0] - x, c[1] - y)); } return m; };
/** Is (x, y) within m of a yard {x, y, a, l, t}: the raised ground of a farm, l long along the direction a and t deep? */
export const inYard = (list, x, y, m = 0) => list.some((q) => { const c = Math.cos(q.a), s = Math.sin(q.a), dx = x - q.x, dy = y - q.y; return Math.abs(c * dx + s * dy) < q.l / 2 + m && Math.abs(c * dy - s * dx) < q.t / 2 + m; });
/** Farms along the country road, greenhouses and the cooperative's silos on the farm road, a shrine among old trees. */
function farms(out, { S, r, cw, ce, fw, fe, nn, hut, tree, open }) {
  // a farm: raised ground beside the road, the house, a shed, a hedge towards the road with a way in, trees behind it
  const farm = (R, s, side, l = 25) => {
    const p = along(R.center, s), nx = -Math.sin(p.th) * side, ny = Math.cos(p.th) * side, w = R.half_width + R.sidewalk, t = 25, at = (u, v) => [p.x + Math.cos(p.th) * u + nx * (w + v), p.y + Math.sin(p.th) * u + ny * (w + v)], c = at(0, 0.75 + t / 2); if (inRiver(c[0], 26) || Math.abs(c[0] - CANAL.x) < 17 || !open(...at(-l / 2, t), 3) || !open(...at(l / 2, t), 3) || inYard(out.yards, ...c, 6)) return;
    out.yards.push({ x: c[0], y: c[1], a: p.th, l, t }); const L = 11 + 3.5 * r(), D = 8 + 1.6 * r(), face = p.th + (Math.cos(p.th) > 0 ? 0 : Math.PI), h = at((r() - 0.5) * 3, ny > 0 ? 15 : 13.5); hut(h[0], h[1], face + (r() - 0.5) * 0.06, L, D, 6.6, 1);
    if (r() < 0.62) { const e = r() < 0.5 ? -1 : 1, q = at(e * (l / 2 - 3.2), 6.2); out.sheds.push({ x: q[0], y: q[1], a: p.th, l: 5, t: 6.4, h: 3.1, k: Math.floor(r() * 3) }); }
    const gate = (r() - 0.5) * 9; for (let u = -l / 2 + 0.5; u < l / 2 - 0.4; u += 0.29) if (Math.abs(u - gate) > 2.5) { const q = at(u, 1.5); out.shrubs.push([...q, 1.02 + 0.10 * r(), YARD - 0.02, p.th]); } { const e = at(gate, 0); out.ways.push({ x: e[0], y: e[1], a: p.th, side, w: 4.2 }); } if (R === nn && !out.stand) { const q = at(gate + 4.2 * (gate > 0 ? -1 : 1), 2.3); out.stand = { x: q[0], y: q[1], a: p.th, side }; }
    for (let k = 0; k < 7; k++) tree(...at((r() - 0.5) * l * 0.94, 20.5 + 4 * r()), 1.8 + 2.6 * r(), 1.4 + 1.7 * r()); if (r() < 0.5) tree(...at((r() < 0.5 ? -1 : 1) * (l / 2 - 1.6), 4 + 3 * r()), 1.2 + r(), 0.9 + 0.5 * r());
    if (r() < 0.6) { const q = at(gate + 3.6 * (gate > 0 ? -1 : 1), 5.2); out.cars.push({ x: q[0], y: q[1], z: YARD + 0.01, yaw: p.th + Math.PI / 2 + (r() < 0.5 ? 0 : Math.PI), kei: r() < 0.6 }); }
  };
  for (const [R, a, b] of [[cw, cw.length - 400, cw.length - 24], [ce, 26, 250], [nn, 40, nn.length - 40]]) for (let s = a; s < b; s += 26.5) for (const side of [1, -1]) if (r() < (R === nn ? 0.3 : 0.74)) farm(R, s, side);
  for (const [R, s, side] of [[cw, 250, 1], [cw, 278, 1], [cw, 330, -1], [ce, ce.length - 160, 1], [fw, 330, 1], [fe, 140, -1], [fe, 168, -1]]) farm(R, s, side);
  // the watch tower stands where the road from the bypass meets the country road
  { const p = along(ce.center, 13), v = ce.half_width + 4.5; out.lookout = { x: p.x, y: p.y + v }; out.yards.push({ x: p.x, y: p.y + v, a: 0, l: 5, t: 5 }); }
  // greenhouses in rows, their ends to the farm road
  for (const [R, s0, side, n, len] of [[fw, 392, -1, 7, 44], [fe, 236, 1, 6, 38]]) for (let i = 0; i < n; i++) { const p = along(R.center, s0 + i * 8.2), nx = -Math.sin(p.th) * side, ny = Math.cos(p.th) * side, w = R.half_width + 4 + len / 2; out.hot.push({ x: p.x + nx * w, y: p.y + ny * w, a: Math.atan2(ny, nx), l: len, w: 6 }); }
  for (const R of [fw, fe]) { const h = out.hot.filter((q) => (R === fw) === (q.x < 0)), m = h.length >> 1, n = h.length % 2 ? h[m] : { x: (h[m].x + h[m - 1].x) / 2, y: (h[m].y + h[m - 1].y) / 2, a: (h[m].a + h[m - 1].a) / 2, l: h[m].l }; out.yards.push({ x: n.x, y: n.y, a: n.a, l: n.l + 6, t: h.length * 8.2 + 3 }); const side = R === fw ? -1 : 1, p = along(R.center, (R === fw ? 392 : 236) - 4.1 + 8.2 * m); out.ways.push({ x: p.x - Math.sin(p.th) * side * R.half_width, y: p.y + Math.cos(p.th) * side * R.half_width, a: p.th, side, w: 3.4 }); }
  // the silos: a landmark that is seen from everywhere
  { const p = along(fe.center, 322), nx = Math.sin(p.th), ny = -Math.cos(p.th), d = fe.half_width + 25; out.silos = { x: p.x + nx * d, y: p.y + ny * d, a: p.th }; out.yards.push({ ...out.silos, l: 64, t: 47, paved: true }); for (const u of [-24, 22]) out.ways.push({ x: p.x + Math.cos(p.th) * u + nx * fe.half_width, y: p.y + Math.sin(p.th) * u + ny * fe.half_width, a: p.th, side: -1, w: 7 }); for (let k = 0; k < 5; k++) { const u = 17 + k * 2.7; if (r() < 0.75) out.cars.push({ x: p.x + Math.cos(p.th) * u + nx * (d - 8), y: p.y + Math.sin(p.th) * u + ny * (d - 8), z: YARD + 0.01, yaw: p.th + Math.PI / 2, kei: r() < 0.7 }); } }
  // the shrine: a gate at the road, a path, a small hall, big trees round it
  { const p = along(fw.center, 490), nx = -Math.sin(p.th), ny = Math.cos(p.th), at = (u, v) => [p.x + Math.cos(p.th) * u + nx * (fw.half_width + v), p.y + Math.sin(p.th) * u + ny * (fw.half_width + v)], c = at(0, 17.5); out.shrine = { x: at(0, 3.4)[0], y: at(0, 3.4)[1], hall: at(0, 27), a: p.th, side: 1 }; out.yards.push({ x: c[0], y: c[1], a: p.th, l: 30, t: 33 }); { const e = at(0, 0); out.ways.push({ x: e[0], y: e[1], a: p.th, side: 1, w: 2.6 }); } for (let k = 0; k < 54; k++) { const u = (r() - 0.5) * 31, v = 6 + 28 * r(); if (Math.abs(u) > 4.2 + (v > 22 ? 2.5 : 0) || v > 32) tree(...at(u, v), 3.2 + 4.5 * r(), 2.0 + 1.8 * r()); } }
}
/** Point and heading s metres along a polyline. */
export function along(P, s) { for (let i = 1; i < P.length; i++) { const dx = P[i][0] - P[i - 1][0], dy = P[i][1] - P[i - 1][1], l = Math.hypot(dx, dy); if (s <= l || i === P.length - 1) { const t = Math.min(1, s / l); return { x: P[i - 1][0] + dx * t, y: P[i - 1][1] + dy * t, th: Math.atan2(dy, dx) }; } s -= l; } return null; }
/** The lots as outlines, a little under the sidewalk so that no gap shows. */
export const pads = () => SHOPS.map((s) => ({ outer: [[s.x0, s.side * (EDGE - 0.3)], [s.x1, s.side * (EDGE - 0.3)], [s.x1, s.side * (EDGE + s.d)], [s.x0, s.side * (EDGE + s.d)]], holes: [] }));

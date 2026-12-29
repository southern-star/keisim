// The people in the streets of Ginza: where they walk, wait, cross and stand. No picture here (figures.js, gait.js): plan
// coordinates (x east, y north, yaw counter-clockwise), as in the traffic (web/src/traffic.js), which steps this and
// makes its cars stop for whoever is on the road. It has the face of web/src/pedestrians.js, whose walkers turn round at
// the end of every block. These go on: at each corner they choose a street, go round the corner or over the road (at the
// signals on their green, elsewhere when no car is coming) and walk along the next block, alone or side by side.
// Another town (omori/walk.js) brings its own list of streets: straight pieces that say what each side offers (sides), bends
// (a junction of two that is only walked round), corners laid by hand (turns), roads not to be crossed (closed), a place to
// visit and come back from (visits), people who stand and wait (idle), loops off the streets that people walk round (tours), the ways between two places (paths), and junctions with a phase of the
// signals for those on foot alone, who then cross in every direction at once (scrambles, who stands there at first and keeps coming back: gather).
import { CW, PED, pedSignal } from '../../../../src/pedestrians.js';

const TAU = Math.PI * 2, clamp = (x, a, b) => Math.max(a, Math.min(b, x)), wrap = (a) => a - TAU * Math.round(a / TAU);
/** People per metre of sidewalk, on one side of the street. */
const BUSY = { chuo: 0.12, miyuki: 0.06, kojunsha: 0.055, hanatsubaki: 0.05, namiki: 0.05, sony: 0.035, gobangai: 0.04, suzuran: 0.045, shigaraki: 0.03, mihara: 0.03 };
const WALK = [1.0, 1.42], TURN = 3.2, BODY = 0.27;                  // m/s, rad/s, m: half of what somebody takes up

/** How far from the middle of arm A the kerb is, t metres from its mouth on side e (gap: so much beyond it): that of the whole street or, with data.kerbs (how far they stand from it), the one that is there (data.verge: how near to the private land they may stand, < 0: on it, where a gutter and a free strip lie before the shops of a street without a pavement); a street widens towards its corners, and who waits at the usual width stands on the road. */
function kerbAt(S, data, A, t, e, gap = 0) {
  if (gap && data.kerbs) gap = data.kerbs; const B = e > 0 ? A.l : A.r, usual = gap && B.road ? B.kerb - (data.sides ? 0.45 : 0.7) : B.kerb + gap; if (!data.kerbs) return usual;
  for (let d = Math.max(1, B.kerb - 1.5); d < B.kerb + 6; d += 0.1) { const x = A.p[0] + A.u[0] * t + A.n[0] * d * e, y = A.p[1] + A.u[1] * t + A.n[1] * d * e; if (S.roadSd(x, y) < -gap) return d; if (gap && S.pubSd(x, y) < (data.verge ?? 0.45)) return d - 0.1; } return usual;
}

/** What the streets look like to somebody on foot: at every junction the arms (counter-clockwise), at every arm the strip
 *  to walk on to the left and to the right of somebody who leaves the junction there, and its zebra. */
export function footways(data, S) {
  const name = []; for (const k in data.streets) for (const i of data.streets[k]) name[i] = k;
  const strip = (R, e) => { const o = R.sides && R.sides[e]; if (o) { const q = o.lo === undefined ? sound(R, e) : { road: false }; return { ...q, ...o, off: !o.flow }; } return sound(R, e); };
  const sound = (R, e) => {      // from the middle of the road (from, if an island stands there; up to reach): the kerb, the wall and what lies between them for walking
    const a = R.center[0], c = R.center.at(-1), L = Math.hypot(c[0] - a[0], c[1] - a[1]), ux = (c[0] - a[0]) / L, uy = (c[1] - a[1]) / L, K = [], W = [], m = L < 18 ? L / 3 : 6;
    for (let s = m; s < L - m; s += 2) { let k = null, w = null; for (let q = R.from || 1; q < (R.reach || 16) && w === null; q += 0.1) { const x = a[0] + ux * s - uy * e * q, y = a[1] + uy * s + ux * e * q; if (k === null && S.roadSd(x, y) < 0) k = q; if (S.pubSd(x, y) < 0) w = q; } K.push(k ?? R.half_width); W.push(w ?? (k ?? R.half_width) + 3); }
    const mid = (l) => l.sort((p, q) => p - q)[l.length >> 1], kerb = mid(K), wall = mid(W), w = wall - kerb; return w >= 1.2 ? { kerb, wall, lo: kerb + Math.min(1.15, w * 0.32), hi: wall - 0.45, road: false } : { kerb, wall, lo: kerb - 0.72, hi: kerb - 0.40, road: true };
  };
  const strips = data.roads.map((R) => ({ 1: strip(R, 1), [-1]: strip(R, -1) })), nodes = new Map(data.junctions.map((j) => [j.id, { id: j.id, J: j, arms: [] }]));
  data.roads.forEach((R, i) => { const a = R.center[0], c = R.center.at(-1), L = Math.hypot(c[0] - a[0], c[1] - a[1]), u = [(c[0] - a[0]) / L, (c[1] - a[1]) / L], arm = (id, to, p, e) => { const d = [u[0] * e, u[1] * e], A = { node: nodes.get(id), to: nodes.get(to), road: i, dir: e, name: name[i], fence: R.sides ? !!R.fence : name[i] === 'chuo', p, u: d, n: [-d[1], d[0]], L, l: strips[i][e], r: strips[i][-e], th: Math.atan2(d[1], d[0]), z: -1 }; nodes.get(id).arms.push(A); return A; }; const A = arm(R.a, R.b, a, 1), B = arm(R.b, R.a, c, -1); A.back = B; B.back = A; });
  for (const N of nodes.values()) { N.arms.sort((a, b) => a.th - b.th); N.arms.forEach((A, k) => { A.k = k; if (N.J.bend) A.closed = true; }); }
  // the zebras at the signals: [pts: kerb to kerb, width, the phase of the cars that run along it]
  const [lo, hi] = data.sides ? [-4, 9] : [-1, 6], zebras = [], seen = new Set(), C = data.crosswalks.map((p) => [0, 1].map((k) => p.reduce((s, q) => s + q[k], 0) / 4));
  C.forEach((_, i) => { if (seen.has(i)) return; const g = [i], st = [i]; seen.add(i); while (st.length) { const a = C[st.pop()]; C.forEach((b, j) => { if (!seen.has(j) && Math.hypot(a[0] - b[0], a[1] - b[1]) < 1.5) { seen.add(j); g.push(j); st.push(j); } }); }
    const m = [0, 1].map((k) => g.reduce((s, j) => s + C[j][k], 0) / g.length); let best = null; for (const N of nodes.values()) if (N.J.signalized || (data.sides && !N.J.bend)) for (const A of N.arms) { const dx = m[0] - A.p[0], dy = m[1] - A.p[1], t = dx * A.u[0] + dy * A.u[1], o = Math.abs(dx * A.n[0] + dy * A.n[1]); if (t > lo && t < hi && o < 2 && (!best || o < best.o)) best = { A, t, o }; }
    if (!best) return; const { A, t } = best, J = A.node.J; if (!J.signalized) { A.zt = t; return; } const head = data.signals.filter((h) => h.junction === J.id).map((h) => [Math.abs(Math.cos(h.yaw) * A.u[0] + Math.sin(h.yaw) * A.u[1]), h.phase]).sort((a, b) => b[0] - a[0])[0], at = (d) => [A.p[0] + A.u[0] * t + A.n[0] * d, A.p[1] + A.u[1] * t + A.n[1] * d], l = kerbAt(S, data, A, t, 1), r = kerbAt(S, data, A, t, -1), pts = [at(l), at(-r)], width = l + r;
    A.z = zebras.length; A.zt = t; zebras.push({ A, J, pts, width, dir: [(pts[1][0] - pts[0][0]) / width, (pts[1][1] - pts[0][1]) / width], phase: head && head[1] > 1 ? 0 : 1 - (head ? head[1] : 0) /* over a street that has the third phase to itself: with the first */, junction: J.id }); });
  // scrambles: [{node, over: [{road, rows}], jumps: [{a, b (corners, by the road on whose left they lie), rows}], shut: [roads]}], rows: from kerb to kerb side by side over the width of the stripes, [[x, y] left or at a, [x, y] right or at b]
  for (const q of data.scrambles || []) {
    const N = nodes.get(q.node), J = N.J, m = N.arms.length, k = (road) => N.arms.findIndex((A) => A.road === road), zebra = (A, pts) => { const width = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]); A.z = zebras.length; zebras.push({ A, J, pts, width, dir: [(pts[1][0] - pts[0][0]) / width, (pts[1][1] - pts[0][1]) / width], phase: J.phases - 1, junction: J.id }); };
    for (const o of q.over) { const A = N.arms[k(o.road)]; A.zt = 0; A.rows = o.rows; zebra(A, o.rows[o.rows.length >> 1]); } for (const r of q.shut) N.arms[k(r)].closed = true;
    N.links = N.arms.map((_, c) => [{ to: (c + 1) % m, X: N.arms[(c + 1) % m], from: 1 }, { to: (c + m - 1) % m, X: N.arms[c], from: 0 }].filter((l) => !l.X.closed));
    for (const o of q.jumps) { const X = { road: -1, u: [0, 0], rows: o.rows, l: {}, r: {} }, a = k(o.a), b = k(o.b); zebra(X, o.rows[o.rows.length >> 1]); N.links[a].push({ to: b, X, from: 0 }); N.links[b].push({ to: a, X, from: 1 }); }
  }
  if (data.sides) { for (const N of nodes.values()) for (const A of N.arms) if (A.zt === undefined && A.l.kerb + A.r.kerb > (data.wide ?? 7)) A.closed = true; for (const [n, i] of data.closed) nodes.get(n).arms.find((A) => A.road === i).closed = true; for (const q of data.turns) { const N = nodes.get(q.node); (N.laid ||= {})[N.arms.find((A) => A.road === q.left).k] = q.pts; } for (const q of data.over) nodes.get(q.node).arms.find((A) => A.road === q.road).ends = q.ends; }
  // where the lanes run over them: [lane, zebra, from, to, across from, to]
  const lanes = []; for (const L of data.lane_graph.lanes) zebras.forEach((z, ci) => { if (L.road !== z.A.road) return; let s = 0; for (let i = 1; i < L.pts.length; i++) { const a = L.pts[i - 1], b = L.pts[i], l = Math.hypot(b[0] - a[0], b[1] - a[1]), na = (a[0] - z.pts[0][0]) * z.A.u[0] + (a[1] - z.pts[0][1]) * z.A.u[1], nb = (b[0] - z.pts[0][0]) * z.A.u[0] + (b[1] - z.pts[0][1]) * z.A.u[1]; if (na * nb <= 0 && na !== nb) { const k = na / (na - nb), x = a[0] + (b[0] - a[0]) * k, y = a[1] + (b[1] - a[1]) * k, u = (x - z.pts[0][0]) * z.dir[0] + (y - z.pts[0][1]) * z.dir[1], c = s + l * k; lanes.push([L.id, ci, Math.max(0, c - 1.6), c + 1.6, u - 1.5, u + 1.5]); } s += l; } });
  return { nodes, zebras, lanes, strips, name };
}

/** posts: [x, y, r] of what stands on the sidewalks. busy: how many people, 1 = an evening in the week. */
export function crowd(data, S, { seed = 1, busy = 1, posts = [], over = 1 } = {}) {
  let st = 1; const rnd = () => ((st = (st * 1664525 + 1013904223) >>> 0) / 4294967296), uni = (a, b) => a + (b - a) * rnd(), W = footways(data, S), { nodes, zebras } = W, people = [], exits = [...nodes.values()].filter((N) => N.arms.length === 1);
  const stats = { crossed: 0, redStarts: 0, lateStarts: 0, unfinished: 0, retreats: 0, midStarts: 0, egoStarts: 0, corners: 0, stops: 0 }; let cwT = null, cwCache = new Map(), clock = 0;
  const cells = new Map(), key = (x, y) => Math.floor(x / 2.5) * 8192 + Math.floor(y / 2.5), fixed = new Map(); for (const q of posts) for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) { const k = key(q[0] + i * 2.5, q[1] + j * 2.5); if (!fixed.has(k)) fixed.set(k, []); if (!fixed.get(k).includes(q)) fixed.get(k).push(q); }

  // ------------------------------------------------------------------ places
  const across = (B, f) => B.lo + (B.hi - B.lo) * f, on = (A, t, d) => [A.p[0] + A.u[0] * t + A.n[0] * d, A.p[1] + A.u[1] * t + A.n[1] * d];
  /** Corner c of a junction lies between arm c (its left side) and arm c + 1 (its right side); f: 0 at the kerb, 1 at the walls. */
  function corner(N, c, f) {
    const P = N.laid && N.laid[c]; if (P) return [0, 1].map((k) => P[0][k] + (P[1][k] - P[0][k]) * f);
    const m = N.arms.length; if (m === 1) { const A = N.arms[0]; return on(A, 3.5, c ? -across(A.r, f) : across(A.l, f)); } const A = N.arms[c], B = N.arms[(c + 1) % m], a = on(A, 0, across(A.l, f)), b = on(B, 0, -across(B.r, f)), x = A.u[0] * B.u[1] - A.u[1] * B.u[0];
    const t = ((b[0] - a[0]) * B.u[1] - (b[1] - a[1]) * B.u[0]) / x, q = Math.abs(x) < 0.35 ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : [a[0] + A.u[0] * t, a[1] + A.u[1] * t];
    if (data.sides) { const w = data.paths.snap(q, m > 1 && !N.arms[c].l.road && !N.arms[(c + 1) % m].r.road); return data.hug ? ashore(N, c, f, w) : w; }
    for (let i = 0; i < 6; i++) { const w = S.pubSd(...q); if (w >= 0.55) break; const g = S.grad(S.pub, ...q); q[0] += g[0] * (0.6 - w); q[1] += g[1] * (0.6 - w); } return q;      // clear of a bevelled house corner
  }
  /** With data.hug: where two streets meet at an acute angle or a corner is cut off, that place lies on the carriageway. The nearest one on the
   *  pavement between the two arms instead, a narrow one if there is no other (none within 18 m: as it is). */
  function ashore(N, c, f, q) {
    if (S.roadSd(...q) < -0.5) return q; const J = N.J.pos, m = N.arms.length, th = (u) => Math.atan2(u[1], u[0]), turn = (a) => ((a % TAU) + TAU) % TAU, a0 = th(N.arms[c].u), wide = turn(th(N.arms[(c + 1) % m].u) - a0) || TAU, key = `${c}:${Math.round(f * 4)}`, had = (N.dry = N.dry || new Map());
    if (!had.has(key)) { let best = null; for (const [k, wall] of [[0.6 + 0.5 * f, 0.55], [0.25, 0.35]]) for (let r = 0.4; r < 18 && !best; r += 0.4) for (let i = 0, n = Math.ceil(r * 8); i < n; i++) { const a = TAU * i / n, x = q[0] + Math.cos(a) * r, y = q[1] + Math.sin(a) * r; if (turn(th([x - J[0], y - J[1]]) - a0) < wide && S.roadSd(x, y) < -k && S.pubSd(x, y) >= wall) { best = [x, y]; break; } } had.set(key, best); } return had.get(key) ? [...had.get(key)] : q;
  }
  /** The two ends of a way over arm A of N, near its mouth: from its left side to its right side. */
  function over2(N, A, f, j) {
    if (A.ends) return A.ends.map((q) => [q[0] + A.u[0] * j * q[2], q[1] + A.u[1] * j * q[2]]);
    const m = N.arms.length, side = (e) => { const c = corner(N, e > 0 ? A.k : (A.k + m - 1) % m, f), t = A.zt !== undefined ? A.zt + j : Math.max(0.2, (c[0] - A.p[0]) * A.u[0] + (c[1] - A.p[1]) * A.u[1]); return on(A, t, e * kerbAt(S, data, A, t, e, 0.45)); }; return [side(1), side(-1)];
  }

  // ------------------------------------------------------------------ the way
  /** p stands at corner c of N (or came to the end of the quarter): which way now? The legs go to everybody of the group. */
  function decide(p, ego) {
    const N = p.node, m = N.arms.length; stats.corners++;
    if (m === 1) {      // out of the quarter: somebody else comes in at another end, unless the car could see it
      const A = N.arms[0], away = (q) => !ego || Math.hypot(q[0] - ego.x, q[1] - ego.y) > 75; let c = p.c; if (away([p.x, p.y])) { const E = exits.filter((e) => e !== N && away(e.arms[0].p)); if (E.length) { let e = E[Math.floor(rnd() * E.length)]; if (data.exits) { let r = rnd() * E.reduce((s, q) => s + data.exits[q.id], 0); e = E.find((q) => (r -= data.exits[q.id]) <= 0) || e; } c = rnd() < 0.5 ? 0 : 1; if ((c === 0 ? e.arms[0].l : e.arms[0].r).off) c = 1 - c; for (const q of p.group) { const [x, y] = corner(e, c, q.f); Object.assign(q, { x, y, x0: x, y0: y, node: e, c, way: [], jump: true, hop: clock, ...(q.mode === PED.WAIT ? { mode: PED.WALK, cw: -1 } : {}) }); q.yaw = q.yaw0 = e.arms[0].th; } leave(p, e.arms[0], c === 0 ? 1 : -1); return lay(p.group); } }
      leave(p, A, c === 0 ? 1 : -1); return lay(p.group);
    }
    if (data.sides) return choose(p);
    // the arm they came by is p.from; straight on is the most likely, busy streets more than quiet ones
    const from = p.from && p.from.node === N ? p.from : null, w = N.arms.map((A) => (A === from ? 0 : (BUSY[A.name] + 0.02) * (from && Math.cos(A.th - from.th) < -0.7 ? 3 : 1))); let r = rnd() * w.reduce((a, b) => a + b, 0), k = 0; while (k < m - 1 && (r -= w[k]) > 0) k++; if (w[k] === 0) k = (k + 1) % m;
    // on its left or its right: fewer roads to cross; ccw the arms c + 1 .. are crossed, cw the arms c, c - 1 ..
    const ways = [1, -1].flatMap((e) => { const to = e > 0 ? k : (k + m - 1) % m, a = (to - p.c + m) % m, b = (p.c - to + m) % m; return [{ e, n: a, ccw: true }, { e, n: b, ccw: false }]; }).sort((a, b) => a.n - b.n), y = ways[rnd() < 0.82 ? 0 : 1], A = N.arms[k]; cross(p, y);
    leave(p, A, y.e);
  }
  /** Over y.n arms, one after the other, to the corner from which the way goes on. */
  function cross(p, y) {
    const N = p.node, m = N.arms.length; for (let i = 0; i < y.n; i++) { const X = N.arms[y.ccw ? (p.c + 1 + i) % m : (p.c - i + m) % m], j = uni(-0.9, 0.9); for (const q of p.group) { const e = over2(N, X, q.f, j + q.side * 0.35), [a, b] = y.ccw ? [e[1], e[0]] : e; q.way.push({ k: 'kerb', x: a[0], y: a[1], X, from: y.ccw ? 1 : 0, to: b, back: rnd() * 0.5 }, { k: 'cross', x: b[0], y: b[1], X }); } }
  }
  /** At a scramble: the fewest ways over the road from corner a to corner b, or null. */
  function hops(N, a, b) { const via = new Map([[a, null]]), Q = [a]; while (Q.length && !via.has(b)) { const c = Q.shift(); for (const l of N.links[c]) if (!via.has(l.to)) { via.set(l.to, { ...l, c }); Q.push(l.to); } } if (!via.has(b)) return null; const out = []; for (let v = via.get(b); v; v = via.get(v.c)) out.unshift(v); return out; }
  /** Over them, somewhere between the edges of the stripes. */
  function rush(p, list) { for (const { X, from } of list) { const j = uni(-0.85, 0.85), R = X.rows; for (const q of p.group) { const t = R && clamp((j + 1) / 2 * (R.length - 1) + q.side, 0, R.length - 1.001), i = Math.floor(t || 0), e = R ? [0, 1].map((o) => [0, 1].map((v) => R[i][o][v] + (R[i + 1][o][v] - R[i][o][v]) * (t - i))) : over2(p.node, X, q.f, j + q.side * 0.35), [a, b] = from ? [e[1], e[0]] : e; q.way.push({ k: 'kerb', x: a[0], y: a[1], X, from, to: b, back: rnd() * (R ? 1.3 : 0.5) }, { k: 'cross', x: b[0], y: b[1], X }); } } }
  /** With data.hug nobody stops for a rest on the carriageway (0): where a pavement ends they turn back at once. */
  const dry = (p) => (data.hug && S.roadSd(p.x, p.y) > -0.1 ? 0 : 1);
  /** The same where every side says how many walk there: the busier the likelier, straight on more than round a corner, back only if there is no other way. */
  function choose(p) {
    const N = p.node, m = N.arms.length, from = p.from && p.from.node === N ? p.from : null, all = []; let sum = 0;
    // who belongs to a scramble goes one block, stops there for a while, and comes back over it
    if (p.home !== undefined && p.home !== N.J.id && from && rnd() < 0.85) { const e = p.c === from.k ? 1 : -1, B = e > 0 ? from.l : from.r; leave(p, from, e); lay(p.group); const T = uni(3, 30); for (const q of p.group) rest(q, T * uni(0.95, 1.05) * dry(q), B, from, e); return; } if (p.home === N.J.id) p.eager = true;
    // where the street grows quiet most of them have arrived: they stop, and go back
    if (N.J.bend && from) { const B = p.c === from.k ? from.l : from.r, A = N.arms[1 - from.k], O = p.c === from.k ? A.r : A.l; if (O.off || rnd() > O.flow / B.flow + 0.1) { leave(p, from, p.c === from.k ? 1 : -1); lay(p.group); const T = uni(4, 26); for (const q of p.group) rest(q, T * uni(0.95, 1.05) * dry(q), B, from, p.c === from.k ? 1 : -1); return; } }
    if (N.links) { N.arms.forEach((A, k) => { for (const e of [1, -1]) { const B = e > 0 ? A.l : A.r; if (B.off) continue; const list = hops(N, p.c, e > 0 ? k : (k + m - 1) % m); if (!list || p.eager && !list.length) continue; const w = (B.flow + 0.004) * (A === from ? 0.02 : from && Math.cos(A.th - from.th) < -0.7 ? 2 : 1) * 0.8 ** list.length; sum += w; all.push({ A, e, list, w }); } }); p.eager = false; let r = rnd() * sum, y = all[0]; for (const q of all) { y = q; if ((r -= q.w) <= 0) break; } rush(p, y.list); leave(p, y.A, y.e); lay(p.group); return; }
    N.arms.forEach((A, k) => { for (const e of [1, -1]) { const B = e > 0 ? A.l : A.r; if (B.off) continue; const to = e > 0 ? k : (k + m - 1) % m; for (const ccw of [true, false]) { const n = ccw ? (to - p.c + m) % m : (p.c - to + m) % m; if (n === 0 && !ccw) continue; let free = true; for (let i = 0; i < n; i++) if (N.arms[ccw ? (p.c + 1 + i) % m : (p.c - i + m) % m].closed) free = false; if (!free) continue; const w = (B.flow + 0.004) * (A === from ? 0.02 : from && Math.cos(A.th - from.th) < -0.7 ? 3 : 1) * 0.4 ** n; sum += w; all.push({ A, e, n, ccw, w }); } } });
    let r = rnd() * sum, y = all[0]; for (const q of all) { y = q; if ((r -= q.w) <= 0) break; } cross(p, y); leave(p, y.A, y.e); lay(p.group);
  }
  /** Along arm A on its left (e 1) or right (-1) to the next junction. */
  function leave(p, A, e) {
    const N = A.to, B = A.back, m = N.arms.length, c = m === 1 ? (e > 0 ? 1 : 0) : e > 0 ? (B.k + m - 1) % m : B.k;      // what was left is right when seen from there
    for (const q of p.group) { const [x, y] = corner(N, c, q.f); q.way.push({ k: 'on', x, y, A, e, N, c }); }
  }
  /** Fill in how to walk from one place of their way to the next (lanes, hedges and corners between them). */
  function lay(g) {
    if (data.paths) for (const p of g) { let at = [p.x, p.y]; const out = []; for (const w of p.way) { if (w.via) continue; if (w.k !== 'cross' && !(p.mode === PED.WAIT && w === p.way[0])) { /* (who waits at a kerb while the first of the group goes on stays there) */ const B = w.A ? (w.e > 0 ? w.A.l : w.A.r) : null, l = data.paths.way(at, [w.x, w.y], B ? across(B, p.f) - B.kerb : 1.2); w.leg = {}; for (let i = 0; i + 1 < l.length; i++) out.push({ ...w, k: w.k === 'on' ? 'on' : 'via', x: l[i][0], y: l[i][1], via: true }); } out.push(w); at = [w.x, w.y]; } p.way = out; }
  }
  const next = (p, ego) => { const w = p.way.shift(); if (w && w.k === 'on' && !w.via) { p.node = w.N; p.c = w.c; p.from = w.A.back; } if (!p.way.length) { if (p === p.group[0]) decide(p, ego); else { p.lost = 0; join(p); } } };
  /** Somebody of a group whose way has run out before the first one's: after them. */
  const join = (p) => { const a = p.group[0], h = a.way.find((w) => !w.via); if (h && h.X && h.X.rows && Math.hypot(h.x - p.x, h.y - p.y) > 6) { p.rest = 1; p.face = Math.atan2(a.y - p.y, a.x - p.x); p.way = [{ k: 'near', x: p.x, y: p.y }]; /* over the scramble before the others: wait there */ return; } if (a.way.length) p.way = a.way.filter((w) => !w.via).map((w) => { if (w.k !== 'on') return { ...w }; const [x, y] = corner(w.N, w.c, p.f); return { ...w, x, y }; }), lay([p]); else p.way = [{ k: 'near', x: a.x, y: a.y }]; };

  // ------------------------------------------------------------------ the zebras at the signals (as in web/src/pedestrians.js)
  function pace(p, z, t, react) {
    const [sig, left, r] = pedSignal(z.J, z.phase, t); if (p.held) return null; if (sig === 1) { if (react && r < p.react) return null; const need = z.width / Math.max(left - 1, 0.1); return need <= CW.SPEED_MAX ? Math.max(need, 1.0) : null; } return sig === 2 && p.late ? CW.SPEED_MAX : null;
  }
  function onZebras(t) {
    if (cwT === t) return cwCache; const out = new Map();
    for (const p of people) { if (p.cw < 0 || p.mode === PED.WALK) continue; const z = zebras[p.cw], sgn = p.cwFrom === 0 ? 1 : -1; let u, v; if (p.mode === PED.CROSS) { u = (p.x - z.pts[0][0]) * z.dir[0] + (p.y - z.pts[0][1]) * z.dir[1]; v = p.vel; } else { v = pace(p, z, t); if (v === null) continue; u = sgn > 0 ? 0 : z.width; } if (!out.has(p.cw)) out.set(p.cw, []); out.get(p.cw).push([u, sgn, Math.max(v, 1)]); }
    cwT = t; cwCache = out; return out;
  }
  function blocked(ci, u0, u1, t, horizon = CW.REACH) { const a = onZebras(t).get(ci); return !!a && a.some(([u, sgn, v]) => (sgn > 0 ? u <= u1 + CW.PAST && u0 - u <= horizon * v : u >= u0 - CW.PAST && u - u1 <= horizon * v)); }
  /** How fast the cars gain or lose speed (m/s2), by their place in the list: somebody on foot sees a car give way, and set off. */
  const gain = [], was = [], bend = [], went = []; function watch(veh, dt) { veh.forEach((q, i) => { if (data.wary) { const t = Math.atan2(Math.sin(q[2] - (went[i] ?? q[2])), Math.cos(q[2] - (went[i] ?? q[2]))) / dt; bend[i] = Math.abs(t) > 1.5 ? 0 : (bend[i] || 0) + (t - (bend[i] || 0)) * 0.2; went[i] = q[2]; } const a = (q[3] - (was[i] ?? q[3])) / dt; gain[i] = Math.abs(a) > 12 ? 0 : (gain[i] || 0) + (a - (gain[i] || 0)) * 0.35; was[i] = q[3]; }); }
  /** Will a car come over the way from a to b within the next seconds? Cars that stand well before it, or are about to, do not count. */
  function clear(a, b, veh, secs = 3.6) {
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, half = Math.hypot(b[0] - a[0], b[1] - a[1]) / 2; for (const q of veh) { const dx = mx - q[0], dy = my - q[1], d = Math.hypot(dx, dy); if (d > 55) continue; const c = Math.cos(q[2]), s = Math.sin(q[2]), along = dx * c + dy * s, off = Math.abs(-dx * s + dy * c), g = gain[veh.indexOf(q)] || 0, room = along - q[4] / 2; if (q[3] < 0.6 && g > 0.15 && room > -1 && room < 9 && off < half + 1) return false; if (q[3] < (data.sides ? 1.2 : 2.8) && g < -0.5 && room > 1.6 + q[3] * q[3] / Math.min(4, -2 * g)) continue; if (q[3] < 0.25) { let on = false; for (let k = 0; k <= 6 && !on; k++) { const x = a[0] + (b[0] - a[0]) * k / 6 - q[0], y = a[1] + (b[1] - a[1]) * k / 6 - q[1]; on = Math.abs(-x * s + y * c) < q[5] / 2 + 0.45 && x * c + y * s > -q[4] / 2 - 0.45 && x * c + y * s < q[4] / 2 + 0.9; } if (on) return false; continue; } if (d < half + 3.4) return false; if (along < -4) continue; const near = d < 17; if (off > half + 2.5 && !near) continue; if (along < 11 && near || along / Math.max(q[3], 1.5) < secs + half / 1.2) return false; } return true;
  }

  /** Before a car that stands in the way: how far aside is there room to go over, rather behind it than before it? */
  function aside(p, w, veh) {
    const L = Math.hypot(w.to[0] - p.x, w.to[1] - p.y) || 1, u = [-(w.to[1] - p.y) / L, (w.to[0] - p.x) / L], on = veh.find((q) => { if (q[3] > 0.25) return false; const c = Math.cos(q[2]), s = Math.sin(q[2]); for (let k = 0; k <= 8; k++) { const x = p.x + (w.to[0] - p.x) * k / 8 - q[0], y = p.y + (w.to[1] - p.y) * k / 8 - q[1]; if (Math.abs(-x * s + y * c) < q[5] / 2 + 0.45 && Math.abs(x * c + y * s) < q[4] / 2 + 0.9) return true; } return false; }); if (!on) return null;
    let best = null; for (let k = -12; k <= 12; k++) { const s = [u[0] * k / 2, u[1] * k / 2], front = s[0] * Math.cos(on[2]) + s[1] * Math.sin(on[2]) > 0, c = Math.abs(k) / 2 + (front ? 1.5 : 0); if (k && (!best || c < best.c) && clear([p.x + s[0], p.y + s[1]], [w.to[0] + s[0], w.to[1] + s[1]], veh)) best = { c, s }; } return best && best.s;
  }

  // ------------------------------------------------------------------ somebody
  function person(id, group) { const h = uni(1.50, 1.82); return { id, x: 0, y: 0, x0: 0, y0: 0, yaw: 0, yaw0: 0, vel: 0, phase: uni(0, TAU), phase0: 0, height: h, speed: uni(...WALK), f: rnd(), side: 0, group, node: null, c: 0, from: null, way: [], mode: PED.WALK, cw: -1, cwFrom: 0, react: uni(0.3, 1.8), late: rnd() < 0.1, held: false, wait: 0, c0: [0, 0], c1: [0, 0], rest: 0, face: 0, stall: 0, cool: uni(3, 60), jump: true, look: rnd(), stand: 0 }; }
  function reset(ego = null) {
    st = (seed * 2246822519) >>> 0 || 1; people.length = 0; cwT = null; clock = 0; for (const k in stats) stats[k] = 0; let id = 0;
    data.roads.forEach((R, i) => { for (const side of [1, -1]) { let left = R.length * (R.sides ? R.sides[side].flow : BUSY[W.name[i]]) * busy + rnd(); while (left >= 1) {
      const N = nodes.get(rnd() < 0.5 ? R.a : R.b), A = N.arms.find((q) => q.road === i), e = R.sides ? side * A.dir : side, n = Math.min(Math.floor(left), rnd() < 0.62 ? 1 : rnd() < 0.8 ? 2 : 3), group = [], t = uni(2, Math.max(3, A.L - 2)), B = e > 0 ? A.l : A.r, f0 = rnd(), step = Math.min(0.62 / Math.max(0.1, B.hi - B.lo), 1 / n); left -= n;
      for (let k = 0; k < n; k++) { const p = person(id++, group); p.side = n > 1 ? k - (n - 1) / 2 : 0; p.f = n > 1 ? clamp(f0, (n - 1) / 2 * step, 1 - (n - 1) / 2 * step) + p.side * step : f0; group.push(p); const [x, y] = on(A, clamp(t + (B.road ? k * 0.9 : uni(-0.15, 0.15)), 1, A.L - 1), e * across(B, p.f)); p.x = p.x0 = x; p.y = p.y0 = y; p.yaw = p.yaw0 = A.th; people.push(p); }
      const v = Math.min(...group.map((p) => p.speed)); for (const p of group) p.speed = v * uni(0.98, 1.02); leave(group[0], A, e); lay(group); if (rnd() < 0.16) for (const p of group) rest(p, uni(5, 40), B, A, e); } } });
    if (data.sides) {
      for (const V of data.visits) { const R = data.roads[V.road], N = nodes.get(R.a), A = N.arms.find((q) => q.road === V.road), go = V.side > 0 ? A : A.back; let left = Math.round(V.first * busy); while (left > 0) { const n = Math.min(left, rnd() < 0.55 ? 1 : 2), g = []; left -= n; for (let k = 0; k < n; k++) { const p = person(id++, g); p.side = n > 1 ? k - 0.5 : 0; g.push(p); people.push(p); } const e = rnd() < 0.5 ? 1 : -1; leave(g[0], e > 0 ? go : go.back, e * V.side * go.dir); visit(g, V, true); } }
      for (const [id0, many] of data.gather || []) { const N = nodes.get(id0), at = N.links.map((l, c) => (l.length ? c : -1)).filter((c) => c >= 0); let left = Math.round(many * busy); while (left > 0) { const n = Math.min(left, rnd() < 0.6 ? 1 : 2), g = [], c = at[Math.floor(rnd() * at.length)]; left -= n; for (let k = 0; k < n; k++) { const p = person(id++, g); p.side = n > 1 ? k - 0.5 : 0; g.push(p); people.push(p); const [x, y] = corner(N, c, p.f); Object.assign(p, { x, y, x0: x, y0: y, node: N, c, yaw: uni(0, TAU), home: id0 }); } g[0].eager = true; choose(g[0]); } }
      for (const [x, y, face, n] of data.idle) { const g = [], a0 = uni(0, TAU); for (let k = 0; k < n; k++) { const p = person(id++, g), a = a0 + TAU * k / n, r = n > 1 ? 0.42 + 0.06 * n : 0; g.push(p); p.x = p.x0 = x + r * Math.cos(a); p.y = p.y0 = y + r * Math.sin(a); p.yaw = p.yaw0 = p.face = n > 1 ? a + Math.PI + (p.look - 0.5) * 0.7 : face + (p.look - 0.5) * 0.5; p.rest = Infinity; p.idle = true; p.way = [{ k: 'near', x: p.x, y: p.y }]; people.push(p); } }
      for (const T of data.tours || []) { const n = Math.round(T.n * busy); for (let k = 0; k < n; k++) { const p = person(id++, []); p.group.push(p); p.idle = true; p.tour = T; p.s = (k + uni(0, 0.7)) / n * T.L; p.speed = T.speed; p.way = [{ k: 'near', x: 0, y: 0 }]; stroll(p, 0); people.push(p); } }
    }
    for (let i = 0; i < 40; i++) step(0.1, 0, [], null, true); for (const p of people) { p.x0 = p.x; p.y0 = p.y; p.yaw0 = p.yaw; p.phase0 = p.phase; p.jump = true; }
  }
  /** Round and round a loop off the streets (data.tours: { pts a step apart, step, L, n, speed }), all on it equally fast; nobody has to give way there. */
  function stroll(p, dt) {
    const T = p.tour, n = T.pts.length, at = (s) => { const u = (s / T.step) % n, i = Math.floor(u), a = T.pts[i], b = T.pts[(i + 1) % n]; return [a[0] + (b[0] - a[0]) * (u - i), a[1] + (b[1] - a[1]) * (u - i)]; }; p.s = (p.s + p.speed * dt) % T.L; const [x, y] = at(p.s), [u, v] = at(p.s + 0.5);
    p.x = x; p.y = y; p.yaw = Math.atan2(v - y, u - x); p.vel = p.speed; p.phase += p.speed * dt * TAU / stride(p);
  }
  /** Stand for a while: before a window, or round in a small group. */
  function rest(p, secs, B, A, e) {
    stats.stops++; p.rest = secs; if (p.group.length > 1) { const g = p.group, mx = g.reduce((s, q) => s + q.x, 0) / g.length, my = g.reduce((s, q) => s + q.y, 0) / g.length; p.face = Math.atan2(my - p.y, mx - p.x) + (p.look - 0.5) * 0.5; } else p.face = Math.atan2(A.n[1] * e, A.n[0] * e) + (rnd() < 0.7 ? 0 : Math.PI) + (p.look - 0.5) * 0.8;
  }

  // ------------------------------------------------------------------ to the islands of a bus terminal and back
  /** Over the zebra to a free place, a while there, and back to the way they were on. there: they are standing there already. */
  function visit(g, V, there = false) {
    const free = V.spots.filter((q) => !people.some((p) => p.spot === q)); if (free.length < g.length) return false; const i = Math.floor(rnd() * (free.length - g.length + 1)), T = uni(...V.stay) * (there ? rnd() : 1), at = (P, j) => [P[0] + V.u[0] * j, P[1] + V.u[1] * j], X = { z: -1, l: {}, r: {} };
    g.forEach((p, k) => { const s = p.spot = free[i + k], j = uni(-0.8, 0.8) + p.side * 0.5, a = at(V.a, j), b = at(V.b, j), c = at(V.b, j + uni(-0.4, 0.4)), d = at(V.a, j + uni(-0.4, 0.4)), face = s[2] + (p.look - 0.5) * 1.6, back = [{ k: 'kerb', x: c[0], y: c[1], X, from: 1, to: d, back: 0 }, { k: 'cross', x: d[0], y: d[1], X, home: true }];
      if (there) { p.x = p.x0 = s[0]; p.y = p.y0 = s[1]; p.yaw = p.yaw0 = p.face = face; p.rest = T; p.way.unshift(...back); } else p.way.unshift({ k: 'kerb', x: a[0], y: a[1], X, from: 0, to: b, back: rnd() * 0.5 }, { k: 'cross', x: b[0], y: b[1], X }, { k: 'stay', x: s[0], y: s[1], face, secs: T + rnd() }, ...back); }); lay(g); stats.visits = (stats.visits || 0) + 1; return true;
  }

  // ------------------------------------------------------------------ one step of 0.05 s
  function step(dt, t = 0, veh = [], ego = null, quiet = false) {
    clock += dt; cells.clear(); for (const p of people) { const k = key(p.x, p.y); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(p); }
    watch(veh, dt); const fast = veh.filter((q) => q[3] > 1), eu = ego && [Math.cos(ego.yaw), Math.sin(ego.yaw)];
    for (const p of people) {
      p.x0 = p.x; p.y0 = p.y; p.yaw0 = p.yaw; p.phase0 = p.phase; p.jump = p.hop === clock; p.cool -= dt; if (p.tour) { stroll(p, dt); continue; } const w = p.way[0]; if (!w) { next(p, ego); continue; }
      let goal = p.speed, dx = w.x - p.x, dy = w.y - p.y, d = Math.hypot(dx, dy), head = d > 1e-3 ? Math.atan2(dy, dx) : p.yaw;
      if (p.rest > 0) { p.rest -= dt; goal = 0; head = p.face; if (w.k === 'on' && p.group[0].rest <= 0 && p.group.length > 1) p.rest = 0; }
      else if (p.mode === PED.WAIT) {      // at the kerb
        const a = p.group[0], z = p.cw >= 0 ? zebras[p.cw] : null; p.wait += dt; head = Math.atan2(w.to[1] - p.y, w.to[0] - p.x); p.held = false;
        if (z) for (const q of fast) { if (Math.hypot(q[0] - z.J.pos[0], q[1] - z.J.pos[1]) > z.J.radius + CW.HELD_REACH) continue; const n = data.wary ? 6 : 3, h = data.wary ? (bend[veh.indexOf(q)] || 0) / 2 : 0; /* with data.wary (s): they look so far ahead, and along the bend a turning car is in */ for (let k = 0; k <= n && !p.held; k++) { const u = (data.wary || CW.HELD[0]) * k / n, x = q[0] + Math.cos(q[2] + h * u) * q[3] * u, y = q[1] + Math.sin(q[2] + h * u) * q[3] * u, s = clamp((x - z.pts[0][0]) * z.dir[0] + (y - z.pts[0][1]) * z.dir[1], 0, z.width); if (Math.hypot(x - z.pts[0][0] - z.dir[0] * s, y - z.pts[0][1] - z.dir[1] * s) < CW.HELD[1]) p.held = true; } }
        const v = z ? pace(p, z, t, true) : (a === p || a.mode !== PED.WAIT) && p.wait > 0.35 && (quiet || clear([p.x, p.y], w.to, veh)) ? p.speed * 1.06 : null; goal = 0;
        if (v !== null) { p.mode = PED.CROSS; p.way.shift(); p.c0 = [p.x, p.y]; p.c1 = w.to; p.hurry = clamp(Math.max(v, p.speed), 1, CW.SPEED_MAX); p.stall = 0; if (z) { const s = pedSignal(z.J, z.phase, t)[0]; if (s === 0) stats.redStarts++; else if (s === 2) stats.lateStarts++; } goal = p.hurry; }
        else if (d > 0.35) { goal = Math.min(0.8, d); head = Math.atan2(dy, dx); }
        else if (data.sides && !z && p.wait > 2 + 2 * p.look) { const s = aside(p, w, veh); p.wait = 0; if (s) { const n = p.way[1]; w.x += s[0]; w.y += s[1]; w.to = [w.to[0] + s[0], w.to[1] + s[1]]; n.x += s[0]; n.y += s[1]; } }
      } else if (p.mode === PED.CROSS) {
        goal = p.hurry; const z = p.cw >= 0 ? zebras[p.cw] : null; if (z && pedSignal(z.J, z.phase, t)[0] !== 1) goal = Math.max(goal, 1.65); let stop = false, round = null, away = null;
        for (const q of veh) { const rx = q[0] - p.x, ry = q[1] - p.y; if (rx * rx + ry * ry > 90) continue; const c = Math.cos(q[2]), s = Math.sin(q[2]), l = q[4] / 2, b = q[5] / 2, arc = data.hug && q[3] > 0.5 ? clamp((bend[veh.indexOf(q)] || 0) / q[3], -0.2, 0.2) / 2 : 0 /* with hug: where a car that turns will come by */, off = (x, y) => { const f = x * c + y * s; return -x * s + y * c - (f > 0 ? arc * f * f : 0); }; if (data.hug && q[3] > 0.3) { /* a car that sets off beside them, or before which they have only just stepped: a step back, not standing still at its edge */ const e = off(-rx, -ry), f = -rx * c - ry * s, g = Math.sign(e) || 1; if (f > -l - 0.3 && f < l + 1 + q[3] * 1.5 && Math.abs(e) > b - 0.5 && Math.abs(e) < b + 0.8 && (f < l || (-dx * s + dy * c) * g < 0)) { away = Math.atan2(c * g, -s * g); continue; } }
          if (q[3] > 0.12 && Math.abs(off(-rx, -ry)) < b + 0.2 && -rx * c - ry * s > l) { goal = Math.max(goal, 2.5); continue; }      // before a car that moves: out of its way
          const far = data.sides ? Math.max(q[3] * 0.7, q[3] * 1.5 + clamp(gain[veh.indexOf(q)] || 0, -3, 2) * 1.1) : q[3] * 0.7;      // m that it comes nearer meanwhile (sides: they look whether it slows down or sets off)
          for (const k of [0.6, 1.3, 2.0]) { const ax = p.x + dx / (d || 1) * k - q[0], ay = p.y + dy / (d || 1) * k - q[1], fw = ax * c + ay * s, sd = Math.abs(off(ax, ay)); const m = p.stall > 9 && q[3] < 0.2 ? 0.02 : 0.35; if (sd < b + m && fw > -l - m && fw < l + m + far) { stop = true; if (q[3] < 0.2) { const e = -rx * c - ry * s > -0.3 ? 1 : -1; round = [c * e, s * e]; } else round = 0; } } }      // round: the way to the nearer end of a car that stands
        if (away !== null) { goal = 1.2; head = away; } else if (stop && round && p.stall > 1.2 && p.stall < 14) { goal = 0.9; p.stall += dt; head = Math.atan2(round[1], round[0]); } else if (stop) { goal = 0; p.stall += dt; if (p.stall > 3 && !p.back) { p.back = true; stats.retreats++; const a = p.c0; p.way.unshift({ k: 'cross', x: a[0], y: a[1], X: w.X }); } } else p.stall = Math.max(0, p.stall - dt);
        if (d < 0.35 || (d < 1.2 && (p.c1[0] - p.c0[0]) * dx + (p.c1[1] - p.c0[1]) * dy < 0)) { if (p.back) { p.back = false; p.stall = 0; } else { p.mode = PED.WALK; p.cw = -1; p.cool = uni(12, 60); stats.crossed++; if (w.home) p.spot = null; } p.way.shift(); if (!p.way.length) next(p, ego); continue; }
      } else {
        // reached: a corner, the kerb, or passed it
        if (w.k === 'kerb') { const b = w.back; dx += (w.x - w.to[0]) * 0.1 * b; dy += (w.y - w.to[1]) * 0.1 * b; d = Math.hypot(dx, dy); if (w.X.rows) p.near = d < 3 ? (p.near || 0) + dt : 0; if (d < 0.55 || w.X.rows && p.near > 3) { /* (the kerb of a scramble is full: from where they stand) */ p.near = 0; p.mode = PED.WAIT; p.cw = w.X.z; p.cwFrom = w.from; p.wait = 0; p.react = uni(0.3, 1.8); w.x = p.x; w.y = p.y; } }
        else if (w.via) { const n = p.way[1]; if (d < 0.7 || (d < 2.5 && n && (n.x - w.x) * dx + (n.y - w.y) * dy < 0)) { p.way.shift(); continue; } }
        else if (w.k === 'stay') { p.near = d < 1.2 ? (p.near || 0) + dt : 0; if (d < 0.4 || p.near > 2) { p.near = 0; p.rest = w.secs; p.face = w.face; p.way.shift(); continue; } }
        else { p.near = d < 1.7 ? (p.near || 0) + dt : 0; if (d < 0.6 || p.near > 1.6 || (d < 2 && w.k === 'near')) { p.near = 0; next(p, ego); continue; } }
        if (p.group.length > 1 && p !== p.group[0]) { const a = p.group[0], b = Math.cos(a.yaw) * (a.x - p.x) + Math.sin(a.yaw) * (a.y - p.y), one = w.k === 'on' && (w.e > 0 ? w.A.l : w.A.r).road; goal = clamp(a.speed + 0.7 * (b - (one ? 0.9 * p.group.indexOf(p) : 0)), a.rest > 0 || a.mode === PED.WAIT ? 0.0 : 0.5, 1.6); if (w.k !== 'stay' && a.rest > 0 && Math.hypot(a.x - p.x, a.y - p.y) < 1.6) { p.rest = a.rest; p.face = Math.atan2(a.y - p.y, a.x - p.x) + 0.3; } }
        if (w.k === 'on' && !quiet && data.visits && p === p.group[0] && p.asked !== w.leg) for (const V of data.visits) { if (w.A.road !== V.road || w.e * w.A.dir !== V.side || Math.abs((p.x - V.a[0]) * V.u[0] + (p.y - V.a[1]) * V.u[1]) > 0.8) continue; p.asked = w.leg; if (rnd() < V.chance * Math.min(1, busy)) visit(p.group, V); }
        if (w.k === 'on' && p.cool <= 0 && !quiet && p === p.group[0]) {
          const B = w.e > 0 ? w.A.l : w.A.r, O = w.e > 0 ? w.A.r : w.A.l, s = (p.x - w.A.p[0]) * w.A.u[0] + (p.y - w.A.p[1]) * w.A.u[1], inner = s > 11 && s < w.A.L - 11, r = rnd(); p.cool = uni(6, 14);
          let go = r < 0.05 * over && B.road, by = false; if (!go && ego) { const ex = p.x - ego.x, ey = p.y - ego.y, al = ex * eu[0] + ey * eu[1]; if (al > 20 && al < 45 && Math.abs(ex * eu[1] - ey * eu[0]) < 9 && r > 1 - 0.10 * over) go = by = true; }
          if (go && inner && !w.A.fence && !O.off) { const to = on(w.A, s + 1.2, -w.e * across(O, p.f)); if (clear([p.x, p.y], to, veh)) { for (const q of p.group) { const s2 = (q.x - w.A.p[0]) * w.A.u[0] + (q.y - w.A.p[1]) * w.A.u[1], b = on(w.A, s2 + 1.2, -w.e * across(O, q.f)), N = w.N, m = N.arms.length, c = m === 1 ? 1 - w.c : w.e > 0 ? (w.c + 1) % m : (w.c + m - 1) % m, [x, y] = corner(N, c, q.f); q.way = [{ k: 'cross', x: b[0], y: b[1], X: w.A }, { k: 'on', x, y, A: w.A, e: -w.e, N, c }]; q.mode = PED.CROSS; q.cw = -1; q.c0 = [q.x, q.y]; q.c1 = b; q.hurry = Math.max(q.speed, 1.25); q.stall = 0; } lay(p.group); stats.midStarts++; if (by) stats.egoStarts++; continue; } }
          else if (r > 0.5 && r < 0.62 && inner && B.hi - B.lo > 0.9 - (B.road ? 1 : 0)) { const T = uni(6, 34); for (const q of p.group) rest(q, T * uni(0.95, 1.05), B, w.A, w.e); }
        }
      }
      // ---- the others, what stands about, the walls and the kerb
      let hx = Math.cos(head), hy = Math.sin(head), px = 0, py = 0, slow = 1;
      if (goal > 0.05) {
        for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) { const l = cells.get(key(p.x + i * 2.5, p.y + j * 2.5)); if (l) for (const q of l) { if (q === p) continue; const rx = q.x - p.x, ry = q.y - p.y, r = Math.hypot(rx, ry); if (q.group === p.group) { if (r < 0.5 && r > 1e-3) { px -= rx / r * (1 - r / 0.5) * 1.5; py -= ry / r * (1 - r / 0.5) * 1.5; } continue; } if (r > 2.4 || r < 1e-3) continue; const f = (rx * hx + ry * hy) / r; if (f < 0.1 && r > 2 * BODY) continue; const off = -rx * hy + ry * hx, meet = Math.cos(q.yaw - head) < 0 || q.vel < 0.2, side = Math.abs(off) < 0.06 ? 1 : -Math.sign(off), k = Math.max(0, 1 - Math.abs(off) / (2.6 * BODY)) * Math.max(0, 1 - (r - 2 * BODY) / (meet ? 2.0 : 1.2)); px += -hy * side * k * 1.1; py += hx * side * k * 1.1; if (r < 2.4 * BODY) { px -= rx / r * 0.8 * (1 - r / (2.4 * BODY)); py -= ry / r * 0.8 * (1 - r / (2.4 * BODY)); } if (f > 0.75 && r < 1.1) slow = Math.min(slow, meet ? 0.6 : clamp((r - 0.5) / 0.6, 0.15, 1)); } }
        const l = fixed.get(key(p.x, p.y)); if (l) for (const q of l) { const rx = q[0] - p.x, ry = q[1] - p.y, r = Math.hypot(rx, ry), R = q[2] + 0.3; if (r > R + 1.4) continue; const off = -rx * hy + ry * hx, ah = rx * hx + ry * hy; if (ah > -0.1 && Math.abs(off) < R) { const k = (1 - Math.abs(off) / R) * clamp(1.6 - (r - R), 0, 1.6); px += hy * Math.sign(off || 1) * k; py -= hx * Math.sign(off || 1) * k; } if (r < R) { px -= rx / r * 1.2; py -= ry / r * 1.2; } }
        if (p.mode === PED.WALK) { const B = w.k === 'on' ? (w.e > 0 ? w.A.l : w.A.r) : null, u = S.pubSd(p.x + hx * 0.3, p.y + hy * 0.3), room = data.paths ? 0.32 : 0.42; if (u < room) { const g = S.grad(S.pub, p.x, p.y), k = clamp((room - u) * 3, 0, data.paths ? 0.7 : 1.6); px += g[0] * k; py += g[1] * k; } const r = S.roadSd(p.x, p.y), far = B && B.road ? 0.85 : -0.32; if (B && r > far && !data.paths) { const g = S.grad(S.sd, p.x, p.y), k = clamp((r - far) * 1.6, 0, 1.4); px -= g[0] * k; py -= g[1] * k; }
          if (B && data.hug) { const n = w.A.n, k = clamp((B.kerb + 0.15 - ((p.x - w.A.p[0]) * n[0] + (p.y - w.A.p[1]) * n[1]) * w.e) * 1.6, 0, 1); px += n[0] * w.e * k; py += n[1] * w.e * k; }      // hug: pressed off the pavement by the others they come back to it
          // beside a car on a street without a pavement: closer to the wall, and no step into the side of one that moves
          p.jam = goal > 0.5 && p.vel < 0.35 ? (p.jam || 0) + dt : Math.max(0, (p.jam || 0) - dt * 0.5); if (r > -0.2 && !(data.sides && p.jam > 3)) for (const q of veh) { const rx = p.x - q[0], ry = p.y - q[1]; if (rx * rx + ry * ry > 49) continue; const c = Math.cos(q[2]), s = Math.sin(q[2]), fw = rx * c + ry * s, sd = -rx * s + ry * c, gap = Math.abs(sd) - q[5] / 2; if (Math.abs(fw) > q[4] / 2 + 2.4 || gap > 0.55) continue; let e = sd < 0 ? -1 : 1; const k = clamp((0.55 - gap) * 5, 0, 2.2); if (data.wary && q[3] < 0.2) { const to = (w.y - q[1]) * c - (w.x - q[0]) * s; if (to * sd < 0 && Math.abs(to) > q[5] / 2) { /* one that stands, and the way leads past its nose: round it, not back */ if (Math.abs(fw) > q[4] / 2 + 0.3) e = -e; else { const f = fw > -0.5 ? 1.8 : -1.8; px += c * f; py += s * f; } } } px -= s * e * k; py += c * e * k; const ah = -(rx * hx + ry * hy); if (gap < 0.24 && ah > 0 && Math.abs(fw) > q[4] / 2) slow = Math.min(slow, q[3] > 0.2 ? 0 : 0.5); } }
        hx += px; hy += py; const n = Math.hypot(hx, hy) || 1; hx /= n; hy /= n; if (n < 0.35) slow *= 0.4;
      }
      const want = goal > 0.05 ? Math.atan2(hy, hx) : head, turn = wrap(want - p.yaw), rate = TURN * dt * (goal > 0.05 ? 1 : 0.7); p.yaw += clamp(turn, -rate, rate); goal *= slow * (Math.abs(turn) > 1.2 ? 0.35 : 1); p.vel += clamp(goal - p.vel, -2.6 * dt, (goal > 2 ? 3.2 : 1.5) * dt); if (p.vel < 0.02) p.vel = 0;
      p.x += Math.cos(p.yaw) * p.vel * dt; p.y += Math.sin(p.yaw) * p.vel * dt; p.phase += p.vel * dt * TAU / stride(p); p.stand = p.vel < 0.05 ? p.stand + dt : 0;
    }
    cwT = null;
  }
  const roadside = (p) => p.mode === PED.WALK && !p.idle && S.roadSd(p.x, p.y) > 0.1, onRoad = (p) => p.mode === PED.CROSS || roadside(p);
  /** The ones within r of (x, y), as web/src/world/actors.js wants them. */
  const drawList = (x, y, r = 140) => people.filter((p) => Math.abs(p.x - x) < r && Math.abs(p.y - y) < r).map((p) => [p.id, p.x, p.y, p.yaw, p.height, 60, 60, 60, 40, 40, 40, 200, 160, 130, p.phase]);
  reset(); return { step, reset, people, stats, blocked, anyone: (t) => onZebras(t).size > 0, uses: () => true, cwOn: zebras.length > 0, crossings: zebras, lanes: W.lanes, roadside, onRoad, drawList, ways: W, get n() { return people.length; } };
}
/** Two steps of somebody who walks as fast as p does now, m. */
export const stride = (p) => p.height / 1.7 * (0.62 + 0.60 * clamp(p.vel, 0.25, 2));

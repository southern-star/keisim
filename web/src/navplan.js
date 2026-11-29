// Routes to a destination in the browser demo, mirroring keisim/navigation.py (TownNavMap): an A* search over the
// road lanes of src/nav.js / src/lanes.js, whose moves at a lane's end are those the routes take (junction
// connectors; on lane graph towns also a change into a sibling first, and ramps: lanes.laneMoves). The cost is
// travel time: each lane at its speed limit, plus a few seconds for a turn (more for the one across the oncoming
// traffic), a signal, a 止まれ and a lane change. A destination meets the road on its nearest lane and the other lanes
// of that road (either direction, NAV.GOAL_SLACK). src/nav.js asks for the next move at each lane end, so the route
// is planned again from wherever the car is, e.g. after the driver picked another turn with the arrow keys.
// All coordinates are KeiSim's (x east, y north).
import { laneMoves, lanePiece, lanePoint, linkMap, projectOn } from './lanes.js';

export const NAV = {
  GOAL_SLACK: 5.0, SNAP_MAX: 40.0, MIN_AHEAD: 15.0,                      // m (keisim/navigation.py)
  TURN: { left: 3.0, straight: 0.0, right: 8.0 }, SIGNAL: 8.0, STOP_SIGN: 4.0, LANE_CHANGE: 3.0,   // s (NavCost)
};

/** The moves at the end of lane L, lane changes from lane-local sLo on (keisim route.lane_moves). */
export function movesAt(L, sLo) {
  return L.links.size ? laneMoves(L, sLo) : L.next.map((o) => ({ turn: o.turn, src: L, pre: null, conn: o.conn }));
}

const sameMove = (a, b) => a.conn === b.conn && a.ramp === b.ramp && a.pre === b.pre;

/** Binary min-heap of [key, value] by key, then by value (the insertion order, as keisim's heapq tiebreak). */
class Heap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  less(i, j) { const p = this.a[i], q = this.a[j]; return p[0] < q[0] || (p[0] === q[0] && p[1] < q[1]); }
  swap(i, j) { const t = this.a[i]; this.a[i] = this.a[j]; this.a[j] = t; }
  push(k, v) {
    const a = this.a;
    a.push([k, v]);
    for (let i = a.length - 1; i > 0;) { const p = (i - 1) >> 1; if (!this.less(i, p)) break; this.swap(i, p); i = p; }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last;
      for (let i = 0; ;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < a.length && this.less(l, m)) m = l;
        if (r < a.length && this.less(r, m)) m = r;
        if (m === i) break;
        this.swap(i, m); i = m;
      }
    }
    return top[1];
  }
}

/** The planner of a town (its exported data and the lanes of src/nav.js buildLanes). */
export function createPlanner(data, lanes) {
  const junctions = new Map(data.junctions.map((j) => [j.id, j]));
  const roadSpeed = new Map((data.roads || []).map((r) => [r.id, r.speed_limit]));
  const dflt = data.cfg.speed_limit ?? 10.0;
  const speed = (L) => L.speed ?? roadSpeed.get(L.road) ?? dflt;              // m/s: lane graph lanes have their own
  const connSpeed = (c) => c.speed ?? Math.min(speed(c.from), speed(c.to));
  const T = NAV.TURN;
  const turnCost = data.cfg.left_hand_traffic === false ? { left: T.right, straight: T.straight, right: T.left } : T;
  const roadLanes = lanes.filter((L) => L.kind !== 'ramp');
  const vMax = Math.max(...roadLanes.map(speed));

  /** Road lanes near point p: [{d, lane, s}], nearest first, with the lanes up to `slack` m farther. */
  function snap(p, slack = NAV.GOAL_SLACK, maxDist = NAV.SNAP_MAX) {
    const out = [];
    for (const L of roadLanes) {
      const { s } = projectOn(L, p), q = lanePoint(L, s), d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (d <= maxDist) out.push({ d, lane: L, s });
    }
    out.sort((a, b) => a.d - b.d || a.lane.id - b.lane.id);
    return out.length ? out.filter((x) => x.d <= out[0].d + slack) : [];
  }

  /** Moves as search steps: {mv, next lane, entry (lane-local s on it), sLo there, cost [s], leave (where on L it
   *  leaves L: its end, or a ramp's diverge), len (m of connector / ramp)}. */
  const cache = new Map();
  function steps(L, sLo, moves = null) {
    const key = `${L.id}:${sLo.toFixed(3)}`;
    if (!moves && cache.has(key)) return cache.get(key);
    const J = junctions.get(L.to), out = [];
    for (const mv of moves || movesAt(L, sLo)) {
      let cost = mv.pre ? NAV.LANE_CHANGE : 0, leave = L.len, next, entry, len;
      if (mv.conn) {
        next = mv.conn.to; entry = 0; len = mv.conn.len; cost += len / connSpeed(mv.conn);
      } else {                                              // a ramp, into the lane it merges into
        next = mv.merge; entry = linkMap(mv.ramp, mv.merge, mv.ramp.len); len = mv.ramp.len; cost += len / speed(mv.ramp);
        if (!mv.pre) leave = L.links.get(mv.ramp.id).lo;
      }
      if (J && J.arms >= 3) {
        cost += turnCost[mv.turn] || 0;
        if (J.signalized) cost += NAV.SIGNAL;
      }
      if (mv.src.stopSign != null) cost += NAV.STOP_SIGN;
      out.push({ mv, next, entry, sLo: entry, cost, leave, len });
    }
    if (!moves) cache.set(key, out);
    return out;
  }

  /** The fastest way from lane L, entered at lane-local `entry` (lane changes from sLo on), to destination `goal`
   *  [x, y]: {moves (one per lane end, in order; [] when the destination is on L ahead), cost [s], length [m],
   *  goalLane, goalS}, or null. ahead: on L itself the destination counts only this far past `entry`. first: the
   *  moves allowed at L's end (src/nav.js: no change straight back), instead of all of them. */
  function plan(L, entry, sLo, goal, { ahead = 0, first = null } = {}) {
    const goals = new Map();
    for (const g of snap(goal)) if (!goals.has(g.lane)) goals.set(g.lane, g.s);
    if (!goals.size) return null;
    const h = (lane, s) => {
      const q = lanePoint(lane, s);
      return Math.max(0, Math.hypot(q[0] - goal[0], q[1] - goal[1]) - NAV.SNAP_MAX) / vMax;
    };
    const labels = [], heap = new Heap(), closed = new Set();
    const push = (lb) => { labels.push(lb); heap.push(lb.g + (lb.fin ? 0 : h(lb.lane, lb.entry)), labels.length - 1); };
    push({ g: 0, d: 0, lane: L, entry, sLo, parent: -1, step: null, fin: false });
    while (heap.size) {
      const li = heap.pop(), lb = labels[li];
      if (lb.fin) {
        const out = [];
        for (let k = lb.parent; k >= 0; k = labels[k].parent) if (labels[k].step) out.push(labels[k].step.mv);
        return { moves: out.reverse(), cost: lb.g, length: lb.d, goalLane: lb.lane, goalS: lb.entry };
      }
      const key = `${lb.lane.id}:${lb.entry.toFixed(2)}`;
      if (closed.has(key)) continue;
      closed.add(key);
      const v = speed(lb.lane), sg = goals.get(lb.lane);
      if (sg !== undefined && sg >= lb.entry + (lb.parent < 0 ? ahead : 0)) {
        push({ g: lb.g + (sg - lb.entry) / v, d: lb.d + sg - lb.entry, lane: lb.lane, entry: sg, sLo: lb.sLo, parent: li, step: null, fin: true });
      }
      for (const st of steps(lb.lane, lb.sLo, lb.parent < 0 ? first : null)) {
        if (closed.has(`${st.next.id}:${st.entry.toFixed(2)}`)) continue;
        const run = Math.max(0, st.leave - lb.entry);
        push({ g: lb.g + run / v + st.cost, d: lb.d + run + st.len, lane: st.next, entry: st.entry, sLo: st.sLo, parent: li, step: st, fin: false });
      }
    }
    return null;
  }

  /** The move past the destination (keisim navigation._tail): straight on in the same lane where it can. */
  function tail(L, sLo, moves = null) {
    const all = steps(L, sLo, moves);
    if (!all.length) return null;
    const own = all.filter((st) => !st.mv.pre);
    return (own.length ? own : all).reduce((a, b) => {
      const ka = [a.mv.turn !== 'straight', a.cost], kb = [b.mv.turn !== 'straight', b.cost];
      return kb[0] < ka[0] || (kb[0] === ka[0] && kb[1] < ka[1]) ? b : a;
    }).mv;
  }

  /** The planned route's line (for the map): from lane-local `entry` on L along the moves to the destination (lane
   *  changes drawn as steps between the lanes). */
  function line(L, entry, r) {
    const pts = [];
    let lane = L, lo = entry;
    for (const mv of r.moves) {
      const leave = mv.ramp && !mv.pre ? lane.links.get(mv.ramp.id).lo : lane.len;
      pts.push(...lanePiece(lane, Math.min(lo, leave), leave));
      if (mv.conn) { pts.push(...mv.conn.pts); lane = mv.conn.to; lo = 0; }
      else { pts.push(...mv.ramp.pts); lane = mv.merge; lo = linkMap(mv.ramp, mv.merge, mv.ramp.len); }
    }
    pts.push(...lanePiece(lane, Math.min(lo, r.goalS), r.goalS));
    return pts;
  }

  return { snap, plan, tail, line, sameMove, speed };
}

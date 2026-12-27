// Surrounding traffic for the in-browser KeiPilot (index.html?pilot=1, src/pilot.js): KeiSim's NPC vehicles in a
// lighter form. Each car follows a random route through the lanes of src/nav.js, keeps its distance with the IDM
// (to the cars and the ego ahead on its path), stops at red and yellow like keisim/traffic.py, and does not enter a
// junction while a car of another signal phase is inside it or its exit is full. Classic towns have split signals
// (one approach at a time, so turns never cross a green stream). Two-phase towns (opposite approaches green
// together, Japan's usual signal) add keisim's right-turn rule: a turn that crosses or merges with a movement of
// higher rank (right < left < straight) waits at its connector's wait point while a car with priority, the ego
// included, would reach the crossing within YIELD_GAP s; of two equal movements that cross (the right turns at a
// skewed junction), one gives way (equalGivesWay). Real towns (keisim/realworld.py, e.g. town osm_sapporo) add
// keisim's priority crossings: at an unsignalised junction of 3+ arms the minor road's cars give way to every
// movement of the priority road (priorityGroups), a right turn also waits at its entry for the oncoming left turn
// around the same corner (mirrored_turn_yield), the minor road's cars stop once at its 止まれ line before that, and
// the NPC fleet is capped at max_vehicle_dims. Cars stuck for long where the ego camera cannot see them are moved
// elsewhere. Towns exported with KeiSim's lane graph (片側2車線 main roads and ramps, src/lanes.js) add keisim's lane
// changes: a car's route picks the movement at the next junction from any lane of the road and changes lanes for it
// (route.lane_moves), checks for room in the target lane from LC.CHECK m before the start (route.change_room, the
// ego included), moves the start on while there is none and waits at the window's end; the cars behind in the
// target lane follow a car once it has begun to change, and leave a gap to one that waits (keisim
// Traffic._lane_change_gaps). Such towns also bring KeiSim's give-way table (narrow bends taken one at a time), their
// roads' speed limits and the lanes trucks may use. With the option `bikes` (riders per road km, 0 by default: nothing
// below changes) bicycles ride the left edge of the roads (src/bicycles.js), and the cars treat them like keisim's
// Traffic._bike_gaps: they move right inside their lane to pass one, stay behind it where the lane is too narrow, and
// let a rider beside them go first before a left turn. With the option `parked` (parked cars per km of the kerbs
// they may stand at, 0 by default: nothing below changes) cars stand at the kerb of two-way roads (src/parked.js), and
// the cars pass them like keisim's Traffic._parked_gaps: inside their lane where there is room, else over the centre
// line once the oncoming lane is clear (several right behind one another in a convoy), waiting behind them until then;
// the oncoming cars give way to a car out there. All coordinates are KeiSim's (x east, y north, yaw
// counter-clockwise).
import { heading, pointOn, wrap } from './nav.js';
import { LC, Path, changeRoom, changeWindow, changedInto, laneHeading, laneMoves, linkMap, pickMove, projectOn } from './lanes.js';
import { BIKE_LEN, BIKE_W, SIGNAL_D, SINGLE_AHEAD, corridorGap, createBicycles } from './bicycles.js';
import { CROSS_RATE, CW, EGO_CROSS_RATE, PED, createPedestrians } from './pedestrians.js';
import { PK, createParked } from './parked.js';

const TL = { RED: 0, YELLOW: 1, GREEN: 2 };
const IDM = { a: 2.0, b: 3.0, T: 1.2, s0: 2.5 };            // keisim TrafficConfig
const LAT_ACC = 2.0;
const LOOK = 45.0;                                          // m of path searched for a leader
// a road that ends (the curve and scenic courses, keisim Town.from_graph): a car stops END.STOP m before the end of its
// route. Within END.ZONE m of that point it is put elsewhere as soon as the ego camera cannot see it (moving or not:
// waiting to stand first let a queue grow there, which the ego met at the end of its course); one the ego sees turns
// round onto the lane back once it has stood there END.TURN s. It does not start within END.SPAWN m of such an end.
// (Browser only: keisim's courses run without other cars.)
const END = { STOP: 0.5, ZONE: 20.0, TURN: 2.0, SPAWN: 30.0 };
/** A lane that ends: nothing after it and no lane beside it to change into (a ramp's lane merges: it has links). */
const deadEnd = (L) => !L.next.length && !L.links.size;
/** Where the ego camera cannot see car c: far, or (not right next to it) more than 60 deg off its heading. */
function unseen(c, ego) {
  const dx = c.xy[0] - ego.x, dy = c.xy[1] - ego.y, dist = Math.hypot(dx, dy);
  const off = Math.abs(wrap(Math.atan2(dy, dx) - ego.yaw));
  return dist > 110 || (dist > 8 && off > 1.05);
}
const YIELD_GAP = 5.0;                                      // keisim/traffic.py YIELD_GAP
const YIELD_CLEAR = 2.4;                                    // keisim/roadnet.py YIELD_CLEAR
const RANK = { right: 0, left: 1, straight: 2 };            // the lower-ranked movement yields
const MIRROR_PASS = 3.6;                                    // keisim/roadnet.py MIRROR_PASS
const ENTRY_PAST = 0.5;                                     // keisim/traffic.py ENTRY_PAST
const KIND_RANK = { alley: 0, residential: 1, street: 2, main: 3 };   // road types: the minor road gives way
const STOP_SIGN_SETBACK = 2.0;                              // keisim/roadnet.py: 止まれ line before the minor approach's end
const STOP_SIGN_NPC_AT = 1.0, STOP_SIGN_NPC_ZONE = 3.0;     // keisim/traffic.py: stop 1 m before it, once (standing within 3 m)
const EGO = { L: 4.5, W: 1.85 };
// keisim TrafficConfig.npc_sweep (traffic.sweep_gaps): a car whose front corner swings out more than MIN on the sharpest
// bend of its path within AHEAD places its body there, against the cars standing (slower than STAND)
const SWEEP = { AHEAD: 25.0, MIN: 0.05, STAND: 0.5 };
// keisim TrafficConfig.npc_axles (traffic.AXLE): a car's body sits with both axles on its path, AXLE x its length
// behind and ahead of its centre, heading along them (on a turn it cuts in instead of swinging its tail out)
const AXLE = 0.3;
// keisim/traffic.py BIKE_*: the room a car leaves beside a bicycle (under MIN it follows, from FREE it passes at its
// own speed, between them at PASS_V or PASS_DV faster than the rider), how it moves over inside its lane (KEEP from
// the lane's edge, from IN[0]..IN[1] m before the rider to OUT[0]..OUT[1] m past it, at RATE m/s sideways at most,
// back at BACK per metre driven, not within END m of the lane's end), and the look to the left before a left turn
const BIKE = { MIN: 0.5, FREE: 0.95, PASS_V: 20 / 3.6, PASS_DV: 2.5, KEEP: 0.25, IN: [22, 9], OUT: [2, 8], RATE: 0.8,
  ACC: 1.2, BACK: 0.15, END: [3, 13], LEFT: 25, LEFT_T: 2.5, LEFT_WAIT: 6, HALF: BIKE_LEN / 2 };
const BIKE_PATH = Array.from({ length: 91 }, (_, i) => 0.5 * i);   // m ahead of a car checked for bicycles
// keisim/traffic.py CAR_COLORS (BGR there) as RGB
const COLORS = [[235, 235, 235], [238, 240, 240], [195, 190, 190], [32, 30, 30], [125, 120, 120], [25, 60, 140],
  [170, 40, 40], [190, 110, 30], [50, 70, 70], [90, 140, 180], [60, 130, 60]];

/** keisim Junction.signal_state */
export function signalState(J, phase, t) {
  if (!J.signalized) return TL.GREEN;
  const per = J.green + J.yellow + (J.arrow || 0) + J.allred;     // (arrow: keisim TownConfig.right_arrow)
  const T = per * J.phases;
  const tau = (((t + J.offset) % T) + T) % T;
  const k = Math.floor(tau / per);
  if (k !== phase) return TL.RED;
  const r = tau - k * per;
  return r < J.green ? TL.GREEN : r < J.green + J.yellow ? TL.YELLOW : TL.RED;
}

/** keisim Traffic._reach: time to cover d from speed v, accelerating at a up to vmax. */
function reach(d, v, vmax, a) {
  const t1 = Math.max(0, (vmax - v) / a);
  const d1 = v * t1 + 0.5 * a * t1 * t1;
  if (d1 >= d) return (-v + Math.sqrt(v * v + 2 * a * d)) / a;
  return t1 + (d - d1) / Math.max(vmax, 0.1);
}

/** keisim Traffic._arrival: moving cars at 2.5 m/s^2, standing ones after a 1 s reaction at 2 m/s^2, the ego at
 *  once at 3.5 m/s^2 (the driving model may go at any moment). */
function arrival(d, v, vmax, ego = false) {
  if (d <= 0) return 0;
  const [a, t0] = ego ? [3.5, 0] : v >= 0.2 ? [2.5, 0] : [2.0, 1.0];
  return t0 + reach(d, v, vmax, a);
}

/** keisim Traffic._will_stop: whether a car d m before its red / yellow stop line (front bumper) stops there. */
function willStop(st, d, v, ego = false) {
  if (ego) return v < 2.0 && d > -0.5;
  if (d < -0.5) return false;
  if (st === TL.RED) return d + 0.5 >= v * v / 16;
  return d > v * v / 7 + 1;
}

/** Oriented boxes [x, y, yaw, half length, half width] overlap (separating axes). */
function boxesOverlap(A, B) {
  const corners = [A, B].map(([x, y, yaw, hl, hw]) => {
    const u = [Math.cos(yaw), Math.sin(yaw)], n = [-u[1], u[0]];
    return [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => [x + u[0] * hl * a + n[0] * hw * b, y + u[1] * hl * a + n[1] * hw * b]);
  });
  for (const [, , yaw] of [A, B]) {
    for (const ax of [[Math.cos(yaw), Math.sin(yaw)], [-Math.sin(yaw), Math.cos(yaw)]]) {
      const pr = corners.map((cs) => cs.map((p) => p[0] * ax[0] + p[1] * ax[1]));
      if (Math.max(...pr[0]) < Math.min(...pr[1]) || Math.max(...pr[1]) < Math.min(...pr[0])) return false;
    }
  }
  return true;
}

/** A car's route: a growing path of lanes, junction connectors and lane changes (src/lanes.js), its movements drawn at
 *  random: at every junction (single lanes), or with keisim's lane moves on multi-lane roads and before ramps. truck:
 *  the lanes trucks may use (or null). */
class Route extends Path {
  constructor(lane, rnd, truck = null) {
    super();
    this.rnd = rnd; this.truck = truck;
    this.addLane(lane);
  }

  /** Grow the path to `until`; s: the car's position (a change on its own lane starts LC.START_MARGIN after it). */
  extend(until, s = null) {
    while (this.end < until) {
      const P = this.last, L = P.lane;
      if (!L.next.length) return;
      const sLo = Math.max(s !== null && s >= P.s0 && s < P.s1 ? P.lo + s - P.s0 + LC.START_MARGIN : P.lo, afterChange(this, P));
      let mv = null;
      if (L.links.size && !P.stay && !changedInto(this, P)) {
        const moves = laneMoves(L, sLo, this.truck);
        if (moves.some((m) => m.src !== L || m.ramp)) mv = pickMove(this.rnd, moves, L);
      }
      if (!mv) {
        let opts = L.next;
        if (this.truck) { const f = opts.filter((o) => this.truck.has(o.lane)); if (f.length) opts = f; }
        const c = opts[Math.floor(this.rnd() * opts.length)];
        mv = { turn: c.turn, src: L, pre: null, conn: c.conn };
      }
      this.addMove(mv, sLo);
    }
  }

  /** The change after lane piece P is dropped: the route goes on along P's lane to its end (and on from there). */
  stay(P) {
    this.dropAfter(P);
    this.setLaneEnd(P, P.lane.len);
    P.stay = true;
  }
}

/** Lane piece P right after a lane change (a ramp's merge): a change out of it starts LC.START_MARGIN in, at least. */
const afterChange = (path, P) => {
  const prev = path.segs[path.segs.indexOf(P) - 1];
  return prev && prev.kind === 'change' ? P.lo + LC.START_MARGIN : 0;
};

/** The lanes trucks may use in a lane graph town: as keisim Town.truck_lanes (wide lanes from which wide lanes go on),
 *  but wide is TRUCK_LANE, not 3.0 m: at the tight bends between streets and 3.0 m residential roads a 7 m truck,
 *  drawn as a box on its path, swings over the centre line onto the car waiting there. null: every lane. */
const TRUCK_LANE = 3.5;
function wideLanes(lanes) {
  const ok = new Set(lanes.filter((L) => L.kind === 'road' && L.width >= TRUCK_LANE - 1e-6));
  if (ok.size === lanes.filter((L) => L.kind === 'road').length) return null;
  for (let changed = true; changed;) {
    changed = false;
    for (const L of ok) if (!L.next.some((o) => ok.has(o.lane))) { ok.delete(L); changed = true; }
  }
  return ok.size ? ok : null;
}

/**
 * opts: {count, seed}. Returns {step(dt, t, ego, egoNav), drawList(cx, cy, r), reset(ego), contacts, npcContacts,
 * n, twoPhase}. ego: {x, y, yaw, v} (centre), 4.5 x 1.85 m. egoNav (optional): {s, decision} from src/nav.js (the
 * ego's route position and next signalised junction), so the other cars know which lane or connector the ego is on.
 */
export function createTraffic(data, lanes, { count = 24, seed = 1, bikes: bikesPerKm = 0, parked: parkedPerKm = 0,
  sweep = true, axles = true, boxFix = true, bikeDefer = true, peds: pedsOn = true, walkerCount, scramble = true, inRoad = true, crossRate = undefined,
  people: ownPeople = null, egoReach = 1.9, yieldMore = 0, passStill = false, keen = false, gates = null } = {}) {
  let st = seed >>> 0 || 1;
  const rnd = () => ((st = (st * 1664525 + 1013904223) >>> 0) / 4294967296);
  const junctions = new Map(data.junctions.map((j) => [j.id, j]));
  const STOP_SETBACK = data.cfg.stop_line_setback ?? 5.0;     // keisim TownConfig.stop_line_setback
  const VMAX = 1.05 * (data.cfg.speed_limit ?? 10.0);
  const graph = lanes.graph || null;                          // KeiSim's lane graph (src/lanes.js)
  const truckLanes = graph ? wideLanes(lanes) : null;
  // the signal phase of every lane that ends at a signalised junction: the head facing it (lane graph: KeiSim's)
  const phaseOf = new Map();
  for (const L of lanes) {
    if (graph) { if (L.signal !== null) phaseOf.set(L.id, L.signal); continue; }
    const J = junctions.get(L.to);
    if (!J || !J.signalized) continue;
    let best = null, bd = 0.7;
    for (const h of data.signals) {
      if (h.junction !== J.id) continue;
      const d = Math.abs(wrap(h.yaw - (L.h1 + Math.PI)));
      if (d < bd) { bd = d; best = h; }
    }
    if (best) phaseOf.set(L.id, best.phase);
  }
  const twoPhase = data.cfg.signal_mode === 'two_phase';
  // real towns: unsignalised junctions of 3+ arms are priority crossings (keisim Town.from_graph)
  const priority = data.junctions.some((J) => !J.signalized && J.arms >= 3);
  const mirrored = !!data.mirrored_turn_yield;
  const stopSigns = !!(data.stop_signs && data.stop_signs.length);   // real towns exported with their 止まれ signs
  // towns exported with the pedestrians' paths (scripts/export_town.py --walk; a scramble's red lasts over a
  // minute): a car before its own red light is waiting, not stuck, so it is not moved elsewhere. Other towns: as before
  const longReds = !!data.walk;
  // lane graph: KeiSim's give-way table comes with the connectors (also the narrow bends of road-type towns)
  const yielding = graph ? graph.conns.some((c) => c.yields.length) : twoPhase || priority;
  if (yielding && !graph) makeYields();
  let egoWas = 0, egoGain = 0, egoStill = 0;                  // the ego's speed a step ago, how fast it grows (m/s^2), how long it has stood
  if (yielding && graph) lookOut();
  const roadLanes = lanes.filter((L) => L.len > 30 && L.kind !== 'ramp');
  const totalLen = roadLanes.reduce((a, L) => a + L.len, 0);
  const truckRoadLanes = truckLanes ? roadLanes.filter((L) => truckLanes.has(L)) : [];
  const truckLen = truckRoadLanes.reduce((a, L) => a + L.len, 0);
  const cars = [];
  let contacts = 0, lastContact = -1e9, npcContacts = 0, stopSignStops = 0, laneChanges = 0, rampPassages = 0;
  let sweepHolds = 0;                                         // cars that stopped for a car their body would touch
  let endMoves = 0, endTurns = 0;                             // at the end of a road that ends: put elsewhere, turned round
  let npcConnContacts = 0;                                    // contacts between cars, one of them on a connector
  const touching = new Set();
  // parked cars (src/parked.js; off: null, and nothing else in here changes): who passes which group (c.pkGo), the
  // convoys (group -> cars set off in it), the groups the ego is out round, contacts with them, passes (tests)
  // the people on the sidewalks (src/pedestrians.js): only in towns exported with their walkways (data.walk)
  // (the zebras at signals need the lane graph's ids: Town.lane_crossings). crossRate: how often a walker sets off over
  // the road away from a zebra (1/s; undefined: keisim's cross_rate). Those just ahead of the ego (ego_cross_rate) do so
  // more or less often by the same factor, so half the rate is half as many of both, and 0 is nobody.
  const crossX = crossRate === undefined ? 1 : Math.max(0, crossRate) / CROSS_RATE;
  // people: (seed) => somebody else's people with the same functions (web/next/src/world/ginza/crowd.js), whose zebras come
  // with them (lanes, as data.walk.lane_crossings).
  const peds = ownPeople ? ownPeople(seed + 300) : pedsOn && data.walk ? createPedestrians(data, { seed: seed + 300, walkerCount, crossings: !!lanes.graph && !!data.walk.lane_crossings, scramble, inRoad,
    ...(crossRate === undefined ? {} : { crossRate: CROSS_RATE * crossX, egoCrossRate: EGO_CROSS_RATE * crossX }) }) : null;
  const laneCross = new Map();                             // lane id -> [[zebra, s0, s1, u0, u1]] (the zebras in use)
  if (peds && peds.cwOn) for (const [lid, ci, a0, a1, u0, u1] of peds.lanes || data.walk.lane_crossings) {
    if (!peds.uses(ci)) continue;
    if (!laneCross.has(lid)) laneCross.set(lid, []);
    laneCross.get(lid).push([ci, a0, a1, u0, u1]);
  }
  // a person's circle; keisim's corridor margin beside the car to someone on the road, to someone walking in a 路側帯
  // or waiting at a kerb (passed closely), the reach beside the car for the slow pass of a 路側帯 walker, that speed
  const PED_R = 0.3, PED_MARGIN = 0.9, PED_CLOSE = 0.2, PED_PASS = 1.25, PASS_SPEED = 3.0;
  let pedContacts = 0, lastPedContact = -1e9, carPedContacts = 0, carPedMoving = 0, cwYields = 0;
  const pedTouching = new Set();
  const parked = parkedPerKm > 0 ? createParked(data, lanes, { perKm: parkedPerKm, seed: seed + 200 }) : null;
  const pkConvoy = new Map();
  let egoPkGo = new Set(), pkCircles = [], pkContacts = 0, lastPkContact = -1e9, npcPkContacts = 0, pkPasses = 0, pkFollows = 0;
  let bikePkContacts = 0;
  const pkTouching = new Set();
  // bicycles (src/bicycles.js; off: null, and nothing else in here changes): what the riders ask about the cars
  let lastOcc = null, bikeContacts = 0, lastBikeContact = -1e9, carBikeContacts = 0;
  const bikeTouching = new Set();
  const bikes = bikesPerKm > 0 ? createBicycles(data, lanes, {
    cars, TL, ego: EGO,
    stopLine: (L) => (phaseOf.has(L.id) ? L.len - STOP_SETBACK : null),
    light: (L, t) => signalState(junctions.get(L.to), phaseOf.get(L.id), t),
    mustYield: (conn, t) => !!lastOcc && conn.yields.length > 0 && minArrival(conn, t, lastOcc) < YIELD_GAP,
    turning(c) {                                              // on a turn, or about to begin one
      const g = c.route.segs[c.seg], nx = c.route.segs[c.seg + 1];
      if (g.kind === 'conn') return g.conn.turn !== 'straight';
      return g.kind === 'lane' && !!nx && nx.kind === 'conn' && nx.conn.turn !== 'straight' && g.s1 - c.s < 12;
    },
    leftSignal(c) {                                           // a left turn within SIGNAL_D of its front, or on it
      const g = c.route.segs[c.seg], nx = c.route.segs[c.seg + 1];
      if (g.kind === 'conn') return g.conn.turn === 'left';
      return g.kind === 'lane' && !!nx && nx.kind === 'conn' && nx.conn.turn === 'left' && g.s1 - c.s - c.L / 2 <= SIGNAL_D;
    },
    ahead: (c, d) => c.route.pointAt(c.s + d),
    single: (c, r) => single(c, r),
    parked,
    bikeDefer,
    way(c) {                                                  // the approach and exit lanes of its next (or this) turn
      const g = c.route.segs[c.seg], cc = g.kind === 'conn' ? g.conn : c.route.segs[c.seg + 1] && c.route.segs[c.seg + 1].conn;
      return cc ? { from: cc.from, to: cc.to } : null;
    },
  }, { perKm: bikesPerKm, seed: seed + 100 }) : null;

  /** keisim Town._make_yields: inside every signalised junction, a connector yields to the connectors of the other
   *  approaches green at the same time whose movement ranks higher and whose centre line comes within 2.2 m of its
   *  own (a crossing or a merge): yields [{b, here, there}] (closest points), and wait: the furthest front-bumper
   *  position whose front circle (0.9 m behind the bumper) stays YIELD_CLEAR from all of those paths. Of two equal
   *  movements that cross (the right turns at a skewed junction), one gives way (equalGivesWay).
   *  Priority crossings (unsignalised, 3+ arms; real towns): the minor road's connectors give way to every movement
   *  of the priority road they would touch, whatever the turns; movements of the same road rank as above. With
   *  mirrored_turn_yield a right turn also waits at its entry for the oncoming left turn around the same corner. Out
   *  of a minor road that left turn waits instead (keisim TownConfig.side_left_waits), at its own entry, for a right
   *  turn off the priority road: entryYields; the right turn then waits only for one already past it: onlyInside.
   *  Towns with 止まれ signs: every approach of the minor road gets its stop line (lane.stopSign, arc length). */
  function makeYields() {
    const byJunction = new Map();
    for (const L of lanes) {
      const J = junctions.get(L.to);
      if (!J || !(J.signalized || J.arms >= 3)) continue;
      if (!byJunction.has(J.id)) byJunction.set(J.id, []);
      for (const o of L.next) byJunction.get(J.id).push(o.conn);
    }
    for (const [jid, conns] of byJunction) {
      const J = junctions.get(jid);
      const prio = !J.signalized;
      const major = prio ? priorityGroups(J, conns) : null;
      if (prio && stopSigns) {
        for (const [id, grp] of major) if (grp === 1) lanes[id].stopSign = Math.max(0.5, lanes[id].len - STOP_SIGN_SETBACK);
      }
      const equals = [];
      for (const a of conns) {
        const ga = phaseOf.get(a.from.id);
        for (const b of conns) {
          const gb = phaseOf.get(b.from.id);
          if (b.from === a.from) continue;
          // priority crossing, a and b from different roads: the minor one gives way whatever the turns
          const minor = prio && major.get(a.from.id) !== major.get(b.from.id);
          const rolls = minor && major.get(a.from.id) === 0;   // a has priority: only where the town names the minor road
          if (rolls && !J.minor) continue;                    // it looks whether the ego there really stops
          if (!prio && (ga === undefined || ga !== gb)) continue;
          const equal = RANK[a.turn] === RANK[b.turn];      // equal pairs once each, in keisim's order
          if (!minor && (RANK[a.turn] > RANK[b.turn] || (equal && (a.from.id > b.from.id || (a.from.id === b.from.id && a.to.id > b.to.id))))) continue;
          let best = Infinity, here = 0, there = 0;
          for (let i = 0; i < a.pts.length; i++) {
            for (let j = 0; j < b.pts.length; j++) {
              const d = Math.hypot(a.pts[i][0] - b.pts[j][0], a.pts[i][1] - b.pts[j][1]);
              if (d < best) { best = d; here = a.cum[i]; there = b.cum[j]; }
            }
          }
          if (best >= 2.2) continue;
          if (equal && !minor) equals.push({ a, b, here, there });
          else a.yields.push(rolls ? { b, here, there, rolls } : { b, here, there });
        }
      }
      // approaches each connector gives way to by rank (taken before the equal pairs: order-independent)
      const ranked = new Map(conns.map((c) => [c, new Set(c.yields.filter((y) => !y.rolls).map((y) => y.b.from.id))]));
      for (const { a, b, here, there } of equals) {
        if (equalGivesWay(J, a, b, ranked)) a.yields.push({ b, here, there });
        else b.yields.push({ b: a, here: there, there: here });
      }
      if (mirrored && J.arms >= 3) {
        // 道路交通法: a right turn does not get in the way of the oncoming left turn around the same corner; on 3 m
        // lanes their centre lines run within MIRROR_PASS, so it waits at its entry until that turn has cleared
        for (const a of conns) {
          if (a.turn !== 'right') continue;
          for (const b of conns) {
            if (b.turn !== 'left' || b.from === a.from || a.yields.some((y) => y.b === b)) continue;
            if (b.from.road !== a.to.road || b.to.road !== a.from.road) continue;   // not the same corner the other way round
            let best = Infinity;
            for (const p of a.pts) for (const q of b.pts) best = Math.min(best, Math.hypot(p[0] - q[0], p[1] - q[1]));
            if (best >= MIRROR_PASS) continue;
            const waits = data.side_left_waits !== false && prio && b.yields.length > 0 &&
              major.get(a.from.id) === 0 && major.get(b.from.id) === 1;
            a.yields.push({ b, here: 0, there: b.len, onlyInside: waits });
            if (waits) (b.entryYields = b.entryYields || []).push({ b: a, here: 0, there: a.len });
          }
        }
      }
      for (const a of conns) {
        if (!a.yields.length) continue;
        a.yields.sort((p, q) => p.here - q.here);
        const others = a.yields.flatMap((y) => y.b.pts);
        const h0 = heading(a.pts[0], a.pts[1]);
        a.wait = 0;
        // (with bicycles the cars that have priority may come past 0.6 m to the right of their line, beside a rider)
        // (yieldMore, an option: this much further back still, where the ego keeps to the left of the middle of a one-way street)
        const clear = YIELD_CLEAR + (bikesPerKm > 0 ? 0.6 : 0) + yieldMore;
        for (let sb = a.yields[0].here; sb >= -0.01; sb -= 0.25) {
          const sc = sb - 0.9;
          const c = sc >= 0 ? pointOn(a, sc) : [a.pts[0][0] + sc * Math.cos(h0), a.pts[0][1] + sc * Math.sin(h0)];
          if (others.every((p) => Math.hypot(p[0] - c[0], p[1] - c[1]) >= clear)) { a.wait = sb; break; }
        }
      }
    }
  }

  /** A lane graph brings its own give-way table, which does not hold the cars with priority. Where the town names the minor
   *  road of a junction without lights (J.minor), they look out for the ego there (rolls, see egoRolls), and early: from
   *  where it moves off at its line, braking hard if they have to. With lights (keen, an option) those who go straight on
   *  look out for the ego that turns right before them: from where it drives on past the point at which it ought to wait. */
  function lookOut() {
    for (const J of junctions.values()) {
      if (J.signalized ? !keen : !J.minor) continue;
      const conns = graph.conns.filter((c) => c.junction === J.id), out = conns.filter((c) => (J.signalized ? c.turn === 'right' && c.yields.length : J.minor.includes(c.from.road)));
      for (const a of conns) {
        if (out.includes(a) || a.yields.length) continue;
        for (const b of out) {
          if (J.signalized && (a.turn !== 'straight' || !b.yields.some((q) => q.b === a))) continue;
          let best = 2.2, y = null;
          for (let s = 0; s <= a.len; s += 0.5) {           // (every half metre: a straight one has a point at each end only)
            const p = pointOn(a, s);
            for (let r = 0; r <= b.len; r += 0.5) {
              const q = pointOn(b, r), d = Math.hypot(p[0] - q[0], p[1] - q[1]);
              if (d < best) { best = d; y = { b, here: s, there: r, rolls: true, turn: J.signalized }; }
            }
          }
          if (y) a.yields.push(y);
        }
        if (!a.yields.length) continue;
        a.yields.sort((p, q) => p.here - q.here);
        const others = a.yields.flatMap((y) => { const q = []; for (let r = 0; r <= y.b.len; r += 0.5) q.push(pointOn(y.b, r)); return q; });
        a.early = true; a.wait = 0;
        for (let sb = a.yields[0].here; sb >= 0.9; sb -= 0.25) {
          const c = pointOn(a, sb - 0.9);
          if (others.every((p) => Math.hypot(p[0] - c[0], p[1] - c[1]) >= YIELD_CLEAR)) { a.wait = sb; break; }
        }
      }
    }
  }

  /** keisim Town._priority_groups: approach lane id -> 0 on the priority road, 1 on the minor road(s). The priority
   *  road is a pair of nearly opposite arms (the through road of a T-junction); with a choice, the pair of the higher
   *  road kind, then the longer one. Every arm counts for the pair, also one that only leaves the junction (the
   *  start of a one-way road); only the approaches are in the map. */
  function priorityGroups(J, conns) {
    if (J.minor) return new Map(conns.map((c) => [c.from.id, J.minor.includes(c.from.road) ? 1 : 0]));      // the town says it: these roads give way
    const arms = [];
    for (const c of conns) {
      if (arms.some((a) => a.L === c.from)) continue;
      const L = c.from, p = L.pts[L.pts.length - 1], r = data.roads[L.road] || {};
      arms.push({ L, ang: Math.atan2(p[1] - J.pos[1], p[0] - J.pos[0]), rank: KIND_RANK[r.kind || 'street'], len: r.length || L.len });
    }
    for (const L of lanes) {
      if (L.from !== J.id || arms.some((a) => a.L.road === L.road)) continue;
      const p = L.pts[0], r = data.roads[L.road] || {};
      arms.push({ L, out: true, ang: Math.atan2(p[1] - J.pos[1], p[0] - J.pos[0]), rank: KIND_RANK[r.kind || 'street'], len: r.length || L.len });
    }
    const greater = (u, v) => { for (let n = 0; n < u.length; n++) if (u[n] !== v[n]) return u[n] > v[n]; return false; };
    let best = null, pair = [0, 1];
    for (let i = 0; i < arms.length; i++) {
      for (let k = i + 1; k < arms.length; k++) {
        const opp = Math.abs(wrap(arms[i].ang - arms[k].ang));
        const key = [opp > Math.PI * 2 / 3 ? 1 : 0, Math.min(arms[i].rank, arms[k].rank), arms[i].rank + arms[k].rank, arms[i].len + arms[k].len, opp];
        if (!best || greater(key, best)) { best = key; pair = [i, k]; }
      }
    }
    return new Map(arms.map((a, n) => [a, pair.includes(n) ? 0 : 1]).filter(([a]) => !a.out).map(([a, g]) => [a.L.id, g]));
  }

  /** keisim Town._equal_gives_way: does connector a give way to b? If one of them already gives way to the other's
   *  approach, that one (the cars queue in one lane: the other order deadlocks); else the one from the minor road
   *  (road types); else the one with the other approach on its left (左方優先); else the lower approach lane. */
  function equalGivesWay(J, a, b, ranked) {
    const ra = ranked.get(a), rb = ranked.get(b);
    if (rb.has(a.from.id) !== ra.has(b.from.id)) return ra.has(b.from.id);
    const kindOf = (L) => KIND_RANK[(data.roads[L.road] && data.roads[L.road].kind) || 'street'];
    const ka = kindOf(a.from), kb = kindOf(b.from);
    if (ka !== kb) return ka < kb;
    const h = a.from.h1, vx = b.pts[0][0] - J.pos[0], vy = b.pts[0][1] - J.pos[1];
    let side = (Math.cos(h) * vy - Math.sin(h) * vx) / Math.max(Math.hypot(vx, vy), 1e-9);
    if (data.cfg.left_hand_traffic === false) side = -side;
    if (Math.abs(side) > 0.2) return side > 0;
    return a.from.id < b.from.id;
  }

  function sampleDims() {
    const r = rnd();
    if (r < 0.62) return [4.0 + 0.8 * rnd(), 1.68 + 0.17 * rnd(), 1.4 + 0.2 * rnd(), 0];
    if (r < 0.78) return [3.35 + 0.1 * rnd(), 1.48, 1.6 + 0.2 * rnd(), 0];          // kei car
    if (r < 0.92) return [4.6 + 0.4 * rnd(), 1.8 + 0.15 * rnd(), 1.75 + 0.25 * rnd(), 0];
    const d = [6.0 + 1.6 * rnd(), 2.0 + 0.25 * rnd(), 2.6 + 0.4 * rnd(), 1];           // small truck
    const cap = data.max_vehicle_dims;                                                // real towns: 6 m roads
    if (cap) { d[0] = Math.min(d[0], cap[0]); d[1] = Math.min(d[1], cap[1]); }
    return d;
  }

  /** A free spot on a random lane, away from the ego and the other cars, never right before a stop line. */
  function place(car, ego, avoidEgo) {
    if (gates && ego && car.xy) return enter(car, ego);
    const pool = car.kind === 1 && truckRoadLanes.length ? truckRoadLanes : roadLanes;     // trucks: on their lanes
    const total = pool === roadLanes ? totalLen : truckLen;
    for (let tries = 0; tries < 60; tries++) {
      let x = rnd() * total, L = pool[0];
      for (const l of pool) { if (x < l.len) { L = l; break; } x -= l.len; }
      const hi = phaseOf.has(L.id) ? L.len - STOP_SETBACK - 20 : deadEnd(L) ? L.len - END.SPAWN : L.len - 4;
      if (hi < 6) continue;
      const s = 4 + rnd() * (hi - 4);
      const route = new Route(L, rnd, car.kind === 1 ? truckLanes : null);
      const p = route.pointAt(s);
      if (ego && Math.hypot(p[0] - ego.x, p[1] - ego.y) < avoidEgo) continue;
      if (cars.some((c) => c !== car && c.xy && Math.hypot(c.xy[0] - p[0], c.xy[1] - p[1]) < 12)) continue;
      if (bikes && bikes.riders.some((r) => Math.hypot(r.x - p[0], r.y - p[1]) < 10)) continue;
      if (parked && parked.cars.some((q) => Math.hypot(q.x - p[0], q.y - p[1]) < 7)) continue;
      route.extend(s + 80, s);
      put(car, route, s, p);
      return true;
    }
    return false;
  }

  const yard = [];
  /** gates (a road one sees along for hundreds of metres; KeiSim Next only): a car that has left comes in again where a
   *  lane begins, {lane id: share}, and only there where the ego does not see it: far ahead, or behind it. */
  function enter(car, ego) {
    const ids = Object.keys(gates).map(Number); let x = rnd() * ids.reduce((a, i) => a + gates[i], 0), L = null;
    for (const i of ids) { x -= gates[i]; if (x < 0) { L = lanes.find((l) => l.id === i); break; } }
    if (!L) return false;
    const route = new Route(L, rnd, car.kind === 1 ? truckLanes : null), s = 4, p = route.pointAt(s), dx = p[0] - ego.x, dy = p[1] - ego.y;
    const far = Math.hypot(dx, dy), off = Math.abs(wrap(Math.atan2(dy, dx) - ego.yaw));
    if (far < 40 || (far < 560 && off < 1.6)) return false;
    if (cars.some((c) => c !== car && c.xy && Math.hypot(c.xy[0] - p[0], c.xy[1] - p[1]) < 24)) return false;
    route.extend(s + 80, s); put(car, route, s, p); car.v = Math.max(car.v, 8); return true;
  }

  /** Car `car` now at route position s (point p) of `route`, with nothing of where it was. */
  function put(car, route, s, p) {
    Object.assign(car, { route, s, seg: route.segAt(s), xy: p, yaw: route.headingAt(s), stuck: 0, ssDone: null, lcp: null,
      shift: 0, shiftV: 0, shiftTgt: 0, leftWait: 0,             // moved right inside its lane for a bicycle (m)
      pkGo: null, pkProf: null });                                // passing parked cars (group id, its stretch)
  }

  /** The lane back from a road that ends: lane id -> the lane of that road starting where it ends. */
  const backOf = new Map();
  for (const L of roadLanes) {
    if (!deadEnd(L)) continue;
    const B = roadLanes.find((o) => o !== L && o.road === L.road && o.from === L.to);
    if (B) backOf.set(L.id, B);
  }

  /** Car c, standing at the end of a road that ends where the ego can see it, turns round: it is shown at the start
   *  of the lane back, facing the other way, if nobody going that way (nor the ego) is within 10 m of that spot. */
  function turnRound(c, ego) {
    const B = backOf.get(c.route.last.lane.id);
    if (!B || (c.kind === 1 && truckLanes && !truckLanes.has(B))) return false;
    const s = c.L / 2 + END.STOP, route = new Route(B, rnd, c.kind === 1 ? truckLanes : null);
    const p = route.pointAt(s), h = route.headingAt(s);
    const near = (x, y, yaw) => Math.hypot(x - p[0], y - p[1]) < 10 && Math.cos(yaw - h) > 0;
    if (ego && near(ego.x, ego.y, ego.yaw)) return false;
    if (cars.some((o) => o !== c && near(o.xy[0], o.xy[1], o.yaw))) return false;
    route.extend(s + 80, s);
    put(c, route, s, p);
    c.v = 0;
    return true;
  }

  function spawn(ego) {
    cars.length = 0; yard.length = 0;
    for (let i = 0; i < count; i++) {
      const [L, W, H, kind] = sampleDims();
      const vf = 0.8 + 0.25 * rnd();
      const c = COLORS[Math.floor(rnd() * COLORS.length)].map((x) => Math.max(0, Math.min(255, x * (0.9 + 0.18 * rnd()))));
      const car = { id: i, L, W, H, kind, rgb: c, vf, v: 0, brake: false };
      if (place(car, ego, 30)) {
        car.v = (0.3 + 0.5 * rnd()) * 10 * vf;
        cars.push(car);
      }
    }
  }

  const push = (m, k, e) => { if (!m.has(k)) m.set(k, []); m.get(k).push(e); };

  /** Who is where: cars on every lane (front first, with the connector they take next), on every connector, and the
   *  signal phases of the approaches of the cars inside every signalised junction (keisim box_occupants: a car past
   *  its stop line that is still moving, i.e. went in at the end of yellow, counts too; with boxFix also one standing
   *  there). The ego is placed by its
   *  route (egoNav); inside a signalised junction without one, it blocks every approach. */
  function occupancy(ego, en) {
    const onLane = new Map(), onConn = new Map(), box = new Map();
    for (const c of cars) {
      const g = c.route.segs[c.seg];
      if (g.kind === 'lane') {
        const nx = c.route.segs[c.seg + 1], s = g.lo + (c.s - g.s0);
        push(onLane, g.lane.id, { s, v: c.v, L: c.L, next: nx && nx.kind === 'conn' ? nx.conn : null, waits: c.sweepWait });
        // (boxFix, keisim TrafficConfig.box_fix: standing there too. Past its line a car here no longer obeys its light,
        // so it goes in when the cars ahead go on; one that had stopped there behind a queue in the junction set off
        // across the cars that had come in at their green while it stood)
        if (phaseOf.has(g.lane.id) && s + c.L / 2 > g.lane.len - STOP_SETBACK + 0.5 && (c.v > 1.0 || boxFix)) {
          push(box, g.lane.to, phaseOf.get(g.lane.id));
        }
      } else if (g.kind === 'change') {                // on both lanes while it changes (mid-lane: no box)
        const a = c.route.localOn(g, c.s), nx = c.route.segs[c.seg + 2];
        push(onLane, g.from.id, { s: a, v: c.v, L: c.L, next: null, waits: c.sweepWait });
        push(onLane, g.to.id, { s: linkMap(g.from, g.to, a), v: c.v, L: c.L, next: nx && nx.kind === 'conn' ? nx.conn : null,
          waits: c.sweepWait });
      } else {
        push(onConn, g.conn, { s: c.s - g.s0, v: c.v, L: c.L, waits: c.sweepWait });
        if (phaseOf.has(g.from.id)) push(box, g.junction, phaseOf.get(g.from.id));
      }
    }
    let egoBox = null;
    if (ego) {
      const d = en && en.decision;
      let inside = false;
      if (d && d.conn) {
        if (en.s < d.sIn && en.s > d.sIn - d.lane.len) {
          push(onLane, d.lane.id, { s: d.lane.len - (d.sIn - en.s), v: ego.v, L: EGO.L, next: d.conn, ego: true });
          if (phaseOf.has(d.lane.id) && en.s + EGO.L / 2 > d.sIn - STOP_SETBACK + 0.5 && ego.v > 1.0) {
            push(box, d.junction, phaseOf.get(d.lane.id)); inside = true; egoBox = d.junction;
          }
        } else if (en.s >= d.sIn && en.s < d.sOut) {
          push(onConn, d.conn, { s: en.s - d.sIn, v: ego.v, L: EGO.L, ego: true });
          if (phaseOf.has(d.lane.id)) { push(box, d.junction, phaseOf.get(d.lane.id)); inside = true; egoBox = d.junction; }
        }
      }
      if (!inside) {
        for (const J of junctions.values()) {
          if (J.signalized && Math.hypot(ego.x - J.pos[0], ego.y - J.pos[1]) < J.radius && !(d && d.junction === J.id)) {
            push(box, J.id, -1);                     // the ego (approach unknown): blocks everyone
          }
        }
      }
    }
    for (const l of onLane.values()) l.sort((a, b) => b.s - a.s);
    return { onLane, onConn, box, egoBox };
  }

  /** Nothing of car c touches the standing ego on the next 30 m of its path (half a metre to spare). */
  function clearOf(c, ego) {
    for (let a = 0; a <= 30; a++) {
      const p = c.route.pointAt(c.s + a), dx = p[0] - ego.x, dy = p[1] - ego.y;
      const f = dx * Math.cos(ego.yaw) + dy * Math.sin(ego.yaw), l = -dx * Math.sin(ego.yaw) + dy * Math.cos(ego.yaw);
      if (Math.abs(f) < (EGO.L + c.W) / 2 + 0.5 && Math.abs(l) < (EGO.W + c.W) / 2 + 0.5) return false;
    }
    return true;
  }

  /** A car with priority at a junction whose minor road the town names (J.minor): when the ego comes out of that road
   *  over its connector b without stopping. One that stands, or slows down before its line, does not count: the car goes
   *  first, as the sign says (waiting for it, too, left both of them standing). turn: the ego turns right at the lights,
   *  and counts from where it drives on past its waiting point. */
  function egoRolls(b, s2, occ, early, turn) {
    const on = (occ.onConn.get(b) || []).find((o) => o.ego), at = on || (occ.onLane.get(b.from.id) || []).find((o) => o.ego && o.next === b);
    if (!at) return Infinity;
    const front = at.s + at.L / 2 - (on ? 0 : b.from.len); if (turn) return front < b.wait + 0.3 || at.v < 0.8 || front - at.L > s2 + 1.5 ? Infinity : arrival(Math.max(s2 - front, 0), at.v, b.speed ? 1.05 * b.speed : VMAX);
    const line = (b.from.stopSign ?? b.from.len) - b.from.len;
    const off = front > line + 0.5 ? 0.5 : early && egoGain > 0.15 && front > line - 2 ? 0.7 : 2;      // m/s: it comes
    if (at.v < off || front - at.L > s2 + 1.5) return Infinity;
    return arrival(Math.max(s2 - front, 0), at.v, b.speed ? 1.05 * b.speed : VMAX);
  }

  /** keisim Traffic.min_arrival: earliest time a car with priority over connector `conn` can be in its crossing
   *  (0: already in it). Cars that will stop at their red / yellow line do not count, nor do cars queued behind one
   *  that stands still to go elsewhere (e.g. an oncoming car waiting to turn right itself). A car standing for one its
   *  body would touch (waits: sweepWait) does not come, nor do the cars behind it on b and on the lane before b. */
  function minArrival(conn, t, occ, yields = conn.yields) {
    let best = Infinity;
    for (const { b, there: s2, onlyInside, rolls, turn } of yields) {
      if (rolls) { best = Math.min(best, egoRolls(b, s2, occ, conn.early, turn)); continue; }
      const vmax = b.speed ? 1.05 * b.speed : VMAX;           // lane graph: the connector's speed limit
      const on = occ.onConn.get(b) || [];
      let held = -Infinity;                                   // the front one of the cars on b standing for a car
      for (const o of on) if (o.waits) held = Math.max(held, o.s);
      for (const o of on) {
        if (o.waits || o.s < held) continue;                  // it and the cars behind it do not come
        if (o.s - o.L / 2 > s2 + 1.5) continue;              // its rear is past the crossing
        const d = s2 - (o.s + o.L / 2);
        best = Math.min(best, d < 3 ? 0 : arrival(d, o.v, vmax, o.ego));
      }
      if (held > -Infinity) continue;
      const pred = b.from;
      if (onlyInside) {                                       // it waits at its entry for the cars on conn: only the
        for (const o of occ.onLane.get(pred.id) || []) {      // ones past it (their centre may be on the approach)
          const front = o.s + o.L / 2 - pred.len;
          if (o.next === b && front > ENTRY_PAST && !o.waits) best = Math.min(best, arrival(s2 - front, o.v, vmax, o.ego));
        }
        continue;
      }
      // a car standing at the entry of one of pred's other connectors blocks the whole approach lane
      if (pred.next.some((x) => x.conn !== b && (occ.onConn.get(x.conn) || []).some((e) => e.v < 0.5 && e.s < 4))) continue;
      const J = junctions.get(pred.to), ph = phaseOf.get(pred.id);
      const sig = ph === undefined ? TL.GREEN : signalState(J, ph, t);
      for (const o of occ.onLane.get(pred.id) || []) {     // front first
        if (o.next !== b) {
          if (o.v < 0.5) break;                               // standing to go elsewhere: the rest queue behind
          continue;
        }
        if (o.waits) break;                                   // standing for a car its body would touch: so do the rest
        const front = o.s + o.L / 2;
        if (!(sig !== TL.GREEN && willStop(sig, pred.len - STOP_SETBACK - front, o.v, o.ego))) {
          best = Math.min(best, arrival(pred.len - front + s2, o.v, vmax, o.ego));
        }
        break;                                                // the cars behind it arrive later
      }
    }
    if (bikes) for (const { b, there: s2 } of yields) best = Math.min(best, bikes.arrival(b, s2, t));
    return best;
  }

  /** keisim TrafficConfig.npc_axles (Traffic._axles_pose): car c's pose at route position s with both axles on its
   *  path (AXLE x its length behind and ahead), the centre half way between them, heading along them -> [[x, y], yaw].
   *  On a turn the body cuts in a little instead of turning about its centre on the path, where the tail swings out as
   *  far as the nose (keisim: two trucks turning left swung their rear into the car passing beside them). Behind the
   *  route's start the rear point goes on along its first piece. */
  function axlesPose(c, s) {
    const a = AXLE * c.L;
    let R;
    if (s - a >= 0) R = c.route.pointAt(s - a);
    else { const p = c.route.pointAt(0), h = c.route.headingAt(0); R = [p[0] + (s - a) * Math.cos(h), p[1] + (s - a) * Math.sin(h)]; }
    const F = c.route.pointAt(s + a);
    return [[(R[0] + F[0]) / 2, (R[1] + F[1]) / 2], Math.atan2(F[1] - R[1], F[0] - R[0])];
  }

  /** The nearest car (or the ego) ahead on the car's path: its centre within 1.9 m of a path point. Lane graph towns
   *  also test the circles at the front and back of every body (half a width in from each end, like keisim's
   *  vehicle_circles): at their big junctions a right turn waits deeper inside, where the left turn from the same
   *  lane passes its rear without coming near its centre.
   *  sweep (keisim TrafficConfig.npc_sweep, traffic.sweep_gaps): a car whose path turns sharply also places its body
   *  (its box along the path's heading) at the points of its path out to SWEEP.AHEAD, against the standing cars the
   *  test above missed there; on a sharp turn a long car's front corner swings out past it (keisim bigjunction
   *  3009/9801: a truck turning left drove its corner into the ego standing at its right turn). Not against a car that
   *  waits for this one (its leader at the last step): the two would wait for each other. With axles the box sits as
   *  the bodies do (axlesPose), and the cars beside the body count too, not only those ahead of its centre (keisim
   *  suburban 2008/9851: a truck turning right cut in on a car standing beside it).
   *  egoReach (option): how far from the path the ego's centre still counts, instead of 1.9 m (wide one-way streets, where
   *  the ego keeps further to the left than the cars, whose line is the middle: they drove past it and into its side).
   *  Returns { gap, vl, who (the leader: a car's id, -1 the ego, null none), swept (found by the body test) }. */
  function leader(c, ego) {
    let gap = Infinity, vl = 0, who = null, swept = false;
    const others = cars.filter((o) => o !== c && Math.abs(o.xy[0] - c.xy[0]) < LOOK + 8 && Math.abs(o.xy[1] - c.xy[1]) < LOOK + 8)
      .map((o) => ({ xy: o.xy, yaw: o.yaw, v: o.v, L: o.L, W: o.W, id: o.id, lead: o.leadId }));
    if (ego) others.push({ xy: [ego.x, ego.y], yaw: ego.yaw, v: ego.v, L: EGO.L, W: EGO.W, id: -1, lead: null });
    if (!others.length) return { gap, vl, who, swept };
    if (graph || bikes) {                                    // (with bicycles a car may stand across a junction, behind a rider)
      for (const o of others) {
        const e = o.L / 2 - o.W / 2, ux = Math.cos(o.yaw) * e, uy = Math.sin(o.yaw) * e;
        o.ends = [[o.xy[0] - ux, o.xy[1] - uy], [o.xy[0] + ux, o.xy[1] + uy]];
      }
    }
    const moved = (bikes || parked) && (c.shift > 1e-3 || c.shiftTgt > 1e-3 || !!c.pkProf);   // right of its line
    for (let a = 1.0; a <= LOOK; a += 1.5) {
      const p = c.route.pointAt(c.s + a);
      if (moved) {                                            // keisim Traffic._shifted_paths: the line it will drive
        const o = shiftAt(c, a);
        const h = c.route.headingAt(c.s + a);
        p[0] += Math.sin(h) * o; p[1] -= Math.cos(h) * o;
      }
      for (const o of others) {
        if (Math.abs(o.xy[0] - p[0]) > 2.6 + (o.ends ? o.L / 2 : 0) || Math.abs(o.xy[1] - p[1]) > 2.6 + (o.ends ? o.L / 2 : 0)) continue;
        let g = Infinity;
        const reach = o.id === -1 ? egoReach : 1.9;
        if (Math.hypot(o.xy[0] - p[0], o.xy[1] - p[1]) < reach) g = a - c.L / 2 - o.L / 2;
        else if (o.ends && o.ends.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < reach)) g = a - c.L / 2 - o.W / 2;
        if (g < Infinity) o.seen = true;
        if (g < gap) {
          gap = g;
          vl = o.v * Math.cos(wrap(o.yaw - c.route.headingAt(c.s + a)));
          who = o.id;
        }
      }
      if (gap < Infinity && a > gap + 8) break;
    }
    if (sweep) {
      const hl = c.L / 2, hw = c.W / 2, ux = Math.cos(c.yaw), uy = Math.sin(c.yaw);
      const near = others.filter((o) => !o.seen && Math.abs(o.v) < SWEEP.STAND && o.lead !== c.id &&
        (o.xy[0] - c.xy[0]) * ux + (o.xy[1] - c.xy[1]) * uy > (axles ? -hl : -0.5) &&   // (axles: beside the body too)
        Math.hypot(o.xy[0] - c.xy[0], o.xy[1] - c.xy[1]) < SWEEP.AHEAD + hl + o.L / 2 + 2);
      if (near.length) {
        let k = 0, h0 = c.route.headingAt(c.s);
        for (let a = 1; a <= SWEEP.AHEAD; a += 1) {         // the sharpest bend: how far the front corner swings out
          const h1 = c.route.headingAt(c.s + a);
          k = Math.max(k, Math.abs(wrap(h1 - h0)));
          h0 = h1;
        }
        if (hl * hl * k / 2 > SWEEP.MIN) {
          const box = (a) => {                                // the body with its centre a m along the path
            const [p, h] = axles ? axlesPose(c, c.s + a) : [c.route.pointAt(c.s + a), c.route.headingAt(c.s + a)];
            if (moved) { const o = shiftAt(c, a); p[0] += Math.sin(h) * o; p[1] -= Math.cos(h) * o; }
            return [p[0], p[1], h, hl, hw];
          };
          for (const o of near) {
            const B = [o.xy[0], o.xy[1], o.yaw, o.L / 2, o.W / 2];
            for (let a = 0; a <= SWEEP.AHEAD && a < gap; a += 1) {
              if (!boxesOverlap(box(a), B)) continue;
              let lo = Math.max(a - 1, 0), hi = a;           // where it first touches (to 6 cm)
              if (a > 0) for (let i = 0; i < 4; i++) { const m = (lo + hi) / 2; if (boxesOverlap(box(m), B)) hi = m; else lo = m; }
              const g = a > 0 ? lo : 0;
              if (g < gap) {
                gap = g;
                vl = o.v * Math.cos(wrap(o.yaw - c.route.headingAt(c.s + g)));
                who = o.id; swept = true;
              }
              break;
            }
          }
        }
      }
    }
    return { gap, vl, who, swept };
  }

  /** Lane graph: the cars on every lane, {c, s (lane-local centre), v, L}: on a piece of it, changing into or out of
   *  it, or on a connector into it (s < 0: just out of the junction behind). */
  function byLane() {
    const m = new Map();
    for (const c of cars) {
      const g = c.route.segs[c.seg];
      if (g.kind === 'lane') push(m, g.lane.id, { c, s: g.lo + c.s - g.s0, v: c.v, L: c.L });
      else if (g.kind === 'change') {
        const a = c.route.localOn(g, c.s);
        push(m, g.from.id, { c, s: a, v: c.v, L: c.L });
        push(m, g.to.id, { c, s: linkMap(g.from, g.to, a), v: c.v, L: c.L });
      } else push(m, g.conn.to.id, { c, s: c.s - g.s0 - g.conn.len, v: c.v, L: c.L });
    }
    return m;
  }

  /** keisim Traffic._lane_change_gaps: a car about to change lanes needs room in the target lane (changeRoom; the ego
   *  counts too), checked from max(LC.CHECK, its stopping distance) before the start. Without room the start moves on
   *  (LC.PUSH, while the window lasts) and the car falls in behind the car in the way ahead of it; at the window's end
   *  it stops 1 m short of the start and waits. The cars in the target lane leave a gap to a car waiting there (ファス
   *  ナー合流) and follow a car once it has begun to change into their lane. A car that has waited LC.GIVE_UP s, or comes
   *  to its start too fast without room, stays in its lane (not on a ramp, which ends: it waits where it is).
   *  Returns Map(car -> {gap, vl}): virtual leaders for the IDM. */
  function laneChangeGaps(dt, ego) {
    const out = new Map(), waiting = [];
    let idx = null;
    const index = () => idx || (idx = byLane());
    const setGap = (c, g, v) => { const o = out.get(c); if (!o || g < o.gap) out.set(c, { gap: g, vl: v }); };
    const laneCars = (B, exclude) => {
      const list = (index().get(B.id) || []).filter((o) => o.c !== exclude);
      if (ego) {
        const pr = projectOn(B, [ego.x, ego.y]);
        if (Math.abs(pr.lat) < B.width / 2 + 0.3 && pr.s < B.len && Math.cos(ego.yaw - laneHeading(B, pr.s)) > 0.5) {
          list.push({ c: null, s: pr.s, v: ego.v, L: EGO.L });
        }
      }
      return list;
    };
    for (const c of cars) {
      const R = c.route, k = c.seg, g = R.segs[k];
      let P = null, ch = null;
      if (g.kind === 'lane' && R.segs[k + 1] && R.segs[k + 1].kind === 'change') { P = g; ch = R.segs[k + 1]; }
      else if (g.kind === 'change' && R.segs[k - 1] && R.segs[k - 1].kind === 'lane' &&
               !(c.lcp && c.lcp.go && c.lcp.from === g.from && c.lcp.to === g.to)) {
        P = R.segs[k - 1]; ch = g;                       // in a change it has not started (too fast, or no plan yet)
      }
      if (!ch) { if (g.kind !== 'change') c.lcp = null; continue; }
      const A = P.lane, B = ch.to, local = ch === g ? R.localOn(g, c.s) : P.lo + c.s - P.s0;
      let p = c.lcp;
      if (!p || p.from !== A || p.to !== B) {           // the plan, made when first needed (keisim Traffic._lc_plan)
        let w = changeWindow(A, local + 2, B);
        if (!w && !A.next.length) w = { aMin: local + 2, aMax: local + 2, lc: Math.max(5, Math.min(LC.MIN, A.len - local - 2)) };
        if (!w) { R.stay(P); c.lcp = null; c.seg = R.segAt(c.s); continue; }     // too late: on along its lane
                                                                                  // (a ramp ends: it merges where it is)
        p = c.lcp = { from: A, to: B, aMin: w.aMin, aMax: w.aMax, lc: w.lc, go: false, wait: 0 };
        ch = R.retime(ch, w.aMin, w.lc, w.aMin, w.aMax);
      }
      if (p.go) continue;                                // under way
      const d = ch.a0 - local;
      const deadEnd = !A.next.length;                    // a ramp: it has to merge
      if (d <= 0.3 || (p.wait > LC.GIVE_UP && !deadEnd)) {
        if (ch.a0 < p.aMax && d <= 0.3) R.retime(ch, Math.min(p.aMax, local + LC.PUSH_TO), p.lc, p.aMin, p.aMax);
        else if (deadEnd) { p.aMax = local + 0.5; R.retime(ch, p.aMax, p.lc, p.aMin, p.aMax); }
        else { R.stay(P); c.lcp = null; }
        c.seg = R.segAt(c.s);
        continue;
      }
      if (d > Math.max(LC.CHECK, c.v * c.v / 6 + 3)) continue;   // not yet (checked from where it could stop)
      const sE = linkMap(A, B, local);
      const bad = laneCars(B, c).filter((o) => !changeRoom(o.s - sE, o.v, o.L, c.v, c.L));
      if (!bad.length) {
        if (d < 1.5) { p.go = true; if (A.kind === 'ramp') rampPassages++; else if (B.kind !== 'ramp') laneChanges++; }
        continue;
      }
      if (d < LC.PUSH && ch.a0 < p.aMax) ch = R.retime(ch, Math.min(p.aMax, local + LC.PUSH_TO), p.lc, p.aMin, p.aMax);
      for (const o of bad) {
        const dx = o.s - sE;
        if (dx > 0) setGap(c, Math.max(dx - (c.L + o.L) / 2, 0.05), o.v);
      }
      if (ch.a0 >= p.aMax - 1e-6) {
        setGap(c, ch.a0 - 1 - local + IDM.s0, 0);        // the IDM stands still s0 behind the gap: 1 m before the start
        if (ch.a0 - local < 4 && c.v < 1) { waiting.push({ c, B, s: sE, L: c.L }); p.wait += dt; }
      }
    }
    for (const w of waiting) {                           // a gap for the car waiting to change in
      for (const o of index().get(w.B.id) || []) {
        const g = w.s - o.s - (o.L + w.L) / 2;
        if (o.c !== w.c && g > 1.0) setGap(o.c, g, 0);  // fully behind it (the ones beside it go on)
      }
    }
    for (const c of cars) {                              // followers of a car that has begun to change into their lane
      const g = c.route.segs[c.seg];
      if (g.kind !== 'change') continue;
      const sB = linkMap(g.from, g.to, c.route.localOn(g, c.s));
      for (const o of index().get(g.to.id) || []) {
        if (o.c !== c && o.s < sB) setGap(o.c, Math.max(sB - o.s - (o.L + c.L) / 2, 0.05), c.v);
      }
    }
    return out;
  }

  /** keisim Traffic._speed_limits: the speed limit where the car is, eased down at 1.5 m/s^2 toward lower limits up
   *  to 40 m ahead (front bumper), so that it enters a slower road at that road's limit (lane graph towns). */
  function speedLimit(c) {
    const segs = c.route.segs, sp = (g) => (g.kind === 'lane' ? g.lane.speed : g.kind === 'conn' ? g.conn.speed : g.from.speed);
    let v = sp(segs[c.seg]), d = segs[c.seg].s1 - c.s - c.L / 2;
    for (let j = c.seg + 1; j < segs.length && d <= 40; j++) {
      const g = segs[j];
      if (g.kind !== 'change' && sp(g) < v) v = Math.min(v, Math.sqrt(sp(g) ** 2 + 3 * Math.max(d, 0)));
      d += g.s1 - g.s0;
    }
    return v;
  }

  const kinks = new Map();
  /** Where a lane's line turns sharply (imported towns: a folded end, a corner without an arc) -> arc lengths. */
  function kinksOf(L) {
    let k = kinks.get(L);
    if (k) return k;
    k = [];
    const head = (s) => {                                     // heading of the piece of the line under s
      let i = 0;
      while (i + 2 < L.pts.length && L.cum[i + 1] <= s) i++;
      return Math.atan2(L.pts[i + 1][1] - L.pts[i][1], L.pts[i + 1][0] - L.pts[i][0]);
    };
    for (let i = 1; i + 1 < L.pts.length; i++) {              // (3 m before against 3 m after: a tight bend made of
      const d = head(L.cum[i] + 3) - head(L.cum[i] - 3);      //  several small corners counts as well)
      if (Math.abs(Math.atan2(Math.sin(d), Math.cos(d))) > 0.2 && !(k.length && L.cum[i] - k[k.length - 1] < 1)) k.push(L.cum[i]);
    }
    kinks.set(L, k);
    return k;
  }

  /** A car and a rider that go one behind the other, not side by side: through a right turn of the car (a rider on
   *  the same connector, or beside the car on its lane within 15 m of the turn: the car's tail swings left), and near
   *  kinks and tight bends of their lane's line (kinksOf). -> how far the car is ahead of the rider along the way
   *  (m; over SINGLE_AHEAD the car goes first and no longer minds that rider, else it follows the rider), or null. */
  function single(c, r) {
    const g = c.route.segs[c.seg], nx = c.route.segs[c.seg + 1];
    if (g.kind === 'change') return null;
    const cc = g.kind === 'conn' ? g.conn : nx && nx.kind === 'conn' && g.s1 - c.s < 15 ? nx.conn : null;
    if (cc && cc.turn === 'right') {
      const rb = r.piece === cc ? r.laneS
        : r.piece === cc.from && cc.from.len - r.laneS < 15 ? r.laneS - cc.from.len : null;   // (its tail swings left)
      if (rb !== null) return (g.kind === 'conn' ? c.s - g.s0 : c.s - g.s1) - rb;
    }
    const L = g.kind === 'lane' ? g.lane : g.conn.to, si = g.kind === 'lane' ? g.lo + (c.s - g.s0) : c.s - g.s1;
    if (g.kind === 'conn' && r.piece !== L && r.piece !== g.conn) return null;   // they come from different sides
    if (g.kind === 'lane' && r.piece !== L) {                 // the rider is still in the junction the car has left:
      const pv = c.route.segs[c.seg - 1];                     // behind it only if the car came the same way
      if (!pv || pv.kind !== 'conn' || pv.conn !== r.piece) return null;
    }
    const rs = r.piece === L ? r.laneS : r.piece.to === L ? r.laneS - r.piece.len : null;
    if (rs === null) return null;
    for (const k of kinksOf(L)) if (si > k - 14 && si < k + 5 + c.L / 2 && rs > k - 14 && rs < k + 6) return si - rs;
    return null;
  }

  /** Lanes a and b are the same road's (the same lane, or lanes of the same direction side by side). */
  const sameRoad = (a, b) => !!a && !!b && (a === b || (a.siblings || []).includes(b));

  /** keisim TrafficConfig.bike_defer (Traffic._bike_defer): the riders whose future (bicycles.circles' predict) car c,
   *  on connector piece g, leaves out: braking or standing for a car on a connector of the same junction (r.leadOwn:
   *  c itself or another), so they will not ride on into it as predicted; from another approach, coming across or
   *  towards the car, and not leaving by its exit (a rider following it from its own approach has it as its lead too;
   *  one going straight on into the road a left turn goes into falls in beside the car). Each had braked for the
   *  other's future: a right turn and a rider coming straight on from the other way stopped nose to nose in the
   *  junction, the car's body across the rider's line, for good (keisim bigjunction 3005/9800). The car keeps BIKE.MIN
   *  from where the rider is. -> Set of riders, or null. */
  function deferred(c, g, near) {
    let out = null;
    for (const r of near) {
      const o = r.leadOwn;
      if (!o || !o.route || !o.route.segs) continue;            // (a car: not the ego, a rider or a parked car)
      const og = o.route.segs[o.seg];
      if (!og || og.kind !== 'conn' || og.junction !== g.junction) continue;
      if (Math.cos(r.yaw - c.yaw) >= 0.5) continue;
      const nx = bikes.nextPiece(r);
      const came = r.piece.turn ? r.piece.from : r.piece, exit = r.piece.turn ? r.piece.to : nx && nx.turn ? nx.to : null;
      if (sameRoad(came, g.conn.from) || sameRoad(exit, g.conn.to)) continue;
      (out || (out = new Set())).add(r);
    }
    return out;
  }

  /** keisim Traffic._bike_gaps for one car -> {gap, vl: the bicycle it follows (gap Infinity: none), vcap: the speed
   *  to pass one at, stop: the gap to its stop for a rider beside it before a left turn}. It also moves the car's
   *  shift (how far right of its line it drives). bc: the riders' circles, with where they will be shortly. pk: the
   *  parked cars' rules for it (parkedRules: how far out round them; or null). */
  function bikeRules(c, dt, bc, pk = null) {
    const res = { gap: Infinity, vl: 0, vcap: Infinity, stop: Infinity };
    const hl = c.L / 2, hw = c.W / 2, g = c.route.segs[c.seg], clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
    const near = bikes.riders.filter((r) => Math.abs(r.x - c.xy[0]) < 60 && Math.abs(r.y - c.xy[1]) < 60);
    const room = new Map();                                   // how far the car can move over where each rider is
    let target = 0, held = false, mine = [];
    if (near.length && g.kind === 'lane' && g.lane.kind === 'road') {
      const L = g.lane, si = g.lo + (c.s - g.s0);
      const cap = Math.max(0, bikes.halfWidth(L) - hw - BIKE.KEEP);
      mine = near.filter((r) => r.piece === L);
      for (const r of mine) {
        const ahead = r.laneS - si - hl - BIKE.HALF;          // front bumper to the bicycle's rear wheel
        const behind = si - r.laneS - hl - BIKE.HALF;         // rear bumper to its front wheel
        let sDone = r.laneS;                                  // where it will be once the car is past: not into the junction
        if (behind < BIKE.OUT[0]) sDone += r.v * (BIKE.OUT[0] - behind) / Math.max(Math.max(c.v, r.v + BIKE.PASS_DV) - r.v, 1);
        const cc = cap * clamp((L.len - sDone - BIKE.END[0]) / (BIKE.END[1] - BIKE.END[0]), 0, 1);
        room.set(r, cc);
        const want = Math.min(Math.max(hw + 0.3 + BIKE.FREE + 0.05 - r.side, 0), cc);
        const f = ahead > 0 ? (BIKE.IN[0] - ahead) / (BIKE.IN[0] - BIKE.IN[1])
          : behind > 0 ? (BIKE.OUT[1] - behind) / (BIKE.OUT[1] - BIKE.OUT[0]) : 1;
        target = Math.max(target, want * clamp(f, 0, 1));
      }
      // 巻き込み確認: before a left turn, a rider beside the car (or there within LEFT_T s) goes first
      const nx = c.route.segs[c.seg + 1];
      if (mine.length && nx && nx.kind === 'conn' && nx.conn.turn === 'left' && L.len - si < BIKE.LEFT + hl) {
        const d = (phaseOf.has(L.id) ? L.len - STOP_SETBACK : L.len) - si - hl;
        if (d > -0.5) {
          for (const r of mine) {
            const ds = r.laneS - si;
            if (!(ds > -(hl + BIKE.HALF + BIKE.LEFT_T * r.v + 1) && ds < hl + BIKE.HALF + 1)) continue;
            if (r.v < 0.3 && (ds < -(hl + BIKE.HALF) || c.leftWait > BIKE.LEFT_WAIT)) continue;   // standing behind, or for good
            if (r.v < 0.3 && c.v < 0.3) c.leftWait += dt;
            res.stop = d - 0.6; held = true;
            break;
          }
        }
      }
    }
    if (!mine.length || (!held && c.v > 1)) c.leftWait = 0;
    if (c.shift > 0) {                                        // beside a bicycle, wherever it is by now: stay over
      // (with parked cars: no further out than inside its lane, not on over the centre line once past them)
      const hold = parked && g.kind === 'lane' && g.lane.kind === 'road' && !(pk && pk.swing)
        ? Math.min(c.shift, Math.max(bikes.halfWidth(g.lane) - hw - BIKE.KEEP, 0)) : c.shift;
      const ux = Math.cos(c.yaw), uy = Math.sin(c.yaw);
      for (const r of near) {
        const dx = r.x - c.xy[0], dy = r.y - c.xy[1], lon = dx * ux + dy * uy, lat = dy * ux - dx * uy;
        if (lon > -(hl + BIKE.HALF + BIKE.OUT[0]) && lon < hl + BIKE.HALF + 2 && lat > 0 && lat < hw + 2.2) {
          room.set(r, Math.max(room.get(r) || 0, c.shift));
          target = Math.max(target, hold);
        }
      }
    }
    // sideways: towards the target at RATE at most, gently; back to its line as it drives on (BACK per metre); out
    // round parked cars too (the larger of the two, at their rates)
    if (pk) target = Math.max(target, pk.target);
    integrateShift(c, target, dt, !!(pk && pk.swing));
    if (!near.length) return res;
    const obs = bc.filter((o) => Math.abs(o.x - c.xy[0]) < 60 && Math.abs(o.y - c.xy[1]) < 60);
    // riders on its path: with less than MIN beside them the car follows, with less than FREE it passes slowly
    const n = BIKE_PATH.length, px = new Float64Array(n), py = new Float64Array(n);
    for (let i = 0; i < n; i++) { const p = c.route.pointAt(c.s + BIKE_PATH[i]); px[i] = p[0]; py[i] = p[1]; }
    const h0 = c.route.headingAt(c.s), less = (o) => room.get(o.own) || 0;
    const behind = new Set();                                 // one behind the other, and the car is ahead: the rider
    for (const r of near) {                                   // waits for it, so the car does not wait for the rider
      const l = single(c, r);
      if (l === null) continue;
      if (l > SINGLE_AHEAD) { behind.add(r); continue; }
      const gp = Math.max(-l - hl - BIKE.HALF, 0);            // the rider is ahead: follow it
      if (gp < res.gap) { res.gap = gp; res.vl = r.v; }
    }
    const defer = bikeDefer && g.kind === 'conn' ? deferred(c, g, near) : null;
    const skip = (o) => behind.has(o.own) || (defer !== null && o.pred && defer.has(o.own));
    const a = corridorGap(px, py, BIKE_PATH, n, px[0], py[0], h0, hl, hw, obs, (o) => (skip(o) ? -Infinity : BIKE.MIN - less(o)));
    const f = corridorGap(px, py, BIKE_PATH, n, px[0], py[0], h0, hl, hw, obs, (o) => (skip(o) ? -Infinity : BIKE.FREE - less(o)));
    if (a.gap < res.gap) { res.gap = a.gap; res.vl = a.v; }
    if (f.gap < Infinity) res.vcap = Math.sqrt(Math.max(BIKE.PASS_V, f.v + BIKE.PASS_DV) ** 2 + 3 * Math.max(f.gap, 0));
    return res;
  }

  // ------------------------------------------------------------------ parked cars (option parked: src/parked.js)
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

  /** How far right of its line car c will drive a m ahead (keisim Traffic._shifted_paths): round the parked cars it
   *  passes (c.pkProf: path positions of their rear and front, how far out) only, back in at PK.BACK per metre past
   *  them; else all of its shift while it moves over or holds beside a rider, what is left of it on the way back. */
  function shiftAt(c, a) {
    const P = c.pkProf;
    if (P) {
      const sp = c.s + a, ahead = P.lo - (sp + c.L / 2), behind = (sp - c.L / 2) - P.hi;
      const f = ahead > 0 ? (PK.IN[0] - ahead) / (PK.IN[0] - PK.IN[1]) : behind > 0 ? (PK.OUT[1] - behind) / (PK.OUT[1] - PK.OUT[0]) : 1;
      return Math.max(P.need * clamp(f, 0, 1), Math.max(c.shift - PK.BACK * a, 0));
    }
    const back = Math.max(c.shift - 0.10 * a, c.shift * Math.exp(-1.6 * a / Math.max(c.v, 1)));
    return c.shiftTgt >= c.shift - 1e-3 ? Math.max(c.shift, c.shiftTgt) : Math.max(back, c.shiftTgt);
  }

  /** keisim Traffic._integrate_shift for one car: sideways towards the target at BIKE.RATE at most, gently, back to
   *  its line at BIKE.BACK per metre driven; swing (out round a parked car): at PK.RATE and PK.ACC, back faster. */
  function integrateShift(c, target, dt, swing) {
    const rate = swing ? Math.min(PK.RATE, 0.5 * Math.max(c.v - 0.3, 0)) : Math.min(BIKE.RATE, 0.15 * Math.max(c.v - 0.5, 0));
    const back = swing ? Math.min(PK.RATE, PK.BACK * c.v) : Math.min(BIKE.RATE, BIKE.BACK * c.v);
    const acc = swing ? PK.ACC : BIKE.ACC;
    c.shiftTgt = target;
    c.shiftV += clamp(clamp((target - c.shift) * 1.6, -back, rate) - c.shiftV, -acc * dt, acc * dt);
    if (c.v < 0.3) c.shiftV = 0;
    c.shift = Math.max(c.shift + c.shiftV * dt, 0);
    if (target <= 0 && c.shift < 0.01) { c.shift = 0; c.shiftV = 0; }
  }

  /** The cars on every lane for the parked-car rules, taken before anyone moves: lane id -> [{c, s (lane-local
   *  centre), v, L, conn (on a connector into the lane, s < 0)}]. */
  function pkIndex() {
    const m = new Map();
    for (const c of cars) {
      const g = c.route.segs[c.seg];
      if (g.kind === 'lane') push(m, g.lane.id, { c, s: g.lo + c.s - g.s0, v: c.v, L: c.L, conn: false });
      else if (g.kind === 'change') {
        const a = c.route.localOn(g, c.s);
        push(m, g.from.id, { c, s: a, v: c.v, L: c.L, conn: false });
        push(m, g.to.id, { c, s: linkMap(g.from, g.to, a), v: c.v, L: c.L, conn: false });
      } else push(m, g.conn.to.id, { c, s: c.s - g.s0 - g.conn.len, v: c.v, L: c.L, conn: true });
    }
    return m;
  }

  /** keisim Traffic._ego_on: the ego's arc length on lane L if it is in it (heading along it; also out to the right
   *  of it, round a parked car), else null. */
  function egoOn(L, ego) {
    if (!ego) return null;
    const pr = projectOn(L, [ego.x, ego.y]);
    const w = parked.width(L);
    return pr.lat < w / 2 + 0.3 && -pr.lat < w / 2 + 2.5 && pr.s < L.len && Math.cos(ego.yaw - laneHeading(L, pr.s)) > 0.5 ? pr.s : null;
  }

  /** The groups of parked cars the ego is out round (it is driven by the model, so its intent is read from where it
   *  is): from 40 m before the group (it may go out past the cars waiting behind it) to PK.OUT past it, heading
   *  along its lane, its right side over the centre line. */
  function egoPassing(ego) {
    const out = new Set();
    if (!ego) return out;
    for (const G of parked.groups) {
      const L = G.lane, c0 = G.cars[0];
      if (Math.abs(c0.x - ego.x) > 50 || Math.abs(c0.y - ego.y) > 50) continue;
      const pr = projectOn(L, [ego.x, ego.y]), w = parked.width(L);
      if (pr.s < G.sLo - 40 || pr.s > G.sHi + PK.OUT[1] + EGO.L / 2) continue;
      if (Math.cos(ego.yaw - laneHeading(L, pr.s)) < 0.5) continue;
      const right = -pr.lat;                                  // (lat: + to the left)
      if (right + EGO.W / 2 > w / 2 + 0.05 && right < w / 2 + 3) out.add(G.id);
    }
    return out;
  }

  /** keisim Traffic.parked_oncoming_clear: nobody (the cars on the other direction's lane, on the connectors into it
   *  and the lanes before those, the ego) on the passing stretch of group G, and everyone coming can stop short of
   *  it (PK.YIELD_B, PK.YIELD_D: they give way) or gets there only after tMe + PK.ONCOMING_T; with sMe (the car's
   *  position on L), nobody ahead of it in L up to PK.OUT + PK.EXIT past the group (one at a time, room to pull in).
   *  The ego is driven by the model, which may not give way: it has to get there only after tMe + PK.ONCOMING_T
   *  (unlike keisim's NPCs, which count on the expert stopping short). */
  function oncomingClear(L, G, tMe, idx, self, ego, sMe) {
    const O = G.opp;
    if (O) {
      const [lo, hi] = G.oppZone;
      const list = (idx.get(O.id) || []).filter((o) => o.c !== self);
      for (const conn of O.pred) {
        const P = conn.from, back = conn.len + P.len;
        for (const o of idx.get(P.id) || []) if (o.c !== self && !o.conn) list.push({ s: o.s - back, v: o.v, L: o.L });
      }
      let se = egoOn(O, ego);
      if (se === null && ego) {                              // (or on the lane before the junction behind it)
        for (const conn of O.pred) {
          const s2 = egoOn(conn.from, ego);
          if (s2 !== null) { se = s2 - conn.from.len - conn.len; break; }
        }
      }
      if (se !== null) list.push({ s: se, v: ego.v, L: EGO.L, ego: true });
      for (const o of list) {
        if (o.s - o.L / 2 > hi) continue;                    // past it
        if (o.s + o.L / 2 >= lo) return false;               // on the stretch
        const d = lo - o.s - o.L / 2;
        const late = d / Math.max(o.v, 0.5) >= tMe + PK.ONCOMING_T;
        if (o.ego ? !late : d < o.v * o.v / (2 * PK.YIELD_B) + PK.YIELD_D && !late) return false;
      }
    }
    if (sMe !== null) {
      const end = G.sHi + PK.OUT[1] + PK.EXIT;
      for (const o of idx.get(L.id) || []) if (o.c !== self && o.s > sMe && o.s - o.L / 2 < end) return false;
      const se = egoOn(L, ego);
      if (se !== null && se > sMe && se - EGO.L / 2 < end) return false;
    }
    return true;
  }

  /** keisim Traffic.parked_follow: may a car at sMe on L follow the car right ahead of it past group G (a convoy)?
   *  That car is passing G no more than PK.CONVOY_GAP ahead, fewer than PK.CONVOY cars have set off in this convoy,
   *  and the lane past the group has room for them all to pull back in. */
  function follow(L, G, sMe, hlMe, idx, self, ego) {
    if ((pkConvoy.get(G.id) || 0) >= PK.CONVOY) return false;
    const list = (idx.get(L.id) || []).filter((o) => o.c !== self && !o.conn).map((o) => ({ s: o.s, L: o.L, m: o.c.pkGo === G.id }));
    const se = egoOn(L, ego);
    if (se !== null) list.push({ s: se, L: EGO.L, m: egoPkGo.has(G.id) });
    const ahead = list.filter((o) => o.s > sMe).sort((a, b) => a.s - b.s);
    if (!ahead.length || !ahead[0].m) return false;
    if ((ahead[0].s - ahead[0].L / 2) - (sMe + hlMe) > PK.CONVOY_GAP) return false;
    let end = G.sHi + PK.OUT[1] + PK.EXIT;
    for (const o of ahead) {
      if (o.m) end += o.L + PK.CONVOY_ROOM;
      else if (o.s - o.L / 2 < end) return false;
    }
    return true;
  }

  /** keisim Traffic._parked_gaps for one car -> {target (how far out to the right), swing, gap (to its stop), vmax}.
   *  The nearest group of parked cars ahead or beside on its lane decides: with room for PK.CLEAR beside it inside
   *  the lane the car just moves over; else it sets off over the centre line from PK.DECIDE behind it on once the
   *  oncoming lane is clear (or right behind a car passing it: a convoy), and waits PK.WAIT behind it until then. */
  function parkedRules(c, idx, ego) {
    const res = { target: 0, swing: false, gap: Infinity, vmax: Infinity };
    c.pkProf = null;
    const g = c.route.segs[c.seg];
    const gs = g.kind === 'lane' ? parked.laneGroups.get(g.lane.id) : null;
    if (!gs) { c.pkGo = null; return res; }
    const L = g.lane, w = parked.width(L), hw = c.W / 2, hl = c.L / 2;
    const si = g.lo + (c.s - g.s0), front = si + hl, rear = si - hl;
    for (const gid of gs) {
      const G = parked.groups[gid];
      const ahead = G.sLo - front, behind = rear - G.sHi;
      if (behind > PK.OUT[1]) { if (c.pkGo === gid) c.pkGo = null; continue; }
      if (ahead > PK.IN[0] + 5) break;
      const need = Math.min(G.q + PK.CLEAR + hw, w - hw - 0.1);
      if (need > w / 2 - hw - PK.KEEP && c.pkGo !== gid) {          // over the centre line
        if (ahead > PK.DECIDE) break;
        let first = true;
        if (ahead > 0) {
          const tMe = reach(G.sHi + PK.ZONE[1] - rear, c.v, PK.PASS_V, 1.5);
          if (!oncomingClear(L, G, tMe, idx, c, ego, si)) {
            first = false;
            if (!(follow(L, G, si, hl, idx, c, ego) && oncomingClear(L, G, tMe, idx, c, ego, null))) {
              res.gap = Math.min(res.gap, ahead - PK.WAIT);
              break;
            }
          }
        }
        c.pkGo = gid;
        pkConvoy.set(gid, first ? 1 : (pkConvoy.get(gid) || 0) + 1);
        if (first) pkPasses++; else pkFollows++;
      }
      const f = ahead > 0 ? (PK.IN[0] - ahead) / (PK.IN[0] - PK.IN[1]) : behind > 0 ? (PK.OUT[1] - behind) / (PK.OUT[1] - PK.OUT[0]) : 1;
      res.target = Math.max(res.target, need * clamp(f, 0, 1));
      res.swing = true;
      c.pkProf = { lo: g.s0 + (G.sLo - g.lo), hi: g.s0 + (G.sHi - g.lo), need };
      if (ahead > -0.5 && c.shift < need - 0.25) res.vmax = Math.min(res.vmax, Math.sqrt(PK.SWING_V ** 2 + 4 * Math.max(ahead - 1, 0)));
      break;
    }
    return res;
  }

  /** The oncoming cars give way to a car out round parked cars on its side: they stop PK.GIVE_ROOM short of its
   *  passing stretch (on their lane) while it is out there (active: the groups passed now, the ego's too). */
  function giveWay(c, active, res) {
    const g = c.route.segs[c.seg];
    if (g.kind !== 'lane') return;
    const ids = parked.oppGroups.get(g.lane.id);
    if (!ids) return;
    const s = g.lo + (c.s - g.s0);
    for (const gid of ids) {
      if (!active.has(gid)) continue;
      const d = parked.groups[gid].oppZone[0] - (s + c.L / 2);
      if (d > 0 && d < 40) res.gap = Math.min(res.gap, d - PK.GIVE_ROOM);
    }
  }

  /** keisim corridor_gaps with the parked cars' circles (margin PK.MARGIN) on the line the car will drive (shiftAt):
   *  a car not yet out far enough comes up behind the parked car, one that cannot pass stops behind it. */
  function parkedGap(c) {
    const near = pkCircles.filter((o) => Math.abs(o.x - c.xy[0]) < 50 && Math.abs(o.y - c.xy[1]) < 50);
    if (!near.length) return Infinity;
    const n = BIKE_PATH.length, px = new Float64Array(n), py = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = BIKE_PATH[i], p = c.route.pointAt(c.s + a), h = c.route.headingAt(c.s + a), o = shiftAt(c, a);
      px[i] = p[0] + Math.sin(h) * o; py[i] = p[1] - Math.cos(h) * o;
    }
    return corridorGap(px, py, BIKE_PATH, n, c.xy[0], c.xy[1], c.yaw, c.L / 2, c.W / 2, near, (o) => o.m).gap;
  }

  /** Where the ego will be in 0.6, 1.2 and 1.8 s when it turns at the next junction (for the riders), or null. */
  /** The ego signals a left turn: its front within SIGNAL_D of the left turn of its next decision, or on it (the riders
   *  do not come up alongside it on its left; keisim World._ego_left_signal). */
  function egoLeft(ego, en) {
    const d = en && en.decision;
    return !!(ego && d && d.conn && d.conn.turn === 'left' && en.s + EGO.L / 2 >= d.sIn - SIGNAL_D && en.s < d.sOut);
  }

  function egoAhead(ego, en) {
    const d = en && en.decision;
    if (!ego || !d || !d.conn || d.conn.turn === 'straight' || ego.v < 0.5 || en.s < d.sIn - 12 || en.s >= d.sOut) return null;
    const out = [];
    for (const tau of [0.6, 1.2, 1.8]) {
      const a = en.s + ego.v * tau - d.sIn;
      if (a >= 0 && a <= d.conn.len) out.push(pointOn(d.conn, a));
    }
    return out;
  }

  /** keisim Traffic._crosswalk_gaps: the gap at which car c holds for the people on (or setting off over) a zebra its
   *  route crosses within 40 m: its front bumper CW.MARGIN before the zebra, or, for a turn that gives way, at its
   *  connector's wait point while the zebra of its exit is taken within CW.REACH s plus the drive on to it. Not past
   *  the zebra's start, nor when it could not stop at 6 m/s^2 any more. Infinity: nobody to wait for. */
  function crosswalkGap(c, t) {
    if (!peds.anyone(t)) return Infinity;
    const segs = c.route.segs, front = c.s + c.L / 2;
    let out = Infinity;
    for (let kk = c.seg; kk < Math.min(segs.length, c.seg + 6); kk++) {
      const sg = segs[kk];
      if (sg.s0 - front > 40) break;
      const lc = sg.kind === 'lane' ? laneCross.get(sg.lane.id) : null;
      if (!lc) continue;
      for (const [ci, a0, , u0, u1] of lc) {
        if (a0 < sg.lo - 1e-6 || a0 > sg.hi + 1e-6) continue;
        const d = sg.s0 + (a0 - sg.lo) - front;
        if (d < -0.5 || d > 40) continue;
        let g = null, x = 0;
        const pv = kk > c.seg ? segs[kk - 1] : null;
        if (pv && pv.kind === 'conn' && pv.conn.yields.length) {
          const dW = pv.s0 + pv.conn.wait - front;
          if (dW >= -0.5 && peds.blocked(ci, u0, u1, t, CW.REACH + (d - dW) / 3)) { g = Math.max(dW, 0) + IDM.s0 - 0.3; x = dW; }
        }
        if (g === null && peds.blocked(ci, u0, u1, t)) { g = d + IDM.s0 - CW.MARGIN; x = d - CW.MARGIN; }
        if (g !== null && !(c.v > 1 && x < c.v * c.v / 12)) out = Math.min(out, g);
      }
    }
    return out;
  }

  /** Someone in the car's way (keisim's corridor check, their margin beside the car): {gap: at which it stops for
   *  them, front bumper about 1.5 m before (Infinity without), vcap: the speed for passing someone who walks in the
   *  路側帯 beside its way (keisim PASS_SPEED: sqrt(PASS_SPEED^2 + 3 x the way to them))}. */
  function walkerGap(c, obst) {
    let gap = Infinity, vcap = Infinity, path = null;
    for (const p of obst) {
      if (Math.abs(p.x - c.xy[0]) > 32 || Math.abs(p.y - c.xy[1]) > 32) continue;
      if (!path) {
        path = [];
        for (let a = 0, reach = Math.min(28, c.v * c.v / 6 + 8); a <= reach; a += 1) path.push(c.route.pointAt(c.s + c.L / 2 + a));
      }
      const R = c.W / 2 + p.m, RP = c.W / 2 + PED_PASS;
      let passed = !p.pass;
      for (let a = 0; a < path.length; a++) {
        const d = Math.hypot(path[a][0] - p.x, path[a][1] - p.y);
        if (!passed && d < RP) { vcap = Math.min(vcap, Math.sqrt(PASS_SPEED * PASS_SPEED + 3 * a)); passed = true; }
        if (d < R) { gap = Math.min(gap, a + 1.0); break; }
        if (p.rem > 0) {
          const tau = Math.min(a / Math.max(c.v, 2), p.rem / Math.hypot(p.vx, p.vy));
          if (Math.hypot(path[a][0] - p.x - p.vx * tau, path[a][1] - p.y - p.vy * tau) < R) { gap = Math.min(gap, a + 1.0); break; }
        }
      }
    }
    return { gap, vcap };
  }

  function step(dt, t, ego, egoNav) {
    const occ = occupancy(ego, egoNav);
    if (ego) { egoGain += ((ego.v - egoWas) / dt - egoGain) * 0.3; egoWas = ego.v; egoStill = ego.v < 0.1 ? egoStill + dt : 0; }
    const bc = bikes ? bikes.circles(true) : null;
    lastOcc = occ;
    const lcg = graph ? laneChangeGaps(dt, ego) : null;
    // the people a car looks out for: on the road (margin PED_MARGIN beside it), walking in a 路側帯 or waiting at a
    // kerb (PED_CLOSE; the 路側帯 walkers are passed slowly: pass). The walkers on a sidewalk are out of every car's way.
    const pedObst = [];
    if (peds) for (const p of peds.people) {
      const rs = peds.roadside(p);
      if (rs || p.mode === PED.WAIT) pedObst.push({ x: p.x, y: p.y, m: PED_CLOSE + PED_R, pass: rs });
      else if (peds.onRoad(p)) {
        // (someone crossing: also where they will be when the car gets there, up to the end of their way over)
        const cr = p.mode === PED.CROSS && p.vel > 0.1, rem = cr ? Math.hypot(p.c1[0] - p.x, p.c1[1] - p.y) : 0;
        pedObst.push({ x: p.x, y: p.y, m: PED_MARGIN, pass: false, vx: cr ? Math.cos(p.yaw) * p.vel : 0,
          vy: cr ? Math.sin(p.yaw) * p.vel : 0, rem });
      }
    }
    // parked cars: every car's decision first, from where everybody is now (keisim Traffic._parked_gaps)
    let pkRes = null;
    if (parked && parked.n) {
      const idx = pkIndex();
      egoPkGo = egoPassing(ego);
      const live = new Set(egoPkGo);                          // a convoy ends with its last car
      for (const c of cars) if (c.pkGo !== null) live.add(c.pkGo);
      for (const gid of [...pkConvoy.keys()]) if (!live.has(gid)) pkConvoy.delete(gid);
      pkRes = new Map(cars.map((c) => [c, parkedRules(c, idx, ego)]));
      const active = new Set(egoPkGo);
      for (const c of cars) if (c.pkGo !== null) active.add(c.pkGo);
      if (active.size) for (const c of cars) giveWay(c, active, pkRes.get(c));
    }
    for (const c of cars) {
      const k = c.seg, g = c.route.segs[k], segs = c.route.segs;
      const v0 = graph ? c.vf * speedLimit(c) : 10 * c.vf;
      c.givingWay = false;                                    // (bikeDefer: held by a 止まれ line or a wait point now)
      // curve speed envelope over the next 30 m (keisim: sqrt(vc^2 + 4 d))
      let vmax = v0;
      for (let a = 2; a <= 30; a += 4) {
        const dh = Math.abs(wrap(c.route.headingAt(c.s + a + 2) - c.route.headingAt(c.s + a - 2)));
        if (dh > 1e-3) vmax = Math.min(vmax, Math.sqrt(LAT_ACC / (dh / 4) + 4 * a));
      }
      const ld = leader(c, ego);
      let { gap, vl } = ld;
      c.leadNext = ld.who;
      if (lcg && lcg.has(c)) { const x = lcg.get(c); if (x.gap < gap) { gap = x.gap; vl = x.vl; } }
      const pk = pkRes ? pkRes.get(c) : null;                 // parked cars: wait behind them, swing out slowly
      if (pk) {
        vmax = Math.min(vmax, pk.vmax);
        if (pk.gap < gap) { gap = pk.gap; vl = 0; }
        const pg = parkedGap(c);
        if (pg < gap) { gap = pg; vl = 0; }
      }
      // the approach: the lane piece before the next junction, the car's own or (lane changes) one ahead of it
      let apK = g.kind === 'lane' ? k : g.kind === 'change' ? k + 1 : -1;
      while (apK >= 0 && segs[apK + 1] && segs[apK + 1].kind === 'change') apK += 2;
      const ap = apK >= 0 && segs[apK] && segs[apK].kind === 'lane' && segs[apK].hi >= segs[apK].lane.len - 1e-6 ? segs[apK] : null;
      // stop line: red / yellow (if it can stop), or the box rule / a full exit at green
      c.atRed = false;
      if (ap && phaseOf.has(ap.lane.id)) {
        const d = ap.s0 + (ap.lane.len - ap.lo) - STOP_SETBACK - (c.s + c.L / 2);
        if (d > -0.5 && d < LOOK) {
          const J = junctions.get(ap.lane.to);
          const ph = phaseOf.get(ap.lane.id);
          const sig = signalState(J, ph, t);
          let stop = sig === TL.RED || (sig === TL.YELLOW && d > c.v * c.v / 7 + 1);
          c.atRed = sig === TL.RED;
          if (!stop && d < 12) {
            const inBox = occ.box.get(J.id);
            if (inBox && inBox.some((p) => p !== ph)) stop = true;          // a car of another phase is inside
            // (passStill, an option: the ego alone, standing there out of this car's way. Each waited for the other to go)
            if (stop && passStill && egoStill > 6 && occ.egoBox === J.id && inBox.filter((p) => p !== ph).length === 1 && clearOf(c, ego)) stop = false;
            const exit = segs[apK + 2];
            if (!stop && exit && exit.kind === 'lane') {
              const q = occ.onLane.get(exit.lane.id) || [];
              if (q.some((o) => o.s - o.L / 2 < c.L + 3 && o.v < 2)) stop = true;
            }
          }
          if (stop && d - 0.6 < gap) { gap = d - 0.6; vl = 0; }
        }
      }
      // 止まれ: on the minor road's approach (or the lane before it), stop once with the front bumper STOP_SIGN_NPC_AT
      // before the line, then on to the connector's wait point (keisim Traffic._stop_sign_gaps)
      if (stopSigns) {
        for (const sg of [g, segs[k + 1]]) {
          if (!sg) break;
          if (sg.kind !== 'lane' || sg.lane.stopSign == null) continue;
          const d = sg.s0 + (sg.lane.stopSign - sg.lo) - (c.s + c.L / 2);
          if (c.ssDone === sg.lane.id || d < -0.5 || d > LOOK) break;
          if (c.v < 0.05 && d <= STOP_SIGN_NPC_ZONE) { c.ssDone = sg.lane.id; stopSignStops++; break; }
          const gs = d + IDM.s0 - STOP_SIGN_NPC_AT;          // the IDM stands still s0 behind the gap
          c.givingWay = true;
          if (gs < gap) { gap = gs; vl = 0; }
          break;
        }
      }
      // turns that give way (two-phase signals, priority crossings): wait at the wait point while priority traffic
      // would arrive within YIELD_GAP s; past the wait point, or too close to stop gently, the movement goes on
      // (keisim Traffic._yield_gaps)
      if (yielding) {
        let yc = null, dW = 0, dIn = -Infinity;
        if (g.kind === 'conn') {
          if (g.conn.yields.length) { yc = g.conn; dW = g.conn.wait - (c.s - g.s0 + c.L / 2); }
        } else if (ap) {
          const nx = segs[apK + 1];
          if (nx && nx.kind === 'conn' && nx.conn.yields.length) { yc = nx.conn; dIn = ap.s1 - (c.s + c.L / 2); dW = dIn + nx.conn.wait; }
        }
        if (yc && yc.entryYields && dIn >= -ENTRY_PAST && dIn <= 40 && !(c.v > 1 && dIn < c.v * c.v / 8) &&
            minArrival(yc, t, occ, yc.entryYields) < YIELD_GAP) {
          const gi = Math.max(dIn, 0) + IDM.s0 - 0.3;
          c.givingWay = true;
          if (gi < gap) { gap = gi; vl = 0; }
        }
        if (yc && dW >= -0.5 && dW <= 40 && !(c.v > 1 && dW < c.v * c.v / (yc.early ? 12 : 8)) && minArrival(yc, t, occ) < YIELD_GAP) {
          const gw = Math.max(dW, 0) + IDM.s0 - 0.3;          // the IDM stands still s0 behind the gap: at the point
          c.givingWay = true;
          if (gw < gap) { gap = gw; vl = 0; }
        }
      }
      if (peds && peds.cwOn) {
        const pg = crosswalkGap(c, t);
        if (pg < Infinity) { c.givingWay = true; if (!c.cwYield) cwYields++; }
        c.cwYield = pg < Infinity;
        if (pg < gap) { gap = pg; vl = 0; }
      }
      if (peds) {
        const wg = walkerGap(c, pedObst);
        if (wg.gap < gap) { gap = wg.gap; vl = 0; }
        vmax = Math.min(vmax, wg.vcap);
      }
      const bk = bikes ? bikeRules(c, dt, bc, pk) : null;    // bicycles: a slower pass, a stop before a left turn
      if (!bikes && pk) integrateShift(c, pk.target, dt, pk.swing);   // (without riders: out round parked cars)
      if (bk) {
        vmax = Math.min(vmax, bk.vcap);
        if (bk.stop < gap) { gap = bk.stop; vl = 0; }
      }
      // a road that ends: stop before it (without this the car ran on past the end of its route, standing at the end
      // point while still moving, and the cars behind it crept up for ever)
      c.atEnd = false;
      const last = segs[segs.length - 1];
      if (last.kind === 'lane' && (gates ? !last.lane.next.length : deadEnd(last.lane)) && last.hi >= last.lane.len - 1e-6) {
        const d = last.s1 - (c.s + c.L / 2) - END.STOP;
        if (!gates && d < LOOK && d < gap) { gap = d; vl = 0; }
        c.atEnd = d < END.ZONE;
      }
      let acc = IDM.a * (1 - (c.v / Math.max(vmax, 0.5)) ** 4);
      if (gap < Infinity) {
        const ss = IDM.s0 + Math.max(0, c.v * IDM.T + c.v * (c.v - vl) / (2 * Math.sqrt(IDM.a * IDM.b)));
        acc = Math.min(acc, IDM.a * (1 - (c.v / Math.max(vmax, 0.5)) ** 4 - (ss / Math.max(gap, 0.05)) ** 2));
      }
      if (bk && bk.gap < Infinity) {                          // … or one to follow (a leader of its own, like keisim)
        const ss = IDM.s0 + Math.max(0, c.v * IDM.T + c.v * (c.v - bk.vl) / (2 * Math.sqrt(IDM.a * IDM.b)));
        acc = Math.min(acc, IDM.a * (1 - (c.v / Math.max(vmax, 0.5)) ** 4 - (ss / Math.max(bk.gap, 0.05)) ** 2));
      }
      acc = Math.max(-8, Math.min(IDM.a, acc));
      c.brake = acc < -0.4 || c.v < 0.2;
      c.v = Math.max(0, c.v + acc * dt);
      c.s += c.v * dt;
      c.stuck = c.v < 0.1 && !(longReds && c.atRed) ? c.stuck + dt : 0;
      const held = ld.swept && c.v < 0.1;                    // standing for a car its body would touch: minArrival
      if (held && !c.sweepWait) sweepHolds++;
      c.sweepWait = held;
    }
    for (const c of cars) c.leadId = c.leadNext;              // (the leaders of this step, for the next one's sweep)
    for (const c of cars) {
      c.route.extend(c.s + 80, c.s);
      c.s -= c.route.trim(c.s);
      c.seg = c.route.segAt(c.s);
      if (axles) [c.xy, c.yaw] = axlesPose(c, c.s);          // both axles on the path (keisim npc_axles)
      else { c.xy = c.route.pointAt(c.s); c.yaw = c.route.headingAt(c.s); }
      if ((bikes || parked) && (c.shift > 0 || c.shiftV !== 0)) {   // moved right (keisim World: Traffic.shift)
        const dyaw = Math.atan2(c.shiftV, Math.max(c.v, 2)), side = c.shift + 0.3 * c.L * Math.sin(dyaw);
        c.xy[0] += Math.sin(c.yaw) * side; c.xy[1] -= Math.cos(c.yaw) * side; c.yaw -= dyaw;
      }
      // stuck for long where the ego camera cannot see it (behind, beside or far): move it elsewhere; near the end of
      // a road that ends: as soon as it cannot be seen, else it turns round there
      if (gates && c.atEnd && ego) yard.push(c);
      else if (c.stuck > 40 && ego) {
        if (unseen(c, ego)) place(c, ego, 50);
      } else if (c.atEnd && (!ego || unseen(c, ego))) { if (place(c, ego, 50)) endMoves++; }
      else if (c.atEnd && c.stuck > END.TURN && turnRound(c, ego)) endTurns++;
    }
    if (gates && ego) {                                       // the road goes on for them: they leave without a stop, and wait out of the world for a free place
      for (const c of yard) { const i = cars.indexOf(c); if (i >= 0) cars.splice(i, 1); }
      for (let i = yard.length - 1; i >= 0; i--) if (enter(yard[i], ego)) { cars.push(yard[i]); yard.splice(i, 1); endMoves++; }
    }
    if (peds) {
      const veh = cars.map((c) => [c.xy[0], c.xy[1], c.yaw, c.v, c.L, c.W]);
      if (ego) veh.push([ego.x, ego.y, ego.yaw, ego.v || 0, EGO.L, EGO.W]);
      peds.step(dt, t, veh, ego);
      // contacts with someone on the road: the ego's (debounced like the cars') and the other cars' (a check on the
      // rules; carPedMoving: the car was moving)
      for (const p of peds.people) {
        if (p.mode === PED.WALK && !peds.onRoad(p)) continue;      // (on a sidewalk)
        const hit = (x, y, yaw, hl, hw) => {
          const dx = p.x - x, dy = p.y - y, co = Math.cos(yaw), si = Math.sin(yaw);
          return Math.abs(dx * co + dy * si) < hl + PED_R && Math.abs(-dx * si + dy * co) < hw + PED_R;
        };
        if (ego && t - lastPedContact > 2 && hit(ego.x, ego.y, ego.yaw, EGO.L / 2, EGO.W / 2)) { pedContacts++; lastPedContact = t; }
        for (const c of cars) {
          if (Math.abs(c.xy[0] - p.x) > 8 || Math.abs(c.xy[1] - p.y) > 8) continue;
          const key = c.id * 10000 + p.id, near = hit(c.xy[0], c.xy[1], c.yaw, c.L / 2, c.W / 2);
          if (near && !pedTouching.has(key)) { pedTouching.add(key); carPedContacts++; if (c.v > 0.3) carPedMoving++; }
          else if (!near) pedTouching.delete(key);
        }
      }
    }
    if (bikes) {
      bikes.step(dt, t, ego, egoAhead(ego, egoNav), egoLeft(ego, egoNav));
      // contacts with a bicycle: the ego's (debounced like the cars') and the other cars' (a check on the rules)
      for (const r of bikes.riders) {
        const B = [r.x, r.y, r.yaw, BIKE_LEN / 2, BIKE_W / 2];
        if (ego && t - lastBikeContact > 2 && Math.hypot(r.x - ego.x, r.y - ego.y) < 5 &&
            boxesOverlap(B, [ego.x, ego.y, ego.yaw, EGO.L / 2, EGO.W / 2])) { bikeContacts++; lastBikeContact = t; }
        for (const c of cars) {
          const key = c.id * 1000 + r.id;
          const hit = Math.abs(c.xy[0] - r.x) < 8 && Math.abs(c.xy[1] - r.y) < 8 &&
            boxesOverlap([c.xy[0], c.xy[1], c.yaw, c.L / 2, c.W / 2], B);
          if (hit && !bikeTouching.has(key)) { bikeTouching.add(key); carBikeContacts++; } else if (!hit) bikeTouching.delete(key);
        }
        if (parked) for (const q of parked.cars) {             // … and with the parked cars
          const key = -(q.id * 1000 + r.id) - 1;
          const hit = Math.abs(q.x - r.x) < 8 && Math.abs(q.y - r.y) < 8 && boxesOverlap([q.x, q.y, q.yaw, q.L / 2, q.W / 2], B);
          if (hit && !bikeTouching.has(key)) { bikeTouching.add(key); bikePkContacts++; } else if (!hit) bikeTouching.delete(key);
        }
      }
    }
    if (parked && parked.n) {                               // contacts with parked cars: the ego's, the other cars'
      for (const q of parked.cars) {
        const Q = [q.x, q.y, q.yaw, q.L / 2, q.W / 2];
        if (ego && t - lastPkContact > 2 && Math.hypot(q.x - ego.x, q.y - ego.y) < 7 &&
            boxesOverlap(Q, [ego.x, ego.y, ego.yaw, EGO.L / 2, EGO.W / 2])) { pkContacts++; lastPkContact = t; }
        for (const c of cars) {
          const key = c.id * 1000 + q.id;
          const hit = Math.abs(c.xy[0] - q.x) < 8 && Math.abs(c.xy[1] - q.y) < 8 &&
            boxesOverlap([c.xy[0], c.xy[1], c.yaw, c.L / 2, c.W / 2], Q);
          if (hit && !pkTouching.has(key)) { pkTouching.add(key); npcPkContacts++; } else if (!hit) pkTouching.delete(key);
        }
      }
    }
    if (ego) {                                              // contacts with the ego (bodies overlapping)
      for (const c of cars) {
        if (Math.hypot(c.xy[0] - ego.x, c.xy[1] - ego.y) > 6) continue;
        if (boxesOverlap([c.xy[0], c.xy[1], c.yaw, c.L / 2, c.W / 2], [ego.x, ego.y, ego.yaw, EGO.L / 2, EGO.W / 2]) &&
            t - lastContact > 2) { contacts++; lastContact = t; }
      }
    }
    // contacts between the other cars (a check on the rules above; the HUD does not show it)
    for (let i = 0; i < cars.length; i++) {
      for (let j = i + 1; j < cars.length; j++) {
        const a = cars[i], b = cars[j], key = a.id * 1000 + b.id;
        const near = Math.abs(a.xy[0] - b.xy[0]) < 8 && Math.abs(a.xy[1] - b.xy[1]) < 8 &&
          boxesOverlap([a.xy[0], a.xy[1], a.yaw, a.L / 2, a.W / 2], [b.xy[0], b.xy[1], b.yaw, b.L / 2, b.W / 2]);
        if (near && !touching.has(key)) {
          touching.add(key); npcContacts++;
          if (a.route.segs[a.seg].kind === 'conn' || b.route.segs[b.seg].kind === 'conn') npcConnContacts++;
        } else if (!near) touching.delete(key);
      }
    }
  }

  /** actors.js format: [id, x, y, yaw, L, W, H, r, g, b, kind, brake] for the cars within r of (cx, cy). */
  function drawList(cx, cy, r = 140) {
    const out = [];
    for (const c of cars) {
      if (Math.abs(c.xy[0] - cx) > r || Math.abs(c.xy[1] - cy) > r) continue;
      out.push([c.id, c.xy[0], c.xy[1], c.yaw, c.L, c.W, c.H, c.rgb[0], c.rgb[1], c.rgb[2], c.kind, c.brake ? 1 : 0]);
    }
    if (parked) out.push(...parked.drawList(cx, cy, r));       // the parked cars (lights off)
    return out;
  }

  /** Rows for actors.js update(…, …, bike): the riders within r of (cx, cy) (none without bicycles). */
  const bikeList = (cx, cy, r = 140) => (bikes ? bikes.drawList(cx, cy, r) : []);

  /** Rows for actors.js update(…, ped, …): the people within r of (cx, cy) (none in towns without walkways). */
  const pedList = (cx, cy, r = 140) => (peds ? peds.drawList(cx, cy, r) : []);

  function reset(ego) {
    if (peds) { peds.reset(ego); pedContacts = 0; lastPedContact = -1e9; carPedContacts = 0; carPedMoving = 0; cwYields = 0; pedTouching.clear(); }
    if (bikes) bikes.riders.length = 0;                       // the cars are placed first, the riders between them
    if (parked) {                                             // the parked cars before both, away from the ego
      parked.place(ego ? [ego.x, ego.y] : null);
      pkCircles = parked.circles([], PK.MARGIN);
      pkConvoy.clear(); egoPkGo = new Set(); pkTouching.clear();
      pkContacts = 0; npcPkContacts = 0; lastPkContact = -1e9; pkPasses = 0; pkFollows = 0; bikePkContacts = 0;
    }
    spawn(ego);
    contacts = 0; npcContacts = 0; npcConnContacts = 0; stopSignStops = 0; laneChanges = 0; rampPassages = 0; sweepHolds = 0;
    endMoves = 0; endTurns = 0;
    touching.clear();
    if (bikes) { bikes.reset(ego); lastOcc = null; bikeContacts = 0; carBikeContacts = 0; lastBikeContact = -1e9; bikeTouching.clear(); }
  }

  return {
    step, drawList, bikeList, pedList, reset, cars, twoPhase, priority,
    // the people (towns with walkways): how many, the ego's contacts with one on the road, the other cars' (tests),
    // how often a car held for a zebra, and the people's own numbers (src/pedestrians.js stats)
    get peds() { return peds ? peds.n : 0; }, people: peds ? peds.people : [], get pedContacts() { return pedContacts; },
    get carPedContacts() { return carPedContacts; }, get carPedMoving() { return carPedMoving; },
    get cwYields() { return cwYields; }, pedStats: peds ? peds.stats : null, pedCrossings: peds ? peds.crossings : [],
    // bicycles (option bikes): how many ride, the ego's contacts with one, and the other cars' (tests)
    get bikes() { return bikes ? bikes.n : 0; }, get bikeContacts() { return bikeContacts; },
    get carBikeContacts() { return carBikeContacts; }, riders: bikes ? bikes.riders : [],
    get contacts() { return contacts; }, get npcContacts() { return npcContacts; }, get n() { return cars.length; },
    get sweepHolds() { return sweepHolds; },
    get endMoves() { return endMoves; },
    get endTurns() { return endTurns; },
    get npcConnContacts() { return npcConnContacts; },          // between cars, one of them on a connector (tests)
    get stopSignStops() { return stopSignStops; },             // full stops at 止まれ lines (tests)
    // parked cars (option parked): how many stand, the ego's contacts with one and the other cars' (tests), passes
    // over the centre line begun (pkPasses: the first of a convoy, pkFollows: following one), cars out round one now
    get parked() { return parked ? parked.n : 0; }, parkedCars: parked ? parked.cars : [],
    get parkedContacts() { return pkContacts; }, get npcParkedContacts() { return npcPkContacts; },
    get bikeParkedContacts() { return bikePkContacts; },
    get pkPasses() { return pkPasses; }, get pkFollows() { return pkFollows; },
    get pkOut() { return cars.filter((c) => c.pkGo !== null).length; },
    // lane graph towns (tests): lane changes begun between the lanes of a road, and merges out of a ramp
    get laneChanges() { return graph ? laneChanges : undefined; }, get rampPassages() { return graph ? rampPassages : undefined; },
  };
}

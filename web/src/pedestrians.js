// Pedestrians for the in-browser demo: KeiSim's walkers (keisim/traffic.py Pedestrians) in JavaScript, stepped with the
// surrounding cars of src/traffic.js and drawn by src/world/actors.js (people.js). Only towns exported with the walkways
// (scripts/export_town.py --walk: data.walk) have them; in every other town nothing here runs.
//
// Stages of docs/browser_peds.md:
//   B1: the people walk along the sidewalks and turn back at a walkway's end, as in KeiSim.
//   B2: the zebras at signals (keisim TrafficConfig.crosswalks). A walker who comes to one waits at the kerb for the
//       pedestrian green (the green of the cars running along the zebra, less FLASH s of flashing), walks over and on
//       along the other sidewalk; the corner people stay round their zebra, crossing again and again. Nobody steps off
//       while a car is about to cross their way, and someone held up on the zebra by a standing car walks back. The
//       cars give way through blocked() (src/traffic.js, keisim Traffic._crosswalk_gaps).
//   B3: the scramble junctions (three signal phases, the third the people's own: every car has red). Their four
//       zebras and the two diagonals are green together then; someone at such a corner takes the zebra or the diagonal.
//   B4: the roads without a sidewalk: people walk on the road's edge (路側帯, walkways with in_road), where the cars pass
//       them slowly (src/traffic.js), and use those roads' zebras. And anywhere along a road someone may walk over to
//       the other side once no car is near or coming (keisim _safe_to_cross; TrafficConfig.cross_rate, and
//       ego_cross_rate for those just ahead of the ego: they look out for it like for any car).
// Not here: the children who run out from behind parked cars (dart_out), and the parked cars in a 路側帯 (the walkers
// do not go round them: ?parked). The people have their own random numbers, so the
// cars and the riders start as without them. All coordinates are KeiSim's (x east, y north, yaw counter-clockwise).

// keisim TrafficConfig.ped_spacing, max_peds: one person per 28..60 m of road (drawn once), 70 at most
const SPACING = [28.0, 60.0], MAX_PEDS = 70;
const SPEED = [1.0, 1.6], LAT = 0.6, HEIGHT = [1.5, 1.85], END = 1.0, STRIDE = 4.2;
// keisim/traffic.py CW_*, TrafficConfig.ped_flash
export const CW = {
  REACH: 4.0, PAST: 0.5, MARGIN: 1.0, LATE: 0.15, SPEED_MAX: 1.9, GIVE_UP: 150.0, REACT: [0.3, 3.0],
  CORNER_WALK: [3.0, 45.0], HELD: [1.5, 1.8, 1.0], HELD_REACH: 4.5, STALL: 3.0, FLASH: 4.0,
};
export const PED = { WALK: 0, CROSS: 1, WAIT: 2 };
// keisim TrafficConfig.cross_rate (1/s per walker), ego_cross_rate (1/s, for those 20..45 m ahead of the ego and within
// 11 m of its line), the walkway ends where nobody sets off (m), s before the next try, the pace over the road
export const CROSS_RATE = 1 / 90, EGO_CROSS_RATE = 0.12;
const CROSS_ENDS = 10.0, COOLDOWN = [15, 40], CROSS_SPEED = [1.1, 1.7];
const BODY_GAP = 0.5;              // m: nobody walks this close past a car's body (veh rows with its length and width)
const ROADSIDE_ENDS = 6.0;        // keisim walking_in_road: a 路側帯 walker this near the walkway's end counts like anyone
const SIG_RED = 0, SIG_GREEN = 1, SIG_FLASH = 2;
// colours as R, G, B (keisim's are B, G, R)
const SHIRTS = [[40, 60, 200], [200, 40, 40], [40, 160, 40], [230, 230, 230], [30, 30, 30], [230, 140, 0],
  [150, 50, 150], [220, 200, 60], [120, 120, 120], [80, 150, 200]];
const PANTS = [[25, 30, 40], [30, 60, 90], [30, 30, 30], [100, 110, 120], [110, 50, 60], [150, 150, 150]];
const SKIN = [[220, 180, 150], [205, 160, 120], [170, 125, 90], [130, 90, 60]];

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

/** A walkway's line: {pts, cum (arc length at each point), len}. */
function polyline(pts) {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  return { pts, cum, len: cum[cum.length - 1] };
}

/** The point and heading of line `p` at arc length s, into out as [x, y, heading]. */
function at(p, s, out) {
  const { pts, cum } = p;
  let i = 1;
  while (i < pts.length - 1 && cum[i] < s) i++;
  const a = pts[i - 1], b = pts[i], d = cum[i] - cum[i - 1] || 1;
  const u = clamp((s - cum[i - 1]) / d, 0, 1);
  out[0] = a[0] + (b[0] - a[0]) * u; out[1] = a[1] + (b[1] - a[1]) * u;
  out[2] = Math.atan2(b[1] - a[1], b[0] - a[0]);
  return out;
}

/** keisim Junction.ped_signal: [state, s left] of a zebra that is green with the cars of `phase`. */
export function pedSignal(J, phase, t, flash = CW.FLASH) {
  const per = J.green + J.yellow + (J.arrow || 0) + J.allred, T = per * J.phases;
  const tau = (((t + J.offset) % T) + T) % T;
  const r = tau - phase * per;
  if (!(r >= 0 && r < per)) return [SIG_RED, 0, r];
  return [r < J.green - flash ? SIG_GREEN : r < J.green ? SIG_FLASH : SIG_RED, per - r, r];
}

/**
 * data: the town JSON (with data.walk). opts: {seed, max, crossings: the zebras at signals are used (B2), cross: the
 * chance that a walker who comes to a zebra crosses there (keisim TrafficConfig.crosswalks; the evaluation's 0.7),
 * spawn: corner people per zebra on average, scramble: also the zebras and diagonals of the scramble junctions, inRoad: also the walkways on the road (路側帯) and
 * their zebras, crossRate / egoCrossRate: crossing away from a zebra (0: nobody does)}.
 * Returns {step(dt, t, veh), drawList(cx, cy, r), blocked(ci, u0, u1, t, horizon), uses(ci), reset(), people, n, stats}.
 */
export function createPedestrians(data, { seed = 1, max = data.walk?.max_peds ?? MAX_PEDS, walkerCount, crossings = true, cross = 0.7, spawn = 1.0,
  scramble = true, inRoad = true, crossRate = CROSS_RATE, egoCrossRate = EGO_CROSS_RATE } = {}) {
  let st = 1;
  const rnd = () => ((st = (st * 1664525 + 1013904223) >>> 0) / 4294967296);
  const uni = (a, b) => a + (b - a) * rnd();
  const poisson = (lam) => { const L = Math.exp(-lam); let k = 0, p = rnd(); while (p > L) { k++; p *= rnd(); } return k; };
  const walk = data.walk || {};
  const ww = (walk.walkways || []).map((w) => ({ ...w, line: polyline(w.pts) }));
  const total = ww.reduce((a, w) => a + w.line.len, 0);
  const roadLen = data.roads.reduce((a, r) => a + r.length, 0);
  const junctions = new Map(data.junctions.map((j) => [j.id, j]));
  // the zebras in use: at a signal (scramble: false leaves out the scramble junctions', inRoad: false those of the
  // roads without a sidewalk)
  const partner = ww.map((a, i) => ww.findIndex((b, j) => j !== i && b.road === a.road && b.side !== a.side &&
    (inRoad || !b.in_road)));                               // the walkway on the other side of the same road (-1: none)
  const pc = (walk.crossings || []).map((c) => {
    const J = junctions.get(c.junction);
    const d = [(c.pts[1][0] - c.pts[0][0]) / c.width, (c.pts[1][1] - c.pts[0][1]) / c.width];
    const on = crossings && !!J && J.signalized && c.ww.every((k) => ww[k] && (inRoad || !ww[k].in_road)) &&
      (scramble || !(J.phases === 3 || c.diagonal));
    return { ...c, J, dir: d, on };
  });
  const wwCw = ww.map(() => []);                                 // walkway -> [[zebra, kerb, s of the zebra on it]]
  pc.forEach((c, ci) => { if (c.on) for (const side of [0, 1]) wwCw[c.ww[side]].push([ci, side, c.ww_s[side]]); });
  const cwOn = pc.some((c) => c.on);
  const people = [];
  // (scr*: at the scramble junctions; diagonals: over a diagonal)
  const stats = { crossed: 0, redStarts: 0, lateStarts: 0, unfinished: 0, retreats: 0, gaveUp: 0, scrCrossed: 0, diagonals: 0,
    scrUnfinished: 0, midCrossed: 0, midStarts: 0, egoStarts: 0, turnedBack: 0 };
  const tmp = [0, 0, 0];
  let cwT = null, cwCache = new Map();

  function pose(p) {
    at(ww[p.w].line, p.s, tmp);
    p.x = tmp[0] - Math.sin(tmp[2]) * p.lat;
    p.y = tmp[1] + Math.cos(tmp[2]) * p.lat;
    p.yaw = p.dir > 0 ? tmp[2] : tmp[2] + Math.PI;
  }

  function person(id, w) {
    const len = ww[w].line.len;
    const shade = uni(0.85, 1.1);
    return {
      id, w, s: len > 2 * END ? uni(END, len - END) : len / 2, dir: rnd() < 0.5 ? -1 : 1, speed: uni(SPEED[0], SPEED[1]),
      lat: uni(-LAT, LAT) * (ww[w].lat ?? 1), height: uni(HEIGHT[0], HEIGHT[1]),
      shirt: SHIRTS[Math.floor(rnd() * SHIRTS.length)].map((c) => Math.min(255, c * shade)),
      pants: PANTS[Math.floor(rnd() * PANTS.length)], skin: SKIN[Math.floor(rnd() * SKIN.length)],
      phase: uni(0, 2 * Math.PI), x: 0, y: 0, yaw: 0, vel: 0, cooldown: uni(0, 20), stall: 0,
      mode: PED.WALK, c0: [0, 0], c1: [0, 0],
      // the zebra they wait at or cross on (-1: none), the kerb they cross from (0: pts[0]), s waited, sets off in the
      // flashing green too, s into the green before they step off, a corner person, the walkway s where one turns back,
      // s held up on the zebra, walking back to their kerb, lets this green go, a car is about to cross their way
      cw: -1, cwFrom: 0, cwWait: 0, cwLate: false, cwReact: 0, corner: false, cwBack: NaN, cwStall: 0,
      cwRetreat: false, cwSkip: false, cwHeld: false, late: false,
    };
  }

  /** keisim _start_wait: p waits at zebra ci's kerb `side`, at a spot of their own (walking there, or there already). */
  function startWait(p, ci, side, there = false) {
    const c = pc[ci];
    const d = side === 0 ? c.dir : [-c.dir[0], -c.dir[1]];        // towards the road
    const along = uni(-1.1, 1.1), back = uni(0.0, 0.5);
    p.mode = PED.WAIT; p.cw = ci; p.cwFrom = side; p.cwWait = 0; p.cwSkip = false;
    p.cwLate = rnd() < CW.LATE;
    p.cwReact = uni(CW.REACT[0], CW.REACT[1]);
    p.w = c.ww[side]; p.s = c.ww_s[side];
    p.c1 = [c.pts[side][0] - d[1] * along - d[0] * back, c.pts[side][1] + d[0] * along - d[1] * back];
    if (there) { p.x = p.c1[0]; p.y = p.c1[1]; p.yaw = Math.atan2(d[1], d[0]); }
    p.vel = 0;
  }

  /** keisim _start_crossing: over the zebra to the other kerb, then on along that walkway away from the junction. */
  function startCrossing(p, speed, t) {
    const c = pc[p.cw], other = 1 - p.cwFrom, j = c.ww[other], len = ww[j].line.len;
    const s2 = clamp(c.ww_s[other] + uni(-1.1, 1.1), 1.0, len - 1.0);
    const lat2 = uni(-0.5, 0.5) * (ww[j].lat ?? 1);
    at(ww[j].line, s2, tmp);
    const sig = pedSignal(c.J, c.phase, t)[0];
    if (sig === SIG_RED) stats.redStarts++; else if (sig === SIG_FLASH) stats.lateStarts++;
    p.mode = PED.CROSS; p.late = false;
    p.c0 = [p.x, p.y];
    p.c1 = [tmp[0] - Math.sin(tmp[2]) * lat2, tmp[1] + Math.cos(tmp[2]) * lat2];
    p.w = j; p.s = s2; p.lat = lat2; p.dir = c.away[other]; p.speed = speed;
    p.cwStall = 0; p.cwRetreat = false;
    if (p.corner) p.cwBack = clamp(s2 + c.away[other] * uni(CW.CORNER_WALK[0], CW.CORNER_WALK[1]), 1.5, len - 1.5);
  }

  /** keisim _set_off_speed: the least speed p, waiting at zebra c, sets off with now, or null (not now). */
  function setOffSpeed(p, c, t, react = false) {
    const [sig, left, r] = pedSignal(c.J, c.phase, t);
    if (p.cwSkip) { if (sig === SIG_RED) p.cwSkip = false; return null; }
    if (p.cwHeld) return null;
    if (sig === SIG_GREEN) {
      if (react && r < p.cwReact) return null;
      const need = c.width / Math.max(left - 1.0, 0.1);
      return need <= CW.SPEED_MAX ? Math.max(need, 1.0) : null;
    }
    return sig === SIG_FLASH && p.cwLate ? CW.SPEED_MAX : null;
  }

  /** keisim crosswalk_people: zebra -> [[u from its pts[0], sgn (+1 towards pts[1]), speed]] of the people on it and
   *  of those at a kerb who may set off now. Cached for time t. */
  function onZebras(t) {
    if (cwT === t) return cwCache;
    const out = new Map();
    if (cwOn) {
      for (const p of people) {
        if (p.cw < 0) continue;
        const c = pc[p.cw], sgn = p.cwFrom === 0 ? 1 : -1;
        let u, v;
        if (p.mode === PED.CROSS) {
          u = (p.x - c.pts[0][0]) * c.dir[0] + (p.y - c.pts[0][1]) * c.dir[1]; v = p.speed;
        } else {
          v = setOffSpeed(p, c, t);
          if (v === null) continue;
          u = sgn > 0 ? 0 : c.width;
        }
        if (!out.has(p.cw)) out.set(p.cw, []);
        out.get(p.cw).push([u, sgn, Math.max(v, 1.0)]);
      }
    }
    cwT = t; cwCache = out;
    return out;
  }

  /** keisim crosswalk_blocked: is the stretch [u0, u1] of zebra ci walked on now, or within `horizon` s, by someone on
   *  it or setting off from its kerb who has not yet passed it (by CW.PAST)? */
  function blocked(ci, u0, u1, t, horizon = CW.REACH) {
    const a = onZebras(t).get(ci);
    if (!a) return false;
    return a.some(([u, sgn, v]) => (sgn > 0 ? u <= u1 + CW.PAST && u0 - u <= horizon * v
      : u >= u0 - CW.PAST && u - u1 <= horizon * v));
  }

  /** keisim _update_held: the people waiting do not step off while a car faster than HELD[2], in the zebra's junction
   *  or just out of it, comes within HELD[1] m of their way over the zebra within HELD[0] s (straight on). */
  function updateHeld(veh) {
    const [T, R, V] = CW.HELD;
    const fast = veh.filter((q) => q[3] > V);
    for (const p of people) {
      p.cwHeld = false;
      if (p.mode !== PED.WAIT || p.cw < 0 || !fast.length) continue;
      const c = pc[p.cw], J = c.J, a = c.pts[0], b = c.pts[1];
      const abx = b[0] - a[0], aby = b[1] - a[1], ab2 = abx * abx + aby * aby;
      for (const q of fast) {
        if (Math.hypot(q[0] - J.pos[0], q[1] - J.pos[1]) >= J.radius + CW.HELD_REACH) continue;
        for (let k = 0; k < 4 && !p.cwHeld; k++) {
          const tau = T * k / 3, x = q[0] + Math.cos(q[2]) * q[3] * tau, y = q[1] + Math.sin(q[2]) * q[3] * tau;
          const f = clamp(((x - a[0]) * abx + (y - a[1]) * aby) / ab2, 0, 1);
          if (Math.hypot(x - (a[0] + f * abx), y - (a[1] + f * aby)) < R) p.cwHeld = true;
        }
        if (p.cwHeld) break;
      }
    }
  }

  /** keisim _reach_zebra: a walker heading for the junction end of their walkway just passed its zebra: they stop to
   *  wait there (the corner people always, the others with the chance `cross`). */
  function reachZebra(p, sPrev) {
    const here = wwCw[p.w].filter(([ci, side, sc]) => p.dir === -pc[ci].away[side] && (sPrev - sc) * (p.s - sc) <= 0);
    if (!here.length) return false;
    if (p.corner || rnd() < cross) {
      const [ci, side] = here.length > 1 ? here[Math.floor(rnd() * here.length)] : here[0];
      at(ww[p.w].line, p.s, tmp);                               // from where they are on the walkway
      p.x = tmp[0] - Math.sin(tmp[2]) * p.lat; p.y = tmp[1] + Math.cos(tmp[2]) * p.lat;
      startWait(p, ci, side);
      return true;
    }
    return false;
  }

  /** keisim _wait_step: to their spot at the kerb first, then off once setOffSpeed says so. */
  function waitStep(p, dt, t) {
    p.vel = 0;
    p.cwWait += dt;
    const c = pc[p.cw];
    const tx = p.c1[0] - p.x, ty = p.c1[1] - p.y, gap = Math.hypot(tx, ty);
    if (gap > 0.02) {
      const stepl = Math.min(gap, p.speed * dt);
      p.x += tx / gap * stepl; p.y += ty / gap * stepl;
      if (gap > 0.1) p.yaw = Math.atan2(ty, tx);
      p.vel = p.speed;
      if (gap - stepl <= 0.02) p.yaw = Math.atan2(c.dir[1], c.dir[0]) + (p.cwFrom === 0 ? 0 : Math.PI);   // face the road
      return;
    }
    const v = setOffSpeed(p, c, t, true);
    if (v !== null) {
      const pace = v >= CW.SPEED_MAX ? uni(1.6, CW.SPEED_MAX) : uni(1.1, 1.6);   // (the late ones hurry)
      startCrossing(p, clamp(Math.max(pace, v), 1.0, CW.SPEED_MAX), t);
      return;
    }
    if (p.cwWait > CW.GIVE_UP) {                                 // a light that never lets them over: walk on
      p.mode = PED.WALK; p.dir = c.away[p.cwFrom]; p.cw = -1;
      stats.gaveUp++;
    }
  }

  /** Everybody anew, at the same places for the same seed. */
  function reset() {
    st = (seed * 2246822519) >>> 0 || 1;
    people.length = 0;
    cwT = null;
    for (const k of Object.keys(stats)) stats[k] = 0;
    if (!ww.length || total <= 0) return;
    const n = Math.min(max, walkerCount ?? Math.floor(roadLen / uni(SPACING[0], SPACING[1])));
    for (let k = 0; k < n; k++) {
      let x = rnd() * total, w = 0;                           // a walkway by its length
      while (w < ww.length - 1 && x > ww[w].line.len) { x -= ww[w].line.len; w++; }
      const p = person(k, w);
      // (inRoad: false: the walkways on the road stay empty; the draws above are made all the same, so the people of
      // the sidewalks are who and where they are with them)
      if (ww[w].in_road && !inRoad) continue;
      pose(p);
      people.push(p);
    }
    // the corner people of the zebras (keisim crosswalk_spawn), after everybody else's draws
    let id = 1000;
    pc.forEach((c, ci) => {
      if (!c.on) return;
      for (let k = poisson(spawn); k > 0; k--) {
        const p = person(id++, c.ww[0]);
        p.corner = true;
        startWait(p, ci, rnd() < 0.5 ? 0 : 1, true);
        people.push(p);
      }
    });
  }

  /** The arc length of line `l` nearest to (x, y). */
  function project(l, x, y) {
    let best = 1e18, s = 0;
    for (let i = 1; i < l.pts.length; i++) {
      const a = l.pts[i - 1], b = l.pts[i], ax = b[0] - a[0], ay = b[1] - a[1];
      const f = clamp(((x - a[0]) * ax + (y - a[1]) * ay) / (ax * ax + ay * ay || 1), 0, 1);
      const d = Math.hypot(x - a[0] - f * ax, y - a[1] - f * ay);
      if (d < best) { best = d; s = l.cum[i - 1] + f * (l.cum[i] - l.cum[i - 1]); }
    }
    return s;
  }

  /** keisim _safe_to_cross: no car within 45 m that is not well past p is nearer than 18 m along its heading, or
   *  gets to p in under 3.5 s. */
  function safeToCross(p, veh) {
    for (const q of veh) {
      const dx = p.x - q[0], dy = p.y - q[1];
      const along = dx * Math.cos(q[2]) + dy * Math.sin(q[2]);
      if (Math.hypot(dx, dy) >= 45 || along <= -3) continue;
      if (along < 18 || along / Math.max(q[3], 0.5) < 3.5) return false;
    }
    return true;
  }

  /** Is p walking in a 路側帯 beside the lane (keisim walking_in_road: away from the walkway's ends)? */
  const roadside = (p) => p.mode === PED.WALK && !!ww[p.w].in_road && p.s > ROADSIDE_ENDS && p.s < ww[p.w].line.len - ROADSIDE_ENDS;
  /** Is p on the road's surface (crossing, or anywhere on a 路側帯)? */
  const onRoad = (p) => p.mode === PED.CROSS || (p.mode === PED.WALK && !!ww[p.w].in_road);

  /** veh: [[x, y, yaw, v, length, width], ...], the cars (and the ego) the people look out for. t: the time of the signals. ego:
   *  {x, y, yaw} or null: the people just ahead of it try to cross more often (keisim World: ego_cross_rate). */
  function step(dt, t = 0, veh = [], ego = null) {
    if (cwOn) updateHeld(veh);
    const eu = ego ? [Math.cos(ego.yaw), Math.sin(ego.yaw)] : null;
    for (const p of people) {
      p.cooldown -= dt;
      if (p.vel > 0.1) p.phase += p.speed * dt * STRIDE;
      if (p.mode === PED.WAIT) { waitStep(p, dt, t); continue; }
      if (p.mode === PED.WALK) {
        const len = ww[p.w].line.len, sPrev = p.s;
        p.s += p.dir * p.speed * dt;
        if (cwOn) {
          const b = p.cwBack;
          if (b === b && (sPrev - b) * (p.s - b) <= 0) { p.dir *= -1; p.cwBack = NaN; }   // a corner person turns back
          if (wwCw[p.w].length && reachZebra(p, sPrev)) continue;
        }
        if (p.s < END || p.s > len - END) {                     // the walkway's end: back the way they came
          p.dir *= -1;
          p.s = clamp(p.s, END, Math.max(END, len - END));
        }
        p.vel = p.speed;
        pose(p);
        // over the road to the other side, away from a zebra, when no car is near or coming
        let want = crossRate > 0 && rnd() < crossRate * dt, byEgo = false;
        if (!want && eu && egoCrossRate > 0) {
          const dx = p.x - ego.x, dy = p.y - ego.y, along = dx * eu[0] + dy * eu[1];
          if (along > 20 && along < 45 && Math.abs(dx * eu[1] - dy * eu[0]) < 11 && rnd() < egoCrossRate * dt) want = byEgo = true;
        }
        if (want && p.cooldown <= 0 && p.s > CROSS_ENDS && p.s < len - CROSS_ENDS) {
          const j = partner[p.w];
          if (j >= 0 && safeToCross(p, veh)) {
            const s2 = project(ww[j].line, p.x, p.y), lat2 = uni(-0.5, 0.5) * (ww[j].lat ?? 1);
            at(ww[j].line, s2, tmp);
            p.mode = PED.CROSS; p.cw = -1; p.cwRetreat = false; p.stall = 0;
            p.from = { w: p.w, s: p.s, lat: p.lat };            // (to walk back to: a car standing in the way)
            p.c0 = [p.x, p.y];
            p.c1 = [tmp[0] - Math.sin(tmp[2]) * lat2, tmp[1] + Math.cos(tmp[2]) * lat2];
            p.w = j; p.s = s2; p.lat = lat2; p.speed = uni(CROSS_SPEED[0], CROSS_SPEED[1]);
            stats.midStarts++;
            if (byEgo) stats.egoStarts++;
          }
          p.cooldown = uni(COOLDOWN[0], COOLDOWN[1]);
        }
        continue;
      }
      // over the road to c1
      const dx = p.c1[0] - p.x, dy = p.c1[1] - p.y, L = Math.hypot(dx, dy);
      const c = p.cw >= 0 ? pc[p.cw] : null;
      if (c && !p.late) {                                       // still on the zebra when the cars across get their green
        const sig = pedSignal(c.J, c.phase, t);
        const u = (p.x - c.pts[0][0]) * c.dir[0] + (p.y - c.pts[0][1]) * c.dir[1];
        if (sig[0] === SIG_RED && sig[1] === 0 && u > 0.5 && u < c.width - 0.5) {
          p.late = true; stats.unfinished++;
          if (c.J.phases === 3) stats.scrUnfinished++;
        }
      }
      if (L < 0.15) {
        if (p.cwRetreat) {                                      // back at their kerb: wait there again (keisim _back_at_kerb)
          const side = 1 - p.cwFrom;
          p.mode = PED.WAIT; p.cwFrom = side; p.cwWait = 0;
          p.cwRetreat = false; p.cwStall = 0; p.cwSkip = true;
          p.w = c.ww[side]; p.s = c.ww_s[side];
          p.c1 = [p.x, p.y];
          p.yaw = Math.atan2(c.dir[1], c.dir[0]) + (side === 0 ? 0 : Math.PI);
          p.vel = 0;
          continue;
        }
        p.mode = PED.WALK;
        if (p.cw >= 0) {
          stats.crossed++;
          if (c.J.phases === 3) stats.scrCrossed++;
          if (c.diagonal) stats.diagonals++;
          p.cw = -1;
          p.cooldown = uni(COOLDOWN[0], COOLDOWN[1]);    // no crossing in the middle of the road for a while
        } else stats.midCrossed++;
        pose(p);
        continue;
      }
      // do not walk into a vehicle right in front
      let stop = false;
      for (const q of veh) {
        const rx = q[0] - p.x, ry = q[1] - p.y;
        const fwd = (rx * dx + ry * dy) / L, side = Math.abs(rx * dy - ry * dx) / L;
        if (fwd > 0 && fwd < 3.2 && side < 2.6) { stop = true; break; }
        // … nor close past the end of a long one (its centre is far from there): the spot a step ahead is within
        // BODY_GAP of its body. Not in keisim, whose check is the one above.
        if (q.length > 5) {
          const ax = p.x + dx / L * 0.8 - q[0], ay = p.y + dy / L * 0.8 - q[1], co = Math.cos(q[2]), si = Math.sin(q[2]);
          if (Math.abs(ax * co + ay * si) < q[4] / 2 + BODY_GAP && Math.abs(-ax * si + ay * co) < q[5] / 2 + BODY_GAP) { stop = true; break; }
        }
      }
      if (stop) {
        p.vel = 0;
        p.stall += dt;
        // away from a zebra: held up this long by a car in front of them, they turn round and walk back to the side
        // they came from (and the car, which waits for them, can go). Not in keisim, where the two can stand for good.
        if (p.cw < 0 && p.stall > CW.STALL && p.from) {
          const to = p.from;
          p.from = { w: p.w, s: p.s, lat: p.lat };
          const back = p.c0;
          p.c0 = [p.x, p.y]; p.c1 = back;
          p.w = to.w; p.s = to.s; p.lat = to.lat;
          p.stall = 0;
          stats.turnedBack++;
        }
        if (p.cw >= 0 && !p.cwRetreat) {
          p.cwStall += dt;
          if (p.cwStall > CW.STALL) {                           // keisim _retreat: back to where they set off from
            const start = p.c0;
            p.c0 = [p.x, p.y]; p.c1 = start;
            p.cwFrom = 1 - p.cwFrom; p.cwRetreat = true;
            stats.retreats++;
          }
        }
        continue;
      }
      const stepl = Math.min(L, p.speed * dt);
      p.x += dx / L * stepl; p.y += dy / L * stepl;
      p.yaw = Math.atan2(dy, dx);
      p.vel = p.speed;
      p.stall = 0;
    }
    cwT = null;
  }

  /** actors.js format: [id, x, y, yaw, height, shirt rgb, pants rgb, skin rgb, phase] for the people within r of (cx, cy). */
  function drawList(cx, cy, r = 140) {
    const out = [];
    for (const p of people) {
      if (Math.abs(p.x - cx) > r || Math.abs(p.y - cy) > r) continue;
      out.push([p.id, p.x, p.y, p.yaw, p.height, ...p.shirt, ...p.pants, ...p.skin, p.phase]);
    }
    return out;
  }

  reset();
  return {
    step, drawList, reset, blocked, people, stats, crossings: pc, cwOn, roadside, onRoad,
    uses: (ci) => !!pc[ci] && pc[ci].on, anyone: (t) => onZebras(t).size > 0,
    get n() { return people.length; },
  };
}

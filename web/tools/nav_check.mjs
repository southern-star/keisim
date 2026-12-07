// Check of the destination routes of the in-browser KeiPilot (src/nav.js setGoal, src/navplan.js) without the model
// or a browser: in each town, routes to random destinations, the car moved along the route 1.5 m at a time (no
// physics) until src/nav.js says it has arrived. Some of them with the driver taking another turn at the first junction
// (the route is planned again from there), some with the destination set after 100 m of random driving. Prints one
// line per town and exits 1 on a failure. Then destinations the car stops at (route-input models, navigation P3,
// checkStops): the car moved along the route until it is at the destination and stands there (it must have arrived,
// with the route input's points all at the destination and its distance 0), and once more driven past it (it must
// overshoot GOAL.PAST m past it, the destination dropped); on the way the route input's points are ROUTE.STEP m
// apart along the route and its distance is the route's.
//   node tools/nav_check.mjs [--towns town_1015-98782ab7,town_osm_sapporo] [--n 30]
// The checks themselves (checkTown, checkStops) also run in a page: import this module and pass the town's JSON.
import { GOAL, ROUTE, buildLanes, createNavigator } from '../src/nav.js';
import { NAV } from '../src/navplan.js';

const STEP = 1.5;            // m per move of the car
const MAX_DRIVE = 6000;      // m: a route longer than this has not arrived

/** Deterministic random numbers in [0, 1) (mulberry32). */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Move the car along the route until it arrives (or MAX_DRIVE m): {arrived, driven, at: [x, y] where it arrived}. */
function drive(nav, state, onStep = null) {
  let driven = 0;
  while (!state.arrived && driven < MAX_DRIVE) {
    const p = nav.slice(nav.s + STEP, nav.s + STEP)[0];
    nav.track(p[0], p[1]);
    driven += STEP;
    state.last = p;
    if (onStep) onStep(driven);
  }
  return { arrived: state.arrived, driven, at: state.last };
}

/** n routes to random destinations in the town of `data` (its exported JSON). Returns {routes, arrived, failures,
 *  meanM (route metres), worstEndM (farthest arrival from the destination's road point), rerouted, msPlan}. */
export function checkTown(data, n = 30, seed = 1) {
  const lanes = buildLanes(data);
  const nav = createNavigator(data, lanes);
  const rnd = rng(seed);
  const roads = lanes.filter((L) => L.kind !== 'ramp' && L.len > 30);
  const out = { routes: 0, arrived: 0, failures: [], meanM: 0, worstEndM: 0, rerouted: 0, msPlan: 0 };
  for (let i = 0; i < n; i++) {
    const A = roads[Math.floor(rnd() * roads.length)], B = roads[Math.floor(rnd() * roads.length)];
    const goal = (() => { const s = 5 + rnd() * (B.len - 10); const k = Math.min(B.pts.length - 1, Math.floor(s / B.len * (B.pts.length - 1))); return B.pts[k]; })();
    nav.reset(A, 5 + rnd() * Math.max(1, A.len - 30));
    const mode = i % 3;                     // 0: from the start; 1: after 100 m at random; 2: another turn first
    const state = { arrived: false, last: null };
    if (mode === 1) for (let d = 0; d < 100; d += STEP) { const p = nav.slice(nav.s + STEP, nav.s + STEP)[0]; nav.track(p[0], p[1]); }
    const t0 = performance.now();
    const at = nav.setGoal(goal, () => { state.arrived = true; });
    out.msPlan += performance.now() - t0;
    out.routes++;
    if (!at) { out.failures.push({ i, why: 'no route', from: A.id, goal }); continue; }
    const snapped = nav.planner.snap(goal)[0];
    const left0 = nav.goalInfo().left;
    let turned = mode !== 2;
    const res = drive(nav, state, () => {
      if (turned) return;
      const j = nav.nextDecision();
      if (!j || j.sIn - nav.s > 60) return;
      const other = ['left', 'straight', 'right'].find((t) => t !== j.turn && nav.request(t));
      turned = true;
      if (other) out.rerouted++;
    });
    if (!res.arrived) { out.failures.push({ i, why: 'did not arrive', from: A.id, goal, driven: res.driven }); continue; }
    // where it arrived: on the road at the destination (the snapped point, or the same point of another lane of the road)
    const dEnd = Math.hypot(res.at[0] - goal[0], res.at[1] - goal[1]);
    out.worstEndM = Math.max(out.worstEndM, dEnd);
    if (dEnd > snapped.d + NAV.GOAL_SLACK + STEP + 0.5) out.failures.push({ i, why: `arrived ${dEnd.toFixed(1)} m away`, goal });
    // the planned length is what it drove (a turn taken by the driver makes it longer)
    if (mode !== 2 && left0 != null && Math.abs(res.driven - left0) > 0.05 * left0 + 2 * STEP) {
      out.failures.push({ i, why: `drove ${res.driven.toFixed(0)} m, planned ${left0.toFixed(0)} m` });
    }
    if (nav.goalInfo() !== null) out.failures.push({ i, why: 'destination not cleared on arrival' });
    out.arrived++;
    out.meanM += res.driven;
  }
  out.meanM = out.arrived ? out.meanM / out.arrived : 0;
  out.msPlan /= Math.max(1, out.routes);
  return out;
}

/** n destinations the car stops at (setGoal stop) in the town of `data`. Returns {routes, arrived, overshot, failures,
 *  worstStopM (farthest it stood from the destination along the route), worstPtsM (route input points off the route
 *  at ROUTE.STEP m steps), worstGoalM (its distance off the route's)}. */
export function checkStops(data, n = 10, seed = 2) {
  const lanes = buildLanes(data);
  const nav = createNavigator(data, lanes);
  const rnd = rng(seed);
  const roads = lanes.filter((L) => L.kind !== 'ramp' && L.len > 30);
  const out = { routes: 0, arrived: 0, overshot: 0, failures: [], worstStopM: 0, worstPtsM: 0, worstGoalM: 0 };
  const at = (s) => nav.slice(s, s)[0];
  const step = (v, d = STEP) => { const p = at(nav.s + d); nav.track(p[0], p[1], v); };
  for (let i = 0; i < n; i++) {
    const A = roads[Math.floor(rnd() * roads.length)], B = roads[Math.floor(rnd() * roads.length)];
    const goal = B.pts[Math.floor(B.pts.length / 2)];
    const s0 = 5 + rnd() * Math.max(1, A.len - 30);
    nav.reset(A, s0);
    let stood = null, over = false;
    out.routes++;
    if (!nav.setGoal(goal, (e) => { stood = e; }, { stop: true, onOvershoot: () => { over = true; } })) {
      out.failures.push({ i, why: 'no route' });
      continue;
    }
    let driven = 0, bad = null;
    for (;;) {                                // at 5 m/s up to the destination, then standing at it
      const gi = nav.goalInfo(), ri = nav.routeInput();
      if (!gi || gi.left == null || driven > MAX_DRIVE) { bad = 'did not get there'; break; }
      if (gi.left < ROUTE.GOAL_FAR) {         // the destination on the route: the points stop at it
        const gs = nav.s + gi.left;
        ri.pts.forEach((p, k) => {
          const q = at(Math.min(nav.s + (k + 1) * ROUTE.STEP, gs));
          out.worstPtsM = Math.max(out.worstPtsM, Math.hypot(p[0] - q[0], p[1] - q[1]));
        });
        out.worstGoalM = Math.max(out.worstGoalM, Math.abs(ri.goalD - Math.max(0, gi.left)));
      }
      if (over || stood !== null) { bad = over ? 'overshot at 5 m/s' : 'arrived moving'; break; }
      if (gi.left <= STEP) { step(0, gi.left); break; }
      step(5);
      driven += STEP;
    }
    if (bad) { out.failures.push({ i, why: bad }); continue; }
    const gi = nav.goalInfo(), ri = nav.routeInput(), g = at(nav.s);
    if (stood === null || !gi || !gi.reached) { out.failures.push({ i, why: 'not arrived standing' }); continue; }
    if (ri.goalD > 1e-6 || ri.pts.some((p) => Math.hypot(p[0] - g[0], p[1] - g[1]) > 0.05)) out.failures.push({ i, why: 'route input not at the destination' });
    out.worstStopM = Math.max(out.worstStopM, Math.abs(stood));
    out.arrived++;
    // standing there stays arrived; moving on does not drop it
    for (let k = 0; k < 20; k++) step(k < 10 ? 0 : 3, k < 10 ? 0 : 1);
    if (!nav.goalInfo() || !nav.goalInfo().reached || over) out.failures.push({ i, why: 'arrival not kept' });
    // the same destination driven past: overshoot GOAL.PAST m past it
    nav.reset(A, s0);
    stood = null; over = false;
    nav.setGoal(goal, (e) => { stood = e; }, { stop: true, onOvershoot: () => { over = true; } });
    let past = null;
    for (let d = 0; d < MAX_DRIVE && !over; d += STEP) {
      const gi2 = nav.goalInfo();
      if (gi2 && gi2.left != null && gi2.left < 0) past = -gi2.left;
      step(5);
    }
    if (!over || nav.goalInfo() !== null || stood !== null || past === null || past > GOAL.PAST + 0.01) {
      out.failures.push({ i, why: `no overshoot (${over}, past ${past})` });
    } else out.overshot++;
  }
  return out;
}

async function main() {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const args = {};
  for (let i = 2; i < process.argv.length; i++) { const a = process.argv[i]; if (a.startsWith('--')) args[a.slice(2)] = process.argv[++i]; }
  const { fileURLToPath } = await import('node:url');
  const dir = fileURLToPath(new URL('../towns/', import.meta.url));
  const towns = (args.towns || 'town_1015-98782ab7,town_2002-8c5d282b,town_osm_sapporo,town_osm_nishioi').split(',');
  let bad = 0;
  for (const t of towns) {
    const data = JSON.parse(fs.readFileSync(path.join(dir, `${t}.json`), 'utf8'));
    const r = checkTown(data, Number(args.n || 30));
    bad += r.failures.length;
    console.log(`${t}: ${r.arrived}/${r.routes} arrived, ${r.meanM.toFixed(0)} m on average, farthest end ${r.worstEndM.toFixed(1)} m, ` +
      `${r.rerouted} rerouted, ${r.msPlan.toFixed(1)} ms per destination${r.failures.length ? `\n  ${JSON.stringify(r.failures)}` : ''}`);
    const q = checkStops(data, Math.max(1, Math.round(Number(args.n || 30) / 3)));
    bad += q.failures.length;
    console.log(`  stopping: ${q.arrived}/${q.routes} stood at the destination (farthest ${q.worstStopM.toFixed(2)} m), ${q.overshot} overshot ` +
      `when driven past, route input off by ${q.worstPtsM.toFixed(3)} m / ${q.worstGoalM.toFixed(3)} m${q.failures.length ? `\n  ${JSON.stringify(q.failures)}` : ''}`);
  }
  process.exit(bad ? 1 : 0);
}

if (typeof process !== 'undefined' && process.argv?.[1]) {
  const { pathToFileURL } = await import('node:url');
  if (import.meta.url === pathToFileURL(process.argv[1]).href) await main();
}

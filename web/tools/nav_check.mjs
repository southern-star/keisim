// Check of the destination routes of the in-browser KeiPilot (src/nav.js setGoal, src/navplan.js) without the model
// or a browser: in each town, routes to random destinations, the car moved along the route 1.5 m at a time (no
// physics) until src/nav.js says it has arrived. Some of them with the driver taking another turn at the first junction
// (the route is planned again from there), some with the destination set after 100 m of random driving. Prints one
// line per town and exits 1 on a failure.
//   node tools/nav_check.mjs [--towns town_1015-98782ab7,town_osm_sapporo] [--n 30]
// The checks themselves (checkTown) also run in a page: import this module and pass the town's JSON.
import { buildLanes, createNavigator } from '../src/nav.js';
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

async function main() {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const args = {};
  for (let i = 2; i < process.argv.length; i++) { const a = process.argv[i]; if (a.startsWith('--')) args[a.slice(2)] = process.argv[++i]; }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'towns');
  const towns = (args.towns || 'town_1015-98782ab7,town_2002-8c5d282b,town_osm_sapporo,town_osm_nishioi').split(',');
  let bad = 0;
  for (const t of towns) {
    const data = JSON.parse(fs.readFileSync(path.join(dir, `${t}.json`), 'utf8'));
    const r = checkTown(data, Number(args.n || 30));
    bad += r.failures.length;
    console.log(`${t}: ${r.arrived}/${r.routes} arrived, ${r.meanM.toFixed(0)} m on average, farthest end ${r.worstEndM.toFixed(1)} m, ` +
      `${r.rerouted} rerouted, ${r.msPlan.toFixed(1)} ms per destination${r.failures.length ? `\n  ${JSON.stringify(r.failures)}` : ''}`);
  }
  process.exit(bad ? 1 : 0);
}

if (typeof process !== 'undefined' && process.argv && import.meta.url === `file://${process.argv[1]}`) main();

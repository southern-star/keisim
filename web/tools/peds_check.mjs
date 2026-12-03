// The people of src/pedestrians.js with the surrounding cars of src/traffic.js, without a browser: fast-forward a town
// exported with its walkways (scripts/export_town.py --walk) and count what must not happen.
//   node web/tools/peds_check.mjs [--town 3000-7eae7d60] [--tdir .towns] [--seed 7] [--sec 600] [--cars N]
//                                 [--peds 0]   (nobody: the cars alone, to compare)
//                                 [--scramble 0]   (the scramble junctions' zebras and diagonals unused: stage B2)
//                                 [--inroad 0] [--cross 0]   (nobody in the 路側帯 / crossing away from a zebra: B3)
//                                 [--cross X]   (crossing away from a zebra X times as often as by default: ?cross=X)
//                                 [--signals FILE]   (also print every zebra's pedestrian light at t = 0, 7, 14, …
//                                                     as JSON to FILE, to compare with KeiSim's)
// Stages of docs/browser_peds.md. B1: nobody walking or waiting is on the road's surface. B2: no moving car touches
// someone on a zebra, nobody sets off at red, and no car stands inside a junction for 40 s. B3: no car moves inside a
// scramble junction during the people's phase. B4: no moving car touches someone walking in a 路側帯 or crossing away
// from a zebra either.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a.startsWith('--')) args[a.slice(2)] = process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : '1';
}
const imp = (p) => import(pathToFileURL(path.join(root, p)).href);
const { buildLanes } = await imp('src/nav.js');
const { createTraffic } = await imp('src/traffic.js');
const { CROSS_RATE, PED, pedSignal } = await imp('src/pedestrians.js');
const town = args.town || '3000-7eae7d60', tdir = (args.tdir || '.towns').replace(/[^\w.-]/g, '');
const data = JSON.parse(fs.readFileSync(path.join(root, tdir, `town_${town}.json`), 'utf8'));
const lanes = buildLanes(data);
const sec = Number(args.sec || 600), DT = 0.05;
const roadKm = lanes.reduce((a, l) => a + l.len, 0) / 1000;
const traffic = createTraffic(data, lanes, { count: Number(args.cars) || Math.min(40, Math.round(roadKm * 12)),
  seed: Number(args.seed || 7), peds: args.peds !== '0', scramble: args.scramble !== '0', inRoad: args.inroad !== '0',
  ...(args.cross !== undefined ? { crossRate: Number(args.cross) * CROSS_RATE } : {}) });
const far = { x: 1e5, y: 1e5, yaw: 0, v: 0, steer: 0 }, nav = { s: 0, decision: null };
traffic.reset(far);

const inRing = (r, x, y) => {
  let c = false;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const [xi, yi] = r[i], [xj, yj] = r[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
};
const polys = data.surfaces.road.map((p) => {
  const xs = p.outer.map((q) => q[0]), ys = p.outer.map((q) => q[1]);
  return { ...p, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] };
});
const onRoad = (x, y) => polys.some((p) => x >= p.box[0] && x <= p.box[2] && y >= p.box[1] && y <= p.box[3]
  && inRing(p.outer, x, y) && !(p.holes || []).some((h) => inRing(h, x, y)));

const used = traffic.pedCrossings.filter((c) => c.on).length;
const stand = new Map();                 // car -> s standing on a connector
const scr = data.junctions.filter((j) => j.signalized && j.phases === 3);
const scrMoving = new Set();            // car|junction|people's phase number: it moved inside during that phase
let scrPhases = 0, scrLast = scr.map(() => false), scrMaxPeople = 0;
const inRoadWw = data.walk.walkways.map((w) => !!w.in_road);
let stallMax = 0, vSum = 0, vN = 0, roadsideMax = 0, passing = 0;
let onRoadSteps = 0, boxStands = 0, crossSteps = 0, maxOnZebra = 0, waitMax = 0, bad = 0;
const t0 = performance.now();
for (let k = 1, t = 0; k <= Math.round(sec / DT); k++) {
  t += DT;
  traffic.step(DT, t, far, nav);
  let nCross = 0;
  if (k % 4 === 0) {
    for (const p of traffic.people) {
      if (p.mode === PED.CROSS) nCross++;
      else if (!inRoadWw[p.w] && onRoad(p.x, p.y)) onRoadSteps++;   // (a 路側帯 and the way to its kerb are on the road)
      if (p.mode === PED.CROSS) stallMax = Math.max(stallMax, p.stall);
      if (p.mode === PED.WAIT) waitMax = Math.max(waitMax, p.cwWait);
      if (![p.x, p.y, p.yaw, p.phase].every(Number.isFinite)) bad++;
    }
    crossSteps += nCross; maxOnZebra = Math.max(maxOnZebra, nCross);
    roadsideMax = Math.max(roadsideMax, traffic.people.filter((p) => p.mode === PED.WALK && inRoadWw[p.w]).length);
    for (const c of traffic.cars) { vSum += c.v; vN++; }
  }
  scr.forEach((J, i) => {
    const [, left, r] = pedSignal(J, 2, t);
    const on = left > 0;
    if (on && !scrLast[i]) scrPhases++;
    scrLast[i] = on;
    if (!on) return;
    const n = k % 4 === 0 ? traffic.people.filter((p) => p.mode === PED.CROSS && Math.hypot(p.x - J.pos[0], p.y - J.pos[1]) < J.radius + 8).length : 0;
    scrMaxPeople = Math.max(scrMaxPeople, n);
    if (r < 1) return;                 // (the first second: a car that went in at the end of its yellow may still roll out)
    for (const c of traffic.cars) {
      const g = c.route.segs[c.seg];
      if (g.kind === 'conn' && g.conn.junction === J.id && c.v > 0.5) scrMoving.add(`${c.id}|${J.id}|${Math.floor((t + J.offset) / ((J.green + J.yellow + (J.arrow || 0) + J.allred) * 3))}`);
    }
  });
  for (const c of traffic.cars) {
    const inBox = c.route.segs[c.seg].kind === 'conn' && c.v < 0.1;
    const s = inBox ? (stand.get(c.id) || 0) + DT : 0;
    if (s >= 39.9 && (stand.get(c.id) || 0) < 39.9) boxStands++;
    stand.set(c.id, s);
  }
}
const st = traffic.pedStats || {};
const out = {
  town, seconds: sec, cars: traffic.n, people: traffic.peds, corner_people: traffic.people.filter((p) => p.corner).length,
  zebras_used: used, zebras: traffic.pedCrossings.length,
  crossed: st.crossed, set_off_at_red: st.redStarts, set_off_flashing: st.lateStarts, not_over_in_time: st.unfinished,
  walked_back: st.retreats, gave_up_waiting: st.gaveUp, longest_wait: +waitMax.toFixed(1),
  most_on_zebras: maxOnZebra, cars_held_for_zebra: traffic.cwYields,
  car_ped_contacts_moving: traffic.carPedMoving, car_ped_contacts: traffic.carPedContacts,
  car_car_contacts: traffic.npcContacts, cars_standing_40s_in_junction: boxStands,
  roadside_walkers_most: roadsideMax, crossed_away_from_zebra: st.midCrossed, turned_back_on_road: st.turnedBack, longest_stand_on_road: +stallMax.toFixed(1),
  cars_mean_kmh: +(vSum / Math.max(vN, 1) * 3.6).toFixed(1),
  scramble_junctions: scr.length, people_phases: scrPhases, scramble_crossed: st.scrCrossed, diagonal_crossed: st.diagonals,
  scramble_not_over_in_time: st.scrUnfinished, most_on_one_scramble: scrMaxPeople,
  cars_moving_in_scramble_in_people_phase: scrMoving.size,
  off_zebra_on_road_samples: onRoadSteps, bad_rows: bad, ms: Math.round(performance.now() - t0),
};
console.log(JSON.stringify(out, null, 1));
if (args.signals) {
  const rows = [];
  for (let t = 0; t <= 210; t += 7) rows.push(traffic.pedCrossings.map((c) => pedSignal(c.J, c.phase, t)[0]));
  fs.writeFileSync(args.signals, JSON.stringify(rows));
}
const ok = args.peds === '0' || (traffic.peds > 0 && onRoadSteps === 0 && bad === 0 && st.redStarts === 0 && traffic.carPedMoving === 0);
console.log(`RESULT: ${ok ? 'OK' : 'FAIL'}`);
process.exit(ok ? 0 : 1);

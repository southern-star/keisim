// The in-browser KeiPilot among the people of a town with walkways, in real time as a visitor sees it (stage B5 of
// docs/browser_peds.md): opens index.html?pilot=mc in headless Chrome, lets the page drive by itself for `--sec`
// seconds of town time (window.__pilotRun is not used: the model's delay is the real one) and counts
//   - the ego's contacts with people, each with where the person was (on a zebra, crossing away from one, walking in a
//     路側帯, waiting at a kerb), the ego's speed then and 1 and 2 s before, its light and where on the car;
//   - its contacts with cars, restarts (with the reason), stands of more than 30 s (with the light and what is ahead);
//   - junctions and scramble junctions it went through, the times it stood for someone on a zebra in its way (a yield)
//     and the times it passed within 1 m of someone crossing while moving;
//   - model calls a second, inference and model-frame times, frames a second, town time per second of the clock.
//   node tools/peds_drive.mjs --town 3001-7eae7d60 [--tdir .towns] [--sec 600] [--model models/keipilot_mc16.onnx]
//                             [--cross 0.5]   (?cross=X: crossing away from a zebra X times as often)
//                             [--pilot mc] [--cars N] [--peds 0] [--ep webgpu|wasm] [--pace S] [--starthold 0]
//                             [--out FILE.json]   (everything counted, as JSON)
//                             [--shots DIR] [--trace S] [--turn left|straight|right]   (a screenshot within a second of every contact with a person, and one
//                             a minute)
// Real time on a GPU that something else is using is slower: the summary's "town time x" and model calls a second
// show it. Needs what tools/pilot_check.mjs needs.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { createServer } from './serve.mjs';

const args = {};
for (let i = 2; i < process.argv.length; i++) { const a = process.argv[i]; if (a.startsWith('--')) { const k = a.slice(2); const v = process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : '1'; args[k] = v; } }
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const town = args.town || '3001-7eae7d60', tdir = (args.tdir || '.towns').replace(/[^\w.-]/g, ''), sec = Number(args.sec || 600);
const data = JSON.parse(fs.readFileSync(path.join(root, tdir, `town_${town}.json`), 'utf8'));
if (!data.walk) { console.error(`town_${town}.json has no walkways (scripts/export_town.py --walk)`); process.exit(1); }
const junctions = data.junctions.map((j) => ({ id: j.id, x: j.pos[0], y: j.pos[1], r: j.radius, signalized: !!j.signalized,
  phases: j.phases || 0, green: j.green, yellow: j.yellow, allred: j.allred, arrow: j.arrow || 0, offset: j.offset }));
const inRoad = data.walk.walkways.map((w) => !!w.in_road);
const exe = process.env.CHROME || ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  'C:/Program Files/Google/Chrome/Application/chrome.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find((p) => fs.existsSync(p));
if (!exe) { console.error('No Chrome found - set CHROME=/path/to/browser'); process.exit(1); }
const glFlags = ['--enable-gpu', '--enable-unsafe-webgpu',
  ...(process.platform === 'linux' ? ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'] : [])];

/** In the page: wrap the traffic's step and reset, and keep the counts in window.__rec. */
async function install({ junctions, inRoad, trace }) {
  const P = window.__pilot, tr = P.traffic;
  const { signalState } = await import(new URL('src/world/signals.js', location.href).href);
  const { pedSignal, PED } = await import(new URL('src/pedestrians.js', location.href).href);
  const EGO = { L: 4.5, W: 1.85 }, PED_R = 0.3, LIGHTS = ['red', 'yellow', 'green'], PSIG = ['red', 'green', 'flashing'];
  const J = new Map(junctions.map((j) => [j.id, j]));
  P.reset();                                                 // the counts start with the recorder
  const rec = window.__rec = { T: 0, dist: 0, ped: [], car: [], stands: [], scramble: [], junctions: 0, signals: 0,
    yields: [], close: [], trace: [], trafficResets: 0, flag: 0, error: null };
  let traceT = 0;
  const hist = [];                                           // the ego's speed, newest last (3 s)
  let stand = 0, standRow = null, inside = null, yl = null;
  const lastClose = new Map();
  const r1 = (x) => Math.round(x * 10) / 10, r2 = (x) => Math.round(x * 100) / 100;
  const frame = (ego, x, y) => { const dx = x - ego.x, dy = y - ego.y, c = Math.cos(ego.yaw), s = Math.sin(ego.yaw); return [dx * c + dy * s, -dx * s + dy * c]; };
  /** The ego's next decision junction: its true light (null: no signal), metres to its entry (< 0: inside), the turn. */
  const light = (nav, t) => {
    const d = nav && nav.decision;
    if (!d) return null;
    const j = J.get(d.junction), ph = d.lane ? d.lane.signal : null;
    return { state: j && j.signalized && ph !== null && ph !== undefined ? LIGHTS[signalState(j, ph, t)] : null,
      dist: r1(d.sIn - nav.s), turn: d.turn, junction: d.junction };
  };
  const model = () => {
    const s = P.state();
    if (!s.plan) return null;
    const tl = s.plan.tl ? ['red', 'yellow', 'green', 'none', 'red+arrow'][s.plan.tl.indexOf(Math.max(...s.plan.tl))] : null;
    return { light: tl, target: r1(s.plan.target * 3.6), raw: r1(s.plan.raw * 3.6), held: !!s.plan.held };
  };
  const kindOf = (p) => (p.mode === PED.CROSS ? (p.cw >= 0 ? 'zebra' : 'mid') : p.mode === PED.WAIT ? 'kerb' : inRoad[p.w] ? 'roadside' : 'sidewalk');
  const personRow = (p, ego, t) => {
    const [lon, lat] = frame(ego, p.x, p.y), c = p.cw >= 0 ? tr.pedCrossings[p.cw] : null;
    return { id: p.id, kind: kindOf(p), lon: r2(lon), lat: r2(lat), walking: r1(p.vel), back: !!p.cwRetreat,
      ...(c ? { zebra: p.cw, diagonal: !!c.diagonal, scramble: c.J.phases === 3, pedLight: PSIG[pedSignal(c.J, c.phase, t)[0]] } : {}) };
  };
  const nearJ = (ego) => { let best = null, bd = 1e9; for (const j of junctions) { const d = Math.hypot(ego.x - j.x, ego.y - j.y); if (d < bd) { bd = d; best = j; } } return { junction: best.id, m: r1(bd), in: bd < best.r, scramble: best.phases === 3, signal: best.signalized }; };
  const ahead = (ego) => {                                   // the nearest person and car in the 15 m before the bonnet
    let pr = null, cr = null;
    for (const p of tr.people) {
      const [lon, lat] = frame(ego, p.x, p.y);
      if (lon > EGO.L / 2 && lon < EGO.L / 2 + 15 && Math.abs(lat) < 3 && (!pr || lon < pr.lon)) pr = { kind: kindOf(p), lon: r1(lon), lat: r1(lat) };
    }
    for (const c of tr.cars) {
      const [lon, lat] = frame(ego, c.xy[0], c.xy[1]);
      if (lon > EGO.L / 2 && lon < EGO.L / 2 + 15 && Math.abs(lat) < 2 && (!cr || lon < cr.lon)) cr = { lon: r1(lon), lat: r1(lat), kmh: r1(c.v * 3.6) };
    }
    return { person: pr, car: cr };
  };
  const closeStand = (why) => { if (standRow) { standRow.dur = r1(stand); standRow.end = why; rec.stands.push(standRow); standRow = null; } };

  function after(dt, t, ego, nav, dPed, dCar) {
    rec.T += dt; rec.dist += ego.v * dt;
    hist.push(ego.v); if (hist.length > 61) hist.shift();
    const vAgo = (s) => hist[Math.max(0, hist.length - 1 - Math.round(s / dt))];
    const lt = light(nav, t);
    // --trace S: the true light and the model's reading every S seconds
    if (trace > 0 && (traceT += dt) >= trace) { traceT = 0; rec.trace.push({ t: r1(rec.T), x: r1(ego.x), y: r1(ego.y), kmh: r1(ego.v * 3.6), light: lt, model: model() }); }
    // the junction the ego is in
    let inJ = null;
    for (const j of junctions) if (Math.hypot(ego.x - j.x, ego.y - j.y) < j.r) { inJ = j; break; }
    if (inJ && inside !== inJ.id) {
      inside = inJ.id; rec.junctions++;
      if (inJ.signalized) rec.signals++;
      if (inJ.phases === 3) rec.scramble.push({ t: r1(rec.T), junction: inJ.id });
    } else if (!inJ) inside = null;
    const here = () => ({ t: r1(rec.T), x: r1(ego.x), y: r1(ego.y), kmh: r1(ego.v * 3.6), light: lt, at: nearJ(ego) });
    if (dPed > 0) {
      const hit = tr.people.filter((p) => { const [lon, lat] = frame(ego, p.x, p.y); return Math.abs(lon) < EGO.L / 2 + PED_R && Math.abs(lat) < EGO.W / 2 + PED_R && kindOf(p) !== 'sidewalk'; });
      rec.ped.push({ ...here(), kmh1: r1(vAgo(1) * 3.6), kmh2: r1(vAgo(2) * 3.6), steer: r2(ego.steer || 0), model: model(),
        people: hit.map((p) => personRow(p, ego, t)) });
      rec.flag++;
    }
    if (dCar > 0) {
      let best = null, bd = 1e9;
      for (const c of tr.cars) { const d = Math.hypot(c.xy[0] - ego.x, c.xy[1] - ego.y); if (d < bd) { bd = d; best = c; } }
      const [lon, lat] = best ? frame(ego, best.xy[0], best.xy[1]) : [0, 0];
      rec.car.push({ ...here(), kmh1: r1(vAgo(1) * 3.6), model: model(),
        car: best ? { lon: r2(lon), lat: r2(lat), kmh: r1(best.v * 3.6), len: best.L, heading: r2(((best.yaw - ego.yaw) * 180 / Math.PI + 540) % 360 - 180) } : null });
    }
    // stands of more than 30 s
    if (ego.v < 0.1) {
      stand += dt;
      if (stand > 30 && !standRow) standRow = { ...here(), model: model(), ahead: ahead(ego) };
    } else { closeStand('drove on'); stand = 0; }
    // the people crossing: someone on a zebra in the ego's way (it stands for them: a yield), and close passes
    let zLon = Infinity;
    for (const p of tr.people) {
      if (p.mode !== PED.CROSS) continue;
      const [lon, lat] = frame(ego, p.x, p.y);
      if (ego.v > 1 && Math.abs(lon) < EGO.L / 2 + PED_R + 1 && Math.abs(lat) < EGO.W / 2 + PED_R + 1) {
        if (rec.T - (lastClose.get(p.id) ?? -1e9) > 5) rec.close.push({ t: r1(rec.T), kind: kindOf(p), kmh: r1(ego.v * 3.6), lon: r2(lon), lat: r2(lat), at: nearJ(ego) });
        lastClose.set(p.id, rec.T);
      }
      if (p.cw >= 0 && lon > EGO.L / 2 && lon < EGO.L / 2 + 10 && Math.abs(lat) < 3.5) zLon = Math.min(zLon, lon);
    }
    let yielding = false;
    if (zLon < Infinity && ego.v < 0.5 && !(lt && lt.dist > -0.5 && lt.dist < 25 && lt.state !== null && lt.state !== 'green')) {
      yielding = !tr.cars.some((c) => { const [lon, lat] = frame(ego, c.xy[0], c.xy[1]); return lon > 2 && lon < zLon && Math.abs(lat) < 2; });
    }
    if (yielding) {
      if (!yl) yl = { ...here(), dur: 0, last: 0 };
      yl.dur += dt; yl.last = rec.T;
    } else if (yl && rec.T - yl.last > 1.5) {
      if (yl.dur >= 1) { yl.dur = r1(yl.dur); delete yl.last; rec.yields.push(yl); }
      yl = null;
    }
  }

  const step0 = tr.step, reset0 = tr.reset;
  tr.reset = (ego) => { rec.trafficResets++; closeStand('restart'); stand = 0; inside = null; return reset0(ego); };
  tr.step = (dt, t, ego, nav) => {
    const pc0 = tr.pedContacts, cc0 = tr.contacts;
    step0(dt, t, ego, nav);
    try { after(dt, t, ego, nav, tr.pedContacts - pc0, tr.contacts - cc0); } catch (e) { rec.error = String((e && e.stack) || e); }
  };
  rec.finish = () => {
    closeStand('end of the run');
    if (yl && yl.dur >= 1) { yl.dur = r1(yl.dur); delete yl.last; rec.yields.push(yl); }
    const { finish, ...out } = rec;
    return { ...out, T: r1(rec.T), dist: r1(rec.dist), people: tr.peds, cars: tr.n, pedStats: { ...tr.pedStats }, cwYieldsByCars: tr.cwYields };
  };
  return { people: tr.peds, cars: tr.n };
}

const KEYS = { left: 'ArrowLeft', straight: 'ArrowUp', right: 'ArrowRight' };
const server = createServer();
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/index.html`;
const browser = await puppeteer.launch({
  executablePath: exe, headless: true,
  args: [...glFlags, '--ignore-gpu-blocklist', '--no-sandbox', '--no-first-run', '--disable-extensions', '--window-size=1280,720'],
  defaultViewport: { width: 1280, height: 720, deviceScaleFactor: 1 },
  protocolTimeout: 900000,
});
let code = 0;
try {
  const page = await browser.newPage();
  const warns = [];
  let lastT = 0;
  page.on('console', (m) => {
    const text = m.text();
    if (text.startsWith('[pilot]')) { warns.push({ t: Math.round(lastT), why: text.slice(8) }); console.log(`  ${Math.round(lastT)} s: ${text}`); }
    else if (m.type() === 'error') console.log(`[error] ${text.slice(0, 300)}`);
  });
  page.on('pageerror', (e) => console.log(`[pageerror] ${e.message}`));
  const q = new URLSearchParams({ pilot: args.pilot || 'mc', town, tdir });
  for (const k of ['model', 'cross', 'peds', 'cars', 'ep', 'pace', 'starthold', 'hz', 'q']) if (args[k] !== undefined) q.set(k, args[k]);
  const t0 = Date.now();
  await page.goto(`${base}?${q}`, { waitUntil: 'load', timeout: 180000 });
  await page.waitForFunction('window.__pilotRun || /読み込めません/.test(document.getElementById("loadlabel").textContent)', { timeout: 600000, polling: 200 });
  if (!(await page.evaluate(() => !!window.__pilotRun))) throw new Error(await page.evaluate(() => document.getElementById('loadlabel').textContent));
  const info = await page.evaluate(() => ({ backend: window.__pilot.backend, adapter: window.__pilot.adapter, rig: window.__pilot.rig }));
  const n = await page.evaluate(install, { junctions, inRoad, trace: Number(args.trace || 0) });
  console.log(`town ${town}${args.cross !== undefined ? `, cross x${args.cross}` : ''}: ready in ${((Date.now() - t0) / 1000).toFixed(1)} s, backend ${info.backend}${info.adapter ? ` (${info.adapter})` : ''}` +
    `${info.rig ? `, cameras ${info.rig.join(' + ')}` : ''}, model ${args.model || 'the default'}, ${n.cars} cars, ${n.people} people, ` +
    `${junctions.filter((j) => j.phases === 3).length} scramble junctions`);
  if (args.shots) fs.mkdirSync(args.shots, { recursive: true });
  const poll = () => page.evaluate(() => { const s = window.__pilot.state(), r = window.__rec; return { T: r.T, n: s.nInfer, infer: s.inferMs, cap: s.captureMs, read: s.readMs || 0, fps: window.__stats.fps, resets: s.resets, flag: r.flag, peds: r.ped.length, cars: r.car.length, err: r.error, kmh: s.car.v * 3.6, w: Date.now() }; });
  const first = await poll(), fps = [], infer = [], cap = [], read = [];
  let flag = 0, shots = 0, minute = 0, last = first;
  const deadline = Date.now() + (sec * 3 + 120) * 1000;      // (a town that runs at a third of real time is not worth more)
  while (last.T < sec && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, last.flag > flag ? 0 : 500));
    if (KEYS[args.turn]) await page.keyboard.press(KEYS[args.turn]);   // --turn: the same way at every junction
    last = await poll(); lastT = last.T;
    if (last.err) throw new Error(`recorder: ${last.err}`);
    if (last.T > 5) { fps.push(last.fps); infer.push(last.infer); cap.push(last.cap); read.push(last.read); }
    if (last.flag > flag) {
      flag = last.flag;
      if (args.shots && shots < 20) await page.screenshot({ path: `${args.shots}/contact_${String(++shots).padStart(2, '0')}_${Math.round(last.T)}s.jpg`, quality: 80 });
    }
    if (last.T >= (minute + 1) * 60) {
      minute = Math.floor(last.T / 60);
      console.log(`  ${String(minute).padStart(2)} min: ${last.kmh.toFixed(0).padStart(2)} km/h, people ${last.peds}, cars ${last.cars}, restarts ${last.resets}, ${last.fps.toFixed(0)} fps`);
      if (args.shots) await page.screenshot({ path: `${args.shots}/min_${String(minute).padStart(2, '0')}.jpg`, quality: 80 });
    }
  }
  const out = await page.evaluate(() => window.__rec.finish());
  const wall = (last.w - first.w) / 1000;
  const med = (x) => (x.length ? [...x].sort((p, q) => p - q)[x.length >> 1] : 0), mean = (x) => (x.length ? x.reduce((p, q) => p + q, 0) / x.length : 0);
  const speed = { wall: Math.round(wall), townTimeX: +((last.T - first.T) / wall).toFixed(3), callsPerS: +((last.n - first.n) / wall).toFixed(1),
    inferMs: +med(infer).toFixed(1), modelFrameMs: +med(cap).toFixed(1), readBackMs: +mean(read).toFixed(1), fps: +mean(fps).toFixed(1), fpsMin: +Math.min(...fps).toFixed(1) };
  const res = { town, cross: args.cross === undefined ? 1 : Number(args.cross), model: args.model || null, backend: info.backend, sec: out.T,
    km: +(out.dist / 1000).toFixed(2), meanKmh: +(out.dist / out.T * 3.6).toFixed(1), people: out.people, cars: out.cars,
    pedContacts: out.ped.length, carContacts: out.car.length, restarts: last.resets, restartWhy: warns, stands30: out.stands.length,
    junctions: out.junctions, signals: out.signals, scramble: out.scramble.length, yields: out.yields.length, close: out.close.length, speed,
    detail: out };
  if (args.out) fs.writeFileSync(args.out, JSON.stringify(res, null, 1));
  console.log(`drove ${out.T.toFixed(0)} s, ${res.km} km, ${res.meanKmh} km/h on average; junctions ${out.junctions} (signals ${out.signals}, scramble ${out.scramble.length})`);
  console.log(`contacts with people ${out.ped.length}, with cars ${out.car.length}; restarts ${last.resets}; stands over 30 s ${out.stands.length}; ` +
    `stood for someone on a zebra ${out.yields.length}; passed within 1 m of someone crossing ${out.close.length} (zebra ${out.close.filter((c) => c.kind === 'zebra').length}, away from one ${out.close.filter((c) => c.kind === 'mid').length})`);
  console.log(`people set off away from a zebra ${out.pedStats.midStarts} (ahead of the ego ${out.pedStats.egoStarts}), crossed on zebras ${out.pedStats.crossed}`);
  console.log(`speed: ${speed.callsPerS} model calls/s, inference ${speed.inferMs} ms, model frame ${speed.modelFrameMs} ms, ${speed.fps} fps (min ${speed.fpsMin}), town time x${speed.townTimeX}`);
  for (const c of out.ped) {
    const p = c.people[0];
    console.log(`  person at ${c.t} s: ${p ? `${p.kind}${p.diagonal ? ' (diagonal)' : ''}${p.scramble ? ' (scramble)' : ''}${p.pedLight ? `, their light ${p.pedLight}` : ''}, at ${p.lon} m ahead / ${p.lat} m left of the centre` : '?'}; ` +
      `ego ${c.kmh} km/h (${c.kmh1} 1 s before, ${c.kmh2} 2 s before), ${c.light ? `light ${c.light.state}, ${c.light.turn}, entry in ${c.light.dist} m` : 'no junction ahead'}, junction ${c.at.junction} ${c.at.m} m`);
  }
  for (const c of out.car) console.log(`  car at ${c.t} s: ego ${c.kmh} km/h (${c.kmh1} 1 s before); the car ${c.car ? `${c.car.kmh} km/h at ${c.car.lon} m ahead / ${c.car.lat} m left, heading ${c.car.heading}°` : '?'}; junction ${c.at.junction} ${c.at.m} m`);
  for (const s of out.stands) console.log(`  stand from ${(s.t - 30).toFixed(0)} s for ${s.dur} s (${s.end}): light ${s.light ? `${s.light.state}, entry in ${s.light.dist} m` : '-'}, model ${s.model ? s.model.light : '-'}, ahead: ${s.ahead.person ? `person (${s.ahead.person.kind}) ${s.ahead.person.lon} m` : 'nobody'}, ${s.ahead.car ? `car ${s.ahead.car.lon} m` : 'no car'}`);
  if (last.T < sec) { console.log(`RESULT: the town only got to ${last.T.toFixed(0)} s of ${sec}`); code = 1; }
} catch (e) {
  console.error(e); code = 1;
} finally {
  await browser.close();
  server.close();
}
process.exit(code);

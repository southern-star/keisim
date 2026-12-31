// Does KeiPilot stop at a light? One car alone is put 42 m before the stop line of a lane, at 85 % of the street's speed, and drives on.
// Noon, dry road, no other cars, no people: harder than usual driving in one way (it comes fast), easier in another. (docs/red_stop_round.md)
//   node tools/stop.mjs                       the six real towns and training towns 1 and 2, both pictures
//   node tools/stop.mjs shibuya training:3    only these places (place:seed)
//   --kinds held,late,green   held: red all the way. late: green, then amber when stopping takes 3 m/s². green: green all the way
//   --same all,now   all: its cameras get the picture people see; now: as they are now      --lanes 24   at most so many lanes of a town, spread over it
//   --model ../models/new.onnx   another model (a path as the page sees it)      --at 5 (pages at a time)      --out file.json   --with old.json (made before, put into the same table)
// passed: the bumper went 3 m over the line. stood: it stopped before that (d: metres left to the line, < 0: over it). time: neither within 14 s.
// left: it left the lane before the line; that does not count.
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import os from 'node:os';
import path from 'node:path';

const A = process.argv.slice(2), opt = {}, want = []; for (let i = 0; i < A.length; i++) if (A[i].startsWith('--')) opt[A[i].slice(2)] = A[++i]; else want.push(A[i]);
const PLACES = want.includes('none') ? [] : want.length ? want : ['shibuya', 'ginza', 'marunouchi', 'roppongi', 'asakusa', 'bypass', 'training:1', 'training:2'];
const kinds = (opt.kinds || 'held,late,green').split(','), sames = (opt.same || 'all,now').split(','), lanes = Number(opt.lanes || 24), here = path.dirname(fileURLToPath(import.meta.url)), tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'stop-'));
for (const k of kinds) if (!['held', 'late', 'green'].includes(k)) throw new Error(`--kinds ${k}`); for (const k of sames) if (!['all', 'now'].includes(k)) throw new Error(`--same ${k}`);

// Runs in the page. The line is 5 m before the lane's end (the junction's entry), the bumper 2.25 m before the car's middle.
const RUN = `const S = KS.forest.signals, PL = KS.nav.planner, out = [], head = (L) => S.heads.find((o) => o.s.junction === L.to && o.s.phase === L.signal);
const all = (KS.nav.lanes || KS.lap).filter((L) => L.signal !== null && L.signal !== undefined && L.len > 38 && head(L)), pick = all.filter((L, i) => Math.floor(i * LANES / all.length) !== Math.floor((i - 1) * LANES / all.length));
for (const L of pick) for (const kind of KINDS) {
  const J = head(L).J, start = L.signal * (J.green + J.yellow + (J.arrow || 0) + J.allred), light = (s) => { J.offset = start + s - KS.time; }, GREEN = 0.2, AMBER = J.green + .01, RED = J.green + J.yellow + .05;      // s into the lane's green
  const line = L.len - 5 - 2.25, v0 = Math.min(L.speed || 8.33, 11.1) * .85, log = []; light(kind === 'held' ? RED : GREEN); KS.place(L.id, Math.max(2, line - 42)); KS.V.reset({ ...KS.V.car }, v0);
  const T0 = KS.time, r0 = KS.restarts; let n = 0, d = 99, end = 'time', amber = false, worst = 0;
  await KS.run(14, { pictures: false, each: (t) => { const c = KS.V.car, q = PL.snap([c.x, c.y], 3, 3).find((o) => o.lane === L), p = KS.pilot.plan; KS.fade = 1; n++;
    if (KS.restarts > r0) { end = 'left'; return true; } if (!q) { end = d > 5 ? 'left' : 'passed'; return true; } d = line - q.s;
    if (kind === 'held') light(RED); else if (!amber) { light(GREEN); if (kind === 'late' && c.v * c.v / 2 / Math.max(d, .1) >= 3) { light(AMBER); amber = true; } }
    if (c.v > 1) worst = Math.min(worst, KS.V.accF[0]); if (n % 6 === 0 && p) log.push([+(t - T0).toFixed(1), +d.toFixed(1), +c.v.toFixed(2), +p.raw.toFixed(2), +(p.tl[0] + p.tl[1]).toFixed(2), +p.tl[2].toFixed(2), kind === 'held' || amber ? 1 : 0]);
    if (c.v < .15 && t - T0 > 1) { end = 'stood'; return true; } if (d < -3) { end = 'passed'; return true; } return false; } });
  out.push({ kind, lane: L.id, road: L.road, len: Math.round(L.len), v0: +v0.toFixed(1), end, d: +d.toFixed(1), v: +KS.V.car.v.toFixed(1), sec: +(KS.time - T0).toFixed(1), worst: +worst.toFixed(1), log }); }
return out;`;      // log, every 0.2 s: [s, m to the line, m/s, the speed asked for, red or amber read, green read, 1 when it has to stop]
const page = ({ place, same }, k) => new Promise((done) => { const [name, seed] = place.split(':'), q = `place=${name}${seed ? `&seed=${seed}` : ''}&intro=0&pilot=1&traffic=0&people=0&sky=noon&road=dry&rounds=0&ort=/node_modules/onnxruntime-web/dist/${same === 'all' ? '&same=all' : ''}${opt.model ? `&model=${opt.model}` : ''}`;
  const w = spawn(process.execPath, [path.join(here, 'shot.mjs'), path.join(tmp, String(k)), RUN.replaceAll('LANES', lanes).replace('KINDS', JSON.stringify(kinds)), '--q', q, '--size', '640x360', '--limit', String(120 + 12 * lanes * kinds.length)]); let s = ''; w.stdout.on('data', (d) => { s += d; });
  w.on('close', () => { const l = s.split('\n').find((x) => x.startsWith('[{')); done(l ? JSON.parse(l) : { failed: s.slice(-400) }); }); });
const jobs = PLACES.flatMap((place) => sames.map((same) => ({ place, same }))), done = [], failed = []; let next = 0; await Promise.all(Array.from({ length: Number(opt.at || 5) }, async () => { while (next < jobs.length) { const k = next++, j = jobs[k], t0 = Date.now(); let r = await page(j, k); if (r.failed) r = await page(j, k);
  if (r.failed) { failed.push(`${j.place} ${j.same}: ${r.failed}`); done[k] = []; } else done[k] = r.map((o) => ({ ...j, ...o })); process.stderr.write(`${j.place} ${j.same}: ${done[k].length} approaches, ${Math.round((Date.now() - t0) / 1000)} s\n`); } }));
fs.rmSync(tmp, { recursive: true }); if (failed.length) { console.log(`FAILED twice\n${failed.join('\n')}`); process.exit(1); }
if (opt.out) fs.writeFileSync(opt.out, JSON.stringify(done.flat()));

const every = [...(opt.with ? opt.with.split(',').flatMap((f) => JSON.parse(fs.readFileSync(f))) : []), ...done.flat()], NAME = { held: '赤のまま', late: '途中で黄', green: '青のまま' }, title = ['場所', 'カメラの景色', '信号', '回', '線を越えた', '止まった', 'うち線の8 m より手前', 'うち線の上', '時間切れ', '（車線を離れた）']; console.log(`| ${title.join(' | ')} |\n|${title.map(() => '---').join('|')}|`);
for (const place of [...new Set(every.map((o) => o.place))]) for (const same of ['all', 'now']) for (const kind in NAME) { const R = every.filter((o) => o.place === place && o.same === same && o.kind === kind), Q = R.filter((o) => o.end !== 'left'), N = (f) => Q.filter(f).length; if (R.length) console.log(`| ${[place, same === 'all' ? '人と同じ' : 'いまの設定', NAME[kind], Q.length, N((o) => o.end === 'passed'), N((o) => o.end === 'stood'), N((o) => o.end === 'stood' && o.d > 8), N((o) => o.end === 'stood' && o.d < 0), N((o) => o.end === 'time'), R.length - Q.length].join(' | ')} |`); }

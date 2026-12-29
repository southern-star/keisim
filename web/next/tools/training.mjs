// How KeiPilot does in each quarter of the training town (?place=training), one drive through the quarter for every town and picture.
//   node tools/training.mjs                    the quarters, towns 1 to 3, its cameras see what the screen shows
//   dining avenue        only these quarters   --seeds 1,2,3,4   other towns (another number: other houses, signs, leaves, people and cars)
//   --same all,none      all: the same picture for both (as the town is meant); none: with the help the real towns give its cameras; both for a comparison
//   --model ../models/new.onnx   another model (a path as the page sees it)      --at 4 (drives at a time)      --out file.json   --with old.json (drives made before, put into the same table)
// A drive ends at the end of the quarter, when the app has to begin anew (the car stood too long or left the road), or when the time is over.
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import os from 'node:os';
import path from 'node:path';
import { script } from './drive.mjs';

// quarter: name, hour and road, from [road, metres] to [road, metres] (< 0: before its end), seconds that are enough even with every light red
const CASES = { dining: ['夜の飲食街', 'sky=night&road=wet', [7, 6], [8, -42], 110], five: ['五差路', 'sky=night&road=wet', [8, -46], [2, 42], 100], avenue: ['銀杏並木の大通り', 'sky=noon&road=dry', [2, 42], [1, -4], 110], homes: ['住宅街', 'sky=noon&road=dry', [14, 4], [19, -8], 150] };
const A = process.argv.slice(2), opt = {}, want = []; for (let i = 0; i < A.length; i++) if (A[i].startsWith('--')) opt[A[i].slice(2)] = A[++i]; else want.push(A[i]);
for (const k of want) if (!CASES[k] && k !== 'nothing') throw new Error(`${k}: ${Object.keys(CASES).join(', ')}`);
const here = path.dirname(fileURLToPath(import.meta.url)), tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'training-')), seeds = (opt.seeds || '1,2,3').split(',').map(Number), sames = (opt.same || 'all').split(',');

const drive = ({ quarter, seed, same }, k) => new Promise((done) => {
  const [, q, [r0, s0], [r1, s1], sec] = CASES[quarter], limit = Math.round(sec * 1.6 + 60);
  const start = `const at = (road, s) => { const L = KS.lap.find((o) => o.road === road); return [L, s < 0 ? L.len + s : s]; }, [L0, S0] = at(${r0}, ${s0}), [L1, S1] = at(${r1}, ${s1}), i1 = KS.lap.indexOf(L1); KS.place(L0.id, S0 + ${seed % 4}); KS.fade = 1; p = [C().x, C().y]; const over = (c) => { if (KS.restarts) return -1; const q = lane(c), i = q ? KS.lap.indexOf(q.L) : -1; return i === i1 && q.L.len - q.left >= S1 ? 1 : 0; };`;
  const w = spawn(process.execPath, [path.join(here, 'shot.mjs'), path.join(tmp, String(k)), script({ sec, limit: limit - 25, start, until: 'over(c)' }), '--q', `place=training&${q}&seed=${seed}&rounds=0&pilot=1&ort=/node_modules/onnxruntime-web/dist/&same=${same}${opt.model ? `&model=${opt.model}` : ''}`, '--size', '640x360', '--limit', String(limit)]);
  let s = ''; w.stdout.on('data', (d) => { s += d; }); w.on('close', () => { const l = s.split('\n').find((x) => x.startsWith('{')); done(l ? JSON.parse(l) : { failed: s.slice(-300) }); });
});
const jobs = want.includes('nothing') ? [] : seeds.flatMap((seed) => sames.flatMap((same) => Object.keys(CASES).filter((k) => !want.length || want.includes(k)).map((quarter) => ({ quarter, seed, same }))));
const done = []; let next = 0; await Promise.all(Array.from({ length: Number(opt.at || 4) }, async () => { while (next < jobs.length) { const k = next++; done[k] = { ...jobs[k], r: await drive(jobs[k], k) }; process.stderr.write(`${done.filter(Boolean).length}/${jobs.length} ${Object.values(jobs[k]).join(' ')} ${JSON.stringify(done[k].r)}\n`); } }));
if (opt.out) fs.writeFileSync(opt.out, JSON.stringify(done, null, 1)); fs.rmSync(tmp, { recursive: true });

const all = [...(opt.with ? opt.with.split(',').flatMap((f) => JSON.parse(fs.readFileSync(f))) : []), ...done], title = ['区画', 'カメラの景色', '走り抜けた', 'km/h（最低〜最高）', '理由なく停止[%]', '最長[秒]', '強いブレーキ[回/分]', '接触', '赤で通過']; console.log(`| ${title.join(' | ')} |\n|${title.map(() => '---').join('|')}|`);
const f1 = (v) => (Math.round(v * 10) / 10).toString(); for (const quarter in CASES) for (const same of ['all', 'none']) {
  const R = all.filter((o) => o.quarter === quarter && o.same === same), ok = R.map((o) => o.r).filter((r) => !r.failed); if (!R.length) continue; const sum = (k) => ok.reduce((a, r) => a + r[k], 0), sec = sum('sec'), v = ok.map((r) => r.kmh);
  console.log(`| ${[CASES[quarter][0], same === 'all' ? '人と同じ' : '手助けあり', `${ok.filter((r) => r.done === 1).length}/${ok.length}${ok.length < R.length ? `（失敗${R.length - ok.length}）` : ''}`, ok.length ? `${f1(3600 * sum('km') / sec)}（${f1(Math.min(...v))}〜${f1(Math.max(...v))}）` : '', f1(100 * sum('stand') / sec), Math.max(0, ...ok.map((r) => r.longest)), f1(60 * sum('hard') / sec), sum('hits'), sum('red')].join(' | ')} |`); }

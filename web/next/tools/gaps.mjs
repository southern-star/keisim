// How KeiPilot drives when its cameras get the same picture as the screen (docs/camera_gaps.md, src/gaps.js).
//   node tools/gaps.mjs                       every place: as it is now, everything the same, and each difference taken away alone
//   node tools/gaps.mjs omori ginza           only these places
//   --only same|each     only "as it is now" and "everything the same", or only the single ones
//   --ids shade,leaves   of the single ones only these      --runs 3   as many drives of each, with other numbers of cars on the road (the table: means, and the slowest and the fastest)
//   --model ../models/new.onnx   another model (a path as the page sees it)      --sec 60 (else what CASES says)   --at 4 (jobs at a time)   --out file.json   --with old.json,older.json (drives made before, put into the same table; `none --with ...` only prints it)
// A drive is the same every time, but one drive is one sample: a red light met or missed changes all that follows. Before a
// difference is struck off the list: --runs 3 at least.
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import os from 'node:os';
import path from 'node:path';

const CASES = [      // place, what is chosen in the panel, the differences that play a part there, seconds, how many cars there are, metres along the road (where the trouble is)
  ['forest', '', 'sun air', 100, 7], ['nishioi', '', 'sun shade heads', 150, 46], ['bypass', '', 'sun shade heads', 120, 80], ['irohazaka', '', 'sun air', 120, 72, 1500], ['irohazaka', 'road=rain', 'sun fog wet air', 100, 72, 5250],
  ['ginza', '', 'sun shade wet lamp night heads', 150, 34], ['omori', '', 'sun shade heads', 150, 11], ['akasaka', '', 'sun shade heads green', 180, 14], ['marunouchi', '', 'sun shade haze heads aside leaves', 180, 30],
  ['roppongi', '', 'sun shade haze heads aside leaves setts', 180, 30], ['asakusa', '', 'sun shade haze heads aside leaves setts', 180, 26], ['shibuya', '', 'sun shade haze heads', 180, 30], ['rainbow', '', 'sun fog joints', 150, 170, 2940], ['rainbow', 'road=rain&sky=morning', 'sun fog wet air joints', 100, 170, 2940],
];
const CARS = [1, 0.8, 1.2, 0.6, 1.4];      // the drives of one case: so many times the usual number
const A = process.argv.slice(2), opt = {}, want = []; for (let i = 0; i < A.length; i++) if (A[i].startsWith('--')) opt[A[i].slice(2)] = A[++i]; else want.push(A[i]);
const at = Number(opt.at || 4), here = path.dirname(fileURLToPath(import.meta.url)), tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gaps-'));

// Runs in the page. Standing counts only where no red or amber light holds the car and nothing on wheels or feet is close ahead.
const DRIVE = `KS.fade = 1; const S = KS.forest.signals, LAMP = 'RYG', PL = KS.nav.planner, C = () => KS.V.car, t0 = performance.now(); let n = 0, m = 0, p = [C().x, C().y], stand = 0, run = 0, green = 0, longest = 0, hard = 0, was = -9, red = 0, off = 0, last = null;
const lane = (c) => { for (const q of PL.snap([c.x, c.y], 2.6, 2.6)) { const L = q.lane, i = Math.max(1, L.cum.findIndex((v) => v >= q.s)), a = L.pts[i - 1], b = L.pts[i]; if (Math.cos(Math.atan2(b[1] - a[1], b[0] - a[0]) - c.yaw) > 0.7) return { L, left: L.len - q.s }; } return null; };
const light = (q) => { if (!S || !q || q.L.signal === null || q.L.signal === undefined) return '-'; const h = S.heads.find((o) => o.s.junction === q.L.to && o.s.phase === q.L.signal); return h ? LAMP[h.state] : '-'; };
const blocked = (c) => { const f = Math.cos(c.yaw), s = Math.sin(c.yaw), near = (x, y) => { const a = (x - c.x) * f + (y - c.y) * s, b = -(x - c.x) * s + (y - c.y) * f; return a > 0 && a < 14 && Math.abs(b) < 2.6; }; return (KS.traffic ? KS.traffic.drawList(c.x, c.y, 30) : []).some((r) => near(r[1], r[2])) || (KS.forest.folk ? KS.forest.folk.people : []).some((q) => near(q.x, q.y)); };
await KS.run(SEC, { pictures: false, each: (t) => { const c = C(), d = Math.hypot(c.x - p[0], c.y - p[1]); n++; if (d < 3) m += d; p = [c.x, c.y]; off = Math.max(off, d < 3 ? Math.abs(KS.dev) : 0);
  if (c.v < 0.3 && t > 4) { const l = light(lane(c)), idle = l !== 'R' && l !== 'Y' && !blocked(c); if (idle) { run += 1 / 30; stand += 1 / 30; if (l === 'G') green += 1 / 30; longest = Math.max(longest, run); } } else run = 0;
  if (KS.V.accF[0] < -5.5) { if (t - was > 3) hard++; was = t; }
  if (S && n % 2 === 0) { const q = lane(c), l = light(q); if (last && last.left < 2.5 && last.l === 'R' && c.v > 0.5 && (!q || q.L !== last.L)) red++; last = q && l !== '-' ? { L: q.L, left: q.left, l } : null; }
  return performance.now() - t0 > LIMIT; } });
return { sec: Math.round(n / 30), km: +(m / 1000).toFixed(2), kmh: +(m / n * 30 * 3.6).toFixed(1), stand: Math.round(stand), green: Math.round(green), longest: Math.round(longest), hard, hits: KS.touch.log.length, red, again: KS.restarts, off: +off.toFixed(1) };`;
const drive = (q, k) => new Promise((done) => {
  const url = `place=${q.place}&${q.q}&intro=0&pilot=1&ort=/node_modules/onnxruntime-web/dist/${q.same ? `&same=${q.same}` : ''}${opt.model ? `&model=${opt.model}` : ''}${q.run ? `&cars=${Math.round(q.cars * CARS[q.run])}` : ''}${q.s ? `&s=${q.s}` : ''}`, sec = Number(opt.sec || q.sec), limit = Math.round(sec * 1.5 + 60);
  const w = spawn(process.execPath, [path.join(here, 'shot.mjs'), path.join(tmp, String(k)), DRIVE.replace('SEC', sec).replace('LIMIT', (limit - 25) * 1000), '--q', url, '--size', '640x360', '--limit', String(limit)]); let s = ''; w.stdout.on('data', (d) => { s += d; }); w.on('close', () => { const l = s.split('\n').find((x) => x.startsWith('{')); done(l ? JSON.parse(l) : { failed: s.slice(-300) }); });
});
const runs = Number(opt.runs || 1), first = Number(opt.from || 0), ids_ = opt.ids && opt.ids.split(','), jobs = []; for (const [place, q, ids, sec, cars, s] of CASES) { if (want.length && !want.includes(place)) continue; const same = [...(opt.only === 'each' ? [] : ['', 'all']), ...(opt.only === 'same' ? [] : ids.split(' ').filter((k) => !ids_ || ids_.includes(k)))]; for (const k of same) for (let run = first; run < runs; run++) jobs.push({ place, q, sec, s, cars, same: k, run }); }
const done = []; let next = 0; await Promise.all(Array.from({ length: at }, async () => { while (next < jobs.length) { const k = next++; done[k] = { ...jobs[k], r: await drive(jobs[k], k) }; process.stderr.write(`${done.filter(Boolean).length}/${jobs.length} ${jobs[k].place} ${jobs[k].same || '-'} ${JSON.stringify(done[k].r)}\n`); } }));
if (opt.out) fs.writeFileSync(opt.out, JSON.stringify(done, null, 1)); fs.rmSync(tmp, { recursive: true });
const all = [...(opt.with ? opt.with.split(',').flatMap((f) => JSON.parse(fs.readFileSync(f))) : []), ...done], title = ['場所', '条件', '人と同じにしたもの', '回', 'km/h（最低〜最高）', '理由なく停止[%]', '最長[秒]', '強いブレーキ[回/分]', '接触', '赤で通過', '走り直し']; console.log(`| ${title.join(' | ')} |\n|${title.map(() => '---').join('|')}|`);
const f1 = (v) => (Math.round(v * 10) / 10).toString(); for (const [place, q, ids] of CASES) for (const same of ['', 'all', ...ids.split(' ')]) {
  const R = all.filter((o) => o.place === place && o.q === q && o.same === same), ok = R.map((o) => o.r).filter((r) => !r.failed); if (!R.length) continue; const sum = (k) => ok.reduce((a, r) => a + r[k], 0), sec = sum('sec'), v = ok.map((r) => r.kmh);
  console.log(`| ${[place, q || '標準', same === 'all' ? '**すべて**' : same || '（今の設定）', ok.length + (ok.length < R.length ? `（失敗${R.length - ok.length}）` : ''), ok.length ? f1(v.reduce((a, b) => a + b, 0) / v.length) + (v.length > 1 ? `（${f1(Math.min(...v))}〜${f1(Math.max(...v))}）` : '') : '', f1(100 * sum('stand') / sec), Math.max(0, ...ok.map((r) => r.longest)), f1(60 * sum('hard') / sec), sum('hits'), sum('red'), sum('again')].join(' | ')} |`); }

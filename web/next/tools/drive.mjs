// What a drive of KeiPilot is worth, for gaps.mjs and training.mjs: how fast, how long it stood without a reason, hard braking, contacts,
// red lights passed, drives begun anew. spots: where it stood for more than 4 s, [road, metres to its end, seconds, by what
// its own light showed; + where something was close ahead].

/** The script to run in the page. sec: of the simulation; limit: s of the clock after which it ends; start: what is done first;
 *  until: an expression with c (the car) that ends the drive as soon as it is not 0; its value comes back as `done`. */
export const script = ({ sec, limit, start = '', until = '0' }) => DRIVE.replace('START', start).replace('SEC', sec).replace('UNTIL', until).replace('LIMIT', limit * 1000);

// Runs in the page. Standing counts only where no red or amber light holds the car and nothing on wheels or feet is close ahead.
const DRIVE = `KS.fade = 1; const S = KS.forest.signals, LAMP = 'RYG', PL = KS.nav.planner, C = () => KS.V.car, t0 = performance.now(); let n = 0, m = 0, p = [C().x, C().y], stand = 0, run = 0, green = 0, longest = 0, hard = 0, was = -9, red = 0, off = 0, last = null;
START const T0 = KS.time; let done = 0, was0 = null; const spots = [], spot = (c, t) => { if (c.v < 0.3) { was0 ||= { t, l: lane(c), what: {} }; const q = lane(c), k = light(q) + (blocked(c) ? '+' : ''); was0.what[k] = (was0.what[k] || 0) + 1 / 30; } else if (was0) { const d = Object.values(was0.what).reduce((a, b) => a + b, 0); if (d > 4) spots.push({ road: was0.l ? was0.l.L.road : null, left: was0.l ? Math.round(was0.l.left) : null, sec: Math.round(d), light: Object.fromEntries(Object.entries(was0.what).map(([k, v]) => [k, Math.round(v)])) }); was0 = null; } };
const lane = (c) => { for (const q of PL.snap([c.x, c.y], 2.6, 2.6)) { const L = q.lane, i = Math.max(1, L.cum.findIndex((v) => v >= q.s)), a = L.pts[i - 1], b = L.pts[i]; if (Math.cos(Math.atan2(b[1] - a[1], b[0] - a[0]) - c.yaw) > 0.7) return { L, left: L.len - q.s }; } return null; };
const light = (q) => { if (!S || !q || q.L.signal === null || q.L.signal === undefined) return '-'; const h = S.heads.find((o) => o.s.junction === q.L.to && o.s.phase === q.L.signal); return h ? LAMP[h.state] : '-'; };
const blocked = (c) => { const f = Math.cos(c.yaw), s = Math.sin(c.yaw), near = (x, y) => { const a = (x - c.x) * f + (y - c.y) * s, b = -(x - c.x) * s + (y - c.y) * f; return a > 0 && a < 14 && Math.abs(b) < 2.6; }; return (KS.traffic ? KS.traffic.drawList(c.x, c.y, 30) : []).some((r) => near(r[1], r[2])) || (KS.forest.folk ? KS.forest.folk.people : []).some((q) => near(q.x, q.y)); };
await KS.run(SEC, { pictures: false, each: (t) => { const c = C(), d = Math.hypot(c.x - p[0], c.y - p[1]); n++; if (d < 3) m += d; p = [c.x, c.y]; off = Math.max(off, d < 3 ? Math.abs(KS.dev) : 0);
  if (c.v < 0.3 && t > 4 + T0) { const l = light(lane(c)), idle = l !== 'R' && l !== 'Y' && !blocked(c); if (idle) { run += 1 / 30; stand += 1 / 30; if (l === 'G') green += 1 / 30; longest = Math.max(longest, run); } } else run = 0; spot(c, t);
  if (KS.V.accF[0] < -5.5) { if (t - was > 3) hard++; was = t; }
  if (S && n % 2 === 0) { const q = lane(c), l = light(q); if (last && last.left < 2.5 && last.l === 'R' && c.v > 0.5 && (!q || q.L !== last.L)) red++; last = q && l !== '-' ? { L: q.L, left: q.left, l } : null; }
  done = UNTIL; return done || performance.now() - t0 > LIMIT; } }); spot({ v: 9 }, 0);
return { sec: Math.round(n / 30), km: +(m / 1000).toFixed(2), kmh: +(m / n * 30 * 3.6).toFixed(1), stand: Math.round(stand), green: Math.round(green), longest: Math.round(longest), hard, hits: KS.touch.log.length, red, again: KS.restarts, off: +off.toFixed(1), done, spots };`;

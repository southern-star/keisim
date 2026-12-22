// What stands where, before any geometry (plain numbers, plan coordinates): the buildings of the map with the side that
// faces their street, houses on the lots the map leaves empty (this is Tokyo: nothing stays a field), utility poles
// along one side of every street and the spans between them, and the frontage of every lot.
import { rng } from '../../physics/noise.js';

export const BACK = 0.8;      // m: how far the walls and the added houses stand back from the edge of the street. Right at
// the edge (as in many real lanes) KeiPilot, which knows KeiSim's wider verges, plans up to 3 m wide in tight corners.
export const frontRot = (dx, dy) => Math.atan2(dx, -dy);      // three.js yaw of something whose front looks along (dx, dy)
const corners = (b, m = 0) => { const c = Math.cos(b.yaw), s = Math.sin(b.yaw), u = b.l / 2 + m, v = b.t / 2 + m; return [[-u, -v], [u, -v], [u, v], [-u, v]].map(([p, q]) => [b.x + c * p - s * q, b.y + s * p + c * q]); };
const apart = (A, B) => { for (const [P, Q] of [[A, B], [B, A]]) for (let i = 0; i < 2; i++) { const nx = P[i + 1][1] - P[i][1], ny = P[i][0] - P[i + 1][0], pr = (r) => r.map((p) => p[0] * nx + p[1] * ny), a = pr(P), b = pr(Q); if (Math.max(...a) <= Math.min(...b) || Math.max(...b) <= Math.min(...a)) return true; } return false; };

/** The whole town. Everything has its number: what a house looks like is drawn from it, not from the order of building. */
export function layout(data, streets, seed = 5) {
  const r = rng(seed), S = streets;
  const pubGap = (x, y, dx, dy, max = 16) => { let t = 0; for (; t < max; t += 0.25) if (S.pubSd(x + dx * t, y + dy * t) > -0.1) break; return t; };
  // a whole footprint, not only its corners: a house can stand astride a narrow lane with all four corners off it
  const fits = (B, pad) => { const e = (a, b) => Math.hypot(B[a][0] - B[b][0], B[a][1] - B[b][1]), n = Math.ceil(e(0, 1) / 0.8), m = Math.ceil(e(1, 2) / 0.8); for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++) { const u = i / n, v = j / m; if (S.pubSd(B[0][0] + (B[1][0] - B[0][0]) * u + (B[3][0] - B[0][0]) * v, B[0][1] + (B[1][1] - B[0][1]) * u + (B[3][1] - B[0][1]) * v) >= pad) return false; } return true; };
  const houses = [], cell = new Map(), key = (x, y) => `${Math.floor(x / 30)},${Math.floor(y / 30)}`, near = (x, y) => { const o = [], i = Math.floor(x / 30), j = Math.floor(y / 30); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) o.push(...(cell.get(`${i + a},${j + b}`) || [])); return o; };
  const put = (h) => { h.id = houses.length; h.box = corners(h); houses.push(h); const k = key(h.x, h.y); if (!cell.has(k)) cell.set(k, []); cell.get(k).push(h); return h; };
  // yaw: along l; t: the other extent
  for (const b of data.buildings) { const h = put({ x: b.x, y: b.y, yaw: b.yaw, l: b.l, t: b.w, h: b.h, real: true }); face(h); }
  function face(h) {
    const c = Math.cos(h.yaw), s = Math.sin(h.yaw), F = [[s, -c, h.t / 2, h.l, h.t], [-s, c, h.t / 2, h.l, h.t], [c, s, h.l / 2, h.t, h.l], [-c, -s, h.l / 2, h.t, h.l]]; let best = null; for (const f of F) { const g = pubGap(h.x + f[0] * f[2], h.y + f[1] * f[2], f[0], f[1]); if (!best || g < best.g - 0.4) best = { g, f }; }
    const f = best.f; h.fx = f[0]; h.fy = f[1]; h.w = f[3]; h.d = f[4]; h.gap = best.g; h.rot = frontRot(f[0], f[1]); }
  // the lots that are empty on the map
  const lots = [], lotCell = new Map(), lotsNear = (x, y) => { const o = [], i = Math.floor(x / 30), j = Math.floor(y / 30); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) o.push(...(lotCell.get(`${i + a},${j + b}`) || [])); return o; };
  const addLot = (q) => { q.id = lots.length; q.box = corners({ x: q.x, y: q.y, yaw: Math.atan2(q.dx, -q.dy), l: q.w, t: q.d }); lots.push(q); const k = key(q.x, q.y); if (!lotCell.has(k)) lotCell.set(k, []); lotCell.get(k).push(q); };
  for (const p of data.parcels) {
    const dx = Math.cos(p.face), dy = Math.sin(p.face), cx = p.fx - dx * p.d / 2, cy = p.fy - dy * p.d / 2; if (!S.inside(cx, cy, 8)) continue; const open = p.kind === 'parking' || p.kind === 'park' || (p.kind === 'vacant' && p.row === 1 && r() < 0.5);
    if (open) { addLot({ ...p, x: cx, y: cy, dx, dy }); continue; }
    // two narrow houses where the lot is wide, as the old plots have been cut up
    const n = p.w > 11.5 && r() < 0.75 ? 2 : 1, wl = p.w / n; for (let k = 0; k < n; k++) { const o = (k - (n - 1) / 2) * wl, px = -dy, py = dx, set = p.row === 1 ? 0.7 + BACK + 2.6 * r() * r() : 0.6 + r(); let w = wl - 0.9 - 0.5 * r(), d = Math.min(p.d - set - 0.6, 8.2 + 3.5 * r()), ok = null;
      for (let q = 0; q < 5 && !ok; q++) { const h = { yaw: Math.atan2(py, px), l: w, t: d, x: p.fx - dx * (set + d / 2) + px * o, y: p.fy - dy * (set + d / 2) + py * o, h: 7 }, B = corners(h, 0.35); if (w < 3.6 || d < 4.5) break; if (fits(B, -0.55) && near(h.x, h.y).every((o2) => apart(B, o2.box))) ok = h; else { w *= 0.86; d *= 0.88; } }
      if (ok) { put(ok); face(ok); } } }
  // and along the streets themselves: walk the lot line and build wherever a house fits, now and then a car park
  const free = (B, pad = -0.55) => fits(B, pad), lotBox = (q) => corners({ x: q.x, y: q.y, yaw: Math.atan2(q.dx, -q.dy), l: q.w, t: q.d });
  const clear = (h, m) => { const B = corners(h, m); return near(h.x, h.y).every((o) => apart(B, o.box)) && lotsNear(h.x, h.y).every((q) => apart(B, q.box)); };
  const lines = S.contours(S.pub, -0.15, 0.5); for (const c of lines) { if (c.len < 20) continue; const n = c.pts.length; for (let i = 2; i < n - 2; i++) { const p = c.pts[i], a = c.pts[i - 2], b = c.pts[i + 2], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, dx = -(b[1] - a[1]) / l, dy = (b[0] - a[0]) / l, tx = (b[0] - a[0]) / l, ty = (b[1] - a[1]) / l;
    if (r() < 0.012) { const w = 9 + 5 * r(), d = 11, q = { kind: 'parking', row: 1, fx: p[0] + tx * w / 2, fy: p[1] + ty * w / 2, dx, dy, w, d, face: Math.atan2(dy, dx) }; q.x = q.fx - dx * d / 2; q.y = q.fy - dy * d / 2; if (free(lotBox(q), 0.4) && clear({ x: q.x, y: q.y, yaw: Math.atan2(ty, tx), l: w, t: d }, 0.2)) { addLot(q); i += Math.ceil(w * 2); continue; } }
    let got = null; for (const [w, d] of [[7.4 + 2.2 * r(), 8 + 1.8 * r()], [5.6 + 1.2 * r(), 8.5 + 2 * r()], [4.4 + 0.7 * r(), 8], [5.2, 5.6]]) { const set = 0.6 + BACK + (r() < 0.35 ? 2.4 * r() + 1.6 : 1.3 * r()), h = { yaw: Math.atan2(ty, tx), l: w, t: d, h: 7, x: p[0] + tx * w / 2 - dx * (set + d / 2), y: p[1] + ty * w / 2 - dy * (set + d / 2) }; if (free(corners(h, 0.05)) && clear(h, 0.42)) { got = h; break; } }
    if (got) { put(got); face(got); i += Math.ceil(got.l * 2) - 1; } } }
  for (const h of houses) { const B = corners(h, 0.55); h.tight = near(h.x, h.y).some((o) => o !== h && !apart(B, o.box)); }

  // ------------------------------------------------------------------ poles: one side of each street, about every 28 m
  const poles = [], spans = []; for (const R of data.roads) {
    const P = R.center; let L = 0; for (let i = 1; i < P.length; i++) L += Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]); if (L < 16) continue; const side = (R.id * 7) % 3 ? 1 : -1, n = Math.max(1, Math.round((L - 14) / 29)), list = [];
    const at = (s) => { for (let i = 1; i < P.length; i++) { const l = Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]); if (s <= l || i === P.length - 1) { const t = Math.min(1, s / l); return [P[i - 1][0] + (P[i][0] - P[i - 1][0]) * t, P[i - 1][1] + (P[i][1] - P[i - 1][1]) * t, Math.atan2(P[i][1] - P[i - 1][1], P[i][0] - P[i - 1][0])]; } s -= l; } return null; };
    for (let k = 0; k <= n; k++) { const [x, y, a] = at(7 + (L - 14) * k / n), nx = -Math.sin(a) * side, ny = Math.cos(a) * side; if (!S.inside(x, y, 3)) continue; let t = R.half_width - 0.6, hit = 0; for (; t < R.half_width + 2.5; t += 0.05) { const X = x + nx * t, Y = y + ny * t; if (R.sidewalk ? S.roadSd(X, Y) < -0.42 : S.pubSd(X, Y) < -0.24) { hit = 1; break; } } if (!hit) continue; const p = { x: x + nx * t, y: y + ny * t, a, nx: -nx, ny: -ny, road: R.id, k: poles.length, h: 11.2 + 0.8 * r(), tr: r() < 0.32, lamp: r() < 0.6 }; if (poles.some((q) => Math.hypot(q.x - p.x, q.y - p.y) < 9)) continue; poles.push(p); list.push(p); }
    for (let i = 1; i < list.length; i++) if (Math.hypot(list[i].x - list[i - 1].x, list[i].y - list[i - 1].y) < 48) spans.push([list[i - 1], list[i], 1]); }
  // the lines go on across the junctions
  const link = new Set(spans.map(([a, b]) => `${a.k},${b.k}`)); for (const p of poles) { const q = poles.filter((o) => o.road !== p.road && Math.hypot(o.x - p.x, o.y - p.y) < 27).sort((a, b) => Math.hypot(a.x - p.x, a.y - p.y) - Math.hypot(b.x - p.x, b.y - p.y))[0]; if (!q) continue; const k = `${Math.min(p.k, q.k)},${Math.max(p.k, q.k)}`; if (link.has(k)) continue; link.add(k); spans.push([p, q, 0]); }
  // service drops: every house near a pole gets its line
  const drops = []; for (const h of houses) if (h.h < 9) { const p = poles.filter((o) => Math.hypot(o.x - h.x, o.y - h.y) < 32).sort((a, b) => Math.hypot(a.x - h.x, a.y - h.y) - Math.hypot(b.x - h.x, b.y - h.y))[0]; if (p) drops.push([p, h]); }

  // ------------------------------------------------------------------ frontages: runs of the lot line in front of one building
  const fronts = []; for (const c of lines) { if (c.len < 12) continue; const n = c.pts.length; let run = null; const end = () => { if (run && run.pts.length > 3) fronts.push(run); run = null; };
    for (let i = 0; i < n; i++) { const p = c.pts[i], a = c.pts[Math.max(0, i - 1)], b = c.pts[Math.min(n - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, ix = (b[1] - a[1]) / l, iy = -(b[0] - a[0]) / l; 
      let own = null, set = 14; const cand = near(p[0] + ix * 6, p[1] + iy * 6); for (let t = 0.2; t < 14 && !own; t += 0.4) { const X = p[0] + ix * t, Y = p[1] + iy * t; for (const h of cand) { const co = Math.cos(h.yaw), si = Math.sin(h.yaw), u = (X - h.x) * co + (Y - h.y) * si, v = -(X - h.x) * si + (Y - h.y) * co; if (Math.abs(u) < h.l / 2 + 0.6 && Math.abs(v) < h.t / 2) { own = h; set = t; break; } } } let lot = null; if (!own) for (const q of lotsNear(p[0] + ix * 6, p[1] + iy * 6)) { const u = (p[0] - q.fx) * -q.dy + (p[1] - q.fy) * q.dx, v = (p[0] - q.fx) * q.dx + (p[1] - q.fy) * q.dy; if (Math.abs(u) < q.w / 2 + 0.3 && Math.abs(v) < 2) { lot = q; break; } }
      const id = own ? own.id : lot ? `l${lot.id}` : -1, d0 = run ? run.ix * ix + run.iy * iy : 1; if (run && (run.id !== id || d0 < 0.9 || (id === -1 && run.pts.length > 80))) end(); if (!run) run = { id, h: own, lot, ix, iy, pts: [], set: 1e9, contour: c }; run.pts.push([p[0], p[1], ix, iy]); run.set = Math.min(run.set, set); }
    end(); }
  // the lot line of a house: moved in by BACK, as far as its yard allows
  for (const f of fronts) if (!f.lot) { const b = Math.min(BACK, f.set - 0.45); if (b < 0.05) continue; f.back = b; f.set -= b; f.pts = f.pts.map((p) => [p[0] + p[2] * b, p[1] + p[3] * b, p[2], p[3]]); }
  // on the outside of a bend the walls of two neighbours have moved apart: the corner is closed (an opening there reads as a street that goes on)
  for (let i = fronts.length - 1; i > 0; i--) { const f = fronts[i - 1], g = fronts[i]; if (f.contour !== g.contour || !f.back || !g.back) continue; const a = f.pts.at(-1), b = g.pts[0], d = Math.hypot(b[0] - a[0], b[1] - a[1]); if (d < 0.8 || d > 4 || a[2] * b[2] + a[3] * b[3] < 0.2) continue;
    const n = Math.max(3, Math.round(d / 0.5)), pts = []; for (let k = 0; k <= n; k++) { const t = k / n, x = a[2] + (b[2] - a[2]) * t, y = a[3] + (b[3] - a[3]) * t, l = Math.hypot(x, y); pts.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, x / l, y / l]); } fronts.splice(i, 0, { id: -1, h: null, lot: null, join: true, ix: pts[1][2], iy: pts[1][3], pts, set: Math.min(f.set, g.set), back: Math.min(f.back, g.back), contour: f.contour }); }
  // what encloses it. Where the yard is too narrow to move the wall in there is none: the house itself stands at the street
  for (const f of fronts) if (!f.lot) { const h = f.h, r = rng((h ? h.id : 7777) * 37 + Math.floor(Math.abs(f.pts[0][0] * 7)) + 5), main = !!h && -(f.ix * h.fx + f.iy * h.fy) > 0.7, kinds = !(f.back >= 0.6) ? ['none'] : f.join ? ['block'] : !h ? ['block', 'net'] : main ? (f.set < 0.95 ? ['none'] : ['block', 'mortar', 'fence', 'fence', 'hedge', 'brick', 'none', 'block']) : f.set < 0.7 ? ['none', 'low'] : ['block', 'block', 'mortar', 'fence', 'hedge', 'net']; r(); f.kind = kinds[Math.floor(r() * kinds.length) % kinds.length]; }
  const seen = new Set(); for (const f of fronts) if (f.lot) { if (seen.has(f.lot)) f.skip = true; seen.add(f.lot); }      // a lot is furnished once, whatever its frontages
  return { houses, lots, poles, spans, drops, fronts };
}

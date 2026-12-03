// 路面の種類 — the kind of pavement of each road, on top of roads.js: new dense, porous, old worn and concrete
// pavement by road type, repaved stretches, wheel paths and oil drips before signals. Flat, inside the gutters;
// junctions keep roads.js's surface. Loaded with roaddeco.js (?roads=detail) and alone (?roads=pave: the pavement
// without the signs, guard pipes and markings, e.g. as a road variation in the pilot). Own random stream: what
// roaddeco.js places does not move. ?roads=plain (what the KeiView-trained driving models know) does not load it.
import * as THREE from 'three';
import { SEM } from '../ego.js';

const TAU = Math.PI * 2;

function seeded(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** Strips along a road's centre line with UVs in metres (u across, v along), merged per material. */
class Strips {
  constructor() { this.P = []; this.U = []; this.I = []; }
  /** road r from arc length s0 to s1, lateral a..b (m, + = r.at's normal side), at height y.
   *  uScale / vScale: UV units per metre across / along; u0: u at lateral a. */
  add(r, s0, s1, a, b, y, { uScale = 1, vScale = 1, u0 = 0, step = 2 } = {}) {
    const n = Math.max(1, Math.ceil((s1 - s0) / step));
    const base = this.P.length / 3;
    for (let i = 0; i <= n; i++) {
      const s = s0 + (s1 - s0) * i / n, f = r.at(s);
      for (const [lat, u] of [[a, u0], [b, u0 + (b - a) * uScale]]) {
        this.P.push(f.x + f.nx * lat, y, f.z + f.nz * lat); this.U.push(u, s * vScale);
      }
      if (i) {
        const k = base + (i - 1) * 2;
        // both windings: which one faces up depends on the side of the normal; keep the one that does
        const [x0, , z0] = this.P.slice((k) * 3, k * 3 + 3), [x1, , z1] = this.P.slice((k + 1) * 3, k * 3 + 6);
        const [x2, , z2] = this.P.slice((k + 2) * 3, k * 3 + 9);
        const up = (x1 - x0) * (z2 - z0) - (z1 - z0) * (x2 - x0) < 0;
        if (up) this.I.push(k, k + 1, k + 3, k, k + 3, k + 2); else this.I.push(k, k + 3, k + 1, k, k + 2, k + 3);
      }
    }
  }
  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.P, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.P.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.U, 2));
    g.setIndex(this.I);
    return g;
  }
}

/** Repeating textures of the pavement kinds (white-based: the material colour sets the tone) and the alpha
 *  masks of the wheel paths and oil drips (opaque canvases, white = opaque, so mipmaps stay clean). */
function paveTextures(ctx) {
  const R = seeded(4711);
  const speck = (g, w, h, n, lo, hi, a0, a1, s0, s1) => {
    for (let i = 0; i < n; i++) {
      const v = lo + R() * (hi - lo);
      g.fillStyle = `rgba(${v | 0},${v | 0},${(v + 3) | 0},${a0 + R() * (a1 - a0)})`;
      const s = s0 + R() * (s1 - s0); g.fillRect(R() * w, R() * h, s, s);
    }
  };
  const wash = (g, w, h, n, dark, light, a) => {
    for (let i = 0; i < n; i++) {
      g.fillStyle = `rgba(${R() < 0.5 ? dark : light},${a * (0.5 + R())})`;
      g.beginPath(); g.ellipse(R() * w, R() * h, 20 + R() * 70, 15 + R() * 45, R() * 3, 0, TAU); g.fill();
    }
  };
  const T = ctx.tex;
  return {
    // 新しい密粒アスファルト: even, fine-grained, a few roller marks (4 m tile)
    fresh: T.draw(512, 512, (g, w, h) => {
      g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h);
      wash(g, w, h, 18, '120,120,128', '255,255,255', 0.04);
      speck(g, w, h, 9000, 60, 120, 0.12, 0.3, 1, 1.8);
      speck(g, w, h, 1500, 230, 255, 0.15, 0.3, 1, 1.5);
      g.fillStyle = 'rgba(255,255,255,0.05)';
      for (let x = 0; x < w; x += 64) g.fillRect(x, 0, 20, h);        // roller passes along the road
    }, { key: 'kv_pave_fresh', repeat: [1, 1] }),
    // 排水性舗装: open-graded, dark voids between the stones (3 m tile)
    porous: T.draw(512, 512, (g, w, h) => {
      g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h);
      speck(g, w, h, 5200, 205, 255, 0.25, 0.5, 2, 4.5);              // stones
      speck(g, w, h, 7000, 20, 60, 0.35, 0.6, 1.2, 2.6);               // voids
      wash(g, w, h, 12, '90,90,96', '255,255,255', 0.04);
    }, { key: 'kv_pave_porous', repeat: [1, 1] }),
    // 古いアスファルト: worn pale, aggregate showing, 亀甲 crack network and sealed cracks (6 m tile)
    old: T.draw(512, 512, (g, w, h) => {
      g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h);
      wash(g, w, h, 40, '110,108,104', '255,255,250', 0.06);
      speck(g, w, h, 6000, 150, 210, 0.2, 0.4, 1.5, 3);
      speck(g, w, h, 2500, 70, 110, 0.15, 0.35, 1, 2);
      for (let c = 0; c < 3; c++) {                                    // alligator cracking in patches
        const cx = R() * w, cy = R() * h, rad = 30 + R() * 40;
        g.strokeStyle = 'rgba(70,70,76,0.35)'; g.lineWidth = 1;
        for (let k = 0; k < 26; k++) {
          let x = cx + (R() - 0.5) * rad * 2, y = cy + (R() - 0.5) * rad * 2;
          g.beginPath(); g.moveTo(x, y);
          for (let q = 0; q < 3; q++) { x += (R() - 0.5) * 18; y += (R() - 0.5) * 18; g.lineTo(x, y); }
          g.stroke();
        }
      }
      g.strokeStyle = 'rgba(40,40,46,0.45)'; g.lineWidth = 2.2;        // sealed long cracks
      for (let i = 0; i < 3; i++) {
        let x = R() * w, y = 0; g.beginPath(); g.moveTo(x, y);
        while (y < h) { x += (R() - 0.5) * 14; y += 10 + R() * 14; g.lineTo(x, y); }
        g.stroke();
      }
    }, { key: 'kv_pave_old', repeat: [1, 1] }),
    // コンクリート舗装: u 0..1 across the whole road (centre joint at 0.5), v 0..1 = one 5 m slab
    concrete: T.draw(256, 512, (g, w, h) => {
      g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h);
      g.strokeStyle = 'rgba(150,148,140,0.18)'; g.lineWidth = 1;     // broom finish across the road
      for (let y = 0; y < h; y += 3) { g.beginPath(); g.moveTo(0, y + R()); g.lineTo(w, y + R() * 2); g.stroke(); }
      wash(g, w, h, 16, '120,118,110', '255,255,250', 0.06);
      speck(g, w, h, 2500, 120, 170, 0.15, 0.3, 1, 2);
      g.fillStyle = 'rgba(60,60,62,0.75)';
      g.fillRect(0, 0, w, 3); g.fillRect(0, h - 2, w, 2);              // transverse joints (at v = 0)
      g.fillRect(w / 2 - 1.5, 0, 3, h);                                // longitudinal centre joint
      g.strokeStyle = 'rgba(60,60,62,0.4)'; g.lineWidth = 1.5;        // a corner crack
      g.beginPath(); g.moveTo(w * 0.7, h); g.lineTo(w * 0.82, h * 0.86); g.lineTo(w, h * 0.8); g.stroke();
    }, { key: 'kv_pave_concrete', repeat: [1, 1] }),
    // わだち: two soft bands per lane (u 0..1 across the lane), streaky along it (v: 8 m)
    wheel: T.draw(128, 256, (g, w, h) => {
      g.fillStyle = '#000000'; g.fillRect(0, 0, w, h);
      for (const c of [0.27, 0.73]) {
        const gr = g.createLinearGradient((c - 0.12) * w, 0, (c + 0.12) * w, 0);
        gr.addColorStop(0, 'rgba(255,255,255,0)'); gr.addColorStop(0.5, 'rgba(255,255,255,0.55)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = gr; g.fillRect((c - 0.12) * w, 0, 0.24 * w, h);
      }
      for (let i = 0; i < 260; i++) { g.fillStyle = `rgba(0,0,0,${0.08 + R() * 0.15})`; g.fillRect(R() * w, R() * h, 2 + R() * 6, 6 + R() * 30); }
    }, { key: 'kv_pave_wheel', repeat: [1, 1], srgb: false }),
    // 油じみ: drips down the middle of the lane where cars stand (u 0..1 across the lane, v: 6 m)
    drips: T.draw(128, 256, (g, w, h) => {
      g.fillStyle = '#000000'; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 70; i++) {
        const x = w * (0.5 + (R() - 0.5) * 0.32), y = R() * h, r = 2 + R() * 9;
        const gr = g.createRadialGradient(x, y, 0, x, y, r);
        gr.addColorStop(0, `rgba(255,255,255,${0.35 + R() * 0.4})`); gr.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = gr; g.beginPath(); g.ellipse(x, y, r * 0.8, r * 1.3, 0, 0, TAU); g.fill();
      }
      const gr = g.createLinearGradient(0.3 * w, 0, 0.7 * w, 0);       // the shared dark band
      gr.addColorStop(0, 'rgba(255,255,255,0)'); gr.addColorStop(0.5, 'rgba(255,255,255,0.22)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = gr; g.fillRect(0, 0, w, h);
    }, { key: 'kv_pave_drips', repeat: [1, 1], srgb: false }),
  };
}

export function build(ctx) {
  const T = ctx.town;
  const LH = T.cfg.left_hand_traffic === false ? -1 : 1;       // lanes keep left (KeiSim default)
  const J = new Map(T.junctions.map((j) => [j.id, j]));
  const sigEnd = (r, dir) => !!(J.get(dir > 0 ? r.b : r.a) || {}).signalized;   // junction ahead (travel dir)
  const stats = {};
  const count = (k, n = 1) => { stats[k] = (stats[k] || 0) + n; };

  const PR = ctx.rng('kv-pavement:' + T.data.seed + ':' + (T.data.style || ''));
  const pick = (table) => { let u = PR(); for (const [k, p] of table) { if ((u -= p) < 0) return k; } return table[table.length - 1][0]; };
  const KINDS = {
    main: [['porous', 0.55], ['fresh', 0.3], ['base', 0.15]],
    street: [['base', 0.45], ['old', 0.3], ['fresh', 0.15], ['porous', 0.1]],
    residential: [['old', 0.45], ['base', 0.35], ['fresh', 0.1], ['concrete', 0.1]],
    alley: [['concrete', 0.45], ['old', 0.4], ['base', 0.15]],
  };
  const pave = { fresh: new Strips(), porous: new Strips(), old: new Strips(), concrete: new Strips() };
  const wheel = new Strips(), drips = new Strips();
  const TILE = { fresh: 4, porous: 3, old: 6 };            // metres per texture repeat
  const surf = (kind, r, s0, s1, a, b, y) => {
    if (kind === 'base') return;
    if (kind === 'concrete') pave.concrete.add(r, s0, s1, a, b, y, { uScale: 1 / (b - a), vScale: 1 / 5 });
    else pave[kind].add(r, s0, s1, a, b, y, { uScale: 1 / TILE[kind], vScale: 1 / TILE[kind], u0: a / TILE[kind] });
  };
  for (const r of T.roads) {
    if (r.len < 4) continue;
    const kind = pick(KINDS[r.kind] || KINDS.street), w = r.hw - 0.42;
    surf(kind, r, 0, r.len, -w, w, 0.0025); count('pavement ' + kind);
    const laneOut = r.oneway ? r.laneW / 2 : r.laneW;
    // 打ち換え: a stretch of new asphalt over an old or plain road, the whole width or the lanes of one side
    if ((kind === 'old' || kind === 'base') && r.len > 30 && PR() < 0.4) {
      const L = Math.min(r.len - 4, 12 + PR() * 40), s0 = 2 + PR() * (r.len - 4 - L);
      const half = !r.oneway && PR() < 0.45, sg = PR() < 0.5 ? 1 : -1;
      surf('fresh', r, s0, s0 + L, half ? (sg > 0 ? 0 : -w) : -w, half ? (sg > 0 ? w : 0) : w, 0.0035);
      count('repaved stretches');
    }
    // わだち: on worn and plain asphalt of the busier roads
    if ((kind === 'old' || kind === 'base') && r.kind !== 'alley' && PR() < 0.7) {
      for (const sg of (r.oneway ? [0] : [1, -1])) {
        const a = r.oneway ? -laneOut : (sg > 0 ? 0 : -laneOut), b = a + laneOut;
        wheel.add(r, 1, r.len - 1, a, b, 0.004, { uScale: 1 / laneOut, vScale: 1 / 8 });
      }
      count('wheel paths');
    }
    // 油じみ: the last 18 m before a signalised junction, in each lane that ends there
    if (r.kind !== 'alley') {
      for (const dir of (r.oneway ? [1] : [1, -1])) {
        if (!sigEnd(r, dir) || r.len < 25) continue;
        const L = 18, s0 = dir > 0 ? r.len - 4 - L : 4, s1 = s0 + L;
        // the lane on the traffic side of travel: lateral sign of r.at's normal is dir * LH
        const c = r.oneway ? 0 : dir * LH * laneOut / 2, hw = Math.min(laneOut, 3) / 2;
        drips.add(r, s0, s1, c - hw, c + hw, 0.0042, { uScale: 1 / (2 * hw), vScale: 1 / 6, step: 1.5 });
        count('oil drips');
      }
    }
  }


  // ---------------------------------------------------------------- meshes
  const PT = paveTextures(ctx);
  const strip = (st, mat, name, order) => {
    if (!st.I.length) return;
    const m = new THREE.Mesh(st.geometry(), mat);
    m.name = name; m.receiveShadow = true; m.castShadow = false; m.renderOrder = order; m.userData.semClass = SEM.road;
    ctx.noOutline(m); ctx.noBatch(m); ctx.addStatic(m);
  };
  strip(pave.fresh, ctx.mat.toon('#5a5c62', { map: PT.fresh, polygonOffset: -0.5, paint: 0.05 }), 'pavement-fresh', 0);
  strip(pave.porous, ctx.mat.toon('#515257', { map: PT.porous, polygonOffset: -0.5, paint: 0.05 }), 'pavement-porous', 0);
  strip(pave.old, ctx.mat.toon('#8c8c8a', { map: PT.old, polygonOffset: -0.5, paint: 0.06 }), 'pavement-old', 0);
  strip(pave.concrete, ctx.mat.toon('#bcb9b1', { map: PT.concrete, polygonOffset: -0.5, paint: 0.05 }), 'pavement-concrete', 0);
  strip(wheel, ctx.mat.decal('#34353a', { alphaMap: PT.wheel, opacity: 0.85, paint: 0.02 }), 'wheel-paths', -2);
  strip(drips, ctx.mat.decal('#2c2b2a', { alphaMap: PT.drips, opacity: 0.8, paint: 0.02 }), 'oil-drips', -2);
  ctx.services.pavement = stats;
}

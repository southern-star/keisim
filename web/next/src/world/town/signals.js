// The traffic lights of the town's one signalled junction: Japanese heads (green, yellow, red from the left) on arms
// over the far side, lit by KeiSim's timing. KeiPilot learnt its lights in pictures of 320 x 160 with heads drawn 2.2
// times as large, so its cameras see such heads in place of the real ones (`eyes`), and nobody else does.
import * as THREE from 'three';
import { gap } from '../../gaps.js';
import { Kit, M } from './bricks.js';
import { mesh } from './kit.js';
import { frontRot } from './layout.js';

const LAMPS = [[2, [0.10, 0.95, 0.62]], [1, [1.0, 0.62, 0.06]], [0, [1.0, 0.085, 0.05]]];      // state it stands for, colour

/** As web/src/world/signals.js: 0 red, 1 yellow, 2 green. */
export function signalState(J, phase, t) {
  const per = J.green + J.yellow + (J.arrow || 0) + J.allred, T = per * J.phases, tau = (((t + J.offset) % T) + T) % T, k = Math.floor(tau / per); if (k !== phase) return 0; const r = tau - k * per; return r < J.green ? 2 : r < J.green + J.yellow ? 1 : 0;
}

/** As web/src/world/signals.js: the right arrow of the phase is lit (after yellow, with red). */
export function arrowOn(J, phase, t) {
  if (!J.arrow) return false; const per = J.green + J.yellow + J.arrow + J.allred, T = per * J.phases, tau = (((t + J.offset) % T) + T) % T, k = Math.floor(tau / per), r = tau - k * per; return k === phase && r >= J.green + J.yellow && r < J.green + J.yellow + J.arrow;
}

export class Signals {
  /** reach: m from a car at the stop line to the light it looks at, over the junction. green: how bright the green lamp is for KeiPilot. lit(colour): a material of its own
   *  for a lamp of the real heads, for a town that turns them down with the daylight. */
  constructor(world, data, material, org, ground, reach = 35, green = 0.30, lit = null) { this.reach = reach;
    const box = (g) => { const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; for (let i = 0; i < g.p.length; i++) { b[i % 3] = Math.min(b[i % 3], g.p[i]); b[3 + i % 3] = Math.max(b[3 + i % 3], g.p[i]); } g.box = b; return g; }, add = (K, o, label = 7, stuff = material) => { const m = mesh(world, box(K.take()), stuff, o); m.userData.label = label; return m; } /* label: a pole, or a lamp of this colour (KeiSim's classes, for the label pictures of teach.js) */, J = new Map(data.junctions.map((j) => [j.id, j]));
    this.heads = []; const K = new Kit();
    for (const s of data.signals) {
      const at = ([x, y]) => [x - org[0], org[1] - y], [px, pz] = at(s.pole), [hx, hz] = at(s.head), rot = frontRot(Math.cos(s.yaw), Math.sin(s.yaw)), g = ground(...s.pole), arm = s.z + 0.5;
      K.at(px, 0, pz, 0).mat(M.metal, [0.50, 0.50, 0.49], 0.3, 0, 0.7, 0); K.rod([0, g, 0], [0, arm + 0.3, 0], 0.11, 0.08, 12, true); K.rod([0, arm, 0], [hx - px, arm + 0.12, hz - pz], 0.055, 0.045, 8, true); K.rod([0, arm - 0.7, 0], [(hx - px) * 0.45, arm + 0.04, (hz - pz) * 0.45], 0.03, undefined, 6);
      const head = (Q, k) => { const q = (x) => x * k; Q.at(hx, s.z, hz, rot).mat(M.metal, [0.56, 0.56, 0.54], 0.6, 0, 0.7, 0); Q.box(q(-0.62), q(0.62), q(-0.21), q(0.21), q(-0.10), q(0.06), 'fblrtd'); Q.box(q(-0.03), q(0.03), q(0.21), 0.55, q(-0.05), q(0.01), 'fblr'); Q.mat(M.plastic, [0.03, 0.03, 0.032], 0.4); Q.box(q(-0.60), q(0.60), q(-0.19), q(0.19), q(0.06), q(0.065), 'f');
        for (let i = 0; i < 3; i++) { const cx = (i - 1) * 0.39, n = 12; Q.mat(M.plastic, LAMPS[i][1].map((c) => 0.016 + 0.03 * c), 0.5); Q.poly(ring(cx, 0.148, 0.070, 24, q)); Q.mat(M.metal, [0.50, 0.50, 0.48], 0.6, 0, 0.7, 0); for (let j = 0; j < n; j++) { const a = Math.PI * (-0.08 + 1.16 * j / n), b = Math.PI * (-0.08 + 1.16 * (j + 1) / n), p = (t, z) => [q(cx + 0.165 * Math.cos(t)), q(0.165 * Math.sin(t)), q(z)], d = (t) => 0.07 + 0.20 * Math.max(0.25, Math.sin(t)); Q.poly([p(b, 0.065), p(a, 0.065), p(a, d(a)), p(b, d(b))]); } }
        // the right arrow: a box of its own under the red lamp
        if (s.arrow) { Q.mat(M.metal, [0.56, 0.56, 0.54], 0.6, 0, 0.7, 0); Q.box(q(0.19), q(0.61), q(-0.64), q(-0.24), q(-0.10), q(0.06), 'fblrtd'); Q.mat(M.plastic, [0.03, 0.03, 0.032], 0.4); Q.box(q(0.21), q(0.59), q(-0.62), q(-0.26), q(0.06), q(0.065), 'f'); } };
      const lamps = (k, gain, first = gain, own = null) => LAMPS.map(([state, col], i) => { const Q = new Kit(); Q.at(hx, s.z, hz, rot).mat(M.lamp, col, 0.5, i ? gain : first); Q.poly(ring((i - 1) * 0.39, 0.148, 0.074, 24, (x) => x * k)); return add(Q, { shadow: false }, 8 + state, own ? own(col) : material); });
      const turn = (k, gain) => { if (!s.arrow) return []; const Q = new Kit(), e = (x, y) => [k * (0.40 + x), k * (-0.44 + y), 0.074 * k]; Q.at(hx, s.z, hz, rot).mat(M.lamp, LAMPS[0][1], 0.5, gain); Q.poly([e(-0.13, -0.033), e(0.02, -0.033), e(0.02, 0.033), e(-0.13, 0.033)]); Q.poly([e(0.015, -0.105), e(0.135, 0), e(0.015, 0.105)]); return [add(Q, { shadow: false }, 10)]; };
      const small = new Kit(), big = new Kit(); head(small, 1); head(big, 2.2); this.heads.push({ s, J: J.get(s.junction), real: [add(small, { maxCascade: 2 }), ...lamps(1, 0.42, 0.42, lit), ...turn(1, 0.42)], eyes: [add(big, { shadow: false }), ...lamps(2.2, 0.30, green), ...turn(2.2, 0.30)] });
    }
    if (data.signals.length) add(K, { maxCascade: 2 }); this.view(false);
  }
  /** Which heads the next picture shows: the real ones, or KeiPilot's. look: what else a town shows KeiPilot differently. */
  view(pilot) { if (this.look) this.look(pilot); pilot = pilot && gap('heads'); for (const h of this.heads) for (const [list, on] of [[h.real, !pilot], [h.eyes, pilot]]) list.forEach((m, i) => { m.visible = on && (i === 0 || (i === 4 ? h.turn : LAMPS[i - 1][0] === h.state)); }); }
  /** What KeiPilot's cameras see of a head: [housing, lamps...]. */
  shown(h) { return gap('heads') ? h.eyes : h.real; }
  /** Is there a light ahead of a car at plan point (x, y), within reach (the far side of the junction it waits at) and turned towards it? */
  ahead(x, y, yaw, reach = this.reach) { return this.heads.some(({ s }) => { const dx = s.head[0] - x, dy = s.head[1] - y; return dx * dx + dy * dy < reach ** 2 && dx * Math.cos(yaw) + dy * Math.sin(yaw) > 0 && Math.cos(yaw - s.yaw) < -0.5; }); }
  update(time) { for (const h of this.heads) { h.state = signalState(h.J, h.s.phase, time); h.turn = !!h.s.arrow && arrowOn(h.J, h.s.phase, time); } this.view(false); }
}
const ring = (cx, r, z, n, q) => Array.from({ length: n }, (_, i) => { const a = i / n * 6.2832; return [q(cx + r * Math.cos(a)), q(r * Math.sin(a)), q(z)]; });
